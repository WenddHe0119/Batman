# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# import copy


# class SimpleTrustDetector(nn.Module):
#     def __init__(self, input_dim=6, hidden_dim=32):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         return self.mlp(x)


# def compute_statistics(update_vec):
#     """
#     Compute per-client update statistics as 6-dim feature vector.
#     """
#     mean = torch.mean(update_vec)
#     var = torch.var(update_vec)
#     skew = torch.mean((update_vec - mean)**3) / (torch.std(update_vec)**3 + 1e-6)
#     kurt = torch.mean((update_vec - mean)**4) / (torch.var(update_vec)**2 + 1e-6)
#     grad_range = torch.max(update_vec) - torch.min(update_vec)
#     magnitude = torch.norm(update_vec)
#     return torch.tensor([mean, var, skew, kurt, grad_range, magnitude])


# def flatten_update(update_dict):
#     return torch.cat([
#         p.view(-1) for k, p in update_dict.items()
#         if 'running' not in k and 'num_batches_tracked' not in k
#     ])


# def build_trust_detector(stat_tensor, args):
#     """
#     构建或训练信任检测器，目前为静态 MLP 初始化（未来可加 online 训练）
#     """
#     model = SimpleTrustDetector(input_dim=stat_tensor.size(1)).to(args.device)
#     # 目前不训练，只返回 MLP 推理分数
#     with torch.no_grad():
#         trust_scores = model(stat_tensor).view(-1).cpu().numpy()
#     return trust_scores


# def FLGuardian(w_updates, w_locals, global_parameters, args):
#     """
#     FLGuardian: Fine-grained trust detection via update statistics
#     """
#     device = args.device
#     num_clients = len(w_updates)

#     # Step 1: 构建统计特征（每个客户端一个 6-d 向量）
#     stat_list = []
#     for i in range(num_clients):
#         update_vec = flatten_update(w_updates[i]).to(device)
#         stats = compute_statistics(update_vec).to(device)
#         stat_list.append(stats)
#     stat_tensor = torch.stack(stat_list)  # (n_clients, 6)

#     # Step 2: 构建 trust detector 并生成分数
#     trust_scores = build_trust_detector(stat_tensor, args)

#     # Step 3: 过滤最不可信客户端
#     num_mal = int(args.malicious * num_clients)
#     selected_ids = np.argsort(trust_scores)[num_mal:]  # 保留得分最高者

#     # Step 4: 聚合可信更新
#     agg = copy.deepcopy(global_parameters)
#     for key in agg:
#         if key.endswith("num_batches_tracked"):
#             agg[key] = w_locals[selected_ids[0]][key]
#         else:
#             agg[key] += args.server_lr * sum(
#                 [w_updates[i][key] for i in selected_ids]
#             ) / len(selected_ids)

#     return agg

import torch
import numpy as np
import copy


# -----------------------------
# Utils
# -----------------------------
def _is_ignored_key(k: str) -> bool:
    return ("running" in k) or ("num_batches_tracked" in k)


def _flatten_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1)


def _safe_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    # normalize row-wise
    norm = torch.norm(x, dim=1, keepdim=True).clamp_min(eps)
    return x / norm


def _kmeans_torch(X: torch.Tensor, k: int = 2, iters: int = 25, seed: int = 0) -> torch.Tensor:
    """
    Simple k-means (euclidean) in torch.
    X: (n, d)
    return: labels (n,)
    """
    n, d = X.shape
    if k <= 1 or n <= 1:
        return torch.zeros(n, device=X.device, dtype=torch.long)

    # If k > n, clamp
    k = min(k, n)

    g = torch.Generator(device=X.device)
    g.manual_seed(int(seed))

    # init: random unique points
    init_idx = torch.randperm(n, generator=g, device=X.device)[:k]
    centroids = X[init_idx].clone()  # (k, d)

    for _ in range(iters):
        # assign
        # dist^2 = ||x||^2 + ||c||^2 - 2 x·c
        x2 = (X * X).sum(dim=1, keepdim=True)          # (n, 1)
        c2 = (centroids * centroids).sum(dim=1).view(1, -1)  # (1, k)
        dist2 = x2 + c2 - 2.0 * (X @ centroids.t())    # (n, k)
        labels = torch.argmin(dist2, dim=1)            # (n,)

        # update
        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(k, device=X.device, dtype=torch.long)
        new_centroids.index_add_(0, labels, X)
        counts.index_add_(0, labels, torch.ones(n, device=X.device, dtype=torch.long))

        # handle empty clusters by keeping old centroid
        mask = counts > 0
        if mask.any():
            new_centroids[mask] = new_centroids[mask] / counts[mask].view(-1, 1).to(X.dtype)
        new_centroids[~mask] = centroids[~mask]

        # stop if converged
        if torch.allclose(new_centroids, centroids, atol=1e-6, rtol=0.0):
            centroids = new_centroids
            break
        centroids = new_centroids

    return labels


def _largest_cluster_ids(labels: torch.Tensor) -> set:
    """
    labels: (n,)
    return: set of indices in the largest cluster (ties -> smallest cluster id)
    """
    n = labels.numel()
    if n == 0:
        return set()
    uniq, counts = torch.unique(labels, return_counts=True)
    # pick largest count; tie -> smaller label id
    max_count = torch.max(counts).item()
    candidates = uniq[counts == max_count]
    chosen = torch.min(candidates).item()
    idx = torch.nonzero(labels == chosen, as_tuple=False).view(-1).tolist()
    return set(idx)


def _layerwise_vectors(w_updates, layer_key, device):
    """
    Return X: (n_clients, d_l) for a given layer_key.
    """
    vecs = []
    for upd in w_updates:
        t = upd[layer_key].to(device)
        vecs.append(_flatten_tensor(t))
    # pad if shapes mismatch (shouldn't in normal FL)
    # ensure same dim
    d0 = vecs[0].numel()
    for i, v in enumerate(vecs):
        if v.numel() != d0:
            raise ValueError(f"Layer '{layer_key}' has mismatched dims across clients: "
                             f"client0={d0}, client{i}={v.numel()}")
    return torch.stack(vecs, dim=0)  # (n, d)


# -----------------------------
# Main: FLGuardian (paper logic)
# -----------------------------
def FLGuardian(w_updates, w_locals, global_parameters, args):
    """
    Keep original I/O:
      - Inputs: w_updates (list[dict[str, Tensor]]), w_locals, global_parameters (state_dict-like), args
      - Output: aggregated state_dict-like dict

    Paper-accurate core logic (Algorithm 2):
      1) For each layer l:
         - cluster clients using cosine distance (implemented via kmeans on normalized vectors)
         - cluster clients using euclidean distance (kmeans on raw vectors)
         - benign_set_l = intersection( largest_cluster_cosine, largest_cluster_euclid )
      2) Trust score:
         score_i = sum_{l=1..L} x_i^(l) * beta^l,  x_i^(l)=1 if i in benign_set_l else 0
      3) Select top-k clients by score and aggregate their updates.
    """
    device = args.device
    num_clients = len(w_updates)
    if num_clients == 0:
        return copy.deepcopy(global_parameters)

    # -------- hyperparams (use args if present; else sensible defaults) --------
    beta = float(getattr(args, "flguardian_beta", getattr(args, "beta", 1.1)))
    n_clusters = int(getattr(args, "flguardian_clusters", getattr(args, "n_clusters", 2)))
    k_select = getattr(args, "flguardian_k", None)
    if k_select is None:
        # fallback compatible with your old behavior: "remove malicious fraction"
        num_mal = int(getattr(args, "malicious", 0.0) * num_clients)
        k_select = max(1, num_clients - num_mal)
    else:
        k_select = int(k_select)
        k_select = max(1, min(k_select, num_clients))

    kmeans_iters = int(getattr(args, "flguardian_kmeans_iters", 25))
    seed = int(getattr(args, "seed", 0))

    # -------- determine layer order L (use global_parameters key order) --------
    layer_keys = [k for k in global_parameters.keys() if not _is_ignored_key(k)]
    L = len(layer_keys)
    if L == 0:
        # nothing to aggregate (unlikely), just return global
        return copy.deepcopy(global_parameters)

    # -------- layer-wise benign set detection --------
    # x[i, l] in {0,1}
    x = torch.zeros((num_clients, L), device=device, dtype=torch.float32)

    for l_idx, key in enumerate(layer_keys):
        # build (n, d_l)
        X = _layerwise_vectors(w_updates, key, device=device)  # raw updates for this layer

        # cosine-distance clustering: normalize then kmeans
        Xn = _safe_normalize(X)
        labels_cos = _kmeans_torch(Xn, k=n_clusters, iters=kmeans_iters, seed=seed + 17 * (l_idx + 1))
        benign_cos = _largest_cluster_ids(labels_cos)

        # euclidean-distance clustering: raw then kmeans
        labels_euc = _kmeans_torch(X, k=n_clusters, iters=kmeans_iters, seed=seed + 31 * (l_idx + 1))
        benign_euc = _largest_cluster_ids(labels_euc)

        benign_set = benign_cos.intersection(benign_euc)

        # If intersection empty (can happen), fall back to the larger of the two sets
        if len(benign_set) == 0:
            benign_set = benign_cos if len(benign_cos) >= len(benign_euc) else benign_euc

        if len(benign_set) == 0:
            # pathological; mark all as benign for this layer
            benign_set = set(range(num_clients))

        idx = torch.tensor(sorted(list(benign_set)), device=device, dtype=torch.long)
        x[idx, l_idx] = 1.0

    # -------- trust score: sum x_i^(l) * beta^l --------
    # l starts at 1 in paper
    powers = torch.tensor([beta ** (i + 1) for i in range(L)], device=device, dtype=torch.float32)  # (L,)
    scores = (x * powers.view(1, -1)).sum(dim=1)  # (n_clients,)

    # -------- select top-k --------
    topk = torch.topk(scores, k=k_select, largest=True, sorted=True)
    selected_ids = topk.indices.detach().cpu().tolist()
    if len(selected_ids) == 0:
        selected_ids = [int(torch.argmax(scores).item())]

    # -------- aggregate --------
    agg = copy.deepcopy(global_parameters)
    for key in agg:
        if key.endswith("num_batches_tracked"):
            # keep from any selected local (same as your old code)
            agg[key] = w_locals[selected_ids[0]][key]
        elif _is_ignored_key(key):
            # running stats: keep from first selected local (common practice)
            agg[key] = w_locals[selected_ids[0]][key]
        else:
            # paper uses average of selected updates; we keep your server_lr scaling to preserve outer framework behavior
            upd_avg = None
            for cid in selected_ids:
                u = w_updates[cid][key].to(device)
                upd_avg = u if upd_avg is None else (upd_avg + u)
            upd_avg = upd_avg / float(len(selected_ids))
            agg[key] = agg[key] + getattr(args, "server_lr", 1.0) * upd_avg

    return agg
