import torch
import numpy as np
import copy


# def cosine_similarity(a, b, eps=1e-6):
#     return torch.nn.functional.cosine_similarity(a, b, dim=0, eps=eps).item()


# def topk_mask(vec, k):
#     abs_vec = torch.abs(vec)
#     threshold = torch.topk(abs_vec, k)[0][-1]
#     return (abs_vec >= threshold).float()


# def sign_alignment_ratio(x, ref_sign, topk_mask):
#     sign_diff = torch.sign(x) != ref_sign
#     misaligned = sign_diff * topk_mask
#     return 1.0 - misaligned.sum().item() / topk_mask.sum().item()


# def parameters_dict_to_vector(net_dict):
#     return torch.cat([
#         param.view(-1) for key, param in net_dict.items()
#         if not any(x in key for x in ['running_mean', 'running_var', 'num_batches_tracked'])
#     ])


# def AlignIns(w_updates, w_locals, global_parameters, args):
#     """
#     AlignIns defense for FL backdoor detection.

#     Args:
#         w_updates: list of model update dicts
#         w_locals: list of full local model dicts
#         global_parameters: current global model dict
#         args: argparse object with required attributes
#     """
#     device = args.device
#     num_clients = len(w_updates)
#     k = int(args.alignins_k_ratio * parameters_dict_to_vector(global_parameters).numel())

#     # Flatten updates
#     delta_vecs = [
#         parameters_dict_to_vector(update).to(device) for update in w_updates
#     ]

#     # Flatten global
#     global_vec = parameters_dict_to_vector(global_parameters).to(device)

#     # TDA: cosine(Δi, θ)
#     tda_scores = [cosine_similarity(d, global_vec) for d in delta_vecs]

#     # Principal sign
#     signs = torch.stack([torch.sign(d) for d in delta_vecs], dim=0)
#     principal_sign = torch.sign(signs.sum(dim=0))

#     # MPSA
#     mpsa_scores = []
#     for d in delta_vecs:
#         mask = topk_mask(d, k)
#         mpsa_scores.append(sign_alignment_ratio(d, principal_sign, mask))

#     def mz_score(x):
#         median = np.median(x)
#         mad = np.median(np.abs(x - median)) + 1e-6
#         return [(xi - median) / mad for xi in x]

#     tda_z = mz_score(np.array(tda_scores))
#     mpsa_z = mz_score(np.array(mpsa_scores))

#     selected = [
#         i for i in range(num_clients)
#         if abs(tda_z[i]) <= args.alignins_lambda_c and abs(mpsa_z[i]) <= args.alignins_lambda_s
#     ]

#     if not selected:
#         print("[AlignIns] Warning: No clients selected. Falling back to full set.")
#         selected = list(range(num_clients))

#     # Clipping
#     l2_norms = [torch.norm(delta_vecs[i]) for i in selected]
#     median_norm = torch.median(torch.tensor(l2_norms))

#     clipped_updates = []
#     for i in selected:
#         clip_factor = min(1.0, median_norm / (torch.norm(delta_vecs[i]) + 1e-6))
#         clipped = {
#             k: v * clip_factor for k, v in w_updates[i].items()
#         }
#         clipped_updates.append(clipped)

#     # Aggregate
#     agg = copy.deepcopy(global_parameters)
#     for key in agg:
#         if key.endswith('num_batches_tracked'):
#             agg[key] = w_locals[selected[0]][key]
#         else:
#             agg[key] += args.server_lr * sum([update[key] for update in clipped_updates]) / len(clipped_updates)

#     return agg

import copy
import numpy as np
import torch


def AlignIns(w_locals, global_parameters, args):
    """
    FedAvg-style I/O AlignIns.

    Args:
        w_locals: List[Dict[str, torch.Tensor]]
            each element is a client model state_dict (same keys as global_parameters).
        global_parameters: Dict[str, torch.Tensor]
            current global model state_dict.
        args should have:
            - sparsity   0.3 : float in (0,1], top-|delta| ratio used for MPSA
            - lambda_s   1.0 : float, MZ-score threshold for MPSA
            - lambda_c   1.0 : float, MZ-score threshold for TDA (cos w.r.t. flat_global_model)

    Returns:
        w_new: Dict[str, torch.Tensor]
            updated global state_dict (same type as FedAvg output).
    """
    if len(w_locals) == 0:
        return copy.deepcopy(global_parameters)

    # ---------- helpers ----------
    keys = list(global_parameters.keys())
    device = next(iter(global_parameters.values())).device

    def _ensure_type_as(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return src if src.dtype == ref.dtype else src.type_as(ref)

    def _dict_to_flat(d):
        return torch.cat([d[k].reshape(-1) for k in keys], dim=0)

    def _flat_to_dict(v_flat):
        out = {}
        offset = 0
        for k in keys:
            numel = global_parameters[k].numel()
            out[k] = v_flat[offset : offset + numel].view_as(global_parameters[k])
            offset += numel
        return out

    # ---------- build per-client updates (delta = local - global) ----------
    updates_dicts = []
    updates_flats = []
    for wi in w_locals:
        delta = {}
        for k in keys:
            if k not in wi:
                raise KeyError(f"Client state_dict missing key: {k}")
            wk = _ensure_type_as(wi[k].to(device), global_parameters[k])
            delta[k] = wk - global_parameters[k]
        updates_dicts.append(delta)
        updates_flats.append(_dict_to_flat(delta))

    inter_model_updates = torch.stack(updates_flats, dim=0)  # [N, D]

    # flat_global_model for TDA cosine (same as the provided alignins code)
    flat_global_model = _dict_to_flat({k: global_parameters[k] for k in keys})

    # ---------- compute MPSA & TDA ----------
    major_sign = torch.sign(torch.sum(torch.sign(inter_model_updates), dim=0))  # [D]
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

    tda_list, mpsa_list = [], []
    D = inter_model_updates.shape[1]
    topk = max(1, int(D * float(args.alignins_k_ratio)))

    for i in range(inter_model_updates.shape[0]):
        ui = inter_model_updates[i]
        _, init_indices = torch.topk(torch.abs(ui), topk)

        mpsa = (
            torch.sum(torch.sign(ui[init_indices]) == major_sign[init_indices]).float()
            / init_indices.numel()
        ).item()
        tda = cos(ui, flat_global_model).item()

        mpsa_list.append(mpsa)
        tda_list.append(tda)

    # ---------- MZ-score ----------
    def _mzscore(x_list):
        x = np.asarray(x_list, dtype=np.float64)
        med = np.median(x)
        std = np.std(x)
        if std == 0 or not np.isfinite(std):
            # all identical -> all scores 0
            return np.zeros_like(x, dtype=np.float64)
        return np.abs(x - med) / std

    mzscore_mpsa = _mzscore(mpsa_list)
    mzscore_tda = _mzscore(tda_list)

    # ---------- anomaly filter ----------
    n = inter_model_updates.shape[0]
    benign_idx1 = set(np.where(mzscore_mpsa < float(args.alignins_lambda_s))[0].astype(int).tolist())
    benign_idx2 = set(np.where(mzscore_tda < float(args.alignins_lambda_c))[0].astype(int).tolist())
    benign_idx = sorted(list(benign_idx1.intersection(benign_idx2)))

    print(f"[AlignIns] Selected {len(benign_idx)}/{n} clients after filtering.")

    # if nothing selected -> no update (FedAvg-style: return original global)
    if len(benign_idx) == 0:
        return copy.deepcopy(global_parameters)

    # ---------- post-filtering model clipping (match the given code’s behavior) ----------
    # norm_clip computed from *selected* (benign) updates
    benign_updates_flat = torch.stack([inter_model_updates[i] for i in benign_idx], dim=0)  # [M, D]
    updates_norm = torch.norm(benign_updates_flat, dim=1).reshape(-1, 1)  # [M,1]
    norm_clip = updates_norm.median(dim=0)[0].item()

    # then clip ALL updates by that norm_clip (as in your snippet), and later only aggregate benign_idx
    all_norm = torch.norm(inter_model_updates, dim=1).reshape(-1, 1)  # [N,1]
    all_norm_clipped = torch.clamp(all_norm, 0.0, norm_clip)
    scale = all_norm_clipped / (all_norm + 1e-12)  # [N,1]
    inter_model_updates_clipped = inter_model_updates * scale  # [N, D]

    # ---------- aggregate selected clipped updates (FedAvg-like average on deltas) ----------
    agg_update_flat = torch.zeros_like(inter_model_updates_clipped[0])
    for idx in benign_idx:
        agg_update_flat += inter_model_updates_clipped[idx]
    agg_update_flat /= float(len(benign_idx))

    agg_update_dict = _flat_to_dict(agg_update_flat)

    # ---------- apply update to global (so output matches FedAvg: a weight dict) ----------
    w_new = copy.deepcopy(global_parameters)
    for k in keys:
        w_new[k] = w_new[k] + agg_update_dict[k]

    return w_new
