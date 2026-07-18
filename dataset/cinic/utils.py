import numpy as np
from collections import defaultdict
import os
from torch.utils.data import Subset

def partition_cinic_iid(labels, num_users):
    idxs = np.arange(len(labels))
    np.random.shuffle(idxs)
    split = np.array_split(idxs, num_users)
    return {i: split[i].tolist() for i in range(num_users)}

def non_iid_distribution_group(labels, num_users, num_classes, q):
    dict_users = {i: set() for i in range(num_classes)}
    all_idxs = set(range(len(labels)))

    for k in range(num_classes):
        idx_k = np.where(np.array(labels) == k)[0]
        np.random.shuffle(idx_k)
        n_k = len(idx_k)
        q_k = int(n_k * q)
        selected = set(np.random.choice(idx_k, q_k, replace=False))
        dict_users[k] |= selected
        all_idxs -= selected
        rest = list(set(idx_k) - selected)

        for g in range(num_classes):
            if g == k: continue
            share = int(n_k * (1 - q) / (num_classes - 1))
            if len(rest) >= share:
                chosen = set(np.random.choice(rest, share, replace=False))
                dict_users[g] |= chosen
                rest = list(set(rest) - chosen)
                all_idxs -= chosen

    print(f"{len(all_idxs)} samples remained; assigning randomly...")
    for i in range(num_classes):
        extra = set(np.random.choice(list(all_idxs), len(all_idxs)//num_classes, replace=False))
        dict_users[i] |= extra
        all_idxs -= extra
    return dict_users

def non_iid_distribution_client(group_proportion, num_users, num_classes):
    dict_users = {}
    num_each_group = num_users // num_classes
    per_client = len(group_proportion[0]) // num_each_group
    for i in range(num_classes):
        data = list(group_proportion[i])
        for j in range(num_each_group):
            chosen = set(np.random.choice(data, per_client, replace=False))
            dict_users[i*num_each_group + j] = chosen
            data = list(set(data) - chosen)
    return dict_users

def cinic_q_noniid(labels, num_users, num_classes=None, q=0.6):
    group_prop = non_iid_distribution_group(labels, num_users, num_classes, q)
    return non_iid_distribution_client(group_prop, num_users, num_classes)

def truncate_dict_users(dict_users, max_samples=500, seed=42):
    """
    将每个客户端的样本数裁剪到不超过 max_samples
    """
    np.random.seed(seed)
    truncated_dict = {}
    for user_id, idxs in dict_users.items():
        idxs = list(idxs)
        if len(idxs) > max_samples:
            idxs = np.random.choice(idxs, max_samples, replace=False).tolist()
        truncated_dict[user_id] = idxs
    return truncated_dict


def truncate_test_dataset(dataset_test, total_size=50000, seed=42):
    """
    从测试集中随机选择 total_size 张样本
    返回 Subset 数据集
    """
    np.random.seed(seed)
    all_indices = np.arange(len(dataset_test))
    selected = np.random.choice(all_indices, total_size, replace=False)
    return Subset(dataset_test, selected)