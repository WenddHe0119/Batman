import sys

from models.Fed import FedAvg
from models.Update import LocalUpdate

sys.path.append('../')

from random import random
from models.test import test_img
from models.Nets import ResNet18, vgg19_bn, vgg19, get_model
from torch.utils.data import DataLoader, Dataset
from utils.options import args_parser

import torch
from torchvision import datasets, transforms
import numpy as np
import copy
import matplotlib.pyplot as plt
from torch import nn, autograd
import matplotlib
import os
import random
import time
import math
import heapq
import argparse
from models.add_trigger import add_trigger
from utils.defense import flame_analysis, multi_krum, get_update
from tensorly import tenalg
from tensorly.decomposition import tucker
import tensorly as tl
import matplotlib.pyplot as plt
import seaborn as sns

def benign_train(model, dataset, args):
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)
    learning_rate = 0.1
    error = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.5)

    for images, labels in train_loader:
        images, labels = images.to(args.device), labels.to(args.device)
        model.zero_grad()
        log_probs = model(images)
        loss = error(log_probs, labels)
        loss.backward()
        optimizer.step()


def malicious_train(model, dataset, args):
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)
    learning_rate = 0.1
    error = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.5)

    for images, labels in train_loader:
        bad_data, bad_label = copy.deepcopy(
            images), copy.deepcopy(labels)
        for xx in range(len(bad_data)):
            bad_label[xx] = args.attack_label
            # bad_data[xx][:, 0:5, 0:5] = torch.max(images[xx])
            bad_data[xx] = add_trigger(args, bad_data[xx])
        images = torch.cat((images, bad_data), dim=0)
        labels = torch.cat((labels, bad_label))
        images, labels = images.to(args.device), labels.to(args.device)
        model.zero_grad()
        log_probs = model(images)
        loss = error(log_probs, labels)
        loss.backward()
        optimizer.step()



def test(model, dataset, args, backdoor=True):
    if backdoor == True:
        acc_test, _, back_acc = test_img(
            copy.deepcopy(model), dataset, args, test_backdoor=True)
    else:
        acc_test, _ = test_img(
            copy.deepcopy(model), dataset, args, test_backdoor=False)
        back_acc = None
    return acc_test.item(), back_acc


def FLS(model_benign, model_malicious, BSR, mal_val_dataset, args):
    # BSR benign model whole test backdoor
    # back_acc2 benign model layer(替换成bad layer) test backdoor
    bad_weight = model_malicious.state_dict()
    key_arr = []
    value_arr = []
    net3 = copy.deepcopy(model_benign)

    for key, var in model_benign.named_parameters():
        param = copy.deepcopy(bad_weight)
        param[key] = var
        net3.load_state_dict(param)
        acc, _, back_acc2 = test_img(net3, mal_val_dataset, args, test_backdoor=True)
        key_arr.append(key)
        value_arr.append(back_acc2 - BSR)

    return key_arr, value_arr


def BLS(key_arr, value_arr, model_benign, model_malicious, BSR, mal_val_dataset, args, threshold=0.8):
    good_weight = model_benign.state_dict()
    bad_weight = model_malicious.state_dict()
    n = 1
    temp_BSR = 0
    attack_list = []
    np_key_arr = np.array(key_arr)
    net3 = copy.deepcopy(model_benign)
    while (temp_BSR < BSR * threshold and n <= len(key_arr)):
        minValueIdx = heapq.nsmallest(n, range(len(value_arr)), value_arr.__getitem__)
        attack_list = list(np_key_arr[minValueIdx])
        param = copy.deepcopy(good_weight)
        for layer in attack_list:
            param[layer] = bad_weight[layer]
        net3.load_state_dict(param)
        acc, _, temp_BSR = test_img(net3, mal_val_dataset, args, test_backdoor=True)
        n += 1
    return attack_list


def layer_analysis_no_acc(model_param, args, mal_train_dataset, mal_val_dataset, threshold=0.8):
    if args.model == 'resnet':
        model = ResNet18().to(args.device)
    elif args.model == 'VGG':
        model = vgg19_bn().to(args.device)
    elif args.model == 'rlr_mnist':
        model = get_model('fmnist').to(args.device)
    param1 = model_param
    model.load_state_dict(param1)

    model_benign = copy.deepcopy(model)
    acc, backdoor = test(copy.deepcopy(model_benign), mal_train_dataset, args)
    if args.dataset == 'cifar':
        min_acc = 93
    else:
        min_acc = 90
    num_time = 0
    while (acc < min_acc):
        benign_train(model_benign, mal_train_dataset, args)
        num_time += 1
        if num_time % 4 == 0:
            acc, _ = test(copy.deepcopy(model_benign), mal_train_dataset, args, False)
            model = model_benign
            if num_time > 30:
                if acc > 80:
                    break
                else:
                    attack_list = []
                    return attack_list

    model_malicious = copy.deepcopy(model)
    model_malicious.load_state_dict(model.state_dict())
    malicious_train(model_malicious, mal_train_dataset, args)

    good_weight = model_benign.state_dict()
    bad_weight = model_malicious.state_dict()
    temp_weight = copy.deepcopy(good_weight)
    if args.attack_layers == None:
        args.attack_layers=[]
    for layer in args.attack_layers:
        temp_weight[layer] = bad_weight[layer]
    temp_model = copy.deepcopy(model_benign)
    temp_model.load_state_dict(temp_weight)
    acc, test_model_backdoor = test(temp_model, mal_val_dataset, args)
    back_acc = test_model_backdoor # todo:new
    if test_model_backdoor > threshold * back_acc:
        print(test_model_backdoor, ">", threshold * back_acc, "SKIP")
        return args.attack_layers


    key_arr, value_arr = FLS(model_benign, model_malicious, back_acc, mal_val_dataset, args)
    threshold = args.tau
    attack_list = BLS(key_arr, value_arr, model_benign, model_malicious, back_acc, mal_val_dataset, args,
                      threshold=threshold)
    print("finish identification")
    return attack_list


def get_attacker_dataset(args, dataset_train=None, dataset_test=None):
    if args.local_dataset==1:
        print("use local malicious dataset")
        mal_train_dataset, mal_val_dataset = split_dataset(args.data)
        return mal_train_dataset, mal_val_dataset
    if args.dataset == 'cifar':
        trans_cifar = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        if dataset_train is None:
            dataset_train = datasets.CIFAR10(
                '../data/cifar', train=True, download=True, transform=trans_cifar)
        if dataset_test is None:
            dataset_test = datasets.CIFAR10(
                '../data/cifar', train=False, download=True, transform=trans_cifar)
        if args.iid:
            client_proportion = np.load('./data/iid_cifar.npy', allow_pickle=True).item()
        else:
            client_proportion = np.load('./data/non_iid_cifar.npy', allow_pickle=True).item()
    elif args.dataset == "fashion_mnist":
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.2860], std=[0.3530])])
        if dataset_train is None:
            dataset_train = datasets.FashionMNIST(
                '../data/', train=True, download=True, transform=trans_mnist)
        if dataset_test is None:
            dataset_test = datasets.FashionMNIST(
                '../data/', train=False, download=True, transform=trans_mnist)
        if args.iid:
            client_proportion = np.load('./data/iid_fashion_mnist.npy', allow_pickle=True).item()
        else:
            client_proportion = np.load('./data/non_iid_fashion_mnist.npy', allow_pickle=True).item()

    data_list = []
    begin_pos = 0
    malicious_client_num = int(args.num_users * args.malicious)
    for i in range(begin_pos, begin_pos + malicious_client_num):
        data_list.extend(client_proportion[i])
    attacker_label = []
    for i in range(len(data_list)):
        attacker_label.append(dataset_train.targets[data_list[i]])
    attacker_label = np.array(attacker_label)
    client_dataset = []
    for i in range(len(data_list)):
        client_dataset.append(dataset_train[data_list[i]])
    mal_train_dataset, mal_val_dataset = split_dataset(client_dataset)
    return mal_train_dataset, mal_val_dataset


def split_dataset(dataset):
    num_dataset = len(dataset)
    # random
    data_distribute = np.random.permutation(num_dataset)
    malicious_dataset = []
    mal_val_dataset = []
    mal_train_dataset = []
    for i in range(num_dataset):
        malicious_dataset.append(dataset[data_distribute[i]])
        if i < num_dataset // 4:
            mal_val_dataset.append(dataset[data_distribute[i]])
        else:
            mal_train_dataset.append(dataset[data_distribute[i]])
    return mal_train_dataset, mal_val_dataset


def get_attack_layers_no_acc(model_param, args):
    mal_train_dataset, mal_val_dataset = get_attacker_dataset(args)
    return layer_analysis_no_acc(model_param, args, mal_train_dataset, mal_val_dataset)


def get_malicious_info(model_param, args, dataset_train=None, dataset_test=None):
    mal_train_dataset, mal_val_dataset = get_attacker_dataset(args, dataset_train, dataset_test)
    key_arr, value_arr, back_acc, benign_model, malicious_model = get_key_value_bsr(model_param, args,
                                                     mal_train_dataset,
                                                     mal_val_dataset)
    '''
    malicious_info{
    key_arr:
    value_arr:
    local_malicious_model:
    local_benign_model
    malicious_model_BSR:
    mal_val_dataset:
    }
    '''
    malicious_info = {'key_arr': key_arr, 'value_arr': value_arr, 'malicious_model_BSR': back_acc,
                      'mal_val_dataset': mal_val_dataset, 'benign_model':benign_model, 'malicious_model':malicious_model}
    return malicious_info


def get_malicious_info_local(local_benign_model, local_malicious_model, args, dataset_train=None, dataset_test=None):
    mal_train_dataset, mal_val_dataset = get_attacker_dataset(args, dataset_train, dataset_test)
    key_arr, value_arr, back_acc, benign_model, malicious_model = get_key_value_bsr_local(local_benign_model,local_malicious_model, args,
                                                     mal_val_dataset)
    '''
    malicious_info{
    key_arr:
    value_arr:
    local_malicious_model:
    local_benign_model
    malicious_model_BSR:
    mal_val_dataset:
    }
    '''
    malicious_info = {'key_arr': key_arr, 'value_arr': value_arr, 'malicious_model_BSR': back_acc,
                      'mal_val_dataset': mal_val_dataset, 'benign_model':benign_model, 'malicious_model':malicious_model}
    return malicious_info


def get_key_value_bsr(model_param, args, mal_train_dataset, mal_val_dataset):
    if args.model == 'resnet' and args.dataset == 'cifar':
        model = ResNet18().to(args.device)
    elif args.model == 'VGG':
        model = vgg19_bn().to(args.device)
    elif args.model == 'rlr_mnist' or args.model == 'cnn':
        model = get_model('fmnist').to(args.device)
    elif args.model == 'resnet' and args.dataset == 'cifar100':
        model = ResNet18(num_class=100).to(args.device)
    elif args.model == 'resnet' and args.dataset == 'cinic':
        model = ResNet18().to(args.device)
    param1 = model_param
    model.load_state_dict(param1)

    model_benign = copy.deepcopy(model)
    acc, backdoor = test(copy.deepcopy(model_benign), mal_train_dataset, args)
    # benign_train(model_benign, mal_train_dataset, args)
    if args.dataset == 'cifar':
        min_acc = 93
    else:
        min_acc = 90
    num_time = 0
    while (acc < min_acc):
        benign_train(model_benign, mal_train_dataset, args)
        num_time += 1
        if num_time % 4 == 0:
            acc, _ = test(copy.deepcopy(model_benign), mal_train_dataset, args, False)
            model = model_benign
            if num_time > 30:
                if acc > 80:
                    break

    model_malicious = copy.deepcopy(model)
    model_malicious.load_state_dict(model.state_dict())
    malicious_train(model_malicious, mal_train_dataset, args)
    acc, back_acc = test(model_malicious, mal_val_dataset, args)
    key_arr, value_arr = FLS(model_benign, model_malicious, back_acc, mal_val_dataset, args)
    return key_arr, value_arr, back_acc, model_benign.state_dict(), model_malicious.state_dict()


def get_key_value_bsr_local(local_model_benign, local_malicious_model, args, mal_val_dataset):
    model_benign = copy.deepcopy(local_model_benign)
    model_malicious = copy.deepcopy(local_malicious_model)
    acc, back_acc = test(model_malicious, mal_val_dataset, args)
    key_arr, value_arr = FLS(model_benign, model_malicious, back_acc, mal_val_dataset, args)
    return key_arr, value_arr, back_acc, model_benign.state_dict(), model_malicious.state_dict()

def diff_top_name(local_para, global_paras, select_len):
    selec1 = select_len // 2
    selec2 = select_len - selec1
    diff = {}
    diff_mean = {}
    for name, para in local_para.items():
        if len(para.size()) > 2:
            diff[name] = torch.abs(para - global_paras[name])
            diff[name] = diff[name] / torch.sum(diff[name])
            diff_mean[name] = torch.mean(diff[name])
    top_names1 = sorted(diff_mean.items(), key=lambda item: item[1], reverse=True)[:selec1]
    for name, para in local_para.items():
        if len(para.size()) == 2:
            # 如果全连接层也很重要，我们也考虑进去
            diff[name] = torch.abs(para - global_paras[name])
            diff[name] = diff[name] / torch.sum(diff[name])
            diff_mean[name] = torch.mean(diff[name])
    top_names2 = sorted(diff_mean.items(), key=lambda item: item[1], reverse=True)[:selec2]
    top_names = top_names1 + top_names2
    # top_names = ['layer2.0.conv1.weight', 'layer3.0.conv1.weight', 'layer3.0.conv2.weight', 'layer4.0.shortcut.0.weight']
    return [key for key, value in top_names]

def pro_matrix(para, rank, gpu):
    device = torch.device(gpu)
    para = para.to(device)
    rank = [rank, rank, rank, rank]
    para_tensor = tl.tensor(para.cpu().numpy())  # 随机生成四维张量
    # 进行 Tucker 分解
    tensor_shape = list(para_tensor.shape)  # 设置每个维度的秩
    core, factors = tucker(para_tensor, rank=tensor_shape)
    factors_first = [f[:, :rank[index]] for index, f in enumerate(factors)]
    # factors_last = [f[:, rank[index]:] for index, f in enumerate(factors)]

    core_first = core[:rank[0], :rank[1], :rank[2], :rank[3]]
    # core_last = core[rank[0]:, rank[1]:, rank[2]:, rank[3]:]

    first_para = tenalg.multi_mode_dot(core_first, factors_first)
    first_para = torch.tensor(first_para).to(gpu)
    last_para = para - first_para
    return [first_para, last_para]

def pro_tensor(para, rank, gpu, ifNullSpace=False):
    # 将参数移到指定的GPU设备
    device = torch.device(gpu)
    para = para.to(device)

    # 执行 SVD
    U, S, Vh = torch.linalg.svd(para, full_matrices=False)

    if not ifNullSpace:
        # 选择前rank个主成分（重要成分）
        U_first = U[:, :rank]
        S_first = torch.diag(S[:rank])
        Vh_first = Vh[:rank, :]

        # 选择后rank个主成分（不重要成分）
        U_last = U[:, rank:]
        S_last = torch.diag(S[rank:])
        Vh_last = Vh[rank:, :]

        # 通过 U_first, S_first, Vh_first 近似 first_grad
        first_para = torch.matmul(U_first, torch.matmul(S_first, Vh_first))
        # 通过 U_last, S_last, Vh_last 近似 last_grad
        last_para = torch.matmul(U_last, torch.matmul(S_last, Vh_last))

        return [first_para, last_para]
    else:
        # 移除对应非零特征值的特征向量
        threshold = 1e-6
        small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
        zero_space_basis = U[:, small_singular_indices]

        # 构造零空间投影矩阵
        P = torch.mm(zero_space_basis, zero_space_basis.t())
        return P



def get_rank(para_dict, rank, name_list, gpu):
    first = {}
    last = {}
    for _, para in para_dict.items():
        original_shape = para.shape
        if _ in name_list:
            # if len(para.shape) > 2:
            #     cell = pro_matrix(para, rank, gpu)  # f1*f2*f3*core = grad
            # elif len(para.shape) == 2:
            #     cell = pro_tensor(para, rank, gpu, ifNullSpace=False)  # U*S*V = grad
            # else:
            #     cell = [0, para]
            if len(para.shape) > 2:
                para = shape_restruct(para) #四维变二维
            if len(para.shape) == 2:
                cell = pro_tensor(para, rank, gpu, ifNullSpace=False)  # U*S*V = grad
            else:
                cell = [0, para]
        else:
            cell = [0, para]
        if not isinstance(cell[0], int):
            cell[0] = shape_restore(cell[0], original_shape)
            cell[1] = shape_restore(cell[1], original_shape)
        first[_] = cell[0]
        last[_] = cell[1]
    return [first,last]

def get_rank_first(para_dict, rank, name_list, gpu):
    first = {}
    last = {}
    for _, para in para_dict.items():
        if _ in name_list:
            if len(para.shape) > 2:
                cell = pro_matrix(para, rank, gpu)  # f1*f2*f3*core = grad
            elif len(para.shape) == 2:
                cell = pro_tensor(para, rank, gpu)  # U*S*V = grad
            else:
                cell = [para, 0]
        else:
            cell = [para, 0]
        first[_] = cell[0]
        last[_] = cell[1]
    return [first,last]

#
# def parameter_aligned(first_paras, last_paras, global_paras):
#     cell = {}
#     for name, first_para in first_paras.items():
#         if not isinstance(first_para, int):
#             global_para = global_paras[name]
#             # diff = torch.abs(first_paras - global_para)
#             diff = (first_para - global_para) ** 2
#             mean_diffs = torch.mean(diff)
#             # 计算对齐程度的权重，diffs 越大，weight 越大
#             align_weight = torch.clamp(diff / (mean_diffs * 2), 0, 1)
#
#             # 进行靠拢计算
#             adjusted_para = first_para * (1 - align_weight) + global_para * align_weight
#
#             first_paras[name] = adjusted_para
#
#         cell[name] = first_paras[name] + last_paras[name]
#     return cell


def parameter_proportion(first_paras, last_paras, global_paras):
    cell = {}

    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            global_para = global_paras[name]
            diffs = (first_paras[name] - global_paras[name]) ** 2
            diffs = diffs.float()
            align_weight = torch.softmax(-diffs, dim=0)

            # align_weight = align_weights[i]  # 获取对应的 align_weight
            adjusted_para = first_para * (1 - align_weight) + global_para * align_weight

            first_paras[name] = adjusted_para

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_mse(first_paras, last_paras, global_paras, clean_paras):
    pass

def parameter_replace(first_paras, last_paras, global_paras, clean_paras):
    cell = {}

    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            # 计算 first_para 的零空间（使用 SVD 分解）
            original_shape = first_para.shape
            bad_para = shape_restruct(first_para)
            U, S, Vh = torch.linalg.svd(bad_para, full_matrices=True)

            # 设定一个小的阈值，识别接近 0 的奇异值
            null_indices = (S < 1e-6).nonzero(as_tuple=True)[0]  # 找出接近 0 的索引

            if null_indices.nelement() == 0:
                continue
            else:
                # 取出对应 Vh 的行，形成 null_space
                null_space = Vh[null_indices, :]  # 注意是索引行，取出的是 (k, m)
                # 计算目标：(global + clean) / 2
                target = (global_paras[name] + clean_paras[name]) / 2
                target_matrix = shape_restruct(target)
                projected_target = target_matrix @ null_space.T @ null_space
                target = shape_restore(projected_target, original_shape)

                first_paras[name] = target

        cell[name] = first_paras[name] + last_paras[name]

    return cell

# def parameter_replace(first_paras, last_paras, global_paras):
#     cell = {}
#     for i, (name, first_para) in enumerate(first_paras.items()):
#         if not isinstance(first_para, int):
#             cell[name] = global_paras[name]
#         else:
#             cell[name] = first_paras[name] + last_paras[name]
#     return cell

def shape_restruct(param):
    if len(param.shape) > 2:
        return param.reshape(param.shape[0] * param.shape[2], param.shape[1] * param.shape[3])
    else:
        return param


def shape_restore(param, original_shape):
    if len(original_shape) > 2:
        return param.reshape(original_shape)
    else:
        return param


def parameter_alphaedit(first_paras, last_paras, global_paras, clean_paras, lamda_reg, beta_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 注入全局知识和本地干净知识
            delta_tg = compute_perturbation(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation(bad_para, clean_para, beta_reg)
            delta = (delta_tc + delta_tg) / 2

            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_NoNullSpace(first_paras, last_paras, global_paras, clean_paras, lamda_reg, beta_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 注入全局知识和本地干净知识
            delta_tg = compute_perturbation_NoNullSpace(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation_NoNullSpace(bad_para, clean_para, beta_reg)
            delta = (delta_tc + delta_tg) / 2

            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_NoGlobal(first_paras, last_paras, global_paras, clean_paras, lamda_reg, beta_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 仅注入本地干净知识
            # delta_tg = compute_perturbation_NoNullSpace(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation(bad_para, clean_para, beta_reg)
            delta = delta_tc

            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_NoClean(first_paras, last_paras, global_paras, clean_paras, lamda_reg, beta_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 仅注入本地干净知识
            # delta_tg = compute_perturbation_NoNullSpace(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation(bad_para, global_para, lamda_reg)
            delta = delta_tc

            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_badspplus(first_paras, last_paras, benign_paras, lamda_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            benign_para = shape_restruct(benign_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 注入良性聚合知识（零空间约束）
            delta = compute_perturbation(bad_para, benign_para, lamda_reg)
            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_badspPwc(first_paras, last_paras, benign_paras, clean_paras, lamda_reg, beta_reg, alpha=0.5):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            benign_para = shape_restruct(benign_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            original_shape = first_para.shape  # 记录原始形状
            # 同时注入良性聚合知识与本地干净知识（零空间约束）
            delta_benign = compute_perturbation(bad_para, benign_para, lamda_reg)
            delta_clean = compute_perturbation(bad_para, clean_para, beta_reg)
            delta = alpha * delta_benign + (1.0 - alpha) * delta_clean
            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_aescale(first_paras, last_paras, global_paras, clean_paras, lamda_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            global_para = (bad_para * global_para) / (first_paras[name] + last_paras[name])
            clean_para = (bad_para * clean_para) / (first_paras[name] + last_paras[name])
            original_shape = first_para.shape  # 记录原始形状

            delta_tg = compute_perturbation(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation(bad_para, clean_para, lamda_reg)
            delta = (delta_tc + delta_tg) / 2

            delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

def parameter_aesvd(first_paras, last_paras, global_paras, clean_paras, lamda_reg):
    cell = {}
    # 遍历参数进行调整
    for i, (name, first_para) in enumerate(first_paras.items()):
        if not isinstance(first_para, int):
            bad_para = shape_restruct(first_para)
            global_para = shape_restruct(global_paras[name])
            clean_para = shape_restruct(clean_paras[name])
            global_para = pro_tensor(global_para, 2, global_para.device, ifNullSpace=False)[0]
            clean_para = pro_tensor(clean_para, 2, clean_para.device, ifNullSpace=False)[0]
            original_shape = first_para.shape  # 记录原始形状

            delta_tg = compute_perturbation(bad_para, global_para, lamda_reg)
            delta_tc = compute_perturbation(bad_para, clean_para, lamda_reg)
            delta = (delta_tc + delta_tg) / 2

            if len(first_para.shape) == 4:
                # 恢复 delta 形状
                delta = shape_restore(delta, original_shape)

            first_paras[name] += delta  # 确保形状匹配

        cell[name] = first_paras[name] + last_paras[name]

    return cell

# def parameter_aligned(first_paras, last_paras, global_paras):
#     cell = {}
#     for name, first_para in first_paras.items():
#         if not isinstance(first_para, int):
#             global_para = global_paras[name]
#             diff =
#             square = (first_para - global_para) ** 2
#             # Step 1: 计算每个参数的 mse_para（归一化的均方误差）
#             mse_para = square / torch.sum(square)
#
#             # Step 2: 计算 mse_para 的均值
#             mean_mse = torch.mean(mse_para)
#
#             # Step 3: 生成放大或缩小因子
#             # 如果 mse_para 大于 mean_mse，则放大，否则缩小
#             scale_factor = torch.exp((mean_mse - mse_para)**3)
#
#             # Step 4: 应用 scale_factor 到 first_para
#             scaled_first_para = first_para * scale_factor
#
#             # 更新 first_paras 中的参数
#             first_paras[name] = scaled_first_para
#         cell[name] = first_paras[name] + last_paras[name]
#     return cell

# def parameter_replace(first_paras, last_paras, global_paras):
#     cell = {}
#     for i, (name, first_para) in enumerate(first_paras.items()):
#         if not isinstance(first_para, int):
#             cell[name] = global_paras[name]
#         else:
#             cell[name] = first_paras[name] + last_paras[name]
#     return cell



def save_heatmap(tensor, title, save_path):
    """Function to save a heatmap from a tensor."""
    if len(tensor.shape) == 4:
        # If the tensor is 4D, take the first channel
        tensor = tensor[0, 0, :, :].cpu().detach().numpy()
    elif len(tensor.shape) == 2:
        tensor = tensor.cpu().detach().numpy()
    else:
        raise ValueError("Tensor shape not supported for heatmap visualization.")

    plt.figure(figsize=(6, 5))
    sns.heatmap(tensor, cmap='viridis')
    plt.title(title)
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def get_euc_diff(first, local_para_dict, clean_para_dict, global_para_dict, layer_name):
    """Calculate Euclidean distance differences."""
    diff_dict = {}
    for name, param in first.items():
        if name == layer_name:
            diff_dict['bad_diff'] = torch.norm(param - local_para_dict[name]).item()
            diff_dict['heter_diff'] = torch.norm(param - clean_para_dict[name]).item()
            diff_dict['global_diff'] = torch.norm(param - global_para_dict[name]).item()
    return diff_dict

def get_cos_diff(first, local_para_dict, clean_para_dict, global_para_dict, layer_name):
    """Calculate Cosine similarity differences."""
    diff_dict = {}
    cos = torch.nn.functional.cosine_similarity
    for name, param in first.items():
        if name == layer_name:
            local_para = local_para_dict[name]
            clean_para = clean_para_dict[name]
            global_para = global_para_dict[name]
            diff_dict['bad_diff'] = cos(param.flatten().unsqueeze(0), local_para.flatten().unsqueeze(0)).item()
            diff_dict['heter_diff'] = cos(param.flatten().unsqueeze(0), clean_para.flatten().unsqueeze(0)).item()
            diff_dict['global_diff'] = cos(param.flatten().unsqueeze(0), global_para.flatten().unsqueeze(0)).item()
    return diff_dict

def get_wass_diff(first, local_para_dict, clean_para_dict, global_para_dict, layer_name):
    """Calculate Wasserstein distance differences."""
    from scipy.stats import wasserstein_distance
    diff_dict = {}
    for name, param in first.items():
        if name == layer_name:
            diff_dict['bad_diff'] = wasserstein_distance(param.flatten().cpu().detach().numpy(), local_para_dict[name].flatten().cpu().detach().numpy())
            diff_dict['heter_diff'] = wasserstein_distance(param.flatten().cpu().detach().numpy(), clean_para_dict[name].flatten().cpu().detach().numpy())
            diff_dict['global_diff'] = wasserstein_distance(param.flatten().cpu().detach().numpy(), global_para_dict[name].flatten().cpu().detach().numpy())
    return diff_dict

#
# def compute_projection_matrix(W):
#     """
#     计算给定矩阵 W 的零空间投影矩阵 P
#     """
#     # 计算 W * W^T 的奇异值分解
#     WWT = torch.mm(W, W.t())
#     U, S, Vh = torch.svd(WWT)
#
#     # 移除对应非零特征值的特征向量
#     threshold = 1e-6  # 设置一个阈值来区分零和非零特征值
#     non_zero_indices = torch.where(S > threshold)[0]
#     zero_space_basis = U[:, len(non_zero_indices):]
#
#     # 构造零空间投影矩阵
#     P = torch.mm(zero_space_basis, zero_space_basis.t())
#     return P


def compute_perturbation(W_malicious, W_standard, lambda_reg):
    """
    计算扰动 Delta，使其向全局参数靠拢，同时保持对恶意模型参数的零空间约束
    """
    # 确保所有张量都在相同的设备上（例如 GPU）
    device = W_malicious.device

    # 计算恶意模型参数的零空间投影矩阵 P_m
    P_m = pro_tensor(W_malicious, None, device, ifNullSpace=True)

    # 构造残差
    residual = W_standard - W_malicious

    # 将残差投影到恶意模型参数的零空间上
    Delta_Pm = torch.mm(P_m, residual)

    # 添加正则化项
    H = torch.mm(P_m, torch.mm(W_malicious, W_malicious.t())) + lambda_reg * torch.eye(W_malicious.shape[0],
                                                                                       device=device)

    # 使用 torch.linalg.solve 求解最终扰动
    # 注意：需要转置 residual 和调整维度以匹配 solve 的输入要求
    resid = residual.unsqueeze(-1)  # 调整形状以适应 solve 输入
    Delta_final = torch.linalg.solve(
        H,
        torch.mm(P_m, residual)
    ).squeeze(-1)  # 解决方案是一个列向量，需要去除多余的维度

    return Delta_final

def compute_perturbation_NoNullSpace(W_malicious, W_standard, lambda_reg):
    """
    计算扰动 Delta，使其向全局参数靠拢，同时保持对恶意模型参数的零空间约束
    """
    # 确保所有张量都在相同的设备上（例如 GPU）
    device = W_malicious.device

    # 无零空间
    P_m = torch.ones(W_malicious.size(0), W_malicious.size(0), device=device)

    # 构造残差
    residual = W_standard - W_malicious

    # 将残差投影到恶意模型参数的零空间上
    Delta_Pm = torch.mm(P_m, residual)

    # 添加正则化项
    H = torch.mm(P_m, torch.mm(W_malicious, W_malicious.t())) + lambda_reg * torch.eye(W_malicious.shape[0],
                                                                                       device=device)

    # 使用 torch.linalg.solve 求解最终扰动
    # 注意：需要转置 residual 和调整维度以匹配 solve 的输入要求
    resid = residual.unsqueeze(-1)  # 调整形状以适应 solve 输入
    Delta_final = torch.linalg.solve(
        H,
        torch.mm(P_m, residual)
    ).squeeze(-1)  # 解决方案是一个列向量，需要去除多余的维度

    return Delta_final
