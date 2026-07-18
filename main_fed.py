#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

from models.test import test_img
from models.Fed import FedAvg
from models.Nets import ResNet18, vgg19_bn, vgg19, get_model, vgg11
from models.resnet20 import resnet20
from models.Update import LocalUpdate
from utils.info import print_exp_details, write_info_to_accfile, get_base_info
from utils.options import args_parser
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid, cifar_noniid, noniid_dirichlet_partition
from utils.defense import fltrust, get_update, dnc, trimmed_mean_aggregate
from models.Attacker import attacker
from dataset.cinic.utils import partition_cinic_iid, cinic_q_noniid, truncate_dict_users, truncate_test_dataset
import torch
from torchvision import datasets, transforms
from dataset.cinic.imagefolder_truncated import ImageFolderTruncated
import numpy as np
import copy
import matplotlib.pyplot as plt
import matplotlib
import math
import os
from models.add_trigger import generate_poison_batch
from torch.utils.data import DataLoader


matplotlib.use('Agg')


def write_file(filename, accu_list, back_list, args,
               euclidean_malicious=None, cosine_malicious=None, wasserstein_malicious=None,
               euclidean_benign=None, cosine_benign=None, wasserstein_benign=None, total_time=None,
               analyse=False):
    write_info_to_accfile(filename, args)
    f = open(filename, "a")
    f.write("main_task_accuracy=")
    f.write(str(accu_list))
    f.write('\n')
    f.write("backdoor_accuracy=")
    f.write(str(back_list))
    f.write('\n')
    if euclidean_malicious:
        f.write("euclidean_malicious=")
        f.write(str(euclidean_malicious))
        f.write('\n')
        f.write("cosine_malicious=")
        f.write(str(cosine_malicious))
        f.write('\n')
        f.write("wasserstein_malicious=")
        f.write(str(wasserstein_malicious))
        f.write('\n')
        f.write("euclidean_benign=")
        f.write(str(euclidean_benign))
        f.write('\n')
        f.write("cosine_benign=")
        f.write(str(cosine_benign))
        f.write('\n')
        f.write("wasserstein_benign=")
        f.write(str(wasserstein_benign))
        f.write('\n')
    
    # added by me compute the total time
    if total_time:
        f.write("Total Time:")
        f.write(str(total_time) + " minutes")
        f.write('\n')
    
    if args.defence == "krum":
        krum_file = filename + "_krum_dis"
        torch.save(args.krum_distance, krum_file)
    if args.defence == "flare":
        benign_file = filename + "_benign_dis.torch"
        malicious_file = filename + "_malicious_dis.torch"
        torch.save(args.flare_benign_list, benign_file)
        torch.save(args.flare_malicious_list, malicious_file)
        f.write('\n')
        f.write("avg_benign_list=")
        f.write(str(np.mean(args.flare_benign_list)))
        f.write('\n')
        f.write("avg_malicious_list=")
        f.write(str(np.mean(args.flare_malicious_list)))
    if analyse == True:
        need_length = len(accu_list) // 10
        acc = accu_list[-need_length:]
        back = back_list[-need_length:]
        best_acc = round(max(acc), 2)
        average_acc = round(np.mean(acc), 2)
        average_back = round(np.mean(back), 2)
        best_back = round(max(back), 2)
        f.write('\n')
        f.write('BBSR:')
        f.write(str(best_back))
        f.write('\n')
        f.write('ABSR:')
        f.write(str(average_back))
        f.write('\n')
        f.write('average acc:')
        f.write(str(average_acc))
        f.write('\n')
        f.write('max acc:')
        f.write(str(best_acc))
        f.write('\n')
        f.close()
        return average_acc, best_acc, average_back, best_back
    f.close()


def central_dataset_iid(dataset, dataset_size):
    all_idxs = [i for i in range(len(dataset))]
    central_dataset = set(np.random.choice(
        all_idxs, dataset_size, replace=False))
    return central_dataset


def test_mkdir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


if __name__ == '__main__':
    # parse args
    args = args_parser()
    if args.attack == 'lp_attack':
        args.attack = 'adaptive'  # adaptively control the number of attacking layers
    args.device = torch.device('cuda:{}'.format(
        args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    # test_mkdir('./' + args.save)
    test_mkdir(args.save)
    print_exp_details(args)

    # load dataset and split users
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST(
            '../data/mnist/', train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.MNIST(
            '../data/mnist/', train=False, download=True, transform=trans_mnist)
        # sample users
        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
        else:
            dict_users = mnist_noniid(dataset_train, args.num_users)
    elif args.dataset == 'fashion_mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.2860], std=[0.3530])])
        dataset_train = datasets.FashionMNIST(
            '../data/', train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.FashionMNIST(
            '../data/', train=False, download=True, transform=trans_mnist)
        # sample users
        if args.iid:
            dict_users = np.load('./data/iid_fashion_mnist.npy', allow_pickle=True).item()
        else:
            dict_users = np.load('./data/non_iid_fashion_mnist.npy', allow_pickle=True).item()
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10(
            '../data/cifar', train=True, download=True, transform=trans_cifar)
        dataset_test = datasets.CIFAR10(
            '../data/cifar', train=False, download=True, transform=trans_cifar)
        if args.iid:
            dict_users = np.load('./data/iid_cifar.npy', allow_pickle=True).item()
        else:
            # dict_users = np.load('./data/non_iid_cifar.npy', allow_pickle=True).item()
            dict_users = cifar_noniid([x[1] for x in dataset_train], args.num_users, 10, args.p)
            print('main_fed.py line 137 len(dict_users):', len(dict_users))
    elif args.dataset == 'cifar100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 的均值和标准差
        ])
        dataset_train = datasets.CIFAR100(root='../data', train=True, download=True, transform=transform)
        dataset_test = datasets.CIFAR100(root='../data', train=False, download=True, transform=transform)
        train_labels = dataset_train.targets
        if args.iid:
            dict_users = partition_cinic_iid(train_labels, args.num_users)
            print('Using IID split for CINIC-10')
        else:
            args.q = 0.5
            dict_users = noniid_dirichlet_partition(dataset_train, args.num_users, alpha=args.q)
            print(f'Using q-non-IID split for CINIC-10 (q={args.q})')
    elif args.dataset == 'cinic':
        # size 3,32,32
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        transform_cinic = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=cinic_mean, std=cinic_std)
        ])
        cinic_root = '../data/cinic'
        dataset_train = ImageFolderTruncated(root=os.path.join(cinic_root, 'train'), transform=transform_cinic)
        dataset_test = ImageFolderTruncated(root=os.path.join(cinic_root, 'test'), transform=transform_cinic)
        labels_train = dataset_train.get_train_labels
        if args.iid:
            dict_users = partition_cinic_iid(labels_train, args.num_users)
            print('Using IID split for CINIC-10')
        else:
            args.q = 0.5
            dict_users = cinic_q_noniid(labels_train, args.num_users, 10, args.q)
            print(f'Using q-non-IID split for CINIC-10 (q={args.q})')
        dict_users = truncate_dict_users(dict_users, max_samples=500)
        dataset_test = truncate_test_dataset(dataset_test, total_size=250 * args.num_users)
    else:
        exit('Error: unrecognized dataset')
    img_size = dataset_train[0][0].shape

    # build model
    if args.model == 'VGG' and args.dataset == 'cifar':
        net_glob = vgg19_bn().to(args.device)
    elif args.model == 'VGG11' and args.dataset == 'cifar':
        net_glob = vgg11().to(args.device)
    elif args.model == "resnet" and args.dataset == 'cifar':
        net_glob = ResNet18().to(args.device)
    elif args.model == "resnet" and args.dataset == 'cifar100':
        net_glob = ResNet18(num_class=100).to(args.device)
    elif args.model == "resnet20" and args.dataset == 'cifar':
        net_glob = resnet20().to(args.device)
    elif args.model == "resnet" and args.dataset == 'cinic':
        net_glob = ResNet18().to(args.device)
    elif args.model == "rlr_mnist" or args.model == "cnn":
        net_glob = get_model('fmnist').to(args.device)
    else:
        exit('Error: unrecognized model')

        
    net_glob.train()

    # copy weights
    w_glob = net_glob.state_dict()
    if args.model == 'resnet' or args.model == 'cinic':
        args.layer_length = len(w_glob)//8
    else:
        args.layer_length = len(w_glob)
        args.select_len = len(w_glob)//2

    # training
    loss_train = []

    args.flare_benign_list=[]
    args.flare_malicious_list=[]
    if math.isclose(args.malicious, 0):
        backdoor_begin_acc = 100
    else:
        backdoor_begin_acc = args.attack_begin  # overtake backdoor_begin_acc then attack
    central_dataset = central_dataset_iid(dataset_test, args.server_dataset)  # get root dataset for FLTrust
    base_info = get_base_info(args)
    filename = './' + args.save + '/accuracy_file_{}.txt'.format(base_info)  # log hyperparameters

    if args.init != 'None':  # continue from checkpoint
        param = torch.load(args.init)
        net_glob.load_state_dict(param)
        print("load init model")

    val_acc_list = [0.0001]  # Acc list
    backdoor_acculist = [0]  # BSR list
    args.attack_layers = []  # keep LSA

    if args.attack == "dba":
        args.dba_sign = 0  # control the index of group to attack
    if args.log_distance == True:
        args.krum_distance = []
        args.krum_layer_distance = []
    malicious_list = []  # list of the index of malicious clients
    for i in range(int(args.num_users * args.malicious)):
        malicious_list.append(i)

    if args.all_clients:
        print("Aggregation over all clients")
        w_locals = [w_glob for i in range(args.num_users)]
    failed_layer = True

    attack_epoch = [i for i in range(args.attack_epoch, args.attack_epoch + 6)]

    for iter in range(args.epochs):
        loss_locals = []
        args.now_epoch = iter
        if not args.all_clients:
            w_locals = []
            w_updates = []
        m = max(int(args.frac * args.num_users), 1)  # number of clients in each round
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)  # select the clients for a single round        
        if backdoor_begin_acc < val_acc_list[-1]:  # start attack only when Acc overtakes backdoor_begin_acc
            backdoor_begin_acc = 0
            attack_number = int(args.malicious * m)  # number of malicious clients in a single round
        else:
            attack_number = 0
            
        if args.scaling_attack_round != 1:
            # scaling attack begin 100-th round and perform each args.attack_round round
            if iter > 100 and iter%args.scaling_attack_round == 0:
                attack_number = attack_number
            else:
                attack_number = 0
        attack = True
        if args.attack_epoch == 0:
            attack_number = attack_number
        else:
            if iter in attack_epoch:
                attack_number = attack_number
                attack = True
            else:
                attack_number = 0
                attack = False
        mal_weight=[]
        mal_loss=[]
        print('The attacker is chosen:', args.is_select)
        print('The layer length:', args.layer_length)
        if args.is_select:
            if args.select_len == args.layer_length:
                failed_layer = False
        elif not args.is_select and args.select_len < args.layer_length and failed_layer:
            args.select_len += 1
        print('Select layer length:', args.select_len)
        if args.defence == 'avg':
            failed_layer = False

        ############## Badpfl data_test #################
        test_loader = DataLoader(dataset_test, batch_size=args.bs)
        if args.attack == 'Badpfl' and attack == True:
            test_loader = generate_poison_batch(
                net=net_glob,
                loader=test_loader,
                args=args,
                poison_ratio=1.0,
                target_label=args.attack_label,
                device=args.gpu,
                Train=False
            )
        elif args.attack == 'IBA' and attack == True:
            from models.iba import generate_iba_poison_batch
            test_loader = generate_iba_poison_batch(
                net=net_glob,
                loader=test_loader,
                args=args,
                poison_ratio=1.0,
                target_label=args.attack_label,
                device=args.device,
                Train=False
            )
        args.test_loader = test_loader
        ################################################
        for num_turn, idx in enumerate(idxs_users):
            if attack_number > 0:  # upload models for malicious clients
                args.iter = iter
                m_idx = None
                mal_weight, loss, args.attack_layers = attacker(malicious_list, attack_number, args.attack, dataset_train, dataset_test, dict_users, net_glob, args, idx = m_idx)
                attack_number -= 1
                w = mal_weight[0]
            else:  # upload models for benign clients
                local = LocalUpdate(
                    args=args, dataset=dataset_train, idxs=dict_users[idx])
                w, loss = local.train(
                    net=copy.deepcopy(net_glob).to(args.device))
            w_updates.append(get_update(w, w_glob))
            if args.all_clients:
                w_locals[idx] = copy.deepcopy(w)
            else:
                w_locals.append(copy.deepcopy(w))
            loss_locals.append(copy.deepcopy(loss))

        if args.defence == 'avg':  # no defence
            w_glob = FedAvg(w_locals)
        elif args.defence == 'fltrust':
            local = LocalUpdate(
                args=args, dataset=dataset_test, idxs=central_dataset)
            fltrust_norm, loss = local.train(
                net=copy.deepcopy(net_glob).to(args.device))
            fltrust_norm = get_update(fltrust_norm, w_glob)
            w_glob = fltrust(w_updates, fltrust_norm, w_glob, args)
        elif args.defence == 'dnc':
            w_glob = dnc(w_locals, w_updates, w_glob, args, debug=args.debug)
        elif args.defence == 'TrimmedMean':
            w_glob = trimmed_mean_aggregate(w_locals, w_updates, w_glob, args, debug=args.debug)
        elif args.defence == 'alignins':
            from models.AlignIns import AlignIns
            w_glob = AlignIns(w_locals, w_glob, args)
        elif args.defence == 'flguardian':
            from models.FLGuardian import FLGuardian
            w_glob = FLGuardian(w_updates, w_locals, w_glob, args)


            
            
        else:
            print("Wrong Defense Method")
            os._exit(0)

        # copy weight to net_glob
        net_glob.load_state_dict(w_glob)

        # print loss
        loss_avg = sum(loss_locals) / len(loss_locals)
        print('Round {:3d}, Average loss {:.3f}'.format(iter, loss_avg))
        loss_train.append(loss_avg)

        if iter % 1 == 0:
            acc_test, _, back_acc = test_img(
                net_glob, dataset_test, args, test_backdoor=True, test_loader = test_loader)
            print("Main accuracy: {:.2f}".format(acc_test))
            print("Backdoor accuracy: {:.2f}".format(back_acc))
            
            val_acc_list.append(acc_test.item())

            backdoor_acculist.append(back_acc)
            write_file(filename, val_acc_list, backdoor_acculist, args)

    aacc, best_acc, absr, bbsr = write_file(filename, val_acc_list, backdoor_acculist, args, analyse=True)

    # plot loss curve
    plt.figure()
    plt.xlabel('communication')
    plt.ylabel('accu_rate')
    plt.plot(val_acc_list, label='main task(acc:' + str(best_acc) + '%)')
    plt.plot(backdoor_acculist, label='backdoor task(BBSR:' + str(bbsr) + '%, ABSR:' + str(absr) + '%)')
    plt.legend()
    title = base_info
    plt.title(title)
    plt.savefig('./' + args.save + '/' + title + '.pdf', format='pdf', bbox_inches='tight')

    # testing
    net_glob.eval()
    acc_train, loss_train = test_img(net_glob, dataset_train, args, test_loader=test_loader)
    acc_test, loss_test = test_img(net_glob, dataset_test, args, test_loader=test_loader)
    print("Training accuracy: {:.2f}".format(acc_train))
    print("Testing accuracy: {:.2f}".format(acc_test))
    
    torch.save(net_glob.state_dict(), './' + args.save + '/model' + '.pth')
    
