#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

from tkinter.messagebox import NO
import torch
from torch import nn, autograd
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random
from sklearn import metrics
import copy
import math
from skimage import io
import time
import cv2
from skimage import img_as_ubyte
import heapq
import os
# print(os.getcwd())
from models.AttackerUtils import get_attack_layers_no_acc, get_malicious_info, get_malicious_info_local
from models.AttackerUtils import diff_top_name, get_rank, save_heatmap, get_cos_diff, get_euc_diff, get_wass_diff, get_rank_first
from models.AttackerUtils import parameter_alphaedit, parameter_mse, parameter_proportion, parameter_aescale, parameter_aesvd, parameter_replace, parameter_NoNullSpace, parameter_NoGlobal, parameter_badspplus, parameter_badspPwc
from models.AttackerUtils import parameter_replace
from models.add_trigger import add_trigger, generate_poison_batch
from models.Nets import NarrowResNet18
from models.subnetutils import replace_Conv2d, replace_Linear, replace_BatchNorm2d
from models.iba import generate_iba_poison_batch



class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


class LocalMaliciousUpdate(object):
    def __init__(self, args, dataset=None, idxs=None, attack=None, order=None, malicious_list=None, dataset_test=None, net_glob = None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.selected_clients = []
        self.net_glob = net_glob
        self.ldr_train = DataLoader(DatasetSplit(
            dataset, idxs), batch_size=self.args.local_bs, shuffle=True)
        if args.local_dataset == 1:
            self.args.data = DatasetSplit(dataset, idxs)
        
        # backdoor task is changing label from attack_goal to attack_label
        self.attack_label = args.attack_label
        self.attack_goal = args.attack_goal
        self.BM = args.BM
        
        self.model = args.model
        self.poison_frac = args.poison_frac
        if attack is None:
            self.attack = args.attack
        else:
            self.attack = attack

        self.trigger = args.trigger
        self.triggerX = args.triggerX
        self.triggerY = args.triggerY
        self.watermark = None
        self.apple = None
        self.dataset = args.dataset
        self.args.save_img = self.save_img
        if self.attack == 'dba':
            self.args.dba_class = int(order % 4)
        elif self.attack == 'get_weight':
            self.idxs = list(idxs)

        if malicious_list is not None:
            self.malicious_list = malicious_list
        if dataset is not None:
            self.dataset_train = dataset
        if dataset_test is not None:
            self.dataset_test = dataset_test
        if args.attack == 'Badpfl':
            self.Badpfl_trigger(net_glob, self.ldr_train, self.args)
        if args.attack == 'IBA':
            self.IBA_trigger(net_glob, self.ldr_train, self.args)

        ## BadSP
        self.first = None
        self.last = None
        self.rank = self.args.rank
        self.select_len =self.args.select_len
        self.start_ep = self.args.start_ep

            
    def add_trigger(self, image):
        return add_trigger(self.args, image)

    def Badpfl_trigger(self, net, local_train_loader, args):
        self.ldr_train = generate_poison_batch(
            net=net,
            loader = local_train_loader,
            args = args,
            poison_ratio=args.poison_frac,
            target_label=args.attack_label,
            device=args.gpu
        )
        
    def IBA_trigger(self, net, local_train_loader, args):
        self.ldr_train = generate_iba_poison_batch(
            net=net,
            loader=local_train_loader,
            args=args,
            poison_ratio=args.poison_frac,
            target_label=args.attack_label,
            device=args.device,
            Train=True
        )
    
            
    def trigger_data(self, images, labels):
        #  attack_goal == -1 means attack all label to attack_label
        if self.attack_goal == -1:
            if math.isclose(self.poison_frac, 1):  # 100% copy poison data
                bad_data, bad_label = copy.deepcopy(
                        images), copy.deepcopy(labels)
                for xx in range(len(bad_data)):
                    bad_label[xx] = self.attack_label
                    # bad_data[xx][:, 0:5, 0:5] = torch.max(images[xx])
                    bad_data[xx] = self.add_trigger(bad_data[xx])
                images = torch.cat((images, bad_data), dim=0)
                labels = torch.cat((labels, bad_label))
            else:
                for xx in range(len(images)):  # poison_frac% poison data
                    labels[xx] = self.attack_label
                    # images[xx][:, 0:5, 0:5] = torch.max(images[xx])
                    images[xx] = self.add_trigger(images[xx])
                    if xx > len(images) * self.poison_frac:
                        break
        else:  # trigger attack_goal to attack_label
            if math.isclose(self.poison_frac, 1):  # 100% copy poison data
                bad_data, bad_label = copy.deepcopy(
                        images), copy.deepcopy(labels)
                for xx in range(len(bad_data)):
                    if bad_label[xx]!= self.attack_goal:  # no in task
                        continue  # jump
                    bad_label[xx] = self.attack_label
                    bad_data[xx] = self.add_trigger(bad_data[xx])
                    images = torch.cat((images, bad_data[xx].unsqueeze(0)), dim=0)
                    labels = torch.cat((labels, bad_label[xx].unsqueeze(0)))
            else:  # poison_frac% poison data
                # count label == goal label
                num_goal_label = len(labels[labels==self.attack_goal])
                counter = 0
                for xx in range(len(images)):
                    if labels[xx] != 0:
                        continue
                    labels[xx] = self.attack_label
                    # images[xx][:, 0:5, 0:5] = torch.max(images[xx])
                    images[xx] = self.add_trigger(images[xx])
                    counter += 1
                    if counter > num_goal_label * self.poison_frac:
                        break
        return images, labels
        
    def train(self, net, test_img = None):
        if self.attack == 'badnet':
            return self.train_malicious_badnet(net)
        elif self.attack == 'AFA':
            return self.train_malicious_flipupdate(net)
        elif self.attack == 'LFA':
            return self.train_malicious_LFA(net)
        elif self.attack == 'dba':
            return self.train_malicious_dba(net)
        elif self.attack == "LPA":
            return self.train_malicious_LPA(net)
        elif self.attack == "adaptive":
            return self.train_malicious_adaptive(net)
        elif self.attack == "adaptive_local":
            return self.train_malicious_adaptive_local(net)
        elif self.attack == 'subnet':
            return self.train_malicious_subnet(net)
        elif self.attack == 'daa':
            return self.distance_awareness_attack(net)
        elif self.attack == 'daa2':
            # 1. train a benign model
            # 2. regularize on benign model to train malicious model
            # 3. main task loss should be the same as benign model
            # return self.distance_awareness_attack2(net)
            return self.distance_awareness_attack2(net)
        elif self.attack == 'scaling':
            return self.train_scaling_attack(net)
        elif self.attack == 'BadSP' or self.attack == 'dba_BM' or self.BM == True:
            ## added by me:
            ## to test plus Batman
            ## for dba use --attack dba_BM --BM Flase
            ## for Badpfl use --attack Badpf --BM True
            return self.train_malicious_BadSP(net)
        elif self.attack == 'BadSPPlus':
            return self.train_malicious_BadSPPlus(net)
        elif self.attack == 'BadSPPwC':
            return self.train_malicious_BadSPPwC(net)
        elif self.attack == 'NoRank':
            return self.train_malicious_NoBadSP(net)
        elif self.attack == 'NoLast':
            return self.train_malicious_NoLast(net)
        elif self.attack == 'BadonlyFirst':
            return self.train_malicious_BadonlyFirst(net)
        elif self.attack == 'NoMK':
            return self.train_malicious_NoMK(net)
        elif self.attack == 'Badpfl' and self.BM != True:
            return  self.train_benign(net)
        elif self.attack == 'IBA':
            return self.train_malicious_iba(net)
        elif self.attack == 'neurotoxin':
            return self.train_malicious_neurotoxin(net)
        elif self.attack == 'coBM':
            return self.train_malicious_coBM(net, args=self.args)
        else:
            print("Error Attack Method")
            os._exit(0)
            
    def train_scaling_attack(self, net, test_img=None, dataset_test=None, args=None):
        global_model = copy.deepcopy(net.state_dict())
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        scaling_param = {}
        for key, val in net.state_dict().items():
            if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[-1] == 'running_var':
                scaling_param[key] = val
            else:
                scaling_param[key] = self.args.scaling_param*(val-global_model[key]) + global_model[key]
        return scaling_param, sum(epoch_loss) / len(epoch_loss)
    
    def train_malicious_flipupdate(self, net, test_img=None, dataset_test=None, args=None):
        global_net_dict = copy.deepcopy(net.state_dict())
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []

        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        attack_weight = {}
        for key, var in net.state_dict().items():
            attack_weight[key] = 2*global_net_dict[key] - var

        return attack_weight, sum(epoch_loss) / len(epoch_loss)
    
    def regularization_loss(self, model1, model2):
        loss = 0
        for param1, param2 in zip(model1.parameters(), model2.parameters()):
            loss += torch.mean(torch.pow(param1 - param2, 2))
        return loss
        
    
    def distance_awareness_attack(self, net, test_img=None, dataset_test=None, args=None):
        # regularize distance and make it similar to the global model in the previous round
        previous_global_model = copy.deepcopy(net)
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = (1-self.args.beta) * self.loss_func(log_probs, labels) + self.args.beta * self.regularization_loss(previous_global_model, net)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
            
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
    
    def distance_awareness_attack2(self, net, test_img=None, dataset_test=None, args=None):
        # train a benign model as the reference model
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
            
        # train malicious model under regularization
        malicious_model = copy.deepcopy(net)
        malicious_model.train()
        optimizer = torch.optim.SGD(
            malicious_model.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        print('maliciousupdate.py',self.args.beta)
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                malicious_model.zero_grad()
                log_probs = malicious_model(images)
                loss = (1-self.args.beta) * self.loss_func(log_probs, labels) + self.args.beta * self.regularization_loss(malicious_model, net)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        bad_net_param = malicious_model.state_dict()
        return bad_net_param, sum(epoch_loss) / len(epoch_loss)
    
        
    def subnet_replace_resnet(self, complete_model, narrow_model):
        # Attack
        narrow_model.eval()
        complete_model.eval()

        replace_Conv2d(complete_model.conv1, narrow_model.conv1, disconnect=False)
        replace_BatchNorm2d(complete_model.bn1, narrow_model.bn1)

        layer_id = 0
        for L in [
            (complete_model.layer1, narrow_model.layer1),
            (complete_model.layer2, narrow_model.layer2),
            (complete_model.layer3, narrow_model.layer3),
            (complete_model.layer4, narrow_model.layer4),
        ]:
            layer = L[0]
            adv_layer = L[1]
            layer_id += 1

            for i in range(len(layer)):
                block = layer[i]
                adv_block = adv_layer[i]

                if (
                    i == 0
                ):  # the first block's shortcut may contain **downsample**, needing special treatments!!!
                    if layer_id == 1:  # no downsample
                        vs = last_vs = [0]  # simply choose the 0th channel is ok
                    elif layer_id == 2:  # downsample!
                        vs = [
                            8
                        ]  # due to shortcut padding, the original 0th channel is now 8th
                        last_vs = [0]
                    elif layer_id == 3:  # downsample!
                        vs = [
                            24
                        ]  # due to shortcut padding, the original 8th channel is now 24th
                        last_vs = [8]
                    elif layer_id == 4:
                        vs = [
                            72
                        ]  # due to shortcut padding, the original 24th channel is now 72th
                        last_vs = [24]
                    last_vs = replace_Conv2d(
                        block.conv1, adv_block.conv1, last_vs=last_vs, vs=vs
                    )
                    last_vs = replace_BatchNorm2d(block.bn1, adv_block.bn1, last_vs=last_vs)
                    last_vs = replace_Conv2d(
                        block.conv2, adv_block.conv2, last_vs=last_vs, vs=vs
                    )
                    last_vs = replace_BatchNorm2d(block.bn2, adv_block.bn2, last_vs=last_vs)

                last_vs = replace_Conv2d(
                    block.conv1, adv_block.conv1, last_vs=last_vs, vs=vs
                )
                last_vs = replace_BatchNorm2d(block.bn1, adv_block.bn1, last_vs=last_vs)
                last_vs = replace_Conv2d(
                    block.conv2, adv_block.conv2, last_vs=last_vs, vs=vs
                )
                last_vs = replace_BatchNorm2d(block.bn2, adv_block.bn2, last_vs=last_vs)

        # Last layer replacement would be different
        # Scaling the weights and adjusting the bias would help when the chain isn't good enough
        assert len(last_vs) == 1
        factor = 2.0
        bias = 0.94
        target_class = self.args.attack_label
        complete_model.linear.weight.data[:, last_vs] = 0
        complete_model.linear.weight.data[target_class, last_vs] = factor
        complete_model.linear.bias.data[target_class] = -bias * factor
    
    
    def train_malicious_subnet(self, net, test_img=None, dataset_test=None, args=None, path='/home/Subnet-Replacement-Attack/checkpoints/cifar_10/narrow_resnet18.ckpt'):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []

        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
            
        narrow_model = NarrowResNet18().to(self.args.device)

        narrow_model.load_state_dict(torch.load(path))
        self.subnet_replace_resnet(net, narrow_model)
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
    
    
    
    def train_malicious_LFA(self, net, test_img=None, dataset_test=None, args=None):
        good_param = copy.deepcopy(net.state_dict())
        badnet = copy.deepcopy(net)
        badnet.train()
        # train and update
        optimizer = torch.optim.SGD(
            badnet.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                bad_data, bad_label = copy.deepcopy(
                    images), copy.deepcopy(labels)
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                badnet.zero_grad()
                log_probs = badnet(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        bad_net_param = badnet.state_dict()
        self.malicious_model = copy.deepcopy(badnet)
       
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        self.benign_model = copy.deepcopy(net)
        attack_param = {}
        attack_list = get_attack_layers_no_acc(copy.deepcopy(net.state_dict()), self.args)
        
        for layer in self.args.attack_layers:
            if layer not in attack_list:
                attack_list.append(layer)
        print('attack list:',attack_list)
        for key, var in net.state_dict().items():
            if key in attack_list:
                difference = (bad_net_param[key]-good_param[key])
                attack_param[key] = good_param[key] - difference
            else:
                attack_param[key] = var
        return attack_param, sum(epoch_loss) / len(epoch_loss), attack_list

    
    def train_malicious_LPA(self, net, test_img=None, dataset_test=None, args=None):
        good_param = copy.deepcopy(net.state_dict())
        badnet = copy.deepcopy(net)
        badnet.train()
        # train and update
        optimizer = torch.optim.SGD(
            badnet.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                bad_data, bad_label = copy.deepcopy(
                    images), copy.deepcopy(labels)
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                badnet.zero_grad()
                log_probs = badnet(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        bad_net_param = badnet.state_dict()
        self.malicious_model = copy.deepcopy(badnet)
       
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        self.benign_model = copy.deepcopy(net)
        attack_param = {}
        attack_list = get_attack_layers_no_acc(copy.deepcopy(net.state_dict()), self.args)
        
        print('MaliciousUpdate line451 attack_list:',attack_list)
        for key, var in net.state_dict().items():
            if key in attack_list:
                difference = (bad_net_param[key]-good_param[key])
                x = 1
                attack_param[key] = good_param[key] + x * difference
            else:
                attack_param[key] = var
        return attack_param, sum(epoch_loss) / len(epoch_loss), attack_list

    def train_malicious_adaptive(self, net):
        global_param = copy.deepcopy(net.state_dict())
        badnet = copy.deepcopy(net)
        badnet.train()
        # train and update
        optimizer = torch.optim.SGD(
            badnet.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                bad_data, bad_label = copy.deepcopy(
                    images), copy.deepcopy(labels)
                images, labels = self.trigger_data(bad_data, bad_label)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                badnet.zero_grad()
                log_probs = badnet(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        bad_net_param = badnet.state_dict()
        self.malicious_model = copy.deepcopy(badnet)

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        malicious_info = get_malicious_info(global_param, self.args, dataset_train=self.dataset_train, dataset_test=self.dataset_test)
        malicious_info['local_malicious_model'] = bad_net_param
        malicious_info['local_benign_model'] = net.state_dict()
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
        return sum(epoch_loss) / len(epoch_loss), malicious_info
    
    def train_malicious_adaptive_local(self, net):
        global_param = copy.deepcopy(net.state_dict())
        badnet = copy.deepcopy(net)
        badnet.train()
        # train and update
        optimizer = torch.optim.SGD(
            badnet.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                bad_data, bad_label = copy.deepcopy(
                    images), copy.deepcopy(labels)
                images, labels = self.trigger_data(bad_data, bad_label)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                badnet.zero_grad()
                log_probs = badnet(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        bad_net_param = badnet.state_dict()
        self.malicious_model = copy.deepcopy(badnet)

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        self.benign_model = copy.deepcopy(net)
        malicious_info = get_malicious_info_local(self.benign_model, self.malicious_model, self.args, dataset_train=self.dataset_train, dataset_test=self.dataset_test)
        malicious_info['local_malicious_model'] = bad_net_param
        malicious_info['local_benign_model'] = net.state_dict()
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
        return sum(epoch_loss) / len(epoch_loss), malicious_info

    def train_malicious_badnet(self, net, test_img=None, dataset_test=None, args=None):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        if test_img is not None:
            acc_test, _, backdoor_acc = test_img(
                net, dataset_test, args, test_backdoor=True)
            print("local Testing accuracy: {:.2f}".format(acc_test))
            print("local Backdoor accuracy: {:.2f}".format(backdoor_acc))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
    
    def train_malicious_dba(self, net, test_img=None, dataset_test=None, args=None):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        if test_img is not None:
            acc_test, _, backdoor_acc = test_img(
                net, dataset_test, args, test_backdoor=True)
            print("local Testing accuracy: {:.2f}".format(acc_test))
            print("local Backdoor accuracy: {:.2f}".format(backdoor_acc))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)

    def train_benign(self, net):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
    
    def save_img(self, image):
        img = image
        if image.shape[0] == 1:
            pixel_min = torch.min(img)
            img -= pixel_min
            pixel_max = torch.max(img)
            img /= pixel_max
            io.imsave('./save/backdoor_trigger.png', img_as_ubyte(img.squeeze().numpy()))
        else:
            img = image.numpy()
            img = img.transpose(1, 2, 0)
            pixel_min = np.min(img)
            img -= pixel_min
            pixel_max = np.max(img)
            img /= pixel_max
            if self.attack == 'dba':
                io.imsave('./save/dba'+str(self.args.dba_class)+'_trigger.png', img_as_ubyte(img))
            io.imsave('./save/backdoor_trigger.png', img_as_ubyte(img))

    def train_malicious_BadSP(self, net):
        # failed_layer = False
        # if self.args.select_len == self.args.layer_length:
        #     failed_layer = True
        clean_para_dict, loss = self.train_benign(net)
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()
        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                if self.BM:
                    pass
                else:
                    images, labels = self.trigger_data(images, labels)
                
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            local_para_dict = net.state_dict()
            # local_w = local_para_dict
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                two_dict_list = get_rank(local_para_dict, self.rank, layer_name_list, self.args.gpu)
                # 前秩
                self.first = two_dict_list[0]
                self.last = two_dict_list[1]
                # if not failed_layer:
                if self.args.knowledge == 'proportion':
                    local_w = parameter_proportion(self.first, self.last, global_para_dict)
                elif self.args.knowledge == 'mse':
                    local_w = parameter_mse(self.first, self.last, global_para_dict, clean_para_dict)
                elif self.args.knowledge == 'alphaedit':
                    local_w = parameter_alphaedit(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg, self.args.beta_reg)
                elif self.args.knowledge == 'aescale':
                    local_w = parameter_aescale(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg)
                elif self.args.knowledge == 'aesvd':
                    local_w = parameter_aesvd(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg)
                elif self.args.knowledge == 'NoNullSpace':
                    local_w = parameter_NoNullSpace(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg, self.args.beta_reg)
                elif self.args.knowledge == 'NoGlobal':
                    local_w = parameter_NoGlobal(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg, self.args.beta_reg)
                elif self.args.knowledge == 'NoGlobal':
                    local_w = parameter_NoGlobal(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg, self.args.beta_reg)
                elif self.args.knowledge == 'replace':
                    local_w = parameter_replace(self.first, self.last, global_para_dict, clean_para_dict)
                else:
                    local_w = parameter_replace(self.first, self.last, global_para_dict, clean_para_dict)

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_BadSPPlus(self, net):
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()

        # 使用上一轮良性聚合作为参考；若不可用则回退到当前全局参数
        benign_ref = getattr(self.args, "benign_ref", None)
        if benign_ref is None:
            benign_ref = global_para_dict

        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                if self.BM:
                    pass
                else:
                    images, labels = self.trigger_data(images, labels)

                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())

            local_para_dict = net.state_dict()
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                two_dict_list = get_rank(local_para_dict, self.rank, layer_name_list, self.args.gpu)
                self.first = two_dict_list[0]
                self.last = two_dict_list[1]

                local_w = parameter_badspplus(
                    self.first, self.last, benign_ref, self.args.lamda_reg
                )

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_BadSPPwC(self, net):
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1

        # 先用干净数据训练得到干净参考模型（不污染当前恶意训练起点）
        clean_net = copy.deepcopy(net)
        clean_para_dict, _ = self.train_benign(clean_net)

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()

        # 使用上一轮良性聚合作为参考；若不可用则回退到当前全局参数
        benign_ref = getattr(self.args, "benign_ref", None)
        if benign_ref is None:
            benign_ref = global_para_dict

        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                if self.BM:
                    pass
                else:
                    images, labels = self.trigger_data(images, labels)

                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())

            local_para_dict = net.state_dict()
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                two_dict_list = get_rank(local_para_dict, self.rank, layer_name_list, self.args.gpu)
                self.first = two_dict_list[0]
                self.last = two_dict_list[1]

                local_w = parameter_badspPwc(
                    self.first, self.last, benign_ref, clean_para_dict,
                    self.args.lamda_reg, self.args.beta_reg, self.args.pwc_alpha
                )

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_NoBadSP(self, net):
        '''
        仅前秩对齐
        '''
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()
        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            local_para_dict = net.state_dict()
            # local_w = local_para_dict
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                # two_dict_list = get_rank(local_para_dict, self.rank, layer_name_list, self.args.gpu)
                self.first = local_para_dict
                self.last = {name : 0 for name, param in local_para_dict.items()}
                local_w = parameter_aligned(self.first, self.last, global_para_dict)
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_BadonlyFirst(self, net):
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()
        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            local_para_dict = net.state_dict()
            # local_w = local_para_dict
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                two_dict_list = get_rank_first(local_para_dict, self.rank, layer_name_list, self.args.gpu)
                self.first = two_dict_list[0]
                self.last = {name : 0 for name, param in local_para_dict.items()}
                local_w = self.first
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_NoLast(self, net):
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
        self.clean_model = copy.deepcopy(net)
        clean_para_dict = self.clean_model.state_dict()

        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()
        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        local_para_dict = net.state_dict()

        if self.args.now_epoch == self.args.epochs - 1:
            layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
            two_dict_list = get_rank(local_para_dict, self.rank, layer_name_list, self.args.gpu)
            self.first = two_dict_list[0]

            layer_name = random.choice(layer_name_list)

            euc_diff_first = get_euc_diff(self.first, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            cos_diff_first = get_cos_diff(self.first, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            wass_diff_first = get_wass_diff(self.first, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            euc_diff_total = get_euc_diff(local_para_dict, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            cos_diff_total = get_cos_diff(local_para_dict, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            wass_diff_total = get_wass_diff(local_para_dict, local_para_dict, clean_para_dict, global_para_dict, layer_name)
            print('euc_diff_first',euc_diff_first)
            print('cos_diff_first', cos_diff_first)
            print('wass_diff_first', wass_diff_first)
            print('euc_diff_total', euc_diff_total)
            print('cos_diff_total', cos_diff_total)
            print('wass_diff_total', wass_diff_total)

        for name, para in local_para_dict.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_NoMK(self, net, test_img=None, dataset_test=None, args=None):
        failed_layer = False
        if self.args.select_len == self.args.layer_length:
            failed_layer = True
        clean_para_dict, loss = self.train_benign(net)
        if self.start_ep == 0:
            iter_epoch = 0
        else:
            iter_epoch = self.args.local_ep - 1
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        global_para_dict = self.net_glob.state_dict()
        local_w = None
        local_para = {}
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            local_para_dict = net.state_dict()
            if iter == iter_epoch:
                layer_name_list = diff_top_name(local_para_dict, global_para_dict, self.args.select_len)
                # 前秩
                self.first = {key: local_para_dict[key] if key in layer_name_list else 0 for key in local_para_dict}
                self.last = {key: local_para_dict[key] if key not in layer_name_list else 0 for key in local_para_dict}
                if not failed_layer:
                    if self.args.knowledge == 'proportion':
                        local_w = parameter_proportion(self.first, self.last, global_para_dict)
                    elif self.args.knowledge == 'mse':
                        local_w = parameter_mse(self.first, self.last, global_para_dict, clean_para_dict)
                    elif self.args.knowledge == 'alphaedit':
                        local_w = parameter_alphaedit(self.first, self.last, global_para_dict, clean_para_dict,
                                                      self.args.lamda_reg, self.args.beta_reg)
                    elif self.args.knowledge == 'aescale':
                        local_w = parameter_aescale(self.first, self.last, global_para_dict, clean_para_dict,
                                                    self.args.lamda_reg)
                    elif self.args.knowledge == 'aesvd':
                        local_w = parameter_aesvd(self.first, self.last, global_para_dict, clean_para_dict,
                                                  self.args.lamda_reg)
                    elif self.args.knowledge == 'NoNullSpace':
                        local_w = parameter_NoNullSpace(self.first, self.last, global_para_dict, clean_para_dict, self.args.lamda_reg, self.args.beta_reg)
                else:
                    local_w = parameter_replace(self.first, self.last, clean_para_dict)

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        for name, para in local_w.items():
            local_para[name] = para
        return local_para, sum(epoch_loss) / len(epoch_loss)

    def train_malicious_neurotoxin(self, net, test_img=None, dataset_test=None, args=None):
        net.train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []

        # === Step 1: Copy model and simulate benign gradient ===
        benign_net = copy.deepcopy(net)
        benign_net.train()

        # Get one batch of benign data
        benign_images, benign_labels = next(iter(self.ldr_train))
        benign_images, benign_labels = benign_images.to(self.args.device), benign_labels.to(self.args.device)

        benign_net.zero_grad()
        output = benign_net(benign_images)
        benign_loss = self.loss_func(output, benign_labels)
        benign_loss.backward()

        # Flatten benign gradients
        benign_grads = torch.cat([p.grad.view(-1) for p in benign_net.parameters()])
        k = int(self.args.topk_percent * benign_grads.numel())

        # Get top-k coordinate indices (we want to avoid these)
        _, topk_indices = torch.topk(benign_grads.abs(), k, sorted=False)

        # Create bottom-k mask
        mask = torch.ones_like(benign_grads)
        mask[topk_indices] = 0

        # === Step 2: Begin poisoned training with gradient masking ===
        for local_epoch in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                # Apply trigger
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(self.args.device), labels.to(self.args.device)

                net.zero_grad()
                output = net(images)
                loss = self.loss_func(output, labels)
                loss.backward()

                # Flatten poisoned gradients
                attack_grads = torch.cat([p.grad.view(-1) for p in net.parameters()])

                # Apply bottom-k mask to gradients
                masked_grads = attack_grads * mask

                # Restore masked gradients to parameters
                offset = 0
                for p in net.parameters():
                    numel = p.numel()
                    p.grad.copy_(masked_grads[offset:offset + numel].view_as(p))
                    offset += numel

                # Update step
                optimizer.step()
                batch_loss.append(loss.item())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        # === Step 3: Evaluate ===
        if test_img is not None:
            acc_test, _, backdoor_acc = test_img(net, dataset_test, args, test_backdoor=True)
            print("local Testing accuracy: {:.2f}".format(acc_test))
            print("local Backdoor accuracy: {:.2f}".format(backdoor_acc))

        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)


    def train_malicious_iba(self, net, global_model=None):
        net.train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        loss_fn = torch.nn.CrossEntropyLoss()

        # 保存全局模型参数用于 L2 投影
        if global_model is not None:
            global_vec = torch.nn.utils.parameters_to_vector(global_model.parameters()).detach()

        epoch_loss = []

        for iter in range(self.args.local_ep):
            batch_loss = []

            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)

                # 前向 + 反向传播
                optimizer.zero_grad()
                logits = net(images)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()

                # === 投影约束：L2 投影回全局模型邻域 ===
                if global_model is not None and self.args.pgd_eps > 0:
                    current_vec = torch.nn.utils.parameters_to_vector(net.parameters())
                    diff = current_vec - global_vec
                    norm = torch.norm(diff, p=2)

                    if norm > self.args.pgd_eps:
                        projected_vec = global_vec + diff * (self.args.pgd_eps / norm)
                        torch.nn.utils.vector_to_parameters(projected_vec, net.parameters())

                batch_loss.append(loss.item())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
    
    def train_malicious_coBM(self, net, test_img=None, dataset_test=None, args=None):
        clean_para_dict, loss = self.train_benign(net)
        args.clean_dict = copy.deepcopy(clean_para_dict)
        
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = self.trigger_data(images, labels)
                images, labels = images.to(
                    self.args.device), labels.to(self.args.device)
                net.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        if test_img is not None:
            acc_test, _, backdoor_acc = test_img(
                net, dataset_test, args, test_backdoor=True)
            print("local Testing accuracy: {:.2f}".format(acc_test))
            print("local Backdoor accuracy: {:.2f}".format(backdoor_acc))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)
        
