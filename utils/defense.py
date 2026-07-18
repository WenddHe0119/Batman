# -*- coding = utf-8 -*-
import numpy as np
import torch
import copy
import time
import hdbscan
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from models.Update import LocalUpdate
import heapq

def cos(a, b):
    res = (np.dot(a, b) + 1e-9) / (np.linalg.norm(a) + 1e-9) / \
        (np.linalg.norm(b) + 1e-9)
    '''relu'''
    if res < 0:
        res = 0
    return res


def fltrust(params, central_param, global_parameters, args):
    FLTrustTotalScore = 0
    score_list = []
    central_param_v = parameters_dict_to_vector_flt(central_param)
    central_norm = torch.norm(central_param_v)
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).cuda()
    sum_parameters = None
    for local_parameters in params:
        local_parameters_v = parameters_dict_to_vector_flt(local_parameters)
        client_cos = cos(central_param_v, local_parameters_v)
        client_cos = max(client_cos.item(), 0)
        client_clipped_value = central_norm/torch.norm(local_parameters_v)
        score_list.append(client_cos)
        FLTrustTotalScore += client_cos
        if sum_parameters is None:
            sum_parameters = {}
            for key, var in local_parameters.items():
                sum_parameters[key] = client_cos * \
                    client_clipped_value * var.clone()
        else:
            for var in sum_parameters:
                sum_parameters[var] = sum_parameters[var] + client_cos * client_clipped_value * local_parameters[
                    var]
    if FLTrustTotalScore == 0:
        print(score_list)
        print('hewenwen')
        return global_parameters
    for var in global_parameters:
        temp = (sum_parameters[var] / FLTrustTotalScore)
        if global_parameters[var].type() != temp.type():
            temp = temp.type(global_parameters[var].type())
        if var.split('.')[-1] == 'num_batches_tracked':
            global_parameters[var] = params[0][var]
        else:
            global_parameters[var] += temp * args.server_lr
    num_clients = max(int(args.frac * args.num_users), 1)
    num_malicious_clients = int(args.malicious * num_clients)
    lowest_scores_indices = sorted(range(len(score_list)), key=lambda i: score_list[i])[:num_malicious_clients]
    if any(idx < num_malicious_clients for idx in lowest_scores_indices):
        args.is_select = True
    else:
        args.is_select = False

    print(score_list)
    return global_parameters


def parameters_dict_to_vector_flt(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[-1] == 'running_var':
            continue
        # vec.append(param.view(-1))
        vec.append(param.reshape(-1))
    return torch.cat(vec)

def parameters_dict_to_vector_flt_cpu(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[-1] == 'running_var':
            continue
        vec.append(param.cpu().view(-1))
    return torch.cat(vec)


def no_defence_balance(params, global_parameters):
    total_num = len(params)
    sum_parameters = None
    for i in range(total_num):
        if sum_parameters is None:
            sum_parameters = {}
            for key, var in params[i].items():
                sum_parameters[key] = var.clone()
        else:
            for var in sum_parameters:
                sum_parameters[var] = sum_parameters[var] + params[i][var]
    for var in global_parameters:
        if var.split('.')[-1] == 'num_batches_tracked':
            global_parameters[var] = params[0][var]
            continue
        global_parameters[var] += (sum_parameters[var] / total_num)

    return global_parameters


import torch

def kernel_function(x, y):
    sigma = 1.0
    return torch.exp(-torch.norm(x - y) ** 2 / (2 * sigma ** 2))

def compute_mmd(x, y):
    # Compute the MMD between two tensors x and y
    # x and y should have the same number of samples
    m = x.size(0)
    n = y.size(0)
    # Compute the kernel matrices for x and y
    xx_kernel = torch.zeros((m, m))
    yy_kernel = torch.zeros((n, n))
    xy_kernel = torch.zeros((m, n))
    for i in range(m):
        for j in range(i, m):
            xx_kernel[i, j] = xx_kernel[j, i] = kernel_function(x[i], x[j])

    for i in range(n):
        for j in range(i, n):
            yy_kernel[i, j] = yy_kernel[j, i] = kernel_function(y[i], y[j])

    for i in range(m):
        for j in range(n):
            xy_kernel[i, j] = kernel_function(x[i], y[j])
    # Compute the MMD statistic
    mmd = (torch.sum(xx_kernel) / (m * (m - 1))) + (torch.sum(yy_kernel) / (n * (n - 1))) - (2 * torch.sum(xy_kernel) / (m * n))
    return mmd


def flare(w_updates, w_locals, net, central_dataset, dataset_test, global_parameters, args):
    w_feature=[]
    temp_model = copy.deepcopy(net)
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).cuda()
    
    for client in w_locals:
        net.load_state_dict(client)
        local = LocalUpdate(
                args=args, dataset=dataset_test, idxs=central_dataset)
        feature = local.get_PLR(
            net=copy.deepcopy(net).to(args.device))
        w_feature.append(feature)
    distance_list=[[] for i in range(len(w_updates))]
    # distance_list=[list(len(w_updates)) for i in range(len(w_updates))]
    for i in range(len(w_updates)):
        for j in range(i+1, len(w_updates)):
            score = compute_mmd(w_feature[i], w_feature[j])
            distance_list[i].append(score.item())
            distance_list[j].append(score.item())
    print('defense line121 distance_list', distance_list)
    vote_counter=[0 for i in range(len(w_updates))]
    k = round(len(w_updates)*0.5)
    for i in range(len(w_updates)):
        IDs = np.argsort(distance_list[i])
        for j in range(len(IDs)):
            # client_id is the index of client i-th client voting for
            # distance_list[] only records score with other clients without itself
            # so distance_list[i][i] should be itself
            # client_id = j + 1 after j >= i
            if IDs[j] >= i:
                client_id = IDs[j] + 1 
            else:
                client_id = IDs[j]
            vote_counter[client_id] += 1
            if j + 1 >= k:  # first 𝑘 elements in 𝐼 𝐷𝑠 and vote for it
                break

    trust_score = [x/sum(vote_counter) for x in vote_counter]
    # print('defense line188 len trust_score', trust_score)
    
    w_avg = copy.deepcopy(global_parameters)
    for k in w_avg.keys():
        for i in range(0, len(w_updates)):
            try:
                w_avg[k] += w_updates[i][k] * trust_score[i]
            except:
                print("Fed.py line17 type_as", 'w_updates[i][k].type():', w_updates[i][k].type(), k)
                w_updates[i][k] = w_updates[i][k].type_as(w_avg[k]).long()
                w_avg[k] = w_avg[k].long() + w_updates[i][k] * trust_score[i]
    return w_avg


def log_layer_wise_distance(updates):
    # {layer_name, [layer_distance1, layer_distance12...]}
    layer_distance = {}
    for layer, val in updates[0].items():
        if 'num_batches_tracked' in layer:
            continue
        # for each layer calculate distance among models
        for model in updates:
            temp_layer_dis = 0
            for model2 in updates:
                temp_norm = torch.norm((model[layer] - model2[layer]))
                temp_layer_dis += temp_norm
            if layer not in layer_distance.keys():
                layer_distance[layer] = []
            layer_distance[layer].append(temp_layer_dis.item())
    return layer_distance
    
        
def layer_krum(gradients, n_attackers, args, multi_k=False):
    new_global = {}
    for layer in gradients[0].keys():
        if layer.split('.')[-1] == 'num_batches_tracked' or layer.split('.')[-1] == 'running_mean' or layer.split('.')[-1] == 'running_var':
            new_global[layer] = gradients[-1][layer]
        else:
            layer_gradients = [x[layer] for x in gradients]
            new_global[layer] = layer_multi_krum(layer_gradients, n_attackers, args, multi_k)
    return new_global

def layer_flatten_grads(gradients):
    flat_epochs = []
    for n_user in range(len(gradients)):
        user_arr = []
        grads = gradients[n_user]
        flat_epochs.append(gradients[n_user].cpu().numpy().flatten().tolist())
    flat_epochs = np.array(flat_epochs)
    return flat_epochs

def layer_multi_krum(layer_gradients, n_attackers, args, multi_k=False):
    grads = layer_flatten_grads(layer_gradients)
    candidates = []
    candidate_indices = []
    remaining_updates = torch.from_numpy(grads)
    all_indices = np.arange(len(grads))
    score_record = None
    while len(remaining_updates) > 2 * n_attackers + 2:
        torch.cuda.empty_cache()
        distances = []
        scores = None
        for update in remaining_updates:
            distance = []
            for update_ in remaining_updates:
                distance.append(torch.norm((update - update_)) ** 2)
            distance = torch.Tensor(distance).float()
            distances = distance[None, :] if not len(
                distances) else torch.cat((distances, distance[None, :]), 0)
        distances = torch.sort(distances, dim=1)[0]
        scores = torch.sum(
            distances[:, :len(remaining_updates) - 2 - n_attackers], dim=1)
        if args.log_distance == True and score_record == None:
            print('defense.py line149 (krum distance scores):', scores)
            score_record = scores
            args.krum_distance.append(scores)
            layer_distance_dict = log_layer_wise_distance(gradients)
            args.krum_layer_distance.append(layer_distance_dict)
            # print('defense.py line149 (layer_distance_dict):', layer_distance_dict)
        indices = torch.argsort(scores)[:len(
            remaining_updates) - 2 - n_attackers]
        candidate_indices.append(all_indices[indices[0].cpu().numpy()])
        all_indices = np.delete(all_indices, indices[0].cpu().numpy())
        candidates = remaining_updates[indices[0]][None, :] if not len(
            candidates) else torch.cat((candidates, remaining_updates[indices[0]][None, :]), 0)
        remaining_updates = torch.cat(
            (remaining_updates[:indices[0]], remaining_updates[indices[0] + 1:]), 0)
        if not multi_k:
            break
    agg_layer = 0
    for selected_layer in candidate_indices:
        agg_layer += layer_gradients[selected_layer]
    agg_layer /= len(candidate_indices)
    return agg_layer

def multi_krum(gradients, n_attackers, args, multi_k=False):
    grads = flatten_grads(gradients)
    candidates = []
    candidate_indices = []
    remaining_updates = torch.from_numpy(grads)
    all_indices = np.arange(len(grads))
    
    score_record = None
    benign_num = len(remaining_updates) - n_attackers

    while len(remaining_updates) > 2 * n_attackers + 2:
        torch.cuda.empty_cache()
        distances = []
        for update in remaining_updates:
            distance = []
            for update_ in remaining_updates:
                distance.append(torch.norm((update - update_)) ** 2)
            distance = torch.Tensor(distance).float()
            distances = distance[None, :] if not len(
                distances) else torch.cat((distances, distance[None, :]), 0)

        distances = torch.sort(distances, dim=1)[0]
        scores = torch.sum(
            distances[:, :len(remaining_updates) - 2 - n_attackers], dim=1)

        if args.log_distance == True and score_record == None:
            print('defense.py line149 (krum distance scores):', scores)
            score_record = scores
            args.krum_distance.append(scores)
            layer_distance_dict = log_layer_wise_distance(gradients)
            args.krum_layer_distance.append(layer_distance_dict)
        indices = torch.argsort(scores)[:len(
            remaining_updates) - 2 - n_attackers]

        candidate_indices.append(all_indices[indices[0].cpu().numpy()])
        all_indices = np.delete(all_indices, indices[0].cpu().numpy())
        candidates = remaining_updates[indices[0]][None, :] if not len(
            candidates) else torch.cat((candidates, remaining_updates[indices[0]][None, :]), 0)
        remaining_updates = torch.cat(
            (remaining_updates[:indices[0]], remaining_updates[indices[0] + 1:]), 0)
        if not multi_k:
            break

    num_clients = max(int(args.frac * args.num_users), 1)
    num_malicious_clients = int(args.malicious * num_clients)
    args.turn+=1
    tmp_wrong_mal = args.wrong_mal
    for selected_client in candidate_indices:
        if selected_client < num_malicious_clients:
            args.wrong_mal += 1
    if args.wrong_mal > tmp_wrong_mal:
        args.is_select = True
    else:
        args.is_select = False


    for i in range(len(scores)):
        if i < num_malicious_clients:
            args.mal_score += scores[i]
        else:
            args.ben_score += scores[i]
    
    return np.array(candidate_indices)



def flatten_grads(gradients):

    param_order = gradients[0].keys()

    flat_epochs = []

    for n_user in range(len(gradients)):
        user_arr = []
        grads = gradients[n_user]
        for param in param_order:
            try:
                user_arr.extend(grads[param].cpu().numpy().flatten().tolist())
            except:
                user_arr.extend(
                    [grads[param].cpu().numpy().flatten().tolist()])
        flat_epochs.append(user_arr)

    flat_epochs = np.array(flat_epochs)

    return flat_epochs




def get_update(update, model):
    '''get the update weight'''
    update2 = {}
    for key, var in update.items():
        update2[key] = update[key] - model[key]
    return update2

def get_update2(update, model):
    '''get the update weight'''
    update2 = {}
    for key, var in update.items():
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[-1] == 'running_var':
            continue
        update2[key] = update[key] - model[key]
    return update2


def fld_distance(old_update_list, local_update_list, net_glob, attack_number, hvp):
    pred_update = []
    distance = []
    for i in range(len(old_update_list)):
        pred_update.append((old_update_list[i] + hvp).view(-1))
        
    
    pred_update = torch.stack(pred_update)
    local_update_list = torch.stack(local_update_list)
    old_update_list = torch.stack(old_update_list)
    
    distance = torch.norm((old_update_list - local_update_list), dim=1)
    print('defense line219 distance(old_update_list - local_update_list):',distance)

    distance = torch.norm((pred_update - local_update_list), dim=1)
    distance = distance / torch.sum(distance)
    return distance

def detection(score, nobyz):
    estimator = KMeans(n_clusters=2)
    estimator.fit(score.reshape(-1, 1))
    label_pred = estimator.labels_
    
    if np.mean(score[label_pred==0])<np.mean(score[label_pred==1]):
        #0 is the label of malicious clients
        label_pred = 1 - label_pred
    real_label=np.ones(100)
    real_label[:nobyz]=0
    acc=len(label_pred[label_pred==real_label])/100
    recall=1-np.sum(label_pred[:nobyz])/nobyz
    fpr=1-np.sum(label_pred[nobyz:])/(100-nobyz)
    fnr=np.sum(label_pred[:nobyz])/nobyz
    # print("acc %0.4f; recall %0.4f; fpr %0.4f; fnr %0.4f;" % (acc, recall, fpr, fnr))
    # print(silhouette_score(score.reshape(-1, 1), label_pred))
    print('defence.py line233 label_pred (0 = malicious pred)', label_pred)
    return label_pred

def detection1(score):
    nrefs = 10
    ks = range(1, 8)
    gaps = np.zeros(len(ks))
    gapDiff = np.zeros(len(ks) - 1)
    sdk = np.zeros(len(ks))
    min = np.min(score)
    max = np.max(score)
    score = (score - min)/(max-min)
    for i, k in enumerate(ks):
        estimator = KMeans(n_clusters=k)
        estimator.fit(score.reshape(-1, 1))
        label_pred = estimator.labels_
        center = estimator.cluster_centers_
        Wk = np.sum([np.square(score[m]-center[label_pred[m]]) for m in range(len(score))])
        WkRef = np.zeros(nrefs)
        for j in range(nrefs):
            rand = np.random.uniform(0, 1, len(score))
            estimator = KMeans(n_clusters=k)
            estimator.fit(rand.reshape(-1, 1))
            label_pred = estimator.labels_
            center = estimator.cluster_centers_
            WkRef[j] = np.sum([np.square(rand[m]-center[label_pred[m]]) for m in range(len(rand))])
        gaps[i] = np.log(np.mean(WkRef)) - np.log(Wk)
        sdk[i] = np.sqrt((1.0 + nrefs) / nrefs) * np.std(np.log(WkRef))

        if i > 0:
            gapDiff[i - 1] = gaps[i - 1] - gaps[i] + sdk[i]
    select_k = 2  # default detect attacks
    for i in range(len(gapDiff)):
        if gapDiff[i] >= 0:
            select_k = i+1
            break
    if select_k == 1:
        print('No attack detected!')
        return 0
    else:
        print('Attack Detected!')
        return 1

def RLR(global_model, agent_updates_list, args):
    """
    agent_updates_dict: dict['key']=one_dimension_update
    agent_updates_list: list[0] = model.dict
    global_model: net
    """
    args.server_lr = 1

    grad_list = []
    for i in agent_updates_list:
        grad_list.append(parameters_dict_to_vector_rlr(i))
    agent_updates_list = grad_list
    

    aggregated_updates = 0
    for update in agent_updates_list:
        # print(update.shape)  # torch.Size([1199882])
        aggregated_updates += update
    aggregated_updates /= len(agent_updates_list)
    lr_vector = compute_robustLR(agent_updates_list, args)
    cur_global_params = parameters_dict_to_vector_rlr(global_model.state_dict())
    print('defense.py line 430 lr_vector == -1', lr_vector[lr_vector==-1].shape[0]/lr_vector.view(-1).shape[0])
    new_global_params =  (cur_global_params + lr_vector*aggregated_updates).float() 
    global_w = vector_to_parameters_dict(new_global_params, global_model.state_dict())
    # print(cur_global_params == vector_to_parameters_dict(new_global_params, global_model.state_dict()))
    return global_w

def parameters_dict_to_vector_rlr(net_dict) -> torch.Tensor:
    r"""Convert parameters to one vector

    Args:
        parameters (Iterable[Tensor]): an iterator of Tensors that are the
            parameters of a model.

    Returns:
        The parameters represented by a single vector
    """
    vec = []
    for key, param in net_dict.items():
        # vec.append(param.view(-1))
        vec.append(param.reshape(-1))
    return torch.cat(vec)

def parameters_dict_to_vector(net_dict) -> torch.Tensor:
    r"""Convert parameters to one vector

    Args:
        parameters (Iterable[Tensor]): an iterator of Tensors that are the
            parameters of a model.

    Returns:
        The parameters represented by a single vector
    """
    vec = []
    for key, param in net_dict.items():
        if key.split('.')[-1] != 'weight' and key.split('.')[-1] != 'bias':
            continue
        # vec.append(param.view(-1))
        vec.append(param.reshape(-1))
    return torch.cat(vec)



def vector_to_parameters_dict(vec: torch.Tensor, net_dict) -> None:
    r"""Convert one vector to the parameters

    Args:
        vec (Tensor): a single vector represents the parameters of a model.
        parameters (Iterable[Tensor]): an iterator of Tensors that are the
            parameters of a model.
    """

    pointer = 0
    for param in net_dict.values():
        # The length of the parameter
        num_param = param.numel()
        # Slice the vector, reshape it, and replace the old data of the parameter
        param.data = vec[pointer:pointer + num_param].view_as(param).data

        # Increment the pointer
        pointer += num_param
    return net_dict

def compute_robustLR(params, args):
    agent_updates_sign = [torch.sign(update) for update in params]  
    sm_of_signs = torch.abs(sum(agent_updates_sign))
    # print(len(agent_updates_sign)) #10
    # print(agent_updates_sign[0].shape) #torch.Size([1199882])
    sm_of_signs[sm_of_signs < args.robustLR_threshold] = -args.server_lr
    sm_of_signs[sm_of_signs >= args.robustLR_threshold] = args.server_lr 
    return sm_of_signs.to(args.gpu)
   
    


def flame(local_model, update_params, global_model, args, debug=False):
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).cuda()
    cos_list=[]
    local_model_vector = []
    for param in local_model:
        # local_model_vector.append(parameters_dict_to_vector_flt_cpu(param))
        local_model_vector.append(parameters_dict_to_vector_flt(param))
    for i in range(len(local_model_vector)):
        cos_i = []
        for j in range(len(local_model_vector)):
            cos_ij = 1- cos(local_model_vector[i],local_model_vector[j])
            cos_i.append(cos_ij.item())
        cos_list.append(cos_i)
    if debug==True:
        filename = './' + args.save + '/flame_analysis.txt'
        f = open(filename, "a")
        for i in cos_list:
            f.write(str(i))
            print(i)
            f.write('\n')
        f.write('\n')
        f.write("--------Round--------")
        f.write('\n')
    num_clients = max(int(args.frac * args.num_users), 1)
    num_malicious_clients = int(args.malicious * num_clients)
    num_benign_clients = num_clients - num_malicious_clients
    clusterer = hdbscan.HDBSCAN(min_cluster_size=num_clients//2 + 1,min_samples=1,allow_single_cluster=True).fit(cos_list)
    print('clusterer.labels_:',clusterer.labels_)
    benign_client = []
    norm_list = np.array([])

    max_num_in_cluster=0
    max_cluster_index=0
    if clusterer.labels_.max() < 0:
        for i in range(len(local_model)):
            benign_client.append(i)
            norm_list = np.append(norm_list,torch.norm(parameters_dict_to_vector(update_params[i]),p=2).item())
    else:
        for index_cluster in range(clusterer.labels_.max()+1):
            if len(clusterer.labels_[clusterer.labels_==index_cluster]) > max_num_in_cluster:
                max_cluster_index = index_cluster
                max_num_in_cluster = len(clusterer.labels_[clusterer.labels_==index_cluster])
        for i in range(len(clusterer.labels_)):
            if clusterer.labels_[i] == max_cluster_index:
                benign_client.append(i)
                norm_list = np.append(norm_list,torch.norm(parameters_dict_to_vector(update_params[i]),p=2).item())  # no consider BN
    print('benign_client:',benign_client)
    tmp_wrong_mal = args.wrong_mal
    for i in range(len(benign_client)):
        if benign_client[i] < num_malicious_clients:
            args.wrong_mal+=1
        else:
            #  minus per benign in cluster
            args.right_ben += 1
    if args.wrong_mal > tmp_wrong_mal:
        args.is_select = True
    else:
        args.is_select = False

    args.turn+=1

    clip_value = np.median(norm_list)
    for i in range(len(benign_client)):
        gama = clip_value/norm_list[i]
        if gama < 1:
            for key in update_params[benign_client[i]]:
                if key.split('.')[-1] == 'num_batches_tracked':
                    continue
                update_params[benign_client[i]][key] *= gama
    global_model = no_defence_balance([update_params[i] for i in benign_client], global_model)
    #add noise
    for key, var in global_model.items():
        if key.split('.')[-1] == 'num_batches_tracked':
                    continue
        temp = copy.deepcopy(var)
        temp = temp.normal_(mean=0,std=args.noise*clip_value)
        var += temp
    return global_model


def flame_analysis(local_model, args, debug=False):
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).cuda()
    cos_list=[]
    local_model_vector = []
    for param in local_model:
        local_model_vector.append(parameters_dict_to_vector_flt(param))
    for i in range(len(local_model_vector)):
        cos_i = []
        for j in range(len(local_model_vector)):
            cos_ij = 1- cos(local_model_vector[i],local_model_vector[j])
            cos_i.append(cos_ij.item())
        cos_list.append(cos_i)
    if debug==True:
        filename = './' + args.save + '/flame_analysis.txt'
        f = open(filename, "a")
        for i in cos_list:
            f.write(str(i))
            f.write('/n')
        f.write('/n')
        f.write("--------Round--------")
        f.write('/n')
    num_clients = max(int(args.frac * args.num_users), 1)
    num_malicious_clients = int(args.malicious * num_clients)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=num_clients//2 + 1,min_samples=1,allow_single_cluster=True).fit(cos_list)
    print('clusterer.labels_:',clusterer.labels_)
    benign_client = []

    max_num_in_cluster=0
    max_cluster_index=0
    if clusterer.labels_.max() < 0:
        for i in range(len(local_model)):
            benign_client.append(i)
    else:
        for index_cluster in range(clusterer.labels_.max()+1):
            if len(clusterer.labels_[clusterer.labels_==index_cluster]) > max_num_in_cluster:
                max_cluster_index = index_cluster
                max_num_in_cluster = len(clusterer.labels_[clusterer.labels_==index_cluster])
        for i in range(len(clusterer.labels_)):
            if clusterer.labels_[i] == max_cluster_index:
                benign_client.append(i)
    return benign_client


def row_into_parameters(flatten_params, param_dict):
    """Helper function to reshape and assign flattened parameters to the model."""
    offset = 0
    for name, param in param_dict.items():
        param_shape = param.shape
        param_size = param.numel()
        param.data.copy_(torch.tensor(flatten_params[offset: offset + param_size]).reshape(param_shape))
        offset += param_size


def dnc(local_model, update_params, global_model, args, debug=False):
    # sub_dim = 200000 # resnet
    # sub_dim = 10000 # cnn
    sub_dim = args.dims
    num_iters = 1
    filter_frac = 1.0
    lr = 0.1

    temp_global_model = copy.deepcopy(global_model)

    with torch.no_grad():
        all_delta = []
        global_net_para = []
        add_global = True

        for i, local_update in enumerate(update_params):
            net_all_delta = []

            for name, param0 in temp_global_model.items():
                delta = local_update[name]

                net_all_delta.append(delta.reshape(-1).clone())
                if add_global:
                    global_net_para.append(param0.reshape(-1).clone())

            add_global = False
            net_all_delta = torch.cat(net_all_delta, dim=0).cpu().numpy()
            net_all_delta /= (np.linalg.norm(net_all_delta) + 1e-5)
            all_delta.append(net_all_delta)

        all_delta = np.array(all_delta)
        global_net_para = np.array(torch.cat(global_net_para, dim=0).cpu().numpy())

    updates = all_delta
    d = len(updates[0])

    bad_client_num = int(args.malicious * len(update_params))
    benign_ids = []

    for _ in range(num_iters):
        indices = torch.randperm(d)[:sub_dim]
        sub_updates = updates[:, indices]
        mu = sub_updates.mean(axis=0)
        centered_update = sub_updates - mu
        v = np.linalg.svd(centered_update, full_matrices=False)[2][0, :]
        s = np.array([(np.dot(update - mu, v) ** 2).item() for update in sub_updates])

        good = s.argsort()[: len(updates) - bad_client_num]
        benign_ids.extend(good)

    benign_ids = list(set(benign_ids))
    print(benign_ids)
    global_model = no_defence_balance([update_params[i] for i in benign_ids], global_model)
    wrong_mal = 0
    for selected_client in benign_ids:
        if selected_client < bad_client_num:
            wrong_mal += 1
    if wrong_mal != 0:
        args.is_select = True
    else:
        args.is_select = False
    return global_model


def trimmed_mean(grads_array, f):
    num_clients = grads_array.shape[0]
    assert 2 * f <= num_clients, "Too many values trimmed for the number of clients"

    # Sort along the client axis (axis=0)
    sorted_grads = np.sort(grads_array, axis=0)  # shape: (num_clients, num_params)

    # Trim top-f and bottom-f
    trimmed_grads = sorted_grads[f : num_clients - f, :]  # shape: (num_clients - 2f, num_params)

    # Mean over remaining clients
    return np.mean(trimmed_grads, axis=0)

def trimmed_mean_aggregate(local_model, update_params, global_model, args, debug=False):
    args.is_select = True
    learning_rate = 1.0
    momentum = args.momentum
    num_clients = len(update_params)
    f = args.tri_attacker
    k = num_clients - f - 1  # Number of values to keep after trimming

    # Flatten client updates
    grads_list = []
    global_state = global_model

    for client_state in local_model:
        flat_grads = []
        for name in global_state.keys():
            # Reverse-engineer the gradient from update: grad ≈ (global - local) / lr
            delta = (global_state[name] - client_state[name]) / learning_rate
            flat_grads.append(delta.view(-1))
        grads_list.append(torch.cat(flat_grads).cpu().numpy())

    grads_array = np.array(grads_list)  # Shape: [num_clients, total_params]

    trimmed_grad = trimmed_mean(grads_array, f)

    # Momentum update (optional; can be removed for vanilla Trimmed Mean)
    flat_weights = []
    for param in global_model.values():
        flat_weights.append(param.view(-1))
    flat_weights = torch.cat(flat_weights).cpu().numpy()

    velocity = np.zeros_like(trimmed_grad)
    velocity = momentum * velocity - learning_rate * trimmed_grad
    updated_weights = flat_weights + velocity

    # Map flat updated weights back into model structure
    offset = 0
    new_state_dict = {}
    for name, param in global_model.items():
        numel = param.numel()
        new_tensor = torch.tensor(updated_weights[offset:offset + numel]).view(param.shape).to(param.device)
        new_state_dict[name] = new_tensor
        offset += numel

    # global_model.load_state_dict(new_state_dict)

    if debug:
        print(f"[TrimmedMean] Aggregated from {num_clients} clients, trimmed {f} max/min values.")

    return new_state_dict

def bulyan_aggregate(local_model, update_params, global_model, args, debug=False):
    learning_rate = args.lr
    momentum = args.momentum

    device = list(global_model.values())[0].device  # 保持 device 一致

    num_clients = len(update_params)

    # 将 global_model 参数展平 (仍在 GPU)
    global_weights = torch.cat([v.view(-1) for v in global_model.values()])

    # 计算每个客户端的梯度向量 (仍在 GPU)
    all_grads = []
    for i in range(num_clients):
        grad_vector = []
        for key in global_model:
            delta = (global_model[key] - local_model[i][key]) / learning_rate
            grad_vector.append(delta.view(-1))
        all_grads.append(torch.cat(grad_vector))

    # 转成 numpy 做 Bulyan 聚合
    all_grads_np = torch.stack(all_grads).cpu().numpy()

    f = num_clients // 2
    k = num_clients - f - 1
    selected_grad_np = _bulyan(all_grads_np, num_clients, f - k)

    # 转回 GPU tensor
    selected_grad = torch.tensor(selected_grad_np, device=device, dtype=global_weights.dtype)


    # 使用 momentum 更新
    velocity = torch.zeros_like(global_weights, device=device)
    velocity = momentum * velocity - learning_rate * selected_grad
    updated_weights = global_weights + velocity

    # 重构 state_dict
    new_global_model = {}
    pointer = 0
    for key in global_model:
        shape = global_model[key].shape
        numel = global_model[key].numel()
        new_global_model[key] = updated_weights[pointer:pointer + numel].view(shape)
        pointer += numel

    return new_global_model

def bulyan1_aggregate(local_model, update_params, global_model, args, debug=False):
    learning_rate = 1.0
    momentum = args.momentum

    device = list(global_model.values())[0].device  # 保持 device 一致

    num_clients = len(update_params)

    # 将 global_model 参数展平 (仍在 GPU)
    global_weights = torch.cat([v.view(-1) for v in global_model.values()])

    # 计算每个客户端的梯度向量 (仍在 GPU)
    all_grads = []
    for i in range(num_clients):
        grad_vector = []
        for key in global_model:
            delta = (global_model[key] - local_model[i][key]) / learning_rate
            grad_vector.append(delta.view(-1))
        all_grads.append(torch.cat(grad_vector))

    # 转成 numpy 做 Bulyan 聚合
    all_grads_np = torch.stack(all_grads).cpu().numpy()

    f = num_clients // 2
    k = num_clients - f - 1
    selected_grad_np = _bulyan(all_grads_np, num_clients, f - k, args)

    # 转回 GPU tensor
    selected_grad = torch.tensor(selected_grad_np, device=device, dtype=global_weights.dtype)


    # 使用 momentum 更新
    velocity = torch.zeros_like(global_weights, device=device)
    velocity = momentum * velocity - learning_rate * selected_grad
    updated_weights = global_weights + velocity

    # 重构 state_dict
    new_global_model = {}
    pointer = 0
    for key in global_model:
        shape = global_model[key].shape
        numel = global_model[key].numel()
        new_global_model[key] = updated_weights[pointer:pointer + numel].view(shape)
        pointer += numel

    return new_global_model

def _bulyan(users_grads, users_count, corrupted_count, args):
    assert users_count >= 2 * corrupted_count + 3
    set_size = users_count - 2 * corrupted_count
    selection_set = []

    distances = _krum_create_distances(users_grads)
    select_indice = []
    while len(selection_set) < set_size:
        selected = _krum(users_grads, users_count - len(selection_set), corrupted_count, distances)
        selection_set.append(users_grads[selected])
        distances.pop(selected)
        select_indice.append(selected)
        for d in distances.values():
            d.pop(selected, None)
    for i in range(int(args.malicious * users_count)):
        if i in select_indice:
            args.is_select = True
            break

    return _trimmed_mean(np.array(selection_set), len(selection_set), 2 * corrupted_count)

def _krum(users_grads, users_count, corrupted_count, distances):
    scores = []
    for i in distances:
        dists = sorted(distances[i].values())
        score = sum(dists[:users_count - corrupted_count - 2])
        scores.append((score, i))
    return min(scores)[1]

def _krum_create_distances(users_grads):
    distances = {}
    for i in range(len(users_grads)):
        distances[i] = {}
        for j in range(len(users_grads)):
            if i != j:
                d = np.linalg.norm(users_grads[i] - users_grads[j]) ** 2
                distances[i][j] = d
    return distances

def _trimmed_mean(users_grads, users_count, corrupted_count):
    number_to_consider = users_count - corrupted_count - 1  # k

    # users_grads: shape = (num_users, num_params)
    median = np.median(users_grads, axis=0)  # (num_params,)
    diffs = np.abs(users_grads - median)     # (num_users, num_params)

    # 获取排序索引 (较慢但必须)
    sorted_idx = np.argsort(diffs, axis=0)   # (num_users, num_params)
    topk_idx = sorted_idx[:number_to_consider, :]  # (k, num_params)

    # 收集 top-k 的值：用 advanced indexing
    col_idx = np.arange(users_grads.shape[1])
    topk_vals = users_grads[topk_idx, col_idx[np.newaxis, :]]  # (k, num_params)

    trimmed_mean = np.mean(topk_vals, axis=0)  # 平均加回中位数
    return trimmed_mean

def lbfgs(args, S_k_list, Y_k_list, v):
    curr_S_k = nd.concat(*S_k_list, dim=1)
    curr_Y_k = nd.concat(*Y_k_list, dim=1)
    S_k_time_Y_k = nd.dot(curr_S_k.T, curr_Y_k)
    S_k_time_S_k = nd.dot(curr_S_k.T, curr_S_k)
    R_k = np.triu(S_k_time_Y_k.asnumpy())
    L_k = S_k_time_Y_k - nd.array(R_k, ctx=mx.gpu(args.gpu))
    sigma_k = nd.dot(Y_k_list[-1].T, S_k_list[-1]) / (nd.dot(S_k_list[-1].T, S_k_list[-1]))
    D_k_diag = nd.diag(S_k_time_Y_k)
    upper_mat = nd.concat(*[sigma_k * S_k_time_S_k, L_k], dim=1)
    lower_mat = nd.concat(*[L_k.T, -nd.diag(D_k_diag)], dim=1)
    mat = nd.concat(*[upper_mat, lower_mat], dim=0)
    mat_inv = nd.linalg.inverse(mat)

    approx_prod = sigma_k * v
    p_mat = nd.concat(*[nd.dot(curr_S_k.T, sigma_k * v), nd.dot(curr_Y_k.T, v)], dim=0)
    approx_prod -= nd.dot(nd.dot(nd.concat(*[sigma_k * curr_S_k, curr_Y_k], dim=1), mat_inv), p_mat)

    return approx_prod


def lbfgs_torch(args, S_k_list, Y_k_list, v):
    curr_S_k = torch.stack(S_k_list)
    curr_S_k = curr_S_k.transpose(0, 1).cpu() #(10,xxxxxx)
    print('------------------------')
    print('curr_S_k.shape', curr_S_k.shape)
    curr_Y_k = torch.stack(Y_k_list)
    curr_Y_k = curr_Y_k.transpose(0, 1).cpu() #(10,xxxxxx)
    S_k_time_Y_k = curr_S_k.transpose(0, 1) @ curr_Y_k
    S_k_time_Y_k = S_k_time_Y_k.cpu()


    S_k_time_S_k = curr_S_k.transpose(0, 1) @ curr_S_k
    S_k_time_S_k = S_k_time_S_k.cpu()
    print('S_k_time_S_k.shape', S_k_time_S_k.shape)
    R_k = np.triu(S_k_time_Y_k.numpy())
    L_k = S_k_time_Y_k - torch.from_numpy(R_k).cpu()
    sigma_k = Y_k_list[-1].view(-1,1).transpose(0, 1) @ S_k_list[-1].view(-1,1) / (S_k_list[-1].view(-1,1).transpose(0, 1) @ S_k_list[-1].view(-1,1))
    sigma_k=sigma_k.cpu()
    
    D_k_diag = S_k_time_Y_k.diagonal()
    upper_mat = torch.cat([sigma_k * S_k_time_S_k, L_k], dim=1)
    lower_mat = torch.cat([L_k.transpose(0, 1), -D_k_diag.diag()], dim=1)
    mat = torch.cat([upper_mat, lower_mat], dim=0)
    mat_inv = mat.inverse()
    print('mat_inv.shape',mat_inv.shape)
    v = v.view(-1,1).cpu()

    approx_prod = sigma_k * v
    print('approx_prod.shape',approx_prod.shape)
    print('v.shape',v.shape)
    print('sigma_k.shape',sigma_k.shape)
    print('sigma_k',sigma_k)
    p_mat = torch.cat([curr_S_k.transpose(0, 1) @ (sigma_k * v), curr_Y_k.transpose(0, 1) @ v], dim=0)
    
    approx_prod -= torch.cat([sigma_k * curr_S_k, curr_Y_k], dim=1) @ mat_inv @ p_mat
    print('approx_prod.shape',approx_prod.shape)

    return approx_prod.T

def rfa_aggregate(local_model, update_params, global_model, args, debug=False):
    args.is_select = True
    lr = 1.0
    momentum = args.momentum
    max_iter = 4
    eps = 1e-5
    ftol = 1e-6
    device = list(global_model.values())[0].device

    # Step 1: flatten global model
    global_weights = torch.cat([v.view(-1) for v in global_model.values()]).detach().cpu().numpy()

    # Step 2: compute client deltas (on CPU for numpy ops)
    all_deltas = []
    for client_state in local_model:
        delta = []
        for key in global_model:
            diff = (client_state[key] - global_model[key])  # shape match
            delta.append(diff.view(-1))
        delta = torch.cat(delta).detach().cpu().numpy()
        all_deltas.append(delta)
    all_deltas = np.array(all_deltas)  # shape: (num_clients, total_params)

    # Step 3: get per-client weights based on data size (uniform here)
    alphas = np.ones(len(local_model)) / len(local_model)

    # Step 4: apply Weiszfeld algorithm to find geometric median
    median_update = geometric_median_update(all_deltas, alphas, maxiter=max_iter, eps=eps, ftol=ftol)

    # Step 5: apply momentum update
    velocity = np.zeros_like(global_weights)
    velocity = momentum * velocity + lr * median_update
    new_weights = global_weights + velocity

    # Step 6: reconstruct new model from flattened weights
    new_state_dict = {}
    offset = 0
    for key, param in global_model.items():
        numel = param.numel()
        new_tensor = torch.tensor(new_weights[offset:offset+numel],
                                  dtype=param.dtype,
                                  device=param.device).view(param.shape)
        new_state_dict[key] = new_tensor
        offset += numel

    if debug:
        print(f"[RFA] Aggregated {len(local_model)} clients using geometric median")

    return new_state_dict

def geometric_median_update(points, alphas, maxiter=4, eps=1e-5, ftol=1e-6):
    """Weiszfeld's algorithm to compute geometric median of points with weights alphas"""
    alphas = np.asarray(alphas, dtype=points[0].dtype)
    alphas = alphas / np.sum(alphas)
    median = np.sum(points * alphas[:, None], axis=0)

    for i in range(maxiter):
        distances = np.linalg.norm(points - median, axis=1)
        distances = np.maximum(distances, eps)  # avoid divide-by-zero
        weights = alphas / distances
        weights = weights / np.sum(weights)
        new_median = np.sum(points * weights[:, None], axis=0)

        # convergence check
        if np.linalg.norm(new_median - median) < ftol:
            break
        median = new_median

    return median