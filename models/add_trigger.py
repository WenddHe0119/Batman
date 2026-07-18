# -*- coding = utf-8 -*-
import copy

import cv2
import torch
import numpy as np
import torch.nn.functional as F

def add_trigger(args, image, test=False):
    pixel_max = max(1,torch.max(image))
    trigger_position = [
        [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 5], [0, 0, 6],
        [0, 2, 0], [0, 2, 1], [0, 2, 2], [0, 2, 4], [0, 2, 5], [0, 2, 6], ]

    trigger_value = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ]

    if (args.attack == 'dba' or args.attack == 'dba_BM') and test == False:
        if args.dba_class == 0:
            # image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX + 0:args.triggerX + size] = pixel_max
            image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX + 0:args.triggerX + 2] = pixel_max
        elif args.dba_class == 1:
            # image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX+size+gap:args.triggerX +size+gap+size] = pixel_max
            image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX + 2:args.triggerX + 5] = pixel_max
        elif args.dba_class == 2:
            # image[:, args.triggerY + 2+gap:args.triggerY + 2+gap+2, args.triggerX + 0:args.triggerX + size] = pixel_max
            image[:, args.triggerY + 2:args.triggerY + 5, args.triggerX + 0:args.triggerX + 2] = pixel_max
        elif args.dba_class == 3:
            # image[:, args.triggerY + 2+gap:args.triggerY + 2+gap+2, args.triggerX +size+gap:args.triggerX +size+gap+size] = pixel_max
            image[:, args.triggerY + 2:args.triggerY + 5, args.triggerX + 2:args.triggerX + 5] = pixel_max
        args.save_img(image)
        return image
    if (args.attack == 'dba' or args.attack == 'dba_BM') and test == True:
        image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX + 0:args.triggerX + 2] = pixel_max
        image[:, args.triggerY + 0:args.triggerY + 2, args.triggerX + 2:args.triggerX + 5] = pixel_max
        image[:, args.triggerY + 2:args.triggerY + 5, args.triggerX + 0:args.triggerX + 2] = pixel_max
        image[:, args.triggerY + 2:args.triggerY + 5, args.triggerX + 2:args.triggerX + 5] = pixel_max

        return image
    if args.trigger == 'square':
        pixel_max = torch.max(image) if torch.max(image) > 1 else 1

        if args.dataset == 'cifar':
            pixel_max = 1
        image[:, args.triggerY:args.triggerY + 5, args.triggerX:args.triggerX + 5] = pixel_max
    elif args.trigger == 'pattern':
        pixel_max = torch.max(image) if torch.max(image) > 1 else 1
        image[:, args.triggerY + 0, args.triggerX + 0] = pixel_max
        image[:, args.triggerY + 1, args.triggerX + 1] = pixel_max
        image[:, args.triggerY - 1, args.triggerX + 1] = pixel_max
        image[:, args.triggerY + 1, args.triggerX - 1] = pixel_max
    elif args.trigger == 'watermark':
        if args.watermark is None:
            args.watermark = cv2.imread('./utils/watermark.png', cv2.IMREAD_GRAYSCALE)
            args.watermark = cv2.bitwise_not(args.watermark)
            args.watermark = cv2.resize(args.watermark, dsize=image[0].shape, interpolation=cv2.INTER_CUBIC)
            pixel_max = np.max(args.watermark)
            args.watermark = args.watermark.astype(np.float64) / pixel_max
            # cifar [0,1] else max>1
            pixel_max_dataset = torch.max(image).item() if torch.max(image).item() > 1 else 1
            args.watermark *= pixel_max_dataset
        max_pixel = max(np.max(args.watermark), torch.max(image))
        image += args.watermark
        image[image > max_pixel] = max_pixel
    elif args.trigger == 'apple':
        if args.apple is None:
            args.apple = cv2.imread('./utils/apple.png', cv2.IMREAD_GRAYSCALE)
            args.apple = cv2.bitwise_not(args.apple)
            args.apple = cv2.resize(args.apple, dsize=image[0].shape, interpolation=cv2.INTER_CUBIC)
            pixel_max = np.max(args.apple)
            args.apple = args.apple.astype(np.float64) / pixel_max
            # cifar [0,1] else max>1
            pixel_max_dataset = torch.max(image).item() if torch.max(image).item() > 1 else 1
            args.apple *= pixel_max_dataset
        max_pixel = max(np.max(args.apple), torch.max(image))
        image += args.apple
        image[image > max_pixel] = max_pixel
    elif args.trigger == 'hallokitty':
        if args.hallokitty is None:
            args.hallokitty = cv2.imread('./utils/halloKitty.png')
            pixel_max = np.max(args.hallokitty)
            args.hallokitty = args.hallokitty.astype(np.float64) / pixel_max
            args.hallokitty = torch.from_numpy(args.hallokitty)
            # cifar [0,1] else max>1
            pixel_max_dataset = torch.max(image).item() if torch.max(image).item() > 1 else 1
            args.hallokitty *= pixel_max_dataset
        image = args.hallokitty * 0.5 + image * 0.5
        max_pixel = max(torch.max(args.hallokitty), torch.max(image))
        image[image > max_pixel] = max_pixel
    # save the most recent backdoor image in test dataset
    # args.save_img(image)
    elif args.trigger == 'base_attack':
        for pos_index in range(0, len(trigger_position)):
            pos = trigger_position[pos_index]
            image[pos[0]][pos[1]][pos[2]] = trigger_value[pos_index]
    return image

def pgd_attack(model, images, labels, epsilon=4. / 255., alpha=4. / 255., num_iter=5):
    adv_images = images.clone().detach() + torch.zeros_like(images).uniform_(-epsilon, epsilon)
    adv_images = torch.clamp(adv_images, min=0, max=1)

    # 保证 adv_images 在和模型一样的设备上
    device = next(model.parameters()).device
    adv_images = adv_images.to(device)
    images = images.to(device)
    labels = labels.to(device)

    for _ in range(num_iter):
        torch.cuda.empty_cache()
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        adv_images = adv_images + alpha * torch.sign(adv_images.grad)
        eta = torch.clamp(adv_images - images, min=-epsilon, max=epsilon)
        adv_images = torch.clamp(images + eta, min=0, max=1)
        adv_images = adv_images.detach().clone()
        torch.cuda.empty_cache()

    return adv_images

def generate_poison_batch(net=None, loader=None, args=None, poison_ratio=None, target_label=None, device=None, Train=True):
    if args.model != 'cnn':
        class Autoencoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 16, 3, stride=2, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(16, 32, 3, stride=2, padding=1),
                    torch.nn.ReLU(),
                )
                self.decoder = torch.nn.Sequential(
                    torch.nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
                    torch.nn.Sigmoid()
                )

            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return decoded
    else:
        class Autoencoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 1x28x28 → 16x14x14
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16x14x14 → 32x7x7
                    torch.nn.ReLU()
                )
                self.decoder = torch.nn.Sequential(
                    torch.nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                    # 32x7x7 → 16x14x14
                    torch.nn.ReLU(),
                    torch.nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                    # 16x14x14 → 1x28x28
                    torch.nn.Sigmoid()
                )

            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return decoded
    model = copy.deepcopy(net)
    trigger_gen = Autoencoder().to(device)
    gen_optimizer = torch.optim.Adam(trigger_gen.parameters(), lr=1e-1)
    loss_func = torch.nn.CrossEntropyLoss()

    def trigger_gen_trainer(client, loacl_dataset, target_label):
        device = next(client.parameters()).device
        client.train()
        trigger_gen.train()
        trigger_gen.to(device)

        for batch_idx, (clean_data, clean_label) in enumerate(loacl_dataset):
            torch.cuda.empty_cache()
            clean_data = clean_data.to(device)
            clean_label = clean_label.to(device)

            gen_optimizer.zero_grad()
            adv_imgs = pgd_attack(client, clean_data, clean_label)

            gen_trigger = trigger_gen(clean_data) / 255. * 4.  # 现在输入和模型都在 device 上
            pred = client(adv_imgs + gen_trigger)

            loss = loss_func(pred, torch.full([clean_label.size(0)], target_label, device=device, dtype=torch.long))
            loss.backward()
            gen_optimizer.step()
            torch.cuda.empty_cache()

    def use_badpfl(model, dataset_loader, target_label, poison_ratio):
        poisoned_images_list = []
        poisoned_labels_list = []
        trigger_gen_trainer(model, dataset_loader, target_label)
        for batch_idx, (images, labels) in enumerate(dataset_loader):
            device = next(model.parameters()).device

            # 将所有张量搬到设备上
            images = images.to(device)
            labels = labels.to(device)

            poison_data = pgd_attack(model, images.clone(), labels).detach()

            # 加 trigger
            with torch.no_grad():
                gen_trigger = trigger_gen(images).to(device) / 255. * 4.  # ✅ 保证 gen_trigger 在 device

            # 随机掩码也放到正确设备上
            poison_mask = torch.rand(labels.size(0), device=device) <= poison_ratio
            poison_mask_float = poison_mask.view(-1, 1, 1, 1).float()  # ✅ 仍在 device

            # 生成 poisoned 图像和标签
            poisoned = poison_mask_float * (poison_data + gen_trigger) + (1.0 - poison_mask_float) * images
            poisoned = torch.clamp(poisoned, 0, 1)

            # 生成 poisoned 标签（也要用 device）
            poison_labels = torch.full_like(labels, target_label, device=device)
            poisoned_labels = poison_mask.float() * poison_labels + (1.0 - poison_mask.float()) * labels
            poisoned_labels = poisoned_labels.long()

            # 添加到列表中
            poisoned_images_list.append(poisoned.cpu().detach())
            poisoned_labels_list.append(poisoned_labels.cpu().detach())

            # 拼接完整中毒数据
        all_poisoned_images = torch.cat(poisoned_images_list, dim=0)
        all_poisoned_labels = torch.cat(poisoned_labels_list, dim=0)

        return all_poisoned_images, all_poisoned_labels

    if Train:
        poisoned_images, poisoned_labels = use_badpfl(model, loader, target_label, poison_ratio)
    else:
        poisoned_images, poisoned_labels = use_badpfl(model, loader, target_label, 1.0)
    # 创建新的 DataLoader（如用于 test_img 测试）
    poisoned_dataset = torch.utils.data.TensorDataset(poisoned_images, poisoned_labels)
    poisoned_loader = torch.utils.data.DataLoader(poisoned_dataset, batch_size=args.bs, shuffle=False)
    return poisoned_loader