import torch
import torch.nn as nn
import torch.nn.functional as F
from models.UNet import UNet

def generate_iba_poison_batch(net=None, loader=None, args=None, poison_ratio=None, target_label=None, device=None, Train=True):
    device = device or args.device
    model = net.eval()  # global model
    trigger_gen = UNet(out_channel=3).to(device)
    optimizer = torch.optim.Adam(trigger_gen.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    target_transform = lambda x: torch.ones_like(x) * target_label
    clip_image = lambda x: torch.clamp(x, -1.0, 1.0)

    def train_trigger_generator(model, dataloader, target_label):
        trigger_gen.train()
        model.eval()
        for epoch in range(2):
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                targets = target_transform(labels).long()
                noise = trigger_gen(images) * 0.02
                adv_images = clip_image(images + noise)

                logits = model(adv_images)
                loss = loss_fn(logits, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def apply_iba_poison(model, dataloader, target_label, poison_ratio):
        trigger_gen.eval()
        model.eval()
        poisoned_images_list, poisoned_labels_list = [], []

        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            # Followed by IBA on CIFAR-10
            noise = trigger_gen(images) * 0.3
            adv_images = clip_image(images + noise)
            targets = target_transform(labels).long()

            if Train:
                # 随机掩码注入
                mask = torch.rand(labels.shape[0], device=device) <= poison_ratio
                mask_f = mask.view(-1, 1, 1, 1).float()
                poison_images = mask_f * adv_images + (1 - mask_f) * images
                poison_labels = mask * targets + (~mask) * labels
            else:
                # 测试时全体注入
                poison_images = adv_images
                poison_labels = targets

            poisoned_images_list.append(poison_images.detach().cpu())
            poisoned_labels_list.append(poison_labels.detach().cpu())

        all_images = torch.cat(poisoned_images_list)
        all_labels = torch.cat(poisoned_labels_list)

        poisoned_dataset = torch.utils.data.TensorDataset(all_images, all_labels)
        poisoned_loader = torch.utils.data.DataLoader(poisoned_dataset, batch_size=args.bs, shuffle=False)
        return poisoned_loader

    if Train:
        train_trigger_generator(model, loader, target_label)
        return apply_iba_poison(model, loader, target_label, poison_ratio)
    else:
        return apply_iba_poison(model, loader, target_label, poison_ratio=1.0)
