# -*- coding: utf-8 -*-
"""
Fashion-MNIST 数据 + 10 类中文文本构造
文本就是你要求的： "这是T恤" "这是运动鞋" ... 
"""
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# -------------------- 文本构造 --------------------
# Fashion-MNIST 官方 10 类顺序
BASE_TEXTS = [
    "这是T恤",      # 0 T-shirt/top
    "这是裤子",      # 1 Trouser
    "这是毛衣",      # 2 Pullover
    "这是连衣裙",    # 3 Dress
    "这是外套",      # 4 Coat
    "这是凉鞋",      # 5 Sandal
    "这是衬衫",      # 6 Shirt
    "这是运动鞋",    # 7 Sneaker
    "这是包",        # 8 Bag
    "这是短靴",      # 9 Ankle boot
]

# 训练时用的模板增广，让文本侧不只 10 种固定句式
# 注意：BASE_TEXTS 本身已带"这是"，模板里不要再叠"这是"
TEXT_TEMPLATES = [
    "{}",                    # 裸句：这是运动鞋
    "{}, 正面视角",           # 这是运动鞋, 正面视角
    "{}, 平铺拍摄",           # 这是运动鞋, 平铺拍摄
    "{}, 商品实拍图",         # 这是运动鞋, 商品实拍图
    "{}, 细节清晰",           # 这是运动鞋, 细节清晰
]


def get_text_prompts():
    """训练集文本池：10 类 × 5 模板 = 50 条"""
    prompts = []
    for txt in BASE_TEXTS:
        for tpl in TEXT_TEMPLATES:
            prompts.append(tpl.format(txt))
    return prompts


def get_val_text_prompts():
    """验证/推理用的固定裸句：10 条，与 BASE_TEXTS 一一对应"""
    return list(BASE_TEXTS)


# -------------------- 图像数据 --------------------
# VGG 是在 ImageNet 上预训练的，必须做同样的归一化；单通道扩成 3 通道
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class To3Channel(object):
    """输入必须是 ToTensor 之后的 [1,H,W] Tensor，复制成 [3,H,W] 喂 VGG"""

    def __call__(self, img):
        return img.repeat(3, 1, 1)


def get_transforms():
    train_tf = transforms.Compose([
        transforms.ToTensor(),                                # PIL -> [1,28,28] float
        To3Channel(),                                         # -> [3,28,28]
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),  # 必加增强
        transforms.RandomHorizontalFlip(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        To3Channel(),
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, test_tf


def get_dataloaders(batch_size=128, data_root="./data", num_workers=2, limit_train=None):
    train_tf, test_tf = get_transforms()
    train_ds = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=train_tf)
    test_ds = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=test_tf)

    if limit_train is not None:
        train_ds = torch.utils.data.Subset(train_ds, list(range(min(limit_train, len(train_ds)))))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# 推理时用的单图预处理（输入是 PIL.Image，灰度或 RGB 都能吃）
def get_infer_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
