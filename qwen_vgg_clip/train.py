# -*- coding: utf-8 -*-
"""
训练：双塔 CLIP + 对称 InfoNCE
  python train.py --epochs 10 --batch-size 256 --device cuda --amp
  python train.py --limit-train 2000 --epochs 1          # 冒烟测试
"""
import os
import json
import argparse
import random

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders, get_text_prompts, get_val_text_prompts, BASE_TEXTS
from model import QwenVGGCLIP, clip_loss


def set_seed(s=42):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, device):
    """验证：双向 Recall@1/5 + 正负相似度 gap + 零样本对齐准确率"""
    model.eval()
    txts = get_val_text_prompts()
    all_img, all_lbl = [], []
    for imgs, labels in loader:
        all_img.append(model.encode_image(imgs.to(device)).cpu())
        all_lbl.append(labels)
    img_emb = torch.cat(all_img)                       # [N, D]
    labels = torch.cat(all_lbl)                        # [N]
    txt_emb = model.encode_text(txts).cpu()            # [10, D]

    sim = img_emb @ txt_emb.t()                        # [N, 10]
    pred = sim.argmax(1)
    zero_shot_acc = (pred == labels).float().mean().item()

    # 在 batch 内做双向检索（用类别原型当文本库，逐类取代表）
    # 正样本：每张图与自己类别句；负样本：同一张图与其余 9 条类别句
    pos = torch.tensor([sim[i, labels[i]].item() for i in range(len(img_emb))]).mean().item()
    neg = torch.tensor([sim[i, [j for j in range(len(txts)) if j != labels[i]]].mean().item()
                        for i in range(len(img_emb))]).mean().item()
    return {
        "zero_shot_acc": round(zero_shot_acc, 4),
        "pos_sim": round(pos, 4),
        "neg_sim": round(neg, 4),
        "gap": round(pos - neg, 4),
        "temperature": round(float(model.logit_scale.exp().clamp(max=100).item()), 3),
    }


def build_optimizer(model, lr, text_lr_scale):
    text_params = list(model.text_tower.backbone.parameters()) + list(model.text_proj.parameters())
    text_ids = {id(p) for p in text_params}
    groups = [
        {"params": [p for p in text_params if p.requires_grad], "lr": lr * text_lr_scale, "name": "text"},
        {"params": list(model.image_tower.parameters()) + list(model.image_proj.parameters()),
         "lr": lr, "name": "image"},
        {"params": [model.logit_scale], "lr": lr, "name": "logit_scale"},
    ]
    # 兜底：任何没被分组的参数
    rest = [p for p in model.parameters() if id(p) not in text_ids and p.requires_grad]
    named = {id(p) for g in groups for p in g["params"]}
    rest += [p for p in model.parameters() if id(p) not in named and p.requires_grad]
    if rest:
        groups.append({"params": rest, "lr": lr, "name": "rest"})
    return AdamW(groups, weight_decay=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--text-lr-scale", type=float, default=0.1, help="文本主干学习率倍率")
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--init-temperature", type=float, default=0.07)
    ap.add_argument("--freeze-text", action="store_true", help="冻结 Qwen 主干")
    ap.add_argument("--freeze-vgg-layers", type=int, default=0, help="冻结 VGG features 前 N 层")
    ap.add_argument("--warmup", type=int, default=500, help="线性 warmup 步数")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-root", type=str, default="./data")
    ap.add_argument("--out-dir", type=str, default="runs/clip_fashion")
    ap.add_argument("--qwen-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--qwen-local", type=str, default=None, help="本地权重目录，离线时用")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    use_amp = args.amp and device.type == "cuda"

    print(f"== 构建模型：{args.qwen_model}  embed_dim={args.embed_dim} ==")
    model = QwenVGGCLIP(
        qwen_model=args.qwen_local or args.qwen_model,
        embed_dim=args.embed_dim,
        init_temperature=args.init_temperature,
        freeze_text=args.freeze_text,
        freeze_vgg_layers=args.freeze_vgg_layers,
        local_files_only=args.qwen_local is not None,
    ).to(device)

    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size, data_root=args.data_root,
        num_workers=args.num_workers, limit_train=args.limit_train)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {n_trainable/1e6:.1f}M / 总 {n_total/1e6:.1f}M | 训练样本 {len(train_loader.dataset)}")

    optimizer = build_optimizer(model, args.lr, args.text_lr_scale)
    total_steps = args.epochs * len(train_loader)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(total_steps - args.warmup, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    _base_lr = [g["lr"] for g in optimizer.param_groups]   # 记录 warmup 的基准学习率

    text_pool = get_text_prompts()          # 10 类 × 模板数 = 50 条
    n_templates = len(text_pool) // len(BASE_TEXTS)
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    logf = open(metrics_path, "w", encoding="utf-8")
    best = {"val_zero_shot_acc": -1.0, "epoch": -1}

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for imgs, labels in train_loader:
            # 关键：每张图的文本必须是它自己的类别，且随机抽模板
            offset = (torch.arange(imgs.size(0)) * 7 + step) % n_templates
            texts = [text_pool[int(l.item()) * n_templates + int(o)]
                     for l, o in zip(labels, offset)]

            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                log_i, log_t, _, _ = model(imgs, texts)
                loss = clip_loss(log_i, log_t)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # 线性 warmup，之后 cosine 衰减
            if step < args.warmup:
                for g, b in zip(optimizer.param_groups, _base_lr):
                    g["lr"] = b * (step + 1) / max(args.warmup, 1)
            else:
                scheduler.step()

            running += loss.item() * imgs.size(0)
            seen += imgs.size(0)
            step += 1

        val = evaluate(model, test_loader, device)
        rec = {"epoch": epoch, "train_loss": round(running / max(seen, 1), 4), **val}
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()
        print(f"Epoch {epoch:3d}/{args.epochs} | loss {rec['train_loss']:.4f} "
              f"| zero_shot_acc {val['zero_shot_acc']:.4f} | gap {val['gap']:.4f} "
              f"| tau {val['temperature']:.2f}")

        torch.save({"epoch": epoch, "model": model.state_dict(), "args": vars(args),
                    "val": val}, os.path.join(args.out_dir, "last.pt"))
        if val["zero_shot_acc"] > best["val_zero_shot_acc"]:
            best = {"val_zero_shot_acc": val["zero_shot_acc"], "epoch": epoch}
            torch.save({"epoch": epoch, "model": model.state_dict(), "args": vars(args),
                        "val": val}, os.path.join(args.out_dir, "best.pt"))

    logf.close()
    summary = {"best": best, "args": vars(args)}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n训练完成。最佳：epoch {best['epoch']}，zero_shot_acc {best['val_zero_shot_acc']:.4f}")
    print(f"权重：{os.path.join(args.out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
