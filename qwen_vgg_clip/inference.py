# -*- coding: utf-8 -*-
"""
推理（你要求的方向）：输入图片 -> 返回文本描述
  python inference.py --image test.png --ckpt runs/clip_fashion/best.pt
  python inference.py --image-dir ./myimgs --ckpt runs/clip_fashion/best.pt
可选 --text "这是运动鞋" 时，额外打印该文本与图片的相似度。
"""
import os
import json
import argparse

import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import BASE_TEXTS, get_val_text_prompts, get_infer_transform
from model import QwenVGGCLIP


def load_model(ckpt_path, device, embed_dim, qwen_local=None):
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    model = QwenVGGCLIP(
        qwen_model=qwen_local or args.get("qwen_local") or args.get("qwen_model") or "Qwen/Qwen3-Embedding-0.6B",
        embed_dim=args.get("embed_dim", embed_dim),
        init_temperature=args.get("init_temperature", 0.07),
        freeze_text=args.get("freeze_text", False),
        freeze_vgg_layers=args.get("freeze_vgg_layers", 0),
        local_files_only=qwen_local is not None,
    ).to(device)
    state = ckpt["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] 缺失参数 {len(missing)} 个，例：{missing[:3]}")
    if unexpected:
        print(f"[warn] 多余参数 {len(unexpected)} 个，例：{unexpected[:3]}")
    model.eval()
    return model


@torch.no_grad()
def image_to_text(model, pil_image, device, topk=10):
    """一张图 -> 10 类描述的概率分布"""
    tf = get_infer_transform()
    x = tf(pil_image.convert("RGB")).unsqueeze(0).to(device)
    img_emb = model.encode_image(x)                      # [1, D] 已 L2
    txt_emb = model.encode_text(get_val_text_prompts())  # [10, D] 已 L2

    sims = (img_emb @ txt_emb.t())[0]                    # [10]
    tau = float(model.logit_scale.exp().clamp(max=100).item())
    probs = torch.softmax(sims * tau, dim=-1)            # 用学到的温度还原成概率
    order = torch.argsort(probs, descending=True)

    results = [{"text": BASE_TEXTS[i],
                "similarity": round(float(sims[i]), 4),
                "probability": round(float(probs[i]), 4)} for i in order.tolist()]
    return results, pil_image


def draw(pil_image, results, out_path):
    top = results[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ax1.imshow(pil_image.convert("L"), cmap="gray")
    ax1.set_title(f"输入图片\n→ {top['text']}  ({top['probability']*100:.1f}%)", fontsize=13)
    ax1.axis("off")

    labels = [r["text"] for r in results[::-1]]
    vals = [r["probability"] for r in results[::-1]]
    colors = ["#2E86C1" if i == len(vals) - 1 else "#AED6F1" for i in range(len(vals))]
    ax2.barh(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax2.text(v + 0.005, i, f"{v*100:.1f}%", va="center", fontsize=9)
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("Probability")
    ax2.set_title("Image → Text 相似度分布", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, help="单张图片路径")
    ap.add_argument("--image-dir", type=str, help="整个目录批量推理")
    ap.add_argument("--ckpt", type=str, default="runs/clip_fashion/best.pt")
    ap.add_argument("--text", type=str, default=None, help="可选：指定一条文本，打印与其相似度")
    ap.add_argument("--out-dir", type=str, default="inference")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--qwen-local", type=str, default=None)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    if not args.image and not args.image_dir:
        ap.error("需要 --image 或 --image-dir")

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    model = load_model(args.ckpt, device, args.embed_dim, args.qwen_local)

    files = []
    if args.image:
        files.append(args.image)
    if args.image_dir:
        for f in sorted(os.listdir(args.image_dir)):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                files.append(os.path.join(args.image_dir, f))

    summary = {}
    for idx, path in enumerate(files, 1):
        img = Image.open(path)
        results, pil = image_to_text(model, img, device, args.topk)
        stem = os.path.splitext(os.path.basename(path))[0]
        png = os.path.join(args.out_dir, f"retrieval_{idx}_{stem}.png")
        draw(pil, results, png)

        print(f"\n=== [{idx}/{len(files)}] {os.path.basename(path)} → 描述 ===")
        for i, r in enumerate(results, 1):
            bar = "■" * int(r["probability"] * 20)
            print(f"  {i:2d}. {r['text']:<8s} {r['probability']*100:6.2f}%  sim={r['similarity']:.4f} {bar}")
        print(f"  可视化：{png}")
        summary[os.path.basename(path)] = results

        if args.text:
            te = model.encode_text([args.text])
            ie = model.encode_image(get_infer_transform()(pil.convert("RGB")).unsqueeze(0).to(device))
            s = float((ie @ te.t())[0])
            print(f"  [指定文本] 「{args.text}」相似度 = {s:.4f}")

    with open(os.path.join(args.out_dir, "image_to_text.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{os.path.join(args.out_dir, 'image_to_text.json')}")


if __name__ == "__main__":
    main()
