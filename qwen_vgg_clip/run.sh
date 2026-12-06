#!/bin/bash
# ====== 按需修改 ======
DEVICE="cuda"                       # 没 GPU 改 cpu
QWEN_LOCAL=""                       # 离线时填本地权重目录，如 /models/Qwen3-Embedding-0.6B
EPOCHS=10
BATCH=256
# ======================

set -e
cd "$(dirname "$0")"

QL=""
if [ -n "$QWEN_LOCAL" ]; then QL="--qwen-local $QWEN_LOCAL"; fi

echo ">>> 1/3 训练"
python train.py --epochs $EPOCHS --batch-size $BATCH --device $DEVICE --amp $QL

CKPT="runs/clip_fashion/best.pt"

echo ">>> 2/3 推理：输入图片 -> 返回文本描述"
if [ -d "myimgs" ]; then
  python inference.py --image-dir myimgs --ckpt "$CKPT" --device $DEVICE $QL
elif [ -f "test.png" ]; then
  python inference.py --image test.png --ckpt "$CKPT" --device $DEVICE $QL
else
  echo "    （把测试图放成 test.png，或建个 myimgs/ 目录放多张图，即可跑推理）"
fi

echo ">>> 3/3 产物"
ls -lh runs/clip_fashion/ inference/ 2>/dev/null || true
