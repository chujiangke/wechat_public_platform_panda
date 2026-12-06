# Qwen3-Embedding-0.6B + VGG16-BN 双塔 CLIP（Fashion-MNIST 10 类）

## 结构
```
"这是运动鞋" ─▶ Qwen3-Embedding-0.6B ─▶ last-token池化 ─▶ LayerNorm ─▶ Linear(1024→256) ─▶ L2 ─┐
                                                                                              ├─▶ exp(τ)·I·Tᵀ ─▶ 对称InfoNCE
28×28灰度 ─▶ 3通道 ─▶ resize224 ─▶ VGG16-BN features ─▶ avgpool(7×7) ─▶ 25088 ─▶ FC(→8192) ─▶ FC(→4096) ─▶ LayerNorm ─▶ Linear(4096→256) ─▶ L2 ─┘
```
- 两塔先各自 L2 归一化到单位超球面（点积=余弦相似度），再进同一 256 维空间做对比。
- 图像塔 FC 为平滑漏斗 25088→8192→4096（与 VGG classifier 维度不匹配，**随机初始化**，
  收敛起点比拷贝预训练权重的 25088→4096 版本慢，前期 loss 偏高属正常）。
- `logit_scale = log(1/0.07)` 可学习，clamp 上限 100 防 exp 溢出。
- 损失 = (image→text 交叉熵 + text→image 交叉熵)/2，正样本是 batch 对角线。

## 文本构造（dataset.py）
10 条裸句 + 4 种后缀模板 = 50 条训练文本；**每张图的文本固定取它自己那一类**（train.py 里按 label 索引），
模板按 `(样本序号*7 + step) % 5` 轮转，保证同一类在一个 batch 内不会全是同一句式。
T恤/裤子/毛衣/连衣裙/外套/凉鞋/衬衫/运动鞋/包/短靴

## 运行
```bash
pip install -r requirements.txt
bash run.sh                                   # 改里面 DEVICE / QWEN_LOCAL / EPOCHS
# 分步（T4 16GB 显存推荐：冻结文本主干 + batch 64）：
python train.py --epochs 10 --batch-size 64 --device cuda --freeze-text --amp \
       --qwen-local /models/Qwen3-Embedding-0.6B
# 微调文本主干（显存需求大，≈ 750M 可训练参数）：
python train.py --epochs 10 --batch-size 256 --device cuda --amp \
       --qwen-local /models/Qwen3-Embedding-0.6B
python inference.py --image test.png --ckpt runs/clip_fashion/best.pt
python inference.py --image-dir myimgs --ckpt runs/clip_fashion/best.pt   # 批量
```

## 训练日志（train.py）
- 每轮开始打印步数与 batch：`== Epoch 1/10 开始：938 步 x batch 64 ==`
- 每 `--log-interval`（默认 50）步打印：步进度、当前/平均 loss、图像侧 lr、吞吐 img/s、本轮剩余时间
- 每轮结束打印耗时、累计训练时间与验证指标；逐轮指标同时写 `metrics.jsonl`

## 推理方向：图片 → 文本描述
`inference.py` 输入一张图，输出 10 类描述的概率分布 + 柱状图：
```
=== [1/1] test.png → 描述 ===
   1. 这是运动鞋    96.31%  sim=0.7124 ■■■■■■■■■■■■■■■■■■■■
   2. 这是凉鞋       3.02%  sim=0.3812 ■
   ...
```
产物：`inference/retrieval_*.png`、`inference/image_to_text.json`

## 验证指标（train.py 内 evaluate）
双向 zero-shot 分类准确率（10 类原型句）、正/负样本相似度与 gap、学到的温度，逐轮写 `metrics.jsonl`。

## 关键参数
| 参数 | 作用 |
|---|---|
| `--freeze-text` | 冻结 Qwen 主干（可训练 ≈255M→118M 级），显存紧张时开；T4 推荐 |
| `--freeze-vgg-layers N` | 冻结 VGG features 前 N 层（共 44 个子模块），24≈冻到 conv4 末尾 |
| `--embed-dim` | 共享空间维度，默认 256 |
| `--init-temperature` | 温度初值，默认 0.07 |
| `--text-lr-scale` | 文本主干学习率倍率，默认 0.1 |
| `--log-interval` | 训练进度打印间隔（步），默认 50 |
| `--limit-train` | 只取前 N 张，冒烟测试用 |

## 注意
- **transformers >= 4.51**，低版本加载 Qwen3 会 `KeyError: 'qwen3'`。
- 离线时文本塔自动退化为**同结构随机初始化的兜底塔**（控制台有 warn），流程能跑但语义无效，别拿它当结论。
- VGG 权重首次运行需联网下载（或预先放到 `~/.cache/torch/hub/checkpoints/`）。
- **显存账本**：每个可训练参数约 16 字节（fp32 权重+梯度+AdamW 两阶动量）。全量微调
  ≈850M 参数需 ~13.6GB 静态显存，16GB 卡必 OOM；`--freeze-text` 后 ≈255M 约 4GB，
  叠加激活值即可安全训练。OOM 时降 batch 或加冻结。
- CLI 参数用 kebab（`--freeze-text`），代码里访问用下划线（`args.freeze_text`），
  写成 `args.freeze-text` 会被 Python 解析为减法而报 AttributeError。
