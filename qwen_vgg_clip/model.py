# -*- coding: utf-8 -*-
"""
双塔 CLIP：
  文本塔 Qwen3-Embedding-0.6B (hidden=1024) -- LN -- Linear(1024->embed_dim) -- L2
  图像塔 VGG16-BN features -- avgpool(7x7) -- flatten(25088) -- FC(25088->4096, 预训练初始化) -- 4096 -- LN -- Linear(4096->embed_dim) -- L2
  相似度 = exp(logit_scale) * I · T^T   （对称 InfoNCE）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, AutoTokenizer
    _HAS_TF = True
except Exception:  # pragma: no cover
    _HAS_TF = False

import torchvision.models as models


def last_token_pool(hidden_states, attention_mask):
    """Qwen3-Embedding 官方 pooling：last-token + 左 padding，不是 mean pooling"""
    if attention_mask[:, -1].sum() == attention_mask.shape[0]:  # 左 padding
        return hidden_states[:, -1]
    idx = attention_mask.sum(dim=1) - 1
    return hidden_states[torch.arange(hidden_states.shape[0], device=hidden_states.device), idx]


class _FallbackTextTower(nn.Module):
    """离线 / 无 transformers 时的同结构兜底塔，仅用于跑通流程，语义无效"""

    def __init__(self, vocab=32000, hidden=1024):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.hidden_size = hidden
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        h = self.emb(input_ids)
        return type("O", (), {"last_hidden_state": h})()


class QwenTextTower(nn.Module):
    """文本塔：Qwen3-Embedding-0.6B + last-token pooling"""

    def __init__(self, model_name="Qwen/Qwen3-Embedding-0.6B", freeze_backbone=False,
                 local_files_only=False):
        super().__init__()
        self.name = model_name
        self.failed = False
        if not _HAS_TF:
            self.failed = True
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
            self.hidden_size = cfg.hidden_size
            self.backbone = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, padding_side="left", local_files_only=local_files_only)
            # Qwen3-Embedding 是 CausalLM 类权重，部分版本要用 AutoModelForCausalLM
            if not hasattr(self.backbone, "last_hidden_state"):
                pass
        except Exception as e:
            print(f"[warn] 加载 {model_name} 失败：{e}\n       退化为随机初始化的兜底文本塔（语义无效，仅跑通流程）")
            self.failed = True
            self.backbone = _FallbackTextTower()
            self.hidden_size = 1024
            self.tokenizer = None

        if freeze_backbone and not self.failed:
            for p in self.backbone.parameters():
                p.requires_grad = False

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def tokenize(self, texts, max_length=64):
        """texts -> input_ids/attention_mask [batch, seq]（Qwen3-Embedding 用左 padding）"""
        if self.tokenizer is None:
            # 无 tokenizer：退化成 hash 成 id，仅保证能跑
            ids = [[abs(hash(t)) % 32000 for t in texts]]
            return {"input_ids": torch.tensor(ids, device=self.device),
                    "attention_mask": torch.ones(len(texts), 1, dtype=torch.long, device=self.device)}
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def forward(self, texts):
        """句列表 -> 句向量 [batch, hidden]

        形状变化 pipeline（以 batch=4、最长句 12 token、hidden=1024 为例）：
            tokenize:  texts -> input_ids [4, 12] + attention_mask [4, 12]
            backbone:  Transformer 逐位置编码 -> last_hidden_state [4, 12, 1024]
            last_token_pool: 沿 seq 维取"最后一个真实 token"的位置
                             （左 padding 直接取 [:, -1]；右 padding 按
                             attention_mask.sum(dim=1)-1 逐行索引）
                             -> [4, 1024]
        即 [batch, seq, dim] -> [batch, dim]：塌缩的是 seq 维，
        每句挑 1 个位置、其 1024 维向量原样保留——因果模型最后
        一个 token 已看完全句，它的向量即整句摘要。
        """
        enc = self.tokenize(texts)
        out = self.backbone(**enc)
        h = last_token_pool(out.last_hidden_state, enc["attention_mask"])
        return h


class VGGImageTower(nn.Module):
    """图像塔：VGG16-BN features + avgpool(7x7) + 两段 FC（25088→8192→4096），输出 4096 维表征"""

    def __init__(self, freeze_layers=0, weights="IMAGENET1K_V1"):
        super().__init__()
        vgg = models.vgg16_bn(weights=weights)
        feats = list(vgg.features.children())          # 共 44 个子模块（含 ReLU）
        if freeze_layers > 0:
            for m in feats[:freeze_layers]:
                for p in m.parameters():
                    p.requires_grad = False
        self.features = nn.Sequential(*feats)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))   # VGG 原版 avgpool：512x7x7 -> 展平 25088
        # 平滑漏斗：25088 -> 8192 -> 4096
        # 注意：中间维度 8192 与 VGG classifier[0]/[3] (4096) 不匹配，两层均随机初始化
        self.fc = nn.Sequential(
            nn.Linear(25088, 8192), nn.ReLU(inplace=True), nn.Dropout(0.0),
            nn.Linear(8192, 4096), nn.ReLU(inplace=True), nn.Dropout(0.0),
        )
        self.out_dim = 4096

    def forward(self, x):
        h = self.features(x)
        h = self.pool(h).flatten(1)
        return self.fc(h)


class QwenVGGCLIP(nn.Module):
    def __init__(self, qwen_model="Qwen/Qwen3-Embedding-0.6B", embed_dim=256,
                 init_temperature=0.07, freeze_text=False, freeze_vgg_layers=0,
                 local_files_only=False):
        super().__init__()
        self.text_tower = QwenTextTower(qwen_model, freeze_backbone=freeze_text,
                                        local_files_only=local_files_only)
        self.image_tower = VGGImageTower(freeze_layers=freeze_vgg_layers)

        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.text_tower.hidden_size),
            nn.Linear(self.text_tower.hidden_size, embed_dim, bias=False),
        )
        self.image_proj = nn.Sequential(
            nn.LayerNorm(self.image_tower.out_dim),
            nn.Linear(self.image_tower.out_dim, embed_dim, bias=False),
        )
        # 可学习温度，clamp 100 防 exp 溢出
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1.0 / init_temperature)))

    # ---------- 编码 ----------
    def encode_text(self, texts, normalize=True):
        h = self.text_tower(texts) if isinstance(texts, (list, tuple, str)) else texts
        if isinstance(h, torch.Tensor) and h.dim() == 2 and h.size(1) == self.image_proj[1].out_features:
            pass  # 已经是投影后的（不会走到）
        else:
            h = self.text_proj(h)
        return F.normalize(h, dim=-1) if normalize else h

    def encode_image(self, images, normalize=True):
        h = self.image_proj(self.image_tower(images))
        return F.normalize(h, dim=-1) if normalize else h

    # ---------- 训练前向 ----------
    def forward(self, images, texts):
        img_emb = self.encode_image(images)                 # [B, D] 已 L2
        txt_emb = self.encode_text(texts)                   # [B, D] 已 L2
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_per_image = scale * img_emb @ txt_emb.t()    # [B, B]
        return logits_per_image, logits_per_image.t(), img_emb, txt_emb


def clip_loss(logits_per_image, logits_per_text):
    """对称 InfoNCE：对角线为正样本"""
    b = logits_per_image.size(0)
    labels = torch.arange(b, device=logits_per_image.device)
    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    return (loss_i + loss_t) / 2
