"""
CartPole A2C — 网络定义
★ 核心：Actor 与 Critic 共享主干网络（Shared Backbone），只有后三层各自独立

共享主干的好处：
  1. 参数效率：特征提取层学一次，两个任务共用
  2. 表征一致：策略和价值看到的是同一套特征，训练更稳定
  3. 正则效果：Critic 的梯度会塑造主干，间接帮助 Actor 学到更好的状态表示

结构：
  Input(4)
     │
  ┌──┴──────────────────┐
  │  Shared Backbone    │  ← 两个网络共用同一个实例
  │  Linear(4→128)      │
  │  LayerNorm + ReLU   │
  │  Linear(128→128)    │
  │  LayerNorm + ReLU   │
  └──┬──────────────────┘
     │ feature(128)
     ├──────────────────┐
     ▼                  ▼
  Actor Head         Critic Head   ← 各 3 层，参数独立
  Linear(128→128)    Linear(128→128)
  LN + ReLU          LN + ReLU
  Linear(128→64)     Linear(128→64)
  ReLU               ReLU
  Linear(64→2)       Linear(64→1)
  → logits           → V(s)
"""
import numpy as np
import torch
import torch.nn as nn

from config import Config


def init_weights(m):
    """正交初始化 + 零偏置"""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
        nn.init.zeros_(m.bias)


class SharedBackbone(nn.Module):
    """共享特征提取主干：Actor 和 Critic 共用同一个实例"""

    def __init__(self, state_dim=Config.STATE_DIM,
                 hidden_layers=Config.SHARED_LAYERS):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            if Config.USE_LAYER_NORM:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.feature_dim = in_dim
        self.apply(init_weights)

    def forward(self, x):
        return self.net(x)


class ActorHead(nn.Module):
    """Actor 后三层：输出动作 logits"""

    def __init__(self, feature_dim, hidden_layers=Config.HEAD_LAYERS,
                 action_dim=Config.ACTION_DIM):
        super().__init__()
        layers = []
        in_dim = feature_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            if Config.USE_LAYER_NORM:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, feat):
        return self.net(feat)


class CriticHead(nn.Module):
    """Critic 后三层：输出标量状态价值 V(s)"""

    def __init__(self, feature_dim, hidden_layers=Config.HEAD_LAYERS):
        super().__init__()
        layers = []
        in_dim = feature_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            if Config.USE_LAYER_NORM:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, feat):
        return self.net(feat).squeeze(-1)


class ActorCriticNet(nn.Module):
    """把共享主干 + 两个独立 head 组装成一个模块"""

    def __init__(self):
        super().__init__()
        self.backbone = SharedBackbone()
        self.actor_head = ActorHead(self.backbone.feature_dim)
        self.critic_head = CriticHead(self.backbone.feature_dim)

    def forward(self, x):
        feat = self.backbone(x)
        logits = self.actor_head(feat)
        value = self.critic_head(feat)
        return logits, value
