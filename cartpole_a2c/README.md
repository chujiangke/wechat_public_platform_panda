# CartPole A2C（共享主干）

以 [cartpole_reinforce](../cartpole_reinforce/) 为模板改造的 **A2C（Advantage Actor-Critic）** 工程。
核心特点：**Actor 与 Critic 共享主干网络，只有后三层各自独立**。

## 共享主干结构

```
  Input(4)
     │
  ┌──┴──────────────────┐
  │  Shared Backbone    │  ← 两个网络共用同一份参数（1 个实例）
  │  Linear(4→128)      │
  │  LayerNorm → ReLU   │
  │  Linear(128→128)    │
  │  LayerNorm → ReLU   │
  └──┬──────────────────┘
     │ feature(128)
     ├────────────────────┐
     ▼                    ▼
  Actor Head (3层)     Critic Head (3层)   ← 参数独立
  Linear(128→128)      Linear(128→128)
  LN → ReLU            LN → ReLU
  Linear(128→64)       Linear(128→64)
  ReLU                 ReLU
  Linear(64→2)         Linear(64→1)
  → logits             → V(s)
```

**为什么要共享主干？**
1. **参数效率**：特征提取层只学一次，两个任务复用
2. **表征一致**：策略和价值函数看到同一套状态特征，训练更稳定
3. **互相正则**：Critic 的价值梯度会塑造主干，间接帮助 Actor 学到更好的表示

## 项目结构

```
cartpole_a2c/
├── config.py          # 全局超参数（SHARED_LAYERS / HEAD_LAYERS / N_STEP）
├── model.py           # SharedBackbone + ActorHead + CriticHead
├── buffer.py          # Episode Buffer + n-step TD 优势
├── trainer.py         # A2C Trainer
├── train.py           # 训练入口
├── test.py            # 评估 & 演示
├── monitor.py         # 训练曲线可视化
├── render_gif.py      # ★ 生成 GIF 演示动画
├── requirements.txt
├── models/            # 模型保存目录
└── logs/              # 日志目录
```

## 快速开始

```bash
# 训练
python train.py --no-resume --max-episodes 2000

# 评估
python test.py --episodes 50

# 演示轨迹图
python test.py --demo

# 训练曲线
python monitor.py --window 20

# ★ 生成 GIF 动画（训练后）
python render_gif.py --episodes 3 --output a2c_demo.gif
```

## 关键超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| GAMMA | 0.99 | 折扣因子 |
| N_STEP | 5 | n-step TD |
| VALUE_COEF | 0.5 | Critic 损失权重 |
| ENTROPY_COEF | 0.01 | 熵正则化 |
| LR | 1e-3 | 学习率（单优化器更新整个网络） |
| SHARED_LAYERS | [128,128] | 共享主干 |
| HEAD_LAYERS | [128,64] | 各 head 前两层（+输出层=后三层） |
| TARGET_AVG | 475 | 达标阈值（avg20） |

## A2C vs REINFORCE

| 特性 | REINFORCE | A2C（本工程） |
|------|-----------|--------------|
| 网络 | 单 Policy | 共享主干 + Actor/Critic head |
| 加权信号 | MC 回报 G_t | n-step 优势 A_t = R_t - V(s_t) |
| 基线 | 无（只标准化 G） | **V(s) 做基线** |
| Bootstrap | 无（跑到局末） | **有（n 步后 V(s_{t+n})）** |
| 方差 | 高 | 中 |
| 更新 | 每局一次 | 每局一次 |

## 核心公式

```
R_t = Σ_{k=0}^{n-1} γ^k · r_{t+k} + γ^n · V(s_{t+n})   (n-step TD 回报)
A_t = R_t - V(s_t)                                     (优势)
L_actor  = -Σ log π(a_t|s_t) · A_t
L_critic =  Σ (V(s_t) - R_t)^2
L_total  = L_actor + c_v · L_critic - c_ent · H(π)
```
