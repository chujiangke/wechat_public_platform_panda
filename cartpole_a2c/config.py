"""
CartPole A2C — 全局超参数 & 路径配置
Advantage Actor-Critic：共享主干网络 + 独立 Actor/Critic Head，n-step TD 优势
以 cartpole_reinforce 为模板改造
"""
import os


class Config:
    # ═══════════════════════════════════════════
    # 环境
    # ═══════════════════════════════════════════
    ENV_NAME = "CartPole-v1"
    STATE_DIM = 4
    ACTION_DIM = 2
    MAX_EPISODE_STEPS = 500

    # ═══════════════════════════════════════════
    # 网络结构（★ 共享主干 + 各自后三层）
    # ═══════════════════════════════════════════
    # 共享主干 (Shared Backbone) — Actor / Critic 完全共用同一份参数：
    #   Input(4) → Linear(4→128) → LayerNorm → ReLU
    #            → Linear(128→128) → LayerNorm → ReLU  → feature(128)
    #
    # 后三层各自独立（不共享）：
    #   Actor  Head: Linear(128→128) → LN → ReLU → Linear(128→64) → ReLU → Linear(64→2) → logits
    #   Critic Head: Linear(128→128) → LN → ReLU → Linear(128→64) → ReLU → Linear(64→1) → V(s)
    SHARED_LAYERS = [128, 128]   # 主干隐藏层
    HEAD_LAYERS = [128, 64]      # 各 head 的前两层（+ 输出层 = 后三层）
    USE_LAYER_NORM = True

    # ═══════════════════════════════════════════
    # A2C 算法超参数
    # ═══════════════════════════════════════════
    GAMMA = 0.99
    N_STEP = 5           # n-step TD（每步回报看未来 5 步，再 bootstrap）
    VALUE_COEF = 0.5     # Critic 损失权重
    ENTROPY_COEF = 0.01  # 熵正则化系数
    MAX_GRAD_NORM = 0.5

    # ═══════════════════════════════════════════
    # 优化器（共享主干 → 单个优化器同时更新全部参数）
    # ═══════════════════════════════════════════
    LR = 1e-3

    # ═══════════════════════════════════════════
    # 训练流程（每局更新一次）
    # ═══════════════════════════════════════════
    MAX_EPISODES = 3000
    EVAL_EVERY = 50
    EVAL_EPISODES = 10
    TARGET_AVG = 475
    WINDOW_SIZE = 20
    LOG_INTERVAL = 10

    # ═══════════════════════════════════════════
    # 保存 & 日志
    # ═══════════════════════════════════════════
    SAVE_INTERVAL = 100
    MODEL_DIR = "./models"
    LOG_DIR = "./logs"

    POLICY_PATH = "./models/policy.pth"
    TRAIN_STATE_PATH = "./models/train_state.json"
    CKPT_PATH = "./models/checkpoint.pth"

    @classmethod
    def init_dirs(cls):
        os.makedirs(cls.MODEL_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)


cfg = Config()
cfg.init_dirs()
