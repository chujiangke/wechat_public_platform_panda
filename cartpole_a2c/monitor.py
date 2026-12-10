"""
CartPole A2C — 训练曲线可视化
优先读取 checkpoint.pth，兼容旧 train_state.json
用法: python monitor.py [--save PATH] [--window 20]
"""
import argparse
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description='CartPole A2C — 训练曲线可视化')
    parser.add_argument('--save', type=str, default='a2c_curves.png',
                        help='输出图片路径 (默认: a2c_curves.png)')
    parser.add_argument('--window', type=int, default=20,
                        help='滑动平均窗口 (默认: 20)')
    parser.add_argument('--ckpt', type=str, default=Config.CKPT_PATH,
                        help='checkpoint 路径')
    return parser.parse_args()


def load_state(ckpt_path):
    if os.path.exists(ckpt_path):
        return torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if os.path.exists(Config.TRAIN_STATE_PATH):
        with open(Config.TRAIN_STATE_PATH, 'r') as f:
            return json.load(f)
    return None


def main():
    args = parse_args()
    state = load_state(args.ckpt)

    if state is None:
        print(f"[Error] 未找到训练状态: {args.ckpt} / {Config.TRAIN_STATE_PATH}")
        print("请先运行 python train.py 进行训练")
        return

    ep_rewards = state.get('episode_rewards', [])
    eval_log = state.get('eval_log', [])
    actor_losses = state.get('actor_losses', [])
    critic_losses = state.get('critic_losses', [])
    entropies = state.get('entropies', [])

    if not ep_rewards:
        print("[Warn] 训练日志为空")
        return

    window = args.window
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('A2C CartPole — Training Curves (Shared Backbone)',
                 fontsize=16, fontweight='bold')

    # ── 训练奖励 ──
    ax = axes[0, 0]
    ax.plot(ep_rewards, color='#4ECDC4', alpha=0.4, lw=0.8, label='Ep Reward')
    if len(ep_rewards) >= window:
        sm = np.convolve(ep_rewards, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(ep_rewards)), sm,
                color='#FF6B6B', lw=2.5, label=f'{window}ep MA')
    ax.axhline(Config.TARGET_AVG, color='#E74C3C', ls='--', alpha=0.6,
               label=f'Target={Config.TARGET_AVG}')
    ax.set_title('Training Reward')
    ax.set_ylabel('Reward')
    ax.legend()
    ax.grid(alpha=0.3)

    # ── 验证奖励 ──
    ax = axes[0, 1]
    if eval_log:
        xs, ys = zip(*eval_log)
        ax.plot(xs, ys, 'o-', color='#45B7D1', lw=2.5, ms=8, label='Eval Mean')
        ax.fill_between(xs, ys, alpha=0.12, color='#45B7D1')
        ax.axhline(Config.TARGET_AVG, color='#E74C3C', ls='--', alpha=0.6)
    ax.set_title('Eval Reward')
    ax.set_ylabel('Eval Reward')
    ax.legend()
    ax.grid(alpha=0.3)

    # ── Actor Loss ──
    ax = axes[0, 2]
    if actor_losses:
        ax.plot(actor_losses, color='#96CEB4', alpha=0.5, lw=0.8, label='Raw')
        if len(actor_losses) >= 10:
            sm = np.convolve(actor_losses, np.ones(10) / 10, mode='valid')
            ax.plot(range(9, len(actor_losses)), sm,
                    color='#2C3E50', lw=2, label='10ep MA')
    ax.set_title('Actor Loss (Advantage)')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(alpha=0.3)

    # ── Critic Loss ──
    ax = axes[1, 0]
    if critic_losses:
        ax.plot(critic_losses, color='#F39C12', alpha=0.5, lw=0.8, label='Raw')
        if len(critic_losses) >= 10:
            sm = np.convolve(critic_losses, np.ones(10) / 10, mode='valid')
            ax.plot(range(9, len(critic_losses)), sm,
                    color='#2C3E50', lw=2, label='10ep MA')
    ax.set_title('Critic Loss (MSE)')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(alpha=0.3)

    # ── 熵 ──
    ax = axes[1, 1]
    if entropies:
        ax.plot(entropies, color='#9B59B6', lw=1.5, label='Entropy')
        if len(entropies) >= 10:
            sm = np.convolve(entropies, np.ones(10) / 10, mode='valid')
            ax.plot(range(9, len(entropies)), sm,
                    color='#2C3E50', lw=2, label='10ep MA')
        ax.axhline(np.log(Config.ACTION_DIM), color='gray', ls=':', alpha=0.5,
                   label='Max H')
    ax.set_title('Policy Entropy')
    ax.set_ylabel('Entropy')
    ax.legend()
    ax.grid(alpha=0.3)

    # ── 汇总信息 ──
    ax = axes[1, 2]
    ax.axis('off')
    info = (f"Total Episodes: {len(ep_rewards)}\n"
            f"Total Steps: {state.get('total_steps', 0):,}\n"
            f"Eval points: {len(eval_log)}\n"
            f"Updates: {len(actor_losses)}\n"
            f"\nShared layers: {Config.SHARED_LAYERS}\n"
            f"Head layers: {Config.HEAD_LAYERS}+1\n"
            f"n_step: {Config.N_STEP}  γ: {Config.GAMMA}\n"
            f"VALUE_COEF: {Config.VALUE_COEF}\n"
            f"ENTROPY_COEF: {Config.ENTROPY_COEF}")
    ax.text(0.05, 0.95, info, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', family='monospace')
    ax.set_title('Training Info', fontsize=13)

    plt.tight_layout()
    plt.savefig(args.save, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Save] {args.save}")
    print(f"  Episodes: {len(ep_rewards)}, Eval points: {len(eval_log)}, Updates: {len(actor_losses)}")


if __name__ == '__main__':
    main()
