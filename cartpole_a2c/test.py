"""
CartPole A2C — 评估 & 演示
加载最佳模型，运行 N 回合评估 + 轨迹可视化（含 Critic 价值曲线）
"""
import argparse
import os
import numpy as np
import torch
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from config import Config
from trainer import A2CTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='CartPole A2C — 评估 & 演示')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='运行设备: cpu 或 cuda (默认: cpu)')
    parser.add_argument('--episodes', type=int, default=50,
                        help='评估回合数 (默认: 50)')
    parser.add_argument('--model', type=str, default=None,
                        help='模型路径（默认自动探测: checkpoint.pth → policy_best.pth → policy.pth）')
    parser.add_argument('--render', action='store_true', default=False,
                        help='渲染评估过程')
    parser.add_argument('--demo', action='store_true', default=False,
                        help='运行演示 + 轨迹可视化')
    return parser.parse_args()


def plot_eval_distribution(rewards, save_path='eval_distribution.png'):
    """绘制评估分布柱状图"""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#2ECC71' if r >= 100 else '#E74C3C' for r in rewards]
    ax.bar(range(len(rewards)), rewards, color=colors, alpha=0.7)
    ax.axhline(np.mean(rewards), color='#2C3E50', ls='--', lw=2,
               label=f'Mean={np.mean(rewards):.1f}')
    ax.axhline(500, color='#E74C3C', ls=':', alpha=0.5, label='Max=500')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('A2C Agent Evaluation', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Save] {save_path}")


def plot_trajectory(states, actions, rewards, values, probs, total_reward, steps,
                    save_path='trajectory.png'):
    """绘制单条轨迹（状态 / Critic V(s) / 策略概率 / 奖励）"""
    S = np.array(states)
    t = range(len(rewards))

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f'Single Episode Trajectory (Reward={total_reward:.0f}, Steps={steps})',
                 fontsize=16, fontweight='bold')

    cols = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    labs = ['小车位置', '小车速度', '杆角度', '杆角速度']
    for i in range(4):
        axes[0].plot(t, S[:, i], color=cols[i], lw=1.5, label=labs[i])
    axes[0].axhline(0, color='gray', alpha=0.2)
    axes[0].set_ylabel('状态值')
    axes[0].legend(ncol=4, loc='upper right')
    axes[0].grid(alpha=0.3)
    axes[0].set_title('状态轨迹 (CartPole 4维状态)', fontsize=13)

    axes[1].plot(t, values, color='#9B59B6', lw=1.5, label='Critic V(s)')
    axes[1].fill_between(t, values, alpha=0.15, color='#9B59B6')
    axes[1].set_ylabel('V(s)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_title('Critic 价值估计（共享主干）', fontsize=13)

    probs = np.array(probs)
    axes[2].plot(t, probs[:, 0], color='#E74C3C', lw=1.5, label='P(left)')
    axes[2].plot(t, probs[:, 1], color='#2ECC71', lw=1.5, label='P(right)')
    axes[2].set_ylabel('概率')
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].set_title('Actor 策略概率', fontsize=13)

    bar_colors = ['#2ECC71' if a == 1 else '#E74C3C' for a in actions]
    axes[3].bar(t, rewards, color=bar_colors, alpha=0.7, label='Step Reward')
    axes[3].set_xlabel('Time Step')
    axes[3].set_ylabel('Reward')
    axes[3].legend()
    axes[3].grid(alpha=0.3)
    axes[3].set_title('Actions (Green=Push Right, Red=Push Left) & Reward', fontsize=13)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Save] {save_path}")


def load_model(trainer, path):
    """加载模型权重，兼容 checkpoint.pth 与纯权重文件"""
    if path == Config.CKPT_PATH:
        ckpt = torch.load(path, map_location=trainer.device, weights_only=False)
        trainer.model.load_state_dict(ckpt['model_state_dict'])
    else:
        trainer.model.load_state_dict(
            torch.load(path, map_location=trainer.device, weights_only=True))
    return path


def main():
    args = parse_args()
    Config.init_dirs()

    trainer = A2CTrainer(device=args.device)

    candidates = []
    if args.model:
        candidates.append(args.model)
    candidates += [Config.CKPT_PATH,
                   f'{Config.MODEL_DIR}/policy_best.pth',
                   Config.POLICY_PATH]

    model_path = None
    for p in candidates:
        if os.path.exists(p):
            model_path = load_model(trainer, p)
            break

    if model_path is None:
        print(f"[Error] 未找到可用模型（已尝试: {', '.join(candidates)}）")
        print("请先运行 python train.py 进行训练")
        return
    print(f"[Load] {model_path}")

    env = gym.make(Config.ENV_NAME, render_mode='human' if args.render else None)
    rewards = []
    for i in range(args.episodes):
        s, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            a, _, _, _ = trainer.act(s, deterministic=True)
            s, r, tm, tc, _ = env.step(a)
            done = tm or tc
            total += r
            if total > 1000:
                break
        rewards.append(total)
        print(f"  [{i+1}/{args.episodes}] reward={total:.0f}")
    env.close()

    rewards = np.array(rewards)
    print(f"\n{'='*50}")
    print(f"  评估结果 ({args.episodes} 回合)")
    print(f"{'='*50}")
    print(f"  平均:    {rewards.mean():.1f}")
    print(f"  标准差:  {rewards.std():.1f}")
    print(f"  最低:    {rewards.min():.0f}")
    print(f"  最高:    {rewards.max():.0f}")
    print(f"  >100比例: {(rewards>100).sum()/args.episodes*100:.0f}%")
    print(f"  >200比例: {(rewards>200).sum()/args.episodes*100:.0f}%")
    print(f"  >400比例: {(rewards>400).sum()/args.episodes*100:.0f}%")
    print(f"{'='*50}")

    plot_eval_distribution(rewards)

    if args.demo:
        print("\n[Demo] Recording trajectory...")
        env = gym.make(Config.ENV_NAME)
        s, _ = env.reset()
        states, actions, step_rewards, values, probs = [], [], [], [], []
        total = 0.0
        done = False
        while not done:
            a, _, v, _ = trainer.act(s, deterministic=True)
            s_t = torch.FloatTensor(s).unsqueeze(0).to(trainer.device)
            with torch.no_grad():
                logits, vv = trainer.model(s_t)
                p = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            states.append(s.copy())
            actions.append(a)
            values.append(vv.item())
            probs.append(p)
            s, r, tm, tc, _ = env.step(a)
            done = tm or tc
            step_rewards.append(r)
            total += r
        env.close()
        print(f"  Demo: reward={total:.0f}  steps={len(step_rewards)}")
        plot_trajectory(states, actions, step_rewards, values, probs, total,
                        len(step_rewards), 'trajectory.png')


if __name__ == '__main__':
    main()
