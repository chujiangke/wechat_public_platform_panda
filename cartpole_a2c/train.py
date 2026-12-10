"""
CartPole A2C — 训练入口
共享主干 Actor-Critic，支持 --device cpu/cuda + 断点续训
"""
import argparse
import gymnasium as gym

from config import Config
from trainer import A2CTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='CartPole A2C (PyTorch)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='运行设备: cpu 或 cuda (默认: cpu)')
    parser.add_argument('--max-episodes', type=int, default=Config.MAX_EPISODES,
                        help=f'最大训练局数 (默认: {Config.MAX_EPISODES})')
    parser.add_argument('--eval-every', type=int, default=Config.EVAL_EVERY,
                        help=f'每 N 局验证一次 (默认: {Config.EVAL_EVERY})')
    parser.add_argument('--n-step', type=int, default=Config.N_STEP,
                        help=f'n-step TD 步数 (默认: {Config.N_STEP})')
    parser.add_argument('--lr', type=float, default=Config.LR,
                        help=f'学习率 (默认: {Config.LR})')
    parser.add_argument('--no-resume', action='store_true', default=False,
                        help='强制从头训练，忽略已有 checkpoint')
    return parser.parse_args()


def main():
    args = parse_args()

    Config.MAX_EPISODES = args.max_episodes
    Config.EVAL_EVERY = args.eval_every
    Config.N_STEP = args.n_step
    Config.LR = args.lr
    Config.init_dirs()

    trainer = A2CTrainer(device=args.device)

    resumed = False
    if not args.no_resume:
        resumed = trainer.load_checkpoint()
    if resumed:
        print(f"[Info] 断点续训: step={trainer.total_steps:,} episode={trainer.episode}")
    else:
        print("[Info] 从头开始训练")

    env = gym.make(Config.ENV_NAME)
    eval_env = gym.make(Config.ENV_NAME)

    try:
        best_eval = trainer.train(env, eval_env)
    except KeyboardInterrupt:
        print("\n[Interrupt] 用户中断，保存 checkpoint ...")
        trainer.save_checkpoint()
        return

    env.close()
    eval_env.close()
    print(f"\n[Train Done] Best eval: {best_eval:.1f}")


if __name__ == '__main__':
    main()
