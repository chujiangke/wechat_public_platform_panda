"""
CartPole A2C — 生成 GIF 演示动画

用训练好的模型 greedy 运行若干局，把每帧渲染成 GIF。
每帧左上角叠加信息：局数 / 步数 / 累计奖励 / P(right) / Critic V(s)。

用法:
  python render_gif.py                          # 默认 3 局 → a2c_demo.gif
  python render_gif.py --episodes 2 --fps 30    # 2 局，30fps
  python render_gif.py --model models/policy_best.pth
"""
import argparse
import os
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import Config
from trainer import A2CTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='CartPole A2C — GIF 演示')
    parser.add_argument('--model', type=str, default=None,
                        help='模型路径 (默认 checkpoint.pth → policy_best.pth)')
    parser.add_argument('--episodes', type=int, default=3, help='录制局数 (默认: 3)')
    parser.add_argument('--fps', type=int, default=20, help='GIF 帧率 (默认: 20)')
    parser.add_argument('--max-steps', type=int, default=500, help='每局最大步数')
    parser.add_argument('--output', type=str, default='a2c_demo.gif', help='输出 GIF 路径')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--skip', type=int, default=1, help='每隔 N 帧取一帧（减小 GIF 体积）')
    return parser.parse_args()


def get_font(size=14):
    """尝试加载中文字体，失败则用默认字体"""
    for path in ['/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_model(trainer, path_arg):
    candidates = []
    if path_arg:
        candidates.append(path_arg)
    candidates += [Config.CKPT_PATH, f'{Config.MODEL_DIR}/policy_best.pth', Config.POLICY_PATH]
    for p in candidates:
        if os.path.exists(p):
            if p == Config.CKPT_PATH:
                ckpt = torch.load(p, map_location=trainer.device, weights_only=False)
                trainer.model.load_state_dict(ckpt['model_state_dict'])
            else:
                trainer.model.load_state_dict(torch.load(p, map_location=trainer.device, weights_only=True))
            print(f"[Load] {p}")
            return
    raise FileNotFoundError(f"未找到模型: {', '.join(candidates)}，请先训练")


def annotate(frame, ep, step, total, prob_right, value, reward):
    """在帧上叠加信息栏"""
    img = Image.fromarray(frame).convert('RGB')
    draw = ImageDraw.Draw(img)
    font = get_font(13)
    lines = [
        f"Episode {ep}  Step {step}",
        f"Reward: {total:.0f}   P(right): {prob_right:.2f}",
        f"Critic V(s): {value:+.2f}   r: {reward:+.0f}",
    ]
    y = 6
    for line in lines:
        draw.text((10, y), line, fill=(20, 20, 20), font=font,
                  stroke_width=2, stroke_fill=(255, 255, 255))
        y += 18
    return img


def main():
    args = parse_args()
    trainer = A2CTrainer(device=args.device)
    load_model(trainer, args.model)
    trainer.model.eval()

    env = gym.make(Config.ENV_NAME, render_mode='rgb_array')
    frames = []

    for ep in range(1, args.episodes + 1):
        s, _ = env.reset()
        total, step = 0.0, 0
        done = False
        while not done and step < args.max_steps:
            # greedy 动作 + 策略概率 + Critic 价值
            s_t = torch.FloatTensor(s).unsqueeze(0).to(trainer.device)
            with torch.no_grad():
                logits, value = trainer.model(s_t)
                probs = torch.softmax(logits, dim=-1)
                action = logits.argmax(dim=-1).item()

            s_next, reward, tm, tc, _ = env.step(action)
            done = tm or tc

            if step % args.skip == 0:
                frame = env.render()
                frames.append(annotate(frame, ep, step, total + reward,
                                       probs[0, 1].item(), value.item(), reward))

            s = s_next
            total += reward
            step += 1
        print(f"  Episode {ep}: reward={total:.0f}, steps={step}")

    env.close()

    if not frames:
        print("[Error] 没有采集到帧")
        return

    duration = max(1, int(1000 / args.fps))
    frames[0].save(args.output, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)
    print(f"\n[Done] GIF 已保存: {args.output}")
    print(f"  帧数: {len(frames)}  帧率: {args.fps}fps  时长: {len(frames)/args.fps:.1f}s")
    print(f"  文件大小: {os.path.getsize(args.output)/1024:.1f} KB")


if __name__ == '__main__':
    main()
