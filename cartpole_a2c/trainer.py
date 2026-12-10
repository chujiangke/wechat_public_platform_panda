"""
CartPole A2C — Trainer
Advantage Actor-Critic：共享主干，Actor 用优势加权，Critic 用 TD 目标拟合
核心公式：
  Actor loss  = - Σ_t log π(a_t|s_t) · A_t
  Critic loss =   Σ_t (V(s_t) - R_t)^2
  A_t = R_t - V(s_t)   (n-step TD 优势)
"""
import os
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from config import Config
from model import ActorCriticNet
from buffer import EpisodeBuffer


class A2CTrainer:
    """A2C 训练器（单网络：共享主干 + 两个 head）"""

    def __init__(self, device='cpu'):
        self.device = torch.device('cuda' if device == 'cuda' and torch.cuda.is_available() else 'cpu')
        if device == 'cuda' and self.device.type != 'cuda':
            print("[Warn] CUDA 不可用，自动回退到 CPU")
        print(f"[Device] {self.device}")

        # ★ 单个网络：主干共享，两个 head 独立；共享主干 → 单个优化器
        self.model = ActorCriticNet().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=Config.LR)

        # 训练状态
        self.total_steps = 0
        self.epoch = 0
        self.episode = 0
        self.episode_rewards = []
        self.actor_losses = []
        self.critic_losses = []
        self.entropies = []
        self.eval_log = []

    # ═══════════════════════════════════════════
    # 动作选择
    # ═══════════════════════════════════════════

    def act(self, state, deterministic=False):
        """给定状态，采样动作；返回 (action, log_prob, value, logits)"""
        s_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, value = self.model(s_t)

        if deterministic:
            action = logits.argmax(dim=-1).item()
            log_prob = 0.0
        else:
            dist = Categorical(logits=logits)
            action = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action, device=self.device)).item()

        return action, log_prob, value.item(), logits.squeeze(0).cpu().numpy()

    # ═══════════════════════════════════════════
    # A2C 更新（核心）
    # ═══════════════════════════════════════════

    def update(self, buf: EpisodeBuffer):
        """一局结束后的 Actor-Critic 更新

        ── 原理 ──
        Actor：用优势 A_t 加权策略梯度
          ∇J = E[ ∇log π(a_t|s_t) · A_t ]
          A_t = R_t - V(s_t)，减去 V(s) 基线降低方差（REINFORCE 没有这步）

        Critic：用 MSE 拟合 n-step 回报
          L_c = (V(s_t) - R_t)^2
          R_t = r_t + γ·r_{t+1} + ... + γ^n·V(s_{t+n})

        vs REINFORCE：
          - 用 V(s) 做基线，方差更小
          - n-step bootstrap，不必等整局结束才知道目标
          - 但 Critic 的估计有偏差（bootstrap 误差）

        ── 共享主干的含义 ──
        self.model.backbone 是同一个模块实例，Actor 和 Critic 的 loss
        都通过它反传，因此主干参数同时被两个目标塑造。
        """
        if len(buf) == 0:
            return 0.0, 0.0, 0.0

        buf.compute_advantages()
        states, actions, old_log_probs, values, logits_stored, advantages, returns = buf.get_tensors(self.device)

        # 重新前向（保证梯度连通）；logits/value 来自共享主干
        logits, v_pred = self.model(states)
        dist = Categorical(logits=logits)

        # ── Actor loss ──
        log_probs = dist.log_prob(actions)
        actor_loss = -(log_probs * advantages).mean()

        # ── Critic loss ──
        critic_loss = F.mse_loss(v_pred, returns)

        # ── 熵正则化 ──
        ent = dist.entropy().mean()

        loss = actor_loss + Config.VALUE_COEF * critic_loss - Config.ENTROPY_COEF * ent

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), Config.MAX_GRAD_NORM)
        self.optimizer.step()

        al, cl, en = actor_loss.item(), critic_loss.item(), ent.item()
        self.actor_losses.append(al)
        self.critic_losses.append(cl)
        self.entropies.append(en)
        return al, cl, en

    # ═══════════════════════════════════════════
    # 评估
    # ═══════════════════════════════════════════

    def evaluate(self, env, n_episodes=Config.EVAL_EPISODES):
        """Greedy 评估 N 局，返回平均奖励"""
        rewards = []
        for _ in range(n_episodes):
            s, _ = env.reset()
            total = 0.0
            done = False
            while not done:
                a, _, _, _ = self.act(s, deterministic=True)
                s, r, tm, tc, _ = env.step(a)
                done = tm or tc
                total += r
                if total > 1000:
                    break
            rewards.append(total)
        return float(np.mean(rewards))

    # ═══════════════════════════════════════════
    # Checkpoint 保存 / 加载 (断点续训)
    # ═══════════════════════════════════════════

    def save_checkpoint(self):
        """保存模型 + 优化器 + 训练状态（单文件原子写）"""
        Config.init_dirs()
        ckpt = {
            'format_version': 2,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'episode': self.episode,
            'episode_rewards': [float(v) for v in self.episode_rewards],
            'actor_losses': [float(v) for v in self.actor_losses],
            'critic_losses': [float(v) for v in self.critic_losses],
            'entropies': [float(v) for v in self.entropies],
            'eval_log': [(int(s), float(r)) for s, r in self.eval_log],
        }
        tmp_path = Config.CKPT_PATH + '.tmp'
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, Config.CKPT_PATH)
        print(f"  💾 checkpoint 已保存 (step={self.total_steps:,} episode={self.episode})")

    def load_checkpoint(self):
        """加载模型 + 优化器 + 训练状态 (断点续训)"""
        if os.path.exists(Config.CKPT_PATH):
            try:
                ckpt = torch.load(Config.CKPT_PATH, map_location=self.device,
                                  weights_only=False)
            except Exception as e:
                print(f"  ⚠️ checkpoint 损坏({e})，尝试旧格式…")
                ckpt = None
            if ckpt is not None:
                self.model.load_state_dict(ckpt['model_state_dict'])
                if 'optimizer_state_dict' in ckpt:
                    self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                self.total_steps = ckpt['total_steps']
                self.epoch = ckpt['epoch']
                self.episode = ckpt['episode']
                self.episode_rewards = ckpt['episode_rewards']
                self.actor_losses = ckpt['actor_losses']
                self.critic_losses = ckpt['critic_losses']
                self.entropies = ckpt['entropies']
                self.eval_log = [tuple(x) for x in ckpt['eval_log']]
                has_opt = 'optimizer_state_dict' in ckpt
                print(f"[Resume] 从 step={self.total_steps:,} episode={self.episode} 恢复"
                      f"{'（含优化器状态）' if has_opt else ''}")
                return True

        if not (os.path.exists(Config.POLICY_PATH) and
                os.path.exists(Config.TRAIN_STATE_PATH)):
            return False
        self.model.load_state_dict(
            torch.load(Config.POLICY_PATH, map_location=self.device, weights_only=True))
        with open(Config.TRAIN_STATE_PATH, 'r') as f:
            state = json.load(f)
        self.total_steps = state['total_steps']
        self.epoch = state['epoch']
        self.episode = state['episode']
        self.episode_rewards = state['episode_rewards']
        self.actor_losses = state['actor_losses']
        self.critic_losses = state['critic_losses']
        self.entropies = state['entropies']
        self.eval_log = state['eval_log']
        print(f"[Resume] 从 step={self.total_steps:,} episode={self.episode} 继续训练"
              f"（旧格式，无优化器状态）")
        return True

    # ═══════════════════════════════════════════
    # 训练主循环
    # ═══════════════════════════════════════════

    def train(self, env, eval_env):
        """A2C 训练主循环：每跑完一局更新一次"""
        buf = EpisodeBuffer()
        best_eval = -np.inf

        for _, er in self.eval_log:
            if er > best_eval:
                best_eval = er

        s, _ = env.reset()
        ep_reward = 0.0
        t0 = time.time()

        print(f"{'=' * 68}")
        print(f"  A2C (PyTorch) — {Config.ENV_NAME}  |  device={self.device}")
        print(f"  共享主干: {Config.SHARED_LAYERS}  |  独立 head 后三层: {Config.HEAD_LAYERS}+1")
        print(f"  算法: n-step TD 优势 A_t=R_t-V(s_t)  |  n={Config.N_STEP} γ={Config.GAMMA}")
        print(f"  最大: {Config.MAX_EPISODES:,} 局  目标: avg{Config.WINDOW_SIZE}≥{Config.TARGET_AVG}")
        print(f"  起始: step={self.total_steps:,} episode={self.episode} (update={self.epoch})")
        print(f"{'=' * 68}\n")

        if self.episode >= Config.MAX_EPISODES:
            print(f"  [Done] 已完成最大局数 {Config.MAX_EPISODES:,}。")
            return best_eval

        while self.episode < Config.MAX_EPISODES:
            action, log_prob, value, logits = self.act(s)
            next_s, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buf.add(s, action, reward, done, log_prob, value, logits)
            s = next_s
            ep_reward += reward
            self.total_steps += 1

            if done:
                self.episode_rewards.append(ep_reward)
                self.episode += 1
                self.epoch += 1
                al, cl, en = self.update(buf)
                buf.reset()
                s, _ = env.reset()
                ep_reward = 0.0

                avg = (np.mean(self.episode_rewards[-Config.WINDOW_SIZE:])
                       if len(self.episode_rewards) >= Config.WINDOW_SIZE
                       else np.mean(self.episode_rewards))

                if self.episode % Config.LOG_INTERVAL == 0:
                    elapsed = time.time() - t0
                    print(f"[EP{self.episode:4d}] steps={self.total_steps:6d}  "
                          f"avg{Config.WINDOW_SIZE}={avg:6.1f}  "
                          f"Al={al:+.4f}  Cl={cl:6.2f}  H={en:.3f}  {elapsed:.0f}s")

                if self.episode % Config.EVAL_EVERY == 0:
                    er = self.evaluate(eval_env)
                    self.eval_log.append((self.total_steps, er))
                    print(f"  📊 [Eval] {Config.EVAL_EPISODES}ep mean: {er:.1f}")
                    if er > best_eval:
                        best_eval = er
                        self.save_best()
                        print(f"  🏆 [Best] 新最佳: {er:.1f}")

                if avg >= Config.TARGET_AVG and len(self.episode_rewards) >= Config.WINDOW_SIZE:
                    print(f"\n[Done] 目标达成! avg{Config.WINDOW_SIZE}={avg:.1f} ≥ {Config.TARGET_AVG}")
                    break

                if self.episode % Config.SAVE_INTERVAL == 0:
                    self.save_checkpoint()

        self.save_checkpoint()
        return best_eval

    def save_best(self):
        Config.init_dirs()
        torch.save(self.model.state_dict(), f'{Config.MODEL_DIR}/policy_best.pth')

    def load_best(self):
        best_path = f'{Config.MODEL_DIR}/policy_best.pth'
        if os.path.exists(best_path):
            self.model.load_state_dict(
                torch.load(best_path, map_location=self.device, weights_only=True))
            return True
        return False
