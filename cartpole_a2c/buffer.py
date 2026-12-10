"""
CartPole A2C — Episode Buffer
存储一整局轨迹，计算 n-step TD 回报与优势，返回 PyTorch Tensor

与 REINFORCE 的区别：
  - REINFORCE: G_t 用完整 MC 回报（跑到局末）
  - A2C: R_t = r_t + γ·r_{t+1} + ... + γ^n·V(s_{t+n})（n 步后 bootstrap）
         优势 A_t = R_t - V(s_t)，用 V(s) 做基线降低方差
"""
import numpy as np
import torch

from config import Config


class EpisodeBuffer:
    """单局轨迹缓冲区"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.logits = []

    def add(self, state, action, reward, done, log_prob, value, logits):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.logits.append(logits)

    def __len__(self):
        return len(self.rewards)

    def compute_advantages(self, gamma=Config.GAMMA, n_step=Config.N_STEP):
        """
        计算 n-step TD 回报 R_t 与优势 A_t

        ── 公式 ──
        R_t = Σ_{k=0}^{n-1} γ^k · r_{t+k} + γ^n · V(s_{t+n})
        A_t = R_t - V(s_t)

        局末处理：若 t+n 超出轨迹范围，bootstrap 项 V(s_{t+n}) = 0
        done 处理：若中途 done，从该步起后续奖励与 bootstrap 都截断
        """
        n = len(self.rewards)
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        returns = np.zeros(n, dtype=np.float32)
        for t in range(n):
            G = 0.0
            for k in range(n_step):
                idx = t + k
                if idx >= n:
                    break
                G += (gamma ** k) * rewards[idx]
                if dones[idx]:
                    break
            # bootstrap：n 步之后用 V(s_{t+n}) 截断
            boot_idx = t + n_step
            if boot_idx < n and not dones[boot_idx - 1]:
                G += (gamma ** n_step) * values[boot_idx]
            returns[t] = G

        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.returns = returns
        self.advantages = advantages
        return returns, advantages

    def get_tensors(self, device):
        """返回 PyTorch Tensor，可直接训练"""
        return (
            torch.FloatTensor(np.array(self.states)).to(device),
            torch.LongTensor(np.array(self.actions)).to(device),
            torch.FloatTensor(np.array(self.log_probs)).to(device),
            torch.FloatTensor(self.values).to(device),
            torch.FloatTensor(np.array(self.logits)).to(device),
            torch.FloatTensor(self.advantages).to(device),
            torch.FloatTensor(self.returns).to(device),
        )
