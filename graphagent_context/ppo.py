"""PPO compression policy (Sec. 5.4, Eqs. 17-18, Alg. 4). Each question is a one-step episode:
state s=[q, c, g] -> action = compression ratio from cfg.ratios -> reward R (Eq. 18).
With one-step episodes the discount gamma has no effect; it is kept to match the paper's configuration."""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, s):
        h = self.trunk(s)
        return Categorical(logits=self.pi(h)), self.v(h).squeeze(-1)


class PPOTrainer:
    def __init__(self, cfg, state_dim, device="cpu"):
        self.cfg, self.device = cfg, device
        self.net = ActorCritic(state_dim, len(cfg.ratios)).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo_lr)

    @torch.no_grad()
    def act(self, state: np.ndarray, greedy=False):
        s = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        dist, v = self.net(s)
        a = dist.probs.argmax(-1) if greedy else dist.sample()
        return int(a), float(dist.log_prob(a)), float(v)

    def ratio_for(self, state):
        return self.cfg.ratios[self.act(state, greedy=True)[0]]

    def _update(self, S, A, LP, R, V):
        c = self.cfg
        S = torch.tensor(np.stack(S), dtype=torch.float32, device=self.device)
        A = torch.tensor(A, device=self.device); LP = torch.tensor(LP, dtype=torch.float32, device=self.device)
        R = torch.tensor(R, dtype=torch.float32, device=self.device); V = torch.tensor(V, dtype=torch.float32, device=self.device)
        adv = R - V
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
        for _ in range(c.ppo_inner_epochs):
            dist, v = self.net(S)
            ratio = torch.exp(dist.log_prob(A) - LP)
            surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * adv)
            loss = -surr.mean() + c.vf_coef * (v - R).pow(2).mean() - c.ent_coef * dist.entropy().mean()
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
        return float(loss)

    def train(self, items, reward_fn, epochs=None):
        """items: list of (state, payload). reward_fn(payload, ratio) -> float (Eq. 18)."""
        epochs = epochs or self.cfg.epochs
        for ep in range(epochs):
            random.shuffle(items); mean_r = []
            for i in range(0, len(items), self.cfg.batch_size):
                S, A, LP, R, V = [], [], [], [], []
                for state, payload in items[i:i + self.cfg.batch_size]:
                    a, lp, v = self.act(state)
                    r = reward_fn(payload, self.cfg.ratios[a])
                    S.append(state); A.append(a); LP.append(lp); R.append(r); V.append(v); mean_r.append(r)
                loss = self._update(S, A, LP, R, V)
            print(f"[PPO] epoch {ep + 1}/{epochs} mean reward={np.mean(mean_r):.4f} loss={loss:.4f}")
        return self.net
