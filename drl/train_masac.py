"""
MASAC (Multi-Agent Soft Actor-Critic) para LoRaWAN — ns-3.

Arquitetura (parameter sharing por tipo de agente):
  - Actor SF  : MLP(obs=4 → hidden → 3 logits)   — compartilhado entre todos os agentes SF
  - Actor TP  : MLP(obs=4 → hidden → 3 logits)   — compartilhado entre todos os agentes TP
  - Critic Q1/Q2 : MLP(share_obs → hidden → 1)   — twin Q centralizados (estado global)
  - Temperatura α : parâmetro aprendido (auto-tuning de entropia)

Off-policy: replay buffer — mais eficiente em amostras que MAPPO (on-policy).
Escalável: custo O(N) — actor usa parameter sharing, critic usa MLP no estado global.

Uso:
    python train_masac.py --n-devices 400 --radius 120000 \
                          --path-loss-exp 2.75 --shadowing 8.0
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "mat_repo"))
from mat.envs.env_wrappers import ShareDummyVecEnv
from lorawan_mat_env import LorawanMatEnv

OUTPUT_DIR = Path(__file__).parent / "results_masac"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Redes neurais ──────────────────────────────────────────────────────────────

def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    """Actor discreto com parameter sharing. Retorna distribuição Categorical."""
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = mlp(obs_dim, hidden, n_actions)

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))

    def get_action(self, obs: torch.Tensor):
        dist   = self.forward(obs)
        action = dist.sample()
        log_p  = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_p, entropy

    def log_prob_all(self, obs: torch.Tensor) -> torch.Tensor:
        """Retorna log-probs de todas as ações (shape: batch × n_actions)."""
        logits = self.net(obs)
        return F.log_softmax(logits, dim=-1)


class Critic(nn.Module):
    """Q-value centralizado: recebe estado global e retorna escalar."""
    def __init__(self, share_obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(share_obs_dim, hidden, 1)

    def forward(self, share_obs: torch.Tensor) -> torch.Tensor:
        return self.net(share_obs)


# ── Replay Buffer ──────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Replay buffer circular para transições multi-agente."""

    def __init__(self, capacity: int, n_agents: int,
                 obs_dim: int, share_obs_dim: int):
        self.capacity      = capacity
        self.n_agents      = n_agents
        self.obs_dim       = obs_dim
        self.share_obs_dim = share_obs_dim
        self.ptr = 0
        self.size = 0

        self.obs        = np.zeros((capacity, n_agents, obs_dim),        np.float32)
        self.share_obs  = np.zeros((capacity, share_obs_dim),            np.float32)
        self.actions    = np.zeros((capacity, n_agents),                  np.int64)
        self.rewards    = np.zeros((capacity, 1),                         np.float32)
        self.next_obs   = np.zeros((capacity, n_agents, obs_dim),        np.float32)
        self.next_share = np.zeros((capacity, share_obs_dim),            np.float32)
        self.dones      = np.zeros((capacity, 1),                         np.float32)

    def push(self, obs, share_obs, actions, reward,
             next_obs, next_share_obs, done):
        i = self.ptr
        self.obs[i]       = obs            # (n_agents, obs_dim)
        self.share_obs[i] = share_obs[0]   # (share_obs_dim,) — igual para todos
        self.actions[i]   = actions        # (n_agents,)
        self.rewards[i]   = reward         # scalar
        self.next_obs[i]  = next_obs
        self.next_share[i]= next_share_obs[0]
        self.dones[i]     = float(done)
        self.ptr  = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.obs[idx]),         # (B, N, obs_dim)
            torch.FloatTensor(self.share_obs[idx]),   # (B, share_dim)
            torch.LongTensor(self.actions[idx]),      # (B, N)
            torch.FloatTensor(self.rewards[idx]),     # (B, 1)
            torch.FloatTensor(self.next_obs[idx]),
            torch.FloatTensor(self.next_share[idx]),
            torch.FloatTensor(self.dones[idx]),       # (B, 1)
        )

    def ready(self, batch_size: int) -> bool:
        return self.size >= batch_size


# ── Métricas ───────────────────────────────────────────────────────────────────

class Metrics:
    def __init__(self, log_file: Path):
        self.ep_rewards:        list[float] = []
        self.ep_throughputs:    list[float] = []
        self.ep_energies:       list[float] = []
        self.ep_pdrs:           list[float] = []
        self.ep_collision_rate: list[float] = []
        self._log = logging.getLogger("masac")
        self._log.setLevel(logging.INFO)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setFormatter(logging.Formatter("%(message)s"))
        self._log.addHandler(fh)

    def record(self, reward: float, info: dict):
        tput  = info.get("throughput_bps",  0.0)
        energy= info.get("total_energy_j",  0.0)
        pdr   = info.get("global_pdr",       info.get("mean_pdr", 0.0))
        coll  = info.get("collision_rate",   0.0)
        tput_n= info.get("throughput_norm",  0.0)

        self.ep_rewards.append(reward)
        self.ep_throughputs.append(tput)
        self.ep_energies.append(energy)
        self.ep_pdrs.append(pdr)
        self.ep_collision_rate.append(coll)

        ep  = len(self.ep_rewards)
        msg = (
            f"Ep {ep:4d} | reward={reward:+.3f}"
            f" | Tput={tput:.2f}bps (norm={tput_n:.3f})"
            f" | E={energy:.2f}J"
            f" | PDR={pdr:.3f}"
            f" | Coll={coll*100:.1f}%"
        )
        print(msg)
        self._log.info(msg)

    def plot(self, path: Path):
        W   = 15
        eps = list(range(1, len(self.ep_rewards) + 1))
        eff = [t / max(e, 1e-9) for t, e in zip(self.ep_throughputs, self.ep_energies)]
        ma  = lambda v: [np.mean(v[max(0,i-W+1):i+1]) for i in range(len(v))]

        fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
        axes = axes.flatten()
        datasets = [
            (self.ep_rewards,                "Recompensa",                    "tab:blue"),
            (self.ep_throughputs,            "Throughput (bps)",              "tab:green"),
            (self.ep_pdrs,                   "PDR Global",                    "tab:cyan"),
            (self.ep_energies,               "Energia total (J/ep)",          "tab:orange"),
            (eff,                            "Eficiência Energética (bps/J)", "tab:olive"),
            ([c*100 for c in self.ep_collision_rate], "Taxa de Colisões (%)", "tab:red"),
        ]
        for ax, (data, label, color) in zip(axes, datasets):
            ax.plot(eps, data, lw=0.6, alpha=0.3, color=color)
            ax.plot(eps, ma(data), lw=2.0, color=color, label=f"MA-{W}")
            ax.set_ylabel(label, fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8, loc="lower right")
        axes[-1].set_xlabel("Episódio", fontsize=10)
        axes[-2].set_xlabel("Episódio", fontsize=10)

        W_s = 20
        fig.suptitle(
            f"MASAC LoRaWAN — {len(eps)} episódios\n"
            f"reward: {np.mean(self.ep_rewards[-W_s:]):.2f}±{np.std(self.ep_rewards[-W_s:]):.2f}  "
            f"PDR: {np.mean(self.ep_pdrs[-W_s:])*100:.1f}%  "
            f"Coll: {np.mean(self.ep_collision_rate[-W_s:])*100:.1f}%",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Gráfico salvo em {path}")


# ── Treino ─────────────────────────────────────────────────────────────────────

def train(cli):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N      = cli.n_devices
    n_agents      = 2 * N
    obs_dim       = 4
    share_obs_dim = 4 * N
    n_actions     = 3
    hidden        = 256 if N >= 200 else 64

    log_file = OUTPUT_DIR / "training.log"
    with open(log_file, "a") as f:
        f.write(
            f"\n{'='*65}\n"
            f"  MASAC LoRaWAN | {N} EDs | {cli.n_gateways} GWs | {n_agents} agentes | {cli.total_timesteps} timesteps\n"
            f"  n_steps={cli.n_steps}  γ={cli.gamma}  lr={cli.lr}  τ={cli.tau}  device={device}\n"
            f"  buffer={cli.buffer_size}  batch={cli.batch_size}  updates/step={cli.updates_per_step}  learning_starts={cli.learning_starts}\n"
            f"  Raio={cli.radius/1000:.1f}km  pathLossExp={cli.path_loss_exp}  shadowing={cli.shadowing}dB\n"
            f"{'='*65}\n"
        )

    print(f"\n{'='*65}")
    print(f"  MASAC LoRaWAN | {N} EDs | {cli.n_gateways} GWs | {n_agents} agentes | {cli.total_timesteps} timesteps")
    print(f"  n_steps={cli.n_steps}  γ={cli.gamma}  lr={cli.lr}  τ={cli.tau}  device={device}")
    print(f"  buffer={cli.buffer_size}  batch={cli.batch_size}  updates/step={cli.updates_per_step}  learning_starts={cli.learning_starts}")
    print(f"  Raio={cli.radius/1000:.1f}km  pathLossExp={cli.path_loss_exp}  shadowing={cli.shadowing}dB")
    print(f"{'='*65}\n")

    # ── Ambiente ──────────────────────────────────────────────────────────────
    def make_env(seed):
        def _init():
            return LorawanMatEnv(
                n_devices=N, n_gateways=cli.n_gateways,
                n_steps=cli.n_steps,
                step_duration=cli.step_duration, app_period=cli.app_period,
                radius=cli.radius, port=cli.port,
                alpha=cli.alpha, beta=cli.beta,
                seed=seed,
                path_loss_exp=cli.path_loss_exp,
                shadowing=cli.shadowing,
            )
        return _init

    envs = ShareDummyVecEnv([make_env(cli.seed)])

    # ── Redes ─────────────────────────────────────────────────────────────────
    actor_sf  = Actor(obs_dim, n_actions, hidden=64).to(device)
    actor_tp  = Actor(obs_dim, n_actions, hidden=64).to(device)

    critic1   = Critic(share_obs_dim, hidden=hidden).to(device)
    critic2   = Critic(share_obs_dim, hidden=hidden).to(device)
    critic1_t = Critic(share_obs_dim, hidden=hidden).to(device)
    critic2_t = Critic(share_obs_dim, hidden=hidden).to(device)
    critic1_t.load_state_dict(critic1.state_dict())
    critic2_t.load_state_dict(critic2.state_dict())

    # Temperatura α — aprendida automaticamente
    target_entropy = -np.log(1.0 / n_actions) * n_agents   # H* = N * log(3)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    alpha     = log_alpha.exp().item()

    opt_actor  = optim.Adam(
        list(actor_sf.parameters()) + list(actor_tp.parameters()), lr=cli.lr)
    opt_critic = optim.Adam(
        list(critic1.parameters()) + list(critic2.parameters()), lr=cli.lr)
    opt_alpha  = optim.Adam([log_alpha], lr=cli.lr)

    buf = ReplayBuffer(cli.buffer_size, n_agents, obs_dim, share_obs_dim)

    metrics = Metrics(log_file)
    writer  = SummaryWriter(log_dir=str(OUTPUT_DIR / "tb_logs"))

    episodes   = cli.total_timesteps // cli.n_steps
    t0         = time.time()

    # ── Loop principal ────────────────────────────────────────────────────────
    for episode in range(episodes):
        obs_np, share_np, _ = envs.reset()   # (1, 2N, 4), (1, 2N, share_dim)
        ep_reward  = 0.0
        last_info  = {}

        for step in range(cli.n_steps):
            obs_t   = torch.FloatTensor(obs_np[0]).to(device)   # (2N, 4)
            share_t = torch.FloatTensor(share_np[0]).to(device) # (2N, share_dim)

            with torch.no_grad():
                act_sf, _, _ = actor_sf.get_action(obs_t[:N])    # (N,)
                act_tp, _, _ = actor_tp.get_action(obs_t[N:])    # (N,)
                actions = torch.cat([act_sf, act_tp]).cpu().numpy()  # (2N,)

            actions_env = actions.reshape(1, n_agents, 1)
            obs_np2, share_np2, rews_np, dones_np, infos, _ = envs.step(actions_env)

            rew       = float(rews_np[0].mean())
            ep_reward += rew
            raw       = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            last_info = raw if isinstance(raw, dict) else {}
            done      = bool(dones_np[0].any())

            buf.push(
                obs_np[0],    share_np[0],    actions,
                np.array([[rew]], dtype=np.float32),
                obs_np2[0],   share_np2[0],   done,
            )

            obs_np, share_np = obs_np2, share_np2

            # ── Atualizações SAC ──────────────────────────────────────────────
            if buf.size >= cli.learning_starts and buf.ready(cli.batch_size):
                for _ in range(cli.updates_per_step):
                    obs_b, sobs_b, act_b, rew_b, nobs_b, nsobs_b, done_b = \
                        buf.sample(cli.batch_size)
                    obs_b   = obs_b.to(device)
                    sobs_b  = sobs_b.to(device)
                    act_b   = act_b.to(device)
                    rew_b   = rew_b.to(device)
                    nobs_b  = nobs_b.to(device)
                    nsobs_b = nsobs_b.to(device)
                    done_b  = done_b.to(device)

                    alpha = log_alpha.exp().detach()

                    # ── Critic update ─────────────────────────────────────────
                    with torch.no_grad():
                        # Ações e entropias do próximo estado
                        lp_sf = actor_sf.log_prob_all(nobs_b[:, :N].reshape(-1, obs_dim))  # (B*N, 3)
                        lp_tp = actor_tp.log_prob_all(nobs_b[:, N:].reshape(-1, obs_dim))
                        lp_sf = lp_sf.reshape(cli.batch_size, N, n_actions)
                        lp_tp = lp_tp.reshape(cli.batch_size, N, n_actions)

                        # Entropia esperada do próximo passo
                        probs_sf   = lp_sf.exp()
                        probs_tp   = lp_tp.exp()
                        entropy_sf = -(probs_sf * lp_sf).sum(-1).mean(-1, keepdim=True)  # (B,1)
                        entropy_tp = -(probs_tp * lp_tp).sum(-1).mean(-1, keepdim=True)
                        next_entropy = entropy_sf + entropy_tp  # (B,1)

                        q1_t = critic1_t(nsobs_b)   # (B, 1)
                        q2_t = critic2_t(nsobs_b)
                        q_next = torch.min(q1_t, q2_t) + alpha * next_entropy
                        q_target = rew_b + cli.gamma * (1 - done_b) * q_next

                    q1_pred = critic1(sobs_b)
                    q2_pred = critic2(sobs_b)
                    critic_loss = F.mse_loss(q1_pred, q_target) + \
                                  F.mse_loss(q2_pred, q_target)

                    opt_critic.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(critic1.parameters()) + list(critic2.parameters()), 0.5)
                    opt_critic.step()

                    # ── Actor update ──────────────────────────────────────────
                    lp_sf_curr = actor_sf.log_prob_all(obs_b[:, :N].reshape(-1, obs_dim))
                    lp_tp_curr = actor_tp.log_prob_all(obs_b[:, N:].reshape(-1, obs_dim))
                    lp_sf_curr = lp_sf_curr.reshape(cli.batch_size, N, n_actions)
                    lp_tp_curr = lp_tp_curr.reshape(cli.batch_size, N, n_actions)

                    p_sf = lp_sf_curr.exp()
                    p_tp = lp_tp_curr.exp()
                    ent_sf = -(p_sf * lp_sf_curr).sum(-1).mean(-1, keepdim=True)
                    ent_tp = -(p_tp * lp_tp_curr).sum(-1).mean(-1, keepdim=True)
                    total_entropy = ent_sf + ent_tp  # (B, 1)

                    with torch.no_grad():
                        q_val = critic1(sobs_b)

                    actor_loss = (-q_val - alpha * total_entropy).mean()

                    opt_actor.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(actor_sf.parameters()) + list(actor_tp.parameters()), 0.5)
                    opt_actor.step()

                    # ── Temperatura update ────────────────────────────────────
                    alpha_loss = (log_alpha * (
                        total_entropy.detach() - target_entropy
                    )).mean()
                    opt_alpha.zero_grad()
                    alpha_loss.backward()
                    opt_alpha.step()

                    # ── Soft target update ────────────────────────────────────
                    for p, pt in zip(critic1.parameters(), critic1_t.parameters()):
                        pt.data.mul_(1 - cli.tau).add_(cli.tau * p.data)
                    for p, pt in zip(critic2.parameters(), critic2_t.parameters()):
                        pt.data.mul_(1 - cli.tau).add_(cli.tau * p.data)

        # ── Fim do episódio ────────────────────────────────────────────────────
        ep_idx = episode + 1
        metrics.record(ep_reward, last_info)

        # Checkpoint periódico
        if ep_idx % cli.save_every == 0 or ep_idx == episodes:
            ckpt = OUTPUT_DIR / f"masac_lorawan_ep{ep_idx}.pt"
            torch.save({
                "episode":  ep_idx,
                "actor_sf": actor_sf.state_dict(),
                "actor_tp": actor_tp.state_dict(),
                "critic1":  critic1.state_dict(),
                "critic2":  critic2.state_dict(),
            }, ckpt)
            import shutil; shutil.copy(ckpt, OUTPUT_DIR / "masac_lorawan.pt")

        writer.add_scalar("reward",         ep_reward,                              ep_idx)
        writer.add_scalar("throughput_bps", last_info.get("throughput_bps",  0.0),  ep_idx)
        writer.add_scalar("total_energy_j", last_info.get("total_energy_j",  0.0),  ep_idx)
        writer.add_scalar("global_pdr",     last_info.get("global_pdr",       0.0), ep_idx)
        writer.add_scalar("collision_rate", last_info.get("collision_rate",   0.0), ep_idx)
        writer.add_scalar("alpha",          log_alpha.exp().item(),                  ep_idx)

        if ep_idx % 50 == 0:
            fps = ep_idx * cli.n_steps / (time.time() - t0)
            print(f"  [ep {ep_idx}/{episodes}]  FPS={fps:.1f}  α={log_alpha.exp().item():.4f}")

    # ── Salva ──────────────────────────────────────────────────────────────────
    torch.save({
        "actor_sf": actor_sf.state_dict(),
        "actor_tp": actor_tp.state_dict(),
        "critic1":  critic1.state_dict(),
        "critic2":  critic2.state_dict(),
    }, OUTPUT_DIR / "masac_lorawan.pt")
    print(f"\nModelo salvo em {OUTPUT_DIR / 'masac_lorawan.pt'}")

    writer.close()
    metrics.plot(OUTPUT_DIR / "masac_training_curves.png")
    envs.close()
    return metrics


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-devices",        type=int,   default=400)
    p.add_argument("--n-gateways",       type=int,   default=4)
    p.add_argument("--n-steps",          type=int,   default=30)
    p.add_argument("--step-duration",    type=float, default=600.0)
    p.add_argument("--app-period",       type=float, default=60.0)
    p.add_argument("--radius",           type=float, default=120_000.0)
    p.add_argument("--port",             type=int,   default=5563)
    p.add_argument("--alpha",            type=float, default=1.0)
    p.add_argument("--beta",             type=float, default=1.0)
    p.add_argument("--total-timesteps",  type=int,   default=30_000)
    p.add_argument("--gamma",            type=float, default=0.99)
    p.add_argument("--lr",               type=float, default=1e-4)
    p.add_argument("--tau",              type=float, default=0.01,
                   help="Coeficiente de soft update dos targets")
    p.add_argument("--buffer-size",      type=int,   default=15_000,
                   help="Capacidade do replay buffer (transições)")
    p.add_argument("--batch-size",       type=int,   default=128)
    p.add_argument("--updates-per-step", type=int,   default=2,
                   help="Atualizações de gradiente por passo do ambiente")
    p.add_argument("--learning-starts",  type=int,   default=300,
                   help="Mínimo de transições no buffer antes de atualizar")
    p.add_argument("--path-loss-exp",    type=float, default=2.75)
    p.add_argument("--shadowing",        type=float, default=8.0)
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--save-every",       type=int,   default=50,
                   help="Salva checkpoint a cada N episódios")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
