"""
MAPPO (Multi-Agent PPO) para LoRaWAN — comparativo com MAT.

20 agentes cooperativos (mesmo setup do MAT):
  - Agentes  0-9  : controlam SF   {diminuir, manter, aumentar}
  - Agentes 10-19 : controlam TxPow {diminuir, manter, aumentar}

Arquitetura (parameter sharing por tipo de agente):
  - Actor SF : MLP(obs=4  → 64 → 64 → 3 logits)
  - Actor TP : MLP(obs=4  → 64 → 64 → 3 logits)
  - Critic   : MLP(share_obs=40 → 64 → 64 → 1)  — centralizado

Uso:
    python train_mappo.py [--n-devices N] [--total-timesteps T] [--port P]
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
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "mat_repo"))
from mat.envs.env_wrappers import ShareDummyVecEnv
from lorawan_mat_env import LorawanMatEnv

OUTPUT_DIR = Path(__file__).parent / "results_mappo"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Redes neurais ──────────────────────────────────────────────────────────────

def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = mlp(obs_dim, hidden, n_actions)

    def forward(self, obs: torch.Tensor):
        return Categorical(logits=self.net(obs))

    def get_action(self, obs: torch.Tensor):
        dist = self.forward(obs)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        dist = self.forward(obs)
        return dist.log_prob(action), dist.entropy()


class Critic(nn.Module):
    def __init__(self, share_obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = mlp(share_obs_dim, hidden, 1)

    def forward(self, share_obs: torch.Tensor) -> torch.Tensor:
        return self.net(share_obs)


# ── Rollout buffer ─────────────────────────────────────────────────────────────

class RolloutBuffer:
    def __init__(self, n_steps: int, n_agents: int, obs_dim: int, share_obs_dim: int):
        self.n_steps     = n_steps
        self.n_agents    = n_agents
        self.obs         = np.zeros((n_steps, n_agents, obs_dim),       dtype=np.float32)
        self.share_obs   = np.zeros((n_steps, n_agents, share_obs_dim), dtype=np.float32)
        self.actions     = np.zeros((n_steps, n_agents),                dtype=np.int64)
        self.log_probs   = np.zeros((n_steps, n_agents),                dtype=np.float32)
        self.rewards     = np.zeros((n_steps, n_agents),                dtype=np.float32)
        self.dones       = np.zeros((n_steps, n_agents),                dtype=np.float32)
        self.values      = np.zeros((n_steps, n_agents),                dtype=np.float32)
        self.step        = 0

    def add(self, obs, share_obs, actions, log_probs, rewards, dones, values):
        self.obs[self.step]       = obs
        self.share_obs[self.step] = share_obs
        self.actions[self.step]   = actions
        self.log_probs[self.step] = log_probs
        self.rewards[self.step]   = rewards
        self.dones[self.step]     = dones
        self.values[self.step]    = values
        self.step += 1

    def compute_returns(self, last_values: np.ndarray, gamma: float, gae_lambda: float):
        advantages = np.zeros_like(self.rewards)
        last_gae   = np.zeros(self.n_agents, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            next_val   = last_values if t == self.n_steps - 1 else self.values[t + 1]
            next_done  = self.dones[t]
            delta      = self.rewards[t] + gamma * next_val * (1 - next_done) - self.values[t]
            last_gae   = delta + gamma * gae_lambda * (1 - next_done) * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns

    def reset(self):
        self.step = 0


# ── Métricas ───────────────────────────────────────────────────────────────────

class Metrics:
    def __init__(self):
        self.ep_rewards:        list[float] = []
        self.ep_throughputs:    list[float] = []
        self.ep_energies:       list[float] = []
        self.ep_tput_norm:      list[float] = []
        self.ep_energy_norm:    list[float] = []
        self.ep_collision_rate: list[float] = []
        self.ep_global_pdr:     list[float] = []

    def record(self, reward: float, info: dict):
        self.ep_rewards.append(reward)
        self.ep_throughputs.append(info.get("throughput_bps", 0.0))
        self.ep_energies.append(info.get("total_energy_j", 0.0))
        self.ep_tput_norm.append(info.get("throughput_norm", 0.0))
        self.ep_energy_norm.append(info.get("energy_norm", 0.0))
        self.ep_collision_rate.append(info.get("collision_rate", 0.0))
        self.ep_global_pdr.append(info.get("global_pdr", 0.0))
        ep = len(self.ep_rewards)
        msg = (
            f"Ep {ep:4d} | reward={reward:+.3f}"
            f" | Tput={self.ep_throughputs[-1]:.2f}bps"
            f" (norm={self.ep_tput_norm[-1]:.3f})"
            f" | E={self.ep_energies[-1]:.2f}J"
            f" (norm={self.ep_energy_norm[-1]:.3f})"
            f" | PDR={self.ep_global_pdr[-1]:.3f}"
            f" | Coll={self.ep_collision_rate[-1]*100:.1f}%"
        )
        print(msg)
        logging.info(msg)

    def plot(self, path: Path):
        fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
        axes = axes.flatten()
        w = 20
        kernel = np.ones(w) / w

        datasets = [
            (self.ep_rewards,        "Recompensa (α·Tput_norm − β·E_norm)", "tab:blue"),
            (self.ep_throughputs,    "Throughput total (bps)",               "tab:green"),
            (self.ep_energies,       "Energia total (J/ep)",                 "tab:orange"),
            (self.ep_tput_norm,      "Throughput norm [0,1]",                "tab:cyan"),
            (self.ep_global_pdr,     "PDR Global [0,1]",                     "tab:purple"),
            (self.ep_collision_rate, "Taxa de Colisões [0,1]",               "tab:red"),
        ]
        for ax, (data, label, color) in zip(axes, datasets):
            ax.plot(data, lw=0.7, alpha=0.4, color=color)
            if len(data) >= w:
                ax.plot(range(w-1, len(data)),
                        np.convolve(data, kernel, "valid"), lw=1.8, color=color)
            ax.set_ylabel(label, fontsize=8); ax.grid(True, alpha=0.3)
        for ax in axes[4:]:
            ax.set_xlabel("Episódio")
        fig.suptitle("MAPPO — LoRaWAN SF + TxPower (20 agentes)\nRecompensa: Throughput vs Energia (Max-Min norm)", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"Gráfico salvo em {path}")


# ── Treino ─────────────────────────────────────────────────────────────────────

def train(cli):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_agents = 2 * cli.n_devices

    # Configura logging para arquivo e stdout
    log_file = OUTPUT_DIR / "training.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a"),
        ],
    )

    header = (
        f"\n{'='*65}\n"
        f"  MAPPO LoRaWAN | {cli.n_devices} EDs | {cli.n_gateways} GWs | {n_agents} agentes | {cli.total_timesteps} timesteps\n"
        f"  n_steps={cli.n_steps}  γ={cli.gamma}  lr={cli.lr}  device={device}\n"
        f"  Recompensa: α={cli.alpha}·Tput_norm − β={cli.beta}·Energy_norm  (Max-Min norm)\n"
        f"  Raio={cli.radius/1000:.1f}km  pathLossExp={cli.path_loss_exp}  shadowing={cli.shadowing}dB\n"
        f"{'='*65}\n"
    )
    print(header)
    logging.info(header)

    N = cli.n_devices
    obs_dim      = 4
    share_obs_dim= 4 * N
    n_actions    = 3

    # Ambiente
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

    # TensorBoard writer
    tb_log_dir = OUTPUT_DIR / "tb_logs"
    writer = SummaryWriter(log_dir=str(tb_log_dir))

    # Tamanho do hidden escala com a dimensão do share_obs para evitar gargalo
    hidden = 256 if share_obs_dim >= 400 else 64

    # Redes (parameter sharing por tipo)
    actor_sf = Actor(obs_dim, n_actions, hidden=64).to(device)
    actor_tp = Actor(obs_dim, n_actions, hidden=64).to(device)
    critic   = Critic(share_obs_dim, hidden=hidden).to(device)

    optimizer = optim.Adam(
        list(actor_sf.parameters()) +
        list(actor_tp.parameters()) +
        list(critic.parameters()),
        lr=cli.lr, eps=1e-5,
    )

    buf     = RolloutBuffer(cli.n_steps, 2*N, obs_dim, share_obs_dim)
    metrics = Metrics()

    episodes  = cli.total_timesteps // cli.n_steps
    ep_reward = 0.0
    last_info : dict = {}

    # Reset inicial
    obs_np, share_np, _ = envs.reset()  # (1, 2N, dim)
    obs_t   = torch.from_numpy(obs_np[0]).to(device)       # (2N, 4)
    share_t = torch.from_numpy(share_np[0]).to(device)     # (2N, 40)

    t0 = time.time()

    for episode in range(episodes):
        buf.reset()

        # ── Coleta de rollout ──────────────────────────────────────────────────
        with torch.no_grad():
            for step in range(cli.n_steps):
                # SF agents (0..N-1), TP agents (N..2N-1)
                obs_sf = obs_t[:N]   # (N, 4)
                obs_tp = obs_t[N:]   # (N, 4)

                act_sf, lp_sf, _ = actor_sf.get_action(obs_sf)
                act_tp, lp_tp, _ = actor_tp.get_action(obs_tp)

                actions  = torch.cat([act_sf, act_tp])          # (2N,)
                log_probs= torch.cat([lp_sf, lp_tp])            # (2N,)
                values   = critic(share_t).squeeze(-1)           # (2N,)

                # Step no ambiente
                actions_env = actions.cpu().numpy().reshape(1, 2*N, 1)
                obs_np2, share_np2, rews_np, dones_np, infos, _ = envs.step(actions_env)

                ep_reward += float(rews_np[0].mean())
                raw = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
                last_info = raw if isinstance(raw, dict) else {}

                buf.add(
                    obs_np[0], share_np[0],
                    actions.cpu().numpy(),
                    log_probs.cpu().numpy(),
                    rews_np[0, :, 0],
                    dones_np[0].astype(np.float32),
                    values.cpu().numpy(),
                )

                obs_np, share_np = obs_np2, share_np2
                obs_t   = torch.from_numpy(obs_np[0]).to(device)
                share_t = torch.from_numpy(share_np[0]).to(device)

        # ── Compute returns ────────────────────────────────────────────────────
        with torch.no_grad():
            last_vals = critic(share_t).squeeze(-1).cpu().numpy()

        advantages, returns = buf.compute_returns(last_vals, cli.gamma, cli.gae_lam)
        adv_t  = torch.from_numpy(advantages).to(device)   # (T, 2N)
        ret_t  = torch.from_numpy(returns).to(device)
        obs_b  = torch.from_numpy(buf.obs).to(device)      # (T, 2N, 4)
        sobs_b = torch.from_numpy(buf.share_obs).to(device)# (T, 2N, 40)
        act_b  = torch.from_numpy(buf.actions).to(device)  # (T, 2N)
        lp_b   = torch.from_numpy(buf.log_probs).to(device)# (T, 2N)

        # Normaliza vantagens
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        T = cli.n_steps
        # ── Epochs de PPO ─────────────────────────────────────────────────────
        for _ in range(cli.n_epochs):
            # SF
            new_lp_sf, ent_sf = actor_sf.evaluate(
                obs_b[:, :N].reshape(-1, obs_dim),
                act_b[:, :N].reshape(-1),
            )
            new_lp_sf = new_lp_sf.reshape(T, N)
            ent_sf    = ent_sf.reshape(T, N)

            # TP
            new_lp_tp, ent_tp = actor_tp.evaluate(
                obs_b[:, N:].reshape(-1, obs_dim),
                act_b[:, N:].reshape(-1),
            )
            new_lp_tp = new_lp_tp.reshape(T, N)
            ent_tp    = ent_tp.reshape(T, N)

            new_lp = torch.cat([new_lp_sf, new_lp_tp], dim=1)  # (T, 2N)
            ent    = torch.cat([ent_sf,    ent_tp],    dim=1)

            ratio = (new_lp - lp_b).exp()
            adv_flat = adv_t
            pg_loss1 = -adv_flat * ratio
            pg_loss2 = -adv_flat * ratio.clamp(1 - cli.clip, 1 + cli.clip)
            pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

            # Crítico
            val_pred = critic(sobs_b.reshape(-1, share_obs_dim)).reshape(T, 2*N)
            v_loss   = ((val_pred - ret_t) ** 2).mean()

            loss = pg_loss + cli.vf_coef * v_loss - cli.ent_coef * ent.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(actor_sf.parameters()) +
                list(actor_tp.parameters()) +
                list(critic.parameters()),
                cli.max_grad_norm,
            )
            optimizer.step()

        metrics.record(ep_reward, last_info)

        # TensorBoard — escalares por episódio
        ep_idx = episode + 1

        # Checkpoint periódico
        if ep_idx % cli.save_every == 0 or ep_idx == episodes:
            ckpt = OUTPUT_DIR / f"mappo_lorawan_ep{ep_idx}.pt"
            torch.save({
                "episode":   ep_idx,
                "actor_sf":  actor_sf.state_dict(),
                "actor_tp":  actor_tp.state_dict(),
                "critic":    critic.state_dict(),
            }, ckpt)
            # Mantém também o último como "best"
            import shutil; shutil.copy(ckpt, OUTPUT_DIR / "mappo_lorawan.pt")
        writer.add_scalar("reward",         ep_reward,                                ep_idx)
        writer.add_scalar("throughput_bps", last_info.get("throughput_bps", 0.0),     ep_idx)
        writer.add_scalar("total_energy_j", last_info.get("total_energy_j", 0.0),     ep_idx)
        writer.add_scalar("global_pdr",     last_info.get("global_pdr", 0.0),         ep_idx)
        writer.add_scalar("collision_rate", last_info.get("collision_rate", 0.0),     ep_idx)

        ep_reward = 0.0

        if (episode + 1) % 50 == 0:
            fps = (episode + 1) * cli.n_steps / (time.time() - t0)
            print(f"  [ep {episode+1}/{episodes}]  FPS={fps:.1f}")

    # Salva modelo e gráfico
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "actor_sf": actor_sf.state_dict(),
        "actor_tp": actor_tp.state_dict(),
        "critic":   critic.state_dict(),
    }, OUTPUT_DIR / "mappo_lorawan.pt")
    print(f"\nModelo salvo em {OUTPUT_DIR / 'mappo_lorawan.pt'}")

    metrics.plot(OUTPUT_DIR / "mappo_training.png")
    writer.close()
    envs.close()
    return metrics


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-devices",       type=int,   default=100)
    p.add_argument("--n-gateways",      type=int,   default=4)
    p.add_argument("--n-steps",         type=int,   default=30)
    p.add_argument("--step-duration",   type=float, default=600.0)
    p.add_argument("--app-period",      type=float, default=60.0)
    p.add_argument("--radius",          type=float, default=120_000.0)
    p.add_argument("--port",            type=int,   default=5563)
    p.add_argument("--alpha",           type=float, default=1.0,  help="Peso do throughput normalizado")
    p.add_argument("--beta",            type=float, default=1.0,  help="Peso da energia normalizada")
    p.add_argument("--total-timesteps", type=int,   default=30_000)
    p.add_argument("--n-epochs",        type=int,   default=5)
    p.add_argument("--gamma",           type=float, default=0.99)
    p.add_argument("--gae-lam",         type=float, default=0.95)
    p.add_argument("--lr",              type=float, default=3e-4)
    p.add_argument("--clip",            type=float, default=0.2)
    p.add_argument("--vf-coef",         type=float, default=0.5)
    p.add_argument("--ent-coef",        type=float, default=0.01)
    p.add_argument("--max-grad-norm",   type=float, default=0.5)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--path-loss-exp",   type=float, default=2.75)
    p.add_argument("--shadowing",       type=float, default=8.0)
    p.add_argument("--save-every",      type=int,   default=50,
                   help="Salva checkpoint a cada N episódios")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
