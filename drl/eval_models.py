"""
Avaliação dos modelos treinados MAPPO e MASAC para LoRaWAN.
Carrega checkpoint salvo, roda N episódios de inferência pura (sem gradientes)
e coleta: throughput, energia, PDR, colisões, SNR médio.

Uso:
    python eval_models.py --algorithm mappo --n-devices 100 \
                          --checkpoint results_mappo/mappo_lorawan.pt \
                          --eval-episodes 20

Saída: results_eval/eval_<algo>_<N>eds.csv  (acumula por modelo)
"""

from __future__ import annotations
import argparse, csv, os, sys, time
from pathlib import Path

import numpy as np
import torch

_DRL_DIR = Path(__file__).parent
sys.path.insert(0, str(_DRL_DIR / "mat_repo"))
from mat.envs.env_wrappers import ShareDummyVecEnv
from lorawan_mat_env import LorawanMatEnv

RESULTS_EVAL = _DRL_DIR / "results_eval"
RESULTS_EVAL.mkdir(exist_ok=True)

# ── Redes (mesmas arquiteturas dos scripts de treino) ──────────────────────────
import torch.nn as nn
from torch.distributions import Categorical

def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )

class Actor(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = mlp(obs_dim, hidden, n_actions)
    def forward(self, obs):
        return Categorical(logits=self.net(obs))
    def act(self, obs):
        return self.forward(obs).sample()


def load_mappo(ckpt_path, N, device):
    ck = torch.load(ckpt_path, map_location=device)
    actor_sf = Actor(4, 3, 64).to(device)
    actor_tp = Actor(4, 3, 64).to(device)
    actor_sf.load_state_dict(ck["actor_sf"])
    actor_tp.load_state_dict(ck["actor_tp"])
    actor_sf.eval(); actor_tp.eval()
    return actor_sf, actor_tp


def load_masac(ckpt_path, N, device):
    import torch.nn.functional as F
    class ActorM(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(4, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, 3),
            )
        def act(self, obs):
            return Categorical(logits=self.net(obs)).sample()

    ck = torch.load(ckpt_path, map_location=device)
    actor_sf = ActorM().to(device)
    actor_tp = ActorM().to(device)
    actor_sf.load_state_dict(ck["actor_sf"])
    actor_tp.load_state_dict(ck["actor_tp"])
    actor_sf.eval(); actor_tp.eval()
    return actor_sf, actor_tp


def run_eval(cli):
    device   = torch.device("cpu")
    N        = cli.n_devices
    n_agents = 2 * N
    algo     = cli.algorithm.lower()

    print(f"\n{'='*60}")
    print(f"  Avaliação: {algo.upper()} | {N} EDs | {cli.eval_episodes} episódios")
    print(f"  Checkpoint: {cli.checkpoint}")
    print(f"{'='*60}\n")

    # Carrega modelo
    if algo == "mappo":
        actor_sf, actor_tp = load_mappo(cli.checkpoint, N, device)
    elif algo == "masac":
        actor_sf, actor_tp = load_masac(cli.checkpoint, N, device)
    else:
        raise ValueError(f"Algoritmo desconhecido: {algo}")

    # Ambiente
    def make_env(seed):
        def _init():
            return LorawanMatEnv(
                n_devices=N, n_gateways=cli.n_gateways,
                n_steps=cli.n_steps,
                step_duration=cli.step_duration,
                app_period=cli.app_period,
                radius=cli.radius, port=cli.port,
                alpha=1.0, beta=1.0,
                seed=seed,
                path_loss_exp=cli.path_loss_exp,
                shadowing=cli.shadowing,
            )
        return _init

    envs = ShareDummyVecEnv([make_env(cli.seed)])

    ep_results = []
    t0 = time.time()

    for ep in range(cli.eval_episodes):
        obs_np, share_np, _ = envs.reset()
        ep_reward     = 0.0
        ep_throughput = []
        ep_energy     = []
        ep_pdr        = []
        ep_coll       = []
        ep_snr        = []

        for step in range(cli.n_steps):
            obs_t = torch.FloatTensor(obs_np[0]).to(device)
            with torch.no_grad():
                act_sf = actor_sf.act(obs_t[:N])
                act_tp = actor_tp.act(obs_t[N:])
                actions = torch.cat([act_sf, act_tp]).cpu().numpy()

            actions_env = actions.reshape(1, n_agents, 1)
            obs_np, share_np, rews_np, dones_np, infos, _ = envs.step(actions_env)

            rew  = float(rews_np[0].mean())
            ep_reward += rew
            raw  = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            info = raw if isinstance(raw, dict) else {}

            ep_throughput.append(info.get("throughput_bps", 0.0))
            ep_energy.append(info.get("total_energy_j", 0.0))
            ep_pdr.append(info.get("global_pdr", 0.0))
            ep_coll.append(info.get("collision_rate", 0.0))
            ep_snr.append(info.get("mean_snr_db", 0.0))

        result = {
            "algoritmo":         algo.upper(),
            "n_devices":         N,
            "episodio":          ep + 1,
            "reward_ep":         round(ep_reward, 4),
            "reward_por_passo":  round(ep_reward / cli.n_steps, 4),
            "throughput_bps":    round(float(np.mean(ep_throughput)), 3),
            "energia_total_j":   round(float(np.mean(ep_energy)), 3),
            "pdr":               round(float(np.mean(ep_pdr)), 4),
            "taxa_colisoes_pct": round(float(np.mean(ep_coll)) * 100, 2),
            "snr_medio_dB":      round(float(np.mean(ep_snr)), 2),
            "eficiencia_bps_j":  round(
                float(np.mean(ep_throughput)) / max(float(np.mean(ep_energy)), 1e-9), 3),
        }
        ep_results.append(result)
        print(f"  Ep {ep+1:3d} | reward={result['reward_ep']:+.2f} | "
              f"Tput={result['throughput_bps']:.1f}bps | "
              f"PDR={result['pdr']:.1%} | Coll={result['taxa_colisoes_pct']:.1f}% | "
              f"SNR={result['snr_medio_dB']:.1f}dB")

    envs.close()

    # Estatísticas agregadas
    keys = ["reward_por_passo","throughput_bps","energia_total_j",
            "pdr","taxa_colisoes_pct","snr_medio_dB","eficiencia_bps_j"]
    agg = {k: round(float(np.mean([r[k] for r in ep_results])), 4) for k in keys}
    agg_std = {f"{k}_std": round(float(np.std([r[k] for r in ep_results])), 4) for k in keys}

    print(f"\n  {'─'*55}")
    print(f"  Média ({cli.eval_episodes} eps): "
          f"PDR={agg['pdr']:.1%}  Coll={agg['taxa_colisoes_pct']:.1f}%  "
          f"SNR={agg['snr_medio_dB']:.1f}dB  Eff={agg['eficiencia_bps_j']:.2f}bps/J")

    # Salva CSV por episódio
    ep_csv = RESULTS_EVAL / f"eval_{algo}_{N}eds_episodes.csv"
    with open(ep_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ep_results[0].keys())
        w.writeheader(); w.writerows(ep_results)
    print(f"  Salvo: {ep_csv}")

    # Salva CSV agregado (append)
    agg_csv = RESULTS_EVAL / "eval_summary.csv"
    write_header = not agg_csv.exists()
    summary_row = {
        "algoritmo": algo.upper(), "n_devices": N,
        "n_eval_episodes": cli.eval_episodes,
        "checkpoint": cli.checkpoint,
        **agg, **agg_std,
    }
    with open(agg_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_row.keys())
        if write_header: w.writeheader()
        w.writerow(summary_row)
    print(f"  Salvo: {agg_csv}")

    elapsed = time.time() - t0
    print(f"  Tempo: {elapsed:.1f}s\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algorithm",       required=True, choices=["mappo","masac"])
    p.add_argument("--n-devices",       type=int,   required=True)
    p.add_argument("--checkpoint",      required=True, help="Caminho para o .pt salvo")
    p.add_argument("--eval-episodes",   type=int,   default=20)
    p.add_argument("--n-gateways",      type=int,   default=4)
    p.add_argument("--n-steps",         type=int,   default=30)
    p.add_argument("--step-duration",   type=float, default=600.0)
    p.add_argument("--app-period",      type=float, default=60.0)
    p.add_argument("--radius",          type=float, default=120_000.0)
    p.add_argument("--port",            type=int,   default=5563)
    p.add_argument("--path-loss-exp",   type=float, default=2.75)
    p.add_argument("--shadowing",       type=float, default=8.0)
    p.add_argument("--seed",            type=int,   default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
