"""
Treinamento Multi-Agent Transformer (MAT) para LoRaWAN no ns-3.

2×N agentes cooperativos:
  - Agentes  0..N-1  : controlam SF   de cada dispositivo {diminuir, manter, aumentar}
  - Agentes  N..2N-1 : controlam TxPow de cada dispositivo {diminuir, manter, aumentar}

Uso:
    python train_mat.py --n-devices 400 --radius 120000 --path-loss-exp 2.75 --shadowing 8.0
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

_DRL_DIR = Path(__file__).parent
sys.path.insert(0, str(_DRL_DIR / "mat_repo"))

from mat.algorithms.mat.algorithm.transformer_policy import TransformerPolicy
from mat.algorithms.mat.mat_trainer import MATTrainer
from mat.envs.env_wrappers import ShareDummyVecEnv
from mat.utils.shared_buffer import SharedReplayBuffer

from lorawan_mat_env import LorawanMatEnv

OUTPUT_DIR = _DRL_DIR / "results_mat"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Configuração de args compatível com MAT ────────────────────────────────────

def build_mat_args(cli) -> SimpleNamespace:
    N = cli.n_devices
    # Escala hidden com o tamanho do problema
    hidden = 256 if N >= 200 else 128 if N >= 50 else 64
    n_head  = 4   if N >= 200 else 2
    return SimpleNamespace(
        hidden_size=hidden,
        n_head=n_head,
        n_embd=hidden,
        n_block=1,
        encode_state=False,
        use_centralized_V=True,
        use_obs_instead_of_state=False,
        use_feature_normalization=True,
        use_orthogonal=True,
        gain=0.01,
        episode_length=cli.n_steps,
        n_rollout_threads=1,
        num_mini_batch=cli.num_mini_batch,
        data_chunk_length=cli.data_chunk_length,
        ppo_epoch=cli.n_epochs,
        clip_param=0.2,
        entropy_coef=0.01,
        value_loss_coef=0.5,
        max_grad_norm=0.5,
        huber_delta=10.0,
        use_max_grad_norm=True,
        use_clipped_value_loss=True,
        use_huber_loss=True,
        use_value_active_masks=True,
        use_policy_active_masks=True,
        use_popart=False,
        use_valuenorm=True,
        use_gae=True,
        gamma=cli.gamma,
        gae_lambda=0.95,
        use_proper_time_limits=False,
        algorithm_name="mat",
        lr=cli.lr,
        opti_eps=1e-5,
        weight_decay=0.0,
        recurrent_N=1,
        stacked_frames=1,
        dec_actor=False,
        share_actor=True,
        env_name="lorawan",
        use_naive_recurrent_policy=False,
        use_recurrent_policy=False,
    )


# ── Métricas ───────────────────────────────────────────────────────────────────

class Metrics:
    def __init__(self, log_file: Path):
        self.ep_rewards:        list[float] = []
        self.ep_throughputs:    list[float] = []
        self.ep_energies:       list[float] = []
        self.ep_pdrs:           list[float] = []
        self.ep_collision_rate: list[float] = []
        self.ep_tput_norm:      list[float] = []
        self._log = logging.getLogger("mat_training")
        self._log.setLevel(logging.INFO)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setFormatter(logging.Formatter("%(message)s"))
        self._log.addHandler(fh)

    def record(self, reward: float, info: dict):
        tput     = info.get("throughput_bps",  0.0)
        energy   = info.get("total_energy_j",  0.0)
        pdr      = info.get("global_pdr",       info.get("mean_pdr", 0.0))
        coll     = info.get("collision_rate",   0.0)
        tput_n   = info.get("throughput_norm",  0.0)

        self.ep_rewards.append(reward)
        self.ep_throughputs.append(tput)
        self.ep_energies.append(energy)
        self.ep_pdrs.append(pdr)
        self.ep_collision_rate.append(coll)
        self.ep_tput_norm.append(tput_n)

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
        W = 15
        def ma(v):
            return [np.mean(v[max(0,i-W+1):i+1]) for i in range(len(v))]

        eff = [t / max(e, 1e-9) for t, e in zip(self.ep_throughputs, self.ep_energies)]
        fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
        axes = axes.flatten()

        datasets = [
            (self.ep_rewards,        "Recompensa",                    "tab:blue"),
            (self.ep_throughputs,    "Throughput (bps)",              "tab:green"),
            (self.ep_pdrs,           "PDR Global",                    "tab:cyan"),
            (self.ep_energies,       "Energia total (J/ep)",          "tab:orange"),
            (eff,                    "Eficiência Energética (bps/J)", "tab:olive"),
            ([c*100 for c in self.ep_collision_rate], "Taxa de Colisões (%)", "tab:red"),
        ]
        eps = list(range(1, len(self.ep_rewards) + 1))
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
            f"MAT LoRaWAN — {len(self.ep_rewards)} episódios\n"
            f"reward: {np.mean(self.ep_rewards[-W_s:]):.2f}±{np.std(self.ep_rewards[-W_s:]):.2f}  "
            f"PDR: {np.mean(self.ep_pdrs[-W_s:])*100:.1f}%  "
            f"Coll: {np.mean(self.ep_collision_rate[-W_s:])*100:.1f}%",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Gráfico salvo em {path}")


# ── Loop de treino ─────────────────────────────────────────────────────────────

def train(cli):
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_agents   = 2 * cli.n_devices
    mat_args   = build_mat_args(cli)

    log_file = OUTPUT_DIR / "training.log"
    # Cabeçalho no log
    with open(log_file, "a") as f:
        f.write(
            f"\n{'='*65}\n"
            f"  MAT LoRaWAN | {cli.n_devices} EDs | {cli.n_gateways} GWs | {n_agents} agentes | {cli.total_timesteps} timesteps\n"
            f"  n_steps={cli.n_steps}  γ={cli.gamma}  lr={cli.lr}  device={device}\n"
            f"  Raio={cli.radius/1000:.1f}km  pathLossExp={cli.path_loss_exp}  shadowing={cli.shadowing}dB\n"
            f"  hidden={mat_args.hidden_size}  n_head={mat_args.n_head}  n_block={mat_args.n_block}\n"
            f"{'='*65}\n"
        )

    print(f"\n{'='*65}")
    print(f"  MAT LoRaWAN | {cli.n_devices} EDs | {cli.n_gateways} GWs | {n_agents} agentes | {cli.total_timesteps} timesteps")
    print(f"  n_steps={cli.n_steps}  γ={cli.gamma}  lr={cli.lr}  device={device}")
    print(f"  Raio={cli.radius/1000:.1f}km  pathLossExp={cli.path_loss_exp}  shadowing={cli.shadowing}dB")
    print(f"  hidden={mat_args.hidden_size}  n_head={mat_args.n_head}  n_block={mat_args.n_block}")
    print(f"{'='*65}\n")

    def make_env(seed):
        def _init():
            return LorawanMatEnv(
                n_devices=cli.n_devices,
                n_gateways=cli.n_gateways,
                n_steps=cli.n_steps,
                step_duration=cli.step_duration,
                app_period=cli.app_period,
                radius=cli.radius,
                port=cli.port,
                alpha=cli.alpha,
                beta=cli.beta,
                seed=seed,
                path_loss_exp=cli.path_loss_exp,
                shadowing=cli.shadowing,
            )
        return _init

    envs = ShareDummyVecEnv([make_env(cli.seed)])

    obs_space       = envs.observation_space[0]
    share_obs_space = envs.share_observation_space[0]
    act_space       = envs.action_space[0]

    policy  = TransformerPolicy(mat_args, obs_space, share_obs_space,
                                act_space, n_agents, device=device)
    trainer = MATTrainer(mat_args, policy, n_agents, device=device)
    buffer  = SharedReplayBuffer(mat_args, n_agents, obs_space,
                                 share_obs_space, act_space, env_name="lorawan")

    metrics  = Metrics(log_file)
    tb_dir   = OUTPUT_DIR / "tb_logs"
    writer   = SummaryWriter(log_dir=str(tb_dir))

    obs, share_obs, avail = envs.reset()
    buffer.share_obs[0] = share_obs.copy()
    buffer.obs[0]       = obs.copy()

    episodes   = cli.total_timesteps // cli.n_steps
    ep_reward  = 0.0
    last_info  = {}
    total_steps= 0
    t0         = time.time()

    for episode in range(episodes):
        trainer.prep_rollout()

        for step in range(cli.n_steps):
            with torch.no_grad():
                values, actions, action_log_probs, rnn_s, rnn_s_c = \
                    trainer.policy.get_actions(
                        np.concatenate(buffer.share_obs[step]),
                        np.concatenate(buffer.obs[step]),
                        np.concatenate(buffer.rnn_states[step]),
                        np.concatenate(buffer.rnn_states_critic[step]),
                        np.concatenate(buffer.masks[step]),
                    )

            values_arr           = np.array(np.split(_t2n(values),           1))
            actions_arr          = np.array(np.split(_t2n(actions),          1))
            action_log_probs_arr = np.array(np.split(_t2n(action_log_probs), 1))
            rnn_s_arr            = np.array(np.split(_t2n(rnn_s),            1))
            rnn_s_c_arr          = np.array(np.split(_t2n(rnn_s_c),          1))

            obs, share_obs, rewards, dones, infos, avail = envs.step(actions_arr)
            ep_reward += float(np.mean(rewards))
            raw       = infos[0] if isinstance(infos, (list, tuple, np.ndarray)) else infos
            last_info = raw if isinstance(raw, dict) else {}

            dones_env   = np.all(dones, axis=1)
            masks       = np.ones((1, n_agents, 1), dtype=np.float32)
            masks[dones_env] = 0.0

            buffer.insert(
                share_obs, obs, rnn_s_arr, rnn_s_c_arr,
                actions_arr, action_log_probs_arr, values_arr,
                rewards, masks,
                bad_masks=masks,
                active_masks=masks.copy(),
                available_actions=avail,
            )
            total_steps += 1

        with torch.no_grad():
            next_values = trainer.policy.get_values(
                np.concatenate(buffer.share_obs[-1]),
                np.concatenate(buffer.obs[-1]),
                np.concatenate(buffer.rnn_states_critic[-1]),
                np.concatenate(buffer.masks[-1]),
            )
        next_values = np.array(np.split(_t2n(next_values), 1))
        buffer.compute_returns(next_values, trainer.value_normalizer)

        trainer.prep_training()
        trainer.train(buffer)
        buffer.after_update()

        metrics.record(ep_reward, last_info)
        ep_idx = episode + 1

        # TensorBoard
        writer.add_scalar("reward",         ep_reward,                              ep_idx)
        writer.add_scalar("throughput_bps", last_info.get("throughput_bps",  0.0),  ep_idx)
        writer.add_scalar("total_energy_j", last_info.get("total_energy_j",  0.0),  ep_idx)
        writer.add_scalar("global_pdr",     last_info.get("global_pdr",       0.0), ep_idx)
        writer.add_scalar("collision_rate", last_info.get("collision_rate",   0.0), ep_idx)

        ep_reward = 0.0

        if ep_idx % 50 == 0:
            fps = total_steps / (time.time() - t0)
            print(f"  [ep {ep_idx}/{episodes}]  FPS={fps:.1f}")

    # ── Salva ──────────────────────────────────────────────────────────────────
    model_path = OUTPUT_DIR / "mat_lorawan"
    policy.save(str(model_path))
    print(f"\nModelo salvo em {model_path}/")

    writer.close()
    metrics.plot(OUTPUT_DIR / "mat_training_curves.png")
    envs.close()
    return policy, metrics


def _t2n(x):
    return x.detach().cpu().numpy()


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-devices",         type=int,   default=400)
    p.add_argument("--n-gateways",        type=int,   default=4)
    p.add_argument("--n-steps",           type=int,   default=30)
    p.add_argument("--step-duration",     type=float, default=600.0)
    p.add_argument("--app-period",        type=float, default=60.0)
    p.add_argument("--radius",            type=float, default=120_000.0)
    p.add_argument("--port",              type=int,   default=5563)
    p.add_argument("--alpha",             type=float, default=1.0)
    p.add_argument("--beta",              type=float, default=1.0)
    p.add_argument("--total-timesteps",   type=int,   default=30_000)
    p.add_argument("--n-epochs",          type=int,   default=5)
    p.add_argument("--num-mini-batch",    type=int,   default=1)
    p.add_argument("--data-chunk-length", type=int,   default=30)
    p.add_argument("--gamma",             type=float, default=0.99)
    p.add_argument("--lr",                type=float, default=3e-4)
    p.add_argument("--seed",              type=int,   default=42)
    p.add_argument("--path-loss-exp",     type=float, default=2.75)
    p.add_argument("--shadowing",         type=float, default=8.0)
    p.add_argument("--ns3-dir",           type=str,   default=None)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
