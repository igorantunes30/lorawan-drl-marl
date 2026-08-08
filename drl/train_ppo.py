"""
Treinamento PPO para otimização de SF e potência TX em LoRaWAN com ns-3.

Uso:
    python train_ppo.py [--n-devices N] [--total-timesteps T] [--port P]

O agente aprende a escolher SF (SF7-SF12) e potência TX (2-14 dBm) para
cada dispositivo, maximizando vazão total e minimizando energia total.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from lorawan_gym_env import LorawanDrlEnv

OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


# ─── Callback de log ──────────────────────────────────────────────────────────
class MetricsCallback(BaseCallback):
    """Registra PDR médio e energia total por episódio."""

    def __init__(self):
        super().__init__()
        self.ep_rewards: list[float] = []
        self.ep_pdrs: list[float] = []
        self.ep_energies: list[float] = []
        self._cur_reward = 0.0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for i, (done, reward, info) in enumerate(zip(dones, rewards, infos)):
            self._cur_reward += float(reward)
            if done:
                self.ep_rewards.append(self._cur_reward)
                self.ep_pdrs.append(info.get("mean_pdr", 0.0))
                self.ep_energies.append(info.get("total_energy_j", 0.0))
                self._cur_reward = 0.0
                ep = len(self.ep_rewards)
                if ep % 10 == 0:
                    mean_r = np.mean(self.ep_rewards[-10:])
                    mean_pdr = np.mean(self.ep_pdrs[-10:])
                    mean_e = np.mean(self.ep_energies[-10:])
                    print(
                        f"Ep {ep:4d} | reward={mean_r:+.3f}"
                        f" | PDR={mean_pdr:.3f}"
                        f" | energia={mean_e:.3f} J"
                    )
        return True

    def plot(self, path: str | Path) -> None:
        path = Path(path)
        fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

        axes[0].plot(self.ep_rewards, lw=0.8, alpha=0.5, label="por episódio")
        if len(self.ep_rewards) >= 10:
            kernel = np.ones(10) / 10
            smooth = np.convolve(self.ep_rewards, kernel, mode="valid")
            axes[0].plot(range(9, len(self.ep_rewards)), smooth, lw=1.5, label="média 10")
        axes[0].set_ylabel("Recompensa")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.ep_pdrs, lw=0.8, color="tab:green", alpha=0.5)
        if len(self.ep_pdrs) >= 10:
            smooth_pdr = np.convolve(self.ep_pdrs, kernel, mode="valid")
            axes[1].plot(range(9, len(self.ep_pdrs)), smooth_pdr, lw=1.5, color="tab:green")
        axes[1].set_ylabel("PDR médio")
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(self.ep_energies, lw=0.8, color="tab:orange", alpha=0.5)
        if len(self.ep_energies) >= 10:
            smooth_e = np.convolve(self.ep_energies, kernel, mode="valid")
            axes[2].plot(range(9, len(self.ep_energies)), smooth_e, lw=1.5, color="tab:orange")
        axes[2].set_ylabel("Energia total (J/ep)")
        axes[2].set_xlabel("Episódio")
        axes[2].grid(True, alpha=0.3)

        fig.suptitle("Treinamento PPO — LoRaWAN SF + TxPower", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Gráfico salvo em {path}")


# ─── Funções auxiliares ───────────────────────────────────────────────────────

def make_env(args, seed: int):
    def _init():
        env = LorawanDrlEnv(
            n_devices=args.n_devices,
            n_steps=args.n_steps,
            step_duration=args.step_duration,
            app_period=args.app_period,
            radius=args.radius,
            port=args.port,
            alpha=args.alpha,
            beta=args.beta,
            seed=seed,
            ns3_dir=args.ns3_dir,
        )
        return Monitor(env)
    return _init


def train(args):
    print(f"\n{'='*60}")
    print(f"  PPO LoRaWAN  |  {args.n_devices} dispositivos  |  {args.total_timesteps} timesteps")
    print(f"{'='*60}\n")

    env = DummyVecEnv([make_env(args, seed=args.seed)])

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=0,
        seed=args.seed,
        tensorboard_log=str(OUTPUT_DIR / "tb_logs"),
    )

    if args.load_model and (OUTPUT_DIR / "ppo_lorawan.zip").exists():
        src = str(OUTPUT_DIR / "ppo_lorawan.zip")
        loaded = PPO.load(src, env=env)
        model.policy.load_state_dict(loaded.policy.state_dict())
        print(f"Pesos carregados de {src}")

    metrics_cb = MetricsCallback()

    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=metrics_cb,
        progress_bar=True,
    )
    elapsed = time.time() - t0
    print(f"\nTreinamento concluído em {elapsed:.1f} s")

    model_path = OUTPUT_DIR / "ppo_lorawan"
    model.save(str(model_path))
    print(f"Modelo salvo em {model_path}.zip")

    metrics_cb.plot(OUTPUT_DIR / "training_curves.png")
    env.close()
    return model


def evaluate(model, args, n_episodes: int = 10):
    """Avalia o modelo treinado e exibe estatísticas."""
    print(f"\n{'='*60}")
    print(f"  Avaliação  |  {n_episodes} episódios")
    print(f"{'='*60}\n")

    env = LorawanDrlEnv(
        n_devices=args.n_devices,
        n_steps=args.n_steps,
        step_duration=args.step_duration,
        app_period=args.app_period,
        radius=args.radius,
        port=args.port + 1,  # porta diferente para evitar conflito
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed + 1000,
        ns3_dir=args.ns3_dir,
    )

    pdrs, energies, rewards = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward, ep_pdr, ep_energy = 0.0, 0.0, 0.0
        done = False
        step = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            ep_reward += reward
            ep_pdr += info["mean_pdr"]
            ep_energy += info["total_energy_j"]
            step += 1
        pdrs.append(ep_pdr / max(step, 1))
        energies.append(ep_energy)
        rewards.append(ep_reward)
        print(
            f"Ep {ep+1:2d}: recompensa={ep_reward:+.3f}"
            f"  PDR médio={pdrs[-1]:.3f}"
            f"  energia={energies[-1]:.2f} J"
        )

    env.close()

    print(f"\nResumo ({n_episodes} eps):")
    print(f"  PDR   : {np.mean(pdrs):.3f} ± {np.std(pdrs):.3f}")
    print(f"  Energia: {np.mean(energies):.2f} ± {np.std(energies):.2f} J/ep")
    print(f"  Reward : {np.mean(rewards):+.3f} ± {np.std(rewards):.3f}")

    _plot_eval(pdrs, energies, OUTPUT_DIR / "eval_tradeoff.png")


def _plot_eval(pdrs, energies, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(range(1, len(pdrs) + 1), pdrs, color="tab:green", alpha=0.7)
    axes[0].axhline(np.mean(pdrs), color="k", ls="--", lw=1.2, label=f"média={np.mean(pdrs):.3f}")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Episódio")
    axes[0].set_ylabel("PDR médio")
    axes[0].set_title("Taxa de Entrega de Pacotes")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(range(1, len(energies) + 1), energies, color="tab:orange", alpha=0.7)
    axes[1].axhline(np.mean(energies), color="k", ls="--", lw=1.2,
                    label=f"média={np.mean(energies):.2f} J")
    axes[1].set_xlabel("Episódio")
    axes[1].set_ylabel("Energia total (J)")
    axes[1].set_title("Consumo de Energia por Episódio")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Avaliação PPO — LoRaWAN SF + TxPower", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Gráfico de avaliação salvo em {path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Treina PPO para LoRaWAN no ns-3")
    p.add_argument("--n-devices", type=int, default=10)
    p.add_argument("--n-steps", type=int, default=30,
                   help="Passos por episódio (=horizon do PPO)")
    p.add_argument("--step-duration", type=float, default=600.0)
    p.add_argument("--app-period", type=float, default=60.0)
    p.add_argument("--radius", type=float, default=5000.0)
    p.add_argument("--port", type=int, default=5556)
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Peso do PDR na recompensa")
    p.add_argument("--beta", type=float, default=0.3,
                   help="Peso da energia na recompensa")
    p.add_argument("--total-timesteps", type=int, default=30_000,
                   help="Total de timesteps de treinamento")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--ns3-dir", type=str, default=None,
                   help="Caminho para o diretório raiz do ns-3 (padrão: detectado automaticamente)")
    p.add_argument("--batch-size", type=int, default=30,
                   help="Mini-batch size do PPO (deve ser ≤ n_steps)")
    p.add_argument("--n-epochs", type=int, default=10,
                   help="Épocas de otimização por rollout")
    p.add_argument("--load-model", action="store_true",
                   help="Inicializa pesos do modelo salvo anteriormente")
    p.add_argument("--skip-train", action="store_true",
                   help="Pula treinamento e carrega modelo existente")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    model_path = OUTPUT_DIR / "ppo_lorawan.zip"

    if args.skip_train and model_path.exists():
        print(f"Carregando modelo de {model_path}")
        model = PPO.load(str(model_path))
    else:
        model = train(args)

    evaluate(model, args, n_episodes=args.eval_episodes)
