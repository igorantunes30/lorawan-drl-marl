#!/usr/bin/env python3
"""Gera gráfico final do treinamento MAPPO a partir do training.log."""

import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG  = os.path.join(os.path.dirname(__file__), "training.log")
OUT  = os.path.join(os.path.dirname(__file__), "mappo_training_curves.png")

pat = re.compile(
    r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps"
    r".*\(norm=([\d.]+)\).*E=([\d.]+)J.*\(norm=([\d.]+)\)"
    r".*PDR=([\d.]+).*Coll=([\d.]+)%"
)

eps, rewards, tputs, tputs_n, energies, energies_n, pdrs, colls = \
    [], [], [], [], [], [], [], []

for m in pat.finditer(open(LOG).read()):
    eps.append(int(m.group(1)))
    rewards.append(float(m.group(2)))
    tputs.append(float(m.group(3)))
    tputs_n.append(float(m.group(4)))
    energies.append(float(m.group(5)))
    energies_n.append(float(m.group(6)))
    pdrs.append(float(m.group(7)))
    colls.append(float(m.group(8)))

W = 10
def ma(v):
    return [np.mean(v[max(0,i-W+1):i+1]) for i in range(len(v))]

fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
axes = axes.flatten()

eff = [t / max(e, 1e-6) for t, e in zip(tputs, energies)]

datasets = [
    (rewards,   "Recompensa",                    "tab:blue",   None),
    (tputs,     "Throughput (bps)",              "tab:green",  None),
    (pdrs,      "PDR Global",                    "tab:cyan",   None),
    (energies,  "Energia total (J/ep)",          "tab:orange", None),
    (eff,       "Eficiência Energética (bps/J)", "tab:olive",  None),
    (colls,     "Taxa de Colisões (%)",          "tab:red",    None),
]

for ax, (data, label, color, _) in zip(axes, datasets):
    ax.plot(eps, data, lw=0.6, alpha=0.35, color=color)
    ax.plot(eps, ma(data), lw=2.0, color=color, label=f"MA-{W}")
    ax.set_ylabel(label, fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    # Linha de convergência (ep 30+)
    if len(eps) > 30:
        ax.axvline(30, color="gray", lw=0.8, ls="--", alpha=0.5)

axes[-1].set_xlabel("Episódio", fontsize=10)
axes[-2].set_xlabel("Episódio", fontsize=10)

fig.suptitle(
    f"MAPPO LoRaWAN — Rural 120km  |  100 EDs · 4 GWs  |  {len(eps)} episódios\n"
    f"Canal: n=2.75, σ=8dB  |  reward final: {np.mean(rewards[-W:]):.2f}±{np.std(rewards[-W:]):.2f}  "
    f"|  PDR final: {np.mean(pdrs[-W:])*100:.1f}%  |  Coll final: {np.mean(colls[-W:]):.1f}%",
    fontsize=11, fontweight="bold"
)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"Salvo: {OUT}")
