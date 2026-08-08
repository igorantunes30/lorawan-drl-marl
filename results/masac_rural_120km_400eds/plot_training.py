#!/usr/bin/env python3
"""Gera gráfico final do treinamento MASAC (400 EDs) a partir do training.log."""

import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = os.path.join(os.path.dirname(__file__), "training.log")
OUT = os.path.join(os.path.dirname(__file__), "masac_training_curves.png")

pat = re.compile(
    r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps"
    r".*\(norm=([\d.]+)\).*E=([\d.]+)J"
    r".*PDR=([\d.]+).*Coll=([\d.]+)%"
)

log_text = open(LOG).read()
eps, rewards, tputs, tputs_n, energies, pdrs, colls = [], [], [], [], [], [], []
seen = set()
for m in pat.finditer(log_text):
    ep = int(m.group(1))
    if ep in seen:
        continue
    seen.add(ep)
    eps.append(ep);            rewards.append(float(m.group(2)))
    tputs.append(float(m.group(3)));   tputs_n.append(float(m.group(4)))
    energies.append(float(m.group(5)));pdrs.append(float(m.group(6)))
    colls.append(float(m.group(7)))

eff = [t / max(e, 1e-9) for t, e in zip(tputs, energies)]

W = 15
def ma(v):
    return [np.mean(v[max(0, i-W+1):i+1]) for i in range(len(v))]

fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
axes = axes.flatten()

datasets = [
    (rewards,  "Recompensa",                    "tab:blue"),
    (tputs,    "Throughput (bps)",              "tab:green"),
    (pdrs,     "PDR Global",                    "tab:cyan"),
    (energies, "Energia total (J/ep)",          "tab:orange"),
    (eff,      "Eficiência Energética (bps/J)", "tab:olive"),
    (colls,    "Taxa de Colisões (%)",          "tab:red"),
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
    f"MASAC LoRaWAN — Rural 120km  |  400 EDs · 4 GWs  |  {len(eps)} episódios\n"
    f"Canal: n=2.75, σ=8dB  |  "
    f"reward final: {np.mean(rewards[-W_s:]):.2f}±{np.std(rewards[-W_s:]):.2f}  |  "
    f"PDR final: {np.mean(pdrs[-W_s:])*100:.1f}%  |  "
    f"Coll final: {np.mean(colls[-W_s:]):.1f}%",
    fontsize=11, fontweight="bold"
)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"Salvo: {OUT}")
