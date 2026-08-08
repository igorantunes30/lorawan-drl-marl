#!/usr/bin/env python3
"""Gera gráfico do treinamento MASAC 100 EDs."""

import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = os.path.join(os.path.dirname(__file__), "training.log")
OUT = os.path.join(os.path.dirname(__file__), "masac_training_curves.png")

log_text = open(LOG).read()
block = log_text.split("100 EDs")[-1]

pat = re.compile(
    r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps"
    r".*\(norm=([\d.]+)\).*E=([\d.]+)J.*PDR=([\d.]+).*Coll=([\d.]+)%"
)
seen, eps, rews, tputs, tputs_n, ens, pdrs, colls = set(), [], [], [], [], [], [], []
for r in pat.findall(block):
    ep = int(r[0])
    if ep in seen: continue
    seen.add(ep)
    eps.append(ep);       rews.append(float(r[1]))
    tputs.append(float(r[2])); tputs_n.append(float(r[3]))
    ens.append(float(r[4]));   pdrs.append(float(r[5]))
    colls.append(float(r[6]))

eff = [t/max(e,1e-9) for t,e in zip(tputs,ens)]
W = 10
ma = lambda v: [np.mean(v[max(0,i-W+1):i+1]) for i in range(len(v))]

fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
axes = axes.flatten()
datasets = [
    (rews,  "Recompensa",                    "tab:blue"),
    (tputs, "Throughput (bps)",              "tab:green"),
    (pdrs,  "PDR Global",                    "tab:cyan"),
    (ens,   "Energia total (J/ep)",          "tab:orange"),
    (eff,   "Eficiência Energética (bps/J)", "tab:olive"),
    (colls, "Taxa de Colisões (%)",          "tab:red"),
]
for ax, (data, label, color) in zip(axes, datasets):
    ax.plot(eps, data, lw=0.6, alpha=0.3, color=color)
    ax.plot(eps, ma(data), lw=2.0, color=color, label=f"MA-{W}")
    ax.set_ylabel(label, fontsize=9); ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
axes[-1].set_xlabel("Episódio", fontsize=10)
axes[-2].set_xlabel("Episódio", fontsize=10)

W_s = 15
fig.suptitle(
    f"MASAC LoRaWAN — Rural 120km  |  100 EDs · 4 GWs  |  {len(eps)} episódios\n"
    f"n_steps=30  ups=5  buffer=5k  lr=3e-4  |  "
    f"reward/passo: {np.mean(rews[-W_s:])/30:.4f}  "
    f"PDR: {np.mean(pdrs[-W_s:])*100:.1f}%  "
    f"Coll: {np.mean(colls[-W_s:]):.1f}%",
    fontsize=11, fontweight="bold"
)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"Salvo: {OUT}")
