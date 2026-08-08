#!/usr/bin/env python3
"""Gera gráfico do treinamento MASAC 200 EDs — todas as runs no mesmo arquivo."""

import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = os.path.join(os.path.dirname(__file__), "training.log")
OUT = os.path.join(os.path.dirname(__file__), "masac_training_curves.png")

# Detecta runs pelo cabeçalho
raw = open(LOG).read()
runs = []
headers = list(re.finditer(r"={10,}\n  MASAC LoRaWAN.*?={10,}\n", raw, re.DOTALL))
for i, h in enumerate(headers):
    start = h.end()
    end   = headers[i+1].start() if i+1 < len(headers) else len(raw)
    label_m = re.search(r"n_steps=(\d+).*?updates_per_step=(\d+)|n_steps=(\d+)", h.group(), re.DOTALL)
    ns  = int(label_m.group(1) or label_m.group(3))
    ups = int(label_m.group(2)) if label_m.group(2) else "?"
    runs.append((f"n_steps={ns} upd={ups}", raw[start:end]))

pat = re.compile(r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps.*E=([\d.]+)J.*PDR=([\d.]+).*Coll=([\d.]+)%")
COLORS = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
W = 10
ma = lambda v: [np.mean(v[max(0,i-W+1):i+1]) for i in range(len(v))]

fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=False)
axes = axes.flatten()
titles = ["Recompensa", "Throughput (bps)", "PDR Global",
          "Energia (J/ep)", "Eficiência (bps/J)", "Taxa de Colisões (%)"]

for ax, title in zip(axes, titles):
    ax.set_title(title, fontsize=9); ax.grid(True, alpha=0.25)

for ri, (label, block) in enumerate(runs):
    seen, eps, rews, tputs, ens, pdrs, colls = set(), [], [], [], [], [], []
    for r in pat.findall(block):
        ep = int(r[0])
        if ep in seen: continue
        seen.add(ep)
        eps.append(ep); rews.append(float(r[1])); tputs.append(float(r[2]))
        ens.append(float(r[3])); pdrs.append(float(r[4])); colls.append(float(r[5]))
    if not eps: continue
    eff = [t/max(e,1e-9) for t,e in zip(tputs,ens)]
    color = COLORS[ri % len(COLORS)]
    datasets = [rews, tputs, pdrs, ens, eff, colls]
    for ax, data in zip(axes, datasets):
        ax.plot(eps, data, lw=0.5, alpha=0.2, color=color)
        ax.plot(eps, ma(data), lw=2.0, color=color, label=label)

for ax in axes:
    if ax.get_lines(): ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("Episódio", fontsize=8)

W_s = 10
last_run_label, last_block = runs[-1]
last_rows = pat.findall(last_block)
last_rews = [float(r[1]) for r in last_rows[-W_s:]]
last_pdrs = [float(r[4]) for r in last_rows[-W_s:]]
last_cols = [float(r[5]) for r in last_rows[-W_s:]]

fig.suptitle(
    f"MASAC LoRaWAN — Rural 120km · 200 EDs · 4 GWs · {len(runs)} runs\n"
    f"Última run ({last_run_label}): "
    f"reward={np.mean(last_rews):.2f}±{np.std(last_rews):.2f}  "
    f"PDR={np.mean(last_pdrs)*100:.1f}%  Coll={np.mean(last_cols):.1f}%",
    fontsize=11, fontweight="bold"
)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"Salvo: {OUT}")
