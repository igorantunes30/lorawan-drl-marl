#!/usr/bin/env python3
"""Gráfico comparativo dos 3 experimentos MAPPO LoRaWAN."""

import csv, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.abspath(__file__))

EXPERIMENTS = [
    ("mappo_rural_120km_100eds", "100 EDs",  "#2196F3", "-"),
    ("mappo_rural_120km_200eds", "200 EDs",  "#4CAF50", "--"),
    ("mappo_rural_120km_400eds", "400 EDs",  "#F44336", ":"),
]

RE_EP = re.compile(
    r"Ep\s+(\d+).*?reward=([+-]?\d+\.\d+).*?Tput=([\d.]+)bps"
    r".*?\(norm=([\d.]+)\).*?E=([\d.]+)J.*?\(norm=([\d.]+)\)"
    r".*?PDR=([\d.]+).*?Coll=([\d.]+)%"
)

def load(folder, n_eds):
    log = open(os.path.join(BASE, folder, "training.log")).read()
    block = log.split(f"{n_eds} EDs")[-1]
    eps, rews, tputs, ens, pdrs, colls = [], [], [], [], [], []
    for m in RE_EP.finditer(block):
        eps.append(int(m.group(1)));   rews.append(float(m.group(2)))
        tputs.append(float(m.group(3)));ens.append(float(m.group(5)))
        pdrs.append(float(m.group(7)));colls.append(float(m.group(8)))
    eff = [t/max(e,1e-9) for t,e in zip(tputs,ens)]
    return np.array(eps), np.array(rews), np.array(tputs), np.array(ens), \
           np.array(pdrs), np.array(colls), np.array(eff)

def ma(v, w=15):
    return np.array([np.mean(v[max(0,i-w+1):i+1]) for i in range(len(v))])

def conv_ep(rews, w=10, thr=0.95):
    m = np.array([np.mean(rews[max(0,i-w+1):i+1]) for i in range(len(rews))])
    peak = m.max()
    idx = next((i for i,v in enumerate(m) if v >= thr*peak), len(rews)-1)
    return idx

# ── Carrega dados ──────────────────────────────────────────────────────────────
datasets = {}
for folder, label, color, ls in EXPERIMENTS:
    n = int(re.search(r"_(\d+)eds$", folder).group(1))
    eps, rews, tputs, ens, pdrs, colls, eff = load(folder, n)
    datasets[label] = dict(eps=eps, rews=rews, tputs=tputs, ens=ens,
                           pdrs=pdrs, colls=colls, eff=eff,
                           color=color, ls=ls, n=n,
                           conv=conv_ep(rews))

# ── Layout ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 12))
fig.patch.set_facecolor("#ffffff")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

axes_def = [
    (gs[0,0], "rews",  "Recompensa",                    None,     "tab:blue"),
    (gs[0,1], "pdrs",  "PDR Global",                    None,     "tab:cyan"),
    (gs[0,2], "colls", "Taxa de Colisões (%)",          None,     "tab:red"),
    (gs[1,0], "tputs", "Throughput (bps)",              None,     "tab:green"),
    (gs[1,1], "ens",   "Energia (J/ep)",                None,     "tab:orange"),
    (gs[1,2], "eff",   "Eficiência Energética (bps/J)", None,     "tab:olive"),
]

W = 15
axs = []
for spec, key, title, ylim, _ in axes_def:
    ax = fig.add_subplot(spec)
    ax.set_facecolor("#f6f8fa")
    ax.tick_params(colors="#57606a", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#d0d7de")
    ax.grid(True, color="#d0d7de", linewidth=0.5)
    ax.set_title(title, color="#1f2328", fontsize=10, pad=6)
    ax.set_xlabel("Episódio", color="#57606a", fontsize=8)

    for label, d in datasets.items():
        v = d[key]
        ax.plot(d["eps"], v, lw=0.4, alpha=0.15, color=d["color"])
        ax.plot(d["eps"], ma(v, W), lw=2.0, color=d["color"],
                linestyle=d["ls"], label=label)
        # Marca convergência
        ci = d["conv"]
        ax.axvline(d["eps"][ci], color=d["color"], lw=0.7,
                   alpha=0.45, linestyle=d["ls"])

    if ylim:
        ax.set_ylim(ylim)
    axs.append(ax)

# ── Painel inferior: 5 barras separadas, valores reais no plateau ──────────────
bar_metrics = [
    ("rews",  "Recompensa",                 "—",     ".2f"),
    ("pdrs",  "PDR Global",                 "[0,1]", ".3f"),
    ("colls", "Taxa de Colisões",           "%",     ".1f"),
    ("tputs", "Throughput",                 "bps",   ".1f"),
    ("eff",   "Eficiência Energética",      "bps/J", ".2f"),
]

gs_bot = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[2, :], wspace=0.45)
width  = 0.22
exp_labels = list(datasets.keys())

for col, (key, title, unit, fmt) in enumerate(bar_metrics):
    ax_b = fig.add_subplot(gs_bot[col])
    ax_b.set_facecolor("#f6f8fa")
    ax_b.tick_params(colors="#57606a", labelsize=8)
    for spine in ax_b.spines.values():
        spine.set_edgecolor("#d0d7de")
    ax_b.grid(True, axis="y", color="#d0d7de", linewidth=0.5, alpha=0.6)
    ylabel = f"{title}\n({unit})" if unit != "—" else title
    ax_b.set_title(ylabel, color="#1f2328", fontsize=9, pad=5)

    vals, colors = [], []
    for label, d in datasets.items():
        ci   = d["conv"]
        v    = float(np.mean(d[key][ci:]))
        vals.append(v)
        colors.append(d["color"])

    x_pos = np.arange(len(vals))
    bars  = ax_b.bar(x_pos, vals, width=0.5,
                     color=colors, alpha=0.85,
                     edgecolor="#ffffff", linewidth=0.6)

    # Anota valor real acima de cada barra
    for bar, v, c in zip(bars, vals, colors):
        ax_b.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + max(vals)*0.02,
                  format(v, fmt),
                  ha="center", va="bottom",
                  color=c, fontsize=8, fontweight="bold")

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([l.split()[0] for l in exp_labels],
                          color="#57606a", fontsize=8)
    ax_b.set_ylim(0, max(vals) * 1.22)
    ax_b.yaxis.label.set_color("#57606a")

# ── Legenda global ─────────────────────────────────────────────────────────────
legend_handles = [
    Line2D([0],[0], color=d["color"], lw=2, linestyle=d["ls"], label=lbl)
    for lbl, d in datasets.items()
] + [Line2D([0],[0], color="gray", lw=0.8, linestyle="--",
            label=f"Ep convergência (MA-{W} ≥ 95% pico)")]

fig.legend(handles=legend_handles, loc="upper center",
           ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.99),
           facecolor="#d0d7de", edgecolor="#8c959f", labelcolor="#1f2328")

fig.suptitle(
    "MAPPO LoRaWAN — Comparativo 100 × 200 × 400 End Devices\n"
    "Cenário Rural · Raio 120 km · 4 Gateways · n=2.75 · σ=8 dB",
    color="#1f2328", fontsize=13, fontweight="bold", y=1.04
)

out = os.path.join(BASE, "comparison_100_200_400eds.png")
fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
print(f"Salvo: {out}")
