#!/usr/bin/env python3
"""Gráficos comparativos dos 3 experimentos MAPPO LoRaWAN (100/200/400 EDs).

Gera uma figura separada por métrica: 6 curvas por episódio (Recompensa,
PDR, Colisões, Throughput, Energia, Eficiência) + 5 barras do valor médio
no plateau (mesmas métricas, exceto Energia).
"""

import csv, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# ── Paleta clara ─────────────────────────────────────────────────────────────
BG        = "#ffffff"
PANEL_BG  = "#f6f8fa"
GRID_COL  = "#d0d7de"
TEXT_COL  = "#1f2328"
MUTED_COL = "#57606a"

SUBTITLE = "Cenário Rural · Raio 120 km · 4 Gateways · n=2.75 · σ=8 dB"

# ── Carrega dados ──────────────────────────────────────────────────────────────
datasets = {}
for folder, label, color, ls in EXPERIMENTS:
    n = int(re.search(r"_(\d+)eds$", folder).group(1))
    eps, rews, tputs, ens, pdrs, colls, eff = load(folder, n)
    datasets[label] = dict(eps=eps, rews=rews, tputs=tputs, ens=ens,
                           pdrs=pdrs, colls=colls, eff=eff,
                           color=color, ls=ls, n=n,
                           conv=conv_ep(rews))

W = 15

# ── Uma figura por curva (Recompensa/PDR/Colisões/Throughput/Energia/Eficiência) ─
curve_metrics = [
    ("rews",  "Recompensa",                    "recompensa"),
    ("pdrs",  "PDR Global",                    "pdr"),
    ("colls", "Taxa de Colisões (%)",          "colisoes"),
    ("tputs", "Throughput (bps)",              "throughput"),
    ("ens",   "Energia (J/ep)",                "energia"),
    ("eff",   "Eficiência Energética (bps/J)", "eficiencia"),
]

for key, title, slug in curve_metrics:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.5)
    ax.set_xlabel("Episódio", color=MUTED_COL, fontsize=9)

    for label, d in datasets.items():
        v = d[key]
        ax.plot(d["eps"], v, lw=0.4, alpha=0.15, color=d["color"])
        ax.plot(d["eps"], ma(v, W), lw=2.2, color=d["color"],
                linestyle=d["ls"], label=label)
        ci = d["conv"]
        ax.axvline(d["eps"][ci], color=d["color"], lw=0.7,
                   alpha=0.45, linestyle=d["ls"])

    local_handles = [
        Line2D([0], [0], color=d["color"], lw=2, linestyle=d["ls"], label=lbl)
        for lbl, d in datasets.items()
    ] + [Line2D([0], [0], color="gray", lw=0.8, linestyle="--",
                label=f"Convergência (MA-{W} ≥ 95% pico)")]
    ax.legend(handles=local_handles, fontsize=8, loc="best", framealpha=0.9,
              facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

    fig.suptitle(title, color=TEXT_COL, fontsize=14, fontweight="bold", y=0.99)
    ax.set_title(SUBTITLE, color=MUTED_COL, fontsize=9, pad=8)

    fig.tight_layout()
    out = os.path.join(BASE, f"comparison_curvas_{slug}.png")
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")

# ── Uma figura por métrica no plateau (valor médio após convergência) ──────────
bar_metrics = [
    ("rews",  "Recompensa",                 "recompensa",  "—",     ".2f"),
    ("pdrs",  "PDR Global",                 "pdr",         "[0,1]", ".3f"),
    ("colls", "Taxa de Colisões",           "colisoes",    "%",     ".1f"),
    ("tputs", "Throughput",                 "throughput",  "bps",   ".1f"),
    ("eff",   "Eficiência Energética",      "eficiencia",  "bps/J", ".2f"),
]

exp_labels = list(datasets.keys())

for key, title, slug, unit, fmt in bar_metrics:
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(True, axis="y", color=GRID_COL, linewidth=0.5, alpha=0.6)

    vals, colors = [], []
    for label, d in datasets.items():
        ci = d["conv"]
        v  = float(np.mean(d[key][ci:]))
        vals.append(v)
        colors.append(d["color"])

    x_pos = np.arange(len(vals))
    bars  = ax.bar(x_pos, vals, width=0.5,
                    color=colors, alpha=0.85,
                    edgecolor="#ffffff", linewidth=0.6,
                    label=[f"{n} EDs" for n in [100, 200, 400]])

    for bar, v, c in zip(bars, vals, colors):
        ax.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(vals)*0.02,
                 format(v, fmt),
                 ha="center", va="bottom",
                 color=c, fontsize=10, fontweight="bold")

    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=d["color"],
               markersize=10, label=lbl)
        for lbl, d in datasets.items()
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper left",
              framealpha=0.9, facecolor=PANEL_BG, edgecolor=GRID_COL,
              labelcolor=TEXT_COL)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([l.split()[0] for l in exp_labels],
                        color=MUTED_COL, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.22)

    ylabel = f"{title} ({unit})" if unit != "—" else title
    fig.suptitle(ylabel, color=TEXT_COL, fontsize=13, fontweight="bold", y=0.99)
    ax.set_title("Valor médio no plateau (após convergência)",
                 color=MUTED_COL, fontsize=9, pad=8)

    fig.tight_layout()
    out = os.path.join(BASE, f"comparison_plateau_{slug}.png")
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")
