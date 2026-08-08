#!/usr/bin/env python3
"""
Gráfico comparativo: BASELINE vs MAPPO vs MASAC
para 100, 200 e 400 end devices.

Métricas: PDR, Taxa de Colisões, Throughput, Energia, Eficiência Energética
"""

import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Paleta ────────────────────────────────────────────────────────────────────
ALGO_COLORS = {
    "BASELINE": "#78909C",   # cinza azulado
    "MAPPO":    "#42A5F5",   # azul
    "MASAC":    "#66BB6A",   # verde
}
ALGO_HATCH  = {"BASELINE": "//", "MAPPO": "", "MASAC": ".."}
SCENARIOS   = [100, 200, 400]
BG_DARK     = "#0d1117"
PANEL_BG    = "#161b22"
GRID_COL    = "#21262d"
TEXT_COL    = "#e6edf3"
MUTED_COL   = "#8b949e"

# ── Carrega CSVs ──────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

eval_rows     = load_csv(os.path.join(BASE, "evaluation_results.csv"))
baseline_rows = load_csv(os.path.join(BASE, "baseline_results.csv"))

# Monta dicionário indexado por (algoritmo, n_eds)
data = {}
for r in eval_rows:
    algo = r["algoritmo"].upper()
    n    = int(r["n_end_devices"])
    data[(algo, n)] = {
        "pdr":       float(r["pdr"]),
        "coll":      float(r["taxa_colisoes_pct"]),
        "tput":      float(r["vazao_throughput_bps"]),
        "energy":    float(r["energia_total_j"]),
        "eff":       float(r["eficiencia_bps_j"]),
        "pdr_std":   0.0,
        "coll_std":  0.0,
        "tput_std":  0.0,
        "energy_std":0.0,
        "eff_std":   0.0,
    }

for r in baseline_rows:
    algo = r["algoritmo"].upper()
    n    = int(r["n_end_devices"])
    eff  = float(r["throughput_bps"]) / max(float(r["energia_j"]), 1e-9)
    data[(algo, n)] = {
        "pdr":        float(r["pdr"]),
        "coll":       float(r["colisoes_pct"]),
        "tput":       float(r["throughput_bps"]),
        "energy":     float(r["energia_j"]),
        "eff":        float(r["eficiencia_bps_j"]),
        "pdr_std":    float(r["pdr_std"]),
        "coll_std":   float(r["colisoes_pct_std"]),
        "tput_std":   float(r["throughput_bps_std"]),
        "energy_std": float(r["energia_j_std"]),
        "eff_std":    float(r["eficiencia_bps_j_std"]),
    }

# ── Configuração dos painéis ──────────────────────────────────────────────────
METRICS = [
    ("pdr",    "pdr_std",    "PDR",                       "{:.1%}",  True),
    ("coll",   "coll_std",   "Taxa de Colisões (%)",      "{:.1f}%", False),
    ("tput",   "tput_std",   "Throughput (bps)",          "{:.0f}",  True),
    ("energy", "energy_std", "Energia Total (J/passo)",   "{:.1f}",  False),
    ("eff",    "eff_std",    "Eficiência (bps/J)",        "{:.2f}",  True),
]

ALGOS = ["BASELINE", "MAPPO", "MASAC"]

# ── Figura ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor(BG_DARK)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38,
                        left=0.06, right=0.97, top=0.88, bottom=0.10)

n_metrics = len(METRICS)
ax_list   = []
for idx, (key, key_std, title, fmt, higher_better) in enumerate(METRICS):
    row, col = divmod(idx, 3)
    ax = fig.add_subplot(gs[row, col])
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED_COL, labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COL)
    ax.grid(True, axis="y", color=GRID_COL, linewidth=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    x     = np.arange(len(SCENARIOS))
    n_alg = len(ALGOS)
    total_w = 0.70
    w     = total_w / n_alg
    offsets = np.linspace(-(total_w - w) / 2, (total_w - w) / 2, n_alg)

    all_vals = []
    for j, algo in enumerate(ALGOS):
        vals = [data.get((algo, n), {}).get(key, np.nan) for n in SCENARIOS]
        stds = [data.get((algo, n), {}).get(key_std, 0.0)  for n in SCENARIOS]
        all_vals.extend([v for v in vals if not np.isnan(v)])

        bars = ax.bar(
            x + offsets[j], vals, width=w * 0.92,
            color=ALGO_COLORS[algo],
            hatch=ALGO_HATCH[algo],
            edgecolor="#0d1117", linewidth=0.7,
            alpha=0.90, zorder=3, label=algo,
        )
        # Barras de erro para valores com std disponível
        non_zero_std = [s for s in stds if s > 0]
        if non_zero_std:
            ax.errorbar(
                x + offsets[j], vals, yerr=stds,
                fmt="none", color="white", capsize=3,
                linewidth=1.1, zorder=4, alpha=0.7,
            )
        # Anotação do valor acima de cada barra
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(all_vals) * 0.015,
                    fmt.format(v),
                    ha="center", va="bottom",
                    color=ALGO_COLORS[algo], fontsize=7.5, fontweight="bold",
                    zorder=5,
                )

    arrow = "↑ melhor" if higher_better else "↓ melhor"
    ax.set_title(f"{title}  ({arrow})", color=TEXT_COL, fontsize=10, pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} EDs" for n in SCENARIOS], color=MUTED_COL, fontsize=9)
    ax.set_ylim(0, max(all_vals) * 1.26 if all_vals else 1)
    ax.yaxis.label.set_color(MUTED_COL)
    ax_list.append(ax)

# Remove o 6º subplot (posição [1,2]) — só há 5 métricas
fig.add_subplot(gs[1, 2]).set_visible(False)

# ── Legenda global ─────────────────────────────────────────────────────────────
from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor=ALGO_COLORS[a], edgecolor="#555",
          hatch=ALGO_HATCH[a], label=a)
    for a in ALGOS
]
fig.legend(
    handles=legend_handles,
    loc="upper center", ncol=3,
    bbox_to_anchor=(0.5, 0.97),
    fontsize=11,
    facecolor="#21262d", edgecolor="#30363d", labelcolor=TEXT_COL,
    handlelength=1.8, handleheight=1.2,
)

fig.suptitle(
    "Comparativo: Baseline × MAPPO × MASAC\n"
    "LoRaWAN Rural · Raio 120 km · 4 GWs · TP=14 dBm · "
    "SF heterogêneo (SF7–SF12) · n=2.75 · σ=8 dB",
    color=TEXT_COL, fontsize=12, fontweight="bold", y=1.01,
)

out = os.path.join(BASE, "comparison_baseline_mappo_masac.png")
fig.savefig(out, dpi=120, facecolor=fig.get_facecolor(), bbox_inches="tight")
print(f"Salvo: {out}")
