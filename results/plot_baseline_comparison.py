#!/usr/bin/env python3
"""
Gráficos comparativos: BASELINE vs MAPPO
para 100, 200 e 400 end devices.

Uma figura separada por métrica: PDR, Taxa de Colisões, Throughput,
Energia, Eficiência Energética.
"""

import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Paleta ────────────────────────────────────────────────────────────────────
ALGO_COLORS = {
    "BASELINE": "#78909C",   # cinza azulado
    "MAPPO":    "#42A5F5",   # azul
}
ALGO_HATCH  = {"BASELINE": "//", "MAPPO": ""}
SCENARIOS   = [100, 200, 400]
BG          = "#ffffff"
PANEL_BG    = "#f6f8fa"
GRID_COL    = "#d0d7de"
TEXT_COL    = "#1f2328"
MUTED_COL   = "#57606a"

SUBTITLE = ("LoRaWAN Rural · Raio 120 km · 4 GWs · TP=14 dBm · "
            "SF heterogêneo (SF7–SF12) · n=2.75 · σ=8 dB")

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

# ── Métricas (uma figura por item) ──────────────────────────────────────────────
METRICS = [
    ("pdr",    "pdr_std",    "PDR",                       "pdr",         "{:.1%}",  True),
    ("coll",   "coll_std",   "Taxa de Colisões (%)",      "colisoes",    "{:.1f}%", False),
    ("tput",   "tput_std",   "Throughput (bps)",          "throughput",  "{:.0f}",  True),
    ("energy", "energy_std", "Energia Total (J/passo)",   "energia",     "{:.1f}",  False),
    ("eff",    "eff_std",    "Eficiência (bps/J)",        "eficiencia",  "{:.2f}",  True),
]

ALGOS = ["BASELINE", "MAPPO"]


def plot_metric(key, key_std, title, slug, fmt, higher_better):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED_COL, labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COL)
    ax.grid(True, axis="y", color=GRID_COL, linewidth=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    x       = np.arange(len(SCENARIOS))
    n_alg   = len(ALGOS)
    total_w = 0.55
    w       = total_w / n_alg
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
            edgecolor="#ffffff", linewidth=0.7,
            alpha=0.90, zorder=3, label=algo,
        )
        non_zero_std = [s for s in stds if s > 0]
        if non_zero_std:
            ax.errorbar(
                x + offsets[j], vals, yerr=stds,
                fmt="none", color=TEXT_COL, capsize=3,
                linewidth=1.1, zorder=4, alpha=0.7,
            )
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(all_vals) * 0.015,
                    fmt.format(v),
                    ha="center", va="bottom",
                    color=ALGO_COLORS[algo], fontsize=9, fontweight="bold",
                    zorder=5,
                )

    arrow = "↑ melhor" if higher_better else "↓ melhor"
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} EDs" for n in SCENARIOS], color=MUTED_COL, fontsize=10)
    ax.set_ylim(0, max(all_vals) * 1.26 if all_vals else 1)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9,
              facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

    fig.suptitle(f"{title}  ({arrow})", color=TEXT_COL, fontsize=13,
                 fontweight="bold", y=0.99)
    ax.set_title(SUBTITLE, color=MUTED_COL, fontsize=8.5, pad=8)

    fig.tight_layout()
    out = os.path.join(BASE, f"comparison_baseline_mappo_{slug}.png")
    fig.savefig(out, dpi=120, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


for key, key_std, title, slug, fmt, higher_better in METRICS:
    plot_metric(key, key_std, title, slug, fmt, higher_better)
