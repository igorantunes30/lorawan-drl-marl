#!/usr/bin/env python3
"""
Gera gráficos de cobertura LoRaWAN por SF para ambientes urbano e rural.
Saída: urban_pdr.png, rural_pdr.png, comparison_sf12.png
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SFS = [7, 8, 9, 10, 11, 12]
COLORS = {7: "#e41a1c", 8: "#ff7f00", 9: "#f0c030",
          10: "#4daf4a", 11: "#377eb8", 12: "#984ea3"}

def load_csv(path):
    data = {}  # sf -> {dist: pdr}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sf   = int(row["sf"])
            dist = int(row["dist_km"])
            pdr  = float(row["pdr"])
            data.setdefault(sf, {})
            data[sf][dist] = pdr
    return data

def sorted_xy(sf_data):
    dists = sorted(sf_data.keys())
    pdrs  = [sf_data[d] * 100 for d in dists]
    return dists, pdrs

def moving_avg(values, window=5):
    result = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        result.append(np.mean(values[lo:hi]))
    return result

def plot_environment(data, title, outpath, xmax, smooth=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    for sf in SFS:
        if sf not in data:
            continue
        x, y = sorted_xy(data[sf])
        if smooth and len(y) > 5:
            y_raw = y
            y_smooth = moving_avg(y, window=7)
            ax.plot(x, y_raw, linewidth=0.5, alpha=0.25, color=COLORS[sf])
            ax.plot(x, y_smooth, linewidth=2.2, color=COLORS[sf], label=f"SF{sf}")
        else:
            ax.plot(x, y, marker="o", markersize=3, linewidth=1.8,
                    color=COLORS[sf], label=f"SF{sf}")

    ax.axhline(90, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="PDR 90%")
    ax.axhline(50, color="gray", linestyle=":",  linewidth=0.8, alpha=0.7, label="PDR 50%")
    ax.set_xlabel("Distância (km)", fontsize=12)
    ax.set_ylabel("PDR (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, xmax + 1)
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {outpath}")

def plot_comparison(urban, rural, outpath):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    axes = axes.flatten()

    for i, sf in enumerate(SFS):
        ax = axes[i]
        if sf in urban:
            xu, yu = sorted_xy(urban[sf])
            ax.plot(xu, yu, marker="o", markersize=3, linewidth=1.8,
                    color="#d73027", label="Urbano")
        if sf in rural:
            xr, yr = sorted_xy(rural[sf])
            yr_s = moving_avg(yr, window=7)
            ax.plot(xr, yr, linewidth=0.5, alpha=0.2, color="#1a9850")
            ax.plot(xr, yr_s, linewidth=2.0, color="#1a9850", label="Rural (suavizado)")

        ax.axhline(90, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.axhline(50, color="gray", linestyle=":",  linewidth=0.7, alpha=0.6)
        ax.set_title(f"SF{sf}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Distância (km)", fontsize=9)
        ax.set_ylabel("PDR (%)", fontsize=9)
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Comparação Urbano × Rural — PDR por SF (LoRaWAN, 14 dBm)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {outpath}")

def print_summary(data, label):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  {'SF':<6} {'PDR≥90% até (km)':<22} {'PDR<50% a partir (km)'}")
    print(f"  {'-'*52}")
    for sf in SFS:
        if sf not in data:
            continue
        xy = sorted(data[sf].items())
        last90 = max((d for d, p in xy if p >= 0.90), default=0)
        first50 = next((d for d, p in xy if p < 0.50), None)
        f50 = f"{first50} km" if first50 else ">máx"
        print(f"  SF{sf:<4} {last90} km{'':<16} {f50}")

if __name__ == "__main__":
    urban_csv = os.path.join(SCRIPT_DIR, "urban.csv")
    rural_csv = os.path.join(SCRIPT_DIR, "rural.csv")

    print("Carregando dados...")
    urban = load_csv(urban_csv)
    rural = load_csv(rural_csv)

    print("Gerando gráficos...")
    plot_environment(urban, "Cobertura LoRaWAN — Ambiente Urbano\n(n=3.76, sem shadowing, TxPower=14 dBm)",
                     os.path.join(SCRIPT_DIR, "urban_pdr.png"), xmax=25, smooth=False)

    plot_environment(rural, "Cobertura LoRaWAN — Ambiente Rural\n(n=2.75, shadowing σ=8 dB, TxPower=14 dBm)\n[linha fina=bruto, linha grossa=média móvel 7km]",
                     os.path.join(SCRIPT_DIR, "rural_pdr.png"), xmax=120, smooth=True)

    plot_comparison(urban, rural,
                    os.path.join(SCRIPT_DIR, "comparison_all_sf.png"))

    print_summary(urban, "URBANO  (n=3.76, sem shadowing)")
    print_summary(rural,  "RURAL   (n=2.75, shadowing σ=8 dB)")
    print()
