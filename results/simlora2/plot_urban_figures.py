"""
Gera as figuras do artigo (parametros.md) para o cenário URBANO.

Cenários:
  urban / mobile / ADR off  → lorawan-no-opt-urban.csv   (#1f77b4 azul)
  urban / mobile / ADR on   → lorawan-adr-urban.csv      (#9467bd roxo)

Figuras salvas em plots/:
  pdr.png
  collision_rate.png
  loss_breakdown.png
  cdf_energy.png
  cdf_throughput_per_tx.png
  box_radio.png
  snr_distribution.png
  sf_distribution.png       — distribuição inicial/final de SF (barras agrupadas)
"""

import csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Estilo (parametros.md — cores para urban) ─────────────────────────────────
COLOR_URBAN_OFF = "#1f77b4"   # azul   — urban / ADR off
COLOR_URBAN_ON  = "#9467bd"   # roxo   — urban / ADR on
DPI    = 160
OUTDIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(OUTDIR, exist_ok=True)

BASE = os.path.dirname(__file__)

# ── Throughput de referência: payload_bits / ToA (SF7, 125kHz, CR=4/5, 20B) ──
SF, BW, PL = 7, 125e3, 20
Ts         = (2**SF) / BW
T_pream    = (8 + 4.25) * Ts
n_sym_pay  = math.ceil((8*PL - 4*SF + 28 + 16) / (4*SF)) * 5 + 8
T_pay      = n_sym_pay * Ts
TOA_S      = T_pream + T_pay
TPUT_REF   = (PL * 8) / TOA_S    # bps por TX de SF7

SIM_TIME = 3600.0
APP_PERIOD = 120


# ── Leitura dos CSVs ──────────────────────────────────────────────────────────
def read_csv(path):
    g, devs, section, header = {}, [], "global", []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "metric":
                section = "global"; continue
            if row[0] == "dev_id":
                section = "devices"; header = row; continue
            if section == "global" and len(row) == 2:
                try:    g[row[0]] = float(row[1])
                except: g[row[0]] = row[1]
            elif section == "devices" and len(row) >= 2:
                d = dict(zip(header, row))
                devs.append({k: (float(v) if k != "dev_id" else int(v))
                             for k, v in d.items()})
    return g, devs


g_off, devs_off = read_csv(os.path.join(BASE, "lorawan-no-opt-urban.csv"))
g_on,  devs_on  = read_csv(os.path.join(BASE, "lorawan-adr-urban.csv"))

labels = ["Urban / ADR off", "Urban / ADR on"]
colors = [COLOR_URBAN_OFF, COLOR_URBAN_ON]


def save(fig, name):
    p = os.path.join(OUTDIR, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p}")


def bar_fig(values, ylabel, title, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    x   = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, width=0.5,
                  edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003*max(values),
                f"{val:.2f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    if ylim:
        ax.set_ylim(ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, fname)


# ══════════════════════════════════════════════════════════════════════════════
# 1 — pdr.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando pdr.png ...")
bar_fig([g_off["pdr_pct"], g_on["pdr_pct"]],
        "PDR (%)", "Packet Delivery Ratio — Urbano",
        "pdr.png", ylim=(55, 85))

# ══════════════════════════════════════════════════════════════════════════════
# 2 — collision_rate.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando collision_rate.png ...")
bar_fig([g_off["collision_rate_pct"], g_on["collision_rate_pct"]],
        "Taxa de colisão (%)", "Collision Rate — Urbano",
        "collision_rate.png", ylim=(0, 2))

# ══════════════════════════════════════════════════════════════════════════════
# 3 — loss_breakdown.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando loss_breakdown.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
x, w = np.arange(2), 0.4
cats = [
    ("Interferência",           "lost_interference",       "#d62728"),
    ("Sem demodulador GW",      "lost_no_receivers",       "#ff7f0e"),
    ("Abaixo da sensibilidade", "lost_under_sensitivity",  "#bcbd22"),
]
b = [np.zeros(1), np.zeros(1)]
for lbl, key, col in cats:
    vals = [np.array([g_off.get(key, 0)]), np.array([g_on.get(key, 0)])]
    for i, xi in enumerate(x):
        ax.bar([xi], vals[i], width=w, bottom=b[i], color=col,
               label=lbl if i == 0 else "_nolegend_",
               edgecolor="black", linewidth=0.6)
        b[i] += vals[i]

for xi, tot in zip(x, [g_off["packets_lost"], g_on["packets_lost"]]):
    ax.text(xi, tot + 4, str(int(tot)), ha="center", va="bottom",
            fontsize=11, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Pacotes perdidos", fontsize=11)
ax.set_title("Breakdown das Perdas — Urbano", fontsize=12, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "loss_breakdown.png")

# ══════════════════════════════════════════════════════════════════════════════
# 4 — cdf_energy.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando cdf_energy.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
for devs, color, lbl in [(devs_off, COLOR_URBAN_OFF, "Urban / ADR off"),
                          (devs_on,  COLOR_URBAN_ON,  "Urban / ADR on")]:
    e = sorted(d["energy_j"] for d in devs)
    n = len(e)
    ax.plot(e, np.arange(1, n+1)/n, color=color, linewidth=2, label=lbl)
ax.set_xlabel("Energia consumida por dispositivo (J)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Energia por Dispositivo — Urbano", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "cdf_energy.png")

# ══════════════════════════════════════════════════════════════════════════════
# 5 — cdf_throughput_per_tx.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando cdf_throughput_per_tx.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
for devs, color, lbl in [(devs_off, COLOR_URBAN_OFF, "Urban / ADR off"),
                          (devs_on,  COLOR_URBAN_ON,  "Urban / ADR on")]:
    tput = sorted(d["received"] * PL * 8 / SIM_TIME for d in devs)
    n = len(tput)
    ax.plot(tput, np.arange(1, n+1)/n, color=color, linewidth=2, label=lbl)
tmax = PL * 8 / APP_PERIOD
ax.axvline(tmax, color="red", linestyle=":", linewidth=1.2,
           label=f"Máx teórico ({tmax:.1f} bps)")
ax.set_xlabel("Throughput por dispositivo (bps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Throughput Efetivo por Dispositivo — Urbano",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "cdf_throughput_per_tx.png")

# ══════════════════════════════════════════════════════════════════════════════
# 6 — box_radio.png  (SNR + Energia)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando box_radio.png ...")
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for (key, ylabel, ax) in [("snr_db","SNR (dB)",axes[0]),
                            ("energy_j","Energia (J)",axes[1])]:
    data = [[d[key] for d in devs_off], [d[key] for d in devs_on]]
    bp = ax.boxplot(data, tick_labels=["ADR off","ADR on"],
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", linewidth=2),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"Distribuição — {ylabel}", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

p1 = mpatches.Patch(color=COLOR_URBAN_OFF, label="Urban / ADR off")
p2 = mpatches.Patch(color=COLOR_URBAN_ON,  label="Urban / ADR on")
fig.legend(handles=[p1, p2], loc="upper center", ncol=2,
           fontsize=10, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Métricas de Rádio por Dispositivo — Urbano",
             fontsize=12, fontweight="bold", y=1.06)
fig.tight_layout()
save(fig, "box_radio.png")

# ══════════════════════════════════════════════════════════════════════════════
# 7 — snr_distribution.png
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando snr_distribution.png ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for devs, color, lbl in [(devs_off, COLOR_URBAN_OFF, "Urban / ADR off"),
                          (devs_on,  COLOR_URBAN_ON,  "Urban / ADR on")]:
    snr = sorted(d["snr_db"] for d in devs)
    n   = len(snr)
    ax1.plot(snr, np.arange(1,n+1)/n, color=color, linewidth=2, label=lbl)
ax1.axvline(0, color="gray", linestyle=":", linewidth=1, label="SNR = 0 dB")
ax1.set_xlabel("SNR analítico (dB)", fontsize=11)
ax1.set_ylabel("CDF", fontsize=11)
ax1.set_title("CDF do SNR — Urbano", fontsize=12, fontweight="bold")
ax1.legend(fontsize=9)
ax1.grid(linestyle="--", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

data_snr = [[d["snr_db"] for d in devs_off], [d["snr_db"] for d in devs_on]]
bp = ax2.boxplot(data_snr, tick_labels=["ADR off","ADR on"],
                 patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", linewidth=2))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.8)
ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
ax2.set_ylabel("SNR analítico (dB)", fontsize=11)
ax2.set_title("Boxplot do SNR — Urbano", fontsize=12, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
fig.suptitle("Distribuição do SNR — Urbano ns-3 LoRaWAN",
             fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "snr_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# 8 — sf_distribution.png  (extra: inicial vs final, específico para ADR)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando sf_distribution.png ...")
sfs = [7, 8, 9, 10, 11, 12]

def sf_counts(key_prefix, g):
    return [int(g.get(f"sf{sf}_{key_prefix}_count", g.get(f"sf{sf}_count", 0)))
            for sf in sfs]

cnt_off_init  = sf_counts("",     g_off)   # no-opt só tem sf{n}_count
cnt_on_init   = sf_counts("init", g_on)
cnt_on_final  = sf_counts("final", g_on)

x   = np.arange(len(sfs))
w   = 0.25
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

# Painel esquerdo: sem ADR (distribuição estática)
ax = axes[0]
ax.bar(x, cnt_off_init, width=0.5, color=COLOR_URBAN_OFF,
       edgecolor="black", linewidth=0.7)
for xi, v in zip(x, cnt_off_init):
    if v > 0:
        ax.text(xi, v + 0.2, str(v), ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"SF{sf}" for sf in sfs])
ax.set_ylabel("Nº de dispositivos", fontsize=11)
ax.set_title("Sem ADR — SF estático\n(Urban / ADR off)", fontsize=11, fontweight="bold")
ax.set_ylim(0, max(cnt_off_init) + 4)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Painel direito: com ADR — inicial vs final
ax = axes[1]
b1 = ax.bar(x - w/2, cnt_on_init, width=w, color=COLOR_URBAN_ON, alpha=0.5,
            edgecolor="black", linewidth=0.7, label="Inicial (igual a ADR off)")
b2 = ax.bar(x + w/2, cnt_on_final, width=w, color=COLOR_URBAN_ON,
            edgecolor="black", linewidth=0.7, label="Final (após ADR)")
for xi, v in zip(x - w/2, cnt_on_init):
    if v > 0: ax.text(xi, v + 0.2, str(v), ha="center", va="bottom", fontsize=8)
for xi, v in zip(x + w/2, cnt_on_final):
    if v > 0: ax.text(xi, v + 0.2, str(v), ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"SF{sf}" for sf in sfs])
ax.set_title("Com ADR — Inicial → Final\n(Urban / ADR on)", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.suptitle("Distribuição de Spreading Factor — Urbano ns-3 LoRaWAN",
             fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "sf_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
print()
print("Todas as figuras salvas em:", OUTDIR)
for f in sorted(os.listdir(OUTDIR)):
    if f.endswith(".png"):
        sz = os.path.getsize(os.path.join(OUTDIR, f)) // 1024
        print(f"  {f:45s} {sz:4d} KB")
