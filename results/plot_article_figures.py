"""
Gera as figuras do artigo descritas em parametros.md (seção "Gráficos usados no artigo").

Cenários disponíveis (ns-3 lorawan):
  rural / mobile / ADR off  → simlora1/lorawan-no-opt-results.csv   (#2ca02c)
  rural / mobile / ADR on   → lorawan-adr-results.csv               (#7f7f7f)

Figuras geradas em plots/:
  pdr.png                 — Barras: PDR global (%)
  collision_rate.png      — Barras: Taxa de colisão (%)
  cdf_energy.png          — CDF: energia por dispositivo (J)
  cdf_throughput_per_tx.png — CDF: throughput por transmissão (bps)
  box_radio.png           — Boxplots: SNR por dispositivo (dB)
  loss_breakdown.png      — Barras empilhadas: breakdown das perdas
"""

import csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Constantes de estilo (parametros.md) ──────────────────────────────────────
COLOR_RURAL_OFF = "#2ca02c"   # rural / ADR off
COLOR_RURAL_ON  = "#7f7f7f"   # rural / ADR on
DPI = 160
OUTDIR = "plots"
os.makedirs(OUTDIR, exist_ok=True)

# ── ToA SF7, 125 kHz, CR=4/5, payload=20 B (cálculo LoRa) ───────────────────
SF, BW, CR_NUM, PL = 7, 125e3, 4, 20
Ts = (2**SF) / BW                                           # 1.024 ms/symbol
T_pream = (8 + 4.25) * Ts                                   # 12.544 ms
n_sym_pay = math.ceil((8*PL - 4*SF + 28 + 16) / (4*SF)) * (CR_NUM + 1) + 8
T_pay  = n_sym_pay * Ts
TOA_S  = T_pream + T_pay                                    # s por pacote
TPUT_PER_TX = (PL * 8) / TOA_S                             # bps por transmissão


# ── Leitura dos CSVs ──────────────────────────────────────────────────────────
def read_csv(path):
    """Retorna (global_dict, devices_list)."""
    global_dict = {}
    devices = []
    section = "global"
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "metric":
                section = "global"
                continue
            if row[0] == "dev_id":
                section = "devices"
                header = row
                continue
            if section == "global" and len(row) == 2:
                try:
                    global_dict[row[0]] = float(row[1])
                except ValueError:
                    global_dict[row[0]] = row[1]
            elif section == "devices" and len(row) >= 2:
                d = dict(zip(header, row))
                devices.append({k: float(v) if k != "dev_id" else int(v)
                                for k, v in d.items()})
    return global_dict, devices


g_off, devs_off = read_csv("simlora1/lorawan-no-opt-results.csv")
g_on,  devs_on  = read_csv("lorawan-adr-results.csv")

labels   = ["Rural / ADR off", "Rural / ADR on"]
colors   = [COLOR_RURAL_OFF, COLOR_RURAL_ON]

# ── helpers ───────────────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(OUTDIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def bar_fig(values, ylabel, title, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, width=0.5, edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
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
# Fig 1 — pdr.png  (fig:res_pdr)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando pdr.png ...")
bar_fig(
    [g_off["pdr_pct"], g_on["pdr_pct"]],
    ylabel="PDR (%)",
    title="Packet Delivery Ratio — ns-3 LoRaWAN",
    fname="pdr.png",
    ylim=(90, 102),
)

# ══════════════════════════════════════════════════════════════════════════════
# Fig 2 — collision_rate.png  (fig:res_collision_rate)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando collision_rate.png ...")
bar_fig(
    [g_off["collision_rate_pct"], g_on["collision_rate_pct"]],
    ylabel="Taxa de colisão (%)",
    title="Collision Rate — ns-3 LoRaWAN",
    fname="collision_rate.png",
    ylim=(0, 3),
)

# ══════════════════════════════════════════════════════════════════════════════
# Fig 3 — loss_breakdown.png  (barras empilhadas das perdas)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando loss_breakdown.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(labels))
w = 0.4

cats = [
    ("Interferência",          "lost_interference",      "#d62728"),
    ("Sem demodulador GW",     "lost_no_receivers",      "#ff7f0e"),
    ("Abaixo da sensibilidade","lost_under_sensitivity",  "#bcbd22"),
]
bottom_off = np.zeros(1)
bottom_on  = np.zeros(1)
for label_c, key, color in cats:
    v_off = np.array([g_off.get(key, 0)])
    v_on  = np.array([g_on.get(key, 0)])
    ax.bar([x[0]], v_off, width=w, bottom=bottom_off, color=color, label=label_c,
           edgecolor="black", linewidth=0.6)
    ax.bar([x[1]], v_on,  width=w, bottom=bottom_on,  color=color,
           edgecolor="black", linewidth=0.6)
    bottom_off += v_off
    bottom_on  += v_on

# Valor total no topo
for xi, total in zip(x, [g_off["packets_lost"], g_on["packets_lost"]]):
    ax.text(xi, total + 0.5, str(int(total)), ha="center", va="bottom",
            fontsize=10, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Pacotes perdidos", fontsize=11)
ax.set_title("Breakdown das Perdas — ns-3 LoRaWAN", fontsize=12, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "loss_breakdown.png")

# ══════════════════════════════════════════════════════════════════════════════
# Fig 4 — cdf_energy.png  (fig:res_energy)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando cdf_energy.png ...")
fig, ax = plt.subplots(figsize=(6, 4))

for devs, color, label in [
    (devs_off, COLOR_RURAL_OFF, "Rural / ADR off"),
    (devs_on,  COLOR_RURAL_ON,  "Rural / ADR on"),
]:
    energy = sorted(d["energy_j"] for d in devs)
    n = len(energy)
    cdf = np.arange(1, n + 1) / n
    ax.plot(energy, cdf, color=color, linewidth=2, label=label)

ax.set_xlabel("Energia consumida por dispositivo (J)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Energia por Dispositivo", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "cdf_energy.png")

# ══════════════════════════════════════════════════════════════════════════════
# Fig 5 — cdf_throughput_per_tx.png  (fig:res_tput)
# Throughput por TX = payload_bits / ToA  (fixo por SF)
# Com todos os devices em SF7, o valor é constante; adicionamos variação
# pelo PDR por dispositivo: throughput_efetivo = pdr_dev * payload_bits / ToA
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando cdf_throughput_per_tx.png ...")
fig, ax = plt.subplots(figsize=(6, 4))

for devs, color, label in [
    (devs_off, COLOR_RURAL_OFF, "Rural / ADR off"),
    (devs_on,  COLOR_RURAL_ON,  "Rural / ADR on"),
]:
    # Throughput efetivo por dispositivo: pkts_recebidos * payload_bits / simTime
    tput = sorted(
        d["received"] * PL * 8 / 3600.0
        for d in devs
    )
    n = len(tput)
    cdf = np.arange(1, n + 1) / n
    ax.plot(tput, cdf, color=color, linewidth=2, label=label)

# Linha de referência: throughput máximo teórico (1 tx / appPeriod)
tput_max = PL * 8 / 120.0   # 30 pkts × 160 bits / 3600 s
ax.axvline(tput_max, color="red", linestyle=":", linewidth=1.2, label=f"Máx teórico ({tput_max:.1f} bps)")

ax.set_xlabel("Throughput por dispositivo (bps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Throughput Efetivo por Dispositivo", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "cdf_throughput_per_tx.png")

# ══════════════════════════════════════════════════════════════════════════════
# Fig 6 — box_radio.png  (fig:res_box_radio)
# SNR analítico por dispositivo (dB) — RSSI/SINR não disponíveis no ns-3
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando box_radio.png ...")
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=False)

metrics_box = [
    ("snr_db",    "SNR (dB)",    axes[0]),
    ("energy_j",  "Energia (J)", axes[1]),
]

for key, ylabel, ax in metrics_box:
    data = [
        [d[key] for d in devs_off],
        [d[key] for d in devs_on],
    ]
    bp = ax.boxplot(
        data,
        tick_labels=["ADR off", "ADR on"],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"Distribuição — {ylabel}", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

patch_off = mpatches.Patch(color=COLOR_RURAL_OFF, label="Rural / ADR off")
patch_on  = mpatches.Patch(color=COLOR_RURAL_ON,  label="Rural / ADR on")
fig.legend(handles=[patch_off, patch_on], loc="upper center",
           ncol=2, fontsize=10, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Métricas de Rádio por Dispositivo — ns-3 LoRaWAN",
             fontsize=12, fontweight="bold", y=1.06)
fig.tight_layout()
save(fig, "box_radio.png")

# ══════════════════════════════════════════════════════════════════════════════
# Fig 7 — snr_distribution.png  (mencionada no parametros.md como gerada mas
#           não usada no artigo)
# ══════════════════════════════════════════════════════════════════════════════
print("Gerando snr_distribution.png ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# CDF do SNR
for devs, color, label in [
    (devs_off, COLOR_RURAL_OFF, "Rural / ADR off"),
    (devs_on,  COLOR_RURAL_ON,  "Rural / ADR on"),
]:
    snr = sorted(d["snr_db"] for d in devs)
    n   = len(snr)
    cdf = np.arange(1, n + 1) / n
    ax1.plot(snr, cdf, color=color, linewidth=2, label=label)

ax1.set_xlabel("SNR analítico (dB)", fontsize=11)
ax1.set_ylabel("CDF", fontsize=11)
ax1.set_title("CDF do SNR", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(linestyle="--", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Boxplot do SNR
data_snr = [[d["snr_db"] for d in devs_off], [d["snr_db"] for d in devs_on]]
bp = ax2.boxplot(
    data_snr,
    tick_labels=["ADR off", "ADR on"],
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="black", linewidth=2),
)
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax2.set_ylabel("SNR analítico (dB)", fontsize=11)
ax2.set_title("Boxplot do SNR", fontsize=12, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Distribuição do SNR — ns-3 LoRaWAN", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "snr_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# Resumo
# ══════════════════════════════════════════════════════════════════════════════
print()
print("Figuras salvas em results/plots/:")
for f in sorted(os.listdir(OUTDIR)):
    if f.endswith(".png"):
        print(f"  {f}")
