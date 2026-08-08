"""
Figuras do artigo — cenário RURAL ESTÁTICO (sem mobilidade).

  rural / static / ADR off  → lorawan-no-opt-rural-static.csv  (#2ca02c verde)
  rural / static / ADR on   → lorawan-adr-rural-static.csv      (#7f7f7f cinza)

Figuras em plots/:  pdr, collision_rate, loss_breakdown, cdf_energy,
                    cdf_throughput_per_tx, box_radio, snr_distribution, sf_distribution
"""

import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

COLOR_OFF = "#2ca02c"   # verde
COLOR_ON  = "#7f7f7f"   # cinza
DPI       = 160
BASE      = os.path.dirname(__file__)
OUTDIR    = os.path.join(BASE, "plots")
os.makedirs(OUTDIR, exist_ok=True)

SIM_TIME   = 3600.0
APP_PERIOD = 120
PL         = 20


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


g_off, devs_off = read_csv(os.path.join(BASE, "lorawan-no-opt-rural-static.csv"))
g_on,  devs_on  = read_csv(os.path.join(BASE, "lorawan-adr-rural-static.csv"))

labels = ["Rural Static / ADR off", "Rural Static / ADR on"]
colors = [COLOR_OFF, COLOR_ON]


def save(fig, name):
    p = os.path.join(OUTDIR, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p}")


def bar_fig(values, ylabel, title, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x    = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, width=0.5,
                  edgecolor="black", linewidth=0.7)
    vspan = (ylim[1] - ylim[0]) if ylim else max(values)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01 * vspan,
                f"{val:.2f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    if ylim: ax.set_ylim(ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, fname)


# 1 — PDR
print("Gerando pdr.png ...")
bar_fig([g_off["pdr_pct"], g_on["pdr_pct"]],
        "PDR (%)", "Packet Delivery Ratio — Rural Estático",
        "pdr.png", ylim=(88, 101))

# 2 — Collision rate
print("Gerando collision_rate.png ...")
bar_fig([g_off["collision_rate_pct"], g_on["collision_rate_pct"]],
        "Taxa de colisão (%)", "Collision Rate — Rural Estático",
        "collision_rate.png", ylim=(0, 3))

# 3 — Loss breakdown
print("Gerando loss_breakdown.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
x, w = np.arange(2), 0.4
cats = [("Interferência","lost_interference","#d62728"),
        ("Sem demodulador GW","lost_no_receivers","#ff7f0e"),
        ("Abaixo da sensibilidade","lost_under_sensitivity","#bcbd22")]
b = [np.zeros(1), np.zeros(1)]
for lbl, key, col in cats:
    vals = [np.array([g_off.get(key,0)]), np.array([g_on.get(key,0)])]
    for i, xi in enumerate(x):
        ax.bar([xi], vals[i], width=w, bottom=b[i], color=col,
               label=lbl if i==0 else "_nolegend_",
               edgecolor="black", linewidth=0.6)
        b[i] += vals[i]
for xi, tot in zip(x, [g_off["packets_lost"], g_on["packets_lost"]]):
    ax.text(xi, tot+1, str(int(tot)), ha="center", va="bottom",
            fontsize=11, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Pacotes perdidos", fontsize=11)
ax.set_title("Breakdown das Perdas — Rural Estático", fontsize=12, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); save(fig, "loss_breakdown.png")

# 4 — CDF energia
print("Gerando cdf_energy.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
for devs, color, lbl in [(devs_off,COLOR_OFF,"Rural Static / ADR off"),
                          (devs_on, COLOR_ON, "Rural Static / ADR on")]:
    e = sorted(d["energy_j"] for d in devs)
    ax.plot(e, np.arange(1,len(e)+1)/len(e), color=color, linewidth=2, label=lbl)
ax.set_xlabel("Energia por dispositivo (J)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Energia por Dispositivo — Rural Estático",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10); ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); save(fig, "cdf_energy.png")

# 5 — CDF throughput
print("Gerando cdf_throughput_per_tx.png ...")
fig, ax = plt.subplots(figsize=(6, 4))
for devs, color, lbl in [(devs_off,COLOR_OFF,"Rural Static / ADR off"),
                          (devs_on, COLOR_ON, "Rural Static / ADR on")]:
    tput = sorted(d["received"]*PL*8/SIM_TIME for d in devs)
    ax.plot(tput, np.arange(1,len(tput)+1)/len(tput),
            color=color, linewidth=2, label=lbl)
tmax = PL*8/APP_PERIOD
ax.axvline(tmax, color="red", linestyle=":", linewidth=1.2,
           label=f"Máx teórico ({tmax:.1f} bps)")
ax.set_xlabel("Throughput por dispositivo (bps)", fontsize=11)
ax.set_ylabel("CDF", fontsize=11)
ax.set_title("CDF — Throughput por Dispositivo — Rural Estático",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10); ax.grid(linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); save(fig, "cdf_throughput_per_tx.png")

# 6 — Box radio
print("Gerando box_radio.png ...")
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for key, ylabel, ax in [("snr_db","SNR (dB)",axes[0]),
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
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
p1 = mpatches.Patch(color=COLOR_OFF, label="Rural Static / ADR off")
p2 = mpatches.Patch(color=COLOR_ON,  label="Rural Static / ADR on")
fig.legend(handles=[p1,p2], loc="upper center", ncol=2,
           fontsize=10, bbox_to_anchor=(0.5,1.02))
fig.suptitle("Métricas de Rádio por Dispositivo — Rural Estático",
             fontsize=12, fontweight="bold", y=1.06)
fig.tight_layout(); save(fig, "box_radio.png")

# 7 — SNR distribution
print("Gerando snr_distribution.png ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for devs, color, lbl in [(devs_off,COLOR_OFF,"Rural Static / ADR off"),
                          (devs_on, COLOR_ON, "Rural Static / ADR on")]:
    snr = sorted(d["snr_db"] for d in devs)
    ax1.plot(snr, np.arange(1,len(snr)+1)/len(snr),
             color=color, linewidth=2, label=lbl)
ax1.set_xlabel("SNR analítico (dB)", fontsize=11)
ax1.set_ylabel("CDF", fontsize=11)
ax1.set_title("CDF do SNR — Rural Estático", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10); ax1.grid(linestyle="--", alpha=0.5)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
data_snr = [[d["snr_db"] for d in devs_off],[d["snr_db"] for d in devs_on]]
bp = ax2.boxplot(data_snr, tick_labels=["ADR off","ADR on"],
                 patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", linewidth=2))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.8)
ax2.set_ylabel("SNR analítico (dB)", fontsize=11)
ax2.set_title("Boxplot do SNR — Rural Estático", fontsize=12, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
fig.suptitle("Distribuição do SNR — Rural Estático ns-3 LoRaWAN",
             fontsize=13, fontweight="bold")
fig.tight_layout(); save(fig, "snr_distribution.png")

# 8 — SF distribution
print("Gerando sf_distribution.png ...")
sfs = [7,8,9,10,11,12]
def sf_cnt(prefix, g):
    if prefix == "":
        return [int(g.get(f"sf{sf}_count",0)) for sf in sfs]
    return [int(g.get(f"sf{sf}_{prefix}_count",0)) for sf in sfs]

cnt_off   = sf_cnt("",     g_off)
cnt_init  = sf_cnt("init", g_on)
cnt_final = sf_cnt("final",g_on)
x, w = np.arange(len(sfs)), 0.25
fig, axes = plt.subplots(1,2,figsize=(12,4),sharey=True)
ax = axes[0]
ax.bar(x, cnt_off, width=0.5, color=COLOR_OFF, edgecolor="black", linewidth=0.7)
for xi,v in zip(x,cnt_off):
    if v>0: ax.text(xi,v+0.3,str(v),ha="center",va="bottom",fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"SF{sf}" for sf in sfs])
ax.set_ylabel("Nº de dispositivos", fontsize=11)
ax.set_title("Sem ADR — SF estático\n(Rural Static / ADR off)",
             fontsize=11, fontweight="bold")
ax.set_ylim(0, max(cnt_off)+6)
ax.grid(axis="y",linestyle="--",alpha=0.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax = axes[1]
ax.bar(x-w/2,cnt_init, width=w,color=COLOR_ON,alpha=0.5,
       edgecolor="black",linewidth=0.7,label="Inicial")
ax.bar(x+w/2,cnt_final,width=w,color=COLOR_ON,
       edgecolor="black",linewidth=0.7,label="Final (após ADR)")
for xi,v in zip(x-w/2,cnt_init):
    if v>0: ax.text(xi,v+0.3,str(v),ha="center",va="bottom",fontsize=8)
for xi,v in zip(x+w/2,cnt_final):
    if v>0: ax.text(xi,v+0.3,str(v),ha="center",va="bottom",
                    fontsize=8,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"SF{sf}" for sf in sfs])
ax.set_title("Com ADR — Inicial → Final\n(Rural Static / ADR on)",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y",linestyle="--",alpha=0.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.suptitle("Distribuição de SF — Rural Estático ns-3 LoRaWAN",
             fontsize=13, fontweight="bold")
fig.tight_layout(); save(fig, "sf_distribution.png")

print()
print("Figuras em:", OUTDIR)
for f in sorted(os.listdir(OUTDIR)):
    if f.endswith(".png"):
        print(f"  {f:45s} {os.path.getsize(os.path.join(OUTDIR,f))//1024:4d} KB")
