#!/usr/bin/env python3
"""
Avaliação dos 6 modelos treinados (3 MAPPO + 3 MASAC).
Extrai métricas do plateau dos logs de treinamento e calcula SNR médio analítico.
Saída: evaluation_results.csv
"""

import re, os, csv, math
import numpy as np

BASE  = os.path.dirname(os.path.abspath(__file__))

# ── Modelos disponíveis ────────────────────────────────────────────────────────
MODELS = [
    # (algoritmo, n_devices, pasta_resultados, marcador_no_log)
    ("MAPPO", 100, "mappo_rural_120km_100eds", "100 EDs"),
    ("MAPPO", 200, "mappo_rural_120km_200eds", "200 EDs"),
    ("MAPPO", 400, "mappo_rural_120km_400eds", "400 EDs"),
    ("MASAC", 100, "masac_rural_120km_100eds", "100 EDs"),
    ("MASAC", 200, "masac_rural_120km_200eds", "n_steps=30"),   # última run estável
    ("MASAC", 400, "masac_rural_120km_400eds", "400 EDs"),
]

# ── Parâmetros do canal rural ──────────────────────────────────────────────────
RADIUS_KM     = 120.0
N_GWS         = 4
PL_EXP        = 2.75
PL_REF_DB     = 7.7          # perda de referência a 1m
SHADOWING_STD = 8.0          # dB (não aplicado na média analítica)
SEED          = 42

# Sensibilidade do gateway SX1301 por SF (dBm)
GW_SENS = {7: -130.0, 8: -132.5, 9: -135.0, 10: -137.5, 11: -140.0, 12: -142.5}
# Nível de ruído (piso térmico) para LoRa BW=125 kHz + NF=6 dB
NOISE_FLOOR_DBM = -174 + 10 * math.log10(125_000) + 6   # ≈ -117 dBm
# Potência de transmissão fixa (dBm)
TX_POWER_DBM = 14.0
# Distribuição heterogênea de SF baseada na distância relativa ao GW
# SF7(30%) → próximos, SF12(3%) → periféricos
SF_DIST = {7: 0.30, 8: 0.25, 9: 0.20, 10: 0.15, 11: 0.07, 12: 0.03}
SF_VALUES = [7, 8, 9, 10, 11, 12]


# ── Geração de posições (mesmas do treinamento, seed=42) ───────────────────────
def make_positions(n_eds, n_gws, radius_km):
    radius_m = radius_km * 1000.0
    rng = np.random.default_rng(SEED)
    r   = radius_m * np.sqrt(rng.uniform(0, 1, n_eds))
    th  = rng.uniform(0, 2 * math.pi, n_eds)
    ed_x = r * np.cos(th)
    ed_y = r * np.sin(th)
    r_gw = radius_m * 0.5
    gw_x = np.array([r_gw * math.cos(2*math.pi*k/n_gws) for k in range(n_gws)])
    gw_y = np.array([r_gw * math.sin(2*math.pi*k/n_gws) for k in range(n_gws)])
    # Distância ao GW mais próximo (m)
    dist_nearest = np.array([
        np.min(np.hypot(ed_x[i]-gw_x, ed_y[i]-gw_y))
        for i in range(n_eds)
    ])
    return dist_nearest


def path_loss_db(dist_m):
    if dist_m < 1: dist_m = 1.0
    return PL_REF_DB + 10 * PL_EXP * math.log10(dist_m)


def compute_snr_stats(dist_nearest_m, sf_dist):
    """
    Calcula SNR médio e margem de link para cada dispositivo.
    TX Power fixo em TX_POWER_DBM (14 dBm) para todos os dispositivos.
    sf_dist: distribuição heterogênea de SF (dict {sf: frac})
    A sensibilidade efetiva é a média ponderada pela distribuição de SF.
    """
    # Sensibilidade efetiva ponderada pela distribuição de SF
    sens_mean = sum(GW_SENS[sf] * f for sf, f in sf_dist.items())

    snr_list, margin_list = [], []
    for d in dist_nearest_m:
        pl     = path_loss_db(float(d))
        p_rx   = TX_POWER_DBM - pl               # potência recebida (dBm), TP=14 dBm
        snr    = p_rx - NOISE_FLOOR_DBM          # SNR absoluto (dB)
        margin = p_rx - sens_mean                # margem de link (dB)
        snr_list.append(snr)
        margin_list.append(margin)

    return (round(float(np.mean(snr_list)), 2),
            round(float(np.mean(margin_list)), 2),
            round(float(np.min(margin_list)), 2),
            round(float(np.max(margin_list)), 2))


# ── Parser de log ──────────────────────────────────────────────────────────────
EP_PAT = re.compile(
    r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps"
    r".*\(norm=([\d.]+)\).*E=([\d.]+)J.*PDR=([\d.]+).*Coll=([\d.]+)%"
)

def load_plateau(log_path, marker, n_steps_default=30, W=20):
    text  = open(log_path).read()
    block = text.split(marker)[-1]

    # Detecta n_steps do cabeçalho do bloco atual
    ns_m = re.search(r"n_steps=(\d+)", block)
    n_steps = int(ns_m.group(1)) if ns_m else n_steps_default

    seen, eps, rews, tputs, ens, pdrs, colls = set(), [], [], [], [], [], []
    for r in EP_PAT.findall(block):
        ep = int(r[0])
        if ep in seen: continue
        seen.add(ep)
        eps.append(ep); rews.append(float(r[1])); tputs.append(float(r[2]))
        ens.append(float(r[4]));  pdrs.append(float(r[5])); colls.append(float(r[6]))

    if not eps:
        return None

    n     = len(eps)
    last  = slice(max(0, n-W), n)
    eff   = [t/max(e,1e-9) for t,e in zip(tputs,ens)]

    return {
        "n_episodes":        n,
        "n_steps":           n_steps,
        "reward_mean":       round(np.mean(rews[last]), 4),
        "reward_per_step":   round(np.mean(rews[last])/n_steps, 4),
        "throughput_bps":    round(np.mean(tputs[last]), 3),
        "total_energy_j":    round(np.mean(ens[last]), 3),
        "pdr":               round(np.mean(pdrs[last]), 4),
        "collision_rate_pct":round(np.mean(colls[last]), 2),
        "efficiency_bps_j":  round(np.mean(eff[last]), 3),
        # evolução: variação do reward/passo do início para o fim
        "reward_per_step_ep1": round(rews[0]/n_steps, 4),
        "delta_reward_per_step": round(
            (np.mean(rews[last])-rews[0])/n_steps, 4),
    }


# ── Distribuição de SF heterogênea (baseada em distância, conforme cenário) ───
def heterogeneous_sf_dist():
    """SF7(30%)→SF12(3%), nós próximos usam SF baixo, periféricos usam SF alto."""
    return SF_DIST


# ── Main ───────────────────────────────────────────────────────────────────────
rows = []
for algo, n_eds, folder, marker in MODELS:
    log_path = os.path.join(BASE, folder, "training.log")
    print(f"Processando {algo} {n_eds} EDs ...")

    metrics = load_plateau(log_path, marker)
    if metrics is None:
        print(f"  [SKIP] sem dados de episódios")
        continue

    # Posições e SNR analítico
    dist_m  = make_positions(n_eds, N_GWS, RADIUS_KM)
    sf_dist = heterogeneous_sf_dist()   # SF7(30%)…SF12(3%), TP fixo=14 dBm
    snr_mean, margin_mean, margin_min, margin_max = \
        compute_snr_stats(dist_m, sf_dist)

    # Área e densidades
    area_km2     = math.pi * RADIUS_KM**2
    ed_density   = round(n_eds / area_km2, 6)
    dist_max_km  = round(float(dist_m.max())/1000, 2)
    dist_mean_km = round(float(dist_m.mean())/1000, 2)

    row = {
        # Identificação
        "algoritmo":             algo,
        "n_end_devices":         n_eds,
        "n_gateways":            N_GWS,
        "raio_km":               RADIUS_KM,
        "area_km2":              round(area_km2, 1),
        "densidade_eds_km2":     ed_density,
        "canal_path_loss_exp":   PL_EXP,
        "canal_shadowing_dB":    SHADOWING_STD,
        # Configuração de rádio
        "tx_power_dbm":          TX_POWER_DBM,
        "sf7_frac":              SF_DIST[7],
        "sf8_frac":              SF_DIST[8],
        "sf9_frac":              SF_DIST[9],
        "sf10_frac":             SF_DIST[10],
        "sf11_frac":             SF_DIST[11],
        "sf12_frac":             SF_DIST[12],
        # Topologia
        "dist_max_ed_gw_km":     dist_max_km,
        "dist_media_ed_gw_km":   dist_mean_km,
        # Treinamento
        "episodios_treinados":   metrics["n_episodes"],
        "n_steps_episodio":      metrics["n_steps"],
        # Métricas de desempenho (plateau — médias últimos 20 eps)
        "vazao_throughput_bps":  metrics["throughput_bps"],
        "energia_total_j":       metrics["total_energy_j"],
        "pdr":                   metrics["pdr"],
        "taxa_colisoes_pct":     metrics["collision_rate_pct"],
        "eficiencia_bps_j":      metrics["efficiency_bps_j"],
        "reward_por_passo":      metrics["reward_per_step"],
        # SNR analítico (sem shadowing, TP=14 dBm, SF heterogêneo)
        "snr_medio_dB":          snr_mean,
        "margem_link_media_dB":  margin_mean,
        "margem_link_min_dB":    margin_min,
        "margem_link_max_dB":    margin_max,
        # Evolução do aprendizado
        "reward_passo_ep1":      metrics["reward_per_step_ep1"],
        "delta_reward_passo":    metrics["delta_reward_per_step"],
    }
    rows.append(row)
    print(f"  Tput={row['vazao_throughput_bps']} bps | PDR={row['pdr']:.1%} | "
          f"Coll={row['taxa_colisoes_pct']:.1f}% | SNR={row['snr_medio_dB']:.1f} dB")

# Escreve CSV
out = os.path.join(BASE, "evaluation_results.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\nCSV salvo: {out}")
print(f"Linhas: {len(rows)}")
