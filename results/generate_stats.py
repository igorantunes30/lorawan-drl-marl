#!/usr/bin/env python3
"""
Gera dois CSVs para cada pasta de resultados MAPPO:
  - episodes.csv   : dados brutos por episódio
  - stats.csv      : estatísticas agregadas por métrica e fase
"""

import re, os, math
import numpy as np

RESULT_DIRS = [
    "mappo_rural_120km_100eds",
    "mappo_rural_120km_200eds",
    "mappo_rural_120km_400eds",
]

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Regex para extrair cabeçalho do log ───────────────────────────────────────
RE_HEADER = re.compile(
    r"MAPPO LoRaWAN \| (\d+) EDs \| (\d+) GWs \| \d+ agentes \| \d+ timesteps"
)
RE_PARAMS = re.compile(
    r"n_steps=(\d+).*?lr=([\d.e+-]+)"
)
RE_ENV = re.compile(
    r"Raio=([\d.]+)km.*?pathLossExp=([\d.]+).*?shadowing=([\d.]+)dB"
)
RE_EP = re.compile(
    r"Ep\s+(\d+).*?reward=([+-]?\d+\.\d+).*?Tput=([\d.]+)bps"
    r".*?\(norm=([\d.]+)\).*?E=([\d.]+)J.*?\(norm=([\d.]+)\)"
    r".*?PDR=([\d.]+).*?Coll=([\d.]+)%"
)

def topology_distances(n_eds, n_gws, radius_km, seed=42):
    """
    Reconstrói as posições dos EDs e GWs com o mesmo seed usado no treinamento
    (lorawan_mat_env.py usa np.random.default_rng(42)) e calcula as distâncias
    de cada ED ao seu gateway mais próximo.
    Retorna dict com estatísticas em km.
    """
    radius_m = radius_km * 1000.0
    rng = np.random.default_rng(seed)
    r   = radius_m * np.sqrt(rng.uniform(0, 1, n_eds))
    th  = rng.uniform(0, 2 * math.pi, n_eds)
    ed_x = r * np.cos(th)
    ed_y = r * np.sin(th)

    pi = math.pi
    r_gw = radius_m * 0.5
    gw_x = np.array([r_gw * math.cos(2*pi*k/n_gws) for k in range(n_gws)])
    gw_y = np.array([r_gw * math.sin(2*pi*k/n_gws) for k in range(n_gws)])

    # Distância de cada ED ao GW mais próximo (em km)
    dist_nearest = np.array([
        np.min(np.hypot(ed_x[i] - gw_x, ed_y[i] - gw_y)) / 1000.0
        for i in range(n_eds)
    ])

    # Distância de cada ED a cada GW (para calcular dist máx absoluta ED↔GW)
    all_dists_km = np.array([
        np.hypot(ed_x[i] - gw_x, ed_y[i] - gw_y) / 1000.0
        for i in range(n_eds)
    ])  # shape (n_eds, n_gws)

    return {
        "dist_max_ed_gw_mais_proximo_km":    round(float(dist_nearest.max()),    3),
        "dist_media_ed_gw_mais_proximo_km":  round(float(dist_nearest.mean()),   3),
        "dist_mediana_ed_gw_mais_proximo_km":round(float(np.median(dist_nearest)),3),
        "dist_min_ed_gw_mais_proximo_km":    round(float(dist_nearest.min()),    3),
        "dist_std_ed_gw_mais_proximo_km":    round(float(dist_nearest.std()),    3),
        "dist_p75_ed_gw_mais_proximo_km":    round(float(np.percentile(dist_nearest, 75)), 3),
        "dist_p95_ed_gw_mais_proximo_km":    round(float(np.percentile(dist_nearest, 95)), 3),
        "dist_max_absoluta_ed_gw_km":        round(float(all_dists_km.max()),    3),
    }


def stats_dict(data, label, unit):
    arr = np.array(data, dtype=float)
    return {
        "metrica":   label,
        "unidade":   unit,
        "n":         len(arr),
        "media":     round(float(np.mean(arr)),    4),
        "mediana":   round(float(np.median(arr)),  4),
        "desvio_pad":round(float(np.std(arr)),     4),
        "variancia": round(float(np.var(arr)),      4),
        "minimo":    round(float(np.min(arr)),      4),
        "maximo":    round(float(np.max(arr)),      4),
        "p25":       round(float(np.percentile(arr, 25)), 4),
        "p75":       round(float(np.percentile(arr, 75)), 4),
        "p95":       round(float(np.percentile(arr, 95)), 4),
        "cv_pct":    round(float(np.std(arr) / max(abs(np.mean(arr)), 1e-9) * 100), 2),
    }


def write_csv(path, rows):
    if not rows:
        return
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"  Salvo: {path}")


def process(folder):
    log_path = os.path.join(BASE, folder, "training.log")
    if not os.path.exists(log_path):
        print(f"  [SKIP] {folder} — training.log não encontrado"); return

    text = open(log_path).read()

    # ── Detecta bloco do experimento ─────────────────────────────────────────
    # Busca pelo cabeçalho com o número correto de EDs
    n_eds_folder = int(re.search(r"_(\d+)eds$", folder).group(1))
    marker       = f"{n_eds_folder} EDs"
    if marker not in text:
        print(f"  [SKIP] {folder} — marcador '{marker}' não encontrado"); return
    block = text.split(marker)[-1]   # pega o bloco após o último cabeçalho do experimento

    # ── Parâmetros do cenário ─────────────────────────────────────────────────
    mh = RE_HEADER.search(text.split(marker)[-2] + marker)
    n_eds = n_eds_folder
    n_gws = int(mh.group(2)) if mh else 4

    me = RE_ENV.search(block)
    radius_km   = float(me.group(1)) if me else 120.0
    pl_exp      = float(me.group(2)) if me else 2.75
    shadowing   = float(me.group(3)) if me else 8.0

    area_km2        = math.pi * radius_km ** 2
    ed_density      = round(n_eds  / area_km2, 6)
    gw_density      = round(n_gws  / area_km2, 6)
    app_period_s    = 60.0
    pkt_bytes       = 10
    pkt_bits        = pkt_bytes * 8
    step_duration_s = 600.0
    tput_max_bps    = n_eds * pkt_bits / app_period_s   # PDR=100%

    # ── Extrai episódios ──────────────────────────────────────────────────────
    eps, rewards, tputs, tputs_n, energies, energies_n, pdrs, colls = \
        [], [], [], [], [], [], [], []
    for m in RE_EP.finditer(block):
        eps.append(int(m.group(1)));        rewards.append(float(m.group(2)))
        tputs.append(float(m.group(3)));    tputs_n.append(float(m.group(4)))
        energies.append(float(m.group(5))); energies_n.append(float(m.group(6)))
        pdrs.append(float(m.group(7)));     colls.append(float(m.group(8)) / 100.0)

    if not eps:
        print(f"  [SKIP] {folder} — nenhum episódio encontrado"); return

    eff = [t / max(e, 1e-9) for t, e in zip(tputs, energies)]
    n   = len(eps)

    # ── Fases ─────────────────────────────────────────────────────────────────
    # Detecta ponto de convergência como o ep onde a MA-10 do reward
    # atinge 95% do valor máximo da MA-10
    w = 10
    ma_rew = [float(np.mean(rewards[max(0,i-w+1):i+1])) for i in range(n)]
    peak   = max(ma_rew)
    ep_conv = next((i for i, v in enumerate(ma_rew) if v >= 0.95 * peak), n-1)

    phases = {
        "exploracao":  (0,          min(ep_conv // 3, n)),
        "aprendizado": (ep_conv // 3, ep_conv),
        "plateau":     (ep_conv,    n),
        "global":      (0,          n),
    }

    # ── CSV 1: episódios brutos ───────────────────────────────────────────────
    ep_rows = []
    for i in range(n):
        fase = "exploracao" if i < phases["exploracao"][1] else \
               "aprendizado" if i < phases["aprendizado"][1] else "plateau"
        ep_rows.append({
            "episodio":          eps[i],
            "fase":              fase,
            "reward":            rewards[i],
            "throughput_bps":    tputs[i],
            "throughput_norm":   round(tputs_n[i], 4),
            "energia_j":         energies[i],
            "energia_norm":      round(energies_n[i], 4),
            "pdr":               pdrs[i],
            "colisao_rate":      round(colls[i], 4),
            "eficiencia_bps_j":  round(eff[i], 4),
        })
    write_csv(os.path.join(BASE, folder, "episodes.csv"), ep_rows)

    # ── CSV 2: estatísticas ───────────────────────────────────────────────────
    stat_rows = []

    # ── Distâncias reais do cenário (seed=42, mesmo do treinamento) ──────────
    dists = topology_distances(n_eds, n_gws, radius_km, seed=42)

    # ── Estatísticas do treinamento ───────────────────────────────────────────
    plateau_slice = slice(ep_conv, n)
    reward_gain   = round(float(np.mean(rewards[plateau_slice])) - rewards[0], 4)
    pdr_gain      = round(float(np.mean(pdrs[plateau_slice]))    - pdrs[0],    4)
    coll_gain     = round(float(np.mean(colls[plateau_slice]))   - colls[0],   4)  # negativo = melhora

    # Bloco de informação do cenário (uma única linha por campo)
    scenario = [
        # — Configuração —
        ("n_end_devices",                n_eds,                 "—"),
        ("n_gateways",                   n_gws,                 "—"),
        ("raio_km",                      radius_km,             "km"),
        ("area_km2",                     round(area_km2, 2),    "km²"),
        ("densidade_eds_km2",            ed_density,            "EDs/km²"),
        ("densidade_gws_km2",            gw_density,            "GWs/km²"),
        ("path_loss_exponent",           pl_exp,                "—"),
        ("shadowing_sigma_dB",           shadowing,             "dB"),
        ("app_period_s",                 app_period_s,          "s"),
        ("packet_size_bytes",            pkt_bytes,             "bytes"),
        ("step_duration_s",              step_duration_s,       "s"),
        ("throughput_max_teorico",       round(tput_max_bps, 2),"bps"),
        # — Distâncias reais no cenário (seed=42) —
        ("dist_max_ed_gw_mais_proximo",  dists["dist_max_ed_gw_mais_proximo_km"],    "km"),
        ("dist_media_ed_gw_mais_proximo",dists["dist_media_ed_gw_mais_proximo_km"],  "km"),
        ("dist_mediana_ed_gw",           dists["dist_mediana_ed_gw_mais_proximo_km"],"km"),
        ("dist_min_ed_gw_mais_proximo",  dists["dist_min_ed_gw_mais_proximo_km"],    "km"),
        ("dist_std_ed_gw",               dists["dist_std_ed_gw_mais_proximo_km"],    "km"),
        ("dist_p75_ed_gw",               dists["dist_p75_ed_gw_mais_proximo_km"],    "km"),
        ("dist_p95_ed_gw",               dists["dist_p95_ed_gw_mais_proximo_km"],    "km"),
        ("dist_max_absoluta_ed_gw",      dists["dist_max_absoluta_ed_gw_km"],        "km"),
        # — Treinamento —
        ("episodios_total",              n,                     "—"),
        ("episodio_convergencia_est",    eps[ep_conv],          "—"),
        ("reward_ep1",                   round(rewards[0], 4),  "—"),
        ("reward_plateau_media",         round(float(np.mean(rewards[plateau_slice])), 4), "—"),
        ("reward_ganho_total",           reward_gain,           "—"),
        ("pdr_ep1",                      round(pdrs[0], 4),     "[0,1]"),
        ("pdr_plateau_media",            round(float(np.mean(pdrs[plateau_slice])), 4), "[0,1]"),
        ("pdr_ganho_total",              pdr_gain,              "[0,1]"),
        ("colisao_ep1",                  round(colls[0]*100, 2),"%"),
        ("colisao_plateau_media",        round(float(np.mean(colls[plateau_slice]))*100, 2), "%"),
        ("colisao_reducao_total",        round(coll_gain*100, 2),"%"),
        ("eficiencia_plateau_media",     round(float(np.mean([eff[i] for i in range(ep_conv, n)])), 4), "bps/J"),
    ]

    for key, val, unit in scenario:
        stat_rows.append({
            "metrica": key, "unidade": unit, "fase": "cenario",
            "n": "—", "media": val, "mediana": "—", "desvio_pad": "—",
            "variancia": "—", "minimo": "—", "maximo": "—",
            "p25": "—", "p75": "—", "p95": "—", "cv_pct": "—",
        })

    # Estatísticas por métrica e fase
    metrics = [
        (rewards,   "reward",            "—"),
        (tputs,     "throughput_bps",    "bps"),
        (energies,  "energia_j",         "J"),
        (pdrs,      "pdr",               "[0,1]"),
        ([c*100 for c in colls], "colisao_pct", "%"),
        (eff,       "eficiencia_bps_j",  "bps/J"),
        (tputs_n,   "throughput_norm",   "[0,1]"),
        (energies_n,"energia_norm",      "[0,1]"),
    ]

    for data, label, unit in metrics:
        for fase, (i0, i1) in phases.items():
            if i1 <= i0:
                continue
            s = stats_dict(data[i0:i1], label, unit)
            s["fase"] = fase
            stat_rows.append(s)

    write_csv(os.path.join(BASE, folder, "stats.csv"), stat_rows)


# ── Main ──────────────────────────────────────────────────────────────────────
for folder in RESULT_DIRS:
    print(f"\n{'='*55}")
    print(f"  Processando: {folder}")
    print(f"{'='*55}")
    process(folder)

print("\nConcluído.")
