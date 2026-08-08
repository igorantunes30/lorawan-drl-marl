#!/usr/bin/env python3
"""
Runner de simulação baseline LoRaWAN.
Executa lorawan-baseline para 100/200/400 EDs × N_EPISODES seeds.
Salva: results/baseline_results.csv
"""

import csv, math, os, re, subprocess, sys
from pathlib import Path

BASE     = Path(__file__).parent
NS3_BIN  = BASE.parent / "build" / "scratch" / "ns3.46.1-lorawan-baseline-default"

N_EPISODES   = 20
SCENARIOS    = [100, 200, 400]
N_GATEWAYS   = 4
N_STEPS      = 30
STEP_DUR     = 600.0
APP_PERIOD   = 60.0
RADIUS       = 120000.0
PATH_LOSS    = 2.75
SHADOWING    = 8.0
TX_POWER     = 14.0

DONE_PAT  = re.compile(r"^DONE\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)")
SF_PAT    = re.compile(r"SF_DIST\s+(.*)")

def run_episode(n_devices, seed):
    cmd = [
        str(NS3_BIN),
        f"--nDevices={n_devices}",
        f"--nGateways={N_GATEWAYS}",
        f"--nSteps={N_STEPS}",
        f"--stepDuration={STEP_DUR}",
        f"--appPeriod={APP_PERIOD}",
        f"--radius={RADIUS}",
        f"--seed={seed}",
        f"--pathLossExp={PATH_LOSS}",
        f"--shadowing={SHADOWING}",
        f"--txPower={TX_POWER}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"  [ERRO] seed={seed}: {result.stderr[:200]}", file=sys.stderr)
        return None, None

    done_line = None
    sf_line   = None
    for line in result.stdout.splitlines():
        if line.startswith("DONE"):
            done_line = line
        elif line.startswith("SF_DIST"):
            sf_line = line

    if done_line is None:
        print(f"  [WARN] seed={seed}: sem linha DONE", file=sys.stderr)
        return None, None

    m = DONE_PAT.match(done_line)
    if not m:
        return None, None

    metrics = {
        "pdr":            float(m.group(1)),
        "throughput_bps": float(m.group(2)),
        "energy_j":       float(m.group(3)),
        "collision_rate": float(m.group(4)),
        "snr_mean_db":    float(m.group(5)),
    }

    sf_dist = {}
    if sf_line:
        for token in sf_line.split()[1:]:
            k, v = token.split("=")
            sf_dist[k] = int(v)

    return metrics, sf_dist


def main():
    import numpy as np

    rows = []

    for n_eds in SCENARIOS:
        print(f"\n{'='*55}")
        print(f"  Baseline — {n_eds} EDs | {N_EPISODES} episódios")
        print(f"{'='*55}")

        ep_metrics = []
        sf_dist_final = {}

        for ep in range(1, N_EPISODES + 1):
            seed = ep + 40          # seeds 41..60
            m, sf = run_episode(n_eds, seed)
            if m is None:
                continue
            ep_metrics.append(m)
            sf_dist_final = sf if sf else sf_dist_final

            eff = m["throughput_bps"] / max(m["energy_j"], 1e-9)
            print(f"  Ep {ep:2d} | PDR={m['pdr']:.1%} | "
                  f"Tput={m['throughput_bps']:.1f}bps | "
                  f"E={m['energy_j']:.1f}J | "
                  f"Coll={m['collision_rate']:.1%} | "
                  f"SNR={m['snr_mean_db']:.1f}dB")

        if not ep_metrics:
            print(f"  [SKIP] sem resultados para {n_eds} EDs")
            continue

        def agg(key):
            vals = [m[key] for m in ep_metrics]
            return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

        pdr_m,   pdr_s   = agg("pdr")
        tput_m,  tput_s  = agg("throughput_bps")
        eng_m,   eng_s   = agg("energy_j")
        coll_m,  coll_s  = agg("collision_rate")
        snr_m,   snr_s   = agg("snr_mean_db")

        eff_vals = [m["throughput_bps"] / max(m["energy_j"], 1e-9) for m in ep_metrics]
        eff_m  = round(float(np.mean(eff_vals)), 4)
        eff_s  = round(float(np.std(eff_vals)),  4)

        # Área e topologia
        area_km2      = math.pi * (RADIUS / 1000) ** 2
        densidade     = round(n_eds / area_km2, 6)

        print(f"\n  Média: PDR={pdr_m:.1%} | Coll={coll_m:.1%} | "
              f"Tput={tput_m:.1f}bps | Eff={eff_m:.2f}bps/J | SNR={snr_m:.1f}dB")

        row = {
            "algoritmo":          "BASELINE",
            "n_end_devices":      n_eds,
            "n_gateways":         N_GATEWAYS,
            "raio_km":            RADIUS / 1000,
            "area_km2":           round(area_km2, 1),
            "densidade_eds_km2":  densidade,
            "canal_path_loss_exp":PATH_LOSS,
            "canal_shadowing_dB": SHADOWING,
            "tx_power_dbm":       TX_POWER,
            "sf7_frac":           0.30,
            "sf8_frac":           0.25,
            "sf9_frac":           0.20,
            "sf10_frac":          0.15,
            "sf11_frac":          0.07,
            "sf12_frac":          0.03,
            "n_episodes_eval":    len(ep_metrics),
            # Métricas médias
            "pdr":                pdr_m,
            "pdr_std":            pdr_s,
            "throughput_bps":     tput_m,
            "throughput_bps_std": tput_s,
            "energia_j":          eng_m,
            "energia_j_std":      eng_s,
            "colisoes_pct":       round(coll_m * 100, 2),
            "colisoes_pct_std":   round(coll_s * 100, 2),
            "eficiencia_bps_j":   eff_m,
            "eficiencia_bps_j_std": eff_s,
            "snr_medio_dB":       snr_m,
            "snr_medio_dB_std":   snr_s,
            # Distribuição real de SF (contagem do último episódio)
            **{f"sf{k[2:]}_count": v for k, v in sf_dist_final.items()},
        }
        rows.append(row)

    if not rows:
        print("Nenhum resultado gerado.", file=sys.stderr)
        sys.exit(1)

    out = BASE / "baseline_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nCSV salvo: {out}")
    print(f"Linhas: {len(rows)}")


if __name__ == "__main__":
    main()
