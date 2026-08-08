"""
Sweep empírico: varia SF (7-12) e TxPower (2-14 dBm) com todos os 10 EDs fixos
e mede throughput total da rede e energia total consumida no ns-3.

Resultado: heatmaps mostrando o impacto real de SF e TxPow.
"""

import os, sys, socket, subprocess, time
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_DRL = Path(__file__).parent
_NS3 = _DRL.parent.parent.parent   # raiz do ns-3

SF_VALUES  = [7, 8, 9, 10, 11, 12]          # índices 0-5
TP_VALUES  = [2, 5, 8, 11, 14]             # índices 0-4
N_DEVICES  = 10
N_STEPS    = 20      # passos por medição (suficiente para estabilizar)
STEP_DUR   = 600.0   # s por passo
APP_PERIOD = 60.0    # s entre pacotes
PKT_BITS   = 80      # 10 bytes × 8


# ── Comunicação ns-3 ──────────────────────────────────────────────────────────

def run_fixed(sf_idx: int, tp_idx: int, port: int, seed: int = 1):
    """
    Executa uma simulação ns-3 com todos os EDs no mesmo SF e TxPow.
    Retorna (pdr_medio, throughput_bps, energia_total_J).
    """
    # Servidor TCP
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    srv.settimeout(120.0)

    cmd = [
        "./ns3", "run", "lorawan-drl-env", "--no-build", "--",
        f"--nDevices={N_DEVICES}",
        f"--nSteps={N_STEPS}",
        f"--stepDuration={STEP_DUR}",
        f"--appPeriod={APP_PERIOD}",
        f"--radius=5000.0",
        f"--port={port}",
        f"--seed={seed}",
    ]
    proc = subprocess.Popen(cmd, cwd=str(_NS3),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    conn, _ = srv.accept()
    buf = b""

    def recv_line():
        nonlocal buf
        while b"\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                raise ConnectionError("ns-3 fechou")
            buf += chunk
        idx = buf.index(b"\n")
        line = buf[:idx].decode(); buf = buf[idx+1:]
        return line

    def send_action():
        # Todos os EDs com o mesmo SF e TxPow
        tokens = [str(sf_idx)] * N_DEVICES + [str(tp_idx)] * N_DEVICES
        conn.sendall((" ".join(tokens) + "\n").encode())

    # Estado inicial
    recv_line()
    send_action()

    all_pdrs, all_energies = [], []

    for step in range(N_STEPS):
        line = recv_line()
        tokens = line.split()
        o = 1
        pdrs    = [float(tokens[o+i]) for i in range(N_DEVICES)]; o += N_DEVICES
        energies= [float(tokens[o+i]) for i in range(N_DEVICES)]; o += N_DEVICES
        done    = int(tokens[o + 2*N_DEVICES]) == 1

        all_pdrs.append(np.mean(pdrs))
        all_energies.append(sum(energies))

        if not done:
            send_action()

    conn.close(); srv.close()
    proc.wait(timeout=10)

    # Descarta primeiros 2 passos (transitório)
    skip = 2
    mean_pdr    = np.mean(all_pdrs[skip:])
    mean_energy = np.mean(all_energies[skip:])   # J por passo (10 EDs somados)
    # Throughput total da rede (bps):
    # recebidos = mean_pdr × N_DEVICES × (STEP_DUR/APP_PERIOD) pkts/passo
    # throughput = recebidos × PKT_BITS / STEP_DUR
    pkts_sent_per_step = N_DEVICES * (STEP_DUR / APP_PERIOD)
    throughput = mean_pdr * pkts_sent_per_step * PKT_BITS / STEP_DUR   # bps

    return mean_pdr, throughput, mean_energy


# ── Sweep ─────────────────────────────────────────────────────────────────────

def sweep():
    n_sf = len(SF_VALUES)
    n_tp = len(TP_VALUES)

    pdr_grid    = np.zeros((n_sf, n_tp))
    tput_grid   = np.zeros((n_sf, n_tp))
    energy_grid = np.zeros((n_sf, n_tp))

    port = 5570
    total = n_sf * n_tp
    done  = 0

    print(f"Sweep {n_sf}×{n_tp} = {total} combinações (cada uma ~{N_STEPS*0.3:.0f}s)\n")
    print(f"{'SF':>4} {'TP':>6} | {'PDR':>6} {'Tput(bps)':>12} {'Energia(J)':>12}")
    print("-" * 46)

    for i_sf, sf in enumerate(SF_VALUES):
        for i_tp, tp in enumerate(TP_VALUES):
            pdr, tput, energy = run_fixed(i_sf, i_tp, port, seed=done+1)
            pdr_grid[i_sf, i_tp]    = pdr
            tput_grid[i_sf, i_tp]   = tput
            energy_grid[i_sf, i_tp] = energy
            done += 1
            port += 1
            print(f"SF{sf:>2} {tp:>4}dBm | {pdr:>6.3f} {tput:>12.3f} {energy:>12.4f}")

    return pdr_grid, tput_grid, energy_grid


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot(pdr_grid, tput_grid, energy_grid):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor('#0f0f1a')

    sf_labels = [f'SF{s}' for s in SF_VALUES]
    tp_labels = [f'{t}dBm' for t in TP_VALUES]

    datasets = [
        (pdr_grid,    'PDR médio',           'Blues',  '.3f'),
        (tput_grid,   'Throughput total (bps)', 'Greens', '.2f'),
        (energy_grid, 'Energia total (J/passo)','Reds',   '.3f'),
    ]

    for ax, (data, title, cmap, fmt) in zip(axes, datasets):
        ax.set_facecolor('#0f0f1a')
        im = ax.imshow(data, cmap=cmap, aspect='auto', origin='lower')
        ax.set_xticks(range(len(TP_VALUES))); ax.set_xticklabels(tp_labels, fontsize=9)
        ax.set_yticks(range(len(SF_VALUES))); ax.set_yticklabels(sf_labels, fontsize=9)
        ax.set_xlabel('TxPower', color='#aaaaaa', fontsize=9)
        ax.set_ylabel('SF', color='#aaaaaa', fontsize=9)
        ax.set_title(title, color='white', fontsize=10)
        ax.tick_params(colors='#aaaaaa')
        for sp in ax.spines.values(): sp.set_color('#2a2a3a')

        # Valores nas células
        for i in range(len(SF_VALUES)):
            for j in range(len(TP_VALUES)):
                ax.text(j, i, f'{data[i,j]:{fmt}}',
                        ha='center', va='center', fontsize=8,
                        color='white' if data[i,j] < data.max()*0.6 else 'black')

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f'Sweep SF × TxPower — ns-3 LoRaWAN  ({N_DEVICES} EDs, raio 5km)',
                 color='white', fontsize=12, y=1.02)
    fig.tight_layout()
    out = _DRL / 'results' / 'sweep_sf_tp.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nGráfico salvo em {out}")
    return out


if __name__ == "__main__":
    t0 = time.time()
    pdr_grid, tput_grid, energy_grid = sweep()
    print(f"\nSweep concluído em {(time.time()-t0)/60:.1f} min")

    print("\n=== Resumo ===")
    print(f"PDR:    min={pdr_grid.min():.3f}  max={pdr_grid.max():.3f}")
    print(f"Tput:   min={tput_grid.min():.3f}  max={tput_grid.max():.3f} bps")
    print(f"Energia:min={energy_grid.min():.4f}  max={energy_grid.max():.4f} J")

    plot(pdr_grid, tput_grid, energy_grid)
