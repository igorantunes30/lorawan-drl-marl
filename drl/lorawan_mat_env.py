"""
Ambiente Multi-Agente (MAT) para otimização LoRaWAN via ns-3.

Agentes:
    - Agentes 0 .. N-1   : controlam SF  do dispositivo i
    - Agentes N .. 2N-1  : controlam TxPower do dispositivo i

Espaço de ação por agente — Discrete(3):
    0 = diminuir  (SF-1 ou TP_idx-1, com clipping)
    1 = manter
    2 = aumentar  (SF+1 ou TP_idx+1, com clipping)

Observação local por agente (Box 4,):
    [sf_norm, tp_norm, pdr, energy_norm]   relativo ao seu dispositivo

Observação compartilhada por agente (Box 4*N,):
    estados de todos os dispositivos concatenados (mesma para todos)

Recompensa: cooperativa — todos os agentes recebem (max-min normalizado)
    alpha * throughput_norm - beta * energy_norm

Limites de normalização (empíricos — sweep SF × TxPow, 10 EDs, raio 5 km):
    Throughput: [0, 13.33] bps
    Energia total (10 EDs): [0.63, 12.93] J/passo
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from typing import Optional

import gymnasium as gym
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_NS3_DIR_DEFAULT = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", ".."))

SF_VALUES = np.array([7, 8, 9, 10, 11, 12], dtype=np.int32)   # índices 0-5
TP_VALUES = np.array([2, 5, 8, 11, 14],     dtype=np.float32) # índices 0-4

# Limites por dispositivo (empíricos do sweep — independem do número de EDs)
ENERGY_DEV_MIN_J = 0.063  # SF7, 1 dispositivo
ENERGY_DEV_MAX_J = 1.293  # SF12, 1 dispositivo
# Limites totais são calculados dinamicamente em __init__ com base em n_devices


class LorawanMatEnv:
    """
    Ambiente multi-agente LoRaWAN compatível com MAT (ShareDummyVecEnv).

    Retornos de reset():  obs, share_obs, available_actions
    Retornos de step():   obs, share_obs, rewards, dones, infos, available_actions
    """

    def __init__(
        self,
        n_devices: int = 10,
        n_gateways: int = 4,
        n_steps: int = 30,
        step_duration: float = 600.0,
        app_period: float = 60.0,
        radius: float = 5000.0,
        port: int = 5560,
        alpha: float = 1.0,
        beta: float = 1.0,
        seed: int = 1,
        path_loss_exp: float = 2.75,
        shadowing: float = 8.0,
        ns3_dir: Optional[str] = None,
    ):
        self.n_devices     = n_devices
        self.n_gateways    = n_gateways
        self.n_steps       = n_steps
        self.step_duration = step_duration
        self.app_period    = app_period
        self.radius        = radius
        self.port          = port
        self.alpha         = alpha
        self.beta          = beta
        self._ep_seed      = seed
        self.path_loss_exp = path_loss_exp
        self.shadowing     = shadowing
        self.ns3_dir       = ns3_dir or _NS3_DIR_DEFAULT

        # pkts enviados por passo (todos os EDs combinados)
        self._pkt_bits      = 80   # 10 bytes × 8
        self._pkts_per_step = n_devices * (step_duration / app_period)

        # Bounds de normalização — dinâmicos para qualquer n_devices
        self._tput_max      = self._pkts_per_step * self._pkt_bits / step_duration  # PDR=1.0
        self._e_total_min   = n_devices * ENERGY_DEV_MIN_J   # SF7, todos EDs
        self._e_total_max   = n_devices * ENERGY_DEV_MAX_J   # SF12, todos EDs

        # 20 agentes: 10 SF + 10 TxPower
        self.n_agents = 2 * n_devices

        local_dim  = 4               # [sf_norm, tp_norm, pdr, energy_norm]
        global_dim = 4 * n_devices   # todos os dispositivos

        single_obs   = gym.spaces.Box(0.0, 1.0, (local_dim,),  dtype=np.float32)
        single_share = gym.spaces.Box(0.0, 1.0, (global_dim,), dtype=np.float32)
        single_act   = gym.spaces.Discrete(3)   # {diminuir, manter, aumentar}

        self.observation_space       = [single_obs]   * self.n_agents
        self.share_observation_space = [single_share] * self.n_agents
        self.action_space            = [single_act]   * self.n_agents

        # Estado interno
        self._sf_idx  = np.zeros(n_devices, dtype=np.int32)   # índice em SF_VALUES
        self._tp_idx  = np.zeros(n_devices, dtype=np.int32)   # índice em TP_VALUES

        # Posições dos EDs e GWs (replicadas em Python para o dashboard)
        _rng = np.random.default_rng(42)
        _r   = radius * np.sqrt(_rng.uniform(0, 1, n_devices))
        _th  = _rng.uniform(0, 2 * np.pi, n_devices)
        self._ed_x = (_r * np.cos(_th)).tolist()
        self._ed_y = (_r * np.sin(_th)).tolist()
        _pi = np.pi
        self._gw_x = [radius * 0.5 * np.cos(2*_pi*k/n_gateways) for k in range(n_gateways)]
        self._gw_y = [radius * 0.5 * np.sin(2*_pi*k/n_gateways) for k in range(n_gateways)]

        self._dashboard_episode = 0
        self._dashboard_step    = 0

        # Socket
        self._server: Optional[socket.socket] = None
        self._conn:   Optional[socket.socket] = None
        self._proc:   Optional[subprocess.Popen] = None
        self._buf = b""

    # ── Comunicação com ns-3 ───────────────────────────────────────────────────

    def _start_server(self):
        if self._server:
            try: self._server.close()
            except OSError: pass
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", self.port))
        s.listen(1)
        s.settimeout(120.0)
        self._server = s

    def _spawn_ns3(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try: self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self._proc.kill()

        cmd = [
            "./ns3", "run", "lorawan-drl-env", "--no-build", "--",
            f"--nDevices={self.n_devices}",
            f"--nGateways={self.n_gateways}",
            f"--nSteps={self.n_steps}",
            f"--stepDuration={self.step_duration}",
            f"--appPeriod={self.app_period}",
            f"--radius={self.radius}",
            f"--port={self.port}",
            f"--seed={self._ep_seed}",
            f"--pathLossExp={self.path_loss_exp}",
            f"--shadowing={self.shadowing}",
        ]
        self._proc = subprocess.Popen(
            cmd, cwd=self.ns3_dir,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _accept_conn(self):
        if self._conn:
            try: self._conn.close()
            except OSError: pass
        conn, _ = self._server.accept()
        conn.setblocking(True)
        self._conn = conn
        self._buf  = b""

    def _recv_line(self) -> str:
        while b"\n" not in self._buf:
            chunk = self._conn.recv(4096)
            if not chunk:
                raise ConnectionError("ns-3 fechou a conexão inesperadamente")
            self._buf += chunk
        idx  = self._buf.index(b"\n")
        line = self._buf[:idx].decode()
        self._buf = self._buf[idx + 1:]
        return line

    def _send_action(self, sf_indices: np.ndarray, tp_indices: np.ndarray):
        """Envia SFs e TPs absolutos para o ns-3."""
        tokens = (
            [str(int(x)) for x in sf_indices] +
            [str(int(x)) for x in tp_indices]
        )
        self._conn.sendall((" ".join(tokens) + "\n").encode())

    def _parse_line(self, line: str):
        t = line.split()
        o = 1
        pdrs    = np.array(t[o:o+self.n_devices], dtype=np.float32); o += self.n_devices
        energies= np.array(t[o:o+self.n_devices], dtype=np.float32); o += self.n_devices
        sfs_raw = np.array(t[o:o+self.n_devices], dtype=np.float32); o += self.n_devices
        tps_raw = np.array(t[o:o+self.n_devices], dtype=np.float32); o += self.n_devices
        sent_total  = int(t[o]);   o += 1
        recv_total  = int(t[o]);   o += 1
        collisions  = int(t[o]);   o += 1
        snrs    = np.array(t[o:o+self.n_devices], dtype=np.float32); o += self.n_devices
        done        = int(t[o]) == 1
        return pdrs, energies, sfs_raw, tps_raw, sent_total, recv_total, collisions, snrs, done

    # ── Construção de observações ──────────────────────────────────────────────

    def _sync_idx_from_ns3(self, sfs_raw: np.ndarray, tps_raw: np.ndarray):
        """Sincroniza índices internos com os valores reportados pelo ns-3."""
        for i in range(self.n_devices):
            sf = int(round(sfs_raw[i]))
            tp = float(tps_raw[i])
            self._sf_idx[i] = np.searchsorted(SF_VALUES, sf).clip(0, 5)
            self._tp_idx[i] = np.searchsorted(TP_VALUES, tp).clip(0, 4)

    def _build_obs(self, pdrs, energies):
        """
        Retorna (obs, share_obs, available_actions).
        obs:          (n_agents, 4)
        share_obs:    (n_agents, 4*N)
        avail_actions:(n_agents, 3)  — todas disponíveis sempre
        """
        sf_norm = (SF_VALUES[self._sf_idx] - 7.0) / 5.0
        tp_norm = (TP_VALUES[self._tp_idx] - 2.0) / 12.0
        e_norm  = np.clip(
            (energies - ENERGY_DEV_MIN_J) / (ENERGY_DEV_MAX_J - ENERGY_DEV_MIN_J),
            0.0, 1.0,
        )

        # Observação global (share): concatenação para todos os agentes
        global_vec = np.concatenate([sf_norm, tp_norm, pdrs, e_norm]).astype(np.float32)

        obs_list = []
        for i in range(self.n_devices):
            # agente SF_i e TP_i observam o mesmo dispositivo i
            local = np.array([sf_norm[i], tp_norm[i], pdrs[i], e_norm[i]], dtype=np.float32)
            obs_list.append(local)   # SF agent i
        for i in range(self.n_devices):
            local = np.array([sf_norm[i], tp_norm[i], pdrs[i], e_norm[i]], dtype=np.float32)
            obs_list.append(local)   # TP agent i

        obs       = np.stack(obs_list)                            # (2N, 4)
        share_obs = np.tile(global_vec, (self.n_agents, 1))      # (2N, 4N)
        avail     = np.ones((self.n_agents, 3), dtype=np.float32) # todas disponíveis
        return obs, share_obs, avail

    # ── API MAT ───────────────────────────────────────────────────────────────

    def reset(self, seed=None):
        if seed is not None:
            self._ep_seed = seed

        self._dashboard_episode += 1
        self._dashboard_step = 0
        self._ep_reward_acc = 0.0

        self._start_server()
        self._spawn_ns3()
        self._accept_conn()

        line = self._recv_line()
        pdrs, energies, sfs_raw, tps_raw, _, _, _, _, _ = self._parse_line(line)
        self._sync_idx_from_ns3(sfs_raw, tps_raw)

        obs, share_obs, avail = self._build_obs(pdrs, energies)
        return obs, share_obs, avail

    def step(self, actions):
        """
        actions: array (n_agents,) com valores em {0,1,2}
        """
        actions = np.asarray(actions, dtype=np.int32).flatten()
        delta = actions - 1   # {0→-1, 1→0, 2→+1}

        # Aplica deltas
        sf_actions = delta[:self.n_devices]
        tp_actions = delta[self.n_devices:]

        self._sf_idx = np.clip(self._sf_idx + sf_actions, 0, len(SF_VALUES) - 1)
        self._tp_idx = np.clip(self._tp_idx + tp_actions, 0, len(TP_VALUES) - 1)

        # Envia valores absolutos para ns-3
        self._send_action(self._sf_idx, self._tp_idx)

        # Recebe observação do passo
        line = self._recv_line()
        pdrs, energies, sfs_raw, tps_raw, sent_total, recv_total, collisions, snrs, done = self._parse_line(line)
        self._sync_idx_from_ns3(sfs_raw, tps_raw)

        obs, share_obs, avail = self._build_obs(pdrs, energies)

        # Throughput total da rede (bps)
        mean_pdr     = float(np.mean(pdrs))
        total_energy = float(np.sum(energies))
        throughput   = mean_pdr * self._pkts_per_step * self._pkt_bits / self.step_duration

        # Max-Min normalization (bounds dinâmicos para qualquer n_devices)
        tput_norm   = float(np.clip(throughput / self._tput_max, 0.0, 1.0))
        energy_norm = float(np.clip(
            (total_energy - self._e_total_min) / (self._e_total_max - self._e_total_min),
            0.0, 1.0,
        ))

        # Recompensa cooperativa — igual para todos os agentes
        rew_val = self.alpha * tput_norm - self.beta * energy_norm
        rewards = np.full((self.n_agents, 1), rew_val, dtype=np.float32)

        dones = np.full(self.n_agents, done, dtype=bool)

        collision_rate = collisions / max(1, sent_total)
        global_pdr     = recv_total / max(1, sent_total)

        info = {
            "throughput_bps":      throughput,
            "throughput_norm":     tput_norm,
            "energy_norm":         energy_norm,
            "mean_pdr":            mean_pdr,
            "global_pdr":          global_pdr,
            "total_energy_j":      total_energy,
            "collision_rate":      collision_rate,
            "sent_total":          sent_total,
            "recv_total":          recv_total,
            "collisions":          collisions,
            "mean_snr_db":         float(np.mean(snrs)),
            "min_snr_db":          float(np.min(snrs)),
            "max_snr_db":          float(np.max(snrs)),
            "snr_per_device":      snrs.tolist(),
            "pdr_per_device":      pdrs.tolist(),
            "energy_per_device_j": energies.tolist(),
        }

        self._dashboard_step += 1
        self._ep_reward_acc = getattr(self, "_ep_reward_acc", 0.0) + rew_val
        self._export_dashboard_state(rew_val, throughput, total_energy,
                                     global_pdr, collision_rate,
                                     self._ep_reward_acc)

        return obs, share_obs, rewards, dones, info, avail

    def _export_dashboard_state(self, reward, throughput, total_energy,
                                global_pdr, collision_rate, ep_reward_acc=0.0):
        state = {
            "episode":        self._dashboard_episode,
            "step":           self._dashboard_step,
            "reward":         round(reward, 4),
            "ep_reward":      round(ep_reward_acc, 4),
            "throughput":     round(throughput, 3),
            "total_energy":   round(total_energy, 4),
            "global_pdr":     round(global_pdr, 4),
            "collision_rate": round(collision_rate, 4),
            "n_devices":      self.n_devices,
            "n_gateways":     self.n_gateways,
            "radius":         self.radius,
            "path_loss_exp":  self.path_loss_exp,
            "sfs":            SF_VALUES[self._sf_idx].tolist(),
            "tps":            TP_VALUES[self._tp_idx].tolist(),
            "ed_x":           self._ed_x,
            "ed_y":           self._ed_y,
            "gw_x":           self._gw_x,
            "gw_y":           self._gw_y,
        }
        tmp = "/tmp/lorawan_drl_state.json.tmp"
        dst = "/tmp/lorawan_drl_state.json"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, dst)

    def close(self):
        for obj in (self._conn, self._server):
            if obj:
                try: obj.close()
                except OSError: pass
        self._conn = self._server = None
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try: self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self._proc.kill()
        self._proc = None
