"""
Ambiente Gymnasium para otimização LoRaWAN com DRL via ns-3.

Espaço de observação (por dispositivo, vetorizado):
    [sf_norm, tp_norm, pdr, energy_norm] × N  →  shape (4·N,)
    sf_norm    = (SF - 7) / 5           ∈ [0, 1]
    tp_norm    = (TxPow - 2) / 12       ∈ [0, 1]
    pdr        = taxa de entrega         ∈ [0, 1]
    energy_norm = energia do passo / MAX  ∈ [0, 1]

Espaço de ação: MultiDiscrete([6]*N + [5]*N)
    Primeiros N: índice de SF  (0=SF7 … 5=SF12)
    Últimos  N: índice de TxPow (0=2dBm … 4=14dBm)

Recompensa: alpha * mean_pdr - beta * sum_energy_norm
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from typing import Optional

import gymnasium as gym
import numpy as np

# Localização do diretório raiz do ns-3 (dois níveis acima de src/lorawan/drl/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_NS3_DIR_DEFAULT = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", ".."))

SF_VALUES = np.array([7, 8, 9, 10, 11, 12], dtype=np.float32)
TP_VALUES = np.array([2.0, 5.0, 8.0, 11.0, 14.0], dtype=np.float32)

# Limite superior de energia por dispositivo por passo [J]:
# SF12, 28 mA, 3.3 V, ~1480 ms de airtime, ~10 pkts/passo → ≈ 1.37 J
MAX_ENERGY_J = 2.0


class LorawanDrlEnv(gym.Env):
    """Ambiente Gymnasium que interfaceia com a simulação ns-3 LoRaWAN."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_devices: int = 10,
        n_steps: int = 30,
        step_duration: float = 600.0,
        app_period: float = 60.0,
        radius: float = 5000.0,
        port: int = 5556,
        alpha: float = 1.0,
        beta: float = 0.3,
        seed: int = 1,
        ns3_dir: Optional[str] = None,
    ):
        super().__init__()
        self.n_devices = n_devices
        self.n_steps = n_steps
        self.step_duration = step_duration
        self.app_period = app_period
        self.radius = radius
        self.port = port
        self.alpha = alpha
        self.beta = beta
        self._ep_seed = seed
        self.ns3_dir = ns3_dir or _NS3_DIR_DEFAULT

        # Observação: 4 features por dispositivo
        obs_dim = 4 * n_devices
        self.observation_space = gym.spaces.Box(
            low=np.zeros(obs_dim, dtype=np.float32),
            high=np.ones(obs_dim, dtype=np.float32),
            dtype=np.float32,
        )

        # Ação: índice SF (0-5) e índice TxPower (0-4) por dispositivo
        self.action_space = gym.spaces.MultiDiscrete(
            [6] * n_devices + [5] * n_devices
        )

        self._server: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._proc: Optional[subprocess.Popen] = None
        self._buf = b""

    # ── Auxiliares internos ───────────────────────────────────────────────────

    def _start_server(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", self.port))
        s.listen(1)
        s.settimeout(120.0)
        self._server = s

    def _spawn_ns3(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

        cmd = [
            "./ns3",
            "run",
            "lorawan-drl-env",
            "--no-build",
            "--",
            f"--nDevices={self.n_devices}",
            f"--nSteps={self.n_steps}",
            f"--stepDuration={self.step_duration}",
            f"--appPeriod={self.app_period}",
            f"--radius={self.radius}",
            f"--port={self.port}",
            f"--seed={self._ep_seed}",
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.ns3_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _accept_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        conn, _ = self._server.accept()  # type: ignore[union-attr]
        conn.setblocking(True)
        self._conn = conn
        self._buf = b""

    def _recv_line(self) -> str:
        while b"\n" not in self._buf:
            chunk = self._conn.recv(4096)  # type: ignore[union-attr]
            if not chunk:
                raise ConnectionError("ns-3 fechou a conexão inesperadamente")
            self._buf += chunk
        idx = self._buf.index(b"\n")
        line = self._buf[:idx].decode("utf-8")
        self._buf = self._buf[idx + 1 :]
        return line

    def _send_action(self, sf_indices: np.ndarray, tp_indices: np.ndarray) -> None:
        tokens = [str(int(x)) for x in sf_indices] + [str(int(x)) for x in tp_indices]
        msg = " ".join(tokens) + "\n"
        self._conn.sendall(msg.encode("utf-8"))  # type: ignore[union-attr]

    def _parse_line(self, line: str):
        tokens = line.split()
        # Formato: step pdr_0..N energy_0..N sf_0..N tp_0..N done
        o = 1
        pdrs = np.array(tokens[o : o + self.n_devices], dtype=np.float32)
        o += self.n_devices
        energies = np.array(tokens[o : o + self.n_devices], dtype=np.float32)
        o += self.n_devices
        sfs = np.array(tokens[o : o + self.n_devices], dtype=np.float32)
        o += self.n_devices
        tps = np.array(tokens[o : o + self.n_devices], dtype=np.float32)
        o += self.n_devices
        done = int(tokens[o]) == 1
        return pdrs, energies, sfs, tps, done

    def _build_obs(
        self,
        pdrs: np.ndarray,
        energies: np.ndarray,
        sfs: np.ndarray,
        tps: np.ndarray,
    ) -> np.ndarray:
        sf_norm = (sfs - 7.0) / 5.0
        tp_norm = (tps - 2.0) / 12.0
        e_norm = np.clip(energies / MAX_ENERGY_J, 0.0, 1.0)
        return np.concatenate([sf_norm, tp_norm, pdrs, e_norm]).astype(np.float32)

    def _reward(self, pdrs: np.ndarray, energies: np.ndarray) -> float:
        mean_pdr = float(np.mean(pdrs))
        e_norm = float(np.sum(energies) / (self.n_devices * MAX_ENERGY_J))
        return self.alpha * mean_pdr - self.beta * e_norm

    # ── API Gymnasium ─────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._ep_seed = seed

        self._start_server()
        self._spawn_ns3()
        self._accept_conn()

        # Recebe estado inicial (passo 0): PDR=0, energia=0, SF/TP iniciais
        line = self._recv_line()
        pdrs, energies, sfs, tps, _ = self._parse_line(line)
        obs = self._build_obs(pdrs, energies, sfs, tps)
        return obs, {}

    def step(self, action):
        action = np.asarray(action, dtype=np.int32)
        sf_idx = action[: self.n_devices]
        tp_idx = action[self.n_devices :]

        # Envia ação para ns-3; ns-3 a aplica e simula o próximo passo
        self._send_action(sf_idx, tp_idx)

        # Recebe observação do passo resultante
        line = self._recv_line()
        pdrs, energies, sfs, tps, done = self._parse_line(line)
        obs = self._build_obs(pdrs, energies, sfs, tps)
        reward = self._reward(pdrs, energies)

        info = {
            "mean_pdr": float(np.mean(pdrs)),
            "pdr_per_device": pdrs.tolist(),
            "total_energy_j": float(np.sum(energies)),
            "energy_per_device_j": energies.tolist(),
        }
        return obs, reward, done, False, info

    def close(self) -> None:
        for obj in (self._conn, self._server):
            if obj is not None:
                try:
                    obj.close()
                except OSError:
                    pass
        self._conn = None
        self._server = None
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
