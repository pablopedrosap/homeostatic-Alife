"""Body-sense model: a recurrent network that reads a robot's own reports and infers its hidden body.

Inputs per motor, at 2 Hz: position, speed, commanded goal, tracking error, load and RMS load (torque
estimates), the board temperature sensor (masked out when unavailable), and a bank of slow filters of the
squared load (time constants 10 s to 1000 s), which give the network the long memory heat needs, and the
nominal physics estimate of each winding temperature, so the network learns corrections to physics.
Outputs: winding temperature, strength (torque left), extra gearbox friction, payload.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from bodylayer.bodysense.simdata import NOMINAL, REC_DT

EMA_TAUS = (10.0, 30.0, 100.0, 300.0, 1000.0)
T_REF, T_SCALE, F_SCALE, P_SCALE = 25.0, 45.0, 0.3, 0.25


def features(obs: dict, sensor_mask: np.ndarray) -> np.ndarray:
    """obs arrays (B, T, 6) -> features (B, T, 6 * 13 + 1). sensor_mask (B,) is 1 if the sensor is read."""
    B, T, N = obs["q"].shape
    sq = obs["load_rms"] ** 2
    emas = []
    for tau in EMA_TAUS:
        a = 1.0 - np.exp(-REC_DT / tau)
        e, out = np.zeros((B, N)), np.empty((B, T, N))
        for t in range(T):
            e = e + a * (sq[:, t] - e)
            out[:, t] = e
        emas.append(out)
    m = sensor_mask[:, None, None]
    phys = (physics_observer(obs, sensor_mask) - T_REF) / T_SCALE   # nominal physics; the net learns corrections
    per_motor = [phys, obs["q"], 0.2 * obs["qd"], obs["goal"], 5.0 * (obs["goal"] - obs["q"]), obs["load"], obs["load_rms"],
                 m * (obs["sensor_temp"] - T_REF) / T_SCALE] + [10.0 * e for e in emas]
    x = np.concatenate(per_motor, axis=-1)
    flag = np.broadcast_to(m[..., :1], (B, T, 1))
    return np.concatenate([x, flag], axis=-1).astype(np.float32)


def targets(truth: dict) -> np.ndarray:
    return np.concatenate([(truth["temp"] - T_REF) / T_SCALE, truth["strength"], truth["friction"] / F_SCALE,
                           truth["payload"] / P_SCALE], axis=-1).astype(np.float32)


def decode(y: np.ndarray) -> dict:
    return {"temp": y[..., 0:6] * T_SCALE + T_REF, "strength": y[..., 6:12], "friction": y[..., 12:18] * F_SCALE,
            "payload": y[..., 18:19] * P_SCALE}


class BodySense(nn.Module):
    def __init__(self, n_in: int, hidden: int = 128, layers: int = 2, n_out: int = 19):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        h, _ = self.gru((x - self.mu) / self.sd)
        return self.head(h)


def physics_observer(obs: dict, sensor_mask: np.ndarray) -> np.ndarray:
    """Baseline: the nominal thermal model run on the measured load, started from the sensor (or 25 C)."""
    from bodylayer.thermal import heat_step
    B, T, N = obs["q"].shape
    out = np.empty((B, T, N))
    temp = np.where(sensor_mask[:, None] > 0, obs["sensor_temp"][:, 0], T_REF)
    tau_sq = (obs["load_rms"] * NOMINAL.tau_peak) ** 2
    for t in range(T):
        temp = heat_step(temp, tau_sq[:, t], REC_DT, NOMINAL._replace(t_ambient=T_REF))
        out[:, t] = temp
    return out
