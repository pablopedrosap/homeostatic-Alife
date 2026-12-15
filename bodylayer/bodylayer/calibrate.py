"""Fit the thermal model to a measured temperature log.

With a fixed sample period dt the model is

    T[k+1] = a * T[k] + b * tau_sq[k] + c
    a = exp(-dt / time_const)
    b = (1 - a) * (t_max - t_ambient) / tau_cont^2
    c = (1 - a) * t_ambient

`fit` recovers time_const, t_ambient and the heating gain g = (t_max - t_ambient) / tau_cont^2. With the t_max you choose (or the datasheet's), this
gives tau_cont. Torque can be replaced by current (heating is I^2 R either way); then tau_cont comes out
in the current's units, and you convert with the motor's torque constant.

Note: hobby servos report the temperature of a sensor on the driver board, not of the winding, so the
fitted model describes the sensor. That is what the servo's own protection reacts to.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from bodylayer.thermal import MotorThermal


class Fit(NamedTuple):
    time_const: float
    t_ambient: float
    gain: float          # deg C per (unit of torque)^2 at steady state
    rmse: float          # one-step-ahead prediction error, deg C
    sim_rmse: float      # error of a free-running simulation from T[0], deg C


def resample(t, values, dt):
    """Linear interpolation of an irregular log onto a regular grid of period dt."""
    t = np.asarray(t, float)
    grid = np.arange(t[0], t[-1], dt)
    return grid, [np.interp(grid, t, np.asarray(v, float)) for v in values]


def _basis(a, tau_sq):
    """For each pole a (array), responses to: initial temperature, tau_sq input, and a constant input."""
    n = len(tau_sq)
    u0, u1, u2 = (np.empty((n, len(a))) for _ in range(3))
    u0[0], u1[0], u2[0] = 1.0, 0.0, 0.0
    for k in range(n - 1):
        u0[k + 1] = a * u0[k]
        u1[k + 1] = a * u1[k] + tau_sq[k]
        u2[k + 1] = a * u2[k] + 1.0
    return u0, u1, u2


def _solve(a, temp, tau_sq):
    u0, u1, u2 = _basis(np.array([a]), tau_sq)
    X = np.stack([u0[:, 0], u1[:, 0], u2[:, 0]], axis=1)
    coef, *_ = np.linalg.lstsq(X, temp, rcond=None)
    return coef, X @ coef


def fit(temp, tau, dt) -> Fit:
    """Output-error fit: pick the time constant whose free-running simulation best matches the whole log.

    For a fixed time constant the simulation is linear in (T[0], b, c), so only one number is searched.
    Unlike a one-step regression, this is not biased by sensor noise or by integer temperature readings.
    """
    temp, tau_sq = np.asarray(temp, float), np.asarray(tau, float) ** 2
    duration = dt * (len(temp) - 1)
    grid = np.geomspace(2 * dt, 5 * duration, 120)
    sse = [np.sum((_solve(np.exp(-dt / tc), temp, tau_sq)[1] - temp) ** 2) for tc in grid]
    i = int(np.argmin(sse))
    lo, hi = np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, len(grid) - 1)])
    f = lambda x: np.sum((_solve(np.exp(-dt / np.exp(x)), temp, tau_sq)[1] - temp) ** 2)
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):                                   # golden-section refinement in log(time_const)
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(x1) < f(x2):
            hi = x2
        else:
            lo = x1
    time_const = float(np.exp((lo + hi) / 2))
    a = np.exp(-dt / time_const)
    (t0, b, c), sim = _solve(a, temp, tau_sq)
    if time_const >= 4.9 * duration:
        raise ValueError("log too short to see the motor settle; record at least ~3 time constants")
    one_step = a * temp[:-1] + b * tau_sq[:-1] + c
    return Fit(time_const, float(c / (1 - a)), float(b / (1 - a)),
               float(np.sqrt(np.mean((one_step - temp[1:]) ** 2))), float(np.sqrt(np.mean((sim - temp) ** 2))))


def to_params(f: Fit, tau_peak: float, t_max: float, t_derate: float, t_cutoff: float) -> MotorThermal:
    tau_cont = float(np.sqrt((t_max - f.t_ambient) / f.gain))
    return MotorThermal(tau_peak=tau_peak, tau_cont=tau_cont, time_const=f.time_const, t_ambient=f.t_ambient,
                        t_max=t_max, t_derate=t_derate, t_cutoff=t_cutoff)
