"""Motor heating and torque derating.

A motor turns electrical power into torque, and loses part of it as heat in its copper windings.
That loss is I^2 * R, and current is proportional to torque, so heating grows with torque squared.
The heat leaks to the surroundings at a rate proportional to how much hotter than the air the motor is.
Together this is a first-order (one-node) thermal model:

    time_const * dT/dt = T_target(tau) - T
    T_target(tau)      = t_ambient + (t_max - t_ambient) * (tau / tau_cont)^2

Every parameter is something a datasheet gives or a bench test can measure:

    tau_peak    the most torque the motor can give (N m)
    tau_cont    the torque it can hold forever; holding it, the motor settles exactly at t_max
    time_const  how fast the temperature follows the load (s); thermal resistance x heat capacity
    t_ambient   air temperature (deg C)
    t_max       the temperature reached when holding tau_cont forever
    t_derate    above this, the driver lowers the allowed torque linearly...
    t_cutoff    ...down to zero at this temperature

All functions are pure array math. They take JAX arrays (and work under jit/vmap), PyTorch tensors (CPU or
GPU, e.g. MuJoCo Warp data) or NumPy arrays, and return the same kind.
"""

from __future__ import annotations

from typing import NamedTuple

import math

from bodylayer._backend import ns


class MotorThermal(NamedTuple):
    tau_peak: float
    tau_cont: float
    time_const: float
    t_ambient: float = 25.0
    t_max: float = 100.0
    t_derate: float = 80.0
    t_cutoff: float = 100.0


def target_temp(tau_sq, p: MotorThermal):
    """Temperature the motor would settle at if it kept this mean squared torque forever."""
    return p.t_ambient + (p.t_max - p.t_ambient) * tau_sq / p.tau_cont ** 2


def heat_step(temp, tau_sq, dt, p: MotorThermal):
    """Temperature after dt seconds at a mean squared torque tau_sq (N^2 m^2) over that interval.

    Exact solution of the linear ODE for a constant input over dt, so it is stable for any dt
    (forward Euler, used in HAB-P1..P15, blows up when dt > 2 * time_const).
    """
    target = target_temp(tau_sq, p)
    x = -dt / p.time_const
    decay = math.exp(x) if isinstance(x, (int, float)) else ns(x).exp(x)
    return target + (temp - target) * decay


def torque_limit(temp, p: MotorThermal):
    """Largest torque the driver allows at this temperature (N m)."""
    frac = ns(temp).clip(ns(temp).asarray((p.t_cutoff - temp) / (p.t_cutoff - p.t_derate)), 0.0, 1.0)
    return p.tau_peak * frac


# The normalised model used in HAB-P1..P15 is this model in disguise: temperature 0 = ambient,
# 1 = cutoff, dT/dt = 0.57 (tau/tau_peak)^2 - T/10. Matching terms gives a 10 s time constant and
# tau_cont = 1/sqrt(0.57 * 10) = 0.419 tau_peak.
LEGACY_NORMALISED = MotorThermal(tau_peak=1.0, tau_cont=1.0 / math.sqrt(5.7), time_const=10.0,
                                 t_ambient=0.0, t_max=1.0, t_derate=0.7, t_cutoff=1.0)
