"""Permanent damage: how heat and load use up a motor's life.

Two standard engineering rules, both turned into "fraction of life used" that only goes up:

1. Insulation aging (Montsinger's rule, an approximation of Arrhenius kinetics). The varnish that
   insulates the windings has a rated life at a rated temperature, and that life halves for every
   `halving` degrees hotter (about 10 deg C for common insulation classes). Running 20 deg C hot burns
   life four times faster. When the fraction reaches 1 the winding is expected to fail.

2. Gearbox and bearing fatigue (the L10 / harmonic-drive catalogue life formula). Rated life is a
   number of output revolutions at rated torque; life scales with (rated torque / torque)^3, so
   doubling the load cuts life by 8. Damage adds up linearly over time (Miner's rule).

`strength(...)` optionally turns accumulated damage into a gradual loss of available torque, which is
how HAB-P1..P15 modelled aging (exp(-damage / 32000) in normalised units).
"""

from __future__ import annotations

from typing import NamedTuple

import math

from bodylayer._backend import ns


class InsulationAging(NamedTuple):
    life_rated: float          # seconds of life at t_rated
    t_rated: float = 155.0     # deg C (class F insulation is rated 20,000 h at 155 deg C)
    halving: float = 10.0      # deg C per halving of life


class GearLife(NamedTuple):
    revs_rated: float          # output revolutions of life at tau_rated
    tau_rated: float           # N m
    exponent: float = 3.0      # 3 for ball bearings and harmonic drives, 10/3 for roller bearings


def insulation_rate(temp, p: InsulationAging):
    """Fraction of insulation life used per second at this temperature."""
    return 2.0 ** ((temp - p.t_rated) / p.halving) / p.life_rated


def insulation_step(used, temp, dt, p: InsulationAging):
    return used + insulation_rate(temp, p) * dt


def gear_step(used, tau, qvel, dt, p: GearLife):
    """Miner's-rule damage over dt with torque tau (N m) and joint speed qvel (rad/s)."""
    revs = abs(qvel) * dt / (2.0 * math.pi)
    return used + revs * (abs(tau) / p.tau_rated) ** p.exponent / p.revs_rated


def strength(damage, k):
    """Fraction of nominal torque left after `damage` (k = 0 disables gradual loss)."""
    return ns(damage).exp(ns(damage).asarray(-k * damage))


# HAB-P1..P15: wear accumulated as the integral of 2^(7.5 T) with T normalised (0 = ambient, 1 = cutoff),
# and motors kept exp(-wear / 32000) of their strength. In this module's terms:
LEGACY_INSULATION = InsulationAging(life_rated=1.0, t_rated=0.0, halving=1.0 / 7.5)
LEGACY_STRENGTH_K = 1.0 / 32000.0
