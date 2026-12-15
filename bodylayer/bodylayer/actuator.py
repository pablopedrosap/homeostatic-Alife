"""One actuator = heat + derating + damage, as a single state you carry through a simulation.

    p = ActuatorParams(thermal=MotorThermal(...), insulation=InsulationAging(...), gear=GearLife(...))
    s = init_state(12, p)
    tau_max = torque_limit(s, p)                       # clip your commanded torque with this
    s = update(s, tau_applied, qvel, dt, p)            # after the physics step

Everything is a pure function of arrays (JAX, PyTorch or NumPy), so it batches with vmap and runs inside
jit/scan on GPU, or on MuJoCo Warp's torch tensors.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

from bodylayer._backend import ns

from bodylayer import thermal as th
from bodylayer import wear as wr


class ActuatorParams(NamedTuple):
    thermal: th.MotorThermal
    insulation: Optional[wr.InsulationAging] = None
    gear: Optional[wr.GearLife] = None
    strength_k: float = 0.0          # gradual torque loss per unit insulation damage (0 = none)


class ActuatorState(NamedTuple):
    temp: object                     # deg C (array of the caller's backend)
    insulation_used: object          # fraction of insulation life used
    gear_used: object                # fraction of gearbox life used


def init_state(n: int, p: ActuatorParams, temp=None) -> ActuatorState:
    """A fresh JAX state for n motors (use init_like for PyTorch or NumPy)."""
    import jax.numpy as jnp
    t = jnp.full((n,), p.thermal.t_ambient) if temp is None else jnp.broadcast_to(jnp.asarray(temp, jnp.float32), (n,))
    return ActuatorState(temp=t, insulation_used=jnp.zeros(n), gear_used=jnp.zeros(n))


def init_like(x, p: ActuatorParams, temp=None) -> ActuatorState:
    """A fresh state shaped like x (any backend, e.g. a (nworld, nmotor) torch tensor on GPU)."""
    zero = x * 0.0
    return ActuatorState(temp=zero + (p.thermal.t_ambient if temp is None else temp), insulation_used=zero + 0.0,
                         gear_used=zero + 0.0)


def strength(s: ActuatorState, p: ActuatorParams):
    return wr.strength(s.insulation_used, p.strength_k)


def torque_limit(s: ActuatorState, p: ActuatorParams):
    """Torque the driver allows now: peak, derated by temperature, reduced by accumulated damage."""
    return th.torque_limit(s.temp, p.thermal) * strength(s, p)


def update(s: ActuatorState, tau, qvel, dt, p: ActuatorParams, tau_sq=None) -> ActuatorState:
    """Advance by dt with applied torque tau and joint speed qvel (taken as constant over dt).

    Pass tau_sq (mean of tau^2 over dt) if you averaged over physics substeps; heating uses it.
    """
    tau_sq = tau ** 2 if tau_sq is None else tau_sq
    temp = th.heat_step(s.temp, tau_sq, dt, p.thermal)
    ins = s.insulation_used if p.insulation is None else wr.insulation_step(s.insulation_used, temp, dt, p.insulation)
    gear = s.gear_used if p.gear is None else wr.gear_step(s.gear_used, tau, qvel, dt, p.gear)
    return ActuatorState(temp=temp, insulation_used=ins, gear_used=gear)


def life_left(s: ActuatorState):
    """1 - the most-used life fraction of each actuator (<= 0 means expected failure)."""
    return 1.0 - ns(s.temp).maximum(s.insulation_used, s.gear_used)


LEGACY_PARAMS = ActuatorParams(thermal=th.LEGACY_NORMALISED, insulation=wr.LEGACY_INSULATION,
                               strength_k=wr.LEGACY_STRENGTH_K)
