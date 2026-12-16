"""MuJoCo Playground (>= 1.0) / reaf-sim integration: actuators that heat, derate and wear.

`BodyActuatorDevice` is a drop-in replacement for `reaf.simulation.torch.ActuatorDevice`. Swap it into
any Playground environment config (SO-101, YAM, Trossen, G1) and the motors get a body:

    cfg.device_layer.devices["robot"] = config.Component(
        BodyActuatorDevice, targets=robot_joints, home_ctrl=..., body=STS3215_UNCALIBRATED)

How it works, per physics substep:
  * Torque limit: before the physics step, each world's actuator `forcerange` is narrowed to what that
    world's hot, worn motor can give, so MuJoCo itself clips the force. Controls are left untouched
    (Playground tasks read `ctrl` back, e.g. for delta actions), and gains changed by domain
    randomisation keep working. Actuators must be force-limited in the MJCF (`forcerange`).
  * Body update (`on_substep`): the force MuJoCo actually applied and the joint speed advance each
    motor's temperature, insulation aging and gear wear.

Extra measurements (add the names to `body_measurements`): "motor_temperature", "torque_limit",
"life_left", "insulation_used", "gear_used", and "motor_effort" ((applied torque / peak torque)^2 at the
last physics substep, the quantity that heats a motor). They are batched over worlds, like every reaf
measurement.

Resets: by default the body PERSISTS across episode resets (`reset_mode="persist"`). An episode ending
does not cool a motor or undo its wear, and that is the point of a lifetime benchmark. Use "ambient" (cool
down, keep wear), "fresh" (new body) or "random" (random temperatures in `random_temp_range`, keep wear)
for training curricula.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import mujoco
import numpy as np  # noqa: F401
import torch
from dm_env import specs
from reaf.simulation.torch import ActuatorDevice

from bodylayer import actuator as A

BODY_MEASUREMENTS = ("motor_temperature", "torque_limit", "life_left", "insulation_used", "gear_used",
                     "motor_effort")


def _stack_params(params: A.ActuatorParams | Sequence[A.ActuatorParams], n: int, device, dtype) -> A.ActuatorParams:
    """One parameter set for all motors, or one per motor (stacked into per-motor tensors)."""
    if isinstance(params, A.ActuatorParams):
        return params
    if len(params) != n:
        raise ValueError(f"got {len(params)} parameter sets for {n} actuators")

    def stack(items):
        first = items[0]
        if first is None:
            if any(i is not None for i in items):
                raise ValueError("insulation/gear must be set for all motors or none")
            return None
        if isinstance(first, tuple):
            return type(first)(*(stack([getattr(i, f) for i in items]) for f in first._fields))
        return torch.tensor([float(i) for i in items], dtype=dtype, device=device)

    return stack(list(params))


class BodyActuatorDevice(ActuatorDevice):
    def __init__(self, name: str = "", xpu_device: str = "cuda:0", *, targets: list[str],
                 measurements: list[str] | None = None, home_ctrl=None,
                 body: A.ActuatorParams | Sequence[A.ActuatorParams],
                 body_measurements: Sequence[str] = ("motor_temperature",),
                 reset_mode: str = "persist", random_temp_range: tuple[float, float] | None = None,
                 limit_torque: bool = True):
        super().__init__(name, xpu_device, targets=targets, measurements=measurements, home_ctrl=home_ctrl)
        unknown = set(body_measurements) - set(BODY_MEASUREMENTS)
        if unknown:
            raise KeyError(f"unknown body measurements {sorted(unknown)}; options: {BODY_MEASUREMENTS}")
        if reset_mode not in ("persist", "ambient", "fresh", "random"):
            raise ValueError(reset_mode)
        if reset_mode == "random" and random_temp_range is None:
            raise ValueError("reset_mode='random' needs random_temp_range")
        self._body_cfg = body
        self._body_measurements = list(body_measurements)
        self._reset_mode = reset_mode
        self._random_temp_range = random_temp_range
        self._limit_torque = limit_torque
        self.body: A.ActuatorState | None = None
        self.params: A.ActuatorParams | None = None

    # ---- setup -----------------------------------------------------------------------------------
    def initialize(self, simulator) -> None:
        super().initialize(simulator)
        m = simulator.mj_model
        ids = [m.actuator(t).id for t in self._target_names]
        for i in ids:
            name = m.actuator(i).name
            if int(m.actuator_ctrlnum[i]) != 1 or int(m.actuator_outnum[i]) != 1:
                raise ValueError(f"actuator {name!r}: only scalar actuators are supported")
            if int(m.actuator_trntype[i]) not in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
                raise ValueError(f"actuator {name!r}: only joint transmissions are supported")
            if not bool(m.actuator_forcelimited[i]):
                raise ValueError(f"actuator {name!r} has no forcerange; set forcerange (the motor's peak) in the MJCF")
        dev, dtype = self._xpu_device, simulator.data.qpos.dtype      # float64 on the CPU backend
        self._bound = simulator.model.bind([simulator.mj_spec.actuator(t) for t in self._target_names])
        self._range0 = self._bound.forcerange.clone()                 # (nworld, n, 2): the healthy motor
        self._dt = float(m.opt.timestep)
        n = len(ids)
        self.params = _stack_params(self._body_cfg, n, dev, dtype)
        self._nworld = simulator.nworld
        self.body = A.init_like(torch.zeros((self._nworld, n), device=dev, dtype=dtype), self.params)
        self._effort = torch.zeros((self._nworld, n), device=dev, dtype=dtype)

    def _fresh(self, keep_wear: bool, temp=None) -> A.ActuatorState:
        new = A.init_like(torch.zeros_like(self.body.temp), self.params, temp=temp)
        if keep_wear:
            new = new._replace(insulation_used=self.body.insulation_used, gear_used=self.body.gear_used)
        return new

    def reset(self, simulator, env_mask: torch.Tensor | None = None) -> None:
        super().reset(simulator, env_mask)
        if self._reset_mode == "persist":
            return
        if self._reset_mode == "random":
            lo, hi = self._random_temp_range
            temp = lo + (hi - lo) * torch.rand_like(self.body.temp)
            new = self._fresh(True, temp)
        else:
            new = self._fresh(self._reset_mode == "ambient")
        if env_mask is None:
            self.body = new
        else:
            m = env_mask.reshape(-1, 1)
            self.body = A.ActuatorState(*(torch.where(m, a, b) for a, b in zip(new, self.body)))

    def reset_body(self, env_mask: torch.Tensor | None = None) -> None:
        """Give the selected worlds a brand-new body (e.g. a new robot at the start of a lifetime)."""
        new = self._fresh(False)
        if env_mask is None:
            self.body = new
        else:
            m = env_mask.reshape(-1, 1)
            self.body = A.ActuatorState(*(torch.where(m, a, b) for a, b in zip(new, self.body)))

    # ---- per substep -----------------------------------------------------------------------------
    def set_substep_commands(self, simulator, consumed_substep_commands: Mapping[str, torch.Tensor]) -> None:
        super().set_substep_commands(simulator, consumed_substep_commands)
        if self._limit_torque:
            lim = A.torque_limit(self.body, self.params).to(self._range0.dtype)
            lo = torch.maximum(self._range0[..., 0], -lim)
            hi = torch.minimum(self._range0[..., 1], lim)
            self._bound.set("forcerange", torch.stack([lo, hi], dim=-1))

    def on_substep(self, simulator) -> None:
        super().on_substep(simulator)
        force = simulator.data.actuator_force[:, self._out_ids]
        qd = simulator.data.qvel[:, self._joint_qvel_ids]
        self.body = A.update(self.body, force, qd, self._dt, self.params)
        self._effort = (force.to(self._effort.dtype) / self.params.thermal.tau_peak) ** 2

    # ---- measurements ----------------------------------------------------------------------------
    def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
        out = dict(super().substep_measurements_spec())
        n = int(self._ctrl_ids.numel())
        for k in self._body_measurements:
            out[f"{self._name}/{k}"] = specs.Array(shape=(n,), dtype=np.float32)
        return out

    def get_measurements(self, simulator) -> Mapping[str, torch.Tensor]:
        out = dict(super().get_measurements(simulator))
        get = {"motor_temperature": lambda: self.body.temp,
               "torque_limit": lambda: A.torque_limit(self.body, self.params),
               "life_left": lambda: A.life_left(self.body),
               "insulation_used": lambda: self.body.insulation_used,
               "gear_used": lambda: self.body.gear_used,
               "motor_effort": lambda: self._effort}
        for k in self._body_measurements:
            out[f"{self._name}/{k}"] = get[k]()
        return out


def with_body(cfg, device: str = "robot", *, body, **options):
    """Give an existing Playground environment config's actuators a body, in place. Returns cfg.

        cfg = so101_pick_cube_env()
        with_body(cfg, "robot", body=STS3215_UNCALIBRATED, body_measurements=["motor_temperature"])
    """
    comp = cfg.device_layer.devices[device]
    if not issubclass(comp.component_type, ActuatorDevice):
        raise TypeError(f"device {device!r} is a {comp.component_type.__name__}, not an ActuatorDevice")
    comp.component_type = BodyActuatorDevice
    comp.runtime_params = {**comp.runtime_params, "body": body, **options}
    return cfg
