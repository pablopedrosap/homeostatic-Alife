"""Body variants of MuJoCo Playground tasks, registered for `playground train rsl_rl`.

Variants of every task, so the effect of a body can be separated from the effect of feeling it:

    blind    motors heat, derate and wear; the policy is not told (today's standard robot, with a body)
    aware    as blind, and the policy observes its motor temperatures
    feeling  as aware, and the reward includes discomfort when a motor runs above a setpoint
             (the HAB "feelings" term: -sum max(0, T - setpoint) / (t_cutoff - setpoint))
    effort   as aware, and the reward includes the usual effort cost: -sum (tau / tau_peak)^2
    strain   as aware, and effort hurts only when the motor is hot:
             -sum gate(T) * (tau / tau_peak)^2, gate rising 0 -> 1 from the setpoint to the cutoff

"feeling" penalises a state (temperature) that changes over minutes; "effort" and "strain" penalise the
action that heats, at the moment it is taken, which a policy with a ~2-second discount horizon can learn.

    import bodylayer.integrations.playground as bp
    bp.register_all()            # adds e.g. "SO101PickCube-Body-aware" to Playground's registry

Training resets: body temperatures are randomised at each episode start (`random_temp_range`), so a
policy sees hot and cold motors within a short episode. Evaluation (`bodylayer.benchmark`) instead keeps
one body for a whole shift.
"""

from __future__ import annotations

from typing import Callable

import torch
from reaf.simulation.torch import flat_scene as config

from bodylayer.actuator import ActuatorParams
from bodylayer.integrations.reaf import with_body
from bodylayer.motors import STS3215_UNCALIBRATED

VARIANTS = ("blind", "aware", "feeling", "effort", "strain")
COST_VARIANTS = ("feeling", "effort", "strain")


def obs_temperature(features, temp_key: str, t_ambient: float, t_cutoff: float):
    """Motor temperatures scaled to 0 (ambient) .. 1 (cutoff)."""
    return (features[temp_key] - t_ambient) / (t_cutoff - t_ambient)


def reward_heat_discomfort(features, temp_key: str, setpoint: float, t_cutoff: float):
    T = features[temp_key]
    return -torch.clamp(T - setpoint, min=0.0).sum(dim=-1) / (t_cutoff - setpoint)


def reward_effort(features, effort_key: str):
    return -features[effort_key].sum(dim=-1)


def reward_strain(features, effort_key: str, temp_key: str, setpoint: float, t_cutoff: float):
    gate = torch.clamp((features[temp_key] - setpoint) / (t_cutoff - setpoint), 0.0, 1.0)
    return -(gate * features[effort_key]).sum(dim=-1)


def metric_max_temperature(features, temp_key: str):
    return features[temp_key].max(dim=-1).values


def metric_mean_effort(features, effort_key: str):
    return features[effort_key].mean(dim=-1)


def metric_derated_fraction(features, limit_key: str, tau_peak: float):
    return (features[limit_key] < 0.999 * tau_peak).float().mean(dim=-1)


def body_env(base_cfg_fn: Callable[..., config.Environment], variant: str, *, device: str = "robot",
             body: ActuatorParams = STS3215_UNCALIBRATED, n_motors: int = 6, cost_weight: float = 1.0,
             feeling_weight: float | None = None,
             setpoint: float | None = None, reset_mode: str = "random",
             random_temp_range: tuple[float, float] | None = None, **base_kwargs) -> config.Environment:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if feeling_weight is not None:                             # old name of cost_weight
        cost_weight = feeling_weight
    th = body.thermal
    if random_temp_range is None:
        random_temp_range = (th.t_ambient, th.t_cutoff - 0.25 * (th.t_cutoff - th.t_ambient))
    cfg = base_cfg_fn(**base_kwargs)
    with_body(cfg, device, body=body, reset_mode=reset_mode,
              random_temp_range=random_temp_range if reset_mode == "random" else None,
              body_measurements=["motor_temperature", "torque_limit", "life_left", "motor_effort"])
    temp_key, limit_key = f"{device}/motor_temperature", f"{device}/torque_limit"
    effort_key = f"{device}/motor_effort"
    metrics = cfg.task_layer.metrics
    metrics["max_motor_temperature"] = config.Metric(metric_max_temperature, temp_key=temp_key)
    metrics["derated_fraction"] = config.Metric(metric_derated_fraction, limit_key=limit_key,
                                                tau_peak=float(th.tau_peak))
    metrics["motor_effort"] = config.Metric(metric_mean_effort, effort_key=effort_key)
    if variant != "blind":
        term = config.Obs(obs_temperature, temp_key=temp_key, t_ambient=float(th.t_ambient),
                          t_cutoff=float(th.t_cutoff)).configure(output_shape=(n_motors,))
        for group in cfg.observation_adapter.values():
            if "joint_pos" in group.terms:                    # the proprioceptive groups (policy, critic)
                group.terms["motor_temperature"] = term
    sp = setpoint if setpoint is not None else th.t_derate - 0.5 * (th.t_derate - th.t_ambient)
    rewards = cfg.task_layer.rewards
    if variant == "feeling":
        rewards["heat_discomfort"] = config.Reward(
            reward_heat_discomfort, weight=cost_weight, temp_key=temp_key, setpoint=float(sp),
            t_cutoff=float(th.t_cutoff))
    elif variant == "effort":
        rewards["effort"] = config.Reward(reward_effort, weight=cost_weight, effort_key=effort_key)
    elif variant == "strain":
        rewards["strain"] = config.Reward(reward_strain, weight=cost_weight, effort_key=effort_key,
                                          temp_key=temp_key, setpoint=float(sp), t_cutoff=float(th.t_cutoff))
    return cfg


def register_all(body: ActuatorParams = STS3215_UNCALIBRATED) -> list[str]:
    """Register body variants of Playground's SO-101 pick-cube task. Returns the new env ids."""
    from mujoco_playground._src.rl import env_registry
    from mujoco_playground._src.rl.rsl_rl import env_rl_config
    from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101

    ids = []
    for v in VARIANTS:
        env_id = f"SO101PickCube-Body-{v}"
        if env_id in env_registry._REGISTRY:                  # noqa: SLF001 (idempotent registration)
            ids.append(env_id)
            continue

        def cfg_fn(_v=v, **kw):
            return body_env(so101.so101_pick_cube_env, _v, body=body, **kw)

        env_registry.register(env_id, env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(), env_cfg_fn=cfg_fn)
        ids.append(env_id)
    return ids
