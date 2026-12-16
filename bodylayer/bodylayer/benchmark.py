"""Lifetime benchmark: how much useful work a policy gets out of one body over a long shift.

Standard RL evaluation resets the robot every episode; a real robot does not cool down or heal between
tasks. Here every world keeps ONE body for the whole shift (reset_mode="persist"): episodes end and the
task resets, but motor temperature and wear carry over. A policy that works its motors into derating
pays for it in later episodes.

    python -m bodylayer.benchmark --env SO101PickCube-Body-aware --checkpoint runs/aware/model_499.pt \
        --minutes 30 --nworld 256 --out shift_aware.json

Score: task reward per world over the shift, with any cost term (feeling, effort, strain) weighted 0 so
that all variants are scored on the same task reward. Body: hottest motor, time spent derated, insulation life used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from bodylayer import actuator as A


def run_shift(env_id: str, checkpoint: str | None, minutes: float, nworld: int, device: str, seed: int = 0):
    import bodylayer.integrations.playground as bp
    from mujoco_playground._src.rl import env_registry
    from mujoco_playground._src.rl.rsl_rl import checkpoint as ckpt
    from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
    from rsl_rl import runners

    bp.register_all()
    torch.manual_seed(seed)
    entry = env_registry.get(env_id)
    cfg = entry.runner_cfg
    cfg.nworld = nworld
    overrides = {"reset_mode": "persist"}
    if env_id.split("-")[-1] in bp.COST_VARIANTS:
        overrides["cost_weight"] = 0.0                         # score everyone on the task reward only
    raw = entry.env_builder(nworld=nworld, device=device, **overrides)
    env = vecenv_wrapper.RslRlVecEnvWrapper(raw, clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
    if checkpoint is None:
        policy = lambda obs: torch.zeros((nworld, env.num_actions), device=device)  # noqa: E731
    else:
        runner = runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device=device)
        runner.load(ckpt.read_checkpoint(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
    body_dev = next(d for d in raw.device_layer.devices if d.name == "robot")
    tau_peak = float(np.max(np.asarray(torch.as_tensor(body_dev.params.thermal.tau_peak).cpu())))

    dt = raw.device_layer.control_timestep
    steps = int(minutes * 60.0 / dt)
    score = torch.zeros(nworld, device=device)
    derated = torch.zeros(nworld, device=device)
    hottest = torch.zeros(nworld, device=device)
    episodes = torch.zeros(nworld, device=device)
    effort = torch.zeros(nworld, device=device)
    obs = env.get_observations()
    t0 = time.time()
    with torch.inference_mode():
        for _ in range(steps):
            obs, rew, dones, _ = env.step(policy(obs))
            score += rew.reshape(-1)
            episodes += dones.reshape(-1).float()
            lim = A.torque_limit(body_dev.body, body_dev.params)
            derated += (lim < 0.999 * tau_peak).float().mean(dim=-1).to(derated.dtype) * dt
            effort += body_dev._effort.mean(dim=-1).to(effort.dtype) / steps   # noqa: SLF001
            hottest = torch.maximum(hottest, body_dev.body.temp.max(dim=-1).values.to(hottest.dtype))
    b = body_dev.body
    per_world = {
        "task_reward": score.cpu().tolist(),
        "episodes": episodes.cpu().tolist(),
        "hottest_motor_c": hottest.cpu().tolist(),
        "derated_motor_seconds": derated.cpu().tolist(),
        "insulation_used": b.insulation_used.sum(dim=-1).cpu().tolist(),
        "mean_effort": effort.cpu().tolist(),
        "final_temperature_c": b.temp.cpu().tolist(),
    }
    summary = {k: float(np.mean(v)) for k, v in per_world.items() if k != "final_temperature_c"}
    return {"env": env_id, "checkpoint": checkpoint, "minutes": minutes, "nworld": nworld, "seed": seed,
            "wall_seconds": time.time() - t0, "summary": summary, "per_world": per_world}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--checkpoint", default=None, help="RSL-RL checkpoint; omit for a do-nothing policy")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run_shift(a.env, a.checkpoint, a.minutes, a.nworld, a.device, a.seed)
    print(json.dumps(res["summary"], indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
