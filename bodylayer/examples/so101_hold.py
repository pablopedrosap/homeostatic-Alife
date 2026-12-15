"""The SO-101 arm from MuJoCo Playground, holding its hover pose, with and without a body.

    python examples/so101_hold.py --minutes 3

Prints the motor temperatures over time. Uses the UNCALIBRATED STS3215 parameters until a bench fit exists.
"""

import argparse
import time

import torch
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101_task

from bodylayer.integrations.reaf import with_body
from bodylayer.motors import STS3215_UNCALIBRATED

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--nworld", type=int, default=1)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--impl", default="warp")
    a = ap.parse_args()
    cfg = so101_task.so101_pick_cube_env()
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = a.nworld, a.device, a.impl
    with_body(cfg, "robot", body=STS3215_UNCALIBRATED, body_measurements=["motor_temperature", "torque_limit"])
    env = so101_task.flat_scene.build_env(cfg) if hasattr(so101_task, "flat_scene") else None
    if env is None:
        from reaf.simulation.torch import flat_scene
        env = flat_scene.build_env(cfg)
    dev = next(d for d in env.device_layer.devices if d.name == "robot")
    env.reset()
    action_key = next(iter(env.action_spec())) if hasattr(env, "action_spec") else None
    print("action spec:", {k: v.shape for k, v in env.action_spec().items()} if action_key else "?")
    zero = {k: torch.zeros(tuple(v.shape), device=a.device) for k, v in env.action_spec().items()}
    dt = cfg.sim.control_timestep
    t0, steps = time.time(), int(a.minutes * 60 / dt)
    for k in range(steps):
        env.step(zero)
        if k % int(30 / dt) == 0 or k == steps - 1:
            T = dev.body.temp[0].tolist()
            print(f"t = {k * dt:6.0f} s   " + "  ".join(f"{j[:8]} {x:5.1f}C" for j, x in zip(JOINTS, T)), flush=True)
    print(f"wall time {time.time() - t0:.0f} s for {a.minutes} simulated minutes")


if __name__ == "__main__":
    main()
