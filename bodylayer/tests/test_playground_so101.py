"""The body variants of Playground's SO-101 pick-cube task build and step (MuJoCo Warp on CPU; ~20 s)."""

import pytest
import torch

pytest.importorskip("mujoco_playground")
from reaf.simulation.torch import flat_scene  # noqa: E402

import bodylayer.integrations.playground as bp  # noqa: E402
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101  # noqa: E402


def build(variant):
    cfg = bp.body_env(so101.so101_pick_cube_env, variant)
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = 2, "cpu", "warp"
    return cfg, flat_scene.build_env(cfg)


def test_variants_add_the_right_terms():
    for v in bp.VARIANTS:
        cfg = bp.body_env(so101.so101_pick_cube_env, v)
        sees = "motor_temperature" in cfg.observation_adapter["policy"].terms
        assert sees == (v != "blind")
        assert ("heat_discomfort" in cfg.task_layer.rewards) == (v == "feeling")


def test_feeling_variant_steps_and_reports_body():
    cfg, env = build("feeling")
    ts = env.reset()
    assert ts.observation["policy"].shape[-1] == 30             # 24 task observations + 6 temperatures
    dev = next(d for d in env.device_layer.devices if d.name == "robot")
    lo, hi = dev._random_temp_range
    assert bool(((dev.body.temp >= lo) & (dev.body.temp <= hi)).all())   # training resets randomise heat
    for _ in range(10):
        ts = env.step({k: torch.zeros(tuple(s.shape)) for k, s in env.action_spec().items()})
    assert bool(torch.isfinite(dev.body.temp).all())


def test_registration_is_idempotent():
    assert bp.register_all() == bp.register_all()
