"""End-to-end test in MuJoCo Playground's simulator (reaf-sim, CPU backend)."""

import mujoco
import pytest
import torch

reaf = pytest.importorskip("reaf.simulation.torch")
from reaf.simulation.torch import flat_scene  # noqa: E402

from bodylayer.actuator import ActuatorParams  # noqa: E402
from bodylayer.integrations.reaf import BodyActuatorDevice  # noqa: E402
from bodylayer.thermal import MotorThermal  # noqa: E402
from bodylayer.wear import InsulationAging  # noqa: E402

# One link, 0.3 m, 1.36 kg at its tip: holding it level takes about 4 N m.
ARM_XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.05"/>
      <geom type="sphere" pos="0.3 0 0" size="0.04" mass="1.36"/>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder" joint="shoulder" kp="80" kv="4" forcerange="-6 6" forcelimited="true"/>
  </actuator>
</mujoco>
"""

# A fast motor (time constant 4 s) so a test second is a long stretch of motor life.
BODY = ActuatorParams(thermal=MotorThermal(tau_peak=6.0, tau_cont=3.5, time_const=4.0, t_ambient=25.0,
                                           t_max=70.0, t_derate=60.0, t_cutoff=70.0),
                      insulation=InsulationAging(life_rated=3600.0, t_rated=60.0))


def make_env(limit_torque=True, reset_mode="persist", nworld=1):
    cfg = flat_scene.Environment(
        base_scene=mujoco.MjSpec.from_string(ARM_XML),
        sim=flat_scene.Sim(nworld=nworld, xpu_device="cpu", impl="cpp", simulation_timestep=0.005,
                           control_timestep=0.02),
        device_layer=flat_scene.DeviceLayer(devices={
            "arm": flat_scene.Component(BodyActuatorDevice, targets=["shoulder"], measurements=["joint_pos"],
                                        body=BODY, limit_torque=limit_torque, reset_mode=reset_mode,
                                        body_measurements=["motor_temperature", "torque_limit", "life_left"]),
        }),
        observation_adapter={
            "arm/joint_pos": flat_scene.ObsGroup(terms={"q": flat_scene.Obs("arm/joint_pos").configure(output_shape=(1,))}),
            "arm/motor_temperature": flat_scene.ObsGroup(
                terms={"T": flat_scene.Obs("arm/motor_temperature").configure(output_shape=(1,))}),
            "arm/torque_limit": flat_scene.ObsGroup(
                terms={"L": flat_scene.Obs("arm/torque_limit").configure(output_shape=(1,))}),
        },
    )
    return flat_scene.build_env(cfg)


def hold_level(env, seconds):
    ts = None
    for _ in range(int(seconds / 0.02)):
        ts = env.step({"arm/ctrl": torch.zeros((env.nworld, 1))})
    return ts


def obs(ts, key):
    return ts.observation[key].reshape(-1)


def test_holding_a_weight_heats_the_motor_until_the_arm_sags():
    env = make_env()
    env.reset()
    ts = hold_level(env, 2.0)
    assert abs(float(obs(ts, "arm/joint_pos")[0])) < 0.1                # held level while cool
    ts = hold_level(env, 25.0)
    T = float(obs(ts, "arm/motor_temperature")[0])
    assert T > 60.0                                                      # heated into derating
    assert float(obs(ts, "arm/torque_limit")[0]) < 4.0                   # lost torque
    assert float(obs(ts, "arm/joint_pos")[0]) > 0.3                      # and the arm sagged


def test_a_robot_without_a_body_never_sags():
    env = make_env(limit_torque=False)
    env.reset()
    ts = hold_level(env, 27.0)
    assert abs(float(obs(ts, "arm/joint_pos")[0])) < 0.1
    assert float(obs(ts, "arm/motor_temperature")[0]) > 70.0            # it still runs hot


def test_episode_reset_does_not_cool_the_body():
    env = make_env(reset_mode="persist")
    env.reset()
    hot = float(obs(hold_level(env, 10.0), "arm/motor_temperature")[0])
    env.reset()
    after = float(obs(env.step({"arm/ctrl": torch.zeros((env.nworld, 1))}), "arm/motor_temperature")[0])
    assert after > hot - 2.0


def test_ambient_reset_cools_but_keeps_wear():
    env = make_env(reset_mode="ambient")
    env.reset()
    hold_level(env, 10.0)
    env.reset()
    ts = env.step({"arm/ctrl": torch.zeros((env.nworld, 1))})
    assert float(obs(ts, "arm/motor_temperature")[0]) < 35.0
    dev = next(d for d in env.device_layer.devices if d.name == "arm")
    assert float(dev.body.insulation_used[0, 0]) > 0.0
