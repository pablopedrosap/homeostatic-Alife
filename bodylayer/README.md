# bodylayer

**Motors that heat up, lose torque and wear out, for simulated robots.**

Simulated robots have motors that never get tired: a policy can hold a heavy load forever and pay
nothing for it. Real motors heat with the square of the torque, drivers derate them when hot, cut them
out at a limit, and heat permanently ages their windings. `bodylayer` adds that body to a simulator, in
parameters a datasheet or a bench test gives, and provides a **lifetime benchmark** that keeps one body
for a whole shift instead of a fresh one every episode.

Status: early (v0.0.1). The physics and the MuJoCo Playground integration are tested; the STS3215
parameters are **uncalibrated placeholders** until the servo bench fit is done.

## What is modelled

| Piece | Model | Parameters |
|---|---|---|
| Heating | first-order thermal model, `time_const · dT/dt = T_target(τ) − T`, `T_target = T_amb + (T_max − T_amb)(τ/τ_cont)²`, solved exactly per step | peak and continuous torque, thermal time constant, ambient and max temperature |
| Derating | allowed torque falls linearly from `t_derate` to zero at `t_cutoff` | two temperatures |
| Insulation aging | Montsinger's rule: life halves every ~10 °C | rated life at rated temperature |
| Gear / bearing fatigue | catalogue life ∝ (rated torque / torque)³ per revolution, Miner's rule | rated revolutions at rated torque |
| Gradual weakening (optional) | torque × exp(−k · damage) | k |

The same functions run on **JAX** (jit/vmap), **PyTorch** (CPU/GPU, MuJoCo Warp tensors) and **NumPy**.

## MuJoCo Playground (≥ 1.0)

`BodyActuatorDevice` is a drop-in replacement for Playground's `ActuatorDevice`. Every physics substep
it narrows each world's actuator `forcerange` to what that world's hot, worn motor can give (MuJoCo does
the clipping; controls are untouched), and advances temperature and wear from the force MuJoCo applied.

```python
from bodylayer.integrations.reaf import with_body
from bodylayer.motors import STS3215_UNCALIBRATED

cfg = so101_pick_cube_env()                      # any Playground env config
with_body(cfg, "robot", body=STS3215_UNCALIBRATED, body_measurements=["motor_temperature"])
```

Body variants of the SO-101 pick-cube task are registered for Playground's trainer:

```bash
pip install -e "bodylayer[playground]"
python -m bodylayer.train --env=SO101PickCube-Body-aware --logdir=runs/aware
python -m bodylayer.benchmark --env SO101PickCube-Body-aware --checkpoint runs/aware/model_599.pt --minutes 30
```

| Variant | The motors | The policy |
|---|---|---|
| `blind` | heat, derate, wear | is not told |
| `aware` | same | observes motor temperatures |
| `feeling` | same | observes them and is rewarded for keeping them below a setpoint |

GPU run on Kaggle: [`notebooks/so101_body_gpu.ipynb`](notebooks/so101_body_gpu.ipynb).

## Body sense (v0, simulation only)

`bodylayer.bodysense` learns to read a robot's hidden body from what it already reports. 800 simulated
SO-101 arms, each a different body (motor thermal constants ±25 % and 120–600 s, a weak motor in 35 % of
arms, a worn gearbox in 35 %, payload 0–250 g, half starting warm), each doing 10 minutes of random work.
Inputs are only what an STS3215 arm reports: position, speed, goal, a noisy load reading and, optionally,
the servo's lagging whole-degree board sensor. A GRU (with the nominal physics estimate as an input)
trained on 600 arms, tested on 200 unseen ones (`python -m bodylayer.bodysense.run`):

| Hidden state | Body sense | Reference |
|---|---|---|
| Winding temperature, with the board sensor | 1.6 °C error (2.4 °C above 50 °C) | sensor alone 1.6 °C (3.1 °C); nominal physics 3.5 °C (7.7 °C) |
| Winding temperature, no sensor | 5.5 °C (7.7 °C above 50 °C) | nominal physics 6.4 °C (12.3 °C) |
| Which motor is weak | AUC 0.96 | chance 0.5 |
| Which gearbox is worn | AUC 0.63 | chance 0.5 |
| Payload | 8 g error | 77 g (always guess the mean) |

Read with care: one development run, not pre-registered; test bodies come from the same random
distribution as training; no simple heuristic baseline yet for weak-motor detection; simulation only.
With the board sensor, the temperature estimate adds little over the sensor itself except when hot.

## Calibration with real servos

`tools/log_sts3215.py` records temperature, current and load from Feetech STS3215 servos (the SO-101's)
through the same bus driver as Playground; `tools/fit_sts3215.py` fits the thermal model by output-error
least squares (robust to the servo's 1 °C sensor). Neither has been run on hardware yet. First-day guide:
[`docs/so101_day1.md`](docs/so101_day1.md).

## Tests

```bash
pip install -e "bodylayer[dev,jax,playground]"
pytest bodylayer/tests
```

Includes a check that the legacy model of the HAB experiments in this repository is reproduced exactly,
an end-to-end test in Playground's simulator (a motor holding a weight heats until the arm sags; a robot
without a body never does), and the SO-101 task variants.

## Known issue upstream

Playground 1.1.0's manipulation tasks fail with mujoco/mujoco-warp 4.1.0 (`site_xmat is not a supported
field accessor`); the `playground` extra pins 4.0.0.
