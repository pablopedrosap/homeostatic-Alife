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
| `feeling` | same | observes them and is penalised for temperature above a setpoint |
| `effort` | same | observes them and pays the usual effort cost, Σ(τ/τ_peak)² |
| `strain` | same | observes them and pays the effort cost only when a motor is hot (0 at 45 °C, full at cutoff) |

### First GPU run (v0, engineering run, not pre-registered)

[`notebooks/so101_body_gpu.ipynb`](notebooks/so101_body_gpu.ipynb) on a Kaggle T4. It trained
`blind`, `aware` and `feeling` with 3 seeds each (4096 worlds, 600 iterations). Each policy then ran a
30-minute shift in 256 worlds, one body per world. Results are in
[`results/so101_gpu/`](results/so101_gpu/).

| | Task reward (30 min) | Hottest motor | Time derated |
|---|---|---|---|
| `blind` (3 seeds) | 15,727 | 68.3 °C | 97 % |
| `aware` | 15,166 | 68.3 °C | 97 % |
| `feeling` | 14,935 | 68.3 °C | 96 % |
| zero action | 204 | 33.2 °C | 0 % |

- **Every policy solved the task** (98–100 % success in training), and every motor of every policy
  settled at 68.3 °C. That is the model's steady state for a motor asking for more torque than it may
  give.
- **On a CPU check, one policy saturated torque 46–100 % of the time on every joint** (the gripper
  99.8 %). Playground's SO-101 servos are very stiff (about 250 N·m/rad), so 0.7° of tracking error
  already means full torque.
- **A penalty on temperature (`feeling`) barely changed this.** PPO's discount looks about 2 s ahead,
  and a motor heats over minutes.

[BL-1](../docs/prereg/BL1_so101_cost_signals.md) (pre-registered) tests penalties on the action that
heats instead: `effort` and `strain`.

Caveat: the STS3215 constants are placeholders, so these temperatures are not predictions for a real
arm.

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
| Which motor is weak | AUC 0.96 | chance 0.5; best one-line rule (peak load) 0.74 |
| Which gearbox is worn | AUC 0.63 | chance 0.5; one-line rule (load pushing with the motion) **0.70** |
| Payload | 8 g error | 77 g (always guess the mean) |

Read with care: one development run, not pre-registered; test bodies come from the same random
distribution as training; simulation only. With the board sensor, the temperature estimate adds little
over the sensor itself except when hot. The rules (`python -m bodylayer.bodysense.baselines`) show:
- **Weak motors:** the network is clearly better than a simple rule (0.96 vs 0.74).
- **Worn gearboxes:** the network is worse than a simple rule (0.63 vs 0.70). The friction rule's sign
  was corrected after its first result (0.30), so its 0.70 is post hoc.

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
