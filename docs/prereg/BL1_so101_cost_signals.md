# Pre-registration — BL-1: which cost signal lets a robot policy keep its motors cool?

*Written 2026-12-16, before any BL-1 data. Frozen at git tag `bl1-prereg`. Code: `bodylayer/`
(variants in `bodylayer/integrations/playground.py`, scoring in `bodylayer/benchmark.py`), notebooks
`bodylayer/notebooks/bl1_part_a.ipynb` and `bl1_part_b.ipynb`, analyzer `bodylayer/tools/analyze_bl1.py`,
all committed with this file.*

## Why

The v0 engineering run (not pre-registered; `bodylayer/results/so101_gpu/`) trained MuJoCo Playground's
SO-101 pick-cube task with the `bodylayer` motor model (STS3215, uncalibrated placeholder constants).
All 9 policies (blind, aware, feeling × 3 seeds) solved the task (98–100 % success). In a 30-minute
shift, every motor of every policy settled at 68.3 °C: the derating model's steady state for a motor
that demands more torque than it may give. Motors were derated for 97 % of the shift. A 40-second CPU
check of one policy showed torque saturation 46–100 % of the time on every joint (gripper 99.8 %).
The "feeling" variant (a penalty on temperature above 45 °C) changed almost nothing.

Our explanation, from the numbers rather than tested: PPO's discount (γ = 0.99 at 50 Hz) looks about
2 s ahead, while a motor's temperature moves over minutes (time constant 300 s). A penalty on
temperature, a slow state, gives the policy almost no signal about which action caused the heat. A
penalty on the action that heats (torque²), given at the moment it happens, does. "Strain" is that
penalty, but felt only when the motor is already hot: effort is free when cool and hurts near the
cutoff, like fatigue. BL-1 tests whether strain keeps motors cool without losing the task, and whether
it keeps more of the task than the standard always-on effort penalty.

## Design

- **Task and body:** Playground 1.1.0 `SO101PickCube` (MuJoCo Warp), `STS3215_UNCALIBRATED`
  (τ_peak 2.94 N·m, τ_cont 1.0 N·m, time constant 300 s, derating 65 → 70 °C).
- **Training (identical across arms, as in v0):** Playground's RSL-RL PPO defaults for this task,
  4096 worlds, 600 iterations, body temperatures randomised at each episode start (25–58.75 °C).
- **Four arms**, all of which observe their motor temperatures:
  - `aware`: no cost term.
  - `feeling`: −Σ max(0, T − 45 °C) / 25 °C (the v0 term).
  - `effort`: −Σ (τ / τ_peak)².
  - `strain`: −Σ gate(T) · (τ / τ_peak)², with gate rising linearly from 0 at 45 °C to 1 at 70 °C.

  τ is the torque MuJoCo applied at the last physics substep. Every cost has weight 1.0, so each has
  the same maximum per-step magnitude (6, one per motor). This weighting rule is fixed here and not
  tuned.
- **Seeds:** 0–4 per arm, 20 training runs, split across two Kaggle notebooks (part A: seeds 0–2,
  part B: seeds 3–4). Runs go seed by seed, so an early stop leaves the arms balanced.
- **Lifetime shift (scoring):** each final policy runs a 20-minute shift in 256 worlds. Each world
  keeps one body throughout: no cooling between episodes, cost terms weighted 0. The shift seed is the
  training seed. The unit of analysis is the seed, scored as the mean over its 256 worlds. A zero-action
  reference shift runs once (part A).

## Gate

- **INCOMPLETE** if any arm has fewer than 4 seeds. The missing seeds are then rerun with the same code
  and tag.
- **VOID** if the `aware` arm's mean task reward over the shift is below **8,000**. That is about 80 %
  of v0's aware reward, scaled from 30 to 20 minutes, and means the policies did not learn the task.

## Endpoints

All tests are exact permutation tests over seeds (5 vs 5), with Holm correction over E1–E3 and
α = 0.05.

- **E1, cooler:** `strain` has fewer derated motor-seconds than `aware` (two-sided; direction
  predicted).
- **E2, keeps the work:** `strain` task reward is above 95 % of `aware`'s. This is a non-inferiority
  test: strain vs 0.95 × aware, one-sided "greater".
- **E3, pay only when hot:** `strain` task reward is higher than `effort`'s (two-sided; direction
  predicted).

**Verdict:**
- **PASS** iff E1 and E2 are confirmed.
- **PASS (strong)** iff E3 is also confirmed.
- **FAIL** otherwise.
- **VOID** or **INCOMPLETE** as defined in the gate.

**Secondary, descriptive only (no tests):**
- `feeling` vs `aware` on derated time;
- hottest motor;
- insulation life used;
- mean effort;
- task reward of every arm;
- the zero-action reference.

## Predictions

| Outcome | Probability |
|---|---|
| Gate passes | 90 % |
| E1 (strain cools) | 80 % |
| E2 (keeps ≥ 95 % of the work) | 55 % |
| E3 (beats effort) | 30 % |
| `effort` runs cooler than `strain` (descriptive) | 70 % |
| `feeling` shows little change from `aware`, as in v0 (descriptive) | 70 % |
| **Overall PASS** (any) | 45 % |
| **Overall PASS (strong)** | 15 % |
| **Overall FAIL** | 45 % |
| **VOID or INCOMPLETE** | 10 % |

E2 is uncertain because the cube is light (about 27 g): a derated arm still completes the task, so
cooling buys no task reward, and any cost term might cost task reward. E3 is a long shot for the same
reason.

## What this does NOT show

- **Real servos.** The STS3215 constants are placeholders until the bench calibration exists.
- **Whether a policy trained this way transfers to hardware.**
- **Heavier tasks**, where heat would cost task success directly.
- **Any experience of "feeling".** "Feeling" and "strain" are reward terms.
