# Homeostatic Autonomy

[![tests](https://github.com/pablopedrosap/homeostatic-Alife/actions/workflows/tests.yml/badge.svg)](https://github.com/pablopedrosap/homeostatic-Alife/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Robots that look after their own bodies, tested with pass criteria written down before the
data existed.**

A robot that only chases its task can run itself into the ground: motors overheat, a weak leg
gets overloaded, and it falls. Animals work differently. Much of what a body does is keeping
itself working. This project builds controllers that **feel their own body** (motor
temperatures, energy, damage) and **act to protect it**, then checks whether that makes them
keep working when something breaks.

**[▶ Live page](https://pablopedrosap.github.io/homeostatic-Alife/site/)**: robot video,
interactive results, and an evolution simulation running in your browser.

> **Status, November 2026.** A testbed for robots that regulate their own bodies (a Unitree Go2
> whose motors heat up, derate and cut out; a MuJoCo Ant; a reward-free evolutionary world) and fourteen
> pre-registered experiments. **Headline (HAB-P12R, pre-registered replication, PASS):** whether a robot should
> *feel its own body* depends on how long it will live. One brain that can act under any "feelings" was
> given 384 different ones: over short lives, robots that feel their bodies more walk less; over
> 32-mission lives they walk more (ρ = +0.70, p = 10⁻⁵⁸), and the best feelings beat none by 14%. The best
> feelings shift from *enjoying movement* to *minding effort*, the robot analogue of biology's
> *disposable soma*. A follow-up (HAB-P13) asked when in life to care: robots that stop caring in old age lose in
> 31 of 32 lives, and caring all life beats switching. **And evolution finds it on its own (HAB-P14, PASS):**
> populations evolving in short vs long lives, from identical starting genomes, evolved opposite feelings,
> and in a reciprocal transplant each won at home in all 5 runs (+5% in each world). When **brains co-evolve** with the
> feelings (HAB-P15, GPU), the feelings still diverge in the predicted direction, but the effect is not significant:
> differences in brain quality swamp it (FAIL). **Earlier PASS (HAB-P9):** when *evolution* chooses how much
> each robot cares about its own motor heat, the robots are **11% more productive over a lifetime**
> (p = 0.008; every evolved robot beat every control robot) and never fell. The predicted mechanism,
> better body preservation, was **not** supported, and why the drive helps is the next question. Also
> holding up: robots that learn their own thermal physics to within 1.5%, 26–33% less motor wear per
> metre (at some cost in distance), and, from evolution in silico, a strong selection for sensing
> one's **own temperature** (p = 4×10⁻¹¹). **Since then:** with a richer evolved "feelings" genome (HAB-P10,
> FAIL; GPU replication HAB-P10G, FAIL) robots preserve their bodies far better (−28% to −36% wear) but walk no
> further over a 4-minute life. **HAB-P12** asked when feelings pay, using one universal brain and 384 genomes
> living up to 32 missions: it was **VOID** (its manipulation check failed narrowly), but descriptively the
> predicted *disposable soma* shape appeared, with protective feelings costing distance in short lives and
> paying in the longest ones. The independent pre-registered replication (HAB-P12R) **passed**, with a larger effect.

---

## Results

### 1 · Unitree Go2 that manages its own motor heat (HAB-P15, P14, P13, P12R, P12, P10, P9, P8, P7, P2, P1)

![HAB-P14](docs/figures/habp14_evolution_of_feeling.png)

**HAB-P14 ("v14"): the evolution of feeling, verdict PASS** ([pre-registration](docs/prereg/HABP14_evolution_of_feeling.md),
[report](docs/results/HABP14_results.md)). Two worlds that differ only in lifespan (4 vs 32 one-minute
missions with permanent heat damage). In each, 5 populations evolve their feelings from **identical
random genomes**.
- **What evolved:** short-life populations came to enjoy moving and barely mind their bodies;
  long-life populations came to mind heat and effort.
- **Reciprocal transplant** (the standard test of local adaptation in ecology): every long-evolved
  population beat every short-evolved one on long lives (+5.5%), and vice versa on short lives (+5.3%).
- **Limits:** only feelings evolved, on a fixed brain.

**HAB-P15 ("v15"): brain and feelings co-evolve, verdict FAIL** ([pre-registration](docs/prereg/HABP15_coevolution.md),
[report](docs/results/HABP15_results.md), [video](docs/media/habp15_long_world_best.mp4)). The same experiment on
Kaggle GPUs, with every robot learning its own brain (PPO) under its own feelings and both inherited.
- **Direction:** the feelings still diverged the predicted way (4 of 5 demes; the long world evolved
  far more dislike of heat).
- **Not significant:** no endpoint survived correction. Brains differed in quality by up to 2× on the
  same lives, swamping the ~5% effect of feelings.
- **Reading:** the lifespan effect is robust with a fixed brain, but not shown with co-evolving brains at
  this scale.

#### HAB-P12R: when should a robot feel its body?

![HAB-P12R](docs/figures/habp12r_ecology.png)

**Verdict PASS** ([pre-registration](docs/prereg/HABP12R_replication.md),
[report](docs/results/HABP12R_results.md)). An independent replication of HAB-P12, with a new brain, new
genomes and new lives:
- **Short lives:** the more a genome makes the robot mind heat and effort, the less it walks (ρ = −0.23
  at 1 mission).
- **32-mission lives:** the more it walks (**ρ = +0.70**, p = 9×10⁻⁵⁹). The best feelings beat no
  feelings by **14%**.
- **The best feelings change with lifespan:** less *pleasure of moving*, more *cost of effort*.
- **Where the gain comes from (exploratory):** it appears in old age, with almost the same motor
  strength left. HAB-P13 later showed that early care matters too: both preserving the body and
  coping with an aged one count.
- **Limits:** simulation with time-compressed thermal constants; two brains, which agree on the shape but
  not on the size (+5.5% vs +14%).

#### HAB-P13 ("v13"): care more, or less, as the body ages?

![HAB-P13](docs/figures/habp13_feelings_across_life.png)

**Verdict: FRAILTY, but caring all life is best** ([pre-registration](docs/prereg/HABP13_feelings_across_life.md),
[report](docs/results/HABP13_results.md)). Biology offers two opposite answers: *terminal investment*
(care less as the end nears) and *frailty* (care more with an aged body). The HAB-P12R brain lived the
same 32 lives under five ways of rewriting its own feelings:
- **Stop caring in old age:** loses to "care more with age" in **31 of 32 lives** (−34 m, p = 3×10⁻¹¹),
  and falls more often.
- **Caring all life beats switching** (+7.5 m, p = 0.005). Being carefree early buys 26 m and costs 34 m
  later.
- **A robot that switches when it *senses* its own motors weakening** does as well as one that knows
  its age.

#### HAB-P12 ("v12"): the ecology of feeling, verdict VOID ([pre-registration](docs/prereg/HABP12_ecology_of_feeling.md)).
One "universal" brain learns to walk under *any* feelings (it senses its own genome); then 384 genomes,
and no feelings, each live 32 one-minute missions with permanent heat damage. Same brain for all, so
only the feelings differ. The manipulation check failed narrowly (ρ = −0.22, needed ≤ −0.3), so the
run is not scored. Descriptively, the predicted shape appeared:
- **Short lives:** robots that feel their bodies more walk less (ρ ≈ −0.26).
- **32-mission lives:** they walk more (ρ = +0.22).
- **The best feelings shift with lifespan:** from enjoying movement toward minding effort, especially
  when hot.
- **The effect is small in metres:** +5.5% for the best decile at 32 missions.

An independent replication (new brain, genomes and lives) is pre-registered and running:
[HAB-P12R](docs/prereg/HABP12R_replication.md). Report: [`docs/results/HABP12_results.md`](docs/results/HABP12_results.md).

#### HAB-P10 ("v10"): evolved feelings

![HAB-P10](docs/figures/habp10_feelings.png)

**HAB-P10 ("v10"): verdict FAIL** ([pre-registration](docs/prereg/HABP10_evolved_feelings.md)). Each robot's
"feelings" about its body are a 5-gene genome: dislike of motor heat and from what temperature, cost of
effort, extra cost of effort when hot, pleasure of moving. Three groups of 8 with identical training
and selection: feelings **inherited and mutated**, feelings **random and never inherited** (variety
without evolution), and **no feelings**. Result: no feelings walked furthest (**203 vs 195 m, −4% for
evolved, p = 0.0005**), evolved = random (p = 0.95), but the robots with feelings ended their lives with
**36% less motor wear** (strength left 0.88 vs 0.82). The no-feelings robots were already faster in the
first mission, and no group lost distance across its 4 missions, so in a life this short the damage
never costs anything: biology's *disposable soma* trade-off. Report:
[`docs/results/HABP10_results.md`](docs/results/HABP10_results.md). **GPU replication (HAB-P10G), FAIL:** 24
brains trained simultaneously on Kaggle ([`kaggle/habp10_gpu.ipynb`](kaggle/habp10_gpu.ipynb)) with ~3× more
training: no distance difference (−2%, n.s.), evolved = random again, −28% wear
([report](docs/results/HABP10G_results.md)).

#### HAB-P9 ("v9"): evolution chooses the drive

![HAB-P9](docs/figures/habp9_evolution.png)

**HAB-P9 ("v9"): verdict PASS** ([pre-registration](docs/prereg/HABP9_evolved_drives.md)). Two groups of 8
robots trained with population-based evolution under developmental variability (loads switching
mid-walk, a weak motor, hot starts), sensing temperature **and effort** with a short memory. In one
group, how much each robot cares about motor heat is **inherited and mutated**; in the other it is
zero. Fitness = distance over a lifetime of 4 missions in which heat damage **permanently** weakens the
motors. Result: **231 vs 209 m (+11%, p = 0.008)**, complete separation, zero falls; selection kept a
moderate drive. But body preservation was the same in both groups, so the drive helps for a reason we
haven't pinned down yet (better training signal vs. diversity of objectives). A first run was void
because of a seeding bug (documented). Report: [`docs/results/HABP9_results.md`](docs/results/HABP9_results.md).

#### HAB-P8 ("v8"): heat-aware gait + anticipatory pacing

[![v8 courier video: click to play](docs/media/go2_v8_courier.png)](docs/media/go2_v8_courier.mp4)
*Click to play (45 s, 4× speed): today's practice (left: standard gait + slow-when-hot rule) vs v8
(right: heat-aware gait + planning governor) on a courier route with three 6 kg carries. Episode fixed
in advance (robot 0, first episode). In it v8 **freezes** after ~50 s: 37 m vs 102 m. One episode
is an illustration, not the result. The averages are below.*

**HAB-P8 ("v8"): verdict FAIL** ([pre-registration](docs/prereg/HABP8_gait_and_pacing.md)). Combining the
heat-aware learned gait with anticipatory pacing cut **motor wear per metre by 26%** vs today's
practice (p = 0.026), but walked 92% as far (CI [0.68, 1.14]; needed ≥ 0.95). Planning ahead again
didn't beat the simple rule. Exploratory: all falls came from **one** of 8 heat-aware robots, and
it was the **only robot of 16 that fell during its own pre-mission self-test**. Report:
[`docs/results/HABP8_results.md`](docs/results/HABP8_results.md).

#### HAB-P7 ("v7"): nature-inspired control stack

![HAB-P7](docs/figures/habp7_tradeoff.png)

**HAB-P7 ("v7"), a nature-inspired control stack. Verdict: FAIL** ([pre-registration](docs/prereg/HABP7_central_governor.md),
with predicted outcomes written before running). The layers mirror a nervous system: motor drivers
derate when hot (reflex) → the trained gait policy (pattern generator) → 1 °C-resolution motor
temperatures and torques (interoception) → a **body schema the robot learns from its own exploratory
walk** and re-calibrates online (it detects a payload by itself) → a **central governor** that
simulates its own body to the end of the mission and picks the fastest pace that stays under a pain
threshold (Noakes' central governor; teleoanticipation).

| | Result |
|---|---|
| Did the robots learn their own physics? | yes: heating gain and cooling time constant within 1.5% for all 8 robots |
| Motor wear per metre vs full speed (primary) | **−33%**, p = 0.0003 ✓ |
| Distance vs full speed (competence guard ≥ 85%) | 0.78 [0.33, 1.24] ✗ |
| vs simple reactive governor | same trade-off curve: no better at matched distance |
| Knowing its *current* body (online self-calibration) | helps under load (p = 0.049) ✓ |

**Why:** at 0.4 m/s the hottest motor still gets 55% of the heat it gets at 1.0 m/s. Most heat
comes from bearing weight, so slowing down is a weak lever, and in steady missions "planning ahead"
reduces to "pick a slower pace". The one Pareto gain in the project came from the **learned gait**
(HAB-P2: 13% less heat at almost the same speed). Report: [`docs/results/HABP7_results.md`](docs/results/HABP7_results.md).

#### Earlier: HAB-P2 (end-to-end RL with a heat cost, 3-minute missions)

**HAB-P2 verdict: FAIL, as a valid test** ([pre-registration](docs/prereg/HABP2_go2_missions.md),
pushed before any mission ran). 3-minute missions at 1 m/s carrying 0/3/6 kg; 8 robots each of
standard, self-regulating (per-step motor-heat cost) and self-regulating + **self-model loop** (an
online-learned model of its own motor temperatures 2 s ahead, fed back into the policy); plus a
rule-based thermal governor (industry baseline) and a cut-the-loop ablation.

| | Result |
|---|---|
| Treatment gate: does the self-regulating robot actually run cooler? | **yes**: 0.749 vs 0.828 (needed ≥ 0.05) |
| Loaded-mission distance vs standard (primary) | 31.9 vs 37.6 m, p = 0.64: **not better** |
| vs rule-based governor · self-model vs none · loop intact vs cut | p = 0.99 · 0.70 · 0.21: no differences |

What actually happened (exploratory, post-hoc): every controller drifts off heading over 3 minutes,
so net displacement is a poor metric. Measured as path walked: **unloaded, the self-regulating robot
walks just as far (156 vs 156 m) with its hottest motor 0.08 cooler**. **Under load it freezes** in
10 of 40 missions instead of pacing itself, because a policy trained on 20-second episodes can't plan
over minutes. The **self-model is learned but unused**: cutting it out changes nothing. The next design
follows directly: mission-length training, the self-model inside the decision, and a freeze gate.
Full report: [`docs/results/HABP2_go2_results.md`](docs/results/HABP2_go2_results.md).

#### Earlier: HAB-P1 (20-second episodes)

[![Go2 side-by-side, 75% knee fault: click to play](docs/media/go2_fault_side_by_side.png)](docs/media/go2_fault_side_by_side.mp4)
*Click to play: standard (left) vs self-regulating (right), 75% knee-torque loss, live motor temperatures. One episode, fixed in advance. See the caveat below.*

![HAB-P1](docs/figures/habp1_go2.png)

The official Unitree Go2 model (DeepMind's MuJoCo Menagerie, Unitree's torque limits). Each of
its 12 motors heats with the square of its torque. Above 70% of the thermal limit the driver
cuts the available torque, and at 100% the motor cuts out, as on real hardware. The robot
reads its motor temperatures, which the real Go2 also reports. A standard controller (rewarded
for walking) and a self-regulating one (also rewarded for keeping its motors cool) were each
trained 6 times, then tested with a failing knee motor, payloads up to 8 kg, and hot motors.

**Verdict: FAIL** ([pre-registration](docs/prereg/HABP1_go2.md), pushed before any
self-regulating robot was trained). Metres walked under damage: knee fault +0.4 m (p = 0.68),
payload +0.5 m (p = 0.75), hot start −0.7 m (p = 0.16). No baseline cost, and falls are rare
for both.

**Why:** the self-regulation term ended up being only ~1.5% of the reward, so both controllers
learned the same way of using their motors. No motor ever reached cut-out, so damage hurt the
robot mechanically, not thermally, and there was nothing for self-regulation to prevent. The
next version needs a treatment-strength check before training and damage that can cause
thermal failure. The video above is the episode fixed in advance (75% knee fault). The gap in it
(14.6 m vs 1.6 m) is one episode with the same motor temperatures on both sides, not evidence of
an effect. Full report: [`docs/results/HABP1_go2_results.md`](docs/results/HABP1_go2_results.md).

### 2 · HAB-1 v1: does self-regulation buy robustness to damage? (MuJoCo Ant)

![HAB-1 v1](docs/figures/hab1_v1_survival.png)

**Verdict: FAIL** (pre-registered: [`docs/prereg/HAB1_v1_ant.md`](docs/prereg/HAB1_v1_ant.md),
pushed while the models were still training). 6 seeds × {hybrid, extrinsic} × 2.4M PPO steps,
speed→heat physics, 20 episodes per damage level.

| | Result |
|---|---|
| Survival under damage, hybrid vs extrinsic (primary, Holm-corrected) | sensor noise +169 steps (g = 1.07, p_holm = 0.23); metabolic cost +156 (g = 0.96, p_holm = 0.23); actuator +13 (p = 0.74) → **no sweep significant** |
| Baseline tax? | none: hybrid walks as far undamaged (26.2 vs 22.4 m) |
| Does heat actually bite? | yes: undamaged peak temperature 0.95 against a 0.7 danger threshold |
| Direction | hybrid ahead at 16 of 20 damaged levels (sign test p = 0.012, secondary) |

**Why it failed, and what it taught:** the thermal physics turned out to be the main killer
even *without* damage. Undamaged, standard agents finish only 2% of episodes, dying of damage
built up while running hot; hybrid agents finish 20%. Under sensor and metabolic damage the
hybrid's lead is just that same baseline offset, and moderate leg damage *helps* both agents
because it slows them down and cools them. The effect points the right way (g ≈ 1), but 6 seeds
can't separate it from noise. A powered replication needs ~16–21 seeds per condition, and the
thermal calibration should leave a competent undamaged baseline. Full report:
[`docs/results/HAB1_v1_results.md`](docs/results/HAB1_v1_results.md).

### 3 · Side experiment, HAB-E2v: does evolution build self-sensing on its own?

![HAB-E2v](docs/figures/regulator_law.png)

A population of neural organisms with **no reward and no fitness function**. Genomes are
inherited birth weights, controllers rewire with a local Hebbian rule, organisms die when
they overheat, starve or take too much damage, and they split when they have gathered
enough energy. Half the founders feel their own body. The other half are **yoked**: they
feel a random partner's body, which is the same kind of signal with no information about
themselves.

| | Result |
|---|---|
| Pre-registered hypothesis: climate volatility increases selection for self-sensing | **Not supported** (ρ = +0.01, p = 0.46). Same in the K-selection regime. |
| Does selection favour self-sensing at all? | **Yes, strongly:** self-sensers took over **70 of 82** worlds (p = 4×10⁻¹¹), including a perfectly constant climate (p = 0.003). |
| Lifespan, self-sensing vs yoked (exploratory) | **+25%** (82 vs 66 steps, p = 5×10⁻⁷) |
| Which signal carries it? (exploratory) | **Temperature alone.** Yoking only T reproduces the full effect; energy and damage don't. |
| Is it thermoregulation? | **No signature found.** Self-sensers' temperature tracks the weather as much as the yoked organisms', and there is no "slow when hot" reflex. The mechanism is open. |

This result **retracts** this repo's July 2026 conclusion that "selection does not build
self-regulation". That analysis compared populations in separate worlds and blinded them by
zeroing inputs. Both are confounds, and with a fair control the sign flips. Full report:
[`docs/results/HAB_E2v_results.md`](docs/results/HAB_E2v_results.md).

---

## Where this is going

Nobody can measure whether a machine has experiences, so this project makes no such claim.
What can be built and tested are the working parts people usually mean by a robot that is
aware of itself:

| Step | Capability | Status |
|---|---|---|
| 1 | **Feels its own body**: motor temperatures, energy and damage as inputs | built (simulation) |
| 2 | **Acts to keep its body working**, and that pays off when something breaks | partly: −33% motor wear per metre (HAB-P7), at a cost in distance |
| 3 | **Knows what it can do right now** ("my left knee is weak") and changes its plan | yes, in a limited form: learns its own thermal physics and detects a payload online (HAB-P7) |
| 4 | **Does all of this on a real robot**: one quadruped that keeps walking with a failing motor | goal |

## How the work is done

- **Pre-registration.** Each experiment has a file in [`docs/prereg/`](docs/prereg) fixing
  physics, seeds, statistical test and pass threshold *before* the first run. Analyses that
  were added later are labelled exploratory everywhere they appear.
- **All seeds reported.** No seed selection, no best-of-N.
- **Corrections in the open.** When an earlier analysis turns out to be confounded it is
  retracted in the docs, not silently replaced (see the research log below).
- **Anti-metrics.** Every robustness claim is checked against a baseline tax, a handicapped
  foil, and "survival by doing nothing" ([`docs/BENCHMARK.md`](docs/BENCHMARK.md)).
- **No consciousness claims.** The long-term direction is described in
  [`docs/THESIS.md`](docs/THESIS.md). It deliberately stops at capacities that can be
  measured.

## The system

Every agent carries three internal variables that must stay in a viable range:

| Variable | Update rule | Death |
|---|---|---|
| Energy `E` | `E -= basal + move_cost·‖a‖ − nutrient` | `E ≤ 0` |
| Temperature `T` | `T += heat_move·‖a‖² + heat_sources + speed_heat·v − cooling` | `T ≥ T_fatal` |
| Damage `D` | `D += toxin + overheat·relu(T − T_crit) − repair·rest` | `D ≥ D_max` |

High temperature and damage also inject noise into the agent's observations ("brain fog"),
so stress degrades perception as well as reward.

| Reward mode | Formula |
|---|---|
| `extrinsic` | `r = r_task` (Ant-v5 forward progress) |
| `homeostatic` | `r = Δ(deviation from setpoints) − alive_cost` |
| **`hybrid`** | `r = r_task + 0.3 · r_homeostatic` |
| `survival` | `r = +1 per step alive` (no setpoints, used for the emergence experiments) |

In the frontier thermal configuration used by HAB-1 v1, running fast generates heat
(`forward_vel_heat_gain = 0.10`, calibrated once against the extrinsic foil with
[`scripts/probe_thermal.py`](scripts/probe_thermal.py) and then frozen), so "run as fast as
possible" and "stay alive" genuinely conflict.

## Reproduce

```bash
git clone https://github.com/pablopedrosap/homeostatic-Alife.git && cd homeostatic-Alife
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_go2.py                     # Unitree Go2 model (MuJoCo Menagerie, pinned)
python -m pytest tests/ -q                      # ~15 s

# HAB-P7: development walks + 960 missions with the HAB-P2 gait policies (~10 min on 8 cores)
python scripts/run_go2_v7.py && python scripts/analyze_go2_v7.py

# HAB-P2: 24 Go2 agents × 5M steps + 3-minute missions (~2.5 h on 8 cores)
python scripts/run_go2_v2.py --workers 8 && python scripts/analyze_go2_v2.py

# HAB-P1: 12 Go2 agents × 4M PPO steps + damage evaluation (~1.5 h on an 8-core laptop)
python scripts/run_go2.py --workers 6
python scripts/analyze_go2.py                   # pre-registered verdict
python scripts/record_go2.py                    # side-by-side video (scenario fixed in advance)

# HAB-1 v1: 18 PPO agents × 2.4M steps + 1,380 evaluation conditions.
# ~1.7 h on an 8-core laptop (one torch thread per worker).
python scripts/run_hab1_v1.py --workers 6
python scripts/analyze_hab1_v1.py               # pre-registered verdict

# HAB-E2v: 240 evolutionary worlds (~17 min on 2 cores) + exploratory dissection (~4 min)
python scripts/run_regulator_law.py
python scripts/run_channel_dissection.py

python scripts/make_figures.py --hab1 results/hab1_v1/csv/progressive_damage.csv --regulator results/regulator_law
python scripts/build_site.py                    # rebuilds the live demo page
```

## Repository map

```
bodylayer/                       motor heat/derating/wear package + Playground integration + lifetime benchmark
homeostatic_colony/
  dynamics/homeostasis.py        E/T/D update rules and viability
  dynamics/batched_homeostasis*  vectorised E/T/D (numpy / torch) for many parallel envs
  envs/ant_homeostatic.py        MuJoCo Ant-v5 + internal state, reward modes, damage knobs
  envs/go2_homeostatic.py        Unitree Go2 with motor thermals, driver derating, faults, payload, governor
  envs/self_model.py             online-learned model of the robot's own motor temperatures (the loop)
  control/central_governor.py    body schema learned from own experience + teleoanticipatory pacing
  control/anticipatory.py        governor that knows the mission plan and pre-cools (v8)
  envs/humanoid_homeostatic.py   Humanoid-v5 wrapper (experiment not yet run)
  alife/emergent_world.py        reward-free evolutionary world (weather, yoked control, probes)
scripts/
  run_go2_v9.py, analyze_go2_v9.py   HAB-P9 population-based evolution of drives, lifetime with aging
  run_go2_v10.py, analyze_go2_v10.py HAB-P10 evolved 5-gene feelings vs random vs none (also reads GPU runs)
  run_go2_v12.py, analyze_go2_v12.py HAB-P12/P12R universal brain + lifespan landscape of feelings
  run_go2_v13.py, analyze_go2_v13.py HAB-P13 feelings rewritten across a life (paired schedules)
  run_go2_v14.py, analyze_go2_v14.py HAB-P14 evolution of feelings in two lifespans + reciprocal transplant
  run_go2_v8.py, analyze_go2_v8.py   HAB-P8 gait × pacing on changing-demand missions
  record_go2_v8.py               v8 courier video (live temperatures, load, wear)
  run_go2_v7.py, analyze_go2_v7.py   HAB-P7 nature-inspired stack (development walk + missions)
  run_go2_v2.py, analyze_go2_v2.py   HAB-P2 missions, self-model loop, governor; pre-registered analysis
  explore_go2_v2.py              exploratory mission diagnostics (path walked, freezing)
  run_go2.py, analyze_go2.py     HAB-P1 training/evaluation and pre-registered analysis
  record_go2.py                  side-by-side robot video with live motor temperatures
  run_hab1_v1.py                 parallel, resumable HAB-1 runner
  analyze_hab1_v1.py             pre-registered HAB-1 analysis
  run_regulator_law.py           HAB-E2v protocol + analysis
  run_channel_dissection.py      exploratory follow-up
  make_figures.py, build_site.py figures and the live demo page
docs/
  prereg/                        pre-registrations (written before the runs)
  results/                       full result reports
  THESIS.md, BENCHMARK.md        research program and the benchmark ladder
  site/                          live demo (JS port of the evolutionary world)
kaggle/                          GPU edition (MJX + Brax PPO): notebook + step-by-step guide
tests/                           145 tests, incl. golden-value tests that pin the original world
```

The vectorised E/T/D module updates the internal state of 4,096 parallel bodies in about
50 µs on a laptop CPU (`scripts/benchmark_batched.py`, NumPy; a Torch version is verified
equal to 1e-5). That measures the homeostasis layer only, not physics simulation. The point
is that the layer adds negligible overhead on top of a GPU simulator such as Isaac Lab.

## Research log

| Date | What happened |
|---|---|
| 2026-03 | First 6-seed damage sweep. Hybrid looked far more robust (e.g. 82% vs 27% full episodes at 40% actuator damage), but the extrinsic foil also survived only **27% of episodes with no damage at all**. The gap was mostly a baseline difference, so the run is superseded. |
| 2026-07 | HAB-1 v0 (3 seeds): strong directional signal, but temperature never reached the danger band, and under a corrected analysis it is not significant (Holm p = 0.39). The thermal coupling was then calibrated. |
| 2026-07 | HAB-E2: "selection does not build self-regulation". **Retracted 2026-11** (confounded design). |
| 2026-11 | Three pre-registered experiments. HAB-1 v1: FAIL (right direction, underpowered, baseline dominated by heat). HAB-E2v: hypothesis failed, but self-sensing is strongly selected. HAB-P1 (Go2): FAIL (treatment too weak, no thermal failures). HAB-P2 (Go2 missions + self-model): FAIL as a valid test (free cooling unloaded, freezing under load, self-model unused). HAB-P7 (nature-inspired stack): FAIL on distance, −33% wear, robots learned their own physics. HAB-P8 (gait + anticipation): FAIL on distance, −26% wear; self-test flagged the one robot that couldn't carry loads. HAB-P9 (evolved drives): run 1 void (seeding bug), run 2 **PASS** (+11% lifetime productivity, p = 0.008). HAB-P10 (evolved 5-gene feelings + random-feelings control): **FAIL**, reversed (−4% distance, p = 0.0005; −36% wear), evolved = random. GPU population trainer (24 brains in one compiled program); HAB-P10G (GPU replication): FAIL, −28% wear. HAB-P12 (lifespan landscape, universal brain): VOID (gate −0.22 vs −0.3), predicted shape seen descriptively; replication HAB-P12R **PASS** (ρ = +0.70 at 32 missions, best feelings +14% vs none; passes both gate definitions). HAB-P13 (rewriting feelings across a life): FRAILTY beats terminal investment in 31/32 lives, but caring all life beats switching; a self-sensing switch equals an age-based one. HAB-P14 (evolution of feelings in short vs long lives + reciprocal transplant): **PASS**, local adaptation in all 5 runs per world. HAB-P15 (brain + feelings co-evolving on Kaggle GPUs): FAIL, right direction (4/5 demes) but swamped by brain-quality variance. |

## Roadmap

See [`docs/DIRECTION.md`](docs/DIRECTION.md) for the reasoning.

1. **[`bodylayer/`](bodylayer/) (in progress):** an open package that gives simulated robots motors
   that heat, derate and wear, in datasheet units, for JAX, PyTorch and MuJoCo Playground (≥ 1.0),
   plus a lifetime benchmark that keeps one body for a whole shift. Built and tested; first GPU run
   pending.
2. **Calibration:** fit the thermal model on Feetech STS3215 servos (the SO-101 arm's) with
   `bodylayer/tools/`.
3. **Pre-registered lifetime experiment** on the calibrated model: blind vs aware vs feeling policies.
4. **Competent actuators:** each motor as a small homeostatic agent with its own setpoint and a
   shared stress signal; the central policy sets goals, not torques.

## Citation

```bibtex
@software{pedrosa_homeostatic_autonomy_2026,
  title  = {Homeostatic Autonomy: pre-registered experiments on self-regulating agents},
  author = {Pedrosa, Pablo},
  year   = {2026},
  url    = {https://github.com/pablopedrosap/homeostatic-Alife}
}
```

MIT License.
