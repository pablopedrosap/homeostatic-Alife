# Direction: machines whose goals reach as far as their bodies have to last

*December 2026. Where the project is going, and why, after HAB-P1 to HAB-P15.*

## What this project is really after

Not "robots with feelings" as a slogan. The aim is to build machines whose **care for their own body
emerges from the same logic that produces it in living things**: homeostasis at every level, goals
that reach as far into the future as the body has to last, and evolution (or design) tuning that
reach to the life the machine will actually live. Useful first as machines that last; in the long run,
the functional core of physical AI that has something at stake.

## The frame: Michael Levin's view of agency

Levin (Tufts) argues that goal-directedness is not unique to brains. Cells, tissues and organisms are all
problem-solving agents that pursue setpoints. The core ideas used here:

1. **Every scale is an agent (multiscale competency architecture).** Bodies are made of parts that each
   keep their own variables in range. Selves are built bottom-up from competent parts, not top-down from
   a controller that micromanages dumb ones.
2. **The cognitive light cone.** An agent is characterised by the size, in space and time, of the goals it
   can pursue. A bacterium cares about the next few seconds and micrometres; a person about decades.
3. **Goals are stored setpoints you can rewrite.** In planaria, changing a bioelectric pattern makes the
   animal regrow two heads: the goal changed, not the machinery. Reprogram the target, not every step.
4. **Stress sharing.** Parts become a collective self when they share stress signals, so that one part's
   problem becomes everyone's problem (Shreesha & Levin).
5. **Competency hides genomes.** When parts can fix problems during development, selection sees the
   outcome, not the genome, so selection on the genome weakens (Shreesha & Levin, 2023).

## What our results already say, read through this frame

| Result | Levin reading |
|---|---|
| HAB-P12R PASS: body-protective feelings pay only in long lives | Feelings **extend the cognitive light cone** from the learner's ~2 s horizon to the body's lifespan. They matter exactly when the body's timescale exceeds the mind's. |
| HAB-P13: never stop caring in old age; a robot reading its own strength does as well as one that knows its age | The goal can be **set from the body's own state**, with no external clock. |
| HAB-P14 PASS: evolution designs different feelings for short and long lives | Selection **sizes the light cone to the life** (the mouse–tortoise logic of life-history theory). |
| HAB-P15 FAIL: when brains co-evolve, brain quality swamps selection on feelings | **Competency hides genomes.** Brains that learn compensate for bad feelings, so selection can barely see them. That is a prediction of Levin's theory, not just noise. |
| HAB-P7/P8/P10: −26% to −36% wear at some cost in speed | A single central controller trading off body against task; nothing yet works at the level of the parts. |

## The missing piece: competent parts

Every robot so far has had **one** policy that sees all 12 motors and decides everything. In living
bodies, every part also looks after itself. Next research step:

- **Each actuator is a small homeostatic agent:** it senses its own temperature and wear, keeps its own
  setpoint, and can refuse or soften commands that would damage it, within limits.
- **Stress sharing:** each actuator broadcasts a "stress" signal that the central policy and the other
  actuators receive.
- **The central policy sets goals, not torques,** and rewrites the actuators' setpoints according to
  the expected working life (the HAB-P13 result as an interface).

Pre-registrable predictions:

1. A robot built from competent parts keeps working after damage it never saw in training (a weakened
   or hot motor) better than a monolithic policy.
2. Stress sharing produces load redistribution away from a hurting leg without that being trained.
3. Competency hides genomes: evolving feelings on top of competent parts shows weaker selection than on
   dumb parts (a direct test of the HAB-P15 explanation).

## How this fits the practical plan

- **The open body layer** (motor heat, derating, cutoff, wear; servo-calibrated; lifetime benchmark) is
  the substrate every experiment above needs. It is also the most useful thing to other people. First.
- **Competent actuators** are the second module of the same package: a per-motor homeostatic agent with
  a stress output.
- **Real hardware:** Feetech servos for calibration; ICAI's ABB GoFa cobots for gearbox wear in
  industry. "Each joint protects itself and shares its stress" is as natural for a cobot as for a
  legged robot.

## Update (15 Dec 2026): the body layer exists

[`bodylayer/`](../bodylayer/) implements the substrate: motor heating, derating, insulation aging and gear
fatigue in datasheet units (JAX / PyTorch / NumPy), a drop-in actuator device for MuJoCo Playground,
which since November 2026 (v1.0) runs on MuJoCo Warp and PyTorch rather than JAX/MJX, blind / aware /
feeling variants of the SO-101 pick-cube task, a lifetime benchmark, and servo calibration tools.
Playground ships the SO-101 arm, whose STS3215 servos are the ones planned for calibration, so the same
servo can be measured on the bench and simulated in the task.

## Prior art to build on and cite

- Levin 2019, *The computational boundary of a "self"*, Frontiers in Psychology (cognitive light cone).
- Levin 2022, *Technological Approach to Mind Everywhere (TAME)*, Frontiers in Systems Neuroscience.
- Shreesha & Levin 2023, cellular competency and evolutionary dynamics.
- Kriegman, Blackiston, Levin & Bongard 2020, PNAS (xenobots).
- Man & Damasio 2019, Nature Machine Intelligence (feeling machines through homeostasis).
- Singh, Lewis, Barto & Sorg 2010 (the optimal reward problem).
- Kirkwood 1977; Williams 1957 (life history and aging).
- 2026 thermal-aware locomotion: arXiv 2603.01631, 2605.27046.

## Limits that stay true

Simulation with time-compressed thermal constants until the servo calibration is done. "Feelings" are
reward and setpoint signals; nothing here tests experience. Every next step is pre-registered.
