"""Simulated SO-101 arms with hidden body states, for learning a body sense.

Every trajectory is a different body: each motor gets its own thermal constants, some motors are weak
(lost torque) or worn (extra gearbox friction), the arm may carry a payload, and it may start warm. The
arm then does random work for ten minutes. We record only what a real STS3215 arm reports:

    joint position and speed, the commanded goal, the motor load (torque estimate, noisy), and the
    servo's own temperature sensor (on the driver board: lags the winding and reads whole degrees)

and keep the hidden truth: winding temperature, strength, friction and payload. A body-sense model must
recover the hidden truth from the record.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import mujoco
import numpy as np

from bodylayer import thermal as th
from bodylayer.motors import STS3215_UNCALIBRATED

N = 6
SUBSTEPS = 10                 # MuJoCo steps of 5 ms per control step
CTRL_DT = 0.05                # s
REC_EVERY = 10                # control steps per record -> 2 Hz
REC_DT = CTRL_DT * REC_EVERY
NOMINAL = STS3215_UNCALIBRATED.thermal
LOAD_NOISE = 0.02             # std of the load reading, fraction of peak torque


class Body(NamedTuple):
    tau_cont: np.ndarray      # N m, per motor
    time_const: np.ndarray    # s, winding
    sensor_lag: np.ndarray    # s, board sensor behind winding
    t_ambient: float
    t0: np.ndarray            # initial winding temperature
    strength: np.ndarray      # fraction of nominal torque available (1 = healthy)
    friction: np.ndarray      # extra gearbox friction, N m (0 = healthy)
    payload: float            # kg at the gripper


def sample_body(rng: np.random.Generator) -> Body:
    amb = float(rng.uniform(18.0, 32.0))
    warm = rng.random() < 0.5
    strength, friction = np.ones(N), np.zeros(N)
    if rng.random() < 0.35:
        strength[rng.integers(N)] = rng.uniform(0.35, 0.8)
    if rng.random() < 0.35:
        friction[rng.integers(N)] = rng.uniform(0.05, 0.3)
    return Body(tau_cont=NOMINAL.tau_cont * rng.uniform(0.75, 1.25, N), time_const=rng.uniform(120.0, 600.0, N),
                sensor_lag=rng.uniform(30.0, 120.0, N), t_ambient=amb,
                t0=amb + (rng.uniform(0.0, 30.0, N) if warm else np.zeros(N)), strength=strength, friction=friction,
                payload=float(rng.uniform(0.0, 0.25)) if rng.random() < 0.7 else 0.0)


def build_model() -> tuple[mujoco.MjModel, int]:
    """Playground's SO-101 (Menagerie geometry, Playground's identified servo model) + a payload body."""
    from mujoco_playground.robots.so101.sim import scene
    spec = scene.so101()
    site = spec.site("gripperframe")
    body = site.parent.add_body(name="payload", pos=site.pos)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=1e-4, contype=0, conaffinity=0)
    m = spec.compile()
    return m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")


def _goal_schedule(rng, lo, hi, steps):
    """Random work: hold poses for 2-20 s each, often reaching out (high gravity load), smoothed."""
    goal = np.empty((steps, N))
    k, cur = 0, (lo + hi) / 2
    while k < steps:
        dur = int(rng.uniform(2.0, 20.0) / CTRL_DT)
        tgt = lo + (hi - lo) * rng.uniform(0.2, 0.8, N)
        if rng.random() < 0.5:                                  # reach out: shoulder forward, elbow open
            tgt[1] = lo[1] + (hi[1] - lo[1]) * rng.uniform(0.6, 0.85)
            tgt[2] = lo[2] + (hi[2] - lo[2]) * rng.uniform(0.15, 0.4)
        goal[k:k + dur] = tgt
        k += dur
    a = 1.0 - math.exp(-CTRL_DT / 0.5)                          # 0.5 s smoothing of the commanded goal
    out = np.empty_like(goal)
    for i in range(steps):
        cur = cur + a * (goal[i] - cur)
        out[i] = cur
    return out


def simulate(m: mujoco.MjModel, payload_id: int, body: Body, seconds: float, rng: np.random.Generator):
    """Returns (observations dict, truth dict), each array shaped (records, ...)."""
    d = mujoco.MjData(m)
    m = _with_body(m, payload_id, body)
    params = NOMINAL._replace(tau_cont=body.tau_cont, time_const=body.time_const, t_ambient=body.t_ambient)
    lo, hi = m.jnt_range[:N, 0], m.jnt_range[:N, 1]
    steps = int(seconds / CTRL_DT)
    goals = _goal_schedule(rng, lo, hi, steps)
    d.qpos[:N] = goals[0]
    mujoco.mj_forward(m, d)
    T, Tb = body.t0.copy(), body.t0.copy()
    sensor_a = 1.0 - np.exp(-CTRL_DT / body.sensor_lag)
    n_rec = steps // REC_EVERY
    obs = {k: np.empty((n_rec, N)) for k in ("q", "qd", "goal", "load", "load_rms", "sensor_temp")}
    truth = {"temp": np.empty((n_rec, N)), "torque_limit": np.empty((n_rec, N))}
    acc_load, acc_sq = np.zeros(N), np.zeros(N)
    for k in range(steps):
        lim = th.torque_limit(T, params) * body.strength
        m.actuator_forcerange[:N, 0], m.actuator_forcerange[:N, 1] = -lim, lim
        d.ctrl[:N] = goals[k]
        sq = np.zeros(N)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
            sq += d.actuator_force[:N] ** 2
        sq /= SUBSTEPS
        T = th.heat_step(T, sq, CTRL_DT, params)
        Tb = Tb + sensor_a * (T - Tb)
        acc_load += d.actuator_force[:N]
        acc_sq += sq
        if (k + 1) % REC_EVERY == 0:
            r = k // REC_EVERY
            obs["q"][r], obs["qd"][r], obs["goal"][r] = d.qpos[:N], d.qvel[:N], goals[k]
            obs["load"][r] = acc_load / REC_EVERY / NOMINAL.tau_peak + rng.normal(0, LOAD_NOISE, N)
            obs["load_rms"][r] = np.sqrt(acc_sq / REC_EVERY) / NOMINAL.tau_peak + rng.normal(0, LOAD_NOISE, N)
            obs["sensor_temp"][r] = np.round(Tb)
            truth["temp"][r], truth["torque_limit"][r] = T, lim
            acc_load[:], acc_sq[:] = 0.0, 0.0
    truth.update(strength=np.broadcast_to(body.strength, (n_rec, N)).copy(),
                 friction=np.broadcast_to(body.friction, (n_rec, N)).copy(),
                 payload=np.full((n_rec, 1), body.payload))
    return obs, truth


_BASE_FRICTION: dict = {}


def _with_body(m, payload_id, body):
    m.body_mass[payload_id] = max(body.payload, 1e-4)
    m.body_inertia[payload_id] = 0.4 * max(body.payload, 1e-4) * 0.01 ** 2
    base = _BASE_FRICTION.setdefault(id(m), m.dof_frictionloss[:N].copy())
    m.dof_frictionloss[:N] = base + body.friction
    return m


# ---- dataset generation (parallel) --------------------------------------------------------------------
_W = {}


def _init_worker():
    _W["m"], _W["pid"] = build_model()


def _one(args):
    seed, seconds = args
    rng = np.random.default_rng(seed)
    body = sample_body(rng)
    obs, truth = simulate(_W["m"], _W["pid"], body, seconds, rng)
    return obs, truth, body


def generate(n: int, seconds: float = 600.0, seed: int = 0, workers: int = 8):
    """n bodies -> stacked arrays: obs[k] (n, T, 6), truth[k] (n, T, 6|1), and the list of bodies."""
    import multiprocessing as mp
    args = [(seed * 1_000_003 + i, seconds) for i in range(n)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        out = pool.map(_one, args, chunksize=4)
    obs = {k: np.stack([o[0][k] for o in out]) for k in out[0][0]}
    truth = {k: np.stack([o[1][k] for o in out]) for k in out[0][1]}
    return obs, truth, [o[2] for o in out]
