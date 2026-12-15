import jax
import jax.numpy as jnp
import numpy as np

from bodylayer import LEGACY_NORMALISED, MotorThermal, heat_step, torque_limit

P = MotorThermal(tau_peak=20.0, tau_cont=8.0, time_const=60.0)


def run(temp, tau_sq, seconds, dt, p=P):
    for _ in range(int(round(seconds / dt))):
        temp = heat_step(temp, tau_sq, dt, p)
    return float(temp)


def test_idle_motor_cools_to_ambient():
    assert abs(run(90.0, 0.0, 5 * P.time_const, 1.0) - P.t_ambient) < 0.01 * (90.0 - P.t_ambient)


def test_holding_continuous_torque_settles_at_t_max():
    assert abs(run(P.t_ambient, P.tau_cont ** 2, 20 * P.time_const, 1.0) - P.t_max) < 1e-3


def test_one_time_constant_reaches_63_percent():
    T = run(P.t_ambient, P.tau_cont ** 2, P.time_const, P.time_const)
    expected = P.t_ambient + (P.t_max - P.t_ambient) * (1 - np.exp(-1))
    assert abs(T - expected) < 1e-3


def test_result_does_not_depend_on_step_size():
    a = run(P.t_ambient, 30.0, 120.0, 0.01)
    b = run(P.t_ambient, 30.0, 120.0, 30.0)
    assert abs(a - b) < 1e-2


def test_huge_step_is_stable():
    assert abs(run(P.t_ambient, P.tau_cont ** 2, 1000 * P.time_const, 100 * P.time_const) - P.t_max) < 1e-3


def test_derating_curve():
    assert float(torque_limit(P.t_derate - 5.0, P)) == P.tau_peak
    assert abs(float(torque_limit((P.t_derate + P.t_cutoff) / 2, P)) - P.tau_peak / 2) < 1e-5
    assert float(torque_limit(P.t_cutoff, P)) == 0.0
    assert float(torque_limit(P.t_cutoff + 10.0, P)) == 0.0


def test_matches_the_hab_p1_to_p15_model():
    """Same trajectory as the forward-Euler update in kaggle/go2_body_budget.py (dt = 0.02 s)."""
    rng = np.random.default_rng(0)
    dt, T_old, T_new = 0.02, np.zeros(12), jnp.zeros(12)
    for _ in range(1500):                                   # 30 s of random effort
        sq = rng.uniform(0.0, 0.6, 12)                      # (tau / tau_peak)^2
        T_old = np.maximum(0.0, T_old + dt * (0.57 * sq - T_old / 10.0))
        T_new = heat_step(T_new, sq, dt, LEGACY_NORMALISED)
    assert np.max(np.abs(np.asarray(T_new) - T_old)) < 1e-3


def test_jit_and_vmap_over_robots():
    step = jax.jit(jax.vmap(lambda T, s: heat_step(T, s, 0.02, P)))
    out = step(jnp.full((1024, 12), 40.0), jnp.full((1024, 12), 25.0))
    assert out.shape == (1024, 12) and bool(jnp.all(jnp.isfinite(out)))
