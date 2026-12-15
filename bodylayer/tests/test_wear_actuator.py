import jax
import jax.numpy as jnp
import numpy as np

from bodylayer import actuator as A
from bodylayer import wear as W
from bodylayer.thermal import MotorThermal

INS = W.InsulationAging(life_rated=20_000 * 3600.0)
GEAR = W.GearLife(revs_rated=7000 * 60 * 2000.0, tau_rated=10.0)   # e.g. 2000 rpm for 7000 h


def test_ten_degrees_hotter_doubles_aging():
    r1, r2 = W.insulation_rate(155.0, INS), W.insulation_rate(165.0, INS)
    assert abs(float(r2 / r1) - 2.0) < 1e-5


def test_rated_temperature_uses_life_in_rated_time():
    used = W.insulation_step(0.0, 155.0, INS.life_rated, INS)
    assert abs(float(used) - 1.0) < 1e-5


def test_double_load_cuts_gear_life_by_eight():
    d1 = W.gear_step(0.0, 10.0, 5.0, 1.0, GEAR)
    d2 = W.gear_step(0.0, 20.0, 5.0, 1.0, GEAR)
    assert abs(float(d2 / d1) - 8.0) < 1e-4


def test_gear_does_not_wear_when_still():
    assert float(W.gear_step(0.0, 50.0, 0.0, 10.0, GEAR)) == 0.0


def test_legacy_wear_and_strength_match_hab_p15():
    """Same numbers as kaggle/go2_body_budget.py: wear += 2^(7.5 T) dt, strength *= exp(-wear/32000)."""
    rng = np.random.default_rng(1)
    s = A.init_state(12, A.LEGACY_PARAMS)
    T, wear, dt = np.zeros(12), np.zeros(12), 0.02
    for _ in range(3000):
        sq = rng.uniform(0.0, 0.8, 12)
        T = np.maximum(0.0, T + dt * (0.57 * sq - T / 10.0))
        wear = wear + np.power(2.0, 7.5 * T) * dt
        s = A.update(s, jnp.sqrt(sq), jnp.zeros(12), dt, A.LEGACY_PARAMS)
    assert np.max(np.abs(np.asarray(s.insulation_used) - wear) / wear) < 2e-3
    assert np.allclose(np.asarray(A.strength(s, A.LEGACY_PARAMS)), np.exp(-wear / 32000.0), rtol=1e-4)


def test_hot_motor_gets_less_torque():
    p = A.ActuatorParams(thermal=MotorThermal(tau_peak=20.0, tau_cont=8.0, time_const=60.0))
    cold = A.init_state(1, p)
    hot = A.init_state(1, p, temp=90.0)
    assert float(A.torque_limit(cold, p)[0]) == 20.0
    assert abs(float(A.torque_limit(hot, p)[0]) - 10.0) < 1e-4


def test_scan_a_long_shift_on_gpu_style_batch():
    p = A.ActuatorParams(thermal=MotorThermal(tau_peak=20.0, tau_cont=8.0, time_const=60.0), insulation=INS, gear=GEAR)

    def shift(tau):
        def body(s, _):
            return A.update(s, tau, jnp.full(12, 3.0), 0.02, p), None
        return jax.lax.scan(body, A.init_state(12, p), None, length=500)[0]

    out = jax.jit(jax.vmap(shift))(jnp.linspace(0.0, 15.0, 64)[:, None] * jnp.ones(12))
    assert out.temp.shape == (64, 12)
    assert bool(jnp.all(jnp.diff(out.gear_used[:, 0]) >= 0))       # more torque, more wear
    assert bool(jnp.all(A.life_left(out) <= 1.0))
