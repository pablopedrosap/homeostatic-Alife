import numpy as np

from bodylayer import calibrate as C
from bodylayer.thermal import MotorThermal, heat_step


def synthetic_log(p, dt=1.0, seconds=3600, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds / dt)
    tau = np.repeat(rng.uniform(0.0, p.tau_peak * 0.7, n // 120 + 1), 120)[:n]   # load changes every 2 min
    T = np.empty(n)
    T[0] = p.t_ambient
    for k in range(n - 1):
        T[k + 1] = float(heat_step(T[k], tau[k] ** 2, dt, p))
    return T + rng.normal(0.0, noise, n), tau


def test_recovers_known_motor_from_noisy_log():
    true = MotorThermal(tau_peak=3.0, tau_cont=1.2, time_const=240.0, t_ambient=24.0, t_max=70.0)
    T, tau = synthetic_log(true)
    T = np.round(T)                                    # integer sensor, like the ST3215 (1 deg C)
    f = C.fit(T, tau, 1.0)
    p = C.to_params(f, tau_peak=3.0, t_max=70.0, t_derate=60.0, t_cutoff=70.0)
    assert abs(p.time_const - 240.0) / 240.0 < 0.15
    assert abs(p.tau_cont - 1.2) / 1.2 < 0.05
    assert abs(p.t_ambient - 24.0) < 1.0
    assert f.sim_rmse < 1.5


def test_resample_irregular_log():
    t = np.cumsum(np.random.default_rng(0).uniform(0.5, 1.5, 200))
    grid, (v,) = C.resample(t, [np.sin(t)], 1.0)
    assert np.allclose(np.diff(grid), 1.0) and len(v) == len(grid)
