"""Fit the thermal model to a bench log from `log_sts3215.py`.

    python tools/fit_sts3215.py bench.csv --id 1 --stall-current 900

Prints the fitted parameters and the prediction error. Current is used in place of torque (heating is
I^2 R either way); --stall-current (raw units, from a short blocked-horn test) converts it to N m.
"""

import argparse
import csv

import numpy as np

from bodylayer import calibrate as C

STALL_TORQUE = 2.94   # N m, STS3215 at 12 V (datasheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--stall-current", type=float, required=True)
    ap.add_argument("--t-max", type=float, default=70.0)
    ap.add_argument("--dt", type=float, default=1.0)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv)) if int(r["id"]) == a.id]
    t = np.array([float(r["t"]) for r in rows])
    T = np.array([float(r["temperature_c"]) for r in rows])
    cur = np.array([abs(float(r["current_raw"])) for r in rows])
    grid, (T_g, cur_g) = C.resample(t, [T, cur], a.dt)
    tau = cur_g / a.stall_current * STALL_TORQUE
    fit = C.fit(T_g, tau, a.dt)
    p = C.to_params(fit, tau_peak=STALL_TORQUE, t_max=a.t_max, t_derate=a.t_max - 5.0, t_cutoff=a.t_max)
    print(f"samples {len(T_g)} over {grid[-1] - grid[0]:.0f} s")
    print(f"time constant  {fit.time_const:8.1f} s")
    print(f"ambient        {fit.t_ambient:8.1f} C")
    print(f"tau_cont       {p.tau_cont:8.3f} N m  ({p.tau_cont / STALL_TORQUE:.0%} of stall)")
    print(f"fit error      {fit.sim_rmse:8.2f} C (free-running simulation), {fit.rmse:.2f} C one step ahead")
    print(f"\nMotorThermal(tau_peak={STALL_TORQUE}, tau_cont={p.tau_cont:.3f}, time_const={fit.time_const:.1f}, "
          f"t_ambient={fit.t_ambient:.1f}, t_max={a.t_max}, t_derate={a.t_max - 5.0}, t_cutoff={a.t_max})")


if __name__ == "__main__":
    main()
