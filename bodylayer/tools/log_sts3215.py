"""Bench log for calibrating the thermal model of Feetech STS3215 servos (SO-101 arm or loose servos).

Holds a load pattern and records, once per second, each servo's temperature, current, load and position
to a CSV. Then `fit_sts3215.py` fits the thermal model to it.

    python tools/log_sts3215.py --port /dev/tty.usbmodemXXXX --ids 1 2 --minutes 60 --out bench.csv

Suggested protocol (one servo, horn loaded with a lever and a weight, or pushing against a stop):
  * alternate load and rest so the log shows both heating and cooling, e.g. 8 min loaded / 8 min free,
    for at least an hour (the fit needs ~3 thermal time constants);
  * stop if the servo reaches 65 deg C (its protection trips at 70);
  * a separate short stall test (blocked horn, a few seconds) gives the stall current, which converts
    current to torque (stall current <-> 2.94 N m at 12 V).

Gripper squeeze test (`--goal-offset`): at the start of each loaded phase the goal is set to where the
servo is now plus an offset, e.g. a gripper closed by hand on a cube and then commanded further closed, as
the simulated pick-cube policies do (they saturated the gripper 99.8 % of the time):

    python tools/log_sts3215.py --port ... --ids 6 --goal-offset -100 --load-min 15 --rest-min 10 --minutes 50

After the temperature limit trips, the servo stays off until it cools by `--cooldown` degrees.

This needs the hardware and has not been run yet. The register names are rustypot's STS3215 table
(present_temperature, present_current, present_load, present_position, goal_position).
"""

import argparse
import csv
import time

LOAD, REST = "load", "rest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--ids", type=int, nargs="+", default=[1])
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--load-min", type=float, default=8.0, help="minutes holding the load per cycle")
    ap.add_argument("--rest-min", type=float, default=8.0, help="minutes with torque off per cycle")
    ap.add_argument("--goal", type=int, default=2047, help="raw goal position held while loaded")
    ap.add_argument("--goal-offset", type=int, default=None,
                    help="instead of --goal: hold present position + this many raw steps (gripper squeeze test)")
    ap.add_argument("--max-temp", type=float, default=65.0)
    ap.add_argument("--cooldown", type=float, default=10.0, help="deg C to cool before loading again")
    ap.add_argument("--out", default="sts3215_bench.csv")
    a = ap.parse_args()

    from mujoco_playground.robots.so101.real.bus import FeetechBus

    names = {f"m{i}": i for i in a.ids}
    bus = FeetechBus(a.port, motor_ids=names)
    bus.connect()
    cycle = (a.load_min + a.rest_min) * 60.0
    t0 = time.time()
    phase = None
    cooling_until = None                       # after a trip: stay off until below this temperature
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "id", "temperature_c", "current_raw", "load_raw", "position_raw"])
        try:
            while time.time() - t0 < a.minutes * 60.0:
                t = time.time() - t0
                want = LOAD if (t % cycle) < a.load_min * 60.0 else REST
                if cooling_until is not None:
                    want = REST
                if want != phase:
                    if want == LOAD:
                        if a.goal_offset is None:
                            goals = {n: a.goal for n in names}
                        else:
                            pos = bus.sync_read("present_position")
                            goals = {n: int(pos[n]) + a.goal_offset for n in names}
                        bus.enable_torque()
                        bus.sync_write("goal_position", goals)
                    else:
                        bus.disable_torque()
                    phase = want
                reads = {r: bus.sync_read(r) for r in ("present_temperature", "present_current", "present_load",
                                                         "present_position")}
                for n, mid in names.items():
                    w.writerow([f"{t:.2f}", phase, mid, reads["present_temperature"][n], reads["present_current"][n],
                                reads["present_load"][n], reads["present_position"][n]])
                f.flush()
                hottest = max(reads["present_temperature"].values())
                print(f"t {t:7.0f} s  {phase:4s}  T max {hottest} C", flush=True)
                if cooling_until is None and hottest >= a.max_temp:
                    print("max temperature reached; resting until it cools")
                    bus.disable_torque()
                    phase, cooling_until = REST, a.max_temp - a.cooldown
                elif cooling_until is not None and hottest <= cooling_until:
                    cooling_until = None
                time.sleep(max(0.0, a.period - (time.time() - t0 - t)))
        finally:
            bus.disconnect()


if __name__ == "__main__":
    main()
