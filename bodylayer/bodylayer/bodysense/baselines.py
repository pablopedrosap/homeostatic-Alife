"""Simple hand-made baselines for body sense, scored on the same 200 test arms as the network.

    python -m bodylayer.bodysense.baselines --model results/bodysense_v0/bodysense.pt --out results/bodysense_v0

Is the network's weak-motor / worn-gear detection more than a one-line rule? Each rule uses only what the
arm reports (position, goal, speed, load), over the whole 10-minute life:

  weak motor  peak load: a weaker motor cannot exceed its lower torque limit, so its 99th-percentile |load|
              is lower (score = -p99 |load|)
              stall ratio: a weak motor shows large tracking error at modest load
              (score = p95 |goal - q| / p95 |load|)
  worn gear   friction sign: extra friction opposes motion, so the motor must push harder WITH the motion
              (score = mean of load * sign(speed) while moving). The first version had this sign backwards
              (AUC 0.30, i.e. 0.70 flipped); it was corrected after seeing that result, so treat the
              rule's 0.70 as post hoc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bodylayer.bodysense import model as M
from bodylayer.bodysense import simdata as S
from bodylayer.bodysense.run import auc, evaluate


def rules(obs: dict) -> dict:
    load, err, qd = np.abs(obs["load"]), np.abs(obs["goal"] - obs["q"]), obs["qd"]
    moving = np.abs(qd) > 0.05
    fric = np.where(moving, obs["load"] * np.sign(qd), np.nan)
    return {"weak_peak_load": -np.percentile(load, 99, axis=1),
            "weak_stall_ratio": np.percentile(err, 95, axis=1) / (np.percentile(load, 95, axis=1) + 1e-3),
            "worn_friction_sign": np.nan_to_num(np.nanmean(fric, axis=1), nan=0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/bodysense_v0/bodysense.pt")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/bodysense_v0")
    a = ap.parse_args()
    obs, truth, _ = S.generate(a.n_test, a.seconds, seed=2, workers=a.workers)   # the run.py test set
    weak, worn = truth["strength"][:, 0] < 0.9, truth["friction"][:, 0] > 0.0       # (arms, motors)
    r = rules(obs)
    res = {"weak_motor_auc": {"rule_peak_load": auc(r["weak_peak_load"].ravel(), weak.ravel()),
                              "rule_stall_ratio": auc(r["weak_stall_ratio"].ravel(), weak.ravel())},
           "worn_motor_auc": {"rule_friction_sign": auc(r["worn_friction_sign"].ravel(), worn.ravel())}}
    x = M.features(obs, np.ones(a.n_test))
    net = M.BodySense(x.shape[-1])
    net.load_state_dict(torch.load(a.model))
    net.eval()
    for sensor in (True, False):
        e = evaluate(net, obs, truth, sensor)
        tag = "network_with_sensor" if sensor else "network_without_sensor"
        res["weak_motor_auc"][tag] = e["weak_motor_auc"]
        res["worn_motor_auc"][tag] = e["worn_motor_auc"]
    Path(a.out, "baselines.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
