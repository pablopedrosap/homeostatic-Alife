"""Analysis for BL-1 (docs/prereg/BL1_so101_cost_signals.md), frozen with the pre-registration.

    python tools/analyze_bl1.py <dir with shift_<arm>_s<seed>.json files> [--out bl1_result.json]

Unit of analysis: one training seed (its score is the mean over the shift's 256 worlds).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib

import numpy as np

ARMS = ("aware", "feeling", "effort", "strain")
GATE_REWARD = 8000.0          # aware mean task reward over the 20-minute shift
MIN_SEEDS = 4                 # per arm, or the result is INCOMPLETE
NONINF = 0.95                 # strain must keep >= 95 % of aware's task reward
ALPHA = 0.05


def perm_p(x, y, alternative: str) -> float:
    """Exact permutation test on the difference of means, mean(x) - mean(y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    pooled, n = np.concatenate([x, y]), len(x)
    obs = x.mean() - y.mean()
    diffs = []
    for idx in itertools.combinations(range(len(pooled)), n):
        m = np.zeros(len(pooled), bool)
        m[list(idx)] = True
        diffs.append(pooled[m].mean() - pooled[~m].mean())
    diffs = np.array(diffs)
    eps = 1e-12 * max(1.0, abs(obs))
    if alternative == "greater":
        return float(np.mean(diffs >= obs - eps))
    if alternative == "less":
        return float(np.mean(diffs <= obs + eps))
    return float(np.mean(np.abs(diffs) >= abs(obs) - eps))


def holm(ps: dict[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    order = sorted(ps, key=ps.get)
    out, still = {}, True
    for i, k in enumerate(order):
        still = still and ps[k] <= alpha / (len(order) - i)
        out[k] = still
    return out


def load(d: pathlib.Path):
    per = {a: {} for a in ARMS}
    for f in sorted(d.glob("shift_*_s*.json")):
        arm, seed = f.stem.split("_")[1], int(f.stem.split("_s")[-1])
        if arm in per:
            per[arm][seed] = json.loads(f.read_text())["summary"]
    return per


def analyze(d: pathlib.Path) -> dict:
    per = load(d)
    col = lambda arm, key: [per[arm][s][key] for s in sorted(per[arm])]   # noqa: E731
    keys = ("task_reward", "derated_motor_seconds", "hottest_motor_c", "insulation_used", "mean_effort")
    table = {a: {"seeds": sorted(per[a]), **{k: float(np.mean(col(a, k))) for k in keys if per[a]}} for a in ARMS}
    res = {"table": table}
    if min(len(per[a]) for a in ARMS) < MIN_SEEDS:
        res["verdict"] = "INCOMPLETE"
        return res
    gate = float(np.mean(col("aware", "task_reward"))) >= GATE_REWARD
    res["gate_passed"] = gate
    if not gate:
        res["verdict"] = "VOID"
        return res
    ps = {
        "E1_strain_cooler_than_aware": perm_p(col("strain", "derated_motor_seconds"),
                                              col("aware", "derated_motor_seconds"), "two-sided"),
        "E2_strain_keeps_work": perm_p(col("strain", "task_reward"),
                                       [NONINF * r for r in col("aware", "task_reward")], "greater"),
        "E3_strain_more_work_than_effort": perm_p(col("strain", "task_reward"), col("effort", "task_reward"),
                                                  "two-sided"),
    }
    sig = holm(ps)
    direction = {
        "E1_strain_cooler_than_aware": table["strain"]["derated_motor_seconds"] < table["aware"]["derated_motor_seconds"],
        "E2_strain_keeps_work": True,
        "E3_strain_more_work_than_effort": table["strain"]["task_reward"] > table["effort"]["task_reward"],
    }
    ok = {k: sig[k] and direction[k] for k in ps}
    res.update(p_values=ps, holm_significant=sig, predicted_direction=direction, confirmed=ok)
    if ok["E1_strain_cooler_than_aware"] and ok["E2_strain_keeps_work"]:
        res["verdict"] = "PASS (strong)" if ok["E3_strain_more_work_than_effort"] else "PASS"
    else:
        res["verdict"] = "FAIL"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = analyze(pathlib.Path(a.dir))
    print(json.dumps(res, indent=2))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
