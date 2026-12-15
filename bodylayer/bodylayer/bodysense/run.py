"""Generate simulated bodies, train the body-sense model, and evaluate it on bodies it never saw.

    python -m bodylayer.bodysense.run --n-train 600 --n-test 200 --out results/bodysense_v0

Development run (not a pre-registered experiment). Test bodies use different random seeds from training.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bodylayer.bodysense import model as M
from bodylayer.bodysense import simdata as S


def auc(score, label):
    """Probability that a random positive scores above a random negative (ties count half)."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def evaluate(net, obs, truth, sensor: bool):
    B = obs["q"].shape[0]
    mask = np.full(B, 1.0 if sensor else 0.0)
    with torch.no_grad():
        pred = M.decode(net(torch.from_numpy(M.features(obs, mask))).numpy())
    T = truth["temp"]
    phys = M.physics_observer(obs, mask)
    hot = T > 50.0
    res = {"temp_mae_c": float(np.abs(pred["temp"] - T).mean()),
           "temp_mae_hot_c": float(np.abs(pred["temp"] - T)[hot].mean()),
           "physics_temp_mae_c": float(np.abs(phys - T).mean()),
           "physics_temp_mae_hot_c": float(np.abs(phys - T)[hot].mean())}
    if sensor:
        res["sensor_temp_mae_c"] = float(np.abs(obs["sensor_temp"] - T).mean())
        res["sensor_temp_mae_hot_c"] = float(np.abs(obs["sensor_temp"] - T)[hot].mean())
    last = slice(-240, None)                                   # final 2 minutes of each 10-minute life
    s_pred, s_true = pred["strength"][:, last].mean(1).ravel(), truth["strength"][:, 0].ravel()
    f_pred, f_true = pred["friction"][:, last].mean(1).ravel(), truth["friction"][:, 0].ravel()
    p_pred, p_true = pred["payload"][:, last].mean(1).ravel(), truth["payload"][:, 0].ravel()
    res.update(weak_motor_auc=auc(-s_pred, s_true < 0.9), worn_motor_auc=auc(f_pred, f_true > 0.0),
               strength_mae=float(np.abs(s_pred - s_true).mean()),
               payload_mae_kg=float(np.abs(p_pred - p_true).mean()),
               payload_mae_kg_baseline_mean=float(np.abs(p_true.mean() - p_true).mean()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/bodysense_v0")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(a.workers)
    rng = np.random.default_rng(0)

    t0 = time.time()
    tr_obs, tr_truth, _ = S.generate(a.n_train, a.seconds, seed=1, workers=a.workers)
    te_obs, te_truth, _ = S.generate(a.n_test, a.seconds, seed=2, workers=a.workers)
    print(f"simulated {a.n_train + a.n_test} bodies x {a.seconds:.0f} s in {time.time() - t0:.0f} s", flush=True)

    y = torch.from_numpy(M.targets(tr_truth))
    X_s = M.features(tr_obs, np.ones(a.n_train))
    X_n = M.features(tr_obs, np.zeros(a.n_train))
    net = M.BodySense(X_s.shape[-1])
    allx = np.concatenate([X_s, X_n]).reshape(-1, X_s.shape[-1])
    net.mu.copy_(torch.from_numpy(allx.mean(0)))
    net.sd.copy_(torch.from_numpy(allx.std(0) + 1e-3))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xs, Xn = torch.from_numpy(X_s), torch.from_numpy(X_n)
    bs = 32
    for ep in range(a.epochs):
        perm = rng.permutation(a.n_train)
        tot = 0.0
        for i in range(0, a.n_train, bs):
            idx = perm[i:i + bs]
            use_sensor = torch.from_numpy(rng.random(len(idx)) < 0.5)[:, None, None]
            x = torch.where(use_sensor, Xs[idx], Xn[idx])            # half the lives with the sensor, half blind
            loss = ((net(x) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        print(f"epoch {ep + 1:3d}  loss {tot / a.n_train:.4f}  ({time.time() - t0:.0f} s)", flush=True)

    net.eval()
    res = {"n_train": a.n_train, "n_test": a.n_test, "seconds": a.seconds, "epochs": a.epochs,
           "with_sensor": evaluate(net, te_obs, te_truth, True),
           "without_sensor": evaluate(net, te_obs, te_truth, False)}
    torch.save(net.state_dict(), out / "bodysense.pt")
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
