"""Causal test with a *learned* residual hidden unit and optional gating.

For each animal/seed:
  a = channel with the highest training miss rate
  r = 1[target == a] - drive_a          (the residual the unit should correct)
  ridge regression (delta rule, closed form) on the 128 inputs, fit on the fit split
  r_hat = w^T x + b

Conditions:
  1  learned:      drive_a += alpha * r_hat
  2  gate only:    drive_a += alpha * 1[r_hat > tau]
  1+2 learned+gate: drive_a += alpha * r_hat * 1[r_hat > tau]

alpha (and tau) are chosen on the validation split; test is untouched.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREPARED = Path("data/stringer_single_trial/prepared")

ANIMALS = {
    "GT1_2019_04_17_1": 0.0,
    "GT2_2019_04_17_1": 0.0,
    "GT3_2019_04_17_1": 0.5,
    "TX39_2019_05_02_1": 0.0,
    "TX40_2019_05_02_1": 0.5,
}
SEEDS = tuple(range(5))
K = 128
N_CHANNELS = 16
PHI = 11.25 * np.arange(N_CHANNELS)


def random_ids(n, seed, k):
    return np.sort(np.random.default_rng(seed).permutation(n)[:k])


def wiring_channels(spikes_train, theta_train):
    angle = np.deg2rad(2 * theta_train)
    psi = np.mod(
        np.rad2deg(np.arctan2(spikes_train.T @ np.sin(angle), spikes_train.T @ np.cos(angle))) / 2,
        180,
    )
    return np.rint(psi / 11.25).astype(int) % N_CHANNELS


def c1_weights(channels):
    w = np.zeros((len(channels), N_CHANNELS), dtype=np.int64)
    w[np.arange(len(channels)), channels] = 1
    return w


def weights(kind, channels):
    w = np.zeros((len(channels), N_CHANNELS), dtype=np.int64)
    rows = np.arange(len(channels))
    if kind == "C1":
        w[rows, channels] = 1
    elif kind == "C2":
        w[rows, (channels - 1) % N_CHANNELS] = 1
        w[rows, (channels + 1) % N_CHANNELS] = 1
    elif kind == "C3":
        w[rows, channels] = 1
        w[rows, (channels - 1) % N_CHANNELS] = 1
        w[rows, (channels + 1) % N_CHANNELS] = 1
    else:
        raise ValueError(kind)
    return w


def drive(spikes, w):
    fan_in = w.sum(axis=0)
    raw = spikes @ w
    return np.divide(raw, fan_in, out=np.zeros_like(raw, dtype=float), where=fan_in > 0)


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def decode(d):
    vector = d @ np.exp(1j * np.deg2rad(2 * PHI))
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180)


def ridge_delta(x, r, lam=1.0):
    X = np.c_[np.ones(len(x)), x]
    penalty = np.eye(X.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + penalty, X.T @ r)


def apply_unit(d, a, value):
    out = d.copy()
    out[:, a] += value
    return out


def mae_of(d, theta):
    return float(circ_err(theta, decode(d)).mean())


def evaluate_animal(tag, threshold, model):
    responses = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    theta = np.load(PREPARED / f"{tag}_theta.npy")
    n_train = len(theta) // 2
    theta_train, theta_test = theta[:n_train], theta[n_train:]

    train = responses[:n_train]
    mu = np.asarray(train.mean(0), dtype=float)
    sd = np.asarray(train.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0

    rows = []
    for seed in SEEDS:
        ids = random_ids(responses.shape[1], seed, K)
        x_train = ((np.asarray(train[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        channels = wiring_channels(x_train.astype(np.int64), theta_train)
        w = weights(model, channels)
        d_train, d_test = drive(x_train, w), drive(x_test, w)

        target_train = np.rint(theta_train / 11.25).astype(int) % N_CHANNELS
        pred_train = d_train.argmax(1)

        perm = np.random.default_rng(seed).permutation(n_train)
        fit = perm[: int(0.8 * n_train)]
        val = perm[int(0.8 * n_train) :]
        x_fit, d_fit, target_fit, pred_fit = x_train[fit], d_train[fit], target_train[fit], pred_train[fit]

        miss_rates = np.array(
            [((target_fit == a) & (pred_fit != a)).sum() / max(1, (target_fit == a).sum()) for a in range(N_CHANNELS)]
        )
        a = int(miss_rates.argmax())
        y_fit = (target_fit == a).astype(float)
        r_fit = y_fit - d_fit[:, a]
        w_res = ridge_delta(x_fit, r_fit)

        def r_hat(x):
            return np.c_[np.ones(len(x)), x] @ w_res

        r_val = r_hat(x_train[val])
        r_test = r_hat(x_test)

        # 1: learned residual, no gate
        best1 = (0.0, float("inf"))
        for alpha in np.linspace(0, 4, 41):
            mae = mae_of(apply_unit(d_train[val], a, alpha * r_val), theta_train[val])
            if mae < best1[1] - 1e-9:
                best1 = (float(alpha), mae)
        alpha1 = best1[0]
        mae1 = mae_of(apply_unit(d_test, a, alpha1 * r_test), theta_test)

        # 2: gate only
        best2 = (0.0, 0.0, float("inf"))
        for tau in (0.0, 0.05, 0.1, 0.2, 0.3):
            g_val = (r_val > tau).astype(float)
            for alpha in np.linspace(0, 4, 41):
                mae = mae_of(apply_unit(d_train[val], a, alpha * g_val), theta_train[val])
                if mae < best2[2] - 1e-9:
                    best2 = (float(tau), float(alpha), mae)
        tau2, alpha2 = best2[0], best2[1]
        g_test = (r_test > tau2).astype(float)
        mae2 = mae_of(apply_unit(d_test, a, alpha2 * g_test), theta_test)

        # 1+2: learned residual * gate
        best12 = (0.0, 0.0, float("inf"))
        for tau in (0.0, 0.05, 0.1, 0.2, 0.3):
            g_val = (r_val > tau).astype(float)
            for alpha in np.linspace(0, 4, 41):
                mae = mae_of(apply_unit(d_train[val], a, alpha * r_val * g_val), theta_train[val])
                if mae < best12[2] - 1e-9:
                    best12 = (float(tau), float(alpha), mae)
        tau12, alpha12 = best12[0], best12[1]
        g_test12 = (r_test > tau12).astype(float)
        mae12 = mae_of(apply_unit(d_test, a, alpha12 * r_test * g_test12), theta_test)

        mae_base = mae_of(d_test, theta_test)

        rows.append(
            {
                "seed": seed,
                "a": a,
                "model": model,
                "alpha1": alpha1,
                "alpha2": alpha2,
                "tau2": tau2,
                "alpha12": alpha12,
                "tau12": tau12,
                "mae_base": mae_base,
                "mae1": mae1,
                "mae2": mae2,
                "mae12": mae12,
                "delta1": mae1 - mae_base,
                "delta2": mae2 - mae_base,
                "delta12": mae12 - mae_base,
                "gate_rate_test": float(g_test.mean()),
                "gate_rate_test12": float(g_test12.mean()),
                "w_norm": float(np.linalg.norm(w_res[1:])),
                "w_nonzero": int((np.abs(w_res[1:]) > 1e-6).sum()),
                "miss_rate_fit": float(((target_fit == a) & (pred_fit != a)).mean()),
            }
        )
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("C1", "C2", "C3"), default="C1")
    ap.add_argument("--out", default="result_c1_causal_learned.json")
    args = ap.parse_args()

    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold, args.model))

    summary = []
    for r in results:
        s = r["seeds"]
        summary.append(
            {
                "tag": r["tag"],
                **{k: float(np.mean([x[k] for x in s])) for k in ("mae_base", "mae1", "mae2", "mae12", "delta1", "delta2", "delta12", "gate_rate_test", "w_norm", "w_nonzero")},
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for key in ("delta1", "delta2", "delta12"):
        diffs = np.array([x[key] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[key] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / args.out
    out.write_text(json.dumps({"model": args.model, "results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), "learned", round(x["mae1"], 2), "gate", round(x["mae2"], 2), "learned+gate", round(x["mae12"], 2), "gate_rate", round(x["gate_rate_test"], 2))
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
