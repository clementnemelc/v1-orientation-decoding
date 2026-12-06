"""C2 + multiple learned residual units (one per output channel).

For each animal/seed:
  - C2 baseline (two side votes per neuron)
  - for every channel a, fit a ridge residual unit on the fit split
  - choose alpha/tau for each unit on validation (gated)
  - apply all 16 units to the test drive
Compare baseline vs multi-unit vs best single unit.
"""

from __future__ import annotations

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


def c2_weights(channels):
    w = np.zeros((len(channels), N_CHANNELS), dtype=np.int64)
    rows = np.arange(len(channels))
    w[rows, (channels - 1) % N_CHANNELS] = 1
    w[rows, (channels + 1) % N_CHANNELS] = 1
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


def mae_of(d, theta):
    return float(circ_err(theta, decode(d)).mean())


def ridge_delta(x, r, lam=1.0):
    X = np.c_[np.ones(len(x)), x]
    penalty = np.eye(X.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + penalty, X.T @ r)


def r_hat(x, w):
    return np.c_[np.ones(len(x)), x] @ w


def pick_gate(d_val, theta_val, a, rv, alpha_grid, tau_grid):
    best = (0.0, 0.0, float("inf"))
    for tau in tau_grid:
        g = (rv > tau).astype(float)
        for alpha in alpha_grid:
            d = d_val.copy()
            d[:, a] += alpha * rv * g
            mae = mae_of(d, theta_val)
            if mae < best[2] - 1e-9:
                best = (float(alpha), float(tau), mae)
    return best


def evaluate_animal(tag, threshold):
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
        d_train = drive(x_train, c2_weights(channels))
        d_test = drive(x_test, c2_weights(channels))
        target_train = np.rint(theta_train / 11.25).astype(int) % N_CHANNELS

        perm = np.random.default_rng(seed).permutation(n_train)
        fit = perm[: int(0.8 * n_train)]
        val = perm[int(0.8 * n_train) :]
        x_fit, d_fit, target_fit = x_train[fit], d_train[fit], target_train[fit]
        x_val, d_val, theta_val = x_train[val], d_train[val], theta_train[val]

        mae_base = mae_of(d_test, theta_test)
        units = []
        single = []
        for a in range(N_CHANNELS):
            r_fit = (target_fit == a).astype(float) - d_fit[:, a]
            w = ridge_delta(x_fit, r_fit)
            rv = r_hat(x_val, w)
            alpha, tau, val_mae = pick_gate(d_val, theta_val, a, rv, np.linspace(0, 4, 41), (0.0, 0.05, 0.1, 0.2, 0.3))
            single.append({"a": a, "alpha": alpha, "tau": tau, "val_mae": val_mae})
            if alpha > 0:
                units.append({"a": a, "alpha": alpha, "tau": tau, "r_test": r_hat(x_test, w)})

        d_multi = d_test.copy()
        for u in units:
            d_multi[:, u["a"]] += u["alpha"] * u["r_test"] * (u["r_test"] > u["tau"]).astype(float)
        mae_multi = mae_of(d_multi, theta_test)

        best_single = min(single, key=lambda z: z["val_mae"])
        d_one = d_test.copy()
        # recompute the best single unit's test correction
        a = best_single["a"]
        r_fit = (target_fit == a).astype(float) - d_fit[:, a]
        w = ridge_delta(x_fit, r_fit)
        rt = r_hat(x_test, w)
        d_one[:, a] += best_single["alpha"] * rt * (rt > best_single["tau"]).astype(float)
        mae_one = mae_of(d_one, theta_test)

        rows.append(
            {
                "seed": seed,
                "mae_base": mae_base,
                "mae_multi": mae_multi,
                "mae_best_single": mae_one,
                "delta_multi": mae_multi - mae_base,
                "delta_best_single": mae_one - mae_base,
                "n_units": len(units),
                "units": [{"a": u["a"], "alpha": u["alpha"], "tau": u["tau"]} for u in units],
            }
        )
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold))

    summary = []
    for r in results:
        s = r["seeds"]
        summary.append(
            {
                "tag": r["tag"],
                **{k: float(np.mean([x[k] for x in s])) for k in ("mae_base", "mae_multi", "mae_best_single", "delta_multi", "delta_best_single", "n_units")},
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for key in ("delta_multi", "delta_best_single"):
        diffs = np.array([x[key] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[key] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / "result_c2_multi_unit.json"
    out.write_text(json.dumps({"results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), "multi", round(x["mae_multi"], 2), "best1", round(x["mae_best_single"], 2), "n_units", round(x["n_units"], 1))
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
