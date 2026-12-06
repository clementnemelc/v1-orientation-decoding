"""Causal test: add one miss unit and one over-excite unit to C1.

Selection uses only the training half (80% fit / 20% validation); test is untouched.
For each animal/seed:
  - a_m = channel with the highest training miss rate
  - b_m = top-k inputs by lift on training miss trials
  - h = mean activity of b (soft conjunction)
  - add w_m * h to channel a_m's drive; choose w_m on validation
  - same for a_o / b_o with an inhibitory weight (over-excite)
Evaluate baseline C1 vs C1+miss vs C1+over vs C1+both on the test half.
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
TOPK = 5
MARGIN = 0.2
FEATURE = "conj"
THRESH = 3
WMAX = 4


def feature(x, b):
    if FEATURE == "mean":
        return x[:, b].mean(1)
    return (x[:, b].sum(1) >= THRESH).astype(float)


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


def drive(spikes, w):
    fan_in = w.sum(axis=0)
    raw = spikes @ w
    return np.divide(raw, fan_in, out=np.zeros_like(raw, dtype=float), where=fan_in > 0)


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def decode(d):
    vector = d @ np.exp(1j * np.deg2rad(2 * PHI))
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180)


def top_inputs(x_fit, mask, k):
    base = x_fit.mean(0)
    fire = x_fit[mask].mean(0)
    lift = fire - base
    return np.argsort(-lift)[:k], lift


def pick_weight(d_val, target_val, a, h_val, grid):
    best_w, best_mae = 0.0, float("inf")
    for w in grid:
        d = d_val.copy()
        d[:, a] += w * h_val
        mae = float(circ_err(target_val, decode(d)).mean())
        if mae < best_mae - 1e-9:
            best_mae, best_w = mae, float(w)
    return best_w, best_mae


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
        x_train = ((np.asarray(train[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)
        channels = wiring_channels(x_train, theta_train)
        w = c1_weights(channels)
        d_train, d_test = drive(x_train, w), drive(x_test, w)

        target_train = np.rint(theta_train / 11.25).astype(int) % N_CHANNELS
        target_test = np.rint(theta_test / 11.25).astype(int) % N_CHANNELS
        pred_train = d_train.argmax(1)
        pred_test = d_test.argmax(1)

        # fit/validation split inside the training half
        perm = np.random.default_rng(seed).permutation(n_train)
        fit = perm[: int(0.8 * n_train)]
        val = perm[int(0.8 * n_train) :]
        x_fit, d_fit, target_fit, pred_fit = x_train[fit], d_train[fit], target_train[fit], pred_train[fit]
        wrong = d_fit.copy()
        wrong[np.arange(len(target_fit)), target_fit] = -np.inf
        margin_fit = wrong.max(1) - d_fit[np.arange(len(target_fit)), target_fit]

        # miss channel / inputs
        miss_rates = np.array(
            [((target_fit == a) & (pred_fit != a)).sum() / max(1, (target_fit == a).sum()) for a in range(N_CHANNELS)]
        )
        a_m = int(miss_rates.argmax())
        miss_mask = (target_fit == a_m) & (pred_fit != a_m)
        b_m, _ = top_inputs(x_fit, miss_mask, TOPK)

        # over channel / inputs
        over_rates = np.array(
            [
                ((pred_fit == a) & (target_fit != a) & (margin_fit > MARGIN)).sum()
                / max(1, (target_fit != a).sum())
                for a in range(N_CHANNELS)
            ]
        )
        a_o = int(over_rates.argmax())
        over_mask = (pred_fit == a_o) & (target_fit != a_o) & (margin_fit > MARGIN)
        b_o, _ = top_inputs(x_fit, over_mask, TOPK)

        # hidden features: mean activity of the selected inputs
        h_train = feature(x_train, b_m)
        h_val = h_train[val]
        h_test_m = feature(x_test, b_m)
        g_train = feature(x_train, b_o)
        g_val = g_train[val]
        g_test_o = feature(x_test, b_o)

        w_m, _ = pick_weight(d_train[val], target_train[val], a_m, h_val, np.linspace(0, WMAX, 41))
        w_o, _ = pick_weight(d_train[val], target_train[val], a_o, g_val, np.linspace(-WMAX, 0, 41))

        mae_base = float(circ_err(theta_test, decode(d_test)).mean())

        d_m = d_test.copy()
        d_m[:, a_m] += w_m * h_test_m
        mae_m = float(circ_err(theta_test, decode(d_m)).mean())

        d_o = d_test.copy()
        d_o[:, a_o] += w_o * g_test_o
        mae_o = float(circ_err(theta_test, decode(d_o)).mean())

        d_both = d_test.copy()
        d_both[:, a_m] += w_m * h_test_m
        d_both[:, a_o] += w_o * g_test_o
        mae_both = float(circ_err(theta_test, decode(d_both)).mean())

        rows.append(
            {
                "seed": seed,
                "a_miss": a_m,
                "a_over": a_o,
                "w_miss": w_m,
                "w_over": w_o,
                "k": TOPK,
                "b_miss_subset": b_m.tolist(),
                "b_over_subset": b_o.tolist(),
                "mae_base": mae_base,
                "mae_miss": mae_m,
                "mae_over": mae_o,
                "mae_both": mae_both,
                "delta_miss": mae_m - mae_base,
                "delta_over": mae_o - mae_base,
                "delta_both": mae_both - mae_base,
                "miss_events_fit": int(miss_mask.sum()),
                "over_events_fit": int(over_mask.sum()),
            }
        )
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold))

    # average over seeds per animal, then paired stats over animals
    summary = []
    for r in results:
        s = r["seeds"]
        summary.append(
            {
                "tag": r["tag"],
                **{k: float(np.mean([x[k] for x in s])) for k in ("mae_base", "mae_miss", "mae_over", "mae_both", "delta_miss", "delta_over", "delta_both")},
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for key in ("delta_miss", "delta_over", "delta_both"):
        diffs = np.array([x[key] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[key] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / "result_c1_causal_growth_conj.json"
    out.write_text(json.dumps({"topk": TOPK, "margin": MARGIN, "feature": FEATURE, "thresh": THRESH, "results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), "miss", round(x["mae_miss"], 2), "over", round(x["mae_over"], 2), "both", round(x["mae_both"], 2))
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
