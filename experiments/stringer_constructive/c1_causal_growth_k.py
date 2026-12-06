"""Causal test with configurable top-k and hidden feature.

Usage examples:
  python c1_causal_growth_k.py --topk 10 --feature mean --wmax 2
  python c1_causal_growth_k.py --topk 10 --feature conj --thresh 5 --wmax 4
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
MARGIN = 0.2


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


def top_inputs(x_fit, mask, k):
    base = x_fit.mean(0)
    fire = x_fit[mask].mean(0)
    lift = fire - base
    return np.argsort(-lift)[:k], lift


def feature(x, b, kind, thresh):
    if kind == "mean":
        return x[:, b].mean(1)
    return (x[:, b].sum(1) >= thresh).astype(float)


def pick_weight(d_val, target_val, a, h_val, positive, wmax):
    grid = np.linspace(0, wmax, 41) if positive else np.linspace(-wmax, 0, 41)
    best_w, best_mae = 0.0, float("inf")
    for w in grid:
        d = d_val.copy()
        d[:, a] += w * h_val
        mae = float(circ_err(target_val, decode(d)).mean())
        if mae < best_mae - 1e-9:
            best_mae, best_w = mae, float(w)
    return best_w, best_mae


def evaluate_animal(tag, threshold, topk, kind, thresh, wmax, model):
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
        w = weights(model, channels)
        d_train, d_test = drive(x_train, w), drive(x_test, w)

        target_train = np.rint(theta_train / 11.25).astype(int) % N_CHANNELS
        pred_train = d_train.argmax(1)

        perm = np.random.default_rng(seed).permutation(n_train)
        fit = perm[: int(0.8 * n_train)]
        val = perm[int(0.8 * n_train) :]
        x_fit, d_fit, target_fit, pred_fit = x_train[fit], d_train[fit], target_train[fit], pred_train[fit]
        wrong = d_fit.copy()
        wrong[np.arange(len(target_fit)), target_fit] = -np.inf
        margin_fit = wrong.max(1) - d_fit[np.arange(len(target_fit)), target_fit]

        miss_rates = np.array(
            [((target_fit == a) & (pred_fit != a)).sum() / max(1, (target_fit == a).sum()) for a in range(N_CHANNELS)]
        )
        a_m = int(miss_rates.argmax())
        miss_mask = (target_fit == a_m) & (pred_fit != a_m)
        b_m, _ = top_inputs(x_fit, miss_mask, topk)

        over_rates = np.array(
            [
                ((pred_fit == a) & (target_fit != a) & (margin_fit > MARGIN)).sum()
                / max(1, (target_fit != a).sum())
                for a in range(N_CHANNELS)
            ]
        )
        a_o = int(over_rates.argmax())
        over_mask = (pred_fit == a_o) & (target_fit != a_o) & (margin_fit > MARGIN)
        b_o, _ = top_inputs(x_fit, over_mask, topk)

        h_train = feature(x_train, b_m, kind, thresh)
        h_test_m = feature(x_test, b_m, kind, thresh)
        g_train = feature(x_train, b_o, kind, thresh)
        g_test_o = feature(x_test, b_o, kind, thresh)

        w_m, _ = pick_weight(d_train[val], target_train[val], a_m, h_train[val], True, wmax)
        w_o, _ = pick_weight(d_train[val], target_train[val], a_o, g_train[val], False, wmax)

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

        cov_m = float(x_fit[miss_mask][:, b_m].sum(1).mean()) if miss_mask.any() else 0.0
        cov_o = float(x_fit[over_mask][:, b_o].sum(1).mean()) if over_mask.any() else 0.0
        act_m = float(x_fit[miss_mask].sum(1).mean()) if miss_mask.any() else 0.0

        rows.append(
            {
                "seed": seed,
                "a_miss": a_m,
                "a_over": a_o,
                "w_miss": w_m,
                "w_over": w_o,
                "topk": topk,
                "model": model,
                "feature": kind,
                "thresh": thresh if kind == "conj" else None,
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
                "coverage_miss": cov_m,
                "coverage_over": cov_o,
                "active_count_miss": act_m,
            }
        )
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("C1", "C2", "C3"), default="C1")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--feature", choices=("mean", "conj"), default="mean")
    ap.add_argument("--thresh", type=int, default=5)
    ap.add_argument("--wmax", type=float, default=2.0)
    ap.add_argument("--out", default="result_c1_causal_growth_k.json")
    args = ap.parse_args()

    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold, args.topk, args.feature, args.thresh, args.wmax, args.model))

    summary = []
    for r in results:
        s = r["seeds"]
        summary.append(
            {
                "tag": r["tag"],
                **{k: float(np.mean([x[k] for x in s])) for k in ("mae_base", "mae_miss", "mae_over", "mae_both", "delta_miss", "delta_over", "delta_both", "coverage_miss", "coverage_over", "active_count_miss")},
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for key in ("delta_miss", "delta_over", "delta_both"):
        diffs = np.array([x[key] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[key] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    payload = {"model": args.model, "topk": args.topk, "feature": args.feature, "thresh": args.thresh, "wmax": args.wmax, "results": results, "summary": summary, "paired": paired}
    out = HERE / args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), "miss", round(x["mae_miss"], 2), "over", round(x["mae_over"], 2),
              "cov_m", round(x["coverage_miss"], 1), "act_m", round(x["active_count_miss"], 1))
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
