"""Per-error statistics for the C1/C2/C3 Stringer decoders.

For every test trial:
  a = which output channel is wrong (target channel vs predicted / over-active channel)
  b = which input neurons fired on that trial

Outputs (per animal/seed and aggregated):
  - confusion matrix (target channel x predicted channel)
  - per-output miss / over-excite rates at a drive threshold tau
  - per-output top-k input neurons (subset index + original neuron id) for miss and over-excite
  - a few example error trials with the active inputs and their preferred channels

This is the statistics layer needed before adding hidden units that connect (a, b).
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


def weights(kind, channels):
    k = len(channels)
    w = np.zeros((k, N_CHANNELS), dtype=np.int64)
    rows = np.arange(k)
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


def circular_error(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def evaluate(tag, threshold, seeds, kind, tau, topk, margin_thr):
    responses = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    theta = np.load(PREPARED / f"{tag}_theta.npy")
    n_train = len(theta) // 2
    theta_train, theta_test = theta[:n_train], theta[n_train:]

    train = responses[:n_train]
    mu = np.asarray(train.mean(0), dtype=float)
    sd = np.asarray(train.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0

    per_seed = []
    for seed in seeds:
        ids = random_ids(responses.shape[1], seed, K)
        x_train = ((np.asarray(train[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)
        channels = wiring_channels(x_train, theta_train)
        w = weights(kind, channels)
        d = drive(x_test, w)

        target = np.rint(theta_test / 11.25).astype(int) % N_CHANNELS
        pred = d.argmax(1)
        target_drive = d[np.arange(len(target)), target]
        wrong = d.copy()
        wrong[np.arange(len(target)), target] = -np.inf
        max_wrong = wrong.max(1)
        max_wrong_channel = wrong.argmax(1)

        if tau is None:
            # winner-based: the target channel lost (miss) and a wrong channel won (over-excite)
            miss = pred != target
            over = (pred != target) & ((max_wrong - target_drive) > margin_thr)
        else:
            miss = target_drive < tau
            over = max_wrong > tau
        err = pred != target
        margin = max_wrong - target_drive

        confusion = np.bincount(target * N_CHANNELS + pred, minlength=N_CHANNELS**2).reshape(N_CHANNELS, N_CHANNELS)

        per_output = []
        for a in range(N_CHANNELS):
            if tau is None:
                miss_mask = (target == a) & (pred != a)
                over_mask = (pred == a) & (target != a) & (margin > margin_thr)
            else:
                miss_mask = (target == a) & miss
                over_mask = (target != a) & (d[:, a] > tau)
            n_miss = int(miss_mask.sum())
            n_over = int(over_mask.sum())
            base = x_test.mean(0)
            fire_miss = x_test[miss_mask].mean(0) if n_miss else np.zeros(K)
            fire_over = x_test[over_mask].mean(0) if n_over else np.zeros(K)
            lift_miss = fire_miss - base
            lift_over = fire_over - base
            top_miss = np.argsort(-lift_miss)[:topk]
            top_over = np.argsort(-lift_over)[:topk]
            per_output.append(
                {
                    "channel": a,
                    "target_trials": int((target == a).sum()),
                    "miss": n_miss,
                    "over": n_over,
                    "miss_rate": float(n_miss / max(1, (target == a).sum())),
                    "over_rate": float(n_over / max(1, (target != a).sum())),
                    "miss_inputs": [
                        {
                            "subset_index": int(j),
                            "original_id": int(ids[j]),
                            "fire_rate_miss": float(fire_miss[j]),
                            "fire_rate_base": float(base[j]),
                            "lift": float(lift_miss[j]),
                        }
                        for j in top_miss
                    ],
                    "over_inputs": [
                        {
                            "subset_index": int(j),
                            "original_id": int(ids[j]),
                            "fire_rate_over": float(fire_over[j]),
                            "fire_rate_base": float(base[j]),
                            "lift": float(lift_over[j]),
                        }
                        for j in top_over
                    ],
                }
            )

        # examples: largest target miss / largest wrong drive
        examples = []
        for idx in np.argsort(-(max_wrong - target_drive))[:3]:
            active = np.flatnonzero(x_test[idx])
            examples.append(
                {
                    "seed": seed,
                    "test_index": int(idx),
                    "true": float(theta_test[idx]),
                    "target_channel": int(target[idx]),
                    "pred_channel": int(pred[idx]),
                    "target_drive": float(target_drive[idx]),
                    "max_wrong": float(max_wrong[idx]),
                    "max_wrong_channel": int(max_wrong_channel[idx]),
                    "miss": bool(miss[idx]),
                    "over": bool(over[idx]),
                    "active_count": int(len(active)),
                    "active_subset": active.tolist(),
                    "active_channels": [int(channels[j]) for j in active],
                }
            )

        per_seed.append(
            {
                "seed": seed,
                "confusion": confusion.tolist(),
                "miss_rate": float(miss.mean()),
                "over_rate": float(over.mean()),
                "error_rate": float(err.mean()),
                "margin_p50": float(np.percentile(margin, 50)),
                "margin_p90": float(np.percentile(margin, 90)),
                "per_output": per_output,
                "examples": examples,
            }
        )

    # aggregate per-output across seeds
    agg = []
    for a in range(N_CHANNELS):
        miss = float(np.mean([s["per_output"][a]["miss_rate"] for s in per_seed]))
        over = float(np.mean([s["per_output"][a]["over_rate"] for s in per_seed]))
        agg.append({"channel": a, "miss_rate": miss, "over_rate": over})

    return {
        "tag": tag,
        "threshold": threshold,
        "model": kind,
        "tau": tau,
        "trials": int(len(theta)),
        "train": int(n_train),
        "neurons": int(responses.shape[1]),
        "per_seed": per_seed,
        "per_output": agg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="C1", choices=("C1", "C2", "C3"))
    ap.add_argument("--tau", type=float, default=None, help="absolute drive threshold; default winner-based")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.0, help="only count a wrong winner as over-excite if max_wrong-target_drive exceeds this")
    args = ap.parse_args()

    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate(tag, threshold, tuple(range(args.seeds)), args.model, args.tau, args.topk, args.margin))

    out = HERE / f"result_{args.model.lower()}_error_stats.json"
    out.write_text(json.dumps({"model": args.model, "tau": args.tau, "topk": args.topk, "margin": args.margin, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)

    for r in results:
        print(r["tag"], "miss", round(float(np.mean([s["miss_rate"] for s in r["per_seed"]])), 3),
              "over", round(float(np.mean([s["over_rate"] for s in r["per_seed"]])), 3),
              "err", round(float(np.mean([s["error_rate"] for s in r["per_seed"]])), 3))


if __name__ == "__main__":
    main()
