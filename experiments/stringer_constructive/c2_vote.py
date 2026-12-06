"""C2: C3 without the centre vote (two side channels only).

C1: preferred channel c          -> +1 to c
C2: preferred channel c          -> +1 to c-1 and c+1 (no c)
C3: preferred channel c          -> +1 to c-1, c, c+1

Protocol matches the C1/C3 single-trial comparison:
  Stringer prepared data, 5 animals, k=128, seeds 0-4,
  first half train / second half test, z-score on train only,
  stage-1 per-animal threshold (GT1/GT2/TX39 = 0.0; GT3/TX40 = 0.5).

Outputs:
  experiments/stringer_constructive/result_c2.json
  experiments/stringer_constructive/C2_REPORT.md
"""

from __future__ import annotations

import json
import math
import time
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
METHODS = ("C1", "C2", "C3")


def circular_error(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def signed_error(true, pred):
    return (np.asarray(pred) - np.asarray(true) + 90) % 180 - 90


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


def decode(spikes, w):
    fan_in = w.sum(axis=0)
    drive = spikes @ w
    drive = np.divide(drive, fan_in, out=np.zeros_like(drive, dtype=float), where=fan_in > 0)
    vector = drive @ np.exp(1j * np.deg2rad(2 * PHI))
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180)


def evaluate_animal(tag, threshold, seeds):
    responses = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    theta = np.load(PREPARED / f"{tag}_theta.npy")
    n_train = len(theta) // 2
    theta_train, theta_test = theta[:n_train], theta[n_train:]

    t0 = time.perf_counter()
    train = responses[:n_train]
    mu = np.asarray(train.mean(0), dtype=float)
    sd = np.asarray(train.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0

    per_seed = []
    for seed in seeds:
        ids = random_ids(responses.shape[1], seed, K)
        x_train = ((np.asarray(train[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(np.int64)

        t1 = time.perf_counter()
        channels = wiring_channels(x_train, theta_train)
        row = {"seed": seed, "active_test": float(x_test.sum(1).mean())}
        for kind in METHODS:
            w = weights(kind, channels)
            pred = decode(x_test, w)
            err = circular_error(theta_test, pred)
            signed = signed_error(theta_test, pred)
            row[kind] = {
                "mae": float(err.mean()),
                "bias": float(signed.mean()),
                "std": float(signed.std()),
                "p50": float(np.percentile(err, 50)),
                "p90": float(np.percentile(err, 90)),
                "p95": float(np.percentile(err, 95)),
                "p99": float(np.percentile(err, 99)),
                "frac_gt30": float((err > 30).mean()),
                "frac_gt45": float((err > 45).mean()),
                "fan_in_min": int(w.sum(0).min()),
                "fan_in_max": int(w.sum(0).max()),
                "synapses_per_neuron": int(w.sum(1).mean()),
            }
            row[f"pred_{kind}"] = pred

        err_c1 = circular_error(theta_test, row["pred_C1"])
        err_c2 = circular_error(theta_test, row["pred_C2"])
        active = x_test.sum(1)
        bad = (err_c2 - err_c1) > 45
        good = (err_c1 - err_c2) > 45
        low = active <= np.median(active)
        row["flip_bad"] = float(bad.mean())
        row["flip_good"] = float(good.mean())
        row["flip_bad_low_active"] = float(bad[low].mean()) if low.any() else 0.0
        row["flip_bad_high_active"] = float(bad[~low].mean()) if (~low).any() else 0.0
        row["build_decode_s"] = time.perf_counter() - t1
        per_seed.append(row)

    summary = {}
    for kind in METHODS:
        mae = np.array([r[kind]["mae"] for r in per_seed])
        bias = np.array([r[kind]["bias"] for r in per_seed])
        std = np.array([r[kind]["std"] for r in per_seed])
        summary[kind] = {
            "mae_mean": float(mae.mean()),
            "mae_se": float(mae.std(ddof=1) / math.sqrt(len(mae))) if len(mae) > 1 else 0.0,
            "bias_mean": float(bias.mean()),
            "std_mean": float(std.mean()),
            "per_seed_mae": [float(x) for x in mae],
            "p50_mean": float(np.mean([r[kind]["p50"] for r in per_seed])),
            "p90_mean": float(np.mean([r[kind]["p90"] for r in per_seed])),
            "p95_mean": float(np.mean([r[kind]["p95"] for r in per_seed])),
            "p99_mean": float(np.mean([r[kind]["p99"] for r in per_seed])),
            "frac_gt30_mean": float(np.mean([r[kind]["frac_gt30"] for r in per_seed])),
            "frac_gt45_mean": float(np.mean([r[kind]["frac_gt45"] for r in per_seed])),
            "synapses_per_neuron": int(per_seed[0][kind]["synapses_per_neuron"]),
            "fan_in_min": int(per_seed[0][kind]["fan_in_min"]),
            "fan_in_max": int(per_seed[0][kind]["fan_in_max"]),
        }

    flip_summary = {
        "c2_worse_than_c1_by_45": float(np.mean([r["flip_bad"] for r in per_seed])),
        "c2_better_than_c1_by_45": float(np.mean([r["flip_good"] for r in per_seed])),
        "c2_worse_45_low_active": float(np.mean([r["flip_bad_low_active"] for r in per_seed])),
        "c2_worse_45_high_active": float(np.mean([r["flip_bad_high_active"] for r in per_seed])),
    }

    # error examples where C2 is much worse than C1
    examples = []
    for r in per_seed:
        diff = circular_error(theta_test, r["pred_C2"]) - circular_error(theta_test, r["pred_C1"])
        for idx in np.argsort(-diff)[:3]:
            if diff[idx] <= 5:
                continue
            examples.append(
                {
                    "seed": r["seed"],
                    "test_index": int(idx),
                    "true": float(theta_test[idx]),
                    "pred_C1": float(r["pred_C1"][idx]),
                    "pred_C2": float(r["pred_C2"][idx]),
                    "pred_C3": float(r["pred_C3"][idx]),
                    "err_C1": float(circular_error(theta_test[idx], r["pred_C1"][idx])),
                    "err_C2": float(circular_error(theta_test[idx], r["pred_C2"][idx])),
                    "active": int(x_test[idx].sum()),
                }
            )

    by_angle = {}
    for kind in METHODS:
        vals = []
        for b in range(N_CHANNELS):
            lo, hi = b * 11.25, (b + 1) * 11.25
            mask = (theta_test >= lo) & (theta_test < hi if b < N_CHANNELS - 1 else theta_test <= hi)
            if not mask.any():
                vals.append(None)
                continue
            vals.append(float(np.mean([circular_error(theta_test[mask], r[f"pred_{kind}"][mask]).mean() for r in per_seed])))
        by_angle[kind] = vals

    clean_seeds = []
    for r in per_seed:
        clean_seeds.append({k: v for k, v in r.items() if not k.startswith("pred_")})

    return {
        "tag": tag,
        "threshold": threshold,
        "trials": int(len(theta)),
        "train": int(n_train),
        "neurons": int(responses.shape[1]),
        "per_seed": clean_seeds,
        "summary": summary,
        "flip": flip_summary,
        "by_angle": by_angle,
        "examples": examples[:8],
        "load_preprocess_s": time.perf_counter() - t0 - sum(r["build_decode_s"] for r in per_seed),
        "build_decode_s": sum(r["build_decode_s"] for r in per_seed),
    }


def main() -> None:
    t0 = time.perf_counter()
    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold, SEEDS))
    total = time.perf_counter() - t0

    # paired C2-C1 / C2-C3 at animal level (5 animals, df=4)
    T975_DF4 = 2.776
    paired = {}
    for a, b in (("C2", "C1"), ("C2", "C3"), ("C3", "C1")):
        diffs = np.array([r["summary"][a]["mae_mean"] - r["summary"][b]["mae_mean"] for r in results])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[f"{a}-{b}"] = {
            "mean": float(diffs.mean()),
            "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)],
            "per_animal": [float(x) for x in diffs],
        }

    # by-angle error (all animals/seeds pooled)
    by_angle = {}
    for kind in METHODS:
        vals = []
        for b in range(N_CHANNELS):
            xs = [r["by_angle"][kind][b] for r in results if r["by_angle"][kind][b] is not None]
            vals.append(float(np.mean(xs)) if xs else None)
        by_angle[kind] = vals

    payload = {
        "protocol": {
            "data": "Stringer prepared sresp",
            "animals": list(ANIMALS),
            "thresholds": ANIMALS,
            "k": K,
            "seeds": list(SEEDS),
            "channels": N_CHANNELS,
            "definitions": {
                "C1": "preferred channel only",
                "C2": "two side channels (c-1, c+1), no centre",
                "C3": "centre + two sides",
            },
        },
        "results": [
            {k: v for k, v in r.items() if k not in ("per_seed",)} for r in results
        ],
        "per_seed": {r["tag"]: r["per_seed"] for r in results},
        "paired": paired,
        "runtime_seconds": {"total": total, "per_animal": {r["tag"]: r["load_preprocess_s"] + r["build_decode_s"] for r in results}},
        "by_angle_mae": by_angle,
    }
    out = HERE / "result_c2.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}  total={total:.1f}s")
    for r in results:
        s = r["summary"]
        print(
            f"{r['tag']}: C1 {s['C1']['mae_mean']:.2f}  C2 {s['C2']['mae_mean']:.2f}  "
            f"C3 {s['C3']['mae_mean']:.2f}  (C2-C1 {s['C2']['mae_mean']-s['C1']['mae_mean']:+.2f})"
        )


if __name__ == "__main__":
    main()
