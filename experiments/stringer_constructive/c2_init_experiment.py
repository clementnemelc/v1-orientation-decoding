"""Initialization experiment on the main 5 animals.

Groups:
  C2 baseline
  C2 + 16 units (C2 frozen; only the units trained)
  16 units from scratch (no C2 base), same epochs

Target test MAE = 14 deg. Record first epoch reaching it and final test MAE.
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
    "GT2_2019_04_17_1": 0.0,
    "GT3_2019_04_17_1": 0.5,
    "TX38_2019_05_02_2": 0.0,
    "TX39_2019_05_02_1": 0.0,
    "TX40_2019_05_02_1": 0.5,
}
SEEDS = tuple(range(5))
K = 128
N_CHANNELS = 16
PHI = 11.25 * np.arange(N_CHANNELS)
E = np.c_[np.cos(np.deg2rad(2 * PHI)), np.sin(np.deg2rad(2 * PHI))]
EPOCHS = 200
TARGET = 14.0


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
    v = d @ E
    return np.mod(np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) / 2, 180)


def mae_of(d, theta):
    return float(circ_err(theta, decode(d)).mean())


def target_vec(theta):
    a = np.deg2rad(2 * theta)
    return np.c_[np.cos(a), np.sin(a)]


def train_model(x_train, d_base_train, theta_train, x_test, d_base_test, theta_test, seed, epochs=EPOCHS, lr=1e-3):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (K, N_CHANNELS))
    b = np.zeros(N_CHANNELS)
    alpha = np.full(N_CHANNELS, 0.1)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    ma, va = np.zeros_like(alpha), np.zeros_like(alpha)
    y = target_vec(theta_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    curve = []

    for epoch in range(1, epochs + 1):
        h = x_train @ W + b
        d = d_base_train + alpha * h
        v = d @ E
        norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        u = v / norm
        du = -y / len(y)
        dv = (du - u * np.sum(du * u, axis=1, keepdims=True)) / norm
        d_drive = dv @ E.T
        d_alpha = np.sum(d_drive * h, axis=0)
        d_h = d_drive * alpha[None, :]
        dW = x_train.T @ d_h + 1e-4 * W
        db = np.sum(d_h, axis=0)

        for param, grad, m, vv in ((W, dW, mW, vW), (b, db, mb, vb), (alpha, d_alpha, ma, va)):
            m *= beta1
            m += (1 - beta1) * grad
            vv *= beta2
            vv += (1 - beta2) * grad * grad
            mhat = m / (1 - beta1**epoch)
            vhat = vv / (1 - beta2**epoch)
            param -= lr * mhat / (np.sqrt(vhat) + eps)

        d_test = d_base_test + alpha * (x_test @ W + b)
        curve.append(mae_of(d_test, theta_test))

    final_mae = curve[-1]
    first = next((i + 1 for i, v in enumerate(curve) if v <= TARGET), None)
    return {"curve": curve, "final": final_mae, "first_target": first, "W": W, "b": b, "alpha": alpha}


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

        mae_base = mae_of(d_test, theta_test)
        t0 = time.perf_counter()
        with_base = train_model(x_train, d_train, theta_train, x_test, d_test, theta_test, seed)
        scratch = train_model(x_train, np.zeros_like(d_train), theta_train, x_test, np.zeros_like(d_test), theta_test, seed)
        train_s = time.perf_counter() - t0

        rows.append(
            {
                "seed": seed,
                "mae_base": mae_base,
                "with_base_final": with_base["final"],
                "scratch_final": scratch["final"],
                "with_base_epoch14": with_base["first_target"],
                "scratch_epoch14": scratch["first_target"],
                "with_base_curve": with_base["curve"],
                "scratch_curve": scratch["curve"],
                "train_s": train_s,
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
        wb = np.array([x["with_base_final"] for x in s])
        sc = np.array([x["scratch_final"] for x in s])
        wb_e = [x["with_base_epoch14"] for x in s]
        sc_e = [x["scratch_epoch14"] for x in s]
        summary.append(
            {
                "tag": r["tag"],
                "mae_base": float(np.mean([x["mae_base"] for x in s])),
                "with_base_final": float(wb.mean()),
                "scratch_final": float(sc.mean()),
                "delta_final": float((wb - sc).mean()),
                "with_base_epoch14_mean": float(np.mean([x for x in wb_e if x is not None])) if any(x is not None for x in wb_e) else None,
                "scratch_epoch14_mean": float(np.mean([x for x in sc_e if x is not None])) if any(x is not None for x in sc_e) else None,
                "with_base_epoch14_n": int(sum(x is not None for x in wb_e)),
                "scratch_epoch14_n": int(sum(x is not None for x in sc_e)),
            }
        )

    # pre-registered criterion at animal level
    for x in summary:
        better_final = x["delta_final"] <= -1.0
        if x["with_base_epoch14_mean"] is not None and x["scratch_epoch14_mean"] is not None:
            faster = x["with_base_epoch14_mean"] <= 0.5 * x["scratch_epoch14_mean"]
            not_worse = x["delta_final"] <= 1.0
            x["criterion"] = bool(better_final or (faster and not_worse))
        else:
            x["criterion"] = bool(better_final)

    T975_DF4 = 2.776
    diffs = np.array([x["delta_final"] for x in summary])
    se = diffs.std(ddof=1) / math.sqrt(len(diffs))
    paired = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    payload = {
        "target": TARGET,
        "epochs": EPOCHS,
        "results": results,
        "summary": summary,
        "paired": paired,
        "criterion_pass": int(sum(x["criterion"] for x in summary)),
        "criterion_total": len(summary),
    }
    out = HERE / "result_c2_init_experiment.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), "with", round(x["with_base_final"], 2), "scratch", round(x["scratch_final"], 2),
              "d", round(x["delta_final"], 2), "ep14", x["with_base_epoch14_mean"], x["scratch_epoch14_mean"], "pass", x["criterion"])
    print("paired", round(paired["mean"], 3), [round(z, 3) for z in paired["ci95"]], "pass", payload["criterion_pass"], "/", payload["criterion_total"])


if __name__ == "__main__":
    main()
