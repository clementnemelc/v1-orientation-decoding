"""Diagnose why C2 initialization does not help.

Tests:
  1. scale the C2 base: d = lambda * d_C2 + units, lambda in {0, .25, .5, 1}
  2. learnable beta: d = beta * d_C2 + units, beta initialized at 1
  3. gradient alignment at init: cosine between dL/dd and d_C2
  4. hidden-output similarity between lambda=1 and lambda=0 solutions
"""

from __future__ import annotations

import json
import math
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
LAMBDAS = (0.0, 0.25, 0.5, 1.0)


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


def grad_wrt_drive(d, theta):
    y = target_vec(theta)
    v = d @ E
    norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    u = v / norm
    du = -y / len(y)
    dv = (du - u * np.sum(du * u, axis=1, keepdims=True)) / norm
    return dv @ E.T


def train(x_train, d_base_train, theta_train, x_test, d_base_test, theta_test, seed, base_scale, learn_beta=False, epochs=EPOCHS, lr=1e-3):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (K, N_CHANNELS))
    b = np.zeros(N_CHANNELS)
    alpha = np.full(N_CHANNELS, 0.1)
    beta = 1.0 if learn_beta else base_scale
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    ma, va = np.zeros_like(alpha), np.zeros_like(alpha)
    mbe, vbe = 0.0, 0.0
    y = target_vec(theta_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    curve, beta_curve = [], []

    for epoch in range(1, epochs + 1):
        h = x_train @ W + b
        d = beta * d_base_train + alpha * h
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
        d_beta = float(np.sum(d_drive * d_base_train))

        for param, grad, m, vv in ((W, dW, mW, vW), (b, db, mb, vb), (alpha, d_alpha, ma, va)):
            m *= beta1
            m += (1 - beta1) * grad
            vv *= beta2
            vv += (1 - beta2) * grad * grad
            mhat = m / (1 - beta1**epoch)
            vhat = vv / (1 - beta2**epoch)
            param -= lr * mhat / (np.sqrt(vhat) + eps)
        if learn_beta:
            mbe = beta1 * mbe + (1 - beta1) * d_beta
            vbe = beta2 * vbe + (1 - beta2) * d_beta * d_beta
            beta -= lr * (mbe / (1 - beta1**epoch)) / (math.sqrt(vbe / (1 - beta2**epoch)) + eps)

        d_test = beta * d_base_test + alpha * (x_test @ W + b)
        curve.append(mae_of(d_test, theta_test))
        beta_curve.append(float(beta))

    first = next((i + 1 for i, v in enumerate(curve) if v <= TARGET), None)
    h_test = x_test @ W + b
    return {"curve": curve, "final": curve[-1], "first_target": first, "beta_final": beta_curve[-1], "h_test": h_test, "W": W}


def evaluate_animal(tag, threshold):
    responses = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    theta = np.load(PREPARED / f"{tag}_theta.npy")
    n_train = len(theta) // 2
    theta_train, theta_test = theta[:n_train], theta[n_train:]

    train_data = responses[:n_train]
    mu = np.asarray(train_data.mean(0), dtype=float)
    sd = np.asarray(train_data.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0

    rows = []
    for seed in SEEDS:
        ids = random_ids(responses.shape[1], seed, K)
        x_train = ((np.asarray(train_data[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        channels = wiring_channels(x_train.astype(np.int64), theta_train)
        d_train = drive(x_train, c2_weights(channels))
        d_test = drive(x_test, c2_weights(channels))

        # gradient alignment at init (units ~0; d = d_C2)
        g = grad_wrt_drive(d_test, theta_test)
        cos = float(np.sum(g * d_test) / (np.linalg.norm(g) * np.linalg.norm(d_test) + 1e-12))

        lambdas = {}
        h_by_lambda = {}
        for lam in LAMBDAS:
            out = train(x_train, d_train, theta_train, x_test, d_test, theta_test, seed, base_scale=lam)
            lambdas[str(lam)] = {"final": out["final"], "first_target": out["first_target"]}
            h_by_lambda[lam] = out["h_test"]

        beta_out = train(x_train, d_train, theta_train, x_test, d_test, theta_test, seed, base_scale=1.0, learn_beta=True)

        # hidden-output similarity between lambda=1 and lambda=0 (column-wise correlation)
        h1, h0 = h_by_lambda[1.0], h_by_lambda[0.0]
        cors = [float(np.corrcoef(h1[:, j], h0[:, j])[0, 1]) for j in range(N_CHANNELS)]
        cors = [c for c in cors if np.isfinite(c)]
        hidden_corr = float(np.mean(cors)) if cors else float("nan")

        rows.append(
            {
                "seed": seed,
                "mae_base": mae_of(d_test, theta_test),
                "cos_grad_base": cos,
                "lambdas": lambdas,
                "beta_final": beta_out["beta_final"],
                "beta_final_mae": beta_out["final"],
                "beta_first_target": beta_out["first_target"],
                "hidden_corr_1_vs_0": hidden_corr,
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
        row = {
            "tag": r["tag"],
            "mae_base": float(np.mean([x["mae_base"] for x in s])),
            "cos_grad_base": float(np.mean([x["cos_grad_base"] for x in s])),
            "beta_final": float(np.mean([x["beta_final"] for x in s])),
            "beta_final_mae": float(np.mean([x["beta_final_mae"] for x in s])),
            "hidden_corr_1_vs_0": float(np.nanmean([x["hidden_corr_1_vs_0"] for x in s])),
        }
        for lam in LAMBDAS:
            row[f"lam{lam}_final"] = float(np.mean([x["lambdas"][str(lam)]["final"] for x in s]))
            reached = [x["lambdas"][str(lam)]["first_target"] for x in s if x["lambdas"][str(lam)]["first_target"] is not None]
            row[f"lam{lam}_epoch14"] = float(np.mean(reached)) if reached else None
            row[f"lam{lam}_n"] = len(reached)
        summary.append(row)

    out = HERE / "result_c2_init_diagnose.json"
    out.write_text(json.dumps({"lambdas": LAMBDAS, "results": results, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "cos", round(x["cos_grad_base"], 3), "beta", round(x["beta_final"], 3),
              "lam0", round(x["lam0.0_final"], 2), "lam1", round(x["lam1.0_final"], 2),
              "ep0", x["lam0.0_epoch14"], "ep1", x["lam1.0_epoch14"], "hcorr", round(x["hidden_corr_1_vs_0"], 2))


if __name__ == "__main__":
    main()
