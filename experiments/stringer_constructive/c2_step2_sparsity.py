"""Step 2a: sparsity comparison between C2+units and from-scratch.

Both models are reduced to the same 128x16 effective weights, then pruned to
the same global weight count (128, 256, 512). Criterion: C2+units must be at
least 1 degree better than from-scratch at the same count.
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
KS = (128, 256, 512)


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


def train(x_train, d_base_train, theta_train, x_test, d_base_test, theta_test, seed, epochs=EPOCHS, lr=1e-3):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (K, N_CHANNELS))
    b = np.zeros(N_CHANNELS)
    alpha = np.full(N_CHANNELS, 0.1)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    ma, va = np.zeros_like(alpha), np.zeros_like(alpha)
    y = target_vec(theta_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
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
    return W, b, alpha


def prune(W, k):
    flat = np.abs(W).ravel()
    thr = np.partition(flat, -k)[-k]
    return np.where(np.abs(W) >= thr, W, 0.0)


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
        wc = c2_weights(channels)
        d_train = drive(x_train, wc)
        d_test = drive(x_test, wc)

        W1, b1, a1 = train(x_train, d_train, theta_train, x_test, d_test, theta_test, seed)
        W0, b0, a0 = train(x_train, np.zeros_like(d_train), theta_train, x_test, np.zeros_like(d_test), theta_test, seed)

        fan_in = wc.sum(0).astype(float)
        Wc = wc / fan_in[None, :]
        Weff1 = Wc + a1[None, :] * W1
        beff1 = a1 * b1
        Weff0 = a0[None, :] * W0
        beff0 = a0 * b0

        row = {"seed": seed}
        for k in KS:
            Wp1 = prune(Weff1, k)
            Wp0 = prune(Weff0, k)
            m1 = mae_of(x_test @ Wp1 + beff1, theta_test)
            m0 = mae_of(x_test @ Wp0 + beff0, theta_test)
            row[f"k{k}_with"] = m1
            row[f"k{k}_scratch"] = m0
            row[f"k{k}_delta"] = m1 - m0
        rows.append(row)
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold))

    summary = []
    for r in results:
        s = r["seeds"]
        row = {"tag": r["tag"]}
        for k in KS:
            row[f"k{k}_with"] = float(np.mean([x[f"k{k}_with"] for x in s]))
            row[f"k{k}_scratch"] = float(np.mean([x[f"k{k}_scratch"] for x in s]))
            row[f"k{k}_delta"] = float(np.mean([x[f"k{k}_delta"] for x in s]))
        summary.append(row)

    T975_DF4 = 2.776
    paired = {}
    for k in KS:
        diffs = np.array([x[f"k{k}_delta"] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[f"k{k}"] = {
            "mean": float(diffs.mean()),
            "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)],
            "pass_1deg": bool(diffs.mean() <= -1.0),
        }

    out = HERE / "result_c2_step2_sparsity.json"
    out.write_text(json.dumps({"ks": KS, "results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], {k: (round(x[f"k{k}_with"], 2), round(x[f"k{k}_scratch"], 2), round(x[f"k{k}_delta"], 2)) for k in KS})
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]], "pass", v["pass_1deg"])


if __name__ == "__main__":
    main()
