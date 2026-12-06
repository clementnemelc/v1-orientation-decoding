"""Step 1: are C2+units and from-scratch the same solution or different?

Prediction agreement: per-trial circular difference and mean cos(2Δ).
Weight agreement: effective 128->16 weights, per-channel cosine.
Also: cosine between C2's fixed wiring and the from-scratch effective weights.
"""

from __future__ import annotations

import json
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


def channel_cos(a, b):
    num = np.sum(a * b, axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    return num / den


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

        p1 = decode(d_test + a1 * (x_test @ W1 + b1))
        p0 = decode(a0 * (x_test @ W0 + b0))
        diff = np.abs((p1 - p0 + 90) % 180 - 90)
        mean_cos2 = float(np.mean(np.cos(np.deg2rad(2 * diff))))
        pearson = float(np.corrcoef(p1, p0)[0, 1])

        fan_in = wc.sum(0).astype(float)
        Wc = wc / fan_in[None, :]
        Weff1 = Wc + a1[None, :] * W1
        Weff0 = a0[None, :] * W0
        cos_channels = channel_cos(Weff1, Weff0)
        cos_c2_vs_0 = channel_cos(Wc, Weff0)

        rows.append(
            {
                "seed": seed,
                "mae_with": mae_of(d_test + a1 * (x_test @ W1 + b1), theta_test),
                "mae_scratch": mae_of(a0 * (x_test @ W0 + b0), theta_test),
                "median_angle_diff": float(np.median(diff)),
                "mean_cos2": mean_cos2,
                "pearson": pearson,
                "channel_cos_mean": float(np.mean(cos_channels)),
                "channel_cos_median": float(np.median(cos_channels)),
                "channel_cos_min": float(np.min(cos_channels)),
                "c2_vs_scratch_cos_mean": float(np.mean(cos_c2_vs_0)),
                "c2_vs_scratch_cos_median": float(np.median(cos_c2_vs_0)),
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
                **{k: float(np.mean([x[k] for x in s])) for k in (
                    "mae_with", "mae_scratch", "median_angle_diff", "mean_cos2", "pearson",
                    "channel_cos_mean", "channel_cos_median", "channel_cos_min",
                    "c2_vs_scratch_cos_mean", "c2_vs_scratch_cos_median",
                )},
            }
        )

    out = HERE / "result_c2_solution_compare.json"
    out.write_text(json.dumps({"results": results, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        same = x["mean_cos2"] > 0.95 and x["channel_cos_mean"] > 0.9
        print(x["tag"], "mae", round(x["mae_with"], 2), round(x["mae_scratch"], 2),
              "med_diff", round(x["median_angle_diff"], 2), "cos2", round(x["mean_cos2"], 3),
              "pearson", round(x["pearson"], 3), "ch_cos", round(x["channel_cos_mean"], 3),
              "c2_vs_0", round(x["c2_vs_scratch_cos_mean"], 3), "same", same)


if __name__ == "__main__":
    main()
