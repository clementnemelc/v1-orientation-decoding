"""Does unfreezing the C2 base help? Train the 256 base synapses + the 16 units.

Frozen-base result (13.04) and from-scratch (13.04) come from
result_c2_init_experiment.json (same animals, seeds, 200 epochs).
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


def train_unfrozen(x_train, Wc, mask, theta_train, x_test, theta_test, seed, epochs=EPOCHS, lr=1e-3):
    rng = np.random.default_rng(seed)
    delta = np.zeros_like(Wc)
    W = rng.normal(0, 0.01, (K, N_CHANNELS))
    b = np.zeros(N_CHANNELS)
    alpha = np.full(N_CHANNELS, 0.1)
    mD, vD = np.zeros_like(delta), np.zeros_like(delta)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    ma, va = np.zeros_like(alpha), np.zeros_like(alpha)
    y = target_vec(theta_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    curve = []

    for epoch in range(1, epochs + 1):
        Wb = Wc + delta * mask
        h = x_train @ W + b
        d = x_train @ Wb + alpha * h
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
        dDelta = (x_train.T @ d_drive) * mask + 1e-4 * delta * mask

        for param, grad, m, vv in ((delta, dDelta, mD, vD), (W, dW, mW, vW), (b, db, mb, vb), (alpha, d_alpha, ma, va)):
            m *= beta1
            m += (1 - beta1) * grad
            vv *= beta2
            vv += (1 - beta2) * grad * grad
            mhat = m / (1 - beta1**epoch)
            vhat = vv / (1 - beta2**epoch)
            param -= lr * mhat / (np.sqrt(vhat) + eps)

        Wb = Wc + delta * mask
        d_test = x_test @ Wb + alpha * (x_test @ W + b)
        curve.append(mae_of(d_test, theta_test))

    first = next((i + 1 for i, v in enumerate(curve) if v <= 14.0), None)
    return {"curve": curve, "final": curve[-1], "first_target": first, "delta": delta, "Wb": Wc + delta * mask}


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
        fan_in = wc.sum(0).astype(float)
        Wc = wc / fan_in[None, :]
        mask = (wc > 0).astype(float)

        out = train_unfrozen(x_train, Wc, mask, theta_train, x_test, theta_test, seed)
        base_delta = out["delta"] * mask
        rows.append(
            {
                "seed": seed,
                "mae_unfrozen": out["final"],
                "first_target": out["first_target"],
                "delta_norm": float(np.linalg.norm(base_delta)),
                "base_norm": float(np.linalg.norm(Wc * mask)),
                "base_rel_change": float(np.linalg.norm(base_delta) / (np.linalg.norm(Wc * mask) + 1e-12)),
            }
        )
    return {"tag": tag, "threshold": threshold, "seeds": rows}


def main() -> None:
    frozen = json.load(open(HERE / "result_c2_init_experiment.json", encoding="utf-8"))
    frozen_by = {r["tag"]: r for r in frozen["results"]}

    results = []
    for tag, threshold in ANIMALS.items():
        print("animal", tag, flush=True)
        results.append(evaluate_animal(tag, threshold))

    summary = []
    for r in results:
        s = r["seeds"]
        f = frozen_by[r["tag"]]["seeds"]
        fmap = {x["seed"]: x for x in f}
        deltas = [x["mae_unfrozen"] - fmap[x["seed"]]["with_base_final"] for x in s]
        summary.append(
            {
                "tag": r["tag"],
                "frozen": float(np.mean([fmap[x["seed"]]["with_base_final"] for x in s])),
                "unfrozen": float(np.mean([x["mae_unfrozen"] for x in s])),
                "delta_vs_frozen": float(np.mean(deltas)),
                "delta_norm": float(np.mean([x["delta_norm"] for x in s])),
                "base_rel_change": float(np.mean([x["base_rel_change"] for x in s])),
                "epoch14": float(np.mean([x["first_target"] for x in s if x["first_target"] is not None])) if any(x["first_target"] is not None for x in s) else None,
            }
        )

    T975_DF4 = 2.776
    diffs = np.array([x["delta_vs_frozen"] for x in summary])
    se = diffs.std(ddof=1) / math.sqrt(len(diffs))
    paired = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)], "pass_1deg": bool(diffs.mean() <= -1.0)}

    out = HERE / "result_c2_unfreeze_base.json"
    out.write_text(json.dumps({"results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "frozen", round(x["frozen"], 2), "unfrozen", round(x["unfrozen"], 2), "d", round(x["delta_vs_frozen"], 2),
              "rel", round(x["base_rel_change"], 3), "ep14", x["epoch14"])
    print("paired", round(paired["mean"], 3), [round(z, 3) for z in paired["ci95"]], "pass", paired["pass_1deg"])


if __name__ == "__main__":
    main()
