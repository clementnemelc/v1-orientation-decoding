"""Control: same 256 synapses, random positions.

C2 structured: each neuron -> (preferred-1, preferred+1).
Random: each neuron -> 2 distinct random channels.

Both are trained the same way (256 masked weights, 200 epochs, cosine loss).
If random also reaches ~13 deg, "the structure is the prior" does not hold.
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
DRAWS = 3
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


def random_weights(n_neurons, rng):
    w = np.zeros((n_neurons, N_CHANNELS), dtype=np.int64)
    for j in range(n_neurons):
        ch = rng.choice(N_CHANNELS, size=2, replace=False)
        w[j, ch] = 1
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


def train_base(x_train, Wc, mask, theta_train, x_test, theta_test, seed, epochs=EPOCHS, lr=1e-3):
    delta = np.zeros_like(Wc)
    mD, vD = np.zeros_like(delta), np.zeros_like(delta)
    y = target_vec(theta_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    curve = []
    for epoch in range(1, epochs + 1):
        Wb = Wc + delta * mask
        d = x_train @ Wb
        v = d @ E
        norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        u = v / norm
        du = -y / len(y)
        dv = (du - u * np.sum(du * u, axis=1, keepdims=True)) / norm
        d_drive = dv @ E.T
        dDelta = (x_train.T @ d_drive) * mask + 1e-4 * delta * mask
        mD = beta1 * mD + (1 - beta1) * dDelta
        vD = beta2 * vD + (1 - beta2) * dDelta * dDelta
        delta -= lr * (mD / (1 - beta1**epoch)) / (np.sqrt(vD / (1 - beta2**epoch)) + eps)
        curve.append(mae_of(x_test @ (Wc + delta * mask), theta_test))
    first = next((i + 1 for i, v in enumerate(curve) if v <= 14.0), None)
    return curve[-1], first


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
        fan = wc.sum(0).astype(float)
        Wc = wc / fan[None, :]
        mask = (wc > 0).astype(float)
        struct_final, struct_first = train_base(x_train, Wc, mask, theta_train, x_test, theta_test, seed)

        rand = []
        for draw in range(DRAWS):
            rng = np.random.default_rng(seed * 100 + draw)
            wr = random_weights(len(channels), rng)
            fan_r = wr.sum(0).astype(float)
            Wr = np.divide(wr, fan_r[None, :], out=np.zeros_like(wr, dtype=float), where=fan_r[None, :] > 0)
            mask_r = (wr > 0).astype(float)
            final, first = train_base(x_train, Wr, mask_r, theta_train, x_test, theta_test, seed * 100 + draw)
            rand.append({"draw": draw, "final": final, "first_target": first})

        rows.append(
            {
                "seed": seed,
                "struct_final": struct_final,
                "struct_first": struct_first,
                "random": rand,
                "random_mean": float(np.mean([r["final"] for r in rand])),
                "random_min": float(np.min([r["final"] for r in rand])),
                "random_max": float(np.max([r["final"] for r in rand])),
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
                "struct": float(np.mean([x["struct_final"] for x in s])),
                "random_mean": float(np.mean([x["random_mean"] for x in s])),
                "random_min": float(np.mean([x["random_min"] for x in s])),
                "delta": float(np.mean([x["struct_final"] - x["random_mean"] for x in s])),
                "delta_vs_min": float(np.mean([x["struct_final"] - x["random_min"] for x in s])),
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for key in ("delta", "delta_vs_min"):
        diffs = np.array([x[key] for x in summary])
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        paired[key] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / "result_c2_base_random.json"
    out.write_text(json.dumps({"draws": DRAWS, "results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "struct", round(x["struct"], 2), "rand_mean", round(x["random_mean"], 2), "rand_min", round(x["random_min"], 2),
              "d", round(x["delta"], 2), "d_min", round(x["delta_vs_min"], 2))
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
