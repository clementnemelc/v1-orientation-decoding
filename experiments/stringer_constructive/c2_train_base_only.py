"""Train only the C2 base (256 synapses), no hidden units.

C2 base is the 128x16 effective map wc/fan_in with 256 nonzeros. Train a masked
delta on those 256 weights with Adam, no extra units. Same 200 epochs, main 5
animals, seeds 0-4. Compare with fixed C2 baseline and C2+16 units.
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


def train_base(x_train, Wc, mask, theta_train, x_test, theta_test, seed, epochs=EPOCHS, lr=1e-3):
    rng = np.random.default_rng(seed)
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

        d_test = x_test @ (Wc + delta * mask)
        curve.append(mae_of(d_test, theta_test))

    first = next((i + 1 for i, v in enumerate(curve) if v <= 14.0), None)
    return {"curve": curve, "final": curve[-1], "first_target": first, "delta": delta * mask}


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

        base_mae = mae_of(x_test @ Wc, theta_test)
        out = train_base(x_train, Wc, mask, theta_train, x_test, theta_test, seed)
        rows.append(
            {
                "seed": seed,
                "mae_base": base_mae,
                "mae_trained": out["final"],
                "delta": out["final"] - base_mae,
                "first_target": out["first_target"],
                "base_rel_change": float(np.linalg.norm(out["delta"]) / (np.linalg.norm(Wc * mask) + 1e-12)),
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
        fmap = {x["seed"]: x for x in frozen_by[r["tag"]]["seeds"]}
        summary.append(
            {
                "tag": r["tag"],
                "base": float(np.mean([x["mae_base"] for x in s])),
                "trained_base": float(np.mean([x["mae_trained"] for x in s])),
                "delta": float(np.mean([x["delta"] for x in s])),
                "frozen_units": float(np.mean([fmap[x["seed"]]["with_base_final"] for x in s])),
                "base_rel_change": float(np.mean([x["base_rel_change"] for x in s])),
                "epoch14": float(np.mean([x["first_target"] for x in s if x["first_target"] is not None])) if any(x["first_target"] is not None for x in s) else None,
            }
        )

    T975_DF4 = 2.776
    diffs = np.array([x["delta"] for x in summary])
    se = diffs.std(ddof=1) / math.sqrt(len(diffs))
    paired = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / "result_c2_train_base_only.json"
    out.write_text(json.dumps({"results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["base"], 2), "trained", round(x["trained_base"], 2), "d", round(x["delta"], 2),
              "units", round(x["frozen_units"], 2), "rel", round(x["base_rel_change"], 3), "ep14", x["epoch14"])
    print("paired", round(paired["mean"], 3), [round(z, 3) for z in paired["ci95"]])


if __name__ == "__main__":
    main()
