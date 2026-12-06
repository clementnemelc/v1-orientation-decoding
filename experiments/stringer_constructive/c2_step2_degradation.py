"""Step 2b: degradation stability at N0=60, 400 um, no AO.

Implements the Section-A forward model (photons, Strehl, halo, neuropil, Poisson)
with numpy; no scipy. TX38 has no imaging-plane marker, so its plane is set to 0
(documented approximation).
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

R_SOMA = 6.0
SIG_HALO = 10.0
HALO_CUT = 4.0
DFF_ON = 0.4
CX = 0.5
NP = 0.5
N0 = 60.0
NF = 10
K_AB = 0.3
Z_COMP = 300.0
LS = 200.0
DEPTH = 400.0
COND = "no_ao"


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


def train(x_train, d_base_train, theta_train, seed, epochs=EPOCHS, lr=1e-3):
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


def geometry(tag):
    cache = PREPARED / f"{tag}_geometry.npz"
    if cache.exists():
        g = np.load(cache)
        med, plane, radius = g["med"], g["plane"], g["radius"]
    else:
        raw = np.load(
            Path(f"data/stringer_single_trial/gratings_static_{tag}/gratings_static_{tag}.npy"),
            allow_pickle=True,
        ).item()
        stat = raw["stat"]
        med = np.array([s["med"] for s in stat], dtype=float)
        radius = np.array([s["radius"] for s in stat], dtype=float)
        plane = np.zeros(len(stat), dtype=float)  # TX38 has no plane marker
    med_um = med * R_SOMA / float(np.median(radius))
    return med_um, plane.astype(int), radius


def degrade(test, p99, med, plane, needed, seed):
    tests = len(test)
    dff = test * (DFF_ON / np.where(p99 > 0, p99, 1.0))
    F = 1.0 + dff[:, needed]
    plane_mean = np.empty((tests, len(needed)))
    KF = np.empty((tests, len(needed)))

    for p in np.unique(plane):
        idx_plane = np.nonzero(plane == p)[0]
        mean_p = dff[:, idx_plane].mean(1)
        med_plane = med[idx_plane]
        for col, i in enumerate(needed):
            if plane[i] != p:
                continue
            plane_mean[:, col] = mean_p
            d2 = ((med_plane - med[i]) ** 2).sum(1)
            m = d2 <= (HALO_CUT * SIG_HALO) ** 2
            w = R_SOMA**2 * np.exp(-d2[m] / (2 * SIG_HALO**2)) / (2 * SIG_HALO**2)
            KF[:, col] = (1.0 + dff[:, idx_plane[m]]) @ w

    sig = K_AB * DEPTH / 100.0
    S = float(np.exp(-sig**2))
    photons = N0 * np.exp(-2 * max(0.0, DEPTH - Z_COMP) / LS) * NF
    mean = photons * (S * F + CX * (1 - S) * KF + NP * (1 + plane_mean))
    rng = np.random.default_rng(seed)
    obs = rng.poisson(mean).astype(float)
    base = np.maximum(np.percentile(obs, 10, axis=0), 1.0)
    back = (obs / base - 1.0) * np.where(p99[needed] > 0, p99[needed] / DFF_ON, 0.0)
    return back


def evaluate_animal(tag, threshold):
    responses = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    theta = np.load(PREPARED / f"{tag}_theta.npy")
    n_train = len(theta) // 2
    theta_train, theta_test = theta[:n_train], theta[n_train:]

    train_data = responses[:n_train]
    mu = np.asarray(train_data.mean(0), dtype=float)
    sd = np.asarray(train_data.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0
    p99 = np.asarray(np.percentile(train_data, 99, axis=0), dtype=float)
    med, plane, _ = geometry(tag)

    rows = []
    for seed in SEEDS:
        ids = random_ids(responses.shape[1], seed, K)
        x_train = ((np.asarray(train_data[:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        x_test = ((np.asarray(responses[n_train:, ids], dtype=float) - mu[ids]) / sd[ids] > threshold).astype(float)
        channels = wiring_channels(x_train.astype(np.int64), theta_train)
        wc = c2_weights(channels)
        d_train = drive(x_train, wc)
        d_test = drive(x_test, wc)

        W1, b1, a1 = train(x_train, d_train, theta_train, seed)
        W0, b0, a0 = train(x_train, np.zeros_like(d_train), theta_train, seed)

        fan_in = wc.sum(0).astype(float)
        Wc = wc / fan_in[None, :]
        Weff1 = Wc + a1[None, :] * W1
        beff1 = a1 * b1
        Weff0 = a0[None, :] * W0
        beff0 = a0 * b0

        deg = degrade(np.asarray(responses[n_train:], dtype=float), p99, med, plane, ids, seed)
        x_deg = ((deg - mu[ids]) / sd[ids] > threshold).astype(float)
        m1 = mae_of(x_deg @ Weff1 + beff1, theta_test)
        m0 = mae_of(x_deg @ Weff0 + beff0, theta_test)
        rows.append({"seed": seed, "deg_with": m1, "deg_scratch": m0, "delta": m1 - m0})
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
                "deg_with": float(np.mean([x["deg_with"] for x in s])),
                "deg_scratch": float(np.mean([x["deg_scratch"] for x in s])),
                "delta": float(np.mean([x["delta"] for x in s])),
            }
        )

    T975_DF4 = 2.776
    diffs = np.array([x["delta"] for x in summary])
    se = diffs.std(ddof=1) / math.sqrt(len(diffs))
    paired = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)], "pass_1deg": bool(diffs.mean() <= -1.0)}

    out = HERE / "result_c2_step2_degradation.json"
    out.write_text(json.dumps({"results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "with", round(x["deg_with"], 2), "scratch", round(x["deg_scratch"], 2), "d", round(x["delta"], 2))
    print("paired", round(paired["mean"], 3), [round(z, 3) for z in paired["ci95"]], "pass", paired["pass_1deg"])


if __name__ == "__main__":
    main()
