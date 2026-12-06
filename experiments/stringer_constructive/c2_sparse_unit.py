"""C2 + one sparse learned residual unit (OMP support, ridge refit, gate)."""

from __future__ import annotations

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
SEEDS = tuple(range(5))
K = 128
N_CHANNELS = 16
PHI = 11.25 * np.arange(N_CHANNELS)
KS = (5, 10, 20)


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
    vector = d @ np.exp(1j * np.deg2rad(2 * PHI))
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180)


def mae_of(d, theta):
    return float(circ_err(theta, decode(d)).mean())


def omp_support(x, y, k):
    support = []
    residual = y - y.mean()
    for _ in range(k):
        corr = np.abs(x.T @ residual)
        corr[support] = -1.0
        j = int(np.argmax(corr))
        support.append(j)
        Xs = np.c_[np.ones(len(x)), x[:, support]]
        coef = np.linalg.lstsq(Xs, y, rcond=None)[0]
        residual = y - Xs @ coef
    return np.array(support)


def ridge_on_support(x, y, support, lam=1.0):
    Xs = np.c_[np.ones(len(x)), x[:, support]]
    penalty = np.eye(Xs.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(Xs.T @ Xs + penalty, Xs.T @ y)


def predict_support(x, coef, support):
    return np.c_[np.ones(len(x)), x[:, support]] @ coef


def pick_gate(d_val, theta_val, a, rv):
    best = (0.0, 0.0, float("inf"))
    for tau in (0.0, 0.05, 0.1, 0.2, 0.3):
        g = (rv > tau).astype(float)
        for alpha in np.linspace(0, 4, 41):
            d = d_val.copy()
            d[:, a] += alpha * rv * g
            mae = mae_of(d, theta_val)
            if mae < best[2] - 1e-9:
                best = (float(alpha), float(tau), mae)
    return best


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
        target_train = np.rint(theta_train / 11.25).astype(int) % N_CHANNELS
        pred_train = d_train.argmax(1)

        perm = np.random.default_rng(seed).permutation(n_train)
        fit = perm[: int(0.8 * n_train)]
        val = perm[int(0.8 * n_train) :]
        x_fit, d_fit, target_fit, pred_fit = x_train[fit], d_train[fit], target_train[fit], pred_train[fit]
        x_val, d_val, theta_val = x_train[val], d_train[val], theta_train[val]

        miss_rates = np.array(
            [((target_fit == a) & (pred_fit != a)).sum() / max(1, (target_fit == a).sum()) for a in range(N_CHANNELS)]
        )
        a = int(miss_rates.argmax())
        r_fit = (target_fit == a).astype(float) - d_fit[:, a]

        mae_base = mae_of(d_test, theta_test)
        out = {"seed": seed, "a": a, "mae_base": mae_base}
        for k in KS:
            support = omp_support(x_fit, r_fit, k)
            coef = ridge_on_support(x_fit, r_fit, support)
            rv = predict_support(x_val, coef, support)
            rt = predict_support(x_test, coef, support)

            # no gate
            best_ng = (0.0, float("inf"))
            for alpha in np.linspace(0, 4, 41):
                d = d_val.copy()
                d[:, a] += alpha * rv
                mae = mae_of(d, theta_val)
                if mae < best_ng[1] - 1e-9:
                    best_ng = (float(alpha), mae)
            d = d_test.copy()
            d[:, a] += best_ng[0] * rt
            mae_ng = mae_of(d, theta_test)

            # absolute gate
            alpha, tau, _ = pick_gate(d_val, theta_val, a, rv)
            d = d_test.copy()
            d[:, a] += alpha * rt * (rt > tau).astype(float)
            mae_g = mae_of(d, theta_test)

            # quantile gate: top 10% of predicted residual
            tau_q = float(np.quantile(rv, 0.9))
            best_q = (0.0, float("inf"))
            gv = (rv >= tau_q).astype(float)
            for alpha in np.linspace(0, 4, 41):
                d = d_val.copy()
                d[:, a] += alpha * rv * gv
                mae = mae_of(d, theta_val)
                if mae < best_q[1] - 1e-9:
                    best_q = (float(alpha), mae)
            d = d_test.copy()
            d[:, a] += best_q[0] * rt * (rt >= tau_q).astype(float)
            mae_q = mae_of(d, theta_test)

            out[f"k{k}_mae"] = mae_g
            out[f"k{k}_delta"] = mae_g - mae_base
            out[f"k{k}_nogate_mae"] = mae_ng
            out[f"k{k}_nogate_delta"] = mae_ng - mae_base
            out[f"k{k}_quantile_mae"] = mae_q
            out[f"k{k}_quantile_delta"] = mae_q - mae_base
            out[f"k{k}_alpha"] = alpha
            out[f"k{k}_tau"] = tau
            out[f"k{k}_support"] = support.tolist()
        rows.append(out)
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
                "mae_base": float(np.mean([x["mae_base"] for x in s])),
                **{f"k{k}_mae": float(np.mean([x[f"k{k}_mae"] for x in s])) for k in KS},
                **{f"k{k}_delta": float(np.mean([x[f"k{k}_delta"] for x in s])) for k in KS},
                **{f"k{k}_nogate_delta": float(np.mean([x[f"k{k}_nogate_delta"] for x in s])) for k in KS},
                **{f"k{k}_quantile_delta": float(np.mean([x[f"k{k}_quantile_delta"] for x in s])) for k in KS},
            }
        )

    T975_DF4 = 2.776
    paired = {}
    for k in KS:
        for variant in ("delta", "nogate_delta", "quantile_delta"):
            diffs = np.array([x[f"k{k}_{variant}"] for x in summary])
            se = diffs.std(ddof=1) / math.sqrt(len(diffs))
            paired[f"k{k}_{variant}"] = {"mean": float(diffs.mean()), "ci95": [float(diffs.mean() - T975_DF4 * se), float(diffs.mean() + T975_DF4 * se)]}

    out = HERE / "result_c2_sparse_unit.json"
    out.write_text(json.dumps({"ks": KS, "results": results, "summary": summary, "paired": paired}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for x in summary:
        print(x["tag"], "base", round(x["mae_base"], 2), {k: round(x[f"k{k}_mae"], 2) for k in KS})
    for k, v in paired.items():
        print(k, round(v["mean"], 3), [round(z, 3) for z in v["ci95"]])


if __name__ == "__main__":
    main()
