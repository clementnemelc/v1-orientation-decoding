"""A: separate mask position from initialization (cosine loss).

2x2 (+shuffled): masks {M-C2, M-rand, M-shuf} x init {constructive 1/fan-in, small random 0.01}.
Two budgets: 200 epochs and training-loss convergence (50-epoch relative drop <0.1%, cap 3000).
Primary tests S1/S2 use small-random init, converged, Holm over 2.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREPARED = Path("data/stringer_single_trial/prepared")
TAGS = ("GT2_2019_04_17_1", "GT3_2019_04_17_1", "TX38_2019_05_02_2", "TX39_2019_05_02_1", "TX40_2019_05_02_1")
SEEDS = tuple(range(5))
DRAWS = 3
K = 128
N = 16
PHI = 11.25 * np.arange(N)
PHASE = np.exp(1j * np.deg2rad(2 * PHI))
E = np.c_[PHASE.real, PHASE.imag]
MASK_NAMES = ("M-C2", "M-rand", "M-shuf")
INITS = ("constructive", "random")


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def to_angle(v):
    return np.mod(np.rad2deg(np.angle(v)) / 2, 180)


def load_theta():
    rows = list(csv.DictReader(open(HERE.parent / "threshold_limit" / "result_stage1.csv", encoding="utf-8")))
    return {(r["tag"], int(r["seed"])): float(r["theta"]) for r in rows if r["method"] == "Rb"}


def session(tag, seed, theta):
    resp = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    angle = np.load(PREPARED / f"{tag}_theta.npy")
    n = len(angle) // 2
    tr = resp[:n]
    mu = np.asarray(tr.mean(0), dtype=float)
    sd = np.asarray(tr.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0
    ids = np.sort(np.random.default_rng(seed).permutation(resp.shape[1])[:K])
    x = ((np.asarray(tr[:, ids], dtype=float) - mu[ids]) / sd[ids] > theta).astype(float)
    xt = ((np.asarray(resp[n:, ids], dtype=float) - mu[ids]) / sd[ids] > theta).astype(float)
    return x, xt, angle[:n], angle[n:]


def channels(x, a):
    ang = np.deg2rad(2 * a)
    psi = np.mod(np.rad2deg(np.arctan2(x.T @ np.sin(ang), x.T @ np.cos(ang))) / 2, 180)
    return np.rint(psi / 11.25).astype(int) % N


def c2_mask(ch):
    w = np.zeros((len(ch), N), dtype=float)
    rows = np.arange(len(ch))
    w[rows, (ch - 1) % N] = 1
    w[rows, (ch + 1) % N] = 1
    return w


def random_mask(n, rng):
    w = np.zeros((n, N), dtype=float)
    for j in range(n):
        w[j, rng.choice(N, 2, replace=False)] = 1
    return w


def shuf_mask(ch, rng):
    pairs = np.stack([(ch - 1) % N, (ch + 1) % N], axis=1)
    pairs = pairs[rng.permutation(len(ch))]
    w = np.zeros((len(ch), N), dtype=float)
    for j, (a, b) in enumerate(pairs):
        w[j, a] = 1
        w[j, b] = 1
    return w


def train(x, xt, a, at, mask, init, seed, max_epochs=3000):
    fan = mask.sum(0)
    if init == "constructive":
        W = mask / np.where(fan > 0, fan, 1)[None, :]
    else:
        W = np.random.default_rng(seed).normal(0, 0.01, (K, N)) * mask
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    y = np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))]
    b1, b2, eps = 0.9, 0.999, 1e-8
    loss_hist = []
    test200 = None
    converged = None
    for ep in range(1, max_epochs + 1):
        d = x @ W
        v = d @ E
        norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        u = v / norm
        loss = float(-np.mean(np.sum(u * y, axis=1)))
        du = -y / len(y)
        dv = (du - u * np.sum(du * u, axis=1, keepdims=True)) / norm
        gW = (x.T @ (dv @ E.T)) * mask
        mW = b1 * mW + (1 - b1) * gW
        vW = b2 * vW + (1 - b2) * gW * gW
        W -= 1e-3 * (mW / (1 - b1**ep)) / (np.sqrt(vW / (1 - b2**ep)) + eps)
        loss_hist.append(loss)
        if ep == 200:
            test200 = float(circ_err(at, to_angle((xt @ W) @ PHASE)).mean())
        if ep >= 51:
            prev = loss_hist[-51]
            if prev > 0 and (prev - loss) / prev < 1e-3:
                converged = ep
                break
    mae = float(circ_err(at, to_angle((xt @ W) @ PHASE)).mean())
    return {
        "mae": mae,
        "test200": test200 if test200 is not None else mae,
        "epochs": converged if converged is not None else max_epochs,
        "converged": converged is not None,
        "train_loss": loss,
    }


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < 1e-30:
            c = 1e-30
        f *= c * d
        if abs(1.0 - c * d) < 1e-10:
            break
    return front * (f - 1.0)


def t_p(t, df=4):
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    theta = load_theta()
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            x, xt, a, at = session(tag, seed, theta[(tag, seed)])
            ch = channels(x, a)
            masks = {"M-C2": [c2_mask(ch)],
                     "M-rand": [random_mask(K, np.random.default_rng(seed * 100 + d)) for d in range(DRAWS)],
                     "M-shuf": [shuf_mask(ch, np.random.default_rng(seed * 100 + d)) for d in range(DRAWS)]}
            for name in MASK_NAMES:
                for d, mask in enumerate(masks[name]):
                    for init in INITS:
                        out = train(x, xt, a, at, mask, init, seed)
                        rows.append({"tag": tag, "seed": seed, "draw": d, "mask": name, "init": init, **out})
        print(tag, "done", flush=True)

    (HERE / "result_next_round_A_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def animal_mean(mask, init, key):
        out = {}
        for tag in TAGS:
            vals = [r[key] for r in rows if r["tag"] == tag and r["mask"] == mask and r["init"] == init]
            out[tag] = float(np.mean(vals))
        return out

    summary = {}
    for mask in MASK_NAMES:
        for init in INITS:
            summary[f"{mask}|{init}"] = {
                "conv": float(np.mean(list(animal_mean(mask, init, "mae").values()))),
                "e200": float(np.mean(list(animal_mean(mask, init, "test200").values()))),
                "epochs": float(np.mean([r["epochs"] for r in rows if r["mask"] == mask and r["init"] == init])),
                "conv_all": all(r["converged"] for r in rows if r["mask"] == mask and r["init"] == init),
            }
    for k, v in summary.items():
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})

    # S1/S2 small-random, converged
    def delta(a, b):
        da = animal_mean(a, "random", "mae")
        db = animal_mean(b, "random", "mae")
        d = np.array([da[t] - db[t] for t in TAGS])
        se = d.std(ddof=1) / math.sqrt(len(d))
        mean = float(d.mean())
        ci = [mean - 2.776 * se, mean + 2.776 * se]
        p = t_p(abs(mean / se)) if se > 0 else 1.0
        return mean, ci, p, int(np.sum(d < 0))

    tests = {}
    for key, a, b in (("S1", "M-C2", "M-rand"), ("S2", "M-C2", "M-shuf")):
        m, ci, p, same = delta(a, b)
        tests[key] = {"mean": m, "ci": ci, "p": p, "same_direction": same}
    pv = np.array([tests[k]["p"] for k in ("S1", "S2")])
    adj = holm(pv)
    tests["S1"]["p_holm"] = float(adj[0])
    tests["S2"]["p_holm"] = float(adj[1])
    tests["S1"]["pass"] = bool(tests["S1"]["mean"] <= -1.0 and tests["S1"]["ci"][1] < 0)
    tests["S2"]["pass"] = bool(tests["S2"]["mean"] <= -1.0 and tests["S2"]["ci"][1] < 0)

    # descriptive effects
    for mask in MASK_NAMES:
        summary[f"{mask}|init_effect_conv"] = summary[f"{mask}|constructive"]["conv"] - summary[f"{mask}|random"]["conv"]
        summary[f"{mask}|budget_gap_constr"] = summary[f"{mask}|constructive"]["e200"] - summary[f"{mask}|constructive"]["conv"]
        summary[f"{mask}|budget_gap_rand"] = summary[f"{mask}|random"]["e200"] - summary[f"{mask}|random"]["conv"]

    out = {"summary": summary, "tests": tests}
    (HERE / "result_next_round_A.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S1", tests["S1"])
    print("S2", tests["S2"])


if __name__ == "__main__":
    main()
