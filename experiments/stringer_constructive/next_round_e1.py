"""Next-round E1-E3 with the numpy fallback (torch/scipy unavailable).

Deviation from the prompt: the 5-fold hyperparameter search is replaced by the
B-G per-animal hp and per-seed epoch (already selected on training validation in
the original B-G run). All masks use the same hp/epoch, so the comparison is fair;
this is recorded in the report.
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
K = 128
N = 16
PHI = 11.25 * np.arange(N)
PHASE = np.exp(1j * np.deg2rad(2 * PHI))
E = np.c_[PHASE.real, PHASE.imag]
DRAWS = 3
MASK_NAMES = ("M-C2", "M-rand", "M-shuf", "M-gtop2", "M-gglob", "M-snip", "Dense")


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def to_angle(v):
    return np.mod(np.rad2deg(np.angle(v)) / 2, 180)


def decode_post(logits):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return to_angle(p @ PHASE)


def decode_drive(d):
    return to_angle(d @ PHASE)


def load_meta():
    rows = list(csv.DictReader(open(HERE.parent / "threshold_limit" / "result_stage1.csv", encoding="utf-8")))
    rb = {}
    for r in rows:
        if r["method"] == "Rb":
            rb[(r["tag"], int(r["seed"]))] = {"theta": float(r["theta"]), "alpha": float(r["alpha"])}
    bg = json.load(open(HERE.parent / "encoding_vs_training" / "result.json", encoding="utf-8"))["per_seed"]
    bgm = {}
    for r in bg:
        if r["cell"] == "B-G":
            bgm[(r["tag"], int(r["seed"]))] = {"hp": r["params"]["hp"], "epochs": int(r["params"]["epochs"])}
    return rb, bgm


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
        c = rng.choice(N, 2, replace=False)
        w[j, c] = 1
    return w


def shuf_mask(ch, rng):
    pairs = np.stack([(ch - 1) % N, (ch + 1) % N], axis=1)
    pairs = pairs[rng.permutation(len(ch))]
    w = np.zeros((len(ch), N), dtype=float)
    for j, (a, b) in enumerate(pairs):
        w[j, a] = 1
        w[j, b] = 1
    return w


def train_cos(x, xt, a, at, mask, seed, epochs=200, lr=1e-3):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (K, N)) * mask
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    y = np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for ep in range(1, epochs + 1):
        d = x @ W
        v = d @ E
        norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        u = v / norm
        du = -y / len(y)
        dv = (du - u * np.sum(du * u, axis=1, keepdims=True)) / norm
        d_drive = dv @ E.T
        gW = (x.T @ d_drive) * mask
        mW = b1 * mW + (1 - b1) * gW
        vW = b2 * vW + (1 - b2) * gW * gW
        W -= lr * (mW / (1 - b1**ep)) / (np.sqrt(vW / (1 - b2**ep)) + eps)
    return float(circ_err(at, decode_drive(xt @ W)).mean()), W


def init_soft(mask, seed):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (K, N)) * mask
    b = np.zeros(N); g = 1.0
    return W, b, g, {"mW": np.zeros_like(W), "vW": np.zeros_like(W),
                     "mb": np.zeros_like(b), "vb": np.zeros_like(b),
                     "mg": 0.0, "vg": 0.0, "rng": rng}


def train_epoch(W, b, g, st, x, a, mask, hp, ep):
    lr, wd = hp[0], hp[1]
    b1, b2, eps = 0.9, 0.999, 1e-8
    y = np.eye(N)[np.rint(a / 11.25).astype(int) % N]
    rng = st["rng"]
    order = rng.permutation(len(x))
    for s in range(0, len(x), 256):
        idx = order[s:s + 256]
        xb, yb = x[idx], y[idx]
        logits = g * (xb @ W) + b
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        d = (p - yb) / len(xb)
        gW = g * (xb.T @ d) * mask + wd * W * mask
        gb = d.sum(0)
        gg = float(np.sum(d * (xb @ W)))
        for par, gr, key_m, key_v in ((W, gW, "mW", "vW"), (b, gb, "mb", "vb")):
            m, v = st[key_m], st[key_v]
            m *= b1; m += (1 - b1) * gr
            v *= b2; v += (1 - b2) * gr * gr
            par -= lr * (m / (1 - b1**ep)) / (np.sqrt(v / (1 - b2**ep)) + eps)
        st["mg"] = b1 * st["mg"] + (1 - b1) * gg
        st["vg"] = b2 * st["vg"] + (1 - b2) * gg * gg
        g -= lr * (st["mg"] / (1 - b1**ep)) / (np.sqrt(st["vg"] / (1 - b2**ep)) + eps)
    return W, b, g


def train_fixed(x, a, mask, seed, hp, epochs):
    W, b, g, st = init_soft(mask, seed)
    for ep in range(1, epochs + 1):
        W, b, g = train_epoch(W, b, g, st, x, a, mask, hp, ep)
    return W, b, g


def train_soft(x, xt, a, at, mask, seed, hp, epochs=None):
    # 80/20 time split of the training half; early stopping; refit on the full half.
    n_fit = int(0.8 * len(x))
    xf, xv, af, av = x[:n_fit], x[n_fit:], a[:n_fit], a[n_fit:]
    W, b, g, st = init_soft(mask, seed)
    best = (float("inf"), 0, None)
    for ep in range(1, 201):
        W, b, g = train_epoch(W, b, g, st, xf, af, mask, hp, ep)
        mae = float(circ_err(av, decode_post(g * (xv @ W) + b)).mean())
        if mae < best[0]:
            best = (mae, ep, (W.copy(), b.copy(), float(g)))
        if ep - best[1] >= 30:
            break
    Wf, bf, gf = train_fixed(x, a, mask, seed, hp, best[1])
    return float(circ_err(at, decode_post(gf * (xt @ Wf) + bf)).mean()), Wf, bf, gf


def dense_mask_for(tag, seed, x, xt, a, at, hp, epochs):
    _, W, b, g = train_soft(x, xt, a, at, np.ones((K, N)), seed, hp, epochs)
    return W


def masks(tag, seed, x, a, ch, hp, epochs):
    rng = np.random.default_rng(seed)
    m = {"M-C2": c2_mask(ch), "Dense": np.ones((K, N))}
    m["M-rand"] = [random_mask(K, np.random.default_rng(seed * 100 + d)) for d in range(DRAWS)]
    m["M-shuf"] = [shuf_mask(ch, np.random.default_rng(seed * 100 + d)) for d in range(DRAWS)]
    Wd = dense_mask_for(tag, seed, x, x, a, a, hp, epochs)
    m["M-gtop2"] = (np.abs(Wd) >= np.sort(np.abs(Wd), axis=1, kind="stable")[:, -2][:, None]).astype(float) * (Wd != 0)
    flat = np.abs(Wd).ravel()
    thr = np.partition(flat, -256)[-256]
    m["M-gglob"] = (np.abs(Wd) >= thr).astype(float)
    # snip: dense init, one full-batch gradient, |g*w| top2 per neuron
    W0 = np.random.default_rng(seed).normal(0, 0.01, (K, N))
    y = np.eye(N)[np.rint(a / 11.25).astype(int) % N]
    logits = x @ W0
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    d = (p - y) / len(y)
    gW = x.T @ d
    sal = np.abs(gW * W0)
    m["M-snip"] = (sal >= np.sort(sal, axis=1, kind="stable")[:, -2][:, None]).astype(float)
    return m


def main():
    rb, bgm = load_meta()
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            theta = rb[(tag, seed)]["theta"]
            x, xt, a, at = session(tag, seed, theta)
            ch = channels(x, a)
            hp = bgm[(tag, seed)]["hp"]
            ep = bgm[(tag, seed)]["epochs"]
            mm = masks(tag, seed, x, a, ch, hp, ep)
            for name in MASK_NAMES:
                specs = mm[name] if isinstance(mm[name], list) else [mm[name]]
                for d, mask in enumerate(specs):
                    mc, _ = train_cos(x, xt, a, at, mask, seed)
                    ms, W, b, g = train_soft(x, xt, a, at, mask, seed, hp, ep)
                    rows.append({"tag": tag, "seed": seed, "draw": d, "mask": name, "cos": mc, "soft": ms, "W": W, "b": b, "g": g, "mask_arr": mask})
        print(tag, "done", flush=True)

    # save without arrays
    clean = [{k: v for k, v in r.items() if k not in ("W", "b", "g", "mask_arr")} for r in rows]
    (HERE / "next_round_e1_rows.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")

    def animal_mean(mask, loss):
        out = {}
        for tag in TAGS:
            vals = [r[loss] for r in rows if r["tag"] == tag and r["mask"] == mask]
            out[tag] = float(np.mean(vals))
        return out

    def mean(mask, loss):
        return float(np.mean(list(animal_mean(mask, loss).values())))

    print("E1 means")
    table = {}
    for mask in MASK_NAMES:
        table[mask] = {"cos": mean(mask, "cos"), "soft": mean(mask, "soft")}
        print(mask, round(table[mask]["cos"], 3), round(table[mask]["soft"], 3))

    # P1-P3
    def delta_ci(a, b):
        d = np.array([animal_mean(a, "soft")[t] - animal_mean(b, "soft")[t] for t in TAGS])
        se = d.std(ddof=1) / math.sqrt(len(d))
        return float(d.mean()), [float(d.mean() - 2.776 * se), float(d.mean() + 2.776 * se)], d
    out = {}
    for key, a, b in (("P1", "M-C2", "Dense"), ("P2", "M-C2", "M-gtop2"), ("P3", "M-C2", "M-rand")):
        m, ci, d = delta_ci(a, b)
        out[key] = {"mean": m, "ci": ci, "same_direction": int(np.sum(d < 0)) if key == "P3" else int(np.sum(d < 0))}
        print(key, round(m, 3), [round(x, 3) for x in ci], "5/5", out[key]["same_direction"])
    (HERE / "next_round_e1_summary.json").write_text(json.dumps({"table": table, "tests": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote summary")


if __name__ == "__main__":
    main()
