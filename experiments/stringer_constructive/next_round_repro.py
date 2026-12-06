"""Numpy reproduction check for the next-round amendment (no torch/scipy)."""

from __future__ import annotations

import csv
import json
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


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def to_angle(v):
    return np.mod(np.rad2deg(np.angle(v)) / 2, 180)


def decode_post(logits):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return to_angle(p @ PHASE)


def load_stage1():
    rows = list(csv.DictReader(open(HERE.parent / "threshold_limit" / "result_stage1.csv", encoding="utf-8")))
    out = {}
    for r in rows:
        if r["method"] in ("Rb", "R"):
            out[(r["tag"], int(r["seed"]), r["method"])] = {
                "theta": None if r["theta"] == "" else float(r["theta"]),
                "alpha": None if r["alpha"] == "" else float(r["alpha"]),
                "test": float(r["test_mae_deg"]),
            }
    return out


def load_bg():
    rows = json.load(open(HERE.parent / "encoding_vs_training" / "result.json", encoding="utf-8"))["per_seed"]
    out = {}
    for r in rows:
        if r["cell"] == "B-G":
            out[(r["tag"], int(r["seed"]))] = {
                "hp": r["params"]["hp"],
                "epochs": int(r["params"]["epochs"]),
                "test": float(r["test_mae_deg"]),
            }
    return out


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


def ridge(x, y, alpha):
    X = np.c_[np.ones(len(x)), x]
    P = np.eye(X.shape[1]) * alpha
    P[0, 0] = 0
    w = np.linalg.solve(X.T @ X + P, X.T @ y)
    return w[0], w[1:]


def train_bg(x, y, lr, wd, epochs, seed):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (x.shape[1], N))
    b = np.zeros(N)
    g = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    mg = vg = 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            idx = order[start:start + 256]
            xb, yb = x[idx], y[idx]
            logits = g * (xb @ W) + b
            z = logits - logits.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            d = (p - yb) / len(xb)
            dW = g * (xb.T @ d) + wd * W
            db = d.sum(0)
            dg = float(np.sum(d * (xb @ W)))
            for par, gr, m, v in ((W, dW, mW, vW), (b, db, mb, vb)):
                m *= b1; m += (1 - b1) * gr
                v *= b2; v += (1 - b2) * gr * gr
                par -= lr * (m / (1 - b1**ep)) / (np.sqrt(v / (1 - b2**ep)) + eps)
            mg = b1 * mg + (1 - b1) * dg
            vg = b2 * vg + (1 - b2) * dg * dg
            g -= lr * (mg / (1 - b1**ep)) / (np.sqrt(vg / (1 - b2**ep)) + eps)
    return W, b, g


def quantize4(w):
    top = 7
    largest = max(float(np.abs(w).max()), 1e-12)
    scale = largest / top
    levels = np.rint(w / scale).astype(np.int64)
    return levels * scale, levels


def main():
    s1 = load_stage1()
    bg = load_bg()
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            rr = s1[(tag, seed, "Rb")]
            x, xt, a, at = session(tag, seed, rr["theta"])
            b0, w = ridge(x, np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))], rr["alpha"])
            pred = to_angle(np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))] @ np.zeros(0) + 0) if False else to_angle((xt @ w + b0) @ np.array([1, 1j]))
            mae = float(circ_err(at, pred).mean())

            wq, lev = quantize4(w)
            ytr = np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))]
            bq = (ytr - x @ wq).mean(0)
            predq = to_angle((xt @ wq + bq) @ np.array([1, 1j]))
            maeq = float(circ_err(at, predq).mean())
            nz = int((lev != 0).sum())

            rr_bg = bg[(tag, seed)]
            hp = rr_bg["hp"]
            y = np.eye(N)[np.rint(a / 11.25).astype(int) % N]
            W, b, g = train_bg(x, y, hp[0], hp[1], rr_bg["epochs"], seed)
            predg = decode_post(g * (xt @ W) + b)
            maeg = float(circ_err(at, predg).mean())

            rows.append({"tag": tag, "seed": seed, "rb": mae, "rb_expected": rr["test"], "rbq": maeq, "nz": nz, "bg": maeg, "bg_expected": rr_bg["test"], "hp": hp})
        print(tag, "done", flush=True)

    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    out = {
        "rb": mean("rb"), "rb_expected": mean("rb_expected"),
        "rbq": mean("rbq"), "rbq_nz": float(np.mean([r["nz"] for r in rows])),
        "bg": mean("bg"), "bg_expected": mean("bg_expected"),
        "per_animal": {t: {"rb": float(np.mean([r["rb"] for r in rows if r["tag"] == t])),
                           "rbq": float(np.mean([r["rbq"] for r in rows if r["tag"] == t])),
                           "bg": float(np.mean([r["bg"] for r in rows if r["tag"] == t])),
                           "bg_expected": float(np.mean([r["bg_expected"] for r in rows if r["tag"] == t]))} for t in TAGS},
        "rows": rows,
    }
    (HERE / "repro_numpy.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Rb", round(out["rb"], 3), "expected", round(out["rb_expected"], 3))
    print("Rb-q4", round(out["rbq"], 3), "nz", out["rbq_nz"], "expected 12.80/162")
    print("B-G", round(out["bg"], 3), "expected", round(out["bg_expected"], 3))
    for t, v in out["per_animal"].items():
        print(t, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
