"""Does gradient training change the negative-synapse conclusion?

Conditions (5 animals, seeds 0-4, cosine, lr 1e-3):
  pos200 / neg200   : positive C2 vs +selected inhibitory, 200 epochs
  posconv / negconv : same, trained until training-loss convergence (cap 3000)
  finetune          : train positive 200, add negative synapses (-1), fine-tune 200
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
N_NEG = 8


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


def pos_mask(ch):
    w = np.zeros((len(ch), N), dtype=float)
    rows = np.arange(len(ch))
    w[rows, (ch - 1) % N] = 1
    w[rows, (ch + 1) % N] = 1
    return w


def neg_mask(x, target, pos):
    scores = np.zeros((K, N))
    for c in range(N):
        sel = target == c
        scores[:, c] = x[~sel].mean(0) - x[sel].mean(0)
    scores[pos > 0] = -np.inf
    w = np.zeros((K, N), dtype=float)
    for c in range(N):
        keep = np.argsort(-scores[:, c])[:N_NEG]
        w[keep, c] = 1
    return w


def train(x, xt, a, at, W0, mask, epochs=200, lr=1e-3, converge=False):
    W = W0 * mask
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    y = np.c_[np.cos(np.deg2rad(2 * a)), np.sin(np.deg2rad(2 * a))]
    b1, b2, eps = 0.9, 0.999, 1e-8
    losses = []
    for ep in range(1, (3000 if converge else epochs) + 1):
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
        W -= lr * (mW / (1 - b1**ep)) / (np.sqrt(vW / (1 - b2**ep)) + eps)
        losses.append(loss)
        if converge and ep >= 51 and (losses[-51] - loss) / max(losses[-51], 1e-12) < 1e-3:
            break
    return float(circ_err(at, to_angle((xt @ W) @ PHASE)).mean()), W, len(losses)


def main():
    theta = load_theta()
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            x, xt, a, at = session(tag, seed, theta[(tag, seed)])
            ch = channels(x, a)
            target = np.rint(a / 11.25).astype(int) % N
            pos = pos_mask(ch)
            neg = neg_mask(x, target, pos)
            fan_pos = pos.sum(0)
            Wpos = pos / np.where(fan_pos > 0, fan_pos, 1)[None, :]
            fan_neg = neg.sum(0)
            Wneg = Wpos.copy()
            Wneg[neg > 0] = -1.0 / np.maximum(fan_neg, 1)[None, :].repeat(K, 0)[neg > 0]

            m_pos200, W_pos200, _ = train(x, xt, a, at, Wpos, pos, 200)
            m_neg200, _, _ = train(x, xt, a, at, Wneg, (pos + neg > 0).astype(float), 200)
            m_posconv, W_posconv, ep_pos = train(x, xt, a, at, Wpos, pos, converge=True)
            m_negconv, _, ep_neg = train(x, xt, a, at, Wneg, (pos + neg > 0).astype(float), converge=True)

            # fine-tune: start from trained positive, add negative -1, train 200
            Wft = W_pos200.copy()
            Wft[neg > 0] = -1.0 / np.maximum(fan_neg, 1)[None, :].repeat(K, 0)[neg > 0]
            m_ft, _, _ = train(x, xt, a, at, Wft, (pos + neg > 0).astype(float), 200)

            rows.append({"tag": tag, "seed": seed, "pos200": m_pos200, "neg200": m_neg200,
                         "posconv": m_posconv, "negconv": m_negconv, "ft": m_ft,
                         "ep_pos": ep_pos, "ep_neg": ep_neg})
        print(tag, "done", flush=True)

    (HERE / "result_c2_negative_gradient.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("pos200", "neg200", "posconv", "negconv", "ft"):
        print(key, round(float(np.mean([r[key] for r in rows])), 3))
    for key in ("neg200", "negconv", "ft"):
        vals = [np.mean([r[key] - r["pos200"] for r in rows if r["tag"] == t]) for t in TAGS]
        m = float(np.mean(vals)); se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
        print(key, "delta vs pos200", round(m, 3), "CI", [round(m - 2.776 * se, 3), round(m + 2.776 * se, 3)])


if __name__ == "__main__":
    main()
