"""C2 positive-only wiring vs adding negative-example inhibitory synapses.

Positive C2: each neuron -> +1 to c-1, c+1.
Negative selection: for each channel c, pick n_neg neurons with the largest
  P(fire | target != c) - P(fire | target == c)
and add an inhibitory (-1) synapse to c.

Controls: random negative pairs, and selected pairs with +1 (extra excitation).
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
N_NEG = 8  # per channel -> 128 negative synapses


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


def neg_selected(x, target, pos):
    scores = np.zeros((K, N))
    for c in range(N):
        sel = target == c
        p_c = max(1, sel.sum())
        p_not = max(1, (~sel).sum())
        p_fire_c = x[sel].mean(0)
        p_fire_not = x[~sel].mean(0)
        scores[:, c] = p_fire_not - p_fire_c
    scores[pos > 0] = -np.inf
    w = np.zeros((K, N), dtype=float)
    for c in range(N):
        keep = np.argsort(-scores[:, c])[:N_NEG]
        w[keep, c] = 1
    return w, scores


def train(x, xt, a, at, W0, mask, seed, epochs=200, lr=1e-3):
    W = W0 * mask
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
        gW = (x.T @ (dv @ E.T)) * mask
        mW = b1 * mW + (1 - b1) * gW
        vW = b2 * vW + (1 - b2) * gW * gW
        W -= lr * (mW / (1 - b1**ep)) / (np.sqrt(vW / (1 - b2**ep)) + eps)
    return float(circ_err(at, to_angle((xt @ W) @ PHASE)).mean()), W


def main():
    theta = load_theta()
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            x, xt, a, at = session(tag, seed, theta[(tag, seed)])
            ch = channels(x, a)
            target = np.rint(a / 11.25).astype(int) % N
            pos = pos_mask(ch)
            neg, _ = neg_selected(x, target, pos)
            rng = np.random.default_rng(seed * 100 + 7)
            neg_rand = np.zeros_like(pos)
            for c in range(N):
                cand = np.flatnonzero(pos[:, c] == 0)
                keep = rng.choice(cand, N_NEG, replace=False)
                neg_rand[keep, c] = 1
            fan_pos = pos.sum(0)
            fan_neg = neg.sum(0)
            Wpos = pos / np.where(fan_pos > 0, fan_pos, 1)[None, :]
            Wsel = Wpos.copy()
            Wsel[neg > 0] = -1.0 / np.maximum(fan_neg, 1)[None, :].repeat(K, 0)[neg > 0]
            Wrnd = Wpos.copy()
            Wrnd[neg_rand > 0] = -1.0 / np.maximum(neg_rand.sum(0), 1)[None, :].repeat(K, 0)[neg_rand > 0]
            Wexc = Wpos.copy()
            Wexc[neg > 0] = 1.0 / np.maximum(fan_neg, 1)[None, :].repeat(K, 0)[neg > 0]

            m_pos, _ = train(x, xt, a, at, Wpos, pos, seed)
            m_sel, _ = train(x, xt, a, at, Wsel, (pos + neg > 0).astype(float), seed)
            m_rnd, _ = train(x, xt, a, at, Wrnd, (pos + neg_rand > 0).astype(float), seed)
            m_exc, _ = train(x, xt, a, at, Wexc, (pos + neg > 0).astype(float), seed)
            rows.append({"tag": tag, "seed": seed, "pos": m_pos, "neg_sel": m_sel, "neg_rand": m_rnd, "neg_exc": m_exc,
                         "d_sel": m_sel - m_pos, "d_rand": m_rnd - m_pos, "d_exc": m_exc - m_pos,
                         "n_pos": int(pos.sum()), "n_neg": int(neg.sum())})
        print(tag, "done", flush=True)

    (HERE / "result_c2_negative.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("pos", "neg_sel", "neg_rand", "neg_exc", "d_sel", "d_rand", "d_exc"):
        print(key, round(float(np.mean([r[key] for r in rows])), 3))
    for key in ("d_sel", "d_rand", "d_exc"):
        vals = []
        for tag in TAGS:
            vals.append(np.mean([r[key] for r in rows if r["tag"] == tag]))
        m = float(np.mean(vals)); se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
        print(key, "animal mean", round(m, 3), "CI", [round(m - 2.776 * se, 3), round(m + 2.776 * se, 3)])


if __name__ == "__main__":
    main()
