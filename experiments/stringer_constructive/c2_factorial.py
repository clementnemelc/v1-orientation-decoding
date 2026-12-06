"""C2-rooted 4-factor lattice (A/B/C/K), measured values + Hasse diagram PNG.

Factors:
  A: info D (C2 side votes) -> F (NB)
  B: fan-out 2 (C2) -> 16 (cosine profile / full NB)
  C: bin -> therm8
  K: 128 -> 1024

5 main animals, seeds 0-9, test MAE. No matplotlib: draw with Pillow.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PREPARED = Path("data/stringer_single_trial/prepared")
TAGS = ("GT2_2019_04_17_1", "GT3_2019_04_17_1", "TX38_2019_05_02_2", "TX39_2019_05_02_1", "TX40_2019_05_02_1")
SEEDS = tuple(range(10))
N = 16
PHI = 11.25 * np.arange(N)
PHASE = np.exp(1j * np.deg2rad(2 * PHI))
FACTORS = ("A", "B", "C", "K")


def circ_err(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def to_angle(v):
    return np.mod(np.rad2deg(np.angle(v)) / 2, 180)


def decode_post(logits):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return to_angle(p @ PHASE)


def decode_drive(d):
    return to_angle(d @ PHASE)


def load_theta():
    rows = list(csv.DictReader(open(HERE.parent / "threshold_limit" / "result_stage1.csv", encoding="utf-8")))
    return {(r["tag"], int(r["seed"])): float(r["theta"]) for r in rows if r["method"] == "Rb"}


def session(tag, seed, k, theta):
    resp = np.load(PREPARED / f"{tag}_sresp.npy", mmap_mode="r")
    angle = np.load(PREPARED / f"{tag}_theta.npy")
    n = len(angle) // 2
    tr = resp[:n]
    mu = np.asarray(tr.mean(0), dtype=float)
    sd = np.asarray(tr.std(0), dtype=float)
    sd[sd < 1e-8] = 1.0
    ids = np.sort(np.random.default_rng(seed).permutation(resp.shape[1])[:k])
    x = ((np.asarray(tr[:, ids], dtype=float) - mu[ids]) / sd[ids] > theta).astype(float)
    xt = ((np.asarray(resp[n:, ids], dtype=float) - mu[ids]) / sd[ids] > theta).astype(float)
    return x, xt, angle[:n], angle[n:]


def psi_of(x, a):
    ang = np.deg2rad(2 * a)
    return np.mod(np.rad2deg(np.arctan2(x.T @ np.sin(ang), x.T @ np.cos(ang))) / 2, 180)


def c2_w(psi):
    ch = np.rint(psi / 11.25).astype(int) % N
    w = np.zeros((len(ch), N), dtype=float)
    rows = np.arange(len(ch))
    w[rows, (ch - 1) % N] = 1
    w[rows, (ch + 1) % N] = 1
    return w


def cos_w(psi):
    return np.cos(np.deg2rad(2 * (PHI[None, :] - psi[:, None])))


def nb_params(s, labels):
    count = np.bincount(labels, minlength=N).astype(float)
    fired = s.T @ np.eye(N)[labels]
    p = (fired + 1.0) / (count + 2.0)
    logit = np.log(p) - np.log1p(-p)
    bias = np.log1p(-p).sum(0) + np.log((count + 1.0) / (len(labels) + N))
    return logit, bias


def top_k(logit, k):
    centered = logit - logit.mean(1, keepdims=True)
    keep = np.argsort(-np.abs(centered), axis=1, kind="stable")[:, :k]
    out = np.zeros_like(centered)
    np.put_along_axis(out, keep, np.take_along_axis(centered, keep, 1), 1)
    return out


def therm_m(x, levels):
    return np.stack([(x > lv).sum(0) for lv in levels], axis=1) if False else None


def cat_nb_fit(m, labels, k):
    T, J = m.shape
    levels = 9
    logp = np.zeros((J, levels, N))
    counts = np.zeros((J, levels, N))
    for j in range(J):
        flat = m[:, j] * N + labels
        counts[j] = np.bincount(flat, minlength=levels * N).reshape(levels, N)
    for c in range(N):
        cnt = max(1, int((labels == c).sum()))
        logp[:, :, c] = np.log((counts[:, :, c] + 1.0) / (cnt + levels))
    prior = np.array([np.log(((labels == c).sum() + 1.0) / (T + N)) for c in range(N)])
    if k < N:
        score = np.abs(logp - logp.mean(1, keepdims=True)).max(1)  # J x N
        for j in range(J):
            keep = np.argsort(-score[j])[:k]
            mask = np.zeros(N, bool); mask[keep] = True
            logp[j, :, ~mask] = 0.0
    return logp, prior


def cat_loglik(m, logp, prior):
    out = np.zeros((len(m), N))
    for j in range(m.shape[1]):
        out += logp[j, m[:, j], :]
    return out + prior[None, :]


def evaluate(x, xt, a, at, k, A, B, C):
    labels = np.rint(a / 11.25).astype(int) % N
    qs = np.linspace(0, 1, 10)[1:-1]
    levels = np.quantile(x, qs, axis=0)
    m = sum((x > lv).astype(int) for lv in levels)
    mt = sum((xt > lv).astype(int) for lv in levels)
    psi = psi_of(x, a)
    if A == "D":
        W = c2_w(psi) if B == 2 else cos_w(psi)
        fan = np.abs(W).sum(0)
        drive_fit = x @ W if C == "bin" else m @ W
        drive_test = xt @ W if C == "bin" else mt @ W
        d = np.divide(drive_test, fan[None, :], out=np.zeros_like(drive_test), where=fan[None, :] > 0)
        pred = decode_drive(d)
    else:
        if C == "bin":
            logit, bias = nb_params(x, labels)
            if B == 2:
                logit = top_k(logit, 2)
            pred = decode_post(xt @ logit + bias)
        else:
            logp, prior = cat_nb_fit(m, labels, B)
            pred = decode_post(cat_loglik(mt, logp, prior))
    return float(circ_err(at, pred).mean())


def main():
    theta = load_theta()
    corners = {frozenset(): [] for _ in range(16)}
    # all 16 subsets
    corners = {frozenset(s for i, s in enumerate(FACTORS) if mask >> i & 1): [] for mask in range(16)}
    for tag in TAGS:
        for seed in SEEDS:
            for mask in range(16):
                subset = frozenset(s for i, s in enumerate(FACTORS) if mask >> i & 1)
                k = 1024 if "K" in subset else 128
                x, xt, a, at = session(tag, seed, k, theta[(tag, seed)])
                val = evaluate(x, xt, a, at, k, "F" if "A" in subset else "D",
                               16 if "B" in subset else 2, "therm8" if "C" in subset else "bin")
                corners[subset].append(val)
        print(tag, "done", flush=True)
    means = {tuple(sorted(k)): float(np.mean(v)) for k, v in corners.items()}
    (HERE / "result_c2_factorial.json").write_text(json.dumps({"+".join(k) or "C2": v for k, v in means.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in sorted(means.items(), key=lambda z: (len(z[0]), z[0])):
        print("+".join(k) or "C2", round(v, 2))
    draw(means)


def draw(means):
    W, H = 1800, 1100
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    try:
        f_title = ImageFont.truetype(font_path, 34)
        f_node = ImageFont.truetype(font_path, 20)
        f_small = ImageFont.truetype(font_path, 16)
    except Exception:
        f_title = f_node = f_small = ImageFont.load_default()
    colors = {"A": "#c2410c", "B": "#2a78d6", "C": "#1baf7a", "K": "#7c3aed"}
    labels = {"A": "A 完整分布 D→F", "B": "B 扇出 2→16", "C": "C 8 道門檻", "K": "K 神經元 128→1024"}
    layers = {r: sorted([k for k in means if len(k) == r], key=lambda k: [f in k for f in FACTORS], reverse=True) for r in range(5)}
    pos = {}
    for r, layer in layers.items():
        for i, key in enumerate(layer):
            x = W / 2 + (i - (len(layer) - 1) / 2) * 250
            y = H - 120 - r * 210
            pos[key] = (x, y)
    # edges
    for key in means:
        for f in FACTORS:
            if f not in key:
                nk = tuple(sorted(key + (f,)))
                if nk not in means:
                    continue
                x0, y0 = pos[key]; x1, y1 = pos[nk]
                delta = means[nk] - means[key]
                dash = delta > 0
                w = int(round(2 + min(8, abs(delta) * 1.2)))
                color = colors[f]
                if dash:
                    # dashed line
                    n = 18
                    for t in range(n):
                        if t % 2 == 0:
                            xa = x0 + (x1 - x0) * t / n; ya = y0 + (y1 - y0) * t / n
                            xb = x0 + (x1 - x0) * (t + 1) / n; yb = y0 + (y1 - y0) * (t + 1) / n
                            d.line([(xa, ya), (xb, yb)], fill=color, width=w)
                else:
                    d.line([(x0, y0), (x1, y1)], fill=color, width=w)
    # nodes
    for key, (x, y) in pos.items():
        text = "C2" if not key else "+".join(key)
        val = means[key]
        fill = "#1f4e79" if val < 15 else "#2e75b6" if val < 18 else "#9dc3e6"
        fg = "white" if val < 18 else "#0b0b0b"
        box = [x - 72, y - 34, x + 72, y + 34]
        d.rounded_rectangle(box, radius=10, fill=fill, outline="#0b0b0b", width=2)
        d.text((x, y - 10), text, font=f_node, fill=fg, anchor="mm")
        d.text((x, y + 16), f"{val:.2f}°", font=f_small, fill=fg, anchor="mm")
    # legend
    d.text((40, 30), "C2 起點：A/B/C/K 全因子哈斯圖", font=f_title, fill="#0b0b0b")
    d.text((40, 78), "節點＝測試 MAE（5 隻動物、10 seeds 平均）；實線＝誤差下降，虛線＝誤差上升", font=f_small, fill="#444")
    yy = 120
    for f in FACTORS:
        d.line([(40, yy + 8), (95, yy + 8)], fill=colors[f], width=5)
        d.text((105, yy), labels[f], font=f_small, fill="#0b0b0b")
        yy += 30
    img.save(HERE / "c2_hasse.png")
    print("wrote", HERE / "c2_hasse.png")


if __name__ == "__main__":
    main()
