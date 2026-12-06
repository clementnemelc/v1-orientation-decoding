"""Probe 2: why 12 patterns instead of 625, and what it costs.

1. Print the thermometer thresholds actually fitted on spike counts.
2. Sweep alpha properly for full and reduced ridge (no cross-model alpha reuse).
3. Quantify the irrecoverable error from pattern collapse / majority vote.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ALPHA, BIN, K, LAGS, LEVELS, NWB, QUANTILES, bits_to_int, build_features,
    encode_therm, load_session, ridge, therm_edges,
)

BITS_PER_AXIS = 4


def main():
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr, va = split == "train", split == "val"

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    ym, ys = y[tr].mean(0), y[tr].std(0)
    Xtr_s = (X[tr] - xm) / xs
    Xva_s = (X[va] - xm) / xs
    Ytr = (y[tr] - ym) / ys

    # --- proper alpha sweep: full ---
    print("=== full ridge (852 feats), alpha sweep on val ===")
    best = None
    for a in (1, 10, 100, 1000, 10000, 100000):
        W = ridge(Xtr_s, Ytr, a)
        Wp = (W * ys[None, :]) / xs[:, None]
        bp = ym - xm @ Wp
        p = X[va] @ Wp + bp
        r = np.sqrt(((p - y[va]) ** 2).mean(0))
        rall = float(np.sqrt(((p - y[va]) ** 2).sum(1).mean()))
        print(f"  alpha={a:7g} rmse_x={r[0]:8.2f} rmse_y={r[1]:8.2f} all={rall:8.2f}")
        if best is None or rall < best[0]:
            best = (rall, a, W)
    _, a_full, W = best
    Wf = (W * ys[None, :]) / xs[:, None]
    bf = ym - xm @ Wf
    print(f"  best alpha={a_full}")

    importance = np.abs(W).max(axis=1)
    sel = np.argsort(importance)[-K:][::-1]
    print(f"\nselected feature indices (standardized ridge |w|): {sel.tolist()}")
    print(f"  their raw means: {X[tr][:, sel].mean(0)}")
    print(f"  their raw stds : {X[tr][:, sel].std(0)}")
    for k, s in enumerate(sel):
        col = X[tr][:, s]
        uniq, cnt = np.unique(col, return_counts=True)
        print(f"  feat[{k}] (col {s}): n_unique={len(uniq)} top_values={list(zip(uniq[:5].tolist(), cnt[:5].tolist()))}")
        print(f"      quantiles {QUANTILES} -> {np.quantile(col, QUANTILES)}")

    print("\n=== thermometer threshold collapse check ===")
    edges = [therm_edges(X[tr][:, sel][:, k], QUANTILES) for k in range(K)]
    for k in range(K):
        e = edges[k]
        print(f"  feature {k}: thresholds={e.tolist()} distinct={len(set(e.tolist()))} "
              f"{'<-- COLLAPSED' if len(set(e.tolist())) < len(e) else ''}")

    Btr = encode_therm(X[tr][:, sel], edges)
    Bva = encode_therm(X[va][:, sel], edges)
    pat_tr = bits_to_int(Btr)
    pat_va = bits_to_int(Bva)
    print(f"\n  patterns: train distinct={len(np.unique(pat_tr))} val distinct={len(np.unique(pat_va))}")
    print(f"  observed patterns train: {sorted(np.unique(pat_tr).tolist())}")

    # --- proper alpha sweep: reduced ---
    print("\n=== reduced ridge (K=4 feats), alpha sweep on val ===")
    Xr_tr, Xr_va = X[tr][:, sel], X[va][:, sel]
    rxm, rxs = Xr_tr.mean(0), Xr_tr.std(0)
    rxs[rxs < 1e-8] = 1.0
    rym, rys = y[tr].mean(0), y[tr].std(0)
    Zr_tr = (Xr_tr - rxm) / rxs
    Zr_va = (Xr_va - rxm) / rxs
    Yr_tr = (y[tr] - rym) / rys
    best = None
    for a in (1, 10, 100, 1000, 10000, 100000):
        W = ridge(Zr_tr, Yr_tr, a)
        Wp = (W * rys[None, :]) / rxs[:, None]
        bp = rym - rxm @ Wp
        p = Xr_va @ Wp + bp
        r = np.sqrt(((p - y[va]) ** 2).mean(0))
        rall = float(np.sqrt(((p - y[va]) ** 2).sum(1).mean()))
        print(f"  alpha={a:7g} rmse_x={r[0]:8.2f} rmse_y={r[1]:8.2f} all={rall:8.2f}")
        if best is None or rall < best[0]:
            best = (rall, a, W)
    _, a_red, Wr = best
    Wrp = (Wr * rys[None, :]) / rxs[:, None]
    brp = rym - rxm @ Wrp
    pred_red_tr = Xr_tr @ Wrp + brp
    pred_red_va = Xr_va @ Wrp + brp
    print(f"  best alpha={a_red}")

    print(f"\nbaseline val std: x={y[va][:,0].std():.2f} y={y[va][:,1].std():.2f}")

    # --- quantizer ---
    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / 15.0
    print(f"step_x={step[0]:.3f} step_y={step[1]:.3f} mm/s")

    def qcode(v):
        return np.clip(np.round((v - lo) / step), 0, 15).astype(np.int16)

    def qdec(c):
        return lo + c * step

    floor = np.sqrt(((qdec(qcode(y[va])) - y[va]) ** 2).mean(0))
    print(f"quantization floor: x={floor[0]:.2f} y={floor[1]:.2f}")

    # --- irrecoverable loss: best possible predictor given the 16-bit pattern ---
    print("\n=== ceiling of ANY 8-bit decoder that sees only the 16-bit pattern ===")
    for name, code_tr, code_va, true_tr, true_va in (
        ("A vs reduced-ridge teacher", qcode(pred_red_tr), qcode(pred_red_va), None, None),
        ("B vs true velocity", qcode(y[tr]), qcode(y[va]), None, None),
    ):
        # per-pattern majority code, applied to val
        patset = sorted(set(pat_tr.tolist()))
        # majority per bit per pattern, from train
        maj = {}
        for p in patset:
            m = pat_tr == p
            maj[p] = np.array([
                np.round(np.mean((code_tr[m, ax] >> b) & 1) >= 0.5)
                for ax in range(2) for b in range(BITS_PER_AXIS)
            ])
        # apply to val rows: if pattern unseen in train -> fallback global majority
        pred_bits = np.zeros((len(pat_va), 8), dtype=int)
        seen = np.isin(pat_va, patset)
        glob = maj[min(patset, key=lambda p: np.sum(pat_tr == p))]
        for i, p in enumerate(pat_va):
            pred_bits[i] = maj[p] if p in maj else glob
        pc = np.zeros((len(pat_va), 2), dtype=np.int16)
        for ax in range(2):
            for b in range(BITS_PER_AXIS):
                pc[:, ax] |= pred_bits[:, ax * 4 + b] << b
        if name.startswith("B"):
            ref = y[va]
            r = np.sqrt(((qdec(pc) - ref) ** 2).mean(0))
            print(f"  {name}: rmse_vs_true  x={r[0]:.2f} y={r[1]:.2f} "
                  f"(unseen-pattern val rows: {int((~seen).sum())}/{len(seen)})")
            # vs teacher Q(v)
            r2 = np.sqrt(((qdec(pc) - qdec(code_va)) ** 2).mean(0))
            print(f"      rmse_vs_teacher x={r2[0]:.2f} y={r2[1]:.2f}")
        else:
            ref = qdec(code_va)
            r = np.sqrt(((qdec(pc) - ref) ** 2).mean(0))
            print(f"  {name}: rmse_vs_teacher x={r[0]:.2f} y={r[1]:.2f}")
            r2 = np.sqrt(((qdec(pc) - y[va]) ** 2).mean(0))
            print(f"      rmse_vs_true    x={r2[0]:.2f} y={r2[1]:.2f}")

    # how much velocity variance survives inside one pattern?
    print("\n=== within-pattern velocity spread (irreducible for a pattern-keyed decoder) ===")
    for p in sorted(np.unique(pat_tr).tolist())[:12]:
        m = pat_tr == p
        if m.sum() < 2:
            continue
        print(f"  pat={p:5d} n={m.sum():5d}  vx mean={y[tr][m,0].mean():8.1f} std={y[tr][m,0].std():7.1f} "
              f"vy mean={y[tr][m,1].mean():8.1f} std={y[tr][m,1].std():7.1f}")


if __name__ == "__main__":
    main()


