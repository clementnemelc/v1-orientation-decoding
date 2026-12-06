"""Probe 3: how much does the encoder degeneracy cost, and what fixes it?

For several threshold schemes, measure:
  - distinct 16-bit patterns actually reachable (train)
  - the BEST possible val RMSE for any decoder keyed on that pattern
    (per-pattern mean velocity = the ceiling of the whole RCG idea)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BIN, K, LAGS, LEVELS, NWB, bits_to_int, build_features, encode_therm,
    load_session, ridge, therm_edges,
)

BITS_PER_AXIS = 4


def ceiling(pat_tr, pat_va, y_tr, y_va, lo, step, qcode, qdec, bits=4, kind="mean"):
    """Best val RMSE for a decoder that only sees the pattern id."""
    pats = np.unique(pat_tr)
    # per-pattern prediction
    if kind == "mean":
        table = {}
        for p in pats:
            m = pat_tr == p
            table[p] = y_tr[m].mean(0)
        pred = np.array([table[p] if p in table else y_tr.mean(0) for p in pat_va])
        return np.sqrt(((pred - y_va) ** 2).mean(0))
    else:
        # majority quantized code per pattern
        codes = np.zeros((len(pat_tr), 2), dtype=np.int16)
        c = qcode(y_tr)
        for ax in range(2):
            for b in range(bits):
                for p in pats:
                    m = pat_tr == p
                    codes[m, ax] |= (int(np.mean((c[m, ax] >> b) & 1) >= 0.5) << b)
        table = {p: codes[pat_tr == p][0] for p in pats}
        glob = qdec(np.array([np.median(qcode(y_tr), axis=0)]))[0]
        pred = np.array([
            qdec(table[p]) if p in table else glob for p in pat_va
        ])
        return np.sqrt(((pred - y_va) ** 2).mean(0))


def main():
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr, va = split == "train", split == "val"

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    ym, ys = y[tr].mean(0), y[tr].std(0)
    W = ridge((X[tr] - xm) / xs, (y[tr] - ym) / ys, 10000.0)
    importance = np.abs(W).max(axis=1)
    sel = np.argsort(importance)[-K:][::-1]

    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / (2 ** BITS_PER_AXIS - 1)
    qcode = lambda v: np.clip(np.round((v - lo) / step), 0, 15).astype(np.int16)
    qdec = lambda c: lo + c * step

    Xr_tr, Xr_va = X[tr][:, sel], X[va][:, sel]
    print(f"selected cols={sel.tolist()}")
    print(f"baseline val std       x={y[va][:,0].std():7.2f} y={y[va][:,1].std():7.2f}")
    print(f"step_x={step[0]:.2f} step_y={step[1]:.2f} mm/s")
    print()

    schemes = {}
    # S1: spec default (quantiles on raw)
    schemes["S1 spec quantile[.2,.4,.6,.8]"] = [
        therm_edges(Xr_tr[:, k], (0.2, 0.4, 0.6, 0.8)) for k in range(K)
    ]
    # S2: quantiles computed on the NONZERO part, prepend 0
    s2 = []
    for k in range(K):
        col = Xr_tr[:, k]
        nz = col[col > 0]
        q = np.quantile(nz, (0.25, 0.5, 0.75)) if len(nz) else np.zeros(3)
        s2.append(np.array([0.0, *q]))
    schemes["S2 quantile on nonzero + 0"] = s2
    # S3: thresholds on the observed support only
    schemes["S3 support [0.5,1.5,2.5]"] = [
        np.array([0.5, 1.5, 2.5]) for _ in range(K)
    ]
    schemes["S4 support [0,1,2]"] = [np.array([0.0, 1.0, 2.0]) for _ in range(K)]
    # S5: smoothed counts over 50ms then raw quantiles
    sm = np.zeros_like(Xr_tr)
    for k in range(K):
        sm[:, k] = np.convolve(Xr_tr[:, k], np.ones(5) / 5, mode="full")[: len(Xr_tr)]
    schemes["S5 50ms-smoothed quantile"] = [
        therm_edges(sm[:, k], (0.2, 0.4, 0.6, 0.8)) for k in range(K)
    ]

    print(f"{'scheme':34s} {'L':>2s} {'#pat_tr':>7s} {'#pat_va':>7s} "
          f"{'ceil_mean_x':>11s} {'ceil_mean_y':>11s} {'ceil_q_x':>8s} {'ceil_q_y':>8s}")
    for name, edges in schemes.items():
        L = min(len(e) for e in edges)
        Btr = encode_therm(Xr_tr, edges)
        Bva = encode_therm(Xr_va, edges)
        pat_tr, pat_va = bits_to_int(Btr), bits_to_int(Bva)
        unseen = (~np.isin(pat_va, np.unique(pat_tr))).sum()
        cm = ceiling(pat_tr, pat_va, y[tr], y[va], lo, step, qcode, qdec, kind="mean")
        cq = ceiling(pat_tr, pat_va, y[tr], y[va], lo, step, qcode, qdec, kind="q")
        print(f"{name:34s} {L:2d} {len(np.unique(pat_tr)):7d} {len(np.unique(pat_va)):7d} "
              f"{cm[0]:11.2f} {cm[1]:11.2f} {cq[0]:8.2f} {cq[1]:8.2f}"
              + (f"  unseen_val={unseen}" if unseen else ""))

    print()
    print("Read: ceil_mean_* is the best any pattern-keyed decoder can do,")
    print("      i.e. the ceiling of RCG-A/B for that encoder.")
    print("      baseline std (x,y) above is the 'predict the mean' floor.")


if __name__ == "__main__":
    main()

