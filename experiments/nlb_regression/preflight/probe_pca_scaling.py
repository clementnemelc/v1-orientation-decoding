"""Probe 4: does a continuous (PCA) encoding actually produce a real B=16 space,
and does the repo's cube engine then hit its scaling wall?
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BIN, K, LAGS, LEVELS, N, NWB, bits_to_int, build_features, encode_therm,
    greedy_cover_domain, load_session, maximal_cubes_domain,
    maximal_cubes_naive, ridge, therm_edges,
)

BITS_PER_AXIS = 4


def main():
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr, va = split == "train", split == "val"

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    Ztr = (X[tr] - xm) / xs
    Zva = (X[va] - xm) / xs

    # train-only PCA
    U, S, Vt = np.linalg.svd(Ztr, full_matrices=False)
    P = Vt[:K]                     # [K, 852]
    Ptr = Ztr @ P.T                # [n, K]
    Pva = Zva @ P.T
    ev = (S ** 2) / np.sum(S ** 2)
    print(f"PCA explained variance (first {K}): {np.round(ev[:K], 4).tolist()}")
    print(f"PC stds train: {np.round(Ptr.std(0), 3).tolist()}")

    edges = [therm_edges(Ptr[:, k], (0.2, 0.4, 0.6, 0.8)) for k in range(K)]
    Btr = encode_therm(Ptr, edges)
    Bva = encode_therm(Pva, edges)
    pat_tr, pat_va = bits_to_int(Btr), bits_to_int(Bva)
    dom = sorted(np.unique(pat_tr).tolist())
    print(f"\ndistinct patterns: train={len(dom)} / 625 theoretical; val={len(np.unique(pat_va))}")
    print(f"train rows per pattern: min={min(np.bincount(pat_tr).min(), 999999)} "
          f"median={int(np.median(np.bincount(pat_tr)[np.bincount(pat_tr)>0]))} "
          f"max={np.bincount(pat_tr).max()}")

    # ceiling
    tab = {}
    for p in dom:
        tab[p] = y[tr][pat_tr == p].mean(0)
    glob = y[tr].mean(0)
    pred = np.array([tab.get(p, glob) for p in pat_va])
    r = np.sqrt(((pred - y[va]) ** 2).mean(0))
    print(f"ceiling (per-pattern mean) val RMSE: x={r[0]:.2f} y={r[1]:.2f}  "
          f"[baseline std x={y[va][:,0].std():.2f} y={y[va][:,1].std():.2f}]")

    # label conflicts, variant B
    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / 15.0
    code = np.clip(np.round((y[tr] - lo) / step), 0, 15).astype(np.int16)
    print("\nVariant B per-bit conflicts (same pattern, different bit):")
    tot = 0
    for ax in range(2):
        for b in range(BITS_PER_AXIS):
            lab = (code[:, ax] >> b) & 1
            conf = 0
            for p in dom:
                m = pat_tr == p
                if len(np.unique(lab[m])) > 1:
                    conf += 1
            tot += conf
            print(f"  ax{ax}b{b}: {conf}/{len(dom)} patterns conflict")
    print(f"  total conflicting (bit,pattern) = {tot}/{len(dom)*8} = {tot/(len(dom)*8):.1%}")

    # cube engine scaling on ONE output bit
    print("\n=== repo cube engine on this real B=16 space (one output bit) ===")
    ax, b = 0, 3
    lab = (code[:, ax] >> b) & 1
    maj = {}
    for p in dom:
        m = pat_tr == p
        maj[p] = int(np.mean(lab[m]) >= 0.5)
    E = {p for p, l in maj.items() if l == 1}
    print(f"|E| = {len(E)} of {len(dom)}")

    t = time.perf_counter()
    cn = maximal_cubes_naive(E)
    t_naive = time.perf_counter() - t
    print(f"  domain-blind (repo) cubes={len(cn)}  ({t_naive:.2f}s)")

    t = time.perf_counter()
    cd = maximal_cubes_domain(E, dom)
    t_dom = time.perf_counter() - t
    cov, unc = greedy_cover_domain(cd, E, dom)
    print(f"  domain-aware     cubes={len(cd)}  selected={len(cov)} uncovered={len(unc)}  ({t_dom:.2f}s)")
    print(f"  ratio blind/aware = {len(cn)/max(len(cd),1):.1f}x")

    # MILP dense footprint arithmetic for the ALU8-documented case
    print("\n=== MILP cover dense-matrix footprint (scipy LinAlgConstraint) ===")
    for n_e, n_c, label in ((32768, 65280, "16-input ADD (rcg README)"),
                            (len(E), len(cd), "this probe"),
                            (32768, 20000, "spec max_cubes=20000")):
        gb = n_e * n_c * 8 / 1e9
        print(f"  {label:32s} |E|={n_e:6d} cubes={n_c:6d} -> {gb:8.2f} GB dense")


if __name__ == "__main__":
    main()

