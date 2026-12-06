"""Probe: does the existing RCG engine fit the nlb_regression spec?

Builds the real K=4 / L=4 / B=16 thermometer encoding from MC_Maze, then
compares (a) the repo's existing maximal_cubes (domain = all 2^16) against
(b) a domain-aware variant that treats invalid thermometer codes as
don't-cares.  Prints cube counts so the gap is measurable, not argued.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
NWB = STUDY / "data" / "mc_maze_small_train.nwb"
OUT = HERE
BIN = 0.010
LAGS = 6
ALPHA = 1000.0
K = 4
LEVELS = 4
QUANTILES = (0.2, 0.4, 0.6, 0.8)
BITS_PER_AXIS = 4
N = K * LEVELS  # 16


def load_session(path):
    with h5py.File(path, "r") as f:
        st = f["units/spike_times"][:]
        si = f["units/spike_times_index"][:]
        vel = f["processing/behavior/hand_vel/data"][:]
        vts = f["processing/behavior/hand_vel/timestamps"][:]
        starts = f["intervals/trials/start_time"][:]
        stops = f["intervals/trials/stop_time"][:]
        splits = f["intervals/trials/split"][:].astype(str)
    bounds = np.concatenate([[0], si])
    units = [st[bounds[i]:bounds[i + 1]] for i in range(len(si))]
    return units, vel, vts, starts, stops, splits


def build_features(units, vel, vts, starts, stops, splits):
    duration = float(vts[-1])
    edges = np.arange(0.0, duration + BIN, BIN)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = np.zeros((len(units), len(centers)), dtype=np.float32)
    for i, t in enumerate(units):
        counts[i], _ = np.histogram(t, bins=edges)
    counts = counts.T
    y = np.column_stack([
        np.interp(centers, vts, vel[:, 0]),
        np.interp(centers, vts, vel[:, 1]),
    ]).astype(np.float32)
    split = np.full(len(centers), "none", dtype=object)
    for a, b, lab in zip(starts, stops, splits):
        split[(centers >= a) & (centers < b)] = lab
    feats = []
    for lag in range(LAGS):
        sh = np.zeros_like(counts)
        if lag:
            sh[lag:] = counts[:-lag]
        else:
            sh = counts
        feats.append(sh)
    X = np.concatenate(feats, axis=1).astype(np.float32)
    return X, y, split


def ridge(Xtr, Ytr, alpha):
    G = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1], dtype=np.float64)
    return np.linalg.solve(G, Xtr.T @ Ytr)


def therm_edges(x, qs):
    return np.quantile(x, qs)


def encode_therm(X, edges_list):
    """[n, K*L] uint8 thermometer bits."""
    n = X.shape[0]
    out = np.zeros((n, K * LEVELS), dtype=np.uint8)
    for k in range(K):
        for l, tau in enumerate(edges_list[k]):
            out[:, k * LEVELS + l] = (X[:, k] > tau).astype(np.uint8)
    return out


def bits_to_int(bits):
    """Column layout: bit index i = column i (LSB first, matching repo convention)."""
    w = (1 << np.arange(bits.shape[1], dtype=np.int64))
    return (bits.astype(np.int64) * w).sum(axis=1)


def points(mask, value):
    free = (~mask) & ((1 << N) - 1)
    sub = free
    while True:
        yield value | sub
        if sub == 0:
            break
        sub = (sub - 1) & free


def maximal_cubes_naive(error_set, n_domain_points_checked=None):
    """Repo behaviour: expand only while EVERY point of the full 2^N subcube is in E."""
    cubes = set()
    for x in error_set:
        mask = (1 << N) - 1
        value = x
        changed = True
        while changed:
            changed = False
            for i in range(N):
                if not (mask >> i) & 1:
                    continue
                nm = mask & ~(1 << i)
                nv = value & nm
                if all(p in error_set for p in points(nm, nv)):
                    mask, value = nm, nv
                    changed = True
        cubes.add((mask, value))
    ordered = sorted(cubes, key=lambda c: (c[0].bit_count(), c[0], c[1]))
    kept = []
    for c in ordered:
        if any((c[0] & o[0]) == o[0] and (c[1] & o[0]) == o[1] for o in kept):
            continue
        kept.append(c)
    return kept


def maximal_cubes_domain(error_set, domain, max_pass=8):
    """Domain-aware: points outside `domain` are don't-cares."""
    dom = domain
    err = error_set

    def sound(mask, value):
        for p in dom:
            if (p & mask) == value and p not in err:
                return False
        return True

    cubes = set()
    for x in err:
        mask = (1 << N) - 1
        value = x
        changed = True
        passes = 0
        while changed and passes < max_pass:
            changed = False
            passes += 1
            for i in range(N):
                if not (mask >> i) & 1:
                    continue
                nm = mask & ~(1 << i)
                nv = value & nm
                if sound(nm, nv):
                    mask, value = nm, nv
                    changed = True
                    break
        cubes.add((mask, value))
    ordered = sorted(cubes, key=lambda c: (c[0].bit_count(), c[0], c[1]))
    kept = []
    for c in ordered:
        if any((c[0] & o[0]) == o[0] and (c[1] & o[0]) == o[1] for o in kept):
            continue
        kept.append(c)
    return kept


def greedy_cover_domain(cubes, error_set, domain):
    dom = domain
    uncovered = set(error_set)
    cover_map = {}
    for c in cubes:
        mask, value = c
        cover_map[c] = {p for p in dom if (p & mask) == value} & error_set
    selected = []
    while uncovered:
        best, best_gain = None, set()
        for c in cubes:
            g = cover_map[c] & uncovered
            if len(g) > len(best_gain) or (
                len(g) == len(best_gain) and best is not None
                and c[0].bit_count() < best[0].bit_count()
            ):
                best, best_gain = c, g
        if not best_gain:
            break
        selected.append(best)
        uncovered -= best_gain
    return selected, uncovered


def main():
    t0 = time.perf_counter()
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr = split == "train"
    va = split == "val"
    print(f"bins={len(split)} train={tr.sum()} val={va.sum()} features={X.shape[1]}")

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    ym, ys = y[tr].mean(0), y[tr].std(0)
    Xtr = (X[tr] - xm) / xs
    Xva = (X[va] - xm) / xs
    Ytr = (y[tr] - ym) / ys

    W = ridge(Xtr, Ytr, ALPHA)
    # physical weights
    Wp = (W * ys[None, :]) / xs[:, None]
    bp = ym - xm @ Wp
    pred_va = Xva @ Wp + bp
    rmse_full = np.sqrt(((pred_va - y[va]) ** 2).mean(0))
    print(f"full ridge val RMSE  x={rmse_full[0]:.2f} y={rmse_full[1]:.2f}")

    importance = np.abs(W).max(axis=1)
    sel = np.argsort(importance)[-K:][::-1]
    print(f"selected idx={sel.tolist()}")

    # reduced ridge on the K selected continuous features
    Xr_tr = X[tr][:, sel]
    Xr_va = X[va][:, sel]
    rxm, rxs = Xr_tr.mean(0), Xr_tr.std(0)
    rxs[rxs < 1e-8] = 1.0
    rym, rys = y[tr].mean(0), y[tr].std(0)
    Wr = ridge((Xr_tr - rxm) / rxs, (y[tr] - rym) / rys, ALPHA)
    Wrp = (Wr * rys[None, :]) / rxs[:, None]
    brp = rym - rxm @ Wrp
    pred_red_va = Xr_va @ Wrp + brp
    rmse_red = np.sqrt(((pred_red_va - y[va]) ** 2).mean(0))
    print(f"reduced ridge val RMSE x={rmse_red[0]:.2f} y={rmse_red[1]:.2f}")

    # thermometer thresholds, train only
    edges = [therm_edges(X[tr][:, sel][:, k], QUANTILES) for k in range(K)]
    Btr = encode_therm(Xr_tr, edges)
    Bva = encode_therm(Xr_va, edges)

    # validity: monotone within each LEVELS-block
    def valid_mask(bits):
        ok = np.ones(len(bits), bool)
        for k in range(K):
            blk = bits[:, k * LEVELS:(k + 1) * LEVELS]
            ones = blk.sum(1)
            # monotone 0..01..1 -> first `ones` columns are 1
            expected = np.zeros_like(blk)
            for j in range(len(bits)):
                expected[j, :ones[j]] = 1
            ok &= (blk == expected).all(1)
        return ok

    vtr, vva = valid_mask(Btr), valid_mask(Bva)
    print(f"valid ratio train={vtr.mean():.4f} val={vva.mean():.4f}")
    print(f"distinct train patterns={len(np.unique(bits_to_int(Btr)))} "
          f"of theoretical 5^K={5**K} and 2^16={1<<16}")

    # output codebooks from train, 4-bit
    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / (2 ** BITS_PER_AXIS - 1)
    print(f"step_x={step[0]:.3f} step_y={step[1]:.3f} mm/s  "
          f"vector_tol={np.hypot(step[0], step[1]):.3f}")

    def qcode(v):
        c = np.round((v - lo) / step).astype(np.int16)
        return np.clip(c, 0, 2 ** BITS_PER_AXIS - 1)

    def qdecode(c):
        return lo + c * step

    # Variant A teacher = quantized reduced ridge prediction
    teacherA_tr = qdecode(qcode(pred_red_va))  # placeholder, fixed below
    pred_red_tr = Xr_tr @ Wrp + brp
    codeA_tr = qcode(pred_red_tr)
    teacherA_tr = qdecode(codeA_tr)
    codeB_tr = qcode(y[tr])

    # quantization floor on val
    floor = np.sqrt(((qdecode(qcode(y[va])) - y[va]) ** 2).mean(0))
    print(f"quantization floor val x={floor[0]:.2f} y={floor[1]:.2f}")

    pat_tr = bits_to_int(Btr)
    dom_all = sorted(set(np.unique(pat_tr).tolist()))
    print(f"\ndomain (observed valid patterns) = {len(dom_all)}")

    for name, codes in (("A", codeA_tr), ("B", codeB_tr)):
        print(f"\n=== Variant {name} ===")
        for axis in range(2):
            for bit in range(BITS_PER_AXIS):
                lab = (codes[:, axis] >> bit) & 1
                # majority label per pattern + conflict count
                conflict = 0
                y_pat = {}
                for p, l in zip(pat_tr, lab):
                    y_pat.setdefault(p, []).append(int(l))
                majority = {p: int(np.mean(v) >= 0.5) for p, v in y_pat.items()}
                for v in y_pat.values():
                    if len(set(v)) > 1:
                        conflict += 1
                E = {p for p, l in majority.items() if l == 1}
                if not E or len(E) == len(majority):
                    print(f"  ax{axis}b{bit}: |E|={len(E)} trivial (const), conflicts={conflict}")
                    continue
                t = time.perf_counter()
                cubes_naive = maximal_cubes_naive(E)
                cov_naive, unc_naive = greedy_cover_domain(cubes_naive, E, dom_all)
                t1 = time.perf_counter() - t
                t = time.perf_counter()
                cubes_dom = maximal_cubes_domain(E, dom_all)
                cov_dom, unc_dom = greedy_cover_domain(cubes_dom, E, dom_all)
                t2 = time.perf_counter() - t
                print(f"  ax{axis}b{bit}: |E|={len(E):4d} conf={conflict:4d} | "
                      f"naive cubes={len(cubes_naive):4d} sel={len(cov_naive):4d} unc={len(unc_naive):3d} ({t1:.1f}s) | "
                      f"domain cubes={len(cubes_dom):4d} sel={len(cov_dom):4d} unc={len(unc_dom):3d} ({t2:.1f}s)")
        print()
    print(f"total {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
