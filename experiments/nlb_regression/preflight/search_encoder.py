"""Can a 16-bit binarised code of MC_Maze spiking activity approach ridge?

The spec fixes B = K*L <= 16 and asks for a deterministic Boolean decoder of
those B bits (8 output bits, 4 per velocity axis).  Binarisation is lossy, so
the only honest question is: how close can the *ceiling* of any such decoder
get to the ridge it is supposed to approximate?

For every (constructor, K, L) with K*L <= 16 this script measures, on val:

  eff_bits      log2(#distinct train patterns) -- how much code space is real
  ridge_K       ridge on the same K continuous features (before binarising)
  ceil_seen     per-pattern mean velocity, scored on val rows whose pattern
                was seen in train  -> best a pattern-keyed decoder can do
  ceil_all      same, unseen val patterns fall back to the global mean
  code_all      per-output-bit majority code -> 4-bit decode, i.e. what an
                RCG netlist would actually emit after a perfect cover
  code_teacher  same code vs the teacher Q(v): the compressor term

References printed once: full ridge (852 feats), baseline std, quant floor.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    K, LAGS, LEVELS, NWB, OUT, bits_to_int, build_features, encode_therm,
    load_session, ridge, therm_edges,
)

BITS_PER_AXIS = 4
MAX_B = 16


def causal_smooth(X, win=5):
    """Causal moving average over `win` bins (past only) -- still leak-free."""
    out = np.zeros_like(X)
    c = np.cumsum(X, axis=0, dtype=np.float64)
    for i in range(X.shape[1]):
        out[win - 1:, i] = (c[win - 1:, i] - np.concatenate([[0.0], c[:-win, i]])) / win
    return out


def unit_picks(W, K, n_units):
    """Top-K *distinct units* by max|coef|, taking each unit's best lag."""
    imp = np.abs(W).max(axis=1).reshape(LAGS, n_units).max(axis=0)
    units = np.argsort(imp)[::-1][:K]
    per = np.abs(W).max(axis=1).reshape(LAGS, n_units)
    picks = [(int(u), int(np.argmax(per[:, u]))) for u in units]
    return picks


def fit_thresholds(f, L):
    """Quantile thresholds, de-duplicated so L_eff reflects reality."""
    raw = np.quantile(f, [(i + 1) / (L + 1) for i in range(L)])
    return np.unique(raw)


def encode_with(f, thr):
    if len(thr) == 0:
        return np.zeros((len(f), 0), dtype=np.uint8)
    return (f[:, None] > thr[None, :]).astype(np.uint8)


def rmse(p, t):
    return np.sqrt(((p - t) ** 2).mean(axis=0))


def pls2(X, Y, n_comp):
    """Supervised projection (NIPALS PLS2). Fit on TRAIN rows only.

    Uses train labels, which is legal: the spec forbids val/test, not train.
    """
    Xc = X.astype(np.float64).copy()
    Yc = Y.astype(np.float64).copy()
    Xc -= Xc.mean(0)
    Yc -= Yc.mean(0)
    Ws = []
    for _ in range(n_comp):
        U, _, _ = np.linalg.svd(Xc.T @ Yc) if Xc.shape[1] <= 2000 else (None, None, None)
        if U is None:
            break
        w = U[:, 0]
        t = Xc @ w
        tt = float(t @ t)
        if tt < 1e-12:
            break
        p = Xc.T @ t / tt
        q = Yc.T @ t / tt
        Xc -= np.outer(t, p)
        Yc -= np.outer(t, q)
        Ws.append(w)
        if len(Ws) >= n_comp:
            break
    return np.array(Ws).T  # [n_feat, n_comp]


def main():
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr, va = split == "train", split == "val"
    n_units = len(units)

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    ym, ys = y[tr].mean(0), y[tr].std(0)
    Ztr, Zva = (X[tr] - xm) / xs, (X[va] - xm) / xs
    Ytr_s = (y[tr] - ym) / ys

    pred, best = None, None
    for a in (1, 10, 100, 1000, 10000, 100000):
        W = ridge(Ztr, Ytr_s, a)
        Wp = (W * ys[None, :]) / xs[:, None]
        bp = ym - xm @ Wp
        p = X[va] @ Wp + bp
        r = rmse(p, y[va])
        rall = float(np.sqrt(((p - y[va]) ** 2).sum(1).mean()))
        if best is None or rall < best[0]:
            best, pred = (rall, a), p
    best_alpha = best[1]
    W_full = ridge(Ztr, Ytr_s, best_alpha)
    Wp = (W_full * ys[None, :]) / xs[:, None]
    bp = ym - xm @ Wp
    pred_full = X[va] @ Wp + bp
    r_full = rmse(pred_full, y[va])
    r_full_all = float(np.sqrt(((pred_full - y[va]) ** 2).sum(1).mean()))

    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / (2 ** BITS_PER_AXIS - 1)
    qcode = lambda v: np.clip(np.round((v - lo) / step), 0, 15).astype(np.int16)
    qdec = lambda c: lo + c * step
    floor = rmse(qdec(qcode(y[va])), y[va])
    base_std = y[va].std(0)

    print(f"full ridge (852): rmse_x={r_full[0]:.2f} rmse_y={r_full[1]:.2f} all={r_full_all:.2f}")
    print(f"baseline std    : x={base_std[0]:.2f} y={base_std[1]:.2f}")
    print(f"quant floor     : x={floor[0]:.2f} y={floor[1]:.2f}")
    print(f"step_x={step[0]:.2f} step_y={step[1]:.2f} mm/s\n")

    # ---- feature constructors (train-only fit) ----
    S = causal_smooth(X, 5)
    Zs_tr, Zs_va = (S[tr] - S[tr].mean(0)) / np.where(S[tr].std(0) < 1e-8, 1, S[tr].std(0)), \
                   (S[va] - S[tr].mean(0)) / np.where(S[tr].std(0) < 1e-8, 1, S[tr].std(0))
    _, _, Vt = np.linalg.svd(Ztr, full_matrices=False)
    _, _, Vt_s = np.linalg.svd(Zs_tr, full_matrices=False)
    Ppls = pls2(Ztr, Ytr_s, MAX_B)          # supervised, train-only
    Ppls_s = pls2(Zs_tr, Ytr_s, MAX_B)

    def ctor(name, kk):
        if name == "unit_raw":
            picks = unit_picks(W_full, kk, n_units)
            cols = np.array([lag * n_units + u for u, lag in picks])
            return X[tr][:, cols], X[va][:, cols]
        if name == "unit_smooth":
            picks = unit_picks(W_full, kk, n_units)
            cols = np.array([lag * n_units + u for u, lag in picks])
            return S[tr][:, cols], S[va][:, cols]
        if name == "pop_rate":
            rate = X[tr].mean(0).reshape(LAGS, n_units).max(axis=0)
            units_k = np.argsort(rate)[::-1][:kk]
            per = np.abs(W_full).max(axis=1).reshape(LAGS, n_units)
            picks = [(int(u), int(np.argmax(per[:, u]))) for u in units_k]
            cols = np.array([lag * n_units + u for u, lag in picks])
            return X[tr][:, cols], X[va][:, cols]
        if name == "pca_raw":
            return Ztr @ Vt[:kk].T, Zva @ Vt[:kk].T
        if name == "pca_smooth":
            return Zs_tr @ Vt_s[:kk].T, Zs_va @ Vt_s[:kk].T
        if name == "pls":
            return Ztr @ Ppls[:, :kk], Zva @ Ppls[:, :kk]
        if name == "pls_smooth":
            return Zs_tr @ Ppls_s[:, :kk], Zs_va @ Ppls_s[:, :kk]
        raise ValueError(name)

    ctors = ["unit_raw", "unit_smooth", "pop_rate", "pca_raw", "pca_smooth", "pls", "pls_smooth"]
    combos = [(kk, L) for kk, L in itertools.product(range(1, 17), range(1, 17))
              if kk * L <= MAX_B and kk <= 16]
    combos = [(kk, L) for kk, L in combos if kk in (1, 2, 3, 4, 5, 6, 8, 12, 16)]
    print(f"sweeping {len(ctors)} constructors x {len(combos)} (K,L) with K*L<={MAX_B}")

    rows = []
    for cname in ctors:
        for kk, L in combos:
            Ftr, Fva = ctor(cname, kk)
            thr = [fit_thresholds(Ftr[:, j], L) for j in range(kk)]
            Btr = np.concatenate([encode_with(Ftr[:, j], thr[j]) for j in range(kk)], axis=1) \
                if kk else np.zeros((len(Ftr), 0), np.uint8)
            Bva = np.concatenate([encode_with(Fva[:, j], thr[j]) for j in range(kk)], axis=1) \
                if kk else np.zeros((len(Fva), 0), np.uint8)
            B = Btr.shape[1]
            if B == 0:
                continue
            p_tr, p_va = bits_to_int(Btr), bits_to_int(Bva)

            upat, inv_tr = np.unique(p_tr, return_inverse=True)
            cnt = np.bincount(inv_tr, minlength=len(upat))
            # per-pattern mean velocity
            mean_vx = np.bincount(inv_tr, weights=y[tr][:, 0], minlength=len(upat)) / cnt
            mean_vy = np.bincount(inv_tr, weights=y[tr][:, 1], minlength=len(upat)) / cnt
            # per-pattern majority of each output bit
            ct_tr = qcode(y[tr])
            bit_idx = np.zeros((len(upat), 8), dtype=np.int16)
            for ax in range(2):
                for b in range(BITS_PER_AXIS):
                    lab = (ct_tr[:, ax] >> b) & 1
                    s = np.bincount(inv_tr, weights=lab, minlength=len(upat))
                    one = (s > cnt / 2.0).astype(np.int16)
                    one[cnt == 0] = 0
                    bit_idx[:, ax * 4 + b] = one

            pos = np.clip(np.searchsorted(upat, p_va), 0, len(upat) - 1)
            seen = upat[pos] == p_va
            unseen_frac = float(1.0 - seen.mean())

            mean_all = y[tr].mean(0)
            mx = np.where(seen, mean_vx[pos], mean_all[0])
            my = np.where(seen, mean_vy[pos], mean_all[1])
            p_mean_all = np.column_stack([mx, my])

            bits_va = np.zeros((len(p_va), 8), dtype=np.int16)
            bits_va[seen] = bit_idx[pos[seen]]
            fb = qcode(mean_all[None, :])[0]
            for ax in range(2):
                for b in range(BITS_PER_AXIS):
                    bits_va[~seen, ax * 4 + b] = (fb[ax] >> b) & 1
            codes = np.zeros((len(p_va), 2), dtype=np.int16)
            for ax in range(2):
                for b in range(BITS_PER_AXIS):
                    codes[:, ax] |= bits_va[:, ax * 4 + b] << b
            p_code = qdec(codes)
            teacher_va = qdec(qcode(y[va]))

            # Ideal compressor: emit the code nearest the pattern's MEAN velocity.
            # This is the best any per-pattern code emitter can do; the gap to
            # p_code is the cost of the spec's per-bit majority conflict rule.
            p_mean_code = np.zeros((len(p_va), 2), dtype=np.int16)
            p_mean_code[seen] = qcode(np.column_stack([mean_vx[pos[seen]], mean_vy[pos[seen]]]))
            p_mean_code[~seen] = qcode(mean_all[None, :])[0]
            p_mean_dec = qdec(p_mean_code)

            # reduced ridge on the same K continuous features
            if kk >= 1:
                fm, fs = Ftr.mean(0), Ftr.std(0)
                fs = np.where(fs < 1e-8, 1.0, fs)
                fym, fys = y[tr].mean(0), y[tr].std(0)
                fys = np.where(fys < 1e-8, 1.0, fys)
                Wr = ridge((Ftr - fm) / fs, (y[tr] - fym) / fys, 1000.0)
                Wrp = (Wr * fys[None, :]) / fs[:, None]
                brp = fym - fm @ Wrp
                rk = rmse(Fva @ Wrp + brp, y[va])
            else:
                rk = np.array([np.nan, np.nan])

            rows.append({
                "constructor": cname, "K": kk, "L": L, "B": int(B),
                "L_eff": int(sum(len(t) for t in thr)),
                "n_pat_tr": int(len(upat)),
                "n_pat_va": int(len(np.unique(p_va))),
                "eff_bits": round(float(np.log2(len(upat))), 2),
                "unseen_frac": round(unseen_frac, 4),
                "ridge_K_all": round(float(np.sqrt(((Fva @ Wrp + brp - y[va]) ** 2).sum(1).mean())), 2)
                if kk else None,
                "ceil_seen_x": round(float(rmse(p_mean_all[seen], y[va][seen])[0]), 2) if seen.any() else None,
                "ceil_seen_y": round(float(rmse(p_mean_all[seen], y[va][seen])[1]), 2) if seen.any() else None,
                "ceil_all_x": round(float(rmse(p_mean_all, y[va])[0]), 2),
                "ceil_all_y": round(float(rmse(p_mean_all, y[va])[1]), 2),
                "ceil_all": round(float(np.sqrt(((p_mean_all - y[va]) ** 2).sum(1).mean())), 2),
                "code_all_x": round(float(rmse(p_code, y[va])[0]), 2),
                "code_all_y": round(float(rmse(p_code, y[va])[1]), 2),
                "code_all": round(float(np.sqrt(((p_code - y[va]) ** 2).sum(1).mean())), 2),
                "code_teacher": round(float(np.sqrt(((p_code - teacher_va) ** 2).sum(1).mean())), 2),
                "mean_code_x": round(float(rmse(p_mean_dec, y[va])[0]), 2),
                "mean_code_y": round(float(rmse(p_mean_dec, y[va])[1]), 2),
                "mean_code_all": round(float(np.sqrt(((p_mean_dec - y[va]) ** 2).sum(1).mean())), 2),
                "mean_code_teacher": round(float(np.sqrt(((p_mean_dec - teacher_va) ** 2).sum(1).mean())), 2),
            })

    rows.sort(key=lambda r: r["mean_code_all"])
    hdr = (f"{'ctor':12s} {'K':>2s} {'L':>2s} {'B':>2s} {'#pat':>6s} {'eff':>5s} "
           f"{'unseen':>7s} {'ridgeK':>7s} {'ceil_x':>7s} {'ceil_y':>7s} "
           f"{'mc_x':>7s} {'mc_y':>7s} {'mcall':>7s} {'mb_x':>7s} {'mb_y':>7s} {'mball':>7s}")

    def show(rs, title, n=16):
        print(f"\n--- {title} ---\n{hdr}")
        for r in rs[:n]:
            print(f"{r['constructor']:12s} {r['K']:2d} {r['L']:2d} {r['B']:2d} {r['n_pat_tr']:6d} "
                  f"{r['eff_bits']:5.1f} {r['unseen_frac']:7.3f} "
                  f"{(r['ridge_K_all'] if r['ridge_K_all'] is not None else float('nan')):7.2f} "
                  f"{r['ceil_all_x']:7.2f} {r['ceil_all_y']:7.2f} "
                  f"{r['mean_code_x']:7.2f} {r['mean_code_y']:7.2f} {r['mean_code_all']:7.2f} "
                  f"{r['code_all_x']:7.2f} {r['code_all_y']:7.2f} {r['code_all']:7.2f}")

    show(rows, "ranked by IDEAL COMPRESSOR (mean_code_all)")
    show(sorted(rows, key=lambda r: r["code_all"]), "ranked by SPEC RULE (per-bit majority)")

    spec = [r for r in rows if r["constructor"] == "unit_raw" and r["K"] == 4 and r["L"] == 4]
    if spec:
        s = spec[0]
        print(f"\n--- spec baseline (unit_raw K=4 L=4 B=16) ---")
        print(f"  distinct patterns={s['n_pat_tr']} eff_bits={s['eff_bits']}  "
              f"ceil=({s['ceil_all_x']},{s['ceil_all_y']})  "
              f"ideal={s['mean_code_all']}  spec_rule={s['code_all']}")

    IDEAL = (rows[0]["mean_code_all"] <= 999)
    best_ideal = rows[0]
    best_spec = sorted(rows, key=lambda r: r["code_all"])[0]
    print(f"\nBEST ideal compressor : {best_ideal['mean_code_all']:.2f} "
          f"({best_ideal['constructor']} K={best_ideal['K']} L={best_ideal['L']} B={best_ideal['B']})")
    print(f"BEST spec rule        : {best_spec['code_all']:.2f} "
          f"({best_spec['constructor']} K={best_spec['K']} L={best_spec['L']} B={best_spec['B']})")
    print(f"full ridge (852)      : {r_full_all:.2f}   baseline std: "
          f"{float(np.hypot(base_std[0], base_std[1])):.2f}")
    for label, v in (("ideal", best_ideal["mean_code_all"]), ("spec", best_spec["code_all"])):
        print(f"  {label:5s} vs ridge: {v - r_full_all:+.2f} "
              f"({100*(v-r_full_all)/r_full_all:+.1f}%)")

    best = best_ideal

    payload = {
        "nwb": str(NWB.name),
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "bits_per_axis": BITS_PER_AXIS,
        "max_bits": MAX_B,
        "references": {
            "full_ridge_852": {"x": round(float(r_full[0]), 2), "y": round(float(r_full[1]), 2),
                               "all": round(r_full_all, 2), "alpha": float(best_alpha)},
            "baseline_std": {"x": round(float(base_std[0]), 2), "y": round(float(base_std[1]), 2)},
            "quantization_floor": {"x": round(float(floor[0]), 2), "y": round(float(floor[1]), 2)},
            "step": {"x": round(float(step[0]), 2), "y": round(float(step[1]), 2)},
        },
        "best": best,
        "rows": rows,
    }
    (OUT / "encoder_search_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    import csv
    with (OUT / "encoder_search_result.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT/'encoder_search_result.json'} and .csv ({len(rows)} configs)")


if __name__ == "__main__":
    main()
