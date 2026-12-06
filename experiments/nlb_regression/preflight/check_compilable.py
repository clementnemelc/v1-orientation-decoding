"""Is the best preflight encoder actually compilable by RCG?

search_encoder.py finds that a 16-bit pattern-keyed decoder can reach ~183 mm/s
(vs ridge 179) if each pattern is labelled by the code of its CONDITIONAL MEAN
velocity instead of a per-bit majority.  A conditional mean is a function of the
pattern, so in principle a Boolean netlist can implement it.

This script builds that truth table and runs the repo's cube machinery on it:
maximal cubes -> greedy cover -> gates / synapses / depth, plus a coverage check.

Key structural point: with L thermometer levels a feature has L+1 legal states,
so the legal input space is (L+1)^K, NOT 2^(K*L).  Every other 15-bit pattern is
an unreachable don't-care, which is exactly what makes the cover cheap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    LAGS, OUT, NWB, bits_to_int, build_features, greedy_cover_domain,
    load_session, maximal_cubes_domain, ridge,
)
from search_encoder import causal_smooth, fit_thresholds, encode_with, pls2, rmse  # noqa: E402

K_USE, L_USE = 3, 5
BITS_PER_AXIS = 4


def valid_codes(K, L):
    out = []
    for combo in np.ndindex(*([L + 1] * K)):
        v = 0
        for j, k in enumerate(combo):
            v |= ((1 << int(k)) - 1) << (j * L)
        out.append(v)
    return sorted(out)


def main():
    units, vel, vts, starts, stops, splits = load_session(NWB)
    X, y, split = build_features(units, vel, vts, starts, stops, splits)
    tr, va = split == "train", split == "val"

    xm, xs = X[tr].mean(0), X[tr].std(0)
    xs[xs < 1e-8] = 1.0
    ym, ys = y[tr].mean(0), y[tr].std(0)
    Ztr, Zva = (X[tr] - xm) / xs, (X[va] - xm) / xs
    S = causal_smooth(X, 5)
    sm, ss = S[tr].mean(0), S[tr].std(0)
    ss[ss < 1e-8] = 1.0
    Zs_tr, Zs_va = (S[tr] - sm) / ss, (S[va] - sm) / ss
    P = pls2(Zs_tr, (y[tr] - ym) / ys, 16)
    Ftr, Fva = Zs_tr @ P[:, :K_USE], Zs_va @ P[:, :K_USE]

    thr = [fit_thresholds(Ftr[:, j], L_USE) for j in range(K_USE)]
    Btr = np.concatenate([encode_with(Ftr[:, j], thr[j]) for j in range(K_USE)], axis=1)
    Bva = np.concatenate([encode_with(Fva[:, j], thr[j]) for j in range(K_USE)], axis=1)
    B = Btr.shape[1]
    print(f"config: pls_smooth K={K_USE} L={L_USE} -> B={B} bits")
    print(f"thresholds per feature: {[len(t) for t in thr]}")

    p_tr, p_va = bits_to_int(Btr), bits_to_int(Bva)
    upat, inv = np.unique(p_tr, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(upat))
    vx = np.bincount(inv, weights=y[tr][:, 0], minlength=len(upat)) / cnt
    vy = np.bincount(inv, weights=y[tr][:, 1], minlength=len(upat)) / cnt

    lo, hi = y[tr].min(0), y[tr].max(0)
    step = (hi - lo) / (2 ** BITS_PER_AXIS - 1)
    qcode = lambda v: np.clip(np.round((v - lo) / step), 0, 15).astype(np.int16)
    qdec = lambda c: lo + c * step

    # per-pattern label = code of the conditional mean
    pat_code = qcode(np.column_stack([vx, vy]))
    print(f"\ndistinct train patterns = {len(upat)}   legal space (L+1)^K = {(L_USE+1)**K_USE}")
    print(f"patterns are all legal: {bool(set(upat.tolist()) <= set(valid_codes(K_USE, L_USE)))}")

    pos = np.clip(np.searchsorted(upat, p_va), 0, len(upat) - 1)
    seen = upat[pos] == p_va
    pred_code = np.zeros((len(p_va), 2), dtype=np.int16)
    pred_code[seen] = pat_code[pos[seen]]
    pred_code[~seen] = qcode(y[tr].mean(0)[None, :])[0]
    pred = qdec(pred_code)
    r = rmse(pred, y[va])
    rall = float(np.sqrt(((pred - y[va]) ** 2).sum(1).mean()))
    print(f"val RMSE of this code table: x={r[0]:.2f} y={r[1]:.2f} all={rall:.2f}")
    print(f"unseen val rows: {int((~seen).sum())}/{len(seen)}")

    # ---- compile 8 output bits ----
    domain = valid_codes(K_USE, L_USE)
    print(f"\ncompiler domain = {len(domain)} legal codes "
          f"(of {1 << B} binary patterns -> {(1 << B) - len(domain)} don't-cares)")
    per_bit, all_cubes = [], set()
    total_selected = 0
    for ax in range(2):
        for b in range(BITS_PER_AXIS):
            lab = (pat_code[:, ax] >> b) & 1
            E = {int(upat[i]) for i in range(len(upat)) if lab[i] == 1}
            if not E:
                per_bit.append({"bit": ax * 4 + b, "cubes": 0, "note": "constant 0"})
                print(f"  bit{ax*4+b}: constant 0")
                continue
            if len(E) == len(upat):
                per_bit.append({"bit": ax * 4 + b, "cubes": 0, "note": "constant 1"})
                print(f"  bit{ax*4+b}: constant 1")
                continue
            cubes = maximal_cubes_domain(E, domain)
            sel, unc = greedy_cover_domain(cubes, E, domain)
            cov_pts = set()
            for c in sel:
                cov_pts |= {p for p in domain if (p & c[0]) == c[1]}
            ok = cov_pts & E == E
            overlaps = cov_pts & (set(domain) - E)
            per_bit.append({
                "bit": ax * 4 + b,
                "maximal_cubes": len(cubes),
                "cubes": len(sel),
                "cube_fan_in": int(sum(c[0].bit_count() for c in sel)),
                "covers_on_set": bool(ok),
                "spurious_off_points": len(overlaps),
                "uncovered": len(unc),
            })
            all_cubes.update(sel)
            total_selected += len(sel)
            print(f"  bit{ax*4+b}: |E|={len(E):3d} maximal={len(cubes):3d} selected={len(sel):3d} "
                  f"fan_in={int(sum(c[0].bit_count() for c in sel)):3d} cover_ok={ok} "
                  f"spurious={len(overlaps)} uncovered={len(unc)}")

    gates = len(all_cubes) + 8
    synapses = int(sum(c[0].bit_count() for c in all_cubes)) + total_selected
    print(f"\nnetlist: unique_cubes={len(all_cubes)} selected_total={total_selected} "
          f"gates={gates} synapses={synapses} depth=3 (input->cube->OR->out, structural)")
    print(f"  inputs={B} do_not_care={(1 << B) - len(domain)}")

    payload = {
        "config": {"constructor": "pls_smooth", "K": K_USE, "L": L_USE, "B": int(B)},
        "label_rule": "code of per-pattern conditional mean velocity",
        "legal_space": (L_USE + 1) ** K_USE,
        "domain_size": len(domain),
        "dont_cares": (1 << B) - len(domain),
        "n_pat_train": int(len(upat)),
        "val_rmse": {"x": round(float(r[0]), 2), "y": round(float(r[1]), 2), "all": round(rall, 2)},
        "unseen_val_rows": int((~seen).sum()),
        "per_output_bit": per_bit,
        "total": {"unique_cubes": len(all_cubes), "gates": gates, "synapses": synapses, "depth": 3},
        "validation": {
            "all_bits_cover_on_set": all(p.get("covers_on_set", True) for p in per_bit),
            "any_spurious": any(p.get("spurious_off_points", 0) > 0 for p in per_bit),
        },
    }
    (OUT / "compilable_check_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT/'compilable_check_result.json'}")


if __name__ == "__main__":
    main()

