"""Task 4: test error against synapse count and weight bits, single-trial k=128.

Closed-form points are refitted exactly as in stage 1 / task 2; F2 and F3 points reuse the stage-3/4 settings
and records, and are retrained only to count non-zero weights and mean activity (models were not saved).

    python experiments/threshold_limit/pareto/pareto.py --data-dir <stringer_single_trial> [--workers 4]
"""
import argparse
import ast
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TL = HERE.parent
sys.path.insert(0, str(TL))
sys.path.insert(0, str(TL / "build_cost"))
import threshold_limit as t  # noqa: E402
import build_cost as bc  # noqa: E402
import numpy as np  # noqa: E402

ca, sc = t.ca, t.sc
LINEAR = ("Rb", "Rb-q4", "Rb-sign", "Rb-s1")
CLOSED = (*LINEAR, "C1", "C3", "C-osi", "NB-q4")
VARIANT = {"Rb-q4": 4, "Rb-sign": "sign", "Rb-s1": "s1"}
BITS = {"Rb": 32, "Rb-q4": 4, "Rb-sign": 1, "Rb-s1": 1, "C1": 1, "C3": 1, "C-osi": 2, "NB-q4": 4, "q4": 4, "q2": 2, "sign": 1}
F2_PRECISIONS, F3_WIDTHS = ("q4", "q2", "sign"), (64, 256, 1024)
OPPONENTS = ("Rb-s1", "Rb-q4")


def load_json(name):
    return json.loads((TL / name).read_text(encoding="utf-8"))


def stage1():
    with (TL / "result_stage1.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    parse = lambda v: None if v in ("", "None") else float(v)
    return {(r["tag"], r["method"]): (parse(r["theta"]), parse(r["alpha"])) for r in rows}, {(r["tag"], int(r["seed"]), r["method"]): float(r["test_mae_deg"]) for r in rows}


def pick_f2(rows3, tag, precision):
    """Best spike-readout setting at one weight precision, by validation MAE (stage-3 representative rule)."""
    cands = {(r["method"], r["sign"], r["m"]): r for r in rows3 if r["tag"] == tag and r["readout"] == "spike" and r["weight"] == precision and r["method"] in ("T-QAT", "T-post", "T-delta", "T-3f")}
    key = min(cands, key=lambda k: (cands[k]["val_mae_deg"], k[0], k[1], k[2]))
    return {"method": key[0], "sign": key[1], "m": key[2], "q0": cands[key]["q0"], "hp": cands[key]["hp"], "val_mae": cands[key]["val_mae_deg"]}


def pick_f3(rows4, tag, width):
    cands = {r["m"]: r for r in rows4 if r["tag"] == tag and r["readout"] == "spike" and r["weight"] == "q4" and r["width"] == width}
    m = min(cands, key=lambda k: (cands[k]["val_mae_deg"], k))
    return {"m": m, "q0": cands[m]["q0"], "hp": cands[m]["hp"], "val_mae": cands[m]["val_mae_deg"]}


def f2_infer_ops(lines, nonzero, active, m):
    return lines + active * nonzero / lines * m + t.N * m + t.N * m + 32 + 32


def f3_infer_ops(lines, nz_in, nz_out, width, active, hidden_active, m):
    return lines + active * nz_in / lines + width + hidden_active * nz_out / width * m + t.N * m + t.N * m + 32 + 32


def retrain_f2(choice, weight, x_fit, a_fit, seed, epoch):
    hp = tuple(ast.literal_eval(choice["hp"]))
    sign = choice["sign"]
    if choice["method"] == "T-QAT":
        return t.train_torch(x_fit, t.soft_targets(a_fit, hp[2]), None, None, weight, sign, hp[0], hp[1], seed, epochs=epoch)[0]
    if choice["method"] == "T-post":
        base = t.train_torch(x_fit, t.soft_targets(a_fit, hp[2]), None, None, "float", sign, hp[0], hp[1], seed, epochs=epoch)[0]
        return t.post_quantize(base, x_fit, weight, sign)
    if choice["method"] == "T-delta":
        base = t.train_delta(x_fit, t.soft_targets(a_fit, "hard"), None, None, sign, hp[0], seed, epochs=epoch)[0]
        return t.post_quantize(base, x_fit, weight, sign)
    return t.post_quantize(t.train_three_factor(x_fit, a_fit, seed), x_fit, weight, "exc")


def job(spec):
    tag, seed = spec["tag"], spec["seed"]
    t.init_worker(spec["prepared"])
    params, test1 = stage1()
    out = []
    train, test, angle, target = t.condition_split({"tag": tag, "seed": seed})
    k = train.shape[1]
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    y = sc.double_angle(angle)
    th, al = params[tag, "Rb"]
    s_fit, s_eval = sc.encode(x_k, th).astype(float), sc.encode(z_k, th).astype(float)
    w, b = ca.ridge_primal(s_fit, y, al)
    assert abs(float(sc.circular_error(target, ca.to_angle(s_eval @ w + b)).mean()) - test1[tag, seed, "Rb"]) <= 1e-6
    active_rb = float(s_eval.sum(1).mean())
    for method in CLOSED:
        if method in LINEAR:
            q = w if method == "Rb" else ca.restrict(w, VARIANT[method])
            intercept = b if method == "Rb" else (y - s_fit @ q).mean(0)
            mae = float(sc.circular_error(target, ca.to_angle(s_eval @ q + intercept)).mean())
            nonzero = int(np.count_nonzero(q))
            infer = sum(ca.inference_ops("Rb-q4" if method == "Rb-s1" else method, k, nonzero, active_rb)[:2])
        else:
            theta = params[tag, method][0]
            model = t.build(method, sc.encode(x_k, theta), angle)
            nonzero = int(np.count_nonzero(model["weights"]))
            mae, infer = test1[tag, seed, method], None
        out.append({"tag": tag, "seed": seed, "method": method, "point": method, "test_mae_deg": mae, "synapses": nonzero, "bits": nonzero * BITS[method], "lines": k, "infer_ops": infer, "recorded_mae_deg": mae})
    if seed in t.SEEDS3:
        x, theta_all, n_train, _ = t.split_encode(tag, seed, spec["encoding"], all_train=True)
        x_fit, x_test, a_fit, a_test = x[:n_train], x[n_train:], theta_all[:n_train], theta_all[n_train:]
        lines, active = x.shape[1], float(x_test.sum(1).mean())
        for precision in F2_PRECISIONS:
            choice = spec["f2"][tag][precision]
            row = next(r for r in spec["rows3"] if (r["tag"], r["seed"], r["method"], r["weight"], r["sign"], r["readout"], r["m"]) == (tag, seed, choice["method"], precision, choice["sign"], "spike", choice["m"]))
            model = retrain_f2(choice, precision, x_fit, a_fit, seed, row["epochs"])
            thresholds = t.spike_thresholds(model, x_fit, choice["m"], choice["q0"])
            retrained = float(sc.circular_error(a_test, t.decode_spikes(model, x_test, thresholds)).mean())
            nonzero = int(np.count_nonzero(model["levels"]))
            out.append({"tag": tag, "seed": seed, "method": "F2", "point": f"F2 {precision}", "test_mae_deg": row["test_mae_deg"], "synapses": nonzero * choice["m"], "bits": nonzero * choice["m"] * BITS[precision], "lines": lines,
                        "infer_ops": f2_infer_ops(lines, nonzero, active, choice["m"]), "recorded_mae_deg": row["test_mae_deg"], "retrained_mae_deg": retrained, "config": choice})
        for width in F3_WIDTHS:
            choice = spec["f3"][tag][str(width)]
            row = next(r for r in spec["rows4"] if (r["tag"], r["seed"], r["weight"], r["width"], r["readout"], r["m"]) == (tag, seed, "q4", width, "spike", choice["m"]))
            hp = tuple(ast.literal_eval(choice["hp"]))
            model = t.train_hidden(x_fit, t.soft_targets(a_fit, hp[2]), None, None, width, "q4", hp[0], hp[1], seed, epochs=row["epochs"])[0]
            h_fit, h_test = t.hidden_forward(model, x_fit), t.hidden_forward(model, x_test)
            thresholds = t.spike_thresholds(model["out"], h_fit, choice["m"], choice["q0"])
            retrained = float(sc.circular_error(a_test, t.decode_spikes(model["out"], h_test, thresholds)).mean())
            nz_in, nz_out = int(np.count_nonzero(model["in"]["levels"])), int(np.count_nonzero(model["out"]["levels"]))
            synapses = nz_in + nz_out * choice["m"]
            out.append({"tag": tag, "seed": seed, "method": "F3", "point": f"F3 w{width}", "test_mae_deg": row["test_mae_deg"], "synapses": synapses, "bits": synapses * BITS["q4"], "lines": lines,
                        "infer_ops": f3_infer_ops(lines, nz_in, nz_out, width, active, float(h_test.sum(1).mean()), choice["m"]), "recorded_mae_deg": row["test_mae_deg"], "retrained_mae_deg": retrained, "config": choice})
    print(tag, seed, "done", flush=True)
    return out


def frontier(points, axis):
    """Non-dominated points: no other point has both fewer (or equal) cost and lower (or equal) error, one strictly."""
    keep = []
    for p in points:
        dominated = any(q is not p and q[axis] <= p[axis] and q["mae"] <= p["mae"] and (q[axis] < p[axis] or q["mae"] < p["mae"]) for q in points)
        if not dominated:
            keep.append(p["point"])
    return keep


def summarise(rows):
    primary = list(t.PRIMARY)
    names = list(dict.fromkeys(r["point"] for r in rows))
    animal = {}
    for r in rows:
        animal.setdefault((r["point"], r["tag"]), []).append(r)
    points = []
    for name in names:
        per = {tg: animal[name, tg] for tg in primary}
        mean = lambda key: float(np.mean([np.mean([r[key] for r in per[tg]]) for tg in primary]))
        point = {"point": name, "method": per[primary[0]][0]["method"], "mae": mean("test_mae_deg"), "synapses": mean("synapses"), "bits": mean("bits"), "lines": mean("lines"),
                 "by_animal_mae": {tg: float(np.mean([r["test_mae_deg"] for r in per[tg]])) for tg in primary}}
        if per[primary[0]][0]["infer_ops"] is not None:
            point["infer_ops"] = mean("infer_ops")
        if "retrained_mae_deg" in per[primary[0]][0]:
            point["retrained_mae"] = mean("retrained_mae_deg")
            point["max_abs_retrain_gap"] = float(max(abs(r["retrained_mae_deg"] - r["recorded_mae_deg"]) for tg in primary for r in per[tg]))
        points.append(point)
    by = {p["point"]: p for p in points}
    tn = [p for p in points if p["method"] in ("F2", "F3")]
    verdicts = {}
    for axis in ("synapses", "bits"):
        for opp in OPPONENTS:
            hits = [p["point"] for p in tn if p[axis] <= by[opp][axis] and p["mae"] <= by[opp]["mae"]]
            verdicts[f"{axis}_vs_{opp}"] = {"hits": hits, "verdict": "有" if hits else "沒有", "opponent": {axis: by[opp][axis], "mae": by[opp]["mae"]}}
    contrasts = [{"point": p["point"], "opponent": opp, **ca.margin_test(np.array([p["by_animal_mae"][tg] for tg in primary]) - np.array([by[opp]["by_animal_mae"][tg] for tg in primary]), 0.0)} for p in tn for opp in OPPONENTS]
    return points, verdicts, contrasts, {axis: frontier(points, axis) for axis in ("synapses", "bits")}


def plot(points, fronts, axis, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    family = {"Rb": ("#2a78d6", "Ridge family (128 input lines)"), "Rb-q4": ("#2a78d6", None), "Rb-sign": ("#2a78d6", None), "Rb-s1": ("#2a78d6", None),
              "C1": ("#1baf7a", "Constructive (128 lines)"), "C3": ("#1baf7a", None), "C-osi": ("#1baf7a", None), "NB-q4": ("#eb6834", "NB-q4 (128 lines)"),
              "F2": ("#e87ba4", "F2 single layer (1,024 lines)"), "F3": ("#008300", "F3 hidden layer (1,024 lines)")}
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=160)
    seen = set()
    for p in points:
        color, label = family[p["method"] if p["method"] in ("F2", "F3") else p["point"]]
        legend = label if label and label not in seen else None
        seen.add(label)
        ax.scatter(p[axis], p["mae"], s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=legend)
        ax.annotate(p["point"], (p[axis], p["mae"]), xytext=(6, -11) if p["point"] == "NB-q4" else (6, 4), textcoords="offset points", fontsize=8, color=ink)  # NB-q4 sits next to Rb on the bits axis
    front = sorted((p for p in points if p["point"] in fronts[axis]), key=lambda p: p[axis])
    ax.step([p[axis] for p in front], [p["mae"] for p in front], where="post", color=muted, lw=1, ls="--", zorder=2, label="Pareto front (non-dominated)")
    ax.set_xscale("log")
    ax.set_xlabel({"synapses": "Synapses (non-zero weights; F2/F3 count each of the M output copies)", "bits": "Total weight bits (synapses × bits per weight)"}[axis], color=ink)
    ax.set_ylabel("Single-trial test MAE (degrees; 5 animals, k=128)", color=ink)
    ax.set_title(f"Error vs {axis} (input lines are not counted on this axis)", fontsize=11, color=ink)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.margins(x=0.12, y=0.08)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def selfcheck():
    pts = [{"point": "a", "mae": 10.0, "synapses": 100}, {"point": "b", "mae": 12.0, "synapses": 50}, {"point": "c", "mae": 13.0, "synapses": 200}, {"point": "d", "mae": 10.0, "synapses": 150}]
    assert frontier(pts, "synapses") == ["a", "b"]
    assert f2_infer_ops(1024, 2048, 300, 7) == 1024 + 300 * 2 * 7 + 16 * 7 * 2 + 64
    assert BITS["C-osi"] == 2 and bc.infer_ops("Rb-q4", 100, 200, 20) == ca.inference_ops("Rb-q4", 100, 200, 20)
    print("selfcheck OK: Pareto front, F2 inference rule, bit table", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    selfcheck()
    if args.selfcheck:
        return
    os.environ["TL_DEVICE"] = "auto"
    prepared = ca.prepare_stringer(args.data_dir)
    s3, s4 = load_json("result_stage3.json"), load_json("result_stage4.json")
    encoding = load_json("result_stage2.json")["selected_encoding_for_stage3"]
    f2 = {tag: {p: pick_f2(s3["per_seed"], tag, p) for p in F2_PRECISIONS} for tag in t.TAGS}
    f3 = {tag: {str(w): pick_f3(s4["per_seed"], tag, w) for w in F3_WIDTHS} for tag in t.TAGS}
    assert all(f2[tag]["q4"]["method"] == s3["F2_representative"][tag]["method"] for tag in t.TAGS if s3["F2_representative"][tag]["weight"] == "q4")
    jobs = [{"tag": tag, "seed": seed, "prepared": str(prepared), "encoding": encoding[tag], "f2": f2, "f3": f3, "rows3": [r for r in s3["per_seed"] if r["tag"] == tag], "rows4": [r for r in s4["per_seed"] if r["tag"] == tag]} for tag in t.TAGS for seed in t.SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=t.init_worker, initargs=(str(prepared),)) as pool:
        rows = [r for batch in pool.map(job, jobs) for r in batch]
    points, verdicts, contrasts, fronts = summarise(rows)
    payload = {"task": 4, "proxy": "synapses and bits are proxy counts; input lines are listed separately", "f2_choice": f2, "f3_choice": f3, "points": points, "verdicts": verdicts, "contrasts": contrasts, "pareto_front": fronts, "per_seed": rows}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot(points, fronts, "synapses", HERE / "fig_pareto_synapses.png")
    plot(points, fronts, "bits", HERE / "fig_pareto_bits.png")
    for p in points:
        print(f"{p['point']:10s} mae {p['mae']:6.2f} synapses {p['synapses']:10.0f} bits {p['bits']:10.0f} lines {p['lines']:5.0f} infer {p.get('infer_ops', float('nan')):9.0f} retrain_gap {p.get('max_abs_retrain_gap', float('nan')):.3f}")
    print(json.dumps(verdicts, ensure_ascii=False))
    print(json.dumps(fronts))


if __name__ == "__main__":
    main()
