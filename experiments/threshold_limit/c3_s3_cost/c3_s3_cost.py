"""Task 10: build / inference / bit / synapse proxies for S3 and S3-q4; C3 and every other point are read from existing files.

Counting rules and criteria are frozen in README.md. All numbers are proxy counts, not hardware measurements.

    python -I experiments/threshold_limit/c3_s3_cost/c3_s3_cost.py --data-dir <stringer_single_trial>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TL = HERE.parent
REPO = TL.parents[1]
sys.path.insert(0, str(TL / "pareto"))
sys.path.insert(0, str(REPO / "experiments" / "prior_fanout"))
import pareto  # noqa: E402  (frontier(); brings threshold_limit and build_cost)
import prior_fanout as pf  # noqa: E402
import numpy as np  # noqa: E402

t, bc = pareto.t, pareto.bc
ca, sc = t.ca, t.sc
NEW = ("S3", "S3-q4")
BITS = {"S3": 32, "S3-q4": 4}
CONSTANT_BITS = ca.readout_constant_bits("C3")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_ops(method, k, nonzero_float, active, n):
    add, mul = ca.construction_ops("C3", k, nonzero_float, active, n=n)
    add, mul = add + n * active + 2 * k, mul + 4 * k  # tuning strength (README item 6)
    if method == "S3-q4":
        add, mul = add + 2 * nonzero_float, mul + nonzero_float + 1  # quantisation (README item 7)
    return add + mul


def run(data_dir):
    t.init_worker(ca.prepare_stringer(data_dir))
    theta = load(REPO / "experiments" / "prior_fanout" / "result_part1.json")["theta_chosen"]
    with (REPO / "experiments" / "prior_fanout" / "result_part1.csv").open(encoding="utf-8") as handle:
        recorded = {(r["tag"], int(r["seed"]), r["method"]): (float(r["test_mae_deg"]), int(r["synapses"])) for r in csv.DictReader(handle)}
    rows = []
    for tag in t.TAGS:
        for seed in t.SEEDS:
            train, test, angle, target = t.condition_split({"tag": tag, "seed": seed})
            n, k = train.shape
            mu, sd = sc.fit_scaler(train)
            nonzero_float = None
            for method in NEW:
                s_fit, s_eval = sc.encode((train - mu) / sd, theta[tag][method]), sc.encode((test - mu) / sd, theta[tag][method])
                model = pf.build(method, s_fit, angle)
                mae, nonzero = float(sc.circular_error(target, t.apply_model(model, s_eval)).mean()), pf.synapses(model)
                assert abs(mae - recorded[tag, seed, method][0]) <= 1e-6 and nonzero == recorded[tag, seed, method][1], (tag, seed, method)
                nonzero_float = nonzero if method == "S3" else nonzero_float  # S3-q4 quantises S3's float weights (same theta asserted below)
                assert theta[tag]["S3"] == theta[tag]["S3-q4"]
                active_train, active_test = float(s_fit.sum(1).mean()), float(s_eval.sum(1).mean())
                rows.append({"tag": tag, "seed": seed, "method": method, "n_train": n, "k": k, "nonzero": nonzero, "active_train": active_train, "active_test": active_test, "test_mae_deg": mae,
                             "build_ops": build_ops(method, k, nonzero_float, active_train, n), "infer_ops": sum(ca.inference_ops("C3", k, nonzero, active_test)[:2]),
                             "weight_bits": BITS[method] * nonzero, "constant_bits": CONSTANT_BITS})
        print("done", tag, flush=True)
    return rows


def summarise(rows):
    primary = list(t.PRIMARY)
    task2, task4 = load(TL / "build_cost" / "result.json"), load(TL / "pareto" / "result.json")
    by2 = {r["method"]: r for r in task2["table"]}
    table = [{"method": "C3", "source": "build_cost/result.json (read, not recomputed)", "test_mae_deg": by2["C3"]["test_mae_deg"], "synapses": by2["C3"]["nonzero"], "build_ops": by2["C3"]["build_primal"],
              "infer_ops": by2["C3"]["infer_ops"], "weight_bits": by2["C3"]["weight_bits"], "constant_bits": by2["C3"]["constant_bits"]}]
    points = list(task4["points"])
    for method in NEW:
        mean = lambda key: float(np.mean([np.mean([r[key] for r in rows if (r["tag"], r["method"]) == (tag, method)]) for tag in primary]))
        table.append({"method": method, "source": "this task", "test_mae_deg": mean("test_mae_deg"), "synapses": mean("nonzero"), "build_ops": mean("build_ops"), "infer_ops": mean("infer_ops"),
                      "weight_bits": mean("weight_bits"), "constant_bits": mean("constant_bits"), "active_test": mean("active_test"), "n_train": mean("n_train")})
        points.append({"point": method, "method": method, "mae": mean("test_mae_deg"), "synapses": mean("nonzero"), "bits": mean("weight_bits"), "lines": float(t.K)})
    by4 = {p["point"]: p for p in points}
    opp = by4["Rb-q4"]
    pareto_verdict = {}
    for axis in ("synapses", "bits"):
        hits = [m for m in NEW if by4[m][axis] <= opp[axis] and by4[m]["mae"] <= opp["mae"]]
        pareto_verdict[axis] = {"hits": hits, "verdict": "有" if hits else "沒有", "opponent_Rb-q4": {axis: opp[axis], "mae": opp["mae"]}, "candidates": {m: {axis: by4[m][axis], "mae": by4[m]["mae"]} for m in NEW},
                                "role": "事前判定" if axis == "synapses" else "描述"}
    build = {}
    for form in ("primal", "dual"):
        cheapest = min(bc.RIDGE, key=lambda m: by2[m][f"build_{form}"])
        ratios = {r["method"]: r["build_ops"] / by2[cheapest][f"build_{form}"] for r in table}
        ratio = ratios["S3"]
        build[form] = {"cheapest_ridge": cheapest, "cheapest_ridge_ops": by2[cheapest][f"build_{form}"], "ratio_to_cheapest_ridge": ratios, "ridge_over_S3": 1 / ratio, "S3_over_C3": ratios["S3"] / ratios["C3"],
                       "verdict_S3": "S3 保有便宜的建構" if ratio <= 0.1 else ("S3 的建構較便宜，但不到 10 倍" if ratio < 1 else "S3 沒有保有便宜的建構"), "role": "事前判定" if form == "primal" else "敏感度"}
    fronts = {axis: pareto.frontier(points, axis) for axis in ("synapses", "bits")}
    return table, points, pareto_verdict, build, fronts


def plot(points, fronts, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    highlight = {"C3": "#1baf7a", "S3": "#c2410c", "S3-q4": "#c2410c"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    for ax, axis in zip(axes, ("synapses", "bits")):
        for p in points:
            new = p["point"] in highlight
            ax.scatter(p[axis], p["mae"], s=110 if new else 45, color=highlight.get(p["point"], "#a3a3a3"), marker="s" if p["point"] == "S3-q4" else "o", edgecolor="white", linewidth=1.5, zorder=3 if new else 2)
            ax.annotate(p["point"], (p[axis], p["mae"]), xytext=(7, -12) if p["point"] in ("NB-q4", "S3-q4") else (7, 4), textcoords="offset points", fontsize=9 if new else 7.5, color=ink if new else muted, fontweight="bold" if new else "normal")
        front = sorted((p for p in points if p["point"] in fronts[axis]), key=lambda p: p[axis])
        ax.step([p[axis] for p in front], [p["mae"] for p in front], where="post", color=muted, lw=1, ls="--", zorder=1, label="Pareto front (non-dominated)")
        ax.set_xscale("log")
        ax.set_xlabel({"synapses": "Synapses (non-zero weights)", "bits": "Total weight bits (synapses × bits per weight)"}[axis], color=ink)
        ax.set_ylabel("Single-trial test MAE (degrees; 5 animals, k=128)", color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.margins(x=0.12, y=0.08)
    fig.suptitle("Task-4 Pareto points (grey) with C3 (green), S3 and S3-q4 (orange); proxy counts, not hardware", fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    assert build_ops("S3", 128, 384, 30, 60) - sum(ca.construction_ops("C3", 128, 384, 30, n=60)) == 60 * 30 + 6 * 128
    assert build_ops("S3-q4", 128, 384, 30, 60) - build_ops("S3", 128, 384, 30, 60) == 3 * 384 + 1 and CONSTANT_BITS == 1536
    rows = run(args.data_dir)
    table, points, pareto_verdict, build, fronts = summarise(rows)
    payload = {"task": 10, "proxy": "all costs are proxy operation and bit counts, not hardware measurements; CV for theta excluded", "k": t.K,
               "forking_path": "本批假設是看到第二組實驗中 C3 在獨立雜訊下的表現、以及任務 3 的結果之後才提出的",
               "table": table, "pareto_vs_Rb-q4": pareto_verdict, "build_vs_cheapest_ridge": build, "points": points, "pareto_front": fronts, "per_seed": rows}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot(points, fronts, HERE / "fig_pareto_c3_s3.png")
    for r in table:
        print(f"{r['method']:6s} mae {r['test_mae_deg']:6.2f} synapses {r['synapses']:7.1f} build {r['build_ops']:.4g} infer {r['infer_ops']:.1f} bits {r['weight_bits']:.0f}+{r['constant_bits']:.0f}")
    print(json.dumps({"pareto": {a: (v["hits"], v["candidates"], v["opponent_Rb-q4"]) for a, v in pareto_verdict.items()}, "build": {f: (v["cheapest_ridge"], v["ratio_to_cheapest_ridge"], v["ridge_over_S3"], v["S3_over_C3"]) for f, v in build.items()}, "fronts": fronts}))


if __name__ == "__main__":
    main()
