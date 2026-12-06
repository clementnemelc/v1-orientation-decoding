"""Task 7: NB-q4 written as a single-layer spiking threshold network, no gradients.  Design frozen in README.md.

    python -I experiments/threshold_limit/nb_spiking/nb_spiking.py --selfcheck --data-dir <stringer_single_trial>
    python -I experiments/threshold_limit/nb_spiking/nb_spiking.py --workers 12 --data-dir <stringer_single_trial>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "build_cost"))
sys.path.insert(0, str(HERE.parent / "pareto"))
import threshold_limit as t  # noqa: E402
import build_cost as bc  # noqa: E402
import pareto as pa  # noqa: E402

import numpy as np  # noqa: E402

ca, sc, N = t.ca, t.sc, t.N
MS, Q0S = t.MS3, t.Q0S


def network(spikes, angle):
    model = t.build("NB-q4", spikes, angle)
    return model["weights"], np.rint(model["bias"] / model["scale"]).astype(np.int64), model


def shared_thresholds(u_fit, m, q0):
    levels = [q0 + (1.0 - q0) * j / m for j in range(m)]
    return np.ceil(np.quantile(u_fit.ravel(), levels)).astype(np.int64)


def wta(u):
    tied = (u == u.max(1, keepdims=True)).astype(float)
    return t.to_orientation(tied @ t.PHASE)


def counts(u, thresholds):
    return (u[:, :, None] >= thresholds[None, None, :]).sum(2)


def multi(u, thresholds):
    return t.to_orientation(counts(u, thresholds) @ t.PHASE)


def cv_job(job):
    data, _, angle, _ = t.condition_split(job)
    scores = {}

    def record(key, held, pred):
        scores.setdefault(key, []).append(float(sc.circular_error(angle[held], pred).mean()))

    for held in np.array_split(np.arange(len(angle)), 5):
        fit = np.setdiff1d(np.arange(len(angle)), held)
        mu, sd = sc.fit_scaler(data[fit])
        zf, zv = (data[fit] - mu) / sd, (data[held] - mu) / sd
        for theta in ca.THETAS:
            s_fit, s_val = sc.encode(zf, theta), sc.encode(zv, theta)
            w, b, _ = network(s_fit, angle[fit])
            u_fit, u_val = s_fit @ w + b, s_val @ w + b
            record(("WTA", theta, 0, 0.0), held, wta(u_val))
            for m in MS:
                for q0 in Q0S:
                    record(("MT", theta, m, q0), held, multi(u_val, shared_thresholds(u_fit, m, q0)))
    return job | {"scores": {k: float(np.mean(v)) for k, v in scores.items()}}


def evaluate(job):
    train, test, angle, target = t.condition_split(job)
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    n, k = len(angle), train.shape[1]
    rows = []
    for method, (theta, m, q0) in job["params"].items():
        s_fit, s_eval = sc.encode(x_k, theta), sc.encode(z_k, theta)
        w, b, model = network(s_fit, angle)
        d_eval = s_eval @ w
        u_fit, u_eval = s_fit @ w + b, d_eval + b
        nonzero = int(np.count_nonzero(w))
        active_train, active_test = float(s_fit.sum(1).mean()), float(s_eval.sum(1).mean())
        build = sum(bc.build_ops("NB-q4", k, nonzero, active_train, n, "primal")) + N
        if method == "WTA":
            pred, train_pred = wta(u_eval), wta(u_fit)
            if job.get("engine", True):
                assert np.array_equal(t.engine_weighted(s_eval, w, job["seed"]), d_eval), (job["tag"], job["seed"], "WTA drive")
            infer = k + active_test * nonzero / k + N + 15
            engine_synapses, thresholds = nonzero, []
        else:
            thresholds = shared_thresholds(u_fit, m, q0)
            pred, train_pred = multi(u_eval, thresholds), multi(u_fit, thresholds)
            per_unit = thresholds[:, None] - b[None, :]  # (m, channels): d_c >= T - b_c
            if job.get("engine", True):
                engine = t.engine_spikes(s_eval, w, per_unit, job["seed"])
                assert np.array_equal(engine, counts(u_eval, thresholds)), (job["tag"], job["seed"], "MT spikes")
            infer = pa.f2_infer_ops(k, nonzero, active_test, m) + N
            build += n * N * int(np.ceil(np.log2(n * N)))
            engine_synapses = m * nonzero + (m * N if per_unit.min() < 1 else 0)
        rows.append({"tag": job["tag"], "seed": job["seed"], "method": method, "theta": theta, "m": m, "q0": q0, "test_mae_deg": float(sc.circular_error(target, pred).mean()),
                     "train_mae_deg": float(sc.circular_error(angle, train_pred).mean()), "synapses": nonzero, "engine_synapses": engine_synapses, "weight_bits": 4 * nonzero,
                     "bias_abs_max": int(np.abs(b).max()), "thresholds": [int(x) for x in thresholds], "infer_ops": float(infer), "build_ops": float(build),
                     "argmax_disagree_vs_posterior": float(np.mean(u_eval.argmax(1) != (d_eval * model["scale"] + model["bias"]).argmax(1))), "engine_checked": bool(job.get("engine", True))})
    return rows


def stage1():
    with (HERE.parent / "result_stage1.csv").open(encoding="utf-8") as handle:
        return {(r["tag"], int(r["seed"]), r["method"]): r for r in csv.DictReader(handle)}


def selfcheck(args):
    rng = np.random.default_rng(0)
    s = (rng.random((40, 12)) < 0.4).astype(int)
    w = rng.integers(-7, 8, (12, N))
    b = rng.integers(-20, 5, N)
    u = s @ w + b
    thresholds = np.array([-5, 0, 3])
    engine = t.engine_spikes(s, w, thresholds[:, None] - b[None, :])
    assert np.array_equal(engine, counts(u, thresholds))
    print("synthetic engine spikes == numpy (negative thresholds included)", flush=True)
    prepared = ca.prepare_stringer(args.data_dir)
    t.init_worker(prepared)
    previous = stage1()
    disagree = []
    for tag in t.TAGS:
        for seed in t.SEEDS:
            row = previous[tag, seed, "NB-q4"]
            train, test, angle, target = t.condition_split({"tag": tag, "seed": seed})
            mu, sd = sc.fit_scaler(train)
            s_fit, s_eval = sc.encode((train - mu) / sd, float(row["theta"])), sc.encode((test - mu) / sd, float(row["theta"]))
            w, b, model = network(s_fit, angle)
            mae = float(sc.circular_error(target, t.apply_model(model, s_eval)).mean())
            assert abs(mae - float(row["test_mae_deg"])) <= 1e-6, (tag, seed, mae)
            disagree.append(float(np.mean((s_eval @ w + b).argmax(1) != (s_eval @ w * model["scale"] + model["bias"]).argmax(1))))
    print(f"NB-q4 reproduces stage 1 on all animals and seeds; argmax disagreement vs posterior: mean {np.mean(disagree):.4f}, max {np.max(disagree):.4f}", flush=True)
    print("selfcheck OK", flush=True)


def plot(per_method, points, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    names = list(per_method)
    for i, name in enumerate(names):
        values = per_method[name]
        ax.plot(values, [i] * len(values), "o", ms=4, alpha=0.4, color="#2a78d6" if name in ("WTA", "MT") else "#a3a3a3")
        ax.plot([np.mean(values)], [i], "D", ms=9, color="#2a78d6" if name in ("WTA", "MT") else "#737373")
        ax.annotate(f"{np.mean(values):.2f}°", (max(values), i), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8)
    ax.set_yticks(range(len(names)), [{"MT": "NB-q4 spiking, multi-threshold", "WTA": "NB-q4 spiking, winner-take-all"}.get(n, n + " (stage 1)") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("single-trial test MAE (deg; diamonds = mean of 5 animals, dots = animals)")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_nb_spiking.png")
    plt.close(fig)

    task4 = json.loads((HERE.parent / "pareto" / "result.json").read_text(encoding="utf-8"))["points"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    for ax, axis in zip(axes, ("synapses", "bits")):
        for p in task4:
            ax.scatter(p[axis], p["mae"], s=22, color="#a3a3a3")
            ax.annotate(p["point"], (p[axis], p["mae"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color="#737373")
        for p in points:
            ax.scatter(p[axis], p["mae"], s=50, marker="*", color="#c2410c", zorder=3)
            ax.annotate(p["point"], (p[axis], p["mae"]), textcoords="offset points", xytext=(4, -10), fontsize=7.5, color="#c2410c")
        ax.set_xscale("log")
        ax.set_xlabel("synapses (non-zero weights, task-4 rule)" if axis == "synapses" else "weight bits")
        ax.set_ylabel("test MAE (deg)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Grey: task-4 points; orange: NB-q4 spiking (engine-verified, no gradients)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto_nb_spiking.png")
    plt.close(fig)


def run(args):
    prepared = ca.prepare_stringer(args.data_dir)
    jobs = [{"tag": tg, "seed": s} for tg in t.TAGS for s in t.SEEDS]
    pooled = {}
    for row in t.run_pool(cv_job, jobs, prepared, args.workers, "cv"):
        for key, value in row["scores"].items():
            pooled.setdefault((row["tag"], *key), []).append(value)
    means = {key: float(np.mean(v)) for key, v in pooled.items()}
    chosen = {}
    for tag in t.TAGS:
        chosen[tag] = {}
        for method in ("WTA", "MT"):
            cands = {key[2:]: v for key, v in means.items() if key[0] == tag and key[1] == method}
            chosen[tag][method] = min(cands, key=lambda p: (cands[p], p))
    rows = [r for batch in t.run_pool(evaluate, [j | {"params": chosen[j["tag"]]} for j in jobs], prepared, args.workers, "test") for r in batch]
    print("engine checks passed on every animal, seed and test trial", flush=True)
    with (HERE / "result_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    previous = stage1()
    animal = {(tg, m): float(np.mean([r["test_mae_deg"] for r in rows if (r["tag"], r["method"]) == (tg, m)])) for tg in t.TAGS for m in ("WTA", "MT")}
    for tg in t.TAGS:
        for m in ("R", "Rb", "NB-q4", "NB"):
            animal[tg, m] = float(np.mean([float(previous[tg, s, m]["test_mae_deg"]) for s in t.SEEDS]))

    def series(m):
        return np.array([animal[tg, m] for tg in t.PRIMARY])

    tests = [{"name": "MT - Rb (margin +1)"} | ca.margin_test(series("MT") - series("Rb"), 1.0), {"name": "MT - NB-q4 posterior"} | ca.margin_test(series("MT") - series("NB-q4"), 0.0)]
    for item, p in zip(tests, ca.holm([x["p"] for x in tests])):
        item["p_holm"] = p
    tests[0]["verdict"] = "非劣於 Rb" if tests[0]["p_holm"] < 0.05 and tests[0]["ci_high"] < 1 else "劣於 Rb" if tests[0]["p_holm"] < 0.05 and tests[0]["ci_low"] > 1 else "未定"
    tests[1]["verdict"] = ("有讀出代價" if tests[1]["mean"] > 0 else "讀出較好") if tests[1]["p_holm"] < 0.05 and (tests[1]["ci_low"] > 0 or tests[1]["ci_high"] < 0) else "未定"
    descriptive = {f"{m} - R": ca.margin_test(series(m) - series("R"), 0.0) for m in ("WTA", "MT")}
    descriptive["WTA - NB-q4"] = ca.margin_test(series("WTA") - series("NB-q4"), 0.0)

    def mean_of(m, key):
        return float(np.mean([r[key] for r in rows if r["method"] == m and r["tag"] in t.PRIMARY]))

    points = [{"point": f"NB-q4 spike {m}", "method": m, "mae": float(series(m).mean()), "synapses": mean_of(m, "synapses"), "bits": mean_of(m, "weight_bits"), "engine_synapses": mean_of(m, "engine_synapses"),
               "infer_ops": mean_of(m, "infer_ops"), "build_ops": mean_of(m, "build_ops"), "argmax_disagree": mean_of(m, "argmax_disagree_vs_posterior"), "bias_abs_max": max(r["bias_abs_max"] for r in rows if r["method"] == m),
               "by_animal_mae": {tg: animal[tg, m] for tg in t.PRIMARY}} for m in ("WTA", "MT")]
    payload = {"task": 7, "k": t.K, "chosen": {tg: {m: list(v) for m, v in c.items()} for tg, c in chosen.items()}, "tests": tests, "descriptive": descriptive, "points": points,
               "reference_stage1_mae": {m: float(series(m).mean()) for m in ("R", "Rb", "NB-q4", "NB")}, "by_animal_test": {m: {tg: animal[tg, m] for tg in t.TAGS} for m in ("WTA", "MT", "R", "Rb", "NB-q4")}}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot({m: series(m) for m in ("R", "Rb", "NB-q4", "MT", "WTA")}, points, HERE)
    for x in tests:
        print(x["name"], {k: round(v, 4) for k, v in x.items() if isinstance(v, float)}, x["verdict"].encode("ascii", "replace").decode(), flush=True)
    for name, d in descriptive.items():
        print(name, {k: round(v, 4) for k, v in d.items()}, flush=True)
    for p in points:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items() if k != "by_animal_mae"}, flush=True)
    print("chosen", chosen, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    selfcheck(args) if args.selfcheck else run(args)


if __name__ == "__main__":
    main()
