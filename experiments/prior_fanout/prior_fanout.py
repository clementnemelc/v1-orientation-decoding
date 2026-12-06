"""Prior information x fan-out grid for the constructive threshold decoder (Part 1 of PLAN.md).

Criteria and operationalisation are frozen in README.md.  Reuses threshold_limit.py without modifying it.

Usage (from the repo root, with python -I):
    python -I experiments/prior_fanout/prior_fanout.py --selfcheck --data-dir <stringer_single_trial>
    python -I experiments/prior_fanout/prior_fanout.py --workers 12 --data-dir <stringer_single_trial>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "threshold_limit"))

import threshold_limit as tl  # loads constructive_advantage, which pins single-thread BLAS before numpy

import numpy as np

ca, sc = tl.ca, tl.sc
HERE = Path(__file__).resolve().parent
TAGS, PRIMARY, SEEDS, N = tl.TAGS, tl.PRIMARY, tl.SEEDS, tl.N
ROWS, COLS = ("D", "S", "F"), (1, 3, 16)
GRID = {("D", 1): "C1", ("D", 3): "C3", ("D", 16): "D16", ("S", 1): "S1", ("S", 3): "S3", ("S", 16): "S16", ("F", 1): "F-top1", ("F", 3): "F-top3", ("F", 16): "NB"}
Q4 = ("D16-q4", "S1-q4", "S3-q4", "S16-q4", "F-top1-q4", "F-top3-q4", "F-top16-q4")
METHODS = (*GRID.values(), "C-osi", *Q4)


def preferred(spikes, angle):
    """Continuous preferred orientation, the same formula sc.wiring rounds to a channel."""
    rad = np.deg2rad(2 * angle)
    return np.mod(np.rad2deg(np.arctan2(spikes.T @ np.sin(rad), spikes.T @ np.cos(rad))) / 2, 180)


def cosine_weights(psi):
    return np.cos(np.deg2rad(2 * (sc.PHI[None, :] - psi[:, None])))


def top_k(logit, k):
    centered = logit - logit.mean(1, keepdims=True)  # adds the same constant to every channel when the neuron fires: posterior unchanged
    if k >= N:
        return centered
    keep = np.argsort(-np.abs(centered), axis=1, kind="stable")[:, :k]
    out = np.zeros_like(centered)
    np.put_along_axis(out, keep, np.take_along_axis(centered, keep, 1), 1)
    return out


def quantize(model):
    if model["kind"] == "nb":
        scale = float(np.abs(model["logit"]).max()) / 7.0
        return {"kind": "nb_q", "weights": np.rint(model["logit"] / scale).astype(np.int64), "scale": scale, "bias": model["bias"]}
    scale = float(np.abs(model["weights"]).max()) / 7.0
    return {"kind": "weighted", "weights": np.rint(model["weights"] / scale).astype(np.int64)}


def build(method, spikes, angle):
    if method in ("C1", "C3", "C-osi", "NB"):
        return tl.build(method, spikes, angle)
    if method.endswith("-q4"):
        return quantize(build(method[:-3], spikes, angle))
    if method.startswith("F-top"):
        logit, bias = tl.nb_parameters(spikes, tl.channel_labels(angle))
        return {"kind": "nb", "logit": top_k(logit, int(method[5:])), "bias": bias}
    strength = tl.tuning_strength(spikes, angle) if method[0] == "S" else np.ones(spikes.shape[1])
    if method[1:] == "16":
        return {"kind": "weighted", "weights": strength[:, None] * cosine_weights(preferred(spikes, angle))}
    wires = sc.wiring(spikes, angle, int(method[1:]))
    weights = np.zeros((spikes.shape[1], N))
    for j, channels in enumerate(wires):
        weights[j, channels] = strength[j]
    return {"kind": "weighted", "weights": weights}


def synapses(model):
    return int(np.count_nonzero(model["logit"] if model["kind"] == "nb" else model["weights"]))


def cv_job(job):
    data, _, angle, _ = tl.condition_split(job)
    scores = {}
    for held in np.array_split(np.arange(len(angle)), 5):
        fit = np.setdiff1d(np.arange(len(angle)), held)
        mu, sd = sc.fit_scaler(data[fit])
        zf, zv = (data[fit] - mu) / sd, (data[held] - mu) / sd
        for threshold in ca.THETAS:
            s_fit, s_val = sc.encode(zf, threshold), sc.encode(zv, threshold)
            for method in METHODS:
                pred = tl.apply_model(build(method, s_fit, angle[fit]), s_val)
                scores.setdefault((method, threshold), []).append(float(sc.circular_error(angle[held], pred).mean()))
    return job | {"scores": {key: float(np.mean(v)) for key, v in scores.items()}}


def evaluate(job):
    train, test, angle, target = tl.condition_split(job)
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    rows = []
    for method, threshold in job["params"].items():
        s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
        model = build(method, s_fit, angle)
        rows.append({"tag": job["tag"], "seed": job["seed"], "method": method, "theta": threshold, "synapses": synapses(model),
                     "test_mae_deg": float(sc.circular_error(target, tl.apply_model(model, s_eval)).mean()),
                     "train_mae_deg": float(sc.circular_error(angle, tl.apply_model(model, s_fit)).mean())})
    return rows


def stage1_rows():
    with (REPO / "experiments" / "threshold_limit" / "result_stage1.csv").open(encoding="utf-8") as handle:
        return {(r["tag"], int(r["seed"]), r["method"]): (float(r["theta"]), float(r["test_mae_deg"])) for r in csv.DictReader(handle) if r["method"] in ("C1", "C3", "NB", "C-osi")}


def selfcheck(args):
    angles = np.arange(0.0, 180.0, 3.0)
    for channel in range(N):
        assert int(np.argmax(cosine_weights(np.array([sc.PHI[channel]]))[0])) == channel
    rng = np.random.default_rng(0)
    population = rng.integers(0, 2, (60, 40)) * (rng.random((60, 40)) < 0.5)
    population[:, :10] = (sc.circular_error(angles, 45.0) < 30).astype(int)[:, None]
    nb = tl.build("NB", population, angles)
    full = build("F-top16", population, angles)
    assert np.array_equal(full["bias"], nb["bias"]) and np.abs(tl.apply_model(full, population) - tl.apply_model(nb, population)).max() < 1e-9
    for k in (1, 3):
        model = build(f"F-top{k}", population, angles)
        assert np.array_equal(model["bias"], nb["bias"]) and (np.count_nonzero(model["logit"], 1) <= k).all()
        nonzero = model["logit"] != 0
        assert np.allclose(model["logit"][nonzero], top_k(nb["logit"], N)[nonzero])
    for width in (1, 3):
        assert np.array_equal(build(f"S{width}", population, angles)["weights"] != 0, (tl.build(f"C{width}", population, angles)["weights"] != 0) & (tl.tuning_strength(population, angles) > 0)[:, None])
    assert np.abs(build("D16-q4", population, angles)["weights"]).max() == 7
    print("cosine peak, F-top16 == NB, top-k keeps bias, S1/S3 wiring == C1/C3: OK", flush=True)

    prepared = ca.prepare_stringer(args.data_dir)
    tl.init_worker(prepared)
    previous = stage1_rows()
    for tag in TAGS:
        for seed in SEEDS:
            params = {m: previous[tag, seed, m][0] for m in ("C1", "C3", "NB")}
            for row in evaluate({"tag": tag, "seed": seed, "params": params}):
                assert abs(row["test_mae_deg"] - previous[tag, seed, row["method"]][1]) <= 1e-6, row
    print("C1, C3, NB reproduce stage-1 test MAE on all animals and seeds (<= 1e-6)", flush=True)
    print("selfcheck OK", flush=True)


def plot_grid(cell, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.array([[cell[r, c]["mae"] for c in COLS] for r in ROWS])
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=160)
    image = ax.imshow(values, cmap="Blues_r", vmin=values.min() - 1, vmax=values.max() + 3)
    for i, r in enumerate(ROWS):
        for j, c in enumerate(COLS):
            item = cell[r, c]
            ax.text(j, i, f"{item['method']}\n{item['mae']:.2f}°\n[{item['ci_low']:.2f}, {item['ci_high']:.2f}]\n{item['synapses']:.0f} syn", ha="center", va="center", fontsize=8, color="#0b0b0b")
    ax.set_xticks(range(3), [f"fan-out {c}" for c in COLS])
    ax.set_yticks(range(3), ["D: preferred dir.", "S: + tuning strength", "F: full NB marginal"])
    ax.set_title("Single-trial test MAE, k=128 (mean of 5 animals, 95% CI)", fontsize=10)
    fig.colorbar(image, ax=ax, label="MAE (deg)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig_prior_fanout.png")
    plt.close(fig)


def plot_pareto(points, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task4 = json.loads((REPO / "experiments" / "threshold_limit" / "pareto" / "result.json").read_text(encoding="utf-8"))["points"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    colors = {"D": "#2a78d6", "S": "#1baf7a", "F": "#c2410c"}
    for ax, axis in zip(axes, ("synapses", "bits")):
        for p in task4:
            ax.scatter(p[axis], p["mae"], s=22, color="#a3a3a3", zorder=2)
            ax.annotate(p["point"], (p[axis], p["mae"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color="#737373")
        for p in points:
            ax.scatter(p[axis], p["mae"], s=40, marker="s" if p["q4"] else "o", color=colors[p["row"]], edgecolor="white", linewidth=1, zorder=3)
            ax.annotate(p["method"], (p[axis], p["mae"]), textcoords="offset points", xytext=(4, -9), fontsize=7, color=colors[p["row"]])
        ax.set_xscale("log")
        ax.set_xlabel("synapses (non-zero weights)" if axis == "synapses" else "weight bits")
        ax.set_ylabel("test MAE (deg, mean of 5 animals)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Grey: task-4 points. Colour: D / S / F rows (circle float, square q4)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto_prior.png")
    plt.close(fig)


def run(args):
    prepared = ca.prepare_stringer(args.data_dir)
    jobs = [{"tag": t, "seed": s} for t in TAGS for s in SEEDS]
    pooled = {}
    for row in tl.run_pool(cv_job, jobs, prepared, args.workers, "cv"):
        for (method, threshold), value in row["scores"].items():
            pooled.setdefault((row["tag"], tl.K, method, threshold, None), []).append(value)
    means = {key: float(np.mean(v)) for key, v in pooled.items()}
    chosen = {t: {m: ca.pick_params(means, [t], tl.K, m)[0] for m in METHODS} for t in TAGS}
    rows = [r for batch in tl.run_pool(evaluate, [j | {"params": chosen[j["tag"]]} for j in jobs], prepared, args.workers, "test") for r in batch]
    previous = stage1_rows()
    reproduced = 0
    for row in rows:
        if row["method"] in ("C1", "C3", "NB", "C-osi") and previous[row["tag"], row["seed"], row["method"]][0] == row["theta"]:
            assert abs(row["test_mae_deg"] - previous[row["tag"], row["seed"], row["method"]][1]) <= 1e-6, row
            reproduced += 1
    print(f"{reproduced} C1/C3/NB/C-osi rows with stage-1 theta reproduce stage 1 (<= 1e-6)", flush=True)
    with (HERE / "result_part1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    animal = {(t, m): float(np.mean([r["test_mae_deg"] for r in rows if (r["tag"], r["method"]) == (t, m)])) for t in TAGS for m in METHODS}
    syn = {m: float(np.mean([r["synapses"] for r in rows if r["method"] == m and r["tag"] in PRIMARY])) for m in METHODS}

    def series(m):
        return np.array([animal[t, m] for t in PRIMARY])

    cell = {}
    for (r, c), m in GRID.items():
        cell[r, c] = ca.margin_test(series(m), 0.0) | {"method": m, "mae": float(series(m).mean()), "synapses": syn[m]}
    fanout = {r: series(GRID[r, 1]) - series(GRID[r, 16]) for r in ROWS}
    info = {c: series(GRID["D", c]) - series(GRID["F", c]) for c in COLS}
    effects = [{"effect": f"fan-out {r}: MAE({r},1) - MAE({r},16)", "kind": "fan-out", "row": r} | ca.margin_test(fanout[r], 0.0) for r in ROWS]
    effects += [{"effect": f"info fan-out {c}: MAE(D,{c}) - MAE(F,{c})", "kind": "info", "col": c} | ca.margin_test(info[c], 0.0) for c in COLS]
    for item, p in zip(effects, ca.holm([e["p"] for e in effects])):
        item["p_holm"] = p
        item["verdict"] = "有效應" if p < 0.05 and (item["ci_low"] > 0 or item["ci_high"] < 0) else "未定"
    average_info, average_fanout = np.mean(list(info.values()), 0), np.mean(list(fanout.values()), 0)
    larger = ca.margin_test(average_info - average_fanout, 0.0) | {"average_info_effect": float(average_info.mean()), "average_fanout_effect": float(average_fanout.mean())}
    larger["verdict"] = "先驗資訊不足是較大的原因" if larger["ci_low"] > 0 else "扇出限制是較大的原因" if larger["ci_high"] < 0 else "兩者相當或無法區分"

    row_of = {m: r for (r, _), m in GRID.items()} | {"C-osi": "S", "D16-q4": "D", "S1-q4": "S", "S3-q4": "S", "S16-q4": "S", "F-top1-q4": "F", "F-top3-q4": "F", "F-top16-q4": "F"}
    integer = {"C1", "C3", "C-osi", *Q4}
    bits_per = {m: (1 if m in ("C1", "C3") else 2 if m == "C-osi" else 4 if m in Q4 else 32) for m in METHODS}
    points = [{"method": m, "row": row_of[m], "q4": m in integer, "mae": float(series(m).mean()), "synapses": syn[m], "bits": syn[m] * bits_per[m], "by_animal_mae": {t: animal[t, m] for t in PRIMARY}} for m in METHODS]
    payload = {"part": 1, "k": tl.K, "theta_chosen": chosen, "grid": [{"row": r, "fanout": c} | cell[r, c] for r, c in cell], "effects": effects, "larger_factor": larger,
               "points": points, "bits_note": "C1/C3 1 bit, C-osi 2 bits (values 1-4, as in task 4), q4 4 bits, float 32 bits; excludes bias and readout constants as in task 4",
               "by_animal_test": {m: {t: animal[t, m] for t in TAGS} for m in METHODS}}
    (HERE / "result_part1.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_grid(cell, HERE)
    plot_pareto(points, HERE)
    for e in effects:
        print(e["effect"], round(e["mean"], 3), [round(e["ci_low"], 3), round(e["ci_high"], 3)], round(e["p_holm"], 4), e["verdict"].encode("ascii", "replace").decode(), flush=True)
    print("larger:", round(larger["mean"], 3), [round(larger["ci_low"], 3), round(larger["ci_high"], 3)], flush=True)
    for p in points:
        print(p["method"], round(p["mae"], 3), round(p["synapses"], 1), flush=True)
    print("done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    selfcheck(args) if args.selfcheck else run(args)


if __name__ == "__main__":
    main()
