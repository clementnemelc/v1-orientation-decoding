"""Constructive network vs fully connected + magnitude pruning, on load_digits.

Spec: docs/CONSTRUCTIVE_VS_PRUNING.md.  Criteria and their operational reading are
frozen in README.md.  The 4x4 multiplier stage was dropped at the user's request.

Choices that favour the pruning opponent (all stated in the README):

* surrogate ``ticks=1``: the same-tick soft network is exactly the relaxation of the
  T=3 one-hidden-layer engine network (input tick 1, hidden tick 2, output tick 3);
* biases become per-neuron thresholds (``build_network`` drops them);
* hidden units left without input or output are removed before counting.

Usage (from the repo root):
    python experiments/constructive_vs_pruning/constructive_vs_pruning.py --selfcheck
    python experiments/constructive_vs_pruning/constructive_vs_pruning.py --workers 12
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "local_digits"))

import local_digits as ld
from biointegrator.baselines.bptt import (
    BPTTConfig,
    BPTTResult,
    _forward,
    _loss_and_gradients_prepared,
    _prepare,
    initial_parameters,
)
from biointegrator.bench.tasks import ReadoutMode, full_adder_task, run_trial
from biointegrator.core.neuron import Role

HERE = Path(__file__).resolve().parent
CACHE = REPO / "results" / "constructive_vs_pruning"

SEEDS = range(5)
WIDTHS = (32, 64, 128)
SPARSITIES = (0.5, 0.7, 0.8, 0.9, 0.95)
# Round 2 (see README): round 1 used weight_scale 0.6 only, 600/200 epochs, and undertrained.
GRID = [
    {"lr": lr, "betas": betas, "weight_scale": scale}
    for lr in (0.003, 0.01) for betas in ([0.5], [0.5, 0.2]) for scale in (0.6, 0.1)
]
EPOCHS = 2000
TUNE_EPOCHS = 500
TICKS = 3
BASE_THRESHOLD = 0.5
MIN_THRESHOLD = 0.01  # the engine requires a positive threshold
NEVER_FIRE = 1e9
WEIGHT_KEYS = ("W_feed0", "W_out", "W_direct")
BIAS_KEYS = ("b_h0", "b_out")


def project(params, mask):
    for key in WEIGHT_KEYS:
        params[key] = params[key] * mask[key]
    for key in BIAS_KEYS:
        params[key] = np.minimum(params[key], BASE_THRESHOLD - MIN_THRESHOLD)


def train(params, mask, config, streams, targets, epochs, lr):
    """Adam; pruned weights get zero gradient and stay at zero."""
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    best_loss, best = np.inf, params
    for step in range(1, epochs + 1):
        loss, grads = _loss_and_gradients_prepared(params, config, streams, targets)
        if loss < best_loss:
            best_loss, best = loss, {k: v.copy() for k, v in params.items()}
        for key in params:
            grad = grads[key] * mask[key]
            first[key] = 0.9 * first[key] + 0.1 * grad
            second[key] = 0.999 * second[key] + 0.001 * grad * grad
            scaled = first[key] / (1 - 0.9**step)
            params[key] = params[key] - lr * scaled / (np.sqrt(second[key] / (1 - 0.999**step)) + 1e-8)
        project(params, mask)
    return best, float(best_loss)


def prune(params, mask, sparsity):
    """Global magnitude pruning to ``sparsity`` of the original synapses.

    Same criterion and per-unit floor as ``growth.prune.SynapsePruning``: smallest
    weights go first, and every hidden/output unit keeps at least one input.
    """
    total = sum(mask[k].size for k in WEIGHT_KEYS)
    alive = sum(int(mask[k].sum()) for k in WEIGHT_KEYS)
    to_remove = alive - int(round((1.0 - sparsity) * total))
    entries = []
    for key in WEIGHT_KEYS:
        for row, col in zip(*np.nonzero(mask[key])):
            entries.append((abs(float(params[key][row, col])), key, int(row), int(col)))
    entries.sort()
    incoming_hidden = mask["W_feed0"].sum(axis=1).astype(int)
    incoming_output = (mask["W_out"].sum(axis=1) + mask["W_direct"].sum(axis=1)).astype(int)
    new_mask = {k: v.copy() for k, v in mask.items()}
    for _magnitude, key, row, col in entries:
        if to_remove <= 0:
            break
        counts = incoming_hidden if key == "W_feed0" else incoming_output
        if counts[row] <= 1:
            continue
        counts[row] -= 1
        new_mask[key][row, col] = 0.0
        to_remove -= 1
    out = dict(params)
    for key in WEIGHT_KEYS:
        out[key] = params[key] * new_mask[key]
    return out, new_mask


def set_threshold(network, neuron_id, threshold):
    neuron = network.neurons[neuron_id]
    neuron.params = neuron.params.with_(threshold=float(threshold))


def make_readable(network):
    """Outputs never fire and never leak, so ``v`` after a tick is the delivered drive."""
    for neuron in network.output_neurons():
        neuron.params = neuron.params.with_(threshold=NEVER_FIRE, v_pos_leak=1.0, v_neg_leak=0.0)


def to_engine(params, config, seed, readable=True):
    """Write ``params`` into an engine network through ``BPTTResult.build_network``."""
    used = np.nonzero(np.any(params["W_feed0"] != 0, axis=1) & np.any(params["W_out"] != 0, axis=0))[0]
    if used.size == 0:
        used = np.array([0])  # shortcut: keeps one dead unit so build_network has a layer, only at extreme sparsity
    reduced = replace(config, hidden_width=int(used.size), ticks=TICKS, readout_ticks=1)
    weights = {
        "W_feed0": params["W_feed0"][used],
        "W_rec0": np.zeros((used.size, used.size)),
        "W_out": params["W_out"][:, used],
        "W_direct": params["W_direct"],
    }
    network = BPTTResult(config=reduced, weights=weights).build_network(seed=seed, plastic=False)
    hidden = sorted(n.id for n in network.neurons.values() if n.role is Role.HIDDEN)
    for neuron_id, bias in zip(hidden, params["b_h0"][used]):
        set_threshold(network, neuron_id, BASE_THRESHOLD - bias)
    outputs = network.output_neurons()
    for neuron, bias in zip(outputs, params["b_out"]):
        set_threshold(network, neuron.id, BASE_THRESHOLD - bias)
    for synapse in list(network.synapses.values()):
        if synapse.weight == 0.0:
            network.remove_synapse(synapse.id)
    if readable:
        make_readable(network)
    return network


def engine_accuracy(network, offset, x, y):
    """Class accuracy per deadline: argmax of (delivered drive + bias) at each tick."""
    task = ld.make_task(x, y, TICKS)
    output_ids = [n.id for n in network.output_neurons()]
    correct = np.zeros(TICKS)
    for index, label in enumerate(y):
        def on_tick(tick):
            drive = np.array([network.neurons[o].state.v for o in output_ids])
            correct[tick - 1] += int(np.argmax(drive + offset)) == int(label)

        run_trial(network, task, index, ticks=TICKS, readout_ticks=1, on_tick=on_tick)
    by_tick = correct / len(y)
    return float(by_tick[-1]), int(np.argmax(by_tick >= by_tick[-1]) + 1)


def surrogate_accuracy(params, config, streams, y):
    hits = [int(np.argmax(_forward(params, config, s).v_out[0])) == int(label) for s, label in zip(streams, y)]
    return float(np.mean(hits))


def setup(n_inputs, n_outputs, width, beta, seed, weight_scale=0.6):
    config = BPTTConfig(n_inputs=n_inputs, n_outputs=n_outputs, hidden_width=width, hidden_layers=1,
                        ticks=1, readout_ticks=1, epochs=0, beta=beta, seed=seed, weight_scale=weight_scale)
    params = initial_parameters(config, np.random.default_rng(seed))
    params["W_rec0"] = np.zeros_like(params["W_rec0"])
    mask = {k: np.ones_like(v) for k, v in params.items()}
    mask["W_rec0"] = np.zeros_like(params["W_rec0"])  # ticks=1: recurrence cannot act by T=3
    return config, params, mask


def run_job(job):
    started = time.perf_counter()
    fit_x, fit_y, eval_x, eval_y = ld.split(job["seed"], job["part"])
    fit_x, eval_x = ld.binarize(fit_x), ld.binarize(eval_x)
    config, params, mask = setup(64, 10, job["width"], job["betas"][0], job["seed"], job["weight_scale"])
    one_hot = np.eye(10)[fit_y]
    streams, targets = _prepare(list(fit_x), list(one_hot), config)
    eval_streams, _ = _prepare(list(eval_x), list(np.eye(10)[eval_y]), config)
    project(params, mask)

    def refine(par, msk, epochs):
        nonlocal config
        for beta in job["betas"]:
            config = replace(config, beta=beta)
            par, loss = train(par, msk, config, streams, targets, epochs // len(job["betas"]), job["lr"])
        return par, loss

    levels = []
    params, loss = refine(params, mask, EPOCHS)
    for sparsity in (0.0, *SPARSITIES):
        if sparsity > 0:
            params, mask = prune(params, mask, sparsity)
            params, loss = refine(params, mask, TUNE_EPOCHS)
        network = to_engine(params, config, job["seed"])
        accuracy, t_min = engine_accuracy(network, params["b_out"], eval_x, eval_y)
        levels.append({
            "sparsity": sparsity,
            "engine_accuracy": accuracy,
            "surrogate_accuracy": surrogate_accuracy(params, config, eval_streams, eval_y),
            "synapses": int(network.n_synapses),
            "neurons": int(network.n_neurons),
            "ticks": t_min,
            "train_loss": loss,
        })
    return job | {"levels": levels, "seconds": round(time.perf_counter() - started, 1)}


def constructive_logistic(seed, part="test"):
    """Constructive 288 features + logistic readout, wired as real engine synapses."""
    fit_x, fit_y, eval_x, eval_y = ld.split(seed, part)
    fit_x, eval_x = ld.binarize(fit_x), ld.binarize(eval_x)
    features = ld.constructive_features()
    fit_f, eval_f = ld.numpy_features(fit_x, features), ld.numpy_features(eval_x, features)
    scaler = StandardScaler().fit(fit_f)
    model = LogisticRegression(max_iter=3000).fit(scaler.transform(fit_f), fit_y)
    sklearn_accuracy = float(model.score(scaler.transform(eval_f), eval_y))
    coef = model.coef_ / scaler.scale_
    intercept = model.intercept_ - (coef * scaler.mean_).sum(axis=1)
    used = np.nonzero(np.any(coef != 0, axis=0))[0]  # same recycling the pruned networks get
    network, hidden = ld.feature_network([features[j] for j in used], seed)
    outputs = network.add_neurons(10, 2, Role.OUTPUT, threshold=1.0, label_prefix="Out")
    for row, output in enumerate(outputs):
        for column, pre in enumerate(hidden):
            value = float(coef[row, used[column]])
            if value != 0.0:
                network.connect(pre, output.id, abs(value), delay=1, sign=1 if value > 0 else -1, plastic=False)
    make_readable(network)
    accuracy, t_min = engine_accuracy(network, intercept, eval_x, eval_y)
    assert abs(accuracy - sklearn_accuracy) < 1e-9, (accuracy, sklearn_accuracy)
    return {"seed": seed, "engine_accuracy": accuracy, "synapses": int(network.n_synapses),
            "neurons": int(network.n_neurons), "ticks": t_min}


def constructive_local():
    """Local-rule readout per seed, reused from experiments/local_digits (same splits)."""
    payload = json.loads((REPO / "experiments" / "local_digits" / "local_digits_result.json").read_text(encoding="utf-8"))
    rows = [r for r in payload["per_seed"] if r["cond"] == "b" and r.get("features") == "constructive_288"]
    assert sorted(r["seed"] for r in rows) == list(SEEDS)
    return {r["seed"]: r["accuracy"] for r in rows}, rows[0]["total_params"]


def selfcheck():
    task = full_adder_task(ticks=TICKS, readout_ticks=TICKS)
    config, params, mask = setup(3, 2, 16, 0.5, 0)
    streams, targets = _prepare([p[0] for p in task.patterns], [p[1] for p in task.patterns], config)
    project(params, mask)
    for beta in (0.5, 0.2):
        config = replace(config, beta=beta)
        params, _ = train(params, mask, config, streams, targets, 750, 0.02)
    network = to_engine(params, config, 0, readable=False)
    evaluation = task.evaluate(network, ticks=TICKS, readout_ticks=TICKS, mode=ReadoutMode.ANY_TICK)
    assert evaluation.case_accuracy == 1.0, evaluation.case_accuracy
    print("selfcheck: full adder, 0% sparsity, engine 8/8", flush=True)

    pruned, new_mask = prune(params, mask, 0.5)
    kept = sum(int(new_mask[k].sum()) for k in WEIGHT_KEYS)
    assert kept == round(0.5 * sum(new_mask[k].size for k in WEIGHT_KEYS)), kept
    trained, _ = train(pruned, new_mask, config, streams, targets, 50, 0.02)
    assert all(np.all(trained[k][new_mask[k] == 0] == 0) for k in WEIGHT_KEYS)
    print("selfcheck: pruning hits the target count, pruned weights stay zero", flush=True)

    binary = [ld.run_a(ld.binarize(a), b, ld.binarize(c), d)["accuracy"]
              for a, b, c, d in (ld.split(s, "test") for s in SEEDS)]
    assert abs(np.mean(binary) - 0.9133) < 0.001, np.mean(binary)
    print(f"selfcheck: logistic on binarised pixels {np.mean(binary):.4f} (expected about 0.9133)", flush=True)

    row = constructive_logistic(0)
    assert row["ticks"] == TICKS, row
    print(f"selfcheck: engine-wired logistic readout equals sklearn exactly: {row}", flush=True)

    fit_x, fit_y, eval_x, eval_y = ld.split(0, "val")
    started = time.perf_counter()
    config, params, mask = setup(64, 10, 128, 0.5, 0)
    streams, targets = _prepare(list(ld.binarize(fit_x)), list(np.eye(10)[fit_y]), config)
    train(params, mask, config, streams, targets, 5, 0.01)
    print(f"timing: {(time.perf_counter() - started) / 5:.3f} s/epoch at width 128, {len(fit_y)} samples", flush=True)
    print("selfcheck OK", flush=True)


def safe_job(job):
    path = CACHE / f"{job['id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        row = run_job(job)
    except Exception:  # a crashed job must be visible, and must not count as a result
        row = job | {"error": traceback.format_exc()}
    path.write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def run_all(jobs, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(safe_job, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            assert "error" not in row, row.get("error")
            rows.append(row)
            print(f"[{done}/{len(jobs)}] {row['id']} {row['seconds']}s "
                  f"acc={[round(lv['engine_accuracy'], 3) for lv in row['levels']]}", flush=True)
    return rows


def job_id(width, hp, seed, part):
    return f"r2_w{width}_lr{hp['lr']}_b{'-'.join(map(str, hp['betas']))}_ws{hp['weight_scale']}_s{seed}_{part}"


def verdict(point, constructive_synapses, constructive_ticks):
    if point is None:
        return "no pruned point qualifies"
    fewer = constructive_synapses <= point["synapses_mean"]
    faster = constructive_ticks <= point["ticks"]
    if fewer and faster:
        return "tie or win"
    if constructive_synapses < point["synapses_mean"] or constructive_ticks < point["ticks"]:
        return "trade-off"
    return "loss"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.selfcheck:
        selfcheck()
        return

    tuning = [{"id": job_id(w, hp, 0, "val"), "width": w, "seed": 0, "part": "val", **hp} for w in WIDTHS for hp in GRID]
    tuned = run_all(tuning, args.workers)
    chosen = {}
    for width in WIDTHS:
        group = [r for r in tuned if r["width"] == width]
        best = max(group, key=lambda r: np.mean([lv["engine_accuracy"] for lv in r["levels"]]))
        chosen[width] = {"lr": best["lr"], "betas": best["betas"], "weight_scale": best["weight_scale"]}
    print("chosen:", chosen, flush=True)

    jobs = [{"id": job_id(w, chosen[w], s, "test"), "width": w, "seed": s, "part": "test", **chosen[w]}
            for w in WIDTHS for s in SEEDS]
    rows = run_all(jobs, args.workers)

    logistic = {s: constructive_logistic(s) for s in SEEDS}
    local, local_params = constructive_local()
    references = {
        "local_rule": {"accuracy": local, "synapses": local_params, "neurons": 362, "ticks": TICKS},
        "logistic": {"accuracy": {s: logistic[s]["engine_accuracy"] for s in SEEDS},
                     "synapses": float(np.mean([logistic[s]["synapses"] for s in SEEDS])),
                     "neurons": float(np.mean([logistic[s]["neurons"] for s in SEEDS])),
                     "ticks": max(logistic[s]["ticks"] for s in SEEDS)},
    }
    binary_lr = [ld.run_a(ld.binarize(a), b, ld.binarize(c), d)["accuracy"]
                 for a, b, c, d in (ld.split(s, "test") for s in SEEDS)]

    flat = [{"width": r["width"], "seed": r["seed"], "lr": r["lr"], "betas": "/".join(map(str, r["betas"])),
             "weight_scale": r["weight_scale"], **lv}
            for r in rows for lv in r["levels"]]
    flat.sort(key=lambda r: (r["width"], r["sparsity"], r["seed"]))
    with (HERE / "result.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    critical = stats.t.ppf(0.975, len(SEEDS) - 1)
    points = []
    for width in WIDTHS:
        for sparsity in (0.0, *SPARSITIES):
            group = sorted((r for r in flat if r["width"] == width and r["sparsity"] == sparsity), key=lambda r: r["seed"])
            assert [r["seed"] for r in group] == list(SEEDS)
            accuracy = np.array([r["engine_accuracy"] for r in group])
            point = {
                "width": width, "sparsity": sparsity,
                "accuracy_mean": float(accuracy.mean()), "accuracy_std": float(accuracy.std(ddof=1)),
                "surrogate_mean": float(np.mean([r["surrogate_accuracy"] for r in group])),
                "synapses_mean": float(np.mean([r["synapses"] for r in group])),
                "neurons_mean": float(np.mean([r["neurons"] for r in group])),
                "ticks": max(r["ticks"] for r in group),
            }
            for name, ref in references.items():
                diff = accuracy - np.array([ref["accuracy"][s] for s in SEEDS])
                half = critical * diff.std(ddof=1) / np.sqrt(len(SEEDS))
                point[f"diff_{name}"] = float(diff.mean())
                point[f"ci_low_{name}"] = float(diff.mean() - half)
                point[f"ci_high_{name}"] = float(diff.mean() + half)
            points.append(point)

    verdicts = {}
    for name, ref in references.items():
        non_inferior = [p for p in points if p[f"ci_low_{name}"] >= -0.01]
        equivalent = [p for p in non_inferior if p[f"ci_high_{name}"] <= 0.01]
        best = min(non_inferior, key=lambda p: p["synapses_mean"], default=None)
        best_eq = min(equivalent, key=lambda p: p["synapses_mean"], default=None)
        verdicts[name] = {
            "constructive_accuracy_mean": float(np.mean(list(ref["accuracy"].values()))),
            "constructive_accuracy_std": float(np.std(list(ref["accuracy"].values()), ddof=1)),
            "constructive_synapses": ref["synapses"], "constructive_neurons": ref["neurons"],
            "constructive_ticks": ref["ticks"],
            "matched_point": best, "verdict": verdict(best, ref["synapses"], ref["ticks"]),
            "matched_point_two_sided": best_eq,
            "verdict_two_sided": verdict(best_eq, ref["synapses"], ref["ticks"]),
        }

    payload = {"chosen": chosen, "epochs": EPOCHS, "tune_epochs": TUNE_EPOCHS, "points": points,
               "verdicts": verdicts, "logistic_binary_pixels": {"accuracy_mean": float(np.mean(binary_lr)), "parameters": 650},
               "constructive_logistic_per_seed": list(logistic.values()), "tuning": tuned, "per_seed": rows}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(verdicts, indent=1), flush=True)


if __name__ == "__main__":
    main()
