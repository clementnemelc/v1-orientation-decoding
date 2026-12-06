"""Local rules on data that is not logic: sklearn load_digits (8x8, offline).

(a) logistic regression, the upper reference;
(b) frozen features on the engine + LocalReadoutRule for the readout only;
(c) ThreeFactorRule alone on a fully plastic 64-100-10 network.

Pixels are binarised at 8/16 because the engine injects 0/1.  Hyper-parameters are
picked on a validation split of seed 0's training set; the test set is used once.

Usage (from the repo root):
    python experiments/local_digits/local_digits.py --selfcheck
    python experiments/local_digits/local_digits.py --workers 12
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from biointegrator.bench.tasks import Task, run_trial
from biointegrator.bench.trainer import Trainer, TrainerConfig
from biointegrator.core.network import Network
from biointegrator.core.neuron import Role
from biointegrator.plasticity import ThreeFactorRule
from biointegrator.plasticity.base import TrialContext
from biointegrator.plasticity.readout import LocalReadoutHead, LocalReadoutRule

HERE = Path(__file__).resolve().parent
CACHE = REPO / "results" / "local_digits"
SEEDS = range(5)
EPOCHS_B = 30
EPOCHS_C = 15
HIDDEN_C = 100
FEATURE_SETS = ("random_288", "random_1000", "constructive_288")
B_RATES = (0.001, 0.003, 0.01)
# One-hot leaves 9 of 10 outputs at target 0; the 4-bit code removes that imbalance.
C_GRID = [
    (eta, q, graded, False) for eta in (0.005, 0.02, 0.05) for q in (0.5, 0.9) for graded in (True, False)
] + [(eta, 0.5, graded, True) for eta in (0.005, 0.02, 0.05) for graded in (True, False)]


def split(seed: int, part: str):
    digits = load_digits()
    train_x, test_x, train_y, test_y = train_test_split(
        digits.data, digits.target, test_size=0.3, stratify=digits.target, random_state=seed
    )
    if part == "test":
        return train_x, train_y, test_x, test_y
    fit_x, val_x, fit_y, val_y = train_test_split(
        train_x, train_y, test_size=0.2, stratify=train_y, random_state=seed
    )
    return fit_x, fit_y, val_x, val_y


def binarize(x: np.ndarray) -> np.ndarray:
    return (x >= 8).astype(int)


def make_task(x: np.ndarray, y: np.ndarray, ticks: int, binary: bool = False) -> Task:
    def code(label: int) -> tuple[int, ...]:
        return tuple((label >> k) & 1 for k in range(4)) if binary else tuple(int(label == k) for k in range(10))

    patterns = [(tuple(int(v) for v in row), code(int(label))) for row, label in zip(x, y)]
    return Task(name="digits", n_inputs=64, n_outputs=4 if binary else 10, patterns=patterns, ticks=ticks, readout_ticks=1)


def random_features(n: int, seed: int) -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
    rng = np.random.default_rng(seed)
    return [
        (
            tuple(int(i) for i in rng.choice(64, 8, replace=False)),
            tuple(int(s) for s in rng.choice([1, -1], 8)),
            float(rng.choice([0.5, 1.5])),
        )
        for _ in range(n)
    ]


def constructive_features() -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
    """Oriented edges: every 3x3 patch, 4 orientations, 2 polarities."""
    orientation = [
        lambda r, c: 1 - r,  # horizontal
        lambda r, c: 1 - c,  # vertical
        lambda r, c: int(np.sign(c - r)),  # diagonal
        lambda r, c: int(np.sign(2 - r - c)),  # anti-diagonal
    ]
    features = []
    for top in range(6):
        for left in range(6):
            for template in orientation:
                for polarity in (1, -1):
                    cells = [(r, c, template(r, c)) for r in range(3) for c in range(3) if template(r, c) != 0]
                    features.append((
                        tuple((top + r) * 8 + left + c for r, c, _ in cells),
                        tuple(polarity * s for _r, _c, s in cells),
                        1.5,
                    ))
    return features


def features_named(name: str, seed: int):
    if name == "constructive_288":
        return constructive_features()
    return random_features(int(name.split("_")[1]), seed)


def numpy_features(x: np.ndarray, features) -> np.ndarray:
    return np.column_stack([x[:, list(subset)] @ np.array(signs) >= t for subset, signs, t in features]).astype(int)


def feature_network(features, seed: int) -> tuple[Network, list[int]]:
    network = Network(seed=seed, name="digits_features")
    inputs = network.add_neurons(64, 0, Role.INPUT, threshold=0.5, label_prefix="In")
    hidden = []
    for subset, signs, threshold in features:
        neuron = network.add_neuron(1, Role.HIDDEN, threshold=threshold)
        hidden.append(neuron.id)
        for index, sign in zip(subset, signs):
            network.connect(inputs[index], neuron.id, 1.0, delay=1, sign=sign, plastic=False)
    return network, hidden


def run_b(features, fit_x, fit_y, eval_x, eval_y, lr: float, epochs: int, seed: int) -> dict:
    network, hidden = feature_network(features, seed)
    head = LocalReadoutHead(depth=1, source_ids=hidden, n_targets=10, lr=lr)
    # modulate_plasticity=False: only the head learns, the feature layer stays frozen.
    rule = LocalReadoutRule(heads={1: head}, modulate_plasticity=False)
    task = make_task(fit_x, fit_y, 2)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        for index in rng.permutation(len(fit_y)):
            index = int(index)
            targets = {hidden[k]: float(int(fit_y[index]) == k) for k in range(10)}
            rule.begin_trial(network, TrialContext(
                trial_index=index, ticks=2, readout_start=1, readout_ticks=1,
                targets={}, targets_by_depth={1: targets}, epoch=epoch,
            ))
            run_trial(network, task, index, ticks=2, readout_ticks=1, on_tick=lambda tick: rule.observe(network, tick))
            rule.apply(network, {})
            rule.end_trial(network)
    eval_task = make_task(eval_x, eval_y, 2)
    correct = 0
    for index, label in enumerate(eval_y):
        result = run_trial(network, eval_task, index, ticks=2, readout_ticks=1)
        correct += int(np.argmax(head.predict(result.window_spike_counts, 1))) == int(label)
    frozen = network.n_synapses
    learned = len(hidden) * 10
    return {"accuracy": correct / len(eval_y), "learned_params": learned, "total_params": frozen + learned}


def plastic_network(fit_x: np.ndarray, output_quantile: float, seed: int, n_outputs: int = 10) -> Network:
    """Thresholds come from unlabeled activity: silent units could never gain eligibility."""
    rng = np.random.default_rng(seed)
    w_in = rng.uniform(0.3, 0.6, (64, HIDDEN_C)).round(2)
    w_out = rng.uniform(0.3, 0.6, (HIDDEN_C, n_outputs)).round(2)
    drive = fit_x @ w_in
    hidden_thresholds = np.maximum(np.median(drive, axis=0), 0.1)
    active = (drive >= hidden_thresholds).astype(int)
    output_thresholds = np.maximum(np.quantile(active @ w_out, output_quantile, axis=0), 0.1)
    network = Network(seed=seed, name="digits_plastic")
    inputs = network.add_neurons(64, 0, Role.INPUT, threshold=0.5, label_prefix="In")
    hidden = [network.add_neuron(1, Role.HIDDEN, threshold=float(t)) for t in hidden_thresholds]
    outputs = [network.add_neuron(2, Role.OUTPUT, threshold=float(t)) for t in output_thresholds]
    for i, pre in enumerate(inputs):
        for j, post in enumerate(hidden):
            network.connect(pre, post, float(w_in[i, j]), delay=1)
    for j, pre in enumerate(hidden):
        for k, post in enumerate(outputs):
            network.connect(pre, post, float(w_out[j, k]), delay=1)
    return network


def run_c(fit_x, fit_y, eval_x, eval_y, eta: float, quantile: float, epochs: int, seed: int,
          graded: bool = True, binary: bool = False) -> dict:
    network = plastic_network(fit_x, quantile, seed, 4 if binary else 10)
    trainer = Trainer(
        make_task(fit_x, fit_y, 3, binary),
        ThreeFactorRule(eta=eta, graded=graded),
        None,
        config=TrainerConfig(epochs=epochs, ticks=3, readout_ticks=1, stop_when_converged=False,
                             lock_on_convergence=False, credit_hops=1),
        seed=seed,
        network=network,
    )
    trainer.run()
    eval_task = make_task(eval_x, eval_y, 3, binary)
    strict = expected = 0.0
    silent = 0
    for index, label in enumerate(eval_y):
        result = run_trial(network, eval_task, index, ticks=3, readout_ticks=1)
        fired = [k for k, decision in enumerate(result.decisions) if decision]
        silent += not fired
        if binary:
            hit = sum(1 << k for k in fired) == int(label)
            strict += hit
            expected += hit
            continue
        strict += fired == [int(label)]
        # A tie is scored as a uniform guess among the fired units; silence as chance.
        expected += 0.1 if not fired else (1 / len(fired) if int(label) in fired else 0.0)
    n = len(eval_y)
    return {"accuracy": expected / n, "strict_accuracy": strict / n, "silent_fraction": silent / n,
            "learned_params": network.n_synapses, "total_params": network.n_synapses}


def run_a(fit_x, fit_y, eval_x, eval_y) -> dict:
    scaler = StandardScaler().fit(fit_x)
    model = LogisticRegression(max_iter=3000).fit(scaler.transform(fit_x), fit_y)
    accuracy = float(model.score(scaler.transform(eval_x), eval_y))
    params = (fit_x.shape[1] + 1) * 10
    return {"accuracy": accuracy, "learned_params": params, "total_params": params}


def run_spec(spec: dict) -> dict:
    fit_x, fit_y, eval_x, eval_y = split(spec["seed"], spec["part"])
    started = time.perf_counter()
    cond = spec["cond"]
    if cond == "a_raw":
        out = run_a(fit_x, fit_y, eval_x, eval_y)
    elif cond == "a_binary":
        out = run_a(binarize(fit_x), fit_y, binarize(eval_x), eval_y)
    elif cond == "lr_features":
        features = features_named(spec["features"], spec["seed"])
        out = run_a(numpy_features(binarize(fit_x), features), fit_y, numpy_features(binarize(eval_x), features), eval_y)
    elif cond == "b":
        features = features_named(spec["features"], spec["seed"])
        out = run_b(features, binarize(fit_x), fit_y, binarize(eval_x), eval_y, spec["lr"], EPOCHS_B, spec["seed"])
    else:
        out = run_c(binarize(fit_x), fit_y, binarize(eval_x), eval_y, spec["eta"], spec["quantile"], EPOCHS_C,
                    spec["seed"], spec["graded"], spec["binary"])
    return spec | out | {"seconds": round(time.perf_counter() - started, 1)}


def safe_spec(spec: dict) -> dict:
    path = CACHE / f"{spec['id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        row = run_spec(spec)
    except Exception:  # a crashed job must be visible, and must not count as a result
        row = spec | {"error": traceback.format_exc()}
    path.write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def run_all(specs: list[dict], workers: int) -> list[dict]:
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(safe_spec, spec) for spec in specs]
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            assert "error" not in row, row.get("error")
            rows.append(row)
            print(f"[{done}/{len(specs)}] {row['id']}: acc={row['accuracy']:.4f} {row['seconds']}s", flush=True)
    return rows


def spec_b(name: str, lr: float, seed: int, part: str) -> dict:
    return {"id": f"b_{name}_lr{lr}_s{seed}_{part}", "cond": "b", "features": name, "lr": lr, "seed": seed, "part": part}


def spec_c(eta: float, q: float, graded: bool, binary: bool, seed: int, part: str) -> dict:
    return {"id": f"c_eta{eta}_q{q}_g{int(graded)}_b{int(binary)}_s{seed}_{part}", "cond": "c", "eta": eta,
            "quantile": q, "graded": graded, "binary": binary, "seed": seed, "part": part}


def selfcheck() -> None:
    digits = load_digits()
    features = random_features(288, 0)
    sample = binarize(digits.data[:50])
    network, hidden = feature_network(features, 0)
    task = make_task(sample, digits.target[:50], 2)
    from_numpy = numpy_features(sample, features)
    for index in range(50):
        counts = run_trial(network, task, index, ticks=2, readout_ticks=1).window_spike_counts
        assert [counts[h] for h in hidden] == from_numpy[index].tolist(), index
    print("engine spikes == numpy features on 50 digits", flush=True)
    assert len(constructive_features()) == 288

    # Ideal condition: ten noise-free prototypes must be learned perfectly.
    rng = np.random.default_rng(0)
    prototypes = rng.integers(0, 2, (10, 64))
    x = np.repeat(prototypes, 20, axis=0)
    y = np.repeat(np.arange(10), 20)
    b = run_b(features, x, y, prototypes, np.arange(10), 0.01, 30, 0)
    a = run_a(x, y, prototypes, np.arange(10))
    print(f"prototypes: readout rule {b['accuracy']:.3f}, logistic {a['accuracy']:.3f}", flush=True)
    assert b["accuracy"] == 1.0 and a["accuracy"] == 1.0
    c = run_c(x, y, prototypes, np.arange(10), 0.05, 0.9, 15, 0)
    print(f"prototypes, three-factor only (not asserted): {c}", flush=True)
    print("selfcheck OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.selfcheck:
        selfcheck()
        return

    tuning = [spec_b(name, lr, 0, "val") for name in FEATURE_SETS for lr in B_RATES]
    tuning += [spec_c(eta, q, graded, binary, 0, "val") for eta, q, graded, binary in C_GRID]
    tuned = run_all(tuning, args.workers)
    best_lr = {
        name: max((r for r in tuned if r.get("features") == name), key=lambda r: r["accuracy"])["lr"]
        for name in FEATURE_SETS
    }
    best_c = max((r for r in tuned if r["cond"] == "c"), key=lambda r: r["accuracy"])
    print("chosen:", best_lr, {k: best_c[k] for k in ("eta", "quantile", "graded", "binary", "accuracy")}, flush=True)

    final: list[dict] = []
    for seed in SEEDS:
        final += [{"id": f"{c}_s{seed}", "cond": c, "seed": seed, "part": "test"} for c in ("a_raw", "a_binary")]
        for name in FEATURE_SETS:
            final.append({"id": f"lr_{name}_s{seed}", "cond": "lr_features", "features": name, "seed": seed, "part": "test"})
            final.append(spec_b(name, best_lr[name], seed, "test"))
        final.append(spec_c(best_c["eta"], best_c["quantile"], best_c["graded"], best_c["binary"], seed, "test"))
    rows = run_all(final, args.workers)

    def label(row: dict) -> str:
        return row["cond"] + (f":{row['features']}" if "features" in row else "")

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(label(row), []).append(row)
    summary = []
    for name, group in groups.items():
        accuracy = [r["accuracy"] for r in group]
        assert len(accuracy) == len(SEEDS), name
        item = {
            "condition": name, "seeds": len(accuracy), "accuracy_mean": float(np.mean(accuracy)),
            "accuracy_std": float(np.std(accuracy, ddof=1)),
            "learned_params": group[0]["learned_params"], "total_params": group[0]["total_params"],
            "learned_fraction": group[0]["learned_params"] / group[0]["total_params"],
        }
        if "strict_accuracy" in group[0]:
            item["strict_accuracy_mean"] = float(np.mean([r["strict_accuracy"] for r in group]))
            item["silent_fraction_mean"] = float(np.mean([r["silent_fraction"] for r in group]))
        summary.append(item)
    summary.sort(key=lambda r: -r["accuracy_mean"])
    payload = {"chosen": {"b_lr": best_lr, "c_eta": best_c["eta"], "c_output_quantile": best_c["quantile"],
                          "c_graded": best_c["graded"], "c_binary_code": best_c["binary"]},
               "tuning": tuned, "summary": summary, "per_seed": rows}
    (HERE / "local_digits_result.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    columns = sorted({key for item in summary for key in item}, key=lambda k: list(summary[-1]).index(k) if k in summary[-1] else 99)
    with (HERE / "local_digits_result.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(summary)
    for item in summary:
        print(item, flush=True)


if __name__ == "__main__":
    main()
