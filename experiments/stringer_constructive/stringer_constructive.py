"""Constructive spiking decoder vs ridge on binned Stringer 2021 calcium averages.

Spec: docs/STRINGER_CONSTRUCTIVE.md.  load_data, circular_error, fit_scaler,
rank_neurons and predict are copied from target/斯科/run.py (download path removed).

Usage (from the repo root, with python):
    python experiments/stringer_constructive/stringer_constructive.py --selfcheck --data <calcium_split.npz>
    python experiments/stringer_constructive/stringer_constructive.py --stage 1 --data <calcium_split.npz>
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

sys.path.insert(0, str(REPO / "experiments" / "constructive_vs_pruning"))
sys.path.insert(0, str(REPO / "experiments" / "local_digits"))

import constructive_vs_pruning as cvp
from biointegrator.baselines.bptt import _forward, _prepare
from biointegrator.bench.tasks import Task, run_trial
from biointegrator.core.network import Network
from biointegrator.core.neuron import Role

HERE = Path(__file__).resolve().parent
MD5 = "b3f7245c6221234a676b71a1f43c3bb5"
KS = (16, 32, 64, 128, 256, 512, 1024)
SEEDS = range(10)
THETAS = (0.0, 0.5, 1.0)
N_CHANNELS = 16
PHI = 11.25 * np.arange(N_CHANNELS)
TICKS = 2
NEVER_FIRE = 1e9
METHODS = ("R", "Rb", "Rbz", "C1", "C3")
STAGE2_K = 128
REDRAWS = 5
LEVELS = (("dropout", 0.1), ("dropout", 0.3), ("dropout", 0.5), ("dropout", 0.7),
          ("noise", 0.25), ("noise", 0.5), ("noise", 1.0), ("noise", 2.0))
STAGE1_THETA = 1.0  # chosen by stage 1's training-only CV; degradation must not re-select it
EXP_B = REPO / "experiments" / "optical_readout" / "exp_b_result.json"
P_K = 128
P_WIDTHS = (32, 64)
P_SPARSITIES = (0.5, 0.7, 0.8, 0.9)


# --- copied from target/斯科/run.py ---------------------------------------------
def circular_error(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 90) % 180 - 90)


def load_data(path):
    path = Path(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError("MD5 mismatch. Do not substitute synthetic data.")
    with np.load(path, allow_pickle=False) as d:
        a = d["resp_train"].astype(float)
        b = d["resp_test"].astype(float)
        theta = np.mod(d["stimuli"].ravel().astype(float), 180)
    if a.shape != (60, 23589) or b.shape != a.shape or theta.shape != (60,):
        raise ValueError("Unexpected shapes")
    if not all(np.isfinite(x).all() for x in (a, b, theta)):
        raise ValueError("Nonfinite input")
    return a, b, theta


def fit_scaler(train):
    mu = train.mean(0)
    sd = train.std(0)
    sd[sd < 1e-8] = 1
    return mu, sd


def rank_neurons(x_train, y_train):
    scores = np.sum((x_train.T @ (y_train - y_train.mean(0))) ** 2, axis=1)
    return np.argsort(-scores, kind="stable")


def predict(x_train, y_train, x_eval, alpha=10):
    ym = y_train.mean(0)
    w = x_train.T @ solve(x_train @ x_train.T + alpha * np.eye(len(x_train)), y_train - ym, assume_a="pos")
    p = x_eval @ w + ym
    return np.mod(np.rad2deg(np.arctan2(p[:, 1], p[:, 0])) / 2, 180)
# --------------------------------------------------------------------------------


def double_angle(theta):
    return np.c_[np.cos(np.deg2rad(2 * theta)), np.sin(np.deg2rad(2 * theta))]


def wiring(spikes_train, theta_train, width):
    """Return (k, width) channel indices, built from training statistics only."""
    angle = np.deg2rad(2 * theta_train)
    psi = np.mod(np.rad2deg(np.arctan2(spikes_train.T @ np.sin(angle), spikes_train.T @ np.cos(angle))) / 2, 180)
    nearest = np.rint(psi / 11.25).astype(int) % N_CHANNELS
    offsets = [0] if width == 1 else [-1, 0, 1]
    return np.column_stack([(nearest + o) % N_CHANNELS for o in offsets])


def numpy_drive(spikes, wires):
    adjacency = np.zeros((spikes.shape[1], N_CHANNELS), dtype=int)
    np.add.at(adjacency, (np.repeat(np.arange(len(wires)), wires.shape[1]), wires.ravel()), 1)
    return spikes @ adjacency


def engine_drive(spikes, wires, seed=0, tick1_silent=False):
    """Raw per-channel drive as delivered by the engine's delay lines."""
    n_inputs = spikes.shape[1]
    network = Network(seed=seed, name="stringer_constructive")
    inputs = network.add_neurons(n_inputs, 0, Role.INPUT, threshold=0.5, label_prefix="In")
    outputs = network.add_neurons(N_CHANNELS, 1, Role.OUTPUT, threshold=NEVER_FIRE, label_prefix="Out")
    for neuron in network.output_neurons():
        neuron.params = neuron.params.with_(v_pos_leak=1.0, v_neg_leak=0.0)
    for pre, channels in enumerate(wires):
        for channel in channels:
            network.connect(inputs[pre], outputs[int(channel)], 1.0, delay=1, sign=1, plastic=False)
    assert network.n_synapses == wires.size
    patterns = [(tuple(int(v) for v in row), (0,) * N_CHANNELS) for row in spikes]
    task = Task(name="stringer", n_inputs=n_inputs, n_outputs=N_CHANNELS, patterns=patterns, ticks=TICKS, readout_ticks=1)
    output_ids = [n.id for n in network.output_neurons()]
    drives = np.zeros((len(spikes), N_CHANNELS))

    def snapshot():
        return np.array([network.neurons[o].state.v for o in output_ids])

    for index in range(len(spikes)):
        at_tick_1 = []
        on_tick = (lambda tick: at_tick_1.append(snapshot()) if tick == 1 else None) if tick1_silent else None
        run_trial(network, task, index, ticks=TICKS, readout_ticks=1, on_tick=on_tick)
        drives[index] = snapshot()
        if tick1_silent:
            assert not np.any(at_tick_1[0]), "drive arrived before tick 2"
    return drives


def decode(raw_drive, wires):
    fan_in = np.bincount(wires.ravel(), minlength=N_CHANNELS)
    drive = np.divide(raw_drive, fan_in, out=np.zeros_like(raw_drive, dtype=float), where=fan_in > 0)
    vector = drive @ np.exp(1j * np.deg2rad(2 * PHI))
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180), int(np.sum(np.all(drive == 0, axis=1)))


def encode(z, threshold):
    return (z > threshold).astype(int)


def rb_z(s_fit, s_eval):
    mu, sd = fit_scaler(s_fit.astype(float))
    return (s_fit - mu) / sd, (s_eval - mu) / sd


def random_ids(n, seed, k):
    return np.random.default_rng(seed).permutation(n)[:k]


def choose_theta(x_raw, theta_train):
    """5-fold CV on the training group only, random k=128, seeds 0-9 (README 補充 #1)."""
    folds = np.array_split(np.random.default_rng(0).permutation(len(theta_train)), 5)
    y = double_angle(theta_train)
    table = []
    for threshold in THETAS:
        errors = {name: [] for name in ("C1", "C3", "Rb")}
        for seed in SEEDS:
            ids = random_ids(x_raw.shape[1], seed, 128)
            for fold in folds:
                fit = np.setdiff1d(np.arange(len(theta_train)), fold)
                mu, sd = fit_scaler(x_raw[fit])
                s_fit = encode((x_raw[fit] - mu) / sd, threshold)[:, ids]
                s_val = encode((x_raw[fold] - mu) / sd, threshold)[:, ids]
                for name, width in (("C1", 1), ("C3", 3)):
                    wires = wiring(s_fit, theta_train[fit], width)
                    pred, _ = decode(numpy_drive(s_val, wires), wires)
                    errors[name].append(circular_error(theta_train[fold], pred).mean())
                errors["Rb"].append(circular_error(theta_train[fold], predict(s_fit.astype(float), y[fit], s_val.astype(float))).mean())
        table.append({"theta": threshold, **{f"cv_mae_{n}": float(np.mean(v)) for n, v in errors.items()}})
    best = min(table, key=lambda r: (r["cv_mae_C1"], r["theta"]))["theta"]  # ties go to the smaller theta
    return best, table


def method_predictions(x_k, z_k, theta, y, threshold, k, seed, subset):
    """All methods on one neuron subset; C1/C3 drive comes from the engine."""
    s_fit, s_eval = encode(x_k, threshold), encode(z_k, threshold)
    fit_z, eval_z = rb_z(s_fit, s_eval)
    predictions = {
        "R": (predict(x_k, y, z_k), 2 * k, None, 0),
        "Rb": (predict(s_fit.astype(float), y, s_eval.astype(float)), 2 * k, None, 0),
        "Rbz": (predict(fit_z, y, eval_z), 2 * k, None, 0),
    }
    for name, width in (("C1", 1), ("C3", 3)):
        wires = wiring(s_fit, theta, width)
        raw = engine_drive(s_eval, wires, seed=max(seed, 0))
        assert np.array_equal(raw, numpy_drive(s_eval, wires)), (name, k, seed, subset)
        pred, empty = decode(raw, wires)
        predictions[name] = (pred, int(wires.size), TICKS, empty)
    return predictions


def evaluate(x, z, theta, y, ids, threshold, k, seed, subset):
    x_k, z_k = x[:, ids], z[:, ids]
    silent = int(np.sum(encode(x_k, threshold).sum(0) == 0))
    predictions = method_predictions(x_k, z_k, theta, y, threshold, k, seed, subset)
    rows = []
    for name, (pred, synapses, ticks, empty) in predictions.items():
        error = circular_error(theta, pred)
        outputs = N_CHANNELS if name.startswith("C") else 2
        rows.append({"method": name, "subset": subset, "k": k, "seed": seed, "mae_deg": float(error.mean()),
                     "median_deg": float(np.median(error)), "synapses": synapses, "neurons": k + outputs,
                     "ticks": ticks, "zero_drive_rows": empty, "silent_in_train": silent})
    return rows


def degrade(z_k, kind, amount, rng):
    """Test-only proxy degradation. Dead neurons get z=0, which never spikes because theta >= 0."""
    out = z_k.copy()
    if kind == "dropout":
        out[:, rng.permutation(out.shape[1])[:int(round(amount * out.shape[1]))]] = 0.0
    elif amount:
        out += rng.normal(0.0, amount, out.shape)
    return out


def degraded_maes(x, z, theta, y, threshold, seed, kind, amount):
    """One mean MAE per method for one seed, averaged over the 5 paired redraws."""
    ids = random_ids(x.shape[1], seed, STAGE2_K)
    x_k, z_k = x[:, ids], z[:, ids]
    kind_code = ("dropout", "noise").index(kind)
    totals = {}
    for redraw in range(REDRAWS):
        rng = np.random.default_rng([seed, redraw, kind_code, int(round(amount * 1000))])
        predictions = method_predictions(x_k, degrade(z_k, kind, amount, rng), theta, y, threshold, STAGE2_K, seed, "random")
        for method, entry in predictions.items():
            totals.setdefault(method, []).append(float(circular_error(theta, entry[0]).mean()))
    return {method: float(np.mean(values)) for method, values in totals.items()}


def clean_maes(x, z, theta, y, threshold, seed):
    ids = random_ids(x.shape[1], seed, STAGE2_K)
    predictions = method_predictions(x[:, ids], z[:, ids], theta, y, threshold, STAGE2_K, seed, "random")
    return {method: float(circular_error(theta, entry[0]).mean()) for method, entry in predictions.items()}


def check_degrade(x, z, theta, y, threshold):
    z_k = z[:, random_ids(x.shape[1], 0, STAGE2_K)]
    rng = np.random.default_rng(0)
    assert np.array_equal(degrade(z_k, "dropout", 0.0, rng), z_k) and np.array_equal(degrade(z_k, "noise", 0.0, rng), z_k)
    for amount, dead in ((0.1, 13), (0.3, 38), (0.5, 64), (0.7, 90)):
        assert int(np.sum(np.all(degrade(z_k, "dropout", amount, rng) == 0, axis=0))) == dead
    assert np.all(degrade(z_k, "dropout", 1.0, rng) == 0)
    clean = clean_maes(x, z, theta, y, threshold, 0)
    for kind in ("dropout", "noise"):
        again = degraded_maes(x, z, theta, y, threshold, 0, kind, 0.0)
        assert all(abs(again[m] - clean[m]) < 1e-12 for m in METHODS), kind
    gone = degraded_maes(x, z, theta, y, threshold, 0, "dropout", 1.0)
    constant_zero = float(circular_error(theta, np.zeros_like(theta)).mean())
    assert abs(gone["C1"] - constant_zero) < 1e-9 and abs(gone["C3"] - constant_zero) < 1e-9, gone
    print("degrade OK: counts 13/38/64/90, amount 0 == clean, all dead C == always 0 deg", flush=True)


def shuffle_control(x, z, theta, threshold):
    values = []
    for shuffle in range(20):
        permuted = theta[np.random.default_rng(1000 + shuffle).permutation(len(theta))]
        ids = rank_neurons(x, double_angle(permuted))[:128]
        wires = wiring(encode(x[:, ids], threshold), permuted, 1)
        pred, _ = decode(engine_drive(encode(z[:, ids], threshold), wires), wires)
        values.append(float(circular_error(theta, pred).mean()))
    return values


def baseline_summary(data_path):
    path = Path(data_path).parents[1] / "results" / "summary.csv"
    with path.open(encoding="utf-8") as handle:
        return {(r["method"], int(r["k"])): float(r["mean"]) for r in csv.DictReader(handle)}


def check_baseline(x, z, theta, y, data_path):
    baseline = baseline_summary(data_path)
    rank = rank_neurons(x, y)
    for k in KS:
        ranked = circular_error(theta, predict(x[:, rank[:k]], y, z[:, rank[:k]])).mean()
        assert abs(ranked - baseline["Train-ranked", k]) <= 1e-6, (k, ranked)
        rand = np.mean([circular_error(theta, predict(x[:, ids], y, z[:, ids])).mean()
                        for ids in (random_ids(x.shape[1], s, k) for s in SEEDS)])
        assert abs(rand - baseline["Random", k]) <= 1e-6, (k, rand)
    value = circular_error(theta, predict(x[:, rank[:128]], y, z[:, rank[:128]])).mean()
    print(f"R reproduces summary.csv for all k; train-ranked k=128 = {value:.6f} deg", flush=True)
    return float(value)


def selfcheck(args):
    assert circular_error(179.0, 1.0) == 2.0
    # A neuron firing only near 45 deg must land on channel 4, and C3 on 3,4,5.
    angles = np.arange(0, 180, 3.0)
    tuned = (circular_error(angles, 45.0) < 20).astype(int)[:, None]
    assert wiring(tuned, angles, 1).tolist() == [[4]]
    assert wiring(tuned, angles, 3).tolist() == [[3, 4, 5]]
    # One neuron per channel centre, the active one being the stimulus channel, decodes exactly.
    wires = np.arange(N_CHANNELS)[:, None]
    for channel in range(N_CHANNELS):
        decoded, _ = decode(numpy_drive(np.eye(N_CHANNELS, dtype=int)[[channel]], wires), wires)
        assert circular_error(PHI[channel], decoded[0]) < 1e-9
    assert decode(np.zeros((1, N_CHANNELS)), wires)[1] == 1
    print("wiring and population-vector decode OK", flush=True)

    a, b, theta = load_data(args.data)
    y = double_angle(theta)
    mu, sd = fit_scaler(a)
    x, z = (a - mu) / sd, (b - mu) / sd
    check_baseline(x, z, theta, y, args.data)
    rank = rank_neurons(x, y)
    for threshold in THETAS:
        for k in KS:
            for ids in (rank[:k], random_ids(x.shape[1], 0, k)):
                s_fit, s_eval = encode(x[:, ids], threshold), encode(z[:, ids], threshold)
                for width in (1, 3):
                    wires = wiring(s_fit, theta, width)
                    assert np.array_equal(engine_drive(s_eval, wires, tick1_silent=True), numpy_drive(s_eval, wires)), (threshold, k, width)
        print(f"theta={threshold}: engine drive == numpy drive, all k, ranked and seed 0, C1 and C3", flush=True)
    check_degrade(x, z, theta, y, STAGE1_THETA)
    check_pruned(x, z, theta)
    print("selfcheck OK", flush=True)


def paired_ci(diff):
    half = float(student_t.ppf(0.975, len(diff) - 1)) * float(np.std(diff, ddof=1)) / np.sqrt(len(diff))
    mean = float(np.mean(diff))
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half}


def analyse(rows, tuned_theta):
    def values(method, k):
        picked = sorted((r for r in rows if r["method"] == method and r["k"] == k and r["subset"] == "random"), key=lambda r: r["seed"])
        assert len(picked) == len(SEEDS)
        return np.array([r["mae_deg"] for r in picked])

    def ranked(method, k):
        return next(r["mae_deg"] for r in rows if r["method"] == method and r["k"] == k and r["subset"] == "train_ranked")

    summary = [{"method": m, "k": k, "random_mean": float(values(m, k).mean()), "random_std": float(values(m, k).std(ddof=1)),
                "train_ranked": ranked(m, k)} for m in METHODS for k in KS]
    h1 = {}
    for method in ("C1", "C3"):
        for reference in ("Rb", "Rbz"):
            ci = paired_ci(values(method, 128) - values(reference, 128))
            h1[f"{method}_vs_{reference}"] = ci | {"non_inferior": bool(ci["ci_high"] <= 1.0),
                                                  "role": "primary" if reference == "Rb" else "sensitivity_descriptive"}
    h1_prime = {"random_C_minus_R": {f"{m}": {str(k): float(values(m, k).mean() - values("R", k).mean()) for k in KS} for m in ("C1", "C3")},
                "train_ranked_k128": {m: ranked(m, 128) for m in ("R", "Rb", "C1", "C3")},
                "train_ranked_k128_minus_R": {m: ranked(m, 128) - ranked("R", 128) for m in ("C1", "C3")}}
    h2 = {m: next((k for k in KS if values(m, k).mean() <= 5.0), None) for m in METHODS}
    return {"theta": tuned_theta, "summary": summary, "H1": h1, "H1_prime": h1_prime, "H2_first_k_at_most_5deg": h2}


def plot(rows, reference_ranked, constant_zero, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"R": ("#2a78d6", "o", "R: ridge, z-score"), "Rb": ("#eb6834", "s", "Rb: ridge, 0/1"),
             "C1": ("#1baf7a", "^", "C1: constructive, 1 synapse"), "C3": ("#eda100", "D", "C3: constructive, 3 synapses")}
    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), dpi=160, sharey=True)
    for ax, subset, title in zip(axes, ("random", "train_ranked"), ("Random subsets (mean ± SD, 10 seeds)", "Train-ranked subset")):
        for method, (color, marker, label) in style.items():
            group = [[r["mae_deg"] for r in rows if r["method"] == method and r["k"] == k and r["subset"] == subset] for k in KS]
            mean = [np.mean(v) for v in group]
            err = [np.std(v, ddof=1) for v in group] if subset == "random" else None
            ax.errorbar(KS, mean, yerr=err, color=color, marker=marker, ms=6, lw=2, capsize=3, label=label)
        ax.axhline(reference_ranked, color=muted, lw=1, ls="--")
        ax.axhline(constant_zero, color=muted, lw=1, ls=":")
        ax.text(KS[0], reference_ranked * 0.95, f"{reference_ranked:.2f}° ridge, ranked k=128", ha="left", va="top", color=muted, fontsize=8)
        ax.text(KS[-1], constant_zero * 0.9, f"{constant_zero:.2f}° always predict 0°", ha="right", va="top", color=muted, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(KS, [str(k) for k in KS])
        ax.minorticks_off()
        ax.set_yticks([1, 2, 5, 10, 20, 45], ["1", "2", "5", "10", "20", "45"])
        ax.set_xlabel("Imaged neurons k (log scale)", color=ink)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test MAE (degrees, log scale)", color=ink)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    fig.suptitle("Orientation decoding error vs imaged neurons (60 held-out binned averages, not single trials)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "mae_vs_k.png")
    plt.close(fig)


def stage1(args):
    a, b, theta = load_data(args.data)
    print("stimuli per nearest 11.25-deg channel:", np.bincount(np.rint(theta / 11.25).astype(int) % 16, minlength=16).tolist(), flush=True)
    y = double_angle(theta)
    mu, sd = fit_scaler(a)
    x, z = (a - mu) / sd, (b - mu) / sd
    reference = check_baseline(x, z, theta, y, args.data)
    threshold, cv_table = choose_theta(a, theta)
    print("CV table:", cv_table, "-> theta", threshold, flush=True)
    rank = rank_neurons(x, y)
    rows = []
    for k in KS:
        rows += evaluate(x, z, theta, y, rank[:k], threshold, k, -1, "train_ranked")
        for seed in SEEDS:
            rows += evaluate(x, z, theta, y, random_ids(x.shape[1], seed, k), threshold, k, seed, "random")
        print(f"k={k} done", flush=True)
    shuffled = shuffle_control(x, z, theta, threshold)
    constant_zero = float(circular_error(theta, np.zeros_like(theta)).mean())
    payload = analyse(rows, threshold) | {
        "stage": 1, "md5": MD5, "cv_table": cv_table, "constant_zero_mae": constant_zero,
        "R_train_ranked_k128": reference, "shuffle_C1_k128": {"mean": float(np.mean(shuffled)), "std": float(np.std(shuffled, ddof=1)), "values": shuffled},
        "stimuli_per_channel": np.bincount(np.rint(theta / 11.25).astype(int) % 16, minlength=16).tolist(),
        "per_seed": rows}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    with (HERE / "result.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, reference, constant_zero, HERE)
    print(json.dumps({key: payload[key] for key in ("theta", "H1", "H1_prime", "H2_first_k_at_most_5deg", "constant_zero_mae")}, indent=1), flush=True)
    print("shuffle C1 k=128:", payload["shuffle_C1_k128"]["mean"], "+/-", payload["shuffle_C1_k128"]["std"], flush=True)
    for item in payload["summary"]:
        print(item, flush=True)


def exp_b_availability():
    """Mean identification rate across experiment B's seeds, per (depth, AO condition)."""
    rows = json.loads(EXP_B.read_text(encoding="utf-8"))["rows"]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["depth_um"], row["cond"]), []).append(row["gates_identified"])
    return {key: float(np.mean(values)) for key, values in sorted(grouped.items())}, len({r["seed"] for r in rows})


def plot_stage2(summary, depth_rows, constant_zero, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    style = {"R": ("#2a78d6", "o", "R: ridge, z-score"), "Rb": ("#eb6834", "s", "Rb: ridge, 0/1"),
             "C1": ("#1baf7a", "^", "C1: constructive, 1 synapse"), "C3": ("#eda100", "D", "C3: constructive, 3 synapses")}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), dpi=160, sharey=True)
    for ax, kind, label, scale in zip(axes, ("dropout", "noise"), ("Neurons lost in the test set (%)", "Added noise σ (z units)"), (100, 1)):
        for method, (color, marker, name) in style.items():
            items = sorted((r for r in summary if r["method"] == method and r["kind"] == kind), key=lambda r: r["amount"])
            ax.errorbar([r["amount"] * scale for r in items], [r["mae_mean"] for r in items], yerr=[r["mae_std"] for r in items],
                        color=color, marker=marker, ms=6, lw=2, capsize=3, label=name)
        ax.axhline(constant_zero, color=muted, lw=1, ls=":")
        ax.text(0, constant_zero - 1, f"{constant_zero:.2f}° always predict 0°", va="top", color=muted, fontsize=8)
        ax.set_xlabel(label, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test MAE (degrees; mean ± SD, 10 seeds × 5 redraws)", color=ink)
    axes[0].set_ylim(0, 50)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    fig.suptitle("Proxy degradation at k=128, test set only (not an imaging-physics simulation)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "degradation.png")
    plt.close(fig)

    conditions = {"no_ao": ("#2a78d6", "o", "No AO"), "learned_ao": ("#eb6834", "s", "Learned AO"), "ideal_ao": ("#1baf7a", "^", "Ideal AO")}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), dpi=160, sharey=True)
    for ax, method in zip(axes, ("C1", "Rb")):
        for cond, (color, marker, name) in conditions.items():
            items = sorted((r for r in depth_rows if r["cond"] == cond), key=lambda r: r["depth_um"])
            ax.plot([r["depth_um"] for r in items], [r[f"mae_{method}"] for r in items], color=color, marker=marker, ms=6, lw=2, label=name)
        ax.axhline(constant_zero, color=muted, lw=1, ls=":")
        ax.set_title({"C1": "C1: constructive", "Rb": "Rb: ridge, 0/1"}[method], fontsize=11, color=ink)
        ax.set_xlabel("Imaging depth (µm, from experiment B)", color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Inferred test MAE (degrees)", color=ink)
    axes[0].set_ylim(0, 50)
    axes[0].legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle("Inferred depth → MAE, assuming ALU identification rate = usable V1 fraction (unverified)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "depth_to_mae.png")
    plt.close(fig)


def stage2(args):
    a, b, theta = load_data(args.data)
    y = double_angle(theta)
    mu, sd = fit_scaler(a)
    x, z = (a - mu) / sd, (b - mu) / sd
    check_degrade(x, z, theta, y, STAGE1_THETA)
    clean = {seed: clean_maes(x, z, theta, y, STAGE1_THETA, seed) for seed in SEEDS}
    stage1_csv = HERE / "result.csv"
    with stage1_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["subset"] == "random" and int(row["k"]) == STAGE2_K:
                assert abs(clean[int(row["seed"])][row["method"]] - float(row["mae_deg"])) < 1e-9, row
    print("clean MAE == stage 1 result.csv for every method and seed", flush=True)

    rows = []
    for kind, amount in LEVELS:
        for seed in SEEDS:
            maes = degraded_maes(x, z, theta, y, STAGE1_THETA, seed, kind, amount)
            rows += [{"kind": kind, "amount": amount, "seed": seed, "method": m, "mae_deg": maes[m], "clean_mae_deg": clean[seed][m],
                      "increment_deg": maes[m] - clean[seed][m]} for m in METHODS]
        print(f"{kind} {amount} done", flush=True)

    def column(method, kind, amount, field):
        picked = sorted((r for r in rows if (r["method"], r["kind"], r["amount"]) == (method, kind, amount)), key=lambda r: r["seed"])
        assert len(picked) == len(SEEDS)
        return np.array([r[field] for r in picked])

    summary = []
    for method in METHODS:
        baseline = np.array([clean[s][method] for s in SEEDS])
        for kind in ("dropout", "noise"):
            summary.append({"method": method, "kind": kind, "amount": 0.0, "mae_mean": float(baseline.mean()), "mae_std": float(baseline.std(ddof=1)), "increment_mean": 0.0})
            summary += [{"method": method, "kind": k, "amount": v, "mae_mean": float(column(method, k, v, "mae_deg").mean()),
                         "mae_std": float(column(method, k, v, "mae_deg").std(ddof=1)), "increment_mean": float(column(method, k, v, "increment_deg").mean())}
                        for k, v in LEVELS if k == kind]
    h3 = {}
    for method in ("C1", "C3"):
        for reference in ("Rb", "Rbz"):
            levels = []
            for kind, amount in LEVELS:
                inc_c, inc_ref = column(method, kind, amount, "increment_deg"), column(reference, kind, amount, "increment_deg")
                levels.append({"kind": kind, "amount": amount, "inc_C": float(inc_c.mean()), "inc_ref": float(inc_ref.mean()),
                               "not_faster": bool(inc_c.mean() <= inc_ref.mean()), "paired_diff": paired_ci(inc_c - inc_ref)})
            h3[f"{method}_vs_{reference}"] = {"levels": levels, "all_levels_not_faster": all(l["not_faster"] for l in levels),
                                              "n_not_faster": sum(l["not_faster"] for l in levels),
                                              "role": "primary" if reference == "Rb" else "sensitivity_descriptive"}

    availability, exp_b_seeds = exp_b_availability()
    depth_rows = []
    for (depth, cond), usable in availability.items():
        lost = 1.0 - usable
        per_seed = [degraded_maes(x, z, theta, y, STAGE1_THETA, seed, "dropout", lost) for seed in SEEDS]
        depth_rows.append({"depth_um": depth, "cond": cond, "usable_fraction": usable, "neurons_lost": int(round(lost * STAGE2_K)),
                           **{f"mae_{m}": float(np.mean([p[m] for p in per_seed])) for m in METHODS}})
    print("depth curve done", flush=True)

    constant_zero = float(circular_error(theta, np.zeros_like(theta)).mean())
    payload = {"stage": 2, "label": "proxy degradation, inferred; not an imaging-physics simulation", "theta": STAGE1_THETA, "k": STAGE2_K, "redraws": REDRAWS,
               "constant_zero_mae": constant_zero, "summary": summary, "H3": h3, "exp_b_seeds": exp_b_seeds,
               "depth_to_mae_inferred": depth_rows, "per_seed": rows}
    (HERE / "result_stage2.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    with (HERE / "result_stage2.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_stage2(summary, depth_rows, constant_zero, HERE)
    for name, item in h3.items():
        print(name, item["role"], "all:", item["all_levels_not_faster"], f"{item['n_not_faster']}/8", flush=True)
        for level in item["levels"]:
            ci = level["paired_diff"]
            print(f"  {level['kind']} {level['amount']}: inc_C={level['inc_C']:.3f} inc_ref={level['inc_ref']:.3f} not_faster={level['not_faster']} diff={ci['mean']:+.3f} [{ci['ci_low']:+.3f},{ci['ci_high']:+.3f}]", flush=True)
    for item in summary:
        print(item, flush=True)
    print("exp B seeds:", exp_b_seeds, flush=True)
    for row in depth_rows:
        print(row, flush=True)


def nearest_channel(theta):
    return np.rint(theta / 11.25).astype(int) % N_CHANNELS


def decode_vector(potential):
    return np.mod(np.rad2deg(np.angle(potential @ np.exp(1j * np.deg2rad(2 * PHI)))) / 2, 180)


def engine_p_drive(network, spikes):
    """Output drive per (row, tick, channel), delivered by the engine; bias not included."""
    patterns = [(tuple(int(v) for v in row), (0,) * N_CHANNELS) for row in spikes]
    task = Task(name="stringer_p", n_inputs=spikes.shape[1], n_outputs=N_CHANNELS, patterns=patterns, ticks=cvp.TICKS, readout_ticks=1)
    output_ids = [n.id for n in network.output_neurons()]
    drives = np.zeros((len(spikes), cvp.TICKS, N_CHANNELS))
    for index in range(len(spikes)):
        def on_tick(tick):
            drives[index, tick - 1] = [network.neurons[o].state.v for o in output_ids]

        run_trial(network, task, index, ticks=cvp.TICKS, readout_ticks=1, on_tick=on_tick)
    return drives


def numpy_p_drive(params, spikes):
    """Independent hard-threshold forward pass, used only to check the engine."""
    hidden = (spikes @ params["W_feed0"].T >= cvp.BASE_THRESHOLD - params["b_h0"]).astype(float)
    return hidden @ params["W_out"].T + spikes @ params["W_direct"].T


def score_p(network, params, spikes, theta):
    drives = engine_p_drive(network, spikes)
    by_tick = [circular_error(theta, decode_vector(drives[:, t] + params["b_out"])) for t in range(cvp.TICKS)]
    means = [float(e.mean()) for e in by_tick]
    ticks = int(np.argmax(np.array(means) <= means[-1]) + 1)
    return means[-1], float(np.median(by_tick[-1])), ticks


def run_pruned(fit_s, fit_theta, eval_s, eval_theta, width, hp, seed):
    """Train, prune and fine-tune in place of cvp.run_job, which is tied to load_digits."""
    config, params, mask = cvp.setup(fit_s.shape[1], N_CHANNELS, width, hp["betas"][0], seed, hp["weight_scale"])
    streams, targets = _prepare(list(fit_s), list(np.eye(N_CHANNELS)[nearest_channel(fit_theta)]), config)
    eval_streams, _ = _prepare(list(eval_s), list(np.eye(N_CHANNELS)[nearest_channel(eval_theta)]), config)
    cvp.project(params, mask)

    def refine(par, msk, epochs, cfg):
        for beta in hp["betas"]:
            cfg = replace(cfg, beta=beta)
            par, final = cvp.train(par, msk, cfg, streams, targets, epochs // len(hp["betas"]), hp["lr"])
        return par, final, cfg

    levels = []
    params, loss, config = refine(params, mask, cvp.EPOCHS, config)
    for sparsity in (0.0, *P_SPARSITIES):
        if sparsity > 0:
            params, mask = cvp.prune(params, mask, sparsity)
            params, loss, config = refine(params, mask, cvp.TUNE_EPOCHS, config)
        network = cvp.to_engine(params, config, seed)
        mae, median, ticks = score_p(network, params, eval_s, eval_theta)
        train_mae, _, _ = score_p(network, params, fit_s, fit_theta)
        surrogate = decode_vector(np.array([_forward(params, config, s).v_out[0] for s in eval_streams]))
        levels.append({"sparsity": sparsity, "mae_deg": mae, "median_deg": median, "train_mae_deg": train_mae,
                       "surrogate_mae_deg": float(circular_error(eval_theta, surrogate).mean()), "synapses": int(network.n_synapses),
                       "neurons": int(network.n_neurons), "ticks": ticks, "train_loss": loss})
    return levels


_WORKER = {}


def init_worker(path):
    a, b, theta = load_data(path)
    mu, sd = fit_scaler(a)
    _WORKER.update(a=a, theta=theta, x=(a - mu) / sd, z=(b - mu) / sd)


def p_job(job):
    a, theta, x, z = _WORKER["a"], _WORKER["theta"], _WORKER["x"], _WORKER["z"]
    ids = random_ids(a.shape[1], job["seed"], P_K)
    if job["kind"] == "cv":
        fold = np.array_split(np.random.default_rng(0).permutation(len(theta)), 5)[job["fold"]]
        fit = np.setdiff1d(np.arange(len(theta)), fold)
        mu, sd = fit_scaler(a[fit])
        fit_s = encode((a[fit] - mu) / sd, STAGE1_THETA)[:, ids]
        eval_s = encode((a[fold] - mu) / sd, STAGE1_THETA)[:, ids]
        levels = run_pruned(fit_s, theta[fit], eval_s, theta[fold], job["width"], job["hp"], job["seed"])
    else:
        levels = run_pruned(encode(x[:, ids], STAGE1_THETA), theta, encode(z[:, ids], STAGE1_THETA), theta, job["width"], job["hp"], job["seed"])
    return job | {"levels": levels}


def check_pruned(x, z, theta):
    wires = np.arange(N_CHANNELS)
    for channel in wires:
        one_hot = np.eye(N_CHANNELS)[[channel]]
        assert circular_error(PHI[channel], decode_vector(one_hot)[0]) < 1e-9
        assert circular_error(decode_vector(one_hot - 3.7)[0], PHI[channel]) < 1e-9  # a constant offset cancels
    ids = random_ids(x.shape[1], 0, P_K)
    fit_s, eval_s = encode(x[:, ids], STAGE1_THETA), encode(z[:, ids], STAGE1_THETA)
    config, params, mask = cvp.setup(P_K, N_CHANNELS, 32, 0.5, 0, 0.1)
    streams, targets = _prepare(list(fit_s), list(np.eye(N_CHANNELS)[nearest_channel(theta)]), config)
    cvp.project(params, mask)
    params, _ = cvp.train(params, mask, config, streams, targets, 30, 0.01)
    for sparsity in (0.0, 0.5, 0.9):
        if sparsity:
            params, mask = cvp.prune(params, mask, sparsity)
            params, _ = cvp.train(params, mask, config, streams, targets, 10, 0.01)
            kept = sum(int(mask[k].sum()) for k in cvp.WEIGHT_KEYS)
            assert kept == round((1 - sparsity) * sum(mask[k].size for k in cvp.WEIGHT_KEYS)), kept
            assert all(np.all(params[k][mask[k] == 0] == 0) for k in cvp.WEIGHT_KEYS)
        network = cvp.to_engine(params, config, 0)
        drives = engine_p_drive(network, eval_s)
        assert np.allclose(drives[:, 2], numpy_p_drive(params, eval_s), atol=1e-9), sparsity
    print("pruned SNN OK: decode, prune counts, pruned weights stay 0, engine drive == numpy forward (1e-9)", flush=True)


def run_jobs(jobs, path, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(path,)) as pool:
        results = []
        for done, row in enumerate(pool.map(p_job, jobs), 1):
            results.append(row)
            print(f"[{done}/{len(jobs)}] {row['kind']} w{row['width']} s{row['seed']} f{row.get('fold')}: {[round(l['mae_deg'], 2) for l in row['levels']]}", flush=True)
    return results


def verdict_h4(point, synapses, ticks):
    if point is None:
        return "no matching point"
    if synapses <= point["synapses_mean"] and ticks <= point["ticks"]:
        return "tie or win"
    if synapses < point["synapses_mean"] or ticks < point["ticks"]:
        return "trade-off"
    return "loss"


def plot_stage3(points, references, constant_zero, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    for width, color, marker in ((32, "#2a78d6", "o"), (64, "#eb6834", "s")):
        items = sorted((p for p in points if p["width"] == width), key=lambda p: p["synapses_mean"])
        ax.errorbar([p["synapses_mean"] for p in items], [p["mae_mean"] for p in items], yerr=[p["mae_std"] for p in items],
                    color=color, marker=marker, ms=6, lw=2, capsize=3, label=f"P: BPTT + pruning, width {width}")
        for p in items:
            ax.annotate(f"{p['sparsity']:.0%}", (p["synapses_mean"], p["mae_mean"]), textcoords="offset points", xytext=(0, 9 if width == 64 else -15), ha="center", fontsize=7, color=muted)
    for name, color, marker, label in (("C1", "#1baf7a", "^", "C1: constructive, 1 synapse"), ("C3", "#eda100", "D", "C3: constructive, 3 synapses")):
        ref = references[name]
        ax.errorbar([ref["synapses"]], [ref["mae_mean"]], yerr=[ref["mae_std"]], color=color, marker=marker, ms=9, capsize=3, ls="none", label=label)
    ax.axhline(constant_zero, color=muted, lw=1, ls=":")
    ax.text(110, constant_zero * 0.9, f"{constant_zero:.2f}° always predict 0°", va="top", color=muted, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 45], ["2", "5", "10", "20", "45"])
    ax.minorticks_off()
    ax.set_xlabel("Synapses (log scale; P is signed float, C is fixed +1)", color=ink)
    ax.set_ylabel("Test MAE (degrees, log scale; mean ± SD, 10 seeds)", color=ink)
    ax.set_title("Accuracy vs synapses at k=128 (60 training rows: the trained opponent is expected to overfit)", fontsize=11, color=ink)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.62))
    fig.tight_layout()
    fig.savefig(out / "mae_vs_synapses.png")
    plt.close(fig)


def stage3(args):
    a, _, theta = load_data(args.data)
    with (HERE / "result.csv").open(encoding="utf-8") as handle:
        stage1_rows = [r for r in csv.DictReader(handle) if r["subset"] == "random" and int(r["k"]) == P_K and r["method"] in ("C1", "C3")]
    grid = [dict(hp) for hp in cvp.GRID]
    cv_jobs = [{"kind": "cv", "width": w, "seed": 0, "fold": f, "hp": hp, "hp_index": i} for w in P_WIDTHS for i, hp in enumerate(grid) for f in range(5)]
    cv_rows = run_jobs(cv_jobs, args.data, args.workers)
    cv_table, chosen = [], {}
    for width in P_WIDTHS:
        for index, hp in enumerate(grid):
            group = [r for r in cv_rows if r["width"] == width and r["hp_index"] == index]
            assert len(group) == 5
            by_level = {l["sparsity"]: float(np.mean([next(x["mae_deg"] for x in r["levels"] if x["sparsity"] == l["sparsity"]) for r in group])) for l in group[0]["levels"]}
            cv_table.append({"width": width, "hp_index": index, **hp, "cv_mae_by_sparsity": {str(k): v for k, v in by_level.items()}, "cv_mae_mean": float(np.mean(list(by_level.values())))})
        chosen[width] = min((c for c in cv_table if c["width"] == width), key=lambda c: (c["cv_mae_mean"], c["hp_index"]))
    print("chosen:", {w: {k: c[k] for k in ("lr", "betas", "weight_scale", "cv_mae_mean")} for w, c in chosen.items()}, flush=True)

    final_jobs = [{"kind": "test", "width": w, "seed": s, "hp": {k: chosen[w][k] for k in ("lr", "betas", "weight_scale")}} for w in P_WIDTHS for s in SEEDS]
    final_rows = run_jobs(final_jobs, args.data, args.workers)
    flat = [{"width": r["width"], "seed": r["seed"], "lr": r["hp"]["lr"], "betas": "/".join(map(str, r["hp"]["betas"])), "weight_scale": r["hp"]["weight_scale"], **l}
            for r in final_rows for l in r["levels"]]
    flat.sort(key=lambda r: (r["width"], r["sparsity"], r["seed"]))
    with (HERE / "result_stage3.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    references = {}
    for name in ("C1", "C3"):
        rows = sorted((r for r in stage1_rows if r["method"] == name), key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in rows] == list(SEEDS)
        values = np.array([float(r["mae_deg"]) for r in rows])
        references[name] = {"mae": values, "mae_mean": float(values.mean()), "mae_std": float(values.std(ddof=1)), "synapses": int(rows[0]["synapses"]), "ticks": int(float(rows[0]["ticks"])), "neurons": int(rows[0]["neurons"])}

    points = []
    for width in P_WIDTHS:
        for sparsity in (0.0, *P_SPARSITIES):
            group = sorted((r for r in flat if r["width"] == width and r["sparsity"] == sparsity), key=lambda r: r["seed"])
            assert [r["seed"] for r in group] == list(SEEDS)
            mae = np.array([r["mae_deg"] for r in group])
            point = {"width": width, "sparsity": sparsity, "mae_mean": float(mae.mean()), "mae_std": float(mae.std(ddof=1)),
                     "median_mean": float(np.mean([r["median_deg"] for r in group])), "train_mae_mean": float(np.mean([r["train_mae_deg"] for r in group])),
                     "surrogate_mae_mean": float(np.mean([r["surrogate_mae_deg"] for r in group])), "synapses_mean": float(np.mean([r["synapses"] for r in group])),
                     "neurons_mean": float(np.mean([r["neurons"] for r in group])), "ticks": max(r["ticks"] for r in group),
                     "converged_train_mae_le_10": bool(np.mean([r["train_mae_deg"] for r in group]) <= 10.0)}
            for name, ref in references.items():
                ci = paired_ci(mae - ref["mae"])
                point[f"diff_{name}"], point[f"ci_low_{name}"], point[f"ci_high_{name}"] = ci["mean"], float(ci["ci_low"]), float(ci["ci_high"])
            points.append(point)

    verdicts = {}
    for name, ref in references.items():
        qualifying = [p for p in points if p[f"ci_high_{name}"] <= 1.0]
        two_sided = [p for p in qualifying if p[f"ci_low_{name}"] >= -1.0]
        best = min(qualifying, key=lambda p: p["synapses_mean"], default=None)
        best_two = min(two_sided, key=lambda p: p["synapses_mean"], default=None)
        verdicts[name] = {"C_mae_mean": ref["mae_mean"], "C_mae_std": ref["mae_std"], "C_synapses": ref["synapses"], "C_ticks": ref["ticks"],
                          "n_qualifying_points": len(qualifying), "matched_point": best, "verdict": verdict_h4(best, ref["synapses"], ref["ticks"]),
                          "matched_point_two_sided": best_two, "verdict_two_sided": verdict_h4(best_two, ref["synapses"], ref["ticks"])}

    constant_zero = float(circular_error(theta, np.zeros_like(theta)).mean())
    public_refs = {n: {k: v for k, v in r.items() if k != "mae"} for n, r in references.items()}
    payload = {"stage": 3, "theta": STAGE1_THETA, "k": P_K, "epochs": cvp.EPOCHS, "tune_epochs": cvp.TUNE_EPOCHS, "chosen": {str(w): c for w, c in chosen.items()},
               "cv_table": cv_table, "references": public_refs, "points": points, "H4": verdicts, "per_seed": flat, "constant_zero_mae": constant_zero}
    (HERE / "result_stage3.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_stage3(points, references, constant_zero, HERE)
    for point in points:
        print(point, flush=True)
    print(json.dumps(verdicts, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck(args)
    else:
        {1: stage1, 2: stage2, 3: stage3}[args.stage](args)


if __name__ == "__main__":
    main()
