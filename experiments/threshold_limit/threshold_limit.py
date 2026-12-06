"""Is the constructive decoder's gap a limit of threshold networks, or of how they are built?

Spec: docs/THRESHOLD_LIMIT_DIAGNOSIS.md.  Criteria and operationalisation are frozen in README.md.
Reuses experiments/constructive_advantage/constructive_advantage.py without modifying it.

Usage (from the repo root, with python -I):
    python -I experiments/threshold_limit/threshold_limit.py --selfcheck --data-dir <stringer_single_trial>
    python -I experiments/threshold_limit/threshold_limit.py --stage 1 --workers 12 --data-dir <stringer_single_trial>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "constructive_advantage"))

import constructive_advantage as ca  # sets the single-thread BLAS environment before numpy loads

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sc = ca.sc
HERE = Path(__file__).resolve().parent
PREVIOUS = REPO / "experiments" / "constructive_advantage"
TAGS, PRIMARY = ca.STRINGER_TAGS, ca.PRIMARY_TAGS
SEEDS = range(10)
K = 128
N = sc.N_CHANNELS
F1 = ("C1", "C3", "C1pm", "C-osi", "NB-q4")
BINARY_MODELS = (*F1, "NB", "LDA")
METHODS = ("R", "Rb", *BINARY_MODELS)
LABELS = {"C1pm": "C1±"}
PHASE = np.exp(1j * np.deg2rad(2 * sc.PHI))


def channel_labels(angle):
    return np.rint(angle / 11.25).astype(int) % N


def to_orientation(vector):
    return np.mod(np.rad2deg(np.angle(vector)) / 2, 180)


def decode_weighted(raw, weights):
    fan = np.abs(weights).sum(0)
    drive = np.divide(raw, fan, out=np.zeros_like(raw, dtype=float), where=fan > 0)
    return to_orientation(drive @ PHASE)


def decode_posterior(log_likelihood):
    relative = log_likelihood - log_likelihood.max(1, keepdims=True)
    posterior = np.exp(relative)
    posterior /= posterior.sum(1, keepdims=True)
    return to_orientation(posterior @ PHASE)


def tuning_strength(spikes, angle):
    rad = np.exp(1j * np.deg2rad(2 * angle))
    return np.abs(spikes.T @ rad) / np.maximum(spikes.sum(0), 1)


def nb_parameters(spikes, labels):
    count = np.bincount(labels, minlength=N).astype(float)
    fired = spikes.T @ np.eye(N)[labels]
    p = (fired + 1.0) / (count + 2.0)
    logit = np.log(p) - np.log1p(-p)
    bias = np.log1p(-p).sum(0) + np.log((count + 1.0) / (len(labels) + N))
    return logit, bias


def build(method, spikes, angle):
    """Fit one non-ridge model on 0/1 training input."""
    k = spikes.shape[1]
    if method in ("C1", "C3", "C1pm", "C-osi"):
        wires = sc.wiring(spikes, angle, 3 if method == "C3" else 1)
        weights = np.zeros((k, N), dtype=np.int64)
        for j, channels in enumerate(wires):
            weights[j, channels] = 1
        if method == "C1pm":
            weights[np.arange(k), (wires[:, 0] + N // 2) % N] = -1
        if method == "C-osi":
            strength = tuning_strength(spikes, angle)
            weights[np.arange(k), wires[:, 0]] = 1 + np.searchsorted(np.quantile(strength, (0.25, 0.5, 0.75)), strength, side="right")
        return {"kind": "weighted", "weights": weights}
    labels = channel_labels(angle)
    if method == "LDA":
        return {"kind": "lda", "model": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(spikes.astype(float), labels), }
    logit, bias = nb_parameters(spikes, labels)
    if method == "NB":
        return {"kind": "nb", "logit": logit, "bias": bias}
    scale = float(np.abs(logit).max()) / 7.0
    integer = np.rint(logit / scale).astype(np.int64)
    bias_q = bias + (spikes @ (logit - integer * scale)).mean(0)
    return {"kind": "nb_q", "weights": integer, "scale": scale, "bias": bias_q}


def engine_weighted(spikes, weights, seed=0):
    """Per-channel drive from signed integer synapses, delivered by the engine's delay lines."""
    network = sc.Network(seed=seed, name="threshold_limit")
    inputs = network.add_neurons(spikes.shape[1], 0, sc.Role.INPUT, threshold=0.5, label_prefix="In")
    outputs = network.add_neurons(N, 1, sc.Role.OUTPUT, threshold=sc.NEVER_FIRE, label_prefix="Out")
    for neuron in network.output_neurons():
        neuron.params = neuron.params.with_(v_pos_leak=1.0, v_neg_leak=0.0)
    for pre, post in zip(*np.nonzero(weights)):
        value = int(weights[pre, post])
        network.connect(inputs[int(pre)], outputs[int(post)], float(abs(value)), delay=1, sign=1 if value > 0 else -1, plastic=False)
    patterns = [(tuple(int(v) for v in row), (0,) * N) for row in spikes]
    task = sc.Task(name="threshold_limit", n_inputs=spikes.shape[1], n_outputs=N, patterns=patterns, ticks=sc.TICKS, readout_ticks=1)
    output_ids = [n.id for n in network.output_neurons()]
    drives = np.zeros((len(spikes), N))
    for index in range(len(spikes)):
        sc.run_trial(network, task, index, ticks=sc.TICKS, readout_ticks=1)
        drives[index] = [network.neurons[o].state.v for o in output_ids]
    return drives


def apply_model(model, spikes, use_engine=False, seed=0):
    if model["kind"] == "lda":
        return to_orientation(model["model"].predict_proba(spikes.astype(float)) @ PHASE)
    if model["kind"] == "nb":
        return decode_posterior(spikes @ model["logit"] + model["bias"])
    raw = spikes @ model["weights"]
    if use_engine:
        assert np.array_equal(engine_weighted(spikes, model["weights"], seed), raw), model["kind"]
    if model["kind"] == "nb_q":
        return decode_posterior(raw * model["scale"] + model["bias"])
    return decode_weighted(raw, model["weights"])


def grid(method):
    if method == "R":
        return [(None, a) for a in ca.ALPHAS]
    if method == "Rb":
        return [(t, a) for t in ca.THETAS for a in ca.ALPHAS]
    return [(t, None) for t in ca.THETAS]


_PREPARED = {}


def init_worker(prepared):
    ca.init_worker5(prepared)
    _PREPARED["path"] = Path(prepared)


def condition_split(job):
    """Train and test rows for one stage-5 condition; "full" is the split every earlier stage used."""
    tag, seed, k, condition = job["tag"], job["seed"], job.get("k", K), job.get("cond", "full")
    if condition == "nospont":
        responses = np.load(_PREPARED["path"] / f"{tag}_nospont32.npy", mmap_mode="r")
        data = np.asarray(responses[:, np.sort(sc.random_ids(responses.shape[1], seed, k))], dtype=float)
        theta = ca._W5[tag][1]
    else:
        data, theta = ca.session_subset(tag, seed, k)
    n_train = len(theta) // 2
    kept = n_train // 2 if condition == "half" else n_train
    return data[:kept], data[n_train:], theta[:kept], theta[n_train:]


def cv_job(job):
    data, _, angle, _ = condition_split(job)
    n_train = len(angle)
    y = sc.double_angle(angle)
    scores = {}
    methods = job.get("methods", BINARY_MODELS)

    def record(key, held, pred):
        scores.setdefault(key, []).append(float(sc.circular_error(angle[held], pred).mean()))

    for held in np.array_split(np.arange(n_train), 5):
        fit = np.setdiff1d(np.arange(n_train), held)
        mu, sd = sc.fit_scaler(data[fit])
        zf, zv = (data[fit] - mu) / sd, (data[held] - mu) / sd
        for alpha, (w, b) in ca.ridge_path(zf, y[fit], ca.ALPHAS).items():
            record(("R", None, alpha), held, ca.to_angle(zv @ w + b))
        for threshold in ca.THETAS:
            s_fit, s_val = sc.encode(zf, threshold), sc.encode(zv, threshold)
            for alpha, (w, b) in ca.ridge_path(s_fit.astype(float), y[fit], ca.ALPHAS).items():
                record(("Rb", threshold, alpha), held, ca.to_angle(s_val.astype(float) @ w + b))
            for method in methods:
                record((method, threshold, None), held, apply_model(build(method, s_fit, angle[fit]), s_val))
    return job | {"scores": {key: float(np.mean(values)) for key, values in scores.items()}}


def evaluate(job):
    """Fit on the first half of the session, score on the second; F1 members also run on the engine."""
    tag, seed = job["tag"], job["seed"]
    train, test, angle, target = condition_split(job)
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    y = sc.double_angle(angle)
    rows = []
    for method, (threshold, alpha) in job["params"].items():
        if method == "R":
            w, b = ca.ridge_primal(x_k, y, alpha)
            pred, train_pred = ca.to_angle(z_k @ w + b), ca.to_angle(x_k @ w + b)
        elif method == "Rb":
            s_fit, s_eval = sc.encode(x_k, threshold).astype(float), sc.encode(z_k, threshold).astype(float)
            w, b = ca.ridge_primal(s_fit, y, alpha)
            pred, train_pred = ca.to_angle(s_eval @ w + b), ca.to_angle(s_fit @ w + b)
        else:
            s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
            model = build(method, s_fit, angle)
            pred = apply_model(model, s_eval, use_engine=job.get("engine", True) and method in F1, seed=seed)
            train_pred = apply_model(model, s_fit)
        rows.append({"tag": tag, "seed": seed, "method": method, "theta": threshold, "alpha": alpha, "test_mae_deg": float(sc.circular_error(target, pred).mean()), "train_mae_deg": float(sc.circular_error(angle, train_pred).mean())})
    return rows


def run_pool(function, jobs, prepared, workers, label):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(str(prepared),)) as pool:
        results = []
        for done, row in enumerate(pool.map(function, jobs), 1):
            results.append(row)
            print(f"{label}: {done}/{len(jobs)}", flush=True)
    return results


def previous_within():
    with (PREVIOUS / "result_stage5c.csv").open(encoding="utf-8") as handle:
        return {(r["tag"], int(r["seed"]), r["method"]): float(r["test_mae_deg"]) for r in csv.DictReader(handle) if r["selection"] == "within" and int(r["k"]) == K}


def session_description(prepared):
    out = {}
    for tag in TAGS:
        theta = np.load(Path(prepared) / f"{tag}_theta.npy")
        n_train = len(theta) // 2
        out[tag] = {"neurons": int(np.load(Path(prepared) / f"{tag}_sresp.npy", mmap_mode="r").shape[1]), "train_trials": n_train, "test_trials": len(theta) - n_train,
                    "train_trials_per_channel": np.bincount(channel_labels(theta[:n_train]), minlength=N).tolist(), "test_trials_per_channel": np.bincount(channel_labels(theta[n_train:]), minlength=N).tolist()}
    return out


def plot_gap(animal, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    ordered = sorted(METHODS, key=lambda m: float(np.mean([animal[t, m, "test"] for t in PRIMARY])))
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    for position, method in enumerate(ordered):
        values = [animal[t, method, "test"] for t in PRIMARY]
        color = "#1baf7a" if method in F1 else "#2a78d6"
        ax.plot(values, [position] * len(values), ls="none", marker="o", ms=4, color=color, alpha=0.4)
        ax.plot([np.mean(values)], [position], ls="none", marker="D", ms=9, color=color, label="F1: weights at most 4 bits" if method in F1 else "Float weights")
        ax.annotate(f"{np.mean(values):.2f}°", (max(values), position), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8, color=muted)
    ax.set_yticks(range(len(ordered)), [LABELS.get(m, m) for m in ordered])
    ax.invert_yaxis()
    ax.set_xlabel("Single-trial test MAE (degrees; k=128; diamonds = mean of 5 animals, dots = animals)", color=ink)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Which information closes the gap? No gradients used in any method here", fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(out / "gap_decomposition.png")
    plt.close(fig)


def stage1(args):
    prepared = ca.prepare_stringer(args.data_dir)
    description = session_description(prepared)
    for tag, item in description.items():
        print(tag, item, flush=True)
    jobs = [{"tag": t, "seed": s} for t in TAGS for s in SEEDS]
    pooled = {}
    for row in run_pool(cv_job, jobs, prepared, args.workers, "cv"):
        for (method, threshold, alpha), value in row["scores"].items():
            pooled.setdefault((row["tag"], K, method, threshold, alpha), []).append(value)
    means = {key: float(np.mean(values)) for key, values in pooled.items()}
    chosen = {t: {m: ca.pick_params(means, [t], K, m) for m in METHODS} for t in TAGS}
    cv_value = {(t, m): means[(t, K, m, *chosen[t][m])] for t in TAGS for m in METHODS}
    rows = [row for batch in run_pool(evaluate, [job | {"params": chosen[job["tag"]]} for job in jobs], prepared, args.workers, "test") for row in batch]
    previous = previous_within()
    for row in rows:
        if row["method"] in ("R", "Rb", "C1", "C3"):
            assert abs(row["test_mae_deg"] - previous[row["tag"], row["seed"], row["method"]]) <= 1e-6, row
    print("R, Rb, C1, C3 reproduce 5c within-session MAE for every animal and seed (<= 1e-6)", flush=True)
    for row in rows:
        row["inner_cv_mae_deg"] = cv_value[row["tag"], row["method"]]
    with (HERE / "result_stage1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    animal = {}
    for t in TAGS:
        for m in METHODS:
            picked = [r for r in rows if (r["tag"], r["method"]) == (t, m)]
            assert len(picked) == len(SEEDS)
            animal[t, m, "test"] = float(np.mean([r["test_mae_deg"] for r in picked]))
            animal[t, m, "train"] = float(np.mean([r["train_mae_deg"] for r in picked]))
    representative = {t: min(F1, key=lambda m: (cv_value[t, m], F1.index(m))) for t in TAGS}

    def series(m):
        return np.array([animal[t, m, "test"] for t in PRIMARY])

    f1_series = np.array([animal[t, representative[t], "test"] for t in PRIMARY])
    provisional = {l: ca.margin_test(f1_series - series(l), 1.0) | {"F1_mae": float(f1_series.mean()), "L_mae": float(series(l).mean())} for l in ("R", "Rb")}
    closure = {m: float(np.mean((series("C1") - series(m)) / (series("C1") - series("R")))) for m in METHODS}
    contrasts = {f"{a}-{b}": ca.margin_test(series(a) - series(b), 0.0) for a, b in (("NB", "C1"), ("LDA", "NB"), ("Rb", "LDA"), ("NB-q4", "NB"), ("C3", "C1"), ("C1pm", "C1"), ("C-osi", "C1"))}
    summary = [{"method": m, "test_mean": float(series(m).mean()), "test_std_animals": float(series(m).std(ddof=1)), "train_mean": float(np.mean([animal[t, m, "train"] for t in PRIMARY])), "inner_cv_mean": float(np.mean([cv_value[t, m] for t in PRIMARY])), "closure": closure[m],
                "theta": [chosen[t][m][0] for t in TAGS], "alpha": [chosen[t][m][1] for t in TAGS], "by_animal_test": {t: animal[t, m, "test"] for t in TAGS}} for m in METHODS]
    payload = {"stage": 1, "k": K, "note": "Holm verdicts wait for stage 4; provisional comparisons are unadjusted", "sessions": description, "summary": summary, "F1_representative": representative, "F1_provisional_margin_1": provisional, "contrasts_descriptive": contrasts, "per_seed": rows}
    (HERE / "result_stage1.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_gap(animal, HERE)
    print("done", flush=True)


# --------------------------------------------------------------------- stage 2
ENCODINGS = ("bin", "therm2", "therm4", "therm8", "rate2", "rate4", "rate8", "float")
DISCRETE = ENCODINGS[:-1]
DECODERS = ("ridge", "lda")


def lines_and_ticks(encoding, k=K):
    if encoding.startswith("therm"):
        return k * int(encoding[5:]), 1
    if encoding.startswith("rate"):
        return k, int(encoding[4:])
    return k, 1


def encoding_thresholds(encoding, z_fit):
    levels = int(encoding[5:]) if encoding.startswith("therm") else int(encoding[4:])
    return np.quantile(z_fit, np.arange(1, levels + 1) / (levels + 1), axis=0)


def apply_levels(encoding, z, thresholds):
    """thresholds has shape (levels, k); returns the model input and the spike count per row."""
    above = (z[:, :, None] > thresholds.T[None, :, :]).astype(float)
    if encoding.startswith("therm"):
        return above.reshape(len(z), -1), above.sum((1, 2))
    return above.sum(2) / thresholds.shape[0], above.sum((1, 2))


def fit_decoder(decoder, x_fit, angle, alpha):
    if decoder == "ridge":
        w, b = ca.ridge_primal(x_fit, sc.double_angle(angle), alpha)
        return lambda x: ca.to_angle(x @ w + b)
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_fit, channel_labels(angle))
    return lambda x: to_orientation(model.predict_proba(x) @ PHASE)


def cv_job2(job):
    data, theta = ca.session_subset(job["tag"], job["seed"], K)
    n_train = len(theta) // 2
    data, angle = data[:n_train], theta[:n_train]
    scores = {}

    def run(name, threshold, x_fit, x_val, fit, held):
        y = sc.double_angle(angle[fit])
        for alpha, (w, b) in ca.ridge_path(x_fit, y, ca.ALPHAS).items():
            scores.setdefault((f"{name}|ridge", threshold, alpha), []).append(float(sc.circular_error(angle[held], ca.to_angle(x_val @ w + b)).mean()))
        predictor = fit_decoder("lda", x_fit, angle[fit], None)
        scores.setdefault((f"{name}|lda", threshold, None), []).append(float(sc.circular_error(angle[held], predictor(x_val)).mean()))

    for held in np.array_split(np.arange(n_train), 5):
        fit = np.setdiff1d(np.arange(n_train), held)
        mu, sd = sc.fit_scaler(data[fit])
        zf, zv = (data[fit] - mu) / sd, (data[held] - mu) / sd
        run("float", None, zf, zv, fit, held)
        for threshold in ca.THETAS:
            run("bin", threshold, sc.encode(zf, threshold).astype(float), sc.encode(zv, threshold).astype(float), fit, held)
        for encoding in ENCODINGS[1:-1]:
            levels = encoding_thresholds(encoding, zf)
            run(encoding, None, apply_levels(encoding, zf, levels)[0], apply_levels(encoding, zv, levels)[0], fit, held)
    return job | {"scores": {key: float(np.mean(values)) for key, values in scores.items()}}


def evaluate2(job):
    data, theta = ca.session_subset(job["tag"], job["seed"], K)
    n_train = len(theta) // 2
    train, test, angle, target = data[:n_train], data[n_train:], theta[:n_train], theta[n_train:]
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    rows = []
    for method, (threshold, alpha) in job["params"].items():
        encoding, decoder = method.split("|")
        if encoding == "float":
            x_fit, x_eval, spikes = x_k, z_k, None
        elif encoding == "bin":
            x_fit, x_eval = sc.encode(x_k, threshold).astype(float), sc.encode(z_k, threshold).astype(float)
            spikes = float(x_eval.sum(1).mean())
        else:
            levels = encoding_thresholds(encoding, x_k)
            x_fit = apply_levels(encoding, x_k, levels)[0]
            x_eval, count = apply_levels(encoding, z_k, levels)
            spikes = float(count.mean())
        predictor = fit_decoder(decoder, x_fit, angle, alpha)
        lines, ticks = lines_and_ticks(encoding)
        rows.append({"tag": job["tag"], "seed": job["seed"], "method": method, "encoding": encoding, "decoder": decoder, "theta": threshold, "alpha": alpha, "test_mae_deg": float(sc.circular_error(target, predictor(x_eval)).mean()), "train_mae_deg": float(sc.circular_error(angle, predictor(x_fit)).mean()),
                     "lines": lines, "ticks": ticks, "spikes_per_trial": spikes})
    return rows


def plot_encoding(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    families = {"bin": ("#2a78d6", "o", "0/1"), "therm": ("#eb6834", "s", "Thermometer (one weight per level)"), "rate": ("#1baf7a", "^", "Rate code (one weight per neuron)")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=160, sharey=True)
    for ax, decoder, title in zip(axes, DECODERS, ("Ridge weights", "Shrinkage LDA weights")):
        items = [s for s in summary if s["decoder"] == decoder]
        for s in items:
            if s["encoding"] == "float":
                ax.axhline(s["test_mean"], color=muted, lw=1, ls="--")
                ax.text(0.02, s["test_mean"] - 0.06, f"float z: {s['test_mean']:.2f}°", transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=8, color=muted)
                continue
            family = "therm" if s["encoding"].startswith("therm") else ("rate" if s["encoding"].startswith("rate") else "bin")
            color, marker, label = families[family]
            ax.plot([s["spikes_mean"]], [s["test_mean"]], ls="none", color=color, marker=marker, ms=8, label=label)
            ax.annotate(f"{s['encoding']}\n{s['lines']} lines, {s['ticks']} tick", (s["spikes_mean"], s["test_mean"]), textcoords="offset points", xytext={"therm2": (-62, -20), "rate2": (8, 6)}.get(s["encoding"], (6, 5)), fontsize=7, color=ink)
        ax.set_xscale("log")
        ax.set_xticks([30, 100, 300], ["30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlim(right=700)
        ax.set_xlabel("Spikes per trial on the input lines (log scale, proxy cost)", color=ink)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Single-trial test MAE (degrees; mean of 5 animals, k=128)", color=ink)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.suptitle("How much of the binarisation cost comes back with more lines or more ticks?", fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(unique.values(), unique.keys(), frameon=False, fontsize=9, loc="lower center", ncols=3)
    fig.savefig(out / "encoding_cost.png")
    plt.close(fig)


def stage2(args):
    prepared = ca.prepare_stringer(args.data_dir)
    jobs = [{"tag": t, "seed": s} for t in TAGS for s in SEEDS]
    pooled = {}
    for row in run_pool(cv_job2, jobs, prepared, args.workers, "cv"):
        for (method, threshold, alpha), value in row["scores"].items():
            pooled.setdefault((row["tag"], K, method, threshold, alpha), []).append(value)
    means = {key: float(np.mean(values)) for key, values in pooled.items()}
    assert all(len(v) == len(SEEDS) for v in pooled.values())
    methods = [f"{e}|{d}" for e in ENCODINGS for d in DECODERS]
    chosen = {t: {m: ca.pick_params(means, [t], K, m) for m in methods} for t in TAGS}
    cv_value = {(t, m): means[(t, K, m, *chosen[t][m])] for t in TAGS for m in methods}
    rows = [row for batch in run_pool(evaluate2, [job | {"params": chosen[job["tag"]]} for job in jobs], prepared, args.workers, "test") for row in batch]
    with (HERE / "result_stage1.csv").open(encoding="utf-8") as handle:
        stage1 = {(r["tag"], int(r["seed"]), r["method"]): float(r["test_mae_deg"]) for r in csv.DictReader(handle)}
    for row in rows:
        twin = {"float|ridge": "R", "bin|ridge": "Rb", "bin|lda": "LDA"}.get(row["method"])
        if twin:
            assert abs(row["test_mae_deg"] - stage1[row["tag"], row["seed"], twin]) <= 1e-6, row
    print("float|ridge, bin|ridge, bin|lda reproduce R, Rb, LDA from stage 1 (<= 1e-6)", flush=True)
    for row in rows:
        row["inner_cv_mae_deg"] = cv_value[row["tag"], row["method"]]
    with (HERE / "result_stage2.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def animal(tag, method, field):
        picked = [r[field] for r in rows if (r["tag"], r["method"]) == (tag, method)]
        assert len(picked) == len(SEEDS)
        return float(np.mean(picked))

    def series(method, field="test_mae_deg"):
        return np.array([animal(t, method, field) for t in PRIMARY])

    summary = []
    for method in methods:
        encoding, decoder = method.split("|")
        lines, ticks = lines_and_ticks(encoding)
        bin_m, float_m = series(f"bin|{decoder}"), series(f"float|{decoder}")
        summary.append({"method": method, "encoding": encoding, "decoder": decoder, "test_mean": float(series(method).mean()), "test_std_animals": float(series(method).std(ddof=1)), "train_mean": float(series(method, "train_mae_deg").mean()), "inner_cv_mean": float(np.mean([cv_value[t, method] for t in PRIMARY])),
                        "lines": lines, "ticks": ticks, "spikes_mean": None if encoding == "float" else float(series(method, "spikes_per_trial").mean()), "recovered_fraction": float(np.mean((bin_m - series(method)) / (bin_m - float_m))),
                        "by_animal_test": {t: animal(t, method, "test_mae_deg") for t in TAGS}, "theta": [chosen[t][method][0] for t in TAGS], "alpha": [chosen[t][method][1] for t in TAGS]})
    contrasts = {}
    for decoder in DECODERS:
        for encoding in ENCODINGS:
            if encoding != "bin":
                contrasts[f"{encoding}-bin|{decoder}"] = ca.margin_test(series(f"{encoding}|{decoder}") - series(f"bin|{decoder}"), 0.0)
        contrasts[f"bin-float|{decoder}"] = ca.margin_test(series(f"bin|{decoder}") - series(f"float|{decoder}"), 0.0)
    selected = {t: min(DISCRETE, key=lambda e: (cv_value[t, f"{e}|ridge"], lines_and_ticks(e)[0], DISCRETE.index(e))) for t in TAGS}
    payload = {"stage": 2, "k": K, "summary": summary, "contrasts_descriptive": contrasts, "selected_encoding_for_stage3": selected, "chosen": {t: {m: list(p) for m, p in c.items()} for t, c in chosen.items()}, "per_seed": rows}
    (HERE / "result_stage2.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_encoding(summary, HERE)
    print("done", flush=True)


def check_stage2():
    z = np.arange(20.0)[:, None]
    z = np.column_stack([z, -z])
    levels = encoding_thresholds("therm4", z)
    assert levels.shape == (4, 2)
    therm, spikes = apply_levels("therm4", z, levels)
    assert therm.shape == (20, 8) and np.all(np.diff(therm[:, :4], axis=1) <= 0) and np.array_equal(spikes, therm.sum(1))
    rate_levels = encoding_thresholds("rate4", z)
    rate, rate_spikes = apply_levels("rate4", z, rate_levels)
    assert rate.shape == (20, 2) and np.array_equal(rate[:, 0] * 4, therm[:, :4].sum(1)) and np.array_equal(rate_spikes, spikes)
    assert rate.min() == 0.0 and rate.max() == 1.0
    assert lines_and_ticks("therm8") == (1024, 1) and lines_and_ticks("rate8") == (128, 8) and lines_and_ticks("bin") == (128, 1)
    print("stage 2 thermometer and rate encodings OK", flush=True)


# --------------------------------------------------------------------- stage 3
WEIGHTS3 = ("float", "q8", "q4", "q2", "sign")
QUANTIZED = WEIGHTS3[1:]
SIGNS3 = ("free", "exc")
MS3 = (1, 3, 7)
Q0S = (0.5, 0.7, 0.85, 0.93)
SEEDS3 = range(5)
TORCH_HPS = tuple((lr, wd, label) for lr in (0.003, 0.01) for wd in (1e-4, 1e-3, 1e-2) for label in ("hard", "vm"))
DELTA_ETAS = (1e-4, 3e-4, 1e-3, 3e-3)
MAX_EPOCHS, PATIENCE, BATCH, DELTA_EPOCHS = 200, 30, 256, 30
F2_WEIGHTS = ("q4", "q2", "sign")
T3F_ETA, T3F_QUANTILE, T3F_GRADED, T3F_EPOCHS = 0.005, 0.5, False, 15  # best single-layer-relevant setting recorded in experiments/local_digits


def torch_module():
    import torch

    torch.set_num_threads(1)
    return torch


def torch_device(torch):
    chosen = os.environ.get("TL_DEVICE", "auto")
    return ("cuda" if torch.cuda.is_available() else "cpu") if chosen == "auto" else chosen


def ste_quantize(torch, W, weight, sign):
    """Quantised weights in the forward pass, identity in the backward pass."""
    if weight == "float":
        return W
    detached = W.detach()
    if weight == "sign":
        q = (detached > 0.5 * max(float(detached.max()), 1e-12)).float() if sign == "exc" else torch.sign(detached)
    else:
        top = 2 ** int(weight[1:]) - 1 if sign == "exc" else 2 ** (int(weight[1:]) - 1) - 1
        largest = max(float(detached.abs().max()), 1e-12)
        q = torch.round(detached / largest * top) * (largest / top)
    return W + (q - detached).detach()


def soft_targets(angle, kind):
    if kind == "hard":
        return np.eye(N)[channel_labels(angle)]
    target = np.exp(4.0 * np.cos(2 * np.deg2rad(angle[:, None] - sc.PHI[None, :])))
    return target / target.sum(1, keepdims=True)


def quantize_levels(w, weight, sign):
    """Integer levels and the scale that maps them back to weights."""
    if weight == "sign":
        return (w > 0.5 * max(float(w.max()), 1e-12)).astype(np.int64) if sign == "exc" else np.sign(w).astype(np.int64), 1.0
    bits = int(weight[1:])
    top = 2 ** bits - 1 if sign == "exc" else 2 ** (bits - 1) - 1
    largest = max(float(np.abs(w).max()), 1e-12)
    return np.rint(w / largest * top).astype(np.int64), largest / top


def make_model(w, bias, gain, kind, weight, sign):
    if weight == "float":
        return {"W": w, "b": bias, "g": gain, "kind": kind, "levels": None, "scale": None}
    levels, scale = quantize_levels(w, weight, sign)
    return {"W": levels * scale, "b": bias, "g": gain, "kind": kind, "levels": levels, "scale": scale}


def post_quantize(model, x_fit, weight, sign):
    """Quantise after training; keep the mean output and the spread of the original logits."""
    raw = model["g"] * (x_fit @ model["W"]) if model["kind"] == "softmax" else x_fit @ model["W"]
    quantized = make_model(model["W"], model["b"], model["g"], model["kind"], weight, sign)
    drive = x_fit @ quantized["W"]
    gain = float(raw.std() / max(drive.std(), 1e-9)) if model["kind"] == "softmax" else 1.0
    quantized["g"] = gain
    quantized["b"] = model["b"] + (raw - gain * drive).mean(0)
    return quantized


def decode_drive(model, x):
    drive = x @ model["W"]
    if model["kind"] == "linear":
        return to_orientation((drive + model["b"]) @ PHASE)
    logits = model["g"] * drive + model["b"]
    return decode_posterior(logits)


def spike_thresholds(model, x_fit, m, q0):
    levels = np.array([q0 + (1.0 - q0) * j / m for j in range(m)])
    if model["levels"] is None:
        return np.quantile(x_fit @ model["W"], levels, axis=0)  # shape (m, channels)
    return np.ceil(np.quantile(x_fit @ model["levels"], levels, axis=0))  # integer units: drive is an integer sum


def spike_drive(model, x):
    return x @ model["W"] if model["levels"] is None else x @ model["levels"]


def spike_counts(model, x, thresholds):
    return (spike_drive(model, x)[:, :, None] >= thresholds.T[None, :, :]).sum(2)


def decode_spikes(model, x, thresholds):
    return to_orientation(spike_counts(model, x, thresholds) @ PHASE)


def train_torch(x_fit, t_fit, x_val, angle_val, weight, sign, lr, wd, seed, epochs=None):
    """Mini-batch Adam on soft labels, with straight-through quantisation when `weight` is not float."""
    torch = torch_module()
    torch.manual_seed(seed)
    device = torch_device(torch)
    x = torch.from_numpy(np.asarray(x_fit, dtype=np.float32)).to(device)
    target = torch.from_numpy(np.asarray(t_fit, dtype=np.float32)).to(device)
    W = torch.nn.Parameter((0.01 * torch.randn(x.shape[1], N)).to(device))  # drawn on the CPU, so the start does not depend on the device
    b = torch.nn.Parameter(torch.zeros(N, device=device))
    g = torch.nn.Parameter(torch.tensor(1.0 if weight == "float" else 0.1, device=device))
    optimizer = torch.optim.Adam([{"params": [W], "weight_decay": wd}, {"params": [b, g], "weight_decay": 0.0}], lr=lr)
    if x_val is not None:
        x_v = torch.from_numpy(np.asarray(x_val, dtype=np.float32)).to(device)

    def effective():
        return ste_quantize(torch, W, weight, sign)

    generator = torch.Generator().manual_seed(seed)
    best = (np.inf, 0, None)
    for epoch in range(1, (epochs if epochs is not None else MAX_EPOCHS) + 1):
        for batch in torch.randperm(len(x), generator=generator).to(device).split(BATCH):
            optimizer.zero_grad()
            logits = g * (x[batch] @ effective()) + b
            loss = -(target[batch] * torch.log_softmax(logits, 1)).sum(1).mean()
            loss.backward()
            optimizer.step()
            if sign == "exc":
                with torch.no_grad():
                    W.clamp_(min=0.0)
        if x_val is not None:
            with torch.no_grad():
                logits = (g * (x_v @ effective()) + b).cpu().numpy()
            error = float(sc.circular_error(angle_val, decode_posterior(logits)).mean())
            if error < best[0]:
                best = (error, epoch, (W.detach().cpu().numpy().copy(), b.detach().cpu().numpy().copy(), float(g.detach())))
            if epoch - best[1] >= PATIENCE:
                break
    if x_val is None:
        best = (None, epochs, (W.detach().cpu().numpy().copy(), b.detach().cpu().numpy().copy(), float(g.detach())))
    w, bias, gain = best[2]
    return make_model(w.astype(float), bias.astype(float), gain, "softmax", weight, sign), best[1], best[0]


def train_delta(x_fit, t_fit, x_val, angle_val, sign, eta, seed, epochs=None):
    """Delta rule: each weight changes with its presynaptic activity and its own output error."""
    rng = np.random.default_rng(seed)
    w, bias = np.zeros((x_fit.shape[1], N)), np.zeros(N)
    best = (np.inf, 0, None)
    for epoch in range(1, (epochs if epochs is not None else DELTA_EPOCHS) + 1):
        for i in rng.permutation(len(x_fit)):
            row = x_fit[i]
            error = t_fit[i] - (row @ w + bias)
            w += eta * row[:, None] * error[None, :]
            bias += eta * error
            if sign == "exc":
                np.clip(w, 0.0, None, out=w)
        if x_val is not None:
            value = float(sc.circular_error(angle_val, to_orientation((x_val @ w + bias) @ PHASE)).mean())
            if value < best[0]:
                best = (value, epoch, (w.copy(), bias.copy()))
    if x_val is None:
        best = (None, epochs, (w.copy(), bias.copy()))
    return {"W": best[2][0], "b": best[2][1], "g": 1.0, "kind": "linear", "levels": None, "scale": None}, best[1], best[0]


def train_three_factor(x_fit, angle, seed, epochs=T3F_EPOCHS):
    """Repo three-factor rule on the engine; the weights it ends with are read back as a float matrix."""
    from biointegrator.bench.trainer import Trainer, TrainerConfig
    from biointegrator.plasticity import ThreeFactorRule

    binary = np.asarray(x_fit, dtype=int)
    rng = np.random.default_rng(seed)
    initial = rng.uniform(0.3, 0.6, (binary.shape[1], N)).round(2)
    thresholds = np.maximum(np.quantile(binary @ initial, T3F_QUANTILE, axis=0), 0.1)
    network = sc.Network(seed=seed, name="t3f")
    inputs = network.add_neurons(binary.shape[1], 0, sc.Role.INPUT, threshold=0.5, label_prefix="In")
    outputs = [network.add_neuron(1, sc.Role.OUTPUT, threshold=float(t)) for t in thresholds]
    for pre in range(binary.shape[1]):
        for post in range(N):
            network.connect(inputs[pre], outputs[post], float(initial[pre, post]), delay=1)
    labels = channel_labels(angle)
    patterns = [(tuple(int(v) for v in row), tuple(int(int(label) == c) for c in range(N))) for row, label in zip(binary, labels)]
    task = sc.Task(name="t3f", n_inputs=binary.shape[1], n_outputs=N, patterns=patterns, ticks=2, readout_ticks=1)
    Trainer(task, ThreeFactorRule(eta=T3F_ETA, graded=T3F_GRADED), None, config=TrainerConfig(epochs=epochs, ticks=2, readout_ticks=1, stop_when_converged=False, lock_on_convergence=False, credit_hops=1), seed=seed, network=network).run()
    id_in = {n.id: i for i, n in enumerate(inputs)}
    id_out = {n.id: c for c, n in enumerate(outputs)}
    weights = np.zeros((binary.shape[1], N))
    for synapse in network.synapses.values():
        weights[id_in[synapse.pre], id_out[synapse.post]] = synapse.weight
    return {"W": weights, "b": np.zeros(N), "g": 1.0, "kind": "linear", "levels": None, "scale": None}


def split_encode(tag, seed, encoding, all_train):
    """0/1 encoded lines. Scaler and level thresholds come from the fit rows only."""
    assert encoding.startswith("therm"), encoding
    data, theta = ca.session_subset(tag, seed, K)
    n_train = len(theta) // 2
    n_fit = n_train if all_train else int(n_train * 0.8)
    mu, sd = sc.fit_scaler(data[:n_fit])
    z = (data - mu) / sd
    levels = encoding_thresholds(encoding, z[:n_fit])
    x = apply_levels(encoding, z, levels)[0]
    return x, theta, n_train, n_fit


def score_readouts(scores, epochs, key, model, x_fit, x_val, angle_val, best_epoch):
    """Validation MAE for the drive readout and every spike readout of one trained model."""
    epochs[key] = best_epoch
    scores[(*key, "drive", 0, 0.0)] = float(sc.circular_error(angle_val, decode_drive(model, x_val)).mean())
    for m in MS3:
        for q0 in Q0S:
            scores[(*key, "spike", m, q0)] = float(sc.circular_error(angle_val, decode_spikes(model, x_val, spike_thresholds(model, x_fit, m, q0))).mean())


def phase1_job(job):
    x, theta, n_train, n_fit = split_encode(job["tag"], job["seed"], job["encoding"], all_train=False)
    x_fit, x_val, a_fit, a_val = x[:n_fit], x[n_fit:n_train], theta[:n_fit], theta[n_fit:n_train]
    seed = job["seed"]
    scores, epochs = {}, {}
    for sign in SIGNS3:
        for hp in TORCH_HPS:
            base, epoch, _ = train_torch(x_fit, soft_targets(a_fit, hp[2]), x_val, a_val, "float", sign, hp[0], hp[1], seed)
            score_readouts(scores, epochs, ("T-LR", "float", sign, hp), base, x_fit, x_val, a_val, epoch)
            for weight in QUANTIZED:
                score_readouts(scores, epochs, ("T-post", weight, sign, hp), post_quantize(base, x_fit, weight, sign), x_fit, x_val, a_val, epoch)
                model, qat_epoch, _ = train_torch(x_fit, soft_targets(a_fit, hp[2]), x_val, a_val, weight, sign, hp[0], hp[1], seed)
                score_readouts(scores, epochs, ("T-QAT", weight, sign, hp), model, x_fit, x_val, a_val, qat_epoch)
        for eta in DELTA_ETAS:
            base, epoch, _ = train_delta(x_fit, soft_targets(a_fit, "hard"), x_val, a_val, sign, eta, seed)
            score_readouts(scores, epochs, ("T-delta", "float", sign, (eta,)), base, x_fit, x_val, a_val, epoch)
            for weight in QUANTIZED:
                score_readouts(scores, epochs, ("T-delta", weight, sign, (eta,)), post_quantize(base, x_fit, weight, sign), x_fit, x_val, a_val, epoch)
    if job["t3f"]:
        base = train_three_factor(x_fit, a_fit, seed)
        for weight in ("float", *QUANTIZED):
            model = base if weight == "float" else post_quantize(base, x_fit, weight, "exc")
            score_readouts(scores, epochs, ("T-3f", weight, "exc", ("preset",)), model, x_fit, x_val, a_val, T3F_EPOCHS)
    return job | {"scores": scores, "epochs": epochs}


def engine_spikes(x, levels, thresholds_int, seed=0):
    """Spike counts of the M-per-channel output neurons on the engine; returns per-row counts per channel."""
    m = thresholds_int.shape[0]
    binary = np.asarray(x, dtype=int)
    offset = max(0, int(np.ceil(1.0 - float(thresholds_int.min()))))
    network = sc.Network(seed=seed, name="threshold_limit_spike")
    inputs = network.add_neurons(binary.shape[1] + 1, 0, sc.Role.INPUT, threshold=0.5, label_prefix="In")
    outputs = [[network.add_neuron(1, sc.Role.OUTPUT, threshold=float(thresholds_int[j, c] + offset)) for j in range(m)] for c in range(N)]
    for c in range(N):
        for output in outputs[c]:
            if offset:
                network.connect(inputs[-1], output, float(offset), delay=1, sign=1, plastic=False)
            for pre in np.nonzero(levels[:, c])[0]:
                value = int(levels[pre, c])
                network.connect(inputs[int(pre)], output, float(abs(value)), delay=1, sign=1 if value > 0 else -1, plastic=False)
    patterns = [(tuple(int(v) for v in row) + (1,), (0,) * (N * m)) for row in binary]
    task = sc.Task(name="threshold_limit_spike", n_inputs=binary.shape[1] + 1, n_outputs=N * m, patterns=patterns, ticks=sc.TICKS, readout_ticks=1)
    counts = np.zeros((len(binary), N), dtype=int)
    for index in range(len(binary)):
        fired = sc.run_trial(network, task, index, ticks=sc.TICKS, readout_ticks=1).window_spike_counts
        counts[index] = [sum(fired[o.id] for o in outputs[c]) for c in range(N)]
    return counts


def final_job(job):
    """Refit on the whole training half with the chosen settings; test once; engine-check the F2 model."""
    x, theta, n_train, _ = split_encode(job["tag"], job["seed"], job["encoding"], all_train=True)
    x_fit, x_test, a_fit, a_test = x[:n_train], x[n_train:], theta[:n_train], theta[n_train:]
    seed, cache, rows = job["seed"], {}, []

    def base_model(key, fit):
        if key not in cache:
            cache[key] = fit()
        return cache[key]

    def trained(method, weight, sign, hp, epoch):
        key = (method, weight, sign, hp, epoch)
        if key in cache:
            return cache[key]
        if method == "T-3f":
            model = base_model(("3f",), lambda: train_three_factor(x_fit, a_fit, seed))
            model = model if weight == "float" else post_quantize(model, x_fit, weight, "exc")
        elif method == "T-delta":
            model = base_model(("delta", sign, hp, epoch), lambda: train_delta(x_fit, soft_targets(a_fit, "hard"), None, None, sign, hp[0], seed, epochs=epoch)[0])
            model = model if weight == "float" else post_quantize(model, x_fit, weight, sign)
        elif method == "T-post":
            model = post_quantize(base_model(("lr", sign, hp, epoch), lambda: train_torch(x_fit, soft_targets(a_fit, hp[2]), None, None, "float", sign, hp[0], hp[1], seed, epochs=epoch)[0]), x_fit, weight, sign)
        else:
            model = train_torch(x_fit, soft_targets(a_fit, hp[2]), None, None, weight, sign, hp[0], hp[1], seed, epochs=epoch)[0]
        cache[key] = model
        return model

    for entry in job["entries"]:
        model = trained(entry["method"], entry["weight"], entry["sign"], tuple(entry["hp"]), entry["epochs_by_seed"][str(seed)])
        if entry["readout"] == "drive":
            test, train = decode_drive(model, x_test), decode_drive(model, x_fit)
        else:
            thresholds = spike_thresholds(model, x_fit, entry["m"], entry["q0"])
            test, train = decode_spikes(model, x_test, thresholds), decode_spikes(model, x_fit, thresholds)
            if entry.get("engine"):
                engine_counts = engine_spikes(x_test, model["levels"], thresholds, seed)
                assert np.array_equal(engine_counts, spike_counts(model, x_test, thresholds)), (job["tag"], seed, entry)
                assert np.allclose(decode_spikes(model, x_test, thresholds), to_orientation(engine_counts @ PHASE)), "engine decode"
        rows.append({"tag": job["tag"], "seed": seed, "method": entry["method"], "weight": entry["weight"], "sign": entry["sign"], "readout": entry["readout"], "m": entry["m"], "q0": entry["q0"], "hp": str(entry["hp"]), "epochs": entry["epochs_by_seed"][str(seed)],
                     "test_mae_deg": float(sc.circular_error(a_test, test).mean()), "train_mae_deg": float(sc.circular_error(a_fit, train).mean()), "val_mae_deg": entry["val_mae"], "engine_checked": bool(entry.get("engine"))})
    return rows


def plot_waterfall(steps, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    previous = None
    for position, step in enumerate(steps):
        value = step["mae"]
        if previous is None:
            ax.bar(position, value, color="#2a78d6", width=0.62)
        else:
            ax.bar(position, abs(value - previous), bottom=min(value, previous), color="#eb6834" if value > previous else "#1baf7a", width=0.62)
            ax.plot([position - 1 + 0.31, position - 0.31], [previous, previous], color=muted, lw=0.8)
        delta = "" if previous is None else f"\n{value - previous:+.2f}°"
        ax.annotate(f"{value:.2f}°{delta}", (position, max(value, previous or value)), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, color=ink)
        previous = value
    ax.set_xticks(range(len(steps)), [s["label"] for s in steps], fontsize=8)
    ax.set_ylabel("Single-trial test MAE (degrees; mean of 5 animals, k=128)", color=ink)
    ax.set_title("Each step adds one constraint (orange: error rises; green: error falls)", fontsize=11, color=ink)
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "waterfall.png")
    plt.close(fig)


def stage3(args):
    prepared = ca.prepare_stringer(args.data_dir)
    selected = json.loads((HERE / "result_stage2.json").read_text(encoding="utf-8"))["selected_encoding_for_stage3"]
    jobs = [{"tag": t, "seed": s, "encoding": selected[t], "t3f": True} for t in TAGS for s in SEEDS3]
    phase1 = run_pool(phase1_job, jobs, prepared, args.workers, "phase1")
    pooled, epochs_by = {}, {}
    for row in phase1:
        for key, value in row["scores"].items():
            pooled.setdefault((row["tag"], *key), []).append(value)
        for key, value in row["epochs"].items():
            epochs_by.setdefault((row["tag"], *key), {})[str(row["seed"])] = value
    assert all(len(v) == len(SEEDS3) for v in pooled.values())
    best = {}
    for (tag, method, weight, sign, hp, readout, m, q0), values in pooled.items():
        slot = (tag, method, weight, sign, readout, m)
        rank = (float(np.mean(values)), str(hp), q0)
        if slot not in best or rank < best[slot]["rank"]:
            best[slot] = {"rank": rank, "hp": hp, "q0": q0}
    entries = {t: [] for t in TAGS}
    for (tag, method, weight, sign, readout, m), item in sorted(best.items(), key=lambda kv: str(kv[0])):
        entries[tag].append({"method": method, "weight": weight, "sign": sign, "readout": readout, "m": m, "hp": list(item["hp"]), "q0": item["q0"], "val_mae": item["rank"][0], "epochs_by_seed": epochs_by[tag, method, weight, sign, item["hp"]]})
    representative = {}
    for tag in TAGS:
        candidates = [e for e in entries[tag] if e["readout"] == "spike" and e["weight"] in F2_WEIGHTS and e["method"] in ("T-QAT", "T-post", "T-delta", "T-3f")]
        chosen = min(candidates, key=lambda e: (e["val_mae"], e["method"], e["weight"], e["sign"], e["m"]))
        chosen["engine"] = True
        representative[tag] = {k: chosen[k] for k in ("method", "weight", "sign", "m", "q0", "hp", "val_mae")}
    print("F2 representatives", representative, flush=True)
    rows = [row for batch in run_pool(final_job, [{"tag": t, "seed": s, "encoding": selected[t], "entries": entries[t]} for t in TAGS for s in SEEDS3], prepared, args.workers, "final") for row in batch]
    print("F2 representatives: engine spikes == hard-threshold forward on every test row and seed", flush=True)
    with (HERE / "result_stage3.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (HERE / "result_stage1.csv").open(encoding="utf-8") as handle:
        stage1 = list(csv.DictReader(handle))

    def base(tag, method):
        return float(np.mean([float(r["test_mae_deg"]) for r in stage1 if (r["tag"], r["method"]) == (tag, method)]))

    def animal(tag, method, weight, sign, readout, m, field="test_mae_deg"):
        picked = [r[field] for r in rows if (r["tag"], r["method"], r["weight"], r["sign"], r["readout"], r["m"]) == (tag, method, weight, sign, readout, m)]
        assert len(picked) == len(SEEDS3), (tag, method, weight, sign, readout, m)
        return float(np.mean(picked))

    def best_m(tag, method, weight, sign):
        return min(MS3, key=lambda m: next(e["val_mae"] for e in entries[tag] if (e["method"], e["weight"], e["sign"], e["readout"], e["m"]) == (method, weight, sign, "spike", m)))

    grid_summary = []
    for key in sorted({(r["method"], r["weight"], r["sign"], r["readout"], r["m"]) for r in rows}):
        test = np.array([animal(t, *key) for t in PRIMARY])
        grid_summary.append({"method": key[0], "weight": key[1], "sign": key[2], "readout": key[3], "m": key[4], "test_mean": float(test.mean()), "test_std_animals": float(test.std(ddof=1)), "train_mean": float(np.mean([animal(t, *key, "train_mae_deg") for t in PRIMARY])),
                             "val_mean": float(np.mean([next(e["val_mae"] for e in entries[t] if (e["method"], e["weight"], e["sign"], e["readout"], e["m"]) == key) for t in PRIMARY])), "by_animal_test": {t: animal(t, *key) for t in TAGS}})
    rep_test = np.array([animal(t, representative[t]["method"], representative[t]["weight"], representative[t]["sign"], "spike", representative[t]["m"]) for t in PRIMARY])
    rep_train = np.array([animal(t, representative[t]["method"], representative[t]["weight"], representative[t]["sign"], "spike", representative[t]["m"], "train_mae_deg") for t in PRIMARY])
    r_series, rb_series = np.array([base(t, "R") for t in PRIMARY]), np.array([base(t, "Rb") for t in PRIMARY])
    provisional = {l: ca.margin_test(rep_test - s, 1.0) | {"F2_mae": float(rep_test.mean()), "L_mae": float(s.mean())} for l, s in (("R", r_series), ("Rb", rb_series))}

    def step_series(spec):
        if spec[0] == "base":
            return np.array([base(t, spec[1]) for t in PRIMARY])
        method, weight, sign, readout = spec
        return np.array([animal(t, method, weight, sign, readout, 0 if readout == "drive" else best_m(t, method, weight, sign)) for t in PRIMARY])

    chain = [("R", ("base", "R")), ("Rb", ("base", "Rb")), ("T-LR float\n(therm8)", ("T-LR", "float", "free", "drive")), ("T-QAT\n8-bit", ("T-QAT", "q8", "free", "drive")), ("T-QAT\n4-bit", ("T-QAT", "q4", "free", "drive")),
             ("T-QAT\n±1", ("T-QAT", "sign", "free", "drive")), ("±1\nexc only", ("T-QAT", "sign", "exc", "drive")), ("spike\nreadout", ("T-QAT", "sign", "exc", "spike"))]
    steps, previous = [], None
    for label, spec in chain:
        values = step_series(spec)
        steps.append({"label": label, "spec": list(spec), "mae": float(values.mean()), "by_animal": dict(zip(PRIMARY, values.tolist())), "increment_ci": None if previous is None else ca.margin_test(values - previous, 0.0)})
        previous = values
    payload = {"stage": 3, "k": K, "note": "Holm verdicts wait for stage 4; provisional comparisons are unadjusted", "encoding": selected, "F2_representative": representative, "F2_representative_train_mean": float(rep_train.mean()), "F2_provisional_margin_1": provisional, "waterfall": steps, "grid_summary": grid_summary, "per_seed": rows}
    (HERE / "result_stage3.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_waterfall(steps, HERE)
    print("done", flush=True)


WIDTHS4, WEIGHTS4 = (64, 256, 1024), ("float", "q4")
BETA4, SIGMA4, ENGINE_ROWS4, ENGINE_WORKERS4 = 5.0, 0.05, 256, 4


def hidden_model(w_in, theta, w_out, bias, gain, weight):
    if weight == "float":
        inner = {"W": w_in, "levels": None, "theta": theta}
    else:
        levels, scale = quantize_levels(w_in, weight, "free")
        inner = {"W": levels * scale, "levels": levels, "theta": np.ceil(theta / scale)}  # integer drive d: d*scale >= theta iff d >= ceil(theta/scale)
    return {"in": inner, "out": make_model(w_out, bias, gain, "softmax", weight, "free")}


def hidden_forward(model, x):
    """Hard-threshold hidden layer; every later readout works on these 0/1 spikes."""
    inner = model["in"]
    return (np.asarray(x, dtype=float) @ np.asarray(inner["W"] if inner["levels"] is None else inner["levels"], dtype=float) >= inner["theta"]).astype(float)  # floats reach BLAS; small integers stay exact


def train_hidden(x_fit, t_fit, x_val, angle_val, width, weight, lr, wd, seed, epochs=None):
    """One hidden layer of hard-threshold units, trained through a sigmoid surrogate derivative."""
    torch = torch_module()
    torch.manual_seed(seed)
    device = torch_device(torch)
    x = torch.from_numpy(np.asarray(x_fit, dtype=np.float32)).to(device)
    target = torch.from_numpy(np.asarray(t_fit, dtype=np.float32)).to(device)
    W1 = torch.nn.Parameter((SIGMA4 * torch.randn(x.shape[1], width)).to(device))
    theta = torch.nn.Parameter(torch.zeros(width, device=device))
    W2 = torch.nn.Parameter((0.01 * torch.randn(width, N)).to(device))
    b = torch.nn.Parameter(torch.zeros(N, device=device))
    g = torch.nn.Parameter(torch.tensor(1.0 if weight == "float" else 0.1, device=device))
    optimizer = torch.optim.Adam([{"params": [W1, W2], "weight_decay": wd}, {"params": [theta, b, g], "weight_decay": 0.0}], lr=lr)
    x_v = None if x_val is None else torch.from_numpy(np.asarray(x_val, dtype=np.float32)).to(device)

    def logits(rows, surrogate):
        drive = rows @ ste_quantize(torch, W1, weight, "free") - theta
        hard = (drive >= 0).float()
        if surrogate:
            soft = torch.sigmoid(BETA4 * drive)
            hard = soft + (hard - soft).detach()
        return g * (hard @ ste_quantize(torch, W2, weight, "free")) + b

    def snapshot():
        return tuple(p.detach().cpu().numpy().copy() for p in (W1, theta, W2, b)) + (float(g.detach()),)

    generator = torch.Generator().manual_seed(seed)
    best = (np.inf, 0, None)
    for epoch in range(1, (epochs if epochs is not None else MAX_EPOCHS) + 1):
        for batch in torch.randperm(len(x), generator=generator).to(device).split(BATCH):
            optimizer.zero_grad()
            loss = -(target[batch] * torch.log_softmax(logits(x[batch], True), 1)).sum(1).mean()
            loss.backward()
            optimizer.step()
        if x_v is not None:
            with torch.no_grad():
                error = float(sc.circular_error(angle_val, decode_posterior(logits(x_v, False).cpu().numpy())).mean())
            if error < best[0]:
                best = (error, epoch, snapshot())
            if epoch - best[1] >= PATIENCE:
                break
    if x_v is None:
        best = (None, epochs, snapshot())
    w_in, thresholds, w_out, bias, gain = best[2]
    return hidden_model(w_in.astype(float), thresholds.astype(float), w_out.astype(float), bias.astype(float), gain, weight), best[1], best[0]


def engine_hidden(x, model, thresholds, seed=0):
    """Output spike counts per channel of the two-layer network on the engine."""
    m = thresholds.shape[0]
    binary = np.asarray(x, dtype=int)
    inner, out = model["in"], model["out"]
    w_in = inner["W"] if inner["levels"] is None else inner["levels"]
    w_out = out["W"] if out["levels"] is None else out["levels"]
    lift_in = max(0, int(np.ceil(1.0 - float(inner["theta"].min()))))
    lift_out = max(0, int(np.ceil(1.0 - float(thresholds.min()))))
    network = sc.Network(seed=seed, name="threshold_limit_hidden")
    inputs = network.add_neurons(binary.shape[1] + 1, 0, sc.Role.INPUT, threshold=0.5, label_prefix="In")
    relay = network.add_neuron(1, sc.Role.HIDDEN, threshold=0.5, label="relay")  # keeps the lift on the same tick as the hidden spikes
    network.connect(inputs[-1], relay, 1.0, delay=1, sign=1, plastic=False)
    hidden = [network.add_neuron(1, sc.Role.HIDDEN, threshold=float(t + lift_in)) for t in inner["theta"]]
    outputs = [[network.add_neuron(2, sc.Role.OUTPUT, threshold=float(thresholds[j, c] + lift_out)) for j in range(m)] for c in range(N)]
    # allow_duplicate skips connect()'s linear scan; each pair is wired once by construction
    for unit, neuron in enumerate(hidden):
        if lift_in:
            network.connect(inputs[-1], neuron, float(lift_in), delay=1, sign=1, plastic=False, allow_duplicate=True)
        for pre in np.nonzero(w_in[:, unit])[0]:
            value = float(w_in[pre, unit])
            network.connect(inputs[int(pre)], neuron, abs(value), delay=1, sign=1 if value > 0 else -1, plastic=False, allow_duplicate=True)
    for c in range(N):
        for output in outputs[c]:
            if lift_out:
                network.connect(relay, output, float(lift_out), delay=1, sign=1, plastic=False, allow_duplicate=True)
            for pre in np.nonzero(w_out[:, c])[0]:
                value = float(w_out[pre, c])
                network.connect(hidden[int(pre)], output, abs(value), delay=1, sign=1 if value > 0 else -1, plastic=False, allow_duplicate=True)
    patterns = [(tuple(int(v) for v in row) + (1,), (0,) * (N * m)) for row in binary]
    task = sc.Task(name="threshold_limit_hidden", n_inputs=binary.shape[1] + 1, n_outputs=N * m, patterns=patterns, ticks=3, readout_ticks=1)
    counts = np.zeros((len(binary), N), dtype=int)
    for index in range(len(binary)):
        fired = sc.run_trial(network, task, index, ticks=3, readout_ticks=1).window_spike_counts
        counts[index] = [sum(fired[o.id] for o in outputs[c]) for c in range(N)]
    return counts


def phase1_job4(job):
    x, theta, n_train, n_fit = split_encode(job["tag"], job["seed"], job["encoding"], all_train=False)
    x_fit, x_val, a_fit, a_val = x[:n_fit], x[n_fit:n_train], theta[:n_fit], theta[n_fit:n_train]
    seed, scores, epochs = job["seed"], {}, {}
    for weight in WEIGHTS4:
        for width in WIDTHS4:
            for hp in TORCH_HPS:
                model, epoch, _ = train_hidden(x_fit, soft_targets(a_fit, hp[2]), x_val, a_val, width, weight, hp[0], hp[1], seed)
                score_readouts(scores, epochs, (weight, width, hp), model["out"], hidden_forward(model, x_fit), hidden_forward(model, x_val), a_val, epoch)
    return job | {"scores": scores, "epochs": epochs}


def final_job4(job):
    """Refit on the whole training half, test once, and hand the engine-checked models to the engine pool."""
    x, theta, n_train, _ = split_encode(job["tag"], job["seed"], job["encoding"], all_train=True)
    x_fit, x_test, a_fit, a_test = x[:n_train], x[n_train:], theta[:n_train], theta[n_train:]
    seed, cache, rows, checks = job["seed"], {}, [], []
    for entry in job["entries"]:
        hp, weight, width, epoch = tuple(entry["hp"]), entry["weight"], entry["width"], entry["epochs_by_seed"][str(seed)]
        key = (weight, width, hp, epoch)
        if key not in cache:
            model = train_hidden(x_fit, soft_targets(a_fit, hp[2]), None, None, width, weight, hp[0], hp[1], seed, epochs=epoch)[0]
            cache[key] = {"model": model, "h_fit": hidden_forward(model, x_fit), "h_test": hidden_forward(model, x_test)}
        model, h_fit, h_test = cache[key]["model"], cache[key]["h_fit"], cache[key]["h_test"]
        drive_test = float(sc.circular_error(a_test, decode_drive(model["out"], h_test)).mean())
        if entry["readout"] == "drive":
            test, train = decode_drive(model["out"], h_test), decode_drive(model["out"], h_fit)
        else:
            thresholds = spike_thresholds(model["out"], h_fit, entry["m"], entry["q0"])
            test, train = decode_spikes(model["out"], h_test, thresholds), decode_spikes(model["out"], h_fit, thresholds)
            scope = entry.get("engine")
            if scope == "full" or (scope == "sample" and seed == 0):
                checks.append({"tag": job["tag"], "seed": seed, "encoding": job["encoding"], "model": model, "thresholds": thresholds, "rows": None if scope == "full" else ENGINE_ROWS4})
        rows.append({"tag": job["tag"], "seed": seed, "weight": weight, "width": width, "readout": entry["readout"], "m": entry["m"], "q0": entry["q0"], "hp": str(entry["hp"]), "epochs": epoch,
                     "test_mae_deg": float(sc.circular_error(a_test, test).mean()), "train_mae_deg": float(sc.circular_error(a_fit, train).mean()), "val_mae_deg": entry["val_mae"], "drive_test_mae_deg": drive_test, "engine": entry.get("engine", "")})
    return {"rows": rows, "checks": checks}


def engine_job4(job):
    x, _, n_train, _ = split_encode(job["tag"], job["seed"], job["encoding"], all_train=True)
    subset = x[n_train:] if job["rows"] is None else x[n_train:][:job["rows"]]
    engine = engine_hidden(subset, job["model"], job["thresholds"], job["seed"])
    expected = spike_counts(job["model"]["out"], hidden_forward(job["model"], subset), job["thresholds"])
    assert np.array_equal(engine, expected), (job["tag"], job["seed"], int((engine != expected).sum()))
    return len(subset)


def plot_depth(series, refs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    style = {("float", "drive"): ("#2a78d6", "Float weights, drive"), ("float", "spike"): ("#eb6834", "Float weights, spike (engine-exact forward)"), ("q4", "drive"): ("#1baf7a", "4-bit weights, drive"), ("q4", "spike"): ("#eda100", "4-bit weights, spike (engine-exact forward)")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=160, sharey=True)
    for ax, field, title in zip(axes, ("test", "train"), ("Test MAE", "Train MAE")):
        for key, (color, label) in style.items():
            ax.plot(range(len(WIDTHS4)), [series[key[0], key[1], w][field] for w in WIDTHS4], color=color, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=1.5, label=label)
        for name, value in refs[field].items():
            ax.axhline(value, color=muted, lw=0.9, ls="--")
            ax.annotate(f"{name} {value:.2f}°", (len(WIDTHS4) - 0.55, value), xytext=(0, -2 if name == "F2" else 2), textcoords="offset points", va="top" if name == "F2" else "bottom", ha="right", fontsize=8, color=muted)  # R and F2 nearly coincide
        ax.set_xticks(range(len(WIDTHS4)), WIDTHS4)
        ax.set_xlim(-0.25, len(WIDTHS4) - 0.5)
        ax.set_xlabel("Hidden-layer width", color=ink)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Circular MAE (degrees; mean of 5 animals, k=128)", color=ink)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "depth.png")
    plt.close(fig)


def stage4(args):
    prepared = ca.prepare_stringer(args.data_dir)
    selected = json.loads((HERE / "result_stage2.json").read_text(encoding="utf-8"))["selected_encoding_for_stage3"]
    torch = torch_module()
    device = torch_device(torch)
    print("training device", device, flush=True)
    phase1 = run_pool(phase1_job4, [{"tag": t, "seed": s, "encoding": selected[t]} for t in TAGS for s in SEEDS3], prepared, args.workers, "phase1")
    pooled, epochs_by = {}, {}
    for row in phase1:
        for key, value in row["scores"].items():
            pooled.setdefault((row["tag"], *key), []).append(value)
        for key, value in row["epochs"].items():
            epochs_by.setdefault((row["tag"], *key), {})[str(row["seed"])] = value
    assert all(len(v) == len(SEEDS3) for v in pooled.values())
    best = {}
    for (tag, weight, width, hp, readout, m, q0), values in pooled.items():
        rank = (float(np.mean(values)), str(hp), q0)
        slot = (tag, weight, width, readout, m)
        if slot not in best or rank < best[slot]["rank"]:
            best[slot] = {"rank": rank, "hp": hp, "q0": q0}
    entries = {t: [] for t in TAGS}
    for (tag, weight, width, readout, m), item in sorted(best.items(), key=lambda kv: str(kv[0])):
        entries[tag].append({"weight": weight, "width": width, "readout": readout, "m": m, "hp": list(item["hp"]), "q0": item["q0"], "val_mae": item["rank"][0], "epochs_by_seed": epochs_by[tag, weight, width, item["hp"]]})
    representative = {}
    for tag in TAGS:
        for weight in WEIGHTS4:
            for width in WIDTHS4:
                min((e for e in entries[tag] if (e["weight"], e["width"], e["readout"]) == (weight, width, "spike")), key=lambda e: (e["val_mae"], e["m"]))["engine"] = "sample"
        chosen = min((e for e in entries[tag] if e["readout"] == "spike" and e["weight"] == "q4"), key=lambda e: (e["val_mae"], e["width"], e["m"]))
        chosen["engine"] = "full"
        representative[tag] = {k: chosen[k] for k in ("weight", "width", "m", "q0", "hp", "val_mae")}
    print("F3 representatives", representative, flush=True)
    finals = run_pool(final_job4, [{"tag": t, "seed": s, "encoding": selected[t], "entries": entries[t]} for t in TAGS for s in SEEDS3], prepared, args.workers, "final")
    rows = [row for batch in finals for row in batch["rows"]]
    checks = sorted((c for batch in finals for c in batch["checks"]), key=lambda c: (c["tag"], c["seed"], c["model"]["in"]["theta"].size))
    checked = run_pool(engine_job4, checks, prepared, ENGINE_WORKERS4, "engine")
    print(f"engine spikes == hard-threshold forward on {len(checks)} models, {sum(checked)} test rows", flush=True)
    with (HERE / "result_stage4.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def animal(tag, weight, width, readout, m, field="test_mae_deg"):
        picked = [r[field] for r in rows if (r["tag"], r["weight"], r["width"], r["readout"], r["m"]) == (tag, weight, width, readout, m)]
        assert len(picked) == len(SEEDS3), (tag, weight, width, readout, m)
        return float(np.mean(picked))

    def best_m(tag, weight, width):
        return min(MS3, key=lambda m: next(e["val_mae"] for e in entries[tag] if (e["weight"], e["width"], e["readout"], e["m"]) == (weight, width, "spike", m)))

    grid_summary = []
    for key in sorted({(r["weight"], r["width"], r["readout"], r["m"]) for r in rows}):
        test = np.array([animal(t, *key) for t in PRIMARY])
        grid_summary.append({"weight": key[0], "width": key[1], "readout": key[2], "m": key[3], "test_mean": float(test.mean()), "test_std_animals": float(test.std(ddof=1)), "train_mean": float(np.mean([animal(t, *key, "train_mae_deg") for t in PRIMARY])), "drive_test_mean": float(np.mean([animal(t, *key, "drive_test_mae_deg") for t in PRIMARY])),
                             "val_mean": float(np.mean([next(e["val_mae"] for e in entries[t] if (e["weight"], e["width"], e["readout"], e["m"]) == key) for t in PRIMARY])), "by_animal_test": {t: animal(t, *key) for t in TAGS}})

    def series_for(weight, width, readout, field):
        return np.array([animal(t, weight, width, readout, 0 if readout == "drive" else best_m(t, weight, width), field) for t in PRIMARY])

    depth = {(w, rd, width): {"test": float(series_for(w, width, rd, "test_mae_deg").mean()), "train": float(series_for(w, width, rd, "train_mae_deg").mean())} for w in WEIGHTS4 for rd in ("drive", "spike") for width in WIDTHS4}
    transfer = [{"weight": w, "width": width, "spike_test": float(series_for(w, width, "spike", "test_mae_deg").mean()), "same_model_drive_test": float(series_for(w, width, "spike", "drive_test_mae_deg").mean()), "transfer_loss": ca.margin_test(series_for(w, width, "spike", "test_mae_deg") - series_for(w, width, "spike", "drive_test_mae_deg"), 0.0)} for w in WEIGHTS4 for width in WIDTHS4]

    stage1 = json.loads((HERE / "result_stage1.json").read_text(encoding="utf-8"))
    stage3 = json.loads((HERE / "result_stage3.json").read_text(encoding="utf-8"))
    by_method = {s["method"]: s for s in stage1["summary"]}
    linear = {name: np.array([by_method[name]["by_animal_test"][t] for t in PRIMARY]) for name in ("R", "Rb")}

    def stage3_rep(tag, field):
        e = stage3["F2_representative"][tag]
        return float(np.mean([r[field] for r in stage3["per_seed"] if (r["tag"], r["method"], r["weight"], r["sign"], r["readout"], r["m"]) == (tag, e["method"], e["weight"], e["sign"], "spike", e["m"])]))

    rep_row = lambda t, field: animal(t, representative[t]["weight"], representative[t]["width"], "spike", representative[t]["m"], field)
    families = {"F1": np.array([by_method[stage1["F1_representative"][t]]["by_animal_test"][t] for t in PRIMARY]), "F2": np.array([stage3_rep(t, "test_mae_deg") for t in PRIMARY]), "F3": np.array([rep_row(t, "test_mae_deg") for t in PRIMARY])}
    tests = [(f, l, ca.margin_test(families[f] - linear[l], 1.0)) for f in families for l in linear]
    adjusted = ca.holm([v["p"] for _, _, v in tests])
    verdict = lambda v, adj: "非劣" if adj < 0.05 and v["ci_high"] <= 1.0 else ("較差" if adj < 0.05 and v["ci_low"] > 1.0 else "未定")
    holm_table = [{"family": f, "linear": l, "F_mae": float(families[f].mean()), "L_mae": float(linear[l].mean()), **v, "p_holm": a, "verdict": verdict(v, a)} for (f, l, v), a in zip(tests, adjusted)]
    rb_train = float(by_method["Rb"]["train_mean"])
    capacity = {"Rb_train": rb_train, "best_train_by_width_spike_q4": {str(w): depth["q4", "spike", w]["train"] for w in WIDTHS4}, "F2_train": stage3["F2_representative_train_mean"], "F3_train": float(np.mean([rep_row(t, "train_mae_deg") for t in PRIMARY]))}
    refs = {"test": {"R": float(linear["R"].mean()), "Rb": float(linear["Rb"].mean()), "F2": float(families["F2"].mean())}, "train": {"Rb": rb_train, "F2": stage3["F2_representative_train_mean"]}}
    payload = {"stage": 4, "k": K, "device": device, "encoding": selected, "F3_representative": representative, "holm": holm_table, "capacity": capacity, "transfer": transfer, "depth": [{"weight": k[0], "readout": k[1], "width": k[2], **v} for k, v in depth.items()], "grid_summary": grid_summary, "engine_models": len(checks), "engine_rows": int(sum(checked)), "per_seed": rows}
    (HERE / "result_stage4.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_depth(depth, refs, HERE)
    print("done", flush=True)


CONDITIONS5 = (("half", K), ("nospont", K), ("k1024", 1024))
METHODS5 = ("C1", "C3", "NB-q4")
ORDER5 = ("R", "Rb", "C1", "C3", "NB-q4", "F2", "F3")
SPONT_PCS = 32


def remove_spont(z, u):
    return z - (z @ u) @ u.T


def prepare_nospont(root, prepared):
    for tag in TAGS:
        target = Path(prepared) / f"{tag}_nospont32.npy"
        if target.exists():
            continue
        raw = ca.load_restricted(Path(root) / f"gratings_static_{tag}" / f"gratings_static_{tag}.npy")
        u = np.asarray(raw["u_spont"][:, :SPONT_PCS], dtype=float)
        assert np.allclose(u.T @ u, np.eye(SPONT_PCS), atol=1e-4), tag
        assert np.all(raw["std_spont"] > 0), tag
        z = (np.asarray(raw["sresp"].T, dtype=float) - raw["mean_spont"]) / raw["std_spont"]
        np.save(target, remove_spont(z, u).astype(np.float32))
        print("prepared nospont", tag, flush=True)


def therm_encode(encoding, fit_rows, *others):
    """Scaler and level thresholds from `fit_rows` only."""
    mu, sd = sc.fit_scaler(fit_rows)
    levels = encoding_thresholds(encoding, (fit_rows - mu) / sd)
    return [apply_levels(encoding, (rows - mu) / sd, levels)[0] for rows in (fit_rows, *others)]


def tn_job(job):
    """F2 or F3 with its stage-3/4 settings: pick the epoch on the training rows, refit on all of them, test once."""
    train, test, angle, target = condition_split(job)
    config, seed, hp = job["config"], job["seed"], job["config"]["hp"]
    n_fit = int(len(angle) * 0.8)
    x_fit, x_val = therm_encode(job["encoding"], train[:n_fit], train[n_fit:])
    t_fit = soft_targets(angle[:n_fit], hp[2])

    def fit(x, t, x_v, a_v, epochs):
        if job["family"] == "F2":
            return train_torch(x, t, x_v, a_v, config["weight"], config["sign"], hp[0], hp[1], seed, epochs=epochs)
        return train_hidden(x, t, x_v, a_v, config["width"], config["weight"], hp[0], hp[1], seed, epochs=epochs)

    epoch = fit(x_fit, t_fit, x_val, angle[n_fit:], None)[1]
    x_all, x_test = therm_encode(job["encoding"], train, test)
    model = fit(x_all, soft_targets(angle, hp[2]), None, None, epoch)[0]
    if job["family"] == "F3":
        out, x_all, x_test = model["out"], hidden_forward(model, x_all), hidden_forward(model, x_test)
    else:
        out = model
    thresholds = spike_thresholds(out, x_all, config["m"], config["q0"])
    return {"tag": job["tag"], "seed": seed, "condition": job["cond"], "method": job["family"], "theta": "", "alpha": "", "epochs": epoch, "test_mae_deg": float(sc.circular_error(target, decode_spikes(out, x_test, thresholds)).mean()), "train_mae_deg": float(sc.circular_error(angle, decode_spikes(out, x_all, thresholds)).mean())}


def plot_train_test(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    label = {"NB-q4": "F1 (NB-q4)"}
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    for position, method in enumerate(ORDER5):
        full, half = summary["full", method], summary["half", method]
        ax.plot([position, position], [full["train"], full["test"]], color=muted, lw=1, zorder=1)
        ax.scatter(position, full["train"], s=70, color="#2a78d6", edgecolor="white", linewidth=1.5, zorder=3, label="Train MAE, full training" if position == 0 else None)
        ax.scatter(position, full["test"], s=70, color="#eb6834", edgecolor="white", linewidth=1.5, zorder=3, label="Test MAE, full training" if position == 0 else None)
        ax.scatter(position + 0.18, half["test"], s=70, marker="D", color="#1baf7a", edgecolor="white", linewidth=1.5, zorder=3, label="Test MAE, half the training trials" if position == 0 else None)
    ax.set_xticks(range(len(ORDER5)), [label.get(m, m) for m in ORDER5], color=ink)
    ax.set_ylabel("Circular MAE (degrees; mean of 5 animals, k=128)", color=ink)
    ax.set_title("Training error versus test error, and the cost of halving the training trials", fontsize=11, color=ink)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "train_vs_test.png")
    plt.close(fig)


def stage5(args):
    prepared = ca.prepare_stringer(args.data_dir)
    prepare_nospont(args.data_dir, prepared)
    stage2 = json.loads((HERE / "result_stage2.json").read_text(encoding="utf-8"))
    selected = stage2["selected_encoding_for_stage3"]
    stage1_payload = json.loads((HERE / "result_stage1.json").read_text(encoding="utf-8"))
    stage3 = json.loads((HERE / "result_stage3.json").read_text(encoding="utf-8"))
    stage4 = json.loads((HERE / "result_stage4.json").read_text(encoding="utf-8"))
    assert set(stage1_payload["F1_representative"].values()) == {"NB-q4"}
    rows = []
    for condition, k in CONDITIONS5:
        jobs = [{"tag": t, "seed": s, "cond": condition, "k": k, "methods": METHODS5, "engine": False} for t in TAGS for s in SEEDS]
        pooled = {}
        for row in run_pool(cv_job, jobs, prepared, args.workers, f"cv {condition}"):
            for (method, threshold, alpha), value in row["scores"].items():
                pooled.setdefault((row["tag"], K, method, threshold, alpha), []).append(value)
        means = {key: float(np.mean(values)) for key, values in pooled.items()}
        chosen = {t: {m: ca.pick_params(means, [t], K, m) for m in ("R", "Rb", *METHODS5)} for t in TAGS}
        for batch in run_pool(evaluate, [job | {"params": chosen[job["tag"]]} for job in jobs], prepared, args.workers, f"test {condition}"):
            rows.extend(row | {"condition": condition, "epochs": ""} for row in batch)
    configs = {"F2": stage3["F2_representative"], "F3": stage4["F3_representative"]}
    jobs = [{"tag": t, "seed": s, "cond": condition, "k": k, "family": family, "config": ({"sign": "free"} | configs[family][t]), "encoding": selected[t]} for condition, k in CONDITIONS5 for family in configs for t in TAGS for s in SEEDS3]
    rows.extend(run_pool(tn_job, jobs, prepared, min(args.workers, 4), "threshold networks"))
    rows = [{key: row.get(key, "") for key in ("tag", "seed", "condition", "method", "theta", "alpha", "epochs", "test_mae_deg", "train_mae_deg")} for row in rows]
    with (HERE / "result_stage5.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    per_animal = {}

    def add(condition, method, tag, field, values):
        per_animal[condition, method, tag, field] = float(np.mean(values))

    with (HERE / "result_stage1.csv").open(encoding="utf-8") as handle:
        stage1_rows = list(csv.DictReader(handle))
    for tag in TAGS:
        for method in ("R", "Rb", *METHODS5):
            picked = [r for r in stage1_rows if (r["tag"], r["method"]) == (tag, method)]
            assert len(picked) == len(SEEDS)
            for field in ("test_mae_deg", "train_mae_deg"):
                add("full", method, tag, field, [float(r[field]) for r in picked])
        e = stage3["F2_representative"][tag]
        picked = [r for r in stage3["per_seed"] if (r["tag"], r["method"], r["weight"], r["sign"], r["readout"], r["m"]) == (tag, e["method"], e["weight"], e["sign"], "spike", e["m"])]
        assert len(picked) == len(SEEDS3)
        for field in ("test_mae_deg", "train_mae_deg"):
            add("full", "F2", tag, field, [r[field] for r in picked])
        e = stage4["F3_representative"][tag]
        picked = [r for r in stage4["per_seed"] if (r["tag"], r["weight"], r["width"], r["readout"], r["m"]) == (tag, e["weight"], e["width"], "spike", e["m"])]
        assert len(picked) == len(SEEDS3)
        for field in ("test_mae_deg", "train_mae_deg"):
            add("full", "F3", tag, field, [r[field] for r in picked])
    for condition, _ in CONDITIONS5:
        for tag in TAGS:
            for method in ORDER5:
                picked = [r for r in rows if (r["condition"], r["tag"], r["method"]) == (condition, tag, method)]
                assert len(picked) == (len(SEEDS3) if method in ("F2", "F3") else len(SEEDS)), (condition, tag, method, len(picked))
                for field in ("test_mae_deg", "train_mae_deg"):
                    add(condition, method, tag, field, [float(r[field]) for r in picked])

    def series(condition, method, field="test_mae_deg"):
        return np.array([per_animal[condition, method, t, field] for t in PRIMARY])

    conditions = ("full", *[c for c, _ in CONDITIONS5])
    summary = [{"condition": c, "method": m, "test": float(series(c, m).mean()), "test_std_animals": float(series(c, m).std(ddof=1)), "train": float(series(c, m, "train_mae_deg").mean()), "by_animal_test": {t: per_animal[c, m, t, "test_mae_deg"] for t in TAGS}} for c in conditions for m in ORDER5]
    deltas = [{"condition": c, "method": m, "reference": ref, **ca.margin_test(series(c, m) - series(c, ref), 0.0)} for c in conditions for m in ORDER5 for ref in ("R", "Rb") if m != ref]
    changes = [{"from": "full", "to": c, "method": m, **ca.margin_test(series(c, m) - series("full", m), 0.0)} for c, _ in CONDITIONS5 for m in ORDER5]
    payload = {"stage": 5, "note": "descriptive only; no Holm, no verdict", "spont_pcs": SPONT_PCS, "summary": summary, "deltas": deltas, "changes_from_full": changes, "per_seed": rows}
    (HERE / "result_stage5.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_train_test({(s["condition"], s["method"]): s for s in summary}, HERE)
    print("done", flush=True)


def check_stage5(prepared):
    init_worker(prepared)
    rng = np.random.default_rng(0)
    u = np.linalg.qr(rng.normal(size=(50, 4)))[0]
    assert np.abs(remove_spont(rng.normal(size=(20, 50)), u) @ u).max() < 1e-12
    tag, seed = TAGS[1], 0
    full_train, full_test, full_angle, _ = condition_split({"tag": tag, "seed": seed})
    half_train, half_test, half_angle, _ = condition_split({"tag": tag, "seed": seed, "cond": "half"})
    data, theta = ca.session_subset(tag, seed, K)
    assert np.array_equal(full_train, data[:len(theta) // 2]) and len(half_train) == len(full_train) // 2 and np.array_equal(half_test, full_test) and np.array_equal(half_angle, full_angle[:len(half_angle)])
    assert condition_split({"tag": tag, "seed": seed, "cond": "k1024", "k": 1024})[0].shape[1] == 1024
    x, _, n_train, n_fit = split_encode(tag, seed, "therm8", all_train=False)
    encoded = therm_encode("therm8", full_train[:n_fit], full_train[n_fit:], full_test)
    assert np.array_equal(np.vstack(encoded), x) and n_train == len(full_train)
    print("stage 5 conditions, spontaneous-PC removal and encoding reproduce the earlier split OK", flush=True)


def check_stage4():
    rng = np.random.default_rng(1)
    angles = rng.uniform(0, 180, 400)
    tuning = np.cos(2 * np.deg2rad(angles[:, None] - np.linspace(0, 180, 40, endpoint=False)[None, :]))
    x = (tuning + rng.normal(0, 0.4, tuning.shape) > 0.3).astype(float)
    for weight in WEIGHTS4:
        model, epoch, value = train_hidden(x[:300], soft_targets(angles[:300], "vm"), x[300:], angles[300:], 32, weight, 0.01, 1e-4, 0)
        assert epoch >= 1 and value < 45.0, (weight, value)
        h_fit, h_test = hidden_forward(model, x[:300]), hidden_forward(model, x[300:])
        assert set(np.unique(h_test)) <= {0.0, 1.0}
        thresholds = spike_thresholds(model["out"], h_fit, 3, 0.7)
        if weight == "q4":
            assert np.abs(model["in"]["levels"]).max() == 7 and np.all(model["in"]["theta"] == np.rint(model["in"]["theta"])) and np.all(thresholds == np.rint(thresholds))
        model["in"]["theta"] = model["in"]["theta"].copy()
        model["in"]["theta"][0] = -3.0  # a unit that fires with no input must still match, through the lift line
        h_fit, h_test = hidden_forward(model, x[:300]), hidden_forward(model, x[300:])
        thresholds = spike_thresholds(model["out"], h_fit, 3, 0.7)
        assert model["in"]["theta"].min() <= 0 and h_test[:, 0].any()
        engine = engine_hidden(x[300:], model, thresholds)
        expected = spike_counts(model["out"], h_test, thresholds)
        assert np.array_equal(engine, expected), (weight, int((engine != expected).sum()))
    # surrogate must carry gradient to the input weights through the hard threshold
    torch = torch_module()
    w = torch.nn.Parameter(torch.tensor([[0.3], [-0.2]]))
    drive = torch.tensor([[1.0, 1.0]]) @ w - 0.05
    soft = torch.sigmoid(BETA4 * drive)
    (soft + ((drive >= 0).float() - soft).detach()).sum().backward()
    assert float(w.grad.abs().min()) > 0.0
    assert torch_device(torch) in ("cuda", "cpu")
    print("stage 4 surrogate training, integer thresholds and engine == hard-threshold forward (float and 4-bit, lifted thresholds) OK", flush=True)


def check_stage3():
    w = np.array([[-1.0, 0.5], [0.25, 1.0]])
    assert quantize_levels(w, "q2", "free")[0].tolist() == [[-1, 0], [0, 1]] or quantize_levels(w, "q2", "free")[0].tolist() == [[-1, 1], [0, 1]]
    assert quantize_levels(w, "sign", "free")[0].tolist() == [[-1, 1], [1, 1]]
    assert quantize_levels(np.abs(w), "sign", "exc")[0].tolist() == [[1, 0], [0, 1]]
    assert quantize_levels(np.abs(w), "q4", "exc")[0].max() == 15 and quantize_levels(w, "q4", "free")[0].max() == 7
    model = {"W": np.array([[1.0, 2.0], [3.0, 0.0]]), "b": np.zeros(2), "g": 1.0, "kind": "linear", "levels": None, "scale": None}
    target = soft_targets(np.array([0.0, 90.0]), "hard")
    assert target.argmax(1).tolist() == [0, 8] and abs(soft_targets(np.array([0.0]), "vm").sum() - 1.0) < 1e-12
    rng = np.random.default_rng(0)
    angles = rng.uniform(0, 180, 400)
    tuning = np.cos(2 * np.deg2rad(angles[:, None] - np.linspace(0, 180, 40, endpoint=False)[None, :]))
    x = (tuning + rng.normal(0, 0.4, tuning.shape) > 0.3).astype(float)
    trained, epoch, value = train_torch(x[:300], soft_targets(angles[:300], "vm"), x[300:], angles[300:], "float", "free", 0.01, 1e-4, 0)
    assert value < 25.0 and epoch >= 1, value
    quantized, _, q_value = train_torch(x[:300], soft_targets(angles[:300], "vm"), x[300:], angles[300:], "q4", "exc", 0.01, 1e-4, 0)
    assert np.all(quantized["levels"] >= 0) and quantized["levels"].max() <= 15 and q_value < 45.0, q_value
    delta, _, d_value = train_delta(x[:300], soft_targets(angles[:300], "hard"), x[300:], angles[300:], "free", 1e-3, 0)
    assert d_value < 30.0, d_value
    posted = post_quantize(trained, x[:300], "q4", "free")
    assert np.abs(posted["levels"]).max() == 7
    thresholds = spike_thresholds(posted, x[:300], 3, 0.7)
    assert thresholds.shape == (3, N) and np.all(np.diff(thresholds, axis=0) >= -1e-9)
    assert np.all(thresholds == np.rint(thresholds))
    engine_counts = engine_spikes(x[300:], posted["levels"], thresholds)
    numpy_counts = spike_counts(posted, x[300:], thresholds)
    assert np.array_equal(engine_counts, numpy_counts), (int((engine_counts != numpy_counts).sum()), engine_counts[:2].tolist(), numpy_counts[:2].tolist())
    print("stage 3 quantisation, targets, training, spike thresholds and engine == hard-threshold forward OK", flush=True)


def selfcheck(args):
    if args.torch_check:
        check_stage3()
        check_stage4()
    check_stage2()
    spikes = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    logit, bias = nb_parameters(spikes, np.array([0, 0, 1, 1]))
    assert abs(np.exp(logit[0, 0]) / (1 + np.exp(logit[0, 0])) - 3 / 4) < 1e-12 and abs(np.exp(logit[0, 1]) / (1 + np.exp(logit[0, 1])) - 1 / 4) < 1e-12
    for channel in range(N):
        one = np.full((1, N), -50.0)
        one[0, channel] = 0.0
        assert sc.circular_error(sc.PHI[channel], decode_posterior(one)[0]) < 1e-9
    angles = np.arange(0.0, 180.0, 3.0)
    tuned = (sc.circular_error(angles, 45.0) < 20).astype(int)[:, None]
    assert build("C1pm", tuned, angles)["weights"][0, 4] == 1 and build("C1pm", tuned, angles)["weights"][0, 12] == -1
    assert np.count_nonzero(build("C3", tuned, angles)["weights"]) == 3
    rng = np.random.default_rng(0)
    population = rng.integers(0, 2, (60, 40)) * (rng.random((60, 40)) < 0.5)
    population[:, :10] = (sc.circular_error(angles, 45.0) < 30).astype(int)[:, None]
    assert set(np.unique(build("C-osi", population, angles)["weights"])) <= {0, 1, 2, 3, 4} and build("C-osi", population, angles)["weights"].max() == 4
    quantized = build("NB-q4", population, angles)
    assert np.abs(quantized["weights"]).max() == 7
    full = build("NB", population, angles)
    assert np.allclose((population @ quantized["weights"] * quantized["scale"] + quantized["bias"]).mean(0), (population @ full["logit"] + full["bias"]).mean(0))
    wires = sc.wiring(population, angles, 1)
    weights = build("C1", population, angles)["weights"]
    raw = population @ weights
    assert np.array_equal(raw, sc.numpy_drive(population, wires)) and np.allclose(decode_weighted(raw, weights), sc.decode(raw, wires)[0])
    for method in ("C1pm", "C-osi", "NB-q4"):
        model = build(method, population, angles)
        assert np.array_equal(engine_weighted(population, model["weights"]), population @ model["weights"]), method
    assert apply_model(build("LDA", population, angles), population).shape == (60,)
    print("NB, NB-q4, C1pm, C-osi, decoders and signed-integer engine == numpy OK", flush=True)

    prepared = ca.prepare_stringer(args.data_dir)
    check_stage5(prepared)
    previous = previous_within()
    chosen = json.loads((PREVIOUS / "result_stage5c.json").read_text(encoding="utf-8"))["chosen"]
    for tag in TAGS:
        params = {m: tuple(chosen[tag][str(K)]["within"][m]) for m in ("R", "Rb", "C1", "C3")}
        for seed in SEEDS:
            for row in evaluate({"tag": tag, "seed": seed, "params": params, "engine": False}):
                assert abs(row["test_mae_deg"] - previous[tag, seed, row["method"]]) <= 1e-6, row
    print("R, Rb, C1, C3 reproduce 5c within-session MAE at k=128 on all animals and seeds (<= 1e-6)", flush=True)
    print("selfcheck OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--torch-check", action="store_true", help="also run the stage-3 checks, which need PyTorch")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5], default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="device for gradient training; workers inherit it")
    args = parser.parse_args()
    os.environ["TL_DEVICE"] = args.device
    if args.selfcheck:
        selfcheck(args)
    else:
        {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5}[args.stage](args)


if __name__ == "__main__":
    main()
