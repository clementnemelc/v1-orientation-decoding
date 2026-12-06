"""Where, if anywhere, does the constructive decoder have an advantage over linear decoding?

Spec: docs/CONSTRUCTIVE_ADVANTAGE.md.  Criteria and operationalisation are frozen in README.md.
Reuses experiments/stringer_constructive/stringer_constructive.py without modifying it.

Usage (from the repo root, with python):
    python experiments/constructive_advantage/constructive_advantage.py --selfcheck --data <calcium_split.npz>
    python experiments/constructive_advantage/constructive_advantage.py --stage 1 --workers 12 --data <calcium_split.npz>
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "stringer_constructive"))

import stringer_constructive as sc  # sets the single-thread BLAS environment before numpy loads

import numpy as np
from scipy.linalg import solve
from scipy.signal import lfilter
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
PREVIOUS = REPO / "experiments" / "stringer_constructive" / "result.csv"
N_ALL = 23589
SEEDS = range(10)
THETAS = (0.0, 0.5, 1.0)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
KS_STAGE1 = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
LINEAR = ("R", "Rb", "Rbz")
CONSTRUCTIVE = {"C1": 1, "C3": 3}
MARGIN = 0.25
KS_STAGE2 = (32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024)
TARGETS = (3.0, 4.0, 5.0, 6.0)
RB_VARIANTS = {"Rb-q2": 2, "Rb-q4": 4, "Rb-q8": 8, "Rb-sign": "sign", "Rb-s1": "s1"}
METHODS2 = ("R", "Rb", "Rbz", *RB_VARIANTS, "C1", "C3", "C1-int", "C1-wta")
BOOTSTRAPS = 10000
RATIO_LIMIT = 1.5
LABEL_OFFSETS = {"Rbz": (-24, -12), "Rb-s1": (-34, 8), "Rb-q2": (6, -12), "C1": (6, 8)}
REDRAWS3 = 5
OPPONENTS3 = ("R", "Rb", "Rbz", "Rb-sign")
METHODS3 = (*OPPONENTS3, "C1", "C3")
CLASSES = {"random_dropout": (0.1, 0.3, 0.5, 0.7), "targeted_dropout": (0.1, 0.3, 0.5, 0.7), "gain": (0.8, 0.6, 0.4), "drift": (0.25, 0.5, 1.0),
           "noise": (0.25, 0.5, 1.0, 2.0), "common_noise": (0.25, 0.5, 1.0, 2.0), "crosstalk": (0.05, 0.15, 0.3)}
STOCHASTIC = ("random_dropout", "noise", "common_noise")
MATCH_GAP = 0.5
GROUPS = {"T5": 5.0, "T3": 3.0, "k128": None}
METHODS4 = ("R", "Rb", "Rbz", "C1", "C3")
STYLE4 = {"R": ("#2a78d6", "o", "R"), "Rb": ("#eb6834", "s", "Rb"), "Rbz": ("#e87ba4", "v", "Rbz"), "C1": ("#1baf7a", "^", "C1"), "C3": ("#eda100", "D", "C3")}
LINEAR4 = ("R", "Rb", "Rbz")
NS_STAGE4 = (8, 16, 24, 32, 48, 60)
REDRAWS4 = 5
ARC_WIDTHS = (22.5, 45.0, 67.5)
ARC_CENTERS = tuple(22.5 * j for j in range(8))

_W = {}


def init_worker(path):
    a, b, theta = sc.load_data(path)
    y = sc.double_angle(theta)
    mu, sd = sc.fit_scaler(a)
    folds = []
    for held in np.array_split(np.random.default_rng(0).permutation(len(theta)), 5):
        fit = np.setdiff1d(np.arange(len(theta)), held)
        fold_mu, fold_sd = sc.fit_scaler(a[fit])
        folds.append((fit, held, (a[fit] - fold_mu) / fold_sd, (a[held] - fold_mu) / fold_sd))
    _W.update(theta=theta, y=y, x=(a - mu) / sd, z=(b - mu) / sd, folds=folds, train_raw_mean=a.mean(0), a=a, b=b)


def linear_predict(method, z_fit, y_fit, z_eval, threshold, alpha):
    if method == "R":
        return sc.predict(z_fit, y_fit, z_eval, alpha)
    s_fit, s_eval = sc.encode(z_fit, threshold), sc.encode(z_eval, threshold)
    if method == "Rb":
        return sc.predict(s_fit.astype(float), y_fit, s_eval.astype(float), alpha)
    fit_z, eval_z = sc.rb_z(s_fit, s_eval)
    return sc.predict(fit_z, y_fit, eval_z, alpha)


def grid(method):
    if method == "R":
        return [(None, a) for a in ALPHAS]
    if method in LINEAR:
        return [(t, a) for t in THETAS for a in ALPHAS]
    return [(t, None) for t in THETAS]


def subset_ids(subset, seed, k, z_fit, y_fit):
    if subset == "random":
        return sc.random_ids(N_ALL, seed, k)
    if subset == "train_ranked":
        return sc.rank_neurons(z_fit, y_fit)[:k]
    return np.arange(N_ALL)


def cv_job(job):
    theta, y = _W["theta"], _W["y"]
    scores = {}
    for fit, held, z_fit, z_val in _W["folds"]:
        ids = subset_ids(job["subset"], job["seed"], job["k"], z_fit, y[fit])
        zf, zv = z_fit[:, ids], z_val[:, ids]
        for method in LINEAR:
            for threshold, alpha in grid(method):
                pred = linear_predict(method, zf, y[fit], zv, threshold, alpha)
                scores.setdefault((method, threshold, alpha), []).append(float(sc.circular_error(theta[held], pred).mean()))
        for method, width in CONSTRUCTIVE.items():
            for threshold, alpha in grid(method):
                s_fit, s_val = sc.encode(zf, threshold), sc.encode(zv, threshold)
                wires = sc.wiring(s_fit, theta[fit], width)
                pred, _ = sc.decode(sc.numpy_drive(s_val, wires), wires)
                scores.setdefault((method, threshold, alpha), []).append(float(sc.circular_error(theta[held], pred).mean()))
    return job | {"scores": {key: float(np.mean(values)) for key, values in scores.items()}}


def select(rows):
    """Pool CV scores across seeds per (subset, k), then pick; ties go to smaller theta, then alpha."""
    pooled = {}
    for row in rows:
        for key, value in row["scores"].items():
            pooled.setdefault((row["subset"], row["k"], key), []).append(value)
    means = {key: float(np.mean(values)) for key, values in pooled.items()}
    chosen = {}
    for (subset, k, (method, threshold, alpha)), value in means.items():
        candidates = [(subset, k, method)]
        if alpha == 10.0:
            candidates.append((subset, k, f"{method}_a10"))
        for slot in candidates:
            rank = (value, threshold if threshold is not None else 0.0, alpha if alpha is not None else 0.0)
            if slot not in chosen or rank < chosen[slot][0]:
                chosen[slot] = (rank, threshold, alpha)
    return {slot: {"theta": item[1], "alpha": item[2], "cv_mae": item[0][0]} for slot, item in chosen.items()}, means


def test_job(job):
    theta, y, x, z = _W["theta"], _W["y"], _W["x"], _W["z"]
    k, seed, subset = job["k"], job["seed"], job["subset"]
    ids = subset_ids(subset, seed, k, x, y)
    x_k, z_k = x[:, ids], z[:, ids]
    rows = []
    for method, param in job["chosen"].items():
        threshold, alpha = param["theta"], param["alpha"]
        if method in CONSTRUCTIVE:
            s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
            wires = sc.wiring(s_fit, theta, CONSTRUCTIVE[method])
            raw = sc.engine_drive(s_eval, wires, seed=max(seed, 0))
            assert np.array_equal(raw, sc.numpy_drive(s_eval, wires)), (method, k, seed, subset)
            pred, _ = sc.decode(raw, wires)
            train_pred, _ = sc.decode(sc.numpy_drive(s_fit, wires), wires)
        else:
            base = method.split("_")[0]
            pred = linear_predict(base, x_k, y, z_k, threshold, alpha)
            train_pred = linear_predict(base, x_k, y, x_k, threshold, alpha)
        error = sc.circular_error(theta, pred)
        rows.append({"method": method, "subset": subset, "k": k, "seed": seed, "theta": threshold, "alpha": alpha, "mae_deg": float(error.mean()),
                     "median_deg": float(np.median(error)), "train_mae_deg": float(sc.circular_error(theta, train_pred).mean())})
    return rows


def run_pool(function, jobs, path, workers, label):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(path,)) as pool:
        results = []
        for done, row in enumerate(pool.map(function, jobs), 1):
            results.append(row)
            if done % 20 == 0 or done == len(jobs):
                print(f"{label}: {done}/{len(jobs)}", flush=True)
    return results


def holm(p_values):
    order = np.argsort(p_values)
    adjusted, running = np.zeros(len(p_values)), 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def margin_test(delta, margin):
    mean, se = float(np.mean(delta)), float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
    half = float(student_t.ppf(0.975, len(delta) - 1)) * se
    p_value = float(2 * student_t.sf(abs((mean - margin) / se), len(delta) - 1))
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "p": p_value}


def verdict_ceiling(ci_low, ci_high, significant, margin):
    if significant and ci_high <= margin:
        return "ceiling not lower"
    if significant and ci_low > margin:
        return "ceiling lower"
    return "undetermined"


def plot_ceiling(summary, constant_zero, full_mae, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    style = {"R": ("#2a78d6", "o", "R: ridge, z-score"), "Rb": ("#eb6834", "s", "Rb: ridge, 0/1"), "Rbz": ("#e87ba4", "v", "Rbz: ridge, 0/1 standardised"),
             "C1": ("#1baf7a", "^", "C1: constructive, 1 synapse"), "C3": ("#eda100", "D", "C3: constructive, 3 synapses")}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=160, sharey=True)
    for ax, subset, title in zip(axes, ("random", "train_ranked"), ("Random subsets (mean ± SD, 10 seeds)", "Train-ranked subset")):
        for method, (color, marker, label) in style.items():
            items = sorted((r for r in summary if r["method"] == method and r["subset"] == subset), key=lambda r: r["k"])
            ax.errorbar([r["k"] for r in items], [r["mae_mean"] for r in items], yerr=[r["mae_std"] for r in items] if subset == "random" else None,
                        color=color, marker=marker, ms=5, lw=2, capsize=3, label=label)
        ax.axhline(constant_zero, color=muted, lw=1, ls=":")
        ax.axhline(full_mae, color=muted, lw=1, ls="--")
        ax.text(16, constant_zero * 0.9, f"{constant_zero:.2f}° always predict 0°", va="top", color=muted, fontsize=8)
        ax.text(16, full_mae * 0.95, f"{full_mae:.3f}° ridge α=10, all 23,589", va="top", color=muted, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(KS_STAGE1[::2], [str(k) for k in KS_STAGE1[::2]])
        ax.minorticks_off()
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 45], ["0.5", "1", "2", "5", "10", "20", "45"])
        ax.set_xlabel("Imaged neurons k (log scale)", color=ink)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test MAE (degrees, log scale)", color=ink)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    fig.suptitle("Accuracy ceiling: 60 held-out binned averages, one animal, within this k range only", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "ceiling_mae_vs_k.png")
    plt.close(fig)


def stage1(args):
    jobs = [{"k": k, "seed": s, "subset": "random"} for k in KS_STAGE1 for s in SEEDS]
    jobs += [{"k": k, "seed": -1, "subset": "train_ranked"} for k in KS_STAGE1]
    jobs += [{"k": N_ALL, "seed": -1, "subset": "all"}]
    cv_rows = run_pool(cv_job, jobs, args.data, args.workers, "cv")
    chosen, means = select(cv_rows)
    methods = [*LINEAR, *CONSTRUCTIVE, "R_a10", "Rb_a10", "Rbz_a10"]
    test_jobs = [job | {"chosen": {m: chosen[job["subset"], job["k"], m] for m in methods}} for job in jobs]
    rows = [row for batch in run_pool(test_job, test_jobs, args.data, args.workers, "test") for row in batch]
    with (HERE / "result_stage1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def values(method, k, field="mae_deg", subset="random"):
        picked = sorted((r for r in rows if (r["method"], r["k"], r["subset"]) == (method, k, subset)), key=lambda r: r["seed"])
        return np.array([r[field] for r in picked])

    summary = []
    for method in methods:
        for subset, ks in (("random", KS_STAGE1), ("train_ranked", KS_STAGE1), ("all", (N_ALL,))):
            for k in ks:
                mae = values(method, k, subset=subset)
                summary.append({"method": method, "subset": subset, "k": k, "mae_mean": float(mae.mean()), "mae_std": float(mae.std(ddof=1)) if len(mae) > 1 else None,
                                "median_mean": float(values(method, k, "median_deg", subset).mean()), "train_mae_mean": float(values(method, k, "train_mae_deg", subset).mean()),
                                "theta": chosen[subset, k, method]["theta"], "alpha": chosen[subset, k, method]["alpha"], "cv_mae": chosen[subset, k, method]["cv_mae"]})

    k_top = KS_STAGE1[-1]
    pairs = [(c, l) for c in CONSTRUCTIVE for l in LINEAR]
    tests = [margin_test(values(c, k_top) - values(l, k_top), MARGIN) for c, l in pairs]
    adjusted = holm([t["p"] for t in tests])
    verdicts = [{"constructive": c, "linear": l, "k": k_top, **t, "p_holm": p, "verdict": verdict_ceiling(t["ci_low"], t["ci_high"], p < 0.05, MARGIN),
                 "verdict_unadjusted": verdict_ceiling(t["ci_low"], t["ci_high"], t["p"] < 0.05, MARGIN)} for (c, l), t, p in zip(pairs, tests, adjusted)]
    gaps = {f"{c}-{l}": {str(k): float(np.mean(values(c, k) - values(l, k))) for k in KS_STAGE1} for c, l in pairs}
    theta = _load_theta(args.data)
    constant_zero = float(sc.circular_error(theta, np.zeros_like(theta)).mean())
    full_mae = float(values("R_a10", N_ALL, subset="all")[0])
    payload = {"stage": 1, "margin": MARGIN, "family": "C1,C3 x R,Rb,Rbz at random k=16384", "constant_zero_mae": constant_zero, "R_a10_all_neurons": full_mae,
               "verdicts": verdicts, "gaps_descriptive": gaps, "summary": summary,
               "chosen": [{"subset": s, "k": k, "method": m, **v} for (s, k, m), v in chosen.items()], "per_seed": rows}
    (HERE / "result_stage1.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_ceiling(summary, constant_zero, full_mae, HERE)
    for item in verdicts:
        print(item, flush=True)
    print("constant zero", constant_zero, "full", full_mae, flush=True)
    print(json.dumps(gaps, indent=None), flush=True)
    for item in summary:
        print(item, flush=True)


def _load_theta(path):
    return sc.load_data(path)[2]


# --------------------------------------------------------------------- stage 2
def ridge_weights(x, y, alpha):
    ym = y.mean(0)
    return x.T @ solve(x @ x.T + alpha * np.eye(len(x)), y - ym, assume_a="pos"), ym


def to_angle(p):
    return np.mod(np.rad2deg(np.arctan2(p[:, 1], p[:, 0])) / 2, 180)


def quantize(w, bits):
    top = 2 ** (bits - 1) - 1
    scale = float(np.abs(w).max())
    return np.rint(w / scale * top) / top * scale


def restrict(w, variant):
    if variant == "sign":
        return np.sign(w)
    if variant == "s1":
        out = np.zeros_like(w)
        keep = np.argmax(np.abs(w), axis=1)
        out[np.arange(len(w)), keep] = np.sign(w[np.arange(len(w)), keep])
        return out
    return quantize(w, variant)


def rb_family(s_fit, y, alpha):
    """Rb and every low-precision variant from one ridge solve: name -> (weights, intercept)."""
    w, ym = ridge_weights(s_fit.astype(float), y, alpha)
    out = {"Rb": (w, ym)}
    for name, variant in RB_VARIANTS.items():
        q = restrict(w, variant)
        out[name] = (q, (y - s_fit @ q).mean(0))
    return out


def decode_int(raw, wires):
    fan = np.bincount(wires.ravel(), minlength=sc.N_CHANNELS)
    gain = np.rint(255 * fan[fan > 0].min() / np.maximum(fan, 1)).astype(np.int64) * (fan > 0)
    angle = np.deg2rad(2 * sc.PHI)
    scaled = raw.astype(np.int64) * gain
    return np.mod(np.rad2deg(np.arctan2(scaled @ np.rint(127 * np.sin(angle)).astype(np.int64), scaled @ np.rint(127 * np.cos(angle)).astype(np.int64))) / 2, 180)


def decode_wta(raw, wires):
    fan = np.bincount(wires.ravel(), minlength=sc.N_CHANNELS)
    drive = np.divide(raw, fan, out=np.zeros_like(raw, dtype=float), where=fan > 0)
    return sc.PHI[np.argmax(drive, axis=1)]


C_FAMILY = {"C1": (1, lambda raw, wires: sc.decode(raw, wires)[0]), "C3": (3, lambda raw, wires: sc.decode(raw, wires)[0]), "C1-int": (1, decode_int), "C1-wta": (1, decode_wta)}


def grid2(method):
    if method == "R":
        return [(None, a) for a in ALPHAS]
    if method in C_FAMILY:
        return [(t, None) for t in THETAS]
    return [(t, a) for t in THETAS for a in ALPHAS]


def cv_job2(job):
    theta, y = _W["theta"], _W["y"]
    scores = {}

    def record(method, threshold, alpha, held, pred):
        scores.setdefault((method, threshold, alpha), []).append(float(sc.circular_error(theta[held], pred).mean()))

    ids = sc.random_ids(N_ALL, job["seed"], job["k"])
    for fit, held, z_fit, z_val in _W["folds"]:
        zf, zv = z_fit[:, ids], z_val[:, ids]
        for threshold, alpha in grid2("R"):
            record("R", threshold, alpha, held, sc.predict(zf, y[fit], zv, alpha))
        for threshold in THETAS:
            s_fit, s_val = sc.encode(zf, threshold), sc.encode(zv, threshold)
            for alpha in ALPHAS:
                for name, (w, b) in rb_family(s_fit, y[fit], alpha).items():
                    record(name, threshold, alpha, held, to_angle(s_val @ w + b))
                record("Rbz", threshold, alpha, held, linear_predict("Rbz", zf, y[fit], zv, threshold, alpha))
            for name, (width, decoder) in C_FAMILY.items():
                wires = sc.wiring(s_fit, theta[fit], width)
                record(name, threshold, None, held, decoder(sc.numpy_drive(s_val, wires), wires))
    return job | {"scores": {key: float(np.mean(values)) for key, values in scores.items()}}


def test_job2(job):
    theta, y, x, z = _W["theta"], _W["y"], _W["x"], _W["z"]
    k, seed = job["k"], job["seed"]
    ids = sc.random_ids(N_ALL, seed, k)
    x_k, z_k = x[:, ids], z[:, ids]
    rows = []
    engine_cache = {}
    for method, param in job["chosen"].items():
        threshold, alpha = param["theta"], param["alpha"]
        active = 0.0
        if method in C_FAMILY:
            width, decoder = C_FAMILY[method]
            s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
            wires = sc.wiring(s_fit, theta, width)
            key = (width, threshold)
            if key not in engine_cache:  # C1, C1-int and C1-wta share a network when they share theta
                engine_cache[key] = sc.engine_drive(s_eval, wires, seed=seed)
                assert np.array_equal(engine_cache[key], sc.numpy_drive(s_eval, wires)), (method, k, seed)
            pred, params, active = decoder(engine_cache[key], wires), int(wires.size), float(s_eval.sum(1).mean())
        elif method in ("R", "Rbz"):
            pred, params = linear_predict(method, x_k, y, z_k, threshold, alpha), 2 * k
            active = float(sc.encode(z_k, threshold).sum(1).mean()) if method == "Rbz" else float(k)
        else:
            s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
            w, b = rb_family(s_fit, y, alpha)[method]
            pred, params, active = to_angle(s_eval @ w + b), int(np.count_nonzero(w)), float(s_eval.sum(1).mean())
        error = sc.circular_error(theta, pred)
        rows.append({"method": method, "k": k, "seed": seed, "theta": threshold, "alpha": alpha, "mae_deg": float(error.mean()), "median_deg": float(np.median(error)), "params": params, "active": active})
    return rows


def k_star(ks, curve, target):
    """First crossing of the mean-MAE curve, interpolated in log-log. Returns (k*, censored_low)."""
    for i, value in enumerate(curve):
        if value <= target:
            if i == 0:
                return float(ks[0]), True
            slope = (np.log(target) - np.log(curve[i - 1])) / (np.log(value) - np.log(curve[i - 1]))
            return float(np.exp(np.log(ks[i - 1]) + slope * (np.log(ks[i]) - np.log(ks[i - 1])))), False
    return float("inf"), False


def bits_per_weight(method):
    if method in ("R", "Rb", "Rbz"):
        return 32
    if method.startswith("Rb-q"):
        return int(method[4:])
    return 1


def n_outputs(method):
    return sc.N_CHANNELS if method in C_FAMILY else 2


def readout_constant_bits(method):
    if method == "C1-int":
        return (2 * sc.N_CHANNELS + sc.N_CHANNELS) * 8
    if method == "C1-wta":
        return sc.N_CHANNELS * 32
    if method in C_FAMILY:
        return (2 * sc.N_CHANNELS + sc.N_CHANNELS) * 32
    return 2 * 32


def inference_ops(method, k, params, active):
    """(additions, multiplications, atan2 calls) per sample; README stage-2 item 15."""
    if method == "R":
        return k + params + 2, k + params, 1
    if method == "Rbz":
        return 2 * k + params + 2, k + params, 1
    if method == "C1-wta":
        return k + active * params / k + 15, sc.N_CHANNELS, 0
    if method in C_FAMILY:
        return k + active * params / k + 2 * sc.N_CHANNELS, sc.N_CHANNELS + 2 * sc.N_CHANNELS, 1
    return k + active * params / k + 2, 0, 1


def construction_ops(method, k, params, active, n=60):
    """(additions, multiplications) to build the model, excluding CV; README stage-2 item 16."""
    add, mul = 2 * n * k, n * k + 2 * k
    if method in C_FAMILY:
        return add + n * k + 2 * n * active + params, mul + 2 * n + 2 * k
    ridge = n * n * k + n ** 3 / 3 + 2 * n * n + 2 * n * k
    add, mul = add + ridge, mul + ridge
    if method != "R":
        add += n * k
    if method == "Rbz":
        add, mul = add + 2 * n * k, mul + n * k
    if method not in ("R", "Rb", "Rbz"):
        add, mul = add + n * params, mul + 2 * k
    return add, mul


def verdict_cost(bits_c, bits_l, ops_c, ops_l, ratio_point, ratio_passes):
    if not np.isfinite(ratio_point) or ratio_point == 0:
        return "not reached"
    if bits_c <= bits_l and ops_c <= ops_l and ratio_passes:
        return "cheaper"
    if bits_c > bits_l and ops_c > ops_l and ratio_point > 1:
        return "more expensive"
    return "trade-off"


def plot_iso(costs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    family = lambda m: ("Constructive (+1)", "#1baf7a", "^") if m in C_FAMILY else (("Linear, float", "#2a78d6", "o") if m in ("R", "Rb", "Rbz") else ("Linear, low precision", "#eb6834", "s"))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), dpi=160, sharex=True, sharey=True)
    for ax, target in zip(axes.ravel(), TARGETS):
        items = [c for c in costs if c["T"] == target and c["k_star"] is not None]
        for c in items:
            name, color, marker = family(c["method"])
            low, high = c["k_star_ci_low"], c["k_star_ci_high"]
            xerr = [[c["k_star"] - low], [high - c["k_star"]]] if low is not None and high is not None else None
            ax.errorbar([c["k_star"]], [c["weight_bits"]], xerr=xerr, color=color, marker=marker, ms=7, capsize=2, lw=1, ls="none", label=name)
            if c["method"] != "C1-int":  # sits on top of C1; the shared label below names both
                text = "C1 / C1-int" if c["method"] == "C1" else c["method"]
                ax.annotate(text, (c["k_star"], c["weight_bits"]), textcoords="offset points", xytext=LABEL_OFFSETS.get(c["method"], (5, 5)), fontsize=7, color=ink)
        for c in costs:
            if c["T"] == target and c["k_star"] is None:
                ax.text(0.98, 0.04 + 0.05 * sum(1 for d in costs if d["T"] == target and d["k_star"] is None and d["method"] < c["method"]), f"{c['method']}: not reached by k=1024", transform=ax.transAxes, ha="right", fontsize=7, color=muted)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
        ax.minorticks_off()
        ax.set_title(f"Target MAE {target:g}°", fontsize=11, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Imaged neurons k* (log scale; bars: bootstrap 95% CI)", color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("Total weight bits, proxy (log scale)", color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0, 0].legend(unique.values(), unique.keys(), frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Iso-error cost at the interpolated k* (proxy quantities; readout constants excluded)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "iso_error_cost.png")
    plt.close(fig)


def stage2(args):
    jobs = [{"k": k, "seed": s, "subset": "random"} for k in KS_STAGE2 for s in SEEDS]
    chosen, _ = select(run_pool(cv_job2, jobs, args.data, args.workers, "cv"))
    test_jobs = [job | {"chosen": {m: chosen["random", job["k"], m] for m in METHODS2}} for job in jobs]
    rows = [row for batch in run_pool(test_job2, test_jobs, args.data, args.workers, "test") for row in batch]
    with (HERE / "result_stage2.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def matrix(method, field):
        return np.array([[next(r[field] for r in rows if (r["method"], r["k"], r["seed"]) == (method, k, s)) for s in SEEDS] for k in KS_STAGE2], dtype=float)

    mae = {m: matrix(m, "mae_deg") for m in METHODS2}
    params = {m: matrix(m, "params").mean(1) for m in METHODS2}
    active = {m: matrix(m, "active").mean(1) for m in METHODS2}
    summary = [{"method": m, "k": k, "mae_mean": float(mae[m][i].mean()), "mae_std": float(mae[m][i].std(ddof=1)), "params": float(params[m][i]), "active": float(active[m][i]),
                "theta": chosen["random", k, m]["theta"], "alpha": chosen["random", k, m]["alpha"], "cv_mae": chosen["random", k, m]["cv_mae"]} for m in METHODS2 for i, k in enumerate(KS_STAGE2)]

    def at(series, k):
        return float(np.exp(np.interp(np.log(k), np.log(KS_STAGE2), np.log(np.maximum(series, 1e-12)))))

    picks = np.random.default_rng(12345).integers(0, len(SEEDS), (BOOTSTRAPS, len(SEEDS)))
    boot = {m: {t: np.array([k_star(KS_STAGE2, curve, t)[0] for curve in mae[m][:, picks].mean(2).T]) for t in TARGETS} for m in METHODS2}

    def cost_at(method, k):
        p, a = at(params[method], k), at(active[method], k)
        add, mul, atan = inference_ops(method, k, p, a)
        worst_add, worst_mul, _ = inference_ops(method, k, p, k)
        build_add, build_mul = construction_ops(method, k, p, a)
        bits = p * bits_per_weight(method)
        return {"params": p, "active": a, "model_neurons": k + n_outputs(method), "weight_bits": bits, "weight_plus_readout_bits": bits + readout_constant_bits(method), "inference_add": add, "inference_mul": mul,
                "inference_ops": add + mul, "inference_ops_worst_case": worst_add + worst_mul, "atan2": atan, "construction_ops": build_add + build_mul}

    costs = []
    for target in TARGETS:
        for method in METHODS2:
            if method == "C1-wta" and target < 4:
                continue
            star, censored = k_star(KS_STAGE2, mae[method].mean(1), target)
            finite = bool(np.isfinite(star))
            low, high = (float(q) for q in (np.quantile(boot[method][target], 0.025, method="lower"), np.quantile(boot[method][target], 0.975, method="higher")))
            costs.append({"T": target, "method": method, "k_star": star if finite else None, "censored_low": censored, "k_star_ci_low": low if np.isfinite(low) else None, "k_star_ci_high": high if np.isfinite(high) else None,
                          "reached_fraction": float(np.mean(np.isfinite(boot[method][target]))), **(cost_at(method, star) if finite else {})})

    def find(method, target):
        return next(c for c in costs if c["method"] == method and c["T"] == target)

    pairs = [(c, l) for c in ("C1", "C3", "C1-int") for l in ("Rb-sign", "Rb-q4", "Rb-q8")]
    verdicts = []
    for c_name, l_name in pairs:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = boot[c_name][5.0] / boot[l_name][5.0]
        ratio[np.isnan(ratio)] = np.inf
        verdicts.append({"constructive": c_name, "linear": l_name, "ratio_ci_low": float(np.quantile(ratio, 0.025, method="lower")), "ratio_ci_high": float(np.quantile(ratio, 0.975, method="higher")),
                         "p": min(1.0, 2 * (int(np.sum(ratio > RATIO_LIMIT)) + 1) / (BOOTSTRAPS + 1))})
    for item, adjusted in zip(verdicts, holm([v["p"] for v in verdicts])):
        c, l = find(item["constructive"], 5.0), find(item["linear"], 5.0)
        reached = c["k_star"] is not None and l["k_star"] is not None
        point = c["k_star"] / l["k_star"] if reached else float("inf")
        passes = bool(adjusted < 0.05)
        item.update(p_holm=adjusted, ratio_point=point, ratio_condition=passes, ratio_condition_unadjusted=bool(item["ratio_ci_high"] <= RATIO_LIMIT))
        if reached:
            item.update(bits_C=c["weight_bits"], bits_L=l["weight_bits"], ops_C=c["inference_ops"], ops_L=l["inference_ops"], bits_with_readout_C=c["weight_plus_readout_bits"], bits_with_readout_L=l["weight_plus_readout_bits"],
                        ops_worst_C=c["inference_ops_worst_case"], ops_worst_L=l["inference_ops_worst_case"],
                        verdict=verdict_cost(c["weight_bits"], l["weight_bits"], c["inference_ops"], l["inference_ops"], point, passes))
        else:
            item.update(verdict="not reached")
    at_128 = [{"method": m, "mae_mean": float(mae[m][KS_STAGE2.index(128)].mean()), "mae_std": float(mae[m][KS_STAGE2.index(128)].std(ddof=1)), **cost_at(m, 128)} for m in METHODS2]
    payload = {"stage": 2, "proxy": "all costs are proxy quantities, not hardware measurements", "bootstraps": BOOTSTRAPS, "family": "C1,C3,C1-int x Rb-sign,Rb-q4,Rb-q8 at T=5", "verdicts": verdicts, "costs": costs, "k128": at_128, "summary": summary, "per_seed": rows}
    (HERE / "result_stage2.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_iso(costs, HERE)
    for item in verdicts:
        print(item, flush=True)
    for item in costs:
        print(item, flush=True)


def selfcheck(args):
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert verdict_ceiling(-0.1, 0.2, True, MARGIN) == "ceiling not lower"
    assert verdict_ceiling(0.3, 0.9, True, MARGIN) == "ceiling lower"
    assert verdict_ceiling(0.3, 0.9, False, MARGIN) == "undetermined"
    assert verdict_ceiling(0.1, 0.5, False, MARGIN) == "undetermined"
    delta = np.array([0.1, 0.2, 0.15, 0.05, 0.12, 0.18, 0.09, 0.11, 0.2, 0.13])
    test = margin_test(delta, MARGIN)
    assert (test["p"] < 0.05) == (test["ci_high"] < MARGIN or test["ci_low"] > MARGIN)
    print("holm, verdict and margin test OK", flush=True)

    init_worker(args.data)
    theta, y, x, z = _W["theta"], _W["y"], _W["x"], _W["z"]
    with PREVIOUS.open(encoding="utf-8") as handle:
        previous = [r for r in csv.DictReader(handle) if r["subset"] == "random" and int(r["k"]) == 128 and r["method"] in ("R", "C1")]
    assert len(previous) == 20
    for row in previous:
        seed = int(row["seed"])
        ids = sc.random_ids(N_ALL, seed, 128)
        if row["method"] == "R":
            pred = linear_predict("R", x[:, ids], y, z[:, ids], None, 10.0)
        else:
            wires = sc.wiring(sc.encode(x[:, ids], 1.0), theta, 1)
            pred, _ = sc.decode(sc.engine_drive(sc.encode(z[:, ids], 1.0), wires, seed=seed), wires)
        assert abs(float(sc.circular_error(theta, pred).mean()) - float(row["mae_deg"])) <= 1e-6, row
    print("R and C1 reproduce the previous per-seed MAE at random k=128 (<= 1e-6)", flush=True)

    full = float(sc.circular_error(theta, linear_predict("R", x, y, z, None, 10.0)).mean())
    expected = sc.baseline_summary(args.data)["Train-ranked", N_ALL]
    assert abs(full - expected) <= 1e-6, (full, expected)
    print(f"R alpha=10, all neurons reproduces summary.csv: {full:.6f}", flush=True)

    for k in KS_STAGE1:
        ids = sc.random_ids(N_ALL, 0, k)
        s_fit, s_eval = sc.encode(x[:, ids], 1.0), sc.encode(z[:, ids], 1.0)
        for name, width in CONSTRUCTIVE.items():
            started = time.perf_counter()
            wires = sc.wiring(s_fit, theta, width)
            assert np.array_equal(sc.engine_drive(s_eval, wires), sc.numpy_drive(s_eval, wires)), (k, name)
            if k >= 4096:
                print(f"engine == numpy {name} k={k}: {time.perf_counter() - started:.1f}s", flush=True)
    print("engine drive == numpy drive, seed 0, all k, C1 and C3", flush=True)
    check_stage2(x, y, z, theta)
    check_stage3(x, y, z, theta)
    check_stage4(args.data)
    check_stage5()
    print("selfcheck OK", flush=True)


def check_stage2(x, y, z, theta):
    w = np.array([[0.9, -0.1], [-0.3, 0.6], [0.0, 0.2]])
    assert np.allclose(quantize(w, 2), [[0.9, 0.0], [0.0, 0.9], [0.0, 0.0]])
    assert restrict(w, "sign").tolist() == [[1.0, -1.0], [-1.0, 1.0], [0.0, 1.0]]
    assert restrict(w, "s1").tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    levels = np.unique(np.rint(quantize(np.linspace(-1, 1, 1001)[:, None], 4) * 7))
    assert levels.tolist() == list(range(-7, 8))
    ids = sc.random_ids(N_ALL, 0, 128)
    s_fit, s_eval = sc.encode(x[:, ids], 0.5), sc.encode(z[:, ids], 0.5)
    fitted, intercept = rb_family(s_fit, y, 10.0)["Rb"]
    assert np.allclose(to_angle(s_eval @ fitted + intercept), sc.predict(s_fit.astype(float), y, s_eval.astype(float), 10.0), atol=1e-9)
    family = rb_family(s_fit, y, 10.0)
    assert np.allclose(np.mean(y - s_fit @ family["Rb-sign"][0] - family["Rb-sign"][1], axis=0), 0.0, atol=1e-9)
    assert np.count_nonzero(family["Rb-s1"][0]) == 128
    print("quantisation, sign, s1, intercept refit and Rb == predict OK", flush=True)

    wires = sc.wiring(s_fit, theta, 1)
    raw = sc.numpy_drive(s_eval, wires)
    floats, _ = sc.decode(raw, wires)
    assert sc.circular_error(floats, decode_int(raw, wires)).max() < 2.0  # 8-bit tables stay close to the float readout
    assert set(np.round(decode_wta(raw, wires), 6)) <= set(np.round(sc.PHI, 6))
    assert decode_wta(np.eye(16)[[5]] * 3, np.arange(16)[:, None])[0] == sc.PHI[5]
    assert decode_wta(np.array([[0.0] * 16]), np.arange(16)[:, None])[0] == 0.0

    ks = [32, 64, 128]
    assert abs(k_star(ks, [10.0, 5.0, 2.5], 5.0)[0] - 64) < 1e-9
    assert abs(k_star(ks, [8.0, 8.0 / 2, 2.0], 5.656854249492381)[0] - 45.254833995939045) < 1e-6
    assert k_star(ks, [10.0, 9.0, 8.0], 5.0) == (float("inf"), False)
    assert k_star(ks, [4.0, 3.0, 2.0], 5.0) == (32.0, True)
    assert verdict_cost(10, 20, 10, 20, 1.2, True) == "cheaper"
    assert verdict_cost(10, 20, 10, 20, 3.0, False) == "trade-off"
    assert verdict_cost(30, 20, 30, 20, 2.0, False) == "more expensive"
    assert verdict_cost(30, 20, 10, 20, 2.0, False) == "trade-off"
    assert verdict_cost(10, 20, 10, 20, float("inf"), False) == "not reached"
    assert inference_ops("C1", 100, 100, 20)[:2] == (100 + 20 + 32, 48)
    assert inference_ops("Rb-sign", 100, 200, 20)[:2] == (100 + 40 + 2, 0)
    assert inference_ops("C1-wta", 100, 100, 20)[:3] == (100 + 20 + 15, 16, 0)
    assert readout_constant_bits("C1") == 1536 and readout_constant_bits("C1-int") == 384 and readout_constant_bits("C1-wta") == 512 and bits_per_weight("Rb-q4") == 4
    for k in KS_STAGE2:
        ids = sc.random_ids(N_ALL, 0, k)
        s_fit, s_eval = sc.encode(x[:, ids], 1.0), sc.encode(z[:, ids], 1.0)
        for width in (1, 3):
            wires = sc.wiring(s_fit, theta, width)
            assert np.array_equal(sc.engine_drive(s_eval, wires), sc.numpy_drive(s_eval, wires)), (k, width)
    print("C1-int, C1-wta, k*, verdicts, cost formulas and engine == numpy on every stage-2 k OK", flush=True)


# --------------------------------------------------------------------- stage 3
def pairing(k, seed):
    order = np.random.default_rng([seed, k, 7]).permutation(k)
    partner = np.arange(k)
    first, second = order[::2], order[1::2]
    count = min(len(first), len(second))
    partner[first[:count]], partner[second[:count]] = second[:count], first[:count]
    return partner


def degrade3(z_k, kind, level, rng, train_mean, seed):
    """Test-only proxy degradation of z; returns (degraded z, indices of dead neurons)."""
    out, dead = z_k.copy(), np.array([], dtype=int)
    if kind.endswith("dropout"):
        order = rng.permutation(z_k.shape[1]) if kind == "random_dropout" else np.argsort(-train_mean, kind="stable")
        dead = order[:int(round(level * z_k.shape[1]))]
        out[:, dead] = 0.0
    elif kind == "gain":
        out *= level
    elif kind == "drift":
        out -= level
    elif kind == "noise":
        out += rng.normal(0.0, level, out.shape)
    elif kind == "common_noise":
        out += rng.normal(0.0, level, (out.shape[0], 1))
    else:
        out = (1.0 - level) * z_k + level * z_k[:, pairing(z_k.shape[1], seed)]
    return out, dead


def fit_model(method, x_k, y, theta, threshold, alpha):
    if method in C_FAMILY:
        return {"kind": "c", "wires": sc.wiring(sc.encode(x_k, threshold), theta, C_FAMILY[method][0]), "threshold": threshold}
    if method == "R":
        w, b = ridge_weights(x_k, y, alpha)
        return {"kind": "r", "w": w, "b": b}
    s_fit = sc.encode(x_k, threshold)
    if method == "Rbz":
        mu, sd = sc.fit_scaler(s_fit.astype(float))
        w, b = ridge_weights((s_fit - mu) / sd, y, alpha)
        return {"kind": "rbz", "w": w, "b": b, "mu": mu, "sd": sd, "threshold": threshold}
    w, b = rb_family(s_fit, y, alpha)[method]
    return {"kind": "rb", "w": w, "b": b, "s_mean": s_fit.mean(0), "threshold": threshold}


def model_predict(model, z_deg, dead, mode, seed):
    if model["kind"] == "c":
        spikes = sc.encode(z_deg, model["threshold"])
        raw = sc.engine_drive(spikes, model["wires"], seed=seed)
        assert np.array_equal(raw, sc.numpy_drive(spikes, model["wires"]))
        return sc.decode(raw, model["wires"])[0]
    if model["kind"] == "r":
        return to_angle(z_deg @ model["w"] + model["b"])
    spikes = sc.encode(z_deg, model["threshold"]).astype(float)
    if model["kind"] == "rb":
        if mode == "mean" and dead.size:
            spikes[:, dead] = model["s_mean"][dead]
        return to_angle(spikes @ model["w"] + model["b"])
    if mode == "mean" and dead.size:
        spikes[:, dead] = model["mu"][dead]
    return to_angle((spikes - model["mu"]) / model["sd"] @ model["w"] + model["b"])


def modes_for(method, kind):
    return ("zero", "mean") if kind.endswith("dropout") and method in ("Rb", "Rbz", "Rb-sign") else ("na",)


def test_job3(job):
    theta, y, x, z = _W["theta"], _W["y"], _W["x"], _W["z"]
    seed, rows = job["seed"], []
    for method, cfg in job["config"].items():
        ids = sc.random_ids(N_ALL, seed, cfg["k"])
        x_k, z_k = x[:, ids], z[:, ids]
        model = fit_model(method, x_k, y, theta, cfg["theta"], cfg["alpha"])
        clean = float(sc.circular_error(theta, model_predict(model, z_k, np.array([], dtype=int), "na", seed)).mean())
        train_mean = _W["train_raw_mean"][ids]
        for class_index, (kind, levels) in enumerate(CLASSES.items()):
            for level in levels:
                draws = {mode: [] for mode in modes_for(method, kind)}
                for redraw in range(REDRAWS3 if kind in STOCHASTIC else 1):
                    z_deg, dead = degrade3(z_k, kind, level, np.random.default_rng([seed, redraw, class_index, int(round(level * 1000))]), train_mean, seed)
                    for mode in draws:
                        draws[mode].append(float(sc.circular_error(theta, model_predict(model, z_deg, dead, mode, seed)).mean()))
                rows += [{"group": job["group"], "method": method, "k": cfg["k"], "seed": seed, "theta": cfg["theta"], "alpha": cfg["alpha"], "kind": kind, "level": level, "mode": mode,
                          "mae_deg": float(np.mean(values)), "clean_mae_deg": clean, "increment_deg": float(np.mean(values)) - clean, "relative_increase": (float(np.mean(values)) - clean) / clean} for mode, values in draws.items()]
    return rows


def match_config(chosen, target):
    config = {}
    for method in METHODS3:
        if target is None:
            k = 128
        else:
            scores = [(abs(chosen["random", k, method]["cv_mae"] - target), k) for k in KS_STAGE2]
            if not any(chosen["random", k, method]["cv_mae"] <= target for k in KS_STAGE2):
                config[method] = None
                continue
            k = min(scores)[1]
        config[method] = {"k": k, "theta": chosen["random", k, method]["theta"], "alpha": chosen["random", k, method]["alpha"], "cv_mae": chosen["random", k, method]["cv_mae"]}
    return config


def compare_group(rows, group, config):
    """Holm-adjusted C-vs-linear comparisons and class verdicts for one matched group."""
    picked = [r for r in rows if r["group"] == group]

    def seed_metric(method, kind, mode, field):
        by_seed = {}
        for r in picked:
            if (r["method"], r["kind"], r["mode"]) == (method, kind, mode):
                by_seed.setdefault(r["seed"], []).append(r[field])
        return np.array([np.mean(by_seed[s]) for s in SEEDS])

    def best_mode(method, kind, field):
        return min(modes_for(method, kind), key=lambda mode: float(seed_metric(method, kind, mode, field).mean()))

    def clean_mean(method):
        return float(np.mean([next(r["clean_mae_deg"] for r in picked if r["method"] == method and r["seed"] == s) for s in SEEDS]))

    available = [m for m in METHODS3 if config[m] is not None]
    results = {}
    for metric, field in (("A", "increment_deg"), ("B", "mae_deg")):
        items = []
        for c_name in ("C1", "C3"):
            for kind in CLASSES:
                for opponent in OPPONENTS3:
                    if c_name not in available or opponent not in available:
                        items.append({"constructive": c_name, "kind": kind, "opponent": opponent, "status": "not reached"})
                        continue
                    mode = best_mode(opponent, kind, field)
                    test = margin_test(seed_metric(c_name, kind, "na", field) - seed_metric(opponent, kind, mode, field), 0.0)
                    gap = abs(clean_mean(c_name) - clean_mean(opponent))
                    items.append({"constructive": c_name, "kind": kind, "opponent": opponent, "status": "ok", "opponent_mode": mode, "clean_gap": gap, "matched": bool(gap <= MATCH_GAP),
                                  "C_value": float(seed_metric(c_name, kind, "na", field).mean()), "L_value": float(seed_metric(opponent, kind, mode, field).mean()), **test})
        tested = [i for i in items if i["status"] == "ok"]
        for item, adjusted in zip(tested, holm([i["p"] for i in tested])):
            item["p_holm"] = adjusted
            item["wins"] = bool(adjusted < 0.05 and item["ci_high"] < 0)
            item["loses"] = bool(adjusted < 0.05 and item["ci_low"] > 0)
        results[metric] = items

    requires_match = group != "k128"
    verdicts = []
    for c_name in ("C1", "C3"):
        for kind in CLASSES:
            row = {"constructive": c_name, "kind": kind}
            for metric, label in (("A", "slower_degradation"), ("B", "more_accurate_after_degradation")):
                group_items = [i for i in results[metric] if i["constructive"] == c_name and i["kind"] == kind]
                ok = [i for i in group_items if i["status"] == "ok"]
                row[label] = len(ok) == len(OPPONENTS3) and all(i["wins"] and (i["matched"] or not requires_match) for i in ok)
                row[f"{metric}_wins_against"] = [i["opponent"] for i in ok if i["wins"]]
                row[f"{metric}_loses_to"] = [i["opponent"] for i in ok if i["loses"]]
                row[f"{metric}_unmatched"] = [i["opponent"] for i in ok if not i["matched"]] if requires_match else []
                row[f"{metric}_not_reached"] = [i["opponent"] for i in group_items if i["status"] != "ok"]
            verdicts.append(row)
    return results, verdicts


def plot_degradation(rows, config, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    style = {"R": ("#2a78d6", "o", "R"), "Rb": ("#eb6834", "s", "Rb"), "Rbz": ("#e87ba4", "v", "Rbz"), "Rb-sign": ("#008300", "P", "Rb-sign"), "C1": ("#1baf7a", "^", "C1"), "C3": ("#eda100", "D", "C3")}
    titles = {"random_dropout": "Random loss (fraction)", "targeted_dropout": "Targeted loss (fraction)", "gain": "Gain g", "drift": "Threshold drift d", "noise": "Independent noise σ", "common_noise": "Common-mode noise σ", "crosstalk": "Crosstalk c"}
    picked = [r for r in rows if r["group"] == "T5"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=160, sharey=True)
    for ax, (kind, levels) in zip(axes.ravel(), CLASSES.items()):
        for method, (color, marker, label) in style.items():
            if config[method] is None:
                continue
            curve = []
            for level in levels:
                candidates = {}
                for mode in modes_for(method, kind):
                    candidates[mode] = float(np.mean([r["mae_deg"] for r in picked if (r["method"], r["kind"], r["level"], r["mode"]) == (method, kind, level, mode)]))
                curve.append(min(candidates.values()))
            ax.plot(levels, curve, color=color, marker=marker, ms=5, lw=1.8, label=label)
        ax.set_title(titles[kind], fontsize=10, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test MAE after degradation (degrees)", color=ink, fontsize=9)
    axes[0, 2].invert_xaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].axis("off")
    axes[1, 3].legend(handles, labels, frameon=False, fontsize=10, loc="center", title="Group T=5° (each method at its matched k)")
    fig.suptitle("Proxy degradation, matched for clean error near 5° (not an imaging-physics simulation; levels are not physical units)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "degradation_matched.png")
    plt.close(fig)


def stage3(args):
    jobs = [{"k": k, "seed": s, "subset": "random"} for k in KS_STAGE2 for s in SEEDS]
    chosen, _ = select(run_pool(cv_job2, jobs, args.data, args.workers, "cv"))
    configs = {group: match_config(chosen, target) for group, target in GROUPS.items()}
    print(json.dumps(configs), flush=True)
    test_jobs = [{"group": group, "seed": s, "config": {m: c for m, c in config.items() if c is not None}} for group, config in configs.items() for s in SEEDS]
    rows = [row for batch in run_pool(test_job3, test_jobs, args.data, args.workers, "test") for row in batch]
    with (HERE / "result_stage3.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (HERE / "result_stage2.csv").open(encoding="utf-8") as handle:
        stage2_rows = {(r["method"], int(r["k"]), int(r["seed"])): float(r["mae_deg"]) for r in csv.DictReader(handle)}
    for row in rows:
        assert abs(row["clean_mae_deg"] - stage2_rows[row["method"], row["k"], row["seed"]]) <= 1e-9, row
    print("clean MAE == stage 2 result for every method, k and seed", flush=True)

    payload = {"stage": 3, "label": "proxy degradation; not an imaging-physics simulation", "family": "C1,C3 x 7 classes x R,Rb,Rbz,Rb-sign; Holm separately per metric and group; T5 is primary", "configs": configs, "groups": {}}
    for group, config in configs.items():
        comparisons, verdicts = compare_group(rows, group, config)
        clean = {m: float(np.mean([next(r["clean_mae_deg"] for r in rows if (r["group"], r["method"], r["seed"]) == (group, m, s)) for s in SEEDS])) for m in METHODS3 if config[m] is not None}
        summary = []
        for method in METHODS3:
            if config[method] is None:
                continue
            for kind, levels in CLASSES.items():
                for mode in modes_for(method, kind):
                    for level in levels:
                        group_rows = [r for r in rows if (r["group"], r["method"], r["kind"], r["level"], r["mode"]) == (group, method, kind, level, mode)]
                        summary.append({"method": method, "kind": kind, "level": level, "mode": mode, "mae_mean": float(np.mean([r["mae_deg"] for r in group_rows])), "mae_std": float(np.std([r["mae_deg"] for r in group_rows], ddof=1)),
                                        "increment_mean": float(np.mean([r["increment_deg"] for r in group_rows])), "relative_increase_mean": float(np.mean([r["relative_increase"] for r in group_rows]))})
        payload["groups"][group] = {"config": config, "clean_mae": clean, "comparisons": comparisons, "verdicts": verdicts, "summary": summary}
    (HERE / "result_stage3.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_degradation(rows, configs["T5"], HERE)
    for group, block in payload["groups"].items():
        print(group, block["clean_mae"], flush=True)
        for verdict in block["verdicts"]:
            print(verdict, flush=True)


def check_stage3(x, y, z, theta):
    z_k = z[:, sc.random_ids(N_ALL, 0, 128)]
    rng = np.random.default_rng(0)
    mean = np.arange(128.0)
    for kind, level, count in (("random_dropout", 0.1, 13), ("random_dropout", 0.7, 90), ("targeted_dropout", 0.3, 38)):
        out, dead = degrade3(z_k, kind, level, rng, mean, 0)
        assert len(dead) == count and np.all(out[:, dead] == 0.0)
    assert set(degrade3(z_k, "targeted_dropout", 0.1, rng, mean, 0)[1].tolist()) == set(range(115, 128))
    assert np.array_equal(degrade3(z_k, "gain", 0.6, rng, mean, 0)[0], 0.6 * z_k)
    assert np.array_equal(degrade3(z_k, "drift", 0.5, rng, mean, 0)[0], z_k - 0.5)
    common = degrade3(z_k, "common_noise", 1.0, rng, mean, 0)[0] - z_k
    assert np.allclose(common, common[:, [0]]) and common[:, 0].std() > 0.1
    independent = degrade3(z_k, "noise", 1.0, rng, mean, 0)[0] - z_k
    assert abs(float(independent.std()) - 1.0) < 0.05
    partner = pairing(128, 0)
    assert np.array_equal(partner[partner], np.arange(128)) and np.all(partner != np.arange(128))
    odd = pairing(127, 0)
    assert np.array_equal(odd[odd], np.arange(127)) and int(np.sum(odd == np.arange(127))) == 1
    assert np.allclose(degrade3(z_k, "crosstalk", 0.3, rng, mean, 0)[0], 0.7 * z_k + 0.3 * z_k[:, partner])
    assert modes_for("R", "random_dropout") == ("na",) and modes_for("Rb", "targeted_dropout") == ("zero", "mean") and modes_for("Rb", "gain") == ("na",) and modes_for("C1", "random_dropout") == ("na",)

    ids = sc.random_ids(N_ALL, 0, 128)
    x_k, z_k = x[:, ids], z[:, ids]
    empty = np.array([], dtype=int)
    for method, threshold in (("R", None), ("Rb", 0.5), ("Rbz", 0.5)):
        pred = model_predict(fit_model(method, x_k, y, theta, threshold, 10.0), z_k, empty, "na", 0)
        assert np.allclose(pred, linear_predict(method, x_k, y, z_k, threshold, 10.0), atol=1e-9), method
    model = fit_model("Rbz", x_k, y, theta, 0.5, 10.0)
    dead = np.arange(128)
    assert np.allclose(model_predict(model, np.zeros_like(z_k), dead, "mean", 0), to_angle(np.tile(model["b"], (60, 1))))  # standardised input 0 leaves only the intercept
    rb = fit_model("Rb", x_k, y, theta, 0.5, 10.0)
    assert np.allclose(model_predict(rb, np.zeros_like(z_k), dead, "mean", 0), to_angle(np.tile(rb["s_mean"] @ rb["w"] + rb["b"], (60, 1))))
    c1 = fit_model("C1", x_k, y, theta, 1.0, None)
    assert np.allclose(model_predict(c1, z_k, empty, "na", 0), sc.decode(sc.numpy_drive(sc.encode(z_k, 1.0), c1["wires"]), c1["wires"])[0])
    delta = -np.array([0.3, 0.4, 0.35, 0.5, 0.45, 0.25, 0.4, 0.3, 0.6, 0.35])
    assert margin_test(delta, 0.0)["ci_high"] < 0
    print("stage 3 degradation, opponent modes, model_predict == linear_predict OK", flush=True)


# --------------------------------------------------------------------- stage 4
def draw_rows(theta, n, rng):
    order = np.argsort(theta, kind="stable")
    return order[np.floor((np.arange(n) + rng.uniform()) * len(theta) / n).astype(int)]


def inner_folds(n, rng):
    return [np.array([i]) for i in range(n)] if n == 8 else np.array_split(rng.permutation(n), 5)


def in_arc(theta, center, width):
    return sc.circular_error(theta, center) <= width / 2


def inner_select(a_k, theta_sub, folds, method):
    """Pick (theta, alpha) for one method inside the drawn training rows only."""
    y = sc.double_angle(theta_sub)
    best = None
    for threshold, alpha in grid2(method):
        errors = []
        for held in folds:
            fit = np.setdiff1d(np.arange(len(theta_sub)), held)
            mu, sd = sc.fit_scaler(a_k[fit])
            zf, zv = (a_k[fit] - mu) / sd, (a_k[held] - mu) / sd
            if method in C_FAMILY:
                wires = sc.wiring(sc.encode(zf, threshold), theta_sub[fit], C_FAMILY[method][0])
                pred = sc.decode(sc.numpy_drive(sc.encode(zv, threshold), wires), wires)[0]
            else:
                pred = linear_predict(method, zf, y[fit], zv, threshold, alpha)
            errors.append(float(sc.circular_error(theta_sub[held], pred).mean()))
        rank = (float(np.mean(errors)), threshold if threshold is not None else 0.0, alpha if alpha is not None else 0.0)
        if best is None or rank < best[0]:
            best = (rank, threshold, alpha)
    return best[1], best[2]


def fit_on_rows(method, ids, rows, folds, seed):
    """Fit on the chosen training rows; returns the test and training predictions."""
    theta, a, b = _W["theta"], _W["a"][:, ids], _W["b"][:, ids]
    threshold, alpha = inner_select(a[rows], theta[rows], folds, method)
    mu, sd = sc.fit_scaler(a[rows])
    x_k, z_k = (a[rows] - mu) / sd, (b - mu) / sd
    model = fit_model(method, x_k, sc.double_angle(theta[rows]), theta[rows], threshold, alpha)
    empty = np.array([], dtype=int)
    return model, threshold, alpha, z_k, model_predict(model, z_k, empty, "na", seed), model_predict(model, x_k, empty, "na", seed)


def job4a(job):
    theta = _W["theta"]
    rng = np.random.default_rng([job["seed"], job["n"], job["redraw"]])
    rows = draw_rows(theta, job["n"], rng)
    folds = inner_folds(job["n"], np.random.default_rng([job["seed"], job["redraw"], job["n"], 11]))
    out = []
    for method, k in job["ks"].items():
        ids = sc.random_ids(N_ALL, job["seed"], k)
        _, threshold, alpha, _, pred, train_pred = fit_on_rows(method, ids, rows, folds, job["seed"])
        test, train = float(sc.circular_error(theta, pred).mean()), float(sc.circular_error(theta[rows], train_pred).mean())
        out.append({"part": "a", "cfg": job["cfg"], "n": job["n"], "seed": job["seed"], "redraw": job["redraw"], "method": method, "k": k, "theta": threshold, "alpha": alpha, "test_mae_deg": test, "train_mae_deg": train, "train_minus_test_deg": train - test})
    return out


def job4b(job):
    theta = _W["theta"]
    keep = np.nonzero(~in_arc(theta, job["center"], job["width"]))[0]
    inside = in_arc(theta, job["center"], job["width"])
    folds = inner_folds(len(keep), np.random.default_rng([job["seed"], int(job["center"] * 10), int(job["width"] * 10), 13]))
    ids = sc.random_ids(N_ALL, job["seed"], 128)
    out = []
    for method in METHODS4:
        model, threshold, alpha, z_k, pred, train_pred = fit_on_rows(method, ids, keep, folds, job["seed"])
        error = sc.circular_error(theta, pred)
        zero_rows, zero_channels = None, None
        if method in C_FAMILY:
            raw = sc.numpy_drive(sc.encode(z_k[inside], model["threshold"]), model["wires"])
            zero_rows = int(np.sum(np.all(raw == 0, axis=1)))
            zero_channels = int(np.sum(np.bincount(model["wires"].ravel(), minlength=sc.N_CHANNELS) == 0))
        out.append({"part": "b", "width": job["width"], "center": job["center"], "seed": job["seed"], "method": method, "k": 128, "theta": threshold, "alpha": alpha, "n_train": len(keep), "n_in_arc": int(inside.sum()),
                    "test_mae_deg": float(error.mean()), "in_arc_mae_deg": float(error[inside].mean()), "out_arc_mae_deg": float(error[~inside].mean()), "train_mae_deg": float(sc.circular_error(theta[keep], train_pred).mean()),
                    "zero_drive_rows_in_arc": zero_rows, "zero_fan_channels": zero_channels})
    return out


def stage4_job(job):
    return job4a(job) if job["part"] == "a" else job4b(job)


def crossings(ns, deltas):
    found = []
    for i in range(len(ns) - 1):
        if deltas[i] == 0 or deltas[i] * deltas[i + 1] < 0:
            found.append(float(ns[i] + (ns[i + 1] - ns[i]) * deltas[i] / (deltas[i] - deltas[i + 1])))
    return found


def judged(pairs, value_of):
    """Paired t against 0 for each (constructive, linear, label) with Holm over the whole family."""
    items = []
    for c_name, l_name, label in pairs:
        test = margin_test(value_of(c_name, label) - value_of(l_name, label), 0.0)
        items.append({"constructive": c_name, "linear": l_name, "label": label, "C_mean": float(value_of(c_name, label).mean()), "L_mean": float(value_of(l_name, label).mean()), **test})
    for item, adjusted in zip(items, holm([i["p"] for i in items])):
        item.update(p_holm=adjusted, wins=bool(adjusted < 0.05 and item["ci_high"] < 0), loses=bool(adjusted < 0.05 and item["ci_low"] > 0))
    return items


def plot_samples(summary, constant_zero, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=160, sharey=True)
    for ax, cfg, title in zip(axes, ("k128", "matched"), ("k = 128 for every method", "Each method at its stage-3 k for T=5° (R 48, Rb 64, Rbz 64, C1 160, C3 128)")):
        for method, (color, marker, label) in STYLE4.items():
            items = sorted((s for s in summary if s["cfg"] == cfg and s["method"] == method), key=lambda s: s["n"])
            ax.errorbar([s["n"] for s in items], [s["test_mean"] for s in items], yerr=[s["test_std"] for s in items], color=color, marker=marker, ms=5, lw=2, capsize=3, label=label)
        ax.axhline(constant_zero, color=muted, lw=1, ls=":")
        ax.text(8, constant_zero * 0.9, f"{constant_zero:.2f}° always predict 0°", va="top", color=muted, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(NS_STAGE4, [str(n) for n in NS_STAGE4])
        ax.set_yticks([2, 5, 10, 20, 45], ["2", "5", "10", "20", "45"])
        ax.minorticks_off()
        ax.set_xlabel("Training rows n (log scale)", color=ink)
        ax.set_title(title, fontsize=10, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test MAE (degrees, log scale; mean ± SD across 10 seeds)", color=ink)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Few training rows: test set fixed, angles spread evenly, 5 redraws per seed", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "generalization_samples.png")
    plt.close(fig)


def plot_arcs(summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#0b0b0b"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), dpi=160, sharey=True)
    for ax, field, title in zip(axes, ("in", "out"), ("Inside the removed arc (never trained)", "Outside the removed arc")):
        for method, (color, marker, label) in STYLE4.items():
            items = sorted((s for s in summary if s["method"] == method), key=lambda s: s["width"])
            ax.errorbar([s["width"] for s in items], [s[f"{field}_mean"] for s in items], yerr=[s[f"{field}_std"] for s in items], color=color, marker=marker, ms=6, lw=2, capsize=3, label=label)
        ax.set_xticks(ARC_WIDTHS, [f"{w:g}°" for w in ARC_WIDTHS])
        ax.set_xlabel("Width of the removed arc", color=ink)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Test MAE (degrees; mean ± SD across 10 seeds, 8 arc centres)", color=ink)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Unseen angles at k=128: 60 held-out binned averages", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "generalization_arcs.png")
    plt.close(fig)


def stage4(args):
    configs = json.loads((HERE / "result_stage3.json").read_text(encoding="utf-8"))["configs"]["T5"]
    k_sets = {"k128": {m: 128 for m in METHODS4}, "matched": {m: configs[m]["k"] for m in METHODS4}}
    jobs = [{"part": "a", "cfg": cfg, "ks": ks, "n": n, "seed": s, "redraw": r} for cfg, ks in k_sets.items() for n in NS_STAGE4 for s in SEEDS for r in range(REDRAWS4)]
    jobs += [{"part": "b", "width": w, "center": c, "seed": s} for w in ARC_WIDTHS for c in ARC_CENTERS for s in SEEDS]
    rows = [row for batch in run_pool(stage4_job, jobs, args.data, args.workers, "jobs") for row in batch]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "result_stage4.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, restval="")
        writer.writeheader()
        writer.writerows(rows)

    part_a, part_b = [r for r in rows if r["part"] == "a"], [r for r in rows if r["part"] == "b"]

    def a_values(method, cfg, n, field="test_mae_deg"):
        by_seed = {}
        for r in part_a:
            if (r["method"], r["cfg"], r["n"]) == (method, cfg, n):
                by_seed.setdefault(r["seed"], []).append(r[field])
        return np.array([np.mean(by_seed[s]) for s in SEEDS])

    def b_values(method, width, field):
        by_seed = {}
        for r in part_b:
            if (r["method"], r["width"]) == (method, width):
                by_seed.setdefault(r["seed"], []).append(r[field])
        return np.array([np.mean(by_seed[s]) for s in SEEDS])

    summary_a = []
    for cfg in k_sets:
        for method in METHODS4:
            for n in NS_STAGE4:
                test = a_values(method, cfg, n)
                summary_a.append({"cfg": cfg, "method": method, "n": n, "k": k_sets[cfg][method], "test_mean": float(test.mean()), "test_std": float(test.std(ddof=1)), "train_mean": float(a_values(method, cfg, n, "train_mae_deg").mean()), "train_minus_test": float(a_values(method, cfg, n, "train_minus_test_deg").mean())})
    verdict_a = judged([(c, l, n) for c in CONSTRUCTIVE for l in LINEAR4 for n in (8, 16)], lambda m, n: a_values(m, "k128", n))
    advantage_a = [{"constructive": c, "n": n, "few_sample_advantage": all(i["wins"] for i in verdict_a if i["constructive"] == c and i["label"] == n), "wins_against": [i["linear"] for i in verdict_a if i["constructive"] == c and i["label"] == n and i["wins"]],
                    "loses_to": [i["linear"] for i in verdict_a if i["constructive"] == c and i["label"] == n and i["loses"]]} for c in CONSTRUCTIVE for n in (8, 16)]
    cross = {cfg: {f"{c}-{l}": crossings(NS_STAGE4, [float(a_values(c, cfg, n).mean() - a_values(l, cfg, n).mean()) for n in NS_STAGE4]) for c in CONSTRUCTIVE for l in LINEAR4} for cfg in k_sets}
    required = {cfg: {m: next((n for n in NS_STAGE4 if a_values(m, cfg, n).mean() <= 5.0), None) for m in METHODS4} for cfg in k_sets}

    summary_b = [{"method": m, "width": w, "in_mean": float(b_values(m, w, "in_arc_mae_deg").mean()), "in_std": float(b_values(m, w, "in_arc_mae_deg").std(ddof=1)), "out_mean": float(b_values(m, w, "out_arc_mae_deg").mean()), "out_std": float(b_values(m, w, "out_arc_mae_deg").std(ddof=1)),
                  "train_mean": float(b_values(m, w, "train_mae_deg").mean()), "n_train_mean": float(np.mean([r["n_train"] for r in part_b if r["width"] == w and r["method"] == m])), "n_in_arc_mean": float(np.mean([r["n_in_arc"] for r in part_b if r["width"] == w and r["method"] == m])),
                  **({"zero_drive_rows_in_arc_mean": float(np.mean([r["zero_drive_rows_in_arc"] for r in part_b if r["width"] == w and r["method"] == m])), "zero_fan_channels_mean": float(np.mean([r["zero_fan_channels"] for r in part_b if r["width"] == w and r["method"] == m])), "zero_fan_channels_max": max(r["zero_fan_channels"] for r in part_b if r["width"] == w and r["method"] == m)} if m in CONSTRUCTIVE else {})} for m in METHODS4 for w in ARC_WIDTHS]
    verdict_b = judged([(c, l, 45.0) for c in CONSTRUCTIVE for l in LINEAR4], lambda m, w: b_values(m, w, "in_arc_mae_deg"))
    advantage_b = [{"constructive": c, "extrapolation_advantage": all(i["wins"] for i in verdict_b if i["constructive"] == c), "wins_against": [i["linear"] for i in verdict_b if i["constructive"] == c and i["wins"]], "loses_to": [i["linear"] for i in verdict_b if i["constructive"] == c and i["loses"]]} for c in CONSTRUCTIVE]
    descriptive_b = {f"{c}-{l}": {str(w): {"in": float(b_values(c, w, "in_arc_mae_deg").mean() - b_values(l, w, "in_arc_mae_deg").mean()), "out": float(b_values(c, w, "out_arc_mae_deg").mean() - b_values(l, w, "out_arc_mae_deg").mean())} for w in ARC_WIDTHS} for c in CONSTRUCTIVE for l in LINEAR4}

    theta = _load_theta(args.data)
    constant_zero = float(sc.circular_error(theta, np.zeros_like(theta)).mean())
    payload = {"stage": 4, "k_sets": k_sets, "constant_zero_mae": constant_zero, "a": {"verdicts": verdict_a, "advantage": advantage_a, "summary": summary_a, "crossings": cross, "required_rows_for_5deg": required},
               "b": {"verdicts": verdict_b, "advantage": advantage_b, "summary": summary_b, "descriptive_differences": descriptive_b}}
    (HERE / "result_stage4.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_samples(summary_a, constant_zero, HERE)
    plot_arcs(summary_b, HERE)
    print("done", flush=True)


def check_stage4(data):
    theta = _W["theta"]
    assert sorted(draw_rows(theta, 60, np.random.default_rng(0)).tolist()) == list(range(60))
    picked = np.sort(theta[draw_rows(theta, 8, np.random.default_rng(1))])
    assert np.max(np.diff(picked)) < 45 and len(set(draw_rows(theta, 16, np.random.default_rng(2)).tolist())) == 16
    assert [f.tolist() for f in inner_folds(8, np.random.default_rng(0))] == [[i] for i in range(8)]
    assert sorted(np.concatenate(inner_folds(16, np.random.default_rng(0))).tolist()) == list(range(16)) and len(inner_folds(16, np.random.default_rng(0))) == 5
    assert in_arc(np.array([170.0, 10.0, 22.4, 23.0]), 0.0, 45.0).tolist() == [True, True, True, False]
    assert abs(crossings([8, 16, 24], [2.0, -2.0, -1.0])[0] - 12.0) < 1e-9 and crossings([8, 16], [2.0, 1.0]) == []
    ids = sc.random_ids(N_ALL, 0, 128)
    a, b = _W["a"][:, ids], _W["b"][:, ids]
    all_rows = np.arange(60)
    mu, sd = sc.fit_scaler(a)
    assert np.allclose((b - mu) / sd, _W["z"][:, ids], atol=1e-12) and np.allclose((a - mu) / sd, _W["x"][:, ids], atol=1e-12)  # float summation order differs on a sub-matrix
    theta_c, alpha_c = inner_select(a[all_rows], theta[all_rows], inner_folds(60, np.random.default_rng(0)), "C1")
    assert theta_c in THETAS and alpha_c is None
    theta_r, alpha_r = inner_select(a[all_rows], theta[all_rows], inner_folds(60, np.random.default_rng(0)), "R")
    assert theta_r is None and alpha_r in ALPHAS
    previous = {r["method"]: float(r["mae_deg"]) for r in csv.DictReader(PREVIOUS.open(encoding="utf-8")) if r["subset"] == "random" and int(r["k"]) == 128 and int(r["seed"]) == 0 and r["method"] in ("R", "C1")}
    r_model = fit_model("R", (a - mu) / sd, sc.double_angle(theta), theta, None, 10.0)
    assert abs(float(sc.circular_error(theta, model_predict(r_model, (b - mu) / sd, np.array([], dtype=int), "na", 0)).mean()) - previous["R"]) <= 1e-6
    c_model = fit_model("C1", (a - mu) / sd, sc.double_angle(theta), theta, 1.0, None)
    assert abs(float(sc.circular_error(theta, model_predict(c_model, (b - mu) / sd, np.array([], dtype=int), "na", 0)).mean()) - previous["C1"]) <= 1e-6
    print("stage 4 sampling, folds, arcs, crossings and full-data reproduction OK", flush=True)


# --------------------------------------------------------------------- stage 5
PHI360 = 22.5 * np.arange(sc.N_CHANNELS)
OPPONENTS5 = ("R", "Rb", "Rbz", "Rb-sign")
METHODS5 = (*OPPONENTS5, "C1", "C3")
REF_TAUS = (20, 50, 100, 200)
REF_WINDOWS = (0, 100, 200, 300)
REF_ALPHAS = tuple(10.0 ** e for e in range(7))
NONINFERIOR_MARGIN = 2.0
BOOTSTRAPS5 = 10000
BLOCK_TRIALS = 10


def circular360(true, pred):
    return np.abs((np.asarray(pred) - np.asarray(true) + 180) % 360 - 180)


def direction_deg(v):
    return np.mod(np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), 360)


def unit_vector(angle):
    return np.c_[np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]


def exp_smooth(counts, tau_ms, bin_ms=10.0):
    a = float(np.exp(-bin_ms / tau_ms))
    return lfilter([1.0 - a], [1.0, -a], counts, axis=0)


def ridge_primal(x, y, alpha):
    ym = y.mean(0)
    return np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - ym)), ym


def wiring360(spikes, angle, width):
    rad = np.deg2rad(angle)
    psi = np.mod(np.rad2deg(np.arctan2(spikes.T @ np.sin(rad), spikes.T @ np.cos(rad))), 360)
    nearest = np.rint(psi / 22.5).astype(int) % sc.N_CHANNELS
    offsets = [0] if width == 1 else [-1, 0, 1]
    return np.column_stack([(nearest + o) % sc.N_CHANNELS for o in offsets])


def decode360(raw, wires):
    fan = np.bincount(wires.ravel(), minlength=sc.N_CHANNELS)
    drive = np.divide(raw, fan, out=np.zeros_like(raw, dtype=float), where=fan > 0)
    return np.mod(np.rad2deg(np.angle(drive @ np.exp(1j * np.deg2rad(PHI360)))), 360)


def grid5(method):
    if method == "R":
        return [(None, a) for a in ALPHAS]
    if method in C_FAMILY:
        return [(t, None) for t in THETAS]
    return [(t, a) for t in THETAS for a in ALPHAS]


def predict360(method, z_fit, angle_fit, z_eval, threshold, alpha, use_engine=False):
    if method in C_FAMILY:
        wires = wiring360(sc.encode(z_fit, threshold), angle_fit, C_FAMILY[method][0])
        spikes = sc.encode(z_eval, threshold)
        raw = sc.numpy_drive(spikes, wires)
        if use_engine:
            assert np.array_equal(sc.engine_drive(spikes, wires), raw), method
        return decode360(raw, wires)
    y = unit_vector(angle_fit)
    if method == "R":
        x_fit, x_eval = z_fit, z_eval
    else:
        s_fit, s_eval = sc.encode(z_fit, threshold).astype(float), sc.encode(z_eval, threshold).astype(float)
        x_fit, x_eval = (s_fit, s_eval) if method != "Rbz" else sc.rb_z(s_fit, s_eval)
    w, b = ridge_primal(x_fit, y, alpha)
    if method == "Rb-sign":
        w = np.sign(w)
        b = (y - x_fit @ w).mean(0)
    p = x_eval @ w + b
    return np.mod(np.rad2deg(np.arctan2(p[:, 1], p[:, 0])), 360)


def load_mcmaze():
    sys.path.insert(0, str(REPO / "experiments" / "nlb_regression" / "preflight"))
    import common

    units, vel, vts, starts, stops, splits = common.load_session(common.NWB)
    X, y, _ = common.build_features(units, vel, vts, starts, stops, splits)
    centers = 0.5 * (np.arange(0.0, float(vts[-1]) + common.BIN, common.BIN)[:-1] + np.arange(0.0, float(vts[-1]) + common.BIN, common.BIN)[1:])
    assert len(centers) == len(y)
    order = np.argsort(starts, kind="stable")
    trial = np.full(len(y), -1, dtype=int)
    for rank, index in enumerate(order):
        trial[(centers >= starts[index]) & (centers < stops[index])] = rank
    assert len(order) == 100
    return {"counts": np.asarray(X[:, :len(units)], dtype=float), "velocity": np.asarray(y, dtype=float), "trial": trial, "n_units": len(units)}


def time_folds():
    return [np.arange(i, i + BLOCK_TRIALS) for i in range(0, 50, BLOCK_TRIALS)]


def r2_per_axis(y, pred):
    return (1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist()


def rmse_all(y, pred):
    return float(np.sqrt(((y - pred) ** 2).mean()))


def lagged(rates, window_ms):
    lags = [lag // 10 for lag in range(0, window_ms + 1, 100)]
    parts = []
    for lag in lags:
        shifted = np.zeros_like(rates)
        shifted[lag:] = rates[:len(rates) - lag] if lag else rates
        parts.append(shifted)
    return np.concatenate(parts, axis=1)


def fit_ref(data):
    """Velocity ridge chosen by temporal CV on the first 50 trials only."""
    counts, velocity, trial = data["counts"], data["velocity"], data["trial"]
    best = None
    table = []
    build = (trial >= 0) & (trial < 50)
    for tau in REF_TAUS:
        rates = exp_smooth(counts, tau)
        for window in REF_WINDOWS:
            features = lagged(rates, window)
            preds = {a: np.zeros((len(trial), 2)) for a in REF_ALPHAS}
            for held_trials in time_folds():
                held = np.isin(trial, held_trials)
                fit = build & ~held
                mu, sd = sc.fit_scaler(features[fit])
                x_fit, x_val = (features[fit] - mu) / sd, (features[held] - mu) / sd
                ym = velocity[fit].mean(0)
                gram, cross = x_fit.T @ x_fit, x_fit.T @ (velocity[fit] - ym)
                for alpha in REF_ALPHAS:
                    preds[alpha][held] = x_val @ np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross) + ym
            for alpha in REF_ALPHAS:
                score = rmse_all(velocity[build], preds[alpha][build])
                table.append({"tau_ms": tau, "window_ms": window, "alpha": alpha, "cv_rmse": score})
                if best is None or score < best["cv_rmse"]:
                    best = {"tau_ms": tau, "window_ms": window, "alpha": alpha, "cv_rmse": score, "cv_r2": r2_per_axis(velocity[build], preds[alpha][build])}
    features = lagged(exp_smooth(counts, best["tau_ms"]), best["window_ms"])
    deploy = trial >= 50
    mu, sd = sc.fit_scaler(features[build])
    w, ym = ridge_primal((features[build] - mu) / sd, velocity[build], best["alpha"])
    predicted = (features - mu) / sd @ w + ym
    fold_mean = np.zeros((len(trial), 2))
    for held_trials in time_folds():
        held = np.isin(trial, held_trials)
        fold_mean[held] = velocity[build & ~held].mean(0)
    best.update(cv_mean_prediction_rmse=rmse_all(velocity[build], fold_mean[build]), deploy_rmse=rmse_all(velocity[deploy], predicted[deploy]), deploy_r2=r2_per_axis(velocity[deploy], predicted[deploy]),
                deploy_mean_prediction_rmse=rmse_all(velocity[deploy], np.tile(velocity[build].mean(0), (int(deploy.sum()), 1))))
    return best, predicted, table


def select5(data, rates, speed, angle):
    """theta and alpha per method, from temporal CV on the first 50 trials only."""
    trial = data["trial"]
    build_all = (trial >= 0) & (trial < 50)
    scores = {}
    for held_trials in time_folds():
        held = np.isin(trial, held_trials)
        fit_all = build_all & ~held
        threshold_speed = float(np.median(speed[fit_all]))
        mu, sd = sc.fit_scaler(rates[fit_all])
        fit, val = fit_all & (speed >= threshold_speed), held & (speed >= threshold_speed)
        z_fit, z_val = (rates[fit] - mu) / sd, (rates[val] - mu) / sd
        for method in METHODS5:
            for threshold, alpha in grid5(method):
                error = circular360(angle[val], predict360(method, z_fit, angle[fit], z_val, threshold, alpha))
                scores.setdefault((method, threshold, alpha), []).append(float(error.mean()))
    chosen = {}
    for (method, threshold, alpha), values in scores.items():
        rank = (float(np.mean(values)), threshold if threshold is not None else 0.0, alpha if alpha is not None else 0.0)
        if method not in chosen or rank < chosen[method]["rank"]:
            chosen[method] = {"rank": rank, "theta": threshold, "alpha": alpha, "cv_mae": rank[0]}
    return {m: {k: v for k, v in c.items() if k != "rank"} for m, c in chosen.items()}


def noninferiority(boot_diffs):
    return min(1.0, 2 * (int(np.sum(boot_diffs > NONINFERIOR_MARGIN)) + 1) / (len(boot_diffs) + 1))


def ols_slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def block_bootstrap(rng, blocks):
    """Resample trial positions within each block; returns index arrays, shape (B, n_trials)."""
    groups = [np.nonzero(blocks == b)[0] for b in np.unique(blocks)]
    return np.column_stack([g[rng.integers(0, len(g), (BOOTSTRAPS5, len(g)))] for g in groups])


def plot_mcmaze(results, chance_constant, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    style = {"R": ("#2a78d6", "o"), "Rb": ("#eb6834", "s"), "Rbz": ("#e87ba4", "v"), "Rb-sign": ("#008300", "P"), "C1": ("#1baf7a", "^"), "C3": ("#eda100", "D")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=160)
    ordered = sorted(METHODS5, key=lambda m: results[m]["mae"])
    for position, method in enumerate(ordered):
        item = results[method]
        axes[0].errorbar([item["mae"]], [position], xerr=[[item["mae"] - item["ci_low"]], [item["ci_high"] - item["mae"]]], color=style[method][0], marker=style[method][1], ms=8, capsize=3, ls="none")
    axes[0].set_yticks(range(len(ordered)), ordered)
    axes[0].invert_yaxis()
    axes[0].axvline(chance_constant, color=muted, lw=1, ls=":")
    axes[0].text(chance_constant - 0.3, 1.5, f"best constant direction {chance_constant:.1f}°", color=muted, fontsize=8, ha="right", va="center")
    axes[0].set_xlabel("Deployment MAE of hand direction (degrees; trial bootstrap 95% CI)", color=ink)
    axes[0].set_title("50 deployment trials, fast bins only", fontsize=11, color=ink)
    for method in METHODS5:
        axes[1].plot(range(1, 6), results[method]["block_mae"], color=style[method][0], marker=style[method][1], ms=6, lw=2, label=method)
    axes[1].set_xticks(range(1, 6))
    axes[1].set_xlabel("Deployment block (10 trials each, no model update)", color=ink)
    axes[1].set_ylabel("Direction MAE (degrees)", color=ink)
    axes[1].set_title("Within-session change, not cross-day drift", fontsize=11, color=ink)
    axes[1].legend(frameon=False, fontsize=9, ncols=3, loc="upper center")
    axes[1].margins(y=0.25)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same recipe on MC_Maze small (motor cortex, one session, 142 units)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "generalization_mcmaze.png")
    plt.close(fig)


def stage5(args):
    data = load_mcmaze()
    ref, ref_pred, ref_table = fit_ref(data)
    print("REF", ref, flush=True)
    trial, velocity = data["trial"], data["velocity"]
    speed, angle = np.hypot(velocity[:, 0], velocity[:, 1]), direction_deg(velocity)
    rates = exp_smooth(data["counts"], ref["tau_ms"])
    chosen = select5(data, rates, speed, angle)
    print("chosen", chosen, flush=True)
    build_all = (trial >= 0) & (trial < 50)
    speed_threshold = float(np.median(speed[build_all]))
    mu, sd = sc.fit_scaler(rates[build_all])
    fit, deploy = build_all & (speed >= speed_threshold), (trial >= 50) & (speed >= speed_threshold)
    z_fit, z_deploy = (rates[fit] - mu) / sd, (rates[deploy] - mu) / sd
    errors = {m: circular360(angle[deploy], predict360(m, z_fit, angle[fit], z_deploy, chosen[m]["theta"], chosen[m]["alpha"], use_engine=True)) for m in METHODS5}
    errors["REF_direction"] = circular360(angle[deploy], direction_deg(ref_pred[deploy]))
    print("engine == numpy on every evaluated deployment bin", flush=True)
    candidates = np.arange(360.0)
    best_constant = float(candidates[np.argmin([circular360(angle[fit], c).mean() for c in candidates])])
    errors["best_constant"] = circular360(angle[deploy], best_constant)
    deploy_trials = trial[deploy]
    trials = np.array(sorted(set(deploy_trials.tolist())))
    excluded = sorted(set(range(50, 100)) - set(trials.tolist()))
    trial_mae = {m: np.array([errors[m][deploy_trials == t].mean() for t in trials]) for m in errors}
    n_bins = np.array([int(np.sum(deploy_trials == t)) for t in trials])
    blocks = (trials - 50) // BLOCK_TRIALS + 1

    rng = np.random.default_rng(20261109)
    picks = rng.integers(0, len(trials), (BOOTSTRAPS5, len(trials)))
    interval = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    verdicts = []
    for c_name in ("C1", "C3"):
        for opponent in OPPONENTS5:
            delta = trial_mae[c_name] - trial_mae[opponent]
            boot = delta[picks].mean(1)
            low, high = interval(boot)
            verdicts.append({"constructive": c_name, "opponent": opponent, "C_mae": float(trial_mae[c_name].mean()), "L_mae": float(trial_mae[opponent].mean()), "delta": float(delta.mean()), "ci_low": low, "ci_high": high, "p": noninferiority(boot), "non_inferior_unadjusted": bool(high <= NONINFERIOR_MARGIN)})
    for item, adjusted in zip(verdicts, holm([v["p"] for v in verdicts])):
        item.update(p_holm=adjusted, non_inferior=bool(adjusted < 0.05))
    overall = {c: all(v["non_inferior"] for v in verdicts if v["constructive"] == c) for c in ("C1", "C3")}

    within = block_bootstrap(rng, blocks)
    results, slopes = {}, []
    for method in errors:
        values = trial_mae[method]
        boot_mean = values[picks].mean(1)
        boot_slope = np.array([ols_slope(blocks[row], values[row]) for row in within])
        results[method] = {"mae": float(values.mean()), "ci_low": interval(boot_mean)[0], "ci_high": interval(boot_mean)[1], "block_mae": [float(values[blocks == b].mean()) for b in range(1, 6)],
                           "slope_per_block": ols_slope(blocks, values), "slope_ci_low": interval(boot_slope)[0], "slope_ci_high": interval(boot_slope)[1], "cv_mae": chosen[method]["cv_mae"] if method in chosen else None,
                           "theta": chosen[method]["theta"] if method in chosen else None, "alpha": chosen[method]["alpha"] if method in chosen else None}
    for c_name in ("C1", "C3"):
        for opponent in OPPONENTS5:
            delta = trial_mae[c_name] - trial_mae[opponent]
            boot = np.array([ols_slope(blocks[row], delta[row]) for row in within])
            slopes.append({"constructive": c_name, "opponent": opponent, "slope_difference": ols_slope(blocks, delta), "ci_low": interval(boot)[0], "ci_high": interval(boot)[1]})

    rows = [{"method": m, "trial": int(t), "block": int(b), "n_eval_bins": int(n), "mae_deg": float(v)} for m in trial_mae for t, b, n, v in zip(trials, blocks, n_bins, trial_mae[m])]
    with (HERE / "result_stage5.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {"stage": 5, "ref": ref, "ref_grid": ref_table, "preflight_background": {"ridge_rmse": 179.26, "mean_rmse": 197.54, "note": "different split"}, "speed_threshold": speed_threshold, "tau_ms": ref["tau_ms"],
               "n_fit_bins": int(fit.sum()), "n_deploy_bins": int(deploy.sum()), "excluded_trials": excluded, "chance": {"theoretical": 90.0, "best_constant_direction": best_constant, "best_constant_mae": results["best_constant"]["mae"]},
               "chosen": chosen, "verdicts_5a": verdicts, "overall_non_inferior_5a": overall, "results": results, "slope_differences_5b": slopes}
    (HERE / "result_stage5.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_mcmaze({m: results[m] for m in METHODS5}, results["best_constant"]["mae"], HERE)
    print(json.dumps({k: payload[k] for k in ("chance", "n_fit_bins", "n_deploy_bins", "excluded_trials", "overall_non_inferior_5a")}), flush=True)


def check_stage5():
    impulse = np.zeros((20, 1))
    impulse[5] = 1.0
    smoothed = exp_smooth(impulse, 50.0)
    a = np.exp(-10 / 50)
    assert np.all(smoothed[:5] == 0) and abs(smoothed[5, 0] - (1 - a)) < 1e-12 and abs(smoothed[8, 0] - (1 - a) * a ** 3) < 1e-12
    assert circular360(350.0, 10.0) == 20.0
    angles = np.arange(0.0, 360.0, 10.0)
    fires = (circular360(angles, 90.0) < 40).astype(int)[:, None]
    assert wiring360(fires, angles, 1).tolist() == [[4]] and wiring360(fires, angles, 3).tolist() == [[3, 4, 5]]
    for channel in range(16):
        assert circular360(PHI360[channel], decode360(np.eye(16)[[channel]], np.arange(16)[:, None])[0]) < 1e-9
    x = np.random.default_rng(0).normal(size=(40, 5))
    y = np.random.default_rng(1).normal(size=(40, 2))
    assert np.allclose(ridge_primal(x, y, 3.0)[0], ridge_weights(x, y, 3.0)[0], atol=1e-9)
    assert noninferiority(np.zeros(9)) == 0.2 and noninferiority(np.full(9, 3.0)) == 1.0
    assert abs(ols_slope(np.array([1, 2, 3]), np.array([2.0, 4.0, 6.0])) - 2.0) < 1e-9
    assert [f.tolist() for f in time_folds()][1] == list(range(10, 20)) and len(time_folds()) == 5
    assert lagged(np.arange(50.0)[:, None], 100).shape == (50, 2) and lagged(np.arange(50.0)[:, None], 100)[20, 1] == 10.0 and lagged(np.arange(50.0)[:, None], 100)[3, 1] == 0.0

    data = load_mcmaze()
    trial = data["trial"]
    assert data["n_units"] == 142 and sorted(set(trial[trial >= 0].tolist())) == list(range(100))
    velocity = data["velocity"]
    rates = exp_smooth(data["counts"], 50.0)
    build = (trial >= 0) & (trial < 50)
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    fast = build & (speed >= np.median(speed[build]))
    mu, sd = sc.fit_scaler(rates[build])
    z_fit = (rates[fast] - mu) / sd
    z_eval = z_fit[:300]
    for method in ("C1", "C3"):
        predict360(method, z_fit, direction_deg(velocity[fast]), z_eval, 0.5, None, use_engine=True)
    for method in OPPONENTS5:
        assert predict360(method, z_fit, direction_deg(velocity[fast]), z_eval, 0.5, 10.0).shape == (300,)
    print("stage 5 smoothing, 360-degree recipe, ridge, folds, statistics and engine == numpy OK", flush=True)


# --------------------------------------------------------------------- stage 5c
STRINGER_TAGS = ("GT1_2019_04_17_1", "GT2_2019_04_17_1", "GT3_2019_04_17_1", "TX38_2019_05_02_2", "TX39_2019_05_02_1", "TX40_2019_05_02_1")
PRIMARY_TAGS = STRINGER_TAGS[1:]  # GT1 is almost certainly the calibration session the recipe was developed on
KS_5C = (128, 1024)
METHODS5C = ("R", "Rb", "Rbz", "C1", "C3")
MARGIN_5C = 1.0
PICKLE_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
                  ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("_codecs", "encode")}
_W5 = {}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in PICKLE_ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def load_restricted(path):
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        reader = np.lib.format.read_array_header_1_0 if version[0] == 1 else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(handle)
        assert dtype.hasobject and shape == (), (shape, dtype)
        return RestrictedUnpickler(handle, encoding="latin1").load().item()


def prepare_stringer(root):
    """Keep only trials x neurons responses and the stimulus; memory-mappable by the workers."""
    prepared = Path(root) / "prepared"
    prepared.mkdir(exist_ok=True)
    for tag in STRINGER_TAGS:
        if (prepared / f"{tag}_sresp.npy").exists() and (prepared / f"{tag}_theta.npy").exists():
            continue
        data = load_restricted(Path(root) / f"gratings_static_{tag}" / f"gratings_static_{tag}.npy")
        np.save(prepared / f"{tag}_sresp.npy", np.asarray(data["sresp"].T, dtype=np.float32))
        np.save(prepared / f"{tag}_theta.npy", np.mod(np.rad2deg(np.asarray(data["istim"], dtype=float).ravel()), 180))
        print("prepared", tag, flush=True)
    return prepared


def init_worker5(prepared):
    for tag in STRINGER_TAGS:
        _W5[tag] = (np.load(Path(prepared) / f"{tag}_sresp.npy", mmap_mode="r"), np.load(Path(prepared) / f"{tag}_theta.npy"))


def ridge_path(x, y, alphas):
    ym = y.mean(0)
    gram, cross = x.T @ x, x.T @ (y - ym)
    return {a: (np.linalg.solve(gram + a * np.eye(gram.shape[0]), cross), ym) for a in alphas}


def session_subset(tag, seed, k):
    responses, theta = _W5[tag]
    columns = np.sort(sc.random_ids(responses.shape[1], seed, k))
    return np.asarray(responses[:, columns], dtype=float), theta


def cv_job5c(job):
    data, theta = session_subset(job["tag"], job["seed"], job["k"])
    n_train = len(theta) // 2
    data, angle = data[:n_train], theta[:n_train]
    y = sc.double_angle(angle)
    scores = {}

    def record(key, held, pred):
        scores.setdefault(key, []).append(float(sc.circular_error(angle[held], pred).mean()))

    for held in np.array_split(np.arange(n_train), 5):
        fit = np.setdiff1d(np.arange(n_train), held)
        mu, sd = sc.fit_scaler(data[fit])
        zf, zv = (data[fit] - mu) / sd, (data[held] - mu) / sd
        for alpha, (w, b) in ridge_path(zf, y[fit], ALPHAS).items():
            record(("R", None, alpha), held, to_angle(zv @ w + b))
        for threshold in THETAS:
            s_fit, s_val = sc.encode(zf, threshold).astype(float), sc.encode(zv, threshold).astype(float)
            for alpha, (w, b) in ridge_path(s_fit, y[fit], ALPHAS).items():
                record(("Rb", threshold, alpha), held, to_angle(s_val @ w + b))
            s_mu, s_sd = sc.fit_scaler(s_fit)
            for alpha, (w, b) in ridge_path((s_fit - s_mu) / s_sd, y[fit], ALPHAS).items():
                record(("Rbz", threshold, alpha), held, to_angle((s_val - s_mu) / s_sd @ w + b))
            for name in ("C1", "C3"):
                wires = sc.wiring(s_fit.astype(int), angle[fit], C_FAMILY[name][0])
                record((name, threshold, None), held, sc.decode(sc.numpy_drive(s_val.astype(int), wires), wires)[0])
    return job | {"scores": {key: float(np.mean(values)) for key, values in scores.items()}}


def pick_params(means, tags, k, method):
    candidates = {}
    for (tag, key_k, m, threshold, alpha), value in means.items():
        if tag in tags and key_k == k and m == method:
            candidates.setdefault((threshold, alpha), []).append(value)
    assert all(len(v) == len(tags) for v in candidates.values())
    return min(candidates, key=lambda p: (float(np.mean(candidates[p])), p[0] if p[0] is not None else 0.0, p[1] if p[1] is not None else 0.0))


def test_job5c(job):
    tag, seed, k = job["tag"], job["seed"], job["k"]
    data, theta = session_subset(tag, seed, k)
    n_train = len(theta) // 2
    train, test = data[:n_train], data[n_train:]
    angle, target = theta[:n_train], theta[n_train:]
    mu, sd = sc.fit_scaler(train)
    x_k, z_k = (train - mu) / sd, (test - mu) / sd
    y = sc.double_angle(angle)
    cache, rows = {}, []
    for selection, params in job["params"].items():
        for method, (threshold, alpha) in params.items():
            key = (method, threshold, alpha)
            if key not in cache:
                if method in ("C1", "C3"):
                    s_fit, s_eval = sc.encode(x_k, threshold), sc.encode(z_k, threshold)
                    wires = sc.wiring(s_fit, angle, C_FAMILY[method][0])
                    raw = sc.numpy_drive(s_eval, wires)
                    if k == 128 or seed == 0:
                        assert np.array_equal(sc.engine_drive(s_eval, wires, seed=seed), raw), (tag, method, k, seed)
                    pred = sc.decode(raw, wires)[0]
                else:
                    if method == "R":
                        fit, ev = x_k, z_k
                    else:
                        fit, ev = sc.encode(x_k, threshold).astype(float), sc.encode(z_k, threshold).astype(float)
                        if method == "Rbz":
                            fit, ev = sc.rb_z(fit, ev)
                    w, b = ridge_primal(fit, y, alpha)
                    pred = to_angle(ev @ w + b)
                cache[key] = float(sc.circular_error(target, pred).mean())
            rows.append({"tag": tag, "seed": seed, "k": k, "selection": selection, "method": method, "theta": threshold, "alpha": alpha, "test_mae_deg": cache[key]})
    return rows


def run_pool5c(function, jobs, prepared, workers, label):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker5, initargs=(str(prepared),)) as pool:
        results = []
        for done, row in enumerate(pool.map(function, jobs), 1):
            results.append(row)
            if done % 20 == 0 or done == len(jobs):
                print(f"{label}: {done}/{len(jobs)}", flush=True)
    return results


def verdict_5c(ci_low, ci_high, significant):
    if significant and ci_high <= MARGIN_5C:
        return "non-inferior"
    if significant and ci_low > MARGIN_5C:
        return "worse"
    return "undetermined"


def plot_5c(animal_mae, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#0b0b0b"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), dpi=160)
    for ax, k in zip(axes, KS_5C):
        for offset, (method, (color, marker, label)) in zip(np.linspace(-0.24, 0.24, 5), STYLE4.items()):
            ax.plot(np.arange(len(STRINGER_TAGS)) + offset, [animal_mae[tag, k, method] for tag in STRINGER_TAGS], ls="none", color=color, marker=marker, ms=7, label=label)
        ax.set_xticks(range(len(STRINGER_TAGS)), [t.split("_")[0] + ("*" if t not in PRIMARY_TAGS else "") for t in STRINGER_TAGS])
        ax.set_title(f"k = {k}", fontsize=11, color=ink)
        ax.set_xlabel("Animal (* = calibration session, excluded from the main test)", color=ink)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Single-trial test MAE (degrees; mean of 10 neuron subsets)", color=ink)
    axes[0].legend(frameon=False, fontsize=9, ncols=5, loc="lower center")
    fig.suptitle("Single-trial orientation decoding, hyperparameters chosen on the other five animals (later half of each session)", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(out / "generalization_singletrial.png")
    plt.close(fig)


def stage5c(args):
    prepared = prepare_stringer(args.stringer_dir)
    jobs = [{"tag": t, "seed": s, "k": k} for t in STRINGER_TAGS for k in KS_5C for s in SEEDS]
    cv_rows = run_pool5c(cv_job5c, jobs, prepared, args.workers, "cv")
    pooled = {}
    for row in cv_rows:
        for (method, threshold, alpha), value in row["scores"].items():
            pooled.setdefault((row["tag"], row["k"], method, threshold, alpha), []).append(value)
    means = {key: float(np.mean(values)) for key, values in pooled.items()}
    assert all(len(v) == len(SEEDS) for v in pooled.values())
    chosen = {tag: {k: {"loao": {m: pick_params(means, [t for t in STRINGER_TAGS if t != tag], k, m) for m in METHODS5C}, "within": {m: pick_params(means, [tag], k, m) for m in METHODS5C}} for k in KS_5C} for tag in STRINGER_TAGS}
    test_jobs = [job | {"params": chosen[job["tag"]][job["k"]]} for job in jobs]
    rows = [row for batch in run_pool5c(test_job5c, test_jobs, prepared, args.workers, "test") for row in batch]
    with (HERE / "result_stage5c.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def animal(tag, k, method, selection):
        values = [r["test_mae_deg"] for r in rows if (r["tag"], r["k"], r["method"], r["selection"]) == (tag, k, method, selection)]
        assert len(values) == len(SEEDS)
        return float(np.mean(values))

    def compare(tags, k, selection):
        pairs = [(c, l) for c in ("C1", "C3") for l in LINEAR4]
        tests = [margin_test(np.array([animal(t, k, c, selection) - animal(t, k, l, selection) for t in tags]), MARGIN_5C) for c, l in pairs]
        return [{"constructive": c, "linear": l, "C_mae": float(np.mean([animal(t, k, c, selection) for t in tags])), "L_mae": float(np.mean([animal(t, k, l, selection) for t in tags])), **test, "p_holm": p,
                 "verdict": verdict_5c(test["ci_low"], test["ci_high"], p < 0.05), "verdict_unadjusted": verdict_5c(test["ci_low"], test["ci_high"], test["p"] < 0.05)} for (c, l), test, p in zip(pairs, tests, holm([t["p"] for t in tests]))]

    verdicts = compare(PRIMARY_TAGS, 128, "loao")
    overall = {c: ("supported" if all(v["verdict"] == "non-inferior" for v in verdicts if v["constructive"] == c) else ("not supported" if any(v["verdict"] == "worse" for v in verdicts if v["constructive"] == c) else "undetermined")) for c in ("C1", "C3")}
    sensitivity = {"all_six_loao_k128": compare(STRINGER_TAGS, 128, "loao"), "primary_within_k128": compare(PRIMARY_TAGS, 128, "within"), "primary_loao_k1024": compare(PRIMARY_TAGS, 1024, "loao")}
    table = [{"tag": t, "k": k, "selection": s, "method": m, "mae": animal(t, k, m, s), "theta": next(r["theta"] for r in rows if (r["tag"], r["k"], r["method"], r["selection"]) == (t, k, m, s)), "alpha": next(r["alpha"] for r in rows if (r["tag"], r["k"], r["method"], r["selection"]) == (t, k, m, s))} for t in STRINGER_TAGS for k in KS_5C for s in ("loao", "within") for m in METHODS5C]
    sizes = {t: {"trials": int(np.load(prepared / f"{t}_theta.npy").size), "neurons": int(np.load(prepared / f"{t}_sresp.npy", mmap_mode="r").shape[1])} for t in STRINGER_TAGS}
    payload = {"stage": "5c", "note": "criteria added by the executor before any decoding result; not in the original spec", "family": "C1,C3 x R,Rb,Rbz; five animals excluding GT1; LOAO; k=128", "margin": MARGIN_5C, "sizes": sizes,
               "verdicts": verdicts, "overall": overall, "descriptive": sensitivity, "animal_table": table, "chosen": {t: {str(k): v for k, v in c.items()} for t, c in chosen.items()}}
    (HERE / "result_stage5c.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot_5c({(r["tag"], r["k"], r["method"]): r["mae"] for r in table if r["selection"] == "loao"}, HERE)
    print("done", flush=True)


def check_stage5c(root):
    import io

    class Evil:
        def __reduce__(self):
            return (print, ("should never run",))

    try:
        RestrictedUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()
        raise AssertionError("restricted unpickler accepted a non-numpy callable")
    except pickle.UnpicklingError:
        pass
    array = np.arange(6.0).reshape(2, 3)
    assert np.array_equal(RestrictedUnpickler(io.BytesIO(pickle.dumps(array, protocol=2)), encoding="latin1").load(), array)
    x = np.random.default_rng(0).normal(size=(60, 4))
    y = np.random.default_rng(1).normal(size=(60, 2))
    assert np.allclose(ridge_path(x, y, [3.0])[3.0][0], ridge_primal(x, y, 3.0)[0])
    means = {("a", 128, "R", None, 1.0): 2.0, ("a", 128, "R", None, 10.0): 9.0, ("b", 128, "R", None, 1.0): 2.0, ("b", 128, "R", None, 10.0): 1.0, ("c", 128, "R", None, 1.0): 50.0, ("c", 128, "R", None, 10.0): 1.0}
    assert pick_params(means, ["a", "b"], 128, "R") == (None, 1.0) and pick_params(means, ["b", "c"], 128, "R") == (None, 10.0)
    assert verdict_5c(-1.0, 0.5, True) == "non-inferior" and verdict_5c(1.5, 3.0, True) == "worse" and verdict_5c(1.5, 3.0, False) == "undetermined" and verdict_5c(0.5, 1.5, False) == "undetermined"
    assert len(PRIMARY_TAGS) == 5 and not any(t.startswith("GT1") for t in PRIMARY_TAGS)
    print("stage 5c restricted loader, ridge path, leave-one-animal-out selection and verdicts OK", flush=True)
    if root:
        prepared = prepare_stringer(root)
        init_worker5(prepared)
        assert _W5[STRINGER_TAGS[0]][0].shape[1] == N_ALL
        data, theta = session_subset(STRINGER_TAGS[1], 0, 128)
        n_train = len(theta) // 2
        mu, sd = sc.fit_scaler(data[:n_train])
        fit, ev = sc.encode((data[:n_train] - mu) / sd, 1.0), sc.encode((data[n_train:] - mu) / sd, 1.0)[:200]
        for name in ("C1", "C3"):
            wires = sc.wiring(fit, theta[:n_train], C_FAMILY[name][0])
            assert np.array_equal(sc.engine_drive(ev, wires), sc.numpy_drive(ev, wires)), name
        assert 0 <= theta.min() and theta.max() < 180
        print("stage 5c prepared data, GT1 has 23,589 neurons, engine == numpy OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5], default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--part", choices=["5c"], default=None, help="run part 5c instead of stages 5a/5b; needs --stringer-dir")
    parser.add_argument("--stringer-dir", default=None, help="folder holding the six downloaded gratings_static recordings")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck(args)
        check_stage5c(args.stringer_dir)
    elif args.part == "5c":
        stage5c(args)
    else:
        {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5}[args.stage](args)


if __name__ == "__main__":
    main()
