"""Task 2: construction, inference and bit costs of NB / NB-q4 next to C and ridge, single-trial k=128.

Reuses constructive_advantage's cost rules; only the ridge solve term is primal here (n > k), with the
original dual term as a sensitivity column. NB rules are added in the same counting style (README item 6-7).

    python experiments/threshold_limit/build_cost/build_cost.py --data-dir <stringer_single_trial>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import threshold_limit as t  # noqa: E402  (also puts constructive_advantage on the path)

import numpy as np  # noqa: E402

ca, sc = t.ca, t.sc
METHODS = ("R", "Rb", "Rb-q4", "Rb-s1", "C1", "C3", "NB", "NB-q4")
RIDGE = ("R", "Rb", "Rb-q4", "Rb-s1")
VARIANT = {"Rb-q4": 4, "Rb-s1": "s1"}
CH = sc.N_CHANNELS


def dual_term(n, k):
    return n * n * k + n ** 3 / 3 + 2 * n * n + 2 * n * k


def primal_term(n, k):
    return n * k * k + k ** 3 / 3 + 2 * k * k + 2 * n * k


def build_ops(method, k, params, active, n, form):
    """(adds, muls) to build one model; NB rules are this task's addition, the rest is construction_ops()."""
    if method in ("NB", "NB-q4"):
        add, mul = 2 * n * k + n * k, n * k + 2 * k  # z-score, binarise (as for Rb)
        add += n * active + n + CH * k + CH + CH * k + 2 * CH * k + CH * k + 2 * CH
        mul += CH * k + 2 * CH * k + CH
        if method == "NB-q4":
            add += CH * k + CH * k + CH * n * active
            mul += 1 + CH * k + CH * k + CH
        return add, mul
    method_ca = "Rb-q4" if method == "Rb-s1" else method  # same branch of construction_ops: quantised ridge variant
    add, mul = ca.construction_ops(method_ca, k, params, active, n=n)
    if method in RIDGE and form == "primal":
        swap = primal_term(n, k) - dual_term(n, k)
        add, mul = add + swap, mul + swap
    return add, mul


def infer_ops(method, k, params, active):
    if method in ("NB", "NB-q4"):
        add = k + active * CH + CH + 15 + CH + 15 + 2 * CH
        mul = CH + CH + 2 * CH + (CH if method == "NB-q4" else 0)
        return add, mul, 1
    return ca.inference_ops(method, k, params, active)


def weight_bits(method, nonzero):
    if method == "NB":
        return 32 * nonzero
    if method == "NB-q4":
        return 4 * nonzero
    if method == "Rb-s1":
        return nonzero
    return ca.bits_per_weight(method) * nonzero


def constant_bits(method):
    if method == "NB":
        return CH * 32 + 2 * CH * 32
    if method == "NB-q4":
        return CH * 32 + 2 * CH * 32 + 32
    return ca.readout_constant_bits(method)


def selfcheck():
    k, n = 128, 60
    for method in ("R", "Rb", "C1", "C3"):
        assert build_ops(method, k, 256, 30, n, "dual") == ca.construction_ops(method, k, 256, 30, n=n), method
    assert build_ops("Rb-s1", k, 128, 30, n, "dual") == ca.construction_ops("Rb-sign", k, 128, 30, n=n)
    a_d, _ = build_ops("Rb", k, 256, 30, 2500, "dual")
    a_p, _ = build_ops("Rb", k, 256, 30, 2500, "primal")
    assert abs((a_d - a_p) - (dual_term(2500, k) - primal_term(2500, k))) < 1e-6 and a_p < a_d
    assert build_ops("NB-q4", k, 2048, 30, n, "primal")[0] > build_ops("NB", k, 2048, 30, n, "primal")[0]
    assert infer_ops("Rb-q4", 100, 200, 20) == ca.inference_ops("Rb-q4", 100, 200, 20)
    assert weight_bits("Rb-q4", 10) == 40 and weight_bits("Rb-s1", 128) == 128 and constant_bits("NB") == 1536
    print("selfcheck OK: ridge/C rows equal construction_ops(); primal swap only touches the solve term")


def stage1_rows():
    with (HERE.parent / "result_stage1.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run(data_dir):
    prepared = ca.prepare_stringer(data_dir)
    t.init_worker(prepared)
    rows1 = stage1_rows()
    params_of = {(r["tag"], r["method"]): (None if r["theta"] in ("", "None") else float(r["theta"]), None if r["alpha"] in ("", "None") else float(r["alpha"])) for r in rows1}
    test_of = {(r["tag"], int(r["seed"]), r["method"]): float(r["test_mae_deg"]) for r in rows1}
    per = []
    for tag in t.TAGS:
        for seed in t.SEEDS:
            train, test, angle, target = t.condition_split({"tag": tag, "seed": seed})
            n, k = len(angle), train.shape[1]
            mu, sd = sc.fit_scaler(train)
            x_k, z_k = (train - mu) / sd, (test - mu) / sd
            y = sc.double_angle(angle)
            theta_rb, alpha_rb = params_of[tag, "Rb"]
            s_fit, s_eval = sc.encode(x_k, theta_rb).astype(float), sc.encode(z_k, theta_rb).astype(float)
            w, b = ca.ridge_primal(s_fit, y, alpha_rb)
            rb_test = float(sc.circular_error(target, ca.to_angle(s_eval @ w + b)).mean())
            assert abs(rb_test - test_of[tag, seed, "Rb"]) <= 1e-6, (tag, seed, rb_test)
            weights = {"R": np.ones((k, 2)), "Rb": w}
            tests = {}
            for name, variant in VARIANT.items():
                q = ca.restrict(w, variant)
                intercept = (y - s_fit @ q).mean(0)
                weights[name] = q
                tests[name] = float(sc.circular_error(target, ca.to_angle(s_eval @ q + intercept)).mean())
            for method in METHODS:
                theta = theta_rb if method in VARIANT else params_of[tag, method][0]
                if method == "R":
                    active_train = active_test = float(k)
                    nonzero = 2 * k
                else:
                    b_fit, b_eval = sc.encode(x_k, theta), sc.encode(z_k, theta)
                    active_train, active_test = float(b_fit.sum(1).mean()), float(b_eval.sum(1).mean())
                    if method in ("C1", "C3", "NB", "NB-q4"):
                        model = t.build(method, b_fit, angle)
                        nonzero = int(np.count_nonzero(model["weights"] if "weights" in model else model["logit"]))
                    else:
                        nonzero = int(np.count_nonzero(weights[method]))
                test_mae = tests[method] if method in VARIANT else test_of[tag, seed, method]
                cost = {}
                for form in ("primal", "dual"):
                    a, m = build_ops(method, k, nonzero, active_train, n, form)
                    cost[f"build_{form}"] = a + m
                ia, im, atan = infer_ops(method, k, nonzero, active_test)
                per.append({"tag": tag, "seed": seed, "method": method, "n_train": n, "k": k, "nonzero": nonzero, "active_train": active_train, "active_test": active_test,
                            "test_mae_deg": test_mae, **cost, "infer_ops": ia + im, "atan2": atan, "weight_bits": weight_bits(method, nonzero), "constant_bits": constant_bits(method)})
        print("done", tag, flush=True)
    return per


def summarise(per):
    primary = [tg for tg in t.TAGS if tg in t.PRIMARY]
    animal = {}
    for r in per:
        animal.setdefault((r["tag"], r["method"]), []).append(r)
    table = []
    for method in METHODS:
        means = {key: float(np.mean([np.mean([r[key] for r in animal[tg, method]]) for tg in primary])) for key in ("test_mae_deg", "build_primal", "build_dual", "infer_ops", "weight_bits", "constant_bits", "nonzero", "active_test", "n_train")}
        table.append({"method": method, "spike_readout": False, **means, "by_animal_test": {tg: float(np.mean([r["test_mae_deg"] for r in animal[tg, method]])) for tg in t.TAGS}})
    by = {row["method"]: row for row in table}
    rb_series = np.array([by["Rb"]["by_animal_test"][tg] for tg in primary])
    contrasts = {m: ca.margin_test(np.array([by[m]["by_animal_test"][tg] for tg in primary]) - rb_series, 0.0) for m in ("Rb-q4", "Rb-s1")}
    verdicts = {}
    for form in ("primal", "dual"):
        ridge_min = min(by[m][f"build_{form}"] for m in RIDGE)
        ratio = by["NB-q4"][f"build_{form}"] / ridge_min
        verdicts[form] = {"nbq4_over_cheapest_ridge": ratio, "ridge_over_nbq4": 1 / ratio, "nbq4_over_c1": by["NB-q4"][f"build_{form}"] / by["C1"][f"build_{form}"],
                          "verdict": "NB-q4 保有便宜的建構" if ratio <= 0.1 else ("NB-q4 的建構較便宜，但沒有 C 那麼大的差距" if ratio < 1 else "NB-q4 沒有保有便宜的建構")}
    return table, contrasts, verdicts


def plot(table, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    color = {"R": "#2a78d6", "Rb": "#2a78d6", "Rb-q4": "#2a78d6", "Rb-s1": "#2a78d6", "C1": "#1baf7a", "C3": "#1baf7a", "NB": "#eb6834", "NB-q4": "#eb6834"}
    marker = {"R": "o", "Rb": "s", "Rb-q4": "D", "Rb-s1": "v", "C1": "^", "C3": "P", "NB": "o", "NB-q4": "D"}
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=160)
    for row in table:
        ax.scatter(row["build_primal"], row["test_mae_deg"], s=80, color=color[row["method"]], marker=marker[row["method"]], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(row["method"], (row["build_primal"], row["test_mae_deg"]), xytext=(7, 4), textcoords="offset points", fontsize=8, color=ink)
    ax.set_xscale("log")
    ax.set_xlabel("Construction operations (adds + mults, proxy; ridge in primal form)", color=ink)
    ax.set_ylabel("Single-trial test MAE (degrees; 5 animals, k=128)", color=ink)
    ax.set_title("Construction cost vs accuracy (blue: ridge family; green: constructive; orange: naive Bayes)", fontsize=10, color=ink)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.15, y=0.1)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    selfcheck()
    if args.selfcheck:
        return
    per = run(args.data_dir)
    table, contrasts, verdicts = summarise(per)
    payload = {"task": 2, "proxy": "all costs are proxy operation and bit counts, not hardware measurements; CV for theta/alpha excluded", "k": t.K,
               "table": table, "rb_variant_minus_rb": contrasts, "verdicts": verdicts, "per_seed": per}
    (HERE / "result.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    plot(table, HERE / "fig_build_cost.png")
    for row in table:
        print(f"{row['method']:6s} test {row['test_mae_deg']:6.2f} build_primal {row['build_primal']:.3g} build_dual {row['build_dual']:.3g} infer {row['infer_ops']:.0f} bits {row['weight_bits']:.0f}+{row['constant_bits']:.0f} nonzero {row['nonzero']:.0f} a {row['active_test']:.1f} n {row['n_train']:.0f}")
    print(json.dumps(contrasts))
    print(json.dumps(verdicts, ensure_ascii=False))


if __name__ == "__main__":
    main()
