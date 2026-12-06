"""Aggregation and reporting for sweep results.

Turns the per-seed rows into the table the project exists to produce: one row
per circuit per rule, with accuracy (mean / std / worst), the learnable-synapse
ratio, resource counts, latency, spikes, convergence and structural similarity.

Two audiences are served from the same data:

* ``summary.csv`` - machine-readable, one row per (task, condition);
* ``summary.md`` - the markdown table that goes into a report or an email.

The module also writes a ``README.md`` *inside the result directory*, describing
every column.  A results folder that cannot explain itself six months later is
how V1's numbers became unattributable in the first place.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import SCHEMA_VERSION, __version__
from ..logging_setup import configure_logging, get_logger

__all__ = [
    "CSV_COLUMNS",
    "SUMMARY_COLUMNS",
    "Reporter",
    "aggregate_rows",
    "markdown_table",
    "write_csv",
    "read_csv",
    "main",
]

_log = get_logger(__name__)

#: Column order of ``results.csv``; must match ``RunResult.as_row()``.
CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "task",
    "rule",
    "growth",
    "rule_kind",
    "seed",
    "accuracy",
    "accuracy_worst_bit",
    "case_accuracy",
    "learnable_synapse_ratio",
    "learnable_synapses",
    "neurons_total",
    "neurons_hidden",
    "layers",
    "synapses",
    "latency_ticks",
    "spikes_per_case",
    "convergence_epoch",
    "structure_jaccard",
    "bound_gap",
    "budget_violations",
    "energy_proxy",
    "epochs_run",
    "neurons_added",
    "synapses_added",
    "growth_events",
    "wall_time_s",
    "notes",
)

#: Column order of ``summary.csv``.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "task",
    "rule",
    "growth",
    "rule_kind",
    "n_seeds",
    "accuracy_mean",
    "accuracy_std",
    "accuracy_worst",
    "accuracy_worst_bit_mean",
    "case_accuracy_mean",
    "seed_success_rate",
    "convergence_epoch_median",
    "converged_seeds",
    "learnable_synapse_ratio_mean",
    "learnable_synapse_ratio_std",
    "neurons_hidden_min",
    "neurons_hidden_median",
    "neurons_hidden_max",
    "synapses_mean",
    "latency_ticks_mean",
    "spikes_per_case_mean",
    "structure_jaccard_mean",
    "bound_gap_median",
    "budget_violation_runs",
    "energy_proxy_mean",
)

_NUMERIC = {
    "accuracy",
    "accuracy_worst_bit",
    "case_accuracy",
    "learnable_synapse_ratio",
    "learnable_synapses",
    "neurons_total",
    "neurons_hidden",
    "layers",
    "synapses",
    "latency_ticks",
    "spikes_per_case",
    "convergence_epoch",
    "structure_jaccard",
    "bound_gap",
    "energy_proxy",
    "epochs_run",
    "neurons_added",
    "synapses_added",
    "growth_events",
    "wall_time_s",
}

_GROUP_KEYS = ("task", "rule", "growth", "rule_kind")


def _as_number(value: Any) -> float | None:
    """Convert a CSV field to a float, or ``None`` when empty/non-numeric."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def _mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean, or ``None`` for an empty sequence."""
    return sum(values) / len(values) if values else None


def _std(values: Sequence[float]) -> float | None:
    """Population standard deviation, or ``None`` for fewer than two values."""
    if len(values) < 2:
        return None
    return statistics.pstdev(values)


def _round(value: float | None, digits: int = 6) -> Any:
    """Round for output, keeping empty cells empty."""
    return "" if value is None else round(value, digits)


def aggregate_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed rows into one summary row per (task, condition).

    Seed *success* is defined as reaching 100% mean per-bit accuracy, since the
    circuits here are small and exactly specified; the rate is reported next to
    the mean so that a good average cannot hide unstable seeds - which is the
    failure mode the spec warns about ("a single pretty seed collapses under one
    question").
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(name, "") for name in _GROUP_KEYS)
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        accuracies = [
            value
            for value in (_as_number(row.get("accuracy")) for row in group)
            if value is not None
        ]
        converged = [
            value
            for value in (_as_number(row.get("convergence_epoch")) for row in group)
            if value is not None
        ]
        ratios = [
            value
            for value in (_as_number(row.get("learnable_synapse_ratio")) for row in group)
            if value is not None
        ]
        hidden = [
            value
            for value in (_as_number(row.get("neurons_hidden")) for row in group)
            if value is not None
        ]
        record: dict[str, Any] = {
            "task": key[0],
            "rule": key[1],
            "growth": key[2],
            "rule_kind": key[3],
            "n_seeds": len(group),
            "accuracy_mean": _round(_mean(accuracies)),
            "accuracy_std": _round(_std(accuracies)),
            "accuracy_worst": _round(min(accuracies) if accuracies else None),
            "accuracy_worst_bit_mean": _round(
                _mean(
                    [
                        value
                        for value in (
                            _as_number(row.get("accuracy_worst_bit")) for row in group
                        )
                        if value is not None
                    ]
                )
            ),
            "case_accuracy_mean": _round(
                _mean(
                    [
                        value
                        for value in (_as_number(row.get("case_accuracy")) for row in group)
                        if value is not None
                    ]
                )
            ),
            "seed_success_rate": _round(
                (sum(1 for value in accuracies if value >= 1.0) / len(accuracies))
                if accuracies
                else None
            ),
            "convergence_epoch_median": _round(
                statistics.median(converged) if converged else None, 3
            ),
            "converged_seeds": len(converged),
            "learnable_synapse_ratio_mean": _round(_mean(ratios)),
            "learnable_synapse_ratio_std": _round(_std(ratios)),
            "neurons_hidden_min": _round(min(hidden) if hidden else None, 3),
            "neurons_hidden_median": _round(statistics.median(hidden) if hidden else None, 3),
            "neurons_hidden_max": _round(max(hidden) if hidden else None, 3),
            "synapses_mean": _round(
                _mean(
                    [
                        value
                        for value in (_as_number(row.get("synapses")) for row in group)
                        if value is not None
                    ]
                ),
                3,
            ),
            "latency_ticks_mean": _round(
                _mean(
                    [
                        value
                        for value in (_as_number(row.get("latency_ticks")) for row in group)
                        if value is not None
                    ]
                ),
                3,
            ),
            "spikes_per_case_mean": _round(
                _mean(
                    [
                        value
                        for value in (_as_number(row.get("spikes_per_case")) for row in group)
                        if value is not None
                    ]
                ),
                3,
            ),
            "structure_jaccard_mean": _round(
                _mean(
                    [
                        value
                        for value in (
                            _as_number(row.get("structure_jaccard")) for row in group
                        )
                        if value is not None
                    ]
                )
            ),
            "bound_gap_median": _round(
                statistics.median(
                    [
                        value
                        for value in (_as_number(row.get("bound_gap")) for row in group)
                        if value is not None
                    ]
                )
                if any(row.get("bound_gap", "") not in ("", None) for row in group)
                else None,
                3,
            ),
            "budget_violation_runs": sum(
                1 for row in group if str(row.get("budget_violations", "")).strip()
            ),
            "energy_proxy_mean": _round(
                _mean(
                    [
                        value
                        for value in (_as_number(row.get("energy_proxy")) for row in group)
                        if value is not None
                    ]
                ),
                4,
            ),
        }
        summary.append(record)
    return summary


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> Path:
    """Write rows to CSV with a stable column order.

    Columns are ordered by ``columns`` when given, then any extra keys in sorted
    order, so the file layout never depends on dict insertion order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered: list[str] = list(columns or ())
    if rows:
        extras = sorted({key for row in rows for key in row} - set(ordered))
        ordered.extend(extras)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in ordered})
    _log.info("wrote %s (%d rows)", path, len(rows))
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a results CSV back into a list of dicts."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def markdown_table(
    summary: Sequence[dict[str, Any]],
    *,
    columns: Sequence[str] = (
        "task",
        "rule",
        "growth",
        "n_seeds",
        "accuracy_mean",
        "accuracy_std",
        "accuracy_worst",
        "seed_success_rate",
        "learnable_synapse_ratio_mean",
        "neurons_hidden_median",
        "synapses_mean",
        "latency_ticks_mean",
        "spikes_per_case_mean",
        "convergence_epoch_median",
        "structure_jaccard_mean",
        "bound_gap_median",
    ),
) -> str:
    """Render a summary as a markdown table."""
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, divider]
    for record in summary:
        cells = [str(record.get(name, "")) for name in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_COLUMN_DOCS: dict[str, str] = {
    "run_id": "Identifier of the sweep that produced the row.",
    "task": "Task (circuit) name.",
    "rule": "Learning-rule condition: a rule preset name, or a baseline name.",
    "growth": "Growth policy used for the run.",
    "rule_kind": "Rule preset spec (may carry parameter overrides), or `baseline`.",
    "seed": "Seed of the network's own random generator.",
    "accuracy": "Mean per-output-unit accuracy over the task's patterns.",
    "accuracy_worst_bit": "Accuracy of the weakest output unit.",
    "case_accuracy": "Fraction of patterns where *every* output unit was correct.",
    "learnable_synapse_ratio": (
        "Headline metric: learnable (plastic, unfrozen) synapses / total synapses. "
        "Quantifies how much of the working circuit a local rule acquired rather "
        "than had hand-wired."
    ),
    "learnable_synapses": "Number of learnable synapses.",
    "neurons_total": "Total neurons in the final network.",
    "neurons_hidden": "Hidden neurons in the final network.",
    "layers": "Number of occupied depths.",
    "synapses": "Total synapses (hardware cost proxy).",
    "latency_ticks": "Critical-path latency in ticks (longest delayed path).",
    "spikes_per_case": "Mean spikes per pattern presentation (activity/energy proxy).",
    "convergence_epoch": "First epoch with 100% per-bit accuracy (empty if never).",
    "structure_jaccard": (
        "Edge-set Jaccard against the task's reference topology, computed in a "
        "shared (role, depth, index) key space - a *coarse* structural similarity, "
        "not a graph isomorphism. Empty when the task declares no reference."
    ),
    "bound_gap": (
        "learned hidden neurons minus the exact lower bound from "
        "structure.bounds (empty when the instance is too large to decide). "
        "0 means the network reached the proven minimum."
    ),
    "budget_violations": "Semicolon-separated list of exceeded budget limits.",
    "energy_proxy": (
        "Dimensionless energy proxy: sum over synapses of "
        "pre_spike_count * |weight|. A comparison quantity, NOT a measured energy."
    ),
    "epochs_run": "Epochs actually executed (early stopping may cut this short).",
    "neurons_added": "Neurons created by the growth policy.",
    "synapses_added": "Synapses created by the growth policy.",
    "growth_events": "Number of structural changes.",
    "wall_time_s": "Wall-clock seconds for this run.",
    "notes": "Free-form notes (for example `v1-control`).",
}


def _results_readme(run_id: str, summary: Sequence[dict[str, Any]], n_runs: int) -> str:
    """README written inside the result directory."""
    lines = [
        f"# BioIntegrator V2 results: `{run_id}`",
        "",
        f"- package version: `{__version__}`",
        f"- schema version: `{SCHEMA_VERSION}`",
        f"- runs: {n_runs}",
        f"- conditions: {len(summary)}",
        "",
        "## Files",
        "",
        "| file | content |",
        "|---|---|",
        "| `results.csv` | One row per (task, condition, seed). |",
        "| `summary.csv` | Mean / std / worst and resource aggregates per condition. |",
        "| `summary.md` | The same table as markdown. |",
        "| `config.json` | Full configuration snapshot, versions, git commit. |",
        "| `manifest.json` | Run id, counts, durations and any failures. |",
        "| `history.csv` | Per-epoch accuracy (written with `--save-history`). |",
        "| `growth_events.csv` | Structural changes and their budget verdicts (with `--save-history`). |",
        "",
        "## Columns of `results.csv`",
        "",
        "| column | meaning |",
        "|---|---|",
    ]
    for name in CSV_COLUMNS:
        lines.append(f"| `{name}` | {_COLUMN_DOCS.get(name, '')} |")
    lines.extend(
        [
            "",
            "## How to read these numbers",
            "",
            "- `accuracy` is the mean over output units and over the task's patterns,",
            "  so a 2-output full adder reporting 1.0 means both Sum and Carry were",
            "  correct on every pattern. `accuracy_worst_bit` and `case_accuracy` are",
            "  reported next to it so a weak unit cannot hide behind an average.",
            "- `learnable_synapse_ratio` and `structure_jaccard` are the two headline",
            "  metrics of the project: how much a local rule acquired, and how close",
            "  the resulting wiring is to a known reference circuit.",
            "- `energy_proxy` is dimensionless and only comparable within one table",
            "  produced by this version of the code.",
            "- Structural similarity is coarse (see the `structure_jaccard` row above);",
            "  treating it as an isomorphism claim would be wrong.",
            "",
        ]
    )
    return "\n".join(lines)


@dataclass
class Reporter:
    """Writes a sweep outcome to a result directory."""

    config: Any
    outcome: Any
    summary: list[dict[str, Any]] = field(default_factory=list)

    def write(self, run_dir: Path, *, started_utc: str = "") -> dict[str, Path]:
        """Write every artefact and return the paths by label."""
        run_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        written["results"] = write_csv(run_dir / "results.csv", self.outcome.rows, CSV_COLUMNS)

        self.summary = aggregate_rows(self.outcome.rows)
        written["summary"] = write_csv(
            run_dir / "summary.csv", self.summary, SUMMARY_COLUMNS
        )
        written["markdown"] = self._write_text(
            run_dir / "summary.md",
            markdown_table(self.summary) + "\n",
        )

        if self.outcome.history_rows:
            written["history"] = write_csv(
                run_dir / "history.csv", self.outcome.history_rows
            )
        if self.outcome.growth_rows:
            written["growth"] = write_csv(
                run_dir / "growth_events.csv", self.outcome.growth_rows
            )

        written["config"] = self._write_json(
            run_dir / "config.json",
            self.config.snapshot(started_utc=started_utc or ""),
        )
        written["manifest"] = self._write_json(
            run_dir / "manifest.json", self._manifest(run_dir)
        )
        written["readme"] = self._write_text(
            run_dir / "README.md",
            _results_readme(self.config.run_id, self.summary, len(self.outcome.rows)),
        )
        return written

    # -------------------------------------------------------------------- helpers
    def _manifest(self, run_dir: Path) -> dict[str, Any]:
        """Run manifest: counts, timing and any per-run failures."""
        conditions = sorted(
            {
                (row.get("task", ""), row.get("rule", ""), row.get("growth", ""))
                for row in self.outcome.rows
            }
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "package_version": __version__,
            "run_id": self.config.run_id,
            "directory": str(run_dir),
            "counts": {
                "runs": self.outcome.n_runs,
                "failures": len(self.outcome.failures),
                "skipped": len(getattr(self.outcome, "skipped", [])),
                "conditions": len(conditions),
                "seeds": len(self.config.seeds),
                "tasks": len(self.config.tasks),
            },
            "wall_time_s": round(self.outcome.wall_time_s, 3),
            "conditions": [
                {"task": task, "rule": rule, "growth": growth}
                for task, rule, growth in conditions
            ],
            "failures": self.outcome.failures,
            "skipped": list(getattr(self.outcome, "skipped", [])),
            "summary_rows": len(self.summary),
        }

    @staticmethod
    def _write_text(path: Path, text: str) -> Path:
        """Write UTF-8 text with a trailing newline."""
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> Path:
        """Write indented UTF-8 JSON."""
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return path


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate summaries from an existing ``results.csv``."""
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.bench.report",
        description="Re-aggregate an existing results.csv into summary.csv and summary.md.",
    )
    parser.add_argument("results", help="Path to a results.csv file.")
    parser.add_argument("--quiet", action="store_true", help="Only log warnings.")
    args = parser.parse_args(argv)
    configure_logging(level="WARNING" if args.quiet else "INFO")

    source = Path(args.results)
    if not source.exists():
        raise SystemExit(f"no such file: {source}")
    rows = read_csv(source)
    summary = aggregate_rows(rows)
    out_dir = source.parent
    write_csv(out_dir / "summary.csv", summary, SUMMARY_COLUMNS)
    (out_dir / "summary.md").write_text(markdown_table(summary) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"re-aggregated {len(rows)} rows into {len(summary)} conditions in {out_dir}\n"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
