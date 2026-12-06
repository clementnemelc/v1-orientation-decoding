"""Seed-sweep runner: the acceptance criterion of the whole refactor.

The spec's Definition of Done is a single command::

    python -m biointegrator.bench.run \\
        --suite arithmetic \\
        --rules current,graded,graded_trace,cascade \\
        --baselines handwired,fixed_topology,bptt \\
        --seeds 30 --out results/

which must produce, per circuit x per rule x per seed, a row containing
accuracy, the learnable-synapse ratio, neuron and synapse counts, latency,
spike counts, convergence epoch and structural similarity - without editing a
single line of source code to switch a learning rule.

Everything under ``results/<run_id>/`` is written from here:

=====================  ======================================================
file                   content
=====================  ======================================================
``results.csv``        one row per (task, rule-or-baseline, seed)
``summary.csv``        mean / std / worst / median aggregation per condition
``summary.md``         the same table as markdown, ready to paste in a report
``history.csv``        per-epoch accuracy and spike counts (optional)
``growth_events.csv``  every structural change with its budget verdict
``config.json``        full configuration snapshot, versions, git commit
``manifest.json``      run id, counts, durations, failures
``README.md``          what the columns mean, written next to the data
=====================  ======================================================
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import SCHEMA_VERSION, __version__
from ..baselines.base import Baseline, available_baselines, get_baseline
from ..core.network import Network
from ..cost.budget import Budget, check_network_budget
from ..cost.estimator import CostEstimator, default_estimator
from ..growth import GrowthPolicy, make_growth_policy
from ..logging_setup import configure_logging, get_logger
from ..plasticity import parse_rule_list
from ..plasticity import available_rules, get_preset, make_rule, split_rule_growth
from ..structure.graph import DiGraph
from .experiment import ExperimentFileError, load_experiment, render_experiment_template
from .report import CSV_COLUMNS, Reporter
from .suites import available_suites, get_suite
from .tasks import Task, TaskEvaluation
from .trainer import RunResult, Trainer, TrainerConfig

__all__ = [
    "RunSpec",
    "SweepConfig",
    "ConditionOutcome",
    "SweepOutcome",
    "EXPERIMENT_DEFAULTS",
    "build_specs",
    "execute_sweep",
    "run_condition",
    "structure_similarity",
    "hidden_neuron_lower_bound",
    "build_parser",
    "resolve_settings",
    "main",
]

_log = get_logger(__name__)

#: Effective defaults for every setting an experiment file may also provide.
#: Kept in one mapping so that "what is the default?" has a single answer, and so
#: that a value absent from both the file and the command line is filled here
#: rather than by argparse's display defaults (see :func:`resolve_settings`).
EXPERIMENT_DEFAULTS: dict[str, Any] = {
    "suite": "arithmetic",
    "tasks": "",
    "rules": "current,graded,graded_trace,cascade",
    "baselines": "",
    "seeds": 5,
    "seed_start": 0,
    "out": "results",
    "run_id": None,
    "epochs": 60,
    "ticks": None,
    "readout_ticks": None,
    "readout_mode": "any_tick",
    "phase_order": "INHIB_FIRST",
    "credit_hops": None,
    "no_credit_routing": False,
    "target_accuracy": None,
    "check_every": None,
    "direct_delay": None,
    "local_readout_lr": None,
    "eta_local": None,
    "no_early_stop": False,
    "no_lock": False,
    "input_weight_range": None,
    "output_weight_range": None,
    "growth": None,
    "budget": "none",
    "initial_hidden": 0,
    "local_supervision": False,
    "save_history": False,
    "jobs": 1,
    "baseline_rule": "graded_trace",
    "quiet": False,
    "log_level": None,
}


# ----------------------------------------------------------------------- specs
@dataclass(frozen=True)
class RunSpec:
    """One unit of work: a task, a condition and a seed."""

    task_name: str
    condition: str
    seed: int
    kind: str = "rule"  # "rule" | "baseline"
    rule_spec: str = ""
    growth: str | None = None


@dataclass
class SweepConfig:
    """Everything a sweep needs, serialisable apart from the task objects."""

    run_id: str
    seeds: tuple[int, ...]
    rule_specs: tuple[str, ...]
    baseline_names: tuple[str, ...]
    growth_override: str | None
    trainer: TrainerConfig
    budget: Budget | None
    out_dir: Path
    save_history: bool = False
    jobs: int = 1
    suite: str = ""
    tasks: tuple[Task, ...] = ()
    argv: tuple[str, ...] = ()
    #: Rule handed to baselines that learn.  ``fixed_topology`` is defined by the
    #: spec as "a fixed topology *plus the same rule*", so without this it would be
    #: scored untrained and would answer a different question - namely "what does
    #: this shape score with no learning at all", which is what ``handwired``
    #: already covers.  ``None`` disables the hand-off.
    baseline_rule: str | None = "graded_trace"

    def growth_for(self, rule_spec: str) -> str | None:
        """Growth policy for a rule spec.

        Precedence: a ``growth=`` parameter inside the spec wins (that is what an
        experiment file's per-rule ``growth`` becomes), then a global override
        (``--growth``), then the preset's own default.
        """
        _clean, inline = split_rule_growth(rule_spec)
        if inline:
            return inline
        if self.growth_override is not None:
            return self.growth_override
        name = rule_spec.split(":", 1)[0].strip()
        return get_preset(name).growth

    def snapshot(self, *, started_utc: str) -> dict[str, Any]:
        """Configuration snapshot written into the run directory."""
        return {
            "schema_version": SCHEMA_VERSION,
            "package_version": __version__,
            "run_id": self.run_id,
            "created_utc": started_utc,
            "argv": list(self.argv),
            "suite": self.suite,
            "seeds": list(self.seeds),
            "n_seeds": len(self.seeds),
            "rules": list(self.rule_specs),
            "rule_growth": {spec: self.growth_for(spec) for spec in self.rule_specs},
            "baselines": list(self.baseline_names),
            "growth_override": self.growth_override,
            "tasks": [task.as_dict() for task in self.tasks],
            "trainer": {
                "epochs": self.trainer.epochs,
                "ticks": self.trainer.ticks,
                "readout_ticks": self.trainer.readout_ticks,
                "readout_mode": self.trainer.readout_mode.value,
                "phase_order": self.trainer.phase_order,
                "target_accuracy": self.trainer.target_accuracy,
                "stop_when_converged": self.trainer.stop_when_converged,
                "lock_on_convergence": self.trainer.lock_on_convergence,
                "check_every": self.trainer.check_every,
                "initial_hidden": self.trainer.initial_hidden,
                "local_supervision": self.trainer.local_supervision,
                "direct_delay": self.trainer.direct_delay,
                "credit_hops": self.trainer.credit_hops,
                "route_credit_to_hidden": self.trainer.route_credit_to_hidden,
                "local_readout_lr": self.trainer.local_readout_lr,
                "eta_local": self.trainer.eta_local,
                "input_weight_range": list(self.trainer.input_weight_range),
                "output_weight_range": list(self.trainer.output_weight_range),
            },
            "growth_parameters": {
                (self.growth_override or growth): make_growth_policy(
                    self.growth_override or growth
                ).describe()
                for growth in sorted(
                    {
                        policy
                        for policy in (
                            self.growth_for(spec) for spec in self.rule_specs
                        )
                        if policy is not None
                    }
                )
            },
            "budget": self.budget.to_dict() if self.budget is not None else None,
            "baseline_rule": self.baseline_rule,
            "rule_parameters": {
                spec: make_rule(split_rule_growth(spec)[0]).describe()
                for spec in self.rule_specs
            },
            "environment": environment_snapshot(),
        }


def environment_snapshot() -> dict[str, Any]:
    """Python, platform and repository information for reproducibility."""
    import numpy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": numpy.__version__,
        "executable": sys.executable,
        "git_commit": _git_commit(),
        "cwd": str(Path.cwd()),
    }


def _git_commit(repo_dir: Path | None = None) -> str | None:
    """Best-effort git commit hash, or ``None``.

    Delegates to :mod:`biointegrator.io.export` so that the export path and the
    run manifest report the same value from one implementation.
    """
    try:
        from ..io.export import detect_git_commit

        return detect_git_commit(repo_dir)
    except Exception as exc:  # noqa: BLE001 - optional integration
        _log.debug("git commit detection unavailable: %s", exc)
        return None


# ------------------------------------------------------------------- metrics
def _aggregate_spike_counts(evaluation: TaskEvaluation) -> dict[int, float]:
    """Mean per-neuron spike counts per inference, for the energy proxy."""
    totals: dict[int, float] = {}
    if not evaluation.patterns:
        return totals
    for pattern in evaluation.patterns:
        for neuron_id, count in pattern.spike_counts.items():
            totals[neuron_id] = totals.get(neuron_id, 0.0) + count
    n = len(evaluation.patterns)
    return {neuron_id: value / n for neuron_id, value in totals.items()}


def _role_class(role: str) -> str:
    """Coarse role class: input, hidden or output."""
    if role == "INPUT":
        return "I"
    if role in {"OUTPUT", "READOUT"}:
        return "O"
    return "H"


def _node_key_map(graph: DiGraph, *, n_buckets: int = 3) -> dict[Any, tuple[str, int]]:
    """Comparison key per node: ``(role class, relative depth bucket)``.

    Identity is not comparable across a learned network and a reference circuit -
    a learned hidden unit is not "the same unit" as a reference AND gate, and
    matching them is a graph-isomorphism problem that this project does not
    solve.  What *is* comparable is the coarse wiring signature: which role class
    at which relative depth feeds which role class at which relative depth.

    Depths are therefore bucketed **relative to each graph's own depth range**:
    inputs are bucket 0, outputs are bucket :attr:`n_buckets`, and hidden depths
    are spread evenly over ``1 .. n_buckets - 1``.  A learned three-layer network
    and a fifteen-layer reference circuit then share a comparable key space, and
    ``structure_jaccard`` answers "does this circuit route input to hidden to
    output in the same pattern as the reference?", not "is it the same graph?".

    Including the node index was tried first and rejected: the hidden-unit counts
    differ by an order of magnitude between the two graphs, so every edge missed
    and the metric was identically zero - an uninformative number reported as if
    it were a measurement.
    """
    hidden_depths = sorted(
        {
            int(attrs.get("depth", 0))
            for attrs in graph.nodes.values()
            if _role_class(str(attrs.get("role", "HIDDEN"))) == "H"
        }
    )
    rank_of: dict[int, int] = {}
    if hidden_depths:
        span = max(1, len(hidden_depths))
        for rank, depth in enumerate(hidden_depths):
            # Even spread over buckets 1..n_buckets-1.
            scaled = 1 + int(rank * (n_buckets - 2) / span) if n_buckets > 2 else 1
            rank_of[depth] = min(n_buckets - 1, max(1, scaled))

    keys: dict[Any, tuple[str, int]] = {}
    for node, attrs in graph.nodes.items():
        role_class = _role_class(str(attrs.get("role", "HIDDEN")))
        depth = int(attrs.get("depth", 0))
        if role_class == "I":
            bucket = 0
        elif role_class == "O":
            bucket = n_buckets
        else:
            bucket = rank_of.get(depth, 1)
        keys[node] = (role_class, bucket)
    return keys


def _keyed_edges(graph: DiGraph) -> set[tuple[Any, Any]]:
    """Edge set in the shared comparison key space."""
    keys = _node_key_map(graph)
    edges: set[tuple[Any, Any]] = set()
    for edge_key in graph.edges:
        u, v = graph.edge_endpoints(edge_key)
        edges.add((keys.get(u, ("?", -1)), keys.get(v, ("?", -1))))
    return edges


def structure_similarity(learned: Network, reference: DiGraph) -> float:
    """Edge-set Jaccard between a learned circuit and a reference circuit.

    Both sides are reduced to ``(role class, relative depth bucket)`` node keys
    first; see :func:`_node_key_map` for what that does and does not claim.
    """
    learned_edges = _keyed_edges(learned.to_graph())
    reference_edges = _keyed_edges(reference)
    union = learned_edges | reference_edges
    if not union:
        return 1.0
    return len(learned_edges & reference_edges) / len(union)


def structure_jaccard(network: Network, task: Task) -> float | None:
    """Structural similarity against the task's reference topology, if it has one."""
    if task.reference_topology is None:
        return None
    return structure_similarity(network, task.reference_topology)


def hidden_neuron_lower_bound(task: Task) -> int | None:
    """Exact lower bound on hidden units for the task, or ``None`` if undecidable.

    Computed per output bit and reported as the maximum over bits: a network that
    computes every bit needs at least as many hidden units as its hardest bit.
    Oversized instances return ``None`` rather than a guess.
    """
    try:
        from ..structure.bounds import min_hidden_neurons
    except ImportError:  # pragma: no cover - bounds is a leaf module
        return None
    best: int | None = None
    try:
        for bit in range(task.n_outputs):
            patterns = [list(inputs) for inputs, _ in task.patterns]
            targets = [int(target[bit]) for _, target in task.patterns]
            value = min_hidden_neurons(patterns, targets, max_hidden=1)
            if value is None:
                return None
            best = value if best is None else max(best, value)
    except (ValueError, RecursionError, MemoryError) as exc:
        _log.debug("lower bound unavailable for %s: %s", task.name, exc)
        return None
    return best


# ------------------------------------------------------------------- execution
@dataclass
class ConditionOutcome:
    """Result of one condition: its row plus optional per-epoch detail.

    ``skipped`` marks a condition the baseline cannot serve at all (a hand-wired
    circuit that does not exist for that task, for instance).  A skip is not a
    failure: it is recorded with a reason so that a sweep can still exit cleanly.
    """

    row: dict[str, Any] | None = None
    history_rows: list[dict[str, Any]] = field(default_factory=list)
    growth_rows: list[dict[str, Any]] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str = ""


def _row_from_training(
    *,
    run_id: str,
    task: Task,
    training: Any,
    estimator: CostEstimator,
    rule_kind: str,
    notes: str = "",
) -> dict[str, Any]:
    """Assemble a result row from a :class:`~biointergator.bench.trainer.TrainingResult`."""
    network = training.network
    evaluation = training.evaluation
    cost = estimator.estimate_network(
        network, spike_counts=_aggregate_spike_counts(evaluation)
    )
    bound = hidden_neuron_lower_bound(task)
    result = RunResult(
        run_id=run_id,
        seed=training.seed,
        task=task.name,
        rule=training.rule.name,
        growth=training.growth_name,
        rule_kind=rule_kind,
        accuracy=evaluation.mean_bit_accuracy,
        accuracy_worst_bit=evaluation.accuracy_worst_bit,
        case_accuracy=evaluation.case_accuracy,
        learnable_synapse_ratio=network.learnable_synapse_ratio,
        learnable_synapses=network.n_learnable_synapses,
        neurons_total=network.n_neurons,
        neurons_hidden=network.n_hidden,
        layers=network.n_layers,
        synapses=network.n_synapses,
        latency_ticks=int(round(cost.critical_path_ticks)),
        spikes_per_case=evaluation.spikes_per_case,
        convergence_epoch=training.convergence_epoch,
        structure_jaccard=structure_jaccard(network, task),
        bound_gap=None if bound is None else network.n_hidden - bound,
        budget_violations=list(training.budget_violations),
        energy_proxy=cost.energy_proxy,
        epochs_run=training.epochs_run,
        neurons_added=training.neurons_added,
        synapses_added=training.synapses_added,
        growth_events=len(training.growth_reports),
        wall_time_s=training.wall_time_s,
        notes=notes,
    )
    return result.as_row()


def _baseline_options(baseline: Baseline, config: SweepConfig) -> dict[str, Any]:
    """Options a baseline actually declares, so the runner never guesses.

    ``fixed_topology`` is the "same rule, no growth" control, so it must receive a
    rule and an epoch budget; ``handwired`` learns nothing and must not; ``bptt``
    trains its own surrogate model and would be wrong to hand a local rule to.
    Rather than hard-coding those three cases, this inspects the signature and
    passes only what is accepted - which keeps a future baseline working without a
    change here.
    """
    import inspect

    parameters = inspect.signature(baseline.run).parameters
    options: dict[str, Any] = {}
    if "rule" in parameters:
        if config.baseline_rule:
            options["rule"] = make_rule(config.baseline_rule)
        else:
            options["rule"] = None
    if "epochs" in parameters:
        options["epochs"] = config.trainer.epochs
    return options


def run_condition(spec: RunSpec, task: Task, config: SweepConfig) -> ConditionOutcome:
    """Execute one :class:`RunSpec`.

    Everything this needs is either in ``spec`` or reconstructible from
    ``config``, which is what lets worker processes call it directly.
    """
    if spec.kind == "baseline":
        return _run_baseline(spec, task, config)
    return _run_rule(spec, task, config)


def _run_rule(spec: RunSpec, task: Task, config: SweepConfig) -> ConditionOutcome:
    """Run one rule condition through the trainer."""
    growth_name = config.growth_for(spec.rule_spec)
    rule = make_rule(split_rule_growth(spec.rule_spec)[0])
    growth: GrowthPolicy | None = make_growth_policy(growth_name) if growth_name else None
    trainer = Trainer(
        task,
        rule,
        growth,
        budget=config.budget,
        config=config.trainer,
        seed=spec.seed,
    )
    training = trainer.run()
    preset = get_preset(spec.rule_spec.split(":", 1)[0])
    notes = "v1-control" if preset.is_v1_control else ""
    row = _row_from_training(
        run_id=config.run_id,
        task=task,
        training=training,
        estimator=default_estimator(),
        rule_kind=spec.rule_spec,
        notes=notes,
    )
    history: list[dict[str, Any]] = []
    growth_rows: list[dict[str, Any]] = []
    if config.save_history:
        history = training.epoch_rows()
        growth_rows = training.growth_rows()
    return ConditionOutcome(row=row, history_rows=history, growth_rows=growth_rows)


def _run_baseline(spec: RunSpec, task: Task, config: SweepConfig) -> ConditionOutcome:
    """Run one baseline condition.

    Baselines own their own training loop and return a
    :class:`~biointergator.baselines.base.BaselineResult`, so the row is
    assembled from that instead of from a ``TrainingResult``.
    """
    baseline: Baseline = get_baseline(spec.condition)
    if not baseline.supports(task):
        reason = baseline.unsupported_reason(task)
        _log.info("skipping %s on %s: %s", spec.condition, task.name, reason)
        return ConditionOutcome(skipped=True, skip_reason=reason)
    started = time.perf_counter()
    result = baseline.run(task, seed=spec.seed, budget=config.budget,
                          **_baseline_options(baseline, config))
    elapsed = time.perf_counter() - started

    evaluation = task.evaluate(result.network)
    cost = default_estimator().estimate_network(
        result.network, spike_counts=_aggregate_spike_counts(evaluation)
    )
    bound = hidden_neuron_lower_bound(task)
    notes = str(result.extra.get("notes", "")) if isinstance(result.extra, dict) else ""
    row_result = RunResult(
        run_id=config.run_id,
        seed=spec.seed,
        task=task.name,
        rule=result.name,
        growth="none",
        rule_kind="baseline",
        accuracy=evaluation.mean_bit_accuracy,
        accuracy_worst_bit=evaluation.accuracy_worst_bit,
        case_accuracy=evaluation.case_accuracy,
        learnable_synapse_ratio=result.network.learnable_synapse_ratio,
        learnable_synapses=result.network.n_learnable_synapses,
        neurons_total=result.network.n_neurons,
        neurons_hidden=result.network.n_hidden,
        layers=result.network.n_layers,
        synapses=result.network.n_synapses,
        latency_ticks=int(round(cost.critical_path_ticks)),
        spikes_per_case=evaluation.spikes_per_case,
        convergence_epoch=None,
        structure_jaccard=structure_jaccard(result.network, task),
        bound_gap=None if bound is None else result.network.n_hidden - bound,
        budget_violations=(
            check_network_budget(config.budget, result.network).violations
            if config.budget is not None
            else []
        ),
        energy_proxy=cost.energy_proxy,
        epochs_run=result.epochs,
        wall_time_s=elapsed,
        notes=notes,
    )
    return ConditionOutcome(row=row_result.as_row())


def build_specs(config: SweepConfig) -> list[RunSpec]:
    """Expand a configuration into the full list of runs."""
    specs: list[RunSpec] = []
    for task in config.tasks:
        for spec_text in config.rule_specs:
            for seed in config.seeds:
                specs.append(
                    RunSpec(
                        task_name=task.name,
                        condition=spec_text.split(":", 1)[0],
                        seed=seed,
                        kind="rule",
                        rule_spec=spec_text,
                        growth=config.growth_for(spec_text),
                    )
                )
        for name in config.baseline_names:
            for seed in config.seeds:
                specs.append(
                    RunSpec(
                        task_name=task.name,
                        condition=name,
                        seed=seed,
                        kind="baseline",
                    )
                )
    return specs


@dataclass
class SweepOutcome:
    """What a sweep produced, before anything is written to disk."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    history_rows: list[dict[str, Any]] = field(default_factory=list)
    growth_rows: list[dict[str, Any]] = field(default_factory=list)
    wall_time_s: float = 0.0

    @property
    def n_runs(self) -> int:
        """Number of successful runs."""
        return len(self.rows)


def execute_sweep(config: SweepConfig, *, progress: bool = True) -> SweepOutcome:
    """Run every task x condition x seed sequentially."""
    specs = build_specs(config)
    outcome = SweepOutcome()
    started = time.perf_counter()
    total = len(specs)
    _log.info("sweep %s: %d runs", config.run_id, total)
    tasks_by_name = {task.name: task for task in config.tasks}

    for index, spec in enumerate(specs, start=1):
        try:
            condition = run_condition(spec, tasks_by_name[spec.task_name], config)
        except Exception as exc:  # noqa: BLE001 - a failed run must not kill the sweep
            _log.warning("run failed (%s, %s, seed %d): %s",
                         spec.task_name, spec.condition, spec.seed, exc)
            outcome.failures.append(
                {
                    "task": spec.task_name,
                    "condition": spec.condition,
                    "seed": spec.seed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                }
            )
            continue
        if condition.skipped:
            outcome.skipped.append(
                {
                    "task": spec.task_name,
                    "condition": spec.condition,
                    "reason": condition.skip_reason,
                }
            )
            continue
        outcome.rows.append(condition.row)
        outcome.history_rows.extend(condition.history_rows)
        outcome.growth_rows.extend(condition.growth_rows)
        if progress and (index % 10 == 0 or index == total):
            _log.info("  %d/%d runs complete", index, total)
    outcome.wall_time_s = time.perf_counter() - started
    return outcome


def _worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Process-pool entry point: run one spec and return plain rows.

    Only picklable data crosses the boundary.  The task is rebuilt from the suite
    name and task name, so the payload does not carry the task graph.
    """
    configure_logging()
    spec = RunSpec(**payload["spec"])
    config: SweepConfig = payload["config"]
    try:
        task = get_suite(config.suite, only=[spec.task_name]).task(spec.task_name)
        condition = run_condition(spec, task, config)
        return {
            "ok": True,
            "row": condition.row,
            "skipped": condition.skipped,
            "skip_reason": condition.skip_reason,
            "history": condition.history_rows,
            "growth": condition.growth_rows,
        }
    except Exception as exc:  # noqa: BLE001 - report per-run failure
        return {
            "ok": False,
            "spec": payload["spec"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def _execute_with_optional_processes(config: SweepConfig) -> SweepOutcome:
    """Run the sweep, using worker processes when asked and possible.

    A sandbox that forbids process spawning must not make the sweep unusable, so
    any pool failure falls back to sequential execution with a warning.
    """
    if config.jobs <= 1:
        return execute_sweep(config)

    specs = build_specs(config)
    outcome = SweepOutcome()
    started = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=config.jobs) as pool:
            futures = [
                pool.submit(
                    _worker,
                    {
                        "spec": {
                            "task_name": spec.task_name,
                            "condition": spec.condition,
                            "seed": spec.seed,
                            "kind": spec.kind,
                            "rule_spec": spec.rule_spec,
                            "growth": spec.growth,
                        },
                        "config": config,
                    },
                )
                for spec in specs
            ]
            for future in as_completed(futures):
                result = future.result()
                if not result.get("ok"):
                    outcome.failures.append(
                        {
                            "task": result["spec"]["task_name"],
                            "condition": result["spec"]["condition"],
                            "seed": result["spec"]["seed"],
                            "error": result["error"],
                        }
                    )
                elif result.get("skipped"):
                    outcome.skipped.append(
                        {
                            "task": result["spec"]["task_name"],
                            "condition": result["spec"]["condition"],
                            "reason": result.get("skip_reason", ""),
                        }
                    )
                else:
                    outcome.rows.append(result["row"])
                    outcome.history_rows.extend(result.get("history", []))
                    outcome.growth_rows.extend(result.get("growth", []))
        outcome.wall_time_s = time.perf_counter() - started
        return outcome
    except Exception as exc:  # noqa: BLE001 - fall back to sequential
        _log.warning("parallel execution unavailable (%s); running sequentially", exc)
        return execute_sweep(config)


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the sweep runner."""
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.bench.run",
        description=(
            "Run a rule/baseline comparison sweep and write results/<run_id>/ with "
            "the per-seed CSV, the aggregated summary and a configuration snapshot."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default=None,
        help="Experiment file (.toml, .json or .py) holding the rules and settings. "
             "Command-line flags override anything the file sets.",
    )
    parser.add_argument(
        "--dump-config", default=None, metavar="PATH",
        help="Write the effective configuration as a ready-to-edit TOML experiment "
             "file and exit without running. Use '-' for stdout.",
    )
    parser.add_argument(
        "--suite", default="arithmetic", choices=available_suites(),
        help="Circuit suite to run.",
    )
    parser.add_argument(
        "--tasks", default="",
        help="Optional comma-separated task names to restrict the suite.",
    )
    parser.add_argument(
        "--rules", default="current,graded,graded_trace,cascade",
        help=f"Comma-separated rule presets; available: {available_rules()}. "
             "Overrides may be appended as name:param=value.",
    )
    parser.add_argument(
        "--baselines", default="",
        help=f"Comma-separated baselines; available: {available_baselines()}.",
    )
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds per condition.")
    parser.add_argument("--seed-start", type=int, default=0, help="First seed index.")
    parser.add_argument("--out", default="results", help="Output root directory.")
    parser.add_argument("--run-id", default=None,
                        help="Run identifier; defaults to a UTC timestamp.")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Training epochs per run.")
    parser.add_argument("--ticks", type=int, default=None,
                        help="Override the trial length.")
    parser.add_argument("--readout-ticks", type=int, default=None,
                        help="Override the readout window length.")
    parser.add_argument(
        "--readout-mode", default="any_tick",
        choices=["any_tick", "window", "rate"],
        help="How an output unit's spikes become a decision: any_tick (V1), the "
             "trailing window, or a rate threshold inside it.",
    )
    parser.add_argument(
        "--phase-order", default="INHIB_FIRST",
        choices=["INHIB_FIRST", "EXC_FIRST", "SIMULTANEOUS"],
        help="WHEN a post-synaptic neuron receives its input: two waves with "
             "inhibition first (V1), two waves with excitation first, or a single "
             "wave where coincident excitation and inhibition cancel exactly.",
    )
    parser.add_argument(
        "--credit-hops", type=int, default=None,
        help="How many hops upstream the per-unit reward is propagated to hidden "
             "units (V1 used one). 0 gives the no-routing ablation.",
    )
    parser.add_argument("--no-credit-routing", action="store_true",
                        help="Stop hidden units receiving any reward at all.")
    parser.add_argument("--target-accuracy", type=float, default=None,
                        help="Accuracy treated as converged (default 1.0).")
    parser.add_argument("--check-every", type=int, default=None,
                        help="Consider growth every N epochs (default 1).")
    parser.add_argument("--direct-delay", type=int, default=None,
                        help="Delay of the initial direct input->output wiring (default 1).")
    parser.add_argument("--local-readout-lr", type=float, default=None,
                        help="Learning rate of the P3 local readout heads.")
    parser.add_argument("--eta-local", type=float, default=None,
                        help="Rate at which the P3 local error modulates plasticity.")
    parser.add_argument("--no-early-stop", action="store_true",
                        help="Keep training after convergence instead of stopping.")
    parser.add_argument("--no-lock", action="store_true",
                        help="Do not lock converged units (V1 locked them).")
    parser.add_argument("--input-weight-range", default=None,
                        help="Initial input-side weight range as lo,hi (default 0.30,0.60).")
    parser.add_argument("--output-weight-range", default=None,
                        help="Initial output-side weight range as lo,hi.")
    parser.add_argument("--growth", default=None,
                        help="Override the growth policy for every rule. Per-policy "
                             "parameters may be appended as name:param=value, e.g. "
                             "'residual_cascade:patience=5,warmup_epochs=0'.")
    parser.add_argument("--budget", default="none",
                        help="Budget preset name, or 'none' for unbudgeted runs.")
    parser.add_argument("--initial-hidden", type=int, default=0,
                        help="Hidden units present before training starts.")
    parser.add_argument("--local-supervision", action="store_true",
                        help="Enable per-depth local readout heads on intermediate targets (P3).")
    parser.add_argument("--save-history", action="store_true",
                        help="Write per-epoch history and growth events to CSV.")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Worker processes; falls back to 1 when unavailable.")
    parser.add_argument("--baseline-rule", default="graded_trace",
                        help="Rule handed to learning baselines (fixed_topology); "
                             "'none' scores them untrained.")
    parser.add_argument("--quiet", action="store_true", help="Only log warnings.")
    parser.add_argument("--log-level", default=None, help="Explicit log level.")
    return parser


def resolve_settings(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
) -> tuple[argparse.Namespace, dict[str, Any], dict[str, Any]]:
    """Resolve settings from the experiment file and the command line.

    Returns
    -------
    tuple
        ``(namespace, settings, file_values)`` where ``settings`` is the merged
        mapping with every key present.

    Precedence is **file, then explicit command-line flag, then built-in default**.
    The middle step is why this parses twice: the second pass replaces every
    default with ``None``, so it contains only what the user actually typed.
    Comparing against argparse's display defaults instead would be wrong -
    ``--seeds 5`` and an omitted ``--seeds`` are indistinguishable that way, so a
    file's ``seeds = 30`` would win over an explicit ``--seeds 5``.

    ``None`` is the sentinel rather than :data:`argparse.SUPPRESS` because
    ``SUPPRESS`` is a *string*, which argparse then tries to type-convert for an
    ``int``-typed option (yielding ``invalid int value: '==SUPPRESS=='``).  No
    command-line value can be ``None``, so nothing is lost.
    """
    args = parser.parse_args(argv)

    saved: dict[str, Any] = {}
    for action in parser._actions:  # noqa: SLF001 - set_defaults is the public path
        if action.dest != "help":
            saved[action.dest] = action.default
    try:
        parser.set_defaults(**{dest: None for dest in saved})
        second_pass = vars(parser.parse_args(argv))
    finally:
        parser.set_defaults(**saved)
    explicit = {key: value for key, value in second_pass.items() if value is not None}
    explicit.pop("config", None)
    explicit.pop("dump_config", None)

    file_values: dict[str, Any] = {}
    if args.config:
        file_values = load_experiment(args.config)
        unknown = sorted(set(file_values) - set(EXPERIMENT_DEFAULTS))
        if unknown:
            raise SystemExit(
                f"{args.config} sets key(s) {unknown} that the runner does not accept; "
                f"accepted keys: {sorted(EXPERIMENT_DEFAULTS)}"
            )

    settings = {**EXPERIMENT_DEFAULTS, **file_values, **explicit}
    return args, settings, file_values


def _build_config(settings: Mapping[str, Any]) -> SweepConfig:
    """Turn a resolved settings mapping into a :class:`SweepConfig`.

    Everything comes from the mapping, never from ``argparse`` Namespace
    attributes, so an experiment file and a flag are literally the same input by the
    time they get here.
    """
    only = [name.strip() for name in str(settings.get("tasks") or "").split(",") if name.strip()]
    if isinstance(settings.get("tasks"), (list, tuple)):
        only = [str(name).strip() for name in settings["tasks"] if str(name).strip()]
    suite = get_suite(str(settings.get("suite") or "arithmetic"), only=only or None)
    rule_specs = tuple(parse_rule_list(_as_spec_string(settings.get("rules"))))

    baseline_names = settings.get("baselines")
    if isinstance(baseline_names, str):
        baseline_names = [name.strip() for name in baseline_names.split(",") if name.strip()]
    baseline_names = tuple(baseline_names or ())
    for name in baseline_names:
        if name not in available_baselines():
            raise SystemExit(f"unknown baseline {name!r}; available: {available_baselines()}")

    seeds_count = int(settings.get("seeds") or 0)
    if seeds_count < 1:
        raise SystemExit("at least one seed is required (seeds >= 1)")
    seed_start = int(settings.get("seed_start") or 0)
    seeds = tuple(range(seed_start, seed_start + seeds_count))

    run_id = settings.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trainer = TrainerConfig(
        epochs=int(settings.get("epochs") or 60),
        ticks=_as_optional_int(settings.get("ticks")),
        readout_ticks=_as_optional_int(settings.get("readout_ticks")),
        readout_mode=settings.get("readout_mode") or "any_tick",
        phase_order=settings.get("phase_order") or "INHIB_FIRST",
        initial_hidden=int(settings.get("initial_hidden") or 0),
        local_supervision=bool(settings.get("local_supervision")),
        **{
            key: value
            for key, value in {
                "target_accuracy": _as_optional_float(settings.get("target_accuracy")),
                "check_every": _as_optional_int(settings.get("check_every")),
                "direct_delay": _as_optional_int(settings.get("direct_delay")),
                "local_readout_lr": _as_optional_float(settings.get("local_readout_lr")),
                "eta_local": _as_optional_float(settings.get("eta_local")),
                "credit_hops": _as_optional_int(settings.get("credit_hops")),
                "stop_when_converged": _as_bool_override(
                    settings.get("no_early_stop"), invert=True
                ),
                "lock_on_convergence": _as_bool_override(settings.get("no_lock"), invert=True),
                "route_credit_to_hidden": _as_bool_override(
                    settings.get("no_credit_routing"), invert=True
                ),
                "input_weight_range": _as_range(settings.get("input_weight_range")),
                "output_weight_range": _as_range(settings.get("output_weight_range")),
            }.items()
            if value is not None
        },
    )

    return SweepConfig(
        run_id=run_id,
        seeds=seeds,
        rule_specs=rule_specs,
        baseline_names=baseline_names,
        growth_override=settings.get("growth") or None,
        trainer=trainer,
        budget=_parse_budget(str(settings.get("budget") or "none")),
        out_dir=Path(str(settings.get("out") or "results")),
        save_history=bool(settings.get("save_history")),
        jobs=max(1, int(settings.get("jobs") or 1)),
        suite=suite.name,
        tasks=suite.tasks,
        baseline_rule=(
            None
            if str(settings.get("baseline_rule") or "").strip().lower() in {"none", ""}
            else str(settings["baseline_rule"])
        ),
        argv=(),
    )


def _as_spec_string(value: Any) -> str:
    """Render the ``rules`` setting as the comma-separated spec text."""
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value or "")


def _as_optional_int(value: Any) -> int | None:
    """Coerce to ``int`` or ``None`` (so an absent value keeps the built-in default)."""
    if value is None or value == "":
        return None
    return int(value)


def _as_optional_float(value: Any) -> float | None:
    """Coerce to ``float`` or ``None``."""
    if value is None or value == "":
        return None
    return float(value)


def _as_bool_override(value: Any, *, invert: bool = False) -> bool | None:
    """Map a negative flag (``--no-lock``) onto the field it disables.

    Returns ``None`` when the flag was not given, so that the field keeps its own
    default instead of being forced to ``True``.
    """
    if value is None:
        return None
    flag = bool(value)
    return (not flag) if invert else flag


def _as_range(value: Any) -> tuple[float, float] | None:
    """Normalise a weight range from a file list or a ``"lo,hi"`` string."""
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    return _parse_range(str(value))


def _parse_range(text: str | None) -> tuple[float, float] | None:
    """Parse ``"lo,hi"`` into a weight range, or ``None`` when not requested."""
    if not text:
        return None
    parts = [piece.strip() for piece in text.split(",")]
    if len(parts) != 2:
        raise SystemExit(f"expected a range as 'lo,hi', got {text!r}")
    try:
        low, high = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise SystemExit(f"range bounds must be numbers, got {text!r}") from exc
    if high < low:
        raise SystemExit(f"range high bound {high} is below the low bound {low}")
    return (low, high)


def _parse_budget(name: str) -> Budget | None:
    """Resolve a budget preset name (``none`` disables the budget)."""
    text = name.strip().lower()
    if text in {"none", ""}:
        return None
    from ..cost.budget import DEFAULT_BUDGETS

    if text not in DEFAULT_BUDGETS:
        raise SystemExit(
            f"unknown budget preset {name!r}; available: {sorted(DEFAULT_BUDGETS)} or 'none'"
        )
    return DEFAULT_BUDGETS[text]


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m biointegrator.bench.run``.

    Settings come from an optional experiment file and from the command line, with
    flags beating the file.  ``--dump-config`` writes the resolved result back out
    as a TOML file and exits, which is both how a study is started (dump, edit,
    commit, run) and how a finished table is explained.
    """
    parser = build_parser()
    args, settings, file_values = resolve_settings(parser, argv)
    configure_logging(
        level=settings.get("log_level") or ("WARNING" if settings.get("quiet") else "INFO")
    )
    if args.config:
        _log.info("loaded experiment file %s (%d setting(s))", args.config, len(file_values))

    if args.dump_config:
        text = render_experiment_template(
            rules=str(_as_spec_string(settings.get("rules"))).split(","),
            title=f"BioIntegrator V2 experiment (run_id={settings.get('run_id') or 'auto'})",
            notes=(
                "Written by --dump-config: this is the effective configuration.\n"
                f"suite={settings.get('suite')} seeds={settings.get('seeds')} "
                f"epochs={settings.get('epochs')} phase_order={settings.get('phase_order')} "
                f"readout_mode={settings.get('readout_mode')} growth={settings.get('growth')}"
            ),
        )
        if args.dump_config == "-":
            sys.stdout.write(text)
        else:
            target = Path(args.dump_config)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            sys.stdout.write(f"wrote experiment template to {target}\n")
        sys.stdout.flush()
        return 0

    config = _build_config(settings)
    config.argv = tuple(
        ["biointegrator.bench.run", *(argv if argv is not None else sys.argv[1:])]
    )

    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    outcome = _execute_with_optional_processes(config)
    run_dir = config.out_dir / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    written = Reporter(config, outcome).write(run_dir, started_utc=started_utc)

    _log.info(
        "sweep complete: %d runs, %d failures, %.1fs",
        outcome.n_runs,
        len(outcome.failures),
        outcome.wall_time_s,
    )
    for label, path in written.items():
        _log.info("  wrote %s: %s", label, path)
    sys.stdout.write(f"results written to {run_dir}\n")
    sys.stdout.flush()
    return 0 if not outcome.failures else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
