"""Export BioIntegrator V2 models and sweeps for the web viewer.

What this tool is for
---------------------
The viewer (``web/app``) is a static page: it draws whatever JSON it is given and
computes its metrics in the browser.  Something has to *produce* that JSON, at
full precision, from the Python pipeline - that is this module.  It is the only
place where a viewer artifact is written, so "what the picture shows" and "what
the CSV measured" cannot drift apart.

Two commands, both idempotent:

``samples``
    Export the deterministic hand-wired circuits (the V1 full adder artifact and
    the vendored hand-wired 4-bit multiplier), optionally a trained network, and
    write ``web/models/manifest.json``.

``runs``
    Scan one or more sweep result directories, write ``web/runs/index.json`` with
    the summary tables inline, and re-export the *final network* of a chosen
    condition (network graph + metrics + training history) so a sweep can be
    inspected in the viewer rather than only in a CSV.

Usage
-----
::

    python -m biointegrator.viz.export_web samples
    python -m biointegrator.viz.export_web samples --train-cascade
    python -m biointegrator.viz.export_web runs --results ../../_v2_smoke/final_arith
    python -m biointegrator.viz.export_web serve --port 8765

Every artifact carries its provenance: the package version, the git commit, the
seed and the rule that produced it, all copied out of the run's own config
snapshot where one exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import SCHEMA_VERSION, __version__
from ..bench.report import read_csv
from ..bench.suites import available_suites, get_suite
from ..bench.tasks import Task
from ..core.network import Network
from ..cost.estimator import default_estimator
from ..io.export import detect_git_commit
from ..io.schema import build_document, write_document
from ..logging_setup import configure_logging, get_logger
from ..viz.adapter import to_viewer_dict

__all__ = [
    "WebExportError",
    "SampleSpec",
    "DEFAULT_WEB_ROOT",
    "export_samples",
    "export_runs",
    "write_manifest",
    "main",
]

_log = get_logger(__name__)

#: Default location of the static viewer, relative to the package.
DEFAULT_WEB_ROOT = Path(__file__).resolve().parents[2] / "web"

#: Where exported models live inside the web root.
MODELS_DIR = "models"

#: Where exported runs live inside the web root.
RUNS_DIR = "runs"

#: File names of the per-run artifacts.
RUN_INDEX_FILE = "index.json"
RUN_GRAPH_FILE = "network_graph.json"
RUN_METRICS_FILE = "metrics.json"
RUN_HISTORY_FILE = "history.csv"


class WebExportError(RuntimeError):
    """Raised when a requested artifact cannot be produced."""


@dataclass(frozen=True)
class SampleSpec:
    """One model to export for the viewer.

    Attributes
    ----------
    name:
        Display name in the viewer's library.
    file:
        File name written under ``web/models/``.
    description:
        One line shown on the library card.
    build:
        Callable returning the network (kept as a callable so a sample is only
        built when it is asked for).
    source:
        Human-readable provenance string; never empty, because an artifact whose
        origin is unknown is exactly the problem the V2 schema exists to solve.
    """

    name: str
    file: str
    description: str
    build: Any
    source: str


def _samples(train_cascade: bool, seed: int, epochs: int) -> list[SampleSpec]:
    """Build the list of samples to export.

    Parameters
    ----------
    train_cascade:
        Also train a ``cascade`` run on the full adder and export the result.  A
        trained network is the interesting half of the story (the hand-wired ones
        are the upper bound), but training costs seconds to minutes, so it is
        opt-in.
    seed:
        Seed for the trained run.
    epochs:
        Epoch budget for the trained run.
    """
    from ..baselines.handwired import build_full_adder, build_half_adder, build_v1_multiplier

    specs = [
        SampleSpec(
            name="Full adder (hand-wired, V1 artifact)",
            file="full_adder_handwired.json",
            description="V1's verified minimal full adder: 2 hidden neurons, 100% Sum/Carry.",
            build=lambda: build_full_adder(seed=seed),
            source="biointegrator.baselines.handwired.build_full_adder (V1 artifact, replay-verified)",
        ),
        SampleSpec(
            name="Half adder (hand-wired)",
            file="half_adder_handwired.json",
            description="V1's hand-wired half adder: 1 inhibitory hidden neuron, delays aligned.",
            build=lambda: build_half_adder(seed=seed),
            source="biointegrator.baselines.handwired.build_half_adder (done/half_adder.py)",
        ),
        SampleSpec(
            name="4-bit multiplier (hand-wired, V1 model)",
            file="multiplier4x4_handwired.json",
            description="V1's hand-wired 4x4 array multiplier, imported through the schema.",
            build=lambda: build_v1_multiplier(seed=seed),
            source="vendor/v1_models/snn_lean_model_30.json via io.schema.load_v1_network",
        ),
    ]
    if train_cascade:
        from ..growth import make_growth_policy
        from ..plasticity import make_rule

        def train() -> Network:
            from ..bench.trainer import Trainer, TrainerConfig

            task = _task("full_adder")
            rule = make_rule("cascade")
            trainer = Trainer(
                task,
                rule,
                make_growth_policy("residual_cascade"),
                config=TrainerConfig(epochs=epochs, record_history=True),
                seed=seed,
            )
            result = trainer.run()
            _log.info(
                "trained cascade full adder: accuracy %.3f, hidden %d, ratio %.3f",
                result.evaluation.mean_bit_accuracy,
                result.network.n_hidden,
                result.network.learnable_synapse_ratio,
            )
            return result.network

        specs.append(
            SampleSpec(
                name=f"Full adder (cascade, seed {seed})",
                file="full_adder_cascade.json",
                description="Grown and trained by ResidualCascadeGrowth with the cascade preset.",
                build=train,
                source=f"bench.Trainer(cascade, seed={seed}, epochs={epochs})",
            )
        )
    return specs


def _task(name: str) -> Task:
    """Resolve a task by name from the suites."""
    for suite_name in available_suites():
        suite = get_suite(suite_name)
        for task in suite.tasks:
            if task.name == name:
                return task
    raise WebExportError(f"unknown task {name!r}; available suites: {available_suites()}")


def _network_summary(network: Network, *, task: Task | None = None) -> dict[str, Any]:
    """The card/telemetry block written next to every exported model."""
    cost = default_estimator().estimate_network(network)
    summary: dict[str, Any] = {
        "nodes": network.n_neurons,
        "synapses": network.n_synapses,
        "layers": network.n_layers,
        "hidden": network.n_hidden,
        "learnable_synapses": network.n_learnable_synapses,
        "learnable_ratio": network.learnable_synapse_ratio,
        "critical_path_ticks": cost.critical_path_ticks,
        "energy_proxy": cost.energy_proxy,
        "seed": network.seed_used,
    }
    if task is not None:
        summary["task"] = task.as_dict()
    return summary


def export_samples(
    web_root: Path | str = DEFAULT_WEB_ROOT,
    *,
    train_cascade: bool = False,
    seed: int = 0,
    epochs: int = 200,
    spike_trace: bool = True,
) -> dict[str, Any]:
    """Export every sample model and rewrite the viewer's model manifest.

    Parameters
    ----------
    web_root:
        Root of the static viewer; ``web/models/`` is created inside it.
    train_cascade:
        Add a trained cascade full-adder sample (see :func:`_samples`).
    seed:
        Seed for every built / trained sample.
    epochs:
        Epoch budget for the trained sample.
    spike_trace:
        Record a spike trace for each sample.  A trace is what lets the viewer
        replay a stimulus without re-running the engine, and it is produced by
        replaying the task's first pattern.

    Returns
    -------
    dict
        ``{"manifest": path, "models": [entries]}``.
    """
    root = Path(web_root)
    models_dir = root / MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for spec in _samples(train_cascade, seed, epochs):
        network = spec.build()
        trace = _replay_trace(network) if spike_trace else None
        document = build_document(
            network,
            spike_trace=trace,
            git_commit=detect_git_commit(),
            notes=(spec.source,),
        )
        path = models_dir / spec.file
        write_document(document, path)
        entry = {
            "name": spec.name,
            "file": spec.file,
            "description": spec.description,
            "source": spec.source,
            "kind": "sample",
            "schema_version": SCHEMA_VERSION,
        }
        entry.update(_network_summary(network))
        entries.append(entry)
        _log.info("exported %s -> %s", spec.name, path)

    manifest = {
        "generated_by": "biointegrator.viz.export_web",
        "package_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "models": entries,
    }
    manifest_path = write_manifest(models_dir / "manifest.json", manifest)
    return {"manifest": str(manifest_path), "models": entries}


def _replay_trace(network: Network, *, pattern_index: int | None = None) -> dict[str, Any] | None:
    """Replay one task pattern and return the compact spike trace, or ``None``.

    The network is put into spike-recording mode and driven with a pattern of
    whichever task matches its shape.  Which pattern matters: the *first* pattern
    of a Boolean task is all zeros, and a trace of an idle network draws nothing
    at all - so the default is chosen to be maximally active (see
    :func:`_busiest_pattern`) rather than maximally simple.  A network whose shape
    matches no task (a hand-wired multiplier with 8 inputs, for instance) gets a
    neutral stimulus instead: every input fires on tick 1, which is still enough
    to make the wiring visibly travel through the circuit.
    """
    from ..io.schema import spike_trace_from_network
    from ..core.params import SimParams

    task = _matching_task(network)
    ticks = task.ticks if task is not None else max(8, network.n_layers + 1)
    stimulus: list[int] | None = None
    if task is not None and task.n_inputs == len(network.input_neurons()):
        index = _busiest_pattern(task) if pattern_index is None else pattern_index
        stimulus = [int(bit) for bit in task.patterns[index][0]]

    original = network.params
    network.params = SimParams(
        ticks_per_trial=ticks,
        readout_ticks=min(original.readout_ticks, ticks),
        phase_order=original.phase_order,
        record_spikes=True,
        clamp_overlong_delay=original.clamp_overlong_delay,
        strict=original.strict,
    )
    try:
        network.reset_state()
        values = [1] * len(network.input_neurons()) if stimulus is None else stimulus
        for tick_index in range(ticks):
            network.inject(values if tick_index == 0 else [0] * len(values))
            network.step()
        return spike_trace_from_network(network)
    finally:
        network.params = original


def _busiest_pattern(task: Task) -> int:
    """Index of the pattern with the most active input bits.

    A trace is a *picture of the circuit working*; the all-zero pattern (which is
    pattern 0 of every Boolean task here) would show a still image.  Ties break on
    the smallest index, so the choice is deterministic.
    """
    best_index = 0
    best_count = -1
    for index, (inputs, _targets) in enumerate(task.patterns):
        count = sum(1 for bit in inputs if int(bit))
        if count > best_count:
            best_count = count
            best_index = index
    return best_index


def _matching_task(network: Network) -> Task | None:
    """The first suite task whose input/output shape matches ``network``."""
    inputs = len(network.input_neurons())
    outputs = len(network.output_neurons())
    for suite_name in available_suites():
        for task in get_suite(suite_name).tasks:
            if task.n_inputs == inputs and task.n_outputs == outputs:
                return task
    return None


def write_manifest(path: Path, payload: dict[str, Any]) -> Path:
    """Write a manifest as indented UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------ runs
def export_runs(
    sources: Iterable[Path | str],
    web_root: Path | str = DEFAULT_WEB_ROOT,
    *,
    graph_condition: tuple[str, str] | None = None,
    train_graph: bool = True,
    seed: int = 0,
    max_graph_epochs: int = 200,
) -> dict[str, Any]:
    """Publish sweep results (and optionally one network graph) to the viewer.

    Parameters
    ----------
    sources:
        Result directories (each holding ``results.csv``) or single CSV files.
    web_root:
        Root of the static viewer; ``web/runs/`` is created inside it.
    graph_condition:
        ``(task, rule)`` of the condition whose final network should be exported
        as ``network_graph.json``.  ``None`` picks the first condition that has a
        matching task.
    train_graph:
        Train the chosen condition to reproduce its network.  A sweep writes CSVs,
        not networks (V1's problem in reverse: the numbers were reproducible and
        the artifact was not), so the graph is regenerated here.
    seed:
        Seed for the regenerated graph.
    max_graph_epochs:
        Epoch ceiling for the regeneration.

    Returns
    -------
    dict
        ``{"index": path, "runs": [entries]}``.
    """
    root = Path(web_root)
    runs_dir = root / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for source in sources:
        path = Path(source)
        run_dir = path.parent if path.is_file() else path
        csv_path = path if path.is_file() else run_dir / "results.csv"
        if not csv_path.is_file():
            _log.warning("skipping %s: no results.csv", run_dir)
            continue
        rows = read_csv(csv_path)
        summary_path = run_dir / "summary.csv"
        summary = read_csv(summary_path) if summary_path.is_file() else []
        config = _read_json(run_dir / "config.json")
        manifest = _read_json(run_dir / "manifest.json")

        run_id = (manifest or {}).get("run_id") or run_dir.name
        target = runs_dir / run_id
        target.mkdir(parents=True, exist_ok=True)
        (target / "results.csv").write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
        if summary_path.is_file():
            (target / "summary.csv").write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
        markdown_path = run_dir / "summary.md"
        if markdown_path.is_file():
            (target / "summary.md").write_text(markdown_path.read_text(encoding="utf-8"), encoding="utf-8")

        entry: dict[str, Any] = {
            "id": run_id,
            "kind": "run",
            "source_dir": str(run_dir),
            "n_rows": len(rows),
            "summary": summary,
            "config": config,
            "manifest": manifest,
            "hasGraph": False,
        }

        selection = graph_condition or _pick_condition(summary or rows)
        if selection is not None and train_graph:
            graph_entry = _export_condition_graph(
                selection,
                target,
                seed=seed,
                epochs=max_graph_epochs,
            )
            if graph_entry is not None:
                entry.update(graph_entry)
        entries.append(entry)
        _log.info("published run %s (%d rows) to %s", run_id, len(rows), target)

    index_path = write_manifest(
        runs_dir / RUN_INDEX_FILE,
        {
            "generated_by": "biointegrator.viz.export_web",
            "package_version": __version__,
            "runs": entries,
        },
    )
    return {"index": str(index_path), "runs": entries}


def _pick_condition(rows: Sequence[dict[str, Any]]) -> tuple[str, str] | None:
    """Choose the ``(task, rule)`` to export a graph for.

    Preference order: a condition whose mean accuracy is highest, because that is
    the network someone wants to look at; ties break on the rule name so the
    choice is deterministic.
    """
    if not rows:
        return None
    def accuracy(row: dict[str, Any]) -> float:
        for key in ("accuracy_mean", "accuracy"):
            value = row.get(key)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return 0.0
        return 0.0
    best = max(rows, key=lambda row: (accuracy(row), str(row.get("rule", ""))))
    task = str(best.get("task", ""))
    rule = str(best.get("rule", ""))
    if not task or not rule or rule in {"handwired", "fixed_topology", "bptt"}:
        return None
    return (task, rule)


def _export_condition_graph(
    selection: tuple[str, str],
    target: Path,
    *,
    seed: int,
    epochs: int,
) -> dict[str, Any] | None:
    """Reproduce one condition's network and write it as a run artifact."""
    from ..bench.trainer import Trainer, TrainerConfig
    from ..growth import make_growth_policy
    from ..plasticity import get_preset, make_rule

    task_name, rule_name = selection
    try:
        task = _task(task_name)
    except WebExportError as exc:
        _log.warning("%s", exc)
        return None

    preset_name = rule_name.split(":", 1)[0]
    growth_name = None
    try:
        growth_name = get_preset(preset_name).growth
    except KeyError:
        _log.warning("unknown rule preset %r; exporting the graph untrained", rule_name)
    config = TrainerConfig(epochs=epochs, record_history=True)
    trainer = Trainer(
        task,
        make_rule(rule_name),
        make_growth_policy(growth_name) if growth_name else None,
        config=config,
        seed=seed,
    )
    result = trainer.run()
    network = result.network
    trace = _replay_trace(network)
    document = build_document(
        network,
        spike_trace=trace,
        git_commit=detect_git_commit(),
        notes=(
            f"regenerated for the viewer: task={task_name} rule={rule_name} seed={seed} "
            f"epochs={epochs}",
            f"measured accuracy {result.evaluation.mean_bit_accuracy:.4f}, "
            f"hidden neurons {network.n_hidden}",
        ),
    )
    write_document(document, target / RUN_GRAPH_FILE)
    metrics = _network_summary(network, task=task)
    metrics.update(
        {
            "condition": {"task": task_name, "rule": rule_name, "seed": seed, "epochs_run": result.epochs_run},
            "accuracy": result.evaluation.mean_bit_accuracy,
            "accuracy_worst_bit": result.evaluation.accuracy_worst_bit,
            "case_accuracy": result.evaluation.case_accuracy,
            "spikes_per_case": result.evaluation.spikes_per_case,
            "convergence_epoch": result.convergence_epoch,
            "budget_violations": list(result.budget_violations),
            "cost": default_estimator().estimate_network(network).to_dict(),
        }
    )
    (target / RUN_METRICS_FILE).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    history_rows = result.epoch_rows()
    if history_rows:
        from ..bench.report import write_csv

        write_csv(target / RUN_HISTORY_FILE, history_rows)
    _log.info(
        "regenerated %s/%s network: %d neurons, %d synapses, accuracy %.3f",
        task_name,
        rule_name,
        network.n_neurons,
        network.n_synapses,
        result.evaluation.mean_bit_accuracy,
    )
    return {
        "hasGraph": True,
        "graphCondition": {"task": task_name, "rule": rule_name, "seed": seed},
        "graphMetrics": metrics,
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, returning ``None`` when it is missing or malformed."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


# ----------------------------------------------------------------------- serve
def serve(web_root: Path | str = DEFAULT_WEB_ROOT, *, host: str = "127.0.0.1", port: int = 8765) -> int:
    """Serve the static viewer over HTTP (ES modules cannot be loaded from ``file://``).

    The server is deliberately tiny and read-only: it maps every request to a file
    under ``web/`` and refuses anything that escapes the directory.

    Parameters
    ----------
    web_root:
        Directory to serve.
    host, port:
        Bind address.

    Returns
    -------
    int
        ``0`` when the server is stopped by the user.
    """
    import functools
    import http.server

    root = Path(web_root).resolve()
    if not (root / "app" / "index.html").is_file():
        raise WebExportError(f"{root} does not look like the viewer root (app/index.html missing)")

    class Handler(http.server.SimpleHTTPRequestHandler):
        """Static handler with an explicit MIME map and no caching."""

        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".js": "text/javascript; charset=utf-8",
            ".mjs": "text/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
            ".md": "text/markdown; charset=utf-8",
        }

        def end_headers(self) -> None:  # noqa: D102 - inherited contract
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102
            _log.debug("%s - %s", self.address_string(), fmt % args)

    handler = functools.partial(Handler, directory=str(root))
    # Threaded because browsers open idle speculative connections, and a
    # single-threaded server blocks on those and stops answering real requests.
    with http.server.ThreadingHTTPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/app/index.html"
        print(f"BioIntegrator viewer: {url}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    return 0


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the web exporter / server."""
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.viz.export_web",
        description=(
            "Export models and sweep results for the BioIntegrator V2 web viewer, "
            "or serve the viewer locally."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--web-root",
        default=str(DEFAULT_WEB_ROOT),
        help="Root of the static viewer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    samples = sub.add_parser("samples", help="Export the hand-wired samples (and optionally a trained one).")
    samples.add_argument("--train-cascade", action="store_true", help="Also train and export a cascade network.")
    samples.add_argument("--seed", type=int, default=0, help="Seed for the built / trained samples.")
    samples.add_argument("--epochs", type=int, default=200, help="Epoch budget for the trained sample.")
    samples.add_argument("--no-trace", action="store_true", help="Do not record a spike trace.")

    runs = sub.add_parser("runs", help="Publish sweep result directories to the viewer.")
    runs.add_argument("results", nargs="+", help="Result directories (or results.csv files).")
    runs.add_argument("--task", default=None, help="Task of the condition to export a graph for.")
    runs.add_argument("--rule", default=None, help="Rule of the condition to export a graph for.")
    runs.add_argument("--seed", type=int, default=0, help="Seed for the regenerated graph.")
    runs.add_argument("--epochs", type=int, default=200, help="Epoch ceiling for the regenerated graph.")
    runs.add_argument("--no-graph", action="store_true", help="Publish the tables only.")

    serve_cmd = sub.add_parser("serve", help="Serve the viewer over HTTP.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host.")
    serve_cmd.add_argument("--port", type=int, default=8765, help="Bind port.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m biointegrator.viz.export_web``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    root = Path(args.web_root)

    try:
        if args.command == "samples":
            outcome = export_samples(
                root,
                train_cascade=args.train_cascade,
                seed=args.seed,
                epochs=args.epochs,
                spike_trace=not args.no_trace,
            )
            sys.stdout.write(
                f"wrote {outcome['manifest']} with {len(outcome['models'])} model(s)\n"
            )
            return 0
        if args.command == "runs":
            condition = (args.task, args.rule) if args.task and args.rule else None
            outcome = export_runs(
                args.results,
                root,
                graph_condition=condition,
                train_graph=not args.no_graph,
                seed=args.seed,
                max_graph_epochs=args.epochs,
            )
            sys.stdout.write(
                f"wrote {outcome['index']} with {len(outcome['runs'])} run(s)\n"
            )
            return 0
        if args.command == "serve":
            return serve(root, host=args.host, port=args.port)
    except WebExportError as exc:
        _log.error("%s", exc)
        return 1
    parser.error(f"unknown command {args.command!r}")
    return 2


def _install_hint() -> str:
    """Explain how to make ``python -m biointegrator.viz.export_web`` importable.

    This exists because the failure is confusing in a specific way: the command is
    in every instruction (README, the parent specification, this module), and it
    works from the project directory but not from the directory *above* it, where
    ``python -m`` cannot see the package.  A bare ``No module named
    'biointegrator'`` sends people looking for a missing file instead of a missing
    editable install, so the message names both remedies.
    """
    package_root = DEFAULT_WEB_ROOT.parent
    return (
        "biointegrator is not importable from here.\n"
        "\n"
        "Run the command from the project root, or install the package once:\n"
        "\n"
        f"    cd {package_root}\n"
        "    python -m pip install -e .          # then the command works anywhere\n"
        "\n"
        "Without installing, prefix the command with the project root on PYTHONPATH:\n"
        "\n"
        f'    $env:PYTHONPATH = "{package_root}"   # PowerShell\n'
        f'    PYTHONPATH="{package_root}" python -m biointegrator.viz.export_web ...\n'
    )


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())