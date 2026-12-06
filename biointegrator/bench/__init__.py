"""Benchmark layer: declarative tasks, suites, the trainer and the sweep.

Public API
----------
:class:`Task`
    A circuit-level problem as data: patterns, readout convention, an optional
    reference topology and optional intermediate targets.
:func:`get_suite`
    Named suites of tasks (``logic``, ``arithmetic``, ``multiplier``, ``sequence``).
:class:`Trainer`
    Drives the engine, the rule and the growth policy for one experiment.
:class:`RunResult`
    The per-seed row of the comparison table.

The sweep CLI and the report generator live in :mod:`biointegrator.bench.run` and
:mod:`biointegrator.bench.report`.  They are deliberately **not** imported here:
importing a module that is also a ``python -m`` entry point makes ``runpy`` load
it twice and emit a warning, so those two are imported explicitly by whoever
needs them.

    python -m biointegrator.bench.run --suite arithmetic --seeds 5
    python -m biointegrator.bench.report results/<run_id>/results.csv
"""

from __future__ import annotations

from .suites import Suite, available_suites, get_suite
from .tasks import (
    DEFAULT_TICKS,
    PatternResult,
    ReadoutMode,
    Task,
    TaskEvaluation,
    UnitReadout,
    evaluate_task,
    full_adder_task,
    half_adder_task,
    logic_task,
    multiplier_task,
    parity_task,
    run_trial,
)
from .trainer import RunResult, Trainer, TrainerConfig, TrainingResult, build_default_network

__all__ = [
    "DEFAULT_TICKS",
    "PatternResult",
    "ReadoutMode",
    "RunResult",
    "Suite",
    "Task",
    "TaskEvaluation",
    "Trainer",
    "TrainerConfig",
    "TrainingResult",
    "UnitReadout",
    "available_suites",
    "build_default_network",
    "evaluate_task",
    "full_adder_task",
    "get_suite",
    "half_adder_task",
    "logic_task",
    "multiplier_task",
    "parity_task",
    "run_trial",
]
