"""Circuit suites.

A suite is just a named list of :class:`~biointegrator.bench.tasks.Task`
objects.  The spec's headline command is ``--suite arithmetic``; this module is
what that name resolves to.

Suites are grouped by *what the circuit is*, not by which learning rule should
be used on it, because the whole point of the comparison is that the same task
is run under every rule and policy.

Note on cost: ``multiplier4x4`` has 256 patterns and is included in its own
``multiplier`` suite rather than in ``arithmetic``, so that the fast acceptance
run (``--suite arithmetic``) stays fast while the 4-bit distribution sweep
required by the spec's Definition of Done is one explicit command away.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from ..logging_setup import get_logger
from .tasks import (
    Task,
    delayed_match_task,
    full_adder_task,
    half_adder_task,
    logic_task,
    multiplier_task,
    parity_task,
    sequence_detect_task,
    temporal_xor_task,
)

__all__ = ["Suite", "SUITE_BUILDERS", "get_suite", "available_suites", "suite_names", "all_tasks"]

_log = get_logger(__name__)


@dataclass(frozen=True)
class Suite:
    """A named collection of tasks."""

    name: str
    tasks: tuple[Task, ...]
    description: str = ""

    def task(self, name: str) -> Task:
        """Look up one task by name.

        Raises
        ------
        KeyError
            If the suite does not contain it, listing what it does contain.
        """
        for candidate in self.tasks:
            if candidate.name == name:
                return candidate
        raise KeyError(
            f"suite {self.name!r} has no task {name!r}; available: "
            f"{[task.name for task in self.tasks]}"
        )

    @property
    def names(self) -> list[str]:
        """Task names in suite order."""
        return [task.name for task in self.tasks]

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self):
        return iter(self.tasks)


def _logic_suite() -> tuple[Task, ...]:
    """Elementary Boolean gates plus parity, including separable and not."""
    return (
        logic_task("and2", 2, lambda bits: int(bits[0] and bits[1]),
                   description="2-input AND (linearly separable, needs no hidden unit)."),
        logic_task("or2", 2, lambda bits: int(bits[0] or bits[1]),
                   description="2-input OR (linearly separable)."),
        logic_task("xor2", 2, lambda bits: bits[0] ^ bits[1],
                   description="2-input XOR (not linearly separable)."),
        logic_task("nand2", 2, lambda bits: int(not (bits[0] and bits[1])),
                   description="2-input NAND."),
        parity_task(3),
        parity_task(4),
    )


def _arithmetic_suite() -> tuple[Task, ...]:
    """Half adder, full adder and the 2-bit multiplier: the fast arithmetic set."""
    return (
        half_adder_task(),
        full_adder_task(),
        multiplier_task(2),
    )


def _multiplier_suite() -> tuple[Task, ...]:
    """2-bit and 4-bit array multipliers, with reference topologies."""
    return (
        multiplier_task(2),
        multiplier_task(4),
    )


def _sequence_suite() -> tuple[Task, ...]:
    """Temporal tasks: two pulses separated in time, plus a sequence detector.

    ``delayed_match`` and ``temporal_xor`` place the two informative stimuli at
    least two ticks apart, so a rule without an eligibility trace cannot
    associate them within one tick - exactly the delayed-reward problem the
    three-factor rule's trace is meant to solve.
    """
    return (
        delayed_match_task(2),
        delayed_match_task(4),
        temporal_xor_task(2),
        sequence_detect_task((1, 0, 1)),
    )


#: Suite builders.  Kept as callables so that every ``get_suite`` call returns
#: fresh ``Task`` objects (tasks are mutable dataclasses, and sharing them across
#: worker processes invites surprises).
SUITE_BUILDERS: dict[str, Callable[[], tuple[Task, ...]]] = {
    "logic": _logic_suite,
    "arithmetic": _arithmetic_suite,
    "multiplier": _multiplier_suite,
    "sequence": _sequence_suite,
}

_SUITE_DESCRIPTIONS: dict[str, str] = {
    "logic": "Elementary Boolean functions and parity: separable and inseparable cases.",
    "arithmetic": "Half adder, full adder, 2-bit multiplier (fast acceptance set).",
    "multiplier": "2-bit and 4-bit array multipliers with reference topologies.",
    "sequence": "Temporal tasks that require credit assignment across ticks.",
}


def available_suites() -> list[str]:
    """Sorted suite names, including the synthetic ``all``."""
    return sorted([*SUITE_BUILDERS, "all"])


def all_tasks() -> tuple[Task, ...]:
    """Every task of every suite, de-duplicated by name, in suite order."""
    seen: set[str] = set()
    tasks: list[Task] = []
    for name in sorted(SUITE_BUILDERS):
        for task in SUITE_BUILDERS[name]():
            if task.name in seen:
                continue
            seen.add(task.name)
            tasks.append(task)
    return tuple(tasks)


def get_suite(name: str, *, only: Sequence[str] | None = None) -> Suite:
    """Build a suite by name.

    Parameters
    ----------
    name:
        A registered suite name or ``"all"``.
    only:
        Optional list of task names to keep.  Unknown names raise, so a typo in
        a sweep configuration fails immediately instead of silently running
        fewer circuits than intended.

    Raises
    ------
    KeyError
        If the suite or one of the requested task names is unknown.
    """
    key = name.strip().lower()
    if key == "all":
        tasks = all_tasks()
        suite = Suite("all", tasks, "Every task in every suite.")
    else:
        if key not in SUITE_BUILDERS:
            raise KeyError(
                f"unknown suite {name!r}; available: {available_suites()}"
            )
        tasks = SUITE_BUILDERS[key]()
        suite = Suite(key, tasks, _SUITE_DESCRIPTIONS.get(key, ""))

    if only:
        wanted = [item.strip() for item in only if item.strip()]
        missing = [item for item in wanted if item not in suite.names]
        if missing:
            raise KeyError(
                f"suite {suite.name!r} has no task(s) {missing}; available: {suite.names}"
            )
        tasks = tuple(task for task in tasks if task.name in set(wanted))
        suite = Suite(suite.name, tasks, suite.description)
    if not suite.tasks:
        raise ValueError(f"suite {name!r} selected no tasks")
    return suite


def suite_names(tasks: Iterable[Task]) -> list[str]:
    """Task names of an iterable of tasks, preserving order."""
    return [task.name for task in tasks]
