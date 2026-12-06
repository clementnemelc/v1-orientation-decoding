"""Baseline contract.

A *baseline* is a complete competitor to the project's own rule/policy
combination: it owns how a network is built and how (or whether) it is trained,
and it returns the same :class:`BaselineResult` shape as the learned
configuration so that the report can put them in one table.

Baselines deliberately live outside the three core layers.  They may use
whatever internal machinery they like - including global gradient descent for
the surrogate-gradient baseline - because their only obligation is to produce a
network that can be scored by the same :class:`~biointegrator.bench.tasks.Task`
as everything else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..bench.tasks import Task
    from ..core.network import Network

__all__ = [
    "BaselineResult",
    "Baseline",
    "register_baseline",
    "get_baseline",
    "available_baselines",
]


@dataclass
class BaselineResult:
    """Outcome of one baseline run on one task and one seed.

    Attributes
    ----------
    name:
        Baseline identifier, e.g. ``"bptt"``.
    task:
        Task name the result refers to.
    seed:
        Seed used for construction and training.
    network:
        The scored network.  Kept so that cost metrics and structural metrics
        can be computed from the very same object that produced the accuracy.
    accuracy:
        Mean per-output-unit accuracy over the task patterns, in ``[0, 1]``.
    accuracy_per_bit:
        Accuracy of each output unit, keyed by output index.
    epochs:
        Training epochs consumed (0 for non-learning baselines).
    extra:
        Free-form, JSON-serialisable diagnostics (loss history, transfer gap,
        mapping notes, ...).
    """

    name: str
    task: str
    seed: int
    network: "Network"
    accuracy: float
    accuracy_per_bit: dict[int, float] = field(default_factory=dict)
    epochs: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def accuracy_worst_bit(self) -> float:
        """Lowest per-output-unit accuracy (a robustness proxy)."""
        return min(self.accuracy_per_bit.values()) if self.accuracy_per_bit else 0.0

    @property
    def learnable_synapse_ratio(self) -> float:
        """Fraction of the final network's synapses that learning produced."""
        return self.network.learnable_synapse_ratio

    def as_row(self, **extra_fields: Any) -> dict[str, Any]:
        """Flat record suitable for a CSV row."""
        row: dict[str, Any] = {
            "baseline": self.name,
            "task": self.task,
            "seed": self.seed,
            "accuracy": round(self.accuracy, 6),
            "accuracy_worst_bit": round(self.accuracy_worst_bit, 6),
            "epochs": self.epochs,
            "neurons_total": self.network.n_neurons,
            "neurons_hidden": self.network.n_hidden,
            "synapses": self.network.n_synapses,
            "learnable_synapse_ratio": round(self.learnable_synapse_ratio, 6),
        }
        row.update(extra_fields)
        return row


class Baseline(ABC):
    """Abstract baseline.

    Subclasses must set :attr:`name` and implement :meth:`run`.  ``__init__``
    should accept only keyword options and store them, so that a baseline can be
    described and serialised from the sweep configuration.
    """

    #: Registry key, e.g. ``"handwired"``.
    name: ClassVar[str] = "baseline"
    #: Whether this baseline performs any learning at all.
    requires_learning: ClassVar[bool] = True
    #: One-line description used in reports and in ``--help`` output.
    description: ClassVar[str] = ""

    def __init__(self, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)

    @abstractmethod
    def run(
        self,
        task: "Task",
        *,
        seed: int,
        budget: Any | None = None,
        **options: Any,
    ) -> BaselineResult:
        """Build and/or train a network for ``task`` and score it."""
        raise NotImplementedError

    @classmethod
    def supports(cls, task: "Task") -> bool:
        """Whether this baseline can be scored on ``task`` at all.

        The sweep runner consults this *before* running a condition, so an
        inapplicable pairing is recorded as a skip with a reason instead of
        showing up as a failure.  Without it, a hand-wired baseline asked for a
        circuit it does not contain would look like a broken run.
        """
        return True

    def unsupported_reason(self, task: "Task") -> str:
        """Explanation recorded when :meth:`supports` returns ``False``."""
        return f"{self.name} does not support task {task.name!r}"

    # ------------------------------------------------------------------ helpers
    def describe(self) -> dict[str, Any]:
        """Serialisable description for the run manifest."""
        return {
            "name": self.name,
            "requires_learning": self.requires_learning,
            "description": self.description,
            "options": dict(self.options),
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r} options={self.options}>"


_BASELINE_REGISTRY: dict[str, type[Baseline]] = {}


def register_baseline(cls: type[Baseline]) -> type[Baseline]:
    """Class decorator registering a baseline under its :attr:`Baseline.name`."""
    key = cls.name
    if not key or key == "baseline":
        raise ValueError(f"{cls.__name__} must define a non-default class attribute 'name'")
    _BASELINE_REGISTRY[key] = cls
    return cls


def get_baseline(name: str, **options: Any) -> Baseline:
    """Instantiate a registered baseline by name.

    Raises
    ------
    KeyError
        If the name is unknown, listing what is available.
    """
    if name not in _BASELINE_REGISTRY:
        raise KeyError(
            f"unknown baseline {name!r}; available: {sorted(_BASELINE_REGISTRY)}"
        )
    return _BASELINE_REGISTRY[name](**options)


def available_baselines() -> list[str]:
    """Sorted names of all registered baselines."""
    return sorted(_BASELINE_REGISTRY)
