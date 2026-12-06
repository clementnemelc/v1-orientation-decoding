"""Resource budgets: what a network is allowed to spend.

Why a budget is a first-class object
------------------------------------
The project spec makes :class:`Budget` a first-class citizen: a growth policy
must respect explicit ceilings, and a finished run must be able to *report* the
limit it broke instead of silently growing past it.  Violations are therefore
**data** - a list of human-readable strings - and never exceptions.

Traceability rule
-----------------
The project spec requires that "every number must be a traceable parameter"
and forbids hard-coding unverified hardware numbers.  Every limit in a
:class:`Budget` is therefore either chosen by the experimenter or taken from a
cited hardware specification.  :data:`DEFAULT_BUDGETS` contains
**project-chosen study limits** only - they are ceilings used to compare
learning rules and growth policies under a common constraint, and they are
*not* hardware claims.  A hardware ceiling must come from a
:class:`~biointegrator.cost.mapping.ChipSpec`, whose ``source`` citation is
mandatory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

from ..logging_setup import get_logger
from ..structure.graph import DiGraph, critical_path

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.network import Network

__all__ = [
    "Budget",
    "BudgetReport",
    "DEFAULT_BUDGETS",
    "check_budget",
    "check_network_budget",
]

_log = get_logger(__name__)

#: Every limit field of :class:`Budget`, in the order used by reports.
_LIMIT_FIELDS: tuple[str, ...] = (
    "max_neurons",
    "max_synapses",
    "max_fan_in",
    "max_fan_out",
    "max_delay",
    "max_latency_ticks",
)


def _fmt(value: float | int) -> str:
    """Render a measured value or a limit for a human-readable report string.

    Parameters
    ----------
    value:
        Number to render.

    Returns
    -------
    str
        Integral values are rendered without a decimal part (``25``, not
        ``25.0``), so violation strings read like the spec example.
    """
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _check_limit(name: str, value: Any) -> int | None:
    """Validate one optional limit.

    Parameters
    ----------
    name:
        Field name, used in the error message.
    value:
        Candidate limit; ``None`` means "unbounded".

    Returns
    -------
    int | None
        The limit as an :class:`int`, or ``None``.

    Raises
    ------
    ValueError
        If the limit is a boolean, not a whole number, or negative.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int or None, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an int or None, got {value!r}") from exc
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return int(number)


def _latency_graph(graph: DiGraph) -> DiGraph:
    """Return a copy of ``graph`` with at most one edge per endpoint pair.

    Parallel edges are collapsed to their **largest** ``delay``, which is exactly
    what a longest-delay path needs: a path can traverse one of them, so the
    largest one dominates.

    History
    -------
    This helper was written as a workaround: ``structure.graph.critical_path``
    used to rebuild an edge key as the literal ``(u, v)`` pair and therefore
    raised ``KeyError`` on a network's graph view, whose edges are stored under
    ``add_edge_keyed(synapse.id, ...)``.  **That bug is fixed** - ``critical_path``
    now looks edges up through :meth:`DiGraph.edge_endpoints`, so it accepts both
    keyed and plain edges, and a regression test covers it.

    The reduction is kept because it makes the latency computation cheaper and
    independent of how many parallel synapses a pair happens to have; it is an
    equivalence-preserving canonicalisation, no longer a workaround.

    Parameters
    ----------
    graph:
        Any graph view, with keyed parallel edges or plain ``(u, v)`` keys.

    Returns
    -------
    DiGraph
        A new graph with one edge per endpoint pair and its largest ``delay``
        attribute; node attributes are carried over.
    """
    canonical = DiGraph(name=f"{graph.name}:latency")
    for node_id, attrs in graph.nodes.items():
        canonical.add_node(node_id, **attrs)
    for key in graph.edges:
        u, v = graph.edge_endpoints(key)
        delay = graph.edge_weight(key, "delay", 1.0)
        existing = canonical.edges.get((u, v))
        if existing is None:
            canonical.add_edge(u, v, delay=delay)
        elif delay > float(existing.get("delay", 1.0)):
            existing["delay"] = delay
    return canonical


@dataclass(frozen=True, slots=True)
class Budget:
    """Optional upper limits on the resources a network may consume.

    Attributes
    ----------
    max_neurons:
        Maximum total neuron count.
    max_synapses:
        Maximum total synapse count.
    max_fan_in:
        Maximum number of incoming synapses on any single neuron.
    max_fan_out:
        Maximum number of outgoing synapses from any single neuron.
    max_delay:
        Maximum transmission delay of any single synapse, in ticks.
    max_latency_ticks:
        Maximum critical-path latency of the whole network, in ticks.
    label:
        Free-text label used in reports (for example ``"tiny"``).  It carries
        no semantics beyond traceability.

    Notes
    -----
    ``None`` on a field means "unbounded"; an all-``None`` budget is unbounded
    and can never be violated.  A limit of ``0`` is legal and means "this
    resource may not be used at all".
    """

    max_neurons: int | None = None
    max_synapses: int | None = None
    max_fan_in: int | None = None
    max_fan_out: int | None = None
    max_delay: int | None = None
    max_latency_ticks: int | None = None
    label: str = "default"

    def __post_init__(self) -> None:
        for name in _LIMIT_FIELDS:
            object.__setattr__(self, name, _check_limit(name, getattr(self, name)))
        if not isinstance(self.label, str):
            raise ValueError(f"label must be a string, got {self.label!r}")

    # ------------------------------------------------------------------ reports
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of every field."""
        data: dict[str, Any] = {name: getattr(self, name) for name in _LIMIT_FIELDS}
        data["label"] = self.label
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Budget":
        """Rebuild a budget from :meth:`to_dict` output.

        Unknown keys are ignored (and logged at ``warning`` level) so that a
        result file written by a newer version stays readable.

        Parameters
        ----------
        data:
            Mapping with any subset of the :class:`Budget` fields.

        Returns
        -------
        Budget
            Parsed budget; missing limits stay unbounded.
        """
        unknown = sorted(set(data) - set(_LIMIT_FIELDS) - {"label"})
        if unknown:
            _log.warning("Budget.from_dict: ignoring unknown keys %s", unknown)
        limits = {name: data[name] for name in _LIMIT_FIELDS if name in data}
        return cls(label=str(data.get("label", "default")), **limits)

    def merge(self, other: "Budget") -> "Budget":
        """Return the element-wise tightest budget of ``self`` and ``other``.

        Parameters
        ----------
        other:
            Budget to combine with.

        Returns
        -------
        Budget
            A new budget whose every limit is the minimum of the two set
            limits (``None`` counts as "no limit", so it never wins the
            minimum).  Labels are joined with ``"+"``, duplicates removed,
            order preserved.
        """
        merged: dict[str, Any] = {}
        for name in _LIMIT_FIELDS:
            left = getattr(self, name)
            right = getattr(other, name)
            if left is None:
                merged[name] = right
            elif right is None:
                merged[name] = left
            else:
                merged[name] = min(left, right)
        labels = list(dict.fromkeys((self.label, other.label)))
        merged["label"] = "+".join(labels)
        return Budget(**merged)

    @property
    def is_unbounded(self) -> bool:
        """``True`` when no limit is set at all."""
        return all(getattr(self, name) is None for name in _LIMIT_FIELDS)

    def describe(self) -> str:
        """Return a one-line, report-ready description of the budget."""
        if self.is_unbounded:
            return f"Budget {self.label!r}: no limits (unbounded)"
        set_limits = [name for name in _LIMIT_FIELDS if getattr(self, name) is not None]
        unset = [name for name in _LIMIT_FIELDS if getattr(self, name) is None]
        parts = ", ".join(f"{name}={_fmt(getattr(self, name))}" for name in set_limits)
        if unset:
            parts = f"{parts}; unbounded: {', '.join(unset)}"
        return f"Budget {self.label!r}: {parts}"


#: Illustrative **project-chosen study limits**, not hardware claims.
#:
#: These ceilings exist so that several learning rules / growth policies can be
#: compared under one common constraint, and so that a student can run the
#: sweep of the spec on a laptop.  Do not cite them as hardware properties:
#: per the project spec, hardware limits must come from a
#: :class:`~biointegrator.cost.mapping.ChipSpec` carrying a non-empty citation.
DEFAULT_BUDGETS: dict[str, Budget] = {
    "tiny": Budget(
        max_neurons=64,
        max_synapses=1024,
        max_fan_in=16,
        max_fan_out=16,
        max_delay=4,
        max_latency_ticks=16,
        label="tiny",
    ),
    "research": Budget(
        max_neurons=1024,
        max_synapses=65536,
        max_fan_in=64,
        max_fan_out=64,
        max_delay=8,
        max_latency_ticks=64,
        label="research",
    ),
}


def check_budget(
    budget: Budget,
    *,
    neurons: int | None = None,
    synapses: int | None = None,
    max_fan_in: int | None = None,
    max_fan_out: int | None = None,
    max_delay: int | None = None,
    critical_path_ticks: float | None = None,
    layer_count: int | None = None,
) -> list[str]:
    """Compare measured resource quantities against a budget.

    Pure function: nothing is mutated, no network is required, and exceeding a
    limit is **never** an exception - each breached limit contributes exactly
    one human-readable string.

    Parameters
    ----------
    budget:
        Limits to check against.
    neurons, synapses, max_fan_in, max_fan_out, max_delay:
        Measured quantities.  Any of them may be ``None``, which means "not
        measured" and is skipped.
    critical_path_ticks:
        Measured critical-path latency in ticks (compare with
        :attr:`Budget.max_latency_ticks`).
    layer_count:
        Number of occupied depth layers.  It is validated and logged for
        traceability but has no matching budget limit: a layer-count ceiling is
        a hardware placement property, which belongs in
        :class:`~biointegrator.cost.mapping.ChipSpec`, not in a network budget.

    Returns
    -------
    list[str]
        One violation string per exceeded limit, in a fixed order (neurons,
        synapses, fan-in, fan-out, delay, latency).  Empty means "within
        budget".

    Raises
    ------
    ValueError
        If a measured quantity is negative, which indicates a measurement bug
        rather than a budget violation.
    """
    measurements: tuple[tuple[str, float | None, str, int | None], ...] = (
        ("neurons", neurons, "max_neurons", budget.max_neurons),
        ("synapses", synapses, "max_synapses", budget.max_synapses),
        ("fan-in", max_fan_in, "max_fan_in", budget.max_fan_in),
        ("fan-out", max_fan_out, "max_fan_out", budget.max_fan_out),
        ("delay", max_delay, "max_delay", budget.max_delay),
        ("latency", critical_path_ticks, "max_latency_ticks", budget.max_latency_ticks),
    )

    violations: list[str] = []
    for quantity, measured, limit_name, limit in measurements:
        if measured is None:
            continue
        if float(measured) < 0.0:
            raise ValueError(f"{quantity} must be non-negative, got {measured!r}")
        if limit is not None and float(measured) > float(limit):
            violations.append(
                f"{quantity} {_fmt(measured)} exceeds {limit_name} {_fmt(limit)}"
            )
    if layer_count is not None:
        if layer_count < 0:
            raise ValueError(f"layers must be non-negative, got {layer_count!r}")
        _log.debug("check_budget: budget=%r layers=%d", budget.label, layer_count)
    return violations


@dataclass(frozen=True, slots=True)
class BudgetReport:
    """Result of checking one network against one budget.

    Attributes
    ----------
    budget:
        The budget that was checked.
    violations:
        Violation strings (see :func:`check_budget`); empty means "within
        budget".
    checked:
        The measured quantities the check used, keyed by name.  Keeping them
        next to the verdict makes a report self-explanatory without re-running
        the measurement.
    """

    budget: Budget
    violations: list[str] = field(default_factory=list)
    checked: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` when nothing was exceeded."""
        return not self.violations

    @property
    def n_violations(self) -> int:
        """Number of exceeded limits."""
        return len(self.violations)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping (budget nested as a dict)."""
        return {
            "budget": self.budget.to_dict(),
            "violations": list(self.violations),
            "checked": dict(self.checked),
            "ok": self.ok,
            "n_violations": self.n_violations,
        }


def check_network_budget(
    budget: Budget,
    network: "Network",
    *,
    critical_path_ticks: float | None = None,
) -> BudgetReport:
    """Measure a network and check it against a budget.

    Parameters
    ----------
    budget:
        Limits to check against.
    network:
        Network to measure.  Neuron and synapse counts, fan-in/fan-out maxima
        and the layer count come from the network itself
        (:meth:`~biointegrator.core.network.Network.degree_stats`); the
        maximum synapse delay is the largest ``Synapse.delay`` present.
    critical_path_ticks:
        Pre-computed latency in ticks.  When ``None`` it is computed with
        :func:`biointegrator.structure.graph.critical_path` on
        ``network.to_graph()`` (longest delayed path, exact for the
        feed-forward case).

    Returns
    -------
    BudgetReport
        Violations plus the measured quantities that produced them.
    """
    stats = network.degree_stats()
    max_delay = max((syn.delay for syn in network.synapses.values()), default=0)
    if critical_path_ticks is None:
        measured_latency, _path = critical_path(_latency_graph(network.to_graph()))
    else:
        measured_latency = float(critical_path_ticks)

    checked = {
        "neurons": float(network.n_neurons),
        "synapses": float(network.n_synapses),
        "max_fan_in": float(stats.max_fan_in),
        "max_fan_out": float(stats.max_fan_out),
        "max_delay": float(max_delay),
        "critical_path_ticks": float(measured_latency),
        "layers": float(network.n_layers),
    }
    violations = check_budget(
        budget,
        neurons=network.n_neurons,
        synapses=network.n_synapses,
        max_fan_in=stats.max_fan_in,
        max_fan_out=stats.max_fan_out,
        max_delay=max_delay,
        critical_path_ticks=measured_latency,
        layer_count=network.n_layers,
    )
    return BudgetReport(budget=budget, violations=violations, checked=checked)
