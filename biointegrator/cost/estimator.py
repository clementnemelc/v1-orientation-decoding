"""Resource and energy-proxy metrics for a network or a graph view of one.

What this module reports
------------------------
Neuron / synapse counts, layer and hidden-neuron counts, fan-in / fan-out
maxima, critical-path latency in ticks, spikes per inference, the fraction of
learnable (hand-wired vs. acquired) synapses and an energy proxy - i.e. the
resource picture the project spec requires for every experiment.

The energy proxy (stated explicitly, as required)
-------------------------------------------------
With ``weights_dependent=True`` (default)::

    E_proxy = sum over synapses ( pre_spike_count[syn.pre] * |syn.weight| )

With ``weights_dependent=False``::

    E_proxy = total_synaptic_events = sum over synapses ( pre_spike_count[syn.pre] )

If an ``e_per_synaptic_op`` is supplied, ``E_proxy`` is additionally multiplied
by it and its citation is recorded in the report notes.  Supplying
``e_per_synaptic_op`` without an ``energy_source`` raises :class:`ValueError`:
the project spec requires a citation for every hardware number
("引用出處，禁止空值").

**This quantity is a dimensionless proxy for comparison between architectures, not a measured energy.**
A physically meaningful value requires a cited ``e_per_op`` (for example from
a published neuromorphic measurement); inventing one is forbidden by the
project spec.

Definitions used by :class:`CostReport`
---------------------------------------
``spikes_per_inference``
    Total spikes emitted by **non-input** neurons (roles other than
    ``Role.INPUT``; inputs are stimuli, not computation) divided by the number
    of inference presentations covered by the spike counts.
``pre_spike_count``
    Spikes emitted by a neuron over the whole analysed window, i.e. summed over
    all inference presentations in that window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from ..core.neuron import Role
from ..logging_setup import get_logger
from ..structure.graph import DiGraph, critical_path
from .budget import Budget, _latency_graph, check_budget, check_network_budget

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.network import Network

__all__ = [
    "CostEstimator",
    "CostReport",
    "default_estimator",
    "estimate_with_budget",
    "synaptic_events",
]

_log = get_logger(__name__)

_FORMULA_WEIGHTED = "energy_proxy = sum over synapses (pre_spike_count[pre] * |weight|)"
_FORMULA_EVENTS = "energy_proxy = sum over synapses (pre_spike_count[pre]) = total synaptic events"
_PROXY_CAVEAT = "dimensionless proxy for comparison between architectures, not a measured energy"
_FALLBACK_COUNTS_NOTE = (
    "spike counts not supplied: assumed 1.0 spike per neuron over the window "
    "(documented neutral fallback)"
)

_TICKS_EPSILON = 1e-9


def _ceil_ticks(value: float) -> int:
    """Round a critical-path duration up to whole ticks.

    Parameters
    ----------
    value:
        Latency in ticks, as returned by
        :func:`biointegrator.structure.graph.critical_path`.

    Returns
    -------
    int
        ``ceil(value)``; integral inputs are returned unchanged
        (``5.0 -> 5``), fractional ones are rounded up so the reported latency
        is never optimistic.
    """
    return int(math.ceil(float(value) - _TICKS_EPSILON))


def _as_bool(value: Any) -> bool:
    """Coerce a CSV-ish value back to :class:`bool` for report round-trips."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _as_str_list(value: Any) -> list[str]:
    """Coerce a list, or a ``"; "``-joined string, back to a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(";") if item.strip()]
    return [str(item) for item in value]


def synaptic_events(
    pre_neurons: Iterable[int],
    pre_spike_counts: Mapping[int, float],
) -> float:
    """Total number of synaptic events in a synapse population.

    Parameters
    ----------
    pre_neurons:
        Pre-synaptic neuron id of every synapse in the population (one entry
        per synapse, so a duplicated id counts twice).
    pre_spike_counts:
        Spikes emitted by each neuron over the analysed window.  Ids that are
        absent count as ``0.0``.

    Returns
    -------
    float
        ``sum over synapses (pre_spike_count[pre])``, accumulated with
        :func:`math.fsum` so the result is reproducible.
    """
    return math.fsum(pre_spike_counts.get(int(pre), 0.0) for pre in pre_neurons)


@dataclass(frozen=True, slots=True)
class CostReport:
    """The resource / cost picture of one network.

    Attributes
    ----------
    neurons, synapses, layers, hidden_neurons:
        Size of the network.
    max_fan_in, max_fan_out:
        Worst-case connectivity degree, relative to the chip fan-in limit.
    critical_path_ticks:
        Longest delayed path through the network, in whole ticks.
    spikes_per_inference:
        Spikes emitted by non-input neurons per inference presentation.
    energy_proxy:
        Value of the documented proxy formula.  Not a measurement.
    mapping_feasible:
        Verdict against a chip specification, or ``None`` when no
        :class:`~biointegrator.cost.mapping.ChipSpec` was involved.
    violations:
        Budget violation strings; empty means "within budget".
    learnable_synapses:
        Synapses a local rule is allowed to change (``plastic`` and not
        frozen) - the project's headline metric.
    learnable_synapse_ratio:
        ``learnable_synapses / synapses``, or ``0.0`` for an empty network.
    notes:
        Provenance notes: which formula was used, which fallbacks were
        applied, which citation was accepted.
    """

    neurons: int
    synapses: int
    layers: int
    hidden_neurons: int
    max_fan_in: int
    max_fan_out: int
    critical_path_ticks: int
    spikes_per_inference: float
    energy_proxy: float
    mapping_feasible: bool | None
    violations: list[str]
    learnable_synapses: int
    learnable_synapse_ratio: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a flat mapping of the report (lists stay lists)."""
        return {
            "neurons": self.neurons,
            "synapses": self.synapses,
            "layers": self.layers,
            "hidden_neurons": self.hidden_neurons,
            "max_fan_in": self.max_fan_in,
            "max_fan_out": self.max_fan_out,
            "critical_path_ticks": self.critical_path_ticks,
            "spikes_per_inference": self.spikes_per_inference,
            "energy_proxy": self.energy_proxy,
            "mapping_feasible": self.mapping_feasible,
            "violations": list(self.violations),
            "learnable_synapses": self.learnable_synapses,
            "learnable_synapse_ratio": self.learnable_synapse_ratio,
            "notes": list(self.notes),
        }

    def as_row(self) -> dict[str, Any]:
        """Return the same keys as :meth:`to_dict` with plain scalars only.

        ``violations`` and ``notes`` are joined with ``"; "`` so the row can be
        written straight to CSV.
        """
        row = self.to_dict()
        row["violations"] = "; ".join(self.violations)
        row["notes"] = "; ".join(self.notes)
        return row

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CostReport":
        """Rebuild a report from :meth:`to_dict` or :meth:`as_row` output.

        Parameters
        ----------
        data:
            Mapping carrying the :class:`CostReport` fields.  ``violations``
            and ``notes`` may be lists or ``"; "``-joined strings;
            ``mapping_feasible`` may be ``None``, a bool or a string.

        Returns
        -------
        CostReport
            Parsed report.  Unknown keys are ignored, so a row written by a
            newer version stays readable.
        """
        feasible = data.get("mapping_feasible")
        return cls(
            neurons=int(data["neurons"]),
            synapses=int(data["synapses"]),
            layers=int(data["layers"]),
            hidden_neurons=int(data["hidden_neurons"]),
            max_fan_in=int(data["max_fan_in"]),
            max_fan_out=int(data["max_fan_out"]),
            critical_path_ticks=int(data["critical_path_ticks"]),
            spikes_per_inference=float(data["spikes_per_inference"]),
            energy_proxy=float(data["energy_proxy"]),
            mapping_feasible=None if feasible is None else _as_bool(feasible),
            violations=_as_str_list(data.get("violations")),
            learnable_synapses=int(data["learnable_synapses"]),
            learnable_synapse_ratio=float(data["learnable_synapse_ratio"]),
            notes=tuple(_as_str_list(data.get("notes"))),
        )


@dataclass(frozen=True, slots=True)
class CostEstimator:
    """Builds :class:`CostReport` objects from networks and graph views.

    Construction contract
    ---------------------
    All arguments are keyword-only and recorded on the estimator, so a report
    can be reproduced from the estimator alone.

    Parameters
    ----------
    ticks_per_inference:
        Engine ticks in one stimulus presentation.  Used to convert a recorded
        tick window into a number of inference presentations.  ``None`` means
        "the caller's spike counts already cover the window" (one
        presentation).
    e_per_synaptic_op:
        Energy per synaptic operation.  Optional; when given it multiplies the
        proxy and **must** be an externally cited value.
    energy_source:
        Citation for ``e_per_synaptic_op``.  Mandatory (non-empty) as soon as
        ``e_per_synaptic_op`` is given.
    weights_dependent:
        ``True`` (default) weights each event by ``|syn.weight|``; ``False``
        counts events only.  See the module docstring for both formulas.

    Raises
    ------
    ValueError
        If ``ticks_per_inference`` is not positive, if ``e_per_synaptic_op``
        is negative, or if ``e_per_synaptic_op`` is given without a non-empty
        ``energy_source`` (the spec's "citation required" rule).
    """

    ticks_per_inference: int | None = field(default=None, kw_only=True)
    e_per_synaptic_op: float | None = field(default=None, kw_only=True)
    energy_source: str | None = field(default=None, kw_only=True)
    weights_dependent: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if self.ticks_per_inference is not None and self.ticks_per_inference < 1:
            raise ValueError(
                f"ticks_per_inference must be >= 1, got {self.ticks_per_inference!r}"
            )
        if self.e_per_synaptic_op is not None and self.e_per_synaptic_op < 0.0:
            raise ValueError(
                f"e_per_synaptic_op must be non-negative, got {self.e_per_synaptic_op!r}"
            )
        # Fail fast on a missing citation instead of producing an uncitable
        # energy number later.
        self._energy_scale()

    # ------------------------------------------------------------------ helpers
    def _energy_scale(self) -> float | None:
        """Return the ``e_per_synaptic_op`` multiplier, validating its citation.

        Returns
        -------
        float | None
            ``None`` when no per-operation energy was configured.

        Raises
        ------
        ValueError
            If ``e_per_synaptic_op`` is set while ``energy_source`` is missing
            or blank.
        """
        if self.e_per_synaptic_op is None:
            return None
        if self.energy_source is None or not self.energy_source.strip():
            raise ValueError(
                "e_per_synaptic_op requires a non-empty energy_source citation: "
                "the project spec forbids inventing hardware energy numbers "
                "(引用出處，禁止空值)"
            )
        return float(self.e_per_synaptic_op)

    def _n_inferences(self, ticks_recorded: int | None) -> float:
        """Number of inference presentations covered by a recorded window.

        Parameters
        ----------
        ticks_recorded:
            Engine ticks covered by the spike counts, or ``None`` when the
            caller's counts are already per-window.

        Returns
        -------
        float
            ``max(1.0, ticks_recorded / ticks_per_inference)`` when both are
            known, otherwise ``1.0``.
        """
        if self.ticks_per_inference is None or not ticks_recorded:
            return 1.0
        return max(1.0, ticks_recorded / float(self.ticks_per_inference))

    def _critical_path_ticks(
        self, graph: DiGraph, override: float | None
    ) -> int:
        """Critical path of ``graph`` in whole ticks, honouring an override.

        The graph is canonicalised by :func:`biointegrator.cost.budget._latency_graph`
        first, because ``structure.graph.critical_path`` cannot read a network
        graph view whose edges are keyed by synapse id.
        """
        if override is not None:
            return _ceil_ticks(override)
        total, _path = critical_path(_latency_graph(graph))
        return _ceil_ticks(total)

    def _spike_counts(
        self,
        spike_counts: Mapping[int, float] | None,
        neuron_ids: Sequence[int],
    ) -> tuple[dict[int, float], tuple[str, ...]]:
        """Resolve the per-neuron pre-synaptic spike counts to use.

        Parameters
        ----------
        spike_counts:
            Caller-supplied counts (spikes per neuron over the window), or
            ``None`` to use the documented neutral fallback.
        neuron_ids:
            Ids of the neurons to report on, in a deterministic order.

        Returns
        -------
        tuple[dict[int, float], tuple[str, ...]]
            The resolved counts and the provenance notes describing any
            fallback.  Entries for unknown ids are kept out of the way: only
            ``neuron_ids`` matter for ``spikes_per_inference``, while synapse
            lookups simply miss and count as zero.
        """
        if spike_counts is None:
            _log.debug("no spike counts supplied: using 1.0 spike per neuron")
            return {int(nid): 1.0 for nid in neuron_ids}, (_FALLBACK_COUNTS_NOTE,)
        resolved = {int(nid): float(value) for nid, value in spike_counts.items()}
        return resolved, ()

    def _build(
        self,
        *,
        n_neurons: int,
        n_synapses: int,
        n_layers: int,
        n_hidden: int,
        max_fan_in: int,
        max_fan_out: int,
        max_delay: int,
        critical_path_ticks: int,
        n_learnable: int,
        pre_spike_counts: Mapping[int, float],
        synapse_pairs: Sequence[tuple[int, float]],
        emitted_spikes: float,
        n_inferences: float,
        budget: Budget | None,
        notes: tuple[str, ...],
    ) -> CostReport:
        """Assemble a :class:`CostReport` from already-measured quantities.

        ``synapse_pairs`` holds ``(pre_neuron_id, |weight|)`` for every synapse,
        which is all the proxy formula needs; this keeps the network path (real
        :class:`~biointegrator.core.synapse.Synapse` records) and the graph path
        (edge attributes) on one code path.
        """
        if self.weights_dependent:
            total = math.fsum(
                pre_spike_counts.get(pre, 0.0) * weight for pre, weight in synapse_pairs
            )
            formula = _FORMULA_WEIGHTED
        else:
            total = synaptic_events(
                (pre for pre, _weight in synapse_pairs), pre_spike_counts
            )
            formula = _FORMULA_EVENTS

        report_notes = [f"{formula} [{_PROXY_CAVEAT}]"]
        scale = self._energy_scale()
        if scale is not None:
            total *= scale
            report_notes.append(
                f"energy_proxy multiplied by e_per_synaptic_op={scale!r}; "
                f"source: {self.energy_source}"
            )
        report_notes.extend(notes)

        violations: list[str] = []
        if budget is not None:
            violations = check_budget(
                budget,
                neurons=n_neurons,
                synapses=n_synapses,
                max_fan_in=max_fan_in,
                max_fan_out=max_fan_out,
                max_delay=max_delay,
                critical_path_ticks=critical_path_ticks,
                layer_count=n_layers,
            )
            report_notes.append(
                f"budget {budget.label!r} checked: {len(violations)} violation(s)"
            )

        ratio = (n_learnable / n_synapses) if n_synapses else 0.0
        report = CostReport(
            neurons=n_neurons,
            synapses=n_synapses,
            layers=n_layers,
            hidden_neurons=n_hidden,
            max_fan_in=max_fan_in,
            max_fan_out=max_fan_out,
            critical_path_ticks=critical_path_ticks,
            spikes_per_inference=emitted_spikes / n_inferences,
            energy_proxy=total,
            mapping_feasible=None,
            violations=violations,
            learnable_synapses=n_learnable,
            learnable_synapse_ratio=ratio,
            notes=tuple(report_notes),
        )
        _log.debug(
            "cost report: neurons=%d synapses=%d latency=%d events_proxy=%.6g",
            report.neurons,
            report.synapses,
            report.critical_path_ticks,
            report.energy_proxy,
        )
        return report

    # -------------------------------------------------------------- estimation
    def estimate_network(
        self,
        network: "Network",
        *,
        spike_counts: Mapping[int, float] | None = None,
        budget: Budget | None = None,
        critical_path_ticks: float | None = None,
    ) -> CostReport:
        """Estimate the cost picture of a :class:`Network`.

        Parameters
        ----------
        network:
            Network to measure.
        spike_counts:
            Spikes emitted by each neuron over the analysed window (summed over
            all inference presentations in it).  When ``None``, every neuron is
            assumed to fire once over the window - a documented neutral
            fallback that keeps the proxy comparable across architectures
            without inventing activity.
        budget:
            Optional budget; violations are filled in (``mapping_feasible``
            stays ``None`` because no chip specification is involved).
        critical_path_ticks:
            Pre-computed latency; measured from the network's graph view when
            omitted.

        Returns
        -------
        CostReport
            The report, with provenance notes about the formula and fallbacks.
        """
        return self._estimate_network(
            network,
            spike_counts=spike_counts,
            budget=budget,
            critical_path_ticks=critical_path_ticks,
            n_inferences=self._n_inferences(None),
            notes=(),
        )

    def estimate_from_spike_history(
        self,
        network: "Network",
        spike_history: Sequence[Mapping[int, float]] | None = None,
        *,
        budget: Budget | None = None,
        critical_path_ticks: float | None = None,
    ) -> CostReport:
        """Estimate cost using the network's recorded per-tick spike snapshots.

        Parameters
        ----------
        network:
            Network to measure.
        spike_history:
            Per-tick mappings ``neuron_id -> spike``.  Defaults to
            ``network.spike_history``, which is only populated when the network
            was built with ``SimParams(record_spikes=True)``.
        budget:
            Optional budget, checked as in :meth:`estimate_network`.
        critical_path_ticks:
            Pre-computed latency; measured when omitted.

        Returns
        -------
        CostReport
            ``pre_spike_count[nid]`` is the sum of that neuron's entries over
            the history, and the number of inference presentations is
            ``max(1, ticks_recorded / ticks_per_inference)``.  With an empty
            history the documented 1.0-spike-per-neuron fallback is used and
            recorded in the notes.
        """
        history = list(network.spike_history if spike_history is None else spike_history)
        counts = {int(nid): 0.0 for nid in network.neurons}
        for snapshot in history:
            for nid, value in snapshot.items():
                key = int(nid)
                if key in counts:
                    counts[key] += float(value)

        notes: list[str] = []
        if not history:
            notes.append(
                "spike history is empty (build the network with "
                "SimParams(record_spikes=True)): " + _FALLBACK_COUNTS_NOTE
            )
            for nid in counts:
                counts[nid] = 1.0
        else:
            notes.append(
                f"spike counts summed over {len(history)} recorded ticks; "
                f"ticks_per_inference={self.ticks_per_inference!r}"
            )
        return self._estimate_network(
            network,
            spike_counts=counts,
            budget=budget,
            critical_path_ticks=critical_path_ticks,
            n_inferences=self._n_inferences(len(history)),
            notes=tuple(notes),
        )

    def estimate_graph(
        self,
        graph: DiGraph,
        *,
        spike_counts: Mapping[Any, float] | None = None,
        budget: Budget | None = None,
        critical_path_ticks: float | None = None,
    ) -> CostReport:
        """Estimate the cost picture of a :class:`DiGraph` view.

        The graph has no dendrites or membrane state, so layer count is read
        from the ``depth`` node attribute (a graph without ``depth``
        attributes is treated as a single layer, and the report says so) and
        the per-synapse weight from the ``weight`` edge attribute.

        Parameters
        ----------
        graph:
            Graph view, typically ``network.to_graph()``.
        spike_counts:
            Spikes per node over the window.  A graph has no spike history, so
            when this is ``None`` every node is assumed to fire **1.0** time -
            the documented fallback, recorded in the notes.  Nodes whose
            ``role`` attribute is ``"INPUT"`` never contribute to
            ``spikes_per_inference``.
        budget:
            Optional budget, checked as in :meth:`estimate_network`.
        critical_path_ticks:
            Pre-computed latency; measured when omitted.

        Returns
        -------
        CostReport
            The report, with a note recording that it came from a graph view.
        """
        node_ids = list(graph.nodes_iter())
        counts, counts_notes = self._spike_counts(spike_counts, node_ids)
        emitted = math.fsum(
            counts.get(nid, 0.0)
            for nid in node_ids
            if graph.nodes[nid].get("role") != Role.INPUT.name
        )

        synapse_pairs: list[tuple[int, float]] = []
        max_delay = 0
        n_learnable = 0
        for key in graph.edges_iter():
            pre, _post = graph.edge_endpoints(key)
            attrs = graph.edges[key]
            synapse_pairs.append(
                (int(pre), abs(graph.edge_weight(key, "weight", 1.0)))
            )
            max_delay = max(max_delay, int(graph.edge_weight(key, "delay", 1.0)))
            if attrs.get("learnable", False):
                n_learnable += 1

        n_layers, layer_notes = _graph_layers(graph)
        max_fan_in = max((graph.in_degree(nid) for nid in node_ids), default=0)
        max_fan_out = max((graph.out_degree(nid) for nid in node_ids), default=0)
        n_hidden = sum(
            1 for nid in node_ids if graph.nodes[nid].get("role") == Role.HIDDEN.name
        )
        return self._build(
            n_neurons=len(node_ids),
            n_synapses=len(synapse_pairs),
            n_layers=n_layers,
            n_hidden=n_hidden,
            max_fan_in=max_fan_in,
            max_fan_out=max_fan_out,
            max_delay=max_delay,
            critical_path_ticks=self._critical_path_ticks(graph, critical_path_ticks),
            n_learnable=n_learnable,
            pre_spike_counts=counts,
            synapse_pairs=synapse_pairs,
            emitted_spikes=emitted,
            n_inferences=self._n_inferences(None),
            budget=budget,
            notes=(
                "estimated from a DiGraph view (no spike history available)",
                *counts_notes,
                *layer_notes,
            ),
        )

    # ---------------------------------------------------------------- internal
    def _estimate_network(
        self,
        network: "Network",
        *,
        spike_counts: Mapping[int, float] | None,
        budget: Budget | None,
        critical_path_ticks: float | None,
        n_inferences: float,
        notes: tuple[str, ...],
    ) -> CostReport:
        """Shared network path for the three public estimation entry points."""
        graph = network.to_graph()
        stats = network.degree_stats()
        counts, counts_notes = self._spike_counts(spike_counts, list(network.neurons))
        emitted = math.fsum(
            counts.get(neuron.id, 0.0)
            for neuron in network.iter_neurons()
            if neuron.role is not Role.INPUT
        )
        max_delay = max((syn.delay for syn in network.synapses.values()), default=0)
        return self._build(
            n_neurons=network.n_neurons,
            n_synapses=network.n_synapses,
            n_layers=network.n_layers,
            n_hidden=network.n_hidden,
            max_fan_in=stats.max_fan_in,
            max_fan_out=stats.max_fan_out,
            max_delay=max_delay,
            critical_path_ticks=self._critical_path_ticks(graph, critical_path_ticks),
            n_learnable=network.n_learnable_synapses,
            pre_spike_counts=counts,
            synapse_pairs=[(syn.pre, abs(syn.weight)) for syn in network.synapses.values()],
            emitted_spikes=emitted,
            n_inferences=n_inferences,
            budget=budget,
            notes=notes + counts_notes,
        )


def _graph_layers(graph: DiGraph) -> tuple[int, tuple[str, ...]]:
    """Derive a layer count from a graph's ``depth`` node attributes.

    Parameters
    ----------
    graph:
        Graph view; nodes may carry a ``depth`` attribute (as
        :func:`biointegrator.structure.graph.digraph_from_network` sets).

    Returns
    -------
    tuple[int, tuple[str, ...]]
        ``(layer_count, notes)``.  A graph with no ``depth`` attribute at all
        is treated as a single layer, and that assumption is reported.
    """
    if not graph.nodes:
        return 0, ()
    depths = {
        int(graph.nodes[nid]["depth"])
        for nid in graph.nodes
        if graph.nodes[nid].get("depth") is not None
    }
    if not depths:
        return 1, ("graph has no depth node attributes: treated as a single layer",)
    return len(depths), ()


def default_estimator() -> CostEstimator:
    """Return a :class:`CostEstimator` with the module defaults.

    Returns
    -------
    CostEstimator
        ``weights_dependent=True``, no per-operation energy (so no citation is
        required) and no tick-to-inference conversion.
    """
    return CostEstimator()


def estimate_with_budget(
    budget: Budget,
    network: "Network",
    **kw: Any,
) -> CostReport:
    """Estimate a network with the default estimator and check a budget.

    Parameters
    ----------
    budget:
        Budget to check; ``violations`` are filled from
        :func:`biointegrator.cost.budget.check_network_budget`, using the
        latency reported by the estimate so both agree.
    network:
        Network to measure.
    **kw:
        Forwarded to :meth:`CostEstimator.estimate_network` (for example
        ``spike_counts`` or ``critical_path_ticks``).

    Returns
    -------
    CostReport
        The report with ``mapping_feasible=None`` (no
        :class:`~biointegrator.cost.mapping.ChipSpec` is involved) and the
        budget violations attached.
    """
    report = default_estimator().estimate_network(network, **kw)
    budget_report = check_network_budget(
        budget, network, critical_path_ticks=float(report.critical_path_ticks)
    )
    note = (
        f"budget {budget.label!r} checked: {budget_report.n_violations} violation(s)"
    )
    return replace(
        report,
        violations=list(budget_report.violations),
        notes=report.notes + (note,),
    )
