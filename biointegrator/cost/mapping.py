"""Feasibility of mapping a network onto a neuromorphic chip specification.

Scope - read this before trusting a verdict
-------------------------------------------
:func:`mapping_report` is a **capacity and latency sanity check**, not a
place-and-route mapper.  It answers three narrow questions:

1. how many cores the network needs, given a per-core neuron capacity *and* a
   per-core synapse capacity;
2. whether the network's connectivity maxima fit the chip's fan-in / fan-out
   and per-synapse delay limits;
3. whether the extra routing latency implied by a single-core-per-layer packing
   is smaller than the latency the network's own delay model already assumes.

**Multi-core placement is not attempted**, and neither is NoC simulation: the
project spec deliberately excludes building a synthesizer.  Neural cores are
treated as uniform capacity buckets, so a "feasible" verdict means "capacity
and limits are not obviously violated", never "this chip can run this network".

Citations are mandatory (spec: "引用出處，禁止空值")
---------------------------------------------------
:class:`ChipSpec` refuses an empty ``source``.  A chip specification is a
hardware claim: every number in it must be traceable to a public source, and
guessing is forbidden by the project spec.  Because the per-core capacities,
fan-in ceiling and per-hop routing delay of a real chip cannot be verified
without its datasheet or paper, this module ships **no** built-in chip
specification - see :data:`UNVERIFIED_CHIP_FIELDS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING, Any, Mapping

from ..logging_setup import get_logger
from ..structure.graph import DiGraph, critical_path
from .budget import _latency_graph

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.network import Network

__all__ = [
    "ChipSpec",
    "MappingReport",
    "UNVERIFIED_CHIP_FIELDS",
    "mapping_feasible",
    "mapping_report",
]

_log = get_logger(__name__)

#: Fields a researcher must supply, from a cited public source, before any
#: mapping verdict can be trusted.  No built-in chip specification is shipped.
#:
#: The project spec (``BioIntegrator_V2_規格.md``, section 6) asks for
#: ``ChipSpec`` values "以 Darwin3 (NSR 2024) 的規格填入，並在 docstring 標註來源"
#: - i.e. filled from the Darwin3 specification with the source noted - and it
#: forbids inventing hardware numbers ("絕對不要自創能量數字", "不得寫死未經查證的
#: 硬體數字").
#:
#: The candidate public source to read is the Darwin3 paper:
#: Shen et al., "Darwin3: a large-scale neuromorphic chip with a novel ISA and
#: on-chip learning", National Science Review 11(5): nwae102 (2024),
#: DOI 10.1093/nsr/nwae102 (preprint arXiv:2312.17582).  The aggregate chip
#: figures printed there (total neurons / synapses per chip) are *not* the same
#: thing as per-core neuron and synapse capacity, and neither a per-neuron
#: fan-in ceiling nor a per-hop routing latency in ticks is a number this
#: module can supply without reading that source.  Therefore no such number is
#: written here at all: fill in your own :class:`ChipSpec` and put the exact
#: table/figure you read into its ``source``.
UNVERIFIED_CHIP_FIELDS: tuple[str, ...] = (
    "neurons_per_core",
    "synapses_per_core",
    "fan_in_limit",
    "routing_delay_per_hop",
    "source",
)


def _as_bool(value: Any) -> bool:
    """Coerce a CSV-ish value back to :class:`bool` for report round-trips."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _check_positive(name: str, value: Any, *, optional: bool = False) -> int | None:
    """Validate a positive chip-spec quantity.

    Parameters
    ----------
    name:
        Field name, used in the error message.
    value:
        Candidate value; ``None`` is allowed when ``optional``.
    optional:
        Whether ``None`` means "not stated by the source" instead of invalid.

    Returns
    -------
    int | None
        The value as an :class:`int`.

    Raises
    ------
    ValueError
        If the value is a boolean, not a whole number, or below ``1`` (or
        ``None`` while not optional).
    """
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} is required and must be >= 1 (spec citation required)")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an int, got {value!r}") from exc
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if number < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return int(number)


@dataclass(frozen=True, slots=True)
class ChipSpec:
    """Per-core resources and limits of one neuromorphic chip.

    Attributes
    ----------
    neurons_per_core:
        Neuron capacity of one core.
    synapses_per_core:
        Synapse capacity of one core.
    fan_in_limit:
        Maximum number of incoming synapses a single neuron may have on chip.
    routing_delay_per_hop:
        Latency of one hop between cores, in engine ticks.
    source:
        Citation for every number above.  Must be non-empty: the project spec
        requires a traceable origin for hardware figures (引用出處，禁止空值).
    name:
        Short chip name used in reports.
    cores:
        Total number of cores on the chip, if the source states it.  ``None``
        means "not stated", in which case only per-core capacity is checked.
    fan_out_limit:
        Maximum number of outgoing synapses a single neuron may have, if the
        source states it.
    max_delay_ticks:
        Maximum transmission delay a synapse may be given on this chip, in
        ticks, if the source states it.
    notes:
        Free text: the exact table or figure the numbers came from.

    Raises
    ------
    ValueError
        If ``source`` is empty or whitespace, or if a required quantity is not
        a positive whole number.
    """

    neurons_per_core: int
    synapses_per_core: int
    fan_in_limit: int
    routing_delay_per_hop: int
    source: str
    name: str = "unnamed"
    cores: int | None = None
    fan_out_limit: int | None = None
    max_delay_ticks: int | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(
                "ChipSpec.source must be a non-empty citation: hardware numbers "
                "require a traceable origin (引用出處，禁止空值)"
            )
        object.__setattr__(
            self, "neurons_per_core", _check_positive("neurons_per_core", self.neurons_per_core)
        )
        object.__setattr__(
            self, "synapses_per_core", _check_positive("synapses_per_core", self.synapses_per_core)
        )
        object.__setattr__(
            self, "fan_in_limit", _check_positive("fan_in_limit", self.fan_in_limit)
        )
        object.__setattr__(
            self,
            "routing_delay_per_hop",
            _check_positive("routing_delay_per_hop", self.routing_delay_per_hop),
        )
        object.__setattr__(self, "cores", _check_positive("cores", self.cores, optional=True))
        object.__setattr__(
            self,
            "fan_out_limit",
            _check_positive("fan_out_limit", self.fan_out_limit, optional=True),
        )
        object.__setattr__(
            self,
            "max_delay_ticks",
            _check_positive("max_delay_ticks", self.max_delay_ticks, optional=True),
        )
        if not isinstance(self.name, str):
            raise ValueError(f"name must be a string, got {self.name!r}")
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a string, got {self.notes!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of every field."""
        return {
            "name": self.name,
            "neurons_per_core": self.neurons_per_core,
            "synapses_per_core": self.synapses_per_core,
            "fan_in_limit": self.fan_in_limit,
            "fan_out_limit": self.fan_out_limit,
            "routing_delay_per_hop": self.routing_delay_per_hop,
            "max_delay_ticks": self.max_delay_ticks,
            "cores": self.cores,
            "source": self.source,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChipSpec":
        """Rebuild a chip specification from :meth:`to_dict` output.

        Parameters
        ----------
        data:
            Mapping carrying the :class:`ChipSpec` fields.  A missing ``source``
            is *not* defaulted: without a citation the parse fails.

        Returns
        -------
        ChipSpec
            Parsed specification.
        """
        required = (
            "neurons_per_core",
            "synapses_per_core",
            "fan_in_limit",
            "routing_delay_per_hop",
            "source",
        )
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"ChipSpec.from_dict: missing required fields {missing}")
        return cls(
            neurons_per_core=data["neurons_per_core"],
            synapses_per_core=data["synapses_per_core"],
            fan_in_limit=data["fan_in_limit"],
            routing_delay_per_hop=data["routing_delay_per_hop"],
            source=str(data["source"]),
            name=str(data.get("name", "unnamed")),
            cores=data.get("cores"),
            fan_out_limit=data.get("fan_out_limit"),
            max_delay_ticks=data.get("max_delay_ticks"),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True, slots=True)
class MappingReport:
    """Outcome of the capacity / latency sanity check.

    Attributes
    ----------
    chip:
        Specification the network was checked against.
    cores_required:
        Minimum number of cores implied by per-core neuron and synapse
        capacity (at least one core, even for an empty network).
    neurons_per_core, synapses_per_core:
        The *observed* packing density: total neurons (resp. synapses) divided
        by :attr:`cores_required`.  These are not the chip's capacities - the
        capacities live in :attr:`chip`.
    fits_cores:
        ``True`` when :attr:`cores_required` does not exceed
        :attr:`ChipSpec.cores`; also ``True`` when the chip does not state a
        total core count (only per-core capacity was checked then).
    violations:
        Limit breaches (fan-in, fan-out, per-synapse delay, routing latency).
        Core-count capacity is reported separately through
        :attr:`fits_cores`.
    routing_latency_ticks:
        ``layers * hops_per_layers * routing_delay_per_hop`` - the NoC latency
        implied by the single-core-per-layer packing assumption.
    notes:
        Assumptions and caveats that belong with the verdict.
    """

    chip: ChipSpec
    cores_required: int
    neurons_per_core: float
    synapses_per_core: float
    fits_cores: bool
    violations: list[str]
    routing_latency_ticks: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping (chip nested as a dict)."""
        return {
            "chip": self.chip.to_dict(),
            "cores_required": self.cores_required,
            "neurons_per_core": self.neurons_per_core,
            "synapses_per_core": self.synapses_per_core,
            "fits_cores": self.fits_cores,
            "violations": list(self.violations),
            "routing_latency_ticks": self.routing_latency_ticks,
            "notes": list(self.notes),
        }

    def as_row(self) -> dict[str, Any]:
        """Return the same keys as :meth:`to_dict` with plain scalars only.

        The nested chip specification is flattened with a ``chip_`` prefix and
        violations/notes are joined with ``"; "``, so the row can be written
        straight to CSV.
        """
        row: dict[str, Any] = {
            f"chip_{key}": value for key, value in self.chip.to_dict().items()
        }
        row.update(
            {
                "cores_required": self.cores_required,
                "neurons_per_core": self.neurons_per_core,
                "synapses_per_core": self.synapses_per_core,
                "fits_cores": self.fits_cores,
                "violations": "; ".join(self.violations),
                "routing_latency_ticks": self.routing_latency_ticks,
                "notes": "; ".join(self.notes),
            }
        )
        return row

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MappingReport":
        """Rebuild a report from :meth:`to_dict` output.

        Parameters
        ----------
        data:
            Mapping with a nested ``chip`` specification, as produced by
            :meth:`to_dict`.

        Returns
        -------
        MappingReport
            Parsed report.
        """
        chip_data = data["chip"]
        chip = chip_data if isinstance(chip_data, ChipSpec) else ChipSpec.from_dict(chip_data)
        violations = data.get("violations", [])
        notes = data.get("notes", [])
        if isinstance(violations, str):
            violations = [item.strip() for item in violations.split(";") if item.strip()]
        if isinstance(notes, str):
            notes = [item.strip() for item in notes.split(";") if item.strip()]
        return cls(
            chip=chip,
            cores_required=int(data["cores_required"]),
            neurons_per_core=float(data["neurons_per_core"]),
            synapses_per_core=float(data["synapses_per_core"]),
            fits_cores=_as_bool(data["fits_cores"]),
            violations=[str(item) for item in violations],
            routing_latency_ticks=int(data["routing_latency_ticks"]),
            notes=tuple(str(item) for item in notes),
        )


def _as_graph(target: "Network | DiGraph") -> DiGraph:
    """Return a :class:`DiGraph` view of a network or a graph.

    Parameters
    ----------
    target:
        A :class:`~biointegrator.structure.graph.DiGraph`, or any object
        exposing ``to_graph()`` (a
        :class:`~biointegrator.core.network.Network`).

    Returns
    -------
    DiGraph
        The graph to measure.

    Raises
    ------
    TypeError
        If ``target`` is neither, which catches a wrong argument early.
    """
    if isinstance(target, DiGraph):
        return target
    to_graph = getattr(target, "to_graph", None)
    if callable(to_graph):
        graph = to_graph()
        if isinstance(graph, DiGraph):
            return graph
    raise TypeError(
        "mapping_report() expects a Network or a DiGraph, got "
        f"{type(target).__name__}"
    )


def _layer_count(graph: DiGraph) -> tuple[int, tuple[str, ...]]:
    """Count occupied depth layers in a graph view.

    Parameters
    ----------
    graph:
        Graph whose nodes may carry a ``depth`` attribute.

    Returns
    -------
    tuple[int, tuple[str, ...]]
        ``(layers, notes)``.  A graph with no ``depth`` attribute at all is
        treated as one layer, and that assumption is recorded.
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


def mapping_report(
    network_or_graph: "Network | DiGraph",
    chip: ChipSpec,
    *,
    hops_per_layers: int = 1,
    compare_latency: bool = True,
) -> MappingReport:
    """Check whether a network fits a chip specification.

    This is a **capacity and latency sanity check**, not a place-and-route
    mapper.  Multi-core placement is not attempted: cores are uniform capacity
    buckets, and the routing latency is a packing assumption, not a simulated
    NoC.

    Parameters
    ----------
    network_or_graph:
        Network (or its :class:`DiGraph` view) to check.
    chip:
        Cited chip specification.
    hops_per_layers:
        Number of inter-core hops assumed per layer boundary under the
        single-core-per-layer packing.
    compare_latency:
        When ``True``, the implied routing latency is compared with the
        network's own critical path: if routing costs more ticks than the whole
        network delays assume, the network's timing model cannot be realised on
        this chip, which is reported as a violation.

    Returns
    -------
    MappingReport
        Cores required, observed per-core density, ``fits_cores``, limit
        violations and the implied routing latency.

    Raises
    ------
    ValueError
        If ``hops_per_layers`` is negative.
    TypeError
        If ``network_or_graph`` is neither a network nor a graph view.
    """
    if hops_per_layers < 0:
        raise ValueError(f"hops_per_layers must be non-negative, got {hops_per_layers}")

    graph = _as_graph(network_or_graph)
    node_ids = list(graph.nodes_iter())
    total_neurons = len(node_ids)
    total_synapses = len(graph.edges)

    cores_by_neurons = ceil(total_neurons / chip.neurons_per_core)
    cores_by_synapses = ceil(total_synapses / chip.synapses_per_core)
    cores_required = max(1, cores_by_neurons, cores_by_synapses)

    n_layers, layer_notes = _layer_count(graph)
    routing_latency_ticks = int(n_layers * hops_per_layers * chip.routing_delay_per_hop)

    max_fan_in = max((graph.in_degree(nid) for nid in node_ids), default=0)
    max_fan_out = max((graph.out_degree(nid) for nid in node_ids), default=0)
    max_delay = 0
    for key in graph.edges_iter():
        max_delay = max(max_delay, int(graph.edge_weight(key, "delay", 1.0)))

    violations: list[str] = []
    if max_fan_in > chip.fan_in_limit:
        violations.append(
            f"max fan-in {max_fan_in} exceeds chip fan_in_limit {chip.fan_in_limit}"
        )
    if chip.fan_out_limit is not None and max_fan_out > chip.fan_out_limit:
        violations.append(
            f"max fan-out {max_fan_out} exceeds chip fan_out_limit {chip.fan_out_limit}"
        )
    if chip.max_delay_ticks is not None and max_delay > chip.max_delay_ticks:
        violations.append(
            f"max synapse delay {max_delay} exceeds chip max_delay_ticks "
            f"{chip.max_delay_ticks}"
        )

    network_latency, _path = critical_path(_latency_graph(graph))
    if compare_latency and network_latency > 0.0 and routing_latency_ticks > network_latency:
        violations.append(
            f"routing latency {routing_latency_ticks} ticks exceeds the network "
            f"critical path {network_latency:g} ticks"
        )

    fits_cores = chip.cores is None or cores_required <= chip.cores
    notes = (
        "capacity and latency sanity check only: multi-core placement and NoC "
        "simulation are not attempted (the spec deliberately excludes a synthesizer)",
        "cores_required = max(ceil(neurons / neurons_per_core), "
        "ceil(synapses / synapses_per_core))",
        f"routing_latency_ticks = layers * hops_per_layers * "
        f"routing_delay_per_hop = {n_layers} * {hops_per_layers} * "
        f"{chip.routing_delay_per_hop} (single core per layer packing)",
        f"chip spec source: {chip.source}",
        *layer_notes,
    )
    if chip.cores is None:
        notes = notes + (
            "chip does not state a total core count: only per-core capacity was checked",
        )
    _log.debug(
        "mapping: neurons=%d synapses=%d cores=%d fits=%s violations=%d",
        total_neurons,
        total_synapses,
        cores_required,
        fits_cores,
        len(violations),
    )
    return MappingReport(
        chip=chip,
        cores_required=cores_required,
        neurons_per_core=total_neurons / cores_required,
        synapses_per_core=total_synapses / cores_required,
        fits_cores=fits_cores,
        violations=violations,
        routing_latency_ticks=routing_latency_ticks,
        notes=notes,
    )


def mapping_feasible(
    network_or_graph: "Network | DiGraph",
    chip: ChipSpec,
    **kw: Any,
) -> bool:
    """Return whether the network fits the chip specification.

    Parameters
    ----------
    network_or_graph:
        Network (or its graph view) to check.
    chip:
        Cited chip specification.
    **kw:
        Forwarded to :func:`mapping_report` (``hops_per_layers``,
        ``compare_latency``).

    Returns
    -------
    bool
        ``True`` only when the core count fits *and* no capacity / latency
        limit is breached.
    """
    report = mapping_report(network_or_graph, chip, **kw)
    return report.fits_cores and not report.violations
