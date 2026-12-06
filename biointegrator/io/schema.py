"""Versioned JSON graph schema for exported networks.

Why a schema at all
-------------------
V1 exported a network as a flat dictionary written by
``functions.export_network_to_json`` (``functions.py:498-556``).  That shape is
still what the web viewer consumes, but it is lossy and unversioned: node ids
are positional coordinates (``L0_3``), so any rewiring or deletion renames every
node; plasticity provenance (which synapses a rule may touch) is not recorded at
all; and nothing in the file says which producer wrote it.  A model file that
silently changes meaning between releases is exactly the kind of debt the V2
split is meant to remove.

This module therefore defines a *versioned* schema:

``schema_version``
    Integer carried in the document metadata.  :data:`GRAPH_SCHEMA_VERSION` is
    the version this package writes; :data:`SCHEMA_HISTORY` records every
    version that ever existed, including the V1 coordinate-id format, so an
    older file can always be identified even when it cannot be read directly.
Stable identities
    Nodes are keyed by the network's integer neuron ids and edges by integer
    synapse ids, never by position, so an exported file survives rewiring.
Explicit provenance
    Every edge records ``plastic`` / ``frozen`` / ``learnable`` / ``origin``,
    which is what makes the headline ``learnable_synapse_ratio`` metric
    recomputable from a file alone.

The legacy viewer shape is *not* abandoned: :mod:`biointegrator.viz.adapter`
converts between this schema and the V1 coordinate-id dictionary in both
directions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import SCHEMA_VERSION, __version__
from ..core.network import Network
from ..core.neuron import Role
from ..core.params import NeuronParams, SimParams
from ..logging_setup import get_logger

__all__ = [
    "GRAPH_SCHEMA_VERSION",
    "SCHEMA_HISTORY",
    "V1_EDGE_KEYS",
    "V1_NODE_KEYS",
    "SchemaError",
    "NodeRecord",
    "EdgeRecord",
    "GraphMetadata",
    "GraphDocument",
    "build_document",
    "write_document",
    "read_document",
    "spike_trace_from_network",
    "from_v1_document",
    "network_from_document",
    "load_v1_network",
    "parse_v1_coordinate_id",
]

_log = get_logger(__name__)

#: Schema version written by this package.  Kept equal to the package-level
#: :data:`biointegrator.SCHEMA_VERSION` so that a document can never claim a
#: version the package does not implement.
GRAPH_SCHEMA_VERSION: int = SCHEMA_VERSION

#: ``version -> one-line description`` for every schema that ever existed.
SCHEMA_HISTORY: dict[int, str] = {
    1: (
        "V1 'SNN_Coordinate_Model' viewer format: nodes keyed by positional "
        "coordinate ids L{layer}_{index}, edges keyed by e_{src}_to_{tgt}, "
        "no version tag and no plasticity provenance."
    ),
    2: (
        "V2 graph schema: stable integer neuron/synapse ids, per-node role and "
        "viewer type, per-edge plasticity provenance, run metadata and an "
        "optional compact spike trace."
    ),
}

#: Keys V1's ``export_network_to_json`` wrote for every node.
V1_NODE_KEYS: tuple[str, ...] = (
    "id",
    "label",
    "layer",
    "index",
    "type",
    "excitatory",
    "threshold",
)

#: Keys V1's ``export_network_to_json`` wrote for every edge.
V1_EDGE_KEYS: tuple[str, ...] = ("source", "target", "weight", "delay", "sign")

#: V1's ``type`` vocabulary mapped onto :class:`~biointegrator.core.neuron.Role`.
_ROLE_BY_V1_TYPE: dict[str, Role] = {
    "input": Role.INPUT,
    "hidden": Role.HIDDEN,
    "output": Role.OUTPUT,
}

#: Origin assigned to every synapse recovered from a V1 file.
_V1_ORIGIN = "handwired"


class SchemaError(ValueError):
    """Raised when a graph document is malformed or has an unsupported version."""


# --------------------------------------------------------------------- coercion
def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping or raise :class:`SchemaError`."""
    if not isinstance(value, Mapping):
        raise SchemaError(
            f"{where}: expected a JSON object, got {type(value).__name__}"
        )
    return value


def _check_keys(
    data: Mapping[str, Any],
    *,
    where: str,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> None:
    """Validate the key set of one schema object.

    Raises
    ------
    SchemaError
        If a required key is missing or an unknown key is present.  Unknown keys
        are rejected rather than ignored because a typo (``plasticty``) would
        otherwise silently produce a hand-wired network.
    """
    missing = [key for key in required if key not in data]
    if missing:
        raise SchemaError(f"{where}: missing required key(s): {', '.join(missing)}")
    unknown = sorted(key for key in data if key not in required and key not in optional)
    if unknown:
        raise SchemaError(f"{where}: unknown key(s): {', '.join(unknown)}")


def _as_int(value: Any, where: str) -> int:
    """Coerce ``value`` to ``int`` or raise :class:`SchemaError`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SchemaError(f"{where}: expected an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{where}: expected an integer, got {value!r}") from exc


def _as_float(value: Any, where: str) -> float:
    """Coerce ``value`` to ``float`` or raise :class:`SchemaError`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SchemaError(f"{where}: expected a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{where}: expected a number, got {value!r}") from exc


def _as_bool(value: Any, where: str) -> bool:
    """Return ``value`` if it is a JSON boolean, else raise :class:`SchemaError`."""
    if not isinstance(value, bool):
        raise SchemaError(f"{where}: expected true/false, got {value!r}")
    return value


def _as_str(value: Any, where: str) -> str:
    """Return ``value`` if it is a string, else raise :class:`SchemaError`."""
    if not isinstance(value, str):
        raise SchemaError(f"{where}: expected a string, got {value!r}")
    return value


def _as_optional_int(value: Any, where: str) -> int | None:
    """Return ``None`` or an ``int``."""
    return None if value is None else _as_int(value, where)


def _as_optional_str(value: Any, where: str) -> str | None:
    """Return ``None`` or a ``str``."""
    return None if value is None else _as_str(value, where)


def _as_str_tuple(value: Any, where: str) -> tuple[str, ...]:
    """Return a tuple of strings built from a JSON array of strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise SchemaError(f"{where}: expected a list of strings, got {value!r}")
    return tuple(_as_str(item, f"{where}[{index}]") for index, item in enumerate(value))


# ---------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class NodeRecord:
    """One neuron of an exported graph.

    Attributes
    ----------
    id:
        Stable integer neuron id assigned by the network (never a coordinate).
    label:
        Human-readable label, preserved for display.
    depth:
        Layer index (the V1 ``layer`` field).
    index:
        Position of the neuron inside its depth, in creation order.
    role:
        Functional role, lowercase: ``"input"``, ``"hidden"``, ``"output"`` or
        ``"readout"``.
    type:
        V1 viewer vocabulary: ``"input"``, ``"hidden"`` or ``"output"``.
    excitatory:
        Sign of the neuron, hence the sign of its outgoing synapses.
    threshold:
        Base firing threshold, in membrane-potential units.
    frozen:
        Whether a growth policy has frozen the neuron against change.
    v1_id:
        The identifier V1 used for this neuron (for example a coordinate id like
        ``L0_0`` or a label-derived id like ``OutL10_0_1778427612698``).  ``None``
        for a natively V2 document; kept so that a file imported from V1 stays
        traceable back to the artifact it came from.
    """

    id: int
    label: str
    depth: int
    index: int
    role: str
    type: str
    excitatory: bool
    threshold: float
    frozen: bool
    v1_id: str | None = None

    _REQUIRED = (
        "id",
        "label",
        "depth",
        "index",
        "role",
        "type",
        "excitatory",
        "threshold",
        "frozen",
    )
    _OPTIONAL = ("v1_id",)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of every field."""
        return {
            "id": self.id,
            "label": self.label,
            "depth": self.depth,
            "index": self.index,
            "role": self.role,
            "type": self.type,
            "excitatory": self.excitatory,
            "threshold": self.threshold,
            "frozen": self.frozen,
            "v1_id": self.v1_id,
        }

    @classmethod
    def from_dict(cls, data: Any, where: str = "node") -> "NodeRecord":
        """Rebuild a record from :meth:`to_dict` output.

        Parameters
        ----------
        data:
            Mapping with exactly the fields of :meth:`to_dict`.
        where:
            Location string used in error messages, e.g. ``"nodes[3]"``.

        Raises
        ------
        SchemaError
            If a key is missing, unknown or of the wrong type.
        """
        payload = _mapping(data, where)
        _check_keys(payload, where=where, required=cls._REQUIRED, optional=cls._OPTIONAL)
        return cls(
            id=_as_int(payload["id"], f"{where}.id"),
            label=_as_str(payload["label"], f"{where}.label"),
            depth=_as_int(payload["depth"], f"{where}.depth"),
            index=_as_int(payload["index"], f"{where}.index"),
            role=_as_str(payload["role"], f"{where}.role"),
            type=_as_str(payload["type"], f"{where}.type"),
            excitatory=_as_bool(payload["excitatory"], f"{where}.excitatory"),
            threshold=_as_float(payload["threshold"], f"{where}.threshold"),
            frozen=_as_bool(payload["frozen"], f"{where}.frozen"),
            v1_id=_as_optional_str(payload.get("v1_id"), f"{where}.v1_id"),
        )


@dataclass(frozen=True, slots=True)
class EdgeRecord:
    """One synapse of an exported graph.

    Attributes
    ----------
    id:
        Stable integer synapse id assigned by the network.
    source, target:
        Neuron ids of the pre- and post-synaptic neuron.
    weight:
        Non-negative weight magnitude; the sign is carried by :attr:`sign`.
    delay:
        Transmission delay in ticks.
    sign:
        ``+1`` or ``-1``.
    plastic:
        Whether a rule is allowed to modify the weight at all.
    frozen:
        Whether the synapse is currently frozen against updates.
    learnable:
        Denormalised ``plastic and not frozen``; stored so that a reader can
        recompute the headline metric without re-deriving the flag.
    origin:
        Provenance string, one of :class:`~biointegrator.core.synapse.SynapseOrigin`.
    """

    id: int
    source: int
    target: int
    weight: float
    delay: int
    sign: int
    plastic: bool
    frozen: bool
    learnable: bool
    origin: str

    _REQUIRED = (
        "id",
        "source",
        "target",
        "weight",
        "delay",
        "sign",
        "plastic",
        "frozen",
        "learnable",
        "origin",
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of every field."""
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "weight": self.weight,
            "delay": self.delay,
            "sign": self.sign,
            "plastic": self.plastic,
            "frozen": self.frozen,
            "learnable": self.learnable,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: Any, where: str = "edge") -> "EdgeRecord":
        """Rebuild a record from :meth:`to_dict` output.

        Raises
        ------
        SchemaError
            If a key is missing, unknown or of the wrong type.
        """
        payload = _mapping(data, where)
        _check_keys(payload, where=where, required=cls._REQUIRED)
        return cls(
            id=_as_int(payload["id"], f"{where}.id"),
            source=_as_int(payload["source"], f"{where}.source"),
            target=_as_int(payload["target"], f"{where}.target"),
            weight=_as_float(payload["weight"], f"{where}.weight"),
            delay=_as_int(payload["delay"], f"{where}.delay"),
            sign=_as_int(payload["sign"], f"{where}.sign"),
            plastic=_as_bool(payload["plastic"], f"{where}.plastic"),
            frozen=_as_bool(payload["frozen"], f"{where}.frozen"),
            learnable=_as_bool(payload["learnable"], f"{where}.learnable"),
            origin=_as_str(payload["origin"], f"{where}.origin"),
        )


@dataclass(frozen=True, slots=True)
class GraphMetadata:
    """Run-level description of an exported graph.

    Attributes
    ----------
    name:
        Network name.
    schema_version:
        Graph schema version; must equal :data:`GRAPH_SCHEMA_VERSION`.
    package_version:
        Version of the writing package, so a file can be traced to a release.
    created_utc:
        ISO-8601 UTC creation timestamp.
    seed:
        Seed requested when the network was created; ``None`` means the run
        drew entropy from the OS.
    params:
        Nested dictionaries of the neuron, synapse and simulation parameters.
    nodes_count, synapses_count, layers_count:
        Denormalised counts, so a reader does not have to walk the lists.
    learnable_synapses, learnable_synapse_ratio:
        The headline metric of the project, frozen at export time.
    git_commit:
        Commit that produced the file, or ``None`` when unavailable.
    notes:
        Free-form annotations.
    """

    name: str
    schema_version: int
    package_version: str
    created_utc: str
    seed: int | None
    params: dict[str, Any]
    nodes_count: int
    synapses_count: int
    layers_count: int
    learnable_synapses: int
    learnable_synapse_ratio: float
    git_commit: str | None
    notes: tuple[str, ...] = ()

    _REQUIRED = (
        "name",
        "schema_version",
        "package_version",
        "created_utc",
        "seed",
        "params",
        "nodes_count",
        "synapses_count",
        "layers_count",
        "learnable_synapses",
        "learnable_synapse_ratio",
        "git_commit",
    )
    _OPTIONAL = ("notes",)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of every field."""
        return {
            "name": self.name,
            "schema_version": self.schema_version,
            "package_version": self.package_version,
            "created_utc": self.created_utc,
            "seed": self.seed,
            "params": json.loads(json.dumps(self.params)),
            "nodes_count": self.nodes_count,
            "synapses_count": self.synapses_count,
            "layers_count": self.layers_count,
            "learnable_synapses": self.learnable_synapses,
            "learnable_synapse_ratio": self.learnable_synapse_ratio,
            "git_commit": self.git_commit,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Any, where: str = "metadata") -> "GraphMetadata":
        """Rebuild metadata from :meth:`to_dict` output.

        Raises
        ------
        SchemaError
            If a key is missing, unknown or of the wrong type, or if
            ``schema_version`` is not the version this package implements.
        """
        payload = _mapping(data, where)
        _check_keys(
            payload, where=where, required=cls._REQUIRED, optional=cls._OPTIONAL
        )
        version = _as_int(payload["schema_version"], f"{where}.schema_version")
        if version != GRAPH_SCHEMA_VERSION:
            raise SchemaError(
                f"{where}.schema_version {version} is not supported by graph schema "
                f"{GRAPH_SCHEMA_VERSION} (known versions: {sorted(SCHEMA_HISTORY)}); "
                "use biointegrator.viz.adapter to import the V1 coordinate format"
            )
        params = _mapping(payload["params"], f"{where}.params")
        return cls(
            name=_as_str(payload["name"], f"{where}.name"),
            schema_version=version,
            package_version=_as_str(
                payload["package_version"], f"{where}.package_version"
            ),
            created_utc=_as_str(payload["created_utc"], f"{where}.created_utc"),
            seed=_as_optional_int(payload["seed"], f"{where}.seed"),
            params=dict(params),
            nodes_count=_as_int(payload["nodes_count"], f"{where}.nodes_count"),
            synapses_count=_as_int(payload["synapses_count"], f"{where}.synapses_count"),
            layers_count=_as_int(payload["layers_count"], f"{where}.layers_count"),
            learnable_synapses=_as_int(
                payload["learnable_synapses"], f"{where}.learnable_synapses"
            ),
            learnable_synapse_ratio=_as_float(
                payload["learnable_synapse_ratio"], f"{where}.learnable_synapse_ratio"
            ),
            git_commit=_as_optional_str(payload["git_commit"], f"{where}.git_commit"),
            notes=_as_str_tuple(payload.get("notes", []), f"{where}.notes"),
        )


@dataclass(frozen=True, slots=True)
class GraphDocument:
    """A complete exported graph: metadata, nodes, edges and an optional trace.

    Attributes
    ----------
    metadata:
        Run-level description.
    nodes:
        Node records in document order (engine order for a fresh export).
    edges:
        Edge records in document order (ascending synapse id for a fresh export).
    spike_trace:
        Optional compact trace produced by :func:`spike_trace_from_network`.
    """

    metadata: GraphMetadata
    nodes: list[NodeRecord]
    edges: list[EdgeRecord]
    spike_trace: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the full JSON-serialisable document."""
        return {
            "metadata": self.metadata.to_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "spike_trace": self.spike_trace,
        }

    @classmethod
    def from_dict(cls, data: Any, where: str = "document") -> "GraphDocument":
        """Rebuild and validate a document from :meth:`to_dict` output.

        Validation performed here (all failures raise :class:`SchemaError`):

        * a missing or unknown top-level key;
        * a ``schema_version`` other than :data:`GRAPH_SCHEMA_VERSION`;
        * two nodes sharing an id;
        * an edge whose source or target is not a declared node id.

        Raises
        ------
        SchemaError
            With a message naming the offending location, e.g.
            ``edges[4].target 9 is not a declared node id``.
        """
        payload = _mapping(data, where)
        _check_keys(
            payload,
            where=where,
            required=("metadata", "nodes", "edges"),
            optional=("spike_trace",),
        )
        metadata = GraphMetadata.from_dict(payload["metadata"], f"{where}.metadata")

        raw_nodes = payload["nodes"]
        if not isinstance(raw_nodes, list):
            raise SchemaError(f"{where}.nodes: expected a list, got {type(raw_nodes).__name__}")
        raw_edges = payload["edges"]
        if not isinstance(raw_edges, list):
            raise SchemaError(f"{where}.edges: expected a list, got {type(raw_edges).__name__}")

        nodes = [
            NodeRecord.from_dict(item, f"{where}.nodes[{index}]")
            for index, item in enumerate(raw_nodes)
        ]
        edges = [
            EdgeRecord.from_dict(item, f"{where}.edges[{index}]")
            for index, item in enumerate(raw_edges)
        ]

        first_seen: dict[int, int] = {}
        for position, node in enumerate(nodes):
            if node.id in first_seen:
                raise SchemaError(
                    f"{where}.nodes[{position}]: duplicate node id {node.id} "
                    f"(first seen at {where}.nodes[{first_seen[node.id]}])"
                )
            first_seen[node.id] = position
        for position, edge in enumerate(edges):
            for endpoint, neuron_id in (("source", edge.source), ("target", edge.target)):
                if neuron_id not in first_seen:
                    raise SchemaError(
                        f"{where}.edges[{position}].{endpoint} {neuron_id} is not a "
                        "declared node id"
                    )

        spike_trace = payload.get("spike_trace")
        if spike_trace is not None:
            spike_trace = dict(_mapping(spike_trace, f"{where}.spike_trace"))

        return cls(metadata=metadata, nodes=nodes, edges=edges, spike_trace=spike_trace)


# -------------------------------------------------------------------- conversion
def _viewer_type(role: Role | str) -> str:
    """Map a :class:`~biointegrator.core.neuron.Role` to the V1 viewer vocabulary."""
    resolved = Role(role)
    if resolved is Role.INPUT:
        return "input"
    if resolved is Role.OUTPUT:
        return "output"
    return "hidden"


def _params_dict(network: Network) -> dict[str, Any]:
    """Bundle the network's parameter objects into one JSON-ready mapping."""
    return {
        "neuron": asdict(network.neuron_params),
        "synapse": asdict(network.synapse_params),
        "sim": asdict(network.params),
    }


def build_document(
    network: Network,
    *,
    spike_trace: bool | dict[str, Any] | None = None,
    git_commit: str | None = None,
    notes: tuple[str, ...] | list[str] = (),
) -> GraphDocument:
    """Convert a :class:`~biointegrator.core.network.Network` into a document.

    Parameters
    ----------
    network:
        Network to export.  Its neurons and synapses are read in engine /
        insertion order, so the document is deterministic.
    spike_trace:
        ``None`` or ``False`` stores no trace; ``True`` derives one from
        :attr:`Network.spike_history`; a mapping is stored verbatim (for
        example one edited by a caller).
    git_commit:
        Commit recorded in the metadata, or ``None`` when unknown.
    notes:
        Free-form annotations for the metadata.

    Returns
    -------
    GraphDocument
        Validated-in-construction document (its counts are taken from the
        network, so they cannot disagree with the lists).
    """
    nodes: list[NodeRecord] = []
    for depth in network.depths():
        for index, neuron in enumerate(network.neurons_at_depth(depth)):
            nodes.append(
                NodeRecord(
                    id=neuron.id,
                    label=neuron.label,
                    depth=depth,
                    index=index,
                    role=neuron.role.name.lower(),
                    type=_viewer_type(neuron.role),
                    excitatory=neuron.excitatory,
                    threshold=float(neuron.threshold),
                    frozen=neuron.frozen,
                )
            )

    edges: list[EdgeRecord] = []
    for synapse in (network.synapses[sid] for sid in sorted(network.synapses)):
        edges.append(
            EdgeRecord(
                id=synapse.id,
                source=synapse.pre,
                target=synapse.post,
                weight=float(synapse.weight),
                delay=int(synapse.delay),
                sign=int(synapse.sign),
                plastic=bool(synapse.plastic),
                frozen=bool(synapse.frozen),
                learnable=bool(synapse.learnable),
                origin=synapse.origin.value,
            )
        )

    if spike_trace is True:
        trace: dict[str, Any] | None = spike_trace_from_network(network)
    elif spike_trace in (None, False):
        trace = None
    else:
        trace = dict(spike_trace)  # type: ignore[arg-type]

    metadata = GraphMetadata(
        name=network.name,
        schema_version=GRAPH_SCHEMA_VERSION,
        package_version=__version__,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        seed=network.seed,
        params=_params_dict(network),
        nodes_count=len(nodes),
        synapses_count=len(edges),
        layers_count=network.n_layers,
        learnable_synapses=network.n_learnable_synapses,
        learnable_synapse_ratio=network.learnable_synapse_ratio,
        git_commit=git_commit,
        notes=tuple(str(note) for note in notes),
    )
    return GraphDocument(metadata=metadata, nodes=nodes, edges=edges, spike_trace=trace)


def spike_trace_from_network(network: Network) -> dict[str, Any] | None:
    """Convert :attr:`Network.spike_history` into a compact trace.

    The engine appends one ``{neuron_id: 0.0/1.0}`` snapshot per tick when
    :attr:`~biointegrator.core.params.SimParams.record_spikes` is enabled, with
    tick numbers starting at 1 (V1's ``GLOBAL_TICK_COUNT`` convention).  The
    compact form lists, for each neuron that ever spiked, the ascending tick
    indices on which it spiked; silent neurons are omitted, and neuron ids are
    sorted, so the output is byte-stable for a given history.

    Parameters
    ----------
    network:
        Network whose history is read.

    Returns
    -------
    dict or None
        ``{"ticks": int, "spikes": {str(neuron_id): [tick, ...]}}``, or ``None``
        when no history was recorded.
    """
    history = network.spike_history
    if not history:
        return None
    spikes: dict[int, list[int]] = {}
    for offset, snapshot in enumerate(history):
        tick = offset + 1
        for neuron_id in sorted(snapshot):
            if float(snapshot[neuron_id]) > 0.0:
                spikes.setdefault(neuron_id, []).append(tick)
    return {
        "ticks": len(history),
        "spikes": {str(neuron_id): ticks for neuron_id, ticks in sorted(spikes.items())},
    }


# -------------------------------------------------------------------------- files
def write_document(document: GraphDocument, path: str | Path) -> Path:
    """Write a document as UTF-8 JSON with two-space indentation.

    Parent directories are created as needed, and the file ends with a newline
    so that it stays diff-friendly.

    Parameters
    ----------
    document:
        Document to serialise.
    path:
        Destination file.

    Returns
    -------
    pathlib.Path
        The path that was written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document.to_dict(), indent=2, ensure_ascii=False) + "\n"
    target.write_text(text, encoding="utf-8")
    _log.debug("wrote %s (%d nodes, %d edges)", target, len(document.nodes), len(document.edges))
    return target


def read_document(path: str | Path) -> GraphDocument:
    """Read and validate a document written by :func:`write_document`.

    Parameters
    ----------
    path:
        File to read.

    Returns
    -------
    GraphDocument
        The validated document.

    Raises
    ------
    SchemaError
        If the file is not JSON, or fails structural validation.
    """
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{target}: invalid JSON: {exc}") from exc
    return GraphDocument.from_dict(payload, where=str(target))


# ------------------------------------------------------------------- V1 import
def parse_v1_coordinate_id(value: str) -> tuple[int, int]:
    """Split a V1 coordinate id ``L{layer}_{index}`` into ``(layer, index)``.

    Parameters
    ----------
    value:
        Node id written by V1's exporter, e.g. ``"L0_3"``.

    Returns
    -------
    tuple of int
        ``(layer, index)``.

    Raises
    ------
    SchemaError
        If ``value`` is not of the form ``L<int>_<int>``.
    """
    parts = value.split("_", 1)
    if len(parts) != 2 or not parts[0].startswith("L"):
        raise SchemaError(
            f"malformed V1 coordinate id {value!r}; expected 'L<layer>_<index>'"
        )
    try:
        return int(parts[0][1:]), int(parts[1])
    except ValueError as exc:
        raise SchemaError(
            f"malformed V1 coordinate id {value!r}; expected 'L<layer>_<index>'"
        ) from exc


def _v1_role(value: Any, *, where: str) -> Role:
    """Map a V1 node ``type`` onto a :class:`Role`."""
    if not isinstance(value, str) or value not in _ROLE_BY_V1_TYPE:
        raise SchemaError(
            f"{where}: unknown node type {value!r}; expected one of "
            f"{sorted(_ROLE_BY_V1_TYPE)}"
        )
    return _ROLE_BY_V1_TYPE[value]


def _v1_viewer_type(role: Role) -> str:
    """Inverse of :func:`_v1_role` for the vocabulary the viewer knows."""
    if role is Role.INPUT:
        return "input"
    if role is Role.OUTPUT:
        return "output"
    return "hidden"


def from_v1_document(data: Any) -> GraphDocument:
    """Convert a V1 ``export_network_to_json`` dictionary into a schema-2 document.

    V1's exporter wrote ``{"metadata", "nodes", "edges"}`` with string node ids,
    a per-node ``layer``/``index``/``type``/``excitatory``/``threshold`` and
    per-edge ``weight``/``delay``/``sign``.  Two V1 quirks are handled explicitly:

    ``delay == 0``
        V1's ``fully_connect`` derived delays from
        ``abs(index_i - index_j)``, so two units at the same index produced delay
        zero.  Its engine treated slot ``d - 1`` and clamped at zero, which makes
        delay 0 behave exactly like delay 1; the value is normalised to ``1`` here
        and the fact is recorded in :attr:`GraphMetadata.notes` rather than
        silently dropped.
    string ids
        V1 node ids (``L0_0``, ``OutL10_0_1778427612698``, ...) become fresh
        integer ids assigned in order of appearance, and the original string is
        preserved in :attr:`NodeRecord.v1_id`.  When an id *looks* like a
        coordinate id, it must agree with the node's declared ``layer``/``index``,
        because a disagreement would silently rewire every edge.

    Parameters
    ----------
    data:
        Parsed JSON of a V1 model file.

    Returns
    -------
    GraphDocument
        Schema-2 document.  Every edge is marked hand-wired
        (``plastic=False``, ``learnable=False``, ``origin="handwired"``), because
        a V1 file carries no plasticity provenance and imported wiring must never
        be silently trainable.

    Raises
    ------
    SchemaError
        If a required key is missing (the message names it), a node type is
        unknown, a node id is duplicated or inconsistent with its coordinate, or
        an edge references a node that is not declared.
    """
    if not isinstance(data, Mapping):
        raise SchemaError(f"V1 document: expected a JSON object, got {type(data).__name__}")
    missing = [key for key in ("nodes", "edges") if key not in data]
    if missing:
        raise SchemaError(
            "V1 document: missing required key(s): "
            + ", ".join(missing)
            + " (V1's export_network_to_json always writes 'nodes' and 'edges')"
        )
    raw_nodes = data["nodes"]
    if not isinstance(raw_nodes, list):
        raise SchemaError(f"V1 document.nodes: expected a list, got {type(raw_nodes).__name__}")
    raw_edges = data["edges"]
    if not isinstance(raw_edges, list):
        raise SchemaError(f"V1 document.edges: expected a list, got {type(raw_edges).__name__}")

    neuron_id_by_v1_id: dict[str, int] = {}
    nodes: list[NodeRecord] = []
    normalised_delays = 0
    for position, item in enumerate(raw_nodes):
        where = f"V1 document.nodes[{position}]"
        if not isinstance(item, Mapping):
            raise SchemaError(f"{where}: expected a JSON object, got {type(item).__name__}")
        missing_keys = [key for key in V1_NODE_KEYS if key not in item]
        if missing_keys:
            raise SchemaError(
                f"{where}: missing required key(s): {', '.join(missing_keys)} "
                "(a V1 viewer entry always carries these)"
            )
        v1_id = str(item["id"])
        if v1_id in neuron_id_by_v1_id:
            raise SchemaError(f"{where}.id {v1_id!r} is used by two nodes")
        role = _v1_role(item["type"], where=f"{where}.type")
        depth = _as_int(item["layer"], f"{where}.layer")
        index = _as_int(item["index"], f"{where}.index")
        if v1_id.startswith("L") and "_" in v1_id:
            layer_of_id, index_of_id = parse_v1_coordinate_id(v1_id)
            if (layer_of_id, index_of_id) != (depth, index):
                raise SchemaError(
                    f"{where}.id {v1_id!r} declares layer/index "
                    f"{layer_of_id}/{index_of_id} but the node says {depth}/{index}"
                )
        neuron_id_by_v1_id[v1_id] = len(nodes)
        nodes.append(
            NodeRecord(
                id=len(nodes),
                label=_as_str(item["label"], f"{where}.label"),
                depth=depth,
                index=index,
                role=role.name.lower(),
                type=_v1_viewer_type(role),
                excitatory=_as_bool(item["excitatory"], f"{where}.excitatory"),
                threshold=_as_float(item["threshold"], f"{where}.threshold"),
                frozen=False,
                v1_id=v1_id,
            )
        )

    edges: list[EdgeRecord] = []
    for position, item in enumerate(raw_edges):
        where = f"V1 document.edges[{position}]"
        if not isinstance(item, Mapping):
            raise SchemaError(f"{where}: expected a JSON object, got {type(item).__name__}")
        missing_keys = [key for key in V1_EDGE_KEYS if key not in item]
        if missing_keys:
            raise SchemaError(
                f"{where}: missing required key(s): {', '.join(missing_keys)} "
                "(a V1 viewer entry always carries these)"
            )
        source = str(item["source"])
        target = str(item["target"])
        for endpoint, v1_id in (("source", source), ("target", target)):
            if v1_id not in neuron_id_by_v1_id:
                raise SchemaError(
                    f"{where}.{endpoint} {v1_id!r} is not a declared node id; "
                    "every node must be listed before the edges that use it"
                )
        delay = _as_int(item["delay"], f"{where}.delay")
        if delay == 0:
            delay = 1
            normalised_delays += 1
        if delay < 1:
            raise SchemaError(f"{where}.delay must be >= 0, got {item['delay']!r}")
        edges.append(
            EdgeRecord(
                id=len(edges),
                source=neuron_id_by_v1_id[source],
                target=neuron_id_by_v1_id[target],
                weight=abs(_as_float(item["weight"], f"{where}.weight")),
                delay=delay,
                sign=1 if _as_int(item["sign"], f"{where}.sign") >= 0 else -1,
                plastic=False,
                frozen=False,
                learnable=False,
                origin=_V1_ORIGIN,
            )
        )

    raw_metadata = data.get("metadata")
    name = "SNN_Coordinate_Model"
    if isinstance(raw_metadata, Mapping) and isinstance(raw_metadata.get("name"), str):
        name = str(raw_metadata["name"])
    notes = [
        "imported from V1's export_network_to_json; seed, parameters and plasticity "
        "provenance are not recoverable from a V1 file"
    ]
    if normalised_delays:
        notes.append(
            f"{normalised_delays} V1 synapse(s) had delay 0, normalised to 1 "
            "(V1's engine clamped slot d-1 at 0, so delay 0 behaved as delay 1)"
        )
    metadata = GraphMetadata(
        name=name,
        schema_version=GRAPH_SCHEMA_VERSION,
        package_version=__version__,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        seed=None,
        params={},
        nodes_count=len(nodes),
        synapses_count=len(edges),
        layers_count=len({node.depth for node in nodes}),
        learnable_synapses=0,
        learnable_synapse_ratio=0.0,
        git_commit=None,
        notes=tuple(notes),
    )
    _log.debug(
        "imported V1 document %r: %d nodes, %d edges, %d normalised delays",
        name,
        len(nodes),
        len(edges),
        normalised_delays,
    )
    return GraphDocument(metadata=metadata, nodes=nodes, edges=edges, spike_trace=None)


def _role_of(node: NodeRecord) -> Role:
    """Resolve a record's lowercase role string back to a :class:`Role`."""
    try:
        return Role[node.role.upper()]
    except KeyError as exc:
        raise SchemaError(f"node {node.id}: unknown role {node.role!r}") from exc


def _resolve_v1_names(
    document: GraphDocument,
    names: Sequence[str],
    *,
    role: Role,
) -> list[int]:
    """Resolve V1 ids or labels to internal neuron ids, in the requested order.

    Parameters
    ----------
    document:
        Document to look the names up in.
    names:
        V1 node ids (``v1_id``) or node labels, in the order the caller wants.
    role:
        Role the named nodes must have.

    Returns
    -------
    list of int
        Internal neuron ids in the requested order.

    Raises
    ------
    ValueError
        If a name is unknown, or two nodes of that role share a label so the name
        is ambiguous.
    """
    by_v1_id = {node.v1_id: node for node in document.nodes if node.v1_id is not None}
    by_label: dict[str, list[NodeRecord]] = {}
    for node in document.nodes:
        by_label.setdefault(node.label, []).append(node)

    resolved: list[int] = []
    for name in names:
        node = by_v1_id.get(name)
        if node is None:
            candidates = by_label.get(name, [])
            if len(candidates) > 1:
                raise ValueError(
                    f"{name!r} is ambiguous: {len(candidates)} nodes share the label; "
                    "use the V1 node id instead"
                )
            node = candidates[0] if candidates else None
        if node is None:
            raise ValueError(f"{name!r} is not a node of this document")
        if node.role != role.name.lower():
            raise ValueError(
                f"{name!r} is a {node.role} node, but a {role.name.lower()} node was expected"
            )
        resolved.append(node.id)
    return resolved


def network_from_document(
    document: GraphDocument,
    *,
    seed: int | None = None,
    name: str | None = None,
    buffer_size: int | None = None,
    input_label_order: Sequence[str] | None = None,
    output_label_order: Sequence[str] | None = None,
) -> Network:
    """Rebuild a runnable :class:`~biointegrator.core.network.Network` from a document.

    The V2 core is used unchanged: roles come from the document, thresholds,
    weights, delays and signs are restored exactly, and every synapse is created
    ``plastic=False`` unless the document says otherwise (a document built by
    :func:`build_document` keeps its own plasticity provenance).

    Parameters
    ----------
    document:
        Document to instantiate.
    seed:
        Seed for the network's own generator (no weight is drawn here, so the
        resulting network is seed-independent; the seed is kept for later rules).
    name:
        Network name; defaults to the document's metadata name.
    buffer_size:
        Delay-line size for every neuron.  ``None`` uses the V1 default
        (:attr:`~biointegrator.core.params.NeuronParams.delay_line_size`, 10),
        which is what V1's engine used.
    input_label_order, output_label_order:
        V1 ids or labels of the ``INPUT`` / ``OUTPUT`` neurons in the order the
        caller wants them to appear as the network's input / output units.  This
        exists because a task's bit order need not match V1's storage order: the
        hand-wired multiplier, for example, stores each operand most-significant
        bit first while :func:`~biointegrator.bench.tasks.multiplier_task` orders
        product and operand bits least-significant first.  ``None`` keeps the
        document order.

    Returns
    -------
    Network
        A network that simulates exactly the circuit the document describes.

    Raises
    ------
    ValueError
        If a delay exceeds ``buffer_size``, or a requested name is unknown,
        ambiguous or of the wrong role.
    """
    size = int(buffer_size) if buffer_size is not None else NeuronParams().delay_line_size
    max_delay = max((edge.delay for edge in document.edges), default=1)
    if max_delay > size:
        raise ValueError(
            f"document has delay {max_delay} but the delay line is {size} ticks; "
            "pass a larger buffer_size"
        )

    network = Network(
        params=SimParams(),
        neuron_params=NeuronParams(delay_line_size=size),
        seed=seed,
        name=name if name is not None else document.metadata.name,
    )
    # Neurons are created in document order, so every neuron id equals the id the
    # document's edges refer to.  Presentation order (which is what
    # ``input_neurons()`` / ``output_neurons()`` traverse) is adjusted afterwards.
    for node in document.nodes:
        network.add_neuron(
            node.depth,
            _role_of(node),
            threshold=node.threshold,
            excitatory=node.excitatory,
            label=node.label,
            frozen=node.frozen,
        )
    if input_label_order is not None:
        _reorder_layers(
            network, _resolve_v1_names(document, input_label_order, role=Role.INPUT)
        )
    if output_label_order is not None:
        _reorder_layers(
            network, _resolve_v1_names(document, output_label_order, role=Role.OUTPUT)
        )

    for edge in document.edges:
        network.connect(
            edge.source,
            edge.target,
            edge.weight,
            delay=edge.delay,
            sign=edge.sign,
            plastic=edge.plastic,
            frozen=edge.frozen,
            origin=edge.origin,
            allow_duplicate=True,
        )
    _log.debug(
        "rebuilt network %r: %d neurons, %d synapses, learnable ratio %.3f",
        network.name,
        network.n_neurons,
        network.n_synapses,
        network.learnable_synapse_ratio,
    )
    return network


def _reorder_layers(network: Network, ordered_ids: Sequence[int]) -> None:
    """Make one group of neurons appear in ``ordered_ids`` order inside its depth.

    Neuron ids never change: only the position of those neurons inside
    ``Network.layers`` moves, which is exactly what the depth-major engine
    traversal follows.  The order is applied per depth (a request that interleaves
    depths cannot be honoured, because the engine is depth-major by construction).
    """
    wanted = set(ordered_ids)
    per_depth: dict[int, list[int]] = {}
    for neuron_id in ordered_ids:
        per_depth.setdefault(network.neurons[neuron_id].depth, []).append(neuron_id)
    for depth, ids in per_depth.items():
        layer = network.layers[depth]
        slots = [position for position, neuron_id in enumerate(layer) if neuron_id in wanted]
        for position, neuron_id in zip(slots, ids):
            layer[position] = neuron_id


def load_v1_network(
    path: str | Path,
    *,
    buffer_size: int | None = None,
    seed: int | None = None,
    input_label_order: Sequence[str] | None = None,
    output_label_order: Sequence[str] | None = None,
    name: str | None = None,
) -> Network:
    """Load a V1 model file and rebuild it as a runnable V2 :class:`Network`.

    Parameters
    ----------
    path:
        V1 JSON file, as written by ``functions.export_network_to_json``.
    buffer_size:
        Delay-line size (V1's ``buffer_size``); see :func:`network_from_document`.
    seed:
        Seed for the rebuilt network's own generator.
    input_label_order, output_label_order:
        Input / output unit order; see :func:`network_from_document`.
    name:
        Network name; defaults to the V1 metadata name.

    Returns
    -------
    Network
        Hand-wired network (every synapse ``plastic=False``) with the exact
        weights, delays and signs of the V1 artifact.

    Raises
    ------
    SchemaError
        If the file is not V1 JSON or fails validation.
    """
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{target}: invalid JSON: {exc}") from exc
    document = from_v1_document(payload)
    return network_from_document(
        document,
        seed=seed,
        name=name if name is not None else f"v1:{document.metadata.name}",
        buffer_size=buffer_size,
        input_label_order=input_label_order,
        output_label_order=output_label_order,
    )
