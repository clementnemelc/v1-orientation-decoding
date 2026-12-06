"""Adapter between the V2 graph schema and the legacy V1 viewer format.

Why an adapter and not a rewrite
--------------------------------
V1's ``export_network_to_json`` (``functions.py:498-556``) produced a flat
dictionary that the web viewer already understands:

.. code-block:: json

    {"metadata": {"name": "SNN_Coordinate_Model", "layers_count": 3,
                  "nodes_count": 5, "synapses_count": 7},
     "nodes": [{"id": "L0_0", "label": "Input_0", "layer": 0, "index": 0,
                "type": "input", "excitatory": true, "threshold": 0.5}],
     "edges": [{"id": "e_L0_0_to_L2_0", "source": "L0_0", "target": "L2_0",
                "weight": 0.5, "delay": 2, "sign": 1}]}

That format is a *presentation* format: ids are positional coordinates, so any
rewiring renames every node, and nothing records which synapses a learning rule
may touch.  V2 keeps the strong schema in :mod:`biointegrator.io.schema` and
converts to the legacy shape here, in both directions, so an existing viewer
keeps working while a viewer-edited file can still be re-imported.

Two documented deviations from V1's writer
------------------------------------------
* Weights and thresholds are emitted at full precision.  V1 rounded both to two
  decimals, which made an export lossy; the viewer parses JSON numbers either
  way, and this adapter's round-trip is therefore exact.
* A viewer file carries no plasticity provenance (V1 had no such concept), so
  :func:`from_viewer_dict` marks every imported synapse as hand-wired
  (``plastic=False``).  Imported wiring is never silently made trainable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..core.network import Network
from ..io.schema import (
    GraphDocument,
    SchemaError,
    build_document,
    from_v1_document,
    read_document,
    write_document,
)
from ..logging_setup import get_logger

__all__ = [
    "VIEWER_MODEL_NAME",
    "VIEWER_SCHEMA_VERSION",
    "from_viewer_dict",
    "spike_trace_for_viewer",
    "to_viewer_dict",
    "write_viewer_json",
    "main",
]

_log = get_logger(__name__)

#: Name V1 wrote into the viewer metadata; the viewer keys off it.
VIEWER_MODEL_NAME = "SNN_Coordinate_Model"

#: Version of the legacy coordinate-id format, i.e. what a viewer file *is*.
VIEWER_SCHEMA_VERSION = 1


def to_viewer_dict(document_or_network: GraphDocument | Network) -> dict[str, Any]:
    """Convert a document (or network) into the legacy viewer dictionary.

    Parameters
    ----------
    document_or_network:
        Document to convert; a :class:`Network` is exported first.

    Returns
    -------
    dict
        ``{"metadata": ..., "nodes": [...], "edges": [...]}`` in the V1 shape,
        with coordinate ids ``L{layer}_{index}``.  Node order and edge order
        follow the document, so the output is deterministic.

    Notes
    -----
    Edge ids are ``e_{source}_to_{target}``.  Parallel synapses between the same
    pair would collide, so a duplicate id gets the synapse id appended
    (``e_L0_0_to_L2_0_7``), which keeps the file loadable for a viewer that keys
    edges by id.  The metadata block additionally carries ``schema_version``
    (the viewer format version) and ``source_schema_version`` (the schema of the
    document this was made from), so an emitted file is traceable to its
    producer.
    """
    document = _as_document(document_or_network)
    coordinates = {node.id: f"L{node.depth}_{node.index}" for node in document.nodes}

    nodes: list[dict[str, Any]] = []
    for node in document.nodes:
        nodes.append(
            {
                "id": coordinates[node.id],
                "label": node.label,
                "layer": node.depth,
                "index": node.index,
                "type": node.type,
                "excitatory": node.excitatory,
                "threshold": node.threshold,
            }
        )

    edges: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for edge in document.edges:
        source = _coordinate_of(coordinates, edge.source, "source", edge.id)
        target = _coordinate_of(coordinates, edge.target, "target", edge.id)
        base = f"e_{source}_to_{target}"
        edge_id = base if base not in used_ids else f"{base}_{edge.id}"
        used_ids.add(edge_id)
        edges.append(
            {
                "id": edge_id,
                "source": source,
                "target": target,
                "weight": edge.weight,
                "delay": edge.delay,
                "sign": edge.sign,
            }
        )

    return {
        "metadata": {
            "name": VIEWER_MODEL_NAME,
            "layers_count": len({node.depth for node in document.nodes}),
            "nodes_count": len(nodes),
            "synapses_count": len(edges),
            "schema_version": VIEWER_SCHEMA_VERSION,
            "source_schema_version": document.metadata.schema_version,
        },
        "nodes": nodes,
        "edges": edges,
    }


def from_viewer_dict(data: Any) -> GraphDocument:
    """Rebuild a schema document from a legacy viewer dictionary.

    This is a thin wrapper around :func:`biointegrator.io.schema.from_v1_document`,
    which owns the V1 parsing rules (delay-0 normalisation, integer id assignment,
    ``v1_id`` preservation and validation), so the viewer path and the
    interchange path can never drift apart.

    Parameters
    ----------
    data:
        Mapping with ``nodes`` and ``edges`` in the V1 coordinate shape.  The
        ``metadata`` block is optional and only read for the model name.

    Returns
    -------
    GraphDocument
        A document with fresh sequential neuron ids in document order (a viewer
        file carries no network ids) and edge ids in edge order, each node
        keeping its original V1 id in
        :attr:`~biointegrator.io.schema.NodeRecord.v1_id`.

    Raises
    ------
    SchemaError
        If a required key is missing (the message names the key and its
        location), a node ``type`` is unknown, or an edge references a node that
        is not declared.

    Notes
    -----
    Importing is explicitly lossy, because a viewer file simply does not contain
    everything the V2 schema wants: there is no per-edge plasticity provenance,
    no seed and no parameter block.  Every imported edge is therefore marked
    ``plastic=False`` with ``origin="handwired"`` (nothing is silently made
    trainable), and the rebuilt metadata records ``seed=None`` and ``params={}``.
    """
    return from_v1_document(data)


def spike_trace_for_viewer(document: GraphDocument | Network) -> dict[str, Any] | None:
    """Convert a schema trace into the viewer's per-tick, label-keyed list.

    V1's ``run_simulation`` returned ``history`` as a list with one snapshot per
    tick, each snapshot mapping a neuron *label* to ``0`` or ``1``; this function
    produces that shape from the compact schema trace.

    Parameters
    ----------
    document:
        Document carrying a :attr:`GraphDocument.spike_trace`; a
        :class:`Network` is exported first, with its spike history attached.

    Returns
    -------
    dict or None
        ``{"ticks": int, "history": [...]}``, or ``None`` when the document has
        no trace.  Every label appears in every frame (as in V1's
        ``run_simulation``), so a viewer can animate the whole network.

    Raises
    ------
    SchemaError
        If two nodes share a label (the viewer format keys frames by label), if
        the trace references a neuron id absent from the document, or if the
        trace is malformed.
    """
    resolved = _as_document(document, with_spikes=isinstance(document, Network))
    trace = resolved.spike_trace
    if trace is None:
        return None

    labels: dict[int, str] = {}
    label_owner: dict[str, int] = {}
    for node in resolved.nodes:
        if node.label in label_owner:
            raise SchemaError(
                "spike_trace_for_viewer requires unique node labels, but "
                f"{node.label!r} is used by neurons {label_owner[node.label]} and "
                f"{node.id}; relabel one of them before converting"
            )
        label_owner[node.label] = node.id
        labels[node.id] = node.label

    try:
        ticks = int(trace.get("ticks", 0))
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"spike trace 'ticks' is not an integer: {trace.get('ticks')!r}") from exc
    raw_spikes = trace.get("spikes", {})
    if not isinstance(raw_spikes, Mapping):
        raise SchemaError(
            f"spike trace 'spikes' must be an object, got {type(raw_spikes).__name__}"
        )

    history: list[dict[str, int]] = [
        {node.label: 0 for node in resolved.nodes} for _ in range(ticks)
    ]
    for raw_id in sorted(raw_spikes, key=str):
        try:
            neuron_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"spike trace key {raw_id!r} is not a neuron id") from exc
        if neuron_id not in labels:
            raise SchemaError(
                f"spike trace references neuron id {neuron_id}, which is not in the document"
            )
        tick_list = raw_spikes[raw_id]
        if not isinstance(tick_list, (list, tuple)):
            raise SchemaError(
                f"spike trace entry for neuron {neuron_id} must be a list of ticks, "
                f"got {type(tick_list).__name__}"
            )
        for raw_tick in tick_list:
            index = _int_field(raw_tick, f"spike trace[{raw_id}]") - 1
            if 0 <= index < ticks:
                history[index][labels[neuron_id]] = 1
            else:
                _log.warning(
                    "spike trace tick %s for neuron %d is outside [1, %d]",
                    raw_tick,
                    neuron_id,
                    ticks,
                )
    return {"ticks": ticks, "history": history}


def write_viewer_json(
    network_or_document: GraphDocument | Network,
    path: str | Path,
) -> Path:
    """Write the legacy viewer dictionary for ``network_or_document``.

    Parameters
    ----------
    network_or_document:
        Document, or network to export first.
    path:
        Destination file; parent directories are created.

    Returns
    -------
    pathlib.Path
        The path that was written.
    """
    return _write_json(to_viewer_dict(network_or_document), Path(path))


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the viewer adapter.

    ``to-viewer`` (default) converts a schema document into the V1 viewer shape;
    ``to-schema`` performs the inverse, so a viewer-edited file can be brought
    back into the pipeline.

    Parameters
    ----------
    argv:
        Argument vector without the program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        ``0`` on success, ``1`` when the input file cannot be converted.
    """
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.viz.adapter",
        description=(
            "Convert between the BioIntegrator graph schema and the legacy V1 "
            "coordinate-id viewer format."
        ),
    )
    parser.add_argument("source", help="input JSON file")
    parser.add_argument("-o", "--output", default=None, help="output file (default: stdout)")
    parser.add_argument(
        "--direction",
        choices=("to-viewer", "to-schema"),
        default="to-viewer",
        help="conversion direction (default: %(default)s)",
    )
    parser.add_argument(
        "--spikes",
        action="store_true",
        help="attach the viewer spike history when converting to the viewer format",
    )
    args = parser.parse_args(argv)

    output: Path | None = Path(args.output) if args.output is not None else None
    try:
        if args.direction == "to-viewer":
            document = read_document(args.source)
            payload = to_viewer_dict(document)
            if args.spikes:
                history = spike_trace_for_viewer(document)
                if history is not None:
                    payload["spike_trace"] = history
            if output is None:
                sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                return 0
            _write_json(payload, output)
        else:
            raw = json.loads(Path(args.source).read_text(encoding="utf-8"))
            document = from_viewer_dict(raw)
            if output is None:
                sys.stdout.write(json.dumps(document.to_dict(), indent=2, ensure_ascii=False) + "\n")
                return 0
            write_document(document, output)
    except (SchemaError, OSError, json.JSONDecodeError) as exc:
        _log.error("%s", exc)
        return 1
    sys.stdout.write(f"wrote {output}\n")
    return 0


# ------------------------------------------------------------------- internals
def _as_document(source: GraphDocument | Network, *, with_spikes: bool = False) -> GraphDocument:
    """Return ``source`` as a document, exporting a network on the fly."""
    if isinstance(source, GraphDocument):
        return source
    if isinstance(source, Network):
        return build_document(source, spike_trace=with_spikes)
    raise TypeError(f"expected a GraphDocument or a Network, got {type(source).__name__}")


def _coordinate_of(
    coordinates: Mapping[int, str], neuron_id: int, endpoint: str, edge_id: int
) -> str:
    """Return the coordinate id of an edge endpoint or raise :class:`SchemaError`."""
    if neuron_id not in coordinates:
        raise SchemaError(
            f"edge {edge_id}: {endpoint} neuron {neuron_id} is not in the document"
        )
    return coordinates[neuron_id]


def _int_field(value: Any, where: str) -> int:
    """Coerce a viewer field to ``int`` or raise :class:`SchemaError`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SchemaError(f"{where}: expected an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{where}: expected an integer, got {value!r}") from exc


def _write_json(payload: Mapping[str, Any], target: Path) -> Path:
    """Write ``payload`` as indented UTF-8 JSON with a trailing newline."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log.debug("wrote viewer json %s", target)
    return target


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
