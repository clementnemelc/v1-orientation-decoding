"""Interchange layer: the versioned graph schema and the file-level export API.

``biointegrator.io.schema``
    The frozen dataclasses, validation rules and JSON codec of the
    ``schema_version``-tagged graph document, plus the V1 import path:
    :func:`~biointegrator.io.schema.from_v1_document` converts V1's
    ``export_network_to_json`` output into a schema-2 document and
    :func:`~biointegrator.io.schema.load_v1_network` rebuilds a runnable
    :class:`~biointegrator.core.network.Network` from such a file (that is how the
    vendored hand-wired V1 circuits are replayed).
``biointegrator.io.export``
    Files, bundles, git-commit recording, reporting and the
    ``biointegrator-export`` CLI.

The legacy V1 viewer shape is intentionally *not* part of this package: it is a
presentation format and lives in :mod:`biointegrator.viz.adapter`, which
converts to and from :class:`~biointegrator.io.schema.GraphDocument`.

The names of both submodules are re-exported lazily (PEP 562).  Importing them
eagerly would load ``biointegrator.io.export`` before it runs, which makes
``python -m biointegrator.io.export`` emit a ``RuntimeWarning`` from ``runpy``;
resolving attributes on first access keeps that command-line entry point clean
while ``from biointegrator.io import export_network`` still works.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "GRAPH_FILE_NAME",
    "GRAPH_SCHEMA_VERSION",
    "SCHEMA_HISTORY",
    "SPIKE_TRACE_FILE_NAME",
    "V1_EDGE_KEYS",
    "V1_NODE_KEYS",
    "EdgeRecord",
    "GraphDocument",
    "GraphMetadata",
    "NodeRecord",
    "SchemaError",
    "build_document",
    "detect_git_commit",
    "export_network",
    "export_network_bundle",
    "from_v1_document",
    "load_v1_network",
    "network_from_document",
    "parse_v1_coordinate_id",
    "read_document",
    "spike_trace_from_network",
    "summary_lines",
    "write_document",
]

_SCHEMA_NAMES = frozenset(
    {
        "GRAPH_SCHEMA_VERSION",
        "SCHEMA_HISTORY",
        "V1_EDGE_KEYS",
        "V1_NODE_KEYS",
        "EdgeRecord",
        "GraphDocument",
        "GraphMetadata",
        "NodeRecord",
        "SchemaError",
        "build_document",
        "from_v1_document",
        "load_v1_network",
        "network_from_document",
        "parse_v1_coordinate_id",
        "read_document",
        "spike_trace_from_network",
        "write_document",
    }
)

_EXPORT_NAMES = frozenset(
    {
        "GRAPH_FILE_NAME",
        "SPIKE_TRACE_FILE_NAME",
        "detect_git_commit",
        "export_network",
        "export_network_bundle",
        "summary_lines",
    }
)


def __getattr__(name: str) -> Any:
    """Resolve a submodule or a re-exported name on first access."""
    if name in ("schema", "export"):
        return import_module(f".{name}", __name__)
    if name in _SCHEMA_NAMES:
        return getattr(import_module(".schema", __name__), name)
    if name in _EXPORT_NAMES:
        return getattr(import_module(".export", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
