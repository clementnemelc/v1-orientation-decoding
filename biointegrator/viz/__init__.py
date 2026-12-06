"""Presentation layer: the web viewer, its exporter and the legacy adapter.

Three things live here:

``adapter``
    Converts between the versioned schema of :mod:`biointegrator.io.schema` and
    the legacy V1 coordinate-id dictionary, in both directions, so the old editor
    keeps working and a viewer-edited file can be re-imported.
``export_web``
    Produces the artifacts the V2 viewer reads (``web/models/``,
    ``web/runs/``) and serves the static page locally.  This is the only place a
    viewer artifact is written, which is what keeps the picture and the CSV from
    disagreeing.
``app/``
    The viewer itself - plain ES modules with no build step, next to this package
    rather than inside it, because it must keep working from a checkout years from
    now without a toolchain.

Names are re-exported lazily (PEP 562) so that ``python -m
biointegrator.viz.export_web`` does not import the module before running it - an
eager import makes ``runpy`` warn about a double import.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "VIEWER_MODEL_NAME",
    "VIEWER_SCHEMA_VERSION",
    "from_viewer_dict",
    "spike_trace_for_viewer",
    "to_viewer_dict",
    "write_viewer_json",
]

#: Everything ``biointegrator.viz.adapter`` re-exports.
_ADAPTER_NAMES = frozenset(__all__)

#: Names resolved from ``biointegrator.viz.export_web`` on first access.
_EXPORT_WEB_NAMES = frozenset(
    {"DEFAULT_WEB_ROOT", "export_runs", "export_samples", "serve", "write_manifest"}
)


def __getattr__(name: str) -> Any:
    """Resolve a submodule or one of its public names on first access."""
    if name in {"adapter", "export_web"}:
        return import_module(f".{name}", __name__)
    if name in _ADAPTER_NAMES:
        return getattr(import_module(".adapter", __name__), name)
    if name in _EXPORT_WEB_NAMES:
        return getattr(import_module(".export_web", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
