"""Writing graph documents to disk, plus the ``biointegrator-export`` CLI.

This module owns the *side effects* of exporting: creating directories, picking
file names for a result bundle, recording the git commit that produced a file,
and reporting what a file contains.  The format itself lives in
:mod:`biointegrator.io.schema`; the legacy viewer shape lives in
:mod:`biointegrator.viz.adapter`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ..logging_setup import get_logger
from .schema import (
    GRAPH_SCHEMA_VERSION,
    SCHEMA_HISTORY,
    GraphDocument,
    GraphMetadata,
    SchemaError,
    build_document,
    from_v1_document,
    read_document,
    write_document,
)

__all__ = [
    "export_network",
    "export_network_bundle",
    "detect_git_commit",
    "summary_lines",
    "main",
]

_log = get_logger(__name__)

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")

#: File name of the graph document inside an export bundle.
GRAPH_FILE_NAME = "graph.json"

#: File name of the spike trace inside an export bundle.
SPIKE_TRACE_FILE_NAME = "spike_trace.json"

#: How many parent directories :func:`detect_git_commit` walks before giving up.
_MAX_REPO_WALK = 8


def export_network(
    network: Any,
    path: str | Path,
    *,
    spike_trace: bool = False,
    notes: Sequence[str] = (),
) -> GraphDocument:
    """Export ``network`` to ``path`` and return the written document.

    Parameters
    ----------
    network:
        Network to export.
    path:
        Destination JSON file; parent directories are created.
    spike_trace:
        When ``True``, include the compact trace derived from
        :attr:`Network.spike_history` (which is only populated when
        :class:`~biointegrator.core.params.SimParams` has ``record_spikes``
        enabled).
    notes:
        Free-form annotations stored in the metadata.

    Returns
    -------
    GraphDocument
        The document that was written, so a caller can report on it without
        reading the file back.
    """
    document = build_document(
        network,
        spike_trace=spike_trace,
        git_commit=detect_git_commit(),
        notes=notes,
    )
    write_document(document, path)
    return document


def export_network_bundle(
    network: Any,
    directory: str | Path,
    *,
    name: str | None = None,
    spike_trace: bool = False,
    notes: Sequence[str] = (),
) -> dict[str, str]:
    """Write a small export bundle: ``graph.json`` and, when present, its trace.

    Parameters
    ----------
    network:
        Network to export.
    directory:
        Destination directory; created when missing.
    name:
        Overrides the network name recorded in the metadata (useful when the
        same network is exported under several conditions).  ``None`` keeps
        :attr:`Network.name`.
    spike_trace:
        When ``True``, also record the spike trace.  The trace file is written
        only if the network actually has a history to convert.
    notes:
        Free-form annotations stored in the metadata.

    Returns
    -------
    dict of str to str
        Written paths keyed by artifact: always ``"graph"``, plus
        ``"spike_trace"`` when a trace existed.
    """
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)

    document = build_document(
        network,
        spike_trace=spike_trace,
        git_commit=detect_git_commit(),
        notes=notes,
    )
    if name is not None:
        document = replace(document, metadata=replace(document.metadata, name=name))

    graph_path = write_document(document, target_dir / GRAPH_FILE_NAME)
    written = {"graph": str(graph_path)}

    if document.spike_trace is not None:
        trace_path = target_dir / SPIKE_TRACE_FILE_NAME
        trace_path.write_text(
            json.dumps(document.spike_trace, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written["spike_trace"] = str(trace_path)

    _log.debug("export bundle written to %s: %s", target_dir, sorted(written))
    return written


def detect_git_commit(repo_dir: str | Path | None = None) -> str | None:
    """Return the commit recorded in ``.git/HEAD``, or ``None``.

    The file is read directly instead of shelling out to ``git``, so export
    works in a sandbox with no VCS binary on the path and never blocks on a
    subprocess.  Detached heads (``HEAD`` holding a raw sha) and packed refs
    (``.git/packed-refs``) are both handled.

    Parameters
    ----------
    repo_dir:
        Directory to start from.  Defaults to the directory containing this
        module; the search then walks upward, so a checkout or an editable
        install is both found.

    Returns
    -------
    str or None
        A 40-character lowercase hexadecimal commit sha, or ``None`` when the
        commit cannot be determined.  This function never raises: an export
        must not fail because of a missing repository.
    """
    try:
        start = Path(repo_dir).resolve() if repo_dir is not None else Path(__file__).resolve().parent
    except (OSError, ValueError):  # pragma: no cover - defensive
        return None

    git_dir = _find_git_dir(start)
    if git_dir is None:
        return None

    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None

    if not head.startswith("ref:"):
        return head.lower() if _GIT_SHA.match(head.lower()) else None

    ref = head[4:].strip()
    if not ref:
        return None

    try:
        ref_text = (git_dir / ref).read_text(encoding="utf-8").strip()
    except OSError:
        ref_text = ""
    if _GIT_SHA.match(ref_text.lower()):
        return ref_text.lower()

    try:
        packed = (git_dir / "packed-refs").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in packed.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref and _GIT_SHA.match(parts[0].lower()):
            return parts[0].lower()
    return None


def _find_git_dir(start: Path) -> Path | None:
    """Walk upward from ``start`` looking for a ``.git`` entry."""
    current = start
    for _ in range(_MAX_REPO_WALK):
        marker = current / ".git"
        if marker.is_dir():
            return marker
        if marker.is_file():
            # Worktree / submodule: ".git" is a file saying "gitdir: <path>".
            try:
                text = marker.read_text(encoding="utf-8").strip()
            except OSError:  # pragma: no cover - defensive
                return None
            if text.startswith("gitdir:"):
                target = Path(text[len("gitdir:") :].strip())
                return target if target.is_absolute() else (current / target)
            return None
        if current.parent == current:
            return None
        current = current.parent
    return None


def summary_lines(document: GraphDocument) -> list[str]:
    """Render a document as short, human-readable report lines.

    Parameters
    ----------
    document:
        Document to describe.

    Returns
    -------
    list of str
        One line per fact, in a fixed order, so the output is diff-stable.
    """
    meta: GraphMetadata = document.metadata
    trace = document.spike_trace
    if trace is None:
        trace_text = "none"
    else:
        trace_text = f"{int(trace.get('ticks', 0))} ticks"
    lines = [
        f"name: {meta.name}",
        f"schema_version: {meta.schema_version} (package {meta.package_version})",
        f"created_utc: {meta.created_utc}",
        f"seed: {meta.seed}",
        f"nodes: {len(document.nodes)} (metadata {meta.nodes_count}, layers {meta.layers_count})",
        (
            f"synapses: {len(document.edges)} (metadata {meta.synapses_count}, "
            f"learnable {meta.learnable_synapses}, "
            f"ratio {meta.learnable_synapse_ratio:.4f})"
        ),
        f"spike_trace: {trace_text}",
        f"git_commit: {meta.git_commit if meta.git_commit else 'unknown'}",
        f"notes: {len(meta.notes)}",
    ]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: validate, summarise, import and re-emit graph files.

    Parameters
    ----------
    argv:
        Argument vector without the program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        ``0`` on success, ``1`` when the input file is not a valid document.
    """
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.io.export",
        description=(
            "Validate a BioIntegrator graph JSON, print a summary and optionally "
            "re-emit it in another schema version."
        ),
    )
    parser.add_argument("source", help="graph JSON file to read")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="write the re-emitted document to this path",
    )
    parser.add_argument(
        "--to-version",
        type=int,
        default=GRAPH_SCHEMA_VERSION,
        help=(
            "schema version to emit (default: %(default)s; "
            f"known: {sorted(SCHEMA_HISTORY)})"
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print the summary instead of emitting JSON to stdout",
    )
    parser.add_argument(
        "--from-v1",
        action="store_true",
        help=(
            "read the source as a V1 export_network_to_json file and migrate it "
            "to the current schema"
        ),
    )
    args = parser.parse_args(argv)

    try:
        if args.from_v1:
            document = _read_v1_document(args.source)
        else:
            document = read_document(args.source)
    except (SchemaError, OSError) as exc:
        _log.error("%s", exc)
        return 1

    if args.output is not None and args.to_version != GRAPH_SCHEMA_VERSION:
        _log.error(
            "cannot write schema version %d: this package writes version %d; "
            "the V1 coordinate format is produced by biointegrator.viz.adapter",
            args.to_version,
            GRAPH_SCHEMA_VERSION,
        )
        return 1

    if args.summary or args.output is None:
        for line in summary_lines(document):
            sys.stdout.write(line + "\n")
    if args.output is not None:
        write_document(document, args.output)
        sys.stdout.write(f"wrote {args.output}\n")
    return 0


def _read_v1_document(path: str | Path) -> GraphDocument:
    """Read a V1 model file and convert it to a schema-2 document.

    Parameters
    ----------
    path:
        V1 JSON file.

    Returns
    -------
    GraphDocument
        Converted document (see :func:`biointegrator.io.schema.from_v1_document`).

    Raises
    ------
    SchemaError
        If the file is not JSON or is not a V1 export.
    """
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{target}: invalid JSON: {exc}") from exc
    return from_v1_document(payload)


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
