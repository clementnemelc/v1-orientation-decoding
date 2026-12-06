"""Tests for the interchange layer (:mod:`biointegrator.io`) and the viewer adapter.

Covered here:

* the versioned graph schema: round-trip, validation failures and role/type mapping;
* file export: single documents, bundles with a spike trace, and the git-commit probe;
* the viewer adapter: legacy coordinate ids, edge-id collisions, the inverse import
  and the per-tick spike history the viewer animates;
* the two baselines implemented alongside: the hand-wired circuits (a V1
  regression) and the fixed-topology control.

The two hand-wired circuits are asserted against the *observed* behaviour, not
against an idealised one: the full adder's direct-path weights are drawn from the
network's generator (the published analysis does not state them), so the default
seed is reported exactly as it scores and a bounded seed search documents which
seeds reach 100%.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator

import pytest

from biointegrator import SCHEMA_VERSION, __version__
from biointegrator.baselines import available_baselines, get_baseline
from biointegrator.baselines.fixed_topology import (
    DEFAULT_WEIGHT_RANGE,
    build_fixed_topology,
)
from biointegrator.baselines.handwired import (
    V1_MULTIPLIER_MODEL,
    build_full_adder,
    build_half_adder,
    build_v1_multiplier,
    v1_multiplier_model_path,
)
from biointegrator.bench.tasks import (
    full_adder_task,
    half_adder_task,
    multiplier_task,
    parity_task,
    run_trial,
)
from biointegrator.core.network import Network
from biointegrator.core.neuron import Role
from biointegrator.core.params import SimParams
from biointegrator.io.export import (
    detect_git_commit,
    export_network,
    export_network_bundle,
    main as export_main,
    summary_lines,
)
from biointegrator.io.schema import (
    GRAPH_SCHEMA_VERSION,
    SCHEMA_HISTORY,
    GraphDocument,
    NodeRecord,
    SchemaError,
    build_document,
    from_v1_document,
    load_v1_network,
    network_from_document,
    parse_v1_coordinate_id,
    read_document,
    spike_trace_from_network,
    write_document,
)
from biointegrator.viz.adapter import (
    VIEWER_MODEL_NAME,
    VIEWER_SCHEMA_VERSION,
    from_viewer_dict,
    main as adapter_main,
    spike_trace_for_viewer,
    to_viewer_dict,
    write_viewer_json,
)

#: First tick count at which the hand-wired multiplier reproduces every product
#: bit (measured; see :func:`test_v1_multiplier_reaches_100_percent_from_11_ticks`).
MULTIPLIER_PERFECT_TICKS = 11

#: Prefix for every file these tests create, so scratch files in a shared
#: temporary directory cannot collide with anything else.
SCRATCH_PREFIX = "biointegrator_io_viz_"


def _full_adder_artifact_path() -> Path:
    """Path of the vendored V1 full-adder artifact (read-only input)."""
    return Path(__file__).resolve().parents[2] / "vendor" / "v1_models" / "evolution_model_full_adder.json"


def _multiplier_artifact_path() -> Path:
    """Path of the vendored V1 hand-wired multiplier (read-only input)."""
    return v1_multiplier_model_path()


# --------------------------------------------------------------------- fixtures
def _can_write(directory: Path) -> bool:
    """Return whether a probe file can be created (and removed) in ``directory``."""
    probe = directory / f"{SCRATCH_PREFIX}probe"
    try:
        probe.write_text("ok", encoding="utf-8")
    except OSError:
        return False
    try:
        probe.unlink()
    except OSError:  # pragma: no cover - a sandbox that allows writes but not deletes
        pass
    return True


def _scratch_directory() -> Path:
    """Return a directory this test process may write files into.

    A fresh subdirectory of the system temporary area is used when the process is
    allowed to create one.  Under a restrictive file sandbox (for example the DSH
    sandbox this suite is developed in) creating a directory succeeds while
    writing inside that new directory is refused, so the temporary directory
    itself is used instead; every file written by these tests is therefore named
    with :data:`SCRATCH_PREFIX`, except the fixed names of an export bundle.

    Returns
    -------
    pathlib.Path
        A writable directory.
    """
    fresh = Path(tempfile.mkdtemp(prefix=SCRATCH_PREFIX))
    if _can_write(fresh):
        return fresh
    shutil.rmtree(fresh, ignore_errors=True)
    return Path(tempfile.gettempdir())


@pytest.fixture(scope="module")
def scratch() -> Iterator[Path]:
    """Module-scoped writable scratch directory for the file-based tests."""
    directory = _scratch_directory()
    yield directory
    if directory != Path(tempfile.gettempdir()):
        shutil.rmtree(directory, ignore_errors=True)


def _small_network(seed: int = 3, *, record_spikes: bool = False) -> Network:
    """Build a 5-neuron, 5-synapse network with one hand-wired synapse.

    Layout: 2 inputs (depth 0) -> 1 inhibitory hidden unit (depth 1) -> 2 outputs
    (depth 2), so neuron ids run ``Input_0, Input_1, Hid_0, Output_0, Output_1``.
    ``Input_1 -> Output_0`` is ``plastic=False``, so exactly 4 of the 5 synapses
    are learnable (ratio ``0.8``).
    """
    network = Network(
        params=SimParams(record_spikes=record_spikes), seed=seed, name="small_net"
    )
    inputs = network.add_neurons(2, 0, Role.INPUT, label_prefix="Input", threshold=0.5)
    hidden = network.add_neuron(
        1, Role.HIDDEN, label="Hid_0", excitatory=False, threshold=0.8
    )
    outputs = network.add_neurons(2, 2, Role.OUTPUT, label_prefix="Output", threshold=0.5)
    network.connect(inputs[0], outputs[0], 0.5, delay=2)
    network.connect(inputs[1], outputs[0], 0.25, delay=2, plastic=False)
    network.connect(inputs[0], hidden, 0.4, delay=1)
    network.connect(hidden, outputs[0], 2.0, delay=1)
    network.connect(outputs[0], outputs[1], 0.75, delay=3)
    return network


# ------------------------------------------------------------------ schema tests
def test_schema_round_trip_preserves_every_field() -> None:
    """``GraphDocument.to_dict`` / ``from_dict`` round-trip, metadata included."""
    network = _small_network(seed=11)
    document = build_document(network, git_commit="0" * 40, notes=("unit test",))

    payload = document.to_dict()
    assert json.loads(json.dumps(payload)) == payload  # JSON-serialisable
    restored = GraphDocument.from_dict(payload)
    assert restored.to_dict() == payload

    metadata = restored.metadata
    assert metadata.schema_version == GRAPH_SCHEMA_VERSION == SCHEMA_VERSION == 2
    assert metadata.package_version == __version__
    assert metadata.name == "small_net"
    assert metadata.seed == 11
    assert metadata.created_utc.endswith("Z")
    assert metadata.git_commit == "0" * 40
    assert metadata.notes == ("unit test",)
    assert metadata.nodes_count == len(restored.nodes) == 5
    assert metadata.synapses_count == len(restored.edges) == 5
    assert metadata.layers_count == 3
    assert metadata.learnable_synapses == 4
    assert metadata.learnable_synapse_ratio == pytest.approx(0.8)
    assert sorted(metadata.params) == ["neuron", "sim", "synapse"]
    assert metadata.params["neuron"]["threshold"] == pytest.approx(0.5)

    records = {node.id: node for node in restored.nodes}
    assert records[0].label == "Input_0"
    assert records[0].role == "input" and records[0].type == "input"
    assert records[2].label == "Hid_0"
    assert records[3].label == "Output_0"
    assert records[2].excitatory is False
    assert records[2].threshold == pytest.approx(0.8)
    assert records[2].type == "hidden"
    hand_wired = next(edge for edge in restored.edges if not edge.plastic)
    assert hand_wired.learnable is False
    assert hand_wired.origin == "handwired"
    assert hand_wired.delay == 2
    assert hand_wired.weight == pytest.approx(0.25)


def test_schema_history_documents_every_version() -> None:
    """The schema history names both the V1 viewer format and the V2 schema."""
    assert set(SCHEMA_HISTORY) == {1, 2}
    assert "coordinate" in SCHEMA_HISTORY[1].lower()
    assert "plasticity" in SCHEMA_HISTORY[2].lower()


def test_schema_rejects_wrong_version_duplicate_ids_and_unknown_endpoints() -> None:
    """Structural validation failures raise a precise :class:`SchemaError`."""
    payload = build_document(_small_network()).to_dict()

    wrong_version = json.loads(json.dumps(payload))
    wrong_version["metadata"]["schema_version"] = 1
    with pytest.raises(SchemaError, match="schema_version"):
        GraphDocument.from_dict(wrong_version)

    duplicate = json.loads(json.dumps(payload))
    duplicate["nodes"].append(dict(duplicate["nodes"][0]))
    with pytest.raises(SchemaError, match="duplicate node id"):
        GraphDocument.from_dict(duplicate)

    dangling = json.loads(json.dumps(payload))
    dangling["edges"][0]["target"] = 99
    with pytest.raises(SchemaError, match="edges\\[0\\]\\.target 99"):
        GraphDocument.from_dict(dangling)

    unknown_node_key = json.loads(json.dumps(payload))
    unknown_node_key["nodes"][0]["colour"] = "red"
    with pytest.raises(SchemaError, match="unknown key"):
        GraphDocument.from_dict(unknown_node_key)


def test_schema_rejects_missing_required_keys() -> None:
    """A missing key is reported by name and location."""
    payload = build_document(_small_network()).to_dict()

    no_threshold = json.loads(json.dumps(payload))
    del no_threshold["nodes"][1]["threshold"]
    with pytest.raises(SchemaError, match="nodes\\[1\\]: missing required key.*threshold"):
        GraphDocument.from_dict(no_threshold)

    no_seed = json.loads(json.dumps(payload))
    del no_seed["metadata"]["seed"]
    with pytest.raises(SchemaError, match="metadata.*missing required key.*seed"):
        GraphDocument.from_dict(no_seed)

    no_nodes = json.loads(json.dumps(payload))
    del no_nodes["nodes"]
    with pytest.raises(SchemaError, match="missing required key.*nodes"):
        GraphDocument.from_dict(no_nodes)

    no_document_root = {key: value for key, value in payload.items() if key != "edges"}
    with pytest.raises(SchemaError, match="edges"):
        GraphDocument.from_dict(no_document_root)


def test_build_document_role_type_and_per_depth_index() -> None:
    """Role strings, viewer types and indexes follow the documented vocabulary."""
    network = _small_network()
    network.add_neuron(1, Role.READOUT, label="Readout_0")
    document = build_document(network)

    by_depth: dict[int, list[NodeRecord]] = {}
    for node in document.nodes:
        by_depth.setdefault(node.depth, []).append(node)
    assert [node.index for node in by_depth[0]] == [0, 1]
    assert [node.index for node in by_depth[1]] == [0, 1]
    assert [node.index for node in by_depth[2]] == [0, 1]
    assert [node.id for node in by_depth[2]] == [3, 4]

    types = {node.label: node.type for node in document.nodes}
    assert types["Input_0"] == "input"
    assert types["Hid_0"] == "hidden"
    assert types["Output_1"] == "output"
    # Role.READOUT has no viewer counterpart and is reported as "hidden".
    assert types["Readout_0"] == "hidden"
    roles = {node.label: node.role for node in document.nodes}
    assert roles["Readout_0"] == "readout"
    assert sorted(set(roles.values())) == ["hidden", "input", "output", "readout"]
    assert document.metadata.layers_count == 3


def test_frozen_synapse_and_neuron_are_reported() -> None:
    """Freeze flags survive the export, which is what makes freezing auditable."""
    network = _small_network()
    synapse_id = min(network.synapses)
    network.freeze_ids(neuron_ids=[2], synapse_ids=[synapse_id])
    document = build_document(network)

    assert next(node for node in document.nodes if node.id == 2).frozen is True
    frozen_edge = next(edge for edge in document.edges if edge.id == synapse_id)
    assert frozen_edge.frozen is True
    assert frozen_edge.learnable is False
    assert document.metadata.learnable_synapses == 3


# ------------------------------------------------------------------ export tests
def test_export_network_writes_a_file_that_reads_back_identically(scratch: Path) -> None:
    """``export_network`` -> ``read_document`` is lossless, and the file is JSON."""
    network = _small_network()
    target = scratch / f"{SCRATCH_PREFIX}exported.json"
    written = export_network(network, target, notes=("exported",))

    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "\n  " in text  # indent=2
    read_back = read_document(target)
    assert read_back.to_dict() == written.to_dict()
    assert read_back.metadata.notes == ("exported",)

    lines = summary_lines(read_back)
    assert len(lines) == 9
    assert lines[0] == "name: small_net"
    assert lines[1].startswith(f"schema_version: {GRAPH_SCHEMA_VERSION}")
    assert any(line.startswith("synapses: 5") for line in lines)


def test_read_document_rejects_malformed_json(scratch: Path) -> None:
    """A file that is not JSON fails as a :class:`SchemaError`, not a crash."""
    broken = scratch / f"{SCRATCH_PREFIX}broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SchemaError, match="invalid JSON"):
        read_document(broken)


def test_export_network_bundle_records_the_spike_trace(scratch: Path) -> None:
    """A bundle contains ``graph.json`` plus ``spike_trace.json`` when traced."""
    network = _small_network(record_spikes=True)
    network.inject([1, 0])
    for _ in range(4):
        network.step()
    assert len(network.spike_history) == 4

    written = export_network_bundle(network, scratch, name="bundle_demo", spike_trace=True)
    assert sorted(written) == ["graph", "spike_trace"]
    graph_path = Path(written["graph"])
    trace_path = Path(written["spike_trace"])
    assert graph_path.exists() and trace_path.exists()

    document = read_document(graph_path)
    assert document.metadata.name == "bundle_demo"
    assert document.metadata.seed == network.seed
    assert document.spike_trace is not None
    assert json.loads(trace_path.read_text(encoding="utf-8")) == document.spike_trace

    trace = spike_trace_from_network(network)
    assert trace is not None
    assert trace["ticks"] == 4
    assert trace["spikes"]["0"] == [1]  # Input_0 was injected and fired on tick 1
    assert list(trace["spikes"]) == sorted(trace["spikes"], key=int)

    untraced = export_network_bundle(_small_network(), scratch, spike_trace=True)
    assert sorted(untraced) == ["graph"]  # an empty history writes no trace file
    assert read_document(untraced["graph"]).spike_trace is None


def test_write_document_and_spike_trace_are_deterministic(scratch: Path) -> None:
    """Two exports of the same network differ only in their timestamp."""
    network = _small_network(record_spikes=True)
    network.inject([0, 1])
    network.step()
    first = build_document(network, spike_trace=True)
    second = build_document(network, spike_trace=True)
    first_dict, second_dict = first.to_dict(), second.to_dict()
    assert first_dict["nodes"] == second_dict["nodes"]
    assert first_dict["edges"] == second_dict["edges"]
    assert first_dict["spike_trace"] == second_dict["spike_trace"]

    path = write_document(first, scratch / f"{SCRATCH_PREFIX}determinism.json")
    assert read_document(path).to_dict() == first_dict


def test_detect_git_commit_returns_none_or_a_sha(scratch: Path) -> None:
    """The commit probe never raises and only ever returns a 40-char sha."""
    detected = detect_git_commit()
    assert detected is None or re.fullmatch(r"[0-9a-f]{40}", detected)
    assert detect_git_commit(scratch) is None  # no repository above the temp area
    assert detect_git_commit(scratch / "does_not_exist") is None


def test_cli_validates_summarises_and_re_emits(scratch: Path, capsys: Any) -> None:
    """The ``biointegrator.io.export`` CLI summarises, re-emits and reports errors."""
    source = scratch / f"{SCRATCH_PREFIX}cli_source.json"
    write_document(build_document(_small_network()), source)

    assert export_main([str(source)]) == 0
    captured = capsys.readouterr().out
    assert "name: small_net" in captured
    assert f"schema_version: {GRAPH_SCHEMA_VERSION}" in captured

    output = scratch / f"{SCRATCH_PREFIX}cli_output.json"
    assert export_main([str(source), "-o", str(output), "--summary"]) == 0
    assert output.exists()
    assert read_document(output).to_dict()["nodes"] == read_document(source).to_dict()["nodes"]

    assert export_main([str(source), "--to-version", "1", "-o", str(output)]) == 1
    assert export_main([str(scratch / "missing.json")]) == 1


def test_cli_imports_a_v1_file(scratch: Path, capsys: Any) -> None:
    """``--from-v1`` migrates a V1 model file into the current schema."""
    v1_document = {
        "metadata": {"name": "SNN_Coordinate_Model", "layers_count": 2, "nodes_count": 2,
                     "synapses_count": 1},
        "nodes": [
            {"id": "L0_0", "label": "Input_0", "layer": 0, "index": 0, "type": "input",
             "excitatory": True, "threshold": 0.5},
            {"id": "L1_0", "label": "Output_0", "layer": 1, "index": 0, "type": "output",
             "excitatory": True, "threshold": 0.5},
        ],
        "edges": [
            {"id": "e_L0_0_to_L1_0", "source": "L0_0", "target": "L1_0", "weight": 0.75,
             "delay": 0, "sign": 1},
        ],
    }
    legacy = scratch / f"{SCRATCH_PREFIX}legacy_v1.json"
    legacy.write_text(json.dumps(v1_document), encoding="utf-8")
    migrated = scratch / f"{SCRATCH_PREFIX}migrated.json"

    assert export_main([str(legacy), "--from-v1", "--summary"]) == 0
    assert "name: SNN_Coordinate_Model" in capsys.readouterr().out

    assert export_main([str(legacy), "--from-v1", "-o", str(migrated)]) == 0
    document = read_document(migrated)
    assert document.metadata.schema_version == GRAPH_SCHEMA_VERSION
    assert len(document.nodes) == 2 and len(document.edges) == 1
    assert document.edges[0].delay == 1  # V1 delay 0 normalised
    assert document.nodes[0].v1_id == "L0_0"

    assert export_main([str(legacy)]) == 1  # read as schema 2: correctly refused


# ---------------------------------------------------------------- adapter tests
def test_to_viewer_dict_emits_the_legacy_shape() -> None:
    """The viewer dictionary keeps V1's ids, keys, vocabulary and metadata."""
    document = build_document(_small_network())
    viewer = to_viewer_dict(document)

    assert list(viewer) == ["metadata", "nodes", "edges"]
    metadata = viewer["metadata"]
    assert metadata["name"] == VIEWER_MODEL_NAME == "SNN_Coordinate_Model"
    assert metadata["layers_count"] == 3
    assert metadata["nodes_count"] == 5
    assert metadata["synapses_count"] == 5
    assert metadata["schema_version"] == VIEWER_SCHEMA_VERSION == 1
    assert metadata["source_schema_version"] == GRAPH_SCHEMA_VERSION

    assert [node["id"] for node in viewer["nodes"]] == [
        "L0_0",
        "L0_1",
        "L1_0",
        "L2_0",
        "L2_1",
    ]
    first = viewer["nodes"][0]
    assert list(first) == ["id", "label", "layer", "index", "type", "excitatory", "threshold"]
    assert first["layer"] == 0 and first["index"] == 0 and first["type"] == "input"
    assert viewer["nodes"][2]["excitatory"] is False

    edge = viewer["edges"][0]
    assert edge["id"] == "e_L0_0_to_L2_0"
    assert edge["source"] == "L0_0" and edge["target"] == "L2_0"
    assert edge["weight"] == pytest.approx(0.5)
    assert edge["delay"] == 2 and edge["sign"] == 1


def test_to_viewer_dict_disambiguates_parallel_edges() -> None:
    """Two synapses on the same pair get distinct edge ids."""
    network = Network(seed=1, name="parallel")
    inputs = network.add_neurons(1, 0, Role.INPUT, label_prefix="Input")
    outputs = network.add_neurons(1, 2, Role.OUTPUT, label_prefix="Output")
    network.connect(inputs[0], outputs[0], 0.5, delay=1)
    network.connect(inputs[0], outputs[0], 0.25, delay=2, allow_duplicate=True)

    viewer = to_viewer_dict(network)
    ids = [edge["id"] for edge in viewer["edges"]]
    assert len(set(ids)) == 2
    assert ids[0] == "e_L0_0_to_L2_0"
    assert ids[1].startswith("e_L0_0_to_L2_0_")
    assert viewer["metadata"]["synapses_count"] == 2


def test_from_viewer_dict_round_trips_nodes_edges_and_weights() -> None:
    """A viewer file can be re-imported with identical counts and weights."""
    document = build_document(_small_network())
    viewer = to_viewer_dict(document)
    restored = from_viewer_dict(viewer)
    again = to_viewer_dict(restored)

    assert len(restored.nodes) == len(document.nodes)
    assert len(restored.edges) == len(document.edges)
    assert [edge.weight for edge in restored.edges] == [
        edge.weight for edge in document.edges
    ]
    assert [edge.delay for edge in restored.edges] == [
        edge.delay for edge in document.edges
    ]
    assert [node.label for node in restored.nodes] == [
        node.label for node in document.nodes
    ]
    assert again["nodes"] == viewer["nodes"]
    assert again["edges"] == viewer["edges"]

    # A viewer file carries no plasticity provenance: imports are hand-wired.
    assert all(edge.plastic is False for edge in restored.edges)
    assert all(edge.origin == "handwired" for edge in restored.edges)
    assert restored.metadata.learnable_synapse_ratio == 0.0
    assert restored.metadata.seed is None
    assert restored.metadata.params == {}
    assert restored.metadata.schema_version == GRAPH_SCHEMA_VERSION


def test_from_viewer_dict_rejects_incomplete_documents() -> None:
    """Information a viewer file cannot supply is refused with a clear message."""
    with pytest.raises(SchemaError, match="missing required key.*edges"):
        from_viewer_dict({"metadata": {}, "nodes": []})

    with pytest.raises(SchemaError, match="nodes\\[0\\]: missing required key"):
        from_viewer_dict(
            {
                "metadata": {"name": VIEWER_MODEL_NAME},
                "nodes": [{"id": "L0_0"}],
                "edges": [],
            }
        )

    with pytest.raises(SchemaError, match="unknown node type"):
        from_viewer_dict(
            {
                "nodes": [
                    {
                        "id": "L0_0",
                        "label": "Input_0",
                        "layer": 0,
                        "index": 0,
                        "type": "sensor",
                        "excitatory": True,
                        "threshold": 0.5,
                    }
                ],
                "edges": [],
            }
        )

    with pytest.raises(SchemaError, match="is not a declared node id"):
        from_viewer_dict(
            {
                "nodes": [
                    {
                        "id": "L0_0",
                        "label": "Input_0",
                        "layer": 0,
                        "index": 0,
                        "type": "input",
                        "excitatory": True,
                        "threshold": 0.5,
                    }
                ],
                "edges": [
                    {
                        "id": "e_L0_0_to_L1_0",
                        "source": "L0_0",
                        "target": "L1_0",
                        "weight": 0.5,
                        "delay": 1,
                        "sign": 1,
                    }
                ],
            }
        )


@pytest.mark.skipif(
    not _full_adder_artifact_path().exists(),
    reason="the vendored V1 model file is not present in this checkout",
)
def test_real_v1_model_file_imports_and_rebuilds_as_a_runnable_network() -> None:
    """A file written by V1's exporter still loads and replays as a V2 network.

    The vendored full-adder artifact is imported through the interchange reader,
    rebuilt with :func:`network_from_document`, and scored: the V1 artifact's own
    circuit must reach 8/8 in V2, which is the "manual wiring is reproducible"
    requirement applied to real V1 output rather than a hand-written stand-in.
    """
    raw = json.loads(_full_adder_artifact_path().read_text(encoding="utf-8"))
    assert raw["metadata"]["name"] == VIEWER_MODEL_NAME
    imported = from_v1_document(raw)

    assert imported.metadata.schema_version == GRAPH_SCHEMA_VERSION
    assert len(imported.nodes) == 7
    assert len(imported.edges) == 14
    assert {edge.delay for edge in imported.edges} == {1, 2}
    assert sum(1 for edge in imported.edges if edge.delay == 2) == 6  # direct path
    assert {node.label for node in imported.nodes} == {
        "Input_0",
        "Input_1",
        "Input_2",
        "Hid_Sum_Exc_0",
        "Hid_Sum_Inh_1",
        "Output_0",
        "Output_1",
    }
    assert all(edge.plastic is False for edge in imported.edges)
    assert {node.v1_id for node in imported.nodes} == {f"L{d}_{i}" for d, i in (
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1),
    )}

    # The viewer adapter is the same reader: it must agree node for node.
    assert from_viewer_dict(raw).to_dict() == imported.to_dict()

    rebuilt = network_from_document(imported)
    assert rebuilt.n_neurons == 7
    assert rebuilt.n_synapses == 14
    assert rebuilt.learnable_synapse_ratio == 0.0
    evaluation = full_adder_task().evaluate(rebuilt)
    assert evaluation.per_bit_accuracy == {0: 1.0, 1: 1.0}
    assert evaluation.case_accuracy == 1.0


def test_from_v1_document_normalises_delay_zero_and_keeps_v1_ids() -> None:
    """The two documented V1 quirks are handled: delay 0 and string ids."""
    v1_document = {
        "metadata": {"name": "SNN_Coordinate_Model", "layers_count": 2, "nodes_count": 3,
                     "synapses_count": 2},
        "nodes": [
            {"id": "L0_0", "label": "Input_0", "layer": 0, "index": 0, "type": "input",
             "excitatory": True, "threshold": 0.5},
            {"id": "L0_1", "label": "Input_1", "layer": 0, "index": 1, "type": "input",
             "excitatory": True, "threshold": 0.5},
            {"id": "L1_0", "label": "Output_0", "layer": 1, "index": 0, "type": "output",
             "excitatory": True, "threshold": 0.5},
        ],
        "edges": [
            {"id": "e_L0_0_to_L1_0", "source": "L0_0", "target": "L1_0", "weight": 1.25,
             "delay": 0, "sign": 1},
            {"id": "e_L0_1_to_L1_0", "source": "L0_1", "target": "L1_0", "weight": 0.5,
             "delay": 2, "sign": -1},
        ],
    }
    document = from_v1_document(v1_document)

    assert document.metadata.schema_version == GRAPH_SCHEMA_VERSION
    assert document.metadata.name == VIEWER_MODEL_NAME
    assert [node.id for node in document.nodes] == [0, 1, 2]  # free integer ids
    assert [node.v1_id for node in document.nodes] == ["L0_0", "L0_1", "L1_0"]
    assert [node.role for node in document.nodes] == ["input", "input", "output"]
    assert NodeRecord.from_dict(document.nodes[0].to_dict()).v1_id == "L0_0"

    # delay 0 behaved as delay 1 in V1's engine and is normalised, with a note.
    assert [edge.delay for edge in document.edges] == [1, 2]
    assert any("delay 0" in note for note in document.metadata.notes)
    assert document.edges[1].sign == -1
    assert document.edges[0].weight == pytest.approx(1.25)
    assert all(edge.plastic is False and edge.learnable is False for edge in document.edges)
    assert document.metadata.learnable_synapse_ratio == 0.0
    assert document.metadata.seed is None
    assert document.metadata.params == {}

    # The converted document is schema-2 valid and round-trips.
    assert GraphDocument.from_dict(document.to_dict()).to_dict() == document.to_dict()

    rebuilt = network_from_document(document)
    assert rebuilt.n_neurons == 3 and rebuilt.n_synapses == 2
    assert [n.label for n in rebuilt.input_neurons()] == ["Input_0", "Input_1"]
    assert [n.label for n in rebuilt.output_neurons()] == ["Output_0"]


def test_parse_v1_coordinate_id_and_import_validation() -> None:
    """Coordinate ids parse, and malformed V1 documents are refused with detail."""
    assert parse_v1_coordinate_id("L0_3") == (0, 3)
    assert parse_v1_coordinate_id("L12_7") == (12, 7)
    with pytest.raises(SchemaError, match="malformed V1 coordinate id"):
        parse_v1_coordinate_id("n0")

    with pytest.raises(SchemaError, match="missing required key.*edges"):
        from_v1_document({"metadata": {}, "nodes": []})

    inconsistent = {
        "nodes": [
            {"id": "L0_5", "label": "Input_0", "layer": 0, "index": 0, "type": "input",
             "excitatory": True, "threshold": 0.5},
        ],
        "edges": [],
    }
    with pytest.raises(SchemaError, match="declares layer/index 0/5"):
        from_v1_document(inconsistent)


def test_load_v1_network_reads_a_file_and_honours_unit_order(scratch: Path) -> None:
    """``load_v1_network`` reads V1 JSON and can present units in a given order."""
    v1_document = {
        "metadata": {"name": "SNN_Coordinate_Model"},
        "nodes": [
            {"id": "L0_0", "label": "InA", "layer": 0, "index": 0, "type": "input",
             "excitatory": True, "threshold": 0.5},
            {"id": "L0_1", "label": "InB", "layer": 0, "index": 1, "type": "input",
             "excitatory": True, "threshold": 0.5},
            {"id": "L1_0", "label": "Out0", "layer": 1, "index": 0, "type": "output",
             "excitatory": True, "threshold": 0.5},
            {"id": "L1_1", "label": "Out1", "layer": 1, "index": 1, "type": "output",
             "excitatory": True, "threshold": 0.5},
        ],
        "edges": [
            {"id": "e1", "source": "L0_0", "target": "L1_0", "weight": 0.6, "delay": 1,
             "sign": 1},
            {"id": "e2", "source": "L0_1", "target": "L1_1", "weight": 0.6, "delay": 1,
             "sign": 1},
            {"id": "e3", "source": "L0_0", "target": "L1_1", "weight": 0.3, "delay": 2,
             "sign": -1},
        ],
    }
    path = scratch / f"{SCRATCH_PREFIX}v1_model.json"
    path.write_text(json.dumps(v1_document), encoding="utf-8")

    network = load_v1_network(path, seed=5)
    assert network.n_neurons == 4 and network.n_synapses == 3
    assert [n.label for n in network.input_neurons()] == ["InA", "InB"]
    assert [n.label for n in network.output_neurons()] == ["Out0", "Out1"]
    assert network.learnable_synapse_ratio == 0.0
    # The wiring survives the reordering: InA drives Out0, InB drives Out1.
    weights = {
        (network.neurons[s.pre].label, network.neurons[s.post].label): (s.weight, s.delay)
        for s in network.synapses.values()
    }
    assert weights == {
        ("InA", "Out0"): (pytest.approx(0.6), 1),
        ("InB", "Out1"): (pytest.approx(0.6), 1),
        ("InA", "Out1"): (pytest.approx(0.3), 2),
    }

    reordered = load_v1_network(
        path, output_label_order=["Out1", "Out0"], input_label_order=["InB", "InA"]
    )
    assert [n.label for n in reordered.input_neurons()] == ["InB", "InA"]
    assert [n.label for n in reordered.output_neurons()] == ["Out1", "Out0"]
    reordered_weights = {
        (reordered.neurons[s.pre].label, reordered.neurons[s.post].label): (s.weight, s.delay)
        for s in reordered.synapses.values()
    }
    assert reordered_weights == weights  # only presentation order changed

    with pytest.raises(ValueError, match="is not a node of this document"):
        load_v1_network(path, input_label_order=["Nope", "InB"])
    with pytest.raises(ValueError, match="expected"):
        load_v1_network(path, input_label_order=["InA", "Out0"])

    with pytest.raises(ValueError, match="delay line is 1 ticks"):
        load_v1_network(path, buffer_size=1)

    with pytest.raises(SchemaError, match="invalid JSON"):
        broken = scratch / f"{SCRATCH_PREFIX}v1_broken.json"
        broken.write_text("{not json", encoding="utf-8")
        load_v1_network(broken)


def test_v1_multiplier_loads_with_task_bit_order() -> None:
    """The vendored multiplier loads as a hand-wired network in task bit order."""
    if not _multiplier_artifact_path().is_file():
        pytest.skip("the vendored hand-wired multiplier is not present in this checkout")

    network = build_v1_multiplier()
    assert network.n_neurons == 108
    assert network.n_synapses == 223
    assert network.n_layers == 11
    assert network.learnable_synapse_ratio == 0.0
    assert all(not s.plastic for s in network.synapses.values())
    assert all(not s.frozen for s in network.synapses.values())
    assert {n.role for n in network.neurons.values()} == {Role.INPUT, Role.HIDDEN, Role.OUTPUT}
    assert len(network.input_neurons()) == 8
    assert len(network.output_neurons()) == 8

    delays: dict[int, int] = {}
    for synapse in network.synapses.values():
        delays[synapse.delay] = delays.get(synapse.delay, 0) + 1
    assert delays == {1: 160, 2: 56, 4: 7}

    # V1's verified script (`test_multiplier_accuracy.py`) maps operand bits
    # LSB-first onto ['d','c','b','a'] / ['D','C','B','A'] and product bit 0 onto
    # OutL10_7, so both the input and the output order are reversals.
    assert [n.label for n in network.input_neurons()] == ["d", "c", "b", "a", "D", "C", "B", "A"]
    assert [n.label for n in network.output_neurons()] == [
        "OutL10_7", "OutL10_6", "OutL10_5", "OutL10_4",
        "OutL10_3", "OutL10_2", "OutL10_1", "OutL10_0",
    ]

    plastic = build_v1_multiplier(plastic=True)
    assert plastic.learnable_synapse_ratio == 1.0


def test_v1_multiplier_reaches_100_percent_from_11_ticks() -> None:
    """The measured tick threshold: poor at the task default, exact from 11 ticks.

    ``ticks=8`` (the task default) is what a default sweep would report; the
    circuit needs 11 ticks for the deep (11-layer, delay-4) paths to settle.
    """
    if not _multiplier_artifact_path().is_file():
        pytest.skip("the vendored hand-wired multiplier is not present in this checkout")

    task = multiplier_task(4, with_reference=False, with_intermediate_targets=False)
    network = build_v1_multiplier()

    short = task.evaluate(network, ticks=8)
    assert short.accuracy == pytest.approx(0.6689, abs=1e-4)
    assert short.case_accuracy == pytest.approx(0.1211, abs=1e-4)
    assert short.accuracy_worst_bit == pytest.approx(0.5312, abs=1e-4)

    below = task.evaluate(network, ticks=MULTIPLIER_PERFECT_TICKS - 1)
    assert below.accuracy < 1.0

    perfect = task.evaluate(network, ticks=MULTIPLIER_PERFECT_TICKS)
    assert perfect.accuracy == 1.0
    assert perfect.case_accuracy == 1.0
    assert perfect.accuracy_worst_bit == 1.0
    assert perfect.n_patterns == 256


def test_v1_multiplier_bit_order_is_verified_not_assumed() -> None:
    """Storing-order (identity) mapping does NOT reproduce the product.

    This is the evidence that the reversal documented in
    :func:`biointegrator.baselines.handwired.build_v1_multiplier` is the real V1
    convention rather than a guess: the same network with the file's own order
    scores well below 100%.
    """
    if not _multiplier_artifact_path().is_file():
        pytest.skip("the vendored hand-wired multiplier is not present in this checkout")

    document = from_v1_document(json.loads(_multiplier_artifact_path().read_text(encoding="utf-8")))
    file_order_inputs = [node.v1_id for node in document.nodes if node.role == "input"]
    file_order_outputs = [node.v1_id for node in document.nodes if node.role == "output"]
    identity = build_v1_multiplier(
        input_label_order=file_order_inputs,
        output_label_order=file_order_outputs,
    )
    task = multiplier_task(4, with_reference=False, with_intermediate_targets=False)
    evaluation = task.evaluate(identity, ticks=12)
    assert evaluation.accuracy < 1.0
    assert evaluation.case_accuracy < 0.5


def test_handwired_baseline_scores_the_v1_multiplier() -> None:
    """``HandwiredBaseline.run`` loads the vendored model for ``multiplier*`` tasks."""
    if not _multiplier_artifact_path().is_file():
        pytest.skip("the vendored hand-wired multiplier is not present in this checkout")

    task = multiplier_task(4, with_reference=False, with_intermediate_targets=False)
    result = get_baseline("handwired").run(
        task, seed=0, ticks=MULTIPLIER_PERFECT_TICKS
    )
    assert result.task == "multiplier4x4"
    assert result.epochs == 0
    assert result.accuracy == 1.0
    assert len(result.accuracy_per_bit) == 8
    assert result.accuracy_per_bit == dict.fromkeys(range(8), 1.0)
    assert result.learnable_synapse_ratio == 0.0
    assert result.extra["solved_by"] == "handwired"
    assert result.extra["v1_model"] == str(V1_MULTIPLIER_MODEL)
    assert result.extra["model_file_present"] is True
    assert result.network.n_synapses == 223

    # With the task's own default tick budget (8) the same circuit is far from
    # perfect: that is what a default sweep reports, and it is not hidden.
    default_ticks = get_baseline("handwired").run(task, seed=0)
    assert default_ticks.accuracy == pytest.approx(0.6689, abs=1e-4)
    assert default_ticks.extra["case_accuracy"] == pytest.approx(0.1211, abs=1e-4)
    assert default_ticks.accuracy < 1.0


def test_write_viewer_json_and_cli_conversion(scratch: Path) -> None:
    """The viewer file API and both CLI directions work on a real document."""
    network = _small_network(record_spikes=True)
    network.inject([1, 0])
    for _ in range(3):
        network.step()
    document = build_document(network, spike_trace=True)

    source = scratch / f"{SCRATCH_PREFIX}schema.json"
    viewer_path = scratch / f"{SCRATCH_PREFIX}viewer.json"
    round_tripped = scratch / f"{SCRATCH_PREFIX}roundtrip.json"
    write_document(document, source)
    write_viewer_json(document, viewer_path)
    assert json.loads(viewer_path.read_text(encoding="utf-8")) == to_viewer_dict(document)

    assert adapter_main([str(source), "-o", str(viewer_path)]) == 0
    assert (
        adapter_main(
            [str(viewer_path), "--direction", "to-schema", "-o", str(round_tripped)]
        )
        == 0
    )
    restored = read_document(round_tripped)
    assert len(restored.nodes) == len(document.nodes)
    assert len(restored.edges) == len(document.edges)
    assert all(edge.plastic is False for edge in restored.edges)

    with_spikes = scratch / f"{SCRATCH_PREFIX}viewer_spikes.json"
    assert adapter_main([str(source), "-o", str(with_spikes), "--spikes"]) == 0
    payload = json.loads(with_spikes.read_text(encoding="utf-8"))
    assert payload["spike_trace"]["ticks"] == 3
    assert len(payload["spike_trace"]["history"]) == 3
    assert payload["spike_trace"]["history"][0]["Input_0"] == 1

    assert adapter_main([str(scratch / "missing.json")]) == 1


def test_spike_trace_for_viewer_shape_and_duplicate_labels() -> None:
    """The viewer history is per-tick and label-keyed; labels must be unique."""
    network = _small_network(record_spikes=True)
    network.inject([1, 0])
    for _ in range(4):
        network.step()

    document = build_document(network, spike_trace=True)
    viewer_trace = spike_trace_for_viewer(document)
    assert viewer_trace is not None
    assert viewer_trace["ticks"] == 4
    history = viewer_trace["history"]
    assert len(history) == 4
    labels = [node.label for node in document.nodes]
    assert all(list(frame) == labels for frame in history)
    assert all(set(frame.values()) <= {0, 1} for frame in history)
    assert history[0]["Input_0"] == 1
    assert history[0]["Input_1"] == 0
    assert sum(sum(frame.values()) for frame in history) >= 1

    assert spike_trace_for_viewer(build_document(_small_network())) is None

    duplicated = _small_network(record_spikes=True)
    duplicated.inject([1, 0])
    for _ in range(2):
        duplicated.step()
    duplicated.neurons[3].label = "Input_0"
    duplicated_document = build_document(duplicated, spike_trace=True)
    with pytest.raises(SchemaError, match="unique node labels"):
        spike_trace_for_viewer(duplicated_document)


# --------------------------------------------------------------- baseline tests
def test_registry_contains_both_concrete_baselines() -> None:
    """Importing the package registers the hand-wired and fixed-topology runs."""
    registered = available_baselines()
    assert "handwired" in registered
    assert "fixed_topology" in registered
    assert get_baseline("handwired").requires_learning is False
    assert get_baseline("fixed_topology").requires_learning is True


def _base_network_with_spikes(network: Network) -> Network:
    """Return ``network`` with per-tick spike recording switched on."""
    network.params = SimParams(record_spikes=True)
    return network


def _first_spike_tick(network: Network, task: Any, pattern_index: int) -> dict[int, int | None]:
    """Run one trial and return, per output neuron, the first tick it spiked on.

    Requires ``network.params.record_spikes``; the trial resets the network (and
    therefore the spike history) before injecting.
    """
    run_trial(network, task, pattern_index)
    first: dict[int, int | None] = {neuron.id: None for neuron in network.output_neurons()}
    for offset, snapshot in enumerate(network.spike_history):
        for neuron_id in first:
            if first[neuron_id] is None and snapshot.get(neuron_id, 0.0) > 0.0:
                first[neuron_id] = offset + 1
    return first


def test_build_half_adder_solves_both_bits() -> None:
    """The V1 manual half-adder wiring reaches 100% in V2, both bits from tick 3."""
    network = build_half_adder(seed=0)
    assert network.n_neurons == 5
    assert network.n_synapses == 7
    assert network.n_layers == 3
    assert network.learnable_synapse_ratio == 0.0

    task = half_adder_task()
    evaluation = task.evaluate(network)
    assert evaluation.per_bit_accuracy == {0: 1.0, 1: 1.0}
    assert evaluation.case_accuracy == 1.0
    assert evaluation.accuracy == 1.0

    # Recording variant: both outputs first fire on tick 3, and never at all when
    # their target bit is 0 (the sticky readout would otherwise pick a spurious
    # spike up).  V1's replay-verified behaviour is 4/4 with first spikes on tick 3.
    recorder = _base_network_with_spikes(build_half_adder(seed=0))
    sum_id = recorder.output_neurons()[0].id
    carry_id = recorder.output_neurons()[1].id
    saw_spike_at_three = False
    for pattern_index, (inputs, targets) in enumerate(task.patterns):
        first = _first_spike_tick(recorder, task, pattern_index)
        for output_index, neuron_id in enumerate((sum_id, carry_id)):
            if targets[output_index] == 1:
                assert first[neuron_id] == 3, (inputs, output_index)
                saw_spike_at_three = True
            else:
                assert first[neuron_id] is None, (inputs, output_index)
    assert saw_spike_at_three


def test_handwired_baseline_scores_and_rejects_unsupported_tasks() -> None:
    """``HandwiredBaseline`` reports the circuit score and names bad tasks."""
    result = get_baseline("handwired").run(half_adder_task(), seed=0)
    assert result.name == "handwired"
    assert result.task == "half_adder"
    assert result.seed == 0
    assert result.epochs == 0
    assert result.accuracy == 1.0
    assert result.accuracy_per_bit == {0: 1.0, 1: 1.0}
    assert result.learnable_synapse_ratio == 0.0
    assert result.extra["solved_by"] == "handwired"
    assert result.extra["per_bit_accuracy"] == {0: 1.0, 1: 1.0}
    assert result.as_row()["accuracy"] == 1.0

    with pytest.raises(ValueError, match="parity3"):
        get_baseline("handwired").run(parity_task(3), seed=0)

    plastic_result = get_baseline("handwired").run(
        half_adder_task(), seed=0, plastic=True
    )
    assert plastic_result.learnable_synapse_ratio == 1.0


def test_build_full_adder_solves_both_bits_for_every_seed() -> None:
    """The V1 artifact's 14 hard-coded synapses score 8/8, for any seed.

    Nothing is drawn any more: the weights are the replay-verified ones from V1's
    ``evolution_model.json``, so the result must not depend on the seed.
    """
    task = full_adder_task()
    for seed in (0, 1, 7, 42):
        network = build_full_adder(seed=seed)
        assert network.n_neurons == 7
        assert network.n_synapses == 14
        assert network.n_layers == 3
        assert network.learnable_synapse_ratio == 0.0

        evaluation = task.evaluate(network)
        assert evaluation.per_bit_accuracy == {0: 1.0, 1: 1.0}, f"seed {seed}"
        assert evaluation.case_accuracy == 1.0
        assert evaluation.accuracy == 1.0


def test_build_full_adder_weights_are_the_verified_v1_artifact() -> None:
    """Thresholds, weights, delays and signs are the artifact's, exactly.

    The hidden thresholds are ``1.0``/``1.0`` (NOT the 0.5/0.8 that
    ``full_adder_analysis.md`` claims), and ``Input_2 -> Output_0`` is exactly
    ``0.50``: it fires only because the comparison is ``>=``.
    """
    network = build_full_adder(seed=0)
    by_label = {neuron.label: neuron for neuron in network.neurons.values()}
    assert by_label["Hid_Sum_Exc_0"].threshold == pytest.approx(1.0)
    assert by_label["Hid_Sum_Inh_1"].threshold == pytest.approx(1.0)
    assert by_label["Hid_Sum_Inh_1"].excitatory is False
    for label in ("Input_0", "Input_1", "Input_2", "Output_0", "Output_1"):
        assert by_label[label].threshold == pytest.approx(0.5)

    weights = {
        (network.neurons[s.pre].label, network.neurons[s.post].label): s
        for s in network.synapses.values()
    }
    expected = {
        ("Input_0", "Output_0"): (0.69, 2, 1),
        ("Input_1", "Output_0"): (0.62, 2, 1),
        ("Input_2", "Output_0"): (0.50, 2, 1),
        ("Input_0", "Output_1"): (0.40, 2, 1),
        ("Input_1", "Output_1"): (0.45, 2, 1),
        ("Input_2", "Output_1"): (0.42, 2, 1),
        ("Input_0", "Hid_Sum_Exc_0"): (0.48, 1, 1),
        ("Input_1", "Hid_Sum_Exc_0"): (0.38, 1, 1),
        ("Input_2", "Hid_Sum_Exc_0"): (0.38, 1, 1),
        ("Hid_Sum_Exc_0", "Output_0"): (0.94, 1, 1),
        ("Input_0", "Hid_Sum_Inh_1"): (0.71, 1, 1),
        ("Input_1", "Hid_Sum_Inh_1"): (0.71, 1, 1),
        ("Input_2", "Hid_Sum_Inh_1"): (0.69, 1, 1),
        ("Hid_Sum_Inh_1", "Output_0"): (1.60, 1, -1),
    }
    assert set(weights) == set(expected)
    for key, (weight, delay, sign) in expected.items():
        synapse = weights[key]
        assert synapse.weight == pytest.approx(weight), key
        assert synapse.delay == delay, key
        assert synapse.sign == sign, key
    assert weights[("Input_2", "Output_0")].weight == 0.5  # exactly on threshold

    # There is no Hidden -> Carry synapse: the Carry output is direct-drive only.
    assert not any(
        network.neurons[s.post].label == "Output_1"
        and network.neurons[s.pre].role is Role.HIDDEN
        for s in network.synapses.values()
    )


def test_build_full_adder_matches_the_vendored_v1_artifact_synapse_by_synapse() -> None:
    """The builder and the vendored V1 file agree on every synapse and threshold.

    This is the provenance check: it fails if anyone re-introduces the numbers
    from ``full_adder_analysis.md``.
    """
    raw = json.loads(_full_adder_artifact_path().read_text(encoding="utf-8"))
    artifact_edges = {
        (edge["source"], edge["target"], edge["weight"], edge["delay"], edge["sign"])
        for edge in raw["edges"]
    }
    built = to_viewer_dict(build_full_adder(seed=0))
    built_edges = {
        (edge["source"], edge["target"], edge["weight"], edge["delay"], edge["sign"])
        for edge in built["edges"]
    }
    assert built_edges == artifact_edges

    artifact_nodes = {
        node["id"]: (node["label"], node["type"], node["threshold"], node["excitatory"])
        for node in raw["nodes"]
    }
    built_nodes = {
        node["id"]: (node["label"], node["type"], node["threshold"], node["excitatory"])
        for node in built["nodes"]
    }
    assert built_nodes == artifact_nodes


def test_fixed_topology_network_structure_and_validation() -> None:
    """The topology is feed-forward, even-sized and fully plastic."""
    task = full_adder_task()
    network = build_fixed_topology(task, hidden=4, seed=0)

    assert [len(network.neurons_at_depth(depth)) for depth in (0, 1, 2)] == [3, 4, 2]
    assert network.n_neurons == 9
    assert network.n_synapses == 26  # 3x4 + 4x2 + 3x2
    assert network.learnable_synapse_ratio == 1.0
    assert all(synapse.plastic and not synapse.frozen for synapse in network.synapses.values())
    assert sum(1 for neuron in network.neurons_at_depth(1) if not neuron.excitatory) == 2
    assert {synapse.delay for synapse in network.synapses.values()} == {1, 2}
    assert all(
        synapse.delay == 2
        for synapse in network.synapses.values()
        if network.neurons[synapse.pre].role is Role.INPUT
        and network.neurons[synapse.post].role is Role.OUTPUT
    )

    without_shortcuts = build_fixed_topology(task, hidden=4, seed=0, input_to_output=False)
    assert without_shortcuts.n_synapses == 20

    with pytest.raises(ValueError, match="even number"):
        build_fixed_topology(task, hidden=3)
    with pytest.raises(ValueError, match="unknown encoder"):
        build_fixed_topology(task, encoder="rate")
    with pytest.raises(ValueError, match="weight_range"):
        build_fixed_topology(task, weight_range=(0.5, 0.5))

    assert DEFAULT_WEIGHT_RANGE[1] < 0.5  # sub-threshold start, documented default


def test_fixed_topology_run_without_rule_scores_the_untrained_network() -> None:
    """With no rule there is no training: chance-level accuracy, reported as-is."""
    task = full_adder_task()
    result = get_baseline("fixed_topology").run(task, seed=0)

    assert result.name == "fixed_topology"
    assert result.task == "full_adder"
    assert result.seed == 0
    assert result.epochs == 0
    assert result.extra["growth"] == "none"
    assert result.extra["trained"] is False
    assert result.network.n_neurons == 9
    assert result.network.n_synapses == 26
    assert result.learnable_synapse_ratio == 1.0
    assert sorted(result.accuracy_per_bit) == [0, 1]
    assert 0.0 <= result.accuracy <= 1.0
    assert result.accuracy == pytest.approx(
        sum(result.accuracy_per_bit.values()) / 2
    )


class _RecordingRule:
    """Minimal duck-typed rule: records the hooks the baseline is required to call."""

    def __init__(self) -> None:
        self.contexts: list[Any] = []
        self.observed_ticks: list[int] = []
        self.rewards: list[dict[int, float]] = []
        self.epochs_closed = 0

    def begin_trial(self, context: Any) -> None:
        """Record the trial context built by the baseline."""
        self.contexts.append(context)

    def observe(self, network: Network, tick: int) -> None:
        """Record one observed tick."""
        self.observed_ticks.append(tick)

    def apply(self, network: Network, rewards: dict[int, float]) -> dict[str, Any]:
        """Record the per-output rewards and return statistics."""
        self.rewards.append(dict(rewards))
        return {"rewarded_units": len(rewards)}

    def end_epoch(self, network: Network, context: Any) -> None:
        """Record one closed epoch."""
        self.epochs_closed += 1


def test_fixed_topology_run_trains_with_a_duck_typed_rule_without_growing() -> None:
    """The rule protocol is honoured exactly, and nothing is added or pruned."""
    task = full_adder_task()
    rule = _RecordingRule()
    result = get_baseline("fixed_topology").run(task, seed=0, rule=rule, epochs=2)

    patterns, ticks = task.n_patterns, task.ticks
    assert len(rule.contexts) == 2 * patterns
    assert len(rule.observed_ticks) == 2 * patterns * ticks
    assert rule.observed_ticks[:ticks] == list(range(1, ticks + 1))
    assert len(rule.rewards) == 2 * patterns
    assert rule.epochs_closed == 2

    first_context = rule.contexts[0]
    output_ids = {neuron.id for neuron in result.network.output_neurons()}
    assert first_context.trial_index == 0
    assert first_context.ticks == ticks
    assert (first_context.readout_start, first_context.readout_stop) == task.readout_window
    assert set(first_context.targets) == output_ids
    assert all(value in (0.0, 1.0) for value in first_context.targets.values())
    for reward_map in rule.rewards:
        assert set(reward_map) == output_ids
        assert set(reward_map.values()) <= {-1.0, 1.0}

    # No growth, no pruning: the topology is exactly what the builder produced.
    assert result.epochs == 2
    assert result.network.n_neurons == 9
    assert result.network.n_synapses == 26
    assert result.network.learnable_synapse_ratio == 1.0
    assert result.extra["rule"] == "_RecordingRule"
    assert result.extra["growth"] == "none"
    assert result.extra["last_apply_stats"] == {"rewarded_units": 2}
    assert len(result.extra["epoch_accuracy"]) == 2

    with pytest.raises(ValueError, match="epochs"):
        get_baseline("fixed_topology").run(task, seed=0, rule=rule, epochs=-1)


class _TrainerStyleRule:
    """Rule written against the plasticity layer's declared hook signatures.

    ``biointegrator.plasticity.base.Rule`` declares ``begin_trial(network, ctx)``,
    ``end_trial(network)`` and ``end_epoch(network, ctx)``, which is how
    ``biointergator.bench.trainer`` drives a rule.  This double checks that the
    baseline drives a rule the same way, without importing the plasticity layer.
    """

    def __init__(self) -> None:
        self.begin_calls: list[tuple[int, int]] = []
        self.end_trial_calls = 0
        self.epoch_contexts: list[Any] = []

    def begin_trial(self, network: Network, ctx: Any) -> None:
        """Record the two-argument call and the context's readout window."""
        self.begin_calls.append((ctx.trial_index, ctx.epoch))
        assert ctx.readout_ticks == len(range(ctx.readout_start, ctx.readout_stop))
        assert network.n_neurons > 0

    def observe(self, network: Network, tick: int) -> None:
        """Nothing to accumulate for this double."""

    def apply(self, network: Network, rewards: dict[int, float]) -> dict[str, int]:
        """Return a mapping, which is accepted as statistics."""
        return {"rewarded_units": len(rewards)}

    def end_trial(self, network: Network) -> None:
        """Record the per-trial close."""
        self.end_trial_calls += 1

    def end_epoch(self, network: Network, ctx: Any) -> None:
        """Record the epoch context the homeostatic rule would read."""
        self.epoch_contexts.append(ctx)


def test_fixed_topology_supports_the_trainer_style_rule_protocol() -> None:
    """A rule with the plasticity layer's signatures is driven correctly."""
    task = full_adder_task()
    rule = _TrainerStyleRule()
    result = get_baseline("fixed_topology").run(task, seed=0, rule=rule, epochs=1)

    assert len(rule.begin_calls) == task.n_patterns
    assert [trial_index for trial_index, _ in rule.begin_calls] == list(range(task.n_patterns))
    assert {epoch for _, epoch in rule.begin_calls} == {0}
    assert rule.end_trial_calls == task.n_patterns

    assert len(rule.epoch_contexts) == 1
    epoch_context = rule.epoch_contexts[0]
    output_ids = {neuron.id for neuron in result.network.output_neurons()}
    assert epoch_context.epoch == 0
    assert epoch_context.trials == task.n_patterns
    assert set(epoch_context.error_by_unit) == output_ids
    assert set(epoch_context.accuracy_by_unit) == output_ids
    assert all(
        accuracy == pytest.approx(1.0 - epoch_context.error_by_unit[unit_id])
        for unit_id, accuracy in epoch_context.accuracy_by_unit.items()
    )
    assert epoch_context.fired  # at least the injected input neurons fire
    assert isinstance(epoch_context.fired, frozenset)

    assert result.epochs == 1
    assert result.extra["last_apply_stats"] == {"rewarded_units": 2}
