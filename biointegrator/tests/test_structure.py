"""Tests for :mod:`biointegrator.structure.metrics` and :mod:`biointegrator.structure.bounds`.

Run from the ``biointergator-v2`` directory::

    python -m pytest biointegrator/tests/test_structure.py -q

Every expected number below is hand-computed in the test body, so the tests
pin the definitions rather than re-deriving them from the implementation.
"""

from __future__ import annotations

import logging
import math
from itertools import product

import numpy as np
import pytest

from biointegrator.core.network import Network
from biointegrator.core.neuron import Role
from biointegrator.core.synapse import SynapseOrigin
from biointegrator.structure import (
    DiGraph,
    bound_gap,
    critical_path,
    degree_distribution,
    degree_moments,
    depth_histogram,
    edge_jaccard,
    graph_edit_distance,
    is_linearly_separable,
    linear_dichotomies,
    min_hidden_neurons,
    node_jaccard,
    separability_report,
    separating_hyperplane,
    structural_drift,
    structural_summary,
    structure_jaccard,
    weakly_connected_components,
)

# --------------------------------------------------------------------- fixtures
AND_PATTERNS = ((0, 0), (0, 1), (1, 0), (1, 1))
AND_TARGETS = (0, 0, 0, 1)
OR_TARGETS = (0, 1, 1, 1)
XOR_TARGETS = (0, 1, 1, 0)

PARITY3_PATTERNS = tuple(product((0, 1), repeat=3))
PARITY3_TARGETS = tuple(sum(bits) % 2 for bits in PARITY3_PATTERNS)
#: Labels of the hidden unit ``h(x) = [sum(x) <= 1]``, in ``PARITY3_PATTERNS`` order.
PARITY3_HIDDEN_TARGETS = (1, 1, 1, 0, 1, 0, 0, 0)

PARITY4_PATTERNS = tuple(product((0, 1), repeat=4))
PARITY4_TARGETS = tuple(sum(bits) % 2 for bits in PARITY4_PATTERNS)

#: Five collinear points with alternating labels: not realisable with one hidden
#: unit (a single split allows at most two sign changes).
INTERLEAVED_PATTERNS = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0))
INTERLEAVED_TARGETS = (1, 0, 1, 0, 1)


class _RecordCollector(logging.Handler):
    """Log handler that keeps the records a logger emits, for assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _three_edge_graph() -> DiGraph:
    """Path 0 -> 1 -> 2 -> 3."""
    graph = DiGraph(name="path")
    graph.add_edge(0, 1)
    graph.add_edge(1, 2)
    graph.add_edge(2, 3)
    return graph


def _shifted_graph() -> DiGraph:
    """Path 10 -> 11 -> 12, sharing no node key with :func:`_three_edge_graph`."""
    graph = DiGraph(name="shifted")
    graph.add_edge(10, 11)
    graph.add_edge(11, 12)
    return graph


def _edge_endpoint_pairs(graph: DiGraph) -> set[tuple[int, int]]:
    """Endpoint pairs of every edge, read through ``edge_endpoints``."""
    return {graph.edge_endpoints(key) for key in graph.edges}


def _tiny_network() -> Network:
    """2 inputs -> 2 hidden units -> 1 output, one grown frozen synapse."""
    net = Network(seed=11, name="tiny")
    inputs = net.add_neurons(2, 0, Role.INPUT, label_prefix="In")
    hidden = net.add_neurons(2, 1, Role.HIDDEN, label_prefix="Hid")
    output = net.add_neuron(2, Role.OUTPUT, label="Out_0")
    net.connect(inputs[0], hidden[0], 0.5, delay=2)
    net.connect(inputs[1], hidden[1], 0.25, delay=2)
    net.connect(hidden[0], output, 0.75, delay=3)
    net.connect(
        hidden[1],
        output,
        0.5,
        delay=5,
        origin=SynapseOrigin.GROWN,
        frozen=True,
    )
    return net


# --------------------------------------------------------------- edge jaccard
def test_edge_jaccard_identical_graphs_is_one() -> None:
    graph = _three_edge_graph()
    assert edge_jaccard(graph, graph.copy()) == 1.0


def test_edge_jaccard_disjoint_graphs_is_zero() -> None:
    assert edge_jaccard(_three_edge_graph(), _shifted_graph()) == 0.0


def test_edge_jaccard_of_two_empty_graphs_is_one() -> None:
    assert edge_jaccard(DiGraph(), DiGraph()) == 1.0


def test_edge_jaccard_hand_computed_partial_overlap() -> None:
    # A = {(0,1), (1,2), (2,3)}, B = {(0,1), (1,2), (3,4)}
    # |A and B| = 2, |A or B| = 4  ->  0.5
    first = _three_edge_graph()
    second = DiGraph(name="overlap")
    second.add_edge(0, 1)
    second.add_edge(1, 2)
    second.add_edge(3, 4)
    assert edge_jaccard(first, second) == pytest.approx(0.5)


# ------------------------------------------------------- network -> graph view
def test_digraph_from_network_yields_expected_nodes_edges_and_attributes() -> None:
    net = _tiny_network()
    graph = net.to_graph()

    assert graph.number_of_nodes() == 5
    assert graph.number_of_edges() == 4

    hidden_id = net.layers[1][0]
    node_attrs = graph.nodes[hidden_id]
    assert node_attrs["role"] == "HIDDEN"
    assert node_attrs["depth"] == 1
    assert node_attrs["excitatory"] is True
    assert node_attrs["threshold"] == pytest.approx(0.5)
    assert node_attrs["frozen"] is False
    assert node_attrs["label"] == "Hid_0"

    synapse = net.synapses[0]
    edge_attrs = graph.edges[synapse.id]
    assert graph.edge_endpoints(synapse.id) == (synapse.pre, synapse.post)
    assert edge_attrs["weight"] == pytest.approx(0.5)
    assert edge_attrs["delay"] == 2
    assert edge_attrs["sign"] == 1
    assert edge_attrs["plastic"] is True
    assert edge_attrs["learnable"] is True
    assert edge_attrs["origin"] == "handwired"
    assert edge_attrs["synapse_id"] == synapse.id


# ------------------------------------------------------------------- keyed_by
def test_keyed_by_depth_reduces_to_level_structure() -> None:
    learned = DiGraph(name="learned")
    for node, depth in ((0, 0), (1, 1), (2, 2)):
        learned.add_node(node, depth=depth)
    learned.add_edge(0, 1)
    learned.add_edge(1, 2)
    learned.add_edge(0, 2)

    reference = DiGraph(name="reference")
    reference.add_node("a", depth=0)
    reference.add_node("b", depth=1)
    reference.add_node("c", depth=2)
    reference.add_edge("a", "b")
    reference.add_edge("b", "c")

    # Raw keys share nothing at all.
    assert edge_jaccard(learned, reference) == 0.0
    # Depth keys: interplay {(0,1), (1,2)} of union {(0,1), (1,2), (0,2)} -> 2/3.
    assert edge_jaccard(learned, reference, keyed_by="depth") == pytest.approx(2 / 3)
    assert node_jaccard(learned, reference, keyed_by="depth") == 1.0


def test_structure_jaccard_with_node_key_callable() -> None:
    learned = DiGraph(name="learned")
    learned.add_node(0, label="A")
    learned.add_node(1, label="B")
    learned.add_edge(0, 1)

    reference = DiGraph(name="reference")
    reference.add_node("r0", label="A")
    reference.add_node("r1", label="B")
    reference.add_edge("r0", "r1")
    reference.add_edge("r1", "r0")

    def by_label(node: object, attrs: dict[str, object]) -> object:
        return attrs["label"]

    # Learned {(A, B)} versus reference {(A, B), (B, A)} -> 1 / 2.
    assert structure_jaccard(learned, reference, node_key=by_label) == pytest.approx(0.5)
    assert structure_jaccard(learned, reference, keyed_by="label") == pytest.approx(0.5)


def test_structure_jaccard_refuses_unrelated_identity_schemes() -> None:
    learned = DiGraph(name="learned")
    learned.add_node(1, role="HIDDEN", depth=1)
    learned.add_node(2, role="OUTPUT", depth=2)
    learned.add_edge(1, 2)

    reference = DiGraph(name="reference")
    reference.add_node("h", role="HIDDEN", depth=1)
    reference.add_node("o", role="OUTPUT", depth=2)
    reference.add_edge("h", "o")

    with pytest.raises(ValueError, match="share no node key"):
        structure_jaccard(learned, reference, allow_remap=False)

    logger = logging.getLogger("biointegrator.structure.metrics")
    collector = _RecordCollector()
    logger.addHandler(collector)
    try:
        # Coarse (role, depth) fallback: the single HIDDEN->OUTPUT edge matches.
        assert structure_jaccard(learned, reference) == 1.0
    finally:
        logger.removeHandler(collector)

    messages = [
        record.getMessage()
        for record in collector.records
        if record.levelno >= logging.WARNING
    ]
    assert any("share no node keys" in message for message in messages)
    # An explicit coarse keying avoids the fallback path altogether.
    assert structure_jaccard(learned, reference, keyed_by="role") == 1.0


# --------------------------------------------------------- edit distance proxy
def test_graph_edit_distance_one_edge_and_one_node() -> None:
    before = DiGraph(name="before")
    before.add_edge(0, 1)
    before.add_edge(1, 2)

    after = DiGraph(name="after")
    after.add_edge(0, 1)
    after.add_edge(1, 2)
    after.add_edge(2, 3)

    # Nodes: {3} added -> 1.  Edges: {(2, 3)} added -> 1.
    assert graph_edit_distance(before, after) == 2
    assert graph_edit_distance(after, before) == 2


def test_graph_edit_distance_of_unrelated_graphs_counts_both_sets() -> None:
    first = DiGraph(name="first")
    first.add_edge(0, 1)
    second = _shifted_graph()  # nodes 10, 11, 12 with two edges
    # Nodes: {0, 1} versus {10, 11, 12} -> 5.  Edges: 1 versus 2 -> 3.
    assert graph_edit_distance(first, second) == 8


# ------------------------------------------------------- degrees and depths
def test_degree_and_depth_statistics_are_exact() -> None:
    graph = DiGraph(name="star")
    graph.add_node(0, depth=0)
    graph.add_node(1, depth=1)
    graph.add_node(2, depth=1)
    graph.add_node(3, depth=2)
    graph.add_edge(0, 1)
    graph.add_edge(0, 2)
    graph.add_edge(1, 3)

    assert depth_histogram(graph) == {0: 1, 1: 2, 2: 1}
    # Fan-in: 0 -> 0, 1 -> 1, 2 -> 1, 3 -> 1
    assert degree_distribution(graph, kind="in") == {0: 1, 1: 3}
    # Fan-out: 0 -> 2, 1 -> 1, 2 -> 0, 3 -> 0
    assert degree_distribution(graph, kind="out") == {0: 2, 1: 1, 2: 1}

    moments = degree_moments(graph)
    assert moments["max_fan_in"] == 1.0
    assert moments["max_fan_out"] == 2.0
    assert moments["mean_fan_in"] == pytest.approx(0.75)
    assert moments["mean_fan_out"] == pytest.approx(0.75)
    # Fan-in is [0, 1, 1, 1]: var = 0.75 / 4 = 0.1875
    assert moments["std_fan_in"] == pytest.approx(math.sqrt(0.1875))
    # Fan-out is [2, 1, 0, 0]: var = 2.75 / 4 = 0.6875
    assert moments["std_fan_out"] == pytest.approx(math.sqrt(0.6875))


def test_degree_distribution_rejects_bad_kind() -> None:
    with pytest.raises(ValueError, match="kind must be"):
        degree_distribution(_three_edge_graph(), kind="sideways")


def test_depth_histogram_defaults_missing_depth_to_zero() -> None:
    graph = DiGraph(name="flat")
    graph.add_node("a")
    graph.add_node("b", depth=None)
    graph.add_node("c", depth=2)
    assert depth_histogram(graph) == {0: 2, 2: 1}


# ----------------------------------------------------------- structural drift
def test_structural_drift_reports_added_and_removed_edges() -> None:
    before = DiGraph(name="before")
    before.add_edge(0, 1)
    before.add_edge(1, 2)

    after = DiGraph(name="after")
    after.add_edge(0, 1)
    after.add_edge(0, 2)

    drift = structural_drift(before, after)
    assert drift["added_edges"] == 1
    assert drift["removed_edges"] == 1
    assert drift["node_jaccard"] == 1.0
    # Intersection {(0, 1)}, union {(0, 1), (1, 2), (0, 2)} -> 1/3.
    assert drift["edge_jaccard"] == pytest.approx(1 / 3)


def test_structural_drift_rejects_unknown_keywords() -> None:
    graph = _three_edge_graph()
    with pytest.raises(TypeError, match="unsupported keyword"):
        structural_drift(graph, graph, node_key=lambda node, attrs: node)


# --------------------------------------------------- weakly connected pieces
def test_weakly_connected_components_ignores_direction() -> None:
    graph = DiGraph(name="pieces")
    for node in (0, 1, 2, 3, 4):
        graph.add_node(node)
    graph.add_edge(1, 0)  # direction ignored: 0 and 1 are one component
    graph.add_edge(2, 3)
    graph.add_edge(3, 2)
    assert weakly_connected_components(graph) == [[0, 1], [2, 3], [4]]


def test_weakly_connected_components_edge_cases() -> None:
    assert weakly_connected_components(DiGraph()) == []
    single = DiGraph(name="single")
    single.add_node("only")
    assert weakly_connected_components(single) == [["only"]]


# ------------------------------------------------------------ structural summary
def test_structural_summary_accepts_graph_and_network() -> None:
    net = _tiny_network()
    graph = net.to_graph()

    from_graph = structural_summary(graph)
    from_network = structural_summary(net)

    # The network is summarised through its own graph view, so both agree.
    assert from_graph == from_network

    assert from_graph["neurons_total"] == 5
    assert from_graph["neurons_hidden"] == 2
    assert from_graph["synapses"] == 4
    assert from_graph["layers"] == 3
    assert from_graph["max_depth"] == 2
    assert from_graph["max_fan_in"] == 2.0
    assert from_graph["max_fan_out"] == 1.0
    assert from_graph["mean_fan_in"] == pytest.approx(0.8)
    assert from_graph["critical_path_ticks"] == pytest.approx(7.0)
    assert from_graph["acyclic"] is True
    assert from_graph["n_components"] == 1
    assert from_graph["learnable_synapses"] == 3
    assert from_graph["handwired_synapses"] == 3
    assert from_graph["grown_synapses"] == 1
    # Three learnable of four synapses: the frozen grown one is not learnable.
    assert from_graph["learnable_synapse_ratio"] == pytest.approx(0.75)
    assert from_graph["learnable_synapse_ratio"] == pytest.approx(
        net.learnable_synapse_ratio
    )
    assert net.n_learnable_synapses == 3


# --------------------------------------------------------------- integration
def test_network_summary_critical_path_follows_hand_built_delays() -> None:
    net = _tiny_network()
    inputs = net.neurons_at_depth(0)
    hidden = net.neurons_at_depth(1)
    output = net.neurons_at_depth(2)[0]
    graph = net.to_graph()

    summary = structural_summary(graph)
    # Longest delay chain: In_1 -(2)-> Hid_1 -(5)-> Out_0 = 7 ticks.
    assert summary["critical_path_ticks"] == pytest.approx(7.0)

    ticks, path = critical_path(graph)
    assert ticks == pytest.approx(7.0)
    assert path == [inputs[1].id, hidden[1].id, output.id]

    edges = _edge_endpoint_pairs(graph)
    assert edges == {
        (inputs[0].id, hidden[0].id),
        (inputs[1].id, hidden[1].id),
        (hidden[0].id, output.id),
        (hidden[1].id, output.id),
    }


# ------------------------------------------------------------------- separability
def test_is_linearly_separable_and_or_xor() -> None:
    assert is_linearly_separable(AND_PATTERNS, AND_TARGETS) is True
    assert is_linearly_separable(AND_PATTERNS, OR_TARGETS) is True
    assert is_linearly_separable(AND_PATTERNS, XOR_TARGETS) is False


def test_is_linearly_separable_toy_two_dimensional_set() -> None:
    patterns = ((2, 2), (3, 3), (0, 0), (1, 0), (0, 1))
    assert is_linearly_separable(patterns, (1, 1, 0, 0, 0)) is True
    # Making the origin positive while its two neighbours stay negative is a
    # contradiction: the origin forces b >= 1, hence w1, w2 <= -2, and the
    # positive cluster at (2, 2) / (3, 3) then cannot be reached.
    assert is_linearly_separable(patterns, (1, 1, 1, 0, 0)) is False


def test_is_linearly_separable_accepts_pm_one_labels() -> None:
    # AND as +-1 labels, then XOR as +-1 labels.
    assert is_linearly_separable(AND_PATTERNS, (-1, -1, -1, 1)) is True
    assert is_linearly_separable(AND_PATTERNS, (-1, 1, 1, -1)) is False


def test_is_linearly_separable_degenerate_uniform_targets() -> None:
    assert is_linearly_separable(AND_PATTERNS, (1, 1, 1, 1)) is True
    assert is_linearly_separable(AND_PATTERNS, (0, 0, 0, 0)) is True
    assert is_linearly_separable(((7,), (7,), (7,)), (0, 0, 0)) is True


def test_is_linearly_separable_accepts_numpy_input() -> None:
    array = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert is_linearly_separable(array, np.array([0, 0, 0, 1])) is True
    assert is_linearly_separable(array, np.array([0, 1, 1, 0])) is False
    assert min_hidden_neurons(array, [0, 1, 1, 0]) == 1


def test_is_linearly_separable_validates_input() -> None:
    with pytest.raises(ValueError, match="must contain at least one pattern"):
        is_linearly_separable((), ())
    with pytest.raises(ValueError, match="features"):
        is_linearly_separable(((0, 1), (1,)), (0, 1))
    with pytest.raises(ValueError, match="targets"):
        is_linearly_separable(AND_PATTERNS, (0, 1, 2, 1))
    with pytest.raises(ValueError, match="targets"):
        is_linearly_separable(AND_PATTERNS, (0, 1, 1))


def test_is_linearly_separable_guards_oversized_instances() -> None:
    wide = tuple(tuple(int(bit) for bit in bin(value)[2:].zfill(9)) for value in range(4))
    with pytest.raises(ValueError, match="MAX_VARIABLES"):
        is_linearly_separable(wide, (1, 0, 1, 0))

    tall = tuple((index,) for index in range(41))
    with pytest.raises(ValueError, match="MAX_CONSTRAINTS"):
        is_linearly_separable(tall, tuple(index % 2 for index in range(41)))


def test_separating_hyperplane_witness_actually_separates() -> None:
    witness = separating_hyperplane(AND_PATTERNS, OR_TARGETS)
    assert witness is not None
    weights, bias = witness
    assert len(weights) == 2
    for pattern, target in zip(AND_PATTERNS, OR_TARGETS, strict=True):
        margin = sum(w * x for w, x in zip(weights, pattern, strict=True)) + bias
        signed = margin if target == 1 else -margin
        assert signed >= 1.0 - 1e-9

    assert separating_hyperplane(AND_PATTERNS, XOR_TARGETS) is None
    assert separating_hyperplane(PARITY3_PATTERNS, PARITY3_TARGETS) is None


def test_linear_dichotomies_of_collinear_points() -> None:
    patterns = ((0, 0), (1, 0), (2, 0))
    # A line through collinear points realises exactly these six label vectors.
    assert linear_dichotomies(patterns) == [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]


def test_linear_dichotomies_of_two_points_is_all_four() -> None:
    assert linear_dichotomies(((0, 0), (1, 1))) == [(0, 0), (1, 0), (0, 1), (1, 1)]


def test_linear_dichotomies_respects_its_ceiling() -> None:
    with pytest.raises(ValueError, match="max_dichotomies"):
        linear_dichotomies(((0,), (1,), (2,)), max_dichotomies=4)


# --------------------------------------------------------------- hidden bound
def test_min_hidden_neurons_for_single_unit_problems() -> None:
    assert min_hidden_neurons(AND_PATTERNS, AND_TARGETS) == 0
    assert min_hidden_neurons(AND_PATTERNS, OR_TARGETS) == 0


def test_min_hidden_neurons_for_xor_is_one() -> None:
    assert min_hidden_neurons(AND_PATTERNS, XOR_TARGETS) == 1


def test_min_hidden_neurons_for_three_bit_parity_is_one_hidden_unit() -> None:
    # Parity is not a threshold function, but a single hidden unit is enough:
    # h(x) = [sum(x) <= 1] is itself a threshold unit and parity is then a
    # threshold function of (h, x1, x2, x3), namely 4h + 2*sum(x) - 5.
    assert is_linearly_separable(PARITY3_PATTERNS, PARITY3_TARGETS) is False
    assert min_hidden_neurons(PARITY3_PATTERNS, PARITY3_TARGETS, max_hidden=0) == 1
    assert min_hidden_neurons(PARITY3_PATTERNS, PARITY3_TARGETS, max_hidden=1) == 1

    # The hidden unit's own function is a realisable dichotomy ...
    assert is_linearly_separable(PARITY3_PATTERNS, PARITY3_HIDDEN_TARGETS) is True
    augmented = [
        (hidden, *pattern)
        for hidden, pattern in zip(PARITY3_HIDDEN_TARGETS, PARITY3_PATTERNS, strict=True)
    ]
    assert is_linearly_separable(augmented, PARITY3_TARGETS) is True

    # ... and the explicit network above reproduces parity with margin one.
    weights = (4.0, 2.0, 2.0, 2.0)
    bias = -5.0
    for features, target in zip(augmented, PARITY3_TARGETS, strict=True):
        margin = sum(w * f for w, f in zip(weights, features, strict=True)) + bias
        assert (target == 1 and margin >= 1.0) or (target == 0 and margin <= -1.0)

    # Cross-check against the standard XOR-composition construction, which uses
    # n - 1 hidden units for parity on n inputs: the minimum can never exceed it.
    assert min_hidden_neurons(PARITY3_PATTERNS, PARITY3_TARGETS, max_hidden=1) <= 3 - 1


def test_min_hidden_neurons_needs_two_units_for_interleaved_labels() -> None:
    # Alternating labels along a line: one hidden unit splits the line once and
    # leaves two affine pieces of equal slope, so at most two sign changes are
    # possible, while this labelling has four.
    assert is_linearly_separable(INTERLEAVED_PATTERNS, INTERLEAVED_TARGETS) is False
    assert min_hidden_neurons(INTERLEAVED_PATTERNS, INTERLEAVED_TARGETS, max_hidden=1) == 2


def test_min_hidden_neurons_is_undecided_beyond_one_hidden_unit() -> None:
    # "at most two hidden units?" cannot be decided exactly, so the module
    # refuses to guess instead of returning a plausible-looking number.
    assert min_hidden_neurons(INTERLEAVED_PATTERNS, INTERLEAVED_TARGETS, max_hidden=2) is None


def test_min_hidden_neurons_is_undecided_for_oversized_instances() -> None:
    # 12 patterns exceed the default max_patterns = 10.
    patterns = tuple((index % 2,) for index in range(12))
    targets = tuple(index % 2 for index in range(12))
    assert min_hidden_neurons(patterns, targets) is None

    # XOR embedded in nine features: 10 variables exceed MAX_VARIABLES.
    embedded = tuple((a, b, 0, 0, 0, 0, 0, 0, 0) for a, b in AND_PATTERNS)
    assert min_hidden_neurons(embedded, XOR_TARGETS) is None

    # Four-bit parity is allowed in size, but 2**16 candidate label vectors
    # exceed the dichotomy guard, so k = 1 stays undecided.
    assert min_hidden_neurons(PARITY4_PATTERNS, PARITY4_TARGETS, max_patterns=16) is None


def test_bound_gap_reports_raw_difference() -> None:
    assert bound_gap(3, 2) == 1
    assert bound_gap(2, 2) == 0
    assert bound_gap(5, None) is None
    # A negative gap means the learned network violates the bound: never clamped.
    assert bound_gap(0, 2) == -2


def test_separability_report_is_consistent() -> None:
    report = separability_report(AND_PATTERNS, XOR_TARGETS)
    assert report["n_patterns"] == 4
    assert report["n_inputs"] == 2
    assert report["positive_count"] == 2
    assert report["negative_count"] == 2
    assert report["linearly_separable"] is False
    assert report["min_hidden_neurons"] == 1
    # Cover's theorem for four points in general position in two dimensions:
    # 2 * (C(3,0) + C(3,1) + C(3,2)) = 14.
    assert report["n_dichotomies"] == 14
    assert report["witness"] is None

    separable = separability_report(AND_PATTERNS, AND_TARGETS)
    assert separable["linearly_separable"] is True
    assert separable["min_hidden_neurons"] == 0
    witness = separable["witness"]
    assert witness is not None and len(witness) == 3  # two weights plus bias
    for pattern, target in zip(AND_PATTERNS, AND_TARGETS, strict=True):
        margin = sum(w * x for w, x in zip(witness[:2], pattern, strict=True)) + witness[2]
        signed = margin if target == 1 else -margin
        assert signed > 0.0
