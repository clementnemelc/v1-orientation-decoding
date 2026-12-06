"""Structural similarity metrics for learned and reference circuit topologies.

The headline metric of the project is :func:`structure_jaccard`: the Jaccard
index of two edge sets, optionally after replacing node identity by a node
attribute (``role``, ``depth``) so that a learned network -- whose neuron ids
carry no relation to the reference design -- can still be compared against a
hand-wired reference circuit such as the AND array plus carry chain of a
multiplier.

Everything here is deterministic.  Node and edge iteration follows the
insertion order of :class:`~biointegrator.structure.graph.DiGraph`, set order is
never iterated, returned dictionaries are sorted by key, and float sums use
:func:`math.fsum`, so no metric value depends on hash order.

Three deliberate conventions:

* parallel edges (two synapses sharing both endpoints, stored under distinct
  keys by ``DiGraph.add_edge_keyed``) collapse into a single element of the edge
  set.  A topology comparison asks "is this connection present?", not "how many
  copies of it are present?".
* a node attribute that a node does not carry falls back to the node key, which
  matches :func:`biointegrator.structure.graph.edge_set` semantics.
* the latency floor reported by :func:`structural_summary` is computed on a
  flattened delay view in which parallel edges collapse to their longest delay
  (see :func:`_critical_path`).  That reduction is an equivalence-preserving
  canonicalisation for a longest-delay path, not a correctness requirement:
  ``graph.critical_path`` accepts keyed and plain edges alike.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Final

from ..logging_setup import get_logger
from .graph import DiGraph, critical_path, edge_set, has_cycle

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.network import Network

__all__ = [
    "edge_jaccard",
    "node_jaccard",
    "structure_jaccard",
    "graph_edit_distance",
    "depth_histogram",
    "degree_distribution",
    "degree_moments",
    "structural_summary",
    "structural_drift",
    "weakly_connected_components",
]

_log = get_logger(__name__)

#: Synapse origins (see :class:`~biointegrator.core.synapse.SynapseOrigin`)
#: counted as "grown" by :func:`structural_summary`.  Immutable, so it is safe
#: as module state.
_GROWN_ORIGINS: Final[frozenset[str]] = frozenset({"grown", "grown_frozen"})

#: Origin value counted as hand-wired.
_HANDWIRED_ORIGIN: Final[str] = "handwired"

#: Role name (as written by ``digraph_from_network``) counted as hidden.
_HIDDEN_ROLE: Final[str] = "HIDDEN"

#: Identity-free node signature used by the :func:`structure_jaccard` fallback.
_COARSE_ATTRIBUTES: Final[tuple[str, str]] = ("role", "depth")


# --------------------------------------------------------------------- helpers
def _jaccard_index(left: set[Any], right: set[Any]) -> float:
    """Jaccard index of two sets; two empty sets count as identical."""
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def _node_keys(graph: DiGraph, keyed_by: str | None = None) -> set[Any]:
    """Node set, optionally keyed by an attribute instead of the node key."""
    if keyed_by is None:
        return set(graph.nodes)
    return {graph.nodes[key].get(keyed_by, key) for key in graph.nodes}


def _keyed_edge_set(
    graph: DiGraph, key: Callable[[Any, dict[str, Any]], Any]
) -> set[tuple[Any, Any]]:
    """Edge set with endpoints projected through ``key``.

    ``key`` is applied to ``(node, attributes)``.  Endpoints always come from
    :meth:`DiGraph.edge_endpoints`, never from the edge key, because keyed
    parallel edges may be stored under an arbitrary key.
    """
    out: set[tuple[Any, Any]] = set()
    for edge_key in graph.edges:
        u, v = graph.edge_endpoints(edge_key)
        out.add((key(u, graph.nodes[u]), key(v, graph.nodes[v])))
    return out


def _coarse_key(node: Any, attrs: dict[str, Any]) -> tuple[Any, Any]:
    """Identity-free node signature ``(role, depth)``.

    Used by :func:`structure_jaccard` when two graphs demonstrably use
    unrelated node identity schemes.
    """
    return tuple(attrs.get(name) for name in _COARSE_ATTRIBUTES)


def _origin_name(value: Any) -> str:
    """Normalise a synapse origin (enum, string or ``None``) to its string."""
    raw = getattr(value, "value", value)
    return "" if raw is None else str(raw)


def _role_name(value: Any) -> str:
    """Normalise a role attribute (enum, string or ``None``) to an upper name."""
    raw = getattr(value, "name", value)
    return "" if raw is None else str(raw).upper()


def _as_depth(value: Any) -> int:
    """Coerce a ``depth`` attribute to ``int``; anything unusable becomes 0."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _delay_edges(graph: DiGraph) -> DiGraph:
    """Copy of ``graph`` whose edges are keyed by ``(u, v)`` and carry delays.

    Parallel edges between the same pair collapse onto the longest delay of the
    group, which is the conservative (latency-floor) choice for a critical path.
    """
    flat = DiGraph(name=f"{graph.name}:delays")
    for node, attrs in graph.nodes.items():
        flat.add_node(node, **attrs)

    delays: dict[tuple[Any, Any], float] = {}
    for edge_key in graph.edges:
        u, v = graph.edge_endpoints(edge_key)
        weight = graph.edge_weight(edge_key, "delay", 1.0)
        previous = delays.get((u, v))
        delays[(u, v)] = weight if previous is None else max(previous, weight)
    for (u, v), weight in delays.items():
        flat.add_edge(u, v, delay=weight)
    return flat


def _critical_path(graph: DiGraph) -> tuple[float, list[Any]]:
    """Latency floor ``(ticks, node_path)`` of a graph, parallel-edge safe.

    ``graph.critical_path`` accepts both keyed and plain edges (it resolves them
    through :meth:`DiGraph.edge_endpoints`), so this reduction is no longer
    required for correctness - it was written when that function rebuilt edge keys
    as ``(u, v)`` and therefore raised ``KeyError`` on a network's graph view.  The
    bug is fixed and covered by a regression test; the flat delay view is kept
    because collapsing parallel edges to their longest delay is exactly the
    conservative choice for a latency floor and keeps the traversal independent of
    how many parallel synapses a pair happens to have.  The returned path is a node
    path either way, so callers see no difference.
    """
    return critical_path(_delay_edges(graph))


# ------------------------------------------------------------------- jaccard
def edge_jaccard(graph_a: DiGraph, graph_b: DiGraph, *, keyed_by: str | None = None) -> float:
    """Jaccard index of two edge sets: ``|A n B| / |A u B|``.

    Parameters
    ----------
    graph_a, graph_b:
        Graphs to compare.
    keyed_by:
        Optional node attribute used to relabel both graphs before comparing
        (``"role"``, ``"depth"``, ...).  Nodes lacking the attribute keep their
        own key, exactly as in :func:`biointegrator.structure.graph.edge_set`.

    Returns
    -------
    float
        ``1.0`` when both edge sets are empty (two empty topologies are
        identical), otherwise the Jaccard index in ``[0, 1]``.
    """
    return _jaccard_index(
        edge_set(graph_a, keyed_by=keyed_by),
        edge_set(graph_b, keyed_by=keyed_by),
    )


def node_jaccard(graph_a: DiGraph, graph_b: DiGraph, *, keyed_by: str | None = None) -> float:
    """Jaccard index of two node sets.

    Parameters
    ----------
    graph_a, graph_b:
        Graphs to compare.
    keyed_by:
        Optional node attribute used to relabel both graphs before comparing.

    Returns
    -------
    float
        ``1.0`` when both node sets are empty, otherwise the Jaccard index of
        the (possibly relabelled) node sets.
    """
    return _jaccard_index(
        _node_keys(graph_a, keyed_by),
        _node_keys(graph_b, keyed_by),
    )


def structure_jaccard(
    learned: DiGraph,
    reference: DiGraph,
    *,
    node_key: Callable[[Any, dict[str, Any]], Any] | None = None,
    keyed_by: str | None = None,
    allow_remap: bool = True,
) -> float:
    """Edge-set Jaccard index between a learned circuit and a reference topology.

    This is the project's structural-similarity headline metric: how close the
    learned wiring came to a known reference circuit (for example the AND-array
    plus carry chain of a multiplier).

    Node identity
    -------------
    Comparing raw node keys only makes sense when both graphs share an identity
    scheme (the same neurons, or a reference that deliberately reuses the
    learned ids).  In practice the shape of the comparison is chosen by:

    ``node_key``
        Full control: it is called as ``node_key(node, attrs)`` on every node of
        both graphs.
    ``keyed_by``
        Use one node attribute (``"role"`` or ``"depth"``) as the comparison
        key.  This is the coarse, identity-free comparison: all hidden neurons
        at depth 1 become interchangeable, so the metric measures *level*
        structure rather than a one-to-one wiring match.
    neither
        Raw node keys are used, but only if the two graphs share at least one
        node key.  If their node keys are completely disjoint, the two identity
        schemes are not comparable; a warning is logged and the metric falls
        back to the coarse ``(role, depth)`` keying when ``allow_remap`` is
        ``True``, otherwise :class:`ValueError` is raised.  No silent pretence
        that two unrelated id spaces are the same is performed.

    Parameters
    ----------
    learned, reference:
        Graphs to compare.
    node_key:
        Optional ``(node, attrs) -> key`` projection applied to both graphs.
    keyed_by:
        Optional node attribute used as the comparison key.
    allow_remap:
        Whether the coarse fallback is allowed when the two graphs share no
        node keys.  Ignored when ``node_key`` or ``keyed_by`` is given.

    Returns
    -------
    float
        Jaccard index of the two (projected) edge sets; ``1.0`` when both are
        empty.

    Raises
    ------
    ValueError
        If both graphs are non-empty, share no node key at all, and
        ``allow_remap`` is ``False``.
    """
    if node_key is not None:
        key = node_key
    elif keyed_by is not None:

        def key(node: Any, attrs: dict[str, Any], _attribute: str = keyed_by) -> Any:
            return attrs.get(_attribute, node)

    else:
        shared = set(learned.nodes) & set(reference.nodes)
        if not shared and learned.nodes and reference.nodes:
            if not allow_remap:
                raise ValueError(
                    f"{learned.name!r} and {reference.name!r} share no node key, "
                    "so their identity schemes are not comparable; pass node_key, "
                    "keyed_by, or allow_remap=True to compare the coarse "
                    f"{_COARSE_ATTRIBUTES} structure instead"
                )
            _log.warning(
                "%r and %r share no node keys (%d and %d nodes); falling back to "
                "the coarse %s keying",
                learned.name,
                reference.name,
                len(learned.nodes),
                len(reference.nodes),
                _COARSE_ATTRIBUTES,
            )
            key = _coarse_key
        else:

            def key(node: Any, attrs: dict[str, Any]) -> Any:
                return node

    return _jaccard_index(
        _keyed_edge_set(learned, key),
        _keyed_edge_set(reference, key),
    )


def graph_edit_distance(graph_a: DiGraph, graph_b: DiGraph, *, keyed_by: str | None = None) -> int:
    """Unweighted edit-distance *proxy* between two graphs.

    This is the size of the symmetric difference of the node sets plus the size
    of the symmetric difference of the edge sets::

        |nodes_a XOR nodes_b| + |edges_a XOR edges_b|

    It is **not** the exact graph edit distance: the exact GED allows arbitrary
    node/edge relabelling and insertion-deletion costs and is NP-hard, whereas
    this proxy is a cheap, deterministic upper bound that only makes sense when
    the two graphs already share a node identity scheme (or are deliberately
    relabelled through ``keyed_by``).

    Parameters
    ----------
    graph_a, graph_b:
        Graphs to compare.
    keyed_by:
        Optional node attribute used to relabel both graphs before comparing.

    Returns
    -------
    int
        Number of differing nodes plus differing edges.
    """
    nodes = _node_keys(graph_a, keyed_by) ^ _node_keys(graph_b, keyed_by)
    edges = edge_set(graph_a, keyed_by=keyed_by) ^ edge_set(graph_b, keyed_by=keyed_by)
    return len(nodes) + len(edges)


# ------------------------------------------------------------------ degrees
def depth_histogram(graph: DiGraph) -> dict[int, int]:
    """Number of nodes per ``depth`` attribute, sorted by depth.

    Parameters
    ----------
    graph:
        Graph whose nodes carry an optional ``depth`` attribute.

    Returns
    -------
    dict[int, int]
        ``depth -> node count`` in ascending depth order.  Nodes with a missing
        or non-numeric ``depth`` count as depth ``0``.
    """
    counts: dict[int, int] = {}
    for node in graph.nodes:
        depth = _as_depth(graph.nodes[node].get("depth", 0))
        counts[depth] = counts.get(depth, 0) + 1
    return {depth: counts[depth] for depth in sorted(counts)}


def degree_distribution(graph: DiGraph, *, kind: str = "in") -> dict[int, int]:
    """Histogram of node degrees, sorted by degree.

    Parameters
    ----------
    graph:
        Graph to measure.  Parallel edges are counted individually, because
        they are distinct connections.
    kind:
        ``"in"`` for in-degree (fan-in), ``"out"`` for out-degree (fan-out).

    Returns
    -------
    dict[int, int]
        ``degree -> number of nodes with that degree`` in ascending degree
        order.

    Raises
    ------
    ValueError
        If ``kind`` is neither ``"in"`` nor ``"out"``.
    """
    if kind == "in":
        degrees = [graph.in_degree(node) for node in graph.nodes]
    elif kind == "out":
        degrees = [graph.out_degree(node) for node in graph.nodes]
    else:
        raise ValueError(f"kind must be 'in' or 'out', got {kind!r}")

    counts: dict[int, int] = {}
    for degree in degrees:
        counts[degree] = counts.get(degree, 0) + 1
    return {degree: counts[degree] for degree in sorted(counts)}


def degree_moments(graph: DiGraph) -> dict[str, float]:
    """Fan-in / fan-out summary statistics of a graph.

    Parameters
    ----------
    graph:
        Graph to measure.

    Returns
    -------
    dict[str, float]
        ``max_fan_in``, ``max_fan_out``, ``mean_fan_in``, ``mean_fan_out``,
        ``std_fan_in``, ``std_fan_out``.  The deviations are population
        standard deviations (divided by ``n``, not ``n - 1``), computed with
        :func:`math.fsum` in node insertion order.  Every value is ``0.0`` for
        an empty graph.
    """
    fan_in = [float(graph.in_degree(node)) for node in graph.nodes]
    fan_out = [float(graph.out_degree(node)) for node in graph.nodes]
    if not fan_in:
        return {
            "max_fan_in": 0.0,
            "max_fan_out": 0.0,
            "mean_fan_in": 0.0,
            "mean_fan_out": 0.0,
            "std_fan_in": 0.0,
            "std_fan_out": 0.0,
        }

    mean_in = math.fsum(fan_in) / len(fan_in)
    mean_out = math.fsum(fan_out) / len(fan_out)
    var_in = math.fsum((value - mean_in) ** 2 for value in fan_in) / len(fan_in)
    var_out = math.fsum((value - mean_out) ** 2 for value in fan_out) / len(fan_out)
    return {
        "max_fan_in": max(fan_in),
        "max_fan_out": max(fan_out),
        "mean_fan_in": mean_in,
        "mean_fan_out": mean_out,
        "std_fan_in": math.sqrt(var_in),
        "std_fan_out": math.sqrt(var_out),
    }


# ---------------------------------------------------------------- summaries
def structural_summary(graph_or_network: "DiGraph | Network") -> dict[str, Any]:
    """Flat, CSV-friendly structural description of a graph or a network.

    Parameters
    ----------
    graph_or_network:
        Either a :class:`~biointegrator.structure.graph.DiGraph` or a
        :class:`~biointegrator.core.network.Network` (detected by the presence
        of a ``to_graph`` method).  A network is summarised through its graph
        view, except for the provenance counters, which are read from the
        synapses directly.

    Returns
    -------
    dict[str, Any]
        Keys, in order: ``neurons_total``, ``neurons_hidden``,
        ``synapses``, ``layers``, ``max_depth``, ``max_fan_in``,
        ``max_fan_out``, ``mean_fan_in``, ``mean_fan_out``,
        ``critical_path_ticks``, ``acyclic``, ``n_components``,
        ``learnable_synapses``, ``learnable_synapse_ratio``,
        ``handwired_synapses``, ``grown_synapses``.

        ``learnable_synapses`` counts edges a local rule may change,
        ``handwired_synapses`` counts origin ``"handwired"`` and
        ``grown_synapses`` counts origins ``"grown"`` and ``"grown_frozen"``.
        ``n_components`` counts weakly connected components, so an isolated
        neuron is its own component.  ``critical_path_ticks`` ignores
        parallelism and is the delay-weighted latency floor in ticks.
    """
    if hasattr(graph_or_network, "to_graph"):
        network = graph_or_network
        graph = network.to_graph()
        neurons_total = int(network.n_neurons)
        neurons_hidden = int(network.n_hidden)
        synapses = int(network.n_synapses)
        layers = int(network.n_layers)
        learnable = int(network.n_learnable_synapses)
        ratio = float(network.learnable_synapse_ratio)
        origins = [_origin_name(synapse.origin) for synapse in network.synapses.values()]
    else:
        graph = graph_or_network
        neurons_total = graph.number_of_nodes()
        neurons_hidden = sum(
            1
            for node in graph.nodes
            if _role_name(graph.nodes[node].get("role")) == _HIDDEN_ROLE
        )
        synapses = graph.number_of_edges()
        layers = len(depth_histogram(graph))
        learnable = sum(
            1 for edge_key in graph.edges if graph.edges[edge_key].get("learnable", False)
        )
        ratio = learnable / synapses if synapses else 0.0
        origins = [
            _origin_name(graph.edges[edge_key].get("origin")) for edge_key in graph.edges
        ]

    moments = degree_moments(graph)
    depths = depth_histogram(graph)
    ticks, _path = _critical_path(graph)
    return {
        "neurons_total": neurons_total,
        "neurons_hidden": neurons_hidden,
        "synapses": synapses,
        "layers": layers,
        "max_depth": max(depths) if depths else 0,
        "max_fan_in": moments["max_fan_in"],
        "max_fan_out": moments["max_fan_out"],
        "mean_fan_in": moments["mean_fan_in"],
        "mean_fan_out": moments["mean_fan_out"],
        "critical_path_ticks": float(ticks),
        "acyclic": not has_cycle(graph),
        "n_components": len(weakly_connected_components(graph)),
        "learnable_synapses": learnable,
        "learnable_synapse_ratio": ratio,
        "handwired_synapses": sum(1 for origin in origins if origin == _HANDWIRED_ORIGIN),
        "grown_synapses": sum(1 for origin in origins if origin in _GROWN_ORIGINS),
    }


def structural_drift(
    graph_before: DiGraph, graph_after: DiGraph, **keyed: Any
) -> dict[str, float]:
    """How much one growth step changed the structure.

    Parameters
    ----------
    graph_before, graph_after:
        The same topology before and after a growth / pruning step.
    **keyed:
        Passed to :func:`edge_jaccard` and :func:`node_jaccard`; the only
        supported keyword is ``keyed_by``.  Unknown keywords raise
        :class:`TypeError` instead of being ignored.

    Returns
    -------
    dict[str, float]
        ``edge_jaccard`` (similarity of the two edge sets),
        ``added_edges``, ``removed_edges`` and ``node_jaccard``.

    Raises
    ------
    TypeError
        If an unsupported keyword is passed.
    """
    unknown = sorted(set(keyed) - {"keyed_by"})
    if unknown:
        raise TypeError(f"unsupported keyword argument(s): {', '.join(unknown)}")
    keyed_by = keyed.get("keyed_by")

    before = edge_set(graph_before, keyed_by=keyed_by)
    after = edge_set(graph_after, keyed_by=keyed_by)
    return {
        "edge_jaccard": _jaccard_index(before, after),
        "added_edges": len(after - before),
        "removed_edges": len(before - after),
        "node_jaccard": node_jaccard(graph_before, graph_after, keyed_by=keyed_by),
    }


def weakly_connected_components(graph: DiGraph) -> list[list[Any]]:
    """Weakly connected components, ignoring edge direction.

    Implemented with a plain undirected traversal over the graph's own
    adjacency, so ``networkx`` is not required.  An isolated node forms a
    component of its own.

    Parameters
    ----------
    graph:
        Graph to split.

    Returns
    -------
    list[list[Any]]
        Components in order of first appearance in the graph's node insertion
        order; the members of every component are likewise sorted by node
        insertion order.  The result therefore never depends on hash order.
    """
    neighbours: dict[Any, list[Any]] = {}
    for node in graph.nodes:
        seen: set[Any] = {node}
        ordered: list[Any] = []
        for neighbour in graph.successors(node):
            if neighbour in graph.nodes and neighbour not in seen:
                seen.add(neighbour)
                ordered.append(neighbour)
        for neighbour in graph.predecessors(node):
            if neighbour in graph.nodes and neighbour not in seen:
                seen.add(neighbour)
                ordered.append(neighbour)
        neighbours[node] = ordered

    position = {node: index for index, node in enumerate(graph.nodes)}
    visited: set[Any] = set()
    components: list[list[Any]] = []
    for root in graph.nodes:
        if root in visited:
            continue
        visited.add(root)
        frontier = [root]
        members: list[Any] = []
        while frontier:
            node = frontier.pop()
            members.append(node)
            for neighbour in neighbours[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    frontier.append(neighbour)
        members.sort(key=lambda key: position[key])
        components.append(members)
    return components
