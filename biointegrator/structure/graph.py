"""A small, dependency-free directed graph plus the algorithms the project needs.

Why not just use networkx?
--------------------------
Because ``core`` must stay installable with nothing but numpy, and because edge
identity has to be stable and hashable for the structural metrics
(edge-set Jaccard, graph edit distance).  ``to_networkx`` / ``from_networkx``
are provided as explicit bridges, so a networkx-based analysis is one call away
when the optional dependency is installed.

Everything here is deterministic: iteration order follows insertion order, not
hash order, so metric values are reproducible across processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.network import Network

__all__ = [
    "GraphError",
    "CycleError",
    "DiGraph",
    "digraph_from_network",
    "to_networkx",
    "from_networkx",
    "topological_sort",
    "has_cycle",
    "find_cycle",
    "strongly_connected_components",
    "condensation",
    "critical_path",
    "edge_set",
    "node_set",
]


class GraphError(Exception):
    """Raised for illegal graph operations."""


class CycleError(GraphError):
    """Raised when a DAG-only algorithm meets a cycle."""


@dataclass
class DiGraph:
    """Insertion-ordered directed graph with attribute dictionaries.

    Nodes are arbitrary hashable keys; edges are ``(u, v)`` pairs.  Multi-edges
    are not supported by :meth:`add_edge`, but ``add_edge_keyed`` allows several
    parallel edges to be distinguished by extending the edge key, which is what
    the sweep runner uses when two synapses share the same endpoints.
    """

    nodes: dict[Any, dict[str, Any]] = field(default_factory=dict)
    edges: dict[Any, dict[str, Any]] = field(default_factory=dict)
    _succ: dict[Any, list[Any]] = field(default_factory=dict, repr=False)
    _pred: dict[Any, list[Any]] = field(default_factory=dict, repr=False)
    name: str = "G"

    # ------------------------------------------------------------------ nodes
    def add_node(self, key: Any, **attrs: Any) -> Any:
        """Add or update a node and return its key."""
        if key not in self.nodes:
            self.nodes[key] = {}
            self._succ[key] = []
            self._pred[key] = []
        self.nodes[key].update(attrs)
        return key

    def add_nodes_from(self, keys: Iterable[Any], **attrs: Any) -> None:
        """Add several nodes with the same attributes."""
        for key in keys:
            self.add_node(key, **attrs)

    def has_node(self, key: Any) -> bool:
        """``True`` if the node exists."""
        return key in self.nodes

    def remove_node(self, key: Any) -> None:
        """Remove a node and every incident edge."""
        if key not in self.nodes:
            return
        for edge in list(self.edges):
            if edge[0] == key or edge[1] == key:
                self.remove_edge(edge)
        self.nodes.pop(key, None)
        self._succ.pop(key, None)
        self._pred.pop(key, None)

    def number_of_nodes(self) -> int:
        """Node count."""
        return len(self.nodes)

    # ------------------------------------------------------------------ edges
    def add_edge(self, u: Any, v: Any, **attrs: Any) -> Any:
        """Add an edge ``u -> v``; returns the edge key ``(u, v)``."""
        self.add_node(u)
        self.add_node(v)
        key = (u, v)
        if key not in self.edges:
            self.edges[key] = {}
            self._succ[u].append(v)
            self._pred[v].append(u)
        self.edges[key].update(attrs)
        return key

    def add_edge_keyed(self, key: Any, u: Any, v: Any, **attrs: Any) -> Any:
        """Add a parallel edge stored under an explicit key.

        The recorded ``source``/``target`` attributes always carry the true
        endpoints, so algorithms that only need topology can use
        :meth:`edge_endpoints` uniformly.
        """
        self.add_node(u)
        self.add_node(v)
        if key in self.edges:
            self.edges[key].update(attrs)
            return key
        self.edges[key] = {"source": u, "target": v}
        self.edges[key].update(attrs)
        self._succ[u].append(v)
        self._pred[v].append(u)
        return key

    def remove_edge(self, key: Any) -> None:
        """Remove one edge by key."""
        if key not in self.edges:
            return
        u, v = self.edge_endpoints(key)
        attrs = self.edges.pop(key)
        source = attrs.get("source", u)
        target = attrs.get("target", v)
        try:
            self._succ[source].remove(target)
        except (KeyError, ValueError):  # pragma: no cover - defensive
            pass
        try:
            self._pred[target].remove(source)
        except (KeyError, ValueError):  # pragma: no cover - defensive
            pass

    def edge_endpoints(self, key: Any) -> tuple[Any, Any]:
        """Return the ``(u, v)`` endpoints of an edge key."""
        attrs = self.edges[key]
        if "source" in attrs and "target" in attrs:
            return attrs["source"], attrs["target"]
        return key[0], key[1]

    def has_edge(self, u: Any, v: Any) -> bool:
        """``True`` if at least one edge ``u -> v`` exists."""
        return v in self._succ.get(u, ())

    def number_of_edges(self) -> int:
        """Edge count."""
        return len(self.edges)

    # ------------------------------------------------------------- adjacency
    def successors(self, key: Any) -> list[Any]:
        """Successor nodes in insertion order."""
        return list(self._succ.get(key, ()))

    def predecessors(self, key: Any) -> list[Any]:
        """Predecessor nodes in insertion order."""
        return list(self._pred.get(key, ()))

    def out_degree(self, key: Any) -> int:
        """Number of outgoing edges."""
        return len(self._succ.get(key, ()))

    def in_degree(self, key: Any) -> int:
        """Number of incoming edges."""
        return len(self._pred.get(key, ()))

    def nodes_iter(self) -> Iterator[Any]:
        """Iterate nodes in insertion order."""
        return iter(self.nodes)

    def edges_iter(self) -> Iterator[Any]:
        """Iterate edge keys in insertion order."""
        return iter(self.edges)

    def edge_weight(self, key: Any, attribute: str = "delay", default: float = 1.0) -> float:
        """Return a numeric edge attribute with a default."""
        value = self.edges[key].get(attribute, default)
        try:
            return float(value)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return default

    # ------------------------------------------------------------- transforms
    def subgraph(self, keep: Iterable[Any]) -> "DiGraph":
        """Induced subgraph on ``keep``, preserving attributes."""
        keep_set = set(keep)
        out = DiGraph(name=f"{self.name}:sub")
        for key in self.nodes:
            if key in keep_set:
                out.add_node(key, **self.nodes[key])
        for key, attrs in self.edges.items():
            u, v = self.edge_endpoints(key)
            if u in keep_set and v in keep_set:
                out.add_edge_keyed(key, u, v, **attrs)
        return out

    def copy(self) -> "DiGraph":
        """Deep-ish copy: attribute dicts are copied one level."""
        out = DiGraph(name=self.name)
        for key, attrs in self.nodes.items():
            out.add_node(key, **dict(attrs))
        for key, attrs in self.edges.items():
            u, v = self.edge_endpoints(key)
            out.add_edge_keyed(key, u, v, **dict(attrs))
        return out

    def reverse(self) -> "DiGraph":
        """Edge-reversed copy."""
        out = DiGraph(name=f"{self.name}:rev")
        for key, attrs in self.nodes.items():
            out.add_node(key, **dict(attrs))
        for key, attrs in self.edges.items():
            u, v = self.edge_endpoints(key)
            out.add_edge_keyed(key, v, u, **dict(attrs))
        return out

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, key: Any) -> bool:
        return key in self.nodes

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<DiGraph {self.name!r} nodes={len(self.nodes)} edges={len(self.edges)}>"


# ---------------------------------------------------------------------- helpers
def node_set(graph: DiGraph, *, keyed_by: str | None = None) -> set[Any]:
    """Set of node keys, optionally keyed by a node attribute instead of the key."""
    if keyed_by is None:
        return set(graph.nodes)
    return {graph.nodes[key].get(keyed_by, key) for key in graph.nodes}


def edge_set(graph: DiGraph, *, keyed_by: str | None = None) -> set[Any]:
    """Set of edges, optionally keyed by a node attribute instead of the node key.

    ``keyed_by`` maps a node to one of its attributes (for example ``"role"`` or
    ``"depth"``), which is how a learned network is compared against a reference
    topology whose node names differ.
    """
    if keyed_by is None:
        return {graph.edge_endpoints(key) for key in graph.edges}
    out: set[Any] = set()
    for key in graph.edges:
        u, v = graph.edge_endpoints(key)
        out.add((graph.nodes[u].get(keyed_by, u), graph.nodes[v].get(keyed_by, v)))
    return out


# ------------------------------------------------------------------- algorithms
def topological_sort(graph: DiGraph) -> list[Any]:
    """Kahn topological order; raises :class:`CycleError` if cyclic.

    Ties are broken by node insertion order so the result is deterministic.
    """
    indegree = {node: graph.in_degree(node) for node in graph.nodes}
    ready = [node for node in graph.nodes if indegree[node] == 0]
    order: list[Any] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for succ in graph.successors(node):
            indegree[succ] -= 1
            if indegree[succ] == 0:
                ready.append(succ)
    if len(order) != len(graph.nodes):
        raise CycleError("graph contains a cycle; topological order is undefined")
    return order


def find_cycle(graph: DiGraph) -> list[Any] | None:
    """Return one directed cycle as a node list, or ``None`` if acyclic."""
    WHITE, GREY, BLACK = 0, 1, 2
    color = {node: WHITE for node in graph.nodes}
    parent: dict[Any, Any] = {}

    for root in graph.nodes:
        if color[root] != WHITE:
            continue
        stack: list[tuple[Any, Iterator[Any]]] = [(root, iter(graph.successors(root)))]
        color[root] = GREY
        while stack:
            node, it = stack[-1]
            advanced = False
            for succ in it:
                if color[succ] == WHITE:
                    color[succ] = GREY
                    parent[succ] = node
                    stack.append((succ, iter(graph.successors(succ))))
                    advanced = True
                    break
                if color[succ] == GREY:
                    cycle = [succ]
                    cursor = node
                    while cursor != succ:
                        cycle.append(cursor)
                        cursor = parent.get(cursor, succ)
                    cycle.append(succ)
                    cycle.reverse()
                    return cycle
            if not advanced:
                color[node] = BLACK
                stack.pop()
    return None


def has_cycle(graph: DiGraph) -> bool:
    """``True`` if the graph contains a directed cycle."""
    return find_cycle(graph) is not None


def strongly_connected_components(graph: DiGraph) -> list[list[Any]]:
    """Strongly connected components (iterative Kosaraju), deterministic.

    Components are returned in reverse topological order of the condensation.
    """
    visited: set[Any] = set()
    finish_order: list[Any] = []
    insertion = {node: index for index, node in enumerate(graph.nodes)}

    for root in graph.nodes:
        if root in visited:
            continue
        stack: list[tuple[Any, Iterator[Any]]] = [(root, iter(graph.successors(root)))]
        visited.add(root)
        while stack:
            node, it = stack[-1]
            advanced = False
            for succ in it:
                if succ not in visited:
                    visited.add(succ)
                    stack.append((succ, iter(graph.successors(succ))))
                    advanced = True
                    break
            if not advanced:
                finish_order.append(node)
                stack.pop()

    assigned: set[Any] = set()
    components: list[list[Any]] = []
    for root in reversed(finish_order):
        if root in assigned:
            continue
        component: list[Any] = []
        stack = [(root, iter(graph.predecessors(root)))]
        assigned.add(root)
        while stack:
            node, it = stack[-1]
            advanced = False
            for pred in it:
                if pred not in assigned:
                    assigned.add(pred)
                    stack.append((pred, iter(graph.predecessors(pred))))
                    advanced = True
                    break
            if not advanced:
                component.append(node)
                stack.pop()
        component.sort(key=lambda key: insertion[key])
        components.append(component)
    return components


def condensation(graph: DiGraph) -> tuple[DiGraph, dict[Any, int]]:
    """Build the SCC condensation and a node -> component map.

    Parallel edges between two components are collapsed, keeping the largest
    delay, which is the relaxation that makes a longest path well defined on a
    recurrent network: a path can only traverse the two components once each.
    """
    components = strongly_connected_components(graph)
    assignment: dict[Any, int] = {}
    for index, component in enumerate(components):
        for node in component:
            assignment[node] = index
    dag = DiGraph(name=f"{graph.name}:condensed")
    for index, component in enumerate(components):
        dag.add_node(index, members=tuple(component))
    for key in graph.edges:
        u, v = graph.edge_endpoints(key)
        cu, cv = assignment[u], assignment[v]
        if cu == cv:
            continue
        attrs = graph.edges[key]
        weight = graph.edge_weight(key, "delay", 1.0)
        if dag.has_edge(cu, cv):
            dag.edges[(cu, cv)]["delay"] = max(dag.edge_weight((cu, cv)), weight)
        else:
            dag.add_edge(cu, cv, delay=weight, weight=attrs.get("weight"))
    return dag, assignment


def critical_path(
    graph: DiGraph,
    *,
    edge_weight: str = "delay",
    default_weight: float = 1.0,
    allow_cycles: bool = True,
) -> tuple[float, list[Any]]:
    """Longest delayed path through the graph.

    Returns ``(total_ticks, node_path)`` where ``total_ticks`` is the sum of the
    edge weights along the path.  For a feed-forward network built with
    ``delay=1`` per connection this is the propagation depth in ticks, i.e. the
    inference latency floor.

    Cyclic graphs (a recurrent network) are handled by condensing strongly
    connected components: the result is then exact on the condensation and the
    returned path lists one representative node per component.  Pass
    ``allow_cycles=False`` to get a :class:`CycleError` instead.
    """
    if graph.number_of_nodes() == 0:
        return 0.0, []

    working = graph
    if has_cycle(graph):
        if not allow_cycles:
            raise CycleError("critical path is undefined for a cyclic graph")
        working, assignment = condensation(graph)
        reps: dict[int, Any] = {}
        for index, attrs in working.nodes.items():
            reps[index] = attrs["members"][0]
    else:
        assignment = {}
        reps = {}

    order = topological_sort(working)
    # Outgoing edges are looked up by key, not rebuilt from (u, v): a graph built
    # from a network stores parallel edges under their own keys (the synapse id),
    # so assuming ``key == (u, v)`` would raise KeyError.
    out_edges: dict[Any, list[Any]] = {}
    for key in working.edges:
        u, _v = working.edge_endpoints(key)
        out_edges.setdefault(u, []).append(key)

    best: dict[Any, float] = {node: 0.0 for node in working.nodes}
    parent: dict[Any, Any] = {}
    for node in order:
        for key in out_edges.get(node, ()):
            u, v = working.edge_endpoints(key)
            weight = working.edge_weight(key, edge_weight, default_weight)
            candidate = best[u] + weight
            if candidate > best[v]:
                best[v] = candidate
                parent[v] = u

    if not best:
        return 0.0, []
    end = order[0]
    for node in order:
        if best[node] > best[end]:
            end = node
    total = best[end]
    path: list[Any] = [end]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    path.reverse()
    if reps:
        path = [reps.get(node, node) for node in path]
    return total, path


# ---------------------------------------------------------------------- bridges
def digraph_from_network(network: "Network") -> DiGraph:
    """Build the graph view of a :class:`~biointergator.core.network.Network`.

    Node attributes: ``label``, ``role``, ``depth``, ``excitatory``,
    ``threshold``, ``frozen``.
    Edge attributes: ``weight``, ``delay``, ``sign``, ``plastic``, ``frozen``,
    ``learnable``, ``origin``, ``synapse_id``.
    """
    graph = DiGraph(name=network.name)
    for neuron in network.iter_neurons():
        graph.add_node(
            neuron.id,
            label=neuron.label,
            role=neuron.role.name,
            depth=neuron.depth,
            excitatory=neuron.excitatory,
            threshold=neuron.threshold,
            frozen=neuron.frozen,
        )
    for synapse in network.synapses.values():
        graph.add_edge_keyed(
            synapse.id,
            synapse.pre,
            synapse.post,
            weight=synapse.weight,
            delay=synapse.delay,
            sign=synapse.sign,
            plastic=synapse.plastic,
            frozen=synapse.frozen,
            learnable=synapse.learnable,
            origin=synapse.origin.value,
            synapse_id=synapse.id,
        )
    return graph


def to_networkx(graph: DiGraph):
    """Convert to a :class:`networkx.DiGraph` (optional dependency)."""
    try:
        import networkx as nx
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "networkx is required for to_networkx(); install with "
            "`pip install biointegrator[graph]`"
        ) from exc
    out = nx.DiGraph(name=graph.name)
    for key, attrs in graph.nodes.items():
        out.add_node(key, **attrs)
    for key, attrs in graph.edges.items():
        u, v = graph.edge_endpoints(key)
        out.add_edge(u, v, key=key, **attrs)
    return out


def from_networkx(graph) -> DiGraph:
    """Convert a :class:`networkx.DiGraph` into a :class:`DiGraph`."""
    out = DiGraph(name=getattr(graph, "name", "G"))
    for node, attrs in graph.nodes(data=True):
        out.add_node(node, **attrs)
    for u, v, attrs in graph.edges(data=True):
        out.add_edge(u, v, **attrs)
    return out
