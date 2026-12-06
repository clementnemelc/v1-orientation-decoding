"""Structure layer: graph operations, structural metrics and representation bounds.

Three modules, one public surface:

``graph``
    The dependency-free :class:`~biointegrator.structure.graph.DiGraph`, the
    network -> graph bridge and the graph algorithms the project needs
    (topological order, cycles, strongly connected components, critical path).
``metrics``
    Similarity and shape metrics used in every report: edge/node Jaccard,
    :func:`~biointegrator.structure.metrics.structure_jaccard` (the project's
    learned-vs-reference structural similarity), the unweighted edit-distance
    proxy, degree/depth distributions and the flat
    :func:`~biointegrator.structure.metrics.structural_summary`.
``bounds``
    Exact, rational-arithmetic representation bounds on a truth table: linear
    separability, a verified separating hyperplane, the realisable dichotomies
    and :func:`~biointegrator.structure.bounds.min_hidden_neurons`, which
    supplies the ``lower_bound`` that the project's ``bound_gap`` compares
    against.

Nothing here prints; everything logs through
:func:`biointegrator.logging_setup.get_logger`, and every result is
deterministic (insertion-ordered iteration, sorted dictionaries, no reliance on
hash order).

Note
----
``graph.__all__`` advertises a ``condensation`` name that the module does not
define (the helper is private, ``_condensation``), so this package deliberately
re-exports only the names that exist.
"""

from __future__ import annotations

from .bounds import (
    MAX_CONSTRAINTS,
    MAX_INTERMEDIATE_CONSTRAINTS,
    MAX_VARIABLES,
    bound_gap,
    is_linearly_separable,
    linear_dichotomies,
    min_hidden_neurons,
    separability_report,
    separating_hyperplane,
)
from .graph import (
    CycleError,
    DiGraph,
    GraphError,
    critical_path,
    digraph_from_network,
    edge_set,
    find_cycle,
    from_networkx,
    has_cycle,
    node_set,
    strongly_connected_components,
    to_networkx,
    topological_sort,
)
from .metrics import (
    degree_distribution,
    degree_moments,
    depth_histogram,
    edge_jaccard,
    graph_edit_distance,
    node_jaccard,
    structural_drift,
    structural_summary,
    structure_jaccard,
    weakly_connected_components,
)

__all__ = [
    # graph
    "CycleError",
    "DiGraph",
    "GraphError",
    "critical_path",
    "digraph_from_network",
    "edge_set",
    "find_cycle",
    "from_networkx",
    "has_cycle",
    "node_set",
    "strongly_connected_components",
    "to_networkx",
    "topological_sort",
    # metrics
    "degree_distribution",
    "degree_moments",
    "depth_histogram",
    "edge_jaccard",
    "graph_edit_distance",
    "node_jaccard",
    "structural_drift",
    "structural_summary",
    "structure_jaccard",
    "weakly_connected_components",
    # bounds
    "MAX_CONSTRAINTS",
    "MAX_INTERMEDIATE_CONSTRAINTS",
    "MAX_VARIABLES",
    "bound_gap",
    "is_linearly_separable",
    "linear_dichotomies",
    "min_hidden_neurons",
    "separability_report",
    "separating_hyperplane",
]
