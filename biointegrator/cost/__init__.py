"""Resource, budget and hardware-mapping models (the project's "cost" layer).

The three modules answer three separate questions and must not be conflated:

``budget``
    *May this network spend what the study allows?*  Limits are project-chosen
    parameters; breaches are reported as data, never raised.
``estimator``
    *What does this network cost?*  Counts, fan-in/fan-out, latency in ticks,
    spikes per inference, learnable-synapse ratio and a documented,
    dimensionless energy **proxy** (never a measured energy).
``mapping``
    *Could a specified neuromorphic chip hold it?*  A capacity and latency
    sanity check against a :class:`ChipSpec` whose every number carries a
    citation; no place-and-route and no NoC simulation.

Traceability rule (project spec): every number must be a traceable parameter.
Hardware figures are never invented here - :class:`ChipSpec` rejects an empty
``source``, and no built-in chip specification is shipped (see
:data:`UNVERIFIED_CHIP_FIELDS`).
"""

from __future__ import annotations

from .budget import (
    DEFAULT_BUDGETS,
    Budget,
    BudgetReport,
    check_budget,
    check_network_budget,
)
from .estimator import (
    CostEstimator,
    CostReport,
    default_estimator,
    estimate_with_budget,
    synaptic_events,
)
from .mapping import (
    UNVERIFIED_CHIP_FIELDS,
    ChipSpec,
    MappingReport,
    mapping_feasible,
    mapping_report,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "UNVERIFIED_CHIP_FIELDS",
    "Budget",
    "BudgetReport",
    "ChipSpec",
    "CostEstimator",
    "CostReport",
    "MappingReport",
    "check_budget",
    "check_network_budget",
    "default_estimator",
    "estimate_with_budget",
    "mapping_feasible",
    "mapping_report",
    "synaptic_events",
]
