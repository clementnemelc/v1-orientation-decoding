"""Dynamics core: neurons, synapses, delay lines, network container, tick engine.

Nothing in this package knows about learning rules or growth policies.  The
only cross-package dependency is a lazy import of
:mod:`biointegrator.structure.graph` from :meth:`Network.to_graph`.
"""

from __future__ import annotations

from .delay_line import DelayLine
from .engine import PhaseOrder, TickStats, step_tick
from .neuron import Neuron, NeuronState, Role
from .network import DegreeStats, Network
from .params import NeuronParams, SimParams, SimState, SynapseParams
from .synapse import Synapse, SynapseOrigin

__all__ = [
    "DelayLine",
    "DegreeStats",
    "Network",
    "Neuron",
    "NeuronParams",
    "NeuronState",
    "PhaseOrder",
    "Role",
    "SimParams",
    "SimState",
    "Synapse",
    "SynapseOrigin",
    "SynapseParams",
    "TickStats",
    "step_tick",
]
