"""BioIntegrator V2 - spiking network simulator for local-rule / structure-policy research.

The package is split into three orthogonal layers that communicate only through
data structures (see ``docs/ARCHITECTURE.md``):

``biointegrator.core``
    Dynamics: neurons, synapses, delay lines, the tick engine.
``biointegrator.plasticity``
    Weight rules: eligibility accumulation plus reward modulation.
``biointegrator.growth``
    Structure policies: when to add units, what to add, how to wire and freeze.

Supporting packages are :mod:`biointegrator.structure` (graph metrics),
:mod:`biointegrator.cost` (resource and budget models),
:mod:`biointegrator.bench` (declarative tasks and the sweep runner),
:mod:`biointegrator.baselines`, :mod:`biointegrator.io` and
:mod:`biointegrator.viz`.

Note on terminology: the learning rules implemented here are *three-factor
rules* (pre-synaptic activity x post-synaptic activity x reward) with
reward-modulated local plasticity.  They are deliberately **not** called STDP,
because the V1 implementation contained no spike-timing dependence at all.
"""

from __future__ import annotations

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "__release_name__",
]

__version__ = "2.0.0"

#: Version tag written into every exported graph and every result directory.
SCHEMA_VERSION = 2

__release_name__ = "V2.0"
