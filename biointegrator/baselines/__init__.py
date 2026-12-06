"""Baselines: complete competitors to the project's own rule/policy combination.

Every baseline builds its own network and returns the same
:class:`~biointegrator.baselines.base.BaselineResult`, so the report can place
them in one table next to the learned configurations.

Importing this package registers the concrete baselines, which is why the sweep
runner can look them up by name:

``handwired``
    Manually wired half/full adder circuits; nothing is learned.
``fixed_topology``
    A fixed, fully plastic feed-forward topology trained by the same local rule
    with no growth.

``bptt`` is an optional extra (it needs a differentiable simulator) and is
imported defensively: a missing module or a missing optional dependency is
logged at debug level instead of breaking every consumer of this package.
"""

from __future__ import annotations

from ..logging_setup import get_logger
from . import fixed_topology, handwired
from .base import (
    Baseline,
    BaselineResult,
    available_baselines,
    get_baseline,
    register_baseline,
)
from .fixed_topology import FixedTopologyBaseline, build_fixed_topology
from .handwired import (
    HandwiredBaseline,
    build_full_adder,
    build_half_adder,
    build_v1_multiplier,
)

try:  # pragma: no cover - depends on a concurrently written optional module
    from . import bptt  # noqa: F401
except ImportError as exc:  # pragma: no cover - optional dependency
    get_logger(__name__).debug("optional baseline 'bptt' is unavailable: %s", exc)

__all__ = [
    "Baseline",
    "BaselineResult",
    "FixedTopologyBaseline",
    "HandwiredBaseline",
    "available_baselines",
    "build_fixed_topology",
    "build_full_adder",
    "build_half_adder",
    "build_v1_multiplier",
    "fixed_topology",
    "get_baseline",
    "handwired",
    "register_baseline",
]
