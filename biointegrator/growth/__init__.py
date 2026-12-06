"""Growth layer: structural policies expressed as data.

Public API
----------
:class:`GrowthPolicy`
    Decides *when* to change structure and *what* to change.
:class:`GrowthProposal`
    The change itself: new neurons, new synapses, removals, delay updates and
    freeze lists.  Pure data - a proposal can be inspected, serialised and tested
    without touching a network.
:func:`apply_proposal`
    The single place that mutates a network for structural reasons, and the
    single place a budget is enforced.
:class:`RunHistory`
    What a policy may look at: per-epoch, per-unit outcomes plus the growth log.

Policies
--------
=============== ==========================================================
name            policy
=============== ==========================================================
``none``        no structure change (fixed topology)
``residual_cascade`` greedy residual-driven growth with freezing (P2, main)
``v1_evolution`` V1's fixed-round targeted growth, for regression testing
``layerwise``   appends a whole hidden layer
``prune``       removes synapses that transmit little
=============== ==========================================================
"""

from __future__ import annotations

import re as _re
from typing import Any

from .base import (
    EpochRecord,
    FreezeSpec,
    GrowthPolicy,
    GrowthProposal,
    GrowthReport,
    NeuronSpec,
    RunHistory,
    SynapseSpec,
    UnitOutcome,
    apply_proposal,
    hidden_depth_for,
    projected_violations,
)
from .layerwise import LayerwiseGrowth
from .prune import SynapsePruning
from .residual import ResidualCascadeGrowth

__all__ = [
    "EpochRecord",
    "FreezeSpec",
    "GrowthPolicy",
    "GrowthProposal",
    "GrowthReport",
    "NeuronSpec",
    "RunHistory",
    "SynapseSpec",
    "UnitOutcome",
    "apply_proposal",
    "hidden_depth_for",
    "projected_violations",
    "LayerwiseGrowth",
    "SynapsePruning",
    "ResidualCascadeGrowth",
    "NoGrowth",
    "GROWTH_POLICIES",
    "make_growth_policy",
    "parse_growth_spec",
    "available_growth_policies",
]


class NoGrowth(GrowthPolicy):
    """Fixed topology: never change the structure.

    This is the control condition for "same rule, same topology, no growth", and
    it is what the ``fixed_topology`` baseline uses.
    """

    name = "none"
    description = "Fixed topology; no neurons or synapses are ever added."

    def should_grow(
        self,
        history: RunHistory,
        budget: Any | None = None,
        network: Any | None = None,
    ) -> bool:
        """Always ``False``: this policy never grows.

        ``budget`` and ``network`` are accepted so that every policy shares one
        signature and the runner can call them uniformly.
        """
        return False

    def propose(self, network: Any, history: RunHistory) -> GrowthProposal:
        """Return an empty proposal."""
        return GrowthProposal(policy=self.name, reason="fixed topology")


#: Registry of growth policies, mirroring the rule registry so that a sweep can
#: name a policy in configuration instead of in code.  Only canonical names live
#: here; everything else is an alias.
GROWTH_POLICIES: dict[str, Any] = {
    "none": NoGrowth,
    "residual_cascade": ResidualCascadeGrowth,
    "plateau_evolution": ResidualCascadeGrowth.plateau_evolution,
    "v1_evolution": ResidualCascadeGrowth.v1_evolution,
    "layerwise": LayerwiseGrowth,
    "prune": SynapsePruning,
}

#: Aliases accepted in configuration files and on the command line.
_GROWTH_ALIASES: dict[str, str] = {
    "fixed": "none",
    "static": "none",
    "off": "none",
    "cascade": "residual_cascade",
    "residual": "residual_cascade",
    "plateau": "plateau_evolution",
    "layer": "layerwise",
    "pruning": "prune",
    "v1": "v1_evolution",
}


def _coerce_scalar(text: str) -> Any:
    """Best-effort scalar coercion for command-line overrides."""
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"none", "null"}:
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def parse_growth_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Split ``"residual_cascade:patience=5;warmup_epochs=0"`` into name and overrides.

    Deliberately the same syntax as a rule spec
    (:func:`biointegrator.plasticity.parse_rule_spec`), semicolons included, so that
    one habit configures both axes.  The implementations are separate because the
    growth layer must not import the plasticity layer.  A comma works too when the
    spec is passed as a single argument, but the semicolon is the recommended form
    because a comma also separates list elements elsewhere on the command line.
    """
    text = spec.strip()
    if not text:
        raise ValueError("empty growth specification")
    if ":" not in text:
        return text, {}
    name, _, tail = text.partition(":")
    overrides: dict[str, Any] = {}
    for chunk in _re.split(r"[;,]", tail):
        if not chunk.strip():
            continue
        key, separator, value = chunk.partition("=")
        if not separator:
            raise ValueError(f"malformed growth override {chunk!r}; expected key=value")
        overrides[key.strip()] = _coerce_scalar(value.strip())
    return name.strip(), overrides


def make_growth_policy(name: str | None, **options: Any) -> GrowthPolicy:
    """Instantiate a growth policy by name, with optional inline overrides.

    Parameters
    ----------
    name:
        Registered name or alias, optionally followed by ``key=value`` overrides
        after a colon - for example ``"residual_cascade:patience=5"`` or
        ``"plateau_evolution:growth_interval=20"``.  ``None`` means :class:`NoGrowth`.
    **options:
        Constructor overrides, merged on top of any inline ones.  Unknown policy
        names and unknown parameters both raise, so a typo in a sweep configuration
        fails loudly instead of silently doing nothing.
    """
    if name is None:
        return NoGrowth()
    key, inline = parse_growth_spec(name)
    key = _GROWTH_ALIASES.get(key.lower(), key.lower())
    if key not in GROWTH_POLICIES:
        raise KeyError(
            f"unknown growth policy {name!r}; available: {sorted(GROWTH_POLICIES)} "
            f"(aliases: {sorted(_GROWTH_ALIASES)})"
        )
    builder = GROWTH_POLICIES[key]
    try:
        return builder(**{**inline, **options})
    except TypeError as exc:
        raise TypeError(
            f"invalid option for growth policy {name!r}: {exc}; see the policy's "
            "docstring for the accepted parameters"
        ) from exc


def available_growth_policies() -> list[str]:
    """Sorted canonical policy names."""
    return sorted(GROWTH_POLICIES)
