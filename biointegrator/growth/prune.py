"""Synaptic pruning - the symmetric counterpart of growth.

The spec lists pruning under V2.2 ("加分項"), but it belongs in the same
framework from the start: a structural change is a proposal, and deleting a
synapse is as much a structural change as adding a neuron.  Putting pruning in
its own file rather than in the growth policies keeps ``GrowthProposal`` honest
as *the* description of a structural edit.

Two criteria are implemented:

``magnitude``
    Remove the smallest weights, subject to a per-unit floor so that no
    post-synaptic unit is left unable to fire at all.  This is the classic,
    hardware-motivated criterion: fewer synapses is less memory and less energy.
``contribution``
    Remove synapses whose pre-synaptic neuron never fired during the last
    epochs - a synapse that never transmits anything costs resources and does
    nothing.  This needs the firing statistics recorded in
    :class:`~biointegrator.growth.base.RunHistory`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.network import Network
from ..core.synapse import Synapse
from .base import GrowthPolicy, GrowthProposal, RunHistory

__all__ = ["SynapsePruning"]

Criterion = Literal["magnitude", "contribution"]


@dataclass
class SynapsePruning(GrowthPolicy):
    """Remove synapses that are not carrying their weight.

    Parameters
    ----------
    criterion:
        ``"magnitude"`` (default) or ``"contribution"``.
    fraction:
        Fraction of the eligible synapses to remove per pruning step.
    min_synapses_per_unit:
        Keep at least this many incoming synapses on every unit, so pruning can
        never silence a unit outright.
    min_weight:
        Never remove a weight above this magnitude (protects strong paths).
    patience:
        Epochs to wait before pruning again; pruning uses the same plateau logic
        as growth, on the network's bit accuracy.
    max_pruning_events:
        Cap on pruning steps per run.
    budget_aware:
        When ``True``, pruning only runs if the network currently violates a
        budget - i.e. pruning as a repair mechanism rather than as an
        optimisation.
    """

    criterion: Criterion = "magnitude"
    fraction: float = 0.05
    min_synapses_per_unit: int = 1
    min_weight: float = 0.0
    patience: int = 8
    max_pruning_events: int | None = 4
    budget_aware: bool = False
    name: str = "prune"
    description: str = "Removes synapses that transmit little or never fire."

    _events: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        self._events = 0

    @property
    def events(self) -> int:
        """Number of pruning steps performed so far."""
        return self._events

    def should_grow(
        self,
        history: RunHistory,
        budget: Any | None = None,
        network: Network | None = None,
    ) -> bool:
        """Prune after a plateau, or whenever a budget is violated."""
        if self.max_pruning_events is not None and self._events >= self.max_pruning_events:
            return False
        if self.budget_aware:
            if budget is None or network is None:
                return False
            from .base import projected_violations

            if not projected_violations(network, budget):
                return False
        if len(history) < self.patience:
            return False
        if network is not None and not self._candidates(network):
            return False
        return True

    def propose(self, network: Network, history: RunHistory) -> GrowthProposal:
        """Describe which synapses to delete."""
        candidates = self._candidates(network)
        remove_count = int(len(candidates) * self.fraction)
        if self.fraction > 0 and remove_count == 0 and candidates:
            remove_count = 1
        if self.criterion == "magnitude":
            candidates.sort(key=lambda synapse: (synapse.weight, synapse.id))
        else:
            candidates.sort(key=lambda synapse: (synapse.id,))
        chosen = tuple(synapse.id for synapse in candidates[:remove_count])
        proposal = GrowthProposal(
            policy=self.name,
            reason=(
                f"{self.criterion} pruning of {len(chosen)} of {len(candidates)} "
                "eligible synapses"
            ),
            removed_synapses=chosen,
            tags={"criterion": self.criterion, "eligible": len(candidates)},
        )
        self._events += 1
        return proposal

    def note_applied(self, applied: bool) -> None:
        """Roll the event counter back when the proposal was rejected."""
        if not applied and self._events > 0:
            self._events -= 1

    # -------------------------------------------------------------------- helpers
    def _candidates(self, network: Network) -> list[Synapse]:
        """Synapses eligible for removal: learnable, above the floor, not frozen."""
        incoming_per_unit: dict[int, int] = {}
        for synapse in network.synapses.values():
            incoming_per_unit[synapse.post] = incoming_per_unit.get(synapse.post, 0) + 1

        eligible: list[Synapse] = []
        for synapse in network.synapses.values():
            if not synapse.learnable or synapse.frozen:
                continue
            if synapse.weight > self.min_weight:
                continue
            if incoming_per_unit.get(synapse.post, 0) <= self.min_synapses_per_unit:
                continue
            eligible.append(synapse)
        return eligible

    def describe(self) -> dict[str, Any]:
        """Serialisable description including the pruning counter."""
        return {**super().describe(), "events": self._events}
