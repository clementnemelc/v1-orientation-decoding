"""Whole-layer growth.

The simplest structural policy: when the network has plateaued, append a fixed
number of hidden units as one new layer between the last hidden layer and the
outputs, wired from every deeper-source neuron and to every output unit.

It exists for two reasons.  First, it is the honest "grow a block" control
condition against the residual cascade's one-unit-at-a-time greed: if a policy
that adds a whole layer at once performs as well, the residual targeting is not
earning its keep.  Second, some tasks (a full adder is the classic case) do not
need targeting at all - they need breadth in a single new layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.network import Network
from ..core.neuron import Role
from ..core.synapse import SynapseOrigin
from .base import (
    FreezeSpec,
    GrowthPolicy,
    GrowthProposal,
    NeuronSpec,
    RunHistory,
    SynapseSpec,
    projected_violations,
)

__all__ = ["LayerwiseGrowth"]


@dataclass
class LayerwiseGrowth(GrowthPolicy):
    """Append a whole hidden layer when the outputs plateau.

    Parameters
    ----------
    layer_size:
        Number of units in the new layer.  Must be even when
        ``alternate_sign`` is enabled, so that excitatory and inhibitory units
        are added in equal numbers (the two-wave engine makes one inhibitory
        coincidence detector worth several excitatory units).
    alternate_sign:
        Alternate excitatory and inhibitory units.
    threshold_exc, threshold_inh:
        Thresholds for the two kinds of units.
    input_weight_range, output_weight_range:
        Weight ranges for the incoming and outgoing wiring.
    delay:
        Transmission delay of the new synapses.
    patience, tolerance, min_accuracy, growth_interval, max_growth_events:
        Growth trigger, as in :class:`~biointergator.growth.residual.ResidualCascadeGrowth`.
    freeze_existing:
        Freeze everything older than the new layer (keeps the cascade property
        that only the newest layer learns).
    """

    layer_size: int = 2
    alternate_sign: bool = True
    threshold_exc: float = 0.5
    threshold_inh: float = 0.8
    input_weight_range: tuple[float, float] = (0.30, 0.60)
    output_weight_range: tuple[float, float] = (0.30, 0.60)
    delay: int = 1
    delay_line_size: int = 20
    patience: int = 8
    tolerance: float = 0.0
    min_accuracy: float = 1.0
    growth_interval: int = 4
    max_growth_events: int | None = 4
    freeze_existing: bool = False
    round_decimals: int | None = 2
    name: str = "layerwise"
    description: str = "Appends a whole hidden layer when the outputs plateau."

    _events: int = field(default=0, init=False, repr=False)
    _last_growth_epoch: int = field(default=-1, init=False, repr=False)

    def reset(self) -> None:
        self._events = 0
        self._last_growth_epoch = -1

    def should_grow(
        self,
        history: RunHistory,
        budget: Any | None = None,
        network: Network | None = None,
    ) -> bool:
        """Grow when every unlocked output unit has plateaued."""
        if self.max_growth_events is not None and self._events >= self.max_growth_events:
            return False
        if len(history) - 1 - self._last_growth_epoch < max(1, self.growth_interval):
            return False
        failing = history.failing_units(min_accuracy=self.min_accuracy)
        if not failing:
            return False
        if not all(
            history.stalled(outcome.unit_id, self.patience, self.tolerance)
            for outcome in failing
        ):
            return False
        if network is not None and budget is not None:
            sources = sum(
                1
                for neuron in network.neurons.values()
                if neuron.role in (Role.INPUT, Role.HIDDEN)
            )
            outputs = len(network.output_neurons())
            extra_synapses = self.layer_size * (sources + outputs)
            if projected_violations(
                network,
                budget,
                extra_neurons=self.layer_size,
                extra_synapses=extra_synapses,
            ):
                return False
        return True

    def propose(self, network: Network, history: RunHistory) -> GrowthProposal:
        """Describe the new layer in full: units, incoming and outgoing wiring."""
        if self.alternate_sign and self.layer_size % 2 != 0:
            raise ValueError(
                "layer_size must be even when alternate_sign is enabled, so that "
                "excitatory and inhibitory units are added in equal numbers"
            )
        output_depths = [
            depth
            for depth, ids in sorted(network.layers.items())
            if any(network.neurons[nid].role is Role.OUTPUT for nid in ids)
        ]
        first_output = min(output_depths) if output_depths else max(network.layers) + 1
        depth = first_output - 1
        while depth in network.layers and depth > 0:
            depth -= 1
        if depth <= 0:
            depth = first_output

        sources = [
            neuron.id
            for neuron in network.iter_neurons()
            if neuron.role in (Role.INPUT, Role.HIDDEN)
        ]
        outputs = [neuron.id for neuron in network.output_neurons()]

        proposal = GrowthProposal(
            policy=self.name,
            reason=f"layer of {self.layer_size} units at depth {depth}",
        )
        for index in range(self.layer_size):
            excitatory = (not self.alternate_sign) or index % 2 == 0
            key = f"Layer{self._events}_Hid{index}_{'Exc' if excitatory else 'Inh'}"
            proposal.new_neurons.append(
                NeuronSpec(
                    depth=depth,
                    role=Role.HIDDEN,
                    excitatory=excitatory,
                    threshold=self.threshold_exc if excitatory else self.threshold_inh,
                    label=key,
                    key=key,
                    delay_line_size=max(self.delay_line_size, self.delay),
                )
            )
            for source_id in sources:
                proposal.new_synapses.append(
                    SynapseSpec(
                        pre=source_id,
                        post=key,
                        weight=self._draw(network, self.input_weight_range),
                        delay=self.delay,
                        origin=SynapseOrigin.GROWN,
                    )
                )
            for output_id in outputs:
                proposal.new_synapses.append(
                    SynapseSpec(
                        pre=key,
                        post=output_id,
                        weight=self._draw(network, self.output_weight_range),
                        delay=self.delay,
                        origin=SynapseOrigin.GROWN,
                    )
                )
        if self.freeze_existing:
            proposal.freeze = FreezeSpec(all_existing=True)
        proposal.tags = {
            "depth": depth,
            "units": self.layer_size,
            "sources": len(sources),
            "outputs": len(outputs),
        }
        self._events += 1
        self._last_growth_epoch = len(history) - 1
        return proposal

    def note_applied(self, applied: bool) -> None:
        """Roll the event counter back when the proposal was rejected."""
        if not applied and self._events > 0:
            self._events -= 1
            self._last_growth_epoch = -1

    def _draw(self, network: Network, weight_range: tuple[float, float]) -> float:
        """Draw an initial weight from the network's own generator."""
        lo, hi = weight_range
        value = float(network.rng.uniform(lo, hi))
        if self.round_decimals is not None:
            value = round(value, self.round_decimals)
        return value

    def describe(self) -> dict[str, Any]:
        """Serialisable description including the growth counter."""
        return {**super().describe(), "events": self._events}
