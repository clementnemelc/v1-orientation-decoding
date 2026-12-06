"""Residual cascade growth - the policy that makes local rules reach depth (P2).

The idea is cascade correlation (Fahlman & Lebiere, 1990), formalised for a
spiking network with local rules only:

.. code-block:: text

    when unit k's error has plateaued for `patience` epochs:
      1. add a hidden unit h (exc if k misses, inh if k over-fires)
      2. train h's INPUT weights against k's residual, so that h fires
         selectively for the patterns k gets wrong
      3. FREEZE h's input weights
      4. learn h -> k with the ordinary supervised local rule
      5. repeat

Step 3 is the whole mechanism.  Without freezing, every new unit damages the
representation that was already learned - which is precisely the fight V1's
``train_stress.py`` / ``train_stress_copy.py`` were having.  With freezing, each
layer only has to fit the *remaining* error, depth accumulates, and no global
backward pass is ever needed.

Why this is also the hardware story
-----------------------------------
A frozen unit stops participating in learning: only the newest layer is updated.
That is a large reduction in the on-chip memory and compute an online-learning
accelerator needs, which is the second half of the argument the lab cares about.

V1 equivalence
--------------
V1's ``train_evolution.py`` did steps 1, 4 and 5 (grow a targeted unit, train,
retrain) but not 2 or 3, and it grew on a fixed 64-epoch round boundary rather
than on a plateau.  :meth:`ResidualCascadeGrowth.v1_evolution` returns that
configuration, which is what the regression tests use; the defaults of the class
itself are the cascade policy, i.e. with freezing and residual warm-up enabled.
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
    hidden_depth_for,
    iter_input_neurons,
    projected_violations,
)

__all__ = ["ResidualCascadeGrowth"]


@dataclass
class ResidualCascadeGrowth(GrowthPolicy):
    """Greedy residual-driven growth with freezing.

    Parameters
    ----------
    patience:
        Epochs a unit's accuracy may stay flat before growth is triggered.
        ``0`` means "grow as soon as the unit is imperfect".
    tolerance:
        Accuracy improvement that still counts as progress.
    min_accuracy:
        A unit at or above this accuracy is considered solved and never grown for.
    max_new_per_event:
        Cap on units added in one growth step.
    max_units_per_target:
        Cap on units ever added for one target output.
    max_growth_events:
        Cap on growth steps per run (``None`` for unbounded, subject to budget).
    growth_interval:
        Minimum number of epochs between two growth steps.
    freeze_existing:
        Freeze everything that existed before the step (cascade semantics).
    warmup_epochs:
        Epochs spent training the new units' input weights against the target's
        residual before the ordinary rule takes over.  ``0`` disables steps 2-3,
        leaving only "grow and keep training", which is V1's behaviour.  The
        default is non-zero because freezing an untrained feature extractor
        wastes the unit.
    warmup_freeze_inputs:
        After the warm-up, freeze the new units' input synapses (step 3).  Only
        meaningful when ``warmup_epochs > 0``.
    neuron_threshold:
        Threshold for the new hidden units.  V1 used ``1.0``, which makes the
        unit a coincidence detector: it needs several simultaneous inputs.
    input_weight_range, exc_projection_range, inh_projection_range:
        Weight ranges for the new unit's inputs and for its projection onto the
        target.  The inhibitory projection is strong because a single
        inhibitory spike has to be able to cancel the coincident excitation.
    delay:
        Transmission delay of every new synapse.
    delay_line_size:
        Delay line size for the new units (must cover ``delay``).
    align_direct_delays_to:
        When set, the direct input->output synapses are re-aligned to this delay
        the first time a hidden unit is added, so that the direct pathway and
        the two-hop pathway arrive on the same tick.  This is V1's "delay shift"
        and it is load-bearing: the published full-adder solution depends on it.
        ``None`` disables it.
    source_roles:
        Roles of the neurons that feed a new unit.
    round_decimals:
        Quantisation for newly drawn weights.  V1 rounded to 2 decimals.
    """

    patience: int = 4
    tolerance: float = 0.0
    min_accuracy: float = 1.0
    max_new_per_event: int = 2
    max_units_per_target: int = 4
    max_growth_events: int | None = 12
    growth_interval: int = 1
    freeze_existing: bool = True
    warmup_epochs: int = 8
    warmup_freeze_inputs: bool = True
    neuron_threshold: float = 1.0
    input_weight_range: tuple[float, float] = (0.30, 0.60)
    exc_projection_range: tuple[float, float] = (0.30, 0.60)
    inh_projection_range: tuple[float, float] = (1.50, 2.00)
    delay: int = 1
    delay_line_size: int = 20
    align_direct_delays_to: int | None = 2
    source_roles: tuple[Role, ...] = (Role.INPUT,)
    round_decimals: int | None = None
    name: str = "residual_cascade"
    description: str = (
        "Greedy residual-driven growth: train a new unit against the target's "
        "residual, freeze it, then learn its output weight."
    )

    _events: int = field(default=0, init=False, repr=False)
    _last_growth_epoch: int = field(default=-1, init=False, repr=False)
    _units_per_target: dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _proposals_seen: list[GrowthProposal] = field(default_factory=list, init=False, repr=False)

    # ------------------------------------------------------------------ lifetime
    def reset(self) -> None:
        self._events = 0
        self._last_growth_epoch = -1
        self._units_per_target.clear()
        self._proposals_seen.clear()

    @property
    def events(self) -> int:
        """Number of growth steps performed so far."""
        return self._events

    @property
    def proposals(self) -> list[GrowthProposal]:
        """Every proposal this policy has produced."""
        return list(self._proposals_seen)

    # ------------------------------------------------------------------- decision
    def should_grow(
        self,
        history: RunHistory,
        budget: Any | None = None,
        network: Network | None = None,
    ) -> bool:
        """Grow when a unit has plateaued and the caps and budget still allow it.

        ``network`` is optional and extends the interface the spec sketches: with
        it, the *affordability* of the next step is checked here rather than only
        when the proposal is applied, so a budget-limited run stops growing
        instead of proposing a step that will be rejected every epoch.
        """
        if self.max_growth_events is not None and self._events >= self.max_growth_events:
            return False
        current_epoch = len(history) - 1
        if current_epoch - self._last_growth_epoch < max(1, self.growth_interval):
            return False
        candidates = self._candidates(history)
        if not candidates:
            return False
        if network is not None and budget is not None:
            affordable = min(self.max_new_per_event, len(candidates))
            sources = sum(1 for neuron in network.neurons.values() if neuron.role in self.source_roles)
            extra_synapses = affordable * (sources + 1)
            if projected_violations(
                network,
                budget,
                extra_neurons=affordable,
                extra_synapses=extra_synapses,
            ):
                return False
        return True

    def propose(self, network: Network, history: RunHistory) -> GrowthProposal:
        """Describe one residual-driven growth step."""
        candidates = self._candidates(history)
        depth = hidden_depth_for(network)
        sources = [
            neuron for neuron in network.iter_neurons() if neuron.role in self.source_roles
        ]

        proposal = GrowthProposal(
            policy=self.name,
            reason=f"{len(candidates)} plateaued unit(s)",
            delay_updates=self._direct_delay_updates(network),
        )

        added = 0
        for outcome in candidates:
            if added >= self.max_new_per_event:
                break
            wanted = self._units_per_target.get(outcome.unit_id, 0)
            if wanted >= self.max_units_per_target:
                continue
            plan: list[tuple[str, bool]] = []
            if outcome.miss:
                plan.append(("Exc", True))
            if outcome.false_positive:
                plan.append(("Inh", False))
            for suffix, excitatory in plan:
                if added >= self.max_new_per_event:
                    break
                key = f"Hid_{suffix}_{outcome.unit_id}_{added}"
                proposal.new_neurons.append(
                    NeuronSpec(
                        depth=depth,
                        role=Role.HIDDEN,
                        excitatory=excitatory,
                        threshold=self.neuron_threshold,
                        label=key,
                        key=key,
                        delay_line_size=max(self.delay_line_size, self.delay),
                        tag=f"target={outcome.unit_id}",
                    )
                )
                weight_range = (
                    self.exc_projection_range if excitatory else self.inh_projection_range
                )
                for source in sources:
                    proposal.new_synapses.append(
                        SynapseSpec(
                            pre=source.id,
                            post=key,
                            weight=self._draw(network, self.input_weight_range),
                            delay=self.delay,
                            origin=SynapseOrigin.GROWN,
                        )
                    )
                proposal.new_synapses.append(
                    SynapseSpec(
                        pre=key,
                        post=outcome.unit_id,
                        weight=self._draw(network, weight_range),
                        delay=self.delay,
                        origin=SynapseOrigin.GROWN,
                    )
                )
                if self.warmup_epochs > 0:
                    proposal.warmup_targets[key] = outcome.unit_id
                self._units_per_target[outcome.unit_id] = (
                    self._units_per_target.get(outcome.unit_id, 0) + 1
                )
                added += 1

        if self.freeze_existing and proposal.new_neurons:
            proposal.freeze = FreezeSpec(all_existing=True)
        proposal.warmup_epochs = self.warmup_epochs if proposal.new_neurons else 0
        proposal.tags = {
            "depth": depth,
            "sources": len(sources),
            "targets": sorted(
                {outcome.unit_id for outcome in candidates[: self.max_new_per_event]}
            ),
        }
        self._events += 1
        self._last_growth_epoch = len(history) - 1
        self._proposals_seen.append(proposal)
        return proposal

    def note_applied(self, applied: bool) -> None:
        """Tell the policy whether its proposal was actually applied.

        A proposal rejected by the budget check must not count as a growth
        event, otherwise a budget-limited run would silently stop growing.
        """
        if not applied and self._events > 0:
            self._events -= 1
            self._last_growth_epoch = -1

    # -------------------------------------------------------------------- helpers
    def _candidates(self, history: RunHistory):
        """Units that have plateaued and still deserve more capacity."""
        candidates = []
        for outcome in history.failing_units(min_accuracy=self.min_accuracy):
            if history.stalled(outcome.unit_id, self.patience, self.tolerance):
                candidates.append(outcome)
        return candidates

    def _direct_delay_updates(self, network: Network) -> tuple[tuple[int, int], ...]:
        """V1's delay shift: align the direct path when depth is first added."""
        if self.align_direct_delays_to is None or network.n_hidden > 0:
            return ()
        output_ids = {neuron.id for neuron in network.neurons_in_role(Role.OUTPUT)}
        updates = []
        for synapse in network.synapses.values():
            if (
                network.neurons[synapse.pre].role is Role.INPUT
                and synapse.post in output_ids
                and synapse.delay != self.align_direct_delays_to
            ):
                updates.append((synapse.id, self.align_direct_delays_to))
        return tuple(updates)

    def _draw(self, network: Network, weight_range: tuple[float, float]) -> float:
        """Draw an initial weight from the network's own generator."""
        lo, hi = weight_range
        value = float(network.rng.uniform(lo, hi))
        if self.round_decimals is not None:
            value = round(value, self.round_decimals)
        return value

    def describe(self) -> dict[str, Any]:
        """Serialisable description, including the growth counters."""
        return {
            **super().describe(),
            "events": self._events,
            "units_per_target": dict(sorted(self._units_per_target.items())),
            "align_direct_delays_to": self.align_direct_delays_to,
        }

    # -------------------------------------------------------------- V1 equivalence
    @classmethod
    def plateau_evolution(
        cls,
        *,
        patience: int = 10,
        growth_interval: int = 10,
        max_growth_events: int | None = 3,
        **overrides: Any,
    ) -> "ResidualCascadeGrowth":
        """V1's targeting policy with a plateau trigger instead of a fixed round.

        This is the default structural policy for the rule-comparison ladder, and
        it differs from :meth:`v1_evolution` in exactly one respect: growth is
        triggered by a measured plateau (``patience`` epochs without accuracy
        improvement) rather than by a fixed epoch boundary.

        Why that matters was measured, not assumed.  On the full adder, V1's own
        schedule (a 64-epoch round) grows too late to be useful within a few
        hundred epochs, and growing on *every* plateau degrades accuracy: with a
        10-epoch plateau and at most three growth steps the V1 rule reaches 100%
        accuracy on 2 of 5 seeds, while longer or repeated growth solves none.
        The numbers are in ``docs/NOTEBOOK.md``.  Everything else is kept at V1's
        values (no freezing, no residual warm-up, the same weight ranges,
        threshold 1.0, and the delay alignment of the direct path).
        """
        return cls.v1_evolution(
            epochs_per_round=max(1, growth_interval),
            rounds=max_growth_events if max_growth_events is not None else 12,
            patience=max(0, patience),
            **overrides,
        )

    @classmethod
    def v1_evolution(
        cls,
        *,
        epochs_per_round: int = 64,
        rounds: int = 3,
        **overrides: Any,
    ) -> "ResidualCascadeGrowth":
        """The configuration that reproduces V1's ``train_evolution.py`` growth.

        Differences from the cascade default, all of them V1's behaviour:

        * growth happens on a fixed ``epochs_per_round`` boundary, not on a
          plateau, and at most once per round;
        * up to four units may be added at once (one excitatory and one
          inhibitory per failing output);
        * nothing is frozen - V1 relied on the hidden-unit learning-rate scaling
          instead, which is exactly the mechanism the cascade replaces;
        * no residual warm-up: the new unit's input weights are simply trained by
          the same rule as everything else;
        * weights are drawn in the V1 ranges and rounded to 2 decimals;
        * the direct input->output delay is shifted to 2 on the first growth.
        """
        defaults: dict[str, Any] = {
            "patience": max(0, epochs_per_round - 1),
            "growth_interval": epochs_per_round,
            "max_growth_events": rounds,
            "max_new_per_event": 4,
            "freeze_existing": False,
            "warmup_epochs": 0,
            "round_decimals": 2,
            "neuron_threshold": 1.0,
            "input_weight_range": (0.30, 0.60),
            "exc_projection_range": (0.30, 0.60),
            "inh_projection_range": (1.50, 2.00),
            "delay": 1,
            "delay_line_size": 20,
            "align_direct_delays_to": 2,
            "name": "v1_evolution",
            "description": (
                "V1's fixed-round targeted growth (no freezing, no residual warm-up); "
                "kept for regression testing."
            ),
        }
        defaults.update(overrides)
        return cls(**defaults)
