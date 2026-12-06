"""Generalised homeostatic scaling.

V1's ``homeostatic_scale`` (``functions.py:435-481``) was a workaround for a
hole in its own rule: a silent unit was never punished, so a unit that fell
silent could never recover, and the patch was to multiply its input weights by
``1.2`` after five silent epochs.  It had three problems, all fixed here:

* it could only be applied to the output layer, because it took ``output_layer``
  as an argument and read ``neuron["in_conns"]`` directly (V1 debt D8);
* it only ever *amplified* - there was no way to calm an over-excited unit;
* it lived inside the weight rule, entangling two different mechanisms in one
  class (V1 debt D8 again, and the reason the rule could not be swapped).

In V2 scaling is a :class:`~biointegrator.plasticity.base.Rule` of its own.  It
can target any set of roles and depths, it can be composed with any weight rule,
and it can both amplify and attenuate.  It acts at **epoch** granularity, which
is why it uses the :meth:`Rule.end_epoch` hook.

Two triggers are available:

``SILENCE`` (default, V1-compatible)
    A unit that did not fire at all for ``n_silent`` consecutive epochs has its
    excitatory input weights multiplied by ``scale``.
``ERROR_RATE``
    A unit whose error rate over the epoch exceeds ``error_threshold`` is
    scaled - this is the prescription from the research plan (modification 6:
    "trigger on the unit's error rate, not on bare silence").

Independently of the trigger, ``attenuate_persistent_error`` reduces the input
weights of a unit that fired but was nevertheless always wrong, which is the
missing "scale down" direction V1 never had.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..core.neuron import Neuron, Role
from ..core.network import Network
from .base import EpochContext, EpochStats, Rule, TrialContext, UpdateStats, scale_synapse

__all__ = ["HomeostasisTrigger", "HomeostaticScaling"]


class HomeostasisTrigger(str, Enum):
    """What makes a unit's input weights get rescaled."""

    #: Consecutive fully-silent epochs (V1 behaviour).
    SILENCE = "silence"
    #: Epoch error rate above a threshold (research-plan prescription).
    ERROR_RATE = "error_rate"


@dataclass
class HomeostaticScaling(Rule):
    """Epoch-level synaptic scaling, applicable to any role and depth.

    Parameters
    ----------
    n_silent:
        Consecutive silent epochs required by the ``SILENCE`` trigger.
    scale:
        Amplification factor (> 1 makes a unit easier to excite).
    trigger:
        See :class:`HomeostasisTrigger`.
    error_threshold:
        Error rate at which the ``ERROR_RATE`` trigger fires.
    roles:
        Roles this rule may touch.  Defaults to output and hidden units, which
        is the union of what V1's two call sites covered.
    depths:
        Optional explicit depth filter (``None`` means every depth).
    excitatory_only:
        Only scale excitatory input synapses, as V1 did.
    attenuate_persistent_error:
        When a unit fires yet is always wrong, multiply its input weights by
        ``1 / scale`` instead of amplifying them.  This is the "calm down"
        direction V1 lacked; without it, an over-excited unit is helped in the
        wrong direction by every trigger.
    w_min, w_max:
        Bounds the scaled weight is clamped into.
    round_decimals:
        Quantisation after scaling.  Defaults to ``2`` because V1 wrote
        ``round(min(w_max, w * scale), 2)``; set ``None`` for full precision.
    """

    n_silent: int = 5
    scale: float = 1.2
    trigger: HomeostasisTrigger = HomeostasisTrigger.SILENCE
    error_threshold: float = 0.25
    roles: tuple[Role, ...] = (Role.OUTPUT, Role.HIDDEN)
    depths: tuple[int, ...] | None = None
    excitatory_only: bool = True
    attenuate_persistent_error: bool = False
    w_min: float = 0.0
    w_max: float = 1.0
    round_decimals: int | None = 2
    record_changes: bool = False
    name: str = "homeostasis"
    description: str = (
        "Epoch-level synaptic scaling: amplifies units that stay silent or keep "
        "failing, optionally attenuates units that fire but are always wrong."
    )

    _silent_counts: dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _events: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    # ------------------------------------------------------------------ lifecycle
    def observe(self, network: Network, tick: int) -> None:
        """No-op: this rule works at epoch granularity, not per tick."""

    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        """No-op: this rule does not modulate weights from the reward."""
        return UpdateStats(rule=self.name)

    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        """No-op: scaling happens once per epoch."""

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        """Rescale the input weights of every unit that needs it."""
        stats = EpochStats(rule=self.name)
        upscaled = 0
        downscaled = 0

        for neuron in network.iter_neurons():
            if not self._in_scope(neuron):
                continue
            if neuron.frozen:
                continue

            action = self._decide(network, neuron, ctx)
            if action == 0:
                continue

            factor = self.scale if action > 0 else 1.0 / self.scale
            scaled = self._scale_inputs(network, neuron, factor)
            stats.n_synapses_scaled += scaled
            if scaled:
                stats.triggered_units.append(neuron.id)
                if action > 0:
                    upscaled += 1
                else:
                    downscaled += 1
                self._events.append(
                    {
                        "epoch": ctx.epoch,
                        "neuron": neuron.id,
                        "label": neuron.label,
                        "direction": "up" if action > 0 else "down",
                        "factor": factor,
                        "synapses": scaled,
                    }
                )

        stats.info = {"upscaled_units": upscaled, "downscaled_units": downscaled}
        return stats

    def reset(self) -> None:
        self._silent_counts.clear()
        self._events.clear()

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every scaling event applied so far, in order."""
        return self._events

    # -------------------------------------------------------------------- helpers
    def _in_scope(self, neuron: Neuron) -> bool:
        """Whether this neuron's role and depth are targeted by the rule."""
        if neuron.role not in self.roles:
            return False
        if self.depths is not None and neuron.depth not in self.depths:
            return False
        return True

    def _decide(self, network: Network, neuron: Neuron, ctx: EpochContext) -> int:
        """Return ``+1`` to amplify, ``-1`` to attenuate, ``0`` to leave alone.

        The direction is decided *after* the trigger, not by the trigger: a unit
        that fires and is nevertheless always wrong is over-excited and gets
        attenuated, while a unit that is silent or merely inaccurate is
        amplified.  Making the trigger itself imply the direction was the first
        implementation, and it left the attenuation branch unreachable whenever
        the error-rate trigger was the one that fired.
        """
        triggered = False
        if self.trigger is HomeostasisTrigger.SILENCE:
            if neuron.id in ctx.fired:
                self._silent_counts[neuron.id] = 0
            else:
                self._silent_counts[neuron.id] = self._silent_counts.get(neuron.id, 0) + 1
            if self._silent_counts.get(neuron.id, 0) >= self.n_silent:
                self._silent_counts[neuron.id] = 0
                triggered = True
        else:
            triggered = ctx.error_by_unit.get(neuron.id, 0.0) >= self.error_threshold

        if not triggered:
            return 0
        if (
            self.attenuate_persistent_error
            and neuron.id in ctx.fired
            and ctx.accuracy_by_unit.get(neuron.id, 1.0) == 0.0
        ):
            return -1
        return 1

    def _scale_inputs(self, network: Network, neuron: Neuron, factor: float) -> int:
        """Scale the unit's eligible input synapses; returns how many changed."""
        changed = 0
        for synapse in network.incoming_synapses(neuron.id):
            if not synapse.plastic or synapse.frozen:
                continue
            if self.excitatory_only and synapse.sign < 0:
                continue
            before = synapse.weight
            scale_synapse(
                synapse,
                factor,
                w_min=self.w_min,
                w_max=self.w_max,
                round_decimals=self.round_decimals,
            )
            if synapse.weight != before:
                changed += 1
        return changed

    def describe(self) -> dict[str, Any]:
        """Serialisable description for the run manifest."""
        return {
            "name": self.name,
            "description": self.description,
            "n_silent": self.n_silent,
            "scale": self.scale,
            "trigger": self.trigger.value,
            "error_threshold": self.error_threshold,
            "roles": [role.name for role in self.roles],
            "depths": list(self.depths) if self.depths is not None else None,
            "excitatory_only": self.excitatory_only,
            "attenuate_persistent_error": self.attenuate_persistent_error,
            "w_min": self.w_min,
            "w_max": self.w_max,
            "round_decimals": self.round_decimals,
        }
