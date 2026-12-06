"""The V1 weight rule, preserved verbatim as the control condition.

Why keep it
-----------
The project spec is explicit: *"LegacyBinaryRule must be kept as a baseline -
without it, your improvements cannot be measured"*.  The rule below reproduces
V1's ``STDPRule`` (``functions.py:297-412``) so that

* the V1 regression tests can compare the *exact* weight-update sequence, and
* every V2 result can be reported as a delta against the rule that produced
  V1's published numbers.

What the V1 rule actually was
-----------------------------
Despite the name in V1, there is no spike-timing dependence at all:

============================ ==========================================
condition (``functions.py``)  behaviour
============================ ==========================================
post fired + trial correct    LTP: every pre-synaptic synapse whose pre
                              neuron fired anywhere in the trial gains
                              ``ltp * (w_max - w)``
post fired + trial wrong      LTD: the same set loses ``ltd * (w - w_min)``
post silent                   unchanged
============================ ==========================================

That is a **three-factor rule with a per-output binary reward** - first factor
pre-synaptic activity, second factor post-synaptic activity, third factor a
global correctness flag - and it is precisely the form neuromorphic hardware
implements on-chip.  It is not STDP, and this codebase does not call it STDP.

Concessions to V1, and the two intentional fixes
------------------------------------------------
Reproduced exactly (so the regression test is bit-identical):

* soft bounds: ``delta = eta * (w_max - w)`` for LTP and ``eta * (w - w_min)``
  for LTD, followed by a clamp;
* ``round(w, 2)`` after every update (V1 quantised weights to 2 decimals);
* the pre-synaptic gate is the *trial-level* fired set, not the current tick;
* inhibitory synapses are never touched;
* the softer hidden-unit rates (V1: 0.5 * ltp, 0.15 * ltd).

Intentional V2 changes (no-ops for V1-equivalent networks, documented as debt
payments D3, D7 and the freeze semantics):

* "is this a hidden neuron?" is decided from :class:`~biointegrator.core.neuron.Role`,
  not from ``label.startswith("Hid")`` (V1 debt D3);
* the hidden-unit scaling factors are constructor parameters with the V1 values
  as defaults, and an arbitrary per-neuron schedule can be supplied instead of
  the hard-coded 0.5 / 0.15 (V1 debt D7);
* synapses marked ``plastic=False`` or ``frozen`` and neurons marked ``frozen``
  are skipped - V1's networks never set those flags, so behaviour is unchanged
  there, but every V2 rule now shares one freeze implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..core.neuron import Neuron, Role
from ..core.network import Network
from .base import EpochContext, EpochStats, Rule, TrialContext, UpdateStats

__all__ = ["LegacyBinaryRule", "V1_LTP", "V1_LTD"]


#: V1's ``train_evolution.py`` hyper-parameters, kept as named constants so the
#: regression tests read like the script they reproduce.
V1_LTP = 0.04
V1_LTD = 0.30


@dataclass
class LegacyBinaryRule(Rule):
    """Reward-modulated local plasticity with a binary per-unit reward.

    Parameters
    ----------
    ltp, ltd:
        Increment / decrement coefficients applied through soft bounds.
    w_min, w_max:
        Hard weight bounds.
    round_decimals:
        Quantisation applied after every update.  Defaults to ``2`` because V1
        did ``round(w, 2)``; set to ``None`` to keep full precision.
    hidden_ltp_scale, hidden_ltd_scale:
        Multipliers used for units whose role is in :attr:`hidden_roles`
        (V1 hard-coded ``0.5`` and ``0.15``).
    hidden_roles:
        Roles that get the softened rates.  Defaults to ``(Role.HIDDEN,)``.
    lr_schedule:
        Optional ``neuron -> (ltp_scale, ltd_scale)`` override.  When given it
        replaces the role-based scaling entirely, which is how depth-dependent
        rates are expressed in V2 (V1 debt D7).
    freeze_ltp:
        When ``True``, correct trials no longer potentiate (V1 used this to
        freeze an output that had already reached 100%).
    excitatory_only:
        V1 ignored inhibitory synapses; keep ``True`` for equivalence.
    use_trial_fired_set:
        ``True`` (default, V1 behaviour) gates on whether the pre-synaptic
        neuron fired *anywhere in the trial*.  ``False`` gates on the current
        tick's spike state instead, which is what a naive reading of V1's
        ``fired_set=None`` fallback would do.
    """

    ltp: float = V1_LTP
    ltd: float = V1_LTD
    w_min: float = 0.0
    w_max: float = 1.0
    round_decimals: int | None = 2
    hidden_ltp_scale: float = 0.5
    hidden_ltd_scale: float = 0.15
    hidden_roles: tuple[Role, ...] = (Role.HIDDEN,)
    lr_schedule: Callable[[Neuron], tuple[float, float]] | None = None
    freeze_ltp: bool = False
    excitatory_only: bool = True
    use_trial_fired_set: bool = True
    record_changes: bool = False
    name: str = "legacy"
    description: str = (
        "V1 binary-reward rule: LTP on correct trials, LTD on wrong trials, "
        "for every pre-synaptic neuron that fired during the trial."
    )

    _trial_fired: set[int] = field(default_factory=set, init=False, repr=False)
    _history: list[dict[str, object]] = field(default_factory=list, init=False, repr=False)

    # ------------------------------------------------------------------ lifecycle
    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        self._trial_fired.clear()

    def observe(self, network: Network, tick: int) -> None:
        """Record which neurons fired on this tick (V1's per-trial ``fired_set``)."""
        for neuron in network.neurons.values():
            if neuron.spiked:
                self._trial_fired.add(neuron.id)

    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        """Apply one reward-modulated update per unit that received a reward.

        ``rewards`` maps a *post-synaptic unit id* to a signed reward.  The V1
        rule took a boolean ``correct`` flag per output unit, so the mapping is
        ``reward > 0 -> correct``, ``reward < 0 -> incorrect``; a reward of
        exactly ``0`` leaves the unit untouched.
        """
        stats = UpdateStats(rule=self.name)
        for neuron_id, reward in self._ordered_rewards(network, rewards):
            if reward == 0.0:
                stats.n_skipped_silent += 1
                continue
            neuron = network.neurons[neuron_id]
            if neuron.frozen:
                stats.n_skipped_frozen += 1
                continue
            if not self._post_fired(neuron):
                stats.n_skipped_silent += 1
                continue

            ltp_scale, ltd_scale = self._scales(neuron)
            correct = reward > 0.0
            if correct and self.freeze_ltp:
                continue

            for synapse in self._learnable_synapses(
                network,
                neuron_id,
                excitatory_only=self.excitatory_only,
                stats=stats,
            ):
                if not self._pre_fired(network, synapse.pre):
                    continue
                old = synapse.weight
                if correct:
                    delta = self.ltp * ltp_scale * (self.w_max - synapse.weight)
                    synapse.weight += delta
                    stats.n_ltp += 1
                else:
                    delta = self.ltd * ltd_scale * (synapse.weight - self.w_min)
                    synapse.weight -= delta
                    stats.n_ltd += 1
                self._clamp(synapse)
                stats.n_updates += 1
                stats.delta_abs_total += abs(synapse.weight - old)
                if self.record_changes:
                    stats.record(synapse, old)
                self._history.append(
                    {
                        "event": "LTP" if correct else "LTD",
                        "synapse": synapse.id,
                        "pre": synapse.pre,
                        "post": synapse.post,
                        "old": old,
                        "new": synapse.weight,
                    }
                )
        return stats

    def end_trial(self, network: Network) -> None:
        self._trial_fired.clear()

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        return EpochStats(rule=self.name, info={"updates_total": len(self._history)})

    def reset(self) -> None:
        self._trial_fired.clear()
        self._history.clear()

    @property
    def history(self) -> list[dict[str, object]]:
        """Every update made so far, in order (V1 kept the same list)."""
        return self._history

    # -------------------------------------------------------------------- helpers
    def _ordered_rewards(
        self, network: Network, rewards: dict[int, float]
    ) -> list[tuple[int, float]]:
        """Rewards ordered by engine order, so updates are reproducible.

        V1 called the rule once per output unit and then once per hidden unit;
        iterating in engine order reproduces that ordering while removing the
        dependency on the caller's call order.
        """
        unknown = [nid for nid in rewards if nid not in network.neurons]
        if unknown:
            raise KeyError(f"rewards reference unknown neuron ids {sorted(unknown)}")
        return [
            (neuron.id, rewards[neuron.id])
            for neuron in network.iter_neurons()
            if neuron.id in rewards
        ]

    def _post_fired(self, neuron: Neuron) -> bool:
        """V1's ``if neuron["state"]["spike"] <= 0: return`` gate."""
        if self.use_trial_fired_set:
            return neuron.id in self._trial_fired
        return neuron.spiked

    def _pre_fired(self, network: Network, pre_id: int) -> bool:
        """V1's credit-assignment gate on the pre-synaptic neuron."""
        if self.use_trial_fired_set:
            return pre_id in self._trial_fired
        return network.neurons[pre_id].spiked

    def _scales(self, neuron: Neuron) -> tuple[float, float]:
        """Effective ``(ltp, ltd)`` multipliers for one post-synaptic neuron."""
        if self.lr_schedule is not None:
            return self.lr_schedule(neuron)
        if neuron.role in self.hidden_roles:
            return self.hidden_ltp_scale, self.hidden_ltd_scale
        return 1.0, 1.0

    def _clamp(self, synapse) -> None:
        """Clamp and quantise a weight exactly as V1 did."""
        value = max(self.w_min, min(self.w_max, synapse.weight))
        if self.round_decimals is not None:
            value = round(value, self.round_decimals)
        synapse.weight = value

    def describe(self) -> dict[str, object]:
        """Serialisable description, including the effective rule parameters."""
        return {
            "name": self.name,
            "description": self.description,
            "ltp": self.ltp,
            "ltd": self.ltd,
            "w_min": self.w_min,
            "w_max": self.w_max,
            "round_decimals": self.round_decimals,
            "hidden_ltp_scale": self.hidden_ltp_scale,
            "hidden_ltd_scale": self.hidden_ltd_scale,
            "hidden_roles": [role.name for role in self.hidden_roles],
            "custom_lr_schedule": self.lr_schedule is not None,
            "freeze_ltp": self.freeze_ltp,
            "excitatory_only": self.excitatory_only,
            "use_trial_fired_set": self.use_trial_fired_set,
        }
