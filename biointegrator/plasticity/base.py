"""The plasticity layer's contract.

A :class:`Rule` observes a network tick by tick, accumulates whatever local
state it needs (eligibility traces, firing statistics, a running reward
baseline), and then modulates synaptic weights once per trial when the task's
reward arrives.  This split is exactly what the project spec asks for:

.. code-block:: text

    Rule.observe(state)      # first and second factors accumulate locally
    Rule.apply(reward)       # third factor modulates the accumulated trace

Nothing here knows about tasks, growth or reporting.  Tasks hand the rule a
:class:`TrialContext` (readout window, per-unit targets) and a reward dictionary;
that is the whole interface.

Terminology note
----------------
The rules in this package are **three-factor rules** - pre-synaptic activity x
post-synaptic activity x reward - with reward-modulated local plasticity.  They
are deliberately *not* described as STDP: the V1 rule that :class:`LegacyBinaryRule`
reproduces contained no spike-timing dependence whatsoever (``functions.py:297-412``
gated purely on "did the pre-synaptic neuron fire anywhere in this trial" and
"was the trial correct"), so calling it STDP would have been a misdescription.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..logging_setup import get_logger
from ..core.network import Network
from ..core.synapse import Synapse

__all__ = [
    "TrialContext",
    "EpochContext",
    "UpdateStats",
    "EpochStats",
    "Rule",
    "CompositeRule",
]

_log = get_logger(__name__)


@dataclass(frozen=True)
class TrialContext:
    """What a rule is told at the start of one stimulus presentation.

    Attributes
    ----------
    trial_index:
        Index of the trial inside the current epoch.
    ticks:
        Number of engine ticks the trial will run.
    readout_start:
        Zero-based index of the first tick of the trailing readout window.
    readout_ticks:
        Length of the readout window; used to convert window spike counts into
        a firing-rate estimate ``p_k``.
    targets:
        ``neuron id -> target value`` for every unit that carries supervised
        information.  This includes output units (their spike rate has to match
        the task's target bit) and, when a task declares intermediate targets,
        units of intermediate depths.
    targets_by_depth:
        ``depth -> {neuron id: target}`` for local readout heads.
    epoch:
        Index of the current epoch, for schedules.
    """

    trial_index: int = 0
    ticks: int = 0
    readout_start: int = 0
    readout_ticks: int = 1
    targets: dict[int, float] = field(default_factory=dict)
    targets_by_depth: dict[int, dict[int, float]] = field(default_factory=dict)
    epoch: int = 0

    @property
    def readout_stop(self) -> int:
        """One-past-the-end tick index of the readout window."""
        return self.readout_start + self.readout_ticks


@dataclass(frozen=True)
class EpochContext:
    """What a rule is told at the end of one epoch.

    Attributes
    ----------
    epoch:
        Zero-based epoch index.
    fired:
        Ids of every neuron that fired at least once during the epoch.
    error_by_unit:
        ``neuron id -> error rate`` averaged over the epoch's trials (the
        fraction of trials the unit got wrong).  This is what the generalised
        homeostatic rule triggers on instead of counting silent epochs.
    accuracy_by_unit:
        ``neuron id -> accuracy`` over the epoch.
    trials:
        Number of trials in the epoch.
    """

    epoch: int
    fired: frozenset[int] = frozenset()
    error_by_unit: dict[int, float] = field(default_factory=dict)
    accuracy_by_unit: dict[int, float] = field(default_factory=dict)
    trials: int = 0


@dataclass
class UpdateStats:
    """Bookkeeping returned by :meth:`Rule.apply`.

    ``changes`` is only populated when a rule was constructed with
    ``record_changes=True``; it exists so that the V1 regression tests can
    compare the *exact weight-update sequence*, not just the final weights.
    """

    rule: str = "unnamed"
    n_updates: int = 0
    n_ltp: int = 0
    n_ltd: int = 0
    n_skipped_frozen: int = 0
    n_skipped_not_plastic: int = 0
    n_skipped_silent: int = 0
    n_skipped_no_trace: int = 0
    delta_abs_total: float = 0.0
    changes: list[tuple[int, float, float]] = field(default_factory=list)

    #: ``(synapse_id, old_weight, new_weight)`` triples, in update order.
    def record(self, synapse: Synapse, old_weight: float) -> None:
        """Append one weight change to :attr:`changes`."""
        self.changes.append((synapse.id, old_weight, synapse.weight))

    def merge(self, other: "UpdateStats") -> "UpdateStats":
        """Fold another stats object into this one and return ``self``."""
        self.n_updates += other.n_updates
        self.n_ltp += other.n_ltp
        self.n_ltd += other.n_ltd
        self.n_skipped_frozen += other.n_skipped_frozen
        self.n_skipped_not_plastic += other.n_skipped_not_plastic
        self.n_skipped_silent += other.n_skipped_silent
        self.n_skipped_no_trace += other.n_skipped_no_trace
        self.delta_abs_total += other.delta_abs_total
        self.changes.extend(other.changes)
        return self

    @property
    def changed_anything(self) -> bool:
        """``True`` when at least one weight changed."""
        return self.n_updates > 0

    def as_dict(self) -> dict[str, Any]:
        """Flat dictionary for CSV output."""
        return {
            "rule": self.rule,
            "updates": self.n_updates,
            "ltp": self.n_ltp,
            "ltd": self.n_ltd,
            "skipped_frozen": self.n_skipped_frozen,
            "skipped_not_plastic": self.n_skipped_not_plastic,
            "skipped_silent": self.n_skipped_silent,
            "skipped_no_trace": self.n_skipped_no_trace,
            "delta_abs_total": round(self.delta_abs_total, 8),
        }


@dataclass
class EpochStats:
    """Bookkeeping returned by :meth:`Rule.end_epoch`."""

    rule: str = "unnamed"
    triggered_units: list[int] = field(default_factory=list)
    n_synapses_scaled: int = 0
    info: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Flat dictionary for CSV output."""
        out: dict[str, Any] = {
            "rule": self.rule,
            "triggered_units": len(self.triggered_units),
            "synapses_scaled": self.n_synapses_scaled,
        }
        out.update(self.info)
        return out


class Rule(ABC):
    """Base class for every plasticity rule.

    Subclasses must implement :meth:`observe` and :meth:`apply`.  The optional
    hooks (:meth:`begin_trial`, :meth:`end_trial`, :meth:`end_epoch`) exist so
    that the bench runner can drive any rule uniformly - that uniformity is the
    whole point of the refactor: switching a learning rule must be a
    configuration change, never a code change.

    Contract
    --------
    * Rules must honour :attr:`Synapse.plastic` and :attr:`Synapse.frozen` for
      synapses and :attr:`Neuron.frozen` for post-synaptic neurons.
    * Rules must use stable ids, never object identity.
    * ``observe`` is called once per tick *after* the engine tick, with a
      1-based tick index.
    * ``apply`` is called exactly once per trial, after the last ``observe``.
    """

    #: Registry key, e.g. ``"graded_trace"``.
    name: str = "rule"
    #: One-line description used by the CLI and the run manifest.
    description: str = ""

    def __init__(self, *, record_changes: bool = False) -> None:
        self.record_changes = bool(record_changes)

    # ------------------------------------------------------------------ lifecycle
    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        """Reset per-trial state.  Called before the first ``observe``."""

    @abstractmethod
    def observe(self, network: Network, tick: int) -> None:
        """Accumulate local state for one tick (1-based ``tick`` index)."""

    @abstractmethod
    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        """Modulate weights using the trial's per-unit rewards."""

    def end_trial(self, network: Network) -> None:
        """Called after :meth:`apply`; override for per-trial bookkeeping."""

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        """Optional epoch-level hook (homeostatic scaling uses this)."""
        return EpochStats(rule=self.name)

    def reset(self) -> None:
        """Clear all state, including anything carried across trials."""

    # -------------------------------------------------------------------- helpers
    def describe(self) -> dict[str, Any]:
        """Serialisable description for the run manifest."""
        return {
            "name": self.name,
            "description": self.description,
            "record_changes": self.record_changes,
            **{
                key: value
                for key, value in vars(self).items()
                if not key.startswith("_") and key not in {"record_changes"}
            },
        }

    def _learnable_synapses(
        self,
        network: Network,
        unit_id: int,
        *,
        excitatory_only: bool = False,
        stats: UpdateStats | None = None,
        require_trace: bool = False,
    ) -> list[Synapse]:
        """Incoming synapses of ``unit_id`` that this rule may change.

        Centralising the frozen/plastic/trace filtering here is deliberate: the
        freeze semantics have to be identical in every rule, and having one
        implementation is how that stays true.
        """
        selected: list[Synapse] = []
        for synapse in network.incoming_synapses(unit_id):
            if not synapse.plastic:
                if stats is not None:
                    stats.n_skipped_not_plastic += 1
                continue
            if synapse.frozen:
                if stats is not None:
                    stats.n_skipped_frozen += 1
                continue
            if excitatory_only and synapse.sign < 0:
                continue
            if require_trace and synapse.eligibility == 0.0:
                if stats is not None:
                    stats.n_skipped_no_trace += 1
                continue
            selected.append(synapse)
        return selected

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r}>"


class CompositeRule(Rule):
    """Chain several rules behind one :class:`Rule` interface.

    Used to compose a weight rule with an epoch-level homeostasis rule (V1's
    training pipelines always ran ``STDPRule`` *plus* ``homeostatic_scale``, but
    the two were entangled in one class - V1 debt D8), or to compose a
    three-factor rule with a local readout head (P3).
    """

    name = "composite"
    description = "Chains several rules; every hook is forwarded in order."

    def __init__(self, rules: Sequence[Rule], *, name: str | None = None) -> None:
        if not rules:
            raise ValueError("a composite rule needs at least one sub-rule")
        super().__init__(record_changes=any(r.record_changes for r in rules))
        self.rules: list[Rule] = list(rules)
        if name is not None:
            self.name = name
        else:
            self.name = "+".join(r.name for r in self.rules)
        self.description = " + ".join(r.description or r.name for r in self.rules)

    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        for rule in self.rules:
            rule.begin_trial(network, ctx)

    def observe(self, network: Network, tick: int) -> None:
        for rule in self.rules:
            rule.observe(network, tick)

    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        stats = UpdateStats(rule=self.name)
        for rule in self.rules:
            stats.merge(rule.apply(network, rewards))
        stats.rule = self.name
        return stats

    def end_trial(self, network: Network) -> None:
        for rule in self.rules:
            rule.end_trial(network)

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        stats = EpochStats(rule=self.name)
        for rule in self.rules:
            sub = rule.end_epoch(network, ctx)
            stats.triggered_units.extend(sub.triggered_units)
            stats.n_synapses_scaled += sub.n_synapses_scaled
            stats.info.update({f"{rule.name}.{k}": v for k, v in sub.info.items()})
        stats.rule = self.name
        return stats

    def reset(self) -> None:
        for rule in self.rules:
            rule.reset()

    def describe(self) -> dict[str, Any]:
        """Serialisable description including every sub-rule."""
        return {
            "name": self.name,
            "description": self.description,
            "rules": [rule.describe() for rule in self.rules],
        }

    def get(self, rule_type: type) -> Rule | None:
        """Return the first sub-rule of a given type, if any."""
        for rule in self.rules:
            if isinstance(rule, rule_type):
                return rule
        return None


def scale_synapse(
    synapse: Synapse,
    factor: float,
    *,
    w_min: float,
    w_max: float,
    round_decimals: int | None = None,
) -> float:
    """Multiply a weight by ``factor``, clamp it, and return the new weight.

    Shared by homeostatic scaling and pruning so that clamping and rounding
    behave identically everywhere.
    """
    value = min(w_max, max(w_min, synapse.weight * factor))
    if round_decimals is not None:
        value = round(value, round_decimals)
    synapse.weight = value
    return value
