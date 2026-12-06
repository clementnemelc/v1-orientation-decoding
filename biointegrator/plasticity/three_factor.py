"""Three-factor rule: graded reward, running baseline, eligibility trace.

This is the project's main rule (P1 of the research plan).  It keeps the
hardware-friendly shape of the V1 rule - purely local information, no global
backward pass - while fixing the two reasons V1 could not learn past the first
layer.

The three factors
-----------------
1. **Pre-synaptic activity** - captured by the eligibility trace, which only
   grows when the pre-synaptic neuron actually spiked.
2. **Post-synaptic activity** - the trace requires a post-synaptic spike too
   (a Hebbian coincidence), and the readout-window firing rate of the unit
   provides the prediction ``p_k`` used by the reward.
3. **Reward** - the signed, magnitude-aware error signal

   .. code-block:: text

       p_k      = spikes_k_in_readout_window / readout_ticks
       error_k  = target_k - p_k
       r_k      = error_k - baseline_k                      (graded reward)
       baseline_k <- (1 - beta) * baseline_k + beta * error_k

   The running baseline is *not* optional in spirit: without it the reward is a
   noisy signed signal with a large variance and the weights random-walk.  It is
   the same trick R-STDP uses with a dopamine baseline.

The update
----------
.. code-block:: text

    x_i      <- lambda * x_i + pre_i            # decaying PRE-synaptic trace
    e_ij     <- lambda * e_ij + s_j * x_i       # eligibility: post spike x recent pre activity
    delta_w  = eta * e_ij * r_j

Two trace modes, which is what separates the ``graded`` and ``graded_trace``
conditions in the benchmark:

``TraceMode.BINARY_TRIAL`` (``graded``)
    ``e_ij`` is 1 when the pair fired anywhere in the trial.  This isolates the
    effect of graded reward + baseline alone.

``TraceMode.DECAYING`` (``graded_trace``)
    Decaying pre-synaptic traces, so a pre-synaptic spike that arrived shortly
    *before* the post-synaptic one is credited, and co-firings close to the
    reward are weighted more.  This is the fix for the delayed-reward problem:
    the carry chain of a multiplier propagates over several ticks, so "which
    spike caused the outcome" is a *temporal* question that a flat trial-level
    indicator cannot answer.

Why a pre-synaptic trace and not a same-tick product
---------------------------------------------------
The straightforward reading of the research plan's pseudocode is
``habb = pre_spike * post_spike`` evaluated per tick.  In this engine that
product is **identically zero for every polysynaptic pathway**: transmission
takes at least one tick, so a pre-synaptic neuron that spikes on tick ``t``
makes its post-synaptic partner spike on tick ``t + delay`` at the earliest.  A
same-tick product therefore never sees the causal pair, and the rule degenerates
into "never update anything" - which is exactly what happened the first time this
module was run against the full adder.

Convolving the pre-synaptic spike train into a decaying trace and multiplying it
by the post-synaptic spike is the standard delay-aware formulation
(reward-modulated STDP / eligibility traces in e-prop style): at tick ``t + d``
the trace still carries the weight of the spike from tick ``t``.  The
``trace_decay`` sets the effective coincidence window, ``1 / (1 - lambda)`` ticks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..core.network import Network
from .base import EpochContext, EpochStats, Rule, TrialContext, UpdateStats

__all__ = ["TraceMode", "ThreeFactorRule"]


class TraceMode(str, Enum):
    """How the eligibility trace accumulates inside a trial."""

    #: ``e = 1`` as soon as the pair co-fired in the trial (no temporal weighting).
    BINARY_TRIAL = "binary_trial"
    #: ``e <- lambda * e + pre * post`` on every tick (temporal weighting).
    DECAYING = "decaying"


@dataclass
class ThreeFactorRule(Rule):
    """Reward-modulated local plasticity with an eligibility trace.

    Parameters
    ----------
    eta:
        Learning rate multiplying ``trace * reward``.
    trace_decay:
        Per-tick decay ``lambda`` of the eligibility trace (DECAYING mode only).
    trace_mode:
        See :class:`TraceMode`.
    use_baseline:
        Subtract a running average of the error from the reward.  Keep this on
        unless you are deliberately ablating it.
    baseline_decay:
        Update rate ``beta`` of the running baseline.
    graded:
        When ``True`` (default) the third factor is the continuous, signed
        error ``target - p_fire``.  When ``False`` it falls back to the task's
        binary ``+/-1`` reward, which makes the rule a graded-reward-free
        control condition.
    soft_bound:
        Multiply positive updates by ``(w_max - w)`` and negative updates by
        ``(w - w_min)``, so weights approach their bounds smoothly instead of
        jumping.  This is the same soft-bound shape V1 used.
    w_min, w_max:
        Hard bounds, applied after every update.
    excitatory_only:
        Skip inhibitory synapses (default).  Set to ``False`` to let the rule
        learn inhibition as well; the weight magnitude is always non-negative
        and the sign is carried by :attr:`Synapse.sign`.
    reset_eligibility_each_trial:
        ``True`` (default) clears every trace at the start of a trial, so a
        trace describes exactly the trial it belongs to.  ``False`` keeps a
        continuous trace across trials (the classic R-STDP formulation),
        which is an interesting ablation axis but makes the credit assignment
        span trials.
    reward_clip:
        Optional absolute cap on the third factor, to bound a single update.
    record_changes:
        Record ``(synapse_id, old, new)`` for every update (used by tests).
    """

    eta: float = 0.05
    trace_decay: float = 0.9
    trace_mode: TraceMode = TraceMode.DECAYING
    use_baseline: bool = True
    baseline_decay: float = 0.01
    graded: bool = True
    soft_bound: bool = True
    w_min: float = 0.0
    w_max: float = 1.0
    excitatory_only: bool = True
    reset_eligibility_each_trial: bool = True
    reward_clip: float | None = 2.0
    record_changes: bool = False
    name: str = "graded_trace"
    description: str = (
        "Three-factor rule: eligibility trace x graded reward minus a running baseline."
    )

    _window_counts: dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _baseline: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _pre_trace: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _trial_fired: set[int] = field(default_factory=set, init=False, repr=False)
    _ctx: TrialContext | None = field(default=None, init=False, repr=False)
    _trials_seen: int = field(default=0, init=False, repr=False)

    # ------------------------------------------------------------------ lifecycle
    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        """Prepare per-trial counters; optionally clear the traces."""
        self._ctx = ctx
        self._window_counts = {unit_id: 0 for unit_id in ctx.targets}
        self._trial_fired = set()
        self._pre_trace = {}
        if self.reset_eligibility_each_trial:
            for synapse in network.synapses.values():
                synapse.eligibility = 0.0
        elif self.trace_mode is TraceMode.BINARY_TRIAL:
            # Trial-level mode must not inherit a previous trial's indicator.
            for synapse in network.synapses.values():
                synapse.eligibility = 0.0

    def observe(self, network: Network, tick: int) -> None:
        """Accumulate eligibility and readout-window spike counts for one tick.

        In ``DECAYING`` mode this advances a decaying pre-synaptic trace per
        neuron and folds it into the eligibility of every synapse whose
        post-synaptic neuron spikes on this tick - see the module docstring for
        why the same-tick product would be identically zero here.
        """
        neurons = network.neurons
        for neuron_id, neuron in neurons.items():
            if neuron.spiked:
                self._trial_fired.add(neuron_id)

        if self.trace_mode is TraceMode.DECAYING:
            decay = self.trace_decay
            traces = self._pre_trace
            for neuron_id, neuron in neurons.items():
                previous = traces.get(neuron_id, 0.0)
                traces[neuron_id] = decay * previous + 1.0 if neuron.spiked else decay * previous
            for synapse in network.synapses.values():
                if not synapse.learnable:
                    continue
                value = decay * synapse.eligibility
                if neurons[synapse.post].spiked:
                    value += traces.get(synapse.pre, 0.0)
                synapse.eligibility = value

        ctx = self._ctx
        if ctx is None:
            return
        if tick - 1 >= ctx.readout_start:
            for unit_id in self._window_counts:
                if neurons[unit_id].spiked:
                    self._window_counts[unit_id] += 1

    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        """Modulate the accumulated traces with the trial's per-unit reward."""
        stats = UpdateStats(rule=self.name)
        ctx = self._ctx
        readout_ticks = ctx.readout_ticks if ctx is not None else 1

        if self.trace_mode is TraceMode.BINARY_TRIAL:
            # Trial-level co-activity: no temporal weighting at all.  This is the
            # ablation condition that isolates the effect of graded reward.
            fired = self._trial_fired
            for synapse in network.synapses.values():
                if synapse.learnable:
                    synapse.eligibility = (
                        1.0
                        if (synapse.pre in fired and synapse.post in fired)
                        else 0.0
                    )

        for unit_id, reward in self._ordered_rewards(network, rewards):
            neuron = network.neurons[unit_id]
            if neuron.frozen:
                stats.n_skipped_frozen += 1
                continue

            third_factor = self._third_factor(unit_id, reward, readout_ticks)
            if third_factor == 0.0:
                continue

            for synapse in self._learnable_synapses(
                network,
                unit_id,
                excitatory_only=self.excitatory_only,
                stats=stats,
            ):
                if synapse.eligibility == 0.0:
                    stats.n_skipped_no_trace += 1
                    continue
                old = synapse.weight
                delta = self.eta * synapse.eligibility * third_factor
                if self.soft_bound:
                    headroom = (
                        (self.w_max - synapse.weight)
                        if delta > 0.0
                        else (synapse.weight - self.w_min)
                    )
                    delta *= max(0.0, headroom)
                synapse.weight = max(self.w_min, min(self.w_max, synapse.weight + delta))
                applied = synapse.weight - old
                if applied == 0.0:
                    continue
                stats.n_updates += 1
                stats.delta_abs_total += abs(applied)
                if applied > 0.0:
                    stats.n_ltp += 1
                else:
                    stats.n_ltd += 1
                if self.record_changes:
                    stats.record(synapse, old)
        return stats

    def end_trial(self, network: Network) -> None:
        self._trials_seen += 1
        self._window_counts = {}
        self._trial_fired = set()

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        return EpochStats(
            rule=self.name,
            info={
                "mean_baseline": round(
                    sum(self._baseline.values()) / len(self._baseline), 6
                )
                if self._baseline
                else 0.0,
                "trials_seen": self._trials_seen,
            },
        )

    def reset(self) -> None:
        self._window_counts.clear()
        self._baseline.clear()
        self._pre_trace.clear()
        self._trial_fired.clear()
        self._ctx = None
        self._trials_seen = 0

    # -------------------------------------------------------------------- helpers
    @property
    def baselines(self) -> dict[int, float]:
        """Current running baseline per supervised unit."""
        return dict(self._baseline)

    def firing_rates(self) -> dict[int, float]:
        """Last trial's readout-window firing rate per supervised unit."""
        ctx = self._ctx
        if ctx is None or ctx.readout_ticks <= 0:
            return {}
        return {
            unit_id: count / ctx.readout_ticks
            for unit_id, count in self._window_counts.items()
        }

    def _third_factor(self, unit_id: int, reward: float, readout_ticks: int) -> float:
        """Compute ``r`` for one unit and update its running baseline."""
        if self.graded:
            target = 1.0 if reward > 0.0 else 0.0
            rate = self._window_counts.get(unit_id, 0) / readout_ticks
            error = target - rate
        else:
            error = reward

        if self.use_baseline:
            baseline = self._baseline.get(unit_id, 0.0)
            value = error - baseline
            self._baseline[unit_id] = (1.0 - self.baseline_decay) * baseline + (
                self.baseline_decay * error
            )
        else:
            value = error

        if self.reward_clip is not None:
            value = max(-self.reward_clip, min(self.reward_clip, value))
        return value

    def _ordered_rewards(
        self, network: Network, rewards: dict[int, float]
    ) -> list[tuple[int, float]]:
        """Rewards in engine order, for reproducible update sequences."""
        unknown = [nid for nid in rewards if nid not in network.neurons]
        if unknown:
            raise KeyError(f"rewards reference unknown neuron ids {sorted(unknown)}")
        return [
            (neuron.id, rewards[neuron.id])
            for neuron in network.iter_neurons()
            if neuron.id in rewards
        ]

    def describe(self) -> dict[str, Any]:
        """Serialisable description for the run manifest."""
        return {
            "name": self.name,
            "description": self.description,
            "eta": self.eta,
            "trace_decay": self.trace_decay,
            "trace_mode": self.trace_mode.value,
            "use_baseline": self.use_baseline,
            "baseline_decay": self.baseline_decay,
            "graded": self.graded,
            "soft_bound": self.soft_bound,
            "w_min": self.w_min,
            "w_max": self.w_max,
            "excitatory_only": self.excitatory_only,
            "reset_eligibility_each_trial": self.reset_eligibility_each_trial,
            "reward_clip": self.reward_clip,
        }
