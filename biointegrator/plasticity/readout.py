"""Local readout heads and intermediate-quantity supervision (P3).

The research plan's third upgrade path replaces *hand-wiring connections* with
*hand-writing intermediate targets*:

    "Do not hand-write the connections; hand-write the supervision targets of
    the intermediate quantities."

For an ``n``-bit multiplier that means supervising partial products
(``pp_ij = A_i AND B_j``), then partial sums and carries, instead of drawing the
AND array and the carry chain by hand.  The architecture still has to grow; each
depth merely gets its own local error.

Two pieces implement that here:

:class:`LocalReadoutHead`
    A linear readout over one depth's spike counts, trained by the delta rule
    against the supervised intermediate targets.  Its prediction error *is* the
    layer's local error - no global backward pass is involved, which is what
    keeps the method in the "on-chip learnable" family.

:class:`LocalReadoutRule`
    A :class:`~biointegrator.plasticity.base.Rule` that owns one head per
    supervised depth, updates them at trial end, and (optionally) modulates that
    depth's plasticity with the local error.

Coupling through data structures
--------------------------------
The local error is applied to a depth's input synapses with the *same*
:attr:`Synapse.eligibility` field that :class:`~biointegrator.plasticity.three_factor.ThreeFactorRule`
fills.  Composing the two with :class:`~biointegrator.plasticity.base.CompositeRule`
therefore gives per-depth local modulation without either rule knowing the
other exists - which is exactly the "the three layers only communicate through
data structures" rule from the spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.network import Network
from .base import EpochContext, EpochStats, Rule, TrialContext, UpdateStats

__all__ = ["LocalReadoutHead", "LocalReadoutRule"]


@dataclass
class LocalReadoutHead:
    """A linear readout over the spike counts of one depth.

    The head predicts, for each supervised target bit at its depth, the
    firing rate of the corresponding unit:

    .. code-block:: text

        p_k = sum_j ( W[k, j] * count_j ) / window + bias_k
        delta_k = target_k - p_k                       # local error
        W[k, j] += lr * delta_k * count_j / window     # delta rule
        bias_k  += lr * delta_k

    Parameters
    ----------
    depth:
        The depth whose spike counts feed this head.
    source_ids:
        Neuron ids whose spike counts are the features, in feature order.
    n_targets:
        Number of supervised bits; the first ``n_targets`` entries of
        :attr:`source_ids` are the units being predicted.
    lr:
        Delta-rule learning rate.
    frozen:
        When ``True`` the head is not updated (used after a cascade freeze).
    """

    depth: int
    source_ids: list[int]
    n_targets: int
    lr: float = 0.1
    frozen: bool = False
    weights: "np.ndarray | None" = field(default=None, repr=False)
    bias: "np.ndarray | None" = field(default=None, repr=False)
    n_updates: int = 0
    last_error: "np.ndarray | None" = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.n_targets < 1:
            raise ValueError("a readout head needs at least one target")
        if len(self.source_ids) < 1:
            raise ValueError("a readout head needs at least one source neuron")
        if len(self.source_ids) < self.n_targets:
            raise ValueError(
                f"head at depth {self.depth} supervises {self.n_targets} bits "
                f"but only sees {len(self.source_ids)} units"
            )
        if self.weights is None:
            self.weights = np.zeros((self.n_targets, len(self.source_ids)), dtype=float)
        if self.bias is None:
            self.bias = np.zeros(self.n_targets, dtype=float)

    # ------------------------------------------------------------------ inference
    def features(self, counts: Mapping[int, int], window: int) -> np.ndarray:
        """Spike counts of :attr:`source_ids`, normalised by the window length."""
        scale = 1.0 / window if window > 0 else 1.0
        return np.array(
            [counts.get(neuron_id, 0) * scale for neuron_id in self.source_ids],
            dtype=float,
        )

    def predict(self, counts: Mapping[int, int], window: int) -> np.ndarray:
        """Predicted firing rates for the supervised bits."""
        return self.weights @ self.features(counts, window) + self.bias

    def decisions(self, counts: Mapping[int, int], window: int) -> np.ndarray:
        """Thresholded predictions (rate >= 0.5), the readout's actual output."""
        return (self.predict(counts, window) >= 0.5).astype(int)

    # --------------------------------------------------------------------- update
    def update(
        self,
        counts: Mapping[int, int],
        targets: Sequence[float],
        window: int,
    ) -> np.ndarray:
        """One delta-rule step; returns the signed error per target bit."""
        target = np.asarray(targets, dtype=float)
        if target.shape[0] != self.n_targets:
            raise ValueError(
                f"head at depth {self.depth} expects {self.n_targets} targets, "
                f"got {target.shape[0]}"
            )
        features = self.features(counts, window)
        prediction = self.weights @ features + self.bias
        error = target - prediction
        self.last_error = error
        if not self.frozen:
            self.weights += self.lr * np.outer(error, features)
            self.bias += self.lr * error
            self.n_updates += 1
        return error

    def accuracy(
        self,
        counts: Mapping[int, int],
        targets: Sequence[float],
        window: int,
    ) -> float:
        """Fraction of supervised bits the head reads out correctly."""
        decisions = self.decisions(counts, window)
        target = np.asarray(targets, dtype=int)
        return float(np.mean(decisions == target)) if target.size else 0.0

    def freeze(self) -> None:
        """Stop updating the head."""
        self.frozen = True

    def describe(self) -> dict[str, Any]:
        """Serialisable summary for reports."""
        return {
            "depth": self.depth,
            "sources": len(self.source_ids),
            "targets": self.n_targets,
            "lr": self.lr,
            "frozen": self.frozen,
            "updates": self.n_updates,
            "weight_abs_mean": float(np.mean(np.abs(self.weights))) if self.weights.size else 0.0,
        }


@dataclass
class LocalReadoutRule(Rule):
    """Per-depth local readout heads with intermediate supervision.

    Parameters
    ----------
    heads:
        ``depth -> LocalReadoutHead``.
    eta_local:
        Learning rate used when the local error modulates a depth's synaptic
        plasticity (three-factor form ``eta * eligibility * local_error``).
    modulate_plasticity:
        When ``True`` (default) the local error is used as the third factor for
        every supervised unit at that depth.  Set to ``False`` to keep the heads
        purely diagnostic.
    soft_bound, w_min, w_max:
        Bounds for the modulated update, matching the weight rules.
    """

    heads: dict[int, LocalReadoutHead] = field(default_factory=dict)
    eta_local: float = 0.02
    modulate_plasticity: bool = True
    soft_bound: bool = True
    w_min: float = 0.0
    w_max: float = 1.0
    record_changes: bool = False
    name: str = "local_readout"
    description: str = (
        "Per-depth linear readout heads trained on intermediate targets; their "
        "error modulates the depth's local plasticity."
    )

    _counts: dict[int, dict[int, int]] = field(default_factory=dict, init=False, repr=False)
    _ctx: TrialContext | None = field(default=None, init=False, repr=False)
    _last_errors: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _head_accuracy: dict[int, float] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------ lifecycle
    def begin_trial(self, network: Network, ctx: TrialContext) -> None:
        self._ctx = ctx
        self._counts = {
            depth: {neuron_id: 0 for neuron_id in head.source_ids}
            for depth, head in self.heads.items()
        }

    def observe(self, network: Network, tick: int) -> None:
        """Count spikes of every head's sources inside the readout window."""
        ctx = self._ctx
        if ctx is None or tick - 1 < ctx.readout_start:
            return
        neurons = network.neurons
        for counts in self._counts.values():
            for neuron_id in counts:
                if neurons[neuron_id].spiked:
                    counts[neuron_id] += 1

    def apply(self, network: Network, rewards: dict[int, float]) -> UpdateStats:
        """Update every head and (optionally) modulate its depth's plasticity."""
        stats = UpdateStats(rule=self.name)
        ctx = self._ctx
        window = ctx.readout_ticks if ctx is not None else 1
        targets_by_depth = ctx.targets_by_depth if ctx is not None else {}

        for depth, head in self.heads.items():
            targets = targets_by_depth.get(depth)
            if not targets:
                continue
            ordered = [targets.get(neuron_id, 0.0) for neuron_id in head.source_ids[: head.n_targets]]
            counts = self._counts.get(depth, {})
            self._head_accuracy[depth] = head.accuracy(counts, ordered, window)
            error = head.update(counts, ordered, window)
            self._last_errors[depth] = float(np.mean(np.abs(error)))
            if not self.modulate_plasticity:
                continue
            for index, unit_id in enumerate(head.source_ids[: head.n_targets]):
                local_error = float(error[index])
                if local_error == 0.0:
                    continue
                stats.merge(self._modulate(network, unit_id, local_error))
        return stats

    def end_epoch(self, network: Network, ctx: EpochContext) -> EpochStats:
        return EpochStats(
            rule=self.name,
            info={
                f"head{depth}_accuracy": round(value, 6)
                for depth, value in sorted(self._head_accuracy.items())
            }
            | {
                f"head{depth}_abs_error": round(value, 6)
                for depth, value in sorted(self._last_errors.items())
            },
        )

    def reset(self) -> None:
        self._counts.clear()
        self._ctx = None
        self._last_errors.clear()
        self._head_accuracy.clear()

    # -------------------------------------------------------------------- helpers
    @property
    def local_errors(self) -> dict[int, float]:
        """Last mean absolute local error per depth."""
        return dict(self._last_errors)

    @property
    def head_accuracy(self) -> dict[int, float]:
        """Last readout accuracy per depth."""
        return dict(self._head_accuracy)

    def _modulate(
        self,
        network: Network,
        unit_id: int,
        local_error: float,
    ) -> UpdateStats:
        """Apply ``eta_local * eligibility * local_error`` to a unit's inputs."""
        stats = UpdateStats(rule=self.name)
        for synapse in network.incoming_synapses(unit_id):
            if not synapse.learnable or synapse.eligibility == 0.0:
                continue
            old = synapse.weight
            delta = self.eta_local * synapse.eligibility * local_error
            if self.soft_bound:
                headroom = (
                    (self.w_max - synapse.weight)
                    if delta > 0.0
                    else (synapse.weight - self.w_min)
                )
                delta *= max(0.0, headroom)
            synapse.weight = max(self.w_min, min(self.w_max, synapse.weight + delta))
            if synapse.weight != old:
                stats.n_updates += 1
                stats.delta_abs_total += abs(synapse.weight - old)
                if self.record_changes:
                    stats.record(synapse, old)
        return stats

    @classmethod
    def build_for_task(
        cls,
        network: Network,
        intermediate_targets: Mapping[int, Sequence[Sequence[int]]],
        **options: Any,
    ) -> "LocalReadoutRule":
        """Create heads for a network from a task's intermediate targets.

        For every supervised depth, the head's sources are that depth's neurons
        in engine order, and the first ``len(target_vector)`` of them are the
        supervised units.  A clear error is raised when a depth does not have
        enough neurons - silently supervising fewer bits than the task declares
        would make the local error meaningless.
        """
        heads: dict[int, LocalReadoutHead] = {}
        for depth, per_pattern in sorted(intermediate_targets.items()):
            if not per_pattern:
                continue
            n_targets = len(per_pattern[0])
            neurons = network.neurons_at_depth(depth)
            if len(neurons) < n_targets:
                raise ValueError(
                    f"depth {depth} has {len(neurons)} neurons but the task "
                    f"supervises {n_targets} intermediate bits"
                )
            heads[depth] = LocalReadoutHead(
                depth=depth,
                source_ids=[neuron.id for neuron in neurons[:n_targets]],
                n_targets=n_targets,
                lr=float(options.get("lr", 0.1)),
            )
        return cls(heads=heads, **{k: v for k, v in options.items() if k != "lr"})

    def describe(self) -> dict[str, Any]:
        """Serialisable description including every head."""
        return {
            "name": self.name,
            "description": self.description,
            "eta_local": self.eta_local,
            "modulate_plasticity": self.modulate_plasticity,
            "heads": {depth: head.describe() for depth, head in sorted(self.heads.items())},
        }
