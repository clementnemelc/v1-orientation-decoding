"""Immutable parameter containers for the dynamics core.

Every constant that V1 kept in module-level ``config.py`` globals or inlined as
a magic number now lives here as a frozen dataclass field, so that a run is
fully described by its parameter objects and can be snapshotted into a result
directory (V1 debt D5, D7, D12).

V1 -> V2 mapping
---------------
============================ ==========================================
``config.py`` / magic number  V2 location
============================ ==========================================
``ABS_TICKS = 2``            :class:`NeuronParams.refrac_abs`
``REL_TICKS = 5``            :class:`NeuronParams.refrac_rel`
``REL_ALPHA = 1.5``          :class:`NeuronParams.rel_alpha`
``V_RESET_NEG = -1.0``       :class:`NeuronParams.v_reset`
``V_POS_LEAK = 0.9``         :class:`NeuronParams.v_pos_leak`
``V_NEG_LEAK = 0.1``         :class:`NeuronParams.v_neg_leak`
``GLOBAL_TICK_COUNT``        :class:`SimState.tick` (per network)
``buffer_size=10``           :attr:`NeuronParams.delay_line_size`
hidden lr 0.5 / 0.15         rule parameters (see ``plasticity.legacy``)
============================ ==========================================
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "NeuronParams",
    "SynapseParams",
    "SimParams",
    "SimState",
]


@dataclass(frozen=True, slots=True)
class NeuronParams:
    """Leaky integrate-and-fire parameters for a single neuron.

    The defaults reproduce the V1 ``config.py`` constants exactly, so a
    network built with default parameters has V1 dynamics.

    Attributes
    ----------
    threshold:
        Base firing threshold in membrane-potential units.
    v_pos_leak:
        Multiplicative decay applied to a positive membrane potential on a
        tick in which the neuron does not fire (V1: ``v *= V_POS_LEAK``).
    v_neg_leak:
        Additive re-polarisation applied to a negative membrane potential on a
        tick in which the neuron does not fire (V1: ``v = min(0, v + V_NEG_LEAK)``).
    v_reset:
        Membrane potential assigned immediately after a spike.
    refrac_abs:
        Number of ticks during which the neuron cannot fire at all.  During an
        absolute refractory tick V1 neither fires nor leaks; V2 preserves that.
    refrac_rel:
        Number of ticks during which the effective threshold is raised by
        :attr:`rel_alpha`.
    rel_alpha:
        Relative refractory threshold multiplier.
    delay_line_size:
        Length of the per-neuron delay line.  A spike with delay ``d`` needs
        ``d <= delay_line_size``; longer delays are clamped by the V1 engine and
        rejected by the V2 engine unless ``SimParams.clamp_overlong_delay``.
    """

    threshold: float = 0.5
    v_pos_leak: float = 0.9
    v_neg_leak: float = 0.1
    v_reset: float = -1.0
    refrac_abs: int = 2
    refrac_rel: int = 5
    rel_alpha: float = 1.5
    delay_line_size: int = 10

    def __post_init__(self) -> None:
        if self.threshold <= 0.0:
            raise ValueError("threshold must be positive")
        if not 0.0 < self.v_pos_leak <= 1.0:
            raise ValueError("v_pos_leak must be in (0, 1]")
        if self.v_neg_leak < 0.0:
            raise ValueError("v_neg_leak must be non-negative")
        if self.refrac_abs < 0 or self.refrac_rel < 0:
            raise ValueError("refractory counts must be non-negative")
        if self.rel_alpha < 1.0:
            raise ValueError("rel_alpha must be >= 1")
        if self.delay_line_size < 1:
            raise ValueError("delay_line_size must be >= 1")

    @classmethod
    def v1_defaults(cls) -> "NeuronParams":
        """Return the parameter set that reproduces V1 ``config.py``."""
        return cls()

    def with_(self, **changes: Any) -> "NeuronParams":
        """Return a copy with ``changes`` applied."""
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class SynapseParams:
    """Default properties for new synapses.

    Attributes
    ----------
    weight_min / weight_max:
        Hard weight bounds enforced by every rule unless the rule opts into
        unbounded updates.
    delay:
        Default transmission delay in ticks.
    round_decimals:
        If not ``None``, weights are rounded to this many decimals after each
        update.  V1 did ``round(w, 2)`` on every update; the V2 legacy rule
        keeps 2 decimals for bit-exact equivalence, while the three-factor
        rules default to ``None`` (no artificial quantisation).
    """

    weight_min: float = 0.0
    weight_max: float = 1.0
    delay: int = 1
    round_decimals: int | None = None

    def __post_init__(self) -> None:
        if self.weight_max <= self.weight_min:
            raise ValueError("weight_max must be greater than weight_min")
        if self.delay < 1:
            raise ValueError("delay must be >= 1")
        if self.round_decimals is not None and self.round_decimals < 0:
            raise ValueError("round_decimals must be non-negative or None")


@dataclass(frozen=True, slots=True)
class SimParams:
    """Simulation-level parameters shared by a network.

    Attributes
    ----------
    ticks_per_trial:
        Default number of engine ticks in one stimulus presentation.
    phase_order:
        Ordering of the inhibitory and excitatory waves inside a tick.  Stored
        as a plain string to keep ``core`` free of an import cycle with
        :mod:`biointegrator.core.engine`; use :class:`PhaseOrder` values, they
        are ``str`` enums.
    record_spikes:
        Keep a per-tick spike dictionary on the network.  Off by default
        because a 256-pattern 4-bit multiplier x 30 seeds sweep does not need
        it, and it costs memory.
    clamp_overlong_delay:
        V1 silently clamped delays longer than the delay line.  V2 raises a
        ``ValueError`` instead; set this to ``True`` only when reproducing V1.
    strict:
        Reject obviously inconsistent operations (duplicate synapses,
        connecting an unknown neuron id) instead of ignoring them.
    """

    ticks_per_trial: int = 8
    readout_ticks: int = 2
    phase_order: str = "INHIB_FIRST"
    record_spikes: bool = False
    clamp_overlong_delay: bool = False
    strict: bool = True

    def __post_init__(self) -> None:
        if self.ticks_per_trial < 1:
            raise ValueError("ticks_per_trial must be >= 1")
        if not 1 <= self.readout_ticks <= self.ticks_per_trial:
            raise ValueError("readout_ticks must be within [1, ticks_per_trial]")


@dataclass(slots=True)
class SimState:
    """Mutable per-network simulation state (V1 debt D5).

    Replaces the module-level ``config.GLOBAL_TICK_COUNT`` that V1 mutated from
    inside ``functions.step``.  Each :class:`~biointegrator.core.network.Network`
    owns exactly one :class:`SimState`, so any number of networks can be
    simulated concurrently, in threads or processes, without interference.
    """

    tick: int = 0
    trial: int = 0
    epoch: int = 0

    def advance(self) -> int:
        """Advance one tick and return the new tick index."""
        self.tick += 1
        return self.tick

    def reset(self) -> None:
        """Reset the tick counter (trial and epoch counters are kept)."""
        self.tick = 0
