"""The :class:`Neuron` and its state.

Design notes (V1 debt D2, D3)
----------------------------
* A neuron carries a **stable integer id** assigned by its network.  V1 used
  ``id(obj)`` (the CPython object address) as an identity key in the synapse
  registry and in the ``fired_set``; object addresses are recycled after
  garbage collection, which silently corrupts credit assignment.
* A neuron carries an explicit ``depth`` and ``role``.  V1 inferred "is this a
  hidden neuron?" from ``label.startswith("Hid")``, which meant the engine had
  no notion of depth and learning rates could not depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from .params import NeuronParams

__all__ = ["Role", "NeuronState", "Neuron"]


class Role(IntEnum):
    """Functional role of a neuron inside a network.

    ``INPUT``
        Externally driven; its membrane potential is set directly.
    ``HIDDEN``
        Recurrent / internal unit, whatever its depth.
    ``OUTPUT``
        Task readout unit whose spikes are scored by the task.
    ``READOUT``
        Unit belonging to an auxiliary local readout head (V2.1).
    """

    INPUT = 0
    HIDDEN = 1
    OUTPUT = 2
    READOUT = 3

    @property
    def is_source(self) -> bool:
        """``True`` for roles that are driven externally rather than learned."""
        return self is Role.INPUT


@dataclass(slots=True)
class NeuronState:
    """Mutable membrane state.

    Attributes
    ----------
    v:
        Membrane potential.
    spike:
        ``1.0`` if the neuron emitted a spike on the current tick, else ``0.0``.
    refrac_abs:
        Remaining absolute-refractory ticks.
    refrac_rel:
        Remaining relative-refractory ticks.
    """

    v: float = 0.0
    spike: float = 0.0
    refrac_abs: int = 0
    refrac_rel: int = 0

    def reset(self) -> None:
        """Zero the whole state."""
        self.v = 0.0
        self.spike = 0.0
        self.refrac_abs = 0
        self.refrac_rel = 0


class Neuron:
    """A leaky integrate-and-fire unit with separate positive/negative leaks.

    The update order is **not** encapsulated in a single ``update()`` method:
    :mod:`biointegrator.core.engine` sequences the primitives explicitly so the
    exact V1 tick semantics stay readable and testable.  The order is, per
    neuron and per tick:

    1. ``integrate(I_in)`` with ``I_in`` returned by :meth:`DelayLine.advance`
    2. if absolute-refractory: ``tick_refractory()`` then ``silence()`` and stop
       (no leak - V1 did the same)
    3. ``thr = effective_threshold()`` which also decrements the relative
       refractory counter
    4. ``maybe_fire(thr)``; if it did not fire, ``leak()``
    """

    __slots__ = (
        "id",
        "depth",
        "role",
        "excitatory",
        "params",
        "label",
        "frozen",
        "state",
        "delay_line",
        "tags",
    )

    def __init__(
        self,
        neuron_id: int,
        depth: int = 0,
        role: Role = Role.HIDDEN,
        excitatory: bool = True,
        params: NeuronParams | None = None,
        label: str | None = None,
        frozen: bool = False,
        delay_line: Any = None,
        tags: dict[str, Any] | None = None,
    ) -> None:
        self.id = int(neuron_id)
        self.depth = int(depth)
        self.role = Role(role)
        self.excitatory = bool(excitatory)
        self.params = params if params is not None else NeuronParams()
        self.label = label if label is not None else f"{self.role.name}_{self.id}"
        self.frozen = bool(frozen)
        self.state = NeuronState()
        self.delay_line = delay_line
        self.tags: dict[str, Any] = dict(tags) if tags else {}

    # ------------------------------------------------------------------ state
    def reset_state(self) -> None:
        """Reset membrane potential, spike flag and refractory counters."""
        self.state.reset()
        if self.delay_line is not None:
            self.delay_line.clear()

    @property
    def threshold(self) -> float:
        """Base firing threshold."""
        return self.params.threshold

    @property
    def spiked(self) -> bool:
        """``True`` if the neuron spiked on the current tick."""
        return self.state.spike > 0.0

    # -------------------------------------------------------------- primitives
    def integrate(self, i_in: float) -> float:
        """Add synaptic input to the membrane potential and return the new value."""
        self.state.v += i_in
        return self.state.v

    def tick_refractory(self) -> None:
        """Decrement the absolute refractory counter by one tick."""
        if self.state.refrac_abs > 0:
            self.state.refrac_abs -= 1

    def in_absolute_refractory(self) -> bool:
        """``True`` while the neuron cannot fire at all."""
        return self.state.refrac_abs > 0

    def effective_threshold(self) -> float:
        """Threshold for this tick, decrementing the relative refractory counter.

        V1 behaviour: while ``refrac_rel > 0`` the threshold is multiplied by
        ``rel_alpha`` and the counter is decremented, regardless of whether the
        neuron then fires.
        """
        if self.state.refrac_rel > 0:
            self.state.refrac_rel -= 1
            return self.params.threshold * self.params.rel_alpha
        return self.params.threshold

    def maybe_fire(self, eff_threshold: float) -> bool:
        """Fire if the membrane potential reaches ``eff_threshold``.

        On firing the membrane potential is set to :attr:`NeuronParams.v_reset`
        and both refractory counters are armed.  No leak is applied on a firing
        tick (V1 behaviour).
        """
        if self.state.v >= eff_threshold:
            self.state.spike = 1.0
            self.state.v = self.params.v_reset
            self.state.refrac_abs = self.params.refrac_abs
            self.state.refrac_rel = self.params.refrac_rel
            return True
        return False

    def leak(self) -> None:
        """Apply the leak appropriate for the sign of the membrane potential."""
        v = self.state.v
        if v < 0.0:
            self.state.v = min(0.0, v + self.params.v_neg_leak)
        else:
            self.state.v = v * self.params.v_pos_leak

    def silence(self) -> None:
        """Clear the spike flag without touching the membrane potential."""
        self.state.spike = 0.0

    def inject(self, value: float) -> None:
        """Drive an input neuron directly from a stimulus.

        V1 ``inject_input`` semantics: a positive value sets the membrane
        potential to twice the threshold and emits a spike immediately; a
        non-positive value clears both.
        """
        if value > 0:
            self.state.v = self.params.threshold * 2.0
            self.state.spike = 1.0
        else:
            self.state.v = 0.0
            self.state.spike = 0.0

    # ------------------------------------------------------------------ helpers
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        kind = "exc" if self.excitatory else "inh"
        return (
            f"<Neuron {self.id} {self.label!r} d={self.depth} {self.role.name} "
            f"{kind} v={self.state.v:+.3f}>"
        )
