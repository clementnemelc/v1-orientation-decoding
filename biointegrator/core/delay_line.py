"""Per-neuron delay line.

This replaces the V1 ``input_buffer`` index hack (``functions.py:180-212``):

.. code-block:: python

    idx = max(0, min(syn["d"] - 1, len(buf) - 1))
    buf[idx] += syn["sign"] * syn["w"]

The V1 buffer conflated three things: a queue of arriving events, a "one slot
per tick" clock, and a silent clamp that turned any delay longer than the
buffer into "arrives immediately".  V2 keeps exactly the same *timing* (so the
V1 regression tests still hold) but names the operation, validates the delay,
and makes the clamp an explicit opt-in.

Timing contract
---------------
``push(delay, value)`` writes ``value`` into slot ``delay - 1``.  ``advance()``
is called once per tick by the engine, returns the slot-0 content (the input
arriving at the soma *this* tick) and shifts the line by one slot.  Therefore a
spike emitted on tick ``t`` with delay ``d`` is integrated by the post-synaptic
neuron on tick ``t + d`` - which is the convention the V1 delay-shift trick
relied on when it moved the direct ``Input -> Output`` synapses from ``d=1`` to
``d=2`` to stay time-coherent with the two-hop hidden path.
"""

from __future__ import annotations

from typing import Iterator

__all__ = ["DelayLine"]


class DelayLine:
    """A fixed-length shift register of arriving post-synaptic events."""

    __slots__ = ("_slots", "size", "clamped_events")

    def __init__(self, size: int = 10) -> None:
        if size < 1:
            raise ValueError("delay line size must be >= 1")
        self.size = int(size)
        self._slots: list[float] = [0.0] * self.size
        #: Number of events whose delay exceeded the line and was clamped.
        self.clamped_events = 0

    # ------------------------------------------------------------------ pushing
    def push(self, delay: int, value: float, *, clamp: bool = False) -> int:
        """Schedule ``value`` ``delay`` ticks ahead and return the slot index used.

        Parameters
        ----------
        delay:
            Transmission delay in ticks; must be ``>= 1``.
        value:
            Signed post-synaptic contribution.
        clamp:
            When ``True``, a delay longer than the line is clamped to the last
            slot (V1 behaviour).  When ``False`` (default) it raises.
        """
        if delay < 1:
            raise ValueError(f"delay must be >= 1, got {delay}")
        if delay > self.size:
            if not clamp:
                raise ValueError(
                    f"delay {delay} exceeds delay line size {self.size}; "
                    "increase neuron delay_line_size or enable clamping"
                )
            index = self.size - 1
            self.clamped_events += 1
        else:
            index = delay - 1
        self._slots[index] += value
        return index

    def add_at(self, index: int, value: float) -> None:
        """Add ``value`` to an absolute slot index (used by tests and debuggers)."""
        if not 0 <= index < self.size:
            raise IndexError(f"slot {index} outside delay line of size {self.size}")
        self._slots[index] += value

    # ----------------------------------------------------------------- advancing
    def advance(self) -> float:
        """Shift one tick and return the input arriving at the soma this tick."""
        arriving = self._slots[0]
        # Slots 1..n-1 shift down; the tail is cleared for future events.
        for i in range(1, self.size):
            self._slots[i - 1] = self._slots[i]
        self._slots[-1] = 0.0
        return arriving

    # ------------------------------------------------------------------- reading
    def clear(self) -> None:
        """Zero every slot."""
        for i in range(self.size):
            self._slots[i] = 0.0
        self.clamped_events = 0

    @property
    def pending(self) -> float:
        """Sum of all in-flight events."""
        return sum(self._slots)

    def snapshot(self) -> tuple[float, ...]:
        """Immutable copy of the current slot contents."""
        return tuple(self._slots)

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[float]:
        return iter(self._slots)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<DelayLine size={self.size} pending={self.pending:.3f}>"
