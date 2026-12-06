"""The tick engine: phase ordering and event-driven delivery.

V1's ``step()`` (``functions.py:266-291``) ran **two waves** per tick:

1. every inhibitory neuron updates, then every inhibition that just fired is
   delivered;
2. every excitatory neuron updates, then every excitation that just fired is
   delivered.

The purpose is that a ``delay=1`` inhibitory spike emitted on tick ``t`` lands
in the post-synaptic delay line before the excitatory wave of tick ``t+1``
*reads* it, so a coincidence of one excitatory and one inhibitory input can
cancel within a single tick.  That two-wave trick is the mechanism behind the
"one excitatory + one inhibitory hidden neuron" full-adder solution, so V2
keeps it as the default and promotes it to an explicit, configurable policy
(:class:`PhaseOrder`).

Update order inside a wave
--------------------------
Neurons are visited by ascending ``depth`` and, within a depth, in creation
order.  This reproduces the V1 layer-list traversal and keeps floating-point
accumulation order identical, which is what makes the V1 weight-update
regression test bit-exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Iterable, Iterator

from ..logging_setup import get_logger
from .neuron import Neuron, Role

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .network import Network

__all__ = ["PhaseOrder", "TickStats", "step_tick", "deliver_spikes", "update_wave"]

_log = get_logger(__name__)


class PhaseOrder(str, Enum):
    """Ordering of the inhibitory and excitatory waves inside one tick."""

    #: Inhibition is integrated and delivered first (V1 behaviour, default).
    INHIB_FIRST = "INHIB_FIRST"
    #: Excitation first; kept for ablation studies.
    EXC_FIRST = "EXC_FIRST"
    #: Single wave: every neuron updates, then every spike is delivered.
    SIMULTANEOUS = "SIMULTANEOUS"


@dataclass(slots=True)
class TickStats:
    """Per-tick diagnostics returned by :func:`step_tick`.

    Attributes
    ----------
    tick:
        Tick index after the increment (1-based, like V1's counter).
    spiked:
        Ids of the neurons that emitted a spike this tick, in update order.
    inhibitory_spiked / excitatory_spiked:
        Subsets of :attr:`spiked`.
    delivered_events:
        Number of synapse transmissions performed.
    delivered_weight:
        Sum of ``|weight|`` of the transmissions (a crude activity proxy).
    clamped:
        Number of delayed events whose delay exceeded the delay line.
    """

    tick: int
    spiked: tuple[int, ...] = ()
    inhibitory_spiked: tuple[int, ...] = ()
    excitatory_spiked: tuple[int, ...] = ()
    delivered_events: int = 0
    delivered_weight: float = 0.0
    clamped: int = 0
    phase_order: str = PhaseOrder.INHIB_FIRST.value

    @property
    def n_spikes(self) -> int:
        """Total number of spikes emitted this tick."""
        return len(self.spiked)


def _iter_neurons(net: "Network", *, excitatory: bool | None = None) -> Iterator[Neuron]:
    """Iterate neurons in engine order, optionally filtered by sign."""
    for neuron in net.iter_neurons():
        if excitatory is None or neuron.excitatory is excitatory:
            yield neuron


def update_wave(net: "Network", neurons: Iterable[Neuron]) -> list[int]:
    """Run one update wave over ``neurons`` and return the ids that spiked.

    The per-neuron sequence is the V1 sequence and is documented on
    :class:`~biointegrator.core.neuron.Neuron`.
    """
    spiked: list[int] = []
    for neuron in neurons:
        delay_line = neuron.delay_line
        arriving = delay_line.advance() if delay_line is not None else 0.0
        neuron.integrate(arriving)

        if neuron.in_absolute_refractory():
            neuron.tick_refractory()
            neuron.silence()
            continue

        eff_threshold = neuron.effective_threshold()
        if neuron.maybe_fire(eff_threshold):
            spiked.append(neuron.id)
        else:
            neuron.silence()
            neuron.leak()
    return spiked


def deliver_spikes(net: "Network", source_ids: Iterable[int]) -> tuple[int, float]:
    """Deliver the spikes of ``source_ids`` into post-synaptic delay lines.

    Returns ``(number_of_transmissions, sum_of_absolute_weights)``.
    """
    synapses = net.synapses
    outgoing = net.outgoing
    clamp = net.params.clamp_overlong_delay
    events = 0
    magnitude = 0.0
    for source_id in source_ids:
        for syn_id in outgoing.get(source_id, ()):
            syn = synapses[syn_id]
            post = net.neurons[syn.post]
            post.delay_line.push(syn.delay, syn.sign * syn.weight, clamp=clamp)
            events += 1
            magnitude += abs(syn.weight)
    return events, magnitude


def step_tick(net: "Network", phases: PhaseOrder | str | None = None) -> TickStats:
    """Advance ``net`` by exactly one tick and return :class:`TickStats`."""
    order = PhaseOrder(phases or net.params.phase_order)
    tick = net.sim.advance()

    spiked: list[int] = []
    inhib: list[int] = []
    exc: list[int] = []
    events = 0
    magnitude = 0.0

    if order is PhaseOrder.SIMULTANEOUS:
        fired = update_wave(net, net.iter_neurons())
        split = _split_by_sign(net, fired)
        inhib, exc = split
        e, m = deliver_spikes(net, fired)
        events += e
        magnitude += m
        spiked = fired
    else:
        first_is_inhibitory = order is PhaseOrder.INHIB_FIRST
        # Two waves: the first tuple element is the sign handled first.
        wave_signs = (False, True) if first_is_inhibitory else (True, False)
        for want_excitatory in wave_signs:
            fired = update_wave(net, _iter_neurons(net, excitatory=want_excitatory))
            if want_excitatory:
                exc = fired
            else:
                inhib = fired
            e, m = deliver_spikes(net, fired)
            events += e
            magnitude += m
        spiked = (inhib + exc) if first_is_inhibitory else (exc + inhib)

    stats = TickStats(
        tick=tick,
        spiked=tuple(spiked),
        inhibitory_spiked=tuple(inhib),
        excitatory_spiked=tuple(exc),
        delivered_events=events,
        delivered_weight=magnitude,
        clamped=_clamped_total(net),
        phase_order=order.value,
    )
    if net.params.record_spikes:
        net._record_spike_snapshot(tick, spiked)
    _log.debug(
        "tick=%d spikes=%d inhib=%d exc=%d events=%d",
        tick,
        len(spiked),
        len(inhib),
        len(exc),
        events,
    )
    return stats


def _split_by_sign(net: "Network", ids: Iterable[int]) -> tuple[list[int], list[int]]:
    """Partition neuron ids into ``(inhibitory, excitatory)`` keeping order."""
    inhib: list[int] = []
    exc: list[int] = []
    for nid in ids:
        (exc if net.neurons[nid].excitatory else inhib).append(nid)
    return inhib, exc


def _clamped_total(net: "Network") -> int:
    """Total number of delay-clamped events across the network."""
    total = 0
    for neuron in net.neurons.values():
        if neuron.delay_line is not None:
            total += neuron.delay_line.clamped_events
    return total


def input_roles(net: "Network") -> list[Neuron]:
    """Input neurons in engine order (convenience for stimulus injection)."""
    return [n for n in _iter_neurons(net) if n.role is Role.INPUT]
