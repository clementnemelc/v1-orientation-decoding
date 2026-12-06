"""The :class:`Network` container.

Responsibilities (and only these)
---------------------------------
* own neurons and synapses, with stable integer ids;
* expose explicit layers (a ``depth -> [neuron ids]`` map) so that no code ever
  needs to register a layer into a caller's global namespace (V1 debt D1);
* own its random generator and its tick counter, so many networks can run
  concurrently and every run is reproducible (V1 debts D4, D5, D12);
* own the adjacency indices and the per-neuron delay lines;
* delegate tick execution to :mod:`biointegrator.core.engine` and graph export
  to :mod:`biointegrator.structure.graph`.

It deliberately contains **no plasticity and no growth logic**: rules and
policies are passed in from the outside by the bench runner, which is what
keeps the three layers orthogonal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from ..logging_setup import get_logger
from .delay_line import DelayLine
from .engine import PhaseOrder, TickStats, step_tick
from .neuron import Neuron, Role
from .params import NeuronParams, SimParams, SimState, SynapseParams
from .synapse import Synapse, SynapseOrigin

__all__ = ["Network", "DegreeStats"]

_log = get_logger(__name__)

_MISSING = object()


@dataclass(frozen=True, slots=True)
class DegreeStats:
    """Fan-in / fan-out statistics of a network."""

    max_fan_in: int
    max_fan_out: int
    mean_fan_in: float
    mean_fan_out: float
    max_depth: int
    n_layers: int


class Network:
    """A spiking network with explicit layers, delays and stable identities.

    Parameters
    ----------
    params:
        Simulation parameters (tick budgets, phase order, strictness).
    neuron_params:
        Default per-neuron dynamics.
    synapse_params:
        Default synapse bounds and delay.
    seed:
        Seed for the network's own :class:`numpy.random.Generator`.  ``None``
        draws entropy from the OS, which is recorded in
        :attr:`seed_used` so a run can still be described.
    name:
        Human-readable network name used in reports and exports.
    """

    def __init__(
        self,
        params: SimParams | None = None,
        neuron_params: NeuronParams | None = None,
        synapse_params: SynapseParams | None = None,
        seed: int | None = None,
        name: str = "network",
    ) -> None:
        self.params = params if params is not None else SimParams()
        self.neuron_params = neuron_params if neuron_params is not None else NeuronParams()
        self.synapse_params = synapse_params if synapse_params is not None else SynapseParams()
        self.name = name

        self.neurons: dict[int, Neuron] = {}
        self.synapses: dict[int, Synapse] = {}
        #: ``depth -> [neuron ids]`` in creation order (V1 debt D1, D3).
        self.layers: dict[int, list[int]] = {}
        #: ``neuron id -> [outgoing synapse ids]``
        self.outgoing: dict[int, list[int]] = {}
        #: ``neuron id -> [incoming synapse ids]``
        self.incoming: dict[int, list[int]] = {}

        self.sim = SimState()
        self.rng = np.random.default_rng(seed)
        self._seed = seed
        self.spike_history: list[dict[int, float]] = []

        self._next_neuron_id = 0
        self._next_synapse_id = 0

    # ------------------------------------------------------------------ metadata
    @property
    def seed(self) -> int | None:
        """The seed requested at construction time (``None`` means entropy)."""
        return self._seed

    @property
    def seed_used(self) -> int:
        """A concrete seed for reporting, even when construction used entropy."""
        if self._seed is not None:
            return self._seed
        return int(self.rng.integers(0, 2**31 - 1))

    def rng_state(self) -> dict[str, Any]:
        """JSON-serialisable generator state, for run snapshots."""
        return dict(self.rng.bit_generator.state)

    def restore_rng_state(self, state: dict[str, Any]) -> None:
        """Restore a state previously obtained from :meth:`rng_state`."""
        self.rng.bit_generator.state = state

    @property
    def n_neurons(self) -> int:
        """Total number of neurons."""
        return len(self.neurons)

    @property
    def n_synapses(self) -> int:
        """Total number of synapses."""
        return len(self.synapses)

    @property
    def n_layers(self) -> int:
        """Number of occupied depths."""
        return len(self.layers)

    @property
    def n_hidden(self) -> int:
        """Number of neurons with role ``HIDDEN``."""
        return sum(1 for n in self.neurons.values() if n.role is Role.HIDDEN)

    @property
    def n_learnable_synapses(self) -> int:
        """Synapses a rule is allowed to change (``plastic`` and not frozen)."""
        return sum(1 for s in self.synapses.values() if s.learnable)

    @property
    def learnable_synapse_ratio(self) -> float:
        """Fraction of synapses that are learnable, in ``[0, 1]``.

        This is the project's headline metric: it quantifies how much of a
        working circuit had to be hand-wired versus how much a local rule
        actually acquired.
        """
        if not self.synapses:
            return 0.0
        return self.n_learnable_synapses / len(self.synapses)

    @property
    def tick(self) -> int:
        """Current tick counter of the owning :class:`SimState`."""
        return self.sim.tick

    # ------------------------------------------------------------------ traversal
    def iter_neurons(self) -> Iterator[Neuron]:
        """Iterate neurons in engine order: ascending depth, creation order."""
        for depth in sorted(self.layers):
            for neuron_id in self.layers[depth]:
                yield self.neurons[neuron_id]

    def neurons_at_depth(self, depth: int) -> list[Neuron]:
        """Neurons at an exact depth, in creation order."""
        return [self.neurons[nid] for nid in self.layers.get(depth, ())]

    def neurons_in_role(self, role: Role | str) -> list[Neuron]:
        """Neurons with a given role, in engine order."""
        role = Role(role)
        return [n for n in self.iter_neurons() if n.role is role]

    def depths(self) -> list[int]:
        """Sorted list of occupied depths."""
        return sorted(self.layers)

    def input_neurons(self) -> list[Neuron]:
        """Input-role neurons in engine order; used for stimulus injection."""
        return self.neurons_in_role(Role.INPUT)

    def output_neurons(self) -> list[Neuron]:
        """Output-role neurons in engine order; used for readout."""
        return self.neurons_in_role(Role.OUTPUT)

    def incoming_synapses(self, neuron_id: int) -> list[Synapse]:
        """Synapses targeting ``neuron_id``."""
        return [self.synapses[s] for s in self.incoming.get(neuron_id, ())]

    def outgoing_synapses(self, neuron_id: int) -> list[Synapse]:
        """Synapses leaving ``neuron_id``."""
        return [self.synapses[s] for s in self.outgoing.get(neuron_id, ())]

    # ------------------------------------------------------------------ building
    def add_neuron(
        self,
        depth: int,
        role: Role | str = Role.HIDDEN,
        *,
        threshold: float | None = None,
        excitatory: bool = True,
        label: str | None = None,
        params: NeuronParams | None = None,
        frozen: bool = False,
        delay_line_size: int | None = None,
        tags: dict[str, Any] | None = None,
    ) -> Neuron:
        """Create a neuron, register it in its depth layer and return it.

        The neuron gets the next free integer id; ids are never reused and are
        stable for the lifetime of the network (V1 debt D2).
        """
        base = params if params is not None else self.neuron_params
        if threshold is not None:
            base = base.with_(threshold=float(threshold))
        if delay_line_size is not None:
            base = base.with_(delay_line_size=int(delay_line_size))

        depth = int(depth)
        neuron_id = self._next_neuron_id
        self._next_neuron_id += 1
        neuron = Neuron(
            neuron_id=neuron_id,
            depth=depth,
            role=Role(role),
            excitatory=excitatory,
            params=base,
            label=label,
            frozen=frozen,
            delay_line=DelayLine(base.delay_line_size),
            tags=tags,
        )
        self.neurons[neuron_id] = neuron
        self.layers.setdefault(depth, []).append(neuron_id)
        self.outgoing[neuron_id] = []
        self.incoming[neuron_id] = []
        return neuron

    def add_neurons(
        self,
        count: int,
        depth: int,
        role: Role | str = Role.HIDDEN,
        *,
        label_prefix: str | None = None,
        **kwargs: Any,
    ) -> list[Neuron]:
        """Create ``count`` neurons at one depth (the V1 ``create_layer`` job).

        Unlike V1 there is no ``register_to_globals`` escape hatch: the layer
        is retrievable from :attr:`layers`, which is an explicit member of the
        network (V1 debt D1).
        """
        if count < 0:
            raise ValueError("count must be non-negative")
        created: list[Neuron] = []
        prefix = label_prefix if label_prefix is not None else Role(role).name.title()
        for index in range(count):
            created.append(
                self.add_neuron(
                    depth,
                    role,
                    label=f"{prefix}_{index}",
                    **kwargs,
                )
            )
        return created

    def connect(
        self,
        pre: int | Neuron,
        post: int | Neuron,
        weight: float,
        delay: int | None = None,
        sign: int | None = None,
        *,
        plastic: bool = True,
        frozen: bool = False,
        origin: SynapseOrigin | str = SynapseOrigin.HANDWIRED,
        allow_duplicate: bool = False,
        tags: dict[str, float | str] | None = None,
    ) -> Synapse:
        """Create a synapse from ``pre`` to ``post`` and return it.

        Parameters
        ----------
        weight:
            Non-negative magnitude; the sign is carried separately.
        delay:
            Ticks; defaults to :attr:`SynapseParams.delay`.  A spike emitted on
            tick ``t`` is integrated by the post-synaptic neuron on tick
            ``t + delay``.
        sign:
            ``+1`` / ``-1``; defaults to the pre-synaptic neuron's sign.
        allow_duplicate:
            V1 silently skipped a second synapse between the same pair.  V2
            rejects it by default because silent skips hide wiring bugs.  A
            *self*-synapse (``pre == post``) is allowed either way: it is a legal
            recurrent motif and the surrogate-gradient baseline relies on it.
        """
        pre_id = pre.id if isinstance(pre, Neuron) else int(pre)
        post_id = post.id if isinstance(post, Neuron) else int(post)
        if self.params.strict:
            for neuron_id in (pre_id, post_id):
                if neuron_id not in self.neurons:
                    raise KeyError(f"unknown neuron id {neuron_id}")
        if pre_id == post_id:
            # A self-synapse is a legitimate recurrent motif (a neuron feeding its
            # own delay line, which is how a recurrent model such as the
            # surrogate-gradient baseline expresses its hidden recurrence), so it
            # is allowed rather than rejected - but it is unusual enough to log.
            _log.debug("creating self-synapse on neuron %d", pre_id)

        if not allow_duplicate:
            for syn_id in self.outgoing.get(pre_id, ()):
                if self.synapses[syn_id].post == post_id:
                    raise ValueError(
                        f"synapse {pre_id}->{post_id} already exists "
                        "(pass allow_duplicate=True to add a parallel synapse)"
                    )

        pre_neuron = self.neurons[pre_id]
        actual_delay = self.synapse_params.delay if delay is None else int(delay)
        actual_sign = (1 if pre_neuron.excitatory else -1) if sign is None else int(sign)
        weight = abs(float(weight))

        if actual_delay > pre_neuron.delay_line.size and not self.params.clamp_overlong_delay:
            raise ValueError(
                f"delay {actual_delay} exceeds delay line size "
                f"{pre_neuron.delay_line.size} of pre-neuron {pre_id}; "
                "create the neuron with a larger delay_line_size or enable "
                "SimParams.clamp_overlong_delay"
            )

        syn_id = self._next_synapse_id
        self._next_synapse_id += 1
        synapse = Synapse(
            id=syn_id,
            pre=pre_id,
            post=post_id,
            weight=weight,
            delay=actual_delay,
            sign=actual_sign,
            plastic=plastic,
            frozen=frozen,
            origin=SynapseOrigin(origin),
            initial_weight=weight,
            tags=dict(tags) if tags else {},
        )
        self.synapses[syn_id] = synapse
        self.outgoing[pre_id].append(syn_id)
        self.incoming[post_id].append(syn_id)
        return synapse

    def connect_layers(
        self,
        sources: Sequence[int | Neuron] | Iterable[int | Neuron],
        targets: Sequence[int | Neuron] | Iterable[int | Neuron],
        *,
        weight_range: tuple[float, float] | None = None,
        weight: float | None = None,
        delay: int | None = None,
        sign: int | None = None,
        plastic: bool = True,
        frozen: bool = False,
        origin: SynapseOrigin | str = SynapseOrigin.HANDWIRED,
        skip_existing: bool = True,
        round_decimals: int | None = None,
    ) -> list[Synapse]:
        """Fully connect two collections of neurons (V1 ``fully_connect``).

        Weights are drawn from the network's own generator, so the wiring is
        reproducible from the network seed alone (V1 debts D12).
        """
        if weight is None:
            lo, hi = weight_range if weight_range is not None else (
                self.synapse_params.weight_min,
                self.synapse_params.weight_max,
            )
        else:
            lo = hi = float(weight)

        existing = {
            (s.pre, s.post) for s in self.synapses.values()
        } if skip_existing else set()

        created: list[Synapse] = []
        for src in sources:
            src_id = src.id if isinstance(src, Neuron) else int(src)
            for tgt in targets:
                tgt_id = tgt.id if isinstance(tgt, Neuron) else int(tgt)
                if (src_id, tgt_id) in existing:
                    continue
                if weight is None:
                    w = float(self.rng.uniform(lo, hi))
                else:
                    w = lo
                if round_decimals is not None:
                    w = round(w, round_decimals)
                created.append(
                    self.connect(
                        src_id,
                        tgt_id,
                        w,
                        delay=delay,
                        sign=sign,
                        plastic=plastic,
                        frozen=frozen,
                        origin=origin,
                        allow_duplicate=True,
                    )
                )
                existing.add((src_id, tgt_id))
        return created

    def disconnect(self, pre: int | Neuron, post: int | Neuron) -> int:
        """Remove every synapse from ``pre`` to ``post``; return how many."""
        pre_id = pre.id if isinstance(pre, Neuron) else int(pre)
        post_id = post.id if isinstance(post, Neuron) else int(post)
        doomed = [
            syn_id
            for syn_id in list(self.outgoing.get(pre_id, ()))
            if self.synapses[syn_id].post == post_id
        ]
        for syn_id in doomed:
            self.remove_synapse(syn_id)
        return len(doomed)

    def remove_synapse(self, synapse_id: int) -> None:
        """Delete one synapse and fix up the adjacency indices."""
        synapse = self.synapses.pop(synapse_id, None)
        if synapse is None:
            return
        try:
            self.outgoing[synapse.pre].remove(synapse_id)
        except (KeyError, ValueError):  # pragma: no cover - defensive
            pass
        try:
            self.incoming[synapse.post].remove(synapse_id)
        except (KeyError, ValueError):  # pragma: no cover - defensive
            pass

    def remove_neuron(self, neuron_id: int) -> None:
        """Delete a neuron together with all of its synapses."""
        if neuron_id not in self.neurons:
            return
        for syn in list(self.incoming.get(neuron_id, ())) + list(
            self.outgoing.get(neuron_id, ())
        ):
            self.remove_synapse(syn)
        neuron = self.neurons.pop(neuron_id)
        self.layers.get(neuron.depth, []).remove(neuron_id)
        if not self.layers.get(neuron.depth):
            self.layers.pop(neuron.depth, None)
        self.outgoing.pop(neuron_id, None)
        self.incoming.pop(neuron_id, None)

    # ------------------------------------------------------------------ dynamics
    def step(self, phases: PhaseOrder | str | None = None) -> TickStats:
        """Advance the whole network by one tick (see :func:`engine.step_tick`)."""
        return step_tick(self, phases)

    def inject(self, values: Sequence[float], neurons: Sequence[Neuron] | None = None) -> None:
        """Drive input neurons with one stimulus vector (V1 ``inject_input``)."""
        targets = list(neurons) if neurons is not None else self.input_neurons()
        if len(targets) != len(values):
            raise ValueError(
                f"stimulus has {len(values)} values but {len(targets)} input neurons"
            )
        for neuron, value in zip(targets, values):
            neuron.inject(float(value))

    def reset_state(self) -> None:
        """Reset every neuron, the tick counter and the spike history."""
        for neuron in self.neurons.values():
            neuron.reset_state()
        self.sim.reset()
        self.spike_history.clear()

    def clear_eligibility(self) -> None:
        """Zero the eligibility trace of every synapse."""
        for synapse in self.synapses.values():
            synapse.reset_eligibility()

    def _record_spike_snapshot(self, tick: int, spiked: Iterable[int]) -> None:
        """Append a per-tick spike dictionary to :attr:`spike_history`."""
        snapshot = {neuron_id: 0.0 for neuron_id in self.neurons}
        for neuron_id in spiked:
            snapshot[neuron_id] = 1.0
        self.spike_history.append(snapshot)

    # ------------------------------------------------------------------- freezing
    def freeze(
        self,
        predicate: Callable[[Neuron | Synapse], bool],
        *,
        neurons: bool = True,
        synapses: bool = True,
    ) -> dict[str, int]:
        """Freeze everything matching ``predicate``.

        Freezing is a first-class semantic: neurons and synapses both carry a
        ``frozen`` flag and every rule in :mod:`biointegrator.plasticity`
        honours it, which is what makes greedy depth growth (cascade
        correlation) possible without catastrophic forgetting.
        """
        frozen_neurons = 0
        frozen_synapses = 0
        if neurons:
            for neuron in self.neurons.values():
                if predicate(neuron):
                    neuron.frozen = True
                    frozen_neurons += 1
        if synapses:
            for synapse in self.synapses.values():
                if predicate(synapse):
                    synapse.frozen = True
                    frozen_synapses += 1
        return {"neurons": frozen_neurons, "synapses": frozen_synapses}

    def freeze_ids(self, *, neuron_ids: Iterable[int] = (), synapse_ids: Iterable[int] = ()) -> int:
        """Freeze by explicit id and return the number of items frozen."""
        count = 0
        for neuron_id in neuron_ids:
            if neuron_id in self.neurons:
                self.neurons[neuron_id].frozen = True
                count += 1
        for syn_id in synapse_ids:
            if syn_id in self.synapses:
                self.synapses[syn_id].frozen = True
                count += 1
        return count

    def unfreeze_all(self) -> None:
        """Clear every freeze flag (neurons and synapses)."""
        for neuron in self.neurons.values():
            neuron.frozen = False
        for synapse in self.synapses.values():
            synapse.frozen = False

    # --------------------------------------------------------------- graph views
    def to_graph(self):
        """Return a dependency-free directed graph view of the network.

        The graph keeps delays and weights as edge attributes so that
        :mod:`biointegrator.structure` can compute the critical path without
        re-reading the network.
        """
        from ..structure.graph import digraph_from_network

        return digraph_from_network(self)

    def to_networkx(self):
        """Return a :class:`networkx.DiGraph` view (optional dependency)."""
        from ..structure.graph import to_networkx

        return to_networkx(self.to_graph())

    def subgraph(
        self,
        *,
        min_depth: int | None = None,
        max_depth: int | None = None,
        role: Role | str | None = None,
        include_inputs: bool = False,
    ) -> "Network":
        """Extract an induced sub-network, preserving ids and weights.

        Delays, weights, plasticity flags and freeze flags are carried over, so
        the sub-network simulates exactly like the corresponding slice of the
        parent.
        """
        keep = []
        wanted_role = Role(role) if role is not None else None
        for neuron in self.iter_neurons():
            if min_depth is not None and neuron.depth < min_depth:
                continue
            if max_depth is not None and neuron.depth > max_depth:
                continue
            if wanted_role is not None and neuron.role is not wanted_role:
                continue
            keep.append(neuron)
        keep_ids = {n.id for n in keep}
        if include_inputs:
            for neuron in self.input_neurons():
                keep_ids.add(neuron.id)
                if neuron.id not in {n.id for n in keep}:
                    keep.append(neuron)
        keep.sort(key=lambda n: (n.depth, n.id))

        child = Network(
            params=self.params,
            neuron_params=self.neuron_params,
            synapse_params=self.synapse_params,
            seed=self._seed,
            name=f"{self.name}:sub",
        )
        child._next_neuron_id = self._next_neuron_id
        child._next_synapse_id = self._next_synapse_id
        for neuron in keep:
            clone = Neuron(
                neuron_id=neuron.id,
                depth=neuron.depth,
                role=neuron.role,
                excitatory=neuron.excitatory,
                params=neuron.params,
                label=neuron.label,
                frozen=neuron.frozen,
                delay_line=DelayLine(neuron.params.delay_line_size),
                tags=dict(neuron.tags),
            )
            clone.state.v = neuron.state.v
            clone.state.spike = neuron.state.spike
            clone.state.refrac_abs = neuron.state.refrac_abs
            clone.state.refrac_rel = neuron.state.refrac_rel
            child.neurons[clone.id] = clone
            child.layers.setdefault(clone.depth, []).append(clone.id)
            child.outgoing[clone.id] = []
            child.incoming[clone.id] = []
        child.sim.tick = self.sim.tick
        for synapse in self.synapses.values():
            if synapse.pre in keep_ids and synapse.post in keep_ids:
                clone_syn = Synapse(
                    id=synapse.id,
                    pre=synapse.pre,
                    post=synapse.post,
                    weight=synapse.weight,
                    delay=synapse.delay,
                    sign=synapse.sign,
                    plastic=synapse.plastic,
                    frozen=synapse.frozen,
                    eligibility=synapse.eligibility,
                    origin=synapse.origin,
                    initial_weight=synapse.initial_weight,
                    tags=dict(synapse.tags),
                )
                child.synapses[clone_syn.id] = clone_syn
                child.outgoing[clone_syn.pre].append(clone_syn.id)
                child.incoming[clone_syn.post].append(clone_syn.id)
        return child

    def clone(self, *, keep_state: bool = True, name: str | None = None) -> "Network":
        """Deep-copy the network (used by baselines and by the sweep runner)."""
        copy = Network(
            params=self.params,
            neuron_params=self.neuron_params,
            synapse_params=self.synapse_params,
            seed=self._seed,
            name=name if name is not None else self.name,
        )
        copy._next_neuron_id = self._next_neuron_id
        copy._next_synapse_id = self._next_synapse_id
        for neuron in self.iter_neurons():
            clone = Neuron(
                neuron_id=neuron.id,
                depth=neuron.depth,
                role=neuron.role,
                excitatory=neuron.excitatory,
                params=neuron.params,
                label=neuron.label,
                frozen=neuron.frozen,
                delay_line=DelayLine(neuron.params.delay_line_size),
                tags=dict(neuron.tags),
            )
            if keep_state:
                clone.state.v = neuron.state.v
                clone.state.spike = neuron.state.spike
                clone.state.refrac_abs = neuron.state.refrac_abs
                clone.state.refrac_rel = neuron.state.refrac_rel
            copy.neurons[clone.id] = clone
            copy.layers.setdefault(clone.depth, []).append(clone.id)
            copy.outgoing[clone.id] = []
            copy.incoming[clone.id] = []
        for synapse in self.synapses.values():
            clone_syn = Synapse(
                id=synapse.id,
                pre=synapse.pre,
                post=synapse.post,
                weight=synapse.weight,
                delay=synapse.delay,
                sign=synapse.sign,
                plastic=synapse.plastic,
                frozen=synapse.frozen,
                eligibility=synapse.eligibility,
                origin=synapse.origin,
                initial_weight=synapse.initial_weight,
                tags=dict(synapse.tags),
            )
            copy.synapses[clone_syn.id] = clone_syn
            copy.outgoing[clone_syn.pre].append(clone_syn.id)
            copy.incoming[clone_syn.post].append(clone_syn.id)
        if keep_state:
            copy.sim.tick = self.sim.tick
            copy.sim.trial = self.sim.trial
            copy.sim.epoch = self.sim.epoch
            copy.spike_history = [dict(snap) for snap in self.spike_history]
        return copy

    def apply_weights(self, weights: dict[int, float]) -> int:
        """Bulk-assign synapse weights by id; returns how many were applied."""
        applied = 0
        for syn_id, value in weights.items():
            synapse = self.synapses.get(syn_id)
            if synapse is not None:
                synapse.weight = float(value)
                applied += 1
        return applied

    def weight_matrix(self) -> dict[tuple[int, int], float]:
        """Map ``(pre, post) -> weight`` for inspection and tests."""
        return {s.key: s.weight for s in self.synapses.values()}

    # ------------------------------------------------------------------ diagnostics
    def degree_stats(self) -> DegreeStats:
        """Fan-in / fan-out / depth statistics."""
        if not self.neurons:
            return DegreeStats(0, 0, 0.0, 0.0, 0, 0)
        fan_in = [len(self.incoming.get(n.id, ())) for n in self.neurons.values()]
        fan_out = [len(self.outgoing.get(n.id, ())) for n in self.neurons.values()]
        return DegreeStats(
            max_fan_in=max(fan_in),
            max_fan_out=max(fan_out),
            mean_fan_in=sum(fan_in) / len(fan_in),
            mean_fan_out=sum(fan_out) / len(fan_out),
            max_depth=max(self.layers) if self.layers else 0,
            n_layers=len(self.layers),
        )

    def validate(self) -> list[str]:
        """Return a list of structural problems; empty means consistent."""
        problems: list[str] = []
        for syn in self.synapses.values():
            if syn.pre not in self.neurons:
                problems.append(f"synapse {syn.id} has unknown pre neuron {syn.pre}")
            if syn.post not in self.neurons:
                problems.append(f"synapse {syn.id} has unknown post neuron {syn.post}")
            pre = self.neurons.get(syn.pre)
            if pre is not None and syn.delay > pre.delay_line.size:
                problems.append(
                    f"synapse {syn.id} delay {syn.delay} exceeds delay line "
                    f"{pre.delay_line.size} of neuron {pre.id}"
                )
            if syn.weight < 0:
                problems.append(f"synapse {syn.id} has negative weight {syn.weight}")
        for neuron in self.neurons.values():
            if neuron.delay_line is None:
                problems.append(f"neuron {neuron.id} has no delay line")
        for depth, ids in self.layers.items():
            for neuron_id in ids:
                if neuron_id not in self.neurons:
                    problems.append(f"layer {depth} references unknown neuron {neuron_id}")
        return problems

    def summary(self) -> dict[str, Any]:
        """Compact description used in CSV rows and run manifests."""
        stats = self.degree_stats()
        return {
            "name": self.name,
            "neurons_total": self.n_neurons,
            "neurons_hidden": self.n_hidden,
            "layers": stats.n_layers,
            "max_depth": stats.max_depth,
            "synapses": self.n_synapses,
            "learnable_synapses": self.n_learnable_synapses,
            "learnable_synapse_ratio": self.learnable_synapse_ratio,
            "max_fan_in": stats.max_fan_in,
            "max_fan_out": stats.max_fan_out,
            "seed": self.seed_used,
        }

    def __len__(self) -> int:
        return len(self.neurons)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Network {self.name!r} neurons={self.n_neurons} "
            f"hidden={self.n_hidden} synapses={self.n_synapses} "
            f"layers={self.n_layers} tick={self.sim.tick}>"
        )
