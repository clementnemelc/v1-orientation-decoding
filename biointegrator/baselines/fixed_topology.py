"""Fixed-topology baseline: the same structure, no growth.

This baseline exists to answer exactly one question: *if the architecture is not
allowed to grow, how much accuracy does the same local rule reach on the same
topology?*  It therefore

* builds a feed-forward network with a fixed number of hidden units
  (one excitatory and one inhibitory per pair, so the inhibitory cancellation the
  hand-wired circuits rely on is available),
* marks **every** synapse plastic, so the rule owns 100% of the weights, and
* never adds, removes or freezes anything.

Nothing here imports the plasticity layer.  A rule is passed in as a duck-typed
object and only four hooks are used (see :meth:`FixedTopologyBaseline.run`),
which keeps the dependency direction one-way: baselines know what a rule must be
able to do, not how it is implemented.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from ..bench.tasks import Task, run_trial
from ..core.network import Network
from ..core.neuron import Neuron, Role
from ..core.params import SimParams
from ..logging_setup import get_logger
from .base import Baseline, BaselineResult, register_baseline

__all__ = [
    "DEFAULT_EPOCHS",
    "DEFAULT_HIDDEN",
    "DEFAULT_INHIBITORY_THRESHOLD",
    "DEFAULT_WEIGHT_RANGE",
    "ENCODERS",
    "FixedTopologyBaseline",
    "build_fixed_topology",
]

_log = get_logger(__name__)

#: Hidden units per fixed topology by default: two excitatory/inhibitory pairs.
DEFAULT_HIDDEN = 4

#: Weight range used when a caller does not supply one.  The bounds stay below
#: the ``0.5`` firing threshold, so no unit can be driven to fire by a single
#: pre-synaptic spike: a rule must discover the coincidences.  Pass
#: ``weight_range=(0.0, 1.0)`` to sample the network's full
#: :class:`~biointegrator.core.params.SynapseParams` range instead.
DEFAULT_WEIGHT_RANGE: tuple[float, float] = (0.05, 0.45)

#: Threshold of the inhibitory hidden units.  Borrowed from the published
#: minimal full-adder solution: a higher threshold turns an inhibitory unit into
#: a coincidence detector, silent for one active input and firing for two.
DEFAULT_INHIBITORY_THRESHOLD = 0.8

#: Epochs of rule training by default.  Deliberately small: this baseline is a
#: control condition, not a training run, and an epoch loop that is easy to
#: finish keeps a sweep affordable.  Raise it explicitly for a real comparison.
DEFAULT_EPOCHS = 4

#: Stimulus encodings this builder implements.  ``single_shot`` injects the input
#: vector once before the first tick (V1 semantics, and what
#: :func:`~biointegrator.bench.tasks.run_trial` does for a non-temporal task);
#: a rate or temporal encoder is intentionally not implemented here.
ENCODERS: tuple[str, ...] = ("single_shot",)


def build_fixed_topology(
    task: Task,
    *,
    hidden: int = DEFAULT_HIDDEN,
    seed: int = 0,
    input_to_output: bool = True,
    delay: int = 1,
    encoder: str = "single_shot",
    weight_range: tuple[float, float] = DEFAULT_WEIGHT_RANGE,
    neuron_kwargs: Mapping[str, float] | None = None,
) -> Network:
    """Build a fully wired, fully plastic, non-growing network for ``task``.

    Structure (3 depths, no recurrence):

    * depth 0: ``task.n_inputs`` :class:`~biointegrator.core.neuron.Role.INPUT`
      neurons;
    * depth 1: exactly ``hidden`` hidden neurons, created as ``hidden // 2``
      ``(excitatory, inhibitory)`` pairs;
    * depth 2: ``task.n_outputs`` :class:`~biointegrator.core.neuron.Role.OUTPUT`
      neurons;
    * ``Input -> Hidden`` and ``Hidden -> Output`` fully connected, plus
      ``Input -> Output`` shortcuts when ``input_to_output`` is ``True``.

    Every synapse is created with ``plastic=True`` and is not frozen, so
    :attr:`~biointegrator.core.network.Network.learnable_synapse_ratio` is
    ``1.0``: the fixed-topology control attributes none of its performance to
    hand-wiring.  A direct shortcut uses ``2 * delay`` ticks, the latency of the
    two-hop ``Input -> Hidden -> Output`` path, so the shortcut and the hidden
    path stay time-coherent (the same delay-coherence trick the hand-wired
    circuits depend on).

    Parameters
    ----------
    task:
        Task whose input and output arity and name drive the construction.
    hidden:
        Number of hidden neurons; must be even and at least 2.
    seed:
        Seed for the network's own generator, hence for every drawn weight.
    input_to_output:
        Add direct ``Input -> Output`` shortcuts at ``2 * delay``.
    delay:
        Delay of the ``Input -> Hidden`` and ``Hidden -> Output`` synapses.
    encoder:
        Stimulus encoding the caller intends to use; must be one of
        :data:`ENCODERS`.
    weight_range:
        ``(low, high)`` range for every drawn weight.
    neuron_kwargs:
        Extra keyword arguments forwarded to
        :meth:`~biointegrator.core.network.Network.add_neuron` (for example
        ``{"threshold": 0.5}``).  The key ``inhibitory_threshold`` is consumed
        here and used as the threshold of the inhibitory hidden units.

    Returns
    -------
    Network
        Network named ``fixed_topology_<task name>``.

    Raises
    ------
    ValueError
        If ``hidden`` is odd or below 2, ``delay`` is below 1, ``encoder`` is
        unknown, or ``weight_range`` is not an increasing non-negative pair.
    """
    if hidden < 2 or hidden % 2 != 0:
        raise ValueError(
            f"hidden must be an even number >= 2 (1 excitatory + 1 inhibitory per "
            f"pair), got {hidden}"
        )
    if delay < 1:
        raise ValueError(f"delay must be >= 1, got {delay}")
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; supported: {list(ENCODERS)}")
    low, high = float(weight_range[0]), float(weight_range[1])
    if low < 0.0:
        raise ValueError(f"weight_range low bound must be non-negative, got {low}")
    if high <= low:
        raise ValueError(
            f"weight_range must be an increasing (low, high) pair, got {(low, high)}"
        )

    neuron_options: dict[str, Any] = dict(neuron_kwargs) if neuron_kwargs else {}
    inhibitory_threshold = float(
        neuron_options.pop("inhibitory_threshold", DEFAULT_INHIBITORY_THRESHOLD)
    )

    network = Network(params=SimParams(), seed=seed, name=f"fixed_topology_{task.name}")
    inputs = network.add_neurons(
        task.n_inputs, 0, Role.INPUT, label_prefix="Input", **neuron_options
    )
    hidden_neurons = []
    for pair in range(hidden // 2):
        hidden_neurons.append(
            network.add_neuron(
                1,
                Role.HIDDEN,
                label=f"Hid_Exc_{pair}",
                excitatory=True,
                **neuron_options,
            )
        )
        hidden_neurons.append(
            network.add_neuron(
                1,
                Role.HIDDEN,
                label=f"Hid_Inh_{pair}",
                excitatory=False,
                **{**neuron_options, "threshold": inhibitory_threshold},
            )
        )
    outputs = network.add_neurons(
        task.n_outputs, 2, Role.OUTPUT, label_prefix="Output", **neuron_options
    )

    network.connect_layers(
        inputs, hidden_neurons, weight_range=(low, high), delay=delay, plastic=True
    )
    network.connect_layers(
        hidden_neurons, outputs, weight_range=(low, high), delay=delay, plastic=True
    )
    if input_to_output:
        network.connect_layers(
            inputs,
            outputs,
            weight_range=(low, high),
            delay=2 * delay,
            plastic=True,
        )

    _log.debug(
        "built fixed topology for %r: %d neurons (%d hidden), %d synapses, "
        "learnable ratio %.3f",
        task.name,
        network.n_neurons,
        len(hidden_neurons),
        network.n_synapses,
        network.learnable_synapse_ratio,
    )
    return network


def _positional_arity(func: Any) -> int:
    """Return how many positional arguments the callable ``func`` declares.

    The plasticity layer declares ``begin_trial(network, ctx)`` while the
    baseline contract in this module also allows ``begin_trial(ctx)``.  Because
    this module must not import the plasticity layer, the declared parameter
    count is inspected once and the hook is then called with the shape it asks
    for.  A signature taking ``*args`` reports ``2``, because the two-argument
    call is then always accepted.

    Parameters
    ----------
    func:
        Bound method to inspect.

    Returns
    -------
    int
        Number of positional parameters, or ``1`` when the signature cannot be read.
    """
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):  # pragma: no cover - builtins and C callables
        return 1
    if any(p.kind is p.VAR_POSITIONAL for p in parameters):
        return 2
    return sum(
        1 for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


def _trial_context(
    task: Task,
    pattern_index: int,
    epoch: int,
    outputs: list[Neuron],
) -> SimpleNamespace:
    """Build the per-trial context handed to ``rule.begin_trial``.

    The fields mirror :class:`biointegrator.plasticity.base.TrialContext` without
    importing it: a rule only ever reads attributes, and ``targets_by_depth`` stays
    empty because this baseline supervises output units only.
    """
    targets = {
        neuron.id: float(target)
        for neuron, target in zip(outputs, task.patterns[pattern_index][1])
    }
    window_start, window_stop = task.readout_window
    return SimpleNamespace(
        trial_index=pattern_index,
        ticks=task.ticks,
        readout_start=window_start,
        readout_ticks=task.readout_ticks,
        readout_stop=window_stop,
        targets=targets,
        targets_by_depth={},
        epoch=epoch,
    )


def _epoch_context(
    epoch: int,
    *,
    trials: int,
    fired: set[int],
    unit_trials: dict[int, int],
    unit_errors: dict[int, int],
) -> SimpleNamespace:
    """Build the epoch-level context handed to ``rule.end_epoch``.

    The fields mirror :class:`biointegrator.plasticity.base.EpochContext`, which is
    what the homeostatic rule reads (``fired``, ``error_by_unit``,
    ``accuracy_by_unit``).
    """
    error_by_unit = {
        unit_id: unit_errors.get(unit_id, 0) / total
        for unit_id, total in sorted(unit_trials.items())
    }
    accuracy_by_unit = {
        unit_id: 1.0 - error
        for unit_id, error in error_by_unit.items()
    }
    return SimpleNamespace(
        epoch=epoch,
        trials=trials,
        fired=frozenset(fired),
        error_by_unit=error_by_unit,
        accuracy_by_unit=accuracy_by_unit,
    )


def _stats_as_dict(stats: Any) -> dict[str, Any]:
    """Best-effort flattening of whatever ``rule.apply`` returned.

    Rules in this project return a dataclass with ``as_dict``; a test double may
    return a plain mapping.  Anything else is dropped rather than guessed at.
    """
    if isinstance(stats, Mapping):
        return dict(stats)
    as_dict = getattr(stats, "as_dict", None)
    if callable(as_dict):
        return dict(as_dict())
    return {}


@register_baseline
class FixedTopologyBaseline(Baseline):
    """Train a fixed topology - same rule, same structure, no growth."""

    name = "fixed_topology"
    requires_learning = True
    description = (
        "Feed-forward network with a fixed number of plastic hidden units; the "
        "same local rule is applied for a few epochs and nothing is grown."
    )

    def run(
        self,
        task: Task,
        *,
        seed: int,
        rule: Any | None = None,
        epochs: int | None = None,
        budget: Any | None = None,
        **options: Any,
    ) -> BaselineResult:
        """Build the topology and optionally train it with ``rule``.

        The training loop is deliberately the simplest thing that can work: for
        each of ``epochs`` epochs, every task pattern is presented once through
        :func:`~biointegrator.bench.tasks.run_trial`, the rule observes every
        tick, and the rule is applied once per trial with the task's reward.
        No unit is ever added, removed or frozen.

        The rule is driven exactly as :mod:`biointegrator.bench.trainer` drives
        it, so a run here is comparable with a growth run - the only difference
        is that this baseline never grows.  Duck-typed hooks used (the plasticity
        layer implements them; this module deliberately does not import it):

        * ``rule.begin_trial(ctx)`` before every trial, where ``ctx`` is a
          :class:`types.SimpleNamespace` carrying ``trial_index``, ``ticks``,
          ``readout_start``, ``readout_ticks``, ``readout_stop``, ``targets``
          (``{output neuron id: target value}``), ``targets_by_depth`` (empty -
          the baseline has no supervised intermediate units) and ``epoch``.
          The plasticity layer declares ``begin_trial(network, ctx)``; the
          declared arity is inspected once and the hook is called with the shape
          it asks for, so both the one-argument and the two-argument form work;
        * ``rule.observe(network, tick)`` after every tick, with the 1-based tick
          number;
        * ``rule.apply(network, rewards)`` once per trial, where ``rewards`` maps
          every output neuron id to the task's ``{+1, -1}`` reward for that unit
          (``task.reward`` is keyed by output index and is remapped onto
          ``network.output_neurons()``);
        * ``rule.end_trial(network)`` after ``apply`` when the rule provides it;
        * ``rule.end_epoch(network, ctx)`` after every epoch when the rule
          provides it, with ``ctx`` carrying ``epoch``, ``trials``, ``fired``,
          ``error_by_unit`` and ``accuracy_by_unit`` for the epoch that just
          finished (the shape the homeostatic rule reads).

        Parameters
        ----------
        task:
            Task to build for and score.
        seed:
            Seed for construction and for every drawn weight.
        rule:
            Local rule object implementing the hooks above.  ``None`` builds and
            scores the untrained topology, whose accuracy is near chance; that
            number is reported as-is, not hidden.
        epochs:
            Number of training epochs; defaults to :data:`DEFAULT_EPOCHS` (or the
            value stored on the instance).  Ignored when ``rule`` is ``None``.
        budget:
            Optional resource budget, recorded for traceability.  This baseline
            does not trim itself to fit one.
        **options:
            Construction options forwarded to :func:`build_fixed_topology`
            (``hidden``, ``input_to_output``, ``delay``, ``encoder``,
            ``weight_range``, ``neuron_kwargs``).  Options given to ``__init__``
            are merged in, with per-call values taking precedence.

        Returns
        -------
        BaselineResult
            ``epochs == 0`` when no rule was supplied, otherwise the number of
            epochs actually run.  ``extra`` records that no growth happened, the
            rule name, the per-epoch accuracy history and (best effort) the
            statistics returned by the last ``rule.apply``.

        Raises
        ------
        ValueError
            If ``epochs`` is negative, or if a construction option is invalid.
        """
        merged: dict[str, Any] = {**self.options, **options}
        planned_epochs = int(DEFAULT_EPOCHS if epochs is None else epochs)
        if planned_epochs < 0:
            raise ValueError(f"epochs must be non-negative, got {planned_epochs}")

        network = build_fixed_topology(
            task,
            hidden=int(merged.get("hidden", DEFAULT_HIDDEN)),
            seed=seed,
            input_to_output=bool(merged.get("input_to_output", True)),
            delay=int(merged.get("delay", 1)),
            encoder=str(merged.get("encoder", ENCODERS[0])),
            weight_range=tuple(merged.get("weight_range", DEFAULT_WEIGHT_RANGE)),
            neuron_kwargs=merged.get("neuron_kwargs"),
        )
        outputs = network.output_neurons()

        extra: dict[str, Any] = {
            "growth": "none",
            "hidden_units": len(network.neurons_at_depth(1)),
            "trained": rule is not None,
        }
        if budget is not None:
            extra["budget"] = budget.to_dict() if hasattr(budget, "to_dict") else str(budget)

        run_epochs = 0
        epoch_accuracy: list[float] = []
        if rule is not None:
            extra["rule"] = type(rule).__name__
            begin_trial_arity = _positional_arity(rule.begin_trial)
            closes_trial = hasattr(rule, "end_trial")
            closes_epoch = hasattr(rule, "end_epoch")
            last_stats: Any = None
            for epoch in range(planned_epochs):
                fired: set[int] = set()
                unit_trials: dict[int, int] = {}
                unit_errors: dict[int, int] = {}
                for pattern_index in range(task.n_patterns):
                    context = _trial_context(task, pattern_index, epoch, outputs)
                    if begin_trial_arity >= 2:
                        rule.begin_trial(network, context)
                    else:
                        rule.begin_trial(context)
                    result = run_trial(
                        network,
                        task,
                        pattern_index,
                        on_tick=lambda tick: rule.observe(network, tick),
                    )
                    rewards = task.reward(result.readouts, result.targets)
                    last_stats = rule.apply(
                        network,
                        {
                            neuron.id: float(rewards[index])
                            for index, neuron in enumerate(outputs)
                        },
                    )
                    if closes_trial:
                        rule.end_trial(network)
                    fired.update(result.fired_ids)
                    for readout in result.readouts:
                        unit_trials[readout.neuron_id] = (
                            unit_trials.get(readout.neuron_id, 0) + 1
                        )
                        if not readout.correct:
                            unit_errors[readout.neuron_id] = (
                                unit_errors.get(readout.neuron_id, 0) + 1
                            )
                if closes_epoch:
                    rule.end_epoch(
                        network,
                        _epoch_context(
                            epoch,
                            trials=task.n_patterns,
                            fired=fired,
                            unit_trials=unit_trials,
                            unit_errors=unit_errors,
                        ),
                    )
                epoch_accuracy.append(task.evaluate(network).accuracy)
                run_epochs += 1
            stats_dict = _stats_as_dict(last_stats)
            if stats_dict:
                extra["last_apply_stats"] = stats_dict
            extra["epoch_accuracy"] = epoch_accuracy

        evaluation = task.evaluate(network)
        extra["per_bit_accuracy"] = dict(evaluation.per_bit_accuracy)
        extra["case_accuracy"] = evaluation.case_accuracy

        _log.debug(
            "fixed_topology %s seed=%s epochs=%d: accuracy=%.4f per_bit=%s",
            task.name,
            seed,
            run_epochs,
            evaluation.accuracy,
            evaluation.per_bit_accuracy,
        )
        return BaselineResult(
            name=self.name,
            task=task.name,
            seed=seed,
            network=network,
            accuracy=evaluation.accuracy,
            accuracy_per_bit=dict(evaluation.per_bit_accuracy),
            epochs=run_epochs,
            extra=extra,
        )
