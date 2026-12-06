"""Declarative task definitions.

A :class:`Task` is *data*: a population of input units, a set of patterns, a
readout convention and - optionally - a reference topology and intermediate
targets.  It contains no training logic, which is what lets the sweep runner
vary the learning rule, the growth policy and the baseline without touching a
single line of task code (V1 debt D11: ``train*.py`` / ``test*.py`` were copies
of each other).

Two ideas from the project spec are represented explicitly here:

``reference_topology``
    A hand-built circuit for the same function (for an ``n``-bit multiplier: the
    AND array plus the carry chain).  Comparing a learned network against it is
    the ``structure_jaccard`` headline metric - it turns "it works on a toy
    problem" into a structure-recovery question.

``intermediate_targets``
    Per-depth supervised targets for the *intermediate quantities* of a circuit
    (partial products, partial sums, carries).  P3 of the project plan replaces
    "hand-wire the connections" with "hand-write the intermediate targets":
    the architecture still has to grow, but each layer knows what it should
    compute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from ..core.network import Network
from ..core.neuron import Role
from ..structure.graph import DiGraph

__all__ = [
    "ReadoutMode",
    "UnitReadout",
    "PatternResult",
    "TrialResult",
    "TaskEvaluation",
    "Task",
    "run_trial",
    "evaluate_task",
    "logic_task",
    "half_adder_task",
    "full_adder_task",
    "parity_task",
    "multiplier_task",
    "delayed_match_task",
    "temporal_xor_task",
    "sequence_detect_task",
    "and_array_carry_chain_topology",
    "full_adder_reference_topology",
    "evaluate_reference_topology",
    "multiplier_input_node_values",
    "multiplier_product_bits",
    "multiplier_node_key_map",
    "DEFAULT_TICKS",
]

#: Default trial length in ticks (V1 used ``TICKS = 8``).
DEFAULT_TICKS = 8


class ReadoutMode(str, Enum):
    """How an output unit's spike train is turned into a decision.

    ``ANY_TICK``
        Fired at least once anywhere in the trial.  This is the V1 convention
        (``train_evolution.py`` set ``sf`` when the output spiked on any tick),
        so it is the default and the one the regression tests assert.
    ``WINDOW``
        Fired at least once inside the trailing ``readout_ticks`` window.
    ``RATE``
        Readout-window firing rate at least 0.5.
    """

    ANY_TICK = "any_tick"
    WINDOW = "window"
    RATE = "rate"


@dataclass(frozen=True, slots=True)
class UnitReadout:
    """Readout of one output unit over one pattern."""

    index: int
    neuron_id: int
    target: int
    decision: int
    spikes_total: int
    spikes_window: int
    readout_ticks: int

    @property
    def rate(self) -> float:
        """Firing rate inside the readout window, in ``[0, 1]``-ish units."""
        if self.readout_ticks <= 0:
            return 0.0
        return self.spikes_window / self.readout_ticks

    @property
    def correct(self) -> bool:
        """Whether the decision matches the target."""
        return self.decision == int(self.target)

    def as_dict(self) -> dict[str, Any]:
        """Flat dictionary for CSV output."""
        return {
            "index": self.index,
            "neuron_id": self.neuron_id,
            "target": self.target,
            "decision": self.decision,
            "spikes_total": self.spikes_total,
            "spikes_window": self.spikes_window,
            "rate": round(self.rate, 6),
            "correct": self.correct,
        }


@dataclass
class PatternResult:
    """Everything observable about one stimulus presentation."""

    pattern_index: int
    stimuli: tuple[tuple[int, ...], ...]
    targets: tuple[int, ...]
    #: Ticks the engine actually ran for this trial (may exceed the task's own
    #: value when a runner overrides the trial length).
    trial_ticks: int = 0
    spike_counts: dict[int, int] = field(default_factory=dict)
    window_spike_counts: dict[int, int] = field(default_factory=dict)
    fired_ids: set[int] = field(default_factory=set)
    readouts: list[UnitReadout] = field(default_factory=list)

    @property
    def total_spikes(self) -> int:
        """Spikes emitted by all neurons during the trial."""
        return sum(self.spike_counts.values())

    @property
    def decisions(self) -> tuple[int, ...]:
        """Per-output-unit decisions in output order."""
        return tuple(r.decision for r in self.readouts)

    @property
    def all_correct(self) -> bool:
        """``True`` when every output unit is correct (case-level accuracy)."""
        return all(r.correct for r in self.readouts)

    @property
    def n_correct_bits(self) -> int:
        """Number of correct output units."""
        return sum(1 for r in self.readouts if r.correct)


#: Backwards-friendly alias: a trial *is* one pattern presentation.
TrialResult = PatternResult


@dataclass
class TaskEvaluation:
    """Aggregate scores of one network on one task."""

    task: str
    n_patterns: int
    per_bit_accuracy: dict[int, float]
    case_accuracy: float
    spikes_per_case: float
    mean_readout_rate: float
    patterns: list[PatternResult] = field(default_factory=list)
    readout_mode: str = ReadoutMode.ANY_TICK.value

    @property
    def mean_bit_accuracy(self) -> float:
        """Mean accuracy across output units."""
        if not self.per_bit_accuracy:
            return 0.0
        return sum(self.per_bit_accuracy.values()) / len(self.per_bit_accuracy)

    @property
    def accuracy(self) -> float:
        """Alias for :attr:`mean_bit_accuracy`, the headline accuracy number."""
        return self.mean_bit_accuracy

    @property
    def accuracy_worst_bit(self) -> float:
        """Worst per-unit accuracy (catches a single dead output)."""
        return min(self.per_bit_accuracy.values()) if self.per_bit_accuracy else 0.0

    def as_row(self) -> dict[str, Any]:
        """Flat row for CSV output."""
        row: dict[str, Any] = {
            "task": self.task,
            "readout_mode": self.readout_mode,
            "accuracy": round(self.accuracy, 6),
            "accuracy_worst_bit": round(self.accuracy_worst_bit, 6),
            "case_accuracy": round(self.case_accuracy, 6),
            "spikes_per_case": round(self.spikes_per_case, 4),
        }
        for index, value in sorted(self.per_bit_accuracy.items()):
            row[f"accuracy_bit{index}"] = round(value, 6)
        return row


@dataclass
class Task:
    """A declarative circuit-level problem.

    Parameters
    ----------
    name:
        Identifier used in result rows.
    n_inputs, n_outputs:
        Number of input and output neurons.
    patterns:
        ``((input_bits...), (target_bits...))`` for every stimulus.  For
        temporal tasks the input part is the stimulus *stream*: see
        :attr:`stimulus_by_tick`.
    readout_ticks:
        Length of the trailing readout window used for firing-rate based
        rules and for the ``WINDOW`` readout mode.
    ticks:
        Trial length; defaults to :data:`DEFAULT_TICKS`.
    readout_mode:
        Decision convention, default :attr:`ReadoutMode.ANY_TICK` (V1).
    stimulus_by_tick:
        Optional per-tick stimulus streams, one tuple per tick, each of length
        :attr:`n_inputs`.  When ``None`` the input vector is injected once
        before the first tick (V1 semantics).
    reference_topology:
        Hand-built circuit graph for the same function.
    intermediate_targets:
        ``depth -> [target_bit_vector per pattern]`` supervision for
        intermediate quantities (P3).
    """

    name: str
    n_inputs: int
    n_outputs: int
    patterns: list[tuple[tuple[int, ...], tuple[int, ...]]]
    readout_ticks: int = 2
    ticks: int = DEFAULT_TICKS
    readout_mode: ReadoutMode | str = ReadoutMode.ANY_TICK
    stimulus_by_tick: list[list[tuple[int, ...]]] | None = None
    reference_topology: DiGraph | None = None
    intermediate_targets: dict[int, list[tuple[int, ...]]] | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    # ------------------------------------------------------------------ derived
    def __post_init__(self) -> None:
        self.readout_mode = ReadoutMode(self.readout_mode)
        if self.n_inputs < 1 or self.n_outputs < 1:
            raise ValueError("a task needs at least one input and one output")
        if not self.patterns:
            raise ValueError(f"task {self.name!r} has no patterns")
        for index, (inputs, targets) in enumerate(self.patterns):
            if len(inputs) != self.n_inputs:
                raise ValueError(
                    f"task {self.name!r} pattern {index}: {len(inputs)} input bits, "
                    f"expected {self.n_inputs}"
                )
            if len(targets) != self.n_outputs:
                raise ValueError(
                    f"task {self.name!r} pattern {index}: {len(targets)} target bits, "
                    f"expected {self.n_outputs}"
                )
        if not 1 <= self.ticks:
            raise ValueError("ticks must be >= 1")
        if not 1 <= self.readout_ticks <= self.ticks:
            raise ValueError("readout_ticks must be within [1, ticks]")
        if self.stimulus_by_tick is not None:
            if len(self.stimulus_by_tick) != len(self.patterns):
                raise ValueError(
                    "stimulus_by_tick must provide one stream per pattern "
                    f"({len(self.stimulus_by_tick)} != {len(self.patterns)})"
                )
            for index, stream in enumerate(self.stimulus_by_tick):
                if len(stream) != self.ticks:
                    raise ValueError(
                        f"stimulus stream {index} has {len(stream)} ticks, "
                        f"expected {self.ticks}"
                    )

    @property
    def n_patterns(self) -> int:
        """Number of stimulus presentations."""
        return len(self.patterns)

    @property
    def inputs(self) -> list[tuple[int, ...]]:
        """Input vectors, in pattern order."""
        return [pattern[0] for pattern in self.patterns]

    @property
    def targets(self) -> list[tuple[int, ...]]:
        """Target vectors, in pattern order."""
        return [pattern[1] for pattern in self.patterns]

    @property
    def temporal(self) -> bool:
        """``True`` when the task defines a stimulus stream rather than one vector."""
        return self.stimulus_by_tick is not None

    @property
    def readout_window(self) -> tuple[int, int]:
        """``(start, stop)`` tick indices of the trailing readout window."""
        return (self.ticks - self.readout_ticks, self.ticks)

    def input_vectors_at(self, pattern_index: int) -> list[tuple[int, ...]]:
        """Per-tick input vectors for one pattern (length :attr:`ticks`)."""
        if self.stimulus_by_tick is not None:
            return [tuple(int(v) for v in row) for row in self.stimulus_by_tick[pattern_index]]
        stimulus = tuple(int(v) for v in self.patterns[pattern_index][0])
        return [stimulus] + [(0,) * self.n_inputs] * (self.ticks - 1)

    # -------------------------------------------------------------------- reward
    def reward(
        self,
        out_spikes: Sequence[UnitReadout] | Sequence[int],
        target: Sequence[int],
    ) -> dict[int, float]:
        """Per-output-unit reward in ``{+1, -1}``.

        This is the only reward signal the *task* is allowed to define, and it
        is deliberately binary: the graded-reward rule turns it into a signed,
        magnitude-aware signal using its own running baseline, which keeps the
        reward-shaping decision inside the plasticity layer where it can be
        ablated.  A unit that does not spike at all still receives a reward, so
        silence is penalised when the target is 1 (V1 left silent units
        untouched and had to patch the hole with homeostatic scaling).
        """
        rewards: dict[int, float] = {}
        for index, expected in enumerate(target):
            if isinstance(out_spikes[index], UnitReadout):
                decision = out_spikes[index].decision  # type: ignore[union-attr]
            else:
                decision = int(out_spikes[index])  # type: ignore[arg-type]
            rewards[index] = 1.0 if decision == int(expected) else -1.0
        return rewards

    # ------------------------------------------------------------------ scoring
    def evaluate(
        self,
        network: Network,
        *,
        ticks: int | None = None,
        readout_ticks: int | None = None,
        mode: ReadoutMode | str | None = None,
        on_tick: Callable[[int], None] | None = None,
        reset: bool = True,
    ) -> TaskEvaluation:
        """Score ``network`` on every pattern of this task."""
        pattern_results = [
            run_trial(
                network,
                self,
                index,
                ticks=ticks,
                readout_ticks=readout_ticks,
                mode=mode,
                on_tick=on_tick,
                reset=reset,
            )
            for index in range(self.n_patterns)
        ]
        evaluation = evaluate_task(self, pattern_results)
        # Record the convention that was actually used, not the task's default.
        evaluation.readout_mode = ReadoutMode(
            mode if mode is not None else self.readout_mode
        ).value
        return evaluation

    def as_dict(self) -> dict[str, Any]:
        """Serialisable summary for the run manifest."""
        return {
            "name": self.name,
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "n_patterns": self.n_patterns,
            "ticks": self.ticks,
            "readout_ticks": self.readout_ticks,
            "readout_mode": self.readout_mode.value,
            "temporal": self.temporal,
            "has_reference_topology": self.reference_topology is not None,
            "intermediate_target_depths": sorted(self.intermediate_targets or {}),
            "tags": dict(self.tags),
            "description": self.description,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Task {self.name!r} {self.n_inputs}->{self.n_outputs} "
            f"patterns={self.n_patterns} ticks={self.ticks}>"
        )


# --------------------------------------------------------------------- execution
def run_trial(
    network: Network,
    task: Task,
    pattern_index: int,
    *,
    ticks: int | None = None,
    readout_ticks: int | None = None,
    mode: ReadoutMode | str | None = None,
    on_tick: Callable[[int], None] | None = None,
    reset: bool = True,
) -> PatternResult:
    """Present one pattern and collect spikes, decisions and raw counts.

    Parameters
    ----------
    ticks:
        Trial length override; defaults to the task's own value.
    readout_ticks:
        Readout-window length override.  The trainer passes its own value here so
        that the window the *rule* sees and the window used for the reported firing
        rates are the same window; leaving it unset uses the task's default.
    mode:
        Decision convention override.
    on_tick:
        Called immediately after each engine tick with the *1-based* tick index.
        This is the hook the plasticity layer uses to accumulate eligibility
        traces, and it is the only coupling between the task layer and the rules.
    reset:
        Reset the network state and tick counter before injecting.  Leave
        ``True`` unless the caller is deliberately studying persistent state.
    """
    if not 0 <= pattern_index < task.n_patterns:
        raise IndexError(f"pattern index {pattern_index} outside [0, {task.n_patterns})")

    total_ticks = int(ticks if ticks is not None else task.ticks)
    window_ticks = int(readout_ticks if readout_ticks is not None else task.readout_ticks)
    window_ticks = max(1, min(window_ticks, total_ticks))
    readout_mode = ReadoutMode(mode if mode is not None else task.readout_mode)
    stream = task.input_vectors_at(pattern_index)
    window_start = max(0, total_ticks - window_ticks)

    if reset:
        network.reset_state()

    spike_counts: dict[int, int] = {neuron.id: 0 for neuron in network.neurons.values()}
    window_counts: dict[int, int] = {neuron.id: 0 for neuron in network.neurons.values()}
    fired: set[int] = set()
    input_ids = {neuron.id for neuron in network.input_neurons()}

    for tick_index in range(total_ticks):
        stimulus = stream[tick_index] if tick_index < len(stream) else (0,) * task.n_inputs
        network.inject(stimulus)
        network.step()
        tick_number = tick_index + 1
        for neuron_id in network.neurons:
            if network.neurons[neuron_id].spiked:
                spike_counts[neuron_id] = spike_counts.get(neuron_id, 0) + 1
                fired.add(neuron_id)
                if tick_index >= window_start:
                    window_counts[neuron_id] = window_counts.get(neuron_id, 0) + 1
        if on_tick is not None:
            on_tick(tick_number)

    target = task.patterns[pattern_index][1]
    readouts = [
        _readout(
            index=index,
            neuron=neuron,
            target=int(target[index]),
            total=spike_counts.get(neuron.id, 0),
            window=window_counts.get(neuron.id, 0),
            readout_ticks=window_ticks,
            mode=readout_mode,
        )
        for index, neuron in enumerate(network.output_neurons())
    ]

    return PatternResult(
        pattern_index=pattern_index,
        stimuli=tuple(tuple(int(v) for v in row) for row in stream),
        targets=tuple(int(t) for t in target),
        trial_ticks=total_ticks,
        spike_counts={k: v for k, v in spike_counts.items() if v or k not in input_ids},
        window_spike_counts=dict(window_counts),
        fired_ids=fired,
        readouts=readouts,
    )


def _readout(
    *,
    index: int,
    neuron: Any,
    target: int,
    total: int,
    window: int,
    readout_ticks: int,
    mode: ReadoutMode,
) -> UnitReadout:
    """Turn one output unit's spike counts into a decision."""
    if mode is ReadoutMode.ANY_TICK:
        decision = 1 if total > 0 else 0
    elif mode is ReadoutMode.WINDOW:
        decision = 1 if window > 0 else 0
    else:  # ReadoutMode.RATE
        rate = window / readout_ticks if readout_ticks else 0.0
        decision = 1 if rate >= 0.5 else 0
    return UnitReadout(
        index=index,
        neuron_id=neuron.id,
        target=target,
        decision=decision,
        spikes_total=total,
        spikes_window=window,
        readout_ticks=readout_ticks,
    )


def evaluate_task(task: Task, pattern_results: Sequence[PatternResult]) -> TaskEvaluation:
    """Aggregate :class:`PatternResult` objects into a :class:`TaskEvaluation`."""
    if not pattern_results:
        raise ValueError("no pattern results to evaluate")
    per_bit_correct = {index: 0 for index in range(task.n_outputs)}
    per_bit_total = {index: 0 for index in range(task.n_outputs)}
    case_correct = 0
    spikes_total = 0
    rate_sum = 0.0
    rate_units = 0

    for result in pattern_results:
        if result.all_correct:
            case_correct += 1
        for readout in result.readouts:
            per_bit_total[readout.index] = per_bit_total.get(readout.index, 0) + 1
            if readout.correct:
                per_bit_correct[readout.index] = per_bit_correct.get(readout.index, 0) + 1
            rate_sum += readout.rate
            rate_units += 1
        spikes_total += result.total_spikes

    per_bit_accuracy = {
        index: (per_bit_correct[index] / per_bit_total[index] if per_bit_total[index] else 0.0)
        for index in sorted(per_bit_total)
    }
    return TaskEvaluation(
        task=task.name,
        n_patterns=len(pattern_results),
        per_bit_accuracy=per_bit_accuracy,
        case_accuracy=case_correct / len(pattern_results),
        spikes_per_case=spikes_total / len(pattern_results),
        mean_readout_rate=(rate_sum / rate_units) if rate_units else 0.0,
        patterns=list(pattern_results),
        readout_mode=task.readout_mode.value,
    )


# ------------------------------------------------------------------ task builders
def _all_bit_vectors(n_inputs: int) -> Iterator[tuple[int, ...]]:
    """Yield every input vector of ``n_inputs`` bits in ascending order."""
    for value in range(1 << n_inputs):
        yield tuple((value >> shift) & 1 for shift in range(n_inputs - 1, -1, -1))


def logic_task(
    name: str,
    n_inputs: int,
    function: Callable[[Sequence[int]], Sequence[int] | int],
    *,
    ticks: int = DEFAULT_TICKS,
    readout_ticks: int = 2,
    description: str = "",
    reference_topology: DiGraph | None = None,
    tags: Mapping[str, Any] | None = None,
) -> Task:
    """Build a task from a Boolean function over all ``2**n_inputs`` vectors.

    Input bit ``i`` follows the convention that bit vectors are written most
    significant first, i.e. ``(1, 0)`` means the first input unit carries 1.
    """
    patterns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for vector in _all_bit_vectors(n_inputs):
        output = function(vector)
        if isinstance(output, int):
            target: tuple[int, ...] = (output,)
        else:
            target = tuple(int(v) for v in output)
        patterns.append((vector, target))
    n_outputs = len(patterns[0][1])
    return Task(
        name=name,
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        patterns=patterns,
        ticks=ticks,
        readout_ticks=readout_ticks,
        reference_topology=reference_topology,
        description=description,
        tags=dict(tags) if tags else {},
    )


def half_adder_task(**kwargs: Any) -> Task:
    """Half adder: 2 inputs, ``(sum, carry)`` outputs."""

    def function(bits: Sequence[int]) -> tuple[int, int]:
        a, b = bits
        return (a ^ b, a & b)

    return logic_task(
        "half_adder",
        n_inputs=2,
        function=function,
        description="Half adder: Sum = A xor B, Carry = A and B.",
        **kwargs,
    )


def full_adder_task(**kwargs: Any) -> Task:
    """Full adder: 3 inputs, ``(sum, carry)`` outputs - the V1 regression circuit."""
    topology = kwargs.pop("reference_topology", full_adder_reference_topology())

    def function(bits: Sequence[int]) -> tuple[int, int]:
        a, b, cin = bits
        total = a + b + cin
        return (total & 1, (total >> 1) & 1)

    return logic_task(
        "full_adder",
        n_inputs=3,
        function=function,
        reference_topology=topology,
        description="Full adder: Sum = A xor B xor Cin, Cout = majority(A, B, Cin).",
        **kwargs,
    )


def parity_task(n_inputs: int, **kwargs: Any) -> Task:
    """``n``-input parity - linearly inseparable for ``n >= 2``."""

    def function(bits: Sequence[int]) -> int:
        return sum(bits) & 1

    return logic_task(
        f"parity{n_inputs}",
        n_inputs=n_inputs,
        function=function,
        description=f"{n_inputs}-input parity (modulo-2 sum); needs hidden units.",
        **kwargs,
    )


def multiplier_task(
    n_bits: int,
    *,
    ticks: int = DEFAULT_TICKS,
    readout_ticks: int = 2,
    with_reference: bool = True,
    with_intermediate_targets: bool = True,
) -> Task:
    """``n_bits`` x ``n_bits`` unsigned array multiplier.

    Bit ordering is **least-significant first** and is shared by the task, the
    reference topology and the intermediate targets:

    * input unit ``i`` for ``0 <= i < n_bits`` is bit ``i`` of ``A``;
    * input unit ``n_bits + j`` is bit ``j`` of ``B``;
    * output unit ``k`` is product bit ``k`` (so output 0 is ``P0`` and output
      ``2 * n_bits - 1`` is the most significant product bit);
    * reference node ``A{i}``/``B{j}``/``PP_{i}_{j}``/``P{k}`` means the same bit,
      which is what makes ``structure_jaccard`` against the reference meaningful.

    The reference topology is the AND array plus carry chain; the intermediate
    targets are the ``n_bits ** 2`` partial products ``A_i AND B_j`` stored at
    depth 1 as ``[PP_0_0, PP_0_1, ..., PP_1_0, ...]``.
    """
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    patterns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    partial_products: list[tuple[int, ...]] = []
    limit = 1 << n_bits
    for a in range(limit):
        for b in range(limit):
            a_bits = tuple((a >> shift) & 1 for shift in range(n_bits))
            b_bits = tuple((b >> shift) & 1 for shift in range(n_bits))
            product = a * b
            target = tuple((product >> shift) & 1 for shift in range(2 * n_bits))
            patterns.append((a_bits + b_bits, target))
            partial_products.append(
                tuple(
                    a_bits[i] & b_bits[j] for i in range(n_bits) for j in range(n_bits)
                )
            )

    return Task(
        name=f"multiplier{n_bits}x{n_bits}",
        n_inputs=2 * n_bits,
        n_outputs=2 * n_bits,
        patterns=patterns,
        ticks=ticks,
        readout_ticks=readout_ticks,
        reference_topology=and_array_carry_chain_topology(n_bits) if with_reference else None,
        intermediate_targets={1: partial_products} if with_intermediate_targets else None,
        description=(
            f"{n_bits}-bit array multiplier, least-significant-bit-first: "
            f"{4 ** n_bits} patterns, AND array plus carry chain, "
            f"{n_bits ** 2} partial products."
        ),
        tags={"n_bits": n_bits, "family": "arithmetic", "bit_order": "lsb_first"},
    )


def delayed_match_task(delay: int = 2, *, ticks: int = DEFAULT_TICKS) -> Task:
    """Temporal task: two pulses separated by ``delay`` ticks, output = equality.

    This is the canonical test of temporal credit assignment: with
    ``delay >= 2`` the two relevant stimulus ticks are outside any single-tick
    coincidence window, so a rule without an eligibility trace cannot associate
    them.  Input unit 0 carries the first pulse, input unit 1 the second.
    """
    if delay < 1:
        raise ValueError("delay must be >= 1")
    if delay + 1 > ticks:
        raise ValueError("ticks must leave room for both pulses")
    patterns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    streams: list[list[tuple[int, ...]]] = []
    for a in (0, 1):
        for b in (0, 1):
            patterns.append(((a, b), (1 if a == b else 0,)))
            stream = [(0, 0)] * ticks
            stream[0] = (a, 0)
            stream[delay] = (0, b)
            streams.append(stream)
    return Task(
        name=f"delayed_match_d{delay}",
        n_inputs=2,
        n_outputs=1,
        patterns=patterns,
        ticks=ticks,
        readout_ticks=min(2, ticks),
        stimulus_by_tick=streams,
        description=(
            f"Pulse on input 0 at tick 1 and on input 1 at tick {delay + 1}; "
            "output 1 when both pulses are equal."
        ),
        tags={"family": "sequence", "delay": delay},
    )


def temporal_xor_task(delay: int = 2, *, ticks: int = DEFAULT_TICKS) -> Task:
    """Temporal XOR: two pulses separated by ``delay`` ticks, output = XOR."""
    if delay < 1:
        raise ValueError("delay must be >= 1")
    patterns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    streams: list[list[tuple[int, ...]]] = []
    for a in (0, 1):
        for b in (0, 1):
            patterns.append(((a, b), (a ^ b,)))
            stream = [(0, 0)] * ticks
            stream[0] = (a, 0)
            stream[delay] = (0, b)
            streams.append(stream)
    return Task(
        name=f"temporal_xor_d{delay}",
        n_inputs=2,
        n_outputs=1,
        patterns=patterns,
        ticks=ticks,
        readout_ticks=min(2, ticks),
        stimulus_by_tick=streams,
        description=(
            f"Pulse on input 0 at tick 1 and on input 1 at tick {delay + 1}; "
            "output 1 when exactly one pulse arrived."
        ),
        tags={"family": "sequence", "delay": delay},
    )


def sequence_detect_task(
    pattern: Sequence[int] = (1, 0, 1),
    *,
    ticks: int = DEFAULT_TICKS,
) -> Task:
    """Detect a fixed bit sequence on a single input channel.

    The stimulus stream presents every bit of ``pattern`` on consecutive ticks,
    starting at tick 1; the output unit must fire once the whole sequence has
    arrived.  The target is 1 for the single presentation (the task is a
    detector), and the reported input vector is the sequence's first bit - the
    informative content lives in :attr:`Task.stimulus_by_tick`, while the task
    name and tags record which sequence is being detected.
    """
    pattern = tuple(int(b) for b in pattern)
    length = len(pattern)
    if length < 2:
        raise ValueError("a sequence needs at least two bits")
    if length > ticks:
        raise ValueError("ticks must be at least the sequence length")
    stream = [(0,)] * ticks
    for index, bit in enumerate(pattern):
        stream[index] = (bit,)
    return Task(
        name="sequence_detect_" + "".join(str(b) for b in pattern),
        n_inputs=1,
        n_outputs=1,
        patterns=[((pattern[0],), (1,))],
        ticks=ticks,
        readout_ticks=min(2, ticks),
        stimulus_by_tick=[stream],
        description=f"Detect the bit sequence {''.join(map(str, pattern))}.",
        tags={"family": "sequence", "pattern": "".join(map(str, pattern))},
    )


def _bits_to_int(bits: Sequence[int]) -> int:
    """Most-significant-first bit vector to int."""
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


# ------------------------------------------------------------------- references
def full_adder_reference_topology() -> DiGraph:
    """Hand-built full adder: 2 XOR, 2 AND, 1 OR gate.

    Node keys are stable strings so that :func:`structure.metrics.structure_jaccard`
    can be applied with an explicit ``node_key`` mapping.
    """
    graph = DiGraph(name="ref_full_adder")
    for key in ("A", "B", "CIN"):
        graph.add_node(key, kind="input", role="INPUT", op="input", depth=0)
    graph.add_node("X1", kind="xor", role="HIDDEN", op="sum", depth=1, index=0)
    graph.add_node("SUM", kind="xor", role="HIDDEN", op="sum", depth=2, index=0)
    graph.add_node("A1", kind="and", role="HIDDEN", op="and", depth=1, index=1)
    graph.add_node("A2", kind="and", role="HIDDEN", op="and", depth=2, index=1)
    graph.add_node("COUT", kind="or", role="OUTPUT", op="max", depth=3, index=1)
    graph.add_node("SUMOUT", kind="buffer", role="OUTPUT", op="buffer", depth=3, index=0)
    graph.add_edge("A", "X1", delay=1, weight=1.0)
    graph.add_edge("B", "X1", delay=1, weight=1.0)
    graph.add_edge("X1", "SUM", delay=1, weight=1.0)
    graph.add_edge("CIN", "SUM", delay=1, weight=1.0)
    graph.add_edge("A", "A1", delay=1, weight=1.0)
    graph.add_edge("B", "A1", delay=1, weight=1.0)
    graph.add_edge("X1", "A2", delay=1, weight=1.0)
    graph.add_edge("CIN", "A2", delay=1, weight=1.0)
    graph.add_edge("A1", "COUT", delay=1, weight=1.0)
    graph.add_edge("A2", "COUT", delay=1, weight=1.0)
    graph.add_edge("SUM", "SUMOUT", delay=1, weight=1.0)
    return graph


def and_array_carry_chain_topology(n_bits: int) -> DiGraph:
    """Reference topology of an ``n_bits`` x ``n_bits`` array multiplier.

    Structure: an AND array produces the ``n_bits ** 2`` partial products, and a
    chain of half/full adders accumulates them into the ``2 * n_bits`` product
    bits.  Each adder is represented by two nodes - a *sum* node and a *carry*
    node - sharing the same operand edges, so signal flow stays explicit without
    inventing multi-output nodes.

    The resulting graph is a genuine Boolean circuit: :func:`evaluate_reference_topology`
    evaluates it, and the test suite checks that it computes the integer product
    for every input pair.
    """
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    graph = DiGraph(name=f"ref_multiplier_{n_bits}x{n_bits}")
    for i in range(n_bits):
        graph.add_node(f"A{i}", kind="input", role="INPUT", op="input", depth=0, index=i)
    for j in range(n_bits):
        graph.add_node(
            f"B{j}", kind="input", role="INPUT", op="input", depth=0, index=n_bits + j
        )
    for i in range(n_bits):
        for j in range(n_bits):
            key = f"PP_{i}_{j}"
            graph.add_node(key, kind="and", role="HIDDEN", op="and", depth=1,
                           index=i * n_bits + j)
            graph.add_edge(f"A{i}", key, delay=1, weight=1.0)
            graph.add_edge(f"B{j}", key, delay=1, weight=1.0)

    # Carry-save reduction.  Every partial product PP_{i}_{j} has weight
    # 2**(i + j), so it belongs to bit position ``i + j``.  While a position
    # holds more than one value, three of them are reduced by a full adder
    # (sum stays at the position, carry moves one position up) or two by a half
    # adder.  Positions are always reduced lowest-first, and a carry can only
    # ever move upward, so the reduction terminates.
    pending: dict[int, list[str]] = {}
    for i in range(n_bits):
        for j in range(n_bits):
            pending.setdefault(i + j, []).append(f"PP_{i}_{j}")

    positions = sorted(pending)
    adder_counter = 0
    while positions:
        position = positions.pop(0)
        values = pending[position]
        if len(values) <= 1:
            continue
        operands = [values.pop() for _ in range(min(3, len(values)))]
        prefix = "HA" if len(operands) == 2 else "FA"
        sum_key = f"{prefix}{adder_counter}_S"
        carry_key = f"{prefix}{adder_counter}_C"
        adder_counter += 1
        graph.add_node(sum_key, kind=prefix.lower(), role="HIDDEN", op="sum")
        graph.add_node(carry_key, kind=prefix.lower(), role="HIDDEN", op="carry")
        for operand in operands:
            graph.add_edge(operand, sum_key, delay=1, weight=1.0)
            graph.add_edge(operand, carry_key, delay=1, weight=1.0)
        values.append(sum_key)
        pending.setdefault(position + 1, []).append(carry_key)
        positions = sorted(set(positions) | {position, position + 1})

    for position in range(2 * n_bits):
        remainder = pending.get(position, [])
        if not remainder:
            continue
        output_key = f"P{position}"
        graph.add_node(output_key, kind="output", role="OUTPUT", op="buffer")
        graph.add_edge(remainder[0], output_key, delay=1, weight=1.0)

    _assign_reference_depths(graph)
    return graph


def _assign_reference_depths(graph: DiGraph) -> None:
    """Set ``depth`` = longest distance from any input node, and reindex nodes."""
    from ..structure.graph import topological_sort

    for node in graph.nodes:
        graph.nodes[node].setdefault("depth", 0)
    for node in topological_sort(graph):
        preds = graph.predecessors(node)
        if preds:
            graph.nodes[node]["depth"] = 1 + max(graph.nodes[p]["depth"] for p in preds)
        else:
            graph.nodes[node]["depth"] = 0
    per_depth: dict[int, int] = {}
    for node in graph.nodes:
        depth = graph.nodes[node]["depth"]
        graph.nodes[node]["index"] = per_depth.get(depth, 0)
        per_depth[depth] = per_depth.get(depth, 0) + 1


def evaluate_reference_topology(
    graph: DiGraph,
    node_inputs: Mapping[str, int],
) -> dict[str, int]:
    """Evaluate a reference circuit graph as a Boolean network.

    Supported node ops: ``input`` (value taken from ``node_inputs``), ``and``,
    ``sum`` (parity of the incoming values), ``carry`` (majority of the incoming
    values, or AND for two operands), ``buffer`` (identity) and ``max`` (OR).
    All of them are symmetric, so operand order never matters.

    Raises
    ------
    KeyError
        If a required input node has no value, or an output node has no
        predecessor.
    """
    from ..structure.graph import topological_sort

    values: dict[str, int] = {}
    for node in topological_sort(graph):
        attrs = graph.nodes[node]
        op = attrs.get("op", "buffer")
        operand_values = [values[pred] for pred in graph.predecessors(node)]
        if op == "input":
            if node not in node_inputs:
                raise KeyError(f"no value supplied for input node {node!r}")
            values[node] = int(node_inputs[node]) & 1
        elif op == "and":
            if len(operand_values) != 2:
                raise ValueError(f"AND node {node!r} expects 2 operands")
            values[node] = operand_values[0] & operand_values[1]
        elif op == "sum":
            values[node] = sum(operand_values) & 1
        elif op == "carry":
            if len(operand_values) == 2:
                values[node] = operand_values[0] & operand_values[1]
            elif len(operand_values) == 3:
                total = sum(operand_values)
                values[node] = 1 if total >= 2 else 0
            else:
                raise ValueError(f"carry node {node!r} expects 2 or 3 operands")
        elif op == "buffer":
            if not operand_values:
                raise KeyError(f"output node {node!r} has no predecessor")
            values[node] = operand_values[0]
        elif op == "max":
            values[node] = 1 if any(operand_values) else 0
        else:
            raise ValueError(f"unsupported reference op {op!r} on node {node!r}")
    return values


def multiplier_input_node_values(
    n_bits: int,
    inputs: Sequence[int],
) -> dict[str, int]:
    """Map a :func:`multiplier_task` input vector onto reference input nodes.

    The task orders inputs least-significant-bit-first, exactly like the
    reference topology names them, so this mapping is the identity modulo
    naming: input ``i`` -> ``A{i}`` and input ``n_bits + j`` -> ``B{j}``.
    """
    if len(inputs) != 2 * n_bits:
        raise ValueError(f"expected {2 * n_bits} input bits, got {len(inputs)}")
    values: dict[str, int] = {}
    for i in range(n_bits):
        values[f"A{i}"] = int(inputs[i]) & 1
    for j in range(n_bits):
        values[f"B{j}"] = int(inputs[n_bits + j]) & 1
    return values


def multiplier_product_bits(
    n_bits: int,
    evaluated_nodes: Mapping[str, int],
) -> tuple[int, ...]:
    """Extract ``(P0, ..., P_{2n-1})`` from evaluated reference node values."""
    return tuple(int(evaluated_nodes.get(f"P{k}", 0)) for k in range(2 * n_bits))


def multiplier_node_key_map(n_bits: int) -> dict[str, tuple[str, int]]:
    """Reference node key -> ``(unit kind, index)`` for structural comparison.

    Useful as a ``node_key`` for
    :func:`biointegrator.structure.metrics.structure_jaccard`: it maps an input
    node ``A{i}`` to ``("input", i)``, a partial product to its depth-1 index and
    so on, which lets a learned network be compared against the reference on the
    units that are supposed to correspond.
    """
    mapping: dict[str, tuple[str, int]] = {}
    for i in range(n_bits):
        mapping[f"A{i}"] = ("input", i)
    for j in range(n_bits):
        mapping[f"B{j}"] = ("input", n_bits + j)
    for i in range(n_bits):
        for j in range(n_bits):
            mapping[f"PP_{i}_{j}"] = ("partial_product", i * n_bits + j)
    for k in range(2 * n_bits):
        mapping[f"P{k}"] = ("output", k)
    return mapping
