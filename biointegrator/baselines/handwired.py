"""Hand-wired baselines: the circuits V1 built by hand, replayed in V2.

Three circuits are reproduced here:

``half_adder``
    The wiring of ``done/half_adder.py``: 2 inputs, one *inhibitory* hidden unit
    and 2 outputs, all with threshold 0.5, 7 synapses.  Replay-verified in V1 at
    4/4.
``full_adder``
    The exact artifact ``evolution_model.json`` produced by V1's
    ``train_evolution.py``: 3 inputs, one excitatory and one inhibitory hidden
    unit (both threshold 1.0) and 2 outputs, 14 hard-coded synapses including the
    6 direct ``Input -> Output`` shortcuts at delay 2.  Replay-verified in V1 at
    8/8, and asserted at 8/8 here.
``multiplier``
    V1's hand-wired 4-bit multiplier ``SNN_Lean_Model (30)`` (11 layers, 108
    neurons, 223 synapses), the only multiplier that was ever 100% correct.
    V1's *trained* 4-bit multiplier reached 11.3%, i.e. worse than the 12.1%
    all-zero predictor, which is why the hand-wired circuit is the upper-bound
    reference for the task.

Every circuit is loaded **untrained**: every synapse is created with
``plastic=False``, so :attr:`~biointegrator.core.network.Network.learnable_synapse_ratio`
is ``0.0`` and the baseline answers the question "what does the hand-designed
circuit score, with nothing learned?".  Passing ``plastic=True`` is supported so
that a learning rule can be pointed at the same structure for comparison, but
then the result is no longer a pure hand-wired baseline.

Provenance warning
------------------
``full_adder_analysis.md`` is **not** a faithful record of the full-adder model:
it reports hidden thresholds 0.5/0.8 and hidden weights 0.69/0.52/0.70 and
0.65/0.65/0.50, whereas the replay-verified artifact has thresholds 1.0/1.0 and
weights 0.48/0.38/0.38 and 0.71/0.71/0.69.  This module follows the artifact
(the same numbers appear in ``vendor/v1_models/evolution_model_full_adder.json``),
and the test suite compares the two synapse by synapse.

Timing note that the circuits depend on
---------------------------------------
The engine runs an inhibitory wave and then an excitatory wave inside one tick,
and a spike emitted on tick ``t`` with delay ``d`` is integrated on tick
``t + d``.  An input spike therefore reaches a hidden unit on the next tick and
an output through a second hop on the one after that, which is why the direct
``Input -> Output`` synapses use ``delay=2``: they must land on the same tick as
the two-hop path, otherwise the inhibitory cancellation of the hidden path
cannot suppress the direct excitation.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from ..bench.tasks import Task
from ..core.network import Network
from ..core.neuron import Role
from ..core.params import NeuronParams, SimParams, SynapseParams
from ..io.schema import from_v1_document, network_from_document
from ..logging_setup import get_logger
from .base import Baseline, BaselineResult, register_baseline

__all__ = [
    "SUPPORTED_TASKS",
    "V1_MULTIPLIER_MODEL",
    "HandwiredBaseline",
    "build_full_adder",
    "build_half_adder",
    "build_v1_multiplier",
    "v1_multiplier_model_path",
]

_log = get_logger(__name__)

#: Tasks this baseline can build a circuit for; multiplier tasks are matched by
#: prefix because the task name carries the bit width (``multiplier4x4``).
SUPPORTED_TASKS: tuple[str, ...] = ("full_adder", "half_adder", "multiplier*")

#: Vendored hand-wired 4-bit multiplier, relative to the repository root.  It is
#: read-only input: a byte-identical copy of V1's ``SNN_Lean_Model (30).json``.
V1_MULTIPLIER_MODEL = Path("vendor") / "v1_models" / "snn_lean_model_30.json"

#: Delay of a direct ``Input -> Output`` synapse of the full adder: it equals
#: ``Input -> Hidden (1) + Hidden -> Output (1)`` so that both paths are
#: time-coherent.
FULL_ADDER_DIRECT_DELAY = 2

#: The full adder of V1's ``evolution_model.json``, transcribed synapse by
#: synapse as ``(source, target, weight, delay, sign)``.  ``Input`` neurons are
#: indices 0..2, ``Hid_Sum_Exc_0`` is 3, ``Hid_Sum_Inh_1`` is 4, and the outputs
#: 5 (Sum) and 6 (Carry).  ``Input_2 -> Output_0`` is exactly ``0.50`` and fires
#: only because the comparison is ``>=``: keep it exact.
_FULL_ADDER_SYNAPSES: tuple[tuple[int, int, float, int, int], ...] = (
    # Direct shortcut path (delay 2, coherent with the two-hop hidden path).
    (0, 5, 0.69, 2, 1),
    (1, 5, 0.62, 2, 1),
    (2, 5, 0.50, 2, 1),
    (0, 6, 0.40, 2, 1),
    (1, 6, 0.45, 2, 1),
    (2, 6, 0.42, 2, 1),
    # Input -> excitatory hidden unit (threshold 1.0: two inputs are needed).
    (0, 3, 0.48, 1, 1),
    (1, 3, 0.38, 1, 1),
    (2, 3, 0.38, 1, 1),
    # Excitatory hidden unit -> Sum.
    (3, 5, 0.94, 1, 1),
    # Input -> inhibitory hidden unit (threshold 1.0).
    (0, 4, 0.71, 1, 1),
    (1, 4, 0.71, 1, 1),
    (2, 4, 0.69, 1, 1),
    # Inhibitory hidden unit -> Sum; sign -1 is what suppresses the two-input case.
    (4, 5, 1.60, 1, -1),
)

#: Threshold of every input and output neuron of the full adder.
_FULL_ADDER_IO_THRESHOLD = 0.5

#: Threshold of both hidden units of the full adder.  V1's ``train_evolution.py``
#: hard-codes ``thresh = 1.0`` for every growth-created neuron, and the artifact
#: records 1.0 for both hidden units (not the 0.5/0.8 the markdown claims).
_FULL_ADDER_HIDDEN_THRESHOLD = 1.0


def _base_network(seed: int | None, name: str) -> Network:
    """Create a network with the V1 default dynamics and no recorded spikes."""
    return Network(
        params=SimParams(),
        neuron_params=NeuronParams(),
        synapse_params=SynapseParams(),
        seed=seed,
        name=name,
    )


def v1_multiplier_model_path(model_path: str | Path | None = None) -> Path:
    """Return the path of the vendored hand-wired multiplier model.

    Parameters
    ----------
    model_path:
        Explicit override; ``None`` resolves :data:`V1_MULTIPLIER_MODEL` relative
        to the repository root (the parent of the ``biointegrator`` package), so
        the loader works regardless of the current working directory.

    Returns
    -------
    pathlib.Path
        Path to the model file (not checked for existence here).
    """
    if model_path is not None:
        return Path(model_path)
    return Path(__file__).resolve().parents[2] / V1_MULTIPLIER_MODEL


@lru_cache(maxsize=4)
def _v1_model_input_count(model_path: str | None = None) -> int | None:
    """Number of input units in the vendored V1 multiplier artifact.

    Read from the file rather than hard-coded, so that swapping in a different
    hand-wired circuit keeps :meth:`HandwiredBaseline.supports` truthful.  Returns
    ``None`` when the file is missing or unreadable, which is also how the
    baseline reports that it cannot serve a multiplier task at all.
    """
    path = v1_multiplier_model_path(model_path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _log.debug("cannot inspect %s: %s", path, exc)
        return None
    nodes = document.get("nodes")
    if not isinstance(nodes, list):
        return None
    return sum(1 for node in nodes if node.get("type") == "input")


def _multiplier_bit_order(
    document: Any,
    operands: int,
    *,
    role: Role,
) -> list[str]:
    """Return the V1 neuron names in the bit order the tasks use.

    V1's hand-wired multiplier stores each operand most-significant bit first:
    its own verified script ``test_multiplier_accuracy.py`` decodes operand ``A``
    with ``a_order = ["d", "c", "b", "a"]`` (index 3 is the least significant bit)
    and operand ``B`` with ``b_order = ["D", "C", "B", "A"]``.  The tasks
    (:func:`~biointegrator.bench.tasks.multiplier_task`) order both operand and
    product bits **least-significant first**.  The mapping is therefore:

    * inputs: the layer's neurons split into ``operands`` halves, each half
      reversed (so task input 0 is the last neuron of the first operand group);
    * outputs: the layer's neurons reversed as a whole (V1 named product bit 0
      ``OutL10_7``, i.e. ``p_order = [f"OutL10_{7-i}"]``).

    Nothing here is guessed at runtime: the test suite asserts the resulting
    product against the task's own targets.

    Parameters
    ----------
    document:
        Document the model was imported into.
    operands:
        Number of operand groups on the input layer (2 for a multiplier).
    role:
        Role whose neurons are being ordered.

    Returns
    -------
    list of str
        V1 ids (``v1_id``) in the order the network should present them.

    Raises
    ------
    ValueError
        If the number of neurons of that role is not divisible by ``operands``.
    """
    neurons = [node for node in document.nodes if node.role == role.name.lower()]
    names = [node.v1_id if node.v1_id is not None else node.label for node in neurons]
    if role is Role.OUTPUT or operands <= 1:
        return list(reversed(names))
    if len(names) % operands != 0:
        raise ValueError(
            f"{len(names)} {role.name.lower()} neurons cannot be split into "
            f"{operands} operand groups"
        )
    group = len(names) // operands
    ordered: list[str] = []
    for index in range(operands):
        ordered.extend(reversed(names[index * group : (index + 1) * group]))
    return ordered


def build_v1_multiplier(
    *,
    model_path: str | Path | None = None,
    seed: int = 0,
    plastic: bool = False,
    operands: int = 2,
    buffer_size: int | None = None,
    input_label_order: Sequence[str] | None = None,
    output_label_order: Sequence[str] | None = None,
) -> Network:
    """Load V1's hand-wired 4-bit multiplier as a runnable V2 network.

    The model is read-only input; its thresholds, weights, delays and signs are
    restored exactly and every synapse is hand-wired (``plastic=False``), so
    :attr:`~biointegrator.core.network.Network.learnable_synapse_ratio` is ``0.0``.

    Parameters
    ----------
    model_path:
        Override for the model file; defaults to the vendored copy.
    seed:
        Seed for the rebuilt network's generator (no weight is drawn).
    plastic:
        ``True`` marks every synapse learnable, for a rule-shaped comparison.
    operands:
        Operand groups on the input layer, used for the bit-order mapping.
    buffer_size:
        Delay-line size; ``None`` uses the V1 default of 10 ticks, which covers
        the model's longest delay (4).
    input_label_order, output_label_order:
        Explicit input / output orders, overriding the computed
        :func:`_multiplier_bit_order` mapping.

    Returns
    -------
    Network
        The multiplier network, with inputs and outputs presented in task bit
        order (least-significant first).

    Raises
    ------
    FileNotFoundError
        If the model file is missing.
    SchemaError
        If the file is not a valid V1 model document.
    """
    path = v1_multiplier_model_path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"V1 hand-wired multiplier model not found at {path}; it is vendored "
            f"read-only input at {V1_MULTIPLIER_MODEL}"
        )
    document = from_v1_document(json.loads(path.read_text(encoding="utf-8")))
    network = network_from_document(
        document,
        seed=seed,
        name=f"v1_handwired_{path.stem}",
        buffer_size=buffer_size,
        input_label_order=(
            list(input_label_order)
            if input_label_order is not None
            else _multiplier_bit_order(document, operands, role=Role.INPUT)
        ),
        output_label_order=(
            list(output_label_order)
            if output_label_order is not None
            else _multiplier_bit_order(document, operands, role=Role.OUTPUT)
        ),
    )
    if plastic:
        for synapse in network.synapses.values():
            synapse.plastic = True
    return network


def build_half_adder(*, seed: int = 0, plastic: bool = False) -> Network:
    """Reproduce V1's hand-wired half adder in V2.

    V1 -> V2 mapping (all from ``done/half_adder.py``)
    -------------------------------------------------
    ==================================== ==========================================
    V1                                   V2
    ==================================== ==========================================
    ``create_layer(2, name="in_put")``   2 ``Role.INPUT`` neurons at depth 0
    ``create_layer(1, name="hid")``      1 inhibitory ``Role.HIDDEN`` neuron, depth 1
    ``create_layer(2, name="out_put")``  2 ``Role.OUTPUT`` neurons at depth 2
    ``T_VAL = 0.5``                      ``threshold=0.5`` on every neuron
    ``connect_modified(..., delay=2)``   direct ``Input -> Output`` synapses, delay 2
    ``weight_range=(w, w)``              explicit ``weight=w`` (V1's range of one
                                         value was a way of fixing a weight)
    ==================================== ==========================================

    The circuit, transcribed line by line:

    * ``Input_0 -> Output_0`` (Sum) weight 1.0, delay 2;
    * ``Input_1 -> Output_0`` (Sum) weight 1.0, delay 2;
    * ``Input_0 -> Output_1`` (Carry) weight 0.4, delay 2;
    * ``Input_1 -> Output_1`` (Carry) weight 0.4, delay 2 - one active input gives
      0.4 < 0.5 so the carry stays silent, two give 0.8 >= 0.5 so it fires;
    * ``Input_0 -> Hidden_0`` weight 0.4, delay 1 and ``Input_1 -> Hidden_0``
      weight 0.4, delay 1 - 0.4 < 0.5 keeps the inhibitory unit silent for one
      active input and 0.8 >= 0.5 makes it fire for two;
    * ``Hidden_0 -> Output_0`` weight 2.0, delay 1 - the inhibitory unit's sign
      makes this ``-2.0``, cancelling the ``1.0 + 1.0`` direct Sum excitation.

    Parameters
    ----------
    seed:
        Seed for the network's own generator (no weights are drawn here, so the
        wiring is identical for every seed).
    plastic:
        ``False`` (default) marks every synapse hand-wired, so the learnable
        ratio is ``0.0``.  ``True`` leaves them learnable for a rule-shaped
        comparison run.

    Returns
    -------
    Network
        A network with 5 neurons, 3 depths and 7 synapses.
    """
    network = _base_network(seed, "handwired_half_adder")
    threshold = 0.5

    inputs = network.add_neurons(2, 0, Role.INPUT, label_prefix="Input", threshold=threshold)
    hidden = [
        network.add_neuron(
            1, Role.HIDDEN, label="Hid_0", excitatory=False, threshold=threshold
        )
    ]
    outputs = network.add_neurons(2, 2, Role.OUTPUT, label_prefix="Output", threshold=threshold)
    sum_out, carry_out = outputs[0], outputs[1]

    # Sum: A OR B, delayed to line up with the two-hop inhibitory path.
    network.connect(inputs[0], sum_out, 1.0, delay=2, plastic=plastic)
    network.connect(inputs[1], sum_out, 1.0, delay=2, plastic=plastic)
    # Carry: A AND B, encoded by keeping a single weight below the threshold.
    network.connect(inputs[0], carry_out, 0.4, delay=2, plastic=plastic)
    network.connect(inputs[1], carry_out, 0.4, delay=2, plastic=plastic)
    # Coincidence detector: fires only when both inputs are active.
    network.connect(inputs[0], hidden[0], 0.4, delay=1, plastic=plastic)
    network.connect(inputs[1], hidden[0], 0.4, delay=1, plastic=plastic)
    # Cancellation: -2.0 removes the 1.0 + 1.0 direct Sum excitation.
    network.connect(hidden[0], sum_out, 2.0, delay=1, plastic=plastic)

    _log.debug(
        "built half adder: %d neurons, %d synapses, plastic=%s",
        network.n_neurons,
        network.n_synapses,
        plastic,
    )
    return network


def build_full_adder(*, seed: int = 0, plastic: bool = False) -> Network:
    """Reproduce V1's verified minimal full-adder circuit, synapse by synapse.

    Provenance
    ----------
    The numbers come from ``evolution_model.json``, the artifact produced by V1's
    ``train_evolution.py`` and replay-verified in V1 to satisfy the full-adder
    truth table 8/8 at 8 ticks.  The same circuit is vendored read-only as
    ``vendor/v1_models/evolution_model_full_adder.json``, and the test suite
    compares this builder with that file synapse by synapse.

    ``full_adder_analysis.md`` is **not** a faithful record and its numbers are
    deliberately not used: it claims hidden thresholds 0.5/0.8 and hidden input
    weights 0.69/0.52/0.70 and 0.65/0.65/0.50, while the artifact has thresholds
    ``1.0``/``1.0`` and weights ``0.48/0.38/0.38`` and ``0.71/0.71/0.69``.

    Topology (7 neurons, 3 depths, 14 synapses)
    -------------------------------------------
    ``3 inputs (threshold 0.5) -> 2 hidden (threshold 1.0) -> 2 outputs (0.5)``:

    * ``Hid_Sum_Exc_0`` (excitatory, threshold ``1.0``): ``Input -> Hidden``
      ``0.48 / 0.38 / 0.38`` (so it needs at least two active inputs, since
      ``0.48 + 0.38 = 0.86 < 1.0``), and ``Hid_Exc -> Sum`` ``0.94``;
    * ``Hid_Sum_Inh_1`` (inhibitory, threshold ``1.0``): ``Input -> Hidden``
      ``0.71 / 0.71 / 0.69`` (two active inputs give ``>= 1.40 >= 1.0``), and
      ``Hid_Inh -> Sum`` ``1.60`` delivered as ``-1.60``;
    * the six direct ``Input -> Output`` synapses: Sum gets ``0.69 / 0.62 / 0.50``
      and Carry ``0.40 / 0.45 / 0.42``, all at ``delay=2``;
    * there is **no** ``Hidden -> Carry`` synapse: the Carry output is driven
      purely by the direct path.

    Why it works
    ------------
    With one active input neither hidden unit fires (``0.71 < 1.0`` and the
    excitatory unit needs two inputs), and the direct weight alone already
    exceeds the ``0.5`` threshold for Sum (``0.69``/``0.62``/``0.50``, the last
    one exactly on the threshold) while every Carry weight stays below it.  With
    two active inputs the inhibitory unit fires and its ``-1.60`` then cancels
    both the ``+0.94`` excitation and the direct path (the largest possible
    direct total is ``1.31``; the leaky potential is left at
    ``-1.60 + 0.1 + 1.31 < 0.5``), so Sum stays silent while Carry fires.  With
    three active inputs the excitation returns: the direct total ``1.81`` plus
    the ``+0.94`` excitation cancel the ``-1.60`` and Sum fires again.

    Parameters
    ----------
    seed:
        Seed for the network's own generator.  Nothing is drawn - all 14 weights
        are the published ones - so the circuit is identical for every seed and
        scores 8/8 for every seed.
    plastic:
        ``False`` (default) marks every synapse hand-wired, so the learnable
        ratio is ``0.0``.  ``True`` leaves them learnable for a rule-shaped
        comparison run.

    Returns
    -------
    Network
        A network with 7 neurons, 3 depths and 14 synapses
        (6 ``Input -> Hidden``, 2 ``Hidden -> Output``, 6 direct).
    """
    network = _base_network(seed, "handwired_full_adder")

    network.add_neurons(
        3, 0, Role.INPUT, label_prefix="Input", threshold=_FULL_ADDER_IO_THRESHOLD
    )
    network.add_neuron(
        1,
        Role.HIDDEN,
        label="Hid_Sum_Exc_0",
        excitatory=True,
        threshold=_FULL_ADDER_HIDDEN_THRESHOLD,
    )
    network.add_neuron(
        1,
        Role.HIDDEN,
        label="Hid_Sum_Inh_1",
        excitatory=False,
        threshold=_FULL_ADDER_HIDDEN_THRESHOLD,
    )
    network.add_neurons(
        2, 2, Role.OUTPUT, label_prefix="Output", threshold=_FULL_ADDER_IO_THRESHOLD
    )

    for source, target, weight, delay, sign in _FULL_ADDER_SYNAPSES:
        network.connect(
            source, target, weight, delay=delay, sign=sign, plastic=plastic
        )

    _log.debug(
        "built full adder seed=%s: %d neurons, %d synapses, learnable ratio %.3f",
        seed,
        network.n_neurons,
        network.n_synapses,
        network.learnable_synapse_ratio,
    )
    return network


@register_baseline
class HandwiredBaseline(Baseline):
    """Score a manually wired circuit - no learning, no growth.

    Supported tasks are :data:`SUPPORTED_TASKS`; any other task raises
    :class:`ValueError` rather than silently returning a meaningless score.
    """

    name = "handwired"
    requires_learning = False
    description = (
        "Manually wired circuits (half adder, full adder, V1's hand-wired 4-bit "
        "multiplier); nothing is learned."
    )

    @classmethod
    def supports(cls, task: Task) -> bool:
        """Only the circuits this module actually contains, matched by shape.

        The vendored multiplier artifact is a **4-bit** circuit with 8 inputs, so
        claiming to support a 2-bit multiplier task would produce a stimulus/input
        mismatch rather than a score.  The input count is read from the artifact
        instead of being hard-coded, so replacing the file with a different width
        keeps the check honest.
        """
        if task.name in {"half_adder", "full_adder"}:
            return True
        if task.name.startswith("multiplier"):
            expected = _v1_model_input_count()
            return expected is not None and expected == task.n_inputs
        return False

    def unsupported_reason(self, task: Task) -> str:
        """Explain which circuit is missing and what shape would be needed."""
        if task.name.startswith("multiplier"):
            expected = _v1_model_input_count()
            return (
                f"handwired baseline has no {task.name} circuit: the vendored "
                f"hand-wired multiplier has {expected} inputs, the task has "
                f"{task.n_inputs}"
            )
        return f"handwired baseline has no circuit for task {task.name!r}"

    def run(
        self,
        task: Task,
        *,
        seed: int,
        budget: Any | None = None,
        **options: Any,
    ) -> BaselineResult:
        """Build the circuit for ``task`` and score it with ``task.evaluate``.

        Supported tasks are the half and full adder (built here) and any
        ``multiplier*`` task (loaded from the vendored hand-wired 4-bit
        multiplier, V1's only 100%-correct multiplier); any other task raises
        :class:`ValueError` rather than silently returning a meaningless score.

        Parameters
        ----------
        task:
            Task to solve.
        seed:
            Seed for the built network.  No weight is drawn - the circuits are
            fully specified - so the score is seed-independent.
        budget:
            Optional resource budget, recorded for traceability only.  A
            hand-wired circuit is not adaptively constrained, so it is never
            trimmed to fit.
        **options:
            ``plastic`` (default ``False``) leaves the synapses learnable;
            ``ticks`` overrides the number of ticks per pattern (useful because
            the multiplier needs more than the task's default 8 to settle);
            ``model_path`` points the multiplier loader at another V1 file;
            ``operands``/``buffer_size`` are forwarded to
            :func:`build_v1_multiplier`.  Options passed to ``__init__`` are
            merged in, with the per-call values taking precedence.

        Returns
        -------
        BaselineResult
            Accuracy measured by the task, with ``extra["solved_by"] ==
            "handwired"`` and the per-bit accuracies.

        Raises
        ------
        ValueError
            If the task has no hand-wired circuit in this module.
        FileNotFoundError
            If a multiplier task is requested and the vendored model file is
            missing.
        """
        merged: dict[str, Any] = {**self.options, **options}
        plastic = bool(merged.get("plastic", False))

        if task.name == "half_adder":
            network = build_half_adder(seed=seed, plastic=plastic)
        elif task.name == "full_adder":
            network = build_full_adder(seed=seed, plastic=plastic)
        elif task.name.startswith("multiplier"):
            network = build_v1_multiplier(
                model_path=merged.get("model_path"),
                seed=seed,
                plastic=plastic,
                operands=int(merged.get("operands", 2)),
                buffer_size=merged.get("buffer_size"),
            )
        else:
            raise ValueError(
                f"handwired baseline does not provide a circuit for task {task.name!r}; "
                f"supported tasks: {list(SUPPORTED_TASKS)}"
            )

        ticks = merged.get("ticks")
        evaluation = task.evaluate(network, ticks=ticks)
        extra: dict[str, Any] = {
            "solved_by": "handwired",
            "plastic": plastic,
            "per_bit_accuracy": dict(evaluation.per_bit_accuracy),
            "case_accuracy": evaluation.case_accuracy,
            "spikes_per_case": evaluation.spikes_per_case,
            "readout_mode": evaluation.readout_mode,
        }
        if task.name.startswith("multiplier"):
            path = v1_multiplier_model_path(merged.get("model_path"))
            extra["v1_model"] = str(V1_MULTIPLIER_MODEL)
            extra["v1_model_name"] = network.name
            extra["model_file_present"] = path.is_file()
        if budget is not None:
            extra["budget"] = budget.to_dict() if hasattr(budget, "to_dict") else str(budget)

        _log.debug(
            "handwired %s seed=%s: accuracy=%.4f per_bit=%s",
            task.name,
            seed,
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
            epochs=0,
            extra=extra,
        )
