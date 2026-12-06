"""Engine tests: V1 bit-exactness, delay semantics, phase ordering, isolation.

The most important test in this file is
:func:`test_engine_matches_v1_bit_for_bit`: it replays a network built in V1's
``functions.py`` (the frozen reference one directory up) through both engines and
requires identical membrane potentials and spikes for every neuron on every tick.
Everything else in the refactor is a design choice; this is the correctness
anchor.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from biointegrator.core import (
    DelayLine,
    Network,
    NeuronParams,
    PhaseOrder,
    Role,
    SimParams,
    SynapseParams,
)

V1_DIR = Path(__file__).resolve().parents[3]
V1_FUNCTIONS = V1_DIR / "functions.py"


def _load_v1():
    """Import V1's ``functions.py`` from the parent checkout, or skip."""
    if not V1_FUNCTIONS.exists():
        pytest.skip(f"V1 reference not found at {V1_FUNCTIONS}")
    sys.path.insert(0, str(V1_DIR))
    spec = importlib.util.spec_from_file_location("v1_functions_ref", V1_FUNCTIONS)
    module = importlib.util.module_from_spec(spec)
    sys.modules["v1_functions_ref"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------- delay line
def test_delay_line_arrival_timing():
    """A value pushed with delay ``d`` is returned by the ``d``-th later advance.

    ``push`` happens *after* a tick's updates, so a value with ``delay=1`` is read
    by the very next ``advance`` - which is why a spike emitted on tick ``t`` with
    delay 1 is integrated on tick ``t + 1``.
    """
    line = DelayLine(size=4)
    line.push(1, 2.5)
    assert line.advance() == 2.5
    assert line.advance() == 0.0
    line.push(3, 1.0)
    assert line.advance() == 0.0
    assert line.advance() == 0.0
    assert line.advance() == 1.0


def test_delay_line_clamping_is_opt_in():
    """V1 clamped overlong delays silently; V2 raises unless asked to clamp."""
    line = DelayLine(size=2)
    with pytest.raises(ValueError, match="exceeds delay line size"):
        line.push(5, 1.0)
    line.push(5, 1.0, clamp=True)
    assert line.clamped_events == 1
    assert line.advance() == 0.0
    assert line.advance() == 1.0


def test_delay_line_clear_and_pending():
    """``clear`` empties the line; ``pending`` sums in-flight events."""
    line = DelayLine(size=3)
    line.push(2, 1.0)
    line.push(1, 2.0)
    assert line.pending == pytest.approx(3.0)
    line.clear()
    assert line.pending == 0.0
    assert line.advance() == 0.0


# ------------------------------------------------------------------------ network
def _full_adder_like(seed: int = 3, hidden: bool = False) -> Network:
    """A small layered network used by several tests."""
    net = Network(params=SimParams(), seed=seed, name="t")
    inputs = net.add_neurons(3, 0, Role.INPUT, threshold=0.5, label_prefix="Input")
    outputs = net.add_neurons(
        2, 2 if hidden else 1, Role.OUTPUT, threshold=0.5, label_prefix="Output"
    )
    if hidden:
        hidden_units = net.add_neurons(
            2,
            1,
            Role.HIDDEN,
            threshold=1.0,
            label_prefix="Hidden",
            delay_line_size=20,
        )
        net.connect_layers(inputs, hidden_units, weight_range=(0.3, 0.6), delay=1)
        net.connect_layers(hidden_units, outputs, weight_range=(0.3, 0.6), delay=1)
        net.connect_layers(inputs, outputs, weight_range=(0.3, 0.6), delay=2)
    else:
        net.connect_layers(inputs, outputs, weight_range=(0.3, 0.6), delay=1)
    return net


def test_layers_are_explicit_not_label_based():
    """Depths and roles are explicit members, not string prefixes (V1 debt D3)."""
    net = _full_adder_like()
    assert net.layers[0] == [n.id for n in net.input_neurons()]
    assert net.depths() == [0, 1]
    assert all(n.role is Role.INPUT for n in net.neurons_at_depth(0))
    assert net.n_hidden == 0
    # A label that looks hidden must not change anything: the engine reads role.
    net.neurons[0].label = "Hid_fake"
    assert net.n_hidden == 0


def test_ids_are_stable_integers_and_unique():
    """Stable integer ids replace V1's ``id(obj)`` identity keys (V1 debt D2)."""
    net = _full_adder_like(seed=1, hidden=True)
    neuron_ids = [n.id for n in net.neurons.values()]
    assert neuron_ids == list(range(net.n_neurons)), "ids are dense and never reused"
    # Engine order is depth-first, so it is deliberately not id order here: the
    # fixture creates the output layer before the hidden layer.
    assert [n.id for n in net.iter_neurons()] != neuron_ids
    synapse_ids = sorted(net.synapses)
    assert synapse_ids == list(range(len(synapse_ids)))
    assert all(net.synapses[s].pre in net.neurons for s in net.synapses)
    # Removing a neuron must not let its id be handed out to a new one.
    victim = neuron_ids[-1]
    net.remove_neuron(victim)
    fresh = net.add_neuron(3, Role.HIDDEN)
    assert fresh.id != victim
    assert fresh.id == max(neuron_ids) + 1


def test_networks_are_isolated_and_reproducible():
    """Per-network RNG and tick counter replace the V1 globals (V1 debts D4, D5, D12)."""
    first = _full_adder_like(seed=7)
    second = _full_adder_like(seed=7)
    other = _full_adder_like(seed=8)
    weights_first = [round(s.weight, 6) for s in first.synapses.values()]
    weights_second = [round(s.weight, 6) for s in second.synapses.values()]
    weights_other = [round(s.weight, 6) for s in other.synapses.values()]
    assert weights_first == weights_second
    assert weights_first != weights_other

    first.step()
    first.step()
    assert first.tick == 2
    assert other.tick == 0
    other.step()
    assert other.tick == 1
    assert first.sim.tick == 2


def test_injection_and_readout_convention():
    """``inject`` sets twice the threshold and fires, exactly like V1."""
    net = _full_adder_like()
    net.inject([1, 0, 1])
    inputs = net.input_neurons()
    assert inputs[0].state.spike == 1.0
    assert inputs[0].state.v == pytest.approx(1.0)
    assert inputs[1].state.spike == 0.0
    assert inputs[1].state.v == 0.0
    with pytest.raises(ValueError, match="stimulus has"):
        net.inject([1, 0])


def test_connect_validation():
    """Strict mode rejects duplicate synapses and overlong delays."""
    net = _full_adder_like()
    inputs = net.input_neurons()
    outputs = net.output_neurons()
    with pytest.raises(ValueError, match="already exists"):
        net.connect(inputs[0], outputs[0], 0.5)
    with pytest.raises(ValueError, match="exceeds delay line size"):
        net.connect(inputs[0], outputs[0], 0.5, delay=99, allow_duplicate=True)
    assert net.validate() == []


def test_subgraph_preserves_weights_and_delays():
    """An induced subgraph simulates like the corresponding slice."""
    net = _full_adder_like(seed=5, hidden=True)
    part = net.subgraph(min_depth=0, max_depth=1)
    assert part.n_neurons == 5
    assert part.n_synapses == 6
    for synapse in part.synapses.values():
        original = net.synapses[synapse.id]
        assert synapse.weight == original.weight
        assert synapse.delay == original.delay
        assert synapse.sign == original.sign


def test_absolute_refractory_blocks_firing_without_leaking():
    """V1's refractory quirk is preserved: no leak on an absolute refractory tick."""
    params = NeuronParams(threshold=0.5, refrac_abs=2, refrac_rel=5, rel_alpha=1.5)
    net = Network(params=SimParams(), neuron_params=params, seed=0)
    neuron = net.add_neuron(0, Role.HIDDEN, threshold=0.5)
    neuron.state.v = 0.6
    net.add_neuron(1, Role.OUTPUT)
    net.step()
    assert neuron.state.spike == 1.0, "threshold reach => fires (comparison is >=)"
    assert neuron.state.v == params.v_reset
    assert neuron.state.refrac_abs == params.refrac_abs

    # Next tick: absolute refractory, so the membrane potential is untouched.
    before = neuron.state.v
    net.step()
    assert neuron.state.spike == 0.0
    assert neuron.state.v == before


def test_relative_refractory_raises_threshold():
    """While ``refrac_rel > 0`` the effective threshold is scaled by rel_alpha."""
    params = NeuronParams(threshold=0.5, refrac_abs=0, refrac_rel=5, rel_alpha=1.5)
    neuron_params = params
    net = Network(neuron_params=neuron_params, seed=0)
    neuron = net.add_neuron(0, Role.HIDDEN, threshold=0.5)
    net.add_neuron(1, Role.OUTPUT)
    neuron.state.refrac_rel = 3
    neuron.state.v = 0.7  # above 0.5 but below 0.75
    net.step()
    assert neuron.state.spike == 0.0
    assert neuron.state.refrac_rel == 2


def test_positive_and_negative_leak():
    """``v_pos_leak`` multiplies a positive potential; ``v_neg_leak`` raises a negative one."""
    params = NeuronParams(threshold=10.0, v_pos_leak=0.9, v_neg_leak=0.1)
    net = Network(neuron_params=params, seed=0)
    neuron = net.add_neuron(0, Role.HIDDEN, threshold=10.0)
    net.add_neuron(1, Role.OUTPUT)
    neuron.state.v = 1.0
    net.step()
    assert neuron.state.v == pytest.approx(0.9)
    neuron.state.v = -1.0
    net.step()
    assert neuron.state.v == pytest.approx(-0.9)


def test_phase_order_decides_whether_inhibition_lands_in_time():
    """The two-wave order is load-bearing, and its timing is asymmetric.

    Measured behaviour of this symmetric test circuit (one input exciting an
    excitatory and an inhibitory hidden unit, both projecting onto one target):

    * **two-wave order (default)**: the target reads the inhibitory event on the
      tick *before* the excitatory one, so the excitation arrives on top of a
      residual ``-0.5`` membrane potential (``-0.6`` plus one ``v_neg_leak`` step)
      and only reaches ``0.09`` - below threshold.  The inhibitory pathway is
      effectively one tick shorter than the excitatory one.
    * **single wave (``SIMULTANEOUS``)**: both events land in the delay line
      before the target reads it, they cancel exactly, and the target stays at
      rest.

    Whichever way the two-wave order is oriented the *outcome* is the same here,
    because both hidden units receive the same input and only the orientation of
    the pair changes which of them fires first.  That is asserted rather than
    assumed, so a future change to the wave logic cannot quietly alter the timing
    the published full-adder solution depends on.
    """
    def build() -> Network:
        net = Network(params=SimParams(), seed=0)
        source = net.add_neuron(0, Role.INPUT, threshold=0.5, delay_line_size=8)
        exc = net.add_neuron(1, Role.HIDDEN, threshold=0.5, delay_line_size=8)
        inh = net.add_neuron(1, Role.HIDDEN, threshold=0.5, excitatory=False,
                             delay_line_size=8)
        target = net.add_neuron(2, Role.HIDDEN, threshold=0.5, delay_line_size=8)
        net.add_neuron(3, Role.OUTPUT)
        net.connect(source, exc, 1.0, delay=1)
        net.connect(source, inh, 1.0, delay=1)
        net.connect(exc, target, 0.6, delay=1)
        net.connect(inh, target, 0.6, delay=1, sign=-1)
        return net

    def trajectory(phase: PhaseOrder | None, steps: int = 4) -> list[float]:
        net = build()
        target = net.neurons_at_depth(2)[0]
        net.inject([1])
        values = []
        for _ in range(steps):
            net.step(phase) if phase is not None else net.step()
            values.append(round(target.state.v, 10))
        return values

    two_wave = trajectory(None)
    assert two_wave[1] == pytest.approx(-0.5), "tick 2: -0.6 integrated, +0.1 leak"
    assert two_wave[2] == pytest.approx(0.09), "tick 3: +0.6 - 0.5, then leak"
    assert all(value < 0.5 for value in two_wave), "the target never fires"

    assert trajectory(PhaseOrder.EXC_FIRST) == two_wave, (
        "reversing the two waves must not change this symmetric circuit"
    )

    single_wave = trajectory(PhaseOrder.SIMULTANEOUS)
    assert single_wave == [0.0, 0.0, 0.0, 0.0], (
        "in one wave the excitation and the inhibition cancel exactly"
    )


def test_tick_stats_report_spikes_and_deliveries():
    """``TickStats`` exposes spikes, wave split and delivery counts."""
    net = _full_adder_like(seed=2)
    net.inject([1, 1, 0])
    stats = net.step()
    assert set(stats.spiked) == {n.id for n in net.input_neurons() if n.spiked}
    assert stats.excitatory_spiked == stats.spiked
    assert stats.inhibitory_spiked == ()
    assert stats.delivered_events >= 1
    assert stats.n_spikes == len(stats.spiked)
    assert stats.phase_order == PhaseOrder.INHIB_FIRST.value
def test_engine_matches_v1_bit_for_bit():
    """V2's engine reproduces V1's membrane potentials and spikes exactly."""
    v1 = _load_v1()

    net_v2 = Network(params=SimParams(ticks_per_trial=8), seed=0, name="cmp")
    inputs_v2 = net_v2.add_neurons(
        3, 0, Role.INPUT, threshold=0.5, label_prefix="Input", delay_line_size=10
    )
    hidden_exc = net_v2.add_neuron(
        1, Role.HIDDEN, threshold=1.0, excitatory=True, label="Hid_Sum_Exc_0",
        delay_line_size=20,
    )
    hidden_inh = net_v2.add_neuron(
        1, Role.HIDDEN, threshold=1.0, excitatory=False, label="Hid_Sum_Inh_1",
        delay_line_size=20,
    )
    outputs_v2 = net_v2.add_neurons(
        2, 2, Role.OUTPUT, threshold=0.5, label_prefix="Output", delay_line_size=10
    )
    rng = random.Random(11)
    for source in inputs_v2:
        for target in outputs_v2:
            net_v2.connect(source, target, round(rng.uniform(0.30, 0.60), 2), delay=2)
    for source in inputs_v2:
        for target in (hidden_exc, hidden_inh):
            net_v2.connect(source, target, round(rng.uniform(0.30, 0.60), 2), delay=1)
    net_v2.connect(hidden_exc, outputs_v2[0], 0.94, delay=1)
    net_v2.connect(hidden_inh, outputs_v2[0], 1.60, delay=1, sign=-1)

    # Build the identical network with V1's dict-based API.
    v1.SYNAPSE_REGISTRY.clear()
    v1_inputs = v1.create_layer(3, name="_sink_a", threshold_range=(0.5, 0.5),
                                excitatory=True, register_to_globals=False)
    for index, neuron in enumerate(v1_inputs):
        neuron["idx"] = index
        neuron["label"] = f"Input_{index}"
    v1_exc = v1.create_neuron(0, 1.0, label="Hid_Sum_Exc_0", excitatory=True, buffer_size=20)
    v1_inh = v1.create_neuron(1, 1.0, label="Hid_Sum_Inh_1", excitatory=False, buffer_size=20)
    v1_outputs = v1.create_layer(2, name="_sink_b", threshold_range=(0.5, 0.5),
                                 excitatory=True, register_to_globals=False)
    for index, neuron in enumerate(v1_outputs):
        neuron["idx"] = index
        neuron["label"] = f"Output_{index}"

    def weight_of(pre_label: str, post_label: str) -> float:
        for synapse in net_v2.synapses.values():
            if (
                net_v2.neurons[synapse.pre].label == pre_label
                and net_v2.neurons[synapse.post].label == post_label
            ):
                return synapse.weight
        raise KeyError((pre_label, post_label))

    def wire_v1(sources, targets, delay, sign=None):
        for source in sources:
            for target in targets:
                v1.connect_modified(
                    [source],
                    [target],
                    delay=delay,
                    weight_range=(weight_of(source["label"], target["label"]),) * 2,
                )
                for synapse in source["out_conns"]:
                    if synapse["post"] is target and sign is not None:
                        synapse["sign"] = sign

    wire_v1(v1_inputs, v1_outputs, 2)
    wire_v1(v1_inputs, [v1_exc, v1_inh], 1)
    wire_v1([v1_exc], [v1_outputs[0]], 1)
    wire_v1([v1_inh], [v1_outputs[0]], 1, sign=-1)
    v1_net = [v1_inputs, [v1_exc, v1_inh], v1_outputs]

    assert len(v1.SYNAPSE_REGISTRY) == net_v2.n_synapses

    tick_stats = []
    for pattern in [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)]:
        v1.reset_network_state(v1_net)
        v1.inject_input(v1_net[0], list(pattern))
        net_v2.reset_state()
        net_v2.inject(list(pattern))
        for tick in range(8):
            v1.step(v1_net)
            stats = net_v2.step()
            tick_stats.append(stats)
            for neuron in net_v2.iter_neurons():
                reference = next(
                    candidate
                    for layer in v1_net
                    for candidate in layer
                    if candidate["label"] == neuron.label
                )
                assert reference["state"]["v"] == pytest.approx(neuron.state.v, abs=1e-12), (
                    f"pattern={pattern} tick={tick} {neuron.label} membrane mismatch"
                )
                assert reference["state"]["spike"] == neuron.state.spike, (
                    f"pattern={pattern} tick={tick} {neuron.label} spike mismatch"
                )
                assert reference["refrac_abs"] == neuron.state.refrac_abs
                assert reference["refrac_rel"] == neuron.state.refrac_rel
    assert tick_stats, "the engine must have produced tick statistics"
    assert all(stats.tick >= 1 for stats in tick_stats)


def test_spike_history_recording_is_opt_in():
    """``record_spikes`` keeps a per-tick snapshot; the default keeps nothing."""
    quiet = _full_adder_like(seed=2)
    quiet.inject([1, 0, 0])
    quiet.step()
    assert quiet.spike_history == []

    loud = Network(params=SimParams(record_spikes=True), seed=2)
    inputs = loud.add_neurons(2, 0, Role.INPUT, threshold=0.5)
    outputs = loud.add_neurons(1, 1, Role.OUTPUT, threshold=0.5)
    loud.connect_layers(inputs, outputs, weight=0.5, delay=1)
    loud.inject([1, 0])
    loud.step()
    assert len(loud.spike_history) == 1
    assert set(loud.spike_history[0]) == set(loud.neurons)
    assert loud.spike_history[0][inputs[0].id] == 1.0


def test_synapse_params_bounds_are_defaults_not_limits():
    """Explicit weights may exceed ``SynapseParams`` bounds (V1's 2.0 inhibition)."""
    net = Network(synapse_params=SynapseParams(weight_min=0.0, weight_max=1.0), seed=0)
    source = net.add_neuron(0, Role.INPUT)
    target = net.add_neuron(1, Role.HIDDEN)
    synapse = net.connect(source, target, 2.0)
    assert synapse.weight == 2.0
    assert net.validate() == []
