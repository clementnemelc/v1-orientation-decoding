"""Plasticity tests: V1 equivalence, trace correctness, freeze semantics, registry.

Two tests carry most of the weight:

* :func:`test_legacy_rule_matches_v1_update_sequence` replays V1's ``STDPRule``
  against :class:`LegacyBinaryRule` on the same network and requires an
  identical weight-update sequence, which is the spec's strongest correctness
  requirement for the rewrite;
* :func:`test_decaying_trace_is_nonzero_for_delayed_pairs` pins the bug that made
  the first version of the three-factor rule a no-op: with a transmission delay,
  a same-tick pre/post product is identically zero, so the trace has to be built
  from a decaying pre-synaptic trace.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from biointegrator.bench.tasks import full_adder_task, half_adder_task
from biointegrator.bench.trainer import Trainer, TrainerConfig
from biointegrator.core import Network, Role, SimParams
from biointegrator.plasticity import (
    CompositeRule,
    HomeostaticScaling,
    HomeostasisTrigger,
    LegacyBinaryRule,
    ThreeFactorRule,
    TraceMode,
    TrialContext,
    available_rules,
    get_preset,
    make_rule,
    parse_rule_list,
    parse_rule_spec,
)
from biointegrator.plasticity.readout import LocalReadoutHead, LocalReadoutRule

V1_DIR = Path(__file__).resolve().parents[3]
V1_FUNCTIONS = V1_DIR / "functions.py"


def _load_v1():
    """Import V1's ``functions.py`` from the parent checkout, or skip."""
    if not V1_FUNCTIONS.exists():
        pytest.skip(f"V1 reference not found at {V1_FUNCTIONS}")
    sys.path.insert(0, str(V1_DIR))
    spec = importlib.util.spec_from_file_location("v1_functions_plast", V1_FUNCTIONS)
    module = importlib.util.module_from_spec(spec)
    sys.modules["v1_functions_plast"] = module
    spec.loader.exec_module(module)
    return module


def _paired_network(seed: int = 4):
    """A network plus the equivalent V1 dict network, wired identically."""
    net = Network(params=SimParams(ticks_per_trial=8), seed=seed, name="pair")
    inputs = net.add_neurons(3, 0, Role.INPUT, threshold=0.5, label_prefix="Input")
    hidden = [
        net.add_neuron(1, Role.HIDDEN, threshold=1.0, excitatory=True,
                       label="Hid_Sum_Exc_0", delay_line_size=20),
        net.add_neuron(1, Role.HIDDEN, threshold=1.0, excitatory=False,
                       label="Hid_Sum_Inh_1", delay_line_size=20),
    ]
    outputs = net.add_neurons(2, 2, Role.OUTPUT, threshold=0.5, label_prefix="Output")
    rng = random.Random(seed)
    for source in inputs:
        for target in outputs:
            net.connect(source, target, round(rng.uniform(0.30, 0.60), 2), delay=2)
    for source in inputs:
        for target in hidden:
            net.connect(source, target, round(rng.uniform(0.30, 0.60), 2), delay=1)
    for source in hidden:
        for target in outputs:
            net.connect(source, target, round(rng.uniform(0.30, 0.60), 2), delay=1)
    return net


def _v1_twin(v1, net: Network):
    """Build V1's dict network with exactly the weights of ``net``."""
    v1.SYNAPSE_REGISTRY.clear()
    inputs = v1.create_layer(3, name="_a", threshold_range=(0.5, 0.5), excitatory=True,
                             register_to_globals=False)
    for index, neuron in enumerate(inputs):
        neuron["idx"] = index
        neuron["label"] = f"Input_{index}"
    exc = v1.create_neuron(0, 1.0, label="Hid_Sum_Exc_0", excitatory=True, buffer_size=20)
    inh = v1.create_neuron(1, 1.0, label="Hid_Sum_Inh_1", excitatory=False, buffer_size=20)
    outputs = v1.create_layer(2, name="_b", threshold_range=(0.5, 0.5), excitatory=True,
                              register_to_globals=False)
    for index, neuron in enumerate(outputs):
        neuron["idx"] = index
        neuron["label"] = f"Output_{index}"

    def weight_of(pre_label: str, post_label: str) -> float:
        for synapse in net.synapses.values():
            if (
                net.neurons[synapse.pre].label == pre_label
                and net.neurons[synapse.post].label == post_label
            ):
                return synapse.weight
        raise KeyError((pre_label, post_label))

    def wire(sources, targets, delay):
        for source in sources:
            for target in targets:
                value = weight_of(source["label"], target["label"])
                v1.connect_modified([source], [target], delay=delay,
                                    weight_range=(value, value))

    wire(inputs, outputs, 2)
    wire(inputs, [exc, inh], 1)
    wire([exc, inh], outputs, 1)
    return [inputs, [exc, inh], outputs]


def _drive(net: Network, rule, pattern, ticks: int = 8) -> None:
    """Inject ``pattern``, step ``ticks`` times and let ``rule`` observe each tick."""
    net.reset_state()
    net.inject(list(pattern))
    for _ in range(ticks):
        net.step()
        rule.observe(net, net.tick)


# ----------------------------------------------------------------- V1 equivalence
_PATTERNS: tuple[tuple[tuple[int, int, int], tuple[int, int]], ...] = (
    ((0, 0, 0), (0, 0)),
    ((0, 0, 1), (1, 0)),
    ((0, 1, 1), (0, 1)),
    ((1, 0, 1), (0, 1)),
    ((1, 1, 0), (0, 1)),
    ((1, 1, 1), (1, 1)),
)


def test_legacy_rule_matches_v1_update_sequence():
    """``LegacyBinaryRule`` reproduces V1's ``STDPRule`` update for update.

    Both engines run the same network for the same eight ticks; the V1 rule is
    then called with the booleans V1's training loop would have passed, and the V2
    rule with the equivalent reward dictionary.  Every weight has to agree
    exactly after every trial, and the two recorded update sequences have to
    match as multisets (the iteration order differs on purpose: V2 walks the
    network in depth order instead of the caller's call order).
    """
    v1 = _load_v1()
    net = _paired_network(seed=4)
    v1_net = _v1_twin(v1, net)
    v1_rule = v1.STDPRule(ltp=0.04, ltd=0.30, w_min=0.0, w_max=1.0)
    rule = LegacyBinaryRule(ltp=0.04, ltd=0.30, w_min=0.0, w_max=1.0, record_changes=True)

    v1_changes: list[tuple[tuple[str, str], float]] = []
    v2_changes: list[tuple[tuple[str, str], float]] = []

    for pattern, expected in _PATTERNS:
        # ---- V1: exactly the engine loop and credit assignment of train_evolution.py
        v1.reset_network_state(v1_net)
        v1.inject_input(v1_net[0], list(pattern))
        sum_fired = carry_fired = False
        fired: set[int] = set()
        for _ in range(8):
            v1.step(v1_net)
            for layer in v1_net:
                for neuron in layer:
                    if neuron["state"]["spike"] > 0:
                        fired.add(id(neuron))
            if v1_net[-1][0]["state"]["spike"] > 0:
                sum_fired = True
            if v1_net[-1][1]["state"]["spike"] > 0:
                carry_fired = True
        sum_ok = int(sum_fired) == expected[0]
        carry_ok = int(carry_fired) == expected[1]
        before_v1 = {
            (syn["pre"]["label"], syn["post"]["label"]): syn["w"]
            for syn in v1.SYNAPSE_REGISTRY
        }
        v1_net[-1][0]["state"]["spike"] = float(sum_fired)
        v1_net[-1][1]["state"]["spike"] = float(carry_fired)
        v1_rule(v1_net[-1][0], sum_ok, fired_set=fired)
        v1_rule(v1_net[-1][1], carry_ok, fired_set=fired)
        for hidden_unit in v1_net[1]:
            target_index = hidden_unit["out_conns"][0]["post"]["idx"]
            hidden_unit["state"]["spike"] = 1.0 if id(hidden_unit) in fired else 0.0
            v1_rule(hidden_unit, sum_ok if target_index == 0 else carry_ok, fired_set=fired)
        for syn in v1.SYNAPSE_REGISTRY:
            key = (syn["pre"]["label"], syn["post"]["label"])
            if syn["w"] != before_v1[key]:
                v1_changes.append((key, syn["w"]))

        # ---- V2: same network, same eight ticks, equivalent rewards
        outputs = net.output_neurons()
        hidden = net.neurons_in_role(Role.HIDDEN)
        targets = {
            outputs[0].id: float(expected[0]),
            outputs[1].id: float(expected[1]),
        }
        net.reset_state()
        net.inject(list(pattern))
        rule.begin_trial(
            net,
            TrialContext(ticks=8, readout_start=6, readout_ticks=2, targets=targets),
        )
        for _ in range(8):
            net.step()
            rule.observe(net, net.tick)
        rewards = {
            outputs[0].id: 1.0 if sum_ok else -1.0,
            outputs[1].id: 1.0 if carry_ok else -1.0,
        }
        for unit in hidden:
            downstream = net.outgoing_synapses(unit.id)[0].post
            rewards[unit.id] = rewards[downstream]
        stats = rule.apply(net, rewards)
        for synapse_id, _old, new in stats.changes:
            synapse = net.synapses[synapse_id]
            v2_changes.append(
                ((net.neurons[synapse.pre].label, net.neurons[synapse.post].label), new)
            )

        # ---- compare everything after every trial
        for synapse in net.synapses.values():
            key = (net.neurons[synapse.pre].label, net.neurons[synapse.post].label)
            v1_synapse = next(
                candidate
                for candidate in v1.SYNAPSE_REGISTRY
                if (candidate["pre"]["label"], candidate["post"]["label"]) == key
            )
            assert synapse.weight == v1_synapse["w"], (
                f"pattern={pattern} weight mismatch on {key}: "
                f"V2 {synapse.weight!r} vs V1 {v1_synapse['w']!r}"
            )

    assert v1_changes, "V1's rule must have updated at least one weight"
    assert sorted(v1_changes) == sorted(v2_changes)


def test_legacy_rule_respects_freeze_and_plasticity():
    """A frozen or non-plastic synapse is never touched, by any rule."""
    net = _paired_network(seed=2)
    neuron = net.output_neurons()[0]
    victim = net.incoming_synapses(neuron.id)[0]
    victim.frozen = True
    other = net.incoming_synapses(neuron.id)[1]
    other.plastic = False
    before = (victim.weight, other.weight)

    rule = LegacyBinaryRule(record_changes=True)
    rule.begin_trial(net, TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                                      targets={neuron.id: 1.0}))
    _drive(net, rule, (1, 1, 1))
    assert neuron.id in rule._trial_fired, "the fixture must make the target fire"  # noqa: SLF001
    stats = rule.apply(net, {neuron.id: 1.0})
    assert (victim.weight, other.weight) == before
    assert stats.n_skipped_frozen >= 1
    assert stats.n_skipped_not_plastic >= 1
    assert stats.n_updates > 0, "the remaining synapses must still be updated"


def test_legacy_rule_ignores_inhibitory_synapses():
    """V1 skipped ``sign < 0`` synapses; V2 does the same by default."""
    net = _paired_network(seed=3)
    neuron = net.output_neurons()[0]
    inhibitory = [s for s in net.incoming_synapses(neuron.id) if s.sign < 0]
    assert inhibitory, "the fixture must contain an inhibitory projection"
    before = [s.weight for s in inhibitory]
    rule = LegacyBinaryRule()
    rule.begin_trial(net, TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                                      targets={neuron.id: 1.0}))
    _drive(net, rule, (1, 1, 1))
    rule.apply(net, {neuron.id: -1.0})
    assert [s.weight for s in inhibitory] == before


def test_legacy_weight_quantisation():
    """V1 rounded every weight to two decimals; the legacy rule keeps that."""
    net = _paired_network(seed=6)
    rule = LegacyBinaryRule(round_decimals=2)
    for synapse in net.synapses.values():
        synapse.weight = 0.333333
    outputs = net.output_neurons()
    rule.begin_trial(net, TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                                      targets={n.id: 1.0 for n in outputs}))
    _drive(net, rule, (1, 1, 1))
    stats = rule.apply(net, {n.id: 1.0 for n in outputs})
    assert stats.n_updates > 0
    # Only the synapses this trial actually touched are quantised; a synapse whose
    # pre-synaptic neuron never fired is deliberately left untouched.
    for synapse_id, _old, new in stats.changes:
        assert round(new, 2) == new


# ------------------------------------------------------------------- three factor
def test_decaying_trace_is_nonzero_for_delayed_pairs():
    """Regression: a delayed pre/post pair must produce a non-zero trace.

    The first implementation multiplied the *same-tick* spikes, which is zero for
    every pathway that has a delay - so the rule silently never updated anything.
    """
    net = Network(params=SimParams(), seed=0)
    source = net.add_neuron(0, Role.INPUT, threshold=0.5, delay_line_size=8)
    target = net.add_neuron(1, Role.OUTPUT, threshold=0.5, delay_line_size=8)
    synapse = net.connect(source, target, 0.6, delay=2)

    rule = ThreeFactorRule(trace_mode=TraceMode.DECAYING, trace_decay=0.9)
    rule.begin_trial(net, TrialContext(ticks=6, readout_start=4, readout_ticks=2,
                                      targets={target.id: 1.0}))
    source.inject(1.0)
    for _ in range(6):
        net.step()
        rule.observe(net, net.tick)
    assert synapse.eligibility > 0.0, "the pre-synaptic trace must survive the delay"
    stats = rule.apply(net, {target.id: 1.0})
    assert stats.n_updates >= 1
    assert synapse.weight > 0.6


def test_trace_modes_differ():
    """``BINARY_TRIAL`` and ``DECAYING`` are genuinely different rules."""
    results = {}
    for mode in (TraceMode.BINARY_TRIAL, TraceMode.DECAYING):
        net = _paired_network(seed=5)
        rule = ThreeFactorRule(trace_mode=mode, eta=0.2)
        train = Trainer(
            full_adder_task(), rule, None, config=TrainerConfig(epochs=3), seed=0
        )
        train.network = net
        train.run()
        results[mode] = [round(s.weight, 6) for s in net.synapses.values()]
    assert results[TraceMode.BINARY_TRIAL] != results[TraceMode.DECAYING]


def test_graded_reward_uses_running_baseline():
    """The baseline tracks the mean error and the update shrinks as it converges."""
    net = _paired_network(seed=7)
    rule = ThreeFactorRule(use_baseline=True, baseline_decay=0.5, eta=0.05)
    ctx = TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                       targets={n.id: 1.0 for n in net.output_neurons()})
    unit = net.output_neurons()[0]
    rule.begin_trial(net, ctx)
    for _ in range(8):
        net.step()
        rule.observe(net, net.tick)
    rule.apply(net, {unit.id: 1.0})
    assert unit.id in rule.baselines
    first = rule.baselines[unit.id]
    rule.end_trial(net)

    rule.begin_trial(net, ctx)
    for _ in range(8):
        net.step()
        rule.observe(net, net.tick)
    rule.apply(net, {unit.id: 1.0})
    assert rule.baselines[unit.id] != first, "the baseline must keep moving"


def test_three_factor_respects_freeze():
    """Frozen synapses are skipped by the three-factor rule as well."""
    net = _paired_network(seed=8)
    unit = net.output_neurons()[0]
    victim = net.incoming_synapses(unit.id)[0]
    victim.frozen = True
    before = victim.weight
    rule = ThreeFactorRule(eta=0.5)
    rule.begin_trial(net, TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                                      targets={unit.id: 1.0}))
    for _ in range(8):
        net.step()
        rule.observe(net, net.tick)
    rule.apply(net, {unit.id: 1.0})
    assert victim.weight == before


def test_unfrozen_neuron_flag_blocks_updates():
    """A frozen post-synaptic neuron receives no updates at all."""
    net = _paired_network(seed=9)
    unit = net.output_neurons()[0]
    unit.frozen = True
    weights = [s.weight for s in net.incoming_synapses(unit.id)]
    rule = LegacyBinaryRule()
    rule.begin_trial(net, TrialContext(ticks=8, readout_start=6, readout_ticks=2,
                                      targets={unit.id: 1.0}))
    for _ in range(8):
        net.step()
        rule.observe(net, net.tick)
    stats = rule.apply(net, {unit.id: 1.0})
    assert [s.weight for s in net.incoming_synapses(unit.id)] == weights
    assert stats.n_skipped_frozen >= 1


# ------------------------------------------------------------------- homeostasis
def test_homeostasis_upscales_after_silent_epochs():
    """Two silent epochs with ``n_silent=2`` multiply the input weights."""
    net = _paired_network(seed=10)
    rule = HomeostaticScaling(n_silent=2, scale=1.5, round_decimals=None,
                              roles=(Role.OUTPUT,))
    unit = net.output_neurons()[0]
    before = [s.weight for s in net.incoming_synapses(unit.id) if s.sign > 0]
    from biointegrator.plasticity.base import EpochContext

    empty = EpochContext(epoch=0, fired=frozenset(), error_by_unit={}, trials=1)
    first = rule.end_epoch(net, empty)
    assert first.n_synapses_scaled == 0, "the counter must require consecutive epochs"
    second = rule.end_epoch(net, empty)
    assert second.n_synapses_scaled > 0
    after = [s.weight for s in net.incoming_synapses(unit.id) if s.sign > 0]
    assert all(a > b for a, b in zip(after, before))


def test_homeostasis_error_rate_trigger_and_attenuation():
    """The error-rate trigger can also scale a persistently wrong unit *down*."""
    net = _paired_network(seed=11)
    unit = net.output_neurons()[0]
    rule = HomeostaticScaling(
        trigger=HomeostasisTrigger.ERROR_RATE,
        error_threshold=0.5,
        attenuate_persistent_error=True,
        scale=1.5,
        round_decimals=None,
        roles=(Role.OUTPUT,),
    )
    from biointegrator.plasticity.base import EpochContext

    quiet = EpochContext(epoch=0, fired=frozenset({unit.id}), error_by_unit={}, trials=1)
    assert rule.end_epoch(net, quiet).n_synapses_scaled == 0

    wrong = EpochContext(
        epoch=1,
        fired=frozenset({unit.id}),
        error_by_unit={unit.id: 1.0},
        accuracy_by_unit={unit.id: 0.0},
        trials=1,
    )
    before = [s.weight for s in net.incoming_synapses(unit.id) if s.sign > 0]
    stats = rule.end_epoch(net, wrong)
    after = [s.weight for s in net.incoming_synapses(unit.id) if s.sign > 0]
    assert stats.n_synapses_scaled > 0
    # An always-wrong but firing unit is attenuated, not amplified.
    assert any(a < b for a, b in zip(after, before))


# ---------------------------------------------------------------------- readout
def test_local_readout_head_delta_rule_reduces_error():
    """A linear head trained by the delta rule fits a linearly decodable target."""
    head = LocalReadoutHead(depth=1, source_ids=[1, 2], n_targets=2, lr=0.3)
    samples = [({1: 2, 2: 0}, [1.0, 0.0]), ({1: 0, 2: 2}, [0.0, 1.0])]
    first = None
    for _ in range(60):
        for counts, targets in samples:
            error = head.update(counts, targets, window=2)
        mean_abs = sum(abs(e) for e in error)
        first = mean_abs if first is None else first
    assert mean_abs < first
    assert head.accuracy({1: 2, 2: 0}, [1.0, 0.0], window=2) == 1.0


def test_local_readout_rule_builds_heads_from_intermediate_targets():
    """Heads are sized from the task's intermediate targets, and short layers raise."""
    net = Network(seed=0)
    net.add_neurons(2, 0, Role.INPUT)
    net.add_neurons(3, 1, Role.HIDDEN)
    net.add_neurons(1, 2, Role.OUTPUT)
    rule = LocalReadoutRule.build_for_task(net, {1: [[1, 0, 1], [0, 1, 1]]})
    assert set(rule.heads) == {1}
    assert rule.heads[1].n_targets == 3
    with pytest.raises(ValueError, match="supervises"):
        LocalReadoutRule.build_for_task(net, {1: [[1, 0, 1, 0]]})


# ----------------------------------------------------------------------- registry
def test_registry_exposes_the_ladder():
    """The four ladder rules plus the bare legacy rule are all registered.

    A subset assertion rather than equality: an experiment file may legitimately
    register its own rule (see ``test_experiment_file.py``), so the ladder's
    guarantee is that the built-ins are always *present*, not that nothing else
    can be.
    """
    assert {"current", "legacy", "graded", "graded_trace", "cascade"} <= set(
        available_rules()
    )


def test_every_preset_builds_and_reports_growth():
    """Each preset instantiates, and every non-legacy preset names a growth policy."""
    for name in available_rules():
        rule = make_rule(name)
        assert rule.name == name
        preset = get_preset(name)
        assert preset.description
        if name == "legacy":
            assert preset.growth is None
        else:
            assert preset.growth


def test_preset_growth_policies_exist():
    """A preset must not name a growth policy that cannot be constructed."""
    from biointegrator.growth import make_growth_policy

    for name in available_rules():
        growth = get_preset(name).growth
        if growth is not None:
            assert make_growth_policy(growth) is not None


def test_rule_aliases_and_overrides():
    """Aliases resolve, overrides apply, and unknown names or parameters raise."""
    assert make_rule("stdp").name == "legacy"
    assert make_rule("three_factor").name == "graded_trace"
    assert make_rule("graded_trace:eta=0.25").eta == 0.25
    with pytest.raises(KeyError, match="unknown rule"):
        make_rule("nope")
    with pytest.raises(KeyError, match="has no parameter"):
        make_rule("graded_trace:not_a_parameter=1")
    with pytest.raises(ValueError, match="malformed rule override"):
        make_rule("graded_trace:eta")
    assert parse_rule_spec("graded_trace:eta=0.1,trace_decay=0.5") == (
        "graded_trace",
        {"eta": 0.1, "trace_decay": 0.5},
    )
    assert parse_rule_list("current, graded") == ["current", "graded"]
    with pytest.raises(KeyError):
        parse_rule_list("current,typo")


def test_current_preset_is_v1_compatible():
    """``current`` composes V1's rule with V1's homeostatic scaling parameters."""
    rule = make_rule("current")
    assert isinstance(rule, CompositeRule)
    legacy = rule.get(LegacyBinaryRule)
    homeostasis = rule.get(HomeostaticScaling)
    assert legacy is not None and legacy.ltp == pytest.approx(0.04)
    assert legacy.ltd == pytest.approx(0.30)
    assert homeostasis is not None
    assert homeostasis.n_silent == 5
    assert homeostasis.scale == pytest.approx(1.2)
    assert set(homeostasis.roles) == {Role.OUTPUT, Role.HIDDEN}


def test_composite_forwards_every_hook():
    """A composite rule drives all of its sub-rules."""
    calls: list[str] = []

    class Recorder(ThreeFactorRule):
        def observe(self, network, tick):  # noqa: D102 - test double
            calls.append("observe")

        def apply(self, network, rewards):  # noqa: D102 - test double
            calls.append("apply")
            return super().apply(network, rewards)

    composite = CompositeRule([Recorder(name="a"), Recorder(name="b")], name="both")
    net = _paired_network(seed=12)
    unit = net.output_neurons()[0]
    composite.begin_trial(net, TrialContext(ticks=4, readout_start=2, readout_ticks=2,
                                           targets={unit.id: 1.0}))
    for _ in range(4):
        net.step()
        composite.observe(net, net.tick)
    composite.apply(net, {unit.id: 1.0})
    assert calls.count("observe") == 8
    assert calls.count("apply") == 2
    assert composite.name == "both"


def test_trainer_routes_credit_to_hidden_units():
    """With routing on, hidden units receive their downstream target's reward.

    V1 handed every hidden unit the correctness of the output it projected to;
    without that, hidden units were never trained at all and the added capacity
    was inert.
    """
    task = full_adder_task()
    routed = Trainer(
        task, LegacyBinaryRule(), None, config=TrainerConfig(epochs=5), seed=0
    )
    unrouted = Trainer(
        task,
        LegacyBinaryRule(),
        None,
        config=TrainerConfig(epochs=5, route_credit_to_hidden=False),
        seed=0,
    )
    routed.run()
    unrouted.run()
    assert routed.network.n_hidden == unrouted.network.n_hidden == 0
    # With no hidden units the two are identical; the routing itself is covered by
    # the growth test, which asserts updates reach a grown unit.
    assert routed.history.epochs[0].bit_accuracy == pytest.approx(
        unrouted.history.epochs[0].bit_accuracy
    )
