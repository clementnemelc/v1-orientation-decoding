"""Tests for the cost layer: budgets, cost estimation and chip mapping.

Every expectation here is hand-computed from the small networks built in the
helpers below, so a failure points at the module rather than at a magic
constant.  The chip specifications used in the mapping tests are clearly
labelled fixtures, never hardware claims.
"""

from __future__ import annotations

import pytest

from biointegrator.core import Network, Role, SimParams
from biointegrator.cost import (
    DEFAULT_BUDGETS,
    UNVERIFIED_CHIP_FIELDS,
    Budget,
    BudgetReport,
    ChipSpec,
    CostEstimator,
    CostReport,
    MappingReport,
    check_budget,
    check_network_budget,
    default_estimator,
    estimate_with_budget,
    mapping_feasible,
    mapping_report,
    synaptic_events,
)
from biointegrator.cost import estimator as estimator_module
from biointegrator.cost import mapping as mapping_module
from biointegrator.structure.graph import DiGraph

# ---------------------------------------------------------------------- helpers


def _build_three_four_two(*, delay: int = 1) -> Network:
    """Return a 3-4-2 feed-forward network (9 neurons, 20 synapses)."""
    net = Network(SimParams(), seed=1)
    inputs = net.add_neurons(3, 0, Role.INPUT, label_prefix="In")
    hidden = net.add_neurons(4, 1, Role.HIDDEN, label_prefix="Hid")
    outputs = net.add_neurons(2, 2, Role.OUTPUT, label_prefix="Out")
    net.connect_layers(inputs, hidden, weight=0.5, delay=delay)
    net.connect_layers(hidden, outputs, weight=0.5, delay=delay)
    return net


def _build_two_synapse_network() -> Network:
    """Return a network with exactly two synapses targeting one output.

    Synapse 0: neuron 0 -> neuron 2 with ``|w| = 0.25``.
    Synapse 1: neuron 1 -> neuron 2 with ``|w| = 0.75``.
    """
    net = Network(SimParams(), seed=7)
    first = net.add_neuron(0, Role.INPUT)
    second = net.add_neuron(0, Role.INPUT)
    output = net.add_neuron(1, Role.OUTPUT)
    net.connect(first, output, 0.25, delay=1)
    net.connect(second, output, 0.75, delay=1)
    return net


def _build_recording_chain() -> Network:
    """Return a 3-neuron chain that records spikes.

    With the default threshold, injecting ``1.0`` makes the input fire on tick
    1, the hidden neuron on tick 2 and the output neuron on tick 3, so a
    4-tick window (``ticks_per_trial=4``) holds exactly one inference.
    """
    net = Network(SimParams(record_spikes=True, ticks_per_trial=4), seed=3)
    source = net.add_neuron(0, Role.INPUT)
    hidden = net.add_neuron(1, Role.HIDDEN)
    output = net.add_neuron(2, Role.OUTPUT)
    net.connect(source, hidden, 1.0, delay=1)
    net.connect(hidden, output, 1.0, delay=1)
    net.inject([1.0])
    for _ in range(4):
        net.step()
    return net


def _chip(**overrides: object) -> ChipSpec:
    """Return a clearly-labelled chip fixture (not a real device)."""
    params: dict[str, object] = {
        "neurons_per_core": 4,
        "synapses_per_core": 100,
        "fan_in_limit": 16,
        "routing_delay_per_hop": 1,
        "source": "unit-test fixture; not a real device and not a hardware claim",
        "name": "fixture",
    }
    params.update(overrides)
    return ChipSpec(**params)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- Budget


def test_budget_rejects_negative_and_fractional_limits() -> None:
    with pytest.raises(ValueError):
        Budget(max_neurons=-1)
    with pytest.raises(ValueError):
        Budget(max_latency_ticks=-0.5)
    with pytest.raises(ValueError):
        Budget(max_synapses=1.5)
    with pytest.raises(ValueError):
        Budget(max_fan_in=True)


def test_budget_accepts_integral_floats_and_zero() -> None:
    budget = Budget(max_neurons=10.0, max_synapses=0)
    assert budget.max_neurons == 10
    assert isinstance(budget.max_neurons, int)
    assert budget.max_synapses == 0


def test_budget_dict_round_trip_and_unknown_keys() -> None:
    budget = Budget(
        max_neurons=64,
        max_synapses=1024,
        max_fan_in=16,
        max_fan_out=16,
        max_delay=4,
        max_latency_ticks=16,
        label="tiny",
    )
    restored = Budget.from_dict(budget.to_dict())
    assert restored == budget
    assert restored.label == "tiny"
    tolerant = Budget.from_dict({"max_neurons": 5, "not_a_field": 1})
    assert tolerant.max_neurons == 5
    assert tolerant.is_unbounded is False


def test_budget_merge_takes_elementwise_minimum() -> None:
    tight = Budget(max_neurons=10, max_delay=2, label="tight")
    loose = Budget(max_neurons=100, max_synapses=500, max_delay=7, label="loose")
    merged = tight.merge(loose)
    assert merged.max_neurons == 10
    assert merged.max_synapses == 500
    assert merged.max_delay == 2
    assert merged.max_fan_in is None
    assert merged.label == "tight+loose"
    assert tight.merge(tight).label == "tight"


def test_unbounded_budget_never_violated_and_describes_itself() -> None:
    budget = Budget(label="free")
    assert budget.is_unbounded
    assert budget.describe() == "Budget 'free': no limits (unbounded)"
    assert check_budget(budget, neurons=10**9, synapses=10**9, max_fan_in=999) == []


def test_budget_describe_lists_set_and_unset_limits() -> None:
    text = Budget(max_neurons=10, max_delay=3, label="study").describe()
    assert text.startswith("Budget 'study': ")
    assert "max_neurons=10" in text
    assert "max_delay=3" in text
    assert "unbounded: max_synapses" in text


# ------------------------------------------------------------------ check_budget


def test_check_budget_reports_exact_string_per_limit_type() -> None:
    budget = Budget(
        max_neurons=10,
        max_synapses=20,
        max_fan_in=3,
        max_fan_out=4,
        max_delay=2,
        max_latency_ticks=5,
    )
    violations = check_budget(
        budget,
        neurons=11,
        synapses=21,
        max_fan_in=5,
        max_fan_out=6,
        max_delay=3,
        critical_path_ticks=7,
        layer_count=3,
    )
    assert violations == [
        "neurons 11 exceeds max_neurons 10",
        "synapses 21 exceeds max_synapses 20",
        "fan-in 5 exceeds max_fan_in 3",
        "fan-out 6 exceeds max_fan_out 4",
        "delay 3 exceeds max_delay 2",
        "latency 7 exceeds max_latency_ticks 5",
    ]


def test_check_budget_equal_to_limit_is_ok() -> None:
    budget = Budget(max_neurons=10, max_latency_ticks=5)
    report_ok = check_budget(budget, neurons=10, critical_path_ticks=5)
    assert report_ok == []


def test_check_budget_skips_unmeasured_quantities() -> None:
    budget = Budget(max_neurons=10, max_synapses=1)
    assert check_budget(budget, neurons=11) == ["neurons 11 exceeds max_neurons 10"]
    assert check_budget(budget) == []


def test_check_budget_rejects_negative_measurement() -> None:
    with pytest.raises(ValueError):
        check_budget(Budget(max_neurons=10), neurons=-1)
    with pytest.raises(ValueError):
        check_budget(Budget(max_neurons=10), neurons=1, layer_count=-1)


def test_budget_report_ok_and_to_dict() -> None:
    budget = Budget(max_neurons=1)
    report = BudgetReport(
        budget=budget,
        violations=["neurons 9 exceeds max_neurons 1"],
        checked={"neurons": 9.0},
    )
    assert report.ok is False
    assert report.n_violations == 1
    data = report.to_dict()
    assert data["ok"] is False
    assert data["n_violations"] == 1
    assert data["budget"]["max_neurons"] == 1
    assert data["checked"] == {"neurons": 9.0}
    empty = BudgetReport(budget=budget)
    assert empty.ok is True and empty.n_violations == 0


# ---------------------------------------------------------- check_network_budget


def test_check_network_budget_detects_fan_in_violation() -> None:
    net = _build_three_four_two()
    report = check_network_budget(Budget(max_fan_in=2, label="fanin"), net)
    assert report.violations == ["fan-in 4 exceeds max_fan_in 2"]
    assert report.ok is False
    assert report.checked["neurons"] == 9
    assert report.checked["synapses"] == 20
    assert report.checked["max_fan_in"] == 4
    assert report.checked["max_fan_out"] == 4
    assert report.checked["max_delay"] == 1
    assert report.checked["critical_path_ticks"] == 2
    assert report.checked["layers"] == 3


def test_check_network_budget_ok_for_roomy_budget() -> None:
    net = _build_three_four_two()
    report = check_network_budget(DEFAULT_BUDGETS["tiny"], net)
    assert report.ok
    assert report.violations == []


def test_check_network_budget_uses_supplied_latency() -> None:
    net = _build_three_four_two()
    budget = Budget(max_latency_ticks=1)
    measured = check_network_budget(budget, net)
    assert measured.violations == ["latency 2 exceeds max_latency_ticks 1"]
    overridden = check_network_budget(budget, net, critical_path_ticks=10)
    assert overridden.violations == ["latency 10 exceeds max_latency_ticks 1"]
    assert overridden.checked["critical_path_ticks"] == 10.0


def test_default_budgets_are_labelled_project_limits() -> None:
    assert set(DEFAULT_BUDGETS) == {"tiny", "research"}
    for name, budget in DEFAULT_BUDGETS.items():
        assert isinstance(budget, Budget)
        assert budget.label == name
        assert budget.is_unbounded is False


# ------------------------------------------------------ CostEstimator: network


def test_estimate_network_counts_and_latency() -> None:
    net = _build_three_four_two()
    report = default_estimator().estimate_network(net)
    assert report.neurons == 9
    assert report.synapses == 20
    assert report.layers == 3
    assert report.hidden_neurons == 4
    assert report.max_fan_in == 4
    assert report.max_fan_out == 4
    assert report.critical_path_ticks == 2  # one delay-1 hop + one delay-1 hop
    assert report.learnable_synapses == 20
    assert report.learnable_synapse_ratio == pytest.approx(1.0)
    assert report.mapping_feasible is None
    assert report.violations == []


def test_estimate_network_critical_path_sums_delays() -> None:
    net = Network(SimParams(), seed=5)
    first = net.add_neuron(0, Role.INPUT)
    second = net.add_neuron(1, Role.HIDDEN)
    third = net.add_neuron(2, Role.OUTPUT)
    net.connect(first, second, 0.5, delay=3)
    net.connect(second, third, 0.5, delay=2)
    report = default_estimator().estimate_network(net)
    assert report.critical_path_ticks == 5
    assert report.max_fan_in == 1
    assert report.max_fan_out == 1


def test_estimate_network_keeps_max_delay_of_parallel_synapses() -> None:
    net = Network(SimParams(), seed=5)
    first = net.add_neuron(0, Role.INPUT)
    second = net.add_neuron(1, Role.HIDDEN)
    third = net.add_neuron(2, Role.OUTPUT)
    net.connect(first, second, 0.5, delay=1)
    net.connect(first, second, 0.5, delay=4, allow_duplicate=True)
    net.connect(second, third, 0.5, delay=2)
    report = default_estimator().estimate_network(net)
    assert report.synapses == 3
    assert report.max_fan_out == 2
    assert report.critical_path_ticks == 6  # max(1, 4) + 2


def test_estimate_network_fallback_spike_counts_excludes_inputs() -> None:
    net = _build_three_four_two()
    report = default_estimator().estimate_network(net)
    # Fallback: one spike per neuron, divided by one inference presentation;
    # the 3 input neurons are stimuli and do not count.
    assert report.spikes_per_inference == pytest.approx(6.0)
    assert any("assumed 1.0 spike per neuron" in note for note in report.notes)


def test_estimate_network_with_explicit_spike_counts() -> None:
    net = _build_two_synapse_network()
    report = default_estimator().estimate_network(net, spike_counts={0: 4.0, 1: 2.0})
    assert report.spikes_per_inference == pytest.approx(0.0)  # output emitted none
    assert report.energy_proxy == pytest.approx(2.5)


def test_estimate_network_applies_budget_violations() -> None:
    net = _build_three_four_two()
    report = default_estimator().estimate_network(net, budget=Budget(max_neurons=8))
    assert report.violations == ["neurons 9 exceeds max_neurons 8"]
    assert report.mapping_feasible is None
    assert any("budget 'default' checked: 1 violation(s)" in note for note in report.notes)


def test_estimate_network_honours_critical_path_override() -> None:
    net = _build_three_four_two()
    report = default_estimator().estimate_network(net, critical_path_ticks=4.2)
    assert report.critical_path_ticks == 5  # rounded up, never optimistic


# ------------------------------------------------------- energy proxy (formula)


def test_energy_proxy_weights_dependent_formula() -> None:
    net = _build_two_synapse_network()
    estimator = CostEstimator(weights_dependent=True)
    report = estimator.estimate_network(net, spike_counts={0: 4.0, 1: 2.0})
    # Hand-computed: 4 * |0.25| + 2 * |0.75| = 1.0 + 1.5 = 2.5
    assert report.energy_proxy == pytest.approx(2.5)
    assert any(
        "pre_spike_count[pre] * |weight|" in note and "not a measured energy" in note
        for note in report.notes
    )


def test_energy_proxy_event_count_formula() -> None:
    net = _build_two_synapse_network()
    estimator = CostEstimator(weights_dependent=False)
    report = estimator.estimate_network(net, spike_counts={0: 4.0, 1: 2.0})
    # Hand-computed: 4 + 2 = 6 synaptic events, no weight dependence.
    assert report.energy_proxy == pytest.approx(6.0)
    assert any("total synaptic events" in note for note in report.notes)


def test_energy_proxy_treats_unknown_pre_ids_as_zero() -> None:
    net = _build_two_synapse_network()
    report = default_estimator().estimate_network(net, spike_counts={})
    assert report.energy_proxy == pytest.approx(0.0)


def test_synaptic_events_counts_duplicated_pre_ids() -> None:
    counts = {0: 4.0, 1: 2.0}
    assert synaptic_events([0, 1], counts) == pytest.approx(6.0)
    assert synaptic_events([0, 0, 1], counts) == pytest.approx(10.0)
    assert synaptic_events([], counts) == 0.0
    assert synaptic_events([99], counts) == 0.0


def test_e_per_synaptic_op_requires_citation() -> None:
    with pytest.raises(ValueError):
        CostEstimator(e_per_synaptic_op=1e-12)
    with pytest.raises(ValueError):
        CostEstimator(e_per_synaptic_op=1e-12, energy_source="")
    with pytest.raises(ValueError):
        CostEstimator(e_per_synaptic_op=1e-12, energy_source="   ")


def test_e_per_synaptic_op_with_source_scales_and_is_recorded() -> None:
    source = "Example et al. (2024), Table 2: energy per synaptic operation"
    estimator = CostEstimator(e_per_synaptic_op=1e-12, energy_source=source)
    net = _build_two_synapse_network()
    report = estimator.estimate_network(net, spike_counts={0: 4.0, 1: 2.0})
    assert report.energy_proxy == pytest.approx(2.5e-12)
    assert any(source in note for note in report.notes)


def test_estimator_rejects_invalid_construction() -> None:
    with pytest.raises(ValueError):
        CostEstimator(ticks_per_inference=0)
    with pytest.raises(ValueError):
        CostEstimator(e_per_synaptic_op=-1.0, energy_source="somewhere")


def test_default_estimator_documents_the_proxy_caveat() -> None:
    estimator = default_estimator()
    assert estimator.ticks_per_inference is None
    assert estimator.e_per_synaptic_op is None
    assert estimator.energy_source is None
    assert estimator.weights_dependent is True
    assert (
        "dimensionless proxy for comparison between architectures, not a measured energy"
        in (estimator_module.__doc__ or "")
    )


# -------------------------------------------------- CostEstimator: spike history


def test_estimate_from_spike_history() -> None:
    net = _build_recording_chain()
    estimator = CostEstimator(ticks_per_inference=4)
    report = estimator.estimate_from_spike_history(net)
    assert report.critical_path_ticks == 2
    # Each of the three neurons fired once over the 4-tick window, which is one
    # inference presentation; input spikes do not count as computation.
    assert report.spikes_per_inference == pytest.approx(2.0)
    # Two synapses, each with one pre-synaptic spike of |w| = 1.0.
    assert report.energy_proxy == pytest.approx(2.0)


def test_spikes_per_inference_divides_by_presentation_count() -> None:
    net = _build_recording_chain()
    estimator = CostEstimator(ticks_per_inference=2)
    report = estimator.estimate_from_spike_history(net)
    # 4 recorded ticks / 2 ticks per inference = 2 presentations.
    assert report.spikes_per_inference == pytest.approx(1.0)


def test_estimate_from_spike_history_accepts_explicit_history() -> None:
    net = _build_recording_chain()
    estimator = CostEstimator(ticks_per_inference=4)
    doubled = [dict(snapshot) for snapshot in net.spike_history for _ in range(2)]
    report = estimator.estimate_from_spike_history(net, doubled)
    # Twice the spikes: two events per synapse, and 8 ticks = 2 presentations.
    assert report.energy_proxy == pytest.approx(4.0)
    assert report.spikes_per_inference == pytest.approx(2.0)


def test_estimate_from_spike_history_without_recording_falls_back() -> None:
    net = _build_three_four_two()
    assert net.spike_history == []
    report = default_estimator().estimate_from_spike_history(net)
    assert any("spike history is empty" in note for note in report.notes)
    assert any("assumed 1.0 spike per neuron" in note for note in report.notes)
    assert report.spikes_per_inference == pytest.approx(6.0)


# ---------------------------------------------------------- CostEstimator: graph


def test_estimate_graph_matches_network_estimate() -> None:
    net = _build_three_four_two()
    from_graph = default_estimator().estimate_graph(net.to_graph())
    from_network = default_estimator().estimate_network(net)
    for field_name in (
        "neurons",
        "synapses",
        "layers",
        "hidden_neurons",
        "max_fan_in",
        "max_fan_out",
        "critical_path_ticks",
        "spikes_per_inference",
        "energy_proxy",
        "learnable_synapses",
    ):
        assert getattr(from_graph, field_name) == getattr(from_network, field_name)
    assert any("DiGraph" in note for note in from_graph.notes)


def test_estimate_graph_without_depth_attributes_is_one_layer() -> None:
    graph = DiGraph(name="flat")
    graph.add_edge(0, 1, delay=2.0, weight=0.5, learnable=True)
    graph.add_edge(1, 2, delay=2.0, weight=0.25, learnable=False)
    report = default_estimator().estimate_graph(graph, spike_counts={0: 1.0, 1: 1.0})
    assert report.layers == 1
    assert report.neurons == 3
    assert report.synapses == 2
    assert report.learnable_synapses == 1
    assert report.critical_path_ticks == 4
    assert report.energy_proxy == pytest.approx(1.0 * 0.5 + 1.0 * 0.25)
    assert any("single layer" in note for note in report.notes)


# ------------------------------------------------------------- CostReport shape


def test_cost_report_dict_and_row_round_trip() -> None:
    net = _build_three_four_two()
    report = default_estimator().estimate_network(
        net, spike_counts={0: 2.0}, budget=Budget(max_neurons=100)
    )
    assert CostReport.from_dict(report.to_dict()) == report
    row = report.as_row()
    assert all(
        isinstance(value, (int, float, str, bool)) or value is None
        for value in row.values()
    )
    assert row["violations"] == "; ".join(report.violations)
    assert CostReport.from_dict(row) == report


def test_cost_report_empty_network_ratio_is_zero() -> None:
    empty = Network(SimParams(), seed=0)
    report = default_estimator().estimate_network(empty)
    assert report.neurons == 0
    assert report.synapses == 0
    assert report.layers == 0
    assert report.learnable_synapse_ratio == 0.0
    assert report.energy_proxy == 0.0


# --------------------------------------------------------------- estimate_with_budget


def test_estimate_with_budget_fills_violations_from_budget_check() -> None:
    net = _build_three_four_two()
    budget = Budget(max_synapses=10, label="study")
    report = estimate_with_budget(budget, net)
    expected = check_network_budget(
        budget, net, critical_path_ticks=report.critical_path_ticks
    )
    assert report.violations == expected.violations == [
        "synapses 20 exceeds max_synapses 10"
    ]
    assert report.mapping_feasible is None
    assert any("budget 'study' checked: 1 violation(s)" in note for note in report.notes)


def test_estimate_with_budget_clean_case() -> None:
    net = _build_three_four_two()
    report = estimate_with_budget(Budget(max_neurons=100), net, spike_counts={0: 2.0})
    assert report.violations == []
    # Neuron 0 is an input with 4 outgoing synapses of |w| = 0.5.
    assert report.energy_proxy == pytest.approx(2.0 * 4 * 0.5)


# -------------------------------------------------------------------- ChipSpec


def test_chip_spec_rejects_empty_source() -> None:
    with pytest.raises(ValueError):
        _chip(source="")
    with pytest.raises(ValueError):
        _chip(source="   \t")
    with pytest.raises(ValueError):
        ChipSpec(
            neurons_per_core=1,
            synapses_per_core=1,
            fan_in_limit=1,
            routing_delay_per_hop=1,
            source="",
        )


def test_chip_spec_validates_positivity() -> None:
    with pytest.raises(ValueError):
        _chip(neurons_per_core=0)
    with pytest.raises(ValueError):
        _chip(synapses_per_core=-5)
    with pytest.raises(ValueError):
        _chip(routing_delay_per_hop=0)
    with pytest.raises(ValueError):
        _chip(cores=0)
    assert _chip().cores is None


def test_chip_spec_dict_round_trip() -> None:
    chip = _chip(cores=8, fan_out_limit=9, max_delay_ticks=6, notes="Table 1 of nothing")
    restored = ChipSpec.from_dict(chip.to_dict())
    assert restored == chip
    with pytest.raises(ValueError):
        ChipSpec.from_dict({"neurons_per_core": 1, "synapses_per_core": 1, "fan_in_limit": 1})


def test_no_unverified_chip_spec_is_shipped() -> None:
    # The spec forbids inventing hardware numbers: no built-in Darwin3 (or any
    # other) specification may exist until its numbers are citable.
    assert not hasattr(mapping_module, "darwin3_spec")
    assert UNVERIFIED_CHIP_FIELDS == (
        "neurons_per_core",
        "synapses_per_core",
        "fan_in_limit",
        "routing_delay_per_hop",
        "source",
    )


# ------------------------------------------------------------------ MappingReport


def test_mapping_report_cores_and_latency_hand_computed() -> None:
    net = _build_three_four_two()
    report = mapping_report(net, _chip(), compare_latency=False)
    # ceil(9 neurons / 4) = 3 cores; ceil(20 synapses / 100) = 1 core.
    assert report.cores_required == 3
    assert report.neurons_per_core == pytest.approx(9 / 3)
    assert report.synapses_per_core == pytest.approx(20 / 3)
    # 3 layers * 1 hop per layer * 1 tick per hop.
    assert report.routing_latency_ticks == 3
    assert report.fits_cores is True
    assert report.violations == []


def test_mapping_report_synapse_capacity_can_dominate() -> None:
    net = _build_three_four_two()
    report = mapping_report(
        net, _chip(neurons_per_core=100, synapses_per_core=6), compare_latency=False
    )
    # ceil(9 / 100) = 1 but ceil(20 / 6) = 4 cores.
    assert report.cores_required == 4
    assert report.neurons_per_core == pytest.approx(9 / 4)
    assert report.synapses_per_core == pytest.approx(5.0)


def test_mapping_report_routing_latency_exactness() -> None:
    net = _build_three_four_two()
    report = mapping_report(
        net, _chip(routing_delay_per_hop=5), hops_per_layers=2, compare_latency=False
    )
    assert report.routing_latency_ticks == 3 * 2 * 5
    assert any("routing_latency_ticks" in note for note in report.notes)


def test_mapping_report_detects_fan_in_violation() -> None:
    net = _build_three_four_two()
    report = mapping_report(net, _chip(fan_in_limit=2), compare_latency=False)
    assert report.violations == ["max fan-in 4 exceeds chip fan_in_limit 2"]
    assert mapping_feasible(net, _chip(fan_in_limit=2), compare_latency=False) is False


def test_mapping_report_detects_fan_out_and_delay_violations() -> None:
    net = Network(SimParams(), seed=5)
    first = net.add_neuron(0, Role.INPUT)
    second = net.add_neuron(1, Role.HIDDEN)
    third = net.add_neuron(2, Role.OUTPUT)
    net.connect(first, second, 0.5, delay=3)
    net.connect(first, third, 0.5, delay=1)
    # Neuron 0 fans out to two neurons and the first synapse needs 3 ticks.
    delay_breach = mapping_report(
        net, _chip(fan_out_limit=2, max_delay_ticks=2), compare_latency=False
    )
    assert delay_breach.violations == [
        "max synapse delay 3 exceeds chip max_delay_ticks 2"
    ]
    fan_out_breach = mapping_report(
        net, _chip(fan_out_limit=1, max_delay_ticks=3), compare_latency=False
    )
    assert fan_out_breach.violations == [
        "max fan-out 2 exceeds chip fan_out_limit 1"
    ]
    within_limits = mapping_report(
        net, _chip(fan_out_limit=2, max_delay_ticks=3), compare_latency=False
    )
    assert within_limits.violations == []


def test_mapping_report_latency_comparison_is_optional() -> None:
    net = _build_three_four_two()
    compared = mapping_report(net, _chip())
    assert compared.violations == [
        "routing latency 3 ticks exceeds the network critical path 2 ticks"
    ]
    skipped = mapping_report(net, _chip(), compare_latency=False)
    assert skipped.violations == []
    assert mapping_feasible(net, _chip()) is False
    assert mapping_feasible(net, _chip(), compare_latency=False) is True


def test_mapping_report_core_count_limit() -> None:
    net = _build_three_four_two()
    report = mapping_report(net, _chip(cores=2), compare_latency=False)
    assert report.cores_required == 3
    assert report.fits_cores is False
    assert report.violations == []  # capacity is reported through fits_cores
    assert mapping_feasible(net, _chip(cores=2), compare_latency=False) is False
    fits = mapping_report(net, _chip(cores=3), compare_latency=False)
    assert fits.fits_cores is True


def test_mapping_report_accepts_graph_view() -> None:
    net = _build_three_four_two()
    from_graph = mapping_report(net.to_graph(), _chip(), compare_latency=False)
    from_network = mapping_report(net, _chip(), compare_latency=False)
    assert from_graph.to_dict() == from_network.to_dict()


def test_mapping_report_rejects_bad_arguments() -> None:
    net = _build_three_four_two()
    with pytest.raises(TypeError):
        mapping_report(object(), _chip())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mapping_report(net, _chip(), hops_per_layers=-1)


def test_mapping_report_dict_row_and_round_trip() -> None:
    net = _build_three_four_two()
    report = mapping_report(net, _chip(cores=8, fan_out_limit=3), compare_latency=False)
    assert MappingReport.from_dict(report.to_dict()) == report
    row = report.as_row()
    assert row["chip_source"] == report.chip.source
    assert "cores_required" in row
    assert all(
        isinstance(value, (int, float, str, bool)) or value is None
        for value in row.values()
    )
    assert MappingReport.from_dict(report.to_dict()).violations == report.violations


def test_mapping_report_notes_carry_the_citation_and_the_caveat() -> None:
    net = _build_three_four_two()
    report = mapping_report(net, _chip(notes="hand-written fixture"), compare_latency=False)
    joined = " ".join(report.notes)
    assert report.chip.source in joined
    assert "multi-core placement" in joined
    assert "only per-core capacity was checked" in joined


def test_empty_network_maps_to_one_core() -> None:
    empty = Network(SimParams(), seed=0)
    report = mapping_report(empty, _chip(), compare_latency=False)
    assert report.cores_required == 1
    assert report.routing_latency_ticks == 0
    assert report.neurons_per_core == 0.0
    assert report.violations == []
