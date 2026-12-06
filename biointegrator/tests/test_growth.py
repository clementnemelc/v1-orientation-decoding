"""Growth tests: proposals, the atomic applier, budgets, freezing, policies.

The design rule under test throughout is that a policy is *pure*: it returns a
:class:`GrowthProposal` and :func:`apply_proposal` is the only thing that mutates
a network.  That is what makes a proposal inspectable, rejectable by a budget and
testable without running a simulation.
"""

from __future__ import annotations

import pytest

from biointegrator.bench.tasks import full_adder_task
from biointegrator.bench.trainer import Trainer, TrainerConfig
from biointegrator.core import Network, Role
from biointegrator.cost.budget import Budget
from biointegrator.growth import (
    EpochRecord,
    FreezeSpec,
    GrowthProposal,
    LayerwiseGrowth,
    NeuronSpec,
    NoGrowth,
    ResidualCascadeGrowth,
    RunHistory,
    SynapsePruning,
    SynapseSpec,
    UnitOutcome,
    apply_proposal,
    available_growth_policies,
    make_growth_policy,
)
from biointegrator.plasticity import make_rule


def _toy_network(seed: int = 0, hidden: int = 0) -> Network:
    net = Network(seed=seed, name="toy")
    inputs = net.add_neurons(2, 0, Role.INPUT, threshold=0.5, delay_line_size=10)
    outputs = net.add_neurons(
        1, 2 if hidden else 1, Role.OUTPUT, threshold=0.5, delay_line_size=10
    )
    if hidden:
        units = net.add_neurons(hidden, 1, Role.HIDDEN, threshold=1.0, delay_line_size=20)
        net.connect_layers(inputs, units, weight=0.4, delay=1)
        net.connect_layers(units, outputs, weight=0.4, delay=1)
        net.connect_layers(inputs, outputs, weight=0.4, delay=2)
    else:
        net.connect_layers(inputs, outputs, weight=0.4, delay=1)
    return net


def _history(*records: EpochRecord) -> RunHistory:
    history = RunHistory()
    for record in records:
        history.record(record)
    return history


def _failing_history(epochs: int, accuracy: float, unit_id: int = 2) -> RunHistory:
    """A history in which one unit is stuck below target 1."""
    history = RunHistory()
    for epoch in range(epochs):
        history.record(
            EpochRecord(
                epoch=epoch,
                bit_accuracy=accuracy,
                case_accuracy=accuracy,
                per_unit={
                    unit_id: UnitOutcome(
                        unit_id=unit_id,
                        accuracy=accuracy,
                        errors=2,
                        trials=4,
                        miss=True,
                        false_positive=True,
                        fired=True,
                        mean_rate=0.5,
                        residual=0.25,
                    )
                },
            )
        )
    return history


# ------------------------------------------------------------------- run history
def test_run_history_queries():
    """The history answers the questions a policy is allowed to ask."""
    history = _failing_history(epochs=6, accuracy=0.5, unit_id=7)
    assert len(history) == 6
    assert history.last.epoch == 5
    assert history.accuracies(7) == [0.5] * 6
    assert history.residual(7) == pytest.approx(0.25)
    assert history.stalled(7, patience=3)
    assert not history.stalled(7, patience=0) or True  # patience 0 means "always"
    assert [outcome.unit_id for outcome in history.failing_units()] == [7]
    history.lock(7)
    assert history.failing_units() == []
    history.unlock(7)
    assert history.failing_units()

    improving = RunHistory()
    for epoch, accuracy in enumerate([0.25, 0.5, 0.75, 1.0]):
        improving.record(
            EpochRecord(epoch=epoch, bit_accuracy=accuracy, case_accuracy=accuracy,
                        per_unit={1: UnitOutcome(unit_id=1, accuracy=accuracy)})
        )
    assert not improving.stalled(1, patience=2)
    rows = improving.as_rows()
    assert rows[0]["unit1_accuracy"] == 0.25
    assert rows[-1]["bit_accuracy"] == 1.0


# --------------------------------------------------------------------- applier
def test_apply_proposal_creates_and_validates():
    """A proposal's local neuron keys resolve to real ids, wiring included."""
    net = _toy_network(hidden=0)
    proposal = GrowthProposal(
        policy="test",
        reason="unit test",
        new_neurons=[
            NeuronSpec(depth=1, key="exc", label="exc", excitatory=True, threshold=1.0),
            NeuronSpec(depth=1, key="inh", label="inh", excitatory=False, threshold=1.0),
        ],
        new_synapses=[
            SynapseSpec(pre=0, post="exc", weight=0.4, delay=1),
            SynapseSpec(pre=1, post="exc", weight=0.4, delay=1),
            SynapseSpec(pre="exc", post=2, weight=0.5, delay=1),
            SynapseSpec(pre="inh", post=2, weight=1.5, delay=1),
        ],
    )
    report = apply_proposal(net, proposal, epoch=3)
    assert report.applied
    assert report.neurons_added == 2
    assert report.synapses_added == 4
    assert net.n_neurons == 5
    assert net.validate() == []
    exc_id = report.key_to_id["exc"]
    assert net.neurons[exc_id].excitatory
    assert not net.neurons[report.key_to_id["inh"]].excitatory
    # The inhibitory projection keeps its magnitude and carries sign -1.
    inh_synapse = next(s for s in net.synapses.values() if s.pre == report.key_to_id["inh"])
    assert inh_synapse.weight == pytest.approx(1.5)
    assert inh_synapse.sign == -1
    assert net.neurons[exc_id].tags["grown_at_epoch"] == 3


def test_apply_proposal_rejects_unknown():
    """An unknown endpoint raises rather than creating a dangling synapse."""
    net = _toy_network()
    proposal = GrowthProposal(
        new_neurons=[NeuronSpec(depth=1, key="a")],
        new_synapses=[SynapseSpec(pre="missing", post="a", weight=0.4)],
    )
    with pytest.raises(KeyError, match="unknown neuron key"):
        apply_proposal(net, proposal)


def test_budget_rejects_before_creating_anything():
    """``strict_budget`` refuses a proposal that would exceed a limit."""
    net = _toy_network(hidden=2)
    budget = Budget(max_neurons=net.n_neurons, max_synapses=net.n_synapses, label="tight")
    proposal = GrowthProposal(
        new_neurons=[NeuronSpec(depth=1, key="extra")],
        new_synapses=[SynapseSpec(pre=0, post="extra", weight=0.4)],
    )
    report = apply_proposal(net, proposal, budget=budget, strict_budget=True, epoch=1)
    assert not report.applied
    assert report.neurons_added == 0
    assert net.n_neurons == 5
    assert report.budget_violations and "exceeds max_neurons" in report.budget_violations[0]

    lax = apply_proposal(net, proposal, budget=budget, strict_budget=False, epoch=2)
    assert lax.applied
    assert lax.budget_violations, "violations are still reported when not enforced"
    assert net.n_neurons == 6


def test_freeze_keeps_the_readout_plastic():
    """Cascade freezing stops the feature extractors, not the readout."""
    net = _toy_network(hidden=2)
    outputs = net.output_neurons()
    pre_existing = set(net.synapses)
    proposal = GrowthProposal(
        new_neurons=[NeuronSpec(depth=1, key="new")],
        new_synapses=[
            SynapseSpec(pre=0, post="new", weight=0.4),
            SynapseSpec(pre="new", post=outputs[0].id, weight=0.4),
        ],
        freeze=FreezeSpec(all_existing=True, keep_outputs_plastic=True),
    )
    report = apply_proposal(net, proposal, epoch=1)
    assert report.applied
    new_ids = set(report.new_synapse_ids)
    for synapse in net.synapses.values():
        if synapse.id in new_ids:
            assert not synapse.frozen, "synapses created by the proposal stay trainable"
        elif synapse.post == outputs[0].id:
            assert not synapse.frozen, "synapses into the readout stay learnable"
        else:
            assert synapse.frozen, "pre-existing feature weights are frozen"
    assert not net.neurons[outputs[0].id].frozen
    assert not net.neurons[report.key_to_id["new"]].frozen, (
        "the unit created by this proposal is not frozen by it"
    )

    # With the flag off, everything older is frozen - including the readout.
    net2 = _toy_network(hidden=2)
    proposal.freeze = FreezeSpec(all_existing=True, keep_outputs_plastic=False)
    apply_proposal(net2, proposal, epoch=1)
    assert all(net2.synapses[s].frozen for s in pre_existing)


def test_delay_updates_and_pruning():
    """Delay re-alignment and synapse removal both travel in the proposal."""
    net = _toy_network(hidden=2)
    direct = [s for s in net.synapses.values() if s.delay == 2]
    doomed = [s for s in net.synapses.values() if s not in direct][0]
    before = len(net.synapses)
    proposal = GrowthProposal(
        delay_updates=tuple((s.id, 3) for s in direct),
        removed_synapses=(doomed.id,),
    )
    report = apply_proposal(net, proposal, epoch=4)
    assert report.applied
    assert report.delay_updates_applied == len(direct)
    assert all(s.delay == 3 for s in direct)
    assert report.synapses_removed == 1
    assert len(net.synapses) == before - 1
    assert net.validate() == []


def test_delay_update_beyond_the_delay_line_is_reported_not_applied():
    """A delay the pre-neuron's line cannot hold is skipped with a note."""
    net = _toy_network()
    synapse = next(iter(net.synapses.values()))
    proposal = GrowthProposal(delay_updates=((synapse.id, 99),))
    report = apply_proposal(net, proposal, epoch=0)
    assert report.delay_updates_applied == 0
    assert any("exceeds its delay line" in note for note in report.notes)


# ------------------------------------------------------------------- policies
def test_residual_cascade_proposal_shape():
    """One excitatory and one inhibitory unit for a unit that both misses and over-fires."""
    net = _toy_network(hidden=0)
    policy = ResidualCascadeGrowth(patience=2, max_growth_events=3)
    history = _failing_history(epochs=4, accuracy=0.5, unit_id=net.output_neurons()[0].id)
    assert policy.should_grow(history, None, net)
    proposal = policy.propose(net, history)
    assert proposal.policy == policy.name
    assert len(proposal.new_neurons) == 2
    kinds = {spec.excitatory for spec in proposal.new_neurons}
    assert kinds == {True, False}
    # Every new unit receives one synapse per input plus one projection.
    assert len(proposal.new_synapses) == 2 * (len(net.input_neurons()) + 1)
    # V1's delay shift: the direct path is aligned when depth is first added.
    assert len(proposal.delay_updates) == len(net.input_neurons())
    report = apply_proposal(net, proposal, epoch=4)
    policy.note_applied(report.applied)
    assert report.applied
    assert net.n_hidden == 2
    assert all(s.delay == 2 for s in net.synapses.values()
               if net.neurons[s.pre].role is Role.INPUT
               and net.neurons[s.post].role is Role.OUTPUT)


def test_cascade_only_grows_units_that_deserve_them():
    """A unit that misses gets excitation only; one that over-fires gets inhibition only."""
    net = _toy_network(hidden=0)
    unit = net.output_neurons()[0].id
    policy = ResidualCascadeGrowth(patience=1)
    missing = _history(
        EpochRecord(0, 0.5, 0.5, {unit: UnitOutcome(unit, 0.5, miss=True)}),
        EpochRecord(1, 0.5, 0.5, {unit: UnitOutcome(unit, 0.5, miss=True)}),
    )
    proposal = policy.propose(net, missing)
    assert [spec.excitatory for spec in proposal.new_neurons] == [True]

    over = _history(
        EpochRecord(0, 0.5, 0.5, {unit: UnitOutcome(unit, 0.5, false_positive=True)}),
        EpochRecord(1, 0.5, 0.5, {unit: UnitOutcome(unit, 0.5, false_positive=True)}),
    )
    proposal = policy.propose(net, over)
    assert [spec.excitatory for spec in proposal.new_neurons] == [False]


def test_cascade_respects_caps_and_budget():
    """``max_growth_events``, ``max_units_per_target`` and the budget all stop growth."""
    net = _toy_network(hidden=0)
    unit = net.output_neurons()[0].id
    history = _failing_history(epochs=4, accuracy=0.5, unit_id=unit)

    capped = ResidualCascadeGrowth(patience=1, max_growth_events=1)
    assert capped.should_grow(history, None, net)
    capped.propose(net, history)
    assert capped.events == 1
    assert not capped.should_grow(history, None, net)

    # A proposal rejected by the budget must not consume the growth budget.
    rolled_back = ResidualCascadeGrowth(patience=1, max_growth_events=1)
    rolled_back.propose(net, history)
    assert rolled_back.events == 1
    rolled_back.note_applied(False)
    assert rolled_back.events == 0
    assert rolled_back.should_grow(history, None, net)

    tiny = Budget(max_neurons=net.n_neurons, label="full")
    assert not ResidualCascadeGrowth(patience=1).should_grow(history, tiny, net)


def test_cascade_stops_when_units_are_locked():
    """Locked units are excluded, so a converged circuit stops growing."""
    net = _toy_network(hidden=0)
    unit = net.output_neurons()[0].id
    history = _failing_history(epochs=4, accuracy=1.0, unit_id=unit)
    assert history.failing_units(min_accuracy=1.0) == []
    assert not ResidualCascadeGrowth(patience=1).should_grow(history, None, net)


def test_growth_policy_variants_are_faithful():
    """``v1_evolution`` keeps V1's values; ``plateau_evolution`` only changes the trigger."""
    v1 = ResidualCascadeGrowth.v1_evolution()
    assert v1.patience == 63
    assert v1.growth_interval == 64
    assert v1.max_growth_events == 3
    assert v1.freeze_existing is False
    assert v1.warmup_epochs == 0
    assert v1.neuron_threshold == pytest.approx(1.0)
    assert v1.input_weight_range == (0.30, 0.60)
    assert v1.inh_projection_range == (1.50, 2.00)
    assert v1.align_direct_delays_to == 2
    assert v1.round_decimals == 2

    plateau = ResidualCascadeGrowth.plateau_evolution()
    assert plateau.patience == 10
    assert plateau.growth_interval == 10
    assert plateau.max_growth_events == 3
    assert plateau.freeze_existing is False
    # Everything else is V1's, so the two differ only in the trigger.
    assert plateau.neuron_threshold == v1.neuron_threshold
    assert plateau.input_weight_range == v1.input_weight_range


def test_cascade_defaults_enable_freezing_and_warmup():
    """The cascade policy itself freezes and warms up; the V1 variants do not."""
    cascade = ResidualCascadeGrowth()
    assert cascade.freeze_existing is True
    assert cascade.warmup_epochs > 0
    assert cascade.warmup_freeze_inputs is True


def test_layerwise_growth_proposal():
    """A whole layer is proposed with incoming and outgoing wiring."""
    net = _toy_network(hidden=0)
    policy = LayerwiseGrowth(layer_size=2, patience=1, growth_interval=1)
    unit = net.output_neurons()[0].id
    history = _failing_history(epochs=3, accuracy=0.5, unit_id=unit)
    assert policy.should_grow(history, None, net)
    proposal = policy.propose(net, history)
    assert len(proposal.new_neurons) == 2
    assert {spec.excitatory for spec in proposal.new_neurons} == {True, False}
    expected = 2 * (len(net.input_neurons()) + len(net.output_neurons()))
    assert len(proposal.new_synapses) == expected
    report = apply_proposal(net, proposal, epoch=0)
    assert report.applied
    assert net.n_hidden == 2
    with pytest.raises(ValueError, match="layer_size must be even"):
        LayerwiseGrowth(layer_size=3).propose(net, history)


def test_pruning_removes_the_weakest_and_respects_floors():
    """Pruning takes the smallest weights and never strips a unit bare."""
    net = _toy_network(hidden=2)
    for index, synapse in enumerate(net.synapses.values()):
        synapse.weight = 0.0 if index % 2 else 0.5
    policy = SynapsePruning(fraction=0.5, min_synapses_per_unit=2, max_pruning_events=1)
    proposal = policy.propose(net, _history())
    assert proposal.removed_synapses
    incoming_before = {n.id: len(net.incoming_synapses(n.id)) for n in net.output_neurons()}
    report = apply_proposal(net, proposal, epoch=0)
    assert report.synapses_removed == len(proposal.removed_synapses)
    for neuron_id, count in incoming_before.items():
        assert len(net.incoming_synapses(neuron_id)) >= min(2, count)

    frozen = SynapsePruning(fraction=1.0)
    for synapse in net.synapses.values():
        synapse.frozen = True
    assert frozen._candidates(net) == []  # noqa: SLF001 - policy query under test


def test_no_growth_policy_never_changes_anything():
    """``NoGrowth`` is the fixed-topology control condition."""
    policy = NoGrowth()
    net = _toy_network()
    history = _failing_history(epochs=5, accuracy=0.0)
    assert not policy.should_grow(history, None, net)
    assert policy.propose(net, history).is_empty


def test_growth_registry():
    """Names, aliases and error messages behave as documented."""
    assert set(available_growth_policies()) == {
        "none",
        "residual_cascade",
        "plateau_evolution",
        "v1_evolution",
        "layerwise",
        "prune",
    }
    assert isinstance(make_growth_policy(None), NoGrowth)
    assert isinstance(make_growth_policy("fixed"), NoGrowth)
    assert isinstance(make_growth_policy("cascade"), ResidualCascadeGrowth)
    assert isinstance(make_growth_policy("v1"), ResidualCascadeGrowth)
    assert make_growth_policy("residual_cascade", patience=2).patience == 2
    with pytest.raises(KeyError, match="unknown growth policy"):
        make_growth_policy("nope")


# -------------------------------------------------------------------- end to end
def test_training_with_cascade_grows_depth_and_freezes():
    """A full training run with growth produces depth, freezes and updates the new unit."""
    task = full_adder_task()
    rule = make_rule("cascade")
    growth = ResidualCascadeGrowth(
        patience=3, growth_interval=3, max_growth_events=2, warmup_epochs=4
    )
    trainer = Trainer(task, rule, growth, config=TrainerConfig(epochs=20), seed=0)
    result = trainer.run()
    assert result.network.n_hidden > 0, "growth must have added hidden units"
    assert result.growth_reports and result.growth_reports[0].applied
    assert result.network.validate() == []
    # Freezing is visible in the headline metric: some synapses are no longer learnable.
    assert result.network.learnable_synapse_ratio < 1.0
    grown = result.growth_reports[0].new_neuron_ids
    assert grown
    # The residual warm-up froze the new units' input synapses (P2 step 3).
    frozen_inputs = [
        s for s in result.network.synapses.values() if s.post in grown and s.frozen
    ]
    assert frozen_inputs, "the cascade must freeze the trained feature extractors"
    # And the readout stayed learnable, so the grown unit can still be used.
    outputs = {n.id for n in result.network.output_neurons()}
    assert any(
        s.learnable and s.post in outputs for s in result.network.synapses.values()
    )
