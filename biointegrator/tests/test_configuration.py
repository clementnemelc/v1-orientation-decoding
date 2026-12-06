"""Configuration-surface tests.

Everything in this repository is tuned through dataclass parameters, but a
parameter that is not reachable without editing source code does not count: the
spec's acceptance criterion is that an experiment is *configured*, never coded.
These tests therefore check the whole chain - command line or call site, through
the runner, into the object that actually behaves differently - and they check
that a typo fails loudly rather than silently falling back to a default.

The reception-schedule tests are the sharpest of the set: ``phase_order`` decides
whether an inhibitory event is integrated in the tick it is delivered or one tick
later, which is the mechanism the published full-adder solution depends on, so a
knob that silently ignored its value would invalidate a whole column of results.
"""

from __future__ import annotations

import pytest

from biointegrator.bench.run import _parse_range, build_parser
from biointegrator.bench.tasks import ReadoutMode, logic_task, run_trial
from biointegrator.bench.trainer import Trainer, TrainerConfig, build_default_network
from biointegrator.core import Network, PhaseOrder, Role, SimParams
from biointegrator.growth import (
    LayerwiseGrowth,
    ResidualCascadeGrowth,
    SynapsePruning,
    make_growth_policy,
    parse_growth_spec,
)
from biointegrator.plasticity import (
    HomeostaticScaling,
    LegacyBinaryRule,
    ThreeFactorRule,
    TraceMode,
    make_rule,
)


def _toy_task():
    """A 2-input OR with four patterns: cheap and linearly separable."""
    return logic_task("or2", 2, lambda bits: int(bits[0] or bits[1]), ticks=6,
                      readout_ticks=2)


# ------------------------------------------------------------ reception schedule
def test_phase_order_is_part_of_the_training_configuration():
    """``phase_order`` reaches ``SimParams``, which is what the engine reads."""
    for order in ("INHIB_FIRST", "EXC_FIRST", "SIMULTANEOUS"):
        network = build_default_network(
            _toy_task(), seed=0, config=TrainerConfig(phase_order=order)
        )
        assert network.params.phase_order == order
        assert PhaseOrder(network.params.phase_order) is PhaseOrder(order)


def test_phase_order_changes_what_a_trial_scores():
    """The reception schedule is behaviourally load-bearing, not cosmetic.

    The circuit is chosen so that excitation and inhibition coincide: an
    excitatory and an inhibitory unit driven by the same input, both projecting
    onto one target.  With two waves the inhibition is read one tick before the
    excitation and leaves a residual negative potential; in a single wave the two
    cancel exactly.  The readout must therefore differ.
    """
    def build(order: str) -> Network:
        net = Network(params=SimParams(ticks_per_trial=6, phase_order=order), seed=0)
        source = net.add_neuron(0, Role.INPUT, threshold=0.5, delay_line_size=8)
        exc = net.add_neuron(1, Role.HIDDEN, threshold=0.5, delay_line_size=8)
        inh = net.add_neuron(
            1, Role.HIDDEN, threshold=0.5, excitatory=False, delay_line_size=8
        )
        target = net.add_neuron(2, Role.OUTPUT, threshold=0.5, delay_line_size=8)
        net.connect(source, exc, 1.0, delay=1)
        net.connect(source, inh, 1.0, delay=1)
        net.connect(exc, target, 0.6, delay=1)
        net.connect(inh, target, 0.6, delay=1, sign=-1)
        return net

    two_wave = build("INHIB_FIRST")
    one_wave = build("SIMULTANEOUS")
    two_wave.inject([1])
    one_wave.inject([1])
    for _ in range(5):
        two_wave.step()
        one_wave.step()
    assert two_wave.neurons_at_depth(2)[0].state.v != one_wave.neurons_at_depth(2)[0].state.v


def test_trainer_uses_the_configured_phase_order():
    """A training run built with ``SIMULTANEOUS`` really simulates that way."""
    trainer = Trainer(
        _toy_task(),
        LegacyBinaryRule(),
        None,
        config=TrainerConfig(epochs=1, phase_order="SIMULTANEOUS"),
        seed=0,
    )
    assert trainer.network.params.phase_order == PhaseOrder.SIMULTANEOUS.value
    trainer.run()
    assert trainer.network.params.phase_order == PhaseOrder.SIMULTANEOUS.value


def test_unknown_phase_order_or_readout_mode_fails_immediately():
    """A typo must raise at configuration time, not silently pick a default."""
    with pytest.raises(ValueError):
        TrainerConfig(phase_order="INHIBIT_FIRST")  # misspelled
    with pytest.raises(ValueError):
        TrainerConfig(readout_mode="anytime")
    assert TrainerConfig(phase_order="inhib_first").phase_order == "INHIB_FIRST"
    assert TrainerConfig(readout_mode="rate").readout_mode is ReadoutMode.RATE


def test_readout_mode_is_configurable_and_recorded():
    """The decision convention is selectable and reported in the evaluation."""
    task = _toy_task()
    for mode in (ReadoutMode.ANY_TICK, ReadoutMode.WINDOW, ReadoutMode.RATE):
        trainer = Trainer(
            task, LegacyBinaryRule(), None,
            config=TrainerConfig(epochs=1, readout_mode=mode), seed=0,
        )
        result = trainer.run()
        assert result.evaluation.readout_mode == mode.value
        assert result.evaluation.patterns[0].readouts[0].readout_ticks == 2


# ---------------------------------------------------------------- credit routing
def test_credit_routing_is_configurable():
    """``credit_hops`` and the routing switch both change what the rule is told.

    Recorded directly on the trial context: with routing on, a hidden unit inherits
    its downstream target's target value; with routing off, only output units carry
    supervised information at all.
    """
    task = _toy_task()
    template = Network(seed=0)
    template.add_neurons(2, 0, Role.INPUT)
    template.add_neurons(2, 1, Role.HIDDEN)
    template.add_neurons(1, 2, Role.OUTPUT)

    for hops, routed in ((0, True), (1, True), (2, True), (1, False)):
        trainer = Trainer(
            task, LegacyBinaryRule(), None,
            config=TrainerConfig(epochs=1, credit_hops=hops, route_credit_to_hidden=routed),
            seed=0,
        )
        context = trainer._trial_context(0, 0)  # noqa: SLF001 - the contract under test
        output_ids = {neuron.id for neuron in trainer.network.output_neurons()}
        hidden_ids = {neuron.id for neuron in trainer.network.neurons_in_role(Role.HIDDEN)}
        assert output_ids <= set(context.targets)
        if routed and hops > 0 and hidden_ids:
            assert hidden_ids & set(context.targets), "hidden units must receive targets"
        else:
            assert not (hidden_ids & set(context.targets))


# ------------------------------------------------------------ growth policy knobs
def test_growth_policy_accepts_inline_parameters():
    """``--growth name:key=value`` configures the policy, including the V1 preset."""
    policy = make_growth_policy("residual_cascade:patience=5,warmup_epochs=0")
    assert isinstance(policy, ResidualCascadeGrowth)
    assert policy.patience == 5
    assert policy.warmup_epochs == 0

    plateau = make_growth_policy("plateau_evolution:growth_interval=20")
    assert plateau.growth_interval == 20

    frozen = make_growth_policy("residual_cascade:freeze_existing=false")
    assert frozen.freeze_existing is False

    layerwise = make_growth_policy("layerwise:layer_size=4,threshold_inh=0.9")
    assert isinstance(layerwise, LayerwiseGrowth)
    assert layerwise.layer_size == 4 and layerwise.threshold_inh == pytest.approx(0.9)

    explicit = make_growth_policy("residual_cascade:patience=5", patience=9)
    assert explicit.patience == 9, "explicit keyword arguments win over inline ones"


def test_growth_spec_parsing_and_errors():
    """The shared ``name:key=value`` syntax parses, and typos raise."""
    assert parse_growth_spec("cascade") == ("cascade", {})
    assert parse_growth_spec("cascade:patience=3") == ("cascade", {"patience": 3})
    assert parse_growth_spec("cascade:freeze_existing=true")[1] == {"freeze_existing": True}
    # Semicolons and commas are both accepted as the parameter separator, matching
    # the rule-spec syntax.
    assert parse_growth_spec("cascade:patience=3;warmup_epochs=2")[1] == {
        "patience": 3,
        "warmup_epochs": 2,
    }
    semicolons = make_growth_policy("residual_cascade:patience=3;warmup_epochs=2")
    assert semicolons.patience == 3 and semicolons.warmup_epochs == 2
    with pytest.raises(ValueError, match="malformed growth override"):
        parse_growth_spec("cascade:patience")
    with pytest.raises(ValueError, match="empty growth specification"):
        parse_growth_spec("  ")
    with pytest.raises(TypeError, match="invalid option"):
        make_growth_policy("residual_cascade:no_such_parameter=1")
    with pytest.raises(KeyError, match="unknown growth policy"):
        make_growth_policy("no_such_policy")


def test_pruning_parameters_are_configurable():
    """Pruning is configurable through the same channel."""
    policy = make_growth_policy("prune:criterion=contribution,fraction=0.25,min_weight=0.05")
    assert isinstance(policy, SynapsePruning)
    assert policy.criterion == "contribution"
    assert policy.fraction == pytest.approx(0.25)
    assert policy.min_weight == pytest.approx(0.05)


# ------------------------------------------------------------- rule knobs (detail)
def test_rule_parameters_are_configurable_including_composites():
    """Rule parameters, enum-like fields included, are settable from configuration."""
    rule = make_rule("graded_trace:eta=0.3,trace_decay=0.5,trace_mode=binary_trial,"
                     "use_baseline=false,soft_bound=false,excitatory_only=false")
    assert isinstance(rule, ThreeFactorRule)
    assert rule.eta == pytest.approx(0.3)
    assert rule.trace_decay == pytest.approx(0.5)
    assert rule.trace_mode is TraceMode.BINARY_TRIAL
    assert rule.use_baseline is False
    assert rule.soft_bound is False
    assert rule.excitatory_only is False

    # A composite preset forwards each override to the sub-rule that declares it.
    composite = make_rule("current:ltp=0.05,ltd=0.2,scale=1.5,n_silent=3")
    legacy = composite.get(LegacyBinaryRule)
    homeostasis = composite.get(HomeostaticScaling)
    assert legacy is not None and legacy.ltp == pytest.approx(0.05)
    assert legacy.ltd == pytest.approx(0.2)
    assert homeostasis is not None
    assert homeostasis.scale == pytest.approx(1.5)
    assert homeostasis.n_silent == 3

    # The V1 rule's soft bounds and weight quantisation are adjustable too.
    legacy_only = make_rule("legacy:ltp=0.1,w_max=2.0,round_decimals=4")
    assert legacy_only.w_max == pytest.approx(2.0)
    assert legacy_only.round_decimals == 4


def test_rule_parameter_typo_lists_public_parameters_only():
    """The error names the real parameters and does not leak private fields."""
    with pytest.raises(KeyError) as excinfo:
        make_rule("graded_trace:etaa=0.1")
    message = str(excinfo.value)
    assert "'eta'" in message
    # Exact quoted names, so that a public name merely *containing* a private one
    # (``use_baseline`` vs ``_baseline``) does not produce a false alarm.
    assert "'_window_counts'" not in message
    assert "'_baseline'" not in message
    assert "'_pre_trace'" not in message
    assert "'name'" in message, "the public parameters are still listed"


# ----------------------------------------------------------------------- CLI
def test_multi_parameter_overrides_survive_the_rule_list_separator():
    """A comma is both the list separator and a natural parameter separator.

    ``--rules "graded_trace:eta=0.1,trace_decay=0.8,cascade"`` has to mean two
    rules, not a rule named ``trace_decay=0.8``; the semicolon form is the
    unambiguous spelling and both have to work.
    """
    from biointegrator.plasticity import parse_rule_list, parse_rule_spec

    specs = parse_rule_list("graded_trace:eta=0.1,trace_decay=0.8,cascade")
    assert specs == ["graded_trace:eta=0.1,trace_decay=0.8", "cascade"]
    rule = make_rule(specs[0])
    assert rule.eta == pytest.approx(0.1)
    assert rule.trace_decay == pytest.approx(0.8)

    # The semicolon spelling is equivalent; the two differ in *text* (which is what
    # the result row records verbatim) but not in meaning, so compare meanings.
    semicolon = parse_rule_list("graded_trace:eta=0.1;trace_decay=0.8,cascade")
    assert [parse_rule_spec(item) for item in semicolon] == [
        parse_rule_spec(item) for item in specs
    ]
    assert [make_rule(item).name for item in semicolon] == ["graded_trace", "cascade"]
    composed = make_rule("current:ltp=0.05;ltd=0.2;scale=1.5")
    assert composed.get(LegacyBinaryRule).ltd == pytest.approx(0.2)
    assert composed.get(HomeostaticScaling).scale == pytest.approx(1.5)
    assert parse_rule_list("current,graded") == ["current", "graded"]


def test_cli_exposes_the_detail_knobs():
    """Every knob above is reachable from the command line."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "--phase-order", "EXC_FIRST",
            "--readout-mode", "rate",
            "--credit-hops", "0",
            "--no-credit-routing",
            "--target-accuracy", "0.9",
            "--check-every", "5",
            "--direct-delay", "2",
            "--local-readout-lr", "0.2",
            "--eta-local", "0.05",
            "--no-early-stop",
            "--no-lock",
            "--input-weight-range", "0.1,0.5",
            "--output-weight-range", "0.2,0.7",
            "--growth", "residual_cascade:patience=5,warmup_epochs=0",
        ]
    )
    assert args.phase_order == "EXC_FIRST"
    assert args.readout_mode == "rate"
    assert args.credit_hops == 0
    assert args.no_credit_routing is True
    assert args.target_accuracy == pytest.approx(0.9)
    assert args.check_every == 5
    assert args.direct_delay == 2
    assert args.local_readout_lr == pytest.approx(0.2)
    assert args.eta_local == pytest.approx(0.05)
    assert args.no_early_stop is True and args.no_lock is True
    assert _parse_range(args.input_weight_range) == (0.1, 0.5)
    assert _parse_range(args.output_weight_range) == (0.2, 0.7)

    defaults = parser.parse_args([])
    assert defaults.phase_order == "INHIB_FIRST"
    assert defaults.readout_mode == "any_tick"
    assert defaults.credit_hops is None
    assert _parse_range(defaults.input_weight_range) is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--phase-order", "NOT_AN_ORDER"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--readout-mode", "sometimes"])


def test_range_parser_rejects_bad_input():
    """A malformed range is a configuration error, not a silent no-op."""
    with pytest.raises(SystemExit, match="expected a range"):
        _parse_range("0.5")
    with pytest.raises(SystemExit, match="must be numbers"):
        _parse_range("low,high")
    with pytest.raises(SystemExit, match="below the low bound"):
        _parse_range("0.8,0.2")


def test_readout_ticks_override_is_wired_into_the_reported_window():
    """The readout window the rule sees is the window the results report."""
    task = _toy_task()
    trainer = Trainer(
        task, LegacyBinaryRule(), None,
        config=TrainerConfig(epochs=1, ticks=5, readout_ticks=1), seed=0,
    )
    result = trainer.run()
    assert result.evaluation.patterns[0].readouts[0].readout_ticks == 1
    assert result.evaluation.patterns[0].trial_ticks == 5
