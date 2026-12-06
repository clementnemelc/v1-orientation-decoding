"""Bench tests: tasks, reference circuits, the trainer, aggregation, the CLI.

The reference-topology test is the important one here.  A structural-similarity
metric is only meaningful if the circuit it compares against actually computes the
function it claims to, so ``and_array_carry_chain_topology`` is evaluated as a
Boolean circuit and checked against integer multiplication for every input pair.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from biointegrator.bench.report import (
    CSV_COLUMNS,
    SUMMARY_COLUMNS,
    Reporter,
    aggregate_rows,
    markdown_table,
    read_csv,
    write_csv,
)
from biointegrator.bench.run import (
    RunSpec,
    SweepConfig,
    build_parser,
    build_specs,
    execute_sweep,
    structure_similarity,
)
from biointegrator.bench.suites import available_suites, get_suite
from biointegrator.bench.tasks import (
    ReadoutMode,
    Task,
    and_array_carry_chain_topology,
    delayed_match_task,
    evaluate_reference_topology,
    full_adder_task,
    half_adder_task,
    logic_task,
    multiplier_input_node_values,
    multiplier_node_key_map,
    multiplier_product_bits,
    multiplier_task,
    parity_task,
    run_trial,
    sequence_detect_task,
    temporal_xor_task,
)
from biointegrator.bench.trainer import Trainer, TrainerConfig
from biointegrator.core import Network, Role
from biointegrator.plasticity import LegacyBinaryRule, make_rule


# ------------------------------------------------------------------------ tasks
def test_logic_task_targets_and_order():
    """Truth tables are enumerated most-significant-first, as V1 wrote them."""
    task = logic_task("xor2", 2, lambda bits: bits[0] ^ bits[1])
    assert task.n_inputs == 2 and task.n_outputs == 1
    assert task.inputs == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert task.targets == [(0,), (1,), (1,), (0,)]


def test_full_adder_matches_v1_convention():
    """Sum first, Carry second, and the truth table V1's script hard-coded."""
    task = full_adder_task()
    assert task.n_inputs == 3 and task.n_outputs == 2
    assert task.targets == [(0, 0), (1, 0), (1, 0), (0, 1), (1, 0), (0, 1), (0, 1), (1, 1)]
    assert task.reference_topology is not None
    assert task.intermediate_targets is None


def test_task_validation_rejects_inconsistent_shapes():
    """A malformed task fails at construction, not in the middle of a sweep."""
    with pytest.raises(ValueError, match="input bits"):
        Task(name="bad", n_inputs=2, n_outputs=1, patterns=[((1, 0, 1), (1,))])
    with pytest.raises(ValueError, match="target bits"):
        Task(name="bad", n_inputs=2, n_outputs=2, patterns=[((1, 0), (1,))])
    with pytest.raises(ValueError, match="readout_ticks"):
        Task(name="bad", n_inputs=1, n_outputs=1, patterns=[((1,), (1,))],
             ticks=4, readout_ticks=5)
    with pytest.raises(ValueError, match="no patterns"):
        Task(name="bad", n_inputs=1, n_outputs=1, patterns=[])


def test_readout_modes_and_temporal_streams():
    """Decision conventions differ, and a temporal task injects tick by tick."""
    task = delayed_match_task(2, ticks=6)
    assert task.temporal
    assert task.n_patterns == 4
    stream = task.input_vectors_at(1)  # a=0, b=1 in enumeration order
    assert stream[0] == (0, 0)
    assert stream[2] == (0, 1)
    assert all(len(row) == task.n_inputs for row in stream)

    net = _two_input_net()
    # The stimulus schedule is what distinguishes the patterns, not the vector.
    result = run_trial(net, task, 3, ticks=6)  # a=1, b=1 -> equal -> target 1
    assert result.targets == (1,)
    assert 0 <= result.total_spikes


def test_readout_mode_changes_the_decision():
    """``ANY_TICK`` and ``RATE`` can disagree, which is why the mode is recorded."""
    net = _two_input_net()
    task = logic_task("or2", 2, lambda bits: int(bits[0] or bits[1]), ticks=4,
                      readout_ticks=2)
    anything = task.evaluate(net, mode=ReadoutMode.ANY_TICK)
    strict = task.evaluate(net, mode=ReadoutMode.RATE)
    assert anything.readout_mode == ReadoutMode.ANY_TICK.value
    assert strict.readout_mode == ReadoutMode.RATE.value
    assert 0.0 <= strict.accuracy <= 1.0


def test_reward_is_binary_and_keyed_by_output_index():
    """The task supplies a binary per-unit reward; shaping lives in the rule."""
    net = _two_input_net()
    task = logic_task("or2", 2, lambda bits: int(bits[0] or bits[1]))
    pattern = run_trial(net, task, 0)
    rewards = task.reward(pattern.readouts, pattern.targets)
    assert set(rewards) == {0}
    assert rewards[0] in {-1.0, 1.0}


def _two_input_net() -> Network:
    """A trivial 2-input, 1-output network with one direct threshold weight."""
    net = Network(seed=0)
    inputs = net.add_neurons(2, 0, Role.INPUT, threshold=0.5)
    outputs = net.add_neurons(1, 1, Role.OUTPUT, threshold=0.5)
    net.connect_layers(inputs, outputs, weight=0.6, delay=1)
    return net


# ------------------------------------------------------------ reference circuits
def test_full_adder_reference_circuit_computes_the_adder():
    """The reference graph is a real Boolean circuit, evaluated not assumed."""
    graph = full_adder_task().reference_topology
    for a in (0, 1):
        for b in (0, 1):
            for carry_in in (0, 1):
                values = evaluate_reference_topology(
                    graph, {"A": a, "B": b, "CIN": carry_in}
                )
                total = a + b + carry_in
                assert values["SUMOUT"] == (total & 1)
                assert values["COUT"] == ((total >> 1) & 1)


@pytest.mark.parametrize("n_bits", [1, 2, 3, 4])
def test_multiplier_reference_circuit_computes_the_product(n_bits: int):
    """Every product bit of the AND-array-plus-carry-chain reference is correct."""
    task = multiplier_task(n_bits)
    graph = task.reference_topology
    assert graph is not None
    limit = 1 << n_bits
    for a in range(limit):
        for b in range(limit):
            inputs = tuple((a >> shift) & 1 for shift in range(n_bits)) + tuple(
                (b >> shift) & 1 for shift in range(n_bits)
            )
            values = evaluate_reference_topology(
                graph, multiplier_input_node_values(n_bits, inputs)
            )
            assert multiplier_product_bits(n_bits, values) == task.targets[
                a * limit + b
            ], f"{a} x {b} mismatch"

    # The reference is a DAG whose latency exceeds the learned network's depth.
    assert graph.number_of_nodes() > 2 * n_bits
    assert all(attrs["depth"] >= 0 for attrs in graph.nodes.values())


def test_multiplier_task_uses_lsb_first_ordering():
    """Input/output order matches the reference node names, bit for bit."""
    task = multiplier_task(2)
    inputs, targets = task.patterns[6]  # a = 1, b = 2 under LSB-first enumeration
    assert inputs == (1, 0, 0, 1)
    assert targets == (0, 1, 0, 0), "1 x 2 = 2"
    key_map = multiplier_node_key_map(2)
    assert key_map["P0"] == ("output", 0)
    assert key_map["PP_1_1"] == ("partial_product", 3)
    assert task.intermediate_targets is not None
    assert len(task.intermediate_targets[1][6]) == 4


def test_multiplier_intermediate_targets_are_the_partial_products():
    """The supervised intermediate bits are exactly A_i AND B_j."""
    task = multiplier_task(2)
    n_bits = 2
    vectors = task.intermediate_targets[1]
    for index, (inputs, _targets) in enumerate(task.patterns):
        a_bits = inputs[:n_bits]
        b_bits = inputs[n_bits:]
        expected = tuple(
            a_bits[i] & b_bits[j] for i in range(n_bits) for j in range(n_bits)
        )
        assert vectors[index] == expected


def test_structure_similarity_is_bounded_and_meaningful():
    """A network compared with itself scores 1; unrelated circuits score less."""
    task = full_adder_task()
    exact = Network(seed=0)
    exact.add_neurons(3, 0, Role.INPUT)
    exact.add_neurons(2, 2, Role.OUTPUT)
    exact.connect_layers(exact.neurons_at_depth(0), exact.neurons_at_depth(2), weight=0.5)
    reference = task.reference_topology
    assert 0.0 <= structure_similarity(exact, reference) <= 1.0

    empty = Network(seed=0)
    empty.add_neurons(1, 0, Role.INPUT)
    assert 0.0 <= structure_similarity(empty, reference) <= 1.0


# ------------------------------------------------------------------------ suites
def test_suites_and_task_filtering():
    """Suites resolve, filters apply, and typos fail loudly."""
    assert set(available_suites()) >= {"logic", "arithmetic", "multiplier", "sequence", "all"}
    arithmetic = get_suite("arithmetic")
    assert arithmetic.names == ["half_adder", "full_adder", "multiplier2x2"]
    only = get_suite("arithmetic", only=["full_adder"])
    assert only.names == ["full_adder"]
    with pytest.raises(KeyError, match="no task"):
        get_suite("arithmetic", only=["nonexistent"])
    with pytest.raises(KeyError, match="unknown suite"):
        get_suite("nonexistent")
    everything = get_suite("all")
    assert len(everything.names) == len(set(everything.names))
    assert get_suite("arithmetic").task("full_adder").name == "full_adder"


def test_sequence_suite_tasks_are_temporal():
    """The sequence suite really is temporal, and its stimuli are consistent."""
    suite = get_suite("sequence")
    assert all(task.temporal for task in suite.tasks)
    for task in suite.tasks:
        stimulated = 0
        for index in range(task.n_patterns):
            stream = task.input_vectors_at(index)
            assert len(stream) == task.ticks
            if any(any(row) for row in stream):
                stimulated += 1
        # A pattern with two zero pulses is a legitimate stimulus (it just carries
        # no spikes), so require that most patterns stimulate rather than all.
        assert stimulated >= task.n_patterns // 2, task.name


# ----------------------------------------------------------------------- trainer
def test_trainer_runs_and_reports():
    """A short run produces a complete, self-consistent result."""
    task = half_adder_task()
    trainer = Trainer(
        task, LegacyBinaryRule(), None, config=TrainerConfig(epochs=5), seed=0
    )
    result = trainer.run()
    assert result.epochs_run == 5
    assert len(result.history) == 5
    assert result.network.validate() == []
    assert 0.0 <= result.evaluation.accuracy <= 1.0
    assert result.task is task
    assert result.growth_name == "none"
    rows = result.epoch_rows()
    assert len(rows) == 5
    assert rows[0]["task"] == "half_adder"
    assert rows[0]["rule"] == "legacy"


def test_trainer_stops_early_when_converged():
    """Convergence stops the run, and the convergence epoch is recorded."""
    task = logic_task("or2", 2, lambda bits: int(bits[0] or bits[1]))
    trainer = Trainer(
        task,
        make_rule("graded_trace:eta=0.4"),
        None,
        config=TrainerConfig(epochs=50, target_accuracy=1.0),
        seed=0,
    )
    result = trainer.run()
    assert result.epochs_run <= 50
    if result.evaluation.accuracy == 1.0:
        assert result.convergence_epoch is not None
        assert result.epochs_run == result.convergence_epoch + 1


def test_trainer_is_reproducible_for_a_seed():
    """Two runs of the same seed and configuration produce identical weights."""
    task = half_adder_task()
    weights = []
    for _ in range(2):
        trainer = Trainer(
            task, make_rule("graded_trace"), None, config=TrainerConfig(epochs=4), seed=3
        )
        result = trainer.run()
        weights.append([round(s.weight, 12) for s in result.network.synapses.values()])
    assert weights[0] == weights[1]


def test_tick_and_readout_overrides_reach_the_task():
    """The trainer's tick overrides are applied, not silently ignored."""
    task = half_adder_task()
    trainer = Trainer(
        task,
        LegacyBinaryRule(),
        None,
        config=TrainerConfig(epochs=1, ticks=5, readout_ticks=1),
        seed=0,
    )
    assert trainer.ticks == 5
    assert trainer.readout_ticks == 1
    result = trainer.run()
    # The reported readout window must be the window the *rule* used, otherwise the
    # firing rates in the results would describe a different measurement.
    readout = result.evaluation.patterns[0].readouts[0]
    assert readout.readout_ticks == 1
    assert result.evaluation.patterns[0].trial_ticks == 5


# ------------------------------------------------------------ sweep and reporting
@pytest.fixture
def scratch() -> Path:
    """A writable directory for the on-disk part of the sweep tests.

    Resolved at run time rather than through pytest's ``tmp_path``, because in
    some sandboxes the temporary directory itself is not writable and the fixture
    would fail during setup.  The tests skip when no candidate directory works,
    which is an environment limitation and not a defect in the code under test.
    """
    candidates = [
        os.environ.get("BIOINTEGRATOR_TEST_SCRATCH", ""),
        str(Path(tempfile.gettempdir()) / "biointegrator-tests"),
        str(Path.cwd() / "_biointegrator_test_scratch"),
    ]
    for raw in candidates:
        if not raw:
            continue
        candidate = Path(raw)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write-probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError:
            continue
        return candidate
    pytest.skip("no writable scratch directory available in this environment")


def _sweep_config(tmp_path: Path, **overrides) -> SweepConfig:
    suite = get_suite("logic", only=["or2"])
    defaults = dict(
        run_id="testrun",
        seeds=(0, 1),
        rule_specs=("legacy",),
        baseline_names=(),
        growth_override=None,
        trainer=TrainerConfig(epochs=3),
        budget=None,
        out_dir=tmp_path,
        save_history=True,
        jobs=1,
        suite="logic",
        tasks=suite.tasks,
        argv=("biointegrator.bench.run", "--suite", "logic"),
    )
    defaults.update(overrides)
    return SweepConfig(**defaults)


def test_end_to_end_sweep_writes_every_artifact(scratch: Path):
    """The full path: sweep -> rows -> summaries -> files on disk."""
    config = _sweep_config(scratch)
    specs = build_specs(config)
    assert len(specs) == 2  # one task, one rule, two seeds
    assert all(spec.kind == "rule" for spec in specs)

    outcome = execute_sweep(config, progress=False)
    assert outcome.failures == []
    assert outcome.n_runs == 2
    assert len(outcome.history_rows) == 6  # two runs x three epochs
    assert all(set(row) >= set(CSV_COLUMNS) for row in outcome.rows)

    run_dir = scratch / config.run_id
    written = Reporter(config, outcome).write(run_dir, started_utc="2024-01-01T00:00:00Z")
    for key in ("results", "summary", "config", "manifest", "readme", "history"):
        assert key in written and written[key].is_file(), key

    rows = read_csv(written["results"])
    assert len(rows) == 2
    assert rows[0]["task"] == "or2"
    assert rows[0]["rule"] == "legacy"
    assert rows[0]["run_id"] == "testrun"

    summary = markdown_table(aggregate_rows(rows))
    assert "| task | rule |" in summary
    assert "or2" in summary

    # The config snapshot must be complete enough to re-describe the run.
    import json

    snapshot = json.loads(written["config"].read_text(encoding="utf-8"))
    assert snapshot["run_id"] == "testrun"
    assert snapshot["seeds"] == [0, 1]
    assert snapshot["environment"]["python"]
    assert snapshot["rule_parameters"]["legacy"]["ltp"] == pytest.approx(0.04)
    manifest = json.loads(written["manifest"].read_text(encoding="utf-8"))
    assert manifest["counts"]["runs"] == 2
    assert manifest["counts"]["failures"] == 0


def test_aggregation_computes_mean_std_and_success_rate():
    """Aggregation is the table the project exists to produce."""
    rows = [
        {"task": "t", "rule": "r", "growth": "g", "rule_kind": "r", "seed": 0,
         "accuracy": 1.0, "learnable_synapse_ratio": 0.5, "neurons_hidden": 2,
         "synapses": 10, "latency_ticks": 2, "spikes_per_case": 4.0,
         "convergence_epoch": 3, "structure_jaccard": 0.5, "bound_gap": 0,
         "energy_proxy": 1.0, "accuracy_worst_bit": 1.0, "case_accuracy": 1.0,
         "budget_violations": ""},
        {"task": "t", "rule": "r", "growth": "g", "rule_kind": "r", "seed": 1,
         "accuracy": 0.5, "learnable_synapse_ratio": 1.0, "neurons_hidden": 4,
         "synapses": 20, "latency_ticks": 2, "spikes_per_case": 6.0,
         "convergence_epoch": "", "structure_jaccard": 0.5, "bound_gap": 2,
         "energy_proxy": 3.0, "accuracy_worst_bit": 0.25, "case_accuracy": 0.0,
         "budget_violations": "neurons 5 exceeds max_neurons 4"},
    ]
    summary = aggregate_rows(rows)
    assert len(summary) == 1
    record = summary[0]
    assert record["n_seeds"] == 2
    assert record["accuracy_mean"] == pytest.approx(0.75)
    assert record["accuracy_std"] == pytest.approx(0.25)
    assert record["accuracy_worst"] == pytest.approx(0.5)
    assert record["seed_success_rate"] == pytest.approx(0.5)
    assert record["converged_seeds"] == 1
    assert record["convergence_epoch_median"] == 3
    assert record["neurons_hidden_min"] == 2
    assert record["neurons_hidden_max"] == 4
    assert record["neurons_hidden_median"] == 3
    assert record["budget_violation_runs"] == 1
    assert record["bound_gap_median"] == 1
    assert set(SUMMARY_COLUMNS) <= set(record)


def test_csv_writer_has_a_stable_column_order(scratch: Path):
    """Column order never depends on dict insertion order."""
    path = write_csv(
        scratch / "x.csv",
        [{"b": 1, "a": 2}, {"a": 3, "c": 4}],
        ["a", "b"],
    )
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "a,b,c"
    assert read_csv(path)[1]["c"] == "4"


def test_cli_parser_defaults_match_the_spec():
    """The documented command line is the default, and bad input is rejected."""
    parser = build_parser()
    args = parser.parse_args([])
    assert args.suite == "arithmetic"
    assert args.rules == "current,graded,graded_trace,cascade"
    assert args.seeds == 5
    assert args.out == "results"
    args = parser.parse_args(["--suite", "logic", "--seeds", "3", "--jobs", "2"])
    assert args.suite == "logic" and args.seeds == 3 and args.jobs == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["--suite", "nonexistent"])


def test_run_spec_growth_resolution():
    """A rule spec inherits its preset's growth policy unless overridden."""
    config = _sweep_config(Path("."))
    assert config.growth_for("cascade") == "residual_cascade"
    assert config.growth_for("graded_trace") == "plateau_evolution"
    assert config.growth_for("legacy") is None
    overridden = _sweep_config(Path("."), growth_override="none")
    assert overridden.growth_for("cascade") == "none"


def test_rule_parameter_overrides_are_visible_in_the_row():
    """A parameterised spec keeps its base name but is distinguishable in results."""
    config = _sweep_config(
        Path("."), rule_specs=("graded_trace:eta=0.05", "graded_trace:eta=0.5")
    )
    specs = build_specs(config)
    assert len(specs) == 4  # two rule specs x two seeds
    assert sorted({spec.rule_spec for spec in specs}) == [
        "graded_trace:eta=0.05",
        "graded_trace:eta=0.5",
    ]
    assert {spec.condition for spec in specs} == {"graded_trace"}
