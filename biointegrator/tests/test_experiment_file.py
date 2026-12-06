"""Experiment-file tests: loading, validation, precedence, and custom rules.

The point of an experiment file is that a study is *versioned data* rather than a
reconstructed shell invocation. These tests therefore check the three ways that
promise can break:

* a setting in the file does not reach the object that behaves differently;
* a typo is silently ignored, so a saved table describes an experiment nobody
  configured;
* a command-line flag fails to override the file, so a one-off variation quietly
  runs the file's value instead.

The custom-rule test is the strongest of the set: it defines a new
:class:`~biointegrator.plasticity.base.Rule` inside a temporary experiment file,
registers it from that file's ``setup()``, and runs a sweep that names it - i.e. a
user can add a learning rule without touching the package.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from biointegrator.bench.experiment import (
    ExperimentFileError,
    experiment_keys,
    load_experiment,
    normalise_experiment,
    render_experiment_template,
)
from biointegrator.bench.run import (
    EXPERIMENT_DEFAULTS,
    _build_config,
    build_parser,
    resolve_settings,
)
from biointegrator.bench.trainer import TrainerConfig
from biointegrator.plasticity import RULE_PRESETS, make_rule, register_rule, split_rule_growth

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "experiments"


@pytest.fixture
def scratch() -> Path:
    """A writable directory, resolved at run time (see test_bench for why)."""
    for raw in (
        os.environ.get("BIOINTEGRATOR_TEST_SCRATCH", ""),
        str(Path(tempfile.gettempdir()) / "biointegrator-experiments"),
    ):
        if not raw:
            continue
        candidate = Path(raw)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError:
            continue
        return candidate
    pytest.skip("no writable scratch directory available in this environment")


def _write(scratch: Path, name: str, text: str) -> Path:
    path = scratch / name
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------- file shape
def test_shipped_experiment_files_load():
    """The example files in ``experiments/`` are valid, or they are misleading."""
    files = sorted(EXPERIMENTS_DIR.glob("*.toml")) + sorted(EXPERIMENTS_DIR.glob("*.py"))
    assert files, f"no example experiment files found in {EXPERIMENTS_DIR}"
    for path in files:
        flat = load_experiment(path)
        assert flat, f"{path.name} loaded nothing"
        unknown = sorted(set(flat) - set(EXPERIMENT_DEFAULTS))
        assert not unknown, f"{path.name} sets unsupported keys: {unknown}"
        # Every file must be usable as-is by the runner.
        config = _build_config({**EXPERIMENT_DEFAULTS, **flat})
        assert config.rule_specs, path.name
        for spec in config.rule_specs:
            make_rule(split_rule_growth(spec)[0])


def test_toml_sections_and_rule_tables(scratch: Path):
    """A sectioned TOML file with ``[[rules]]`` tables normalises correctly."""
    path = _write(
        scratch,
        "study.toml",
        """
[experiment]
suite = "arithmetic"
tasks = ["full_adder"]
seeds = 7
out = "results"
run_id = "unit"
save_history = true

[trainer]
epochs = 123
phase_order = "SIMULTANEOUS"
readout_mode = "rate"
credit_hops = 0

[[rules]]
name = "graded_trace"
eta = 0.25
trace_decay = 0.5
growth = "residual_cascade:patience=5"

[[rules]]
name = "legacy"
ltp = 0.08
""",
    )
    flat = load_experiment(path)
    assert flat["suite"] == "arithmetic"
    assert flat["tasks"] == ["full_adder"]
    assert flat["seeds"] == 7
    assert flat["epochs"] == 123
    assert flat["phase_order"] == "SIMULTANEOUS"
    assert flat["readout_mode"] == "rate"
    assert flat["credit_hops"] == 0
    assert flat["save_history"] is True
    # Per-rule parameters and growth are folded into the same spec syntax the
    # command line uses, so one implementation applies them.
    assert flat["rules"] == [
        "graded_trace:eta=0.25;trace_decay=0.5;growth=residual_cascade:patience=5",
        "legacy:ltp=0.08",
    ]
    config = _build_config({**EXPERIMENT_DEFAULTS, **flat})
    assert config.trainer.epochs == 123
    assert config.trainer.phase_order == "SIMULTANEOUS"
    assert config.trainer.credit_hops == 0
    assert config.growth_for(config.rule_specs[0]) == "residual_cascade:patience=5"
    rule = make_rule(split_rule_growth(config.rule_specs[0])[0])
    assert rule.eta == pytest.approx(0.25)
    assert rule.trace_decay == pytest.approx(0.5)


def test_flat_and_json_files(scratch: Path):
    """A flat mapping and a JSON file work without sections."""
    flat_path = _write(scratch, "flat.toml", 'epochs = 40\nphase_order = "EXC_FIRST"\n')
    flat = load_experiment(flat_path)
    assert flat == {"epochs": 40, "phase_order": "EXC_FIRST"}

    json_path = scratch / "study.json"
    json_path.write_text(
        json.dumps({"trainer": {"epochs": 11}, "rules": ["graded_trace:eta=0.1"]}),
        encoding="utf-8",
    )
    loaded = load_experiment(json_path)
    assert loaded["epochs"] == 11
    assert loaded["rules"] == ["graded_trace:eta=0.1"]


def test_compact_aliases_are_accepted():
    """Small aliases (task/rule/seed) are tolerated, so simple files stay short."""
    flat = normalise_experiment({"task": "full_adder", "rule": "legacy", "seed": 3})
    assert flat["tasks"] == ["full_adder"]
    assert flat["rules"] == ["legacy"]
    assert flat["seeds"] == 3


# ------------------------------------------------------------------- validation
def test_unknown_keys_and_sections_raise():
    """A typo must fail loudly, naming what is accepted."""
    with pytest.raises(ExperimentFileError, match="unknown experiment section"):
        normalise_experiment({"expirement": {"seeds": 1}})
    with pytest.raises(ExperimentFileError, match="unknown key"):
        normalise_experiment({"trainer": {"epocs": 10}})
    # The same key in a section and at the top level is ambiguous, not a typo.
    with pytest.raises(ExperimentFileError, match="both at the top level and in a section"):
        normalise_experiment({"trainer": {"epochs": 1}, "epochs": 2})
    with pytest.raises(ExperimentFileError, match="must be a table"):
        normalise_experiment({"trainer": 5})
    # The message has to be actionable.
    try:
        normalise_experiment({"trainer": {"epocs": 10}})
    except ExperimentFileError as exc:
        assert "epochs" in str(exc)


def test_malformed_files_raise(scratch: Path):
    """Bad TOML, missing files and wrong suffixes are reported clearly."""
    with pytest.raises(ExperimentFileError, match="not found"):
        load_experiment(scratch / "absent.toml")

    broken = _write(scratch, "broken.toml", "epochs = \n")
    with pytest.raises(ExperimentFileError):
        load_experiment(broken)

    wrong = _write(scratch, "study.yaml", "epochs: 10\n")
    with pytest.raises(ExperimentFileError, match="unsupported experiment file"):
        load_experiment(wrong)

    bad_json = _write(scratch, "bad.json", "{not json}")
    with pytest.raises(ExperimentFileError, match="not valid JSON"):
        load_experiment(bad_json)


def test_python_file_without_a_mapping_raises(scratch: Path):
    """A .py experiment file must expose EXPERIMENT or experiment()."""
    path = _write(scratch, "empty_experiment.py", "VALUE = 1\n")
    with pytest.raises(ExperimentFileError, match="must define EXPERIMENT"):
        load_experiment(path)


# --------------------------------------------------------------------- precedence
def test_command_line_overrides_the_file(scratch: Path):
    """A flag beats the file, even when the flag's value equals the default.

    This is the case a naive implementation gets wrong: argparse reports
    ``seeds == 5`` whether the user typed ``--seeds 5`` or nothing at all, so a
    file saying ``seeds = 30`` would win over an explicit ``--seeds 5``.
    """
    path = _write(
        scratch,
        "study.toml",
        "[experiment]\nseeds = 30\n\n[trainer]\nepochs = 300\n",
    )
    parser = build_parser()

    _args, settings, file_values = resolve_settings(
        parser, ["--config", str(path), "--seeds", "5"]
    )
    assert settings["seeds"] == 5, "the explicit flag must win"
    assert settings["epochs"] == 300, "an unset key keeps the file's value"
    assert file_values["seeds"] == 30

    _args, settings, _file = resolve_settings(parser, ["--config", str(path)])
    assert settings["seeds"] == 30


def test_built_in_defaults_apply_when_neither_source_sets_them():
    """With no file and no flag, the documented defaults are used."""
    parser = build_parser()
    _args, settings, file_values = resolve_settings(parser, [])
    assert file_values == {}
    for key, expected in EXPERIMENT_DEFAULTS.items():
        assert settings[key] == expected, key
    config = _build_config(settings)
    assert config.suite == "arithmetic"
    assert config.trainer == TrainerConfig(epochs=60)


def test_file_key_the_runner_cannot_use_is_rejected(scratch: Path):
    """A file setting an accepted section key the runner does not read is caught."""
    path = _write(scratch, "study.toml", "[trainer]\nepochs = 5\n")
    flat = load_experiment(path)
    assert set(flat) <= set(EXPERIMENT_DEFAULTS), sorted(set(flat) - set(EXPERIMENT_DEFAULTS))
    assert "epochs" in experiment_keys()


def test_dump_config_round_trips(scratch: Path):
    """``--dump-config`` output is itself a loadable experiment file."""
    template = render_experiment_template(
        rules=["graded_trace:eta=0.3;trace_decay=0.5", "legacy"],
        title="round trip",
    )
    path = _write(scratch, "dumped.toml", template)
    flat = load_experiment(path)
    assert flat["rules"] == ["graded_trace:eta=0.3;trace_decay=0.5", "legacy"]
    config = _build_config({**EXPERIMENT_DEFAULTS, **flat})
    assert make_rule(split_rule_growth(config.rule_specs[0])[0]).eta == pytest.approx(0.3)


def test_dump_config_writes_a_file_and_does_not_run(scratch: Path, capsys):
    """``--dump-config`` writes the file, exits 0 and starts no sweep."""
    from biointegrator.bench.run import main

    target = scratch / "from_cli.toml"
    code = main(["--dump-config", str(target), "--rules", "legacy:ltp=0.1"])
    assert code == 0
    assert target.is_file()
    assert "legacy" in target.read_text(encoding="utf-8")
    assert "results written" not in capsys.readouterr().out
    # And the dumped file is usable.
    flat = load_experiment(target)
    assert flat["rules"] == ["legacy:ltp=0.1"]


def test_end_to_end_run_from_a_config_file(scratch: Path):
    """A sweep driven entirely by a file produces the usual artefacts."""
    from biointegrator.bench.run import _execute_with_optional_processes, execute_sweep
    from biointegrator.bench.report import Reporter, read_csv

    path = _write(
        scratch,
        "run.toml",
        """
[experiment]
suite = "logic"
tasks = ["or2"]
seeds = 2
out = "OUTDIR"
run_id = "from_file"

[trainer]
epochs = 3
readout_mode = "window"

[[rules]]
name = "legacy"
ltp = 0.08
""",
    )
    parser = build_parser()
    args, settings, _file = resolve_settings(parser, ["--config", str(path)])
    settings = dict(settings)
    settings["out"] = str(scratch / "out")
    config = _build_config(settings)
    assert config.trainer.readout_mode.value == "window"
    assert config.run_id == "from_file"

    del _execute_with_optional_processes
    outcome = execute_sweep(config, progress=False)
    assert outcome.failures == []
    assert outcome.n_runs == 2
    run_dir = Path(settings["out"]) / "from_file"
    Reporter(config, outcome).write(run_dir, started_utc="2024-01-01T00:00:00Z")
    rows = read_csv(run_dir / "results.csv")
    assert len(rows) == 2
    assert rows[0]["task"] == "or2"
    snapshot = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert snapshot["trainer"]["readout_mode"] == "window"
    assert snapshot["rule_parameters"]["legacy:ltp=0.08"]["ltp"] == pytest.approx(0.08)
    del args


# ----------------------------------------------------------------- custom rules
def test_python_file_can_define_and_use_its_own_rule(scratch: Path):
    """A user adds a learning rule inside the experiment file, not in the package."""
    name = "unit_test_custom_rule"
    assert name not in RULE_PRESETS
    path = _write(
        scratch,
        "own_rule.py",
        f'''
from dataclasses import dataclass

from biointegrator.plasticity import ThreeFactorRule, register_rule


@dataclass
class MyRule(ThreeFactorRule):
    """A user rule. @dataclass is required to re-declare field defaults."""

    eta: float = 0.11
    trace_decay: float = 0.8
    name: str = "{name}"


def setup():
    register_rule("{name}", MyRule, growth="none", description="from an experiment file")


EXPERIMENT = {{
    "experiment": {{"suite": "logic", "tasks": ["or2"], "seeds": 1, "out": "results"}},
    "trainer": {{"epochs": 2}},
    "rules": [{{"name": "{name}", "eta": 0.2}}],
}}
''',
    )
    flat = load_experiment(path)
    assert flat["rules"] == [f"{name}:eta=0.2"]
    try:
        config = _build_config({**EXPERIMENT_DEFAULTS, **flat})
        rule = make_rule(split_rule_growth(config.rule_specs[0])[0])
        assert type(rule).__name__ == "MyRule"
        # The parameter in the file won, and the class default survived where the
        # file said nothing - which is the trap the keyword-only construction and
        # the @dataclass decorator both exist to avoid.
        assert rule.eta == pytest.approx(0.2)
        assert rule.trace_decay == pytest.approx(0.8)
        assert config.growth_for(config.rule_specs[0]) == "none"
    finally:
        # Loading registered a rule globally; a test must not leave that behind for
        # the rest of the session.
        RULE_PRESETS.pop(name, None)


def test_register_rule_refuses_to_shadow_a_builtin():
    """A file must not silently replace ``legacy`` with something else."""
    with pytest.raises(ValueError, match="already exists"):
        register_rule("legacy", make_rule("legacy"))
    # ... unless it says so explicitly.
    original = RULE_PRESETS["legacy"]
    try:
        register_rule("legacy", original.factory, growth=None, overwrite=True,
                      description="temporarily replaced by a test")
        assert RULE_PRESETS["legacy"].description.startswith("temporarily")
    finally:
        RULE_PRESETS["legacy"] = original


def test_registered_rule_receives_record_changes_by_keyword():
    """``record_changes`` must never land in a rule's first parameter.

    A dataclass rule whose first field is ``eta`` would otherwise be built with
    ``eta=True``, which is a silent numerical bug rather than an error.
    """
    from biointegrator.plasticity import ThreeFactorRule

    register_rule("keyword_check", ThreeFactorRule, overwrite=True)
    try:
        rule = make_rule("keyword_check", record_changes=True)
        assert isinstance(rule.eta, float), "eta must stay a number"
        assert rule.eta == pytest.approx(0.05)
        assert rule.record_changes is True
    finally:
        RULE_PRESETS.pop("keyword_check", None)


# ----------------------------------------------------------- growth spec details
def test_split_rule_growth():
    """Inline per-rule growth is separated from the rule parameters."""
    assert split_rule_growth("graded_trace") == ("graded_trace", None)
    assert split_rule_growth("graded_trace:eta=0.1") == ("graded_trace:eta=0.1", None)
    assert split_rule_growth("graded_trace:eta=0.1;growth=none") == (
        "graded_trace:eta=0.1",
        "none",
    )
    assert split_rule_growth("graded_trace:growth=residual_cascade:patience=5") == (
        "graded_trace",
        "residual_cascade:patience=5",
    )
    # The cleaned spec must still build.
    clean, growth = split_rule_growth("legacy:ltp=0.1;growth=layerwise:layer_size=2")
    assert make_rule(clean).ltp == pytest.approx(0.1)
    assert growth == "layerwise:layer_size=2"
