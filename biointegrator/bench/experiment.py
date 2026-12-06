"""Experiment files: one maintainable file per study, loaded by the runner.

Why a file and not just flags
-----------------------------
A command line is fine for one run and terrible for a study. The reason is
``config.json``: every result directory records the settings that produced it, and
if those settings only ever existed as a shell invocation, then reproducing a
column of a table six months later means reconstructing an argument vector from
memory. A checked-in experiment file is the same configuration as *versioned
data*, reviewable in a diff, and the runner records it verbatim.

Supported formats
-----------------
``.toml``
    The recommended form. Read with the standard library on Python 3.11+ and with
    ``tomli`` below that; comments are allowed, which matters because an
    experiment file is documentation as much as configuration.
``.json``
    For machine-generated files.
``.py``
    Python that exposes the same mapping (a module-level ``EXPERIMENT`` dict or an
    ``experiment()`` function), optionally after calling a module-level ``setup()``.
    This is the escape hatch: a study that needs its **own learning rule** can
    define the :class:`~biointegrator.plasticity.base.Rule` subclass in the file,
    register it in ``setup()``, and then name it like any built-in rule.

File shape
----------
Sections are optional; a flat mapping works too, and every key has a default.

.. code-block:: toml

    [experiment]
    suite = "arithmetic"
    tasks = ["full_adder"]
    seeds = 20
    out = "results"
    run_id = "fa_rule_ladder"

    [trainer]
    epochs = 200
    ticks = 8
    readout_ticks = 2
    phase_order = "INHIB_FIRST"      # when a neuron receives its input
    readout_mode = "any_tick"
    credit_hops = 1
    check_every = 1

    [[rules]]                        # one entry per condition, in table order
    name = "graded_trace"
    eta = 0.3
    trace_decay = 0.5
    growth = "plateau_evolution:growth_interval=20"

Per-rule parameters are normalised into the very same ``name:param=value`` spec
string the command line uses, so there is exactly **one** implementation of "apply
a rule parameter" and the two entry points cannot drift apart.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..logging_setup import get_logger

__all__ = [
    "ExperimentFileError",
    "load_experiment",
    "normalise_experiment",
    "experiment_keys",
    "EXPERIMENT_SECTIONS",
    "render_experiment_template",
]

_log = get_logger(__name__)


class ExperimentFileError(ValueError):
    """Raised for a malformed, unreadable or unknown-keyed experiment file."""


#: Section name -> the flat runner keys it may set.  ``trainer`` is expanded into
#: the corresponding ``TrainerConfig`` fields by the runner, so the two lists are
#: kept explicit and validated here rather than guessed.
EXPERIMENT_SECTIONS: dict[str, tuple[str, ...]] = {
    "experiment": (
        "suite",
        "tasks",
        "baselines",
        "seeds",
        "seed_start",
        "out",
        "run_id",
        "budget",
        "jobs",
        "save_history",
        "baseline_rule",
        "growth",
    ),
    "trainer": (
        "epochs",
        "ticks",
        "readout_ticks",
        "readout_mode",
        "phase_order",
        "target_accuracy",
        "stop_when_converged",
        "lock_on_convergence",
        "check_every",
        "initial_hidden",
        "input_weight_range",
        "output_weight_range",
        "direct_delay",
        "local_supervision",
        "local_readout_lr",
        "eta_local",
        "credit_hops",
        "route_credit_to_hidden",
    ),
}

#: Keys that may appear at the top level of a file without a section header.
_TOP_LEVEL_KEYS: tuple[str, ...] = tuple(
    key for keys in EXPERIMENT_SECTIONS.values() for key in keys
)

#: Aliases tolerated on load, mapped onto the canonical key.
_KEY_ALIASES: dict[str, str] = {
    "task": "tasks",
    "rule": "rules",
    "baseline": "baselines",
    "epoch": "epochs",
    "tick": "ticks",
    "phase": "phase_order",
    "readout": "readout_mode",
    "seed": "seeds",
}


def experiment_keys() -> list[str]:
    """Every flat key an experiment file may set, sorted."""
    return sorted({*_TOP_LEVEL_KEYS, "rules"})


def _read_toml(path: Path) -> dict[str, Any]:
    """Read TOML with the standard library, falling back to ``tomli``."""
    try:
        import tomllib  # type: ignore[import-not-found]  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10 only
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError as exc:
            raise ExperimentFileError(
                "reading TOML experiment files on Python 3.10 needs the 'tomli' "
                "package; install it or use a .json experiment file"
            ) from exc
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise ExperimentFileError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ExperimentFileError(f"{path} is not valid TOML: {exc}") from exc


def _read_python(path: Path) -> dict[str, Any]:
    """Import a Python experiment file and return its mapping.

    ``setup()`` is called first when present, which is the hook that lets a file
    register its own rule or growth policy before the mapping names it.
    """
    module_name = f"biointegrator_experiment_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - unreadable path
        raise ExperimentFileError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - reported as a file error
        raise ExperimentFileError(f"{path} raised while importing: {exc}") from exc

    setup = getattr(module, "setup", None)
    if callable(setup):
        setup()
    if hasattr(module, "EXPERIMENT"):
        raw = module.EXPERIMENT
    elif callable(getattr(module, "experiment", None)):
        raw = module.experiment()
    else:
        raise ExperimentFileError(
            f"{path} must define EXPERIMENT (a dict) or an experiment() function"
        )
    if not isinstance(raw, Mapping):
        raise ExperimentFileError(
            f"{path}: EXPERIMENT must be a mapping, got {type(raw).__name__}"
        )
    return dict(raw)


def _read_raw(path: Path) -> dict[str, Any]:
    """Read a file into a nested mapping, dispatching on its suffix."""
    if not path.is_file():
        raise ExperimentFileError(f"experiment file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".toml":
        return _read_toml(path)
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ExperimentFileError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ExperimentFileError(f"{path} must contain a JSON object")
        return dict(payload)
    if suffix == ".py":
        return _read_python(path)
    raise ExperimentFileError(
        f"unsupported experiment file {path.suffix!r}; use .toml, .json or .py"
    )


def _spec_from_entry(entry: Any, *, kind: str) -> str:
    """Turn a rule/growth entry into a ``name:param=value`` spec string.

    Accepts the string form unchanged (so a file may hold the very spec a command
    line would) and converts a table such as ``{name = "graded_trace", eta = 0.3}``
    into one.  Parameters are joined with semicolons, which is the separator that
    cannot collide with the list separator.
    """
    if isinstance(entry, str):
        text = entry.strip()
        if not text:
            raise ExperimentFileError(f"empty {kind} entry")
        return text
    if not isinstance(entry, Mapping):
        raise ExperimentFileError(
            f"a {kind} entry must be a name or a table, got {type(entry).__name__}"
        )
    name = entry.get("name")
    if not name:
        raise ExperimentFileError(f"a {kind} table needs a 'name' key: {dict(entry)!r}")
    parameters = {
        key: value for key, value in entry.items() if key not in {"name", "growth"}
    }
    if kind == "growth" and entry.get("growth") is not None:
        raise ExperimentFileError("a growth table must not carry a nested 'growth' key")
    rendered = ";".join(
        f"{key}={_render_scalar(value)}" for key, value in parameters.items()
    )
    return f"{name}:{rendered}" if rendered else str(name)


def _render_scalar(value: Any) -> str:
    """Render a scalar for a spec string, rejecting nested structures."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    if value is None:
        return "none"
    if isinstance(value, (list, tuple)) and len(value) == 2:
        # Weight *ranges* are the one tuple-valued parameter in the API.
        return ",".join(str(item) for item in value)
    raise ExperimentFileError(
        f"cannot use {value!r} in a parameter spec; scalars and 2-element "
        "ranges are supported"
    )


def _normalise_rules(entry: Any) -> list[str]:
    """Normalise the ``rules`` value into a list of spec strings."""
    if entry is None:
        return []
    if isinstance(entry, str):
        return [piece.strip() for piece in entry.split(",") if piece.strip()]
    if isinstance(entry, Mapping):
        return [_spec_from_entry(entry, kind="rule")]
    if isinstance(entry, Iterable):
        return [_spec_from_entry(item, kind="rule") for item in entry]
    raise ExperimentFileError(f"'rules' must be a list or a string, got {type(entry).__name__}")


def _normalise_growth(entry: Any) -> str | None:
    """Normalise the ``growth`` value into a single spec string (or ``None``)."""
    if entry is None:
        return None
    if isinstance(entry, str):
        text = entry.strip()
        return text or None
    if isinstance(entry, Mapping):
        return _spec_from_entry(entry, kind="growth")
    raise ExperimentFileError(
        f"'growth' must be a name or a table, got {type(entry).__name__}"
    )


def normalise_experiment(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a nested experiment mapping into the flat keys the runner consumes.

    Unknown sections and keys raise with the list of what is accepted: a
    misspelled setting that is silently ignored would make a result directory
    describe an experiment that was never configured.

    Returns
    -------
    dict
        Flat runner keys.  ``rules`` becomes a list of spec strings, ``growth`` a
        single spec string, and ``baselines``/``tasks`` lists of names.
    """
    flat: dict[str, Any] = {}
    rules: list[str] = []
    growth: str | None = None
    per_rule_growth: dict[int, str] = {}

    # Aliases are resolved before validation, so a short file that says ``task``
    # or ``rule`` is accepted rather than reported as an unknown key.
    resolved: dict[str, Any] = {_KEY_ALIASES.get(key, key): value for key, value in raw.items()}
    sections = {key for key in resolved if key in EXPERIMENT_SECTIONS}
    unknown_sections = [
        key
        for key in resolved
        if key not in EXPERIMENT_SECTIONS
        and key not in _TOP_LEVEL_KEYS
        and key != "rules"
    ]
    if unknown_sections:
        raise ExperimentFileError(
            f"unknown experiment section or key(s) {sorted(unknown_sections)}; "
            f"sections: {sorted(EXPERIMENT_SECTIONS)}, keys: {experiment_keys()}"
        )

    for section in sorted(sections):
        body = resolved[section]
        if not isinstance(body, Mapping):
            raise ExperimentFileError(f"section [{section}] must be a table")
        allowed = EXPERIMENT_SECTIONS[section]
        unknown = sorted(set(body) - set(allowed))
        if unknown:
            raise ExperimentFileError(
                f"unknown key(s) {unknown} in section [{section}]; "
                f"allowed: {list(allowed)}"
            )
        flat.update(body)

    for key, value in resolved.items():
        if key in sections or key == "rules":
            continue
        if key in flat:
            raise ExperimentFileError(f"{key!r} is set both at the top level and in a section")
        flat[key] = value

    if "rules" in resolved:
        entries = resolved["rules"]
        if isinstance(entries, Mapping) and all(
            not isinstance(value, Mapping) for value in entries.values()
        ):
            # Also accept the compact mapping form: rules = {graded = {eta = 0.3}}
            for name, body in entries.items():
                if isinstance(body, Mapping):
                    merged = {"name": name, **body}
                    per_rule_growth.setdefault(len(rules), merged.pop("growth", None) or "")
                    rules.append(_spec_from_entry(merged, kind="rule"))
                else:
                    rules.append(f"{name}:{_render_scalar(body)}")
        else:
            rules = _normalise_rules(entries)
            for index, item in enumerate(entries if isinstance(entries, list) else []):
                if isinstance(item, Mapping) and item.get("growth"):
                    per_rule_growth[index] = _normalise_growth(item["growth"]) or ""
    if "growth" in flat:
        growth = _normalise_growth(flat.pop("growth"))
    if "baselines" in flat and isinstance(flat["baselines"], str):
        flat["baselines"] = [name.strip() for name in flat["baselines"].split(",") if name.strip()]
    if "tasks" in flat and isinstance(flat["tasks"], str):
        text = flat["tasks"].strip()
        flat["tasks"] = [name.strip() for name in text.split(",") if name.strip()] if text else []

    if rules:
        flat["rules"] = rules
    if growth is not None:
        flat["growth"] = growth
    if per_rule_growth:
        # A per-rule growth policy is expressed on the command line as a `growth=`
        # parameter of the rule spec, which keeps one code path for both.
        merged_rules = list(flat.get("rules", []))
        for index, policy in per_rule_growth.items():
            if not policy or index >= len(merged_rules):
                continue
            spec = merged_rules[index]
            merged_rules[index] = f"{spec};growth={policy}" if ":" in spec else f"{spec}:growth={policy}"
        flat["rules"] = merged_rules
    return flat


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load and normalise an experiment file.

    Parameters
    ----------
    path:
        ``.toml``, ``.json`` or ``.py``; see the module docstring for the shape.

    Returns
    -------
    dict
        Flat runner keys, ready to be merged with command-line values.

    Raises
    ------
    ExperimentFileError
        If the file is missing, unreadable, malformed, or names an unknown key.
    """
    resolved = Path(path).expanduser()
    flat = normalise_experiment(_read_raw(resolved))
    _log.debug("loaded experiment file %s: %s", resolved, sorted(flat))
    return flat


def render_experiment_template(
    *,
    rules: Iterable[str] = ("graded_trace",),
    title: str = "BioIntegrator V2 experiment",
    notes: str = "",
) -> str:
    """Render a commented TOML experiment file, as a starting point.

    Used by ``--dump-config``, so that a run's exact configuration can be turned
    back into an editable file: the fastest way to answer "what did that column
    actually use?" is to write it out and read it.
    """
    lines = [
        f"# {title}",
        "#",
        "# Loaded with:  python -m biointegrator.bench.run --config <this file>",
        "# Command-line flags override anything set here.",
    ]
    if notes:
        lines.extend(f"# {line}" for line in notes.splitlines())
    lines.extend(
        [
            "",
            "[experiment]",
            '# suite = "arithmetic"          # all | arithmetic | logic | multiplier | sequence',
            '# tasks = ["full_adder"]         # restrict the suite',
            "# seeds = 20",
            '# out = "results"',
            '# run_id = "my_study"',
            '# baselines = ["handwired", "fixed_topology"]',
            '# budget = "none"                # or a preset from cost.budget.DEFAULT_BUDGETS',
            "",
            "[trainer]",
            "# epochs = 200",
            "# ticks = 8                      # trial length",
            "# readout_ticks = 2              # trailing readout window",
            '# phase_order = "INHIB_FIRST"    # INHIB_FIRST | EXC_FIRST | SIMULTANEOUS',
            '# readout_mode = "any_tick"      # any_tick | window | rate',
            "# credit_hops = 1                 # 0 disables reward routing to hidden units",
            "# check_every = 1",
            "",
            "# One [[rules]] entry per condition. Parameters are the constructor",
            "# parameters of the rule; growth may be a policy name or a table.",
        ]
    )
    for spec in rules:
        name, _, tail = spec.partition(":")
        lines.extend(["", "[[rules]]", f'name = "{name}"'])
        for piece in tail.split(";"):
            if "=" in piece:
                key, _, value = piece.partition("=")
                lines.append(f"{key.strip()} = {_toml_literal(value.strip())}")
        lines.append('# growth = "plateau_evolution"   # or "residual_cascade:patience=5"')
    lines.append("")
    return "\n".join(lines)


def _toml_literal(value: str) -> str:
    """Render a spec value as a TOML literal (numbers bare, else quoted)."""
    for cast in (int, float):
        try:
            cast(value)
            return value
        except ValueError:
            continue
    if value.lower() in {"true", "false"}:
        return value.lower()
    return f'"{value}"'
