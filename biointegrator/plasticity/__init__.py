"""Plasticity layer: rules, the registry and the benchmark presets.

Public API
----------
:class:`Rule`
    The contract every weight rule implements (``observe`` / ``apply``, plus
    optional ``begin_trial`` / ``end_trial`` / ``end_epoch`` hooks).
:class:`LegacyBinaryRule`
    V1's binary-reward rule, preserved bit-exactly as the control condition.
:class:`ThreeFactorRule`
    Eligibility trace + graded reward + running baseline - the main rule.
:class:`HomeostaticScaling`
    Generalised epoch-level synaptic scaling.
:class:`LocalReadoutRule`
    Per-depth local readout heads with intermediate supervision (P3).
:func:`make_rule`
    Instantiate a rule from its benchmark name.

Rule presets
------------
The spec's acceptance criterion is that four rules can be switched **without
changing a line of source code**.  The names on the command line map onto
presets here:

=============== ===================================================== ==================
preset          weight rule                                           growth policy
=============== ===================================================== ==================
``current``     legacy + homeostatic scaling (V1 pipeline)            none
``legacy``      legacy only                                           none
``graded``      three-factor, trial-level trace, graded reward        none
``graded_trace``three-factor, decaying eligibility trace               none
``cascade``     three-factor, decaying trace                          residual cascade
=============== ===================================================== ==================

``cascade`` is a rule *and* a growth policy because residual cascade growth is
what makes the rule reach depth: the new unit's input weights are trained
against the residual and then frozen, and the readout is learned on top.  The
preset therefore also names the growth policy the runner should use.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
import inspect
import re
from typing import Any, Iterable

from ..logging_setup import get_logger
from .base import CompositeRule, EpochContext, EpochStats, Rule, TrialContext, UpdateStats
from .homeostasis import HomeostasisTrigger, HomeostaticScaling
from .legacy import V1_LTD, V1_LTP, LegacyBinaryRule
from .readout import LocalReadoutHead, LocalReadoutRule
from .three_factor import ThreeFactorRule, TraceMode

__all__ = [
    "Rule",
    "CompositeRule",
    "TrialContext",
    "EpochContext",
    "UpdateStats",
    "EpochStats",
    "LegacyBinaryRule",
    "ThreeFactorRule",
    "TraceMode",
    "HomeostaticScaling",
    "HomeostasisTrigger",
    "LocalReadoutHead",
    "LocalReadoutRule",
    "RulePreset",
    "RULE_PRESETS",
    "RULE_LADDER",
    "make_rule",
    "get_preset",
    "available_rules",
    "parse_rule_spec",
    "parse_rule_list",
    "split_rule_growth",
    "register_rule",
    "V1_LTP",
    "V1_LTD",
]

_log = get_logger(__name__)


def _legacy_only() -> Rule:
    """The bare V1 rule, for equivalence testing."""
    return LegacyBinaryRule(record_changes=False)


def _v1_pipeline() -> Rule:
    """The exact V1 training configuration: legacy rule + homeostatic scaling.

    ``train_evolution.py`` created one ``STDPRule(ltp=0.04, ltd=0.30, w_min=0,
    w_max=1)`` and called ``homeostatic_scale(output, fired, n_silent=5,
    scale=1.2)`` (and the same on the hidden layer) once per epoch.  This preset
    is that combination, now expressed as two independent, composable rules.
    """
    return CompositeRule(
        [
            LegacyBinaryRule(ltp=V1_LTP, ltd=V1_LTD, w_min=0.0, w_max=1.0),
            # V1 scaled the output layer and the hidden layer, which is exactly
            # the default role filter of HomeostaticScaling.
            HomeostaticScaling(
                n_silent=5,
                scale=1.2,
                trigger=HomeostasisTrigger.SILENCE,
                w_min=0.0,
                w_max=1.0,
                round_decimals=2,
            ),
        ],
        name="current",
    )


def _graded(record_changes: bool = False) -> Rule:
    """Graded reward + running baseline, trial-level (non-decaying) trace."""
    return ThreeFactorRule(
        trace_mode=TraceMode.BINARY_TRIAL,
        use_baseline=True,
        record_changes=record_changes,
        name="graded",
    )


def _graded_trace(record_changes: bool = False) -> Rule:
    """Graded reward + baseline + decaying eligibility trace."""
    return ThreeFactorRule(
        trace_mode=TraceMode.DECAYING,
        use_baseline=True,
        record_changes=record_changes,
        name="graded_trace",
    )


def _cascade(record_changes: bool = False) -> Rule:
    """The cascade condition's weight rule (its growth policy is separate)."""
    return ThreeFactorRule(
        trace_mode=TraceMode.DECAYING,
        use_baseline=True,
        record_changes=record_changes,
        name="cascade",
    )


@dataclass(frozen=True)
class RulePreset:
    """A named, switchable rule configuration.

    Attributes
    ----------
    name:
        Command-line name.
    factory:
        Zero-or-one-argument callable returning a fresh :class:`Rule`.
    growth:
        Growth-policy name the runner should use with this rule, or ``None``.
    is_v1_control:
        ``True`` for the presets that reproduce V1 - these are the reference
        conditions every V2 result must be compared against.
    description:
        One-line explanation used in reports and ``--help``.
    """

    name: str
    factory: Any
    growth: str | None
    is_v1_control: bool
    description: str

    def build(self, *, record_changes: bool = False) -> Rule:
        """Create a fresh rule instance.

        ``record_changes`` is passed **by keyword**, and only when the factory
        actually declares it.  The earlier positional attempt was a trap for
        user-registered rules: a dataclass rule whose first field is ``eta`` would
        have silently received ``True`` as its learning rate instead of raising.
        """
        try:
            declared = inspect.signature(self.factory).parameters
        except (TypeError, ValueError):  # pragma: no cover - exotic callables
            declared = {}
        if "record_changes" in declared:
            rule = self.factory(record_changes=record_changes)
        else:
            rule = self.factory()
        if record_changes and hasattr(rule, "record_changes"):
            rule.record_changes = True
        return rule


RULE_PRESETS: dict[str, RulePreset] = {
    "current": RulePreset(
        name="current",
        factory=_v1_pipeline,
        growth="plateau_evolution",
        is_v1_control=True,
        description=(
            "Ladder step 1: the V1 pipeline - binary per-unit reward rule "
            "(ltp=0.04, ltd=0.30) plus homeostatic scaling (n_silent=5, scale=1.2) - "
            "with V1's targeted growth triggered by a measured plateau instead of a "
            "fixed 64-epoch round boundary."
        ),
    ),
    "legacy": RulePreset(
        name="legacy",
        factory=_legacy_only,
        growth=None,
        is_v1_control=True,
        description=(
            "V1's weight rule alone on a fixed topology: LTP on correct trials, LTD "
            "on wrong trials, gated on whether the pre-synaptic neuron fired during "
            "the trial. This is the bit-exactness reference condition."
        ),
    ),
    "graded": RulePreset(
        name="graded",
        factory=_graded,
        growth="plateau_evolution",
        is_v1_control=False,
        description=(
            "Ladder step 2: V1's structure policy, but the third factor becomes the "
            "graded error (target - firing rate) minus a running baseline - no "
            "temporal weighting of the trace yet."
        ),
    ),
    "graded_trace": RulePreset(
        name="graded_trace",
        factory=_graded_trace,
        growth="plateau_evolution",
        is_v1_control=False,
        description=(
            "Ladder step 3: adds a decaying eligibility trace, so co-firings closer "
            "to the reward are credited more - the fix for delayed reward."
        ),
    ),
    "cascade": RulePreset(
        name="cascade",
        factory=_cascade,
        growth="residual_cascade",
        is_v1_control=False,
        description=(
            "Ladder step 4: same graded rule with a decaying trace, but structure is "
            "grown by residual cascade - train the new unit's inputs against the "
            "residual, freeze them, then re-fit the readout."
        ),
    ),
}

#: The cumulative ablation ladder of the research plan (section 7 of the rules
#: document), from V1's condition to the full prescription.  Each step changes
#: exactly one thing, which is what makes the resulting table interpretable.
RULE_LADDER: tuple[str, ...] = ("current", "graded", "graded_trace", "cascade")

#: Accepted aliases so that V1's vocabulary keeps working in configs and scripts.
_RULE_ALIASES: dict[str, str] = {
    "v1": "legacy",
    "stdp": "legacy",
    "binary": "legacy",
    "reward_modulated": "graded",
    "graded_reward": "graded",
    "trace": "graded_trace",
    "three_factor": "graded_trace",
    "cascade_growth": "cascade",
    "residual_cascade": "cascade",
}


def _set_parameter(target: Rule, key: str, value: Any) -> bool:
    """Assign one typed parameter to ``target``; return ``False`` if it has none.

    Types are taken from the *current* value, so a command-line string becomes the
    right scalar (or enum member) without a separate schema.
    """
    valid = (
        {f.name for f in fields(target) if not f.name.startswith("_")}
        if hasattr(target, "__dataclass_fields__")
        else set()
    )
    if key not in valid:
        return False
    current = getattr(target, key)
    if isinstance(current, Enum) and not isinstance(value, Enum):
        value = type(current)(value)
    elif isinstance(current, bool) and not isinstance(value, bool):
        value = str(value).lower() in {"1", "true", "yes", "on"}
    elif isinstance(current, int) and not isinstance(current, bool):
        value = int(value)
    elif isinstance(current, float):
        value = float(value)
    setattr(target, key, value)
    return True


def _apply_overrides(rule: Rule, overrides: dict[str, Any]) -> Rule:
    """Set constructor-style overrides on an already-built rule.

    A composite rule forwards each override to whichever sub-rule declares that
    parameter, so ``current:ltp=0.05`` reaches the V1 rule inside the ``current``
    preset and ``current:scale=1.5`` reaches its homeostatic scaling.  If *several*
    sub-rules declare the same name the override is applied to all of them, and the
    fact is logged: silently picking one would be a guess about intent.

    Unknown parameter names raise instead of being ignored - a typo in a sweep
    configuration that silently does nothing is exactly the kind of failure this
    refactor is meant to eliminate.
    """
    sub_rules: list[Rule] = list(getattr(rule, "rules", []) or [])
    for key, value in overrides.items():
        if _set_parameter(rule, key, value):
            continue
        matched = [sub for sub in sub_rules if _set_parameter(sub, key, value)]
        if matched:
            if len(matched) > 1:
                _log.debug(
                    "override %s=%r applied to %d sub-rules of %r: %s",
                    key,
                    value,
                    len(matched),
                    rule.name,
                    [sub.name for sub in matched],
                )
            continue
        available = sorted(
            {
                field.name
                for target in [rule, *sub_rules]
                if hasattr(target, "__dataclass_fields__")
                for field in fields(target)
                if not field.name.startswith("_")
            }
        )
        raise KeyError(
            f"rule {rule.name!r} has no parameter {key!r}; available: {available}"
        )
    return rule


def split_rule_growth(spec: str) -> tuple[str, str | None]:
    """Separate an inline ``growth=`` parameter from a rule spec.

    A rule spec may carry its own structure policy - ``"graded_trace:eta=0.3;growth=residual_cascade"`` -
    which is how an experiment file expresses "this rule, that growth policy" and
    how the command line does the same, without adding a third axis of syntax.
    The growth name is *not* a rule parameter, so it must be removed before the
    spec reaches :func:`make_rule`.

    ``growth`` is therefore taken to be the **final** element of a spec.  It has to
    be: a growth policy may itself carry parameters
    (``residual_cascade:patience=4;warmup_epochs=8``), and those semicolons are
    indistinguishable from rule-parameter separators unless the policy ends the
    spec.  Everything from ``growth=`` to the end is the policy.

    Returns
    -------
    tuple
        ``(rule_spec_without_growth, growth_spec_or_None)``.
    """
    token = "growth="
    for separator in (";", ","):
        marker = f"{separator}{token}"
        if marker in spec:
            head, _, growth = spec.partition(marker)
            return head.rstrip(";,"), growth.strip()
    if spec.startswith(token):
        return "", spec[len(token) :].strip()
    if ":" in spec:
        name, _, tail = spec.partition(":")
        if tail.startswith(token):
            return name, tail[len(token) :].strip()
    return spec, None


def register_rule(
    name: str,
    factory: Any,
    *,
    growth: str | None = None,
    description: str = "",
    aliases: Iterable[str] = (),
    overwrite: bool = False,
) -> RulePreset:
    """Register a rule so that an experiment file can name it.

    This is the hook that makes an experiment file able to define its **own**
    learning rule: subclass :class:`~biointergator.plasticity.base.Rule` in the file,
    call ``register_rule`` from the file's ``setup()``, and then reference the name
    in the same file's ``[[rules]]`` entries like any built-in preset.

    Parameters
    ----------
    name:
        The name experiments will use.
    factory:
        A :class:`Rule` subclass, an instance, or a callable taking
        ``record_changes`` (or no argument) and returning a rule.
    growth:
        Default growth policy for this rule, or ``None`` for a fixed topology.
    description:
        One line used in reports and ``--help``.
    aliases:
        Extra names resolving to the same preset.
    overwrite:
        Allow replacing an existing name.  Default ``False`` so that a file cannot
        silently shadow a built-in rule - that would make a saved table
        unreproducible from the shipped code alone.
    """
    key = name.strip().lower()
    if not key:
        raise ValueError("a registered rule needs a non-empty name")
    if key in RULE_PRESETS and not overwrite:
        raise ValueError(
            f"rule {name!r} already exists; pass overwrite=True to replace it"
        )
    if isinstance(factory, Rule):
        instance = factory
        builder: Any = lambda record_changes=False: instance  # noqa: E731
    elif isinstance(factory, type) and issubclass(factory, Rule):
        builder = factory
    elif callable(factory):
        builder = factory
    else:
        raise TypeError(
            "a rule factory must be a Rule subclass, a Rule instance, or a callable"
        )
    preset = RulePreset(
        name=key,
        factory=builder,
        growth=growth,
        is_v1_control=False,
        description=description or f"user-registered rule {key!r}",
    )
    RULE_PRESETS[key] = preset
    for alias in aliases:
        _RULE_ALIASES[str(alias).strip().lower()] = key
    return preset


def make_rule(name: str, *, record_changes: bool = False, **overrides: Any) -> Rule:
    """Instantiate the rule registered under ``name``.

    Parameters
    ----------
    name:
        A preset name or alias, optionally with ``key=value`` overrides
        appended (see :func:`parse_rule_spec`).
    record_changes:
        Record every weight change, which the regression tests need.
    **overrides:
        Rule parameters to override after construction.
    """
    base, inline = parse_rule_spec(name)
    preset = get_preset(base)
    rule = preset.build(record_changes=record_changes)
    merged = {**inline, **overrides}
    if merged:
        rule = _apply_overrides(rule, merged)
    return rule


def get_preset(name: str) -> RulePreset:
    """Look up a preset, resolving aliases.

    Raises
    ------
    KeyError
        If the name is unknown, listing the available presets.
    """
    key = name.strip().lower()
    key = _RULE_ALIASES.get(key, key)
    if key not in RULE_PRESETS:
        raise KeyError(
            f"unknown rule {name!r}; available: {sorted(RULE_PRESETS)} "
            f"(aliases: {sorted(_RULE_ALIASES)})"
        )
    return RULE_PRESETS[key]


def available_rules() -> list[str]:
    """Sorted preset names."""
    return sorted(RULE_PRESETS)


def parse_rule_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Split ``"graded_trace:eta=0.1;trace_decay=0.8"`` into a name and overrides.

    Parsing detail worth knowing: a comma is *also* the list separator for
    ``--rules``, so on the command line a multi-parameter override must be written
    with semicolons - ``--rules "graded_trace:eta=0.1;trace_decay=0.8"``.  A bare
    comma still works here for a single spec (and for callers that pass one spec per
    string), and :func:`parse_rule_list` repairs the common
    ``"a:eta=0.1,trace_decay=0.8"`` spelling by attaching the parameter-looking
    token to the spec before it.
    """
    text = spec.strip()
    if not text:
        raise ValueError("empty rule specification")
    if ":" not in text:
        return text, {}
    name, _, tail = text.partition(":")
    overrides: dict[str, Any] = {}
    for chunk in re.split(r"[;,]", tail):
        if not chunk.strip():
            continue
        key, sep, value = chunk.partition("=")
        if not sep:
            raise ValueError(f"malformed rule override {chunk!r}; expected key=value")
        overrides[key.strip()] = _coerce(value.strip())
    return name.strip(), overrides


def parse_rule_list(text: str | Iterable[str]) -> list[str]:
    """Parse a comma-separated ``--rules`` argument into individual specs.

    A comma separates rules, but it is also how a multi-parameter override reads
    most naturally.  A token that carries ``=`` yet names no rule (it has no colon)
    is therefore treated as another parameter of the *previous* spec, so

        --rules "graded_trace:eta=0.1,trace_decay=0.8,cascade"

    means two rules rather than a typo.  Writing the parameters with semicolons is
    the unambiguous form and is what the documentation recommends.
    """
    if isinstance(text, str):
        parts = [part.strip() for part in text.split(",")]
    else:
        parts = [str(part).strip() for part in text]

    specs: list[str] = []
    for token in parts:
        if not token:
            continue
        if specs and ":" not in token and "=" in token:
            specs[-1] = f"{specs[-1]},{token}"
            continue
        specs.append(token)
    if not specs:
        raise ValueError("no rules selected")
    for spec in specs:
        # Fail fast on a typo rather than half-way through a sweep.
        get_preset(parse_rule_spec(spec)[0])
    return specs


def _coerce(value: str) -> Any:
    """Best-effort scalar coercion for command-line overrides."""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
