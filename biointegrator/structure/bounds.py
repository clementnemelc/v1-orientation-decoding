"""Exact representational bounds for threshold networks on a truth table.

What this module claims
-----------------------
Given a finite Boolean instance -- a pattern matrix ``X`` and labels ``y`` --
this module decides **exactly**, by rational (``fractions.Fraction``)
Fourier-Motzkin elimination, whether

* a *single threshold unit* can realise ``y`` (:func:`is_linearly_separable`,
  :func:`separating_hyperplane`), which is a margin-``1`` linear program
  ``w . x + b >= +1`` for positive patterns and ``w . x + b <= -1`` for negative
  patterns over the rationals;
* a *single-hidden-layer threshold network with at most one hidden unit* can
  realise ``y`` (:func:`min_hidden_neurons`), by trying every hidden dichotomy
  the hidden unit could compute and testing linear separability of the targets
  in the augmented feature space ``(h(x), x_1..x_n)``.

The result is therefore the ``lower_bound`` side of the project's ``bound_gap``
metric: it says how many hidden units a *hand-wired, fully trainable, perfectly
converging* threshold network would need at minimum for that truth table.

What this module does NOT claim
-------------------------------
* It says nothing about spiking dynamics, membrane time constants, refractory
  periods, delays or temporally coded inputs.  The patterns here are static
  real-valued feature vectors, not spike trains, so a spiking network may need
  more units than the bound -- never fewer.
* It says nothing about what a local plasticity rule can *learn*, only about
  what the architecture can *represent*.  "We reached the lower bound" is a
  statement about capacity, not about trainability or about hardware cost.
* It does not bound multi-hidden-layer networks, recurrent networks, or
  networks whose units are not threshold units.

Textbook facts used as sanity anchors (not as the mechanism of the
computation)
--------------------------------------------------------------------
* A Boolean function that is not linearly separable cannot be computed by a
  single threshold unit -- the classical XOR/parity result of Minsky & Papert,
  *Perceptrons* (MIT Press, 1969).  The mechanism here is the exact feasibility
  test; that theorem is only why the test is worth running.
* One hidden threshold unit is a real but *small* extension.  Such a network
  computes ``sign(a * h(x) + w . x + b)`` with ``h(x) = sign(v . x + d)``, i.e.
  two affine pieces of the *same* orientation in ``x`` glued along the
  hyperplane ``v . x + d = 0``.  That is exactly the family
  :func:`min_hidden_neurons` enumerates for ``k = 1``, and it is why ``k = 1``
  has to be decided exhaustively rather than by intuition in either direction:

  - 3-bit parity *is* realisable with one hidden unit, as ``h(x) = [sum(x) <= 1]``
    followed by ``y = sign(4 * h + 2 * sum(x) - 5)``.  The module finds such a
    network, and ``biointegrator/tests/test_structure.py`` reconstructs that
    witness by hand and checks its margins.
  - Alternating labels along a line (``+ - + - +``) are *not* realisable with one
    hidden unit: a single hyperplane split leaves two intervals, and on each
    interval an affine function of one variable changes sign at most once, so at
    most two sign changes are possible where this instance has four.
* A single-hidden-layer threshold network can compute parity on ``n`` inputs
  with ``n - 1`` hidden units (the standard XOR-composition construction), so
  :func:`min_hidden_neurons` must never return more than ``n - 1`` on parity.
  That is used only as a cross-check on the enumeration, never as its
  mechanism.

Honesty about the undecided case
--------------------------------
Fourier-Motzkin elimination is doubly exponential in the worst case, so the
instance size is guarded (:data:`MAX_VARIABLES`, :data:`MAX_CONSTRAINTS`,
:data:`MAX_INTERMEDIATE_CONSTRAINTS`).  When a bound cannot be decided within
those guards, :func:`min_hidden_neurons` returns ``None`` -- "undecided" -- and
never guesses.  For ``k >= 2`` this module decides nothing at all: only the
``k = 0`` and ``k = 1`` cases are settled exactly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Final

from ..logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

__all__ = [
    "MAX_VARIABLES",
    "MAX_CONSTRAINTS",
    "MAX_INTERMEDIATE_CONSTRAINTS",
    "is_linearly_separable",
    "separating_hyperplane",
    "linear_dichotomies",
    "min_hidden_neurons",
    "bound_gap",
    "separability_report",
]

_log = get_logger(__name__)

#: Largest number of decision variables (features plus bias) the exact
#: elimination will attempt.
MAX_VARIABLES: Final[int] = 8

#: Largest number of margin constraints (i.e. patterns) the exact elimination
#: will attempt.
MAX_CONSTRAINTS: Final[int] = 40

#: Largest number of constraints an intermediate Fourier-Motzkin system may
#: reach before the instance counts as too large.  Without this cap the
#: quadratic pair-elimination could consume unbounded time and memory.
MAX_INTERMEDIATE_CONSTRAINTS: Final[int] = 2048

#: Default ceiling on the number of label vectors :func:`linear_dichotomies`
#: will enumerate (``2 ** n_patterns`` must not exceed it).
_DEFAULT_MAX_DICHOTOMIES: Final[int] = 4096

#: A linear inequality ``sum(coeffs[i] * var[i]) <= rhs``.
_Inequality = tuple[tuple[Fraction, ...], Fraction]

_UNIT: Final[Fraction] = Fraction(1)


class _GuardExceeded(ValueError):
    """Raised when an exact computation would exceed the module guards.

    Subclasses :class:`ValueError`, so callers that document a ``ValueError``
    for oversized instances see exactly that, while :func:`min_hidden_neurons`
    can catch it and report ``None`` ("undecided") instead of guessing.
    """


# ------------------------------------------------------------------ validation
def _to_fraction(value: Any) -> Fraction:
    """Convert a numeric value to an exact :class:`Fraction`.

    Parameters
    ----------
    value:
        ``int``, ``float``, ``Fraction``, ``Decimal`` or numpy scalar.

    Returns
    -------
    Fraction
        The exact rational value (floats are converted without rounding).

    Raises
    ------
    ValueError
        If the value is not a finite real number.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"expected a finite number, got {value!r}")
        return Fraction(value)
    if isinstance(value, bool):
        return Fraction(int(value))
    try:
        return Fraction(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a real number, got {value!r}") from exc


def _as_rows(patterns: Sequence[Sequence[int]] | np.ndarray) -> list[list[Fraction]]:
    """Validate a pattern matrix and convert it to exact rationals.

    Parameters
    ----------
    patterns:
        Two-dimensional array-like, one pattern per row.

    Returns
    -------
    list[list[Fraction]]
        The pattern matrix as exact rationals, in input order.

    Raises
    ------
    ValueError
        If the input is not a non-empty rectangular 2-D array of finite
        numbers.
    """
    raw = patterns.tolist() if hasattr(patterns, "tolist") else list(patterns)
    if not isinstance(raw, list):
        raise ValueError("patterns must be a 2-D array-like of numbers")
    if not raw:
        raise ValueError("patterns must contain at least one pattern")

    rows: list[list[Fraction]] = []
    width: int | None = None
    for index, row in enumerate(raw):
        if isinstance(row, (str, bytes)) or not isinstance(row, Iterable):
            raise ValueError(f"patterns[{index}] must be a sequence of numbers")
        values = [_to_fraction(value) for value in row]
        if not values:
            raise ValueError(f"patterns[{index}] has no features")
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise ValueError(
                f"patterns[{index}] has {len(values)} features, expected {width}"
            )
        rows.append(values)
    return rows


def _as_labels(targets: Sequence[int], n_patterns: int) -> list[int]:
    """Validate target labels and normalise them to ``+1`` / ``-1``.

    Parameters
    ----------
    targets:
        One label per pattern.  ``{0, 1}`` is normalised to ``{-1, +1}``;
        ``{-1, +1}`` is accepted directly.
    n_patterns:
        Number of patterns the labels must match.

    Returns
    -------
    list[int]
        Labels as ``+1`` (positive class) or ``-1`` (negative class).

    Raises
    ------
    ValueError
        If the number of labels does not match, or a label is neither
        ``0``/``1`` nor ``-1``/``+1``.
    """
    raw = list(targets)
    if len(raw) != n_patterns:
        raise ValueError(f"got {len(raw)} targets for {n_patterns} patterns")
    labels: list[int] = []
    for index, target in enumerate(raw):
        value = _to_fraction(target)
        if value == 1:
            labels.append(1)
        elif value == 0 or value == -1:
            labels.append(-1)
        else:
            raise ValueError(f"targets[{index}] must be 0/1 or -1/+1, got {target!r}")
    return labels


def _constraints(rows: list[list[Fraction]], labels: list[int]) -> list[_Inequality]:
    """Build the margin-``1`` constraint system of a classification problem.

    A positive pattern contributes ``-w . x - b <= -1`` and a negative pattern
    contributes ``w . x + b <= -1``; both are of the form ``a . v <= rhs`` with
    ``v = (w_1, ..., w_n, b)``.
    """
    system: list[_Inequality] = []
    for row, label in zip(rows, labels):
        if label > 0:
            coeffs = tuple([-value for value in row] + [-_UNIT])
        else:
            coeffs = tuple(row + [_UNIT])
        system.append((coeffs, -_UNIT))
    return system


# --------------------------------------------------- exact rational decision
def _prune(system: list[_Inequality]) -> list[_Inequality] | None:
    """Drop trivial / dominated constraints and normalise the rest.

    Each surviving constraint is scaled by a positive factor so that its first
    non-zero coefficient becomes ``+1`` or ``-1``; constraints that share a
    coefficient vector are then collapsed onto the tightest right-hand side.

    Parameters
    ----------
    system:
        A Fourier-Motzkin system.

    Returns
    -------
    list[_Inequality] | None
        The pruned system, or ``None`` when a constraint ``0 <= rhs`` with
        negative ``rhs`` proves the system infeasible.

    Notes
    -----
    The output order is the input order of the first occurrence of each
    coefficient vector, so the result is deterministic.
    """
    tightest: dict[tuple[Fraction, ...], Fraction] = {}
    for coeffs, rhs in system:
        pivot: Fraction | None = None
        for coefficient in coeffs:
            if coefficient != 0:
                pivot = abs(coefficient)
                break
        if pivot is None:
            if rhs < 0:
                return None
            continue
        canonical = tuple(coefficient / pivot for coefficient in coeffs)
        scaled_rhs = rhs / pivot
        previous = tightest.get(canonical)
        if previous is None or scaled_rhs < previous:
            tightest[canonical] = scaled_rhs
    return [(coeffs, rhs) for coeffs, rhs in tightest.items()]


def _eliminate(system: list[_Inequality], variable: int) -> list[_Inequality]:
    """Eliminate one variable from a system by Fourier-Motzkin combination.

    Every constraint whose ``variable`` coefficient is positive bounds the
    variable from above, every negative one from below; each upper/lower pair
    yields one constraint without that variable.  Combining ``p`` (upper,
    ``a_p > 0``) with ``q`` (lower, ``a_q < 0``) gives
    ``(a_p * a_qj - a_q * a_pj) . v <= a_p * c_q - a_q * c_p``.
    """
    upper: list[_Inequality] = []
    lower: list[_Inequality] = []
    kept: list[_Inequality] = []
    for coeffs, rhs in system:
        coefficient = coeffs[variable]
        if coefficient > 0:
            upper.append((coeffs, rhs))
        elif coefficient < 0:
            lower.append((coeffs, rhs))
        else:
            kept.append((coeffs, rhs))

    combined = kept
    for p_coeffs, p_rhs in upper:
        p_pivot = p_coeffs[variable]
        for q_coeffs, q_rhs in lower:
            q_pivot = q_coeffs[variable]
            coeffs = tuple(
                p_pivot * q_coeffs[index] - q_pivot * p_coeffs[index]
                for index in range(len(p_coeffs))
            )
            combined.append((coeffs, p_pivot * q_rhs - q_pivot * p_rhs))
    return combined


def _fm_solve(system: list[_Inequality], n_vars: int) -> list[Fraction] | None:
    """Solve ``system`` exactly over the rationals, or report infeasibility.

    Fourier-Motzkin elimination removes the variables one by one; the systems
    of every intermediate level are kept so a feasible point can be rebuilt by
    back-substitution (each variable is chosen inside the interval its own
    level allows, which the projection constraints guarantee to be non-empty).

    Parameters
    ----------
    system:
        Constraint system of the form ``a . v <= rhs``.
    n_vars:
        Number of variables (``len(coeffs)`` of every constraint).

    Returns
    -------
    list[Fraction] | None
        A feasible point, or ``None`` when the system is infeasible.

    Raises
    ------
    _GuardExceeded
        If the instance or an intermediate system exceeds the module guards
        (raised as :class:`ValueError`).
    """
    if n_vars > MAX_VARIABLES:
        raise _GuardExceeded(
            f"{n_vars} variables (features plus bias) exceed MAX_VARIABLES={MAX_VARIABLES}"
        )
    if len(system) > MAX_CONSTRAINTS:
        raise _GuardExceeded(
            f"{len(system)} constraints exceed MAX_CONSTRAINTS={MAX_CONSTRAINTS}"
        )

    levels: list[list[_Inequality]] = []
    current = _prune(system)
    if current is None:
        return None
    levels.append(current)
    for variable in range(n_vars):
        current = _prune(_eliminate(current, variable))
        if current is None:
            return None
        if len(current) > MAX_INTERMEDIATE_CONSTRAINTS:
            raise _GuardExceeded(
                f"Fourier-Motzkin elimination grew to {len(current)} constraints, "
                f"above MAX_INTERMEDIATE_CONSTRAINTS={MAX_INTERMEDIATE_CONSTRAINTS}"
            )
        levels.append(current)

    values: list[Fraction] = [Fraction(0)] * n_vars
    for variable in range(n_vars - 1, -1, -1):
        lower: Fraction | None = None
        upper: Fraction | None = None
        for coeffs, rhs in levels[variable]:
            coefficient = coeffs[variable]
            if coefficient == 0:
                continue
            rest = rhs - sum(
                coeffs[index] * values[index] for index in range(variable + 1, n_vars)
            )
            bound = rest / coefficient
            if coefficient > 0:
                upper = bound if upper is None or bound < upper else upper
            else:
                lower = bound if lower is None or bound > lower else lower
        if lower is None:
            values[variable] = upper if upper is not None else Fraction(0)
        elif upper is None:
            values[variable] = lower
        else:
            values[variable] = (lower + upper) / 2
    return values


def is_linearly_separable(
    patterns: Sequence[Sequence[int]] | np.ndarray,
    targets: Sequence[int],
) -> bool:
    """Decide exactly whether one threshold unit realises the given labels.

    The decision answers feasibility of the non-strict margin-``1`` system

    ``w . x + b >= +1`` for every positive pattern (target ``+1`` or ``1``) and
    ``w . x + b <= -1`` for every negative pattern (target ``-1`` or ``0``).

    The convention is deliberate and lossless: the strict/non-strict distinction
    does not change the decision, because a strict separator can always be
    rescaled so that every margin is at least one, and a margin-``1`` solution
    *is* a strict separator.  The computation is exact rational
    Fourier-Motzkin elimination -- no floating point is involved -- so XOR and
    parity are rejected for the right reason rather than because of tolerance.

    Parameters
    ----------
    patterns:
        ``(n_patterns, n_features)`` array-like of finite numbers.
    targets:
        One label per pattern, in ``{0, 1}`` or ``{-1, +1}``.

    Returns
    -------
    bool
        ``True`` if some ``(w, b)`` separates the two classes with margin one.
        The degenerate instance of identical targets is always separable
        (``w = 0``, ``b = +-1``).

    Raises
    ------
    ValueError
        If the input is malformed (empty, ragged, mismatched lengths,
        non-numeric or non-finite values, labels outside ``{0, 1, -1, +1}``),
        or if the instance exceeds :data:`MAX_VARIABLES` /
        :data:`MAX_CONSTRAINTS` / :data:`MAX_INTERMEDIATE_CONSTRAINTS`.
    """
    rows = _as_rows(patterns)
    labels = _as_labels(targets, len(rows))
    return _fm_solve(_constraints(rows, labels), len(rows[0]) + 1) is not None


def separating_hyperplane(
    patterns: Sequence[Sequence[int]] | np.ndarray,
    targets: Sequence[int],
) -> tuple[list[float], float] | None:
    """Return a separating hyperplane ``(w, b)``, or ``None`` if none exists.

    The witness is produced by the **exact** method, not by a perceptron: the
    rational solution of the margin-``1`` system is reconstructed from the
    Fourier-Motzkin elimination levels by back-substitution and then converted
    to :class:`float`.  Before returning, the witness is verified in exact
    rational arithmetic against every pattern, so a returned hyperplane really
    does satisfy ``y_i * (w . x_i + b) >= 1``; only the final conversion to
    binary floating point can perturb the margins by one rounding step.

    Parameters
    ----------
    patterns:
        ``(n_patterns, n_features)`` array-like of finite numbers.
    targets:
        One label per pattern, in ``{0, 1}`` or ``{-1, +1}``.

    Returns
    -------
    tuple[list[float], float] | None
        ``(weights, bias)`` with ``len(weights) == n_features``, or ``None``
        when the instance is not linearly separable.

    Raises
    ------
    ValueError
        If ``patterns`` / ``targets`` are malformed, or the instance exceeds
        the module guards (see :func:`is_linearly_separable`).
    """
    rows = _as_rows(patterns)
    labels = _as_labels(targets, len(rows))
    solution = _fm_solve(_constraints(rows, labels), len(rows[0]) + 1)
    if solution is None:
        return None

    weights = solution[:-1]
    bias = solution[-1]
    for row, label in zip(rows, labels):
        margin = sum(weight * value for weight, value in zip(weights, row)) + bias
        if (label > 0 and margin < 1) or (label < 0 and margin > -1):
            _log.error(
                "exact witness failed verification for pattern %s (margin %s); "
                "reporting no hyperplane",
                row,
                margin,
            )
            return None
    return [float(weight) for weight in weights], float(bias)


def _realizable_dichotomies(
    rows: list[list[Fraction]], max_dichotomies: int
) -> list[tuple[int, ...]]:
    """Enumerate the dichotomies of ``rows`` realisable by one threshold unit.

    Parameters
    ----------
    rows:
        Validated pattern matrix.
    max_dichotomies:
        Ceiling on ``2 ** n_patterns``.

    Returns
    -------
    list[tuple[int, ...]]
        Every realisable label vector as a tuple of ``0``/``1``, ordered by
        ascending integer encoding (bit ``i`` is the label of pattern ``i``).

    Raises
    ------
    _GuardExceeded
        If the enumeration or one of the decisions exceeds the module guards.
    """
    n_patterns = len(rows)
    total = 1 << n_patterns
    if total > max_dichotomies:
        raise _GuardExceeded(
            f"2**{n_patterns} = {total} label vectors exceed "
            f"max_dichotomies={max_dichotomies}"
        )

    n_vars = len(rows[0]) + 1
    found: list[tuple[int, ...]] = []
    for code in range(total):
        bits = tuple((code >> index) & 1 for index in range(n_patterns))
        labels = [1 if bit else -1 for bit in bits]
        if _fm_solve(_constraints(rows, labels), n_vars) is not None:
            found.append(bits)
    return found


def linear_dichotomies(
    patterns: Sequence[Sequence[int]] | np.ndarray,
    *,
    max_dichotomies: int = _DEFAULT_MAX_DICHOTOMIES,
) -> list[tuple[int, ...]]:
    """Every distinct label vector realisable by an affine threshold function.

    Parameters
    ----------
    patterns:
        ``(n_patterns, n_features)`` array-like of finite numbers.
    max_dichotomies:
        Refuse to enumerate more than this many candidate label vectors.

    Returns
    -------
    list[tuple[int, ...]]
        The realisable dichotomies as ``0``/``1`` tuples, in ascending integer
        encoding (so the order is deterministic and independent of any hash
        order).  By Cover's theorem, ``n_patterns`` points in general position
        have at most ``2 * sum_{i <= n_features} C(n_patterns - 1, i)``
        realisable dichotomies; the bound is tight for general position, and
        fewer dichotomies exist when the patterns are degenerate (collinear,
        duplicated).

    Raises
    ------
    ValueError
        If the inputs are malformed, if ``2 ** n_patterns`` exceeds
        ``max_dichotomies``, or if the instance exceeds the elimination guards.
    """
    if max_dichotomies < 1:
        raise ValueError(f"max_dichotomies must be positive, got {max_dichotomies}")
    rows = _as_rows(patterns)
    return _realizable_dichotomies(rows, max_dichotomies)


def min_hidden_neurons(
    patterns: Sequence[Sequence[int]] | np.ndarray,
    targets: Sequence[int],
    *,
    max_hidden: int = 1,
    max_patterns: int = 10,
) -> int | None:
    """Minimum number of hidden threshold units a truth table needs.

    Only ``k = 0`` and ``k = 1`` are decided exactly:

    ``k = 0``
        Realisable iff :func:`is_linearly_separable` holds -- one threshold
        unit, no hidden layer.
    ``k = 1``
        For every dichotomy ``h`` that a single hidden unit could compute on
        the patterns (all of :func:`linear_dichotomies`), test linear
        separability of the targets in the augmented features
        ``(h(x), x_1, ..., x_n)``.  A single-hidden-unit threshold network
        computes exactly ``y = sign(v . (h(x), x) + c)``, so this enumeration is
        exhaustive: it also covers networks in which the output unit receives
        the raw inputs directly, because those raw inputs are part of the
        augmented feature vector.  If no dichotomy works, no network with one
        hidden unit (or none) exists.
    ``k >= 2``
        Nothing is decided exactly, so the result is ``None`` (undecided)
        unless the ``k = 1`` failure already answers the caller's question,
        see below.

    Return value semantics
    ----------------------
    * ``0`` / ``1`` -- proven minimum, or ``max_hidden + 1`` when the module
      proves that no network with at most ``max_hidden`` hidden units exists
      (``2`` for ``max_hidden == 1``, ``1`` for ``max_hidden == 0``).  A
      returned integer is therefore always a *proven lower bound* on the true
      minimum, never a guess.
    * ``None`` -- undecided: the instance is larger than ``max_patterns``, or a
      Fourier-Motzkin / dichotomy guard was hit, or ``max_hidden >= 2`` was
      requested and the ``k = 2`` case cannot be decided exactly.

    Parameters
    ----------
    patterns:
        ``(n_patterns, n_features)`` array-like of finite numbers.
    targets:
        One label per pattern, in ``{0, 1}`` or ``{-1, +1}``.
    max_hidden:
        Largest hidden-unit count the caller wants decided.  ``0`` asks only
        "is it linearly separable?".
    max_patterns:
        Refuse to decide instances with more patterns than this.

    Returns
    -------
    int | None
        A proven lower bound on the number of hidden units, or ``None`` when
        the case is undecided.

    Raises
    ------
    ValueError
        If the arguments are malformed (bad shapes, labels or negative
        ``max_hidden`` / ``max_patterns``).
    """
    if max_hidden < 0:
        raise ValueError(f"max_hidden must be non-negative, got {max_hidden}")
    if max_patterns < 1:
        raise ValueError(f"max_patterns must be positive, got {max_patterns}")

    rows = _as_rows(patterns)
    labels = _as_labels(targets, len(rows))
    if len(rows) > max_patterns:
        _log.info(
            "min_hidden_neurons: %d patterns exceed max_patterns=%d; undecided",
            len(rows),
            max_patterns,
        )
        return None

    try:
        if _fm_solve(_constraints(rows, labels), len(rows[0]) + 1) is not None:
            return 0
        if max_hidden == 0:
            # No hidden unit suffices, so the minimum is at least one.
            return 1
        dichotomies = _realizable_dichotomies(rows, _DEFAULT_MAX_DICHOTOMIES)
        n_vars = len(rows[0]) + 2
        for hidden in dichotomies:
            augmented = [
                [Fraction(bit)] + row for bit, row in zip(hidden, rows)
            ]
            if _fm_solve(_constraints(augmented, labels), n_vars) is not None:
                return 1
    except _GuardExceeded as exc:
        _log.info("min_hidden_neurons: undecided (%s)", exc)
        return None

    if max_hidden == 1:
        # No network with zero or one hidden unit exists: the minimum is >= 2.
        return 2
    _log.info(
        "min_hidden_neurons: k>=2 is not decided exactly by this module; undecided"
    )
    return None


def bound_gap(learned_hidden_neurons: int, lower_bound: int | None) -> int | None:
    """Difference between an achieved and a proven-minimum hidden-unit count.

    Parameters
    ----------
    learned_hidden_neurons:
        Hidden units the learned circuit actually ended up with.
    lower_bound:
        Proven minimum (see :func:`min_hidden_neurons`), or ``None`` when the
        bound is unknown.

    Returns
    -------
    int | None
        ``learned_hidden_neurons - lower_bound``, or ``None`` when
        ``lower_bound`` is ``None``.  The raw value is returned even when it is
        negative: a negative gap means the learned network violates a proven
        lower bound, which is a bug signal that must not be hidden by clamping.
    """
    if lower_bound is None:
        return None
    return int(learned_hidden_neurons) - int(lower_bound)


def separability_report(
    patterns: Sequence[Sequence[int]] | np.ndarray,
    targets: Sequence[int],
) -> dict[str, Any]:
    """Flat report of the representational facts about one truth table.

    Parameters
    ----------
    patterns:
        ``(n_patterns, n_features)`` array-like of finite numbers.
    targets:
        One label per pattern, in ``{0, 1}`` or ``{-1, +1}``.

    Returns
    -------
    dict[str, Any]
        ``n_patterns``, ``n_inputs``, ``positive_count``, ``negative_count``,
        ``linearly_separable``, ``min_hidden_neurons`` (``None`` when
        undecided), ``n_dichotomies`` (``None`` when the enumeration exceeds
        the guard) and ``witness`` -- the separating hyperplane flattened to
        ``[w_1, ..., w_n, b]`` so the dictionary stays CSV-friendly, or ``None``
        when the instance is not linearly separable.

    Raises
    ------
    ValueError
        If the inputs are malformed or the instance exceeds the elimination
        guards (see :func:`is_linearly_separable`).
    """
    rows = _as_rows(patterns)
    labels = _as_labels(targets, len(rows))
    positives = sum(1 for label in labels if label > 0)

    witness = separating_hyperplane(rows, labels)
    try:
        n_dichotomies: int | None = len(
            _realizable_dichotomies(rows, _DEFAULT_MAX_DICHOTOMIES)
        )
    except _GuardExceeded as exc:
        _log.info("separability_report: dichotomy count undecided (%s)", exc)
        n_dichotomies = None

    return {
        "n_patterns": len(rows),
        "n_inputs": len(rows[0]),
        "positive_count": positives,
        "negative_count": len(rows) - positives,
        "linearly_separable": witness is not None,
        "min_hidden_neurons": min_hidden_neurons(rows, labels),
        "n_dichotomies": n_dichotomies,
        "witness": None if witness is None else [*witness[0], witness[1]],
    }
