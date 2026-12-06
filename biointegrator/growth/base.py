"""Growth layer contract: proposals, history and the atomic applier.

Three orthogonal layers principle
---------------------------------
A growth policy is **pure data production**.  It looks at a
:class:`RunHistory` (what happened) plus the current network, and returns a
:class:`GrowthProposal`: which neurons to add, which synapses to create, which
existing units to freeze, and which delays to re-align.  It never mutates the
network.  Mutation is performed by exactly one function,
:func:`apply_proposal`, which also validates the budget first.

That split is what makes growth testable (propose a structure and assert on the
proposal without running a simulation), auditable (every growth event is
recorded as a proposal plus the realized ids), and budget-safe (a proposal that
would exceed a limit is rejected *before* anything is created).

V1's equivalent was ``add_layer_to_network`` (``functions.py:619-642``), which
created neurons with no input initialisation and no learning rule attached, then
printed a greeting.  Here the initialisation and the wiring are part of the
proposal, so a grown unit is never born disconnected.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..cost.budget import Budget
from ..core.network import Network
from ..core.neuron import Neuron, Role
from ..core.params import NeuronParams
from ..core.synapse import Synapse, SynapseOrigin
from ..logging_setup import get_logger

__all__ = [
    "UnitOutcome",
    "EpochRecord",
    "RunHistory",
    "NeuronSpec",
    "SynapseSpec",
    "FreezeSpec",
    "GrowthProposal",
    "GrowthReport",
    "GrowthPolicy",
    "apply_proposal",
    "projected_violations",
]

_log = get_logger(__name__)

#: A synapse endpoint: an existing neuron id, or the :attr:`NeuronSpec.key` of a
#: neuron created by the same proposal.
Endpoint = "int | str"


@dataclass(frozen=True)
class UnitOutcome:
    """How one supervised unit behaved during one epoch.

    Attributes
    ----------
    unit_id:
        Neuron id.
    accuracy:
        Fraction of patterns the unit read out correctly.
    errors, trials:
        Raw counts behind :attr:`accuracy`.
    miss:
        The unit failed to fire for at least one pattern whose target was 1.
        V1 called this ``under`` and answered it with an excitatory unit.
    false_positive:
        The unit fired for at least one pattern whose target was 0.  V1 called
        this ``over`` and answered it with an inhibitory unit.
    fired:
        Whether the unit fired at all during the epoch.
    mean_rate:
        Mean readout-window firing rate; the prediction used by the graded rule.
    residual:
        Mean ``target - rate`` over the epoch's patterns.  This is the signal a
        cascade policy trains a new unit against.
    """

    unit_id: int
    accuracy: float
    errors: int = 0
    trials: int = 0
    miss: bool = False
    false_positive: bool = False
    fired: bool = False
    mean_rate: float = 0.0
    residual: float = 0.0

    @property
    def needs_help(self) -> bool:
        """``True`` when this unit is still making mistakes."""
        return self.errors > 0


@dataclass(frozen=True)
class EpochRecord:
    """Aggregate outcome of one training epoch."""

    epoch: int
    bit_accuracy: float
    case_accuracy: float
    per_unit: dict[int, UnitOutcome] = field(default_factory=dict)
    spikes_per_case: float = 0.0
    updates: int = 0
    growth_events: int = 0

    def unit(self, unit_id: int) -> UnitOutcome | None:
        """Outcome of one unit, or ``None`` if it was not supervised."""
        return self.per_unit.get(unit_id)


class RunHistory:
    """Everything a growth policy is allowed to look at.

    Deliberately a plain data structure: a policy can inspect it, and it can be
    serialised into a result directory, without either side knowing about the
    other's internals.
    """

    def __init__(self) -> None:
        self.epochs: list[EpochRecord] = []
        self.locked: set[int] = set()
        self.growth_proposals: list[GrowthReport] = []

    # ------------------------------------------------------------------ recording
    def record(self, record: EpochRecord) -> EpochRecord:
        """Append one epoch record and return it."""
        self.epochs.append(record)
        return record

    def record_growth(self, report: "GrowthReport") -> "GrowthReport":
        """Append one growth report and return it."""
        self.growth_proposals.append(report)
        return report

    def lock(self, unit_id: int) -> None:
        """Mark a unit as converged; growth and locking both skip locked units."""
        self.locked.add(unit_id)

    def unlock(self, unit_id: int) -> None:
        """Remove a unit from the locked set."""
        self.locked.discard(unit_id)

    # -------------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.epochs)

    @property
    def last(self) -> EpochRecord | None:
        """Most recent epoch record."""
        return self.epochs[-1] if self.epochs else None

    def recent(self, n: int | None = None) -> list[EpochRecord]:
        """The last ``n`` epoch records (all of them when ``n`` is ``None``)."""
        return self.epochs if n is None else self.epochs[-n:]

    def unit_history(self, unit_id: int) -> list[UnitOutcome]:
        """Every recorded outcome of one unit, in epoch order."""
        return [
            outcome
            for record in self.epochs
            if (outcome := record.unit(unit_id)) is not None
        ]

    def accuracies(self, unit_id: int) -> list[float]:
        """Accuracy trajectory of one unit."""
        return [outcome.accuracy for outcome in self.unit_history(unit_id)]

    def residual(self, unit_id: int) -> float:
        """Most recent residual of one unit (0 when unknown)."""
        outcome = self.last.unit(unit_id) if self.last else None
        return outcome.residual if outcome else 0.0

    def stalled(self, unit_id: int, patience: int, tolerance: float = 0.0) -> bool:
        """``True`` when a unit's accuracy has not improved for ``patience`` epochs.

        This is the trigger for greedy depth growth: keep training while the
        unit is still improving, and add capacity when it has plateaued.
        """
        if patience <= 0:
            return True
        history = self.accuracies(unit_id)
        if len(history) <= patience:
            return False
        return history[-1] <= max(history[:-patience]) + tolerance

    def best_bit_accuracy(self) -> float:
        """Highest mean bit accuracy seen so far."""
        return max((record.bit_accuracy for record in self.epochs), default=0.0)

    def failing_units(self, *, min_accuracy: float = 1.0) -> list[UnitOutcome]:
        """Outcomes of unsupervised-passing units, best first.

        Locked units and units already at ``min_accuracy`` are excluded.
        """
        if self.last is None:
            return []
        failing = [
            outcome
            for outcome in self.last.per_unit.values()
            if outcome.accuracy < min_accuracy and outcome.unit_id not in self.locked
        ]
        failing.sort(key=lambda outcome: (outcome.accuracy, outcome.unit_id))
        return failing

    def as_rows(self) -> list[dict[str, Any]]:
        """Flat per-epoch rows for CSV output."""
        rows: list[dict[str, Any]] = []
        for record in self.epochs:
            row: dict[str, Any] = {
                "epoch": record.epoch,
                "bit_accuracy": round(record.bit_accuracy, 6),
                "case_accuracy": round(record.case_accuracy, 6),
                "spikes_per_case": round(record.spikes_per_case, 4),
                "updates": record.updates,
                "growth_events": record.growth_events,
            }
            for unit_id, outcome in sorted(record.per_unit.items()):
                row[f"unit{unit_id}_accuracy"] = round(outcome.accuracy, 6)
            rows.append(row)
        return rows


# ------------------------------------------------------------------------ proposals
@dataclass(frozen=True)
class NeuronSpec:
    """A neuron a policy wants to create.

    ``key`` is a local name used by :class:`SynapseSpec` to refer to this neuron
    before it exists; the applier resolves it to the real id.
    """

    depth: int
    role: Role = Role.HIDDEN
    excitatory: bool = True
    threshold: float = 1.0
    label: str = ""
    key: str = ""
    delay_line_size: int | None = None
    params: NeuronParams | None = None
    frozen: bool = False
    tag: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", Role(self.role))
        if not self.key:
            object.__setattr__(
                self,
                "key",
                self.label or f"new_d{self.depth}_{'exc' if self.excitatory else 'inh'}",
            )


@dataclass(frozen=True)
class SynapseSpec:
    """A synapse a policy wants to create.

    ``pre`` and ``post`` are either existing neuron ids or the ``key`` of a
    :class:`NeuronSpec` in the same proposal.
    """

    pre: Any
    post: Any
    weight: float
    delay: int = 1
    sign: int | None = None
    plastic: bool = True
    origin: SynapseOrigin = SynapseOrigin.GROWN
    frozen: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", SynapseOrigin(self.origin))
        object.__setattr__(self, "weight", abs(float(self.weight)))
        if self.delay < 1:
            raise ValueError(f"a new synapse needs delay >= 1, got {self.delay}")


@dataclass(frozen=True)
class FreezeSpec:
    """What to freeze once a proposal has been applied.

    ``all_existing`` is the cascade-correlation semantic: everything that
    existed before this growth step stops being plastic, so the newly added unit
    cannot destroy the representation that was already learned.

    ``keep_outputs_plastic`` is the other half of that algorithm and is on by
    default: cascade correlation freezes the **feature extractors** and keeps
    re-fitting the **readout**.  Freezing the readout as well would leave the
    final cost frozen at whatever the random initial wiring happened to be,
    which is why the flag exists rather than a blanket freeze.
    """

    all_existing: bool = False
    keep_outputs_plastic: bool = True
    neurons: tuple[int, ...] = ()
    synapses: tuple[int, ...] = ()
    new_neuron_inputs: bool = False


@dataclass
class GrowthProposal:
    """A complete, atomic structural change."""

    reason: str = ""
    policy: str = "growth"
    new_neurons: list[NeuronSpec] = field(default_factory=list)
    new_synapses: list[SynapseSpec] = field(default_factory=list)
    #: Existing synapses to delete.  Pruning is deliberately expressed through
    #: the same proposal object as growth, so the two directions are symmetric
    #: and both go through the budget check.
    removed_synapses: tuple[int, ...] = ()
    freeze: FreezeSpec | None = None
    delay_updates: tuple[tuple[int, int], ...] = ()
    #: Epochs of residual-targeted warm-up the runner should perform before
    #: resuming normal training and freezing the new unit's inputs.
    warmup_epochs: int = 0
    #: Units whose residual should drive the warm-up, keyed by new-unit key.
    warmup_targets: dict[str, int] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """``True`` when this proposal changes nothing."""
        return not (
            self.new_neurons
            or self.new_synapses
            or self.removed_synapses
            or self.freeze
            or self.delay_updates
        )

    def counts(self) -> tuple[int, int]:
        """``(new neurons, new synapses)`` in this proposal."""
        return len(self.new_neurons), len(self.new_synapses)

    def describe(self) -> dict[str, Any]:
        """Serialisable summary."""
        return {
            "policy": self.policy,
            "reason": self.reason,
            "new_neurons": [spec.key for spec in self.new_neurons],
            "new_synapses": len(self.new_synapses),
            "removed_synapses": len(self.removed_synapses),
            "freeze_all_existing": bool(self.freeze and self.freeze.all_existing),
            "delay_updates": len(self.delay_updates),
            "warmup_epochs": self.warmup_epochs,
            "tags": dict(self.tags),
        }


@dataclass
class GrowthReport:
    """What actually happened when a proposal was applied."""

    proposal: GrowthProposal
    applied: bool
    new_neuron_ids: list[int] = field(default_factory=list)
    new_synapse_ids: list[int] = field(default_factory=list)
    removed_synapse_ids: list[int] = field(default_factory=list)
    frozen_neurons: int = 0
    frozen_synapses: int = 0
    delay_updates_applied: int = 0
    budget_violations: list[str] = field(default_factory=list)
    epoch: int = 0
    key_to_id: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def neurons_added(self) -> int:
        """Number of neurons created."""
        return len(self.new_neuron_ids)

    @property
    def synapses_added(self) -> int:
        """Number of synapses created."""
        return len(self.new_synapse_ids)

    @property
    def synapses_removed(self) -> int:
        """Number of synapses deleted."""
        return len(self.removed_synapse_ids)

    def as_row(self) -> dict[str, Any]:
        """Flat row for CSV output."""
        return {
            "epoch": self.epoch,
            "policy": self.proposal.policy,
            "applied": self.applied,
            "reason": self.proposal.reason,
            "neurons_added": self.neurons_added,
            "synapses_added": self.synapses_added,
            "synapses_removed": self.synapses_removed,
            "frozen_neurons": self.frozen_neurons,
            "frozen_synapses": self.frozen_synapses,
            "delay_updates": self.delay_updates_applied,
            "budget_violations": "; ".join(self.budget_violations),
        }

    def describe(self) -> dict[str, Any]:
        """Serialisable summary for the run manifest."""
        return {
            **self.proposal.describe(),
            "applied": self.applied,
            "epoch": self.epoch,
            "new_neuron_ids": list(self.new_neuron_ids),
            "new_synapse_ids": list(self.new_synapse_ids),
            "removed_synapse_ids": list(self.removed_synapse_ids),
            "frozen_neurons": self.frozen_neurons,
            "frozen_synapses": self.frozen_synapses,
            "delay_updates_applied": self.delay_updates_applied,
            "budget_violations": list(self.budget_violations),
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------------- applier
def projected_violations(
    network: Network,
    budget: Budget | None,
    *,
    extra_neurons: int = 0,
    extra_synapses: int = 0,
) -> list[str]:
    """Budget violations the network *would* have after a proposal.

    Violations are returned as data, never raised: the spec requires that a
    policy which exceeds its budget is reported, not silently truncated and not
    crashed.
    """
    if budget is None:
        return []
    violations: list[str] = []
    neurons = network.n_neurons + extra_neurons
    synapses = network.n_synapses + extra_synapses
    max_neurons = getattr(budget, "max_neurons", None)
    max_synapses = getattr(budget, "max_synapses", None)
    if max_neurons is not None and neurons > max_neurons:
        violations.append(f"neurons {neurons} exceeds max_neurons {max_neurons}")
    if max_synapses is not None and synapses > max_synapses:
        violations.append(f"synapses {synapses} exceeds max_synapses {max_synapses}")
    return violations


def apply_proposal(
    network: Network,
    proposal: GrowthProposal,
    *,
    budget: Budget | None = None,
    strict_budget: bool = True,
    epoch: int = 0,
) -> GrowthReport:
    """Realize a proposal in ``network`` and return a :class:`GrowthReport`.

    Parameters
    ----------
    strict_budget:
        When ``True`` (default) a proposal that would exceed the budget is
        rejected and nothing is created - the report records the violations and
        ``applied`` stays ``False``.  When ``False`` the change is applied and
        the violations are still reported.
    """
    report = GrowthReport(proposal=proposal, applied=False, epoch=epoch)
    if proposal.is_empty:
        report.notes.append("empty proposal")
        return report

    violations = projected_violations(
        network,
        budget,
        extra_neurons=len(proposal.new_neurons),
        extra_synapses=len(proposal.new_synapses),
    )
    report.budget_violations = violations
    if violations and strict_budget:
        report.notes.append("rejected: budget violation")
        _log.info(
            "growth rejected at epoch %d: %s", epoch, "; ".join(violations)
        )
        return report

    existing_neuron_ids = set(network.neurons)
    existing_synapse_ids = set(network.synapses)

    # 1. neurons
    for spec in proposal.new_neurons:
        if spec.key in report.key_to_id:
            raise ValueError(f"duplicate neuron spec key {spec.key!r} in proposal")
        neuron = network.add_neuron(
            spec.depth,
            spec.role,
            threshold=spec.threshold,
            excitatory=spec.excitatory,
            label=spec.label or spec.key,
            params=spec.params,
            frozen=spec.frozen,
            delay_line_size=spec.delay_line_size,
            tags={"grown_at_epoch": epoch, "proposal_policy": proposal.policy},
        )
        report.key_to_id[spec.key] = neuron.id
        report.new_neuron_ids.append(neuron.id)

    def resolve(endpoint: Any) -> int:
        """Turn an id or a proposal-local key into a real neuron id."""
        if isinstance(endpoint, str):
            if endpoint not in report.key_to_id:
                raise KeyError(
                    f"proposal references unknown neuron key {endpoint!r}; "
                    f"known keys: {sorted(report.key_to_id)}"
                )
            return report.key_to_id[endpoint]
        value = int(endpoint)
        if value not in existing_neuron_ids and value not in report.new_neuron_ids:
            raise KeyError(f"proposal references unknown neuron id {value}")
        return value

    # 2. synapses
    for spec in proposal.new_synapses:
        synapse = network.connect(
            resolve(spec.pre),
            resolve(spec.post),
            spec.weight,
            delay=spec.delay,
            sign=spec.sign,
            plastic=spec.plastic,
            frozen=spec.frozen,
            origin=spec.origin,
        )
        report.new_synapse_ids.append(synapse.id)

    # 2b. removals (pruning)
    for synapse_id in proposal.removed_synapses:
        if synapse_id in network.synapses:
            network.remove_synapse(synapse_id)
            report.removed_synapse_ids.append(synapse_id)
        else:
            report.notes.append(f"prune skipped: unknown synapse {synapse_id}")

    # 3. delay re-alignment (V1's "delay shift", made explicit)
    for synapse_id, new_delay in proposal.delay_updates:
        synapse = network.synapses.get(synapse_id)
        if synapse is None or new_delay < 1:
            continue
        if new_delay > network.neurons[synapse.pre].delay_line.size:
            report.notes.append(
                f"delay update skipped for synapse {synapse_id}: "
                f"{new_delay} exceeds its delay line"
            )
            continue
        if synapse.delay != new_delay:
            synapse.delay = new_delay
            report.delay_updates_applied += 1
        if synapse.id not in existing_synapse_ids:
            report.notes.append(
                f"delay update referenced a synapse created by this proposal ({synapse_id})"
            )

    # 4. freezing
    freeze = proposal.freeze
    if freeze is not None:
        if freeze.all_existing:
            readout_roles = {Role.OUTPUT, Role.READOUT}

            def is_readout(neuron_id: int) -> bool:
                return network.neurons[neuron_id].role in readout_roles

            for neuron_id in existing_neuron_ids:
                if freeze.keep_outputs_plastic and is_readout(neuron_id):
                    continue
                network.neurons[neuron_id].frozen = True
                report.frozen_neurons += 1
            for synapse_id in existing_synapse_ids:
                synapse = network.synapses[synapse_id]
                if freeze.keep_outputs_plastic and is_readout(synapse.post):
                    continue
                synapse.frozen = True
                report.frozen_synapses += 1
        report.frozen_synapses += network.freeze_ids(
            neuron_ids=freeze.neurons, synapse_ids=freeze.synapses
        )
        if freeze.new_neuron_inputs:
            targets = set(report.new_neuron_ids)
            stats = network.freeze(
                lambda item: isinstance(item, Synapse) and item.post in targets,
                neurons=False,
            )
            report.frozen_synapses += stats["synapses"]

    report.applied = bool(
        report.new_neuron_ids or report.new_synapse_ids or report.removed_synapse_ids
    )
    _log.info(
        "growth applied at epoch %d: +%d neurons, +%d synapses, -%d synapses, "
        "%d frozen synapses",
        epoch,
        report.neurons_added,
        report.synapses_added,
        report.synapses_removed,
        report.frozen_synapses,
    )
    return report


# -------------------------------------------------------------------------- policy
class GrowthPolicy(ABC):
    """Decides when and how to add structure.

    Implementations must be pure with respect to the network: :meth:`propose`
    returns a description, and :func:`apply_proposal` performs the mutation.
    """

    name: str = "growth"
    description: str = ""

    @abstractmethod
    def should_grow(self, history: RunHistory, budget: Budget | None = None) -> bool:
        """``True`` when a growth step is warranted right now."""

    @abstractmethod
    def propose(self, network: Network, history: RunHistory) -> GrowthProposal:
        """Describe the structural change to make."""

    def reset(self) -> None:
        """Clear any state carried across runs."""

    def describe(self) -> dict[str, Any]:
        """Serialisable description for the run manifest."""
        return {
            "name": self.name,
            "description": self.description,
            **{
                key: value
                for key, value in vars(self).items()
                if not key.startswith("_")
            },
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r}>"


def source_and_target_depths(network: Network) -> tuple[list[int], list[int]]:
    """Input depths and output depths of a layered network."""
    input_depths: list[int] = []
    output_depths: list[int] = []
    for depth, ids in sorted(network.layers.items()):
        roles = {network.neurons[nid].role for nid in ids}
        if Role.INPUT in roles:
            input_depths.append(depth)
        if Role.OUTPUT in roles:
            output_depths.append(depth)
    return input_depths, output_depths


def hidden_depth_for(network: Network) -> int:
    """Pick a depth for a new hidden unit: just before the shallowest output layer."""
    _inputs, outputs = source_and_target_depths(network)
    if not outputs:
        return max(network.layers) + 1 if network.layers else 1
    first_output = min(outputs)
    occupied = set(network.layers)
    candidate = first_output - 1
    while candidate in occupied and candidate > 0:
        candidate -= 1
    return candidate if candidate > 0 else 0


def iter_input_neurons(network: Network) -> Iterable[Neuron]:
    """Every input-role neuron, in engine order."""
    return network.neurons_in_role(Role.INPUT)


def initial_weight_range_default() -> tuple[float, float]:
    """The V1 growth-time input weight range, for reference in policies."""
    return (0.30, 0.60)
