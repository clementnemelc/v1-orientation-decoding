"""Training loop and per-run result record.

This module is what turns the three orthogonal layers into an experiment.  It
owns the epoch loop and nothing else: it drives the engine through
:func:`biointegrator.bench.tasks.run_trial`, tells the rule when to observe and
when to apply, tells the growth policy when to look at the history, and applies
whatever proposal comes back.  Because every one of those parts is supplied from
outside, changing the learning rule or the structure policy is a configuration
change - the actual point of the V2 refactor.

The V1 equivalent was a ``train_*.py`` script per experiment, each with its own
copy of the loop and its own hard-coded hyper-parameters (V1 debt D11).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..core.engine import PhaseOrder
from ..core.network import Network
from ..core.neuron import Role
from ..core.params import NeuronParams, SimParams, SynapseParams
from ..core.synapse import Synapse
from ..cost.budget import Budget, check_network_budget
from ..growth.base import (
    EpochRecord,
    GrowthPolicy,
    GrowthReport,
    RunHistory,
    UnitOutcome,
    apply_proposal,
)
from ..logging_setup import get_logger
from ..plasticity.base import CompositeRule, EpochContext, Rule, TrialContext, UpdateStats
from ..plasticity.readout import LocalReadoutRule
from ..plasticity.three_factor import ThreeFactorRule, TraceMode
from .tasks import ReadoutMode, Task, TaskEvaluation, run_trial

__all__ = ["TrainerConfig", "TrainingResult", "RunResult", "Trainer", "build_default_network"]

_log = get_logger(__name__)


@dataclass
class TrainerConfig:
    """Everything about *how* training runs, independent of rule and topology.

    Attributes
    ----------
    epochs:
        Maximum number of epochs.
    ticks:
        Trial length override; defaults to the task's own value.
    readout_ticks:
        Readout window override; defaults to the task's value.
    readout_mode:
        Decision convention; ``ANY_TICK`` is the V1 convention and the default.
    phase_order:
        **When the post-synaptic neuron receives its input.** The engine runs two
        waves per tick, so the order decides whether an inhibitory event is
        integrated in the same tick it is delivered (``INHIB_FIRST``, V1's
        behaviour, which makes the inhibitory path effectively one tick shorter)
        or together with the excitation on the following tick. ``EXC_FIRST``
        reverses the two waves and ``SIMULTANEOUS`` delivers everything in a
        single wave, where coincident excitation and inhibition cancel exactly.
        This is the reception-scheduling knob; the published full-adder solution
        depends on the default.
    target_accuracy:
        Accuracy at which a run is considered converged.
    stop_when_converged:
        Stop as soon as every output unit reaches ``target_accuracy``.
    lock_on_convergence:
        Lock units that reach ``target_accuracy`` so that growth and rules skip
        them (V1's "lock" mechanism).
    check_every:
        Evaluate and consider growth every ``check_every`` epochs (evaluation
        costs one full pass over the patterns).
    initial_hidden:
        Hidden units created before training starts.  ``0`` means "start with a
        direct input->output network", which is what V1 did.
    input_weight_range, output_weight_range:
        Initial direct-path weights for the initial network.
    direct_delay:
        Delay of the initial direct input->output synapses (V1 used 1, and
        shifted it to 2 on first growth).
    local_supervision:
        Turn on per-depth local readout heads using the task's intermediate
        targets (P3).  Requires the task to declare them.
    local_readout_lr, eta_local:
        Learning rate of the heads and of the local plasticity modulation.
    credit_hops:
        How many hops upstream the per-unit reward and target are propagated.
        V1 called its rule on each hidden unit and handed it the correctness of
        the single output unit it projected to, which is one hop; ``0`` restricts
        credit to the output units themselves (the "local rule with no routing"
        condition) and larger values generalise the same idea to deeper stacks.
    route_credit_to_hidden:
        When ``False``, hidden units receive no reward at all.  Kept as an
        explicit switch because "does credit routing matter?" is a real ablation.
    record_history:
        Keep per-epoch rows (needed for the report's convergence statistics).
    """

    epochs: int = 60
    ticks: int | None = None
    readout_ticks: int | None = None
    readout_mode: ReadoutMode = ReadoutMode.ANY_TICK
    phase_order: str = "INHIB_FIRST"
    target_accuracy: float = 1.0
    stop_when_converged: bool = True
    lock_on_convergence: bool = True
    check_every: int = 1
    initial_hidden: int = 0
    input_weight_range: tuple[float, float] = (0.30, 0.60)
    output_weight_range: tuple[float, float] = (0.30, 0.60)
    direct_delay: int = 1
    local_supervision: bool = False
    local_readout_lr: float = 0.1
    eta_local: float = 0.02
    credit_hops: int = 1
    route_credit_to_hidden: bool = True
    record_history: bool = True

    def effective_ticks(self, task: Task) -> int:
        """Trial length for ``task``."""
        return int(self.ticks if self.ticks is not None else task.ticks)

    def effective_readout_ticks(self, task: Task) -> int:
        """Readout window for ``task``."""
        return int(
            self.readout_ticks if self.readout_ticks is not None else task.readout_ticks
        )

    def __post_init__(self) -> None:
        """Normalise the enum-like fields so that a bad name fails immediately.

        Casing is accepted either way (``"inhib_first"`` and ``"INHIB_FIRST"`` are
        the same request) and an enum member may be passed directly, but an unknown
        name raises here rather than silently falling back to the default: quietly
        ignoring a requested reception schedule would make a whole column of results
        describe a different experiment than the one that was asked for.

        Note that ``str(member)`` on a ``str``-mixin enum yields
        ``"ReadoutMode.ANY_TICK"`` rather than the value, so an existing member is
        unwrapped through ``.value`` instead of being stringified.
        """
        self.readout_mode = (
            self.readout_mode
            if isinstance(self.readout_mode, ReadoutMode)
            else ReadoutMode(str(self.readout_mode).strip().lower())
        )
        self.phase_order = (
            PhaseOrder(self.phase_order).value
            if isinstance(self.phase_order, PhaseOrder)
            else PhaseOrder(str(self.phase_order).strip().upper()).value
        )


def build_default_network(
    task: Task,
    *,
    seed: int = 0,
    config: TrainerConfig | None = None,
    neuron_params: NeuronParams | None = None,
    params: SimParams | None = None,
    intermediate_depths: dict[int, int] | None = None,
) -> Network:
    """Build the initial network for a task: inputs, outputs, direct wiring.

    Layout (depths are explicit, never inferred from a label - V1 debt D3):

    * depth 0: the task's input units, role ``INPUT``;
    * depth 1: optional hidden units, role ``HIDDEN`` (``initial_hidden``, or as
      many as the task's intermediate targets need at that depth);
    * last depth: the task's output units, role ``OUTPUT``.

    Wiring: input->hidden, hidden->output and an optional direct input->output
    shortcut whose delay is ``config.direct_delay``.  Every unit is excitatory
    here: the initial network is meant to be a *neutral* starting point, and the
    inhibition that does the interesting work is created by the growth policy,
    which is also what V1 did.

    The tick behaviour comes from ``config.phase_order`` (see
    :class:`TrainerConfig`), so the reception schedule is part of the training
    configuration rather than baked into the engine call.
    """
    config = config or TrainerConfig()
    ticks = config.effective_ticks(task)
    sim_params = params or SimParams(
        ticks_per_trial=ticks,
        readout_ticks=config.effective_readout_ticks(task),
        phase_order=config.phase_order,
    )
    base = neuron_params or NeuronParams()
    net = Network(
        params=sim_params,
        neuron_params=base,
        synapse_params=SynapseParams(weight_min=0.0, weight_max=1.0, delay=1),
        seed=seed,
        name=f"{task.name}:initial",
    )

    inputs = net.add_neurons(
        task.n_inputs,
        0,
        Role.INPUT,
        threshold=base.threshold,
        label_prefix="Input",
        delay_line_size=max(base.delay_line_size, config.direct_delay),
    )
    hidden_count = config.initial_hidden
    if intermediate_depths:
        hidden_count = max(hidden_count, max(intermediate_depths.values(), default=0))
    hidden: list[Any] = []
    if hidden_count > 0:
        hidden = net.add_neurons(
            hidden_count,
            1,
            Role.HIDDEN,
            threshold=base.threshold,
            label_prefix="Hidden",
            delay_line_size=max(base.delay_line_size, 2),
        )
    output_depth = 2 if hidden else 1
    outputs = net.add_neurons(
        task.n_outputs,
        output_depth,
        Role.OUTPUT,
        threshold=base.threshold,
        label_prefix="Output",
        delay_line_size=max(base.delay_line_size, config.direct_delay),
    )

    if hidden:
        net.connect_layers(
            inputs,
            hidden,
            weight_range=config.input_weight_range,
            delay=1,
            round_decimals=2,
            origin="handwired",
        )
        net.connect_layers(
            hidden,
            outputs,
            weight_range=config.output_weight_range,
            delay=1,
            round_decimals=2,
            origin="handwired",
        )
        # The direct path is kept but delayed so that it is time-coherent with
        # the two-hop hidden path (V1's "delay shift" insight, applied up front).
        direct_delay = max(config.direct_delay, 2)
    else:
        direct_delay = config.direct_delay
    net.connect_layers(
        inputs,
        outputs,
        weight_range=config.input_weight_range,
        delay=direct_delay,
        round_decimals=2,
        origin="handwired",
    )
    return net


@dataclass
class TrainingResult:
    """Everything one (task, rule, growth, seed) run produced."""

    task: Task
    rule: Rule
    growth: GrowthPolicy | None
    network: Network
    seed: int
    history: RunHistory
    evaluation: TaskEvaluation
    config: TrainerConfig
    epochs_run: int = 0
    convergence_epoch: int | None = None
    locked_units: set[int] = field(default_factory=set)
    growth_reports: list[GrowthReport] = field(default_factory=list)
    budget_violations: list[str] = field(default_factory=list)
    wall_time_s: float = 0.0
    final_rule_stats: dict[str, Any] = field(default_factory=dict)
    local_readout: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def growth_name(self) -> str:
        """Name of the growth policy, or ``"none"``."""
        return self.growth.name if self.growth is not None else "none"

    @property
    def neurons_added(self) -> int:
        """Total neurons created by growth."""
        return sum(report.neurons_added for report in self.growth_reports)

    @property
    def synapses_added(self) -> int:
        """Total synapses created by growth."""
        return sum(report.synapses_added for report in self.growth_reports)

    def epoch_rows(self) -> list[dict[str, Any]]:
        """Per-epoch rows for a history file."""
        rows = self.history.as_rows()
        for row in rows:
            row["task"] = self.task.name
            row["rule"] = self.rule.name
            row["growth"] = self.growth_name
            row["seed"] = self.seed
        return rows

    def growth_rows(self) -> list[dict[str, Any]]:
        """One row per structural change."""
        rows = []
        for report in self.growth_reports:
            row = report.as_row()
            row["task"] = self.task.name
            row["rule"] = self.rule.name
            row["seed"] = self.seed
            rows.append(row)
        return rows


@dataclass
class RunResult:
    """The per-seed row of the comparison table (spec section 7).

    One object per ``(task, rule, seed)``; :class:`~biointergator.bench.report.Reporter`
    aggregates these into the ``mean / std / worst`` summary.
    """

    run_id: str
    seed: int
    task: str
    rule: str
    growth: str
    rule_kind: str = ""
    accuracy: float = 0.0
    accuracy_worst_bit: float = 0.0
    case_accuracy: float = 0.0
    learnable_synapse_ratio: float = 0.0
    learnable_synapses: int = 0
    neurons_total: int = 0
    neurons_hidden: int = 0
    layers: int = 0
    synapses: int = 0
    latency_ticks: int = 0
    spikes_per_case: float = 0.0
    convergence_epoch: int | None = None
    structure_jaccard: float | None = None
    bound_gap: int | None = None
    budget_violations: list[str] = field(default_factory=list)
    energy_proxy: float = 0.0
    epochs_run: int = 0
    neurons_added: int = 0
    synapses_added: int = 0
    growth_events: int = 0
    wall_time_s: float = 0.0
    notes: str = ""

    def as_row(self) -> dict[str, Any]:
        """Flat, scalar-only row for CSV output."""
        return {
            "run_id": self.run_id,
            "task": self.task,
            "rule": self.rule,
            "growth": self.growth,
            "rule_kind": self.rule_kind,
            "seed": self.seed,
            "accuracy": round(self.accuracy, 6),
            "accuracy_worst_bit": round(self.accuracy_worst_bit, 6),
            "case_accuracy": round(self.case_accuracy, 6),
            "learnable_synapse_ratio": round(self.learnable_synapse_ratio, 6),
            "learnable_synapses": self.learnable_synapses,
            "neurons_total": self.neurons_total,
            "neurons_hidden": self.neurons_hidden,
            "layers": self.layers,
            "synapses": self.synapses,
            "latency_ticks": self.latency_ticks,
            "spikes_per_case": round(self.spikes_per_case, 4),
            "convergence_epoch": "" if self.convergence_epoch is None else self.convergence_epoch,
            "structure_jaccard": ""
            if self.structure_jaccard is None
            else round(self.structure_jaccard, 6),
            "bound_gap": "" if self.bound_gap is None else self.bound_gap,
            "budget_violations": "; ".join(self.budget_violations),
            "energy_proxy": round(self.energy_proxy, 6),
            "epochs_run": self.epochs_run,
            "neurons_added": self.neurons_added,
            "synapses_added": self.synapses_added,
            "growth_events": self.growth_events,
            "wall_time_s": round(self.wall_time_s, 3),
            "notes": self.notes,
        }


class Trainer:
    """Runs one (task, rule, growth policy, seed) experiment.

    Parameters
    ----------
    task:
        The declarative problem.
    rule:
        The plasticity rule instance to drive.
    growth:
        Optional structure policy.
    budget:
        Optional resource budget; violations are reported, never raised.
    config:
        Training-loop configuration.
    seed:
        Seed for the network's own generator.
    network:
        Optional pre-built network (used by baselines and by tests).
    """

    def __init__(
        self,
        task: Task,
        rule: Rule,
        growth: GrowthPolicy | None = None,
        *,
        budget: Budget | None = None,
        config: TrainerConfig | None = None,
        seed: int = 0,
        network: Network | None = None,
        neuron_params: NeuronParams | None = None,
    ) -> None:
        self.task = task
        self.rule = rule
        self.growth = growth
        self.budget = budget
        self.config = config or TrainerConfig()
        self.seed = int(seed)
        self.neuron_params = neuron_params
        self.history = RunHistory()
        self.growth_reports: list[GrowthReport] = []
        #: ``EpochStats`` rows for epochs in which an epoch-level rule acted.
        self.epoch_rule_stats: list[dict[str, Any]] = []
        self._epoch_fired: set[int] = set()
        self._unit_errors: dict[int, int] = {}
        self._unit_trials: dict[int, int] = {}
        self._epoch_updates = 0
        self._local_rule: LocalReadoutRule | None = None

        self.ticks = self.config.effective_ticks(task)
        self.readout_ticks = self.config.effective_readout_ticks(task)
        self.network = network if network is not None else self._build_network()

    # ------------------------------------------------------------------- building
    def _build_network(self) -> Network:
        """Build the initial network, sizing hidden units for local supervision."""
        intermediate_depths: dict[int, int] = {}
        if self.config.local_supervision and self.task.intermediate_targets:
            intermediate_depths = {
                depth: (len(vectors[0]) if vectors else 0)
                for depth, vectors in self.task.intermediate_targets.items()
            }
        return build_default_network(
            self.task,
            seed=self.seed,
            config=self.config,
            neuron_params=self.neuron_params,
            intermediate_depths=intermediate_depths,
        )

    def _attach_local_readout(self) -> None:
        """Compose a local readout head rule when the task declares targets.

        The heads are added to the existing rule rather than replacing it, so a
        three-factor rule keeps doing the weight updates while the local error
        modulates them - the composition is a
        :class:`~biointegrator.plasticity.base.CompositeRule`.
        """
        targets = self.task.intermediate_targets
        if not (self.config.local_supervision and targets):
            return
        local_rule = LocalReadoutRule.build_for_task(
            self.network,
            targets,
            lr=self.config.local_readout_lr,
            eta_local=self.config.eta_local,
        )
        if isinstance(self.rule, CompositeRule):
            self.rule.rules.append(local_rule)
            self.rule.name = "+".join(rule.name for rule in self.rule.rules)
        else:
            self.rule = CompositeRule([self.rule, local_rule], name=f"{self.rule.name}+local")
        self._local_rule = local_rule

    # ---------------------------------------------------------------------- trial
    def _upstream_units(self, unit_ids: Iterable[int]) -> dict[int, list[int]]:
        """Map each direct pre-synaptic unit of ``unit_ids`` to the units it feeds.

        Input units are excluded (they have no incoming synapses to modulate) and
        readout units are never pushed *into* by this routing.
        """
        upstream: dict[int, list[int]] = {}
        for unit_id in unit_ids:
            for synapse in self.network.incoming_synapses(unit_id):
                pre = self.network.neurons[synapse.pre]
                if pre.role is Role.INPUT:
                    continue
                upstream.setdefault(synapse.pre, []).append(unit_id)
        return upstream

    def _route(
        self, signals: dict[int, float], hops: int
    ) -> dict[int, float]:
        """Propagate per-unit signals ``hops`` steps upstream, averaging fan-out.

        This is the generalisation of V1's credit assignment: V1 handed every
        hidden unit the correctness of the output unit it projected to, which is
        exactly one hop of this operation.  Averaging over several downstream
        units replaces V1's "take the first outgoing synapse" tie-break, which
        depended on wiring order rather than on meaning.
        """
        routed = dict(signals)
        frontier = dict(signals)
        for _ in range(max(0, hops)):
            if not frontier:
                break
            upstream = self._upstream_units(frontier.keys())
            frontier = {
                unit_id: sum(frontier[post] for post in posts) / len(posts)
                for unit_id, posts in upstream.items()
            }
            routed.update(frontier)
        return routed

    def _trial_context(self, pattern_index: int, epoch: int) -> TrialContext:
        """Build the rule's per-trial context for one pattern."""
        targets: dict[int, float] = {}
        outputs = self.network.output_neurons()
        pattern_targets = self.task.patterns[pattern_index][1]
        for index, neuron in enumerate(outputs):
            targets[neuron.id] = float(pattern_targets[index])
        if self.config.route_credit_to_hidden and self.config.credit_hops > 0:
            targets = self._route(targets, self.config.credit_hops)

        targets_by_depth: dict[int, dict[int, float]] = {}
        if self._local_rule is not None and self.task.intermediate_targets:
            for depth, vectors in self.task.intermediate_targets.items():
                vector = vectors[pattern_index]
                head = self._local_rule.heads.get(depth)
                if head is None:
                    continue
                targets_by_depth[depth] = {
                    neuron_id: float(vector[position])
                    for position, neuron_id in enumerate(head.source_ids[: head.n_targets])
                }

        return TrialContext(
            trial_index=pattern_index,
            ticks=self.ticks,
            readout_start=max(0, self.ticks - self.readout_ticks),
            readout_ticks=self.readout_ticks,
            targets=targets,
            targets_by_depth=targets_by_depth,
            epoch=epoch,
        )

    def _run_trial(self, pattern_index: int, epoch: int) -> UpdateStats:
        """One stimulus presentation: observe every tick, then apply the reward."""
        ctx = self._trial_context(pattern_index, epoch)
        self.rule.begin_trial(self.network, ctx)
        result = run_trial(
            self.network,
            self.task,
            pattern_index,
            ticks=self.ticks,
            readout_ticks=self.readout_ticks,
            mode=self.config.readout_mode,
            on_tick=lambda tick: self.rule.observe(self.network, tick),
        )
        self._epoch_fired.update(result.fired_ids)

        rewards_by_index = self.task.reward(result.readouts, result.targets)
        outputs = self.network.output_neurons()
        rewards = {
            outputs[index].id: value
            for index, value in rewards_by_index.items()
            if index < len(outputs)
        }
        # A locked unit has converged; V1 stopped updating it and stopped
        # updating the units that fed it, which is what dropping it here does.
        for unit_id in list(rewards):
            if unit_id in self.history.locked:
                del rewards[unit_id]
        if self.config.route_credit_to_hidden and self.config.credit_hops > 0:
            rewards = self._route(rewards, self.config.credit_hops)

        stats = self.rule.apply(self.network, rewards)
        self.rule.end_trial(self.network)

        for readout in result.readouts:
            self._unit_trials[readout.neuron_id] = self._unit_trials.get(readout.neuron_id, 0) + 1
            if not readout.correct:
                self._unit_errors[readout.neuron_id] = (
                    self._unit_errors.get(readout.neuron_id, 0) + 1
                )
        self._epoch_updates += stats.n_updates
        return stats

    # ------------------------------------------------------------------ warm-up
    def _run_residual_warmup(self, report: GrowthReport, epoch: int) -> None:
        """Train the new units' input weights against their target's residual (P2 step 2).

        The third factor is the residual itself, not a graded reward derived from
        a sign, so a dedicated rule instance with ``graded=False`` is used: the
        reward passed in *is* the third factor.
        """
        proposal = report.proposal
        if proposal.warmup_epochs <= 0 or not report.new_neuron_ids:
            return
        residual_rule = ThreeFactorRule(
            graded=False,
            use_baseline=False,
            trace_mode=TraceMode.DECAYING,
            eta=0.05,
            w_min=0.0,
            w_max=1.0,
            name="cascade_warmup",
            description="Residual-targeted warm-up of a newly grown unit's input weights.",
        )
        new_ids = set(report.new_neuron_ids)
        key_to_id = report.key_to_id
        unit_targets: dict[int, int] = {}
        for key, target_unit in proposal.warmup_targets.items():
            neuron_id = key_to_id.get(key)
            if neuron_id is not None:
                unit_targets[neuron_id] = target_unit
        if not unit_targets:
            return

        for warm_epoch in range(proposal.warmup_epochs):
            for pattern_index in range(self.task.n_patterns):
                ctx = self._trial_context(pattern_index, epoch + warm_epoch)
                residual_rule.begin_trial(self.network, ctx)
                result = run_trial(
                    self.network,
                    self.task,
                    pattern_index,
                    ticks=self.ticks,
                    readout_ticks=self.readout_ticks,
                    mode=self.config.readout_mode,
                    on_tick=lambda tick: residual_rule.observe(self.network, tick),
                )
                self._epoch_fired.update(result.fired_ids)
                rate_by_unit = {readout.neuron_id: readout for readout in result.readouts}
                rewards: dict[int, float] = {}
                for neuron_id, target_unit in unit_targets.items():
                    readout = rate_by_unit.get(target_unit)
                    if readout is None:
                        continue
                    rewards[neuron_id] = float(readout.target) - readout.rate
                residual_rule.apply(self.network, rewards)
                residual_rule.end_trial(self.network)

        if getattr(self.growth, "warmup_freeze_inputs", True):
            stats = self.network.freeze(
                lambda item: isinstance(item, Synapse) and item.post in new_ids,
                neurons=False,
            )
            report.notes.append(
                f"warm-up complete: {proposal.warmup_epochs} epochs, "
                f"{stats['synapses']} input synapses frozen"
            )

    # ---------------------------------------------------------------------- epoch
    def _run_epoch(self, epoch: int) -> tuple[EpochRecord, TaskEvaluation]:
        """One training epoch over every pattern, then the epoch-level hook.

        Returns the record together with the evaluation it was derived from, so
        the caller never has to re-evaluate (a full pass over the patterns is the
        dominant cost of an epoch for the larger tasks).
        """
        self._epoch_fired.clear()
        self._unit_errors.clear()
        self._unit_trials.clear()
        self._epoch_updates = 0

        for pattern_index in range(self.task.n_patterns):
            self._run_trial(pattern_index, epoch)

        error_by_unit = {
            unit_id: self._unit_errors.get(unit_id, 0) / self._unit_trials[unit_id]
            for unit_id in self._unit_trials
            if self._unit_trials[unit_id]
        }
        accuracy_by_unit = {unit_id: 1.0 - value for unit_id, value in error_by_unit.items()}
        epoch_ctx = EpochContext(
            epoch=epoch,
            fired=frozenset(self._epoch_fired),
            error_by_unit=error_by_unit,
            accuracy_by_unit=accuracy_by_unit,
            trials=self.task.n_patterns,
        )
        epoch_stats = self.rule.end_epoch(self.network, epoch_ctx)
        if epoch_stats.triggered_units or epoch_stats.n_synapses_scaled:
            self.epoch_rule_stats.append(epoch_stats.as_dict())

        evaluation = self.task.evaluate(
            self.network,
            ticks=self.ticks,
            readout_ticks=self.readout_ticks,
            mode=self.config.readout_mode,
        )
        return self._record(epoch, evaluation), evaluation

    def _record(self, epoch: int, evaluation: TaskEvaluation) -> EpochRecord:
        """Build the epoch record (and lock converged units)."""
        units: dict[int, UnitOutcome] = {}
        by_index = {
            readout.index: readout for readout in evaluation.patterns[0].readouts
        } if evaluation.patterns else {}
        for index, readout in by_index.items():
            neuron_id = readout.neuron_id
            accuracy = evaluation.per_bit_accuracy.get(index, 0.0)
            errors = 0
            miss = False
            false_positive = False
            fired_any = False
            rate_sum = 0.0
            residual = 0.0
            for pattern in evaluation.patterns:
                unit_readout = pattern.readouts[index] if index < len(pattern.readouts) else None
                if unit_readout is None:
                    continue
                if not unit_readout.correct:
                    errors += 1
                    if unit_readout.target == 1:
                        miss = True
                    else:
                        false_positive = True
                fired_any = fired_any or unit_readout.spikes_total > 0
                rate_sum += unit_readout.rate
                residual += unit_readout.target - unit_readout.rate
            trials = len(evaluation.patterns)
            units[neuron_id] = UnitOutcome(
                unit_id=neuron_id,
                accuracy=accuracy,
                errors=errors,
                trials=trials,
                miss=miss,
                false_positive=false_positive,
                fired=fired_any,
                mean_rate=rate_sum / trials if trials else 0.0,
                residual=residual / trials if trials else 0.0,
            )
            if (
                self.config.lock_on_convergence
                and accuracy >= self.config.target_accuracy
            ):
                self.history.lock(neuron_id)

        return self.history.record(
            EpochRecord(
                epoch=epoch,
                bit_accuracy=evaluation.mean_bit_accuracy,
                case_accuracy=evaluation.case_accuracy,
                per_unit=units,
                spikes_per_case=evaluation.spikes_per_case,
                updates=self._epoch_updates,
                growth_events=len(self.growth_reports),
            )
        )

    # ------------------------------------------------------------------ growth
    def _maybe_grow(self, epoch: int) -> GrowthReport | None:
        """Ask the growth policy for a proposal and apply it atomically."""
        if self.growth is None:
            return None
        if not self.growth.should_grow(self.history, self.budget, self.network):
            return None
        proposal = self.growth.propose(self.network, self.history)
        report = apply_proposal(
            self.network,
            proposal,
            budget=self.budget,
            strict_budget=True,
            epoch=epoch,
        )
        note = getattr(self.growth, "note_applied", None)
        if callable(note):
            note(report.applied)
        self.history.record_growth(report)
        self.growth_reports.append(report)
        if report.applied:
            self._run_residual_warmup(report, epoch)
        return report

    # ---------------------------------------------------------------------- main
    def run(self) -> TrainingResult:
        """Run the whole epoch loop and return everything it produced.

        The loop is deliberately small: train an epoch, evaluate, look at the
        history, maybe grow, maybe stop.  Every experiment in the project is this
        loop with different injected parts.
        """
        start = time.perf_counter()
        self._attach_local_readout()

        final_evaluation: TaskEvaluation | None = None
        epochs_run = 0
        convergence_epoch: int | None = None

        for epoch in range(self.config.epochs):
            self.network.sim.epoch = epoch
            record, evaluation = self._run_epoch(epoch)
            epochs_run = epoch + 1
            final_evaluation = evaluation
            _log.debug(
                "epoch %d: bit_acc=%.3f case_acc=%.3f",
                epoch,
                record.bit_accuracy,
                record.case_accuracy,
            )

            converged = self._converged()
            if converged and convergence_epoch is None:
                convergence_epoch = epoch
            if converged and self.config.stop_when_converged:
                break
            if self.config.check_every > 0 and (epoch + 1) % self.config.check_every == 0:
                report = self._maybe_grow(epoch)
                if report is not None and report.applied:
                    # Re-evaluate so the returned evaluation reflects new structure.
                    final_evaluation = self.task.evaluate(
                        self.network,
                        ticks=self.ticks,
                        readout_ticks=self.readout_ticks,
                        mode=self.config.readout_mode,
                    )

        if final_evaluation is None:
            final_evaluation = self.task.evaluate(
                self.network, ticks=self.ticks, mode=self.config.readout_mode
            )

        violations = (
            check_network_budget(self.budget, self.network).violations
            if self.budget is not None
            else []
        )
        local_stats = self._local_rule.describe() if self._local_rule is not None else None

        return TrainingResult(
            task=self.task,
            rule=self.rule,
            growth=self.growth,
            network=self.network,
            seed=self.seed,
            history=self.history,
            evaluation=final_evaluation,
            config=self.config,
            epochs_run=epochs_run,
            convergence_epoch=convergence_epoch,
            locked_units=set(self.history.locked),
            growth_reports=self.growth_reports,
            budget_violations=violations,
            wall_time_s=time.perf_counter() - start,
            local_readout=local_stats,
        )

    # -------------------------------------------------------------------- helpers
    def _converged(self) -> bool:
        """``True`` when every supervised unit has reached the target accuracy."""
        if self.history.last is None:
            return False
        units = self.history.last.per_unit.values()
        return bool(units) and all(
            outcome.accuracy >= self.config.target_accuracy for outcome in units
        )
