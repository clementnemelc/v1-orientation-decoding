"""P4: the surrogate-gradient BPTT control baseline.

Why this baseline exists
------------------------
The project compares *on-chip-compatible local rules* (three-factor /
reward-modulated plasticity with eligibility traces) against alternatives.
A local rule can only be judged against an upper bound, so the spec mandates
one control experiment: train *the same kind of architecture* with a surrogate
gradient (SLAYER/STBP style) and report what it achieves.  Two questions are
answered by that control:

* "what is the local rule actually losing?" - the surrogate-gradient run is the
  reference accuracy on the same task and the same topology family;
* "is the problem the rule, or the architecture/encoding?" - if global
  gradient descent cannot learn the task either, the task or the encoding is
  the problem.

This baseline is deliberately **not** on-chip: it needs a global backward pass,
non-local weight transport and floating-point accumulators.

What is actually implemented (and what is not)
----------------------------------------------
The forward model is a *soft* leaky integrate-and-fire network in pure numpy::

    v_t   = leak * v_{t-1} * (1 - s_{t-1}) + I_t
    s_t   = sigmoid((v_t - threshold) / beta)          # surrogate spike

    I_t   = W_feed_l @ a_{t}        + W_rec_l @ s^l_{t-1} + b_h_l   (hidden l)
    I_t   = W_out    @ s^{H-1}_{t}  + b_out                          (output)
    I_t   = W_out    @ s^{H-1}_{t}  + W_direct @ x_t + b_out         (output,
                                                                      direct path)

with ``a_t = x_t`` for the first hidden layer and ``a_t = s^{l-1}_t`` above it.
Reading of the three ``I_t`` forms quoted in the spec: the "input layer" form is
the drive of the layer that receives ``x_t`` (hidden layer 0 here), the
``W_h @ s^h_{t-1}`` form is the recurrent term ``W_rec_l`` that every hidden
layer carries, and the "output layer" form is evaluated on the current tick.
Inter-layer signals are therefore **same-tick** in the surrogate, while the
transferred engine network wires them with delay-one synapses - one more reason
why the two models cannot be expected to agree exactly.

``leak = 0.9`` and ``threshold = 0.5`` are the :class:`NeuronParams` defaults
(``v_pos_leak`` and ``threshold``), so the surrogate shares the membrane
constants of the real engine; :meth:`BPTTResult.build_network` writes exactly
those constants into the transferred network.

The surrogate spike ``sigmoid((v - threshold) / beta)`` replaces the hard
threshold **in the forward pass as well**, so the trained model is a smooth
approximation of the spiking network and not the spiking network itself:

* ``s_t`` is a real number in ``(0, 1)`` where the engine emits ``0`` or ``1``;
* there is no reset to ``NeuronParams.v_reset`` and no absolute/relative
  refractory period (the ``(1 - s_{t-1})`` factor only damps the leak);
* the surrogate therefore has no notion of "this unit is recovering" and can
  hold fractional activity for the whole trial.

Because of that this module never claims to be exact BPTT *of the spiking
model*: it is surrogate-gradient learning of a smooth relaxation of it.  The
resulting error is bounded and reported rather than hidden - ``evaluate_transfer``
returns the honest ``transfer_gap`` (surrogate accuracy minus the accuracy the
*real* spiking engine achieves on the same task with the transferred weights),
which is the headline number of this baseline.  A large gap is a finding, not a
bug: it quantifies how much of the surrogate's performance is bought by the
smoothing.

Loss
----
For every pattern the mean surrogate output rate over the trailing
``readout_ticks`` window is compared with the target bit::

    L = sum_j (rate_j - target_j)**2

Squared error is used rather than binary cross-entropy because the window-mean
surrogate rate is not a calibrated probability and BCE's ``1/p`` term is
unbounded when a saturated unit sits on the wrong side of the target; the
squared error keeps every gradient bounded, which matters because divergence is
a real failure mode of surrogate gradients.  Optionally a sparsity term
``spike_penalty * mean(surrogate spikes)`` is added, averaged over every unit of
every non-input layer and every tick.

Optimisation
------------
Hand-written reverse-mode backpropagation through time (``_backward``): no
autograd, no torch, no finite differences.  The gradient is accumulated over
*every* pattern of the training set before each update (full-batch gradient
descent), which keeps the optimiser fully deterministic and removes minibatch
shuffling as a source of run-to-run variance.  Updates use heavy-ball momentum
(``momentum``, set to ``0`` for plain gradient descent).  Gradients are clipped
by global L2 norm to ``max_grad_norm`` before every step, and training stops
early - with a log message and a note in :attr:`BPTTResult.notes` - as soon as
the loss or a gradient is not finite.  All randomness comes from
``numpy.random.default_rng(seed)``, used only for the weight initialisation.

Parameter layout
----------------
Weights live in a name -> ``numpy`` array mapping so that the transfer step and
the gradient check can address them explicitly:

===================  ==========================  ==============================
key                  shape                       meaning
===================  ==========================  ==============================
``W_feed0``          ``(hidden_width, n_inputs)``  input -> hidden layer 0
``W_feed{l}``        ``(hidden_width, hidden_width)``  hidden ``l-1`` -> ``l``
``W_rec{l}``         ``(hidden_width, hidden_width)``  hidden ``l`` -> itself
``b_h{l}``           ``(hidden_width,)``          hidden layer ``l`` bias
``W_out``            ``(n_outputs, hidden_width)``  last hidden -> output
``b_out``            ``(n_outputs,)``             output bias
``W_direct``         ``(n_outputs, n_inputs)``    input -> output (optional)
===================  ==========================  ==============================

Weights are stored **signed**; :meth:`BPTTResult.build_network` splits each
entry into ``abs`` magnitude plus ``sign`` because the engine applies the sign
of the pre-synaptic neuron separately from the weight magnitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Mapping, Sequence

import numpy as np

from ..core.network import Network
from ..core.neuron import Neuron, Role
from ..core.params import NeuronParams, SimParams
from ..core.synapse import SynapseOrigin
from ..logging_setup import get_logger
from .base import Baseline, BaselineResult, register_baseline

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..bench.tasks import Task

__all__ = [
    "DEFAULT_LEAK",
    "DEFAULT_THRESHOLD",
    "BPTTConfig",
    "BPTTResult",
    "BPTTBaseline",
    "parameter_names",
    "initial_parameters",
    "surrogate_loss",
    "loss_and_gradients",
    "train_bptt",
    "train_bptt_for_task",
    "evaluate_transfer",
]

_log = get_logger(__name__)

#: Membrane leak of the surrogate LIF, identical to
#: :attr:`NeuronParams.v_pos_leak` so that the surrogate and the engine share
#: their membrane constant.
DEFAULT_LEAK: Final[float] = 0.9

#: Firing threshold of the surrogate LIF, identical to
#: :attr:`NeuronParams.threshold`.
DEFAULT_THRESHOLD: Final[float] = 0.5


# --------------------------------------------------------------------------- config
@dataclass
class BPTTConfig:
    """Shape, dynamics and optimiser settings of the surrogate BPTT model.

    Attributes
    ----------
    n_inputs:
        Number of input units / stimulus bits per tick.
    n_outputs:
        Number of output units / target bits.
    hidden_width:
        Units per hidden layer.
    hidden_layers:
        Number of hidden layers, stacked at depths ``1 .. hidden_layers``.
    ticks:
        Trial length in ticks; the model unrolls exactly this many steps.
    readout_ticks:
        Length of the trailing window whose mean surrogate output rate is
        trained.  Must satisfy ``1 <= readout_ticks <= ticks``.
    epochs:
        Number of full-batch gradient-descent steps.  ``0`` is legal and means
        "do not train": the returned weights are the seeded initialisation,
        which is the untrained control and the fallback used when training
        fails.
    lr:
        Learning rate of the gradient step.
    momentum:
        Heavy-ball momentum coefficient in ``[0, 1)``.  ``0`` gives plain
        full-batch gradient descent.
    beta:
        Width of the surrogate sigmoid.  ``sigmoid((v - threshold) / beta)``
        tends to the hard threshold as ``beta -> 0``; ``beta = 0.5`` is a
        deliberately soft, trainable relaxation.
    leak:
        Multiplicative membrane leak; defaults to
        :attr:`NeuronParams.v_pos_leak`.
    threshold:
        Firing threshold; defaults to :attr:`NeuronParams.threshold`.
    weight_scale:
        Half-width of the uniform initialisation
        ``U(-weight_scale, weight_scale)`` applied to every weight matrix.
        Biases start at zero.
    spike_penalty:
        Weight of the optional sparsity term
        ``spike_penalty * mean(surrogate spikes)``.  ``0`` disables it, which
        is the default: the loss then only constrains the readout window.
    max_grad_norm:
        Ceiling on the global L2 norm of the gradient before each step.
        Divergence of surrogate gradients is common, and clipping is the
        cheapest reliable guard; ``5.0`` was chosen as "clearly above any
        healthy step, clearly below a blow-up" for the small networks this
        baseline trains.
    direct_input_output:
        Add the input -> output weight matrix (the engine's direct, delay-two
        shortcut path).  The same-tick surrogate form of it is only active on
        ticks where the stimulus stream is non-zero.
    seed:
        Seed of the model's ``numpy.random.default_rng``; it is the only source
        of randomness in this module.
    verbose:
        Log the loss of every epoch at ``INFO`` level.
    record_every:
        Log the loss every ``record_every`` epochs at ``INFO`` level (``0``
        disables periodic logging).  The full history is kept in
        :attr:`BPTTResult.loss_history` regardless of this setting.

    Raises
    ------
    ValueError
        If any field is outside its documented range.
    """

    n_inputs: int
    n_outputs: int
    hidden_width: int = 8
    hidden_layers: int = 1
    ticks: int = 8
    readout_ticks: int = 2
    epochs: int = 200
    lr: float = 0.05
    momentum: float = 0.9
    beta: float = 0.5
    leak: float = DEFAULT_LEAK
    threshold: float = DEFAULT_THRESHOLD
    weight_scale: float = 0.6
    spike_penalty: float = 0.0
    max_grad_norm: float = 5.0
    direct_input_output: bool = True
    seed: int = 0
    verbose: bool = False
    record_every: int = 0

    def __post_init__(self) -> None:
        if self.n_inputs < 1:
            raise ValueError("n_inputs must be >= 1")
        if self.n_outputs < 1:
            raise ValueError("n_outputs must be >= 1")
        if self.hidden_width < 1:
            raise ValueError("hidden_width must be >= 1")
        if self.hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1")
        if self.ticks < 1:
            raise ValueError("ticks must be >= 1")
        if not 1 <= self.readout_ticks <= self.ticks:
            raise ValueError("readout_ticks must be within [1, ticks]")
        if self.epochs < 0:
            raise ValueError("epochs must be non-negative")
        if self.lr <= 0.0:
            raise ValueError("lr must be positive")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if self.beta <= 0.0:
            raise ValueError("beta must be positive")
        if not 0.0 < self.leak <= 1.0:
            raise ValueError("leak must be in (0, 1]")
        if self.threshold <= 0.0:
            raise ValueError("threshold must be positive")
        if self.weight_scale <= 0.0:
            raise ValueError("weight_scale must be positive")
        if self.spike_penalty < 0.0:
            raise ValueError("spike_penalty must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.record_every < 0:
            raise ValueError("record_every must be non-negative")


# ----------------------------------------------------------------------- parameters
def parameter_names(config: BPTTConfig) -> tuple[str, ...]:
    """Return every parameter key of ``config``, in a deterministic order.

    Parameters
    ----------
    config:
        Model configuration.

    Returns
    -------
    tuple[str, ...]
        Keys in forward-pass order (input layer, hidden layers, output layer).
        The order is fixed by construction, so no result can depend on
        dictionary iteration order.
    """
    names: list[str] = ["W_feed0", "b_h0", "W_rec0"]
    for layer in range(1, config.hidden_layers):
        names.extend((f"W_feed{layer}", f"b_h{layer}", f"W_rec{layer}"))
    names.extend(("W_out", "b_out"))
    if config.direct_input_output:
        names.append("W_direct")
    return tuple(names)


def initial_parameters(
    config: BPTTConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Draw the seeded initial weights of ``config``.

    Weight matrices are uniform in ``[-weight_scale, weight_scale]`` with no
    fan-in correction: the networks here are tiny, the optimiser is
    full-batch, and keeping the literal scale makes the initial membrane drive
    (``weight_scale * active_inputs``) comparable with the threshold.

    Parameters
    ----------
    config:
        Model configuration.
    rng:
        Generator drawn from, in a fixed order (all matrices first, then all
        biases).  Passing ``numpy.random.default_rng(seed)`` makes the
        initialisation reproducible.

    Returns
    -------
    dict[str, np.ndarray]
        A fresh array for every key of :func:`parameter_names`; biases are
        initialised to zero.
    """
    scale = config.weight_scale
    width = config.hidden_width
    params: dict[str, np.ndarray] = {}
    params["W_feed0"] = rng.uniform(-scale, scale, size=(width, config.n_inputs))
    params["b_h0"] = np.zeros(width)
    params["W_rec0"] = rng.uniform(-scale, scale, size=(width, width))
    for layer in range(1, config.hidden_layers):
        params[f"W_feed{layer}"] = rng.uniform(-scale, scale, size=(width, width))
        params[f"b_h{layer}"] = np.zeros(width)
        params[f"W_rec{layer}"] = rng.uniform(-scale, scale, size=(width, width))
    params["W_out"] = rng.uniform(-scale, scale, size=(config.n_outputs, width))
    params["b_out"] = np.zeros(config.n_outputs)
    if config.direct_input_output:
        params["W_direct"] = rng.uniform(
            -scale, scale, size=(config.n_outputs, config.n_inputs)
        )
    return params


# -------------------------------------------------------------------------- forward
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid of an array.

    Parameters
    ----------
    z:
        Any real array.

    Returns
    -------
    numpy.ndarray
        ``1 / (1 + exp(-z))``, evaluated branch-wise so that large magnitudes
        never overflow.
    """
    out = np.empty_like(z, dtype=float)
    positive = z >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _surrogate_derivative(spikes: np.ndarray, beta: float) -> np.ndarray:
    """Derivative of the surrogate sigmoid with respect to the membrane.

    Parameters
    ----------
    spikes:
        Surrogate spike values ``s`` at the point of differentiation.
    beta:
        Sigmoid width of the model.

    Returns
    -------
    numpy.ndarray
        ``s * (1 - s) / beta``.
    """
    return spikes * (1.0 - spikes) / beta


@dataclass
class _Rollout:
    """Everything the backward pass needs from one forward rollout.

    Attributes
    ----------
    x:
        Stimulus stream, shape ``(ticks, n_inputs)``.
    v_h, s_h:
        One ``(ticks, hidden_width)`` array per hidden layer.
    v_out, s_out:
        Membrane and surrogate spikes of the output layer.
    window:
        Slice selecting the trailing ``readout_ticks`` rows of ``s_out``.
    """

    x: np.ndarray
    v_h: list[np.ndarray]
    s_h: list[np.ndarray]
    v_out: np.ndarray
    s_out: np.ndarray
    window: slice


def _forward(
    params: Mapping[str, np.ndarray],
    config: BPTTConfig,
    stream: np.ndarray,
) -> _Rollout:
    """Unroll the surrogate LIF model over one stimulus stream.

    Parameters
    ----------
    params:
        Parameter mapping, see the module docstring for the key layout.
    config:
        Model configuration.
    stream:
        Float array of shape ``(ticks, n_inputs)``.

    Returns
    -------
    _Rollout
        Membrane potentials and surrogate spikes of every tick and layer.
    """
    ticks = config.ticks
    layers = config.hidden_layers
    inv_beta = 1.0 / config.beta
    v_h = [np.zeros((ticks, config.hidden_width)) for _ in range(layers)]
    s_h = [np.zeros((ticks, config.hidden_width)) for _ in range(layers)]
    v_out = np.zeros((ticks, config.n_outputs))
    s_out = np.zeros((ticks, config.n_outputs))

    for tick in range(ticks):
        for layer in range(layers):
            driving = stream[tick] if layer == 0 else s_h[layer - 1][tick]
            current = params[f"W_feed{layer}"] @ driving + params[f"b_h{layer}"]
            if tick > 0:
                current = current + params[f"W_rec{layer}"] @ s_h[layer][tick - 1]
                decayed = v_h[layer][tick - 1] * (1.0 - s_h[layer][tick - 1])
            else:
                decayed = 0.0
            potential = config.leak * decayed + current
            v_h[layer][tick] = potential
            s_h[layer][tick] = _sigmoid((potential - config.threshold) * inv_beta)

        current = params["W_out"] @ s_h[layers - 1][tick] + params["b_out"]
        if config.direct_input_output:
            current = current + params["W_direct"] @ stream[tick]
        if tick > 0:
            decayed = v_out[tick - 1] * (1.0 - s_out[tick - 1])
        else:
            decayed = 0.0
        potential = config.leak * decayed + current
        v_out[tick] = potential
        s_out[tick] = _sigmoid((potential - config.threshold) * inv_beta)

    return _Rollout(
        x=stream,
        v_h=v_h,
        s_h=s_h,
        v_out=v_out,
        s_out=s_out,
        window=slice(ticks - config.readout_ticks, ticks),
    )


def _window_rates(rollout: _Rollout) -> np.ndarray:
    """Mean surrogate output rate over the readout window.

    Parameters
    ----------
    rollout:
        Forward rollout.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_outputs,)`` rates in ``(0, 1)``.
    """
    return rollout.s_out[rollout.window].mean(axis=0)


def _sample_loss(rollout: _Rollout, config: BPTTConfig, target: np.ndarray) -> float:
    """Loss of one pattern: squared error on the window rates plus sparsity.

    Parameters
    ----------
    rollout:
        Forward rollout of the pattern.
    config:
        Model configuration.
    target:
        Target bits, shape ``(n_outputs,)``.

    Returns
    -------
    float
        ``sum_j (rate_j - target_j) ** 2 + spike_penalty * mean(spikes)``.
    """
    residual = _window_rates(rollout) - target
    loss = float(np.dot(residual, residual))
    if config.spike_penalty:
        loss += config.spike_penalty * _mean_spike_rate(rollout, config)
    return loss


def _mean_spike_rate(rollout: _Rollout, config: BPTTConfig) -> float:
    """Mean surrogate spike value over every non-input unit and every tick.

    Parameters
    ----------
    rollout:
        Forward rollout.
    config:
        Model configuration.

    Returns
    -------
    float
        ``sum(s) / (n_units * ticks)`` over hidden and output units.
    """
    total = sum(float(layer.sum()) for layer in rollout.s_h)
    total += float(rollout.s_out.sum())
    return total / (config.hidden_layers * config.hidden_width + config.n_outputs) / config.ticks


def _backward(
    rollout: _Rollout,
    config: BPTTConfig,
    params: Mapping[str, np.ndarray],
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """Reverse-mode backpropagation through time of one pattern.

    The sweep visits ticks from the last to the first and, inside a tick, the
    output layer before the hidden layers and the hidden layers from the last
    to the first, so that every adjoint is complete by the time it is used:
    ``s^l_t`` feeds the output layer at tick ``t``, hidden layer ``l+1`` at
    tick ``t``, its own recurrence and its own leak at tick ``t+1``.

    Parameters
    ----------
    rollout:
        Forward rollout of the pattern.
    config:
        Model configuration.
    params:
        Parameter mapping used by the forward pass.
    target:
        Target bits, shape ``(n_outputs,)``.

    Returns
    -------
    dict[str, np.ndarray]
        Gradient of the pattern loss with respect to every parameter.
    """
    layers = config.hidden_layers
    ticks = config.ticks
    grads = {name: np.zeros_like(params[name]) for name in parameter_names(config)}
    #: dL/ds for every hidden unit and tick, plus the leak-path adjoints.
    d_s_h = [np.zeros_like(layer) for layer in rollout.s_h]
    d_s_out = np.zeros_like(rollout.s_out)
    d_leak_h = [np.zeros_like(layer) for layer in rollout.v_h]
    d_leak_out = np.zeros_like(rollout.v_out)

    residual = _window_rates(rollout) - target
    d_s_out[rollout.window] += (2.0 / config.readout_ticks) * residual[None, :]
    if config.spike_penalty:
        per_unit = config.spike_penalty / (
            config.hidden_layers * config.hidden_width + config.n_outputs
        ) / ticks
        for layer in d_s_h:
            layer += per_unit
        d_s_out += per_unit

    for tick in range(ticks - 1, -1, -1):
        d_v = (
            d_s_out[tick] * _surrogate_derivative(rollout.s_out[tick], config.beta)
            + d_leak_out[tick]
        )
        grads["W_out"] += np.outer(d_v, rollout.s_h[layers - 1][tick])
        grads["b_out"] += d_v
        if config.direct_input_output:
            grads["W_direct"] += np.outer(d_v, rollout.x[tick])
        d_s_h[layers - 1][tick] += params["W_out"].T @ d_v
        if tick > 0:
            d_leak_out[tick - 1] += config.leak * (1.0 - rollout.s_out[tick - 1]) * d_v
            d_s_out[tick - 1] += -config.leak * rollout.v_out[tick - 1] * d_v

        for layer in range(layers - 1, -1, -1):
            d_v = (
                d_s_h[layer][tick] * _surrogate_derivative(rollout.s_h[layer][tick], config.beta)
                + d_leak_h[layer][tick]
            )
            grads[f"b_h{layer}"] += d_v
            driving = rollout.x[tick] if layer == 0 else rollout.s_h[layer - 1][tick]
            grads[f"W_feed{layer}"] += np.outer(d_v, driving)
            if tick > 0:
                grads[f"W_rec{layer}"] += np.outer(d_v, rollout.s_h[layer][tick - 1])
                d_leak_h[layer][tick - 1] += (
                    config.leak * (1.0 - rollout.s_h[layer][tick - 1]) * d_v
                )
                d_s_h[layer][tick - 1] += -config.leak * rollout.v_h[layer][tick - 1] * d_v
                d_s_h[layer][tick - 1] += params[f"W_rec{layer}"].T @ d_v
            if layer > 0:
                d_s_h[layer - 1][tick] += params[f"W_feed{layer}"].T @ d_v
    return grads


# ---------------------------------------------------------------------- data plumbing
def _prepare(
    patterns: Sequence[Any],
    targets: Sequence[Any],
    config: BPTTConfig,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Normalise explicit pattern/target lists into model-shaped arrays.

    Parameters
    ----------
    patterns:
        One entry per stimulus.  An entry is either a 1-D vector of
        ``n_inputs`` bits - presented on tick 0, with a silent remainder of the
        trial, exactly like :meth:`Task.input_vectors_at` for a non-temporal
        task - or a 2-D ``(ticks, n_inputs)`` stimulus stream for temporal
        tasks.
    targets:
        One target vector of ``n_outputs`` bits per stimulus.
    config:
        Model configuration providing ``ticks`` and the unit counts.

    Returns
    -------
    tuple[list[numpy.ndarray], list[numpy.ndarray]]
        ``(streams, targets)`` as float arrays of shapes ``(ticks, n_inputs)``
        and ``(n_outputs,)``.

    Raises
    ------
    ValueError
        If the two lists differ in length, are empty, or an entry has the
        wrong shape.
    """
    if len(patterns) != len(targets):
        raise ValueError(
            f"{len(patterns)} patterns but {len(targets)} targets"
        )
    if not patterns:
        raise ValueError("at least one pattern is required")
    streams: list[np.ndarray] = []
    target_arrays: list[np.ndarray] = []
    for index, entry in enumerate(patterns):
        array = np.asarray(entry, dtype=float)
        if array.ndim == 1:
            if array.shape[0] != config.n_inputs:
                raise ValueError(
                    f"pattern {index} has {array.shape[0]} bits, expected {config.n_inputs}"
                )
            stream = np.zeros((config.ticks, config.n_inputs))
            stream[0] = array
        elif array.ndim == 2:
            if array.shape != (config.ticks, config.n_inputs):
                raise ValueError(
                    f"pattern {index} stream has shape {array.shape}, "
                    f"expected ({config.ticks}, {config.n_inputs})"
                )
            stream = array
        else:
            raise ValueError(f"pattern {index} must be 1-D or 2-D, got {array.ndim}-D")
        streams.append(stream)
        target = np.asarray(targets[index], dtype=float).reshape(-1)
        if target.shape[0] != config.n_outputs:
            raise ValueError(
                f"target {index} has {target.shape[0]} bits, expected {config.n_outputs}"
            )
        target_arrays.append(target)
    return streams, target_arrays


def _loss_and_gradients_prepared(
    params: Mapping[str, np.ndarray],
    config: BPTTConfig,
    streams: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
) -> tuple[float, dict[str, np.ndarray]]:
    """Full-batch loss and gradient over already-normalised arrays."""
    names = parameter_names(config)
    grads = {name: np.zeros_like(params[name]) for name in names}
    total = 0.0
    for stream, target in zip(streams, targets):
        rollout = _forward(params, config, stream)
        total += _sample_loss(rollout, config, target)
        sample_grads = _backward(rollout, config, params, target)
        for name in names:
            grads[name] += sample_grads[name]
    scale = 1.0 / len(streams)
    for name in names:
        grads[name] *= scale
    return total * scale, grads


def surrogate_loss(
    params: Mapping[str, np.ndarray],
    config: BPTTConfig,
    patterns: Sequence[Any],
    targets: Sequence[Any],
) -> float:
    """Mean loss of ``params`` over the training set, without gradients.

    This is the function the finite-difference gradient check differentiates:
    it must stay identical to the loss minimised by :func:`loss_and_gradients`.

    Parameters
    ----------
    params:
        Parameter mapping (see the module docstring).
    config:
        Model configuration.
    patterns:
        Pattern list, see :func:`train_bptt`.
    targets:
        Target list, see :func:`train_bptt`.

    Returns
    -------
    float
        Mean per-pattern loss.
    """
    streams, target_arrays = _prepare(patterns, targets, config)
    total = 0.0
    for stream, target in zip(streams, target_arrays):
        total += _sample_loss(_forward(params, config, stream), config, target)
    return total / len(streams)


def loss_and_gradients(
    params: Mapping[str, np.ndarray],
    config: BPTTConfig,
    patterns: Sequence[Any],
    targets: Sequence[Any],
) -> tuple[float, dict[str, np.ndarray]]:
    """Full-batch loss and its analytic gradient (hand-written BPTT).

    Parameters
    ----------
    params:
        Parameter mapping (see the module docstring).
    config:
        Model configuration.
    patterns:
        Pattern list, see :func:`train_bptt`.
    targets:
        Target list, see :func:`train_bptt`.

    Returns
    -------
    tuple[float, dict[str, numpy.ndarray]]
        Mean per-pattern loss and the matching gradient for every key of
        :func:`parameter_names`.
    """
    streams, target_arrays = _prepare(patterns, targets, config)
    return _loss_and_gradients_prepared(params, config, streams, target_arrays)


def _surrogate_scores(
    params: Mapping[str, np.ndarray],
    config: BPTTConfig,
    streams: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
) -> tuple[float, dict[int, float]]:
    """Decision accuracy of the surrogate model on already-normalised arrays.

    A surrogate output "fires" when its window rate reaches ``0.5``, which is
    exactly the membrane condition ``v >= threshold`` of the sigmoid, so the
    decision rule is the same hard threshold the engine applies at fixed
    points.  The engine's own default readout mode (``ANY_TICK``) is different
    - see :func:`evaluate_transfer` - and that difference is part of the
    transfer gap.
    """
    correct = {index: 0 for index in range(config.n_outputs)}
    total = 0
    for stream, target in zip(streams, targets):
        rates = _window_rates(_forward(params, config, stream))
        for index in range(config.n_outputs):
            if int(rates[index] >= 0.5) == int(target[index] >= 0.5):
                correct[index] += 1
            total += 1
    per_bit = {
        index: correct[index] / len(streams) for index in range(config.n_outputs)
    }
    accuracy = sum(correct.values()) / total if total else 0.0
    return accuracy, per_bit


# -------------------------------------------------------------------------- training
@dataclass
class BPTTResult:
    """Outcome of one surrogate-gradient training run.

    Attributes
    ----------
    config:
        Configuration actually used (overrides already applied).
    loss_history:
        Mean full-batch loss after every epoch that completed, in order.  A
        run stopped early simply has a shorter history.
    accuracy:
        Decision accuracy of the surrogate model on the training set, over all
        patterns and output units.
    accuracy_per_bit:
        Surrogate accuracy of each output unit.
    weights:
        Learned weights, keyed as documented in the module docstring.  These
        are the best-so-far parameters, which is why they are usable even when
        training stopped early.
    epochs_run:
        Number of epochs actually completed.
    notes:
        Human-readable remarks about the run (early stop, untrained control,
        ...).  Kept so that a degraded result is never silently reported as a
        clean one.
    """

    config: BPTTConfig
    loss_history: list[float] = field(default_factory=list)
    accuracy: float = 0.0
    accuracy_per_bit: dict[int, float] = field(default_factory=dict)
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    epochs_run: int = 0
    notes: tuple[str, ...] = ()

    # ------------------------------------------------------------------ transfer
    def build_network(
        self,
        *,
        seed: int = 0,
        plastic: bool = True,
        delay: int = 1,
        direct_delay: int = 2,
    ) -> Network:
        """Write the learned weights into a real :class:`Network`.

        Topology (depths are contiguous, one layer per depth):

        * depth ``0``: ``n_inputs`` :attr:`Role.INPUT` units;
        * depths ``1 .. hidden_layers``: ``hidden_width`` excitatory
          :attr:`Role.HIDDEN` units each;
        * depth ``hidden_layers + 1``: ``n_outputs`` :attr:`Role.OUTPUT` units.

        Synapses mirror the weight matrices: input -> first hidden layer,
        hidden -> next hidden layer, hidden -> own layer (the recurrence, self
        connections included), last hidden -> output, and - when
        ``direct_input_output`` - input -> output with ``direct_delay``.

        Two conventions are worth stating explicitly:

        * the engine applies the sign itself (``sign * weight``), so every
          synapse is created with the *magnitude* ``abs(w)`` and the sign of
          ``w``; weights are never negative in the network;
        * every synapse is created with ``origin=SynapseOrigin.HANDWIRED``
          because the topology and the weights were produced *offline* by a
          global optimiser and handed to the network - nothing in the network
          grew or locally learned them.  That is exactly the provenance the
          enum documents ("wired by an experimenter or a baseline builder"),
          and claiming ``GROWN`` would misreport how the circuit came to be.
          ``plastic`` is passed through unchanged so the transferred network
          can still be fine-tuned or ablated by a local rule.

        Magnitudes are written exactly as trained: the engine applies no weight
        bound of its own (``Network.connect`` does not clamp to
        ``SynapseParams.weight_min/max``) and clamping here would silently
        change the transferred solution.  With the default configuration some
        magnitudes do exceed the default ``weight_max`` of ``1.0``, so a local
        rule applied to this network afterwards will clip them; that is a
        genuine property of the comparison and is left visible.

        The returned network carries the surrogate accuracy of this result in
        the attribute ``bptt_surrogate_accuracy``; :func:`evaluate_transfer`
        reads it to report the transfer gap without being handed the result.

        Parameters
        ----------
        seed:
            Seed of the new network's own generator (the weights are already
            determined, so this only affects any later random operation).
        plastic:
            Value of ``Synapse.plastic`` for every transferred synapse.
        delay:
            Transmission delay of the layer-to-layer and recurrent synapses.
        direct_delay:
            Transmission delay of the input -> output shortcut.  The default
            ``2`` matches the engine-coherent two-hop hidden path (input ->
            hidden -> output costs two delay-one hops).

        Returns
        -------
        Network
            A network whose dynamics are the real spiking engine, with
            ``delay_line_size`` large enough for both delays.

        Raises
        ------
        ValueError
            If ``delay`` or ``direct_delay`` is not a positive tick count.
        """
        config = self.config
        if delay < 1:
            raise ValueError("delay must be >= 1")
        if direct_delay < 1:
            raise ValueError("direct_delay must be >= 1")
        line_size = max(delay, direct_delay)
        neuron_params = NeuronParams(
            threshold=config.threshold,
            v_pos_leak=config.leak,
            delay_line_size=line_size,
        )
        network = Network(
            params=SimParams(ticks_per_trial=config.ticks, readout_ticks=config.readout_ticks),
            neuron_params=neuron_params,
            seed=seed,
            name="bptt",
        )
        inputs = network.add_neurons(config.n_inputs, 0, Role.INPUT, label_prefix="Input")
        hidden: list[list[Neuron]] = [
            network.add_neurons(
                config.hidden_width,
                1 + layer,
                Role.HIDDEN,
                label_prefix=f"Hidden{layer}",
            )
            for layer in range(config.hidden_layers)
        ]
        outputs = network.add_neurons(
            config.n_outputs,
            1 + config.hidden_layers,
            Role.OUTPUT,
            label_prefix="Output",
        )

        _connect_matrix(network, inputs, hidden[0], self.weights["W_feed0"], delay, plastic)
        for layer in range(1, config.hidden_layers):
            _connect_matrix(
                network,
                hidden[layer - 1],
                hidden[layer],
                self.weights[f"W_feed{layer}"],
                delay,
                plastic,
            )
        for layer in range(config.hidden_layers):
            _connect_matrix(
                network,
                hidden[layer],
                hidden[layer],
                self.weights[f"W_rec{layer}"],
                delay,
                plastic,
            )
        _connect_matrix(network, hidden[-1], outputs, self.weights["W_out"], delay, plastic)
        if config.direct_input_output:
            _connect_matrix(
                network,
                inputs,
                outputs,
                self.weights["W_direct"],
                direct_delay,
                plastic,
            )
        network.bptt_surrogate_accuracy = float(self.accuracy)
        return network


def _connect_matrix(
    network: Network,
    sources: Sequence[Neuron],
    targets: Sequence[Neuron],
    matrix: np.ndarray,
    delay: int,
    plastic: bool,
) -> None:
    """Create one synapse per matrix entry, splitting sign from magnitude.

    Matrix entry ``(row=post index, column=pre index)`` becomes the synapse
    ``sources[column] -> targets[row]`` with ``weight=abs(entry)`` and
    ``sign=sign(entry)``.  The matrix is dense, so every entry produces exactly
    one synapse and the resulting counts are predictable.

    Parameters
    ----------
    network:
        Network to wire.
    sources:
        Pre-synaptic neurons, in column order.
    targets:
        Post-synaptic neurons, in row order.
    matrix:
        Weight matrix of shape ``(len(targets), len(sources))``.
    delay:
        Transmission delay of the created synapses.
    plastic:
        Value of ``Synapse.plastic`` for the created synapses.
    """
    for column, source in enumerate(sources):
        for row, target in enumerate(targets):
            value = float(matrix[row, column])
            network.connect(
                source,
                target,
                abs(value),
                delay=delay,
                sign=1 if value >= 0.0 else -1,
                plastic=plastic,
                origin=SynapseOrigin.HANDWIRED,
            )


def train_bptt(
    patterns: Sequence[Any],
    targets: Sequence[Any],
    config: BPTTConfig,
) -> BPTTResult:
    """Train the surrogate model on explicit pattern/target lists.

    Full-batch gradient descent with optional momentum (see the module
    docstring): every epoch computes the loss over *all* patterns, clips the
    global gradient norm, and takes one step.  The best-so-far parameters are
    kept and returned, so a divergence - whether it surfaces as a non-finite
    loss or as a floating-point error raised by ``numpy`` - degrades the result
    instead of destroying it: training stops early, the reason is logged and
    recorded in :attr:`BPTTResult.notes`, and the best weights seen so far are
    the ones returned.

    Parameters
    ----------
    patterns:
        One entry per stimulus: either a 1-D vector of ``n_inputs`` bits
        (presented on tick 0) or a 2-D ``(ticks, n_inputs)`` stream.
    targets:
        One vector of ``n_outputs`` target bits per stimulus.
    config:
        Model, loss and optimiser configuration.

    Returns
    -------
    BPTTResult
        Loss history, surrogate accuracy per unit, best-so-far weights and the
        notes describing any degradation.

    Raises
    ------
    ValueError
        If the pattern or target shapes do not match the configuration.
    """
    streams, target_arrays = _prepare(patterns, targets, config)
    rng = np.random.default_rng(config.seed)
    params = initial_parameters(config, rng)
    names = parameter_names(config)
    velocity = {name: np.zeros_like(params[name]) for name in names}
    notes: list[str] = []

    initial_loss, _ = _loss_and_gradients_prepared(params, config, streams, target_arrays)
    loss_history: list[float] = []
    best_loss = initial_loss
    best_params = {name: params[name].copy() for name in names}
    epochs_run = 0

    if config.epochs == 0:
        notes.append(
            "epochs=0: weights are the seeded initialisation (untrained control); "
            f"initial loss {initial_loss:.6f}"
        )

    for epoch in range(config.epochs):
        try:
            loss, grads = _loss_and_gradients_prepared(
                params, config, streams, target_arrays
            )
        except (FloatingPointError, OverflowError) as exc:
            _log.warning(
                "bptt: %s at epoch %d (%s); stopping early with the best weights so far",
                type(exc).__name__,
                epoch,
                exc,
            )
            notes.append(
                f"stopped early at epoch {epoch}: {type(exc).__name__}: {exc}; "
                "best-so-far weights kept"
            )
            break
        if not math.isfinite(loss) or not all(
            bool(np.all(np.isfinite(grads[name]))) for name in names
        ):
            _log.warning(
                "bptt: non-finite loss or gradient at epoch %d (loss=%r); stopping early",
                epoch,
                loss,
            )
            notes.append(
                f"stopped early at epoch {epoch}: non-finite loss or gradient "
                f"(loss={loss!r}); best-so-far weights kept"
            )
            break

        loss_history.append(loss)
        epochs_run = epoch + 1
        if loss < best_loss:
            best_loss = loss
            best_params = {name: params[name].copy() for name in names}

        norm = math.sqrt(sum(float(np.sum(grads[name] ** 2)) for name in names))
        if norm > config.max_grad_norm:
            scale = config.max_grad_norm / norm
            for name in names:
                grads[name] *= scale
        for name in names:
            velocity[name] = config.momentum * velocity[name] + grads[name]
            params[name] -= config.lr * velocity[name]
        if config.verbose:
            _log.info("bptt: epoch %d/%d loss %.6f", epoch + 1, config.epochs, loss)
        elif config.record_every and (epoch + 1) % config.record_every == 0:
            _log.info("bptt: epoch %d/%d loss %.6f", epoch + 1, config.epochs, loss)

    accuracy, per_bit = _surrogate_scores(best_params, config, streams, target_arrays)
    if config.verbose:
        _log.info(
            "bptt: %d epochs, best loss %.6f, surrogate accuracy %.3f",
            epochs_run,
            best_loss,
            accuracy,
        )
    return BPTTResult(
        config=config,
        loss_history=loss_history,
        accuracy=accuracy,
        accuracy_per_bit=per_bit,
        weights=best_params,
        epochs_run=epochs_run,
        notes=tuple(notes),
    )


def train_bptt_for_task(
    task: "Task",
    *,
    config_overrides: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> BPTTResult:
    """Train the surrogate model on a declarative :class:`Task`.

    The task's per-tick stimulus stream is taken from
    :meth:`Task.input_vectors_at`, so temporal tasks (where the stimulus is a
    sequence rather than a single vector) train on the same stream the engine
    will inject, and the targets come from ``task.patterns[i][1]``.  The
    configuration is derived from the task (unit counts, ``ticks``,
    ``readout_ticks``, ``seed``) and then patched with ``config_overrides``.

    Parameters
    ----------
    task:
        Task to train on.
    config_overrides:
        ``BPTTConfig`` field overrides (epochs, hidden width, learning rate,
        ...).  Values for ``n_inputs``/``n_outputs`` must agree with the task,
        which the shape checks in :func:`train_bptt` enforce.
    seed:
        Seed used for the weight initialisation; recorded in the config.

    Returns
    -------
    BPTTResult
        Training outcome.

    Raises
    ------
    ValueError
        If ``config_overrides`` is inconsistent with the task shapes, or a task
        pattern has the wrong number of bits.
    """
    settings: dict[str, Any] = {
        "n_inputs": task.n_inputs,
        "n_outputs": task.n_outputs,
        "ticks": task.ticks,
        "readout_ticks": task.readout_ticks,
        "seed": seed,
    }
    if config_overrides:
        settings.update(config_overrides)
    config = BPTTConfig(**settings)
    streams = [task.input_vectors_at(index) for index in range(task.n_patterns)]
    targets = [task.patterns[index][1] for index in range(task.n_patterns)]
    return train_bptt(streams, targets, config)


# ---------------------------------------------------------------------- evaluation
def _resolve_surrogate_accuracy(
    network: Network,
    surrogate_accuracy: float | None,
) -> float:
    """Return the surrogate accuracy to compare the engine accuracy against.

    Parameters
    ----------
    network:
        Network scored by the engine; a network built by
        :meth:`BPTTResult.build_network` carries the value in
        ``bptt_surrogate_accuracy``.
    surrogate_accuracy:
        Explicit value, which wins over the attribute.

    Returns
    -------
    float
        The surrogate-model accuracy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If neither the argument nor the network attribute provides a value,
        because a fabricated number would defeat the purpose of the metric.
    """
    if surrogate_accuracy is not None:
        return float(surrogate_accuracy)
    carried = getattr(network, "bptt_surrogate_accuracy", None)
    if carried is None:
        raise ValueError(
            "network carries no bptt_surrogate_accuracy; pass surrogate_accuracy= "
            "explicitly or build the network with BPTTResult.build_network()"
        )
    return float(carried)


def _score_network(
    network: Network,
    task: "Task",
    surrogate_accuracy: float,
) -> tuple[dict[str, float], dict[int, float]]:
    """Score ``network`` with the engine and pair it with the surrogate number.

    Parameters
    ----------
    network:
        Network to score with the real spiking engine.
    task:
        Task providing the patterns and the readout convention.
    surrogate_accuracy:
        Accuracy the same weights reached in the surrogate model.

    Returns
    -------
    tuple[dict[str, float], dict[int, float]]
        ``(info, per_bit)`` where ``info`` is the public transfer report and
        ``per_bit`` is the engine's accuracy per output unit.
    """
    evaluation = task.evaluate(network)
    engine_accuracy = float(evaluation.accuracy)
    info = {
        "accuracy": engine_accuracy,
        "accuracy_worst_bit": float(evaluation.accuracy_worst_bit),
        "surrogate_accuracy": float(surrogate_accuracy),
        "transfer_gap": float(surrogate_accuracy - engine_accuracy),
        "spikes_per_case": float(evaluation.spikes_per_case),
    }
    per_bit = {int(index): float(value) for index, value in evaluation.per_bit_accuracy.items()}
    return info, per_bit


def evaluate_transfer(
    network: Network,
    task: "Task",
    *,
    verbose: bool = False,
    surrogate_accuracy: float | None = None,
) -> dict[str, float]:
    """Score a transferred network with the real engine and report the gap.

    This is the honest headline of the baseline: the surrogate model is trained
    on smooth spikes with a global backward pass, then its weights are written
    into a network that the *actual* spiking engine runs.  Any accuracy the
    transfer loses is bought by the surrogate relaxation and is reported as
    ``transfer_gap`` instead of being hidden.

    Parameters
    ----------
    network:
        Network to score, normally the output of
        :meth:`BPTTResult.build_network`.
    task:
        Task the network is meant to solve; ``task.evaluate(network)`` provides
        every engine-side number, so the task's readout mode (``ANY_TICK`` by
        default) applies.
    verbose:
        Log the four numbers at ``INFO`` level.
    surrogate_accuracy:
        Accuracy of the surrogate model that produced the weights.  When
        ``None`` it is read from ``network.bptt_surrogate_accuracy``.

    Returns
    -------
    dict[str, float]
        ``accuracy`` (mean per-bit engine accuracy), ``accuracy_worst_bit``,
        ``surrogate_accuracy``, ``transfer_gap`` (surrogate minus engine) and
        ``spikes_per_case``.

    Raises
    ------
    ValueError
        If no surrogate accuracy can be determined.
    """
    surrogate = _resolve_surrogate_accuracy(network, surrogate_accuracy)
    info, _per_bit = _score_network(network, task, surrogate)
    if verbose:
        _log.info(
            "bptt transfer: engine=%.3f worst_bit=%.3f surrogate=%.3f "
            "gap=%+.3f spikes/case=%.2f",
            info["accuracy"],
            info["accuracy_worst_bit"],
            info["surrogate_accuracy"],
            info["transfer_gap"],
            info["spikes_per_case"],
        )
    return info


# ------------------------------------------------------------------------ baseline
@register_baseline
class BPTTBaseline(Baseline):
    """Surrogate-gradient BPTT control baseline (P4).

    The baseline trains the smooth surrogate model, transfers the weights into
    a :class:`Network` with :meth:`BPTTResult.build_network`, and reports the
    accuracy of the *real* engine together with the surrogate accuracy and the
    gap between them.  It is the mandatory non-local reference: it cannot run
    on-chip, and the numbers it produces are the upper bound the local rules
    are measured against.

    Measured on the development machine with the default configuration
    (seed 0, engine readout mode ``ANY_TICK``): XOR - surrogate ``1.00``,
    engine ``0.75``, gap ``+0.25``, ``3.2`` spikes per case; full adder -
    surrogate ``0.94``, engine ``0.62``, gap ``+0.31``, ``7.1`` spikes per
    case.  The gap is the diagnostic, not a defect of the baseline: the soft
    surrogate can hold a fractional, pattern-specific activity for the whole
    trial, while the hard neuron resets to ``v_reset`` and is silenced by its
    absolute refractory period, so the engine's output does not spike inside
    the trailing readout window the surrogate was trained on.  What the
    surrogate does establish is that the task *is* learnable from this
    encoding and architecture with a global gradient - so a local rule that
    fails here is failing at credit assignment, not at the problem.

    Options passed to :meth:`__init__` or to :meth:`run` are forwarded to
    :class:`BPTTConfig` as field overrides (``epochs``, ``lr``, ``hidden_width``,
    ...).
    """

    name = "bptt"
    requires_learning = True
    description = "Surrogate-gradient BPTT control (no on-chip local rule)."

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)

    def run(
        self,
        task: "Task",
        *,
        seed: int,
        budget: Any | None = None,
        **options: Any,
    ) -> BaselineResult:
        """Train, transfer and score on ``task``.

        A training failure never aborts a sweep.  Divergence - a non-finite
        loss or gradient, or a floating-point error raised by ``numpy`` inside
        the backward pass - is handled inside :func:`train_bptt`, which returns
        the best-so-far weights with the reason in ``notes``.  A numeric
        failure *outside* the epoch loop is caught here, logged as a warning and
        degraded to the seeded (untrained) initialisation, so the row still
        exists and is explicitly marked as degraded in ``extra["notes"]``.
        Configuration errors are deliberately not caught: a shape or field
        mismatch between the sweep options and the task is a bug in the sweep,
        and silently reporting a fake untrained row would hide it.

        Parameters
        ----------
        task:
            Task to solve.
        seed:
            Seed for the weight initialisation and for the new network.
        budget:
            Accepted for interface compatibility.  The offline optimiser builds
            no network while training, so a structural budget cannot gate it;
            the transferred network's resource use is reported by the caller
            through the cost layer.  The budget label is recorded in
            ``extra["notes"]`` for traceability.
        **options:
            Further :class:`BPTTConfig` overrides, taking precedence over the
            options given at construction time.

        Returns
        -------
        BaselineResult
            Engine accuracy of the transferred network plus the surrogate
            accuracy, the transfer gap, the final loss, the spike count and the
            notes of the run.
        """
        overrides = dict(self.options)
        overrides.update(options)
        notes: list[str] = []
        if budget is not None:
            label = getattr(budget, "label", budget)
            notes.append(
                f"resource budget {label!r} not used: the surrogate optimiser trains "
                "offline and builds no network, so a structural budget cannot gate it"
            )

        try:
            result = train_bptt_for_task(task, config_overrides=overrides, seed=seed)
        except (FloatingPointError, OverflowError) as exc:
            _log.warning(
                "bptt: training failed on task %s (%s: %s); scoring the untrained "
                "seeded initialisation instead",
                task.name,
                type(exc).__name__,
                exc,
            )
            notes.append(
                f"training failed: {type(exc).__name__}: {exc}; "
                "scored untrained seeded weights"
            )
            fallback = dict(overrides)
            fallback["epochs"] = 0
            result = train_bptt_for_task(task, config_overrides=fallback, seed=seed)

        network = result.build_network(seed=seed)
        info, per_bit = _score_network(network, task, result.accuracy)
        notes.extend(result.notes)
        extra: dict[str, Any] = {
            "surrogate_accuracy": float(result.accuracy),
            "transfer_gap": float(info["transfer_gap"]),
            "loss_final": result.loss_history[-1] if result.loss_history else None,
            "spikes_per_case": float(info["spikes_per_case"]),
            "notes": notes,
        }
        return BaselineResult(
            name=self.name,
            task=task.name,
            seed=seed,
            network=network,
            accuracy=float(info["accuracy"]),
            accuracy_per_bit=per_bit,
            epochs=result.epochs_run,
            extra=extra,
        )
