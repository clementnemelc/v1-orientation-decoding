"""The :class:`Synapse` record and its eligibility trace.

V1 stored synapses as bare ``dict`` objects shared through three containers at
once (a global ``SYNAPSE_REGISTRY`` list plus per-neuron ``in_conns`` /
``out_conns`` lists of references), which made aliasing bugs and duplicate
bookkeeping the norm.  In V2 a synapse is a plain record stored once in
``Network.synapses``; adjacency is maintained by index dictionaries inside the
network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

__all__ = ["SynapseOrigin", "Synapse"]


class SynapseOrigin(str, Enum):
    """Provenance of a synapse, used to separate hand-wired from learned wiring.

    The headline metric ``learnable_synapse_ratio`` uses this: only synapses
    that a local rule is allowed to change count as "learned".
    """

    #: Wired by an experimenter or a baseline builder, i.e. hand-designed.
    HANDWIRED = "handwired"
    #: Created by a growth policy and then trained (residual cascade).
    GROWN = "grown"
    #: Created by a growth policy but frozen immediately afterward.
    GROWN_FROZEN = "grown_frozen"


@dataclass(slots=True)
class Synapse:
    """A directed, signed, delayed connection between two neurons.

    Attributes
    ----------
    id:
        Stable integer identity assigned by the network.
    pre, post:
        Stable neuron ids.  Never object addresses (V1 debt D2).
    weight:
        Synaptic weight; the effective post-synaptic contribution is
        ``sign * weight``.
    delay:
        Transmission delay in ticks.  A spike emitted on tick ``t`` arrives at
        the post-synaptic soma on tick ``t + delay``.
    sign:
        ``+1`` for excitatory, ``-1`` for inhibitory.
    plastic:
        Whether any rule is allowed to modify :attr:`weight`.  Hand-wired
        scaffolding sets this to ``False``.
    frozen:
        Runtime freeze flag set by a growth policy's freeze list.  A frozen
        synapse is skipped by every rule but keeps its weight.
    eligibility:
        Eligibility trace maintained by three-factor rules.
    """

    id: int
    pre: int
    post: int
    weight: float
    delay: int = 1
    sign: int = 1
    plastic: bool = True
    frozen: bool = False
    eligibility: float = 0.0
    origin: SynapseOrigin = SynapseOrigin.HANDWIRED
    initial_weight: float = 0.0
    tags: dict[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = int(self.id)
        self.pre = int(self.pre)
        self.post = int(self.post)
        self.weight = float(self.weight)
        self.delay = int(self.delay)
        self.sign = 1 if self.sign >= 0 else -1
        self.origin = SynapseOrigin(self.origin)
        if self.delay < 1:
            raise ValueError(f"synapse {self.id}: delay must be >= 1, got {self.delay}")
        self.initial_weight = float(self.initial_weight)

    # ------------------------------------------------------------------ queries
    @property
    def learnable(self) -> bool:
        """``True`` when a rule may change this weight."""
        return self.plastic and not self.frozen

    @property
    def signed_weight(self) -> float:
        """Weight with the sign applied."""
        return self.sign * self.weight

    @property
    def key(self) -> tuple[int, int]:
        """``(pre, post)`` identity pair used for duplicate detection."""
        return (self.pre, self.post)

    # ---------------------------------------------------------------- mutation
    def set_weight(self, value: float) -> float:
        """Assign a new weight and return it."""
        self.weight = float(value)
        return self.weight

    def decay_eligibility(self, decay: float) -> float:
        """Multiply the eligibility trace by ``decay`` in place."""
        self.eligibility *= decay
        return self.eligibility

    def reset_eligibility(self) -> None:
        """Zero the eligibility trace and any rule bookkeeping tags."""
        self.eligibility = 0.0
        self.tags.clear()

    def freeze(self) -> None:
        """Freeze this synapse against further weight updates."""
        self.frozen = True

    def unfreeze(self) -> None:
        """Allow this synapse to be updated again."""
        self.frozen = False

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "frozen" if self.frozen else ("plastic" if self.plastic else "fixed")
        return (
            f"<Synapse {self.id} {self.pre}->{self.post} w={self.weight:.3f} "
            f"d={self.delay} sign={self.sign:+d} {state}>"
        )
