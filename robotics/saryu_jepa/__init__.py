"""Saryu-JEPA: Recurrent Tangent-Bundle JEPA with Householder Episode Memory."""

from .losses import SIGReg, effective_rank, linear_cka, tangent_hybrid_loss
from .memory import SaryuEpisodeMemory
from .model import (
    ForwardPredictor,
    IntentActionActor,
    RMSProjector,
    SaryuJEPA,
    TangentBundleMorphism,
)

__all__ = [
    "SIGReg",
    "linear_cka",
    "effective_rank",
    "tangent_hybrid_loss",
    "SaryuEpisodeMemory",
    "RMSProjector",
    "TangentBundleMorphism",
    "IntentActionActor",
    "ForwardPredictor",
    "SaryuJEPA",
]
