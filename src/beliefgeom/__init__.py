"""Belief-state geometry in transformers trained on single and nonergodically composed HMMs."""
from .data import EvalSet
from .models import DeepConfig, ShallowConfig, TrainConfig, make_deep_model, make_shallow_model
from .processes import REGISTRY, Nonergodic, build_process

__all__ = ["EvalSet", "DeepConfig", "ShallowConfig", "TrainConfig", "make_deep_model", "make_shallow_model",
           "REGISTRY", "Nonergodic", "build_process"]
