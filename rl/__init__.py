"""
DecenWatch Reinforcement Learning (RL) Framework.
Provides scenario generators, headless simulation caching, and Gymnasium environments.
"""

from .attacks import (
    ScenarioSpec,
    generate_scenario,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
)
from .cache import (
    build_cache,
    load_cache,
    build_cache_parallel,
    reset_engine_state,
)

__all__ = [
    "ScenarioSpec",
    "generate_scenario",
    "TRAIN_ATTACKS",
    "HELDOUT_ATTACKS",
    "TRAIN_SEEDS",
    "HELDOUT_SEEDS",
    "build_cache",
    "load_cache",
    "build_cache_parallel",
    "reset_engine_state",
]

