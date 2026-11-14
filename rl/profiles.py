"""
rl/profiles.py

Discrete action profile library for DecenWatch RL controller.
Defines the canonical 10 (alpha, threshold offset) profiles selected from the
empirical oracle distribution across diverse network attack archetypes.

Profiles Included:
0. (0.30,  0.00): Static Defaults (production reference baseline)
1. (0.50, +0.15): Grid Search Best on TRAIN (blatant / flapping mitigation)
2. (0.20, +0.20): Oracle Mode for onoff (low alpha damping + high threshold trap)
3. (0.50,  0.00): Fast response with default mitigation thresholds
4. (0.20,  0.00): Damped response with default thresholds (flaky noise absorption)
5. (0.10,  0.00): Ultra-conservative smoothing for benign network churn
6. (0.30, +0.05): Moderate threshold elevation
7. (0.40, +0.10): Fast response with elevated detection sensitivity
8. (0.30, -0.05): Relaxed threshold boundaries (protects noisy honest nodes)
9. (0.20, +0.10): Damped alpha with moderate threshold elevation
"""

import numpy as np
from typing import List, Dict, Any, Tuple

DEFAULT_HEALTHY_T = 0.60
DEFAULT_SUSPICIOUS_T = 0.38
DEFAULT_FAULTY_T = 0.20
DEFAULT_ALPHA = 0.30

CLAMP_T_F_MIN = 0.00
CLAMP_T_F_MAX = 0.40
CLAMP_T_S_MIN = 0.18
CLAMP_T_S_MAX = 0.58
CLAMP_T_H_MIN = 0.40
CLAMP_T_H_MAX = 0.80

# The 10 discrete (alpha, offset) tuples chosen from the oracle distribution
DISCRETE_CONFIGS: List[Tuple[float, float, str]] = [
    (0.30,  0.00, "DEFAULTS"),
    (0.50, +0.15, "GRID_BEST_TRAIN"),
    (0.20, +0.20, "ORACLE_ONOFF"),
    (0.50,  0.00, "FAST_DEFAULTS"),
    (0.20,  0.00, "SLOW_DEFAULTS"),
    (0.10,  0.00, "CONSERVATIVE"),
    (0.30, +0.05, "MOD_ELEVATED"),
    (0.40, +0.10, "AGGRESSIVE_HIGH"),
    (0.30, -0.05, "RELAXED_THRESHOLDS"),
    (0.20, +0.10, "DAMPED_ELEVATED"),
]


def build_discrete_profiles() -> List[Dict[str, Any]]:
    """Builds the structured dictionary and action vector for each discrete profile."""
    profiles = []
    for idx, (alpha, offset, name) in enumerate(DISCRETE_CONFIGS):
        T_H = float(np.clip(DEFAULT_HEALTHY_T + offset, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
        T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + offset, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
        T_F = float(np.clip(DEFAULT_FAULTY_T + offset, CLAMP_T_F_MIN, CLAMP_T_F_MAX))

        gap1 = float(T_S - T_F)
        gap2 = float(T_H - T_S)
        action_vec = np.array([alpha, T_F, gap1, gap2], dtype=np.float32)

        prof = {
            "index": idx,
            "name": name,
            "alpha": float(alpha),
            "offset": float(offset),
            "T_H": T_H,
            "T_S": T_S,
            "T_F": T_F,
            "gap1": gap1,
            "gap2": gap2,
            "action_vec": action_vec,
        }
        profiles.append(prof)
    return profiles


PROFILES: List[Dict[str, Any]] = build_discrete_profiles()
PROFILE_ACTION_VECTORS: List[np.ndarray] = [p["action_vec"] for p in PROFILES]

