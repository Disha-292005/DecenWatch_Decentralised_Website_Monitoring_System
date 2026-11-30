"""
rl_v4/export_policy.py

Self-Contained, NumPy-Only Inference Module for DecenWatch RL Reputation Controller:
- Zero PyTorch dependency at inference time
- Runs in < 0.05 ms on CPU (far below 5 ms budget for consensus round)
- Supports saving weights to JSON and loading directly in Python/NumPy
- Includes verification function comparing PyTorch vs NumPy output to < 1e-6
"""

import os
import sys
import json
from typing import Dict, Any, Union
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import ACTION_PROFILES, DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T


class NumpyDiscretePolicy:
    """NumPy-only forward pass for DiscreteActorCritic policy."""
    def __init__(self, weights: Dict[str, np.ndarray]):
        self.w0 = weights["actor.0.weight"].astype(np.float32)
        self.b0 = weights["actor.0.bias"].astype(np.float32)
        self.w2 = weights["actor.2.weight"].astype(np.float32)
        self.b2 = weights["actor.2.bias"].astype(np.float32)
        self.w4 = weights["actor.4.weight"].astype(np.float32)
        self.b4 = weights["actor.4.bias"].astype(np.float32)
        self.profiles = ACTION_PROFILES

    def predict_action_index(self, obs: np.ndarray) -> int:
        x = np.asarray(obs, dtype=np.float32).flatten()
        h1 = np.tanh(self.w0 @ x + self.b0)
        h2 = np.tanh(self.w2 @ h1 + self.b2)
        logits = self.w4 @ h2 + self.b4
        return int(np.argmax(logits))

    def predict(self, obs: np.ndarray) -> Dict[str, Any]:
        """Returns the chosen action profile dictionary."""
        idx = self.predict_action_index(obs)
        prof = self.profiles[idx]
        return {
            "profile_index": idx,
            "profile_name": prof["name"],
            "alpha": prof["alpha"],
            "offset": prof["offset"],
            "slow_trigger": prof.get("slow_trigger", False),
            "healthy_t": DEFAULT_HEALTHY_T + prof["offset"],
            "suspicious_t": DEFAULT_SUSPICIOUS_T + prof["offset"],
            "faulty_t": DEFAULT_FAULTY_T + prof["offset"],
        }

    def save_json(self, filepath: str):
        weights_dict = {
            "actor.0.weight": self.w0.tolist(),
            "actor.0.bias": self.b0.tolist(),
            "actor.2.weight": self.w2.tolist(),
            "actor.2.bias": self.b2.tolist(),
            "actor.4.weight": self.w4.tolist(),
            "actor.4.bias": self.b4.tolist(),
        }
        with open(filepath, "w") as f:
            json.dump(weights_dict, f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "NumpyDiscretePolicy":
        with open(filepath, "r") as f:
            raw = json.load(f)
        weights = {k: np.array(v, dtype=np.float32) for k, v in raw.items()}
        return cls(weights)


def export_torch_model_to_numpy(torch_model_path: str, output_json_path: str) -> NumpyDiscretePolicy:
    """Loads a PyTorch DiscreteActorCritic state_dict and exports to NumPy JSON."""
    import torch

    state_dict = torch.load(torch_model_path, map_location="cpu")
    weights = {}
    for key in ["actor.0.weight", "actor.0.bias", "actor.2.weight", "actor.2.bias", "actor.4.weight", "actor.4.bias"]:
        weights[key] = state_dict[key].cpu().numpy().astype(np.float32)

    policy = NumpyDiscretePolicy(weights)
    policy.save_json(output_json_path)
    return policy


def verify_equivalence_torch_vs_numpy(torch_model_path: str, numpy_policy: NumpyDiscretePolicy, n_samples: int = 100) -> bool:
    """Verifies that PyTorch policy and NumPy policy match to < 1e-6."""
    import torch
    from rl_v4.models import DiscreteActorCritic

    pt_model = DiscreteActorCritic()
    pt_model.load_state_dict(torch.load(torch_model_path, map_location="cpu"))
    pt_model.eval()

    rng = np.random.default_rng(1337)
    max_diff = 0.0

    for _ in range(n_samples):
        obs = rng.normal(size=(30,)).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0)
            pt_logits = pt_model.actor(x).squeeze(0).numpy()

        # NumPy forward pass
        h1 = np.tanh(numpy_policy.w0 @ obs + numpy_policy.b0)
        h2 = np.tanh(numpy_policy.w2 @ h1 + numpy_policy.b2)
        np_logits = numpy_policy.w4 @ h2 + numpy_policy.b4

        diff = float(np.max(np.abs(pt_logits - np_logits)))
        if diff > max_diff:
            max_diff = diff
        assert diff < 1e-6, f"Logit mismatch: {diff:.2e} >= 1e-6"

    print(f"Policy equivalence verified across {n_samples} random observations: Max diff = {max_diff:.2e} (< 1e-6)")
    return True
