"""
rl/export_policy.py

Exports the trained PyTorch PPO discrete policy to a zero-dependency, pure NumPy inference
module for ultra-low-latency deployment in the DecenWatch Consensus Engine.

Deliverables:
1. Exports weights and architecture metadata as JSON and .npz with version tag 'v2.0-rl-ppo'.
2. Standalone pure NumPy inference function without PyTorch dependencies.
3. Micro-benchmark measuring decision latency (target < 0.1 ms).
4. Rigorous verification asserting 100% action and logit agreement on 1,000 observations.
"""

import os
import sys
import time
import json
from typing import Dict, Any, Tuple, Optional
import numpy as np

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.profiles import PROFILES, PROFILE_ACTION_VECTORS

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts"))


class NumpyPPODiscretePolicy:
    """
    Pure NumPy implementation of the 64x64 MLP discrete policy.
    Zero PyTorch or GPU dependencies.
    """
    def __init__(self, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray):
        self.W1 = np.ascontiguousarray(W1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.W2 = np.ascontiguousarray(W2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.W3 = np.ascontiguousarray(W3, dtype=np.float32)
        self.b3 = np.ascontiguousarray(b3, dtype=np.float32)

    def forward_logits(self, obs: np.ndarray) -> np.ndarray:
        """Computes raw action logits for observation vector (19,)."""
        h1 = np.tanh(obs @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        logits = h2 @ self.W3 + self.b3
        return logits

    def predict_profile_index(self, obs: np.ndarray) -> int:
        """Returns the chosen discrete profile index in {0..9}."""
        logits = self.forward_logits(obs)
        return int(np.argmax(logits))

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Returns the continuous action vector [alpha, T_F, gap1, gap2] for the chosen profile."""
        idx = self.predict_profile_index(obs)
        return PROFILE_ACTION_VECTORS[idx]


def export_policy_weights(
    checkpoint_path: Optional[str] = None,
    output_prefix: str = "exported_policy_v2",
) -> Dict[str, Any]:
    """
    Extracts weights from a trained PyTorch DiscreteActorCritic checkpoint and persists
    them as JSON and .npz archives with a version tag.
    """
    import torch
    from rl.train_rl import DiscreteActorCritic

    if checkpoint_path is None:
        # Check training_results.json to pick the seed with highest validation reward
        results_json = os.path.join(ARTIFACTS_DIR, "training_results.json")
        best_checkpoint = None
        if os.path.exists(results_json):
            try:
                with open(results_json, "r") as f:
                    res_data = json.load(f)
                disc_res = res_data.get("discrete_hfqr2", [])
                if disc_res:
                    best_item = max(disc_res, key=lambda x: x.get("best_val_reward", -1e9))
                    best_checkpoint = best_item.get("checkpoint_path")
            except Exception:
                pass

        if best_checkpoint and os.path.exists(best_checkpoint):
            checkpoint_path = best_checkpoint
        else:
            # Locate overall best discrete checkpoint in artifacts
            candidates = [
                f for f in os.listdir(ARTIFACTS_DIR)
                if f.startswith("discrete_hfqr2_seed") and f.endswith("_best.pt")
            ]
            if not candidates:
                candidates = [f for f in os.listdir(ARTIFACTS_DIR) if f.startswith("discrete_") and f.endswith(".pt")]
            if not candidates:
                raise FileNotFoundError(f"No trained discrete checkpoint found in {ARTIFACTS_DIR}")
            checkpoint_path = os.path.join(ARTIFACTS_DIR, sorted(candidates)[0])

    print(f"Loading PyTorch checkpoint from: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu")

    # In PyTorch linear layer: y = x @ W.T + b
    # Convert to standard matrix multiplication: x @ W + b where W = weight.T
    W1 = state_dict["actor_net.0.weight"].numpy().T
    b1 = state_dict["actor_net.0.bias"].numpy()
    W2 = state_dict["actor_net.2.weight"].numpy().T
    b2 = state_dict["actor_net.2.bias"].numpy()
    W3 = state_dict["actor_net.4.weight"].numpy().T
    b3 = state_dict["actor_net.4.bias"].numpy()

    version_tag = "v2.0-rl-ppo"
    npz_path = os.path.join(ARTIFACTS_DIR, f"{output_prefix}.npz")
    json_path = os.path.join(ARTIFACTS_DIR, f"{output_prefix}.json")

    # Save .npz archive
    np.savez_compressed(
        npz_path,
        W1=W1, b1=b1,
        W2=W2, b2=b2,
        W3=W3, b3=b3,
        version=np.array(version_tag),
        obs_dim=np.array(19),
        n_actions=np.array(10),
    )

    # Save JSON archive
    json_profiles = []
    for p in PROFILES:
        p_dict = dict(p)
        if isinstance(p_dict.get("action_vec"), np.ndarray):
            p_dict["action_vec"] = p_dict["action_vec"].tolist()
        json_profiles.append(p_dict)

    json_meta = {
        "version": version_tag,
        "checkpoint_source": os.path.basename(checkpoint_path),
        "obs_dim": 19,
        "n_actions": 10,
        "profiles": json_profiles,
        "weights": {
            "W1_shape": list(W1.shape),
            "b1_shape": list(b1.shape),
            "W2_shape": list(W2.shape),
            "b2_shape": list(b2.shape),
            "W3_shape": list(W3.shape),
            "b3_shape": list(b3.shape),
            "W1": W1.tolist(),
            "b1": b1.tolist(),
            "W2": W2.tolist(),
            "b2": b2.tolist(),
            "W3": W3.tolist(),
            "b3": b3.tolist(),
        }
    }
    with open(json_path, "w") as f:
        json.dump(json_meta, f, indent=2)

    print(f"Exported policy saved to:\n  - {npz_path}\n  - {json_path}")

    # Build numpy inference engine
    numpy_policy = NumpyPPODiscretePolicy(W1, b1, W2, b2, W3, b3)

    # 1. Verification Test: 1,000 observations
    print("\nVerifying numerical equivalence on 1,000 random observation vectors...")
    torch_model = DiscreteActorCritic(obs_dim=19, n_actions=10)
    torch_model.load_state_dict(state_dict)
    torch_model.eval()

    rng = np.random.default_rng(12345)
    test_obs = rng.normal(loc=0.5, scale=0.3, size=(1000, 19)).astype(np.float32)

    max_logit_diff = 0.0
    action_matches = 0

    for i in range(1000):
        o = test_obs[i]
        np_logits = numpy_policy.forward_logits(o)
        np_act = numpy_policy.predict_profile_index(o)

        with torch.no_grad():
            t_obs = torch.tensor(o).unsqueeze(0)
            t_logits, _ = torch_model(t_obs)
            t_logits_np = t_logits.squeeze(0).numpy()
            t_act = int(torch.argmax(t_logits, dim=-1).item())

        diff = float(np.max(np.abs(np_logits - t_logits_np)))
        if diff > max_logit_diff:
            max_logit_diff = diff
        if np_act == t_act:
            action_matches += 1

    match_rate = (action_matches / 1000.0) * 100.0
    print(f"  Maximum Absolute Logit Difference: {max_logit_diff:.2e}")
    print(f"  Action Equivalence Rate:          {match_rate:.2f}% ({action_matches}/1000)")
    equiv_pass = (max_logit_diff < 1e-5) and (action_matches == 1000)
    print(f"  Verification Status:              {'PASS (Exact Match)' if equiv_pass else 'FAIL'}")

    # 2. Latency Micro-Benchmark (10,000 decisions)
    print("\nBenchmarking NumPy decision latency over 10,000 consecutive inferences...")
    bench_obs = rng.normal(loc=0.5, scale=0.3, size=(10000, 19)).astype(np.float32)

    # Warm-up
    for i in range(100):
        numpy_policy.predict_profile_index(bench_obs[i])

    t_bench_start = time.perf_counter()
    for i in range(10000):
        numpy_policy.predict_profile_index(bench_obs[i])
    t_bench_total = time.perf_counter() - t_bench_start

    latency_sec = t_bench_total / 10000.0
    latency_ms = latency_sec * 1000.0
    latency_us = latency_sec * 1_000_000.0
    throughput_dps = 10000.0 / t_bench_total

    print(f"  Total Benchmark Time: {t_bench_total:.4f} s")
    print(f"  Mean Decision Latency: {latency_us:.2f} µs ({latency_ms:.5f} ms)")
    print(f"  Decision Throughput:   {throughput_dps:,.0f} decisions/sec")
    latency_target_met = (latency_ms < 0.1)
    print(f"  Latency Target (< 0.1 ms): {'MET (PASS)' if latency_target_met else 'EXCEEDED'}")

    return {
        "npz_path": npz_path,
        "json_path": json_path,
        "max_logit_diff": max_logit_diff,
        "action_matches": action_matches,
        "equiv_pass": equiv_pass,
        "latency_ms": latency_ms,
        "latency_us": latency_us,
        "throughput_dps": throughput_dps,
        "latency_target_met": latency_target_met,
    }


if __name__ == "__main__":
    export_policy_weights()
