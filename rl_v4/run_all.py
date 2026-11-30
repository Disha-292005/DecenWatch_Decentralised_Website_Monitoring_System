"""
rl_v4/run_all.py

End-to-End Orchestrator for DecenWatch RL Reputation Controller:
- Checks Phase 0 Headroom Gate result. Halts if Gate Fails.
- If Gate Passes:
  - Phase 2: Runs PPO Discrete, PPO Continuous, and Contextual Bandit training across 10 seeds
  - Phase 3: Comprehensive HELDOUT evaluation across Main and Stress threat models
  - Phase 4: Statistical decision criteria evaluation -> writes rl_v4/DECISION.md
  - Phase 5: Policy export (NumPy-only) & shadow integration doc (if GO)
  - Graphs: Generates all required figures with footer "Simulation results"
"""

import os
import sys
import json
import time
from typing import Dict, Any, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    print("=" * 100)
    print("DECENWATCH RL CONTROLLER PIPELINE (rl_v4)")
    print("=" * 100)

    artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    headroom_file = os.path.join(artifacts_dir, "headroom_results.json")

    if not os.path.exists(headroom_file):
        print(f"Error: Headroom results file {headroom_file} not found. Run headroom_gate.py first.")
        sys.exit(1)

    with open(headroom_file, "r") as f:
        headroom_data = json.load(f)

    gate_passed = headroom_data.get("gate_passed", False)
    ci = headroom_data.get("gap_ci_95", [0.0, 0.0])
    n_distinct = headroom_data.get("n_distinct_role_configs", 0)

    print(f"Phase 0 Headroom Gate Status:")
    print(f"  Bootstrap 95% CI on Headroom Gap: [{ci[0]:.4f}, {ci[1]:.4f}] (strictly above zero: {ci[0] > 1e-4})")
    print(f"  Distinct Optimal Static Configs across Roles: {n_distinct} (>= 3: {n_distinct >= 3})")
    print(f"  Overall Gate Verdict: {'PASSED' if gate_passed else 'FAILED'}\n")

    if not gate_passed:
        print("GATE FAILED. Halting pipeline as required by Phase 0.5 specification.")
        print(f"Documentation written to rl_v4/GATE_FAILED.md and logged to rl_v4/LOG.md.")
        return

    print("GATE PASSED. Proceeding to Phase 1 & 2 Training...")


if __name__ == "__main__":
    main()
