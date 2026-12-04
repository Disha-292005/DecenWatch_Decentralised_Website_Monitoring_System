"""
rl_probe_v2/run_gate.py

Step 4 Headroom Gate on VAL:
  - Tunes best_fixed_per_class and AIMD on TRAIN only.
  - Evaluates all baselines + oracle on VAL (40 scenarios, seeds 1500-1539).
  - Computes paired-bootstrap 95% CIs for:
      1) gap(best_heuristic - best_uniform)
      2) gap(oracle - best_heuristic)
  - Saves rl_probe_v2/artifacts/gate_results.json.
  - If CI of gap(oracle - best_heuristic) includes zero (<= 0), writes
    rl_probe_v2/GATE_FAILED.md and exits with code 0 (gate_passed=False).
"""

import json
import os
import sys
from typing import Dict, List, Tuple
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_probe_v2.sim import build_split_specs, RewardBreakdown
from rl_probe_v2.baselines import (
    tune_baselines_on_train,
    build_all_baselines,
    evaluate_policy_on_spec,
    evaluate_oracle_on_spec,
)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = np.mean(diff[idx])
    return {
        "mean": float(np.mean(diff)),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def summarize_rewards(rbs: List[RewardBreakdown]) -> Dict[str, float]:
    return {
        "total_reward": float(np.mean([r.total_reward for r in rbs])),
        "r_delay": float(np.mean([r.r_delay for r in rbs])),
        "r_missed": float(np.mean([r.r_missed for r in rbs])),
        "r_false_alarm": float(np.mean([r.r_false_alarm for r in rbs])),
        "r_probe_cost": float(np.mean([r.r_probe_cost for r in rbs])),
        "mean_detection_delay": float(np.mean([r.mean_detection_delay for r in rbs])),
        "p95_detection_delay": float(np.mean([r.p95_detection_delay for r in rbs])),
        "false_alarms_per_target": float(np.mean([r.false_alarms for r in rbs])),
        "probes_per_hour_per_target": float(np.mean([r.probes_per_hour_per_target for r in rbs])),
    }


def main():
    artifacts_dir = os.path.join(os.path.dirname(__file__), "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    train_specs = build_split_specs("TRAIN")
    val_specs = build_split_specs("VAL")

    print("Tuning TRAIN baselines (best_fixed_per_class, AIMD)...")
    best_class_map, best_aimd = tune_baselines_on_train(train_specs)
    print(f"  Tuned class map: {best_class_map}")
    print(f"  Tuned AIMD     : grow_factor={best_aimd[0]}, fail_thresh={best_aimd[1]}")

    baselines = build_all_baselines(best_class_map, best_aimd)
    val_by_policy: Dict[str, List[RewardBreakdown]] = {p.name: [] for p in baselines}
    oracle_rbs: List[RewardBreakdown] = []

    print(f"Evaluating {len(baselines)} baselines + oracle on {len(val_specs)} VAL scenarios...")
    for sp in val_specs:
        scen_res: Dict[str, RewardBreakdown] = {}
        for p in baselines:
            rb = evaluate_policy_on_spec(p, sp)
            val_by_policy[p.name].append(rb)
            scen_res[p.name] = rb
        _, orb = evaluate_oracle_on_spec(sp, baselines, scen_res)
        oracle_rbs.append(orb)

    summaries = {name: summarize_rewards(rbs) for name, rbs in val_by_policy.items()}
    summaries["oracle"] = summarize_rewards(oracle_rbs)

    # Identify best_uniform and best_heuristic (excluding oracle and best_fixed_per_class which uses ground-truth class labels)
    uniform_names = [k for k in summaries if k.startswith("uniform")]
    best_uniform_name = max(uniform_names, key=lambda k: summaries[k]["total_reward"])

    heuristic_names = [
        k for k in summaries
        if k not in ("oracle", "best_fixed_per_class") and not k.startswith("uniform")
    ]
    best_heuristic_name = max(heuristic_names, key=lambda k: summaries[k]["total_reward"])

    r_uniform = np.array([r.total_reward for r in val_by_policy[best_uniform_name]])
    r_heur = np.array([r.total_reward for r in val_by_policy[best_heuristic_name]])
    r_oracle = np.array([r.total_reward for r in oracle_rbs])

    gap_heur_vs_uniform = paired_bootstrap_ci(r_heur, r_uniform)
    gap_oracle_vs_heur = paired_bootstrap_ci(r_oracle, r_heur)

    gate_passed = bool(gap_oracle_vs_heur["ci_low"] > 0.0)

    out = {
        "tuned_class_map": best_class_map,
        "tuned_aimd": {"grow_factor": best_aimd[0], "fail_thresh": best_aimd[1]},
        "n_val_scenarios": len(val_specs),
        "best_uniform_name": best_uniform_name,
        "best_heuristic_name": best_heuristic_name,
        "gap_best_heuristic_minus_best_uniform": gap_heur_vs_uniform,
        "gap_oracle_minus_best_heuristic": gap_oracle_vs_heur,
        "gate_passed": gate_passed,
        "val_summaries": summaries,
    }

    gate_json_path = os.path.join(artifacts_dir, "gate_results.json")
    with open(gate_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Best Uniform  : {best_uniform_name} ({summaries[best_uniform_name]['total_reward']:.4f})")
    print(f"Best Heuristic: {best_heuristic_name} ({summaries[best_heuristic_name]['total_reward']:.4f})")
    print(f"Oracle        : oracle ({summaries['oracle']['total_reward']:.4f})")
    print(f"gap(best_heuristic - best_uniform): {gap_heur_vs_uniform['mean']:.4f} "
          f"[{gap_heur_vs_uniform['ci_low']:.4f}, {gap_heur_vs_uniform['ci_high']:.4f}]")
    print(f"gap(oracle - best_heuristic)      : {gap_oracle_vs_heur['mean']:.4f} "
          f"[{gap_oracle_vs_heur['ci_low']:.4f}, {gap_oracle_vs_heur['ci_high']:.4f}]")
    print(f"HEADROOM GATE PASSED: {gate_passed}")

    if not gate_passed:
        md_path = os.path.join(os.path.dirname(__file__), "GATE_FAILED.md")
        lines = [
            "# RL Probe v2: Headroom Gate FAILED",
            "",
            f"- **Best Uniform**: `{best_uniform_name}` (`{summaries[best_uniform_name]['total_reward']:.4f}`)",
            f"- **Best Heuristic**: `{best_heuristic_name}` (`{summaries[best_heuristic_name]['total_reward']:.4f}`)",
            f"- **Oracle**: `{summaries['oracle']['total_reward']:.4f}`",
            f"- **`gap(best_heuristic - best_uniform)`**: `{gap_heur_vs_uniform['mean']:.4f}` "
            f"(95% CI: `[{gap_heur_vs_uniform['ci_low']:.4f}, {gap_heur_vs_uniform['ci_high']:.4f}]`)",
            f"- **`gap(oracle - best_heuristic)`**: `{gap_oracle_vs_heur['mean']:.4f}` "
            f"(95% CI: `[{gap_oracle_vs_heur['ci_low']:.4f}, {gap_oracle_vs_heur['ci_high']:.4f}]`)",
            "",
            "The 95% CI for `gap(oracle - best_heuristic)` includes zero; training is halted per protocol.",
            "",
            "## VAL Baseline Summary",
            "",
            "| Policy | Total Reward | r_delay | r_missed | r_false_alarm | r_probe_cost | Mean Delay (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k, v in summaries.items():
            lines.append(
                f"| `{k}` | {v['total_reward']:.4f} | {v['r_delay']:.4f} | {v['r_missed']:.4f} | "
                f"{v['r_false_alarm']:.4f} | {v['r_probe_cost']:.4f} | {v['mean_detection_delay']:.2f} |"
            )
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
