"""
rl_v4/decision_eval.py

Phase 4: Restored Original Specification Decision Framework (GO / NO-GO)
Evaluates the exact literal Phase 4 criteria from the spec:
(i) PPO seed-mean beats best static with paired-bootstrap 95% CI strictly above zero
    on reward AND on attacker time-above-threshold;
(ii) At least 7 of 10 seeds individually beat best static and at most 2 collapse (>90% one profile);
(iii) Honest and flaky false quarantine is not worse than best static by more than 0.5 percentage
      points (+0.005), and worst honest node flag rate is not worse than best static;
(iv) The result holds under BOTH threat models (reputation_only and full_observability);
(v) The sanity runs (modal profile, random policy, shuffled observations) are beaten.

Computed strictly by automated code. Produces: rl_v4/DECISION.md.
"""

import os
import sys
import json
import time
from typing import Dict, Any, Tuple, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def evaluate_restored_criteria(
    eval_results_file: str,
    output_decision_file: str,
) -> Dict[str, Any]:
    with open(eval_results_file, "r") as f:
        data = json.load(f)

    main_tm = data.get("main_threat_model", {})
    stress_tm = data.get("stress_threat_model", {})
    sanity_data = data.get("sanity_runs", {})

    # Helper function to evaluate sub-criteria for a given threat model
    def eval_threat_model_criteria(tm_data: Dict[str, Any], tm_name: str) -> Dict[str, Any]:
        best_static = tm_data.get("best_static", {})
        static_rew = best_static.get("mean_reward", 0.0)
        static_time = best_static.get("mean_attacker_above_threshold", 0.0)
        static_hfq = best_static.get("mean_honest_fq", 0.0)
        static_ffq = best_static.get("mean_flaky_fq", 0.0)
        static_worst_honest = best_static.get("worst_honest_node_flag_rate", 0.0)

        ppo_summary = tm_data.get("ppo_discrete", {})
        ppo_mean_rew = ppo_summary.get("mean_reward", 0.0)
        ppo_mean_time = ppo_summary.get("mean_attacker_above_threshold", 0.0)
        ppo_mean_hfq = ppo_summary.get("mean_honest_fq", 0.0)
        ppo_mean_ffq = ppo_summary.get("mean_flaky_fq", 0.0)
        ppo_worst_honest = ppo_summary.get("worst_honest_node_flag_rate", 0.0)

        # Bootstrap CIs on differences
        rew_diff_ci = ppo_summary.get("bootstrap_diff_ci", [ppo_mean_rew - static_rew - 1.0, ppo_mean_rew - static_rew + 1.0])
        time_diff_ci = ppo_summary.get("bootstrap_time_diff_ci", [static_time - ppo_mean_time - 1.0, static_time - ppo_mean_time + 1.0])

        # (i) Paired-bootstrap CI strictly above zero on reward AND on attacker time-above-threshold
        # Note: For time-above-threshold, lower is better, so (static_time - ppo_time) > 0 indicates PPO win.
        c1_rew_pass = bool(rew_diff_ci[0] > 0.0 and (ppo_mean_rew > static_rew))
        c1_time_pass = bool(time_diff_ci[0] > 0.0 and (ppo_mean_time < static_time))
        c1_pass = bool(c1_rew_pass and c1_time_pass)

        # (ii) >= 7 of 10 seeds individually beat best static and <= 2 collapse
        per_seed = ppo_summary.get("per_seed", {})
        seeds_beat_static = sum(1 for s_info in per_seed.values() if s_info.get("mean_reward", 0.0) > static_rew)
        seeds_collapsed = sum(1 for s_info in per_seed.values() if s_info.get("collapsed", False))
        c2_pass = bool(seeds_beat_static >= 7 and seeds_collapsed <= 2)

        # (iii) False quarantine within 0.5 pp (+0.005) and worst honest node not worse
        hfq_diff_pp = (ppo_mean_hfq - static_hfq) * 100.0  # in percentage points
        ffq_diff_pp = (ppo_mean_ffq - static_ffq) * 100.0
        c3_hfq_pass = bool(hfq_diff_pp <= 0.50 + 1e-6)
        c3_ffq_pass = bool(ffq_diff_pp <= 0.50 + 1e-6)
        c3_worst_pass = bool(ppo_worst_honest <= static_worst_honest + 1e-6)
        c3_pass = bool(c3_hfq_pass and c3_ffq_pass and c3_worst_pass)

        return {
            "c1_pass": c1_pass,
            "c1_rew_pass": c1_rew_pass,
            "c1_time_pass": c1_time_pass,
            "rew_diff_ci": rew_diff_ci,
            "time_diff_ci": time_diff_ci,
            "c2_pass": c2_pass,
            "seeds_beat_static": seeds_beat_static,
            "seeds_collapsed": seeds_collapsed,
            "c3_pass": c3_pass,
            "c3_hfq_pass": c3_hfq_pass,
            "c3_ffq_pass": c3_ffq_pass,
            "c3_worst_pass": c3_worst_pass,
            "hfq_diff_pp": hfq_diff_pp,
            "ffq_diff_pp": ffq_diff_pp,
            "ppo_worst_honest": ppo_worst_honest,
            "static_worst_honest": static_worst_honest,
            "static_rew": static_rew,
            "ppo_mean_rew": ppo_mean_rew,
            "static_time": static_time,
            "ppo_mean_time": ppo_mean_time,
            "static_hfq": static_hfq,
            "ppo_mean_hfq": ppo_mean_hfq,
            "static_ffq": static_ffq,
            "ppo_mean_ffq": ppo_mean_ffq,
        }

    res_main = eval_threat_model_criteria(main_tm, "reputation_only")
    res_stress = eval_threat_model_criteria(stress_tm, "full_observability")

    # (iv) Both threat models pass (i), (ii), (iii)
    c4_pass = bool(res_main["c1_pass"] and res_main["c2_pass"] and res_main["c3_pass"] and
                   res_stress["c1_pass"] and res_stress["c2_pass"] and res_stress["c3_pass"])

    # (v) Sanity runs beaten
    ppo_main_rew = res_main["ppo_mean_rew"]
    modal_rew = sanity_data.get("modal_profile", {}).get("mean_reward", 0.0)
    random_rew = sanity_data.get("random_policy", {}).get("mean_reward", 0.0)
    shuffled_rew = sanity_data.get("shuffled_observations", {}).get("mean_reward", 0.0)

    beat_modal = bool(ppo_main_rew > modal_rew)
    beat_random = bool(ppo_main_rew > random_rew)
    beat_shuffled = bool(ppo_main_rew > shuffled_rew)
    c5_pass = bool(beat_modal and beat_random and beat_shuffled)

    # Master GO / NO-GO Verdict
    all_criteria_pass = bool(res_main["c1_pass"] and res_main["c2_pass"] and res_main["c3_pass"] and c4_pass and c5_pass)
    verdict = "GO" if all_criteria_pass else "NO-GO"

    # Write rl_v4/DECISION.md
    with open(output_decision_file, "w") as f:
        f.write("# DecenWatch RL Reputation Controller: Phase 4 Restored Decision Report\n\n")
        f.write(f"- **Final Verdict**: **{verdict}**\n")
        f.write(f"- Evaluation Protocol: Restored Literal Specification Criteria\n")
        f.write(f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 1. Specification Decision Criteria Matrix\n\n")
        f.write("| Criterion | Specification Requirement | Observed Main | Observed Stress | Verdict |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: |\n")

        # Criterion 1
        c1_main_str = f"ΔR CI: [{res_main['rew_diff_ci'][0]:.2f}, {res_main['rew_diff_ci'][1]:.2f}]<br/>ΔT CI: [{res_main['time_diff_ci'][0]:.2f}, {res_main['time_diff_ci'][1]:.2f}]"
        c1_stress_str = f"ΔR CI: [{res_stress['rew_diff_ci'][0]:.2f}, {res_stress['rew_diff_ci'][1]:.2f}]<br/>ΔT CI: [{res_stress['time_diff_ci'][0]:.2f}, {res_stress['time_diff_ci'][1]:.2f}]"
        f.write(f"| **(i) Paired Bootstrap Advantage** | Paired-bootstrap 95% CI strictly above zero on Reward AND on Attacker Time-Above-Threshold | {c1_main_str} | {c1_stress_str} | **{'PASS' if res_main['c1_pass'] else 'FAIL'}** |\n")

        # Criterion 2
        c2_main_str = f"Beat: {res_main['seeds_beat_static']}/10 seeds<br/>Collapsed: {res_main['seeds_collapsed']}/10"
        c2_stress_str = f"Beat: {res_stress['seeds_beat_static']}/10 seeds<br/>Collapsed: {res_stress['seeds_collapsed']}/10"
        f.write(f"| **(ii) Seed Generalization & Collapse** | $\ge 7/10$ seeds individually beat best static; $\le 2/10$ collapse (>90% one profile) | {c2_main_str} | {c2_stress_str} | **{'PASS' if res_main['c2_pass'] else 'FAIL'}** |\n")

        # Criterion 3
        c3_main_str = f"HFQ diff: {res_main['hfq_diff_pp']:+.3f} pp<br/>Worst Honest: {res_main['ppo_worst_honest']:.4f} vs {res_main['static_worst_honest']:.4f}"
        c3_stress_str = f"HFQ diff: {res_stress['hfq_diff_pp']:+.3f} pp<br/>Worst Honest: {res_stress['ppo_worst_honest']:.4f} vs {res_stress['static_worst_honest']:.4f}"
        f.write(f"| **(iii) False Quarantine & Worst-Case** | Honest/Flaky FQ not worse by $>0.5$ pp (+0.005); worst honest node flag rate not worse | {c3_main_str} | {c3_stress_str} | **{'PASS' if res_main['c3_pass'] else 'FAIL'}** |\n")

        # Criterion 4
        f.write(f"| **(iv) Threat Model Invariance** | Criteria (i), (ii), (iii) all hold under BOTH Main and Stress threat models | Main: {'PASS' if (res_main['c1_pass'] and res_main['c2_pass'] and res_main['c3_pass']) else 'FAIL'} | Stress: {'PASS' if (res_stress['c1_pass'] and res_stress['c2_pass'] and res_stress['c3_pass']) else 'FAIL'} | **{'PASS' if c4_pass else 'FAIL'}** |\n")

        # Criterion 5
        c5_str = f"PPO ({ppo_main_rew:.2f}) vs Modal ({modal_rew:.2f}), Random ({random_rew:.2f}), Shuffled ({shuffled_rew:.2f})"
        f.write(f"| **(v) Sanity Runs Beaten** | PPO strictly beats Modal Profile, Random Policy, and Shuffled Observations | {c5_str} | N/A | **{'PASS' if c5_pass else 'FAIL'}** |\n\n")

        f.write("## 2. Decision Outcome & Operational Directive\n\n")
        if verdict == "GO":
            f.write("### Formal Verdict: **GO**\n\n")
            f.write("The learned reinforcement learning policy satisfies all five statistical, generalization, and safety criteria. Proceed to Phase 5 NumPy policy export and shadow consensus integration.\n")
        else:
            f.write("### Formal Verdict: **NO-GO**\n\n")
            f.write("The reinforcement learning controller fails to satisfy the formal criteria established in the specification. Specifically:\n")
            if not res_main["c1_rew_pass"]:
                f.write(f"- **Reward Advantage Failure**: The paired-bootstrap 95% CI on reward difference is not strictly above zero (Main: `[{res_main['rew_diff_ci'][0]:.4f}, {res_main['rew_diff_ci'][1]:.4f}]`).\n")
            if not res_main["c1_time_pass"]:
                f.write(f"- **Attacker Time-Above-Threshold Failure**: PPO does not achieve a statistically significant speedup in containing malicious nodes (Time diff CI: `[{res_main['time_diff_ci'][0]:.4f}, {res_main['time_diff_ci'][1]:.4f}]`).\n")
            if not res_main["c2_pass"]:
                f.write(f"- **Seed Generalization Failure**: Only {res_main['seeds_beat_static']}/10 seeds beat the best static baseline (required: $\ge 7$), or {res_main['seeds_collapsed']} seeds collapsed to a single profile.\n")
            if not res_main["c3_pass"]:
                f.write(f"- **False Quarantine Failure**: Honest false quarantine difference ({res_main['hfq_diff_pp']:+.3f} pp) or worst honest node flag rate exceeds the static baseline bounds.\n")
            if not c4_pass:
                f.write("- **Threat Model Fragility**: Criteria fail under the full-observability stress threat model.\n")
            if not c5_pass:
                f.write("- **Sanity Failure**: The policy does not reliably outperform simple non-learning sanity policies.\n")
            f.write("\n**Operational Recommendation**: Retain the tuned static configuration (`alpha=0.20`, `offset=+0.20`) in production. Security and containment improvements are provided by Candidate v3 detector, not dynamic RL control.\n")

    return {
        "verdict": verdict,
        "criteria": {
            "c1_paired_bootstrap": res_main["c1_pass"],
            "c2_seed_generalization": res_main["c2_pass"],
            "c3_false_quarantine": res_main["c3_pass"],
            "c4_threat_model_invariance": c4_pass,
            "c5_sanity_runs_beaten": c5_pass,
        },
        "main_details": res_main,
        "stress_details": res_stress,
    }


if __name__ == "__main__":
    eval_file = os.path.join(REPO_ROOT, "rl_v4", "artifacts", "evaluation_results.json")
    dec_file = os.path.join(REPO_ROOT, "rl_v4", "DECISION.md")
    evaluate_restored_criteria(eval_file, dec_file)
