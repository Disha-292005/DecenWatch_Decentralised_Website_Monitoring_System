"""
audit/recompute_v4_after_f01.py

Recomputes the Candidate v3 vs Candidate v4 adoption comparison on 40 HELDOUT seeds
(2000-2039, 320 wide-latency scenarios) with F-01 fixed labels, saving output to
audit/v4_comparison_after_f01.json (read-only on models/ and rl*/).
"""

import json
import multiprocessing as mp
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from rl.eval_detector_v4 import (
    EVAL_ATTACKS,
    HELDOUT_EVAL_SEEDS,
    eval_scenario_worker,
    run_operating_point_replay,
)


def fast_seed_grouped_bootstrap_eval(df_attack: pd.DataFrame, score_col: str, n_boot: int = 1000):
    unique_seeds = df_attack["seed"].unique()
    n_seeds = len(unique_seeds)
    if n_seeds == 0:
        return {}

    per_seed = {}
    for s, g in df_attack.groupby("seed", sort=False):
        scores = g[score_col].to_numpy(dtype=np.float64)
        is_act = g["is_active_attack"].to_numpy(dtype=bool)
        is_hon = (g["role"].to_numpy() == "honest")
        is_flk = (g["role"].to_numpy() == "flaky")
        per_seed[s] = (
            scores[is_hon],
            scores[is_act],
            scores[is_flk],
        )

    boot_aucs = []
    boot_detects = []
    boot_honest_flags = []
    boot_flaky_flags = []

    rng = np.random.default_rng(42)

    for _ in range(n_boot):
        sample_seeds = rng.choice(unique_seeds, size=n_seeds, replace=True)
        hon_list = [per_seed[s][0] for s in sample_seeds if len(per_seed[s][0]) > 0]
        act_list = [per_seed[s][1] for s in sample_seeds if len(per_seed[s][1]) > 0]
        flk_list = [per_seed[s][2] for s in sample_seeds if len(per_seed[s][2]) > 0]

        hon_arr = np.concatenate(hon_list) if hon_list else np.empty(0)
        act_arr = np.concatenate(act_list) if act_list else np.empty(0)
        flk_arr = np.concatenate(flk_list) if flk_list else np.empty(0)

        if len(act_arr) > 0 and len(hon_arr) > 0:
            y_true = np.concatenate([np.zeros(len(hon_arr), dtype=int), np.ones(len(act_arr), dtype=int)])
            mal_score = 1.0 - np.concatenate([hon_arr, act_arr])
            try:
                boot_aucs.append(roc_auc_score(y_true, mal_score))
            except Exception:
                pass

        if len(act_arr) > 0:
            boot_detects.append(float((act_arr < 0.80).mean()))

        if len(hon_arr) > 0:
            boot_honest_flags.append(float((hon_arr < 0.80).mean()))

        if len(flk_arr) > 0:
            boot_flaky_flags.append(float((flk_arr < 0.80).mean()))

    def ci(arr):
        if not arr:
            return 0.0, 0.0, 0.0
        return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "auc": ci(boot_aucs),
        "detect": ci(boot_detects),
        "honest_flag": ci(boot_honest_flags),
        "flaky_flag": ci(boot_flaky_flags),
    }


def main():
    cand_v3_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    cand_v4_dir = os.path.join(REPO_ROOT, "models", "candidate_v4")

    tasks = []
    for att in EVAL_ATTACKS:
        for s in HELDOUT_EVAL_SEEDS:
            spec_att = "onoff" if "onoff" in att else att
            params = {}
            if att == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5, "subtle_variant": "latency_only" if s % 2 == 0 else "latency_plus_failures"}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}
            elif att == "collusion":
                params = {"lie_fraction": 0.25, "wake_epoch": 5, "collusion_group_size": 4 if s % 2 == 0 else 3}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

            spec_dict = {
                "spec_attack_name": att,
                "N": 20,
                "epochs": 60,
                "attack_type": spec_att,
                "malicious_ratio": 0.20,  # Rely directly on F-01 fix for flaky!
                "flaky_ratio": (0.30 if att == "flaky" else 0.15),
                "attack_params": params,
                "seed": s,
            }
            tasks.append((spec_dict, cand_v3_dir, cand_v4_dir, True))

    n_workers = min(8, mp.cpu_count() or 4)
    with mp.Pool(processes=n_workers) as pool:
        all_results = pool.map(eval_scenario_worker, tasks)

    all_recs = [r for res in all_results for r in res["records"]]
    df = pd.DataFrame(all_recs)

    worst_v3 = max(res["worst_rate_v3"] for res in all_results)
    worst_v4 = max(res["worst_rate_v4"] for res in all_results)
    worst_abl = max(res["worst_rate_abl"] for res in all_results)

    per_attack = {}
    for att in EVAL_ATTACKS:
        sub = df[df["attack_type"] == att]
        per_attack[att] = {
            "v3": fast_seed_grouped_bootstrap_eval(sub, "score_v3", n_boot=1000),
            "v4": fast_seed_grouped_bootstrap_eval(sub, "score_v4", n_boot=1000),
            "v4_abl": fast_seed_grouped_bootstrap_eval(sub, "score_v4_abl", n_boot=1000),
        }

    op_030 = run_operating_point_replay(all_results, alpha=0.30, ts=0.60)
    op_020 = run_operating_point_replay(all_results, alpha=0.20, ts=0.58)

    subtle_pass = per_attack["subtle_drift"]["v4"]["auc"][1] > per_attack["subtle_drift"]["v3"]["auc"][0]
    collusion_pass = per_attack["collusion"]["v4"]["auc"][1] > per_attack["collusion"]["v3"]["auc"][0]
    hfq_diff = op_030["score_v4"]["honest_fq"] - op_030["score_v3"]["honest_fq"]
    hfq_pass = hfq_diff <= 0.005
    worst_pass = worst_v4 <= worst_v3
    adopt_v4 = bool(subtle_pass and collusion_pass and hfq_pass and worst_pass)

    out = {
        "n_scenarios": len(all_results),
        "worst_honest_v3": worst_v3,
        "worst_honest_v4": worst_v4,
        "worst_honest_abl": worst_abl,
        "op_0.30_0.60": op_030,
        "op_0.20_0.58": op_020,
        "per_attack": per_attack,
        "adoption_audit": {
            "subtle_pass": bool(subtle_pass),
            "collusion_pass": bool(collusion_pass),
            "hfq_pass": bool(hfq_pass),
            "hfq_diff": float(hfq_diff),
            "worst_honest_pass": bool(worst_pass),
            "adopt_v4": adopt_v4,
        },
    }
    out_path = os.path.join(os.path.dirname(__file__), "v4_comparison_after_f01.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} | adopt_v4={adopt_v4} | worst_v3={worst_v3:.4f} | worst_v4={worst_v4:.4f}")


if __name__ == "__main__":
    main()
