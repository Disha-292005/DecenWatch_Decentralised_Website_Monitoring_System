#!/usr/bin/env python3
"""
rl/select_operating_point.py

Step 3 Operating Point Grid Search:
Using the adopted detector (Candidate v3), evaluates a grid of:
  alpha in {0.1, 0.2, 0.3, 0.5} x T_S in {0.38, 0.50, 0.60, 0.70}
  plus (alpha=0.20, offset=+0.20) [rl_v4's best static]
in the closed-loop simulator with static AND reactive attackers under both threat models.

Selection Objective:
  Minimize honest/flaky false quarantine subject to:
    containment >= baseline static (alpha=0.30, T_S=0.38).
Chosen strictly on TRAIN+VAL scenarios only.
Evaluates HELDOUT only for the chosen point and default baseline.
Outputs:
  - configs/operating_point.json
  - perf/results/operating_point_grid_results.json
"""

import os
import sys
import time
import json
import random
import multiprocessing as mp
from dataclasses import asdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import __main__
from rl.train_detector_v3 import DetectorFeatureExtractorV3, FEATURES_V3, PlattCalibrator
__main__.PlattCalibrator = PlattCalibrator
if "__mp_main__" in sys.modules:
    sys.modules["__mp_main__"].PlattCalibrator = PlattCalibrator

from rl_v4.env_closed import (
    DecenWatchEnvV4,
    ScenarioConfig,
    ThreatModel,
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
    build_scenario_config,
    TARGET_URLS,
)
from rl_v4.baselines import StaticController, run_episode
from rl_v4.evaluate import HELDOUT_SEEDS, HELDOUT_ATTACKS, build_heldout_scenarios, bootstrap_ci

CANDIDATE_V3_DIR = os.path.join(REPO_ROOT, "models", "candidate_v3")

# Train & Val splits
TRAIN_SEEDS = list(range(1000, 1030))  # 30 seeds
VAL_SEEDS = list(range(1500, 1515))    # 15 seeds

TRAIN_VAL_ATTACKS = [
    "blatant",
    "flapping",
    "periodic_onoff",
    "subtle_drift",  # failure/mixed only
    "reactive",      # margins 0.05, 0.30 only
    "slow_poison",
    "flaky_only",
    "honest_only",
]


def build_train_val_scenarios() -> List[ScenarioConfig]:
    """Generates deterministic TRAIN and VAL scenarios excluding held-out attack variants."""
    scenarios = []
    
    # Combined seeds
    all_seeds = [(s, "train") for s in TRAIN_SEEDS] + [(s, "val") for s in VAL_SEEDS]
    
    for seed, split in all_seeds:
        rng = random.Random(seed)
        # Alternate threat models
        tm = ThreatModel.FULL_OBSERVABILITY if (seed % 2 == 1) else ThreatModel.REPUTATION_ONLY
        
        # Pick attacker
        att = TRAIN_VAL_ATTACKS[seed % len(TRAIN_VAL_ATTACKS)]
        cfg = build_scenario_config(seed, att, threat_model=tm, N=20)
        
        # Enforce training rules
        if att == "subtle_drift":
            cfg.attack_params["subtle_variant"] = "failure_only" if (seed % 2 == 0) else "both"
        elif att == "reactive":
            cfg.attack_params["margin"] = 0.05 if (seed % 2 == 0) else 0.30
            
        scenarios.append(cfg)
        
    return scenarios


_worker_env = None

def _eval_worker_init():
    global _worker_env
    _worker_env = DecenWatchEnvV4(
        model_dir=CANDIDATE_V3_DIR,
        discrete_actions=True,
    )


def _eval_worker_task(args: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    global _worker_env
    cfg_dict, ctrl_spec = args
    
    cfg = ScenarioConfig(
        scenario_id=cfg_dict["scenario_id"],
        seed=cfg_dict["seed"],
        attacker_role=cfg_dict["attacker_role"],
        threat_model=ThreatModel(cfg_dict["threat_model"]),
        N=cfg_dict["N"],
        n_malicious=cfg_dict["n_malicious"],
        n_flaky=cfg_dict["n_flaky"],
        attack_params=cfg_dict["attack_params"],
    )
    
    alpha = ctrl_spec["alpha"]
    offset = ctrl_spec["offset"]
    
    ctrl = StaticController(alpha=alpha, offset=offset, name=ctrl_spec["name"])
    res = run_episode(_worker_env, cfg, ctrl)
    return {
        "ctrl_name": ctrl_spec["name"],
        "containment": res["containment"],
        "honest_false_quar": res["honest_false_quar"],
        "flaky_false_quar": res["flaky_false_quar"],
        "worst_honest_flag_rate": res["worst_honest_flag_rate"],
        "total_reward": res["total_reward"],
        "detection_delay": res["detection_delay"],
    }


def run_operating_point_selection():
    print("=" * 90)
    print("DECENWATCH OPERATING POINT SELECTION (GRID SEARCH ON TRAIN+VAL)")
    print("=" * 90)
    
    # 1. Define candidate configurations
    # Grid: alpha in {0.1, 0.2, 0.3, 0.5} x T_S in {0.38, 0.50, 0.60, 0.70}
    # offset = T_S - 0.38
    # plus (alpha=0.20, offset=+0.20) [T_S=0.58]
    alphas = [0.1, 0.2, 0.3, 0.5]
    t_suspicious_values = [0.38, 0.50, 0.60, 0.70]
    
    candidates = []
    
    for a in alphas:
        for ts in t_suspicious_values:
            off = round(ts - 0.38, 4)
            name = f"alpha={a:.2f}_TS={ts:.2f}_off={off:+.2f}"
            candidates.append({
                "name": name,
                "alpha": a,
                "ts": ts,
                "offset": off,
                "healthy_t": round(0.60 + off, 4),
                "faulty_t": round(0.20 + off, 4),
            })
            
    # Add rl_v4's best static (alpha=0.20, offset=+0.20 -> TS=0.58)
    cand_best_static = {
        "name": "alpha=0.20_TS=0.58_off=+0.20 (rl_v4 best static)",
        "alpha": 0.20,
        "ts": 0.58,
        "offset": 0.20,
        "healthy_t": 0.80,
        "faulty_t": 0.40,
    }
    # Avoid duplicate if already present
    if not any(c["alpha"] == 0.20 and abs(c["offset"] - 0.20) < 1e-4 for c in candidates):
        candidates.append(cand_best_static)
        
    print(f"Total candidate configurations in grid: {len(candidates)}")
    
    # 2. Build TRAIN + VAL scenarios
    train_val_scenarios = build_train_val_scenarios()
    print(f"Generated {len(train_val_scenarios)} TRAIN+VAL scenarios ({len(TRAIN_SEEDS)} train, {len(VAL_SEEDS)} val).")
    
    # Convert scenarios to serializable dicts
    scenario_dicts = [
        {
            "scenario_id": sc.scenario_id,
            "seed": sc.seed,
            "attacker_role": sc.attacker_role,
            "threat_model": sc.threat_model.value,
            "N": sc.N,
            "n_malicious": sc.n_malicious,
            "n_flaky": sc.n_flaky,
            "attack_params": sc.attack_params,
        }
        for sc in train_val_scenarios
    ]
    
    # Build tasks: len(candidates) * len(scenario_dicts)
    tasks = []
    for cand in candidates:
        for sc in scenario_dicts:
            tasks.append((sc, cand))
            
    print(f"Evaluating {len(tasks)} episodes across CPU worker pool...")
    t0 = time.perf_counter()
    n_workers = min(10, mp.cpu_count() or 4)
    with mp.Pool(processes=n_workers, initializer=_eval_worker_init) as pool:
        all_results = pool.map(_eval_worker_task, tasks)
    print(f"Completed {len(tasks)} episodes in {time.perf_counter() - t0:.2f}s.")
    
    # Aggregate by candidate
    from collections import defaultdict
    cand_metrics = defaultdict(lambda: {
        "containment": [],
        "honest_false_quar": [],
        "flaky_false_quar": [],
        "worst_honest_flag_rate": [],
        "total_reward": [],
        "detection_delay": [],
    })
    
    for r in all_results:
        cname = r["ctrl_name"]
        cand_metrics[cname]["containment"].append(r["containment"])
        cand_metrics[cname]["honest_false_quar"].append(r["honest_false_quar"])
        cand_metrics[cname]["flaky_false_quar"].append(r["flaky_false_quar"])
        cand_metrics[cname]["worst_honest_flag_rate"].append(r["worst_honest_flag_rate"])
        cand_metrics[cname]["total_reward"].append(r["total_reward"])
        cand_metrics[cname]["detection_delay"].append(r["detection_delay"])
        
    summary_table = []
    baseline_cand_name = "alpha=0.30_TS=0.38_off=+0.00"
    baseline_containment = None
    
    for cand in candidates:
        cname = cand["name"]
        m = cand_metrics[cname]
        mean_cont = float(np.mean(m["containment"]))
        mean_hfq = float(np.mean(m["honest_false_quar"]))
        mean_ffq = float(np.mean(m["flaky_false_quar"]))
        mean_worst_honest = float(np.mean(m["worst_honest_flag_rate"]))
        mean_rew = float(np.mean(m["total_reward"]))
        mean_delay = float(np.mean(m["detection_delay"]))
        
        # Non-malicious false quarantine (weighted combined)
        # N=20 has on average 13 honest and 3 flaky
        combined_fq = (13.0 * mean_hfq + 3.0 * mean_ffq) / 16.0
        
        row = {
            "name": cname,
            "alpha": cand["alpha"],
            "ts": cand["ts"],
            "offset": cand["offset"],
            "healthy_t": cand["healthy_t"],
            "faulty_t": cand["faulty_t"],
            "containment": mean_cont,
            "honest_fq": mean_hfq,
            "flaky_fq": mean_ffq,
            "combined_fq": combined_fq,
            "worst_honest_flag_rate": mean_worst_honest,
            "total_reward": mean_rew,
            "detection_delay": mean_delay,
        }
        summary_table.append(row)
        if cname == baseline_cand_name:
            baseline_containment = mean_cont
            
    if baseline_containment is None:
        # Fallback to default
        baseline_containment = summary_table[0]["containment"]
        
    print(f"\nBaseline Static ({baseline_cand_name}) Containment on Train+Val: {baseline_containment:.4f}")
    
    # 3. Apply Selection Criteria:
    # Minimize combined_fq subject to containment >= baseline_containment
    feasible = [r for r in summary_table if r["containment"] >= (baseline_containment - 1e-4)]
    print(f"Feasible candidates meeting containment >= baseline ({baseline_containment:.4f}): {len(feasible)} / {len(summary_table)}")
    
    # Sort feasible by combined_fq ascending, then honest_fq ascending, then containment descending
    feasible.sort(key=lambda x: (x["combined_fq"], x["honest_fq"], -x["containment"]))
    chosen = feasible[0]
    
    print("\n" + "=" * 90)
    print("CHOSEN OPERATING POINT ON TRAIN+VAL:")
    print(f"  Configuration: {chosen['name']}")
    print(f"  Alpha        : {chosen['alpha']}")
    print(f"  T_S          : {chosen['ts']} (offset {chosen['offset']:+0.2f})")
    print(f"  T_H, T_F     : {chosen['healthy_t']}, {chosen['faulty_t']}")
    print(f"  Containment  : {chosen['containment'] * 100:.2f}% (Baseline: {baseline_containment * 100:.2f}%)")
    print(f"  Honest FQ    : {chosen['honest_fq'] * 100:.4f}%")
    print(f"  Flaky FQ     : {chosen['flaky_fq'] * 100:.4f}%")
    print(f"  Combined FQ  : {chosen['combined_fq'] * 100:.4f}%")
    print("=" * 90)
    
    # Print comparison table
    print("\nSummary Table (Top 5 Feasible + Baseline):")
    print(f"{'Config':<42} | {'Cont.':<8} | {'Honest FQ':<10} | {'Flaky FQ':<10} | {'Comb. FQ':<10}")
    print("-" * 90)
    for r in feasible[:5]:
        print(f"{r['name']:<42} | {r['containment']*100:6.2f}% | {r['honest_fq']*100:8.4f}% | {r['flaky_fq']*100:8.4f}% | {r['combined_fq']*100:8.4f}%")
    print("-" * 90)
    base_row = next(r for r in summary_table if r["name"] == baseline_cand_name)
    print(f"{base_row['name']:<42} | {base_row['containment']*100:6.2f}% | {base_row['honest_fq']*100:8.4f}% | {base_row['flaky_fq']*100:8.4f}% | {base_row['combined_fq']*100:8.4f}% [BASELINE]")
    
    # 4. Evaluate HELDOUT (seeds 2000-2199) for Chosen Point and Default Baseline
    print("\n" + "=" * 90)
    print("EVALUATING CHOSEN POINT AND DEFAULT BASELINE ON 200 HELDOUT SCENARIOS")
    print("=" * 90)
    
    heldout_scenarios_rep = build_heldout_scenarios(threat_model=ThreatModel.REPUTATION_ONLY, N=20)
    heldout_scenarios_full = build_heldout_scenarios(threat_model=ThreatModel.FULL_OBSERVABILITY, N=20)
    
    def eval_heldout_for_config(ctrl_cfg: Dict[str, Any], sc_list: List[ScenarioConfig]) -> Dict[str, Any]:
        sc_dicts = [
            {
                "scenario_id": sc.scenario_id,
                "seed": sc.seed,
                "attacker_role": sc.attacker_role,
                "threat_model": sc.threat_model.value,
                "N": sc.N,
                "n_malicious": sc.n_malicious,
                "n_flaky": sc.n_flaky,
                "attack_params": sc.attack_params,
            }
            for sc in sc_list
        ]
        held_tasks = [(sc, ctrl_cfg) for sc in sc_dicts]
        with mp.Pool(processes=n_workers, initializer=_eval_worker_init) as p:
            h_results = p.map(_eval_worker_task, held_tasks)
            
        conts = [r["containment"] for r in h_results]
        hfqs = [r["honest_false_quar"] for r in h_results]
        ffqs = [r["flaky_false_quar"] for r in h_results]
        rews = [r["total_reward"] for r in h_results]
        delays = [r["detection_delay"] for r in h_results]
        
        return {
            "containment_ci": bootstrap_ci(conts),
            "honest_fq_ci": bootstrap_ci(hfqs),
            "flaky_fq_ci": bootstrap_ci(ffqs),
            "reward_ci": bootstrap_ci(rews),
            "detection_delay_ci": bootstrap_ci(delays),
        }
        
    print("Evaluating Chosen Point on Held-Out (Reputation Only)...")
    chosen_held_rep = eval_heldout_for_config(chosen, heldout_scenarios_rep)
    print("Evaluating Chosen Point on Held-Out (Full Observability)...")
    chosen_held_full = eval_heldout_for_config(chosen, heldout_scenarios_full)
    
    print("Evaluating Baseline on Held-Out (Reputation Only)...")
    base_held_rep = eval_heldout_for_config(base_row, heldout_scenarios_rep)
    print("Evaluating Baseline on Held-Out (Full Observability)...")
    base_held_full = eval_heldout_for_config(base_row, heldout_scenarios_full)
    
    print("\nHELDOUT COMPARISON RESULTS:")
    print(f"Chosen ({chosen['name']}):")
    print(f"  Reputation Only    : Cont={chosen_held_rep['containment_ci'][0]*100:.2f}% [{chosen_held_rep['containment_ci'][1]*100:.2f}%, {chosen_held_rep['containment_ci'][2]*100:.2f}%], Honest FQ={chosen_held_rep['honest_fq_ci'][0]*100:.4f}%, Flaky FQ={chosen_held_rep['flaky_fq_ci'][0]*100:.4f}%")
    print(f"  Full Observability : Cont={chosen_held_full['containment_ci'][0]*100:.2f}% [{chosen_held_full['containment_ci'][1]*100:.2f}%, {chosen_held_full['containment_ci'][2]*100:.2f}%], Honest FQ={chosen_held_full['honest_fq_ci'][0]*100:.4f}%, Flaky FQ={chosen_held_full['flaky_fq_ci'][0]*100:.4f}%")
    print(f"Baseline ({base_row['name']}):")
    print(f"  Reputation Only    : Cont={base_held_rep['containment_ci'][0]*100:.2f}% [{base_held_rep['containment_ci'][1]*100:.2f}%, {base_held_rep['containment_ci'][2]*100:.2f}%], Honest FQ={base_held_rep['honest_fq_ci'][0]*100:.4f}%, Flaky FQ={base_held_rep['flaky_fq_ci'][0]*100:.4f}%")
    print(f"  Full Observability : Cont={base_held_full['containment_ci'][0]*100:.2f}% [{base_held_full['containment_ci'][1]*100:.2f}%, {base_held_full['containment_ci'][2]*100:.2f}%], Honest FQ={base_held_full['honest_fq_ci'][0]*100:.4f}%, Flaky FQ={base_held_full['flaky_fq_ci'][0]*100:.4f}%")
    
    # 5. Save artifacts
    results_dir = os.path.join(REPO_ROOT, "perf", "results")
    os.makedirs(results_dir, exist_ok=True)
    grid_results_path = os.path.join(results_dir, "operating_point_grid_results.json")
    
    grid_payload = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "detector": "Candidate v3 (models/candidate_v3)",
            "train_seeds": TRAIN_SEEDS,
            "val_seeds": VAL_SEEDS,
            "heldout_seeds": HELDOUT_SEEDS,
        },
        "grid_summary": summary_table,
        "selection": {
            "baseline": base_row,
            "chosen": chosen,
            "selection_criterion": "minimize combined_fq subject to containment >= baseline static on TRAIN+VAL",
        },
        "heldout_evaluation": {
            "chosen": {
                "reputation_only": chosen_held_rep,
                "full_observability": chosen_held_full,
            },
            "baseline": {
                "reputation_only": base_held_rep,
                "full_observability": base_held_full,
            },
        },
    }
    
    with open(grid_results_path, "w") as f:
        json.dump(grid_payload, f, indent=2)
    print(f"\nSaved grid search results to {grid_results_path}")
    
    configs_dir = os.path.join(REPO_ROOT, "configs")
    os.makedirs(configs_dir, exist_ok=True)
    operating_point_path = os.path.join(configs_dir, "operating_point.json")
    
    op_payload = {
        "selected_configuration": {
            "name": chosen["name"],
            "alpha": chosen["alpha"],
            "T_S": chosen["ts"],
            "offset": chosen["offset"],
            "T_H": chosen["healthy_t"],
            "T_F": chosen["faulty_t"],
        },
        "default_baseline": {
            "name": base_row["name"],
            "alpha": base_row["alpha"],
            "T_S": base_row["ts"],
            "offset": base_row["offset"],
            "T_H": base_row["healthy_t"],
            "T_F": base_row["faulty_t"],
        },
        "evidence_path": "perf/results/operating_point_grid_results.json",
        "train_val_metrics": {
            "chosen_containment": chosen["containment"],
            "chosen_honest_fq": chosen["honest_fq"],
            "chosen_flaky_fq": chosen["flaky_fq"],
            "chosen_combined_fq": chosen["combined_fq"],
            "baseline_containment": base_row["containment"],
            "baseline_honest_fq": base_row["honest_fq"],
            "baseline_flaky_fq": base_row["flaky_fq"],
            "baseline_combined_fq": base_row["combined_fq"],
        },
        "heldout_metrics": {
            "chosen": {
                "containment_rep_ci": chosen_held_rep["containment_ci"],
                "honest_fq_rep_ci": chosen_held_rep["honest_fq_ci"],
                "flaky_fq_rep_ci": chosen_held_rep["flaky_fq_ci"],
                "containment_full_ci": chosen_held_full["containment_ci"],
                "honest_fq_full_ci": chosen_held_full["honest_fq_ci"],
                "flaky_fq_full_ci": chosen_held_full["flaky_fq_ci"],
            },
            "baseline": {
                "containment_rep_ci": base_held_rep["containment_ci"],
                "honest_fq_rep_ci": base_held_rep["honest_fq_ci"],
                "flaky_fq_rep_ci": base_held_rep["flaky_fq_ci"],
                "containment_full_ci": base_held_full["containment_ci"],
                "honest_fq_full_ci": base_held_full["honest_fq_ci"],
                "flaky_fq_full_ci": base_held_full["flaky_fq_ci"],
            },
        },
    }
    
    with open(operating_point_path, "w") as f:
        json.dump(op_payload, f, indent=2)
    print(f"Saved chosen operating point config to {operating_point_path}")


if __name__ == "__main__":
    run_operating_point_selection()
