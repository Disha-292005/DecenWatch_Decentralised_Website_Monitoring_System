"""
rl/eval_detector_v2.py

Evaluates Candidate v2 Detector vs Shipped Candidate A:
- Evaluates per attack on 40 HELDOUT seeds (seeds 2000..2039).
- Attacks: honest_only, flaky, blatant, subtle_drift, flapping, onoff_periodic, onoff_adaptive, collusion.
- Computes seed-grouped bootstrap CIs (95% CI with B=1000 resamples).
- Reports:
  - ROC-AUC (malicious positive)
  - Active attack detection rate (< 0.80)
  - Honest fraction below 0.80
  - Flaky fraction below 0.80
  - Max single-node honest flag rate across all 40 seeds.
"""

import os
import sys
import time
import json
import joblib
import random
import multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    HELDOUT_SEEDS,
)
from rl.train_detector_v2 import (
    FEATURES_16,
    FEATURES_14,
    DetectorFeatureExtractorV2,
    PlattCalibrator,
    SmoothedIsotonicCalibrator
)

EVAL_ATTACKS = [
    "honest_only",
    "flaky",
    "blatant",
    "subtle_drift",
    "flapping",
    "onoff_periodic",
    "onoff_adaptive",
    "collusion",
]


def eval_scenario_worker(args: Tuple[Dict[str, Any], str, str]) -> Dict[str, Any]:
    spec_dict_raw, cand_v2_dir, cand_a_dir = args
    spec_dict = spec_dict_raw.copy()
    att_name = spec_dict.pop("spec_attack_name")
    spec = ScenarioSpec(**spec_dict)
    reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV2(history_window_size=50)

    # Load models
    m_v2 = joblib.load(os.path.join(cand_v2_dir, "model_16feat.joblib"))
    cal_platt = joblib.load(os.path.join(cand_v2_dir, "calibrator_platt.joblib"))
    cal_smooth = joblib.load(os.path.join(cand_v2_dir, "calibrator_smoothed_iso.joblib"))

    m_a = joblib.load(os.path.join(cand_a_dir, "model_14feat.joblib"))
    cal_a = joblib.load(os.path.join(cand_a_dir, "calibrator_14feat.joblib"))

    records = []
    node_honest_flags = defaultdict(int)
    node_honest_epochs = defaultdict(int)

    for ep in range(1, spec.epochs + 1):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])
        node_ids = list(labels.keys())

        # Candidate v2 inference (16 features)
        X_16 = np.array([[feats_dict[nid].get(c, 0.0) for c in FEATURES_16] for nid in node_ids])
        raw_p_v2 = m_v2.predict_proba(X_16)[:, 1]
        scores_platt = cal_platt.predict(raw_p_v2)
        scores_smooth = cal_smooth.predict(raw_p_v2)

        # Candidate A inference (14 features)
        X_14 = np.array([[feats_dict[nid].get(c, 0.0) for c in FEATURES_14] for nid in node_ids])
        raw_p_a = m_a.predict_proba(X_14)[:, 1]
        scores_a = np.clip(cal_a.predict(raw_p_a), 0.0, 1.0)

        for idx, nid in enumerate(node_ids):
            l = labels[nid]
            role = l.get("role", "honest")
            is_mal = bool(l.get("is_malicious", False))
            onset = int(l.get("attack_onset_epoch") or 1)
            is_active = (is_mal and ep >= onset)

            s_platt = float(scores_platt[idx])
            s_smooth = float(scores_smooth[idx])
            s_a = float(scores_a[idx])

            if role == "honest":
                node_honest_epochs[nid] += 1
                if s_platt < 0.80:
                    node_honest_flags[nid] += 1

            records.append({
                "attack_type": att_name,
                "seed": spec.seed,
                "epoch": ep,
                "node_id": nid,
                "role": role,
                "is_malicious": is_mal,
                "is_active_attack": is_active,
                "score_platt": s_platt,
                "score_smooth": s_smooth,
                "score_cand_a": s_a,
            })

    # Compute max honest node flag rate in this scenario
    max_honest_flag_rate = 0.0
    for nid, total_ep in node_honest_epochs.items():
        if total_ep > 0:
            rate = node_honest_flags[nid] / total_ep
            if rate > max_honest_flag_rate:
                max_honest_flag_rate = rate

    return {
        "records": records,
        "max_honest_flag_rate": max_honest_flag_rate,
        "attack_type": att_name,
        "seed": spec.seed,
    }


def seed_grouped_bootstrap(df_attack: pd.DataFrame, score_col: str, n_boot: int = 1000) -> Dict[str, Any]:
    unique_seeds = df_attack["seed"].unique()
    n_seeds = len(unique_seeds)
    if n_seeds == 0:
        return {}

    boot_aucs = []
    boot_detects = []
    boot_honest_flags = []
    boot_flaky_flags = []

    rng = np.random.default_rng(42)

    for _ in range(n_boot):
        sample_seeds = rng.choice(unique_seeds, size=n_seeds, replace=True)
        # Fast filter by sampled seeds
        dfs = [df_attack[df_attack["seed"] == s] for s in sample_seeds]
        boot_df = pd.concat(dfs, ignore_index=True)

        # ROC-AUC vs honest (malicious positive = 1)
        sub_pair = boot_df[boot_df["role"].isin(["honest", boot_df["attack_type"].iloc[0]])]
        # Active malicious vs honest
        active_mal = boot_df[boot_df["is_active_attack"]]
        honest = boot_df[boot_df["role"] == "honest"]
        pair = pd.concat([honest, active_mal], ignore_index=True)

        if len(active_mal) > 0 and len(honest) > 0:
            y_true = pair["is_active_attack"].astype(int).values
            mal_score = 1.0 - pair[score_col].values
            try:
                boot_aucs.append(roc_auc_score(y_true, mal_score))
            except Exception:
                pass

        if len(active_mal) > 0:
            boot_detects.append((active_mal[score_col] < 0.80).mean())

        if len(honest) > 0:
            boot_honest_flags.append((honest[score_col] < 0.80).mean())

        flaky = boot_df[boot_df["role"] == "flaky"]
        if len(flaky) > 0:
            boot_flaky_flags.append((flaky[score_col] < 0.80).mean())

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


def run_evaluation():
    print("=" * 90)
    print("DECENWATCH DETECTOR EVALUATION ON HELDOUT SEEDS (40 SEEDS)")
    print("=" * 90)

    cand_v2_dir = os.path.join(REPO_ROOT, "models", "candidate_v2")
    cand_a_dir = os.path.join(REPO_ROOT, "models", "candidate")

    heldout_seeds_list = list(HELDOUT_SEEDS)[:40]  # 40 held-out seeds
    print(f"Evaluating across {len(heldout_seeds_list)} HELDOUT seeds: {heldout_seeds_list[0]}..{heldout_seeds_list[-1]}")

    tasks = []
    for att in EVAL_ATTACKS:
        for s in heldout_seeds_list:
            params = {}
            if att == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}
            elif att == "collusion":
                params = {"lie_fraction": 0.25, "wake_epoch": 5}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

            spec_att = "onoff" if "onoff" in att else att

            spec_dict = {
                "N": 20,
                "epochs": 60,
                "attack_type": spec_att,
                "malicious_ratio": (0.0 if att in ("honest_only", "flaky") else 0.20),
                "flaky_ratio": (0.30 if att == "flaky" else 0.15),
                "attack_params": params,
                "seed": s,
                "spec_attack_name": att
            }
            tasks.append((spec_dict, cand_v2_dir, cand_a_dir))

    print(f"Running {len(tasks)} scenario evaluations in parallel...")
    n_workers = min(8, mp.cpu_count() or 4)
    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(eval_scenario_worker, tasks)
    print(f"Evaluations complete in {time.perf_counter() - t0:.2f} s.")

    all_records = [r for res in results for r in res["records"]]
    df = pd.DataFrame(all_records)

    # Compute max single-node honest flag rate across 40 seeds
    max_honest_flag_rate_v2 = max(res["max_honest_flag_rate"] for res in results)
    print(f"\nMax Single-Node Honest Flag Rate across 40 seeds (Candidate v2 Platt): {max_honest_flag_rate_v2*100:.2f}%")

    # Global Honest and Flaky below 0.80 fractions
    df_honest = df[df["role"] == "honest"]
    df_flaky = df[df["role"] == "flaky"]

    print(f"Global Honest Flag Rate (<0.80):")
    print(f"  Candidate v2 (Platt):   {(df_honest['score_platt'] < 0.80).mean()*100:.2f}%")
    print(f"  Candidate v2 (Smoothed):{(df_honest['score_smooth'] < 0.80).mean()*100:.2f}%")
    print(f"  Candidate A (Shipped):  {(df_honest['score_cand_a'] < 0.80).mean()*100:.2f}%")

    print(f"Global Flaky Flag Rate (<0.80):")
    print(f"  Candidate v2 (Platt):   {(df_flaky['score_platt'] < 0.80).mean()*100:.2f}%")
    print(f"  Candidate v2 (Smoothed):{(df_flaky['score_smooth'] < 0.80).mean()*100:.2f}%")
    print(f"  Candidate A (Shipped):  {(df_flaky['score_cand_a'] < 0.80).mean()*100:.2f}%")

    # Per-attack Evaluation Table with Bootstrap CIs
    eval_rows = []
    for att in EVAL_ATTACKS:
        sub = df[df["attack_type"] == att]
        stats_v2 = seed_grouped_bootstrap(sub, "score_platt", n_boot=1000)
        stats_a = seed_grouped_bootstrap(sub, "score_cand_a", n_boot=1000)

        row = {
            "Attack Type": att,
            "AUC v2 (Platt) [95% CI]": f"{stats_v2['auc'][0]:.4f} [{stats_v2['auc'][1]:.4f}, {stats_v2['auc'][2]:.4f}]" if att not in ("honest_only", "flaky") else "N/A",
            "AUC Cand A [95% CI]": f"{stats_a['auc'][0]:.4f} [{stats_a['auc'][1]:.4f}, {stats_a['auc'][2]:.4f}]" if att not in ("honest_only", "flaky") else "N/A",
            "Detect Rate v2 (<0.80)": f"{stats_v2['detect'][0]*100:.2f}% [{stats_v2['detect'][1]*100:.1f}%, {stats_v2['detect'][2]*100:.1f}%]" if att not in ("honest_only", "flaky") else "N/A",
            "Detect Rate Cand A (<0.80)": f"{stats_a['detect'][0]*100:.2f}% [{stats_a['detect'][1]*100:.1f}%, {stats_a['detect'][2]*100:.1f}%]" if att not in ("honest_only", "flaky") else "N/A",
            "Honest <0.80 %": f"{stats_v2['honest_flag'][0]*100:.2f}% [{stats_v2['honest_flag'][1]*100:.2f}%, {stats_v2['honest_flag'][2]*100:.2f}%]",
            "Flaky <0.80 %": f"{stats_v2['flaky_flag'][0]*100:.2f}% [{stats_v2['flaky_flag'][1]*100:.2f}%, {stats_v2['flaky_flag'][2]*100:.2f}%]" if len(stats_v2['flaky_flag']) > 0 else "N/A",
        }
        eval_rows.append(row)

    res_df = pd.DataFrame(eval_rows)
    print("\n--- Per-Attack Evaluation with Seed-Grouped Bootstrap CIs ---")
    print(res_df.to_string(index=False))

    # Save evaluation summary
    out_eval_path = os.path.join(REPO_ROOT, "models", "candidate_v2", "heldout_eval.json")
    with open(out_eval_path, "w") as f:
        json.dump({
            "max_single_node_honest_flag_rate": float(max_honest_flag_rate_v2),
            "global_honest_flag_rate_platt": float((df_honest['score_platt'] < 0.80).mean()),
            "global_flaky_flag_rate_platt": float((df_flaky['score_platt'] < 0.80).mean()),
            "per_attack_eval": eval_rows
        }, f, indent=2)

    return res_df, max_honest_flag_rate_v2


if __name__ == "__main__":
    run_evaluation()
