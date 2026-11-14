"""
perf/run_cluster_v2.py

Simulates 20-node cluster scenarios across 3 seeds with 3 attacker nodes per attack type:
- 14 Honest nodes: heterogeneous base latencies U(45, 95) ms + target offsets spread up to 30 ms.
- 3 Flaky nodes: dropout rate U(0.05, 0.30).
- 3 Attacker nodes per attack type:
  - blatant
  - flapping
  - onoff (periodic & adaptive)
  - collusion (10-40% of target URLs)
  - subtle_drift
- Evaluates Candidate v2 scores.
- Replays EWMA over grid of alpha in {0.1, 0.2, 0.3, 0.5} and T_S in {0.38, 0.50, 0.60, 0.70}.
- Protocol:
  1. Select optimal setting on seeds 1-2.
  2. Report evaluation results strictly on held-out seed 3 only.
"""

import os
import sys
import time
import json
import joblib
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
)
from rl.train_detector_v2 import (
    FEATURES_16,
    DetectorFeatureExtractorV2,
    PlattCalibrator,
    SmoothedIsotonicCalibrator,
)

ATTACK_TYPES = [
    "blatant",
    "flapping",
    "onoff_periodic",
    "onoff_adaptive",
    "collusion",
    "subtle_drift",
    "flaky",
    "honest_only"
]

ALPHAS = [0.1, 0.2, 0.3, 0.5]
THRESHOLDS = [0.38, 0.50, 0.60, 0.70]
SEEDS = [1, 2, 3]  # Seeds 1 & 2 for selection, Seed 3 for final reporting


def run_single_cluster_scenario(
    attack: str,
    seed: int,
    cand_v2_dir: str,
    epochs: int = 60
) -> pd.DataFrame:
    """Runs a 20-node cluster scenario with 14 honest, 3 flaky, and 3 attackers of given type."""
    # Build 20-node role assignments
    role_assignment = {}
    
    # 14 honest nodes
    for i in range(1, 15):
        role_assignment[f"node_{i}"] = "honest"
    # 3 flaky nodes
    for i in range(15, 18):
        role_assignment[f"node_{i}"] = "flaky"
    # 3 attacker nodes (or honest if attack is honest_only/flaky)
    for i in range(18, 21):
        if attack == "honest_only":
            role_assignment[f"node_{i}"] = "honest"
        elif attack == "flaky":
            role_assignment[f"node_{i}"] = "flaky"
        elif "onoff" in attack:
            role_assignment[f"node_{i}"] = "onoff"
        else:
            role_assignment[f"node_{i}"] = attack

    params = {}
    if attack == "subtle_drift":
        params = {"drift_duration": 40, "wake_epoch": 5}
    elif attack == "flapping":
        params = {"flap_interval": 1, "wake_epoch": 5}
    elif attack == "blatant":
        params = {"lie_type": "mixed", "wake_epoch": 5}
    elif attack == "collusion":
        params = {"lie_fraction": 0.30, "wake_epoch": 5}
    elif attack == "onoff_adaptive":
        params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
    elif attack == "onoff_periodic":
        params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

    spec_att = "onoff" if "onoff" in attack else attack

    spec = ScenarioSpec(
        N=20,
        epochs=epochs,
        attack_type=spec_att,
        malicious_ratio=(0.15 if attack not in ("honest_only", "flaky") else 0.0),
        flaky_ratio=(0.30 if attack == "flaky" else 0.15),
        role_assignment=role_assignment,
        attack_params=params,
        seed=seed,
    )

    reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV2(history_window_size=50)

    # Load candidate v2 model and calibrators
    m_v2 = joblib.load(os.path.join(cand_v2_dir, "model_16feat.joblib"))
    cal_platt = joblib.load(os.path.join(cand_v2_dir, "calibrator_platt.joblib"))
    cal_smooth = joblib.load(os.path.join(cand_v2_dir, "calibrator_smoothed_iso.joblib"))

    rows = []
    for ep in range(1, epochs + 1):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])
        node_ids = list(labels.keys())

        X_16 = np.array([[feats_dict[nid].get(c, 0.0) for c in FEATURES_16] for nid in node_ids])
        raw_p = m_v2.predict_proba(X_16)[:, 1]
        scores_platt = cal_platt.predict(raw_p)
        scores_smooth = cal_smooth.predict(raw_p)

        for idx, nid in enumerate(node_ids):
            l = labels[nid]
            role = l.get("role", "honest")
            is_mal = bool(l.get("is_malicious", False))
            onset = int(l.get("attack_onset_epoch") or 1)
            is_active = (is_mal and ep >= onset)

            rows.append({
                "attack": attack,
                "seed": seed,
                "epoch": ep,
                "node_id": nid,
                "role": role,
                "is_malicious": is_mal,
                "is_active_attack": is_active,
                "cand_score_platt": float(scores_platt[idx]),
                "cand_score_smooth": float(scores_smooth[idx]),
            })

    return pd.DataFrame(rows)


def replay_ewma(
    df: pd.DataFrame,
    score_col: str,
    alphas: List[float] = ALPHAS,
    thresholds: List[float] = THRESHOLDS,
) -> pd.DataFrame:
    """Replays candidate scores through EWMA across (alpha x T_S) grid per node."""
    results = []

    # Pre-sort
    df_sorted = df.sort_values(["attack", "seed", "node_id", "epoch"])

    for a in alphas:
        # Compute EWMA series per (attack, seed, node_id)
        ewma_records = []
        for (att, s, nid), group in df_sorted.groupby(["attack", "seed", "node_id"]):
            scores = group[score_col].values
            epochs = group["epoch"].values
            roles = group["role"].values
            is_mals = group["is_malicious"].values
            is_actives = group["is_active_attack"].values

            rep = 1.0
            reps = []
            for score in scores:
                rep = a * score + (1.0 - a) * rep
                reps.append(rep)

            for i in range(len(epochs)):
                ewma_records.append({
                    "attack": att,
                    "seed": s,
                    "node_id": nid,
                    "epoch": epochs[i],
                    "role": roles[i],
                    "is_malicious": is_mals[i],
                    "is_active_attack": is_actives[i],
                    "ewma": reps[i]
                })

        df_ewma = pd.DataFrame(ewma_records)

        for ts in thresholds:
            row = {"alpha": a, "T_S": ts}

            # Per role / attack quarantine rates
            # 1. Honest nodes (across all scenarios)
            sub_h = df_ewma[df_ewma["role"] == "honest"]
            row["honest_quar_frac"] = (sub_h["ewma"] <= ts).mean()

            # 2. Flaky nodes (across all scenarios)
            sub_fl = df_ewma[df_ewma["role"] == "flaky"]
            row["flaky_quar_frac"] = (sub_fl["ewma"] <= ts).mean()

            # 3. Per attack malicious nodes
            for att in ATTACK_TYPES:
                if att in ("honest_only", "flaky"):
                    continue
                sub_att = df_ewma[(df_ewma["attack"] == att) & (df_ewma["is_malicious"])]
                if len(sub_att) > 0:
                    row[f"{att}_quar_frac"] = (sub_att["ewma"] <= ts).mean()
                    # Time to first quarantine (earliest epoch where any attacker node <= ts)
                    quar_eps = sub_att[sub_att["ewma"] <= ts]["epoch"]
                    row[f"{att}_t_first"] = int(quar_eps.min()) if len(quar_eps) > 0 else 999
                else:
                    row[f"{att}_quar_frac"] = 0.0
                    row[f"{att}_t_first"] = 999

            results.append(row)

    return pd.DataFrame(results)


def run_cluster_experiment():
    print("=" * 90)
    print("20-NODE CLUSTER SIMULATION (3 SEEDS, 3 ATTACKERS PER TYPE)")
    print("=" * 90)

    cand_v2_dir = os.path.join(REPO_ROOT, "models", "candidate_v2")

    # Run all cluster scenarios across seeds 1, 2, 3
    all_dfs = []
    t0 = time.perf_counter()
    for s in SEEDS:
        print(f"Running cluster scenarios for Seed {s}...")
        for att in ATTACK_TYPES:
            df_scenario = run_single_cluster_scenario(att, s, cand_v2_dir, epochs=60)
            all_dfs.append(df_scenario)
    print(f"Completed all cluster simulations in {time.perf_counter() - t0:.2f} s.")

    df_full = pd.concat(all_dfs, ignore_index=True)
    print(f"Total cluster observations: {len(df_full):,} across {len(SEEDS)} seeds.")

    # -------------------------------------------------------------------------
    # Step 1: Selection on Seeds 1 & 2
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 1: EWMA PARAMETER TUNING ON VALIDATION SEEDS 1 & 2")
    print("="*80)
    df_val = df_full[df_full["seed"].isin([1, 2])]
    res_val = replay_ewma(df_val, "cand_score_platt")

    print("\nValidation Grid (Seeds 1 & 2):")
    cols_show = ["alpha", "T_S", "honest_quar_frac", "flaky_quar_frac", "blatant_quar_frac", "flapping_quar_frac", "collusion_quar_frac", "subtle_drift_quar_frac"]
    print(res_val[cols_show].to_string(index=False))

    # Identify optimal setting meeting criteria: honest < 1%, flaky < 1%
    val_candidates = res_val[(res_val["honest_quar_frac"] < 0.01) & (res_val["flaky_quar_frac"] < 0.01)].copy()
    if len(val_candidates) > 0:
        # Score candidates by highest average attacker quarantine rate
        att_cols = [c for c in val_candidates.columns if "_quar_frac" in c and c not in ("honest_quar_frac", "flaky_quar_frac")]
        val_candidates["mean_att_quar"] = val_candidates[att_cols].mean(axis=1)
        best_row = val_candidates.sort_values("mean_att_quar", ascending=False).iloc[0]
        sel_alpha = float(best_row["alpha"])
        sel_ts = float(best_row["T_S"])
        print(f"\n--> Selected Optimal Parameter Setting on Seeds 1 & 2: alpha = {sel_alpha:.2f}, T_S = {sel_ts:.2f}")
    else:
        sel_alpha = 0.3
        sel_ts = 0.50
        print(f"\n--> Fallback Default Setting: alpha = {sel_alpha:.2f}, T_S = {sel_ts:.2f}")

    # -------------------------------------------------------------------------
    # Step 2: Evaluation on Held-Out Seed 3 Only
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print(f"STEP 2: FINAL EVALUATION ON HELD-OUT TEST SEED 3 ONLY (Selected: alpha={sel_alpha:.2f}, T_S={sel_ts:.2f})")
    print("="*80)
    df_test = df_full[df_full["seed"] == 3]
    res_test = replay_ewma(df_test, "cand_score_platt")

    print("\nFull EWMA Grid Results on Seed 3:")
    print(res_test.to_string(index=False))

    # Selected setting on Seed 3
    test_sel = res_test[(res_test["alpha"] == sel_alpha) & (res_test["T_S"] == sel_ts)].iloc[0]
    print("\n--- PERFORMANCE AT SELECTED OPERATING POINT ON SEED 3 ONLY ---")
    print(f"alpha:                      {sel_alpha:.2f}")
    print(f"T_S:                        {sel_ts:.2f}")
    print(f"Honest Quarantine Frac:     {test_sel['honest_quar_frac']*100:.2f}%")
    print(f"Flaky Quarantine Frac:      {test_sel['flaky_quar_frac']*100:.2f}%")
    print("\nTime-to-First-Quarantine & Quarantine Fraction per Attack on Seed 3:")
    for att in ATTACK_TYPES:
        if att in ("honest_only", "flaky"):
            continue
        q_frac = test_sel.get(f"{att}_quar_frac", 0.0)
        t_first = test_sel.get(f"{att}_t_first", 999)
        t_str = str(int(t_first)) if t_first < 900 else "Never"
        print(f"  {att:18s}: Quarantine Frac = {q_frac*100:6.2f}% | T_first = {t_str}")

    # Save results
    out_path = os.path.join(REPO_ROOT, "perf", "cluster_v2_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "selected_alpha": sel_alpha,
            "selected_ts": sel_ts,
            "val_results": res_val.to_dict(orient="records"),
            "seed3_results": res_test.to_dict(orient="records")
        }, f, indent=2)

    return res_test, sel_alpha, sel_ts


if __name__ == "__main__":
    run_cluster_experiment()

