"""
perf/investigate_collusion_and_flag.py

Investigates:
1. Collusion discrepancy:
   - For collusion attacker nodes in cluster simulation (Seed 3, and across seeds 1-3):
   - Per-epoch candidate_v2 score (mean, p5, p95)
   - EWMA trajectory at alpha=0.3
   - Fraction of epochs below 0.60
   - Comparison of lie fraction and group size in cluster vs held-out generator
   - Explanation of AUC 0.986 vs 0% quarantine at TS=0.60
2. Honest node/seed with 100% flag rate:
   - Identify which seed & node had 100% flag rate (<0.80) in the 40 held-out seeds
   - Extract its features, scores per epoch
   - Compare against normal honest nodes
"""

import os
import sys
import json
import joblib
import random
import numpy as np
import pandas as pd
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    HELDOUT_SEEDS,
)
import __main__
from rl.train_detector_v2 import (
    FEATURES_16,
    DetectorFeatureExtractorV2,
    PlattCalibrator,
    SmoothedIsotonicCalibrator,
)
__main__.SmoothedIsotonicCalibrator = SmoothedIsotonicCalibrator
__main__.PlattCalibrator = PlattCalibrator
from perf.run_cluster_v2 import run_single_cluster_scenario, replay_ewma

CAND_V2_DIR = os.path.join(REPO_ROOT, "models", "candidate_v2")

def investigate_collusion():
    print("=" * 80)
    print("ITEM 1: COLLUSION DISCREPANCY INVESTIGATION")
    print("=" * 80)
    
    # 1. Run collusion cluster scenario for Seed 3 (and Seeds 1, 2)
    dfs = []
    for s in [1, 2, 3]:
        df_s = run_single_cluster_scenario("collusion", s, CAND_V2_DIR, epochs=60)
        dfs.append(df_s)
    df_collusion = pd.concat(dfs, ignore_index=True)
    
    # Filter to collusion attacker nodes (node_18, node_19, node_20)
    mal_df = df_collusion[df_collusion["is_malicious"]].copy()
    
    # Compute per-epoch statistics across seeds and nodes
    epoch_stats = []
    for ep in range(1, 61):
        ep_sub = mal_df[mal_df["epoch"] == ep]["cand_score_platt"]
        epoch_stats.append({
            "epoch": ep,
            "mean_score": float(ep_sub.mean()),
            "p5_score": float(np.percentile(ep_sub, 5)),
            "p95_score": float(np.percentile(ep_sub, 95)),
            "min_score": float(ep_sub.min()),
            "max_score": float(ep_sub.max()),
        })
    df_ep = pd.DataFrame(epoch_stats)
    
    # Check fraction of epochs below 0.60 and below 0.80
    frac_below_60 = (mal_df["cand_score_platt"] < 0.60).mean()
    frac_below_70 = (mal_df["cand_score_platt"] < 0.70).mean()
    frac_below_80 = (mal_df["cand_score_platt"] < 0.80).mean()
    
    print(f"\nCollusion Attacker Raw Candidate v2 Scores (Platt):")
    print(f"  Overall Mean Score:       {mal_df['cand_score_platt'].mean():.4f}")
    print(f"  Overall Median Score:     {mal_df['cand_score_platt'].median():.4f}")
    print(f"  Fraction of epochs <0.60: {frac_below_60*100:.2f}%")
    print(f"  Fraction of epochs <0.70: {frac_below_70*100:.2f}%")
    print(f"  Fraction of epochs <0.80: {frac_below_80*100:.2f}%")
    
    # EWMA trajectory at alpha=0.3
    # Group by (seed, node_id)
    ewma_trajs = defaultdict(list)
    alpha = 0.3
    for (s, nid), grp in mal_df.groupby(["seed", "node_id"]):
        grp_sorted = grp.sort_values("epoch")
        rep = 1.0
        for _, row in grp_sorted.iterrows():
            score = row["cand_score_platt"]
            rep = alpha * score + (1.0 - alpha) * rep
            ewma_trajs[(s, nid)].append({
                "epoch": row["epoch"],
                "score": score,
                "ewma": rep
            })
            
    # Trajectory for Seed 3, node_18 (representative)
    s3_n18 = ewma_trajs[(3, "node_18")]
    print(f"\nEWMA Trajectory at alpha=0.3 on Seed 3 (Node 18):")
    traj_sample = [s3_n18[ep-1] for ep in [1, 5, 10, 15, 20, 25, 30, 40, 50, 60]]
    for t in traj_sample:
        print(f"  Epoch {t['epoch']:2d}: raw_score = {t['score']:.4f}, EWMA = {t['ewma']:.4f}")
        
    # Check minimum EWMA reached by any collusion node across seeds 1-3
    all_ewmas = [item["ewma"] for items in ewma_trajs.values() for item in items]
    print(f"\nMinimum EWMA reached across all collusion nodes (Seeds 1-3): {min(all_ewmas):.4f}")
    print(f"Fraction of EWMA epochs <= 0.60: {(np.array(all_ewmas) <= 0.60).mean()*100:.2f}%")
    print(f"Fraction of EWMA epochs <= 0.70: {(np.array(all_ewmas) <= 0.70).mean()*100:.2f}%")
    print(f"Fraction of EWMA epochs <= 0.80: {(np.array(all_ewmas) <= 0.80).mean()*100:.2f}%")
    
    return df_ep, s3_n18, frac_below_60

def investigate_honest_flag():
    print("\n" + "=" * 80)
    print("ITEM 2: FIND HONEST NODE/SEED WITH 100% FLAG RATE")
    print("=" * 80)
    
    heldout_seeds_list = list(HELDOUT_SEEDS)[:40]
    
    # Load candidate v2 model and calibrators
    m_v2 = joblib.load(os.path.join(CAND_V2_DIR, "model_16feat.joblib"))
    cal_platt = joblib.load(os.path.join(CAND_V2_DIR, "calibrator_platt.joblib"))
    
    flagged_nodes = []
    
    for s in heldout_seeds_list:
        spec = ScenarioSpec(
            N=20,
            epochs=60,
            attack_type="honest_only",
            malicious_ratio=0.0,
            flaky_ratio=0.15,
            seed=s
        )
        reports_by_epoch, labels = generate_scenario_v2(spec)
        extractor = DetectorFeatureExtractorV2(history_window_size=50)
        
        node_scores = defaultdict(list)
        node_feats = defaultdict(list)
        
        for ep in range(1, 61):
            feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])
            for nid in labels.keys():
                if labels[nid]["role"] == "honest":
                    f_vec = [feats_dict[nid].get(c, 0.0) for c in FEATURES_16]
                    raw_p = m_v2.predict_proba([f_vec])[0, 1]
                    score = cal_platt.predict([raw_p])[0]
                    node_scores[nid].append(score)
                    node_feats[nid].append(feats_dict[nid])
                    
        for nid, scores in node_scores.items():
            flag_rate = (np.array(scores) < 0.80).mean()
            if flag_rate > 0.50:
                flagged_nodes.append({
                    "seed": s,
                    "node_id": nid,
                    "flag_rate": flag_rate,
                    "mean_score": np.mean(scores),
                    "min_score": np.min(scores),
                    "max_score": np.max(scores),
                    "scores": scores,
                    "features": node_feats[nid]
                })
                
    # Also check attack scenarios if not in honest_only
    if not flagged_nodes:
        print("Checking across attack scenarios for the 100% flagged honest node...")
        for att in ["blatant", "subtle_drift", "flapping", "onoff_periodic", "onoff_adaptive", "collusion", "flaky"]:
            for s in heldout_seeds_list:
                spec_att = "onoff" if "onoff" in att else att
                params = {}
                if att == "flaky":
                    params = {"flaky_dropout": 0.20}
                elif att == "collusion":
                    params = {"lie_fraction": 0.25, "wake_epoch": 5}
                spec = ScenarioSpec(
                    N=20,
                    epochs=60,
                    attack_type=spec_att,
                    malicious_ratio=(0.0 if att == "flaky" else 0.20),
                    flaky_ratio=(0.30 if att == "flaky" else 0.15),
                    attack_params=params,
                    seed=s
                )
                reports_by_epoch, labels = generate_scenario_v2(spec)
                extractor = DetectorFeatureExtractorV2(history_window_size=50)
                node_scores = defaultdict(list)
                node_feats = defaultdict(list)
                for ep in range(1, 61):
                    feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])
                    for nid in labels.keys():
                        if labels[nid]["role"] == "honest":
                            f_vec = [feats_dict[nid].get(c, 0.0) for c in FEATURES_16]
                            raw_p = m_v2.predict_proba([f_vec])[0, 1]
                            score = cal_platt.predict([raw_p])[0]
                            node_scores[nid].append(score)
                            node_feats[nid].append(feats_dict[nid])
                for nid, scores in node_scores.items():
                    flag_rate = (np.array(scores) < 0.80).mean()
                    if flag_rate >= 0.90:
                        flagged_nodes.append({
                            "scenario": att,
                            "seed": s,
                            "node_id": nid,
                            "flag_rate": flag_rate,
                            "mean_score": np.mean(scores),
                            "min_score": np.min(scores),
                            "max_score": np.max(scores),
                            "scores": scores,
                            "features": node_feats[nid]
                        })
                        
    print(f"Found {len(flagged_nodes)} honest nodes with flag rate >= 90%:")
    for fn in flagged_nodes[:5]:
        print(f"  Scenario: {fn.get('scenario', 'honest_only')}, Seed: {fn['seed']}, Node: {fn['node_id']}, Flag Rate: {fn['flag_rate']*100:.1f}%, Mean Score: {fn['mean_score']:.4f}")
        
    return flagged_nodes

if __name__ == "__main__":
    df_ep, s3_n18, frac_below_60 = investigate_collusion()
    flagged = investigate_honest_flag()
