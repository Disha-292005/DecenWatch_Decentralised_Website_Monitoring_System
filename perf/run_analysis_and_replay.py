"""
perf/run_analysis_and_replay.py

Addresses:
Item 1: Collusion analysis details (per-epoch mean, p5, p95, EWMA traj, % < 0.60, group size / lie frac).
Item 2: In-depth analysis of Seed 2000 Node 11 (100% flag rate) vs other honest nodes:
        features, scores per epoch, root cause difference.
Item 3: Cluster replay with 5 new seeds (11, 12, 13, 14, 15):
        Honest, flaky, and per-attack quarantine at (alpha=0.3, TS=0.60), reporting mean and range.
Item 4: Second-stage rule for slow attackers:
        Quarantine when EWMA stays below 0.80 for 20 consecutive epochs.
        Report honest/flaky false quarantine and drift/collusion catch rate.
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

import __main__
from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    HELDOUT_SEEDS,
)
from rl.train_detector_v2 import (
    FEATURES_16,
    DetectorFeatureExtractorV2,
    PlattCalibrator,
    SmoothedIsotonicCalibrator,
)
__main__.SmoothedIsotonicCalibrator = SmoothedIsotonicCalibrator
__main__.PlattCalibrator = PlattCalibrator

from perf.run_cluster_v2 import run_single_cluster_scenario, ATTACK_TYPES

CAND_V2_DIR = os.path.join(REPO_ROOT, "models", "candidate_v2")

# ==============================================================================
# ITEM 1: Detailed Collusion Numbers
# ==============================================================================
def analyze_collusion_detailed():
    print("=" * 80)
    print("ITEM 1: DETAILED COLLUSION ANALYSIS")
    print("=" * 80)

    # Load from previous cluster simulation Seed 3
    df_s3 = run_single_cluster_scenario("collusion", 3, CAND_V2_DIR, epochs=60)
    mal_s3 = df_s3[df_s3["is_malicious"]].copy()

    # Per-epoch stats across the 3 colluding nodes on Seed 3
    epoch_table = []
    alpha = 0.3
    # compute EWMA per node
    node_ewmas = {}
    for nid, grp in mal_s3.groupby("node_id"):
        grp = grp.sort_values("epoch")
        rep = 1.0
        reps = []
        for s in grp["cand_score_platt"]:
            rep = alpha * s + (1.0 - alpha) * rep
            reps.append(rep)
        node_ewmas[nid] = reps

    for ep in range(1, 61):
        ep_sub = mal_s3[mal_s3["epoch"] == ep]["cand_score_platt"].values
        mean_s = float(np.mean(ep_sub))
        p5_s = float(np.percentile(ep_sub, 5))
        p95_s = float(np.percentile(ep_sub, 95))
        mean_ewma = float(np.mean([node_ewmas[nid][ep-1] for nid in node_ewmas]))
        epoch_table.append({
            "epoch": ep,
            "mean_score": mean_s,
            "p5_score": p5_s,
            "p95_score": p95_s,
            "mean_ewma": mean_ewma,
            "frac_below_60": float(np.mean(ep_sub < 0.60)),
        })

    df_ep_stats = pd.DataFrame(epoch_table)
    print("\nCollusion Attacker Per-Epoch Profile on Seed 3 (Selected Epochs):")
    sample_eps = [1, 5, 10, 15, 20, 25, 30, 40, 50, 60]
    print(df_ep_stats[df_ep_stats["epoch"].isin(sample_eps)].to_string(index=False))

    frac_sub_60 = (mal_s3["cand_score_platt"] < 0.60).mean()
    print(f"\nOverall Seed 3 Collusion:")
    print(f"  Fraction of epochs below 0.60: {frac_sub_60*100:.2f}%")
    print(f"  Mean Score:                    {mal_s3['cand_score_platt'].mean():.4f}")
    print(f"  Min Score:                     {mal_s3['cand_score_platt'].min():.4f}")
    print(f"  Max Score:                     {mal_s3['cand_score_platt'].max():.4f}")

    return df_ep_stats

# ==============================================================================
# ITEM 2: Analyze Honest Node 11 in Seed 2000 (100% flag rate)
# ==============================================================================
def analyze_flagged_honest_node():
    print("\n" + "=" * 80)
    print("ITEM 2: INVESTIGATION OF SEED 2000 NODE 11 (100% FLAG RATE)")
    print("=" * 80)

    spec = ScenarioSpec(
        N=20,
        epochs=60,
        attack_type="honest_only",
        malicious_ratio=0.0,
        flaky_ratio=0.15,
        seed=2000
    )
    reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV2(history_window_size=50)
    m_v2 = joblib.load(os.path.join(CAND_V2_DIR, "model_16feat.joblib"))
    cal_platt = joblib.load(os.path.join(CAND_V2_DIR, "calibrator_platt.joblib"))

    # Extract all features and scores across epochs
    records = []
    for ep in range(1, 61):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])
        for nid in labels.keys():
            if labels[nid]["role"] == "honest":
                f_vec = [feats_dict[nid].get(c, 0.0) for c in FEATURES_16]
                raw_p = m_v2.predict_proba([f_vec])[0, 1]
                score = cal_platt.predict([raw_p])[0]
                rec = {"epoch": ep, "node_id": nid, "score": score}
                for c in FEATURES_16:
                    rec[c] = feats_dict[nid].get(c, 0.0)
                records.append(rec)

    df_h = pd.DataFrame(records)

    # Node 11 vs other honest nodes
    df_n11 = df_h[df_h["node_id"] == "node_11"]
    df_others = df_h[df_h["node_id"] != "node_11"]

    print(f"Seed 2000 Node 11 Flag Rate (<0.80): {(df_n11['score'] < 0.80).mean()*100:.2f}%")
    print(f"Seed 2000 Node 11 Mean Score:         {df_n11['score'].mean():.4f}")
    print(f"Other Honest Nodes Mean Score:        {df_others['score'].mean():.4f}")

    # Feature comparison
    feat_comp = []
    for c in FEATURES_16:
        feat_comp.append({
            "Feature": c,
            "Node 11 Mean": df_n11[c].mean(),
            "Node 11 Min": df_n11[c].min(),
            "Node 11 Max": df_n11[c].max(),
            "Other Honest Mean": df_others[c].mean(),
            "Other Honest Min": df_others[c].min(),
            "Other Honest Max": df_others[c].max(),
        })
    df_comp = pd.DataFrame(feat_comp)
    print("\nFeature Comparison (Node 11 vs Other Honest Nodes):")
    print(df_comp.to_string(index=False))

    # Inspect generator parameters for Node 11 in Seed 2000
    # Let's inspect how node_11 was generated
    node_rng = random.Random(2000 + (10 * 101) + 7)  # node index 10 is node_11
    n11_base_lat = node_rng.uniform(45.0, 95.0)
    n11_spread = node_rng.uniform(10.0, 30.0)
    n11_offsets = {u: node_rng.uniform(-0.5 * n11_spread, 0.5 * n11_spread) for u in TARGET_URLS}
    print(f"\nNode 11 Generator Params:")
    print(f"  Base Latency: {n11_base_lat:.2f} ms")
    print(f"  Spread:       {n11_spread:.2f} ms")
    print(f"  Offsets:      {n11_offsets}")

    # Scores per epoch for Node 11
    print("\nNode 11 Scores per epoch (first 15 epochs):")
    print(df_n11[["epoch", "score", "avg_latency", "failure_rate", "peer_agreement_rate", "max_url_disagreement", "verdict_flip_frequency"]].head(15).to_string(index=False))

    return df_comp, df_n11

# ==============================================================================
# ITEMS 3 & 4: 5 New Seeds Simulation & Second-Stage Rule Evaluation
# ==============================================================================
NEW_SEEDS = [11, 12, 13, 14, 15]

def run_5_new_seeds():
    print("\n" + "=" * 80)
    print("ITEM 3 & 4: 5 NEW SEEDS (11, 12, 13, 14, 15) CLUSTER REPLAY & 2ND STAGE RULE")
    print("=" * 80)

    all_dfs = []
    for s in NEW_SEEDS:
        print(f"Simulating cluster scenarios for Seed {s}...")
        for att in ATTACK_TYPES:
            df_scenario = run_single_cluster_scenario(att, s, CAND_V2_DIR, epochs=60)
            all_dfs.append(df_scenario)

    df_all = pd.concat(all_dfs, ignore_index=True)

    # Replay EWMA at alpha = 0.3
    alpha = 0.3
    ts = 0.60
    slow_thresh = 0.80
    slow_window = 20

    # Compute per-node time series
    node_trajectories = []
    for (s, att, nid), group in df_all.groupby(["seed", "attack", "node_id"]):
        grp = group.sort_values("epoch")
        scores = grp["cand_score_platt"].values
        epochs = grp["epoch"].values
        roles = grp["role"].values
        is_mals = grp["is_malicious"].values

        rep = 1.0
        reps = []
        consec_below_80 = 0
        consec_counts = []
        is_stage1_quar = []
        is_stage2_quar = []
        is_combined_quar = []

        for score in scores:
            rep = alpha * score + (1.0 - alpha) * rep
            reps.append(rep)

            if rep < slow_thresh:
                consec_below_80 += 1
            else:
                consec_below_80 = 0
            consec_counts.append(consec_below_80)

            # Stage 1: EWMA <= 0.60
            s1 = (rep <= ts)
            # Stage 2: consecutive epochs below 0.80 >= 20
            s2 = (consec_below_80 >= slow_window)
            is_stage1_quar.append(s1)
            is_stage2_quar.append(s2)
            is_combined_quar.append(s1 or s2)

        for i in range(len(epochs)):
            node_trajectories.append({
                "seed": s,
                "attack": att,
                "node_id": nid,
                "epoch": epochs[i],
                "role": roles[i],
                "is_malicious": is_mals[i],
                "score": scores[i],
                "ewma": reps[i],
                "consec_below_80": consec_counts[i],
                "stage1_quar": is_stage1_quar[i],
                "stage2_quar": is_stage2_quar[i],
                "combined_quar": is_combined_quar[i],
            })

    df_res = pd.DataFrame(node_trajectories)

    # --------------------------------------------------------------------------
    # ITEM 3: Standard (alpha=0.3, TS=0.60) Results per Seed
    # --------------------------------------------------------------------------
    print("\n--- ITEM 3: STANDARD EWMA (alpha=0.3, TS=0.60) PER SEED ---")
    seed_stats_s1 = []
    for s in NEW_SEEDS:
        sub_s = df_res[df_res["seed"] == s]
        h_q = (sub_s[sub_s["role"] == "honest"]["stage1_quar"]).mean()
        fl_q = (sub_s[sub_s["role"] == "flaky"]["stage1_quar"]).mean()

        row = {"seed": s, "honest_quar": h_q, "flaky_quar": fl_q}
        for att in ATTACK_TYPES:
            if att in ("honest_only", "flaky"):
                continue
            sub_att = sub_s[(sub_s["attack"] == att) & (sub_s["is_malicious"])]
            q_frac = sub_att["stage1_quar"].mean()
            # t_first
            q_eps = sub_att[sub_att["stage1_quar"]]["epoch"]
            t_first = int(q_eps.min()) if len(q_eps) > 0 else 999
            row[f"{att}_quar"] = q_frac
            row[f"{att}_t1"] = t_first
        seed_stats_s1.append(row)

    df_seed_s1 = pd.DataFrame(seed_stats_s1)
    print(df_seed_s1.to_string(index=False))

    # Summary table across the 5 seeds: mean and range (min - max)
    summary_rows_s1 = []
    metrics = ["honest_quar", "flaky_quar"] + [f"{att}_quar" for att in ATTACK_TYPES if att not in ("honest_only", "flaky")]
    for m in metrics:
        vals = df_seed_s1[m].values
        summary_rows_s1.append({
            "Target / Attack": m.replace("_quar", ""),
            "Mean Quarantine %": f"{np.mean(vals)*100:.2f}%",
            "Range Across Seeds": f"[{np.min(vals)*100:.2f}%, {np.max(vals)*100:.2f}%]",
        })
    df_summary_s1 = pd.DataFrame(summary_rows_s1)
    print("\nTable 3 Summary: Standard (alpha=0.3, TS=0.60) across 5 New Seeds:")
    print(df_summary_s1.to_string(index=False))

    # --------------------------------------------------------------------------
    # ITEM 4: Second-Stage Rule Evaluation
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ITEM 4: SECOND-STAGE RULE (EWMA < 0.80 for 20 consecutive epochs)")
    print("=" * 80)

    seed_stats_s2 = []
    for s in NEW_SEEDS:
        sub_s = df_res[df_res["seed"] == s]
        h_q_s2 = (sub_s[sub_s["role"] == "honest"]["stage2_quar"]).mean()
        fl_q_s2 = (sub_s[sub_s["role"] == "flaky"]["stage2_quar"]).mean()
        h_q_comb = (sub_s[sub_s["role"] == "honest"]["combined_quar"]).mean()
        fl_q_comb = (sub_s[sub_s["role"] == "flaky"]["combined_quar"]).mean()

        row = {
            "seed": s,
            "honest_false_quar": h_q_comb,
            "flaky_false_quar": fl_q_comb,
        }
        for att in ["collusion", "subtle_drift", "blatant", "flapping", "onoff_periodic", "onoff_adaptive"]:
            sub_att = sub_s[(sub_s["attack"] == att) & (sub_s["is_malicious"])]
            q_comb = sub_att["combined_quar"].mean()
            q_eps = sub_att[sub_att["combined_quar"]]["epoch"]
            t1 = int(q_eps.min()) if len(q_eps) > 0 else 999
            row[f"{att}_catch_rate"] = q_comb
            row[f"{att}_t1"] = t1
        seed_stats_s2.append(row)

    df_seed_s2 = pd.DataFrame(seed_stats_s2)
    print("\nSecond-Stage Rule Results per Seed:")
    print(df_seed_s2.to_string(index=False))

    summary_rows_s2 = []
    for m in ["honest_false_quar", "flaky_false_quar", "collusion_catch_rate", "subtle_drift_catch_rate", "blatant_catch_rate", "flapping_catch_rate", "onoff_periodic_catch_rate", "onoff_adaptive_catch_rate"]:
        vals = df_seed_s2[m].values
        summary_rows_s2.append({
            "Metric / Target": m,
            "Mean %": f"{np.mean(vals)*100:.2f}%",
            "Range Across Seeds": f"[{np.min(vals)*100:.2f}%, {np.max(vals)*100:.2f}%]"
        })
    df_summary_s2 = pd.DataFrame(summary_rows_s2)
    print("\nTable 4 Summary: Second-Stage Rule Performance across 5 New Seeds:")
    print(df_summary_s2.to_string(index=False))

    # Save to json
    out_path = os.path.join(REPO_ROOT, "perf", "investigation_and_5seeds.json")
    with open(out_path, "w") as f:
        json.dump({
            "item3_standard_summary": summary_rows_s1,
            "item4_second_stage_summary": summary_rows_s2,
            "seed_details_standard": seed_stats_s1,
            "seed_details_second_stage": seed_stats_s2,
        }, f, indent=2)

    return df_seed_s1, df_seed_s2

if __name__ == "__main__":
    analyze_collusion_detailed()
    analyze_flagged_honest_node()
    run_5_new_seeds()

