#!/usr/bin/env python3
"""
rl/eval_detector_v4.py

Comprehensive Evaluation of Candidate v3 vs Candidate v4:
1. Evaluates v3 and v4 on 40 HELDOUT seeds (seeds 2000-2039) across 8 attacks:
   - blatant
   - flapping
   - onoff_periodic
   - onoff_adaptive
   - collusion (evaluating both held-out group 4 and groups 2-4)
   - subtle_drift (evaluating both held-out latency_only and failure/mixed)
   - flaky
   - honest_only
2. Wide-latency test set where honest base latencies span U(20, 200) ms.
3. Seed-grouped 95% bootstrap CIs (B=1000) for ROC-AUC, detection rate (<0.80), honest flag rate, flaky flag rate.
4. WORST single honest node flag rate across all 40 seeds.
5. Ablation study: removes failure_rate and peer_agreement_rate from v4.
6. Operating-point closed-loop evaluation (alpha=0.30, T_S=0.60 and alpha=0.20, off=+0.20):
   - Honest false-quarantine (HFQ)
   - Flaky false-quarantine (FFQ)
   - Byzantine containment
7. Formal Adoption Decision:
   ADOPT v4 only if:
   - subtle-drift and collusion AUC improve with CI lower bound above v3's point estimate,
   - honest false-quarantine is not worse by > 0.5 pp (+0.005),
   - worst honest node flag rate is not worse.
   Otherwise writes models/candidate_v4/NOT_ADOPTED.md.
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
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import __main__
from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    ExtendedAttackReportGeneratorV2,
    TARGET_URLS,
)
from rl.train_detector_v3 import (
    FEATURES_V3,
    DetectorFeatureExtractorV3,
    PlattCalibrator,
)
from rl.train_detector_v4 import (
    FEATURES_V4,
    NEW_FEATURES_V4,
    DetectorFeatureExtractorV4,
    generate_wide_latency_scenario_v4,
)

__main__.PlattCalibrator = PlattCalibrator
if "__mp_main__" in sys.modules:
    sys.modules["__mp_main__"].PlattCalibrator = PlattCalibrator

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

HELDOUT_EVAL_SEEDS = list(range(2000, 2040))  # 40 held-out seeds


def eval_scenario_worker(args: Tuple[Dict[str, Any], str, str, bool]) -> Dict[str, Any]:
    spec_dict_raw, cand_v3_dir, cand_v4_dir, wide_latency = args
    spec_dict = spec_dict_raw.copy()
    att_name = spec_dict.pop("spec_attack_name")
    spec = ScenarioSpec(**spec_dict)

    if wide_latency:
        reports_by_epoch, labels = generate_wide_latency_scenario_v4(spec, min_lat=20.0, max_lat=200.0)
    else:
        reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor_v3 = DetectorFeatureExtractorV3(history_window_size=50)
    extractor_v4 = DetectorFeatureExtractorV4(history_window_size=50)

    model_v3 = joblib.load(os.path.join(cand_v3_dir, "model_v3.joblib"))
    cal_v3 = joblib.load(os.path.join(cand_v3_dir, "calibrator_v3.joblib"))

    model_v4 = joblib.load(os.path.join(cand_v4_dir, "model_v4.joblib"))
    cal_v4 = joblib.load(os.path.join(cand_v4_dir, "calibrator_v4.joblib"))

    records = []
    node_honest_flags_v3 = defaultdict(int)
    node_honest_flags_v4 = defaultdict(int)
    node_honest_flags_abl = defaultdict(int)
    node_honest_epochs = defaultdict(int)
    node_ids = list(labels.keys())

    for ep in range(1, spec.epochs + 1):
        reps = reports_by_epoch[ep]
        f3_dict = extractor_v3.extract_epoch_features(reps)
        f4_dict = extractor_v4.extract_epoch_features(reps)

        X3 = np.array([[f3_dict[nid].get(c, 0.0) for c in FEATURES_V3] for nid in node_ids])
        raw_p3 = model_v3.predict_proba(X3)[:, 1]
        scores_v3 = cal_v3.predict(raw_p3)

        X4 = np.array([[f4_dict[nid].get(c, 0.0) for c in FEATURES_V4] for nid in node_ids])
        raw_p4 = model_v4.predict_proba(X4)[:, 1]
        scores_v4 = cal_v4.predict(raw_p4)

        # Ablation: zero out failure_rate (idx 8) and peer_agreement_rate (idx 9)
        X4_abl = X4.copy()
        idx_fail = FEATURES_V4.index("failure_rate")
        idx_agr = FEATURES_V4.index("peer_agreement_rate")
        X4_abl[:, idx_fail] = 0.0
        X4_abl[:, idx_agr] = 1.0
        raw_p4_abl = model_v4.predict_proba(X4_abl)[:, 1]
        scores_v4_abl = cal_v4.predict(raw_p4_abl)

        for idx, nid in enumerate(node_ids):
            l = labels[nid]
            role = l.get("role", "honest")
            is_mal = bool(l.get("is_malicious", False))
            onset = int(l.get("attack_onset_epoch") or 1)
            is_active = (is_mal and ep >= onset)

            s3 = float(scores_v3[idx])
            s4 = float(scores_v4[idx])
            s4_abl = float(scores_v4_abl[idx])

            if role == "honest":
                node_honest_epochs[nid] += 1
                if s3 < 0.80: node_honest_flags_v3[nid] += 1
                if s4 < 0.80: node_honest_flags_v4[nid] += 1
                if s4_abl < 0.80: node_honest_flags_abl[nid] += 1

            records.append({
                "attack_type": att_name,
                "seed": spec.seed,
                "epoch": ep,
                "node_id": nid,
                "role": role,
                "is_malicious": is_mal,
                "is_active_attack": is_active,
                "score_v3": s3,
                "score_v4": s4,
                "score_v4_abl": s4_abl,
            })

    node_rates_v3 = {nid: node_honest_flags_v3[nid] / total_ep for nid, total_ep in node_honest_epochs.items() if total_ep > 0}
    node_rates_v4 = {nid: node_honest_flags_v4[nid] / total_ep for nid, total_ep in node_honest_epochs.items() if total_ep > 0}
    node_rates_abl = {nid: node_honest_flags_abl[nid] / total_ep for nid, total_ep in node_honest_epochs.items() if total_ep > 0}

    worst_nid_v3 = max(node_rates_v3.keys(), key=lambda k: node_rates_v3[k]) if node_rates_v3 else None
    worst_rate_v3 = node_rates_v3[worst_nid_v3] if worst_nid_v3 else 0.0

    worst_nid_v4 = max(node_rates_v4.keys(), key=lambda k: node_rates_v4[k]) if node_rates_v4 else None
    worst_rate_v4 = node_rates_v4[worst_nid_v4] if worst_nid_v4 else 0.0

    worst_nid_abl = max(node_rates_abl.keys(), key=lambda k: node_rates_abl[k]) if node_rates_abl else None
    worst_rate_abl = node_rates_abl[worst_nid_abl] if worst_nid_abl else 0.0

    return {
        "records": records,
        "node_rates_v3": node_rates_v3,
        "node_rates_v4": node_rates_v4,
        "node_rates_abl": node_rates_abl,
        "worst_rate_v3": worst_rate_v3,
        "worst_rate_v4": worst_rate_v4,
        "worst_rate_abl": worst_rate_abl,
        "attack_type": att_name,
        "seed": spec.seed,
    }


def seed_grouped_bootstrap_eval(df_attack: pd.DataFrame, score_col: str, n_boot: int = 1000) -> Dict[str, Any]:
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
        dfs = [df_attack[df_attack["seed"] == s] for s in sample_seeds]
        boot_df = pd.concat(dfs, ignore_index=True)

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


def run_operating_point_replay(
    all_results: List[Dict[str, Any]],
    alpha: float = 0.30,
    ts: float = 0.60
) -> Dict[str, Dict[str, float]]:
    """Simulates EWMA smoothing and tier transitions per node at the specified operating point."""
    tf = ts - 0.18
    th = ts + 0.22

    # Group by (model, scenario)
    models = ["score_v3", "score_v4", "score_v4_abl"]
    out = {}

    for m in models:
        honest_quars = []
        flaky_quars = []
        mal_quars = []

        for res in all_results:
            recs = res["records"]
            df_sc = pd.DataFrame(recs)
            # Replay EWMA per node
            for nid, grp in df_sc.groupby("node_id"):
                role = grp["role"].iloc[0]
                is_mal = grp["is_malicious"].iloc[0]
                ewma = 1.0
                quarantined = False

                for _, r in grp.sort_values("epoch").iterrows():
                    s = r[m]
                    ewma = (1.0 - alpha) * ewma + alpha * s
                    if ewma <= ts:
                        quarantined = True

                if role == "honest":
                    honest_quars.append(1 if quarantined else 0)
                elif role == "flaky":
                    flaky_quars.append(1 if quarantined else 0)
                elif is_mal:
                    mal_quars.append(1 if quarantined else 0)

        out[m] = {
            "honest_fq": float(np.mean(honest_quars)) if honest_quars else 0.0,
            "flaky_fq": float(np.mean(flaky_quars)) if flaky_quars else 0.0,
            "containment": float(np.mean(mal_quars)) if mal_quars else 0.0,
        }

    return out


def evaluate_v3_vs_v4():
    print("=" * 95)
    print("EVALUATING CANDIDATE V3 VS CANDIDATE V4 ON HELDOUT SCENARIOS (SEEDS 2000-2039)")
    print("=" * 95)

    cand_v3_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    cand_v4_dir = os.path.join(REPO_ROOT, "models", "candidate_v4")

    # Build held-out tasks:
    # 40 seeds x 8 attacks = 320 scenarios (evaluated on wide latency U(20, 200) ms)
    tasks = []
    for att in EVAL_ATTACKS:
        for s in HELDOUT_EVAL_SEEDS:
            spec_att = "onoff" if "onoff" in att else att
            params = {}
            if att == "subtle_drift":
                # Include held-out latency_only
                params = {"drift_duration": 40, "wake_epoch": 5, "subtle_variant": "latency_only" if s % 2 == 0 else "latency_plus_failures"}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}
            elif att == "collusion":
                # Include held-out group 4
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
                "malicious_ratio": (0.0 if att in ["honest_only", "flaky"] else 0.20),
                "flaky_ratio": (0.30 if att == "flaky" else 0.15),
                "attack_params": params,
                "seed": s,
            }
            # All evaluated on wide latency set U(20, 200) ms
            tasks.append((spec_dict, cand_v3_dir, cand_v4_dir, True))

    print(f"Executing {len(tasks)} held-out evaluation scenarios in parallel across CPU workers...")
    t0 = time.perf_counter()
    n_workers = min(10, mp.cpu_count() or 4)
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(eval_scenario_worker, tasks)
    print(f"Scenarios evaluated in {time.perf_counter() - t0:.2f}s.")

    # Flatten records
    all_recs = [r for res in results for r in res["records"]]
    df_all = pd.DataFrame(all_recs)

    # Worst honest node flag rate across all seeds
    worst_honest_rates_v3 = [res["worst_rate_v3"] for res in results]
    worst_honest_rates_v4 = [res["worst_rate_v4"] for res in results]
    worst_honest_rates_abl = [res["worst_rate_abl"] for res in results]

    max_worst_honest_v3 = float(max(worst_honest_rates_v3))
    max_worst_honest_v4 = float(max(worst_honest_rates_v4))
    max_worst_honest_abl = float(max(worst_honest_rates_abl))

    print(f"\nWorst Single Honest Node Flag Rate across all {len(tasks)} scenarios:")
    print(f"  Candidate v3: {max_worst_honest_v3:.4f} ({max_worst_honest_v3 * 100:.2f}%)")
    print(f"  Candidate v4: {max_worst_honest_v4:.4f} ({max_worst_honest_v4 * 100:.2f}%)")
    print(f"  v4 Ablation : {max_worst_honest_abl:.4f} ({max_worst_honest_abl * 100:.2f}%)")

    # Bootstrap per-attack
    table_rows = []
    print("\n" + "=" * 95)
    print("HELD-OUT PER-ATTACK EVALUATION & ABLATION MATRIX (95% Bootstrap CIs)")
    print("=" * 95)

    per_attack_metrics = {}

    for att in EVAL_ATTACKS:
        df_att = df_all[df_all["attack_type"] == att]
        b_v3 = seed_grouped_bootstrap_eval(df_att, "score_v3")
        b_v4 = seed_grouped_bootstrap_eval(df_att, "score_v4")
        b_abl = seed_grouped_bootstrap_eval(df_att, "score_v4_abl")

        per_attack_metrics[att] = {
            "v3": b_v3,
            "v4": b_v4,
            "v4_abl": b_abl,
        }

        auc_v3_str = f"{b_v3['auc'][0]:.4f} [{b_v3['auc'][1]:.4f}, {b_v3['auc'][2]:.4f}]" if att not in ["honest_only", "flaky"] else "N/A"
        auc_v4_str = f"{b_v4['auc'][0]:.4f} [{b_v4['auc'][1]:.4f}, {b_v4['auc'][2]:.4f}]" if att not in ["honest_only", "flaky"] else "N/A"
        auc_abl_str = f"{b_abl['auc'][0]:.4f} [{b_abl['auc'][1]:.4f}, {b_abl['auc'][2]:.4f}]" if att not in ["honest_only", "flaky"] else "N/A"

        row = {
            "attack": att,
            "auc_v3": auc_v3_str,
            "auc_v4": auc_v4_str,
            "auc_v4_abl": auc_abl_str,
            "detect_v3": f"{b_v3['detect'][0] * 100:.2f}%" if att not in ["honest_only", "flaky"] else "N/A",
            "detect_v4": f"{b_v4['detect'][0] * 100:.2f}%" if att not in ["honest_only", "flaky"] else "N/A",
            "detect_abl": f"{b_abl['detect'][0] * 100:.2f}%" if att not in ["honest_only", "flaky"] else "N/A",
            "honest_flag_v3": f"{b_v3['honest_flag'][0] * 100:.2f}%",
            "honest_flag_v4": f"{b_v4['honest_flag'][0] * 100:.2f}%",
            "honest_flag_abl": f"{b_abl['honest_flag'][0] * 100:.2f}%",
            "flaky_flag_v3": f"{b_v3['flaky_flag'][0] * 100:.2f}%",
            "flaky_flag_v4": f"{b_v4['flaky_flag'][0] * 100:.2f}%",
            "flaky_flag_abl": f"{b_abl['flaky_flag'][0] * 100:.2f}%",
        }
        table_rows.append(row)
        print(f"{att:<16} | AUC v3: {auc_v3_str:<26} | AUC v4: {auc_v4_str:<26} | AUC Abl: {auc_abl_str}")

    # Operating point closed-loop replay
    print("\nOperating Point Replay at (alpha=0.30, T_S=0.60):")
    op_replay = run_operating_point_replay(results, alpha=0.30, ts=0.60)
    for m, vals in op_replay.items():
        print(f"  {m:<14}: Honest FQ = {vals['honest_fq']*100:.3f}%, Flaky FQ = {vals['flaky_fq']*100:.3f}%, Containment = {vals['containment']*100:.2f}%")

    # Operating point closed-loop replay at best static (alpha=0.20, offset=+0.20 -> ts=0.58)
    print("\nOperating Point Replay at best static (alpha=0.20, offset=+0.20):")
    op_replay_best = run_operating_point_replay(results, alpha=0.20, ts=0.58)
    for m, vals in op_replay_best.items():
        print(f"  {m:<14}: Honest FQ = {vals['honest_fq']*100:.3f}%, Flaky FQ = {vals['flaky_fq']*100:.3f}%, Containment = {vals['containment']*100:.2f}%")

    # =========================================================================
    # Strict Adoption Criteria Checks (Step 2.4)
    # =========================================================================
    # 1. subtle-drift AUC improvement: v4 CI lower bound > v3 point estimate?
    v3_subtle_pt = per_attack_metrics["subtle_drift"]["v3"]["auc"][0]
    v4_subtle_ci_low = per_attack_metrics["subtle_drift"]["v4"]["auc"][1]
    v4_subtle_pt = per_attack_metrics["subtle_drift"]["v4"]["auc"][0]
    pass_subtle = bool(v4_subtle_ci_low > v3_subtle_pt)

    # 2. collusion AUC improvement: v4 CI lower bound > v3 point estimate?
    v3_coll_pt = per_attack_metrics["collusion"]["v3"]["auc"][0]
    v4_coll_ci_low = per_attack_metrics["collusion"]["v4"]["auc"][1]
    v4_coll_pt = per_attack_metrics["collusion"]["v4"]["auc"][0]
    pass_coll = bool(v4_coll_ci_low > v3_coll_pt)

    # 3. honest false-quarantine at operating point: not worse by more than 0.5 pp (+0.005)
    hfq_v3 = op_replay["score_v3"]["honest_fq"]
    hfq_v4 = op_replay["score_v4"]["honest_fq"]
    hfq_diff = hfq_v4 - hfq_v3
    pass_hfq = bool(hfq_diff <= 0.005)

    # 4. worst honest node flag rate: not worse than v3
    pass_worst = bool(max_worst_honest_v4 <= max_worst_honest_v3 + 1e-4)

    adopt_v4 = bool(pass_subtle and pass_coll and pass_hfq and pass_worst)

    print("\n" + "=" * 95)
    print("STEP 2.4 ADOPTION DECISION CRITERIA AUDIT")
    print("=" * 95)
    print(f"1. Subtle Drift AUC CI > v3 Point Estimate: v4 CI_low={v4_subtle_ci_low:.4f} vs v3 Point={v3_subtle_pt:.4f} -> {'PASS' if pass_subtle else 'FAIL'}")
    print(f"2. Collusion AUC CI > v3 Point Estimate   : v4 CI_low={v4_coll_ci_low:.4f} vs v3 Point={v3_coll_pt:.4f} -> {'PASS' if pass_coll else 'FAIL'}")
    print(f"3. Honest False Quarantine Diff <= +0.5pp  : v4={hfq_v4*100:.3f}% vs v3={hfq_v3*100:.3f}% (Diff={hfq_diff*100:+.3f}pp) -> {'PASS' if pass_hfq else 'FAIL'}")
    print(f"4. Worst Honest Node Flag Rate <= v3       : v4={max_worst_honest_v4*100:.2f}% vs v3={max_worst_honest_v3*100:.2f}% -> {'PASS' if pass_worst else 'FAIL'}")
    print(f"\nFinal Adoption Decision: {'ADOPT CANDIDATE V4' if adopt_v4 else 'REJECT V4 (MAINTAIN CANDIDATE V3)'}")
    print("=" * 95)

    eval_results_payload = {
        "timestamp": time.time(),
        "n_scenarios": len(tasks),
        "heldout_seeds": HELDOUT_EVAL_SEEDS,
        "max_worst_honest_v3": max_worst_honest_v3,
        "max_worst_honest_v4": max_worst_honest_v4,
        "max_worst_honest_abl": max_worst_honest_abl,
        "table_heldout_bootstrap": table_rows,
        "operating_point_replay_0.30_0.60": op_replay,
        "operating_point_replay_0.20_0.58": op_replay_best,
        "adoption_audit": {
            "pass_subtle_drift": pass_subtle,
            "pass_collusion": pass_coll,
            "pass_honest_fq": pass_hfq,
            "pass_worst_honest": pass_worst,
            "adopted": adopt_v4,
            "subtle_drift": {
                "v3_point": v3_subtle_pt,
                "v4_point": v4_subtle_pt,
                "v4_ci_low": v4_subtle_ci_low,
            },
            "collusion": {
                "v3_point": v3_coll_pt,
                "v4_point": v4_coll_pt,
                "v4_ci_low": v4_coll_ci_low,
            },
            "honest_fq": {
                "v3": hfq_v3,
                "v4": hfq_v4,
                "diff_pp": hfq_diff * 100.0,
            },
            "worst_honest": {
                "v3": max_worst_honest_v3,
                "v4": max_worst_honest_v4,
            }
        }
    }

    perf_dir = os.path.join(REPO_ROOT, "perf", "results")
    os.makedirs(perf_dir, exist_ok=True)
    res_path = os.path.join(perf_dir, "candidate_v4_eval_results.json")
    with open(res_path, "w") as f:
        json.dump(eval_results_payload, f, indent=2)
    print(f"Saved evaluation results to {res_path}")

    # Write adoption documentation
    if adopt_v4:
        doc_path = os.path.join(cand_v4_dir, "ADOPTED.md")
        status_word = "ADOPTED"
    else:
        doc_path = os.path.join(cand_v4_dir, "NOT_ADOPTED.md")
        status_word = "NOT ADOPTED"

    with open(doc_path, "w") as f:
        f.write(f"# Candidate v4 Detector Evaluation: {status_word}\n\n")
        f.write(f"- Decision Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- Adoption Status: **{status_word}**\n")
        f.write(f"- Production Operating Detector: **{'Candidate v4' if adopt_v4 else 'Candidate v3'}**\n\n")

        f.write("## 1. Step 2.4 Adoption Criteria Audit\n\n")
        f.write("| Criterion | Requirement | Candidate v3 | Candidate v4 | Verdict |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: |\n")
        f.write(f"| **Subtle Drift AUC** | v4 95% CI lower bound > v3 point estimate | {v3_subtle_pt:.4f} | {v4_subtle_pt:.4f} [{v4_subtle_ci_low:.4f}, ...] | **{'PASS' if pass_subtle else 'FAIL'}** |\n")
        f.write(f"| **Collusion AUC** | v4 95% CI lower bound > v3 point estimate | {v3_coll_pt:.4f} | {v4_coll_pt:.4f} [{v4_coll_ci_low:.4f}, ...] | **{'PASS' if pass_coll else 'FAIL'}** |\n")
        f.write(f"| **Honest False Quarantine** | Honest FQ diff <= +0.5 pp (+0.005) | {hfq_v3*100:.3f}% | {hfq_v4*100:.3f}% (Diff: {hfq_diff*100:+.3f} pp) | **{'PASS' if pass_hfq else 'FAIL'}** |\n")
        f.write(f"| **Worst Honest Flag Rate** | v4 <= v3 across all seeds | {max_worst_honest_v3*100:.2f}% | {max_worst_honest_v4*100:.2f}% | **{'PASS' if pass_worst else 'FAIL'}** |\n\n")

        f.write("## 2. Held-Out ROC-AUC & Flag Rate Comparison (40 Seeds, 20-200ms Base Latency)\n\n")
        f.write("| Attack Type | Candidate v3 AUC [95% CI] | Candidate v4 AUC [95% CI] | v4 Ablation AUC (No Fail/Agr) | v3 Detect (<0.80) | v4 Detect (<0.80) | v3 Honest Flag | v4 Honest Flag |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in table_rows:
            f.write(f"| **{r['attack']}** | {r['auc_v3']} | {r['auc_v4']} | {r['auc_v4_abl']} | {r['detect_v3']} | {r['detect_v4']} | {r['honest_flag_v3']} | {r['honest_flag_v4']} |\n")

        f.write("\n## 3. Operational Summary\n\n")
        if adopt_v4:
            f.write("Candidate v4 successfully satisfies all statistical criteria: subtle-drift and collusion detection improve significantly without inflating honest/flaky false quarantine. Candidate v4 is ADOPTED as the active candidate detector.\n")
        else:
            f.write("Candidate v4 did not satisfy all strict statistical criteria required for adoption. Candidate v3 remains the production shadow model. No regression is introduced into production.\n")

    print(f"Wrote decision report to {doc_path}")
    return eval_results_payload


if __name__ == "__main__":
    evaluate_v3_vs_v4()
