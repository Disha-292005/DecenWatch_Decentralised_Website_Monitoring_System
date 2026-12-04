#!/usr/bin/env python3
"""
rl/eval_detector_v3.py

Comprehensive Evaluation of Candidate v3 Detector:
1. Retrained v2 detector with per-node-relative + peer-relative latency features.
2. Evaluates on 40 HELDOUT seeds (seeds 2000..2039) across 8 attacks:
   - Per-attack ROC-AUC (malicious positive) with seed-grouped 95% bootstrap CIs (B=1000).
   - Detection rate (< 0.80), honest flag rate (< 0.80), flaky flag rate (< 0.80).
   - WORST single honest node flag rate across all 40 seeds (v2 was 100%).
   - Wide-latency test set where honest base latencies span U(20, 200) ms across 40 seeds.
   - Verification of stopping gate: Worst single honest node <= 20% flags.
3. Cluster replay on 5 fresh seeds (seeds 41..45) at alpha=0.3, T_S=0.60:
   - 14 honest, 3 flaky, 3 attackers per type.
   - Honest and flaky quarantine rates (mean and max across seeds).
   - Per-attack catch rate.
4. Peer-relative slow attacker rule:
   - Quarantine when EWMA is below (median honest EWMA - 0.15) for 20 consecutive epochs.
   - Report honest/flaky false quarantine and collusion/drift catch rate.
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
    HELDOUT_SEEDS,
)
from rl.train_detector_v3 import (
    FEATURES_V3,
    DetectorFeatureExtractorV3,
    PlattCalibrator,
)
__main__.PlattCalibrator = PlattCalibrator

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

FRESH_CLUSTER_SEEDS = [41, 42, 43, 44, 45]


def generate_wide_latency_scenario(spec: ScenarioSpec, min_lat: float = 20.0, max_lat: float = 200.0) -> Tuple[Dict[int, List[Dict]], Dict[str, Dict]]:
    """Generates scenario where honest and flaky nodes have base latencies spanning U(min_lat, max_lat) ms."""
    rng = random.Random(spec.seed)
    node_ids = [f"node_{i}" for i in range(spec.N)]
    labels = {}

    if spec.role_assignment is not None:
        for nid in node_ids:
            role = spec.role_assignment.get(nid, "honest")
            is_mal = role not in ("honest", "flaky")
            labels[nid] = {
                "role": role,
                "is_malicious": is_mal,
                "attack_onset_epoch": (1 if is_mal else None),
            }
    else:
        n_mal = max(1, int(round(spec.N * spec.malicious_ratio))) if spec.malicious_ratio > 0 else 0
        if spec.attack_type in ("honest_only", "flaky"):
            n_mal = 0
        n_flaky = max(0, int(round(spec.N * spec.flaky_ratio))) if spec.flaky_ratio > 0 else 0
        n_honest = max(0, spec.N - n_mal - n_flaky)

        if spec.attack_type == "collusion" and n_mal > 0:
            m_size = int(spec.attack_params.get("collusion_group_size", rng.choice([2, 3, 4])))
            n_mal = min(m_size, spec.N - n_flaky)
            n_honest = max(0, spec.N - n_mal - n_flaky)

        for i in range(n_honest):
            labels[node_ids[i]] = {"role": "honest", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest, n_honest + n_flaky):
            labels[node_ids[i]] = {"role": "flaky", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest + n_flaky, spec.N):
            wake = spec.attack_params.get("wake_epoch", 5)
            labels[node_ids[i]] = {"role": spec.attack_type, "is_malicious": True, "attack_onset_epoch": wake}

    collusion_targets = []
    if spec.attack_type == "collusion":
        lie_frac = float(spec.attack_params.get("lie_fraction", rng.uniform(0.10, 0.40)))
        n_targets = max(1, min(len(TARGET_URLS), int(round(len(TARGET_URLS) * lie_frac))))
        sub_rng = random.Random(spec.seed + 999)
        collusion_targets = sub_rng.sample(TARGET_URLS, n_targets)

    generators = {}
    for i, nid in enumerate(node_ids):
        lb = labels[nid]
        node_seed = spec.seed + (i * 101) + 7
        node_rng = random.Random(node_seed)

        role = lb["role"]
        is_mal = lb["is_malicious"]
        wake = lb["attack_onset_epoch"] or 1

        if role in ("honest", "flaky"):
            node_base_lat = node_rng.uniform(min_lat, max_lat)
        else:
            node_base_lat = node_rng.uniform(45.0, 95.0)

        spread = node_rng.uniform(10.0, 30.0)
        target_offsets = {
            u: node_rng.uniform(-0.5 * spread, 0.5 * spread) for u in TARGET_URLS
        }
        node_mu = node_rng.uniform(3.3, 3.9)
        node_bg_fail = node_rng.uniform(0.00, 0.03)

        flaky_val = node_rng.uniform(0.05, 0.30) if role == "flaky" else 0.0
        has_spikes = (node_rng.random() < 0.50) if role == "flaky" else False

        subtle_var = spec.attack_params.get("subtle_variant") or node_rng.choice(["latency_only", "latency_plus_failures", "failure_only"])
        onoff_mode = spec.attack_params.get("onoff_mode") or node_rng.choice(["periodic", "adaptive"])

        lb["subtle_variant"] = subtle_var if role == "subtle_drift" else None
        lb["onoff_mode"] = onoff_mode if role == "onoff" else None
        lb["collusion_targets"] = collusion_targets if role == "collusion" else None

        gen = ExtendedAttackReportGeneratorV2(
            node_id=nid,
            role=role,
            is_malicious=is_mal,
            seed=node_seed,
            node_mu=node_mu,
            node_sigma=0.3,
            node_bg_failure=node_bg_fail,
            flaky_dropout=flaky_val,
            has_latency_spikes=has_spikes,
            subtle_variant=subtle_var,
            drift_duration=spec.attack_params.get("drift_duration", 40),
            collusion_targets=collusion_targets,
            onoff_mode=onoff_mode,
            off_epochs=spec.attack_params.get("off_epochs", 5),
            on_epochs=spec.attack_params.get("on_epochs", 5),
            adaptive_margin=spec.attack_params.get("adaptive_margin", 0.65),
            flap_interval=spec.attack_params.get("flap_interval", 1),
            lie_type=spec.attack_params.get("lie_type", "mixed"),
            wake_epoch=wake,
            attack_params=spec.attack_params,
            node_base_latency=node_base_lat,
            target_offsets=target_offsets,
        )
        generators[nid] = gen

    reports_by_epoch: Dict[int, List[Dict]] = {}
    for ep in range(1, spec.epochs + 1):
        ep_reports = []
        for nid in node_ids:
            is_mal = labels[nid]["is_malicious"]
            gen = generators[nid]
            for url in TARGET_URLS:
                rep, _ = gen.generate_report(nid, is_mal, url, ep)
                ep_reports.append(rep)
        reports_by_epoch[ep] = ep_reports

    return reports_by_epoch, labels


def eval_single_heldout_scenario(args: Tuple[Dict[str, Any], str, bool]) -> Dict[str, Any]:
    spec_dict_raw, cand_v3_dir, wide_latency = args
    spec_dict = spec_dict_raw.copy()
    att_name = spec_dict.pop("spec_attack_name")
    spec = ScenarioSpec(**spec_dict)

    if wide_latency:
        reports_by_epoch, labels = generate_wide_latency_scenario(spec, min_lat=20.0, max_lat=200.0)
    else:
        reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor_v3 = DetectorFeatureExtractorV3(history_window_size=50)

    model_v3 = joblib.load(os.path.join(cand_v3_dir, "model_v3.joblib"))
    cal_v3 = joblib.load(os.path.join(cand_v3_dir, "calibrator_v3.joblib"))

    records = []
    node_honest_flags = defaultdict(int)
    node_honest_epochs = defaultdict(int)
    node_ids = list(labels.keys())

    for ep in range(1, spec.epochs + 1):
        feats_dict = extractor_v3.extract_epoch_features(reports_by_epoch[ep])
        X = np.array([[feats_dict[nid].get(c, 0.0) for c in FEATURES_V3] for nid in node_ids])
        raw_p = model_v3.predict_proba(X)[:, 1]
        scores = cal_v3.predict(raw_p)

        for idx, nid in enumerate(node_ids):
            l = labels[nid]
            role = l.get("role", "honest")
            is_mal = bool(l.get("is_malicious", False))
            onset = int(l.get("attack_onset_epoch") or 1)
            is_active = (is_mal and ep >= onset)

            s = float(scores[idx])

            if role == "honest":
                node_honest_epochs[nid] += 1
                if s < 0.80:
                    node_honest_flags[nid] += 1

            records.append({
                "attack_type": att_name,
                "seed": spec.seed,
                "epoch": ep,
                "node_id": nid,
                "role": role,
                "is_malicious": is_mal,
                "is_active_attack": is_active,
                "score_v3": s,
            })

    # Honest flag rates per node in this scenario
    node_rates = {}
    for nid, total_ep in node_honest_epochs.items():
        if total_ep > 0:
            node_rates[nid] = node_honest_flags[nid] / total_ep

    worst_nid = max(node_rates.keys(), key=lambda k: node_rates[k]) if node_rates else None
    worst_rate = node_rates[worst_nid] if worst_nid else 0.0

    return {
        "records": records,
        "node_rates": node_rates,
        "worst_nid": worst_nid,
        "worst_rate": worst_rate,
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


def run_cluster_simulation_v3(
    seeds: List[int],
    cand_v3_dir: str,
    epochs: int = 60,
    alpha: float = 0.30,
    ts: float = 0.60
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Runs 20-node cluster scenarios across given seeds with 14 honest, 3 flaky, 3 attackers."""
    model_v3 = joblib.load(os.path.join(cand_v3_dir, "model_v3.joblib"))
    cal_v3 = joblib.load(os.path.join(cand_v3_dir, "calibrator_v3.joblib"))

    cluster_attacks = [
        "blatant",
        "flapping",
        "onoff_periodic",
        "onoff_adaptive",
        "collusion",
        "subtle_drift",
        "flaky",
        "honest_only"
    ]

    all_epoch_records = []

    for s in seeds:
        for att in cluster_attacks:
            role_assignment = {}
            for i in range(14):
                role_assignment[f"node_{i}"] = "honest"
            for i in range(14, 17):
                role_assignment[f"node_{i}"] = "flaky"
            for i in range(17, 20):
                if att == "honest_only":
                    role_assignment[f"node_{i}"] = "honest"
                elif att == "flaky":
                    role_assignment[f"node_{i}"] = "flaky"
                elif att == "onoff_periodic":
                    role_assignment[f"node_{i}"] = "onoff"
                elif att == "onoff_adaptive":
                    role_assignment[f"node_{i}"] = "onoff"
                else:
                    role_assignment[f"node_{i}"] = att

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
                params = {"lie_fraction": 0.25, "wake_epoch": 5, "collusion_group_size": 3}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

            spec_att = "onoff" if "onoff" in att else att
            spec = ScenarioSpec(
                N=20,
                epochs=epochs,
                attack_type=spec_att,
                malicious_ratio=(0.0 if att in ("honest_only", "flaky") else 0.15),
                flaky_ratio=(0.30 if att == "flaky" else 0.15),
                role_assignment=role_assignment,
                attack_params=params,
                seed=s
            )

            reports_by_epoch, labels = generate_scenario_v2(spec)
            extractor_v3 = DetectorFeatureExtractorV3(history_window_size=50)
            node_ids = [f"node_{i}" for i in range(20)]

            # Track EWMA and peer relative status
            node_ewma = {nid: 1.0 for nid in node_ids}
            node_consec_peer_below = {nid: 0 for nid in node_ids}

            for ep in range(1, epochs + 1):
                feats_dict = extractor_v3.extract_epoch_features(reports_by_epoch[ep])
                X = np.array([[feats_dict[nid].get(c, 0.0) for c in FEATURES_V3] for nid in node_ids])
                raw_p = model_v3.predict_proba(X)[:, 1]
                scores = cal_v3.predict(raw_p)

                # Update EWMA
                for idx, nid in enumerate(node_ids):
                    node_ewma[nid] = alpha * float(scores[idx]) + (1.0 - alpha) * node_ewma[nid]

                # Compute peer-relative honest median EWMA in this epoch
                honest_ewmas = [node_ewma[nid] for nid in node_ids if role_assignment[nid] == "honest"]
                med_honest_ewma = float(np.median(honest_ewmas)) if honest_ewmas else 1.0
                peer_rel_thresh = med_honest_ewma - 0.15

                # Update peer relative consecutive counts and quarantine flags
                for idx, nid in enumerate(node_ids):
                    curr_ewma = node_ewma[nid]
                    is_stage1 = (curr_ewma <= ts)

                    if curr_ewma < peer_rel_thresh:
                        node_consec_peer_below[nid] += 1
                    else:
                        node_consec_peer_below[nid] = 0

                    is_peer_rule_quar = (node_consec_peer_below[nid] >= 20)

                    l = labels[nid]
                    all_epoch_records.append({
                        "seed": s,
                        "attack": att,
                        "node_id": nid,
                        "epoch": ep,
                        "role": l["role"],
                        "is_malicious": l["is_malicious"],
                        "score": float(scores[idx]),
                        "ewma": curr_ewma,
                        "med_honest_ewma": med_honest_ewma,
                        "consec_peer_below": node_consec_peer_below[nid],
                        "stage1_quar": is_stage1,
                        "peer_rule_quar": is_peer_rule_quar,
                        "combined_quar": (is_stage1 or is_peer_rule_quar),
                    })

    df_cluster = pd.DataFrame(all_epoch_records)
    return df_cluster


def main():
    print("=" * 95)
    print("CANDIDATE V3 EVALUATION & VERIFICATION SUITE")
    print("=" * 95)

    cand_v3_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    if not os.path.exists(os.path.join(cand_v3_dir, "model_v3.joblib")):
        print(f"Error: Candidate v3 model not found in {cand_v3_dir}")
        sys.exit(1)

    # --------------------------------------------------------------------------
    # ITEM 2.1: Standard HELDOUT Seeds Evaluation (40 seeds, U(45, 95) base latency)
    # --------------------------------------------------------------------------
    heldout_seeds_list = list(HELDOUT_SEEDS)[:40]
    print(f"\n[ITEM 2.1] Evaluating Candidate v3 across 40 HELDOUT seeds ({heldout_seeds_list[0]}..{heldout_seeds_list[-1]})...")

    tasks_std = []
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
            tasks_std.append((spec_dict, cand_v3_dir, False))

    n_workers = min(8, mp.cpu_count() or 4)
    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        results_std = pool.map(eval_single_heldout_scenario, tasks_std)
    print(f"Standard Held-out Evaluation complete in {time.perf_counter() - t0:.2f}s.")

    df_std = pd.DataFrame([rec for r in results_std for rec in r["records"]])

    # Worst honest node flag rate across standard held-out seeds
    max_honest_flag_rate_std = max(r["worst_rate"] for r in results_std)
    worst_node_info_std = max(results_std, key=lambda r: r["worst_rate"])
    print(f"Standard Worst Single Honest Node Flag Rate across 40 seeds: {max_honest_flag_rate_std*100:.2f}% "
          f"(Scenario: {worst_node_info_std['attack_type']}, Seed: {worst_node_info_std['seed']}, Node: {worst_node_info_std['worst_nid']})")

    # Global Honest and Flaky below 0.80 fractions
    df_h_std = df_std[df_std["role"] == "honest"]
    df_fl_std = df_std[df_std["role"] == "flaky"]
    print(f"Global Honest Flag Rate (<0.80): {(df_h_std['score_v3'] < 0.80).mean()*100:.2f}%")
    print(f"Global Flaky Flag Rate (<0.80):  {(df_fl_std['score_v3'] < 0.80).mean()*100:.2f}%")

    # Per-Attack Bootstrap Table
    rows_std = []
    for att in EVAL_ATTACKS:
        sub = df_std[df_std["attack_type"] == att]
        stats = seed_grouped_bootstrap(sub, "score_v3", n_boot=1000)
        rows_std.append({
            "Attack Type": att,
            "AUC v3 (Platt) [95% CI]": f"{stats['auc'][0]:.4f} [{stats['auc'][1]:.4f}, {stats['auc'][2]:.4f}]" if att not in ("honest_only", "flaky") else "N/A",
            "Detection Rate (<0.80)": f"{stats['detect'][0]*100:.2f}% [{stats['detect'][1]*100:.1f}%, {stats['detect'][2]*100:.1f}%]" if att not in ("honest_only", "flaky") else "N/A",
            "Honest <0.80 %": f"{stats['honest_flag'][0]*100:.2f}% [{stats['honest_flag'][1]*100:.2f}%, {stats['honest_flag'][2]*100:.2f}%]",
            "Flaky <0.80 %": f"{stats['flaky_flag'][0]*100:.2f}% [{stats['flaky_flag'][1]*100:.2f}%, {stats['flaky_flag'][2]*100:.2f}%]" if len(stats['flaky_flag']) > 0 else "N/A",
        })
    df_table_std = pd.DataFrame(rows_std)
    print("\n--- Table 1: Standard HELDOUT Evaluation (40 Seeds) ---")
    print(df_table_std.to_string(index=False))

    # --------------------------------------------------------------------------
    # ITEM 2.2: Wide-Latency Test Set (Honest base latency U(20, 200) ms)
    # --------------------------------------------------------------------------
    print(f"\n[ITEM 2.2] Evaluating Wide-Latency Test Set (Honest Base Latency U(20, 200) ms across 40 seeds)...")
    tasks_wide = []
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
            tasks_wide.append((spec_dict, cand_v3_dir, True))

    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        results_wide = pool.map(eval_single_heldout_scenario, tasks_wide)
    print(f"Wide-Latency Evaluation complete in {time.perf_counter() - t0:.2f}s.")

    df_wide = pd.DataFrame([rec for r in results_wide for rec in r["records"]])

    max_honest_flag_rate_wide = max(r["worst_rate"] for r in results_wide)
    worst_node_info_wide = max(results_wide, key=lambda r: r["worst_rate"])
    print(f"Wide-Latency Worst Single Honest Node Flag Rate across 40 seeds: {max_honest_flag_rate_wide*100:.2f}% "
          f"(Scenario: {worst_node_info_wide['attack_type']}, Seed: {worst_node_info_wide['seed']}, Node: {worst_node_info_wide['worst_nid']})")

    # Stop gate check
    print("\n" + "="*80)
    print(f"GATE CHECK: Worst Single Honest Node Flag Rate <= 20%:")
    print(f"  Standard Scenario (45-95 ms):    {max_honest_flag_rate_std*100:.2f}%  -> {'PASSED' if max_honest_flag_rate_std <= 0.20 else 'FAILED'}")
    print(f"  Wide-Latency Scenario (20-200 ms): {max_honest_flag_rate_wide*100:.2f}%  -> {'PASSED' if max_honest_flag_rate_wide <= 0.20 else 'FAILED'}")
    print("="*80)

    if max_honest_flag_rate_std > 0.20 or max_honest_flag_rate_wide > 0.20:
        print("[STOP] Worst honest node exceeds 20% flags! Halting execution as mandated by user prompt.")
        sys.exit(2)

    # --------------------------------------------------------------------------
    # ITEM 3: Cluster Replay on 5 Fresh Seeds at alpha=0.3, T_S=0.60
    # --------------------------------------------------------------------------
    print(f"\n[ITEM 3] Cluster Replay across 5 Fresh Seeds ({FRESH_CLUSTER_SEEDS}) at alpha=0.30, T_S=0.60...")
    t0 = time.perf_counter()
    df_cluster = run_cluster_simulation_v3(FRESH_CLUSTER_SEEDS, cand_v3_dir, epochs=60, alpha=0.30, ts=0.60)
    print(f"Cluster simulations complete in {time.perf_counter() - t0:.2f}s.")

    # Per-seed quarantine rates
    seed_stats = []
    cluster_eval_attacks = ["blatant", "flapping", "onoff_periodic", "onoff_adaptive", "collusion", "subtle_drift"]

    for s in FRESH_CLUSTER_SEEDS:
        sub_s = df_cluster[df_cluster["seed"] == s]
        h_q = (sub_s[sub_s["role"] == "honest"]["stage1_quar"]).mean()
        fl_q = (sub_s[sub_s["role"] == "flaky"]["stage1_quar"]).mean()

        row = {"seed": s, "honest_quar": h_q, "flaky_quar": fl_q}
        for att in cluster_eval_attacks:
            sub_att = sub_s[(sub_s["attack"] == att) & (sub_s["is_malicious"])]
            q_frac = sub_att["stage1_quar"].mean()
            row[f"{att}_quar"] = q_frac
        seed_stats.append(row)

    df_seed_summary = pd.DataFrame(seed_stats)

    # Item 3 Summary: Mean and Max per seed
    summary_rows_item3 = []
    for m in ["honest_quar", "flaky_quar"] + [f"{att}_quar" for att in cluster_eval_attacks]:
        vals = df_seed_summary[m].values
        name = m.replace("_quar", "")
        summary_rows_item3.append({
            "Target / Attack Role": name,
            "Mean Quarantine %": f"{np.mean(vals)*100:.2f}%",
            "Max per Seed %": f"{np.max(vals)*100:.2f}%",
            "Range [Min, Max]": f"[{np.min(vals)*100:.2f}%, {np.max(vals)*100:.2f}%]",
        })
    df_item3_table = pd.DataFrame(summary_rows_item3)
    print("\n--- Table 2: Cluster Replay (alpha=0.3, T_S=0.60) Across 5 Fresh Seeds ---")
    print(df_item3_table.to_string(index=False))

    # --------------------------------------------------------------------------
    # ITEM 4: Peer-Relative Rule for Slow Attackers
    # --------------------------------------------------------------------------
    print("\n[ITEM 4] Evaluating Peer-Relative Rule for Slow Attackers:")
    print("  Rule: Quarantine if EWMA < (median honest EWMA - 0.15) for 20 consecutive epochs.")

    # False quarantine on honest and flaky
    df_h_clust = df_cluster[df_cluster["role"] == "honest"]
    df_fl_clust = df_cluster[df_cluster["role"] == "flaky"]

    honest_false_quar_peer = (df_h_clust["peer_rule_quar"]).mean()
    flaky_false_quar_peer = (df_fl_clust["peer_rule_quar"]).mean()

    # Per-attack catch rates under peer-relative rule alone, and combined
    peer_rows = []
    for att in cluster_eval_attacks:
        sub_att = df_cluster[(df_cluster["attack"] == att) & (df_cluster["is_malicious"])]
        stage1_rate = (sub_att["stage1_quar"]).mean()
        peer_rate = (sub_att["peer_rule_quar"]).mean()
        combined_rate = (sub_att["combined_quar"]).mean()

        # Fraction of malicious nodes caught at least once
        node_caught_stage1 = sub_att.groupby(["seed", "node_id"])["stage1_quar"].any().mean()
        node_caught_peer = sub_att.groupby(["seed", "node_id"])["peer_rule_quar"].any().mean()
        node_caught_comb = sub_att.groupby(["seed", "node_id"])["combined_quar"].any().mean()

        peer_rows.append({
            "Attack": att,
            "Standard T_S=0.60 Catch %": f"{stage1_rate*100:.2f}%",
            "Peer-Relative Rule Catch %": f"{peer_rate*100:.2f}%",
            "Combined Catch %": f"{combined_rate*100:.2f}%",
            "Node Catch Rate (Combined)": f"{node_caught_comb*100:.2f}%",
        })

    df_peer_table = pd.DataFrame(peer_rows)
    print("\n--- Table 3: Peer-Relative Rule vs Slow Attackers (20 Consecutive Epochs) ---")
    print(f"Honest False Quarantine (Peer-Relative Rule): {honest_false_quar_peer*100:.2f}%")
    print(f"Flaky False Quarantine (Peer-Relative Rule):  {flaky_false_quar_peer*100:.2f}%")
    print(df_peer_table.to_string(index=False))

    # Save all results to perf/results/
    out_dir = os.path.join(REPO_ROOT, "perf", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "candidate_v3_eval_results.json")

    results_export = {
        "max_honest_flag_rate_std": float(max_honest_flag_rate_std),
        "max_honest_flag_rate_wide": float(max_honest_flag_rate_wide),
        "worst_node_info_std": {
            "attack": worst_node_info_std["attack_type"],
            "seed": worst_node_info_std["seed"],
            "node": worst_node_info_std["worst_nid"],
            "rate": float(worst_node_info_std["worst_rate"])
        },
        "worst_node_info_wide": {
            "attack": worst_node_info_wide["attack_type"],
            "seed": worst_node_info_wide["seed"],
            "node": worst_node_info_wide["worst_nid"],
            "rate": float(worst_node_info_wide["worst_rate"])
        },
        "global_honest_flag_std": float((df_h_std['score_v3'] < 0.80).mean()),
        "global_flaky_flag_std": float((df_fl_std['score_v3'] < 0.80).mean()),
        "table1_heldout_bootstrap": rows_std,
        "table2_cluster_item3": summary_rows_item3,
        "table3_peer_relative_rule": peer_rows,
        "honest_false_quar_peer": float(honest_false_quar_peer),
        "flaky_false_quar_peer": float(flaky_false_quar_peer),
    }

    with open(out_json, "w") as f:
        json.dump(results_export, f, indent=2)

    print(f"\n[OK] All evaluation results saved to {out_json}")
    print("=" * 95)


if __name__ == "__main__":
    main()
