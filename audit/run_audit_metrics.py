"""
audit/run_audit_metrics.py

Read-only forensic audit script for Sections A, B, and C.
Does NOT modify any file outside audit/. Writes audit/audit_data.json.
"""

import glob
import json
import os
import sys
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
    brier_score_loss,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import __main__
from rl.attacks_v2 import ScenarioSpec, generate_scenario_v2
from rl.train_detector_v3 import FEATURES_V3, DetectorFeatureExtractorV3, PlattCalibrator
from rl.eval_detector_v3 import generate_wide_latency_scenario

__main__.PlattCalibrator = PlattCalibrator


def compute_ece(y_true: np.ndarray, y_prob_honest: np.ndarray, n_bins: int = 10) -> Tuple_dict if False else dict:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob_honest >= lo) & (y_prob_honest <= hi)
        else:
            mask = (y_prob_honest >= lo) & (y_prob_honest < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob_honest[mask]))
            ece += (cnt / n) * abs(acc - conf)
            bin_stats.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "mean_pred_honest": conf,
                "frac_actually_honest": acc,
                "gap": abs(acc - conf),
            })
        else:
            bin_stats.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0})
    return {"ece": float(ece), "bins": bin_stats}


def eval_v3_from_raw_scores():
    cand_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    model_v3 = joblib.load(os.path.join(cand_dir, "model_v3.joblib"))
    cal_v3 = joblib.load(os.path.join(cand_dir, "calibrator_v3.joblib"))

    attacks = [
        "honest_only", "flaky", "blatant", "subtle_drift",
        "flapping", "onoff_periodic", "onoff_adaptive", "collusion"
    ]
    seeds = list(range(2000, 2020))  # 20 HELDOUT seeds per attack
    rows = []
    feat_rows = []

    for att in attacks:
        for s in seeds:
            spec_att = "onoff" if "onoff" in att else att
            params = {}
            if att == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5, "subtle_variant": "latency_only" if s % 2 == 0 else "latency_plus_failures"}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "collusion":
                params = {"lie_fraction": 0.25, "wake_epoch": 5, "collusion_group_size": 4 if s % 2 == 0 else 2}

            spec = ScenarioSpec(
                N=20, epochs=60,
                malicious_ratio=0.0 if att in ("honest_only", "flaky") else 0.20,
                flaky_ratio=0.15,
                attack_type=spec_att, attack_params=params, seed=s
            )
            reps_by_ep, labels = generate_wide_latency_scenario(spec, 20.0, 200.0)
            ext = DetectorFeatureExtractorV3(history_window_size=50)
            node_ids = list(labels.keys())

            ewma_op = {nid: 1.0 for nid in node_ids}
            alpha_op = 0.10
            ts_op = 0.60

            for ep in range(1, spec.epochs + 1):
                fdict = ext.extract_epoch_features(reps_by_ep[ep])
                X = np.array([[fdict[nid].get(c, 0.0) for c in FEATURES_V3] for nid in node_ids])
                raw_p = model_v3.predict_proba(X)[:, 1]
                cal_p = np.clip(cal_v3.predict(raw_p), 0.0, 1.0)

                for i, nid in enumerate(node_ids):
                    lb = labels[nid]
                    is_mal = bool(lb["is_malicious"])
                    onset = lb["attack_onset_epoch"] or 1
                    is_active = bool(is_mal and ep >= onset)
                    ewma_op[nid] = (1.0 - alpha_op) * ewma_op[nid] + alpha_op * float(cal_p[i])
                    rows.append({
                        "attack": att,
                        "seed": s,
                        "epoch": ep,
                        "node_id": nid,
                        "role": lb["role"],
                        "is_malicious": is_mal,
                        "is_active_attack": is_active,
                        "p_honest_raw": float(raw_p[i]),
                        "p_honest_cal": float(cal_p[i]),
                        "ewma_010": float(ewma_op[nid]),
                    })
                    fd = {"is_active_attack": is_active, "role": lb["role"], "attack": att}
                    for j, c in enumerate(FEATURES_V3):
                        fd[c] = float(X[i, j])
                    feat_rows.append(fd)

    df = pd.DataFrame(rows)
    df_f = pd.DataFrame(feat_rows)

    # Pooled metrics (active attack = 1, benign = 0)
    benign = df[~df["is_malicious"]]
    active = df[df["is_active_attack"]]
    pair = pd.concat([benign, active], ignore_index=True)
    y_mal = pair["is_active_attack"].astype(int).values
    s_mal = 1.0 - pair["p_honest_cal"].values

    pooled = {
        "n_benign_node_epochs": int(len(benign)),
        "n_active_mal_node_epochs": int(len(active)),
        "n_pre_onset_mal_node_epochs": int(len(df[df["is_malicious"] & (~df["is_active_attack"])])),
        "roc_auc": float(roc_auc_score(y_mal, s_mal)),
        "pr_auc": float(average_precision_score(y_mal, s_mal)),
        "brier_honest": float(brier_score_loss(1 - y_mal, pair["p_honest_cal"].values)),
        "distinct_cal_levels": int(df["p_honest_cal"].nunique()),
        "ece_honest": compute_ece(1 - y_mal, pair["p_honest_cal"].values, 10),
    }

    for thresh in (0.60, 0.80):
        y_pred = (pair["p_honest_cal"].values < thresh).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_mal, y_pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_mal, y_pred).ravel()
        pooled[f"thresh_{thresh:.2f}"] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "fpr": float(fp / max(1, fp + tn)),
            "fnr": float(fn / max(1, fn + tp)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        }

    # Per-attack metrics + missed attackers at operating point (alpha=0.10, T_S=0.60)
    per_attack = {}
    for att in attacks:
        sub = df[df["attack"] == att]
        b_sub = sub[~sub["is_malicious"]]
        a_sub = sub[sub["is_active_attack"]]
        entry = {"n_benign": int(len(b_sub)), "n_active_mal": int(len(a_sub))}
        if len(a_sub) > 0 and len(b_sub) > 0:
            p_sub = pd.concat([b_sub, a_sub], ignore_index=True)
            ym = p_sub["is_active_attack"].astype(int).values
            sm = 1.0 - p_sub["p_honest_cal"].values
            entry["roc_auc"] = float(roc_auc_score(ym, sm))
            entry["pr_auc"] = float(average_precision_score(ym, sm))
            yp = (p_sub["p_honest_cal"].values < 0.60).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(ym, yp, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(ym, yp).ravel()
            entry["at_0.60"] = {
                "precision": float(pr), "recall": float(rc), "f1": float(f1),
                "fpr": float(fp / max(1, fp + tn)), "fnr": float(fn / max(1, fn + tp)),
            }
            # Node-level quarantine at alpha=0.10, T_S=0.60
            mal_nodes = sub[sub["is_malicious"]].groupby(["seed", "node_id"])["ewma_010"].min()
            n_mal_nodes = int(len(mal_nodes))
            n_caught = int((mal_nodes <= 0.60).sum())
            n_missed = n_mal_nodes - n_caught
            entry["op_point_010_060"] = {
                "total_attackers": n_mal_nodes,
                "caught_attackers": n_caught,
                "missed_attackers": n_missed,
                "node_catch_rate": float(n_caught / max(1, n_mal_nodes)),
            }
        per_attack[att] = entry

    # Single-feature AUCs (pooled benign vs active)
    pair_f = df_f[df_f["is_active_attack"] | (df_f["role"].isin(["honest", "flaky"]))]
    yf = pair_f["is_active_attack"].astype(int).values
    single_feat_aucs = {}
    for c in FEATURES_V3:
        vals = pair_f[c].values
        auc_pos = roc_auc_score(yf, vals)
        auc_neg = roc_auc_score(yf, -vals)
        single_feat_aucs[c] = float(max(auc_pos, auc_neg))

    return {
        "pooled_v3": pooled,
        "per_attack_v3": per_attack,
        "single_feature_aucs_v3": single_feat_aucs,
    }


def collect_rl_training_stats():
    out = {}
    # rl_v4 learning curves & val selection
    vcs_path = os.path.join(REPO_ROOT, "rl_v4", "artifacts", "val_checkpoint_selection.json")
    if os.path.exists(vcs_path):
        with open(vcs_path, "r") as f:
            out["rl_v4_val_selection"] = json.load(f)

    curves = {}
    for pat in ("ppo_discrete_seed*_learning_curve.csv", "ppo_continuous_seed*_learning_curve.csv"):
        for p in sorted(glob.glob(os.path.join(REPO_ROOT, "rl_v4", "artifacts", pat))):
            df = pd.read_csv(p)
            name = os.path.basename(p).replace("_learning_curve.csv", "")
            curves[name] = {
                "rows": int(len(df)),
                "max_steps": int(df["timesteps"].max()) if "timesteps" in df.columns else None,
                "start_reward": float(df["mean_reward"].iloc[0]) if "mean_reward" in df.columns else None,
                "end_reward": float(df["mean_reward"].iloc[-1]) if "mean_reward" in df.columns else None,
                "start_entropy": float(df["entropy"].iloc[0]) if "entropy" in df.columns else None,
                "end_entropy": float(df["entropy"].iloc[-1]) if "entropy" in df.columns else None,
            }
    out["rl_v4_learning_curves"] = curves
    return out


def main():
    res = {
        "detector_v3_recomputed_20seeds": eval_v3_from_raw_scores(),
        "rl_training_stats": collect_rl_training_stats(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "audit_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}")
    print("Pooled v3 ROC-AUC:", res["detector_v3_recomputed_20seeds"]["pooled_v3"]["roc_auc"])
    print("Pooled v3 PR-AUC :", res["detector_v3_recomputed_20seeds"]["pooled_v3"]["pr_auc"])
    print("Pooled v3 ECE    :", res["detector_v3_recomputed_20seeds"]["pooled_v3"]["ece_honest"]["ece"])


if __name__ == "__main__":
    main()
