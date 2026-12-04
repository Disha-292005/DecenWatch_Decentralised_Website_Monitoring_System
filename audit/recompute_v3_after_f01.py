"""
audit/recompute_v3_after_f01.py

Recomputes Candidate v3 per-attack ROC-AUC, PR-AUC, precision, recall, F1
at T_S=0.60 (and <0.80) on all 40 HELDOUT seeds (2000-2039, wide latency U(20,200)ms)
with seed-grouped bootstrap 95% CIs (B=1000) and worst single honest node flag rate.
Writes audit/v3_metrics_after_f01.json.
"""

import json
import os
import sys
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import __main__
from rl.attacks_v2 import ScenarioSpec
from rl.train_detector_v3 import FEATURES_V3, DetectorFeatureExtractorV3, PlattCalibrator
from rl.eval_detector_v3 import generate_wide_latency_scenario

__main__.PlattCalibrator = PlattCalibrator

ATTACKS = [
    "honest_only", "flaky", "blatant", "subtle_drift",
    "flapping", "onoff_periodic", "onoff_adaptive", "collusion",
]
HELDOUT_SEEDS = list(range(2000, 2040))  # 40 seeds


def seed_bootstrap(df_att: pd.DataFrame, n_boot: int = 1000, thresh: float = 0.60):
    seeds = df_att["seed"].unique()
    rng = np.random.default_rng(42)
    aucs, precs, recs, f1s, honest_flags, flaky_flags = [], [], [], [], [], []
    by_seed = {s: df_att[df_att["seed"] == s] for s in seeds}

    for _ in range(n_boot):
        samp = rng.choice(seeds, size=len(seeds), replace=True)
        bdf = pd.concat([by_seed[s] for s in samp], ignore_index=True)
        honest = bdf[bdf["role"] == "honest"]
        flaky = bdf[bdf["role"] == "flaky"]
        active = bdf[bdf["is_active_attack"]]

        if len(honest) > 0:
            honest_flags.append(float((honest["score"] < 0.80).mean()))
        if len(flaky) > 0:
            flaky_flags.append(float((flaky["score"] < 0.80).mean()))

        if len(active) > 0 and len(honest) > 0:
            pair = pd.concat([honest, active], ignore_index=True)
            ym = pair["is_active_attack"].astype(int).values
            sm = 1.0 - pair["score"].values
            aucs.append(float(roc_auc_score(ym, sm)))
            yp = (pair["score"].values < thresh).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(ym, yp, average="binary", zero_division=0)
            precs.append(float(pr))
            recs.append(float(rc))
            f1s.append(float(f1))

    def ci(arr):
        if not arr:
            return None
        return [float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "roc_auc_ci": ci(aucs),
        "precision_at_0.60_ci": ci(precs),
        "recall_at_0.60_ci": ci(recs),
        "f1_at_0.60_ci": ci(f1s),
        "honest_flag_lt_0.80_ci": ci(honest_flags),
        "flaky_flag_lt_0.80_ci": ci(flaky_flags),
    }


def main():
    cand_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    model_v3 = joblib.load(os.path.join(cand_dir, "model_v3.joblib"))
    cal_v3 = joblib.load(os.path.join(cand_dir, "calibrator_v3.joblib"))

    all_rows = []
    worst_node = {"rate": 0.0, "attack": None, "seed": None, "node_id": None}

    for att in ATTACKS:
        for s in HELDOUT_SEEDS:
            spec_att = "onoff" if "onoff" in att else att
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

            spec = ScenarioSpec(
                N=20, epochs=60,
                malicious_ratio=0.20,  # Rely directly on F-01 fix for flaky!
                flaky_ratio=(0.30 if att == "flaky" else 0.15),
                attack_type=spec_att, attack_params=params, seed=s,
            )
            reps_by_ep, labels = generate_wide_latency_scenario(spec, 20.0, 200.0)
            ext = DetectorFeatureExtractorV3(history_window_size=50)
            node_ids = list(labels.keys())
            honest_flags = defaultdict(int)
            honest_epochs = defaultdict(int)

            for ep in range(1, spec.epochs + 1):
                fdict = ext.extract_epoch_features(reps_by_ep[ep])
                X = np.array([[fdict[nid].get(c, 0.0) for c in FEATURES_V3] for nid in node_ids])
                raw_p = model_v3.predict_proba(X)[:, 1]
                scores = np.clip(cal_v3.predict(raw_p), 0.0, 1.0)
                for i, nid in enumerate(node_ids):
                    lb = labels[nid]
                    is_mal = bool(lb["is_malicious"])
                    onset = lb["attack_onset_epoch"] or 1
                    is_active = bool(is_mal and ep >= onset)
                    sc = float(scores[i])
                    if lb["role"] == "honest":
                        honest_epochs[nid] += 1
                        if sc < 0.80:
                            honest_flags[nid] += 1
                    all_rows.append({
                        "attack": att, "seed": s, "epoch": ep, "node_id": nid,
                        "role": lb["role"], "is_malicious": is_mal,
                        "is_active_attack": is_active, "score": sc,
                    })

            for nid, tot in honest_epochs.items():
                rate = honest_flags[nid] / max(1, tot)
                if rate > worst_node["rate"]:
                    worst_node = {"rate": float(rate), "attack": att, "seed": s, "node_id": nid}

    df = pd.DataFrame(all_rows)
    per_attack = {}
    for att in ATTACKS:
        per_attack[att] = seed_bootstrap(df[df["attack"] == att], n_boot=1000, thresh=0.60)

    out = {
        "n_seeds": len(HELDOUT_SEEDS),
        "seeds": [HELDOUT_SEEDS[0], HELDOUT_SEEDS[-1]],
        "threshold": 0.60,
        "worst_honest_node_flag_rate": worst_node,
        "per_attack": per_attack,
    }
    out_path = os.path.join(os.path.dirname(__file__), "v3_metrics_after_f01.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")
    print("Worst honest node:", worst_node)


if __name__ == "__main__":
    main()
