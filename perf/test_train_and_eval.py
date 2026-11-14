import sys, os
sys.path.insert(0, os.path.abspath("."))
import time
import joblib
import numpy as np
import pandas as pd
import multiprocessing as mp
from collections import defaultdict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from rl.attacks_v2 import (
    ScenarioSpec, generate_scenario_v2, ExtendedAttackReportGeneratorV2,
    TARGET_URLS, TRAIN_SEEDS, HELDOUT_SEEDS
)
from perf.test_clean_extractor import CleanFeatureExtractorV3
from rl.eval_detector_v3 import generate_wide_latency_scenario

FEATURES = [
    "rel_node_latency",
    "rel_node_latency_std",
    "rel_node_latency_p95",
    "rel_node_latency_max",
    "rel_node_sudden_change",
    "rel_peer_latency",
    "rel_peer_latency_max",
    "rel_peer_latency_std",
    "failure_rate",
    "peer_agreement_rate",
    "max_url_disagreement",
    "verdict_flip_frequency",
]

class PlattCalibrator:
    def __init__(self):
        self.lr = LogisticRegression(C=1.0, solver='lbfgs', random_state=42)
    def fit(self, probs, y):
        p_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
        self.lr.fit(logits, y)
        return self
    def predict(self, probs):
        p_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
        return np.clip(self.lr.predict_proba(logits)[:, 1], 0.0, 1.0)

def extract_train_worker(args):
    att, s, params, wide = args
    spec_att = "onoff" if "onoff" in att else att
    spec = ScenarioSpec(
        N=20, epochs=60, attack_type=spec_att,
        malicious_ratio=(0.0 if att in ["honest_only", "flaky"] else 0.20),
        flaky_ratio=(0.30 if att == "flaky" else 0.15),
        attack_params=params, seed=s
    )
    if wide:
        reps, labels = generate_wide_latency_scenario(spec, min_lat=20.0, max_lat=200.0)
    else:
        reps, labels = generate_scenario_v2(spec)

    extractor = CleanFeatureExtractorV3(50)
    rows = []
    for ep in range(1, spec.epochs + 1):
        feats = extractor.extract_epoch_features(reps[ep])
        for nid, l in labels.items():
            is_mal = bool(l["is_malicious"])
            onset = int(l.get("attack_onset_epoch") or 1)
            is_active = (is_mal and ep >= onset)
            y = 0 if is_active else 1
            r = {"seed": s, "attack": att, "node_id": nid, "role": l["role"], "is_active": is_active, "y": y}
            r.update(feats.get(nid, {}))
            rows.append(r)
    return rows

def main():
    print("Extracting training data...")
    train_seeds_list = list(TRAIN_SEEDS)[:20]
    fit_seeds = train_seeds_list[:14]
    val_seeds = train_seeds_list[14:20]

    attacks = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping", "onoff_periodic", "collusion", "onoff_adaptive"]
    tasks = []
    for att in attacks:
        for s in train_seeds_list:
            params = {}
            if att == "subtle_drift": params = {"drift_duration": 40, "wake_epoch": 5}
            elif att == "flapping": params = {"flap_interval": 1}
            elif att == "blatant": params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky": params = {"flaky_dropout": 0.20}
            elif att == "collusion": params = {"lie_fraction": 0.25, "wake_epoch": 5}
            elif att == "onoff_adaptive": params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic": params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}
            wide = (s % 2 == 1)
            tasks.append((att, s, params, wide))

    with mp.Pool(processes=8) as pool:
        res = pool.map(extract_train_worker, tasks)
    df_train = pd.DataFrame([r for sub in res for r in sub])

    df_fit = df_train[df_train["seed"].isin(fit_seeds)]
    df_val = df_train[df_train["seed"].isin(val_seeds)]

    X_fit = np.nan_to_num(df_fit[FEATURES].values)
    y_fit = df_fit["y"].values
    X_val = np.nan_to_num(df_val[FEATURES].values)
    y_val = df_val["y"].values

    clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    clf.fit(X_fit, y_fit)

    cal = PlattCalibrator()
    cal.fit(clf.predict_proba(X_val)[:, 1], y_val)

    print("Model fitted. Evaluating 40 HELDOUT seeds (Standard)...")
    heldout_seeds_list = list(HELDOUT_SEEDS)[:40]

    def eval_heldout(wide=False):
        worst_honest_rate = 0.0
        worst_nid = None
        worst_seed = None
        worst_att = None
        global_honest_flags = []

        for att in attacks:
            for s in heldout_seeds_list:
                spec_att = "onoff" if "onoff" in att else att
                params = {}
                if att == "subtle_drift": params = {"drift_duration": 40, "wake_epoch": 5}
                elif att == "flapping": params = {"flap_interval": 1}
                elif att == "blatant": params = {"lie_type": "mixed", "wake_epoch": 5}
                elif att == "flaky": params = {"flaky_dropout": 0.20}
                elif att == "collusion": params = {"lie_fraction": 0.25, "wake_epoch": 5}
                elif att == "onoff_adaptive": params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
                elif att == "onoff_periodic": params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

                spec = ScenarioSpec(
                    N=20, epochs=60, attack_type=spec_att,
                    malicious_ratio=(0.0 if att in ["honest_only", "flaky"] else 0.20),
                    flaky_ratio=(0.30 if att == "flaky" else 0.15),
                    attack_params=params, seed=s
                )
                if wide:
                    reps, labels = generate_wide_latency_scenario(spec, min_lat=20.0, max_lat=200.0)
                else:
                    reps, labels = generate_scenario_v2(spec)

                ext = CleanFeatureExtractorV3(50)
                h_nodes = [nid for nid, l in labels.items() if l["role"] == "honest"]
                h_flags = {nid: 0 for nid in h_nodes}

                for ep in range(1, 61):
                    f_dict = ext.extract_epoch_features(reps[ep])
                    for nid in h_nodes:
                        x = np.array([[f_dict[nid][c] for c in FEATURES]])
                        p = cal.predict(clf.predict_proba(x)[:, 1])[0]
                        if p < 0.80:
                            h_flags[nid] += 1
                            global_honest_flags.append(1)
                        else:
                            global_honest_flags.append(0)

                for nid, f_count in h_flags.items():
                    rate = f_count / 60.0
                    if rate > worst_honest_rate:
                        worst_honest_rate = rate
                        worst_nid = nid
                        worst_seed = s
                        worst_att = att

        mean_h_flag = np.mean(global_honest_flags)
        return worst_honest_rate, worst_nid, worst_seed, worst_att, mean_h_flag

    w_std, nid_std, s_std, att_std, m_std = eval_heldout(wide=False)
    print(f"Standard (45-95ms): Worst honest node = {nid_std} in seed {s_std} ({att_std}) -> {w_std*100:.2f}%. Mean honest flag = {m_std*100:.2f}%")

    w_wide, nid_wide, s_wide, att_wide, m_wide = eval_heldout(wide=True)
    print(f"Wide (20-200ms): Worst honest node = {nid_wide} in seed {s_wide} ({att_wide}) -> {w_wide*100:.2f}%. Mean honest flag = {m_wide*100:.2f}%")

if __name__ == "__main__":
    main()

