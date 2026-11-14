import os, sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from rl.attacks_v2 import TRAIN_SEEDS, HELDOUT_SEEDS, ScenarioSpec, TARGET_URLS
from rl.train_detector_v3 import DetectorFeatureExtractorV3, FEATURES_V3, PlattCalibrator
from rl.eval_detector_v3 import generate_wide_latency_scenario

def build_data(seeds, attacks, wide=True):
    rows = []
    for att in attacks:
        for s in seeds:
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
            spec = ScenarioSpec(
                N=20, epochs=60, attack_type=spec_att,
                malicious_ratio=(0.0 if att in ["honest_only", "flaky"] else 0.20),
                flaky_ratio=(0.30 if att == "flaky" else 0.15),
                attack_params=params, seed=s
            )
            # Use wide latency spanning 20 to 200 ms
            reps, labels = generate_wide_latency_scenario(spec, min_lat=20.0, max_lat=200.0)
            extractor = DetectorFeatureExtractorV3(50)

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
    return pd.DataFrame(rows)

train_seeds = list(TRAIN_SEEDS)[:16]
fit_seeds = train_seeds[:12]
val_seeds = train_seeds[12:]

attacks = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping", "onoff_periodic", "collusion", "onoff_adaptive"]
print(f"Generating training data on {len(train_seeds)} TRAIN seeds with wide latency...")
df = build_data(train_seeds, attacks, wide=True)

df_fit = df[df["seed"].isin(fit_seeds)]
df_val = df[df["seed"].isin(val_seeds)]

X_fit = np.nan_to_num(df_fit[FEATURES_V3].values)
y_fit = df_fit["y"].values
X_val = np.nan_to_num(df_val[FEATURES_V3].values)
y_val = df_val["y"].values

clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
clf.fit(X_fit, y_fit)

cal = PlattCalibrator()
cal.fit(clf.predict_proba(X_val)[:, 1], y_val)

# Test on seed 2036 (subtle_drift) and seed 2000 (honest_only wide)
print("\nTesting on seed 2036 (standard)...")
from rl.attacks_v2 import generate_scenario_v2
spec_2036 = ScenarioSpec(N=20, epochs=60, attack_type='subtle_drift', malicious_ratio=0.20, flaky_ratio=0.15, attack_params={'drift_duration': 40, 'wake_epoch': 5}, seed=2036)
reps_2036, labs_2036 = generate_scenario_v2(spec_2036)
ext = DetectorFeatureExtractorV3(50)
flags = {nid: 0 for nid in labs_2036 if labs_2036[nid]["role"] == "honest"}
for ep in range(1, 61):
    f_dict = ext.extract_epoch_features(reps_2036[ep])
    for nid in flags:
        x_n = np.array([[f_dict[nid][c] for c in FEATURES_V3]])
        p = cal.predict(clf.predict_proba(x_n)[:, 1])[0]
        if p < 0.80:
            flags[nid] += 1
print("Honest flag rates in seed 2036:", {nid: f"{v}/60 ({v/60*100:.1f}%)" for nid, v in flags.items()})

print("\nTesting on seed 2000 (wide latency 20-200ms)...")
spec_2000 = ScenarioSpec(N=20, epochs=60, attack_type='honest_only', malicious_ratio=0.0, flaky_ratio=0.15, seed=2000)
reps_2000, labs_2000 = generate_wide_latency_scenario(spec_2000, 20.0, 200.0)
ext2 = DetectorFeatureExtractorV3(50)
flags2 = {nid: 0 for nid in labs_2000 if labs_2000[nid]["role"] == "honest"}
for ep in range(1, 61):
    f_dict = ext2.extract_epoch_features(reps_2000[ep])
    for nid in flags2:
        x_n = np.array([[f_dict[nid][c] for c in FEATURES_V3]])
        p = cal.predict(clf.predict_proba(x_n)[:, 1])[0]
        if p < 0.80:
            flags2[nid] += 1
print("Honest flag rates in seed 2000 wide:", {nid: f"{v}/60 ({v/60*100:.1f}%)" for nid, v in flags2.items()})

