"""
Retrain the Gradient Boosting meta-learner for the ML consensus engine.

Root causes fixed by this script:
  1. meta_backbone.joblib / meta_stack.joblib were saved with scikit-learn 1.8.0.
     sklearn 1.9.0 renamed the internal _loss module → 'No module named _loss'.
     These files are permanently unloadable on the current install.

  2. The engine looks for 'meta_learner.joblib' — that file did not exist.

  3. The ISO backbone was calibrated on a different data scale.
     Fix: apply the RF StandardScaler to ISO inputs before calling
     iso_model.decision_function(), then recalibrate iso_min/iso_max
     on ms-scale data. This makes ISO properly discriminate between
     honest (norm≈0.34) and malicious (norm≈1.0) nodes.

This script:
  1. Loads rf_backbone.joblib and iso_backbone.joblib.
  2. Recalibrates ISO bounds using RF-scaled ms-scale synthetic data.
  3. Updates iso_backbone.joblib with the recalibrated bounds and
     a reference to the RF scaler (use_rf_scaler=True flag).
  4. Generates 6000 synthetic samples and produces correct meta-features:
       (rf_prob_honest, iso_anomaly_norm_recalibrated, 1 - graph_trust)
  5. Trains a GradientBoostingClassifier and saves models/meta_learner.joblib.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from datetime import datetime
import os

# ── 1. Load backbone models ───────────────────────────────────────────────────
models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

rf_art  = joblib.load(os.path.join(models_dir, "rf_backbone.joblib"))
iso_art = joblib.load(os.path.join(models_dir, "iso_backbone.joblib"))

rf_model  = rf_art["model"]
rf_scaler = rf_art["scaler"]
iso_model = iso_art["model"]

print("sklearn version :", sklearn.__version__)
print("RF classes      :", rf_model.classes_)       # 0=honest, 1=malicious
print("RF feature_cols :", rf_art["feature_cols"])
print("ISO behavioral  :", iso_art["behavioral_cols"])

# ── 2. Recalibrate ISO bounds on RF-scaled ms data ───────────────────────────
# The stored iso_min/iso_max were calibrated on a different data distribution.
# Correct approach: scale ms inputs through the RF scaler first, then call ISO.
# RF feature order: avg_latency, latency_var, std_latency, skewness, kurtosis,
#                   p95_latency, max_latency, failure_rate
# ISO feature order (subset): avg_latency, latency_var, std_latency,
#                              p95_latency, max_latency, failure_rate  (indices 0,1,2,5,6,7)

rng    = np.random.default_rng(42)
N_cal  = 4000   # calibration samples

honest_cal = np.column_stack([
    rng.normal(40,  15,  N_cal).clip(5),
    rng.exponential(200, N_cal),
    rng.normal(14,   5,  N_cal).clip(1),
    rng.normal(0.2, 0.4, N_cal),
    rng.normal(0.0, 0.4, N_cal),
    rng.normal(48,  18,  N_cal).clip(5),
    rng.normal(52,  20,  N_cal).clip(5),
    rng.beta(1, 50,  N_cal),
])
malicious_cal = np.column_stack([
    rng.normal(3000, 800,  N_cal).clip(200),
    rng.exponential(500000, N_cal),
    rng.normal(600,  200,  N_cal).clip(50),
    rng.normal(2.0,  0.8,  N_cal),
    rng.normal(3.0,  1.0,  N_cal),
    rng.normal(4000, 500,  N_cal).clip(200),
    rng.normal(8000, 1000, N_cal).clip(500),
    rng.beta(5, 2,   N_cal),
])
X_cal_ms = np.vstack([honest_cal, malicious_cal])

# Scale through RF scaler first
X_cal_scaled = rf_scaler.transform(X_cal_ms)
# Extract ISO columns from the scaled matrix
X_iso_cal    = X_cal_scaled[:, [0, 1, 2, 5, 6, 7]]
iso_cal_scores = -iso_model.decision_function(X_iso_cal)

# Use population 1st/99th percentile as bounds to avoid extreme outlier influence
new_iso_min = float(np.percentile(iso_cal_scores, 1))
new_iso_max = float(np.percentile(iso_cal_scores, 99))

# Quick sanity check on separation
iso_norm_h = np.clip((iso_cal_scores[:N_cal]  - new_iso_min) / (new_iso_max - new_iso_min + 1e-12), 0, 1)
iso_norm_m = np.clip((iso_cal_scores[N_cal:]  - new_iso_min) / (new_iso_max - new_iso_min + 1e-12), 0, 1)
print(f"\nRecalibrated ISO bounds (ms-scale, RF-prescaled):")
print(f"  iso_min = {new_iso_min:.6f},  iso_max = {new_iso_max:.6f}")
print(f"  ISO norm honest   mean: {iso_norm_h.mean():.3f}")
print(f"  ISO norm malicious mean: {iso_norm_m.mean():.3f}")

# ── 3. Patch iso_backbone.joblib with new bounds + use_rf_scaler flag ────────
iso_art_updated = dict(iso_art)
iso_art_updated["iso_min"]      = new_iso_min
iso_art_updated["iso_max"]      = new_iso_max
iso_art_updated["use_rf_scaler"] = True   # flag for ml_consensus_engine
iso_art_updated["rf_scaler_ref"] = rf_scaler   # store reference to RF scaler
iso_art_updated["recalibration_date"] = datetime.now().isoformat()
iso_art_updated["sklearn_version"]    = sklearn.__version__

iso_path = os.path.join(models_dir, "iso_backbone.joblib")
joblib.dump(iso_art_updated, iso_path)
print(f"\nUpdated: {iso_path}  (new iso_min/max + use_rf_scaler flag)")

# ── 4. Generate meta-training data ────────────────────────────────────────────
N_half = 3000   # 3000 honest + 3000 malicious

honest_rf = np.column_stack([
    rng.normal(40,   15,   N_half).clip(5),
    rng.exponential(200,   N_half),
    rng.normal(14,    5,   N_half).clip(1),
    rng.normal(0.2,   0.4, N_half),
    rng.normal(0.0,   0.4, N_half),
    rng.normal(48,   18,   N_half).clip(5),
    rng.normal(52,   20,   N_half).clip(5),
    rng.beta(1, 50,  N_half),
])
malicious_rf = np.column_stack([
    rng.normal(3000, 800,  N_half).clip(200),
    rng.exponential(500000, N_half),
    rng.normal(600,  200,  N_half).clip(50),
    rng.normal(2.0,   0.8, N_half),
    rng.normal(3.0,   1.0, N_half),
    rng.normal(4000, 500,  N_half).clip(200),
    rng.normal(8000, 1000, N_half).clip(500),
    rng.beta(5, 2,   N_half),
])

X_rf_raw = np.vstack([honest_rf, malicious_rf])
y_meta   = np.array([0] * N_half + [1] * N_half)   # 0=honest, 1=malicious

# 4a. RF P(honest) = predict_proba[:,0]  (class 0 = honest in this model)
X_rf_scaled  = rf_scaler.transform(X_rf_raw)
rf_proba_all = rf_model.predict_proba(X_rf_scaled)
rf_probs     = rf_proba_all[:, 0]     # P(honest)

# 4b. ISO norm (RF-scaled inputs, new bounds)
X_iso_raw    = X_rf_scaled[:, [0, 1, 2, 5, 6, 7]]
iso_scores   = -iso_model.decision_function(X_iso_raw)
iso_norms    = np.clip(
    (iso_scores - new_iso_min) / (new_iso_max - new_iso_min + 1e-12), 0.0, 1.0
)

# 4c. Graph trust (synthetic)
graph_trusts  = np.concatenate([
    rng.beta(9, 1, N_half).clip(0.5, 1.0),   # honest: high graph trust
    rng.beta(1, 4, N_half).clip(0.0, 0.6),   # malicious: low graph trust
])
graph_anomaly = 1.0 - graph_trusts            # engine passes 1-graph_trust

X_meta = np.column_stack([rf_probs, iso_norms, graph_anomaly])

print(f"\nMeta-training set: {X_meta.shape[0]} samples, {X_meta.shape[1]} features")
print(f"  RF P(honest) honest   mean : {rf_probs[:N_half].mean():.3f}")
print(f"  RF P(honest) malicious mean: {rf_probs[N_half:].mean():.3f}")
print(f"  ISO norm honest   mean : {iso_norms[:N_half].mean():.3f}")
print(f"  ISO norm malicious mean: {iso_norms[N_half:].mean():.3f}")

# ── 5. Train GradientBoostingClassifier ───────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X_meta, y_meta, test_size=0.2, stratify=y_meta, random_state=42
)

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    min_samples_leaf=10,
    random_state=42,
)
gb.fit(X_tr, y_tr)

y_pred = gb.predict(X_te)
y_prob = gb.predict_proba(X_te)[:, 1]

print("\n── Meta-learner evaluation on hold-out set ──")
print(f"Accuracy : {accuracy_score(y_te, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_te, y_prob):.4f}")
print(classification_report(y_te, y_pred, target_names=["Honest", "Malicious"]))

cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(gb, X_meta, y_meta, cv=cv, scoring="roc_auc")
print(f"5-Fold CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

# ── 6. Save meta_learner.joblib ───────────────────────────────────────────────
out_path = os.path.join(models_dir, "meta_learner.joblib")

artifact = {
    "model":              gb,
    "type":               "gradient_boosting",
    "input_features":     ["rf_prob_honest", "iso_anomaly_norm", "graph_anomaly"],
    "classes":            [0, 1],   # 0=honest, 1=malicious
    "sklearn_version":    sklearn.__version__,
    "training_date":      datetime.now().isoformat(),
    "n_training_samples": len(X_meta),
    "description": (
        "Meta-learner (GradientBoosting) retrained with sklearn "
        + sklearn.__version__
        + ". Input: (rf_prob_honest, iso_anomaly_norm, 1-graph_trust). "
        "ISO inputs must be RF-scaler-preprocessed before calling iso_model. "
        "Output: predict_proba[:,1] = P(malicious)."
    ),
}

joblib.dump(artifact, out_path)
print(f"\nSaved: {out_path}")

# ── 7. Verify round-trip load and predictions ─────────────────────────────────
loaded = joblib.load(out_path)
print("\n── Load verification ──")
print("Keys :", list(loaded.keys()))
print("Model:", type(loaded["model"]).__name__)

# Honest node: high rf_prob_honest, low iso_norm, low graph_anomaly
test_honest    = np.array([[0.72, 0.35, 0.10]])
# Malicious node: low rf_prob_honest, high iso_norm, high graph_anomaly
test_malicious = np.array([[0.10, 0.97, 0.85]])

ph = loaded["model"].predict_proba(test_honest)[0]
pm = loaded["model"].predict_proba(test_malicious)[0]
print(f"Honest    input {test_honest[0]} -> P(honest)={ph[0]:.3f}, P(malicious)={ph[1]:.3f}")
print(f"Malicious input {test_malicious[0]} -> P(honest)={pm[0]:.3f}, P(malicious)={pm[1]:.3f}")

assert ph[0] > ph[1],  "ERROR: honest input should have P(honest) > P(malicious)"
assert pm[1] > pm[0],  "ERROR: malicious input should have P(malicious) > P(honest)"
print("\nAssertion checks PASSED.")
print("Done. models/meta_learner.joblib is ready for the consensus engine.")
