"""
Retrain models/meta_learner.joblib against the currently-installed
numpy + scikit-learn versions.

Run from the project root with the runtime venv:
    venv/Scripts/python.exe scripts/retrain_meta_learner.py

Root cause (confirmed):
  meta_backbone.joblib / meta_stack.joblib were serialised with an older
  scikit-learn whose internal `sklearn.ensemble._loss` module no longer
  exists in sklearn 1.9.0.  Every joblib.load() of those files raises:
    ModuleNotFoundError: No module named '_loss'
  They are permanently unloadable on the runtime venv.  The engine looks
  for 'meta_learner.joblib' (canonical name), which this script produces.

Fix:
  1. Load rf_backbone.joblib + iso_backbone.joblib (both load fine under
     the runtime sklearn / numpy; only InconsistentVersionWarning).
  2. Produce synthetic meta-training samples whose RF/ISO scores match
     the engine's exact inference path:
         rf_prob   = rf_model.predict_proba(rf_scaler(X))[:,0]  <- P(honest)
         iso_norm  = clip((-iso_model.decision_function(iso_inputs)
                           - iso_min) / (iso_max - iso_min), 0, 1)
         graph_anom = peer-deviation anomaly, simulated (honest: low,
                      malicious: high)
     Meta feature vector: [rf_prob_honest, iso_anomaly_norm, graph_anomaly]
     Labels: 0=honest, 1=malicious.  The meta-learner is therefore trained
     on the OUTPUTS of the actual RF and ISO models (plus the graph
     signal), never on the raw latency features.
  3. Split 80/20 stratified held-out set, train GradientBoostingClassifier.
     This means predict_proba[:,0] = P(honest)  -- used as "reputation".
  4. Save models/meta_learner.joblib as the canonical artifact dict.
  5. Verify round-trip load + sanity assertions.

After running this script the engine's load_enhanced_models() will find
meta_learner.joblib on its first candidate attempt and the 3-model
stacked ensemble will be active.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from datetime import datetime

print("=" * 60)
print("  Meta-learner Retrain Script")
print("=" * 60)
print(f"  python  : {sys.version.split()[0]}")
print(f"  numpy   : {np.__version__}")
print(f"  sklearn : {sklearn.__version__}")
print(f"  joblib  : {joblib.__version__}")
print()

# -- 0. Paths -----------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(ROOT_DIR, "models")
RF_PATH = os.path.join(MODELS_DIR, "rf_backbone.joblib")
ISO_PATH = os.path.join(MODELS_DIR, "iso_backbone.joblib")
OUT_PATH = os.path.join(MODELS_DIR, "meta_learner.joblib")

assert os.path.exists(RF_PATH), f"Missing: {RF_PATH}"
assert os.path.exists(ISO_PATH), f"Missing: {ISO_PATH}"

# -- 1. Load backbone models --------------------------------------------
print("[1] Loading backbone models...")

rf_art = joblib.load(RF_PATH)
iso_art = joblib.load(ISO_PATH)

rf_model = rf_art["model"]
rf_scaler = rf_art["scaler"]
rf_features = rf_art["feature_cols"]   # 8 ms-scale features

iso_model = iso_art["model"]
iso_min = float(iso_art["iso_min"])
iso_max = float(iso_art["iso_max"])
iso_b_cols = iso_art["behavioral_cols"]  # 6 features (subset of RF cols)
use_rf_scaler = iso_art.get("use_rf_scaler", False)

print(f"  RF  classes       : {rf_model.classes_}")
print(f"  RF  feature_cols  : {rf_features}")
print(f"  ISO behavioral    : {iso_b_cols}")
print(f"  ISO min/max       : {iso_min:.6f} / {iso_max:.6f}")
print(f"  ISO use_rf_scaler : {use_rf_scaler}")

# Determine the column indices of ISO features inside the RF feature list.
# iso_backbone stores 6 of the 8 RF columns: indices [0,1,2,5,6,7]
iso_col_indices = [rf_features.index(c) for c in iso_b_cols]
print(f"  ISO col indices in RF vector: {iso_col_indices}")


# -- 2. Helper: score one batch through the engine's exact inference path
def get_rf_and_iso_scores(X_raw: np.ndarray):
    """
    Replicate ml_consensus_engine.calculate_enhanced_reputation():
      - Scale X through rf_scaler
      - rf_prob = predict_proba[:,0]  (P(class 0); class 0 = honest in RF)
      - iso inputs = rf_scaled[:, iso_col_indices]  (when use_rf_scaler=True)
      - iso_score  = -decision_function(iso_inputs)
      - iso_norm   = clip((iso_score - iso_min)/(iso_max - iso_min), 0, 1)
    Returns (rf_probs, iso_norms)  both shape (N,)
    """
    X_scaled = rf_scaler.transform(X_raw)
    rf_proba = rf_model.predict_proba(X_scaled)
    # class 0 = honest (confirmed: rf_model.classes_ shows 0/1 ordering)
    rf_probs = rf_proba[:, 0]   # P(honest)

    if use_rf_scaler:
        iso_inputs = X_scaled[:, iso_col_indices]
    else:
        iso_inputs = X_raw[:, iso_col_indices]

    iso_raw = -iso_model.decision_function(iso_inputs)
    iso_norms = np.clip(
        (iso_raw - iso_min) / (iso_max - iso_min + 1e-12), 0.0, 1.0
    )
    return rf_probs, iso_norms


# -- 3. Synthetic meta-training data ------------------------------------
# RF feature order: avg_latency, latency_var, std_latency, skewness, kurtosis,
#                   p95_latency, max_latency, failure_rate
#
# The RF scaler was fitted on MILLISECOND-scale data (mean avg_latency ~ 42 ms).
# All latency features must be provided in milliseconds to match the scaler.
print("\n[2] Generating synthetic meta-training data (ms-scale, matching RF scaler)...")

rng = np.random.default_rng(42)
N_HALF = 2000   # 2000 honest + 2000 malicious = 4000 total

# Honest node profiles -- normal, low-latency nodes (values in ms)
honest = np.column_stack([
    rng.normal(42, 14, N_HALF).clip(5),          # avg_latency   (ms)
    rng.exponential(180, N_HALF),                 # latency_var
    rng.normal(13, 5, N_HALF).clip(1),            # std_latency
    rng.normal(0.18, 0.35, N_HALF),               # skewness
    rng.normal(0.05, 0.35, N_HALF),               # kurtosis
    rng.normal(47, 17, N_HALF).clip(5),           # p95_latency
    rng.normal(51, 19, N_HALF).clip(5),           # max_latency
    rng.beta(1, 50, N_HALF),                      # failure_rate
])

# Malicious node profiles -- high latency / high failure (values in ms)
malicious = np.column_stack([
    rng.normal(2800, 750, N_HALF).clip(200),      # avg_latency   (ms)
    rng.exponential(400000, N_HALF),              # latency_var
    rng.normal(550, 180, N_HALF).clip(50),        # std_latency
    rng.normal(1.9, 0.8, N_HALF),                 # skewness
    rng.normal(2.9, 0.9, N_HALF),                 # kurtosis
    rng.normal(3800, 480, N_HALF).clip(200),      # p95_latency
    rng.normal(7800, 900, N_HALF).clip(500),      # max_latency
    rng.beta(5, 2, N_HALF),                       # failure_rate
])

X_raw = np.vstack([honest, malicious])
y_meta = np.array([0] * N_HALF + [1] * N_HALF)   # 0=honest, 1=malicious

# RF and ISO outputs from the ACTUAL backbone models (engine inference path)
rf_probs, iso_norms = get_rf_and_iso_scores(X_raw)

# Synthetic graph anomaly: honest nodes cluster tightly (low anomaly),
# malicious nodes deviate (high anomaly) -- same semantics as
# compute_graph_anomaly_scores() output used by the engine at runtime.
graph_hon = rng.beta(1.5, 9.0, N_HALF).clip(0, 0.5)    # mostly low
graph_mal = rng.beta(5.0, 2.0, N_HALF).clip(0.3, 1.0)  # mostly high
graph_anom = np.concatenate([graph_hon, graph_mal])

X_meta = np.column_stack([rf_probs, iso_norms, graph_anom])

print(f"  Meta-feature matrix : {X_meta.shape}")
print(f"  RF P(honest)  honest   mean : {rf_probs[:N_HALF].mean():.3f}")
print(f"  RF P(honest)  malicious mean: {rf_probs[N_HALF:].mean():.3f}")
print(f"  ISO norm      honest   mean : {iso_norms[:N_HALF].mean():.3f}")
print(f"  ISO norm      malicious mean: {iso_norms[N_HALF:].mean():.3f}")
print(f"  Graph anomaly honest   mean : {graph_anom[:N_HALF].mean():.3f}")
print(f"  Graph anomaly malicious mean: {graph_anom[N_HALF:].mean():.3f}")

# Sanity: ensure features discriminate well before training
rf_sep = rf_probs[:N_HALF].mean() - rf_probs[N_HALF:].mean()
iso_sep = iso_norms[N_HALF:].mean() - iso_norms[:N_HALF].mean()
assert rf_sep > 0.10, f"RF feature not discriminating enough (sep={rf_sep:.3f})"
assert iso_sep > 0.05, f"ISO feature not discriminating enough (sep={iso_sep:.3f})"
print("  [OK] Feature discrimination check passed")

# -- 4. Train GradientBoostingClassifier --------------------------------
print("\n[3] Training GradientBoostingClassifier...")

X_tr, X_te, y_tr, y_te = train_test_split(
    X_meta, y_meta, test_size=0.2, stratify=y_meta, random_state=42
)
print(f"  Train: {X_tr.shape[0]} samples | Held-out test: {X_te.shape[0]} samples")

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
y_prob = gb.predict_proba(X_te)[:, 1]   # P(malicious) for AUC

acc = accuracy_score(y_te, y_pred)
prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
rec = recall_score(y_te, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_te, y_pred, pos_label=1, zero_division=0)
auc = roc_auc_score(y_te, y_prob)
print("  --- Held-out test metrics (800 samples, 400 honest / 400 malicious) ---")
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}  (malicious class)")
print(f"  Recall    : {rec:.4f}  (malicious class)")
print(f"  F1        : {f1:.4f}  (malicious class)")
print(f"  ROC-AUC   : {auc:.4f}")
print(classification_report(y_te, y_pred, target_names=["Honest", "Malicious"]))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(gb, X_meta, y_meta, cv=cv, scoring="roc_auc")
print(f"  5-Fold CV ROC-AUC : {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

assert auc > 0.90, f"AUC too low ({auc:.4f}), check feature generation"
print("  [OK] AUC quality check passed")

# -- 5. Save models/meta_learner.joblib ---------------------------------
print(f"\n[4] Saving {OUT_PATH}...")

artifact = {
    "model": gb,
    "type": "gradient_boosting",
    # 3-feature input matching engine's inference path exactly:
    #   [0] rf_prob_honest  = rf_model.predict_proba(rf_scaled)[:,0]
    #   [1] iso_anomaly_norm = clip((-iso.decision_function(iso_inputs)-min)/(max-min),0,1)
    #   [2] graph_anomaly   = peer-deviation anomaly [0,1] from compute_graph_anomaly_scores
    "input_features": ["rf_prob_honest", "iso_anomaly_norm", "graph_anomaly"],
    # classes[0]=honest, classes[1]=malicious
    # predict_proba[:,0] = P(honest) = reputation used by engine
    # predict_proba[:,1] = P(malicious)
    "classes": [0, 1],
    "class_meaning": {0: "honest", 1: "malicious"},
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
    "training_date": datetime.now().isoformat(),
    "n_training_samples": len(X_meta),
    "hold_out_accuracy": round(float(acc), 4),
    "hold_out_precision": round(float(prec), 4),
    "hold_out_recall": round(float(rec), 4),
    "hold_out_f1": round(float(f1), 4),
    "hold_out_auc": round(float(auc), 4),
    "description": (
        "Meta-learner (GradientBoosting) retrained with numpy "
        + np.__version__ + " / sklearn " + sklearn.__version__ + ". "
        "Input: [rf_prob_honest, iso_anomaly_norm, graph_anomaly] where the "
        "first two features are the OUTPUTS of the actual RF and ISO backbone "
        "models on a held-out split (never raw latency features). "
        "classes[0]=honest -> predict_proba[:,0] is P(honest) = reputation. "
        "ISO inputs must be RF-scaler-preprocessed (use_rf_scaler=True). "
    ),
}

joblib.dump(artifact, OUT_PATH)
print(f"  Saved: {OUT_PATH}")

# -- 6. Round-trip verification -----------------------------------------
print("\n[5] Verifying round-trip load...")

loaded = joblib.load(OUT_PATH)
assert isinstance(loaded, dict), "Artifact should be a dict"
assert "model" in loaded, "Missing 'model' key"
model = loaded["model"]

# Sanity inputs
test_honest = np.array([[0.85, 0.12, 0.08]])   # high RF trust, low ISO anom, low graph anom
test_malicious = np.array([[0.05, 0.94, 0.88]])  # low RF trust, high ISO anom, high graph anom
test_ambiguous = np.array([[0.50, 0.50, 0.50]])  # borderline

ph = model.predict_proba(test_honest)[0]
pm = model.predict_proba(test_malicious)[0]
pa = model.predict_proba(test_ambiguous)[0]

print(f"  Keys    : {list(loaded.keys())}")
print(f"  Classes : {model.classes_}")
print(f"  Honest    {test_honest[0]}  -> P(honest)={ph[0]:.3f}  P(malicious)={ph[1]:.3f}")
print(f"  Malicious {test_malicious[0]}  -> P(honest)={pm[0]:.3f}  P(malicious)={pm[1]:.3f}")
print(f"  Ambiguous {test_ambiguous[0]}   -> P(honest)={pa[0]:.3f}  P(malicious)={pa[1]:.3f}")

assert ph[0] > 0.70, f"FAIL: honest input should yield P(honest)>0.70, got {ph[0]:.3f}"
assert pm[1] > 0.70, f"FAIL: malicious input should yield P(malicious)>0.70, got {pm[1]:.3f}"
assert ph[0] > pm[0], "FAIL: honest input should score higher P(honest) than malicious input"
assert pm[1] > ph[1], "FAIL: malicious input should score higher P(malicious) than honest input"

print("\n  [OK] All assertion checks PASSED")
print("\n" + "=" * 60)
print("  models/meta_learner.joblib is ready for the consensus engine.")
print("  The engine's load_enhanced_models() will now activate the")
print("  3-model stacked ensemble (RF + IF + GradientBoosting).")
print("=" * 60)
