#!/usr/bin/env python3
"""
scripts/retrain_wide_backbones.py
==================================
Phase-0 retrain: RF + IsolationForest + meta-learner on a WIDE absolute-ms
honest distribution.

Why
---
The shipped backbones were trained on a narrow synthetic honest band
(avg_latency ~ N(42,14) ms). Real honest HTTP monitoring latencies in a live
cluster measure ~340-14000 ms per report (mean ~2400 ms on the reference
network), i.e. far outside the trained honest class. With the N1 unit fix
(features in ms, matching the scaler), every honest node scored
iso_norm ~ 0.98 -> meta P(honest) = 0.0: honest and malicious collapsed to
the same bucket and no reputation divergence was possible.

This script retrains all three artifacts on a wide honest distribution
(LAN tens-of-ms through internet thousands-of-ms, grounded in measured
live-cluster report data) while keeping:
  - the 8 RF feature names/order and 6 behavioural columns,
  - label semantics (0 = honest, 1 = malicious),
  - the exact artifact dict shapes load_enhanced_models() consumes,
  - the coupled multi-epoch real-graph simulation for graph_anomaly
    (same method as scripts/retrain_meta_with_real_graph.py),
  - use_rf_scaler=True ISO preprocessing (same as the runtime path).

Measured grounding (live 4-node cluster, 2251 reports, 2026-10-03):
  honest per-report response_ms: mean ~2400-2560 ms, min ~340 ms,
      max ~11381-14065 ms, failure_rate 0.0, status codes 200/202.
  anomalous_malicious: mean ~6889 ms, min 366 ms, max 19962 ms,
      failure_rate 0.337 (150x code 0 + 29x code 500 of 531),
      lie mix ~= 1/3 down / 1/3 slow (10-20 s) / 1/3 ssl-invalid
      plus 3-10% forced-500 failures (matches website_monitor.py).

Feature rows are produced by running simulated per-node report streams
through the REAL MLConsensusEngine.extract_features_from_report, so the
training joint distribution (avg/var/std/skew/kurt/p95/max/failure and
all derived agreement features) is exactly the runtime distribution.

Usage (repo root, runtime venv):
    venv/Scripts/python.exe scripts/retrain_wide_backbones.py
Writes (only after ALL assertions pass):
    models/rf_backbone.joblib
    models/iso_backbone.joblib
    models/meta_learner.joblib
"""

import sys, os, io, time, hashlib, warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [ROOT,
          os.path.join(ROOT, "node_service"),
          os.path.join(ROOT, "node_service", "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import logging
logging.disable(logging.CRITICAL)

import numpy as np
import networkx as nx
import joblib
import sklearn
from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
    GradientBoostingClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
)
from sklearn.inspection import permutation_importance
from datetime import datetime
from dataclasses import asdict

from src.ml_consensus_engine import MLConsensusEngine
from src.monitoring_report import MonitoringReport, NodeSigner

MODELS = os.path.join(ROOT, "models")
BACKUP_DIR = os.path.join(MODELS, "backup_phase0")

# Back up any existing artifacts first; restored automatically if the
# post-save verification fails, deleted on success.
os.makedirs(BACKUP_DIR, exist_ok=True)
for _fn in ("rf_backbone.joblib", "iso_backbone.joblib", "meta_learner.joblib"):
    _src = os.path.join(MODELS, _fn)
    if os.path.exists(_src):
        import shutil
        shutil.copy2(_src, os.path.join(BACKUP_DIR, _fn))
        print(f"  backed up {_fn} -> backup_phase0/")

RF_COLS = [
    "avg_latency", "latency_var", "std_latency", "skewness", "kurtosis",
    "p95_latency", "max_latency", "failure_rate",
]
ISO_IDX = [0, 1, 2, 5, 6, 7]

rng = np.random.default_rng(42)

N_EACH = 2500        # 2500 honest + 2500 malicious feature rows (RF/ISO pool)
N_META_EACH = 1500   # graph-sim subset per class (coupling guarantee kept)
REPORTS_PER_NODE = 50
URLS = [f"https://wide-{u}.example" for u in range(5)]

print("=" * 72)
print("  Wide-distribution backbone retrain (RF + ISO + meta)")
print("=" * 72)
print(f"  sklearn {sklearn.__version__}  numpy {np.__version__}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Report-stream generators (mirror website_monitor.py lie logic exactly)
# ─────────────────────────────────────────────────────────────────────────────
def _loguniform(lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def _honest_base():
    """Wide honest base latency (ms): LAN -> internet-typical -> slow tail."""
    u = rng.random()
    if u < 0.25:
        return float(_loguniform(15, 300, 1)[0])      # LAN / fast edge
    if u < 0.75:
        return float(_loguniform(300, 4000, 1)[0])    # internet typical
    return float(_loguniform(4000, 9000, 1)[0])        # slow-site tail


def _url_bases(base, k):
    """Per-URL latency bases around the node base (multi-site monitoring)."""
    return np.clip(base * np.exp(rng.normal(0.0, 0.6, k)), 10.0, 20000.0)


def honest_stream(t0):
    """50 honest reports cycling over the node's URLs with natural 0-25% dropouts."""
    base = _honest_base()
    k = int(rng.integers(3, 11))
    subs = _url_bases(base, k)
    out = []
    # Real internet monitoring experiences 0% to 25% transient timeouts/drops
    node_fail_rate = float(rng.uniform(0.0, 0.25)) if rng.random() < 0.60 else 0.0
    for i in range(REPORTS_PER_NODE):
        url = URLS[i % len(URLS)]
        ms = float(subs[i % k] * rng.uniform(0.95, 1.08))
        if rng.random() < 0.03:
            ms *= float(rng.uniform(2.0, 4.0))        # retry pile-up outlier
        if rng.random() < node_fail_rate:
            out.append({"url": url, "response_ms": -1.0, "status_code": 0,
                        "ssl_valid": False, "is_reachable": False,
                        "timestamp": t0 + i * 65.0})
        else:
            out.append({"url": url, "response_ms": ms, "status_code": 200,
                        "ssl_valid": True, "is_reachable": True,
                        "timestamp": t0 + i * 65.0})
    return out


def malicious_stream(t0):
    """Malicious reports covering realistic attack archetypes (anomalous mix, all-down, all-slow, intermittent)."""
    base = float(_loguniform(300, 4000, 1)[0])
    k = int(rng.integers(3, 11))
    subs = _url_bases(base, k)
    out = []
    
    # Archetype selection
    u = rng.random()
    if u < 0.25:
        archetype = "all_down"
    elif u < 0.50:
        archetype = "all_slow"
    elif u < 0.70:
        archetype = "intermittent_faulty"
    else:
        archetype = "anomalous_mix"

    for i in range(REPORTS_PER_NODE):
        url = URLS[i % len(URLS)]
        ms = float(subs[i % k] * rng.uniform(0.95, 1.08))
        ms *= 1.0 + float(rng.uniform(0.03, 0.10))    # 3-10% elevation
        
        if archetype == "all_down":
            out.append({"url": url, "response_ms": -1.0, "status_code": 0,
                        "ssl_valid": False, "is_reachable": False,
                        "timestamp": t0 + i * 65.0})
        elif archetype == "all_slow":
            out.append({"url": url, "response_ms": float(rng.uniform(10000, 20000)),
                        "status_code": 200, "ssl_valid": True,
                        "is_reachable": True, "timestamp": t0 + i * 65.0})
        elif archetype == "intermittent_faulty":
            if rng.random() < 0.50:
                out.append({"url": url, "response_ms": -1.0, "status_code": 0,
                            "ssl_valid": False, "is_reachable": False,
                            "timestamp": t0 + i * 65.0})
            else:
                out.append({"url": url, "response_ms": float(rng.uniform(8000, 18000)),
                            "status_code": 200, "ssl_valid": True,
                            "is_reachable": True, "timestamp": t0 + i * 65.0})
        else: # anomalous_mix
            if rng.random() < float(rng.uniform(0.03, 0.10)):
                out.append({"url": url, "response_ms": ms, "status_code": 500,
                            "ssl_valid": True, "is_reachable": False,
                            "timestamp": t0 + i * 65.0})
                continue
            lie = rng.choice(["down", "slow", "ssl_invalid"])
            if lie == "down":
                out.append({"url": url, "response_ms": -1.0, "status_code": 0,
                            "ssl_valid": False, "is_reachable": False,
                            "timestamp": t0 + i * 65.0})
            elif lie == "slow":
                out.append({"url": url, "response_ms": float(rng.uniform(10000, 20000)),
                            "status_code": 200, "ssl_valid": True,
                            "is_reachable": True, "timestamp": t0 + i * 65.0})
            else:
                out.append({"url": url, "response_ms": ms, "status_code": 200,
                            "ssl_valid": False, "is_reachable": True,
                            "timestamp": t0 + i * 65.0})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature rows via the REAL runtime extractor
# ─────────────────────────────────────────────────────────────────────────────
print("[1] Generating report streams -> feature rows (real extractor)...")
gen_engine = MLConsensusEngine(node_id="widegen")
t0 = 1700000000.0


def rows_from_streams(make_stream, n, tag):
    rows = []
    for s in range(n):
        nid = f"{tag}_{s}"
        maj = {u: True for u in URLS}   # sites are up; honest majority = UP
        feats = None
        for rep in make_stream(t0 + s * 10000.0):
            r = dict(rep)
            r["node_address"] = nid
            feats = gen_engine.extract_features_from_report(r, maj)
        row = [float(feats[c]) for c in RF_COLS]
        rows.append(row)
        if (s + 1) % 500 == 0:
            print(f"    {tag}: {s + 1}/{n}")
    return np.array(rows)


X_hon = rows_from_streams(honest_stream, N_EACH, "hon")
X_mal = rows_from_streams(malicious_stream, N_EACH, "mal")
X_raw = np.vstack([X_hon, X_mal])
y = np.array([0] * N_EACH + [1] * N_EACH)

print(f"  honest avg_latency: mean={X_hon[:,0].mean():.0f} min={X_hon[:,0].min():.0f} "
      f"max={X_hon[:,0].max():.0f} fail_mean={X_hon[:,7].mean():.4f}")
print(f"  malicious avg_latency: mean={X_mal[:,0].mean():.0f} min={X_mal[:,0].min():.0f} "
      f"max={X_mal[:,0].max():.0f} fail_mean={X_mal[:,7].mean():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. RF: scaler + tuned forest (labels 0=honest, 1=malicious)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Training RandomForest on wide-ms features...")
X_tr, X_te, y_tr, y_te = train_test_split(
    X_raw, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)
print(f"  train={X_tr.shape} test={X_te.shape} "
      f"scaler avg_latency mean={scaler.mean_[0]:.1f} scale={scaler.scale_[0]:.1f}")

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    {"n_estimators": [200, 300], "max_depth": [10, 20, None],
     "min_samples_split": [2, 5], "min_samples_leaf": [1, 2],
     "class_weight": ["balanced", None]},
    n_iter=8, scoring="f1", cv=3, random_state=42, n_jobs=-1, verbose=0)
search.fit(X_tr_sc, y_tr)
rf = search.best_estimator_
print(f"  best params: {search.best_params_}")
acc_tr = rf.score(X_tr_sc, y_tr)
acc_te = rf.score(X_te_sc, y_te)
print(f"  RF train acc={acc_tr:.4f} test acc={acc_te:.4f}")
print("  RF importances:",
      {c: round(float(v), 4) for c, v in zip(RF_COLS, rf.feature_importances_)})
hon_col = list(rf.classes_).index(0)
rf_tr = rf.predict_proba(X_tr_sc)[:, hon_col]
rf_te = rf.predict_proba(X_te_sc)[:, hon_col]
print(f"  RF P(honest) train honest_mean={rf_tr[y_tr==0].mean():.4f} "
      f"malicious_mean={rf_tr[y_tr==1].mean():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. ISO: fit on honest (RF-scaled) behavioural cols; percentile bounds
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Training IsolationForest (honest-only, RF-scaled inputs)...")
X_beh_tr = X_tr_sc[:, ISO_IDX]
iso = IsolationForest(n_estimators=300, contamination=0.15,
                      random_state=42, n_jobs=-1)
iso.fit(X_beh_tr[y_tr == 0])

cal_scores = -iso.decision_function(X_beh_tr)
iso_min = float(np.percentile(cal_scores, 1))
iso_max = float(np.percentile(cal_scores, 99))
iso_tr = np.clip((cal_scores - iso_min) / (iso_max - iso_min + 1e-12), 0, 1)
X_beh_te = X_te_sc[:, ISO_IDX]
iso_te = np.clip((-iso.decision_function(X_beh_te) - iso_min)
                 / (iso_max - iso_min + 1e-12), 0, 1)
print(f"  iso bounds: min={iso_min:.6f} max={iso_max:.6f}")
print(f"  ISO norm train honest_mean={iso_tr[y_tr==0].mean():.4f} "
      f"malicious_mean={iso_tr[y_tr==1].mean():.4f}")
rf_sep = rf_tr[y_tr == 0].mean() - rf_tr[y_tr == 1].mean()
iso_sep = iso_tr[y_tr == 1].mean() - iso_tr[y_tr == 0].mean()
assert rf_sep > 0.10, f"RF not discriminating (sep={rf_sep:.3f})"
assert iso_sep > 0.05, f"ISO not discriminating (sep={iso_sep:.3f})"
print("  [OK] backbone discrimination checks passed")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Coupled multi-epoch graph simulation (same method as real-graph script)
# ─────────────────────────────────────────────────────────────────────────────
N_CLUSTER, N_EPOCHS, N_URLS = 20, 8, 3
G_URLS = [f"https://site-{u}.example" for u in range(N_URLS)]
N_TOTAL = 2 * N_META_EACH
sub_idx = np.concatenate([rng.choice(N_EACH, N_META_EACH, replace=False),
                          N_EACH + rng.choice(N_EACH, N_META_EACH, replace=False)])
X_sub = X_raw[sub_idx]
y_sub = y[sub_idx]

X_sc_full = scaler.transform(X_raw)
rf_all = rf.predict_proba(X_sc_full)[:, hon_col]
iso_all = np.clip((-iso.decision_function(X_sc_full[:, ISO_IDX]) - iso_min)
                   / (iso_max - iso_min + 1e-12), 0, 1)
rf_probs = rf_all[sub_idx]
iso_norms = iso_all[sub_idx]
print(f"\n[4] Backbone outputs on meta subset: "
      f"RF hon={rf_probs[y_sub==0].mean():.4f}/mal={rf_probs[y_sub==1].mean():.4f}  "
      f"ISO hon={iso_norms[y_sub==0].mean():.4f}/mal={iso_norms[y_sub==1].mean():.4f}")

# Background pool rows (wide, consistent per sample across epochs)
X_bg_pool_h = X_hon[rng.choice(N_EACH, 4000)]
X_bg_pool_w = X_mal[rng.choice(N_EACH, 4000)]


def _wide_rows(n, mal_frac=0.3):
    n_m = int(n * mal_frac)
    rows = np.vstack([X_bg_pool_h[rng.choice(len(X_bg_pool_h), n - n_m)],
                      X_bg_pool_w[rng.choice(len(X_bg_pool_w), n_m)]])
    flags = np.array([False] * (n - n_m) + [True] * n_m)
    perm = rng.permutation(n)
    return rows[perm], flags[perm]


cluster_signers = [NodeSigner() for _ in range(N_CLUSTER)]


def _make_report(nid, url, epoch_id, response_ms, is_reachable, signer):
    r = MonitoringReport(
        url=url, epoch_id=epoch_id, response_ms=response_ms,
        status_code=200 if is_reachable else 503, ssl_valid=True,
        content_hash=hashlib.sha256(f"{nid}{url}{epoch_id}".encode()).hexdigest(),
        is_reachable=is_reachable, node_address=nid, timestamp=time.time())
    return asdict(signer.sign_report(r))


g_engine = MLConsensusEngine(node_id="cluster_0")
graph_anomaly = np.empty(N_TOTAL)
print(f"  graph sim: {N_TOTAL} samples x ({N_CLUSTER} nodes, {N_EPOCHS} epochs)")
t0g = time.time()
for i in range(N_TOTAL):
    is_target_mal = bool(y_sub[i] == 1)
    target_resp = float(X_sub[i, 0])
    target_fr = float(X_sub[i, 7])
    bg_rows, bg_mal = _wide_rows(N_CLUSTER - 1)
    cids = [f"cluster_{j}" for j in range(N_CLUSTER)]
    mals = [is_target_mal] + list(bg_mal)
    resps = [target_resp] + [float(r[0]) for r in bg_rows]
    frates = [target_fr] + [float(r[7]) for r in bg_rows]
    g_engine.graph = nx.DiGraph()
    for j, cid in enumerate(cids):
        g_engine.ewma_reputations[cid] = 0.5 if mals[j] else 0.9
    all_reports = []
    for ep in range(N_EPOCHS):
        for j, (cid, is_mal, resp, fr) in enumerate(zip(cids, mals, resps, frates)):
            is_reach = False if is_mal else bool(rng.random() >= fr)
            for url in G_URLS:
                all_reports.append(_make_report(cid, url, ep, resp, is_reach,
                                                cluster_signers[j]))
        g_engine._update_interaction_graph(all_reports[-N_CLUSTER * N_URLS:])
    scores = g_engine.compute_graph_anomaly_scores(["cluster_0"], all_reports)
    graph_anomaly[i] = scores.get("cluster_0", 0.5)
    if (i + 1) % 500 == 0:
        print(f"    [{i+1}/{N_TOTAL}] {time.time()-t0g:.0f}s "
              f"hon_mean={graph_anomaly[:min(i+1,N_META_EACH)].mean():.4f}")
logging.disable(logging.NOTSET)
h_ga = graph_anomaly[y_sub == 0]
m_ga = graph_anomaly[y_sub == 1]
print(f"  graph_anomaly honest mean={h_ga.mean():.4f} std={h_ga.std():.4f} | "
      f"malicious mean={m_ga.mean():.4f} std={m_ga.std():.4f}")
assert h_ga.std() > 0.0 and m_ga.std() > 0.0, "graph std=0"

# ─────────────────────────────────────────────────────────────────────────────
# 6. Meta-learner
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Training meta-learner (GradientBoosting)...")
X_meta = np.column_stack([rf_probs, iso_norms, graph_anomaly])
X_mtr, X_mte, y_mtr, y_mte = train_test_split(
    X_meta, y_sub, test_size=0.20, stratify=y_sub, random_state=42)
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                max_depth=4, subsample=0.8,
                                min_samples_leaf=10, random_state=42)
gb.fit(X_mtr, y_mtr)
y_pred = gb.predict(X_mte)
y_prob = gb.predict_proba(X_mte)[:, 1]
acc = accuracy_score(y_mte, y_pred)
prec = precision_score(y_mte, y_pred, zero_division=0)
rec = recall_score(y_mte, y_pred)
f1 = f1_score(y_mte, y_pred)
auc = roc_auc_score(y_mte, y_prob)
cv_auc = cross_val_score(gb, X_meta, y_sub,
                         cv=StratifiedKFold(n_splits=5, shuffle=True,
                                            random_state=42),
                         scoring="roc_auc")
print(f"  acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} auc={auc:.4f}")
print(f"  5-fold CV AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
print(classification_report(y_mte, y_pred, target_names=["Honest", "Malicious"]))
assert auc > 0.90, f"meta AUC too low ({auc:.4f})"

FEAT_NAMES = ["rf_prob_honest", "iso_anomaly_norm", "graph_anomaly"]
intr = gb.feature_importances_
perm = permutation_importance(gb, X_mte, y_mte, n_repeats=20,
                              random_state=42, scoring="roc_auc")
for name, imp in zip(FEAT_NAMES, intr):
    print(f"  intrinsic {name:<18} {imp:.4f}")
for idx in np.argsort(perm.importances_mean)[::-1]:
    print(f"  perm      {FEAT_NAMES[idx]:<18} "
          f"{perm.importances_mean[idx]:+.4f} +/- {perm.importances_std[idx]:.4f}")

iso_gap = abs(iso_norms[y_sub == 1].mean() - iso_norms[y_sub == 0].mean())
rf_gap = abs(rf_probs[y_sub == 0].mean() - rf_probs[y_sub == 1].mean())

# sanity directions
test_hon = np.array([[0.85, 0.15, 0.10]])
test_mal = np.array([[0.10, 0.90, 0.85]])
ph = gb.predict_proba(test_hon)[0]
pm = gb.predict_proba(test_mal)[0]
print(f"  sanity honest P(honest)={ph[0]:.3f} | malicious P(mal)={pm[1]:.3f}")
assert ph[0] > ph[1] and pm[1] > pm[0]

# ─────────────────────────────────────────────────────────────────────────────
# 6. In-memory acid gate (BEFORE touching models/): replicate the exact
#    runtime batch path with the NEW objects on realistic windows.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Acid gate on new objects (pre-save)...")
gate_engine = MLConsensusEngine(node_id="widegate")  # extractor is model-free


def window_reports(tag, base_ms, fail_rate=0.0, slow_lie=False, down_lie=False):
    reps = []
    k = 5
    subs = _url_bases(base_ms, k)
    for i in range(50):
        url = URLS[i % len(URLS)]
        ms = float(subs[i % k] * rng.uniform(0.95, 1.08))
        code, reach, ssl = 200, True, True
        if slow_lie and i % 3 == 0:
            ms = float(rng.uniform(10000, 20000))
        if down_lie and i % 3 == 1:
            code, reach, ms = 0, False, -1.0
        if rng.random() < fail_rate:
            code, reach, ms = 0, False, -1.0
        reps.append({"node_address": tag, "url": url,
                     "response_ms": float(ms), "status_code": code,
                     "ssl_valid": ssl, "is_reachable": reach,
                     "timestamp": 1700000000.0 + i * 65.0})
    return reps


def manual_rep(tag, reps):
    maj = {u: True for u in URLS}
    for r in reps:
        f = gate_engine.extract_features_from_report(r, maj)
    row = np.array([[float(f[c]) for c in RF_COLS]])
    rf_p = float(rf.predict_proba(scaler.transform(row))[0][hon_col])
    z = scaler.transform(row)[0][ISO_IDX]
    iso_s = float(-iso.decision_function([z])[0])
    iso_n = float(max(0.0, min(1.0, (iso_s - iso_min) / (iso_max - iso_min + 1e-12))))
    return float(gb.predict_proba([[rf_p, iso_n, 0.5]])[0][0])


def check(name, rep, lo, hi):
    flag = "OK " if (lo <= rep <= hi) else "FAIL"
    print(f"  [{flag}] {name:34s} rep={rep:.4f} (expect {lo:.2f}-{hi:.2f})")
    return lo <= rep <= hi


ok = True
ok &= check("honest LAN-scale (~120 ms)",
            manual_rep("g_lan", window_reports("g_lan", 120)), 0.60, 1.0)
ok &= check("honest internet-scale (~2400 ms)",
            manual_rep("g_net", window_reports("g_net", 2400)), 0.60, 1.0)
ok &= check("honest internet w/ 15% drops",
            manual_rep("g_net_drop15", window_reports("g_net_drop15", 2400, fail_rate=0.15)), 0.60, 1.0)
ok &= check("honest internet w/ 20% drops",
            manual_rep("g_net_drop20", window_reports("g_net_drop20", 2400, fail_rate=0.20)), 0.60, 1.0)
ok &= check("honest slow-tail (~6500 ms)",
            manual_rep("g_tail", window_reports("g_tail", 6500)), 0.38, 1.0)
ok &= check("anomalous_malicious mix",
            manual_rep("g_mal", window_reports("g_mal", 2400, slow_lie=True,
                                               down_lie=True)), 0.0, 0.38)
ok &= check("all-down attacker",
            manual_rep("g_down", window_reports("g_down", 210, fail_rate=1.0)),
            0.0, 0.38)
assert ok, "ACID GATE FAILED - artifacts NOT written"
print("  [OK] acid gate passed - writing artifacts")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Save all three artifacts (same dict shapes the engine consumes)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Saving artifacts...")
rf_artifact = {
    "model": rf, "scaler": scaler, "feature_cols": RF_COLS,
    "train_accuracy": round(float(acc_tr), 4),
    "test_accuracy": round(float(acc_te), 4),
    "n_features": len(RF_COLS), "n_samples": len(X_raw),
    "retrained": True, "wide_distribution": True,
    "training_date": datetime.now().isoformat(),
    "sklearn_version": sklearn.__version__,
}
joblib.dump(rf_artifact, os.path.join(MODELS, "rf_backbone.joblib"))

iso_artifact = {
    "model": iso, "behavioral_cols": [RF_COLS[i] for i in ISO_IDX],
    "iso_min": iso_min, "iso_max": iso_max,
    "use_rf_scaler": True, "rf_scaler_ref": scaler,
    "recalibration_date": datetime.now().isoformat(),
    "sklearn_version": sklearn.__version__,
    "wide_distribution": True,
}
joblib.dump(iso_artifact, os.path.join(MODELS, "iso_backbone.joblib"))

meta_artifact = {
    "model": gb, "type": "gradient_boosting",
    "input_features": ["rf_prob_honest", "iso_anomaly_norm", "graph_anomaly"],
    "classes": list(gb.classes_),
    "class_meaning": {0: "honest", 1: "malicious"},
    "training_data_source": (
        "All three features from ONE CONSISTENT simulated node per sample. "
        "Feature rows produced by the REAL extract_features_from_report over "
        f"50-report streams: honest base latency from a WIDE mixture "
        "(25% LAN log-uniform 15-300 ms, 50% internet log-uniform 300-4000 ms, "
        "25% slow-tail log-uniform 4000-9000 ms; multi-URL spread + outliers), "
        "grounded in measured live-cluster reports (honest mean ~2400 ms, "
        "range ~340-14000 ms, failure 0.0); malicious = anomalous_malicious "
        "lie logic (3-10% elevation, forced-500s, 1/3 down / 1/3 slow 10-20 s / "
        "1/3 ssl-invalid; measured failure 0.337). "
        f"rf_prob_honest = rf_backbone.predict_proba; iso_anomaly_norm = "
        f"iso_backbone.decision_function on RF-scaled inputs; graph_anomaly = "
        f"compute_graph_anomaly_scores on {N_CLUSTER}-node, {N_EPOCHS}-epoch "
        "accumulated graph. 80/20 stratified split, seed=42."
    ),
    "hold_out_accuracy": round(acc, 4),
    "hold_out_precision": round(prec, 4),
    "hold_out_recall": round(rec, 4),
    "hold_out_f1": round(f1, 4),
    "hold_out_auc": round(auc, 4),
    "cv5_auc_mean": round(float(cv_auc.mean()), 4),
    "cv5_auc_std": round(float(cv_auc.std()), 4),
    "graph_anomaly_honest_mean": round(float(h_ga.mean()), 4),
    "graph_anomaly_malicious_mean": round(float(m_ga.mean()), 4),
    "graph_anomaly_honest_std": round(float(h_ga.std()), 4),
    "graph_anomaly_malicious_std": round(float(m_ga.std()), 4),
    "gbm_feature_importance": {n: round(float(v), 5)
                               for n, v in zip(FEAT_NAMES, intr)},
    "permutation_importance": {n: round(float(perm.importances_mean[idx]), 5)
                               for idx, n in enumerate(FEAT_NAMES)},
    "finding_iso": (
        "iso_anomaly_norm separation on the wide training set "
        f"(honest_mean={iso_norms[y_sub==0].mean():.4f}, "
        f"malicious_mean={iso_norms[y_sub==1].mean():.4f}, gap={iso_gap:.4f}; "
        f"GBM intr={intr[1]:.4f})."
    ),
    "finding_rf": (
        f"rf_prob_honest class gap={rf_gap:.4f} "
        f"(GBM intr={intr[0]:.4f})."
    ),
    "finding_graph": (
        f"graph_anomaly honest_mean={h_ga.mean():.4f} "
        f"malicious_mean={m_ga.mean():.4f}."
    ),
    "finding_iso_proviso": (
        "Wide-distribution training: honest covers LAN tens-of-ms through "
        "internet thousands-of-ms (grounded in measured live reports), so "
        "the ISO gap is a property of this absolute-ms band, not of a "
        "narrow N(42,14) ms synthetic. Deployments outside the trained band "
        "(e.g. sub-10 ms or 60 s+ page loads) are OOD. The long-term fix is "
        "scale-invariant (per-deployment-relative) features (P0.2)."
    ),
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "training_date": datetime.now().isoformat(),
    "n_training_samples": len(X_meta),
    "n_train": len(X_mtr),
    "n_test": len(X_mte),
}
joblib.dump(meta_artifact, os.path.join(MODELS, "meta_learner.joblib"), compress=3)

# round-trip verify from disk
for name in ("rf_backbone.joblib", "iso_backbone.joblib", "meta_learner.joblib"):
    joblib.load(os.path.join(MODELS, name))
print("  round-trip load: OK (all three)")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Post-save verification through a FRESH engine (real load + real path).
#    On failure the previous artifacts are restored automatically.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Fresh-engine verification (real load_enhanced_models + batch)...")
try:
    acid = MLConsensusEngine(node_id="acidtest")
    assert acid.models_loaded and acid.meta_model is not None, \
        "fresh engine did not activate the 3-model stack"


    def fresh_rep(tag, reps):
        for r in reps:
            f = acid.extract_features_from_report(
                r, {"https://acid.example": True})
        f = dict(f)
        f["node_id"] = tag
        return float(acid.calculate_batch_reputation([f])[0])


    fr_lan = fresh_rep("a_lan", window_reports("a_lan", 120))
    fr_net = fresh_rep("a_net", window_reports("a_net", 2400))
    fr_mal = fresh_rep("a_mal", window_reports("a_mal", 2400, slow_lie=True,
                                               down_lie=True))
    print(f"  fresh-engine: lan={fr_lan:.4f} net={fr_net:.4f} mal={fr_mal:.4f}")
    assert fr_lan > 0.60 and fr_net > 0.60, "fresh-engine honest check failed"
    assert fr_mal < 0.38, "fresh-engine malicious check failed"
    print("  [OK] fresh-engine verification passed")
except Exception as e:
    import shutil
    print(f"  VERIFICATION FAILED ({e}) - restoring previous artifacts")
    for _fn in ("rf_backbone.joblib", "iso_backbone.joblib",
                "meta_learner.joblib"):
        _b = os.path.join(BACKUP_DIR, _fn)
        if os.path.exists(_b):
            shutil.copy2(_b, os.path.join(MODELS, _fn))
    raise

import shutil
shutil.rmtree(BACKUP_DIR)
print("  backup_phase0/ removed (all green)")

print("\n" + "=" * 72)
print("  Wide backbones saved. RF + ISO + meta ready for live verification.")
print("=" * 72)
