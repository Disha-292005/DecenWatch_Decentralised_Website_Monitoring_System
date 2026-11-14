import sys, os
sys.path.insert(0, os.path.abspath("."))
import joblib
import numpy as np
from rl.train_detector_v3 import FEATURES_V3

m = joblib.load('models/candidate_v3/model_v3.joblib')
feats = {
    'rel_node_latency': 1.0765,
    'rel_node_latency_std': 0.1685,
    'rel_node_latency_p95': 1.5139,
    'rel_node_latency_max': 1.5720,
    'rel_node_sudden_change': 0.0765,
    'rel_peer_latency': 0.6059,
    'rel_peer_latency_max': 0.9136,
    'rel_peer_latency_std': 0.1120,
    'failure_rate': 0.0,
    'peer_agreement_rate': 1.0,
    'max_url_disagreement': 0.0,
    'verdict_flip_frequency': 0.0
}
x = np.array([[feats[c] for c in FEATURES_V3]])
print('init value:', m.init_.predict(x))

neg_trees = []
for i, est in enumerate(m.estimators_):
    pred = est[0].predict(x)[0]
    tree = est[0].tree_
    node_id = 0
    path_splits = []
    while tree.children_left[node_id] != tree.children_right[node_id]:
        feat = tree.feature[node_id]
        thresh = tree.threshold[node_id]
        val = x[0, feat]
        if val <= thresh:
            path_splits.append(f"{FEATURES_V3[feat]} ({val:.3f}) <= {thresh:.3f}")
            node_id = tree.children_left[node_id]
        else:
            path_splits.append(f"{FEATURES_V3[feat]} ({val:.3f}) > {thresh:.3f}")
            node_id = tree.children_right[node_id]
    if pred < -0.05:
        neg_trees.append((i, pred, " | ".join(path_splits)))

print(f"Total trees with negative prediction < -0.05: {len(neg_trees)}")
for t_idx, pred, path in neg_trees[:15]:
    print(f"Tree {t_idx} (pred={pred:.4f}): {path}")
