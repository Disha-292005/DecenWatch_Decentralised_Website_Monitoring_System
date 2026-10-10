#!/usr/bin/env python3
"""
scripts/extract_evidence.py
===========================
Parses ML_SCORES lines from logs/node_*.log into evidence/*.csv.
Outputs standard columns:
epoch, node, rf_prob_honest, iso_norm, graph_anomaly, raw_rep, ewma_rep, tier, action
"""
import os
import re
import csv
import sys
import glob

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
EVIDENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evidence")
os.makedirs(EVIDENCE_DIR, exist_ok=True)

# Pattern for ML_SCORES log lines:
# ML_SCORES epoch=29860184 node=node_4 rf_prob_honest=0.3233 iso_norm=0.7672 graph_anomaly=1.0000 raw_rep=0.0000 ewma_rep=0.6581 tier=QUARANTINE action=QUARANTINE
PATTERN = re.compile(
    r"ML_SCORES\s+epoch=(?P<epoch>\d+)\s+node=(?P<node>[^\s]+)\s+rf_prob_honest=(?P<rf>[\d\.]+)\s+iso_norm=(?P<iso>[\d\.]+)\s+graph_anomaly=(?P<graph>[\d\.]+)\s+raw_rep=(?P<raw>[\d\.]+)\s+ewma_rep=(?P<ewma>[\d\.]+)\s+tier=(?P<tier>[^\s]+)\s+action=(?P<action>[^\s]+)"
)

def extract_from_logs(output_name="ml_scores.csv", leader_only=False, target_node=None):
    rows = []
    log_files = sorted(glob.glob(os.path.join(LOGS_DIR, "node_*.log")))
    for log_file in log_files:
        src = os.path.basename(log_file)
        if leader_only and src != "node_1.log":
            continue
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = PATTERN.search(line)
                if m:
                    d = m.groupdict()
                    if target_node and d["node"] != target_node:
                        continue
                    rows.append({
                        "epoch": int(d["epoch"]),
                        "node": d["node"],
                        "rf_prob_honest": float(d["rf"]),
                        "iso_norm": float(d["iso"]),
                        "graph_anomaly": float(d["graph"]),
                        "raw_rep": float(d["raw"]),
                        "ewma_rep": float(d["ewma"]),
                        "tier": d["tier"],
                        "action": d["action"],
                        "source_file": src
                    })
    
    # Sort by epoch then node
    rows.sort(key=lambda r: (r["epoch"], r["node"], r["source_file"]))
    
    out_csv = os.path.join(EVIDENCE_DIR, output_name)
    fieldnames = ["epoch", "node", "rf_prob_honest", "iso_norm", "graph_anomaly", "raw_rep", "ewma_rep", "tier", "action", "source_file"]
    
    import hashlib
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    artifact_meta = []
    for model_name in ["rf_backbone.joblib", "iso_backbone.joblib", "meta_learner.joblib"]:
        mpath = os.path.join(models_dir, model_name)
        if os.path.exists(mpath):
            mtime = os.path.getmtime(mpath)
            from datetime import datetime, timezone
            mtime_str = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            with open(mpath, "rb") as mf:
                h = hashlib.sha256(mf.read()).hexdigest()
            artifact_meta.append(f"# Artifact: {model_name} | SHA256: {h} | LastWriteTime: {mtime_str}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        for meta_line in artifact_meta:
            f.write(meta_line + "\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"Extracted {len(rows)} ML_SCORES entries into {out_csv}")
    return rows

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract ML_SCORES from node logs into CSV")
    parser.add_argument("output", nargs="?", default="ml_scores.csv", help="Output CSV filename in evidence/")
    parser.add_argument("--leader-only", action="store_true", help="Only parse node_1.log (shard leader)")
    parser.add_argument("--node", type=str, default=None, help="Filter to specific node ID")
    parser.add_argument("--print-table", action="store_true", help="Print markdown table to stdout")
    args = parser.parse_args()

    res = extract_from_logs(args.output, leader_only=args.leader_only, target_node=args.node)
    if args.print_table and res:
        print("\n| Epoch | Node | RF Prob | ISO Norm | Graph Anomaly | Raw Rep | EWMA Rep | Tier | Action | Source |")
        print("|-------|------|---------|----------|---------------|---------|----------|------|--------|--------|")
        for r in res:
            print(f"| {r['epoch']} | {r['node']} | {r['rf_prob_honest']:.4f} | {r['iso_norm']:.4f} | {r['graph_anomaly']:.4f} | {r['raw_rep']:.4f} | {r['ewma_rep']:.4f} | {r['tier']} | {r['action']} | {r['source_file']} |")
