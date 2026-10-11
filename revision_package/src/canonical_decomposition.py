#!/usr/bin/env python3
"""
src/canonical_decomposition.py
Observational decomposition of Canonical Table 5.9.
Computes:
(a) proposed TPS per shard = proposed_tps / shards
(b) ratio proposed_tps / pow_tps
(c) latency reduction = 1 - (proposed_latency_s / pow_latency_s)
"""

import os
import pandas as pd

def run_decomposition():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "data", "canonical_table_5_9.csv")
    output_path = os.path.join(base_dir, "data", "canonical_decomposition.csv")

    df = pd.read_csv(input_path)

    # Computations
    df["proposed_tps_per_shard"] = df["proposed_tps"] / df["shards"]
    df["proposed_to_pow_tps_ratio"] = df["proposed_tps"] / df["pow_tps"]
    df["latency_reduction"] = 1.0 - (df["proposed_latency_s"] / df["pow_latency_s"])

    # Rounding for presentation
    df["proposed_tps_per_shard"] = df["proposed_tps_per_shard"].round(1)
    df["proposed_to_pow_tps_ratio"] = df["proposed_to_pow_tps_ratio"].round(3)
    df["latency_reduction"] = df["latency_reduction"].round(4)

    df.to_csv(output_path, index=False)
    print(f"Wrote canonical decomposition to {output_path}")

    # Sanity checks
    row_10 = df[df["nodes"] == 10].iloc[0]
    row_30 = df[df["nodes"] == 30].iloc[0]
    row_170 = df[df["nodes"] == 170].iloc[0]

    print(f"Sanity checks:")
    print(f"  10 nodes: TPS/shard={row_10['proposed_tps_per_shard']} (expected 360.0), ratio={row_10['proposed_to_pow_tps_ratio']} (expected 1.791)")
    print(f"  30 nodes: TPS/shard={row_30['proposed_tps_per_shard']} (expected 362.0)")
    print(f"  170 nodes: TPS/shard={row_170['proposed_tps_per_shard']} (expected 416.7), ratio={row_170['proposed_to_pow_tps_ratio']} (expected 1.729)")
    print(f"  Latency reduction mean: {df['latency_reduction'].mean():.4f} (~0.44)")

    assert abs(row_10['proposed_tps_per_shard'] - 360.0) < 0.1
    assert abs(row_30['proposed_tps_per_shard'] - 362.0) < 0.1
    assert abs(row_170['proposed_tps_per_shard'] - 416.7) < 0.1
    assert abs(row_10['proposed_to_pow_tps_ratio'] - 1.791) < 0.005
    assert abs(row_170['proposed_to_pow_tps_ratio'] - 1.729) < 0.005
    assert abs(df['latency_reduction'].mean() - 0.44) < 0.02
    print("All sanity checks passed!")

if __name__ == "__main__":
    run_decomposition()
