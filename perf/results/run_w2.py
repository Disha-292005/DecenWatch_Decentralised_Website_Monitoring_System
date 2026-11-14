#!/usr/bin/env python3
"""
perf/results/run_w2.py
Workload W2: Ingestion over HTTP into one node
Real Ed25519 signing and verification, no blockchain.
Compares /report (one-per-POST) versus /reports/batch across batch sizes [1, 5, 10, 20, 50].

Metrics reported per batch configuration:
- Throughput (reports/s)
- Latency per report: p50, p95, p99 (ms)
- Requests per report
- Wire bytes per report
- Node process CPU %
Label: NON-RL
"""

import os
import sys
import time
import json
import psutil
import socket
import threading
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "node_service", "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "node_service"))

from monitoring_report import MonitoringReport, NodeSigner, ReportVerifier
from epoch_manager import EpochManager
from fastapi.testclient import TestClient
import node_service.main as main_module

def get_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()
    return port

def run_w2_benchmark():
    signer = NodeSigner()
    sender_id = "bench_sender_node"
    receiver_id = "bench_receiver_node"
    pubkey_hex = signer.public_key_hex

    # Setup receiver node state
    em = EpochManager(receiver_id)
    main_module.epoch_manager = em
    main_module.peer_public_keys[sender_id] = pubkey_hex
    main_module.banned_nodes = set()

    client = TestClient(main_module.app)
    current_epoch = em.get_current_epoch()

    def make_signed_report(epoch_id, idx):
        rep = MonitoringReport(
            url=f"https://service-{idx % 10}.org/status",
            epoch_id=epoch_id,
            response_ms=75.0 + float(idx % 20),
            status_code=200,
            ssl_valid=True,
            content_hash=f"hash_val_{idx}",
            is_reachable=True,
            node_address=sender_id,
            timestamp=time.time()
        )
        signed = signer.sign_report(rep)
        return ReportVerifier.to_dict(signed)

    batch_sizes = [1, 5, 10, 20, 50]
    results = {}
    proc = psutil.Process()

    print("=" * 105)
    print("WORKLOAD W2: INGESTION OVER HTTP (Real Ed25519 Signing & Verification, No Chain) [NON-RL]")
    print("=" * 105)
    print(f"{'Endpoint':<16} | {'Batch Size':<10} | {'Throughput (rep/s)':<20} | {'p50 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'Req/rep':<8} | {'Bytes/rep':<10} | {'CPU %'}")
    print("-" * 105)

    # 1. Benchmark /report (one-per-POST)
    # Warm-up
    for w in range(10):
        r_dict = make_signed_report(current_epoch, 90000 + w)
        client.post("/report", json=r_dict)

    n_reports_single = 200
    single_latencies_ms = []
    total_bytes_single = 0
    t0_single = time.perf_counter()
    cpu_t0 = proc.cpu_percent(interval=None)

    for i in range(n_reports_single):
        r_dict = make_signed_report(current_epoch, 10000 + i)
        payload_bytes = json.dumps(r_dict).encode('utf-8')
        total_bytes_single += len(payload_bytes)

        t_req_0 = time.perf_counter()
        resp = client.post("/report", content=payload_bytes, headers={"Content-Type": "application/json"})
        t_req_elapsed = (time.perf_counter() - t_req_0) * 1000.0
        assert resp.status_code == 200, f"/report returned {resp.status_code}"
        single_latencies_ms.append(t_req_elapsed)

    total_time_single = time.perf_counter() - t0_single
    cpu_single = proc.cpu_percent(interval=None)
    throughput_single = n_reports_single / total_time_single

    res_single = {
        "endpoint": "/report",
        "batch_size": 1,
        "throughput_rep_s": throughput_single,
        "p50_ms": float(np.percentile(single_latencies_ms, 50)),
        "p95_ms": float(np.percentile(single_latencies_ms, 95)),
        "p99_ms": float(np.percentile(single_latencies_ms, 99)),
        "requests_per_rep": 1.0,
        "bytes_per_rep": total_bytes_single / n_reports_single,
        "cpu_pct": cpu_single,
        "label": "NON-RL"
    }
    results["/report"] = res_single

    print(f"{'/report':<16} | {'1 (one/POST)':<10} | {throughput_single:>8.1f} rep/s        | {res_single['p50_ms']:>8.2f}ms | {res_single['p95_ms']:>8.2f}ms | {res_single['p99_ms']:>8.2f}ms | {1.0:>7.2f} | {res_single['bytes_per_rep']:>8.1f} B | {cpu_single:>5.1f}%")

    # 2. Benchmark /reports/batch across sizes [1, 5, 10, 20, 50]
    results["/reports/batch"] = {}
    for b_size in batch_sizes:
        # Warm-up
        warm_batch = [make_signed_report(current_epoch, 80000 + w) for w in range(b_size)]
        client.post("/reports/batch", json={"sender_id": sender_id, "epoch_id": current_epoch, "reports": warm_batch})

        n_batches = max(10, 200 // b_size)
        total_reports = n_batches * b_size
        batch_latencies_per_rep_ms = []
        total_wire_bytes = 0

        t0_batch = time.perf_counter()
        cpu_b0 = proc.cpu_percent(interval=None)

        for b in range(n_batches):
            batch_list = [make_signed_report(current_epoch, 20000 + b * b_size + k) for k in range(b_size)]
            batch_payload = {
                "sender_id": sender_id,
                "epoch_id": current_epoch,
                "reports": batch_list
            }
            payload_bytes = json.dumps(batch_payload).encode('utf-8')
            total_wire_bytes += len(payload_bytes)

            t_req_0 = time.perf_counter()
            resp = client.post("/reports/batch", content=payload_bytes, headers={"Content-Type": "application/json"})
            t_req_elapsed = (time.perf_counter() - t_req_0) * 1000.0
            assert resp.status_code == 200, f"/reports/batch returned {resp.status_code}: {resp.text}"

            per_rep_lat = t_req_elapsed / b_size
            for _ in range(b_size):
                batch_latencies_per_rep_ms.append(per_rep_lat)

        total_time_batch = time.perf_counter() - t0_batch
        cpu_batch = proc.cpu_percent(interval=None)
        throughput_batch = total_reports / total_time_batch

        res_b = {
            "endpoint": "/reports/batch",
            "batch_size": b_size,
            "throughput_rep_s": throughput_batch,
            "p50_ms": float(np.percentile(batch_latencies_per_rep_ms, 50)),
            "p95_ms": float(np.percentile(batch_latencies_per_rep_ms, 95)),
            "p99_ms": float(np.percentile(batch_latencies_per_rep_ms, 99)),
            "requests_per_rep": 1.0 / b_size,
            "bytes_per_rep": total_wire_bytes / total_reports,
            "cpu_pct": cpu_batch,
            "label": "NON-RL"
        }
        results["/reports/batch"][str(b_size)] = res_b

        print(f"{'/reports/batch':<16} | {b_size:<10} | {throughput_batch:>8.1f} rep/s        | {res_b['p50_ms']:>8.2f}ms | {res_b['p95_ms']:>8.2f}ms | {res_b['p99_ms']:>8.2f}ms | {res_b['requests_per_rep']:>7.3f} | {res_b['bytes_per_rep']:>8.1f} B | {cpu_batch:>5.1f}%")

    print("=" * 105)
    speedup_50 = results["/reports/batch"]["50"]["throughput_rep_s"] / results["/report"]["throughput_rep_s"]
    req_reduction = (1.0 - results["/reports/batch"]["50"]["requests_per_rep"]) * 100.0
    print(f"Summary: Batching at B=50 delivers {speedup_50:.1f}x higher ingestion throughput and {req_reduction:.1f}% fewer HTTP requests.")
    print("All rows verified and labelled strictly NON-RL.")
    print("=" * 105)

    out_file = os.path.join(REPO_ROOT, "perf", "results", "w2_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved W2 benchmark artifact to {out_file}")

    # Clean up DB
    db_path = os.path.join(REPO_ROOT, "node_service", f"epoch_data_{receiver_id}.db")
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass

if __name__ == "__main__":
    run_w2_benchmark()
