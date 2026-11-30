"""
Start 20 monitoring nodes on ports 8005-8024.
Each node monitors 5 URLs and peers with all previously started nodes.
"""
import subprocess
import sys
import time
import os

PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
MAIN   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_service", "main.py")

URLS = [
    "https://google.com",
    "https://github.com",
    "https://httpbin.org/get",
    "https://cloudflare.com",
    "https://wikipedia.org",
    "https://microsoft.com",
    "https://apple.com",
    "https://amazon.com",
    "https://yahoo.com",
    "https://netflix.com"
]

import argparse

parser = argparse.ArgumentParser(description="Start cluster of monitoring nodes")
parser.add_argument("--nodes", type=int, default=int(os.environ.get("NUM_NODES", "20")), help="Number of nodes to spawn")
parser.add_argument("--role", type=str, default=os.environ.get("NODE_ROLE", "honest"), help="Default role for all nodes")
parser.add_argument("--malicious-nodes", type=str, default="", help="Comma-separated list of node IDs to set as malicious, e.g. node_10")
parser.add_argument("--malicious-role", type=str, default="blatant", help="Role for malicious nodes: blatant, flapping, collusion, subtle_drift, reactive")
parser.add_argument("--quarantine-nodes", type=str, default="", help="Comma-separated list of node IDs to target for quarantine tier, e.g. node_9")
parser.add_argument("--flaky-nodes", type=str, default="", help="Comma-separated list of node IDs to set as flaky honest, e.g. node_4")
parser.add_argument("--epoch-duration", type=int, default=int(os.environ.get("EPOCH_DURATION", "15")), help="Epoch duration in seconds")
parser.add_argument("--act-on-candidate", action="store_true", help="Apply candidate RL/supervised model to drive live mitigations")
args = parser.parse_args()

ROLE_MAP = {
    "blatant": "malicious",
    "subtle_drift": "anomalous_malicious",
    "flapping": "faulty",
    "collusion": "malicious",
    "reactive": "malicious",
    "flaky": "flaky_honest",
    "flaky_honest": "flaky_honest",
    "malicious": "malicious",
    "faulty": "faulty",
    "suspicious": "suspicious",
    "anomalous_malicious": "anomalous_malicious",
    "honest": "honest"
}

BASE_PORT   = 8005
NUM_NODES   = args.nodes
DEFAULT_ROLE = ROLE_MAP.get(args.role.lower(), args.role)
MAL_ROLE    = ROLE_MAP.get(args.malicious_role.lower(), args.malicious_role)
MAL_NODES   = [n.strip() for n in args.malicious_nodes.split(",") if n.strip()]
QUAR_NODES  = [n.strip() for n in args.quarantine_nodes.split(",") if n.strip()]
FLAKY_NODES = [n.strip() for n in args.flaky_nodes.split(",") if n.strip()]
STAGGER_SEC = 2      # seconds between each node launch

processes = []

print(f"Starting {NUM_NODES} nodes on ports {BASE_PORT}–{BASE_PORT + NUM_NODES - 1} (default: {DEFAULT_ROLE}, malicious: {MAL_NODES} as {MAL_ROLE}, quar: {QUAR_NODES}, flaky: {FLAKY_NODES}, act_on_cand: {args.act_on_candidate}, epoch: {args.epoch_duration}s)")
print(f"Monitoring URLs: {URLS}\n")

for i in range(NUM_NODES):
    port    = BASE_PORT + i
    node_id = f"node_{i + 1}"

    node_env = os.environ.copy()
    node_env["EPOCH_DURATION"] = str(args.epoch_duration)
    node_env["MONITORING_INTERVAL"] = str(args.epoch_duration)
    if args.act_on_candidate:
        node_env["DECENWATCH_ACT_ON_CANDIDATE"] = "true"

    if node_id in MAL_NODES:
        actual_role = MAL_ROLE
    elif node_id in QUAR_NODES:
        actual_role = "faulty"
    elif node_id in FLAKY_NODES:
        actual_role = "flaky_honest"
    else:
        actual_role = DEFAULT_ROLE

    node_env["NODE_ROLE"] = actual_role
    node_env["NODE_MODE"] = actual_role
    node_env[f"NODE_ROLE_{node_id.upper()}"] = actual_role

    # All previously started nodes are peers
    peer_urls = [f"http://localhost:{BASE_PORT + j}" for j in range(i)]

    cmd = [
        PYTHON, MAIN,
        "--port",    str(port),
        "--node-id", node_id,
        "--websites", *URLS,
    ]
    if peer_urls:
        cmd += ["--peers", *peer_urls]

    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", f"{node_id}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(cmd, env=node_env, stdout=log_f, stderr=log_f)

    role_str = actual_role
    processes.append((node_id, port, proc))
    print(f"  [{i+1:02d}/{NUM_NODES}] Started {node_id} on port {port} ({role_str}) (peers: {len(peer_urls)})  PID={proc.pid}")

    if i < NUM_NODES - 1:
        time.sleep(STAGGER_SEC)

print(f"\nAll {NUM_NODES} nodes launched!")
print("Node logs are in the logs/ directory.")
print("\nPress Ctrl+C to stop all nodes.\n")

try:
    while True:
        time.sleep(5)
        alive = sum(1 for _, _, p in processes if p.poll() is None)
        print(f"  Status: {alive}/{NUM_NODES} nodes running", end="\r")
except KeyboardInterrupt:
    print("\nShutting down all nodes...")
    for node_id, port, proc in processes:
        proc.terminate()
    print("Done.")
