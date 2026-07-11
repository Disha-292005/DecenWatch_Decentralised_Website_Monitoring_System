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

BASE_PORT   = 8005
NUM_NODES   = 20
STAGGER_SEC = 4      # seconds between each node launch

processes = []

print(f"Starting {NUM_NODES} nodes on ports {BASE_PORT}–{BASE_PORT + NUM_NODES - 1}")
print(f"Monitoring URLs: {URLS}\n")

for i in range(NUM_NODES):
    port    = BASE_PORT + i
    node_id = f"node_{i + 1}"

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
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)

    processes.append((node_id, port, proc))
    print(f"  [{i+1:02d}/20] Started {node_id} on port {port}  (peers: {len(peer_urls)})  PID={proc.pid}")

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
