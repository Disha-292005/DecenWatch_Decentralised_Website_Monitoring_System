"""
3-node cold-start verification script.
Mirrors start_20_nodes.py exactly:
  - same PYTHON / MAIN path construction
  - same subprocess.Popen(cmd, stdout=log_f, stderr=log_f) pattern
  - same --port / --node-id / --websites / --peers arguments
Writes clean UTF-8 logs to logs/verify3/node_{1,2,3}.log via Python file handles
(not PowerShell redirection), so log lines are intact and pasteable.
"""
import subprocess
import sys
import os
import time

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.path.join(ROOT, "venv", "Scripts", "python.exe")
MAIN   = os.path.join(ROOT, "node_service", "main.py")
LOGDIR = os.path.join(ROOT, "logs", "verify3")
os.makedirs(LOGDIR, exist_ok=True)

URLS = [
    "https://google.com",
    "https://github.com",
    "https://httpbin.org/get",
]

BASE_PORT = 8005
NUM_NODES = 3
STAGGER   = 2   # seconds between launches (same pattern as start_20_nodes.py)
WAIT      = 12  # seconds after last node starts before reading logs

processes = []

print(f"Python: {PYTHON}")
print(f"Main:   {MAIN}")
print(f"Logdir: {LOGDIR}")
print()

for i in range(NUM_NODES):
    port    = BASE_PORT + i
    node_id = f"node_{i + 1}"
    peer_urls = [f"http://localhost:{BASE_PORT + j}" for j in range(i)]

    cmd = [PYTHON, MAIN,
           "--port",    str(port),
           "--node-id", node_id,
           "--websites", *URLS]
    if peer_urls:
        cmd += ["--peers", *peer_urls]

    log_path = os.path.join(LOGDIR, f"{node_id}.log")
    log_f    = open(log_path, "w", encoding="utf-8")

    proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f,
                            cwd=ROOT)          # same cwd as a real deployment
    processes.append((node_id, port, proc, log_f))
    print(f"  Started {node_id} on :{port}  peers={len(peer_urls)}  PID={proc.pid}  log={log_path}")

    if i < NUM_NODES - 1:
        time.sleep(STAGGER)

print(f"\nWaiting {WAIT}s for nodes to finish startup...")
time.sleep(WAIT)

print("\n--- terminating nodes ---")
for node_id, port, proc, log_f in processes:
    proc.terminate()
    proc.wait(timeout=5)
    log_f.flush()
    log_f.close()
    print(f"  {node_id} terminated (exit={proc.returncode})")

print("\nDone. Logs written to:", LOGDIR)
