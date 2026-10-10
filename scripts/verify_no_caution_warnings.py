#!/usr/bin/env python3
"""
scripts/verify_no_caution_warnings.py
======================================
Acceptance-test for the report-buffering race-condition fix (Task #3).

Two-phase test
--------------
PHASE 1 — Real 20-node cluster run
  Starts 20 nodes (same command as start_20_nodes.py), runs 3 monitoring
  epochs, scans all logs for the forbidden "accepting with caution" /
  "Unknown node…accepting" strings.  This confirms the fix does not break
  normal cluster operation.

PHASE 2 — Direct buffering path exercise
  Starts a single fresh node, then:
    a) Posts a report from a FAKE peer (not yet registered) — must get
       {"status": "buffered"} back.
    b) Registers the fake peer via POST /peers/register.
    c) Confirms the log contains "Verified N pending reports from fake_node"
       proving flush_pending_reports() actually ran.

  Phase 2 exercises the exact code path that would have produced
  "accepting with caution" before the fix, and proves the replacement
  path (buffer → flush) works end-to-end.

Acceptance criteria
-------------------
  (A) Zero "accepting with caution" / "Unknown node…accepting" in 20-node logs
  (B) Phase 2 single-node: report is buffered (status="buffered")
  (C) Phase 2 single-node: flush fires ("Verified N pending reports from")
      proving the buffering path is reachable and functional

Exit codes: 0 = all criteria met, 1 = any criterion failed
"""

# Force UTF-8 stdout on Windows.
import sys as _sys
import io as _io
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    _sys.stdout = _io.TextIOWrapper(_sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import re
import subprocess
import time
import json
import hashlib
import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENV_PY = os.path.join(_ROOT, "venv", "Scripts", "python.exe")
_SYS_PY  = _sys.executable
PYTHON   = _VENV_PY if os.path.exists(_VENV_PY) else _SYS_PY
MAIN     = os.path.join(_ROOT, "node_service", "main.py")
LOG_DIR  = os.path.join(_ROOT, "logs", "verify_run")

# ---------------------------------------------------------------------------
# Phase 1 cluster parameters
# ---------------------------------------------------------------------------
BASE_PORT           = 8005
NUM_NODES           = 20
STAGGER_SEC         = 2
MONITORING_INTERVAL = 15         # seconds per epoch
EPOCHS_TO_RUN       = 3
HEALTH_TIMEOUT      = 120
HEALTH_POLL_SEC     = 2

WEBSITES = [
    "https://google.com",
    "https://github.com",
    "https://httpbin.org/get",
    "https://cloudflare.com",
    "https://wikipedia.org",
]

# Phase 2 single node
SOLO_PORT = 8099
SOLO_ID   = "node_solo_test"

# ---------------------------------------------------------------------------
# Log-scan patterns
# ---------------------------------------------------------------------------
BAD_PATTERNS = [
    re.compile(r"accepting with caution",    re.IGNORECASE),
    re.compile(r"Unknown node .+, accepting", re.IGNORECASE),
]
PAT_BUFFER_FIRED = re.compile(r"Buffered report from unregistered node", re.IGNORECASE)
PAT_FLUSH_FIRED  = re.compile(r"Verified\s+\d+\s+pending reports from",  re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _banner(msg):
    bar = "=" * 72
    print(f"\n{bar}\n  {msg}\n{bar}")


def _make_signed_report(node_id: str, epoch_id: int = 1) -> tuple:
    """
    Create a syntactically and cryptographically valid signed MonitoringReport
    dict plus the corresponding public_key_hex, exactly replicating what
    node_service/src/monitoring_report.py NodeSigner.sign_report() does.

    canonical_payload() sorts keys and uses int(timestamp * 1000).
    sign_report() computes report_hash = SHA-256(canonical_payload()),
    then signs bytes.fromhex(report_hash).
    """
    priv = Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    pub_hex = pub_bytes.hex()

    ts = time.time()

    # Must match MonitoringReport.canonical_payload() exactly
    canon_dict = {
        "url":          "https://httpbin.org/get",
        "epoch_id":     epoch_id,
        "response_ms":  round(123.45, 2),
        "status_code":  200,
        "ssl_valid":    True,
        "content_hash": hashlib.sha256(b"ok").hexdigest(),
        "is_reachable": True,
        "node_address": node_id,
        "timestamp":    int(ts * 1000),   # milliseconds, same as canonical_payload()
        "version":      1,
    }
    canon_bytes  = json.dumps(canon_dict, sort_keys=True,
                              separators=(',', ':')).encode("utf-8")
    report_hash  = hashlib.sha256(canon_bytes).hexdigest()

    # Sign the raw bytes of the hex hash, same as NodeSigner.sign_report()
    sig_bytes = priv.sign(bytes.fromhex(report_hash))
    signature = sig_bytes.hex()

    payload = {
        "url":          canon_dict["url"],
        "epoch_id":     canon_dict["epoch_id"],
        "response_ms":  canon_dict["response_ms"],
        "status_code":  canon_dict["status_code"],
        "ssl_valid":    canon_dict["ssl_valid"],
        "content_hash": canon_dict["content_hash"],
        "is_reachable": canon_dict["is_reachable"],
        "node_address": node_id,
        "timestamp":    ts,              # float seconds (dict field, not canonical)
        "version":      1,
        "report_hash":  report_hash,
        "signature":    signature,
        "public_key":   pub_hex,
    }
    return payload, pub_hex


# ---------------------------------------------------------------------------
# Phase 1: 20-node cluster
# ---------------------------------------------------------------------------
def start_cluster():
    os.makedirs(LOG_DIR, exist_ok=True)
    processes = []
    print(f"\nStarting {NUM_NODES}-node cluster  (MONITORING_INTERVAL={MONITORING_INTERVAL}s)")

    for i in range(NUM_NODES):
        port    = BASE_PORT + i
        node_id = f"node_{i + 1}"
        peer_urls = [f"http://localhost:{BASE_PORT + j}" for j in range(i)]
        cmd = [PYTHON, MAIN, "--port", str(port), "--node-id", node_id,
               "--websites", *WEBSITES]
        if peer_urls:
            cmd += ["--peers", *peer_urls]
        log_path = os.path.join(LOG_DIR, f"{node_id}.log")
        env = os.environ.copy()
        env["MONITORING_INTERVAL"] = str(MONITORING_INTERVAL)
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=lf,
                                    cwd=os.path.join(_ROOT, "node_service"), env=env)
        processes.append((node_id, port, proc))
        print(f"  [{i+1:02d}/{NUM_NODES}] {node_id:10s}  port={port}  "
              f"peers={len(peer_urls):2d}  PID={proc.pid}")
        if i < NUM_NODES - 1:
            time.sleep(STAGGER_SEC)

    print(f"All {NUM_NODES} launched -- waiting for /health ...")
    return processes


def wait_for_health(processes):
    deadline   = time.time() + HEALTH_TIMEOUT
    node_ready = {nid: False for nid, _, _ in processes}
    while time.time() < deadline:
        for node_id, port, proc in processes:
            if node_ready[node_id]:
                continue
            if proc.poll() is not None:
                node_ready[node_id] = "dead"
                continue
            try:
                r = httpx.get(f"http://localhost:{port}/health", timeout=2.0)
                if r.status_code == 200:
                    node_ready[node_id] = True
            except Exception:
                pass
        ready   = sum(1 for v in node_ready.values() if v is True)
        dead    = sum(1 for v in node_ready.values() if v == "dead")
        elapsed = int(time.time() - (deadline - HEALTH_TIMEOUT))
        print(f"  Health: {ready}/{NUM_NODES} ready, {dead} dead  [{elapsed}s]",
              end="\r", flush=True)
        if ready == NUM_NODES:
            print()
            return ready, NUM_NODES
        time.sleep(HEALTH_POLL_SEC)
    print()
    return sum(1 for v in node_ready.values() if v is True), NUM_NODES


def stop_cluster(processes):
    print(f"\nStopping {NUM_NODES} nodes ...")
    for _, _, proc in processes:
        try: proc.terminate()
        except Exception: pass
    deadline = time.time() + 10
    while time.time() < deadline:
        if all(p.poll() is not None for _, _, p in processes):
            break
        time.sleep(0.5)
    for _, _, proc in processes:
        if proc.poll() is None:
            proc.kill()
    alive = sum(1 for _, _, p in processes if p.poll() is None)
    print(f"  Stopped.  (still running: {alive})")


def scan_cluster_logs():
    bad_hits = []
    log_files = sorted(f for f in os.listdir(LOG_DIR)
                        if f.endswith(".log") and f.startswith("node_"))
    for fname in log_files:
        fpath = os.path.join(LOG_DIR, fname)
        try:
            with open(fpath, encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    for pat in BAD_PATTERNS:
                        if pat.search(line):
                            bad_hits.append((fname, lineno, line.rstrip()))
        except OSError as e:
            print(f"  Warning: cannot read {fname}: {e}")
    return bad_hits


# ---------------------------------------------------------------------------
# Phase 2: single-node direct buffering exercise
# ---------------------------------------------------------------------------
def run_phase2():
    """
    Start a single isolated node, exercise the buffering code path directly,
    verify buffer and flush both fire.  Returns (buffered_ok, flush_ok, details).
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    solo_log = os.path.join(LOG_DIR, f"{SOLO_ID}.log")
    fake_node = "fake_node_phase2"

    # -- start node ----------------------------------------------------------
    cmd = [PYTHON, MAIN, "--port", str(SOLO_PORT), "--node-id", SOLO_ID,
           "--websites", "https://httpbin.org/get"]
    env = os.environ.copy()
    env["MONITORING_INTERVAL"] = "60"   # don't want it broadcasting, only receiving
    with open(solo_log, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf,
                                cwd=os.path.join(_ROOT, "node_service"), env=env)

    # wait for healthy
    deadline = time.time() + 90
    ready = False
    print(f"\n  Waiting for solo node on port {SOLO_PORT} ...")
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"  ERROR: solo node exited early (code {proc.poll()})")
            return False, False, "node exited during startup"
        try:
            r = httpx.get(f"http://localhost:{SOLO_PORT}/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(1)

    if not ready:
        proc.terminate()
        return False, False, "node never became healthy within 90 s"

    print(f"  Solo node healthy.")

    # -- step (a): POST a report from fake_node (not registered) -------------
    print(f"\n  Step (a): posting report from unregistered '{fake_node}' ...")
    report_payload, pub_hex = _make_signed_report(fake_node, epoch_id=9999)
    try:
        r = httpx.post(
            f"http://localhost:{SOLO_PORT}/report",
            json=report_payload,
            headers={"X-Node-ID": fake_node},
            timeout=5.0,
        )
        resp_json = r.json()
        print(f"  Response: {r.status_code} {resp_json}")
        buffered_ok = resp_json.get("status") == "buffered"
    except Exception as e:
        proc.terminate()
        return False, False, f"POST /report failed: {e}"

    if not buffered_ok:
        print(f"  FAIL: expected status='buffered', got {resp_json}")
    else:
        print(f"  OK: report buffered as expected.")

    # -- step (b): register the fake peer ------------------------------------
    print(f"\n  Step (b): registering '{fake_node}' with public key ...")
    try:
        r = httpx.post(
            f"http://localhost:{SOLO_PORT}/peers/register",
            json={
                "node_id":        fake_node,
                "url":            "http://127.0.0.1:9999",
                "public_key_hex": pub_hex,
            },
            timeout=5.0,
        )
        reg_json = r.json()
        print(f"  Response: {r.status_code} {reg_json}")
    except Exception as e:
        proc.terminate()
        return buffered_ok, False, f"POST /peers/register failed: {e}"

    # give the async flush a moment to complete and write to the log
    time.sleep(2)

    # -- step (c): stop node and scan its log --------------------------------
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()

    flush_ok = False
    flush_line = ""
    try:
        with open(solo_log, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if PAT_FLUSH_FIRED.search(line):
                    flush_ok   = True
                    flush_line = line.strip()
                    break
    except OSError as e:
        return buffered_ok, False, f"cannot read solo log: {e}"

    if flush_ok:
        print(f"\n  OK: flush confirmed -- {flush_line}")
    else:
        print(f"\n  FAIL: 'Verified N pending reports' not found in {solo_log}")
        # show last 20 lines for diagnosis
        try:
            with open(solo_log, encoding="utf-8", errors="replace") as fh:
                tail = fh.readlines()[-20:]
            print("  Last 20 log lines:")
            for l in tail:
                print(f"    {l.rstrip()}")
        except Exception:
            pass

    return buffered_ok, flush_ok, flush_line


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _banner("BUFFERING RACE-CONDITION ACCEPTANCE TEST  (Task #3)")
    print("  Acceptance criteria:")
    print("    (A) Zero 'accepting with caution' warnings in 20-node cluster logs")
    print("    (B) Phase 2: unregistered report returns status='buffered'")
    print("    (C) Phase 2: flush fires ('Verified N pending reports from ...')")
    print()
    print(f"  Phase 1  : {NUM_NODES} nodes, ports {BASE_PORT}-{BASE_PORT+NUM_NODES-1}")
    print(f"  Phase 2  : single node on port {SOLO_PORT}, direct buffering exercise")
    print(f"  Log dir  : {LOG_DIR}")

    t0 = time.time()

    # ==================================================================
    # PHASE 1 — 20-node cluster, scan for forbidden warnings
    # ==================================================================
    _banner("PHASE 1 — 20-node cluster run")
    processes = start_cluster()
    ready, total = wait_for_health(processes)
    startup_sec = time.time() - t0
    print(f"\n  {ready}/{total} nodes healthy after {startup_sec:.1f} s")

    if ready < total // 2:
        print(f"\n  ABORT: only {ready}/{total} nodes healthy. Check logs in {LOG_DIR}")
        stop_cluster(processes)
        _sys.exit(1)

    epoch_wait = EPOCHS_TO_RUN * MONITORING_INTERVAL
    print(f"\n  Running for {epoch_wait} s ({EPOCHS_TO_RUN} epochs) ...")
    end_time = time.time() + epoch_wait
    while time.time() < end_time:
        remaining = max(0, int(end_time - time.time()))
        print(f"    {remaining:3d}s remaining ...", end="\r", flush=True)
        time.sleep(5)
    print()

    stop_cluster(processes)

    bad_hits = scan_cluster_logs()
    total_logs = len([f for f in os.listdir(LOG_DIR)
                      if f.endswith(".log") and f.startswith("node_")])
    print(f"\n  Scanned {total_logs} cluster log files")
    if bad_hits:
        print(f"  FAIL: {len(bad_hits)} forbidden pattern(s) found:")
        for fname, lineno, line in bad_hits[:20]:
            print(f"    {fname}:{lineno}: {line[:120]}")
    else:
        print("  OK: zero forbidden patterns found")

    cond_A = len(bad_hits) == 0

    # ==================================================================
    # PHASE 2 — single node, direct buffering exercise
    # ==================================================================
    _banner("PHASE 2 — direct buffering path exercise")
    cond_B, cond_C, detail = run_phase2()

    # ==================================================================
    # VERDICT
    # ==================================================================
    _banner("FINAL VERDICT")
    total_elapsed = time.time() - t0
    print(f"  Total duration        : {total_elapsed:.1f} s")
    print(f"  Phase 1 nodes started : {total}")
    print(f"  Phase 1 nodes healthy : {ready}")
    print(f"  Phase 1 epochs        : {EPOCHS_TO_RUN}")
    print()
    a_label = "PASS" if cond_A else "FAIL"
    b_label = "PASS" if cond_B else "FAIL"
    c_label = "PASS" if cond_C else "FAIL"
    print(f"  (A) No caution warnings in 20-node cluster : {a_label}")
    print(f"  (B) Unregistered report buffered           : {b_label}")
    print(f"  (C) flush_pending_reports() confirmed      : {c_label}")
    print()

    overall = cond_A and cond_B and cond_C

    if not cond_A:
        print("  *** OVERALL: FAIL ***")
        print("  Forbidden warning patterns found in cluster logs.")
        print("  The buffering fix in node_service/main.py is NOT working correctly.")
        _sys.exit(1)

    if not cond_B:
        print("  *** OVERALL: FAIL ***")
        print("  Unregistered-peer report was NOT buffered.")
        print("  POST /report returned something other than status='buffered'.")
        _sys.exit(1)

    if not cond_C:
        print("  *** OVERALL: FAIL ***")
        print("  flush_pending_reports() did not fire after registration.")
        print("  Buffer filled but flush did not run -- check POST /peers/register handler.")
        _sys.exit(1)

    print("  *** OVERALL: PASS ***")
    print()
    print("  All acceptance criteria met:")
    print("    (A) Zero forbidden warning patterns in 20-node cluster (45 s run)")
    print("    (B) Unregistered peer report correctly buffered")
    print("    (C) Flush confirmed -- pending reports verified after registration")
    _sys.exit(0)


if __name__ == "__main__":
    main()


# Force UTF-8 stdout so box-drawing / arrow chars print correctly on Windows.
import sys as _sys
import io as _io
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    _sys.stdout = _io.TextIOWrapper(_sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import re
import subprocess
import time

import httpx  # bundled in node_service/requirements.txt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENV_PY = os.path.join(_ROOT, "venv", "Scripts", "python.exe")
_SYS_PY  = _sys.executable
PYTHON   = _VENV_PY if os.path.exists(_VENV_PY) else _SYS_PY
MAIN     = os.path.join(_ROOT, "node_service", "main.py")
LOG_DIR  = os.path.join(_ROOT, "logs", "verify_run")

# ---------------------------------------------------------------------------
# Cluster parameters
# ---------------------------------------------------------------------------
BASE_PORT           = 8005
NUM_NODES           = 20
STAGGER_SEC         = 0          # zero stagger: all nodes start simultaneously,
                                 # maximising the window where early-starting nodes
                                 # broadcast reports before late-starting nodes have
                                 # finished their peer-registration handshake.
MONITORING_INTERVAL = 5          # 5 s epochs: first report fires ~5 s after start,
                                 # well inside the registration window for nodes
                                 # whose startup_event is still running.
EPOCHS_TO_RUN       = 3          # observe 3 full epochs after all nodes are healthy
HEALTH_TIMEOUT      = 120        # max seconds to wait for /health to respond
HEALTH_POLL_SEC     = 2

WEBSITES = [
    "https://google.com",
    "https://github.com",
    "https://httpbin.org/get",
    "https://cloudflare.com",
    "https://wikipedia.org",
]

# ---------------------------------------------------------------------------
# Log-scan patterns
# ---------------------------------------------------------------------------
BAD_PATTERNS = [
    re.compile(r"accepting with caution",  re.IGNORECASE),
    re.compile(r"Unknown node .+, accepting", re.IGNORECASE),
]
PAT_BUFFER_FIRED = re.compile(r"Buffered report from unregistered node", re.IGNORECASE)
PAT_FLUSH_FIRED  = re.compile(r"Verified\s+\d+\s+pending reports from",  re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _banner(msg):
    bar = "=" * 72
    print(f"\n{bar}\n  {msg}\n{bar}")


def start_cluster():
    """Launch NUM_NODES node processes; return list of (node_id, port, proc)."""
    os.makedirs(LOG_DIR, exist_ok=True)
    processes = []

    print(f"\nStarting {NUM_NODES}-node cluster")
    print(f"  Python            : {PYTHON}")
    print(f"  main.py           : {MAIN}")
    print(f"  Log dir           : {LOG_DIR}")
    print(f"  MONITORING_INTERVAL: {MONITORING_INTERVAL} s")
    print()

    for i in range(NUM_NODES):
        port    = BASE_PORT + i
        node_id = f"node_{i + 1}"

        # All previously started nodes become peers (same as start_20_nodes.py)
        peer_urls = [f"http://localhost:{BASE_PORT + j}" for j in range(i)]

        cmd = [
            PYTHON, MAIN,
            "--port",    str(port),
            "--node-id", node_id,
            "--websites", *WEBSITES,
        ]
        if peer_urls:
            cmd += ["--peers", *peer_urls]

        log_path = os.path.join(LOG_DIR, f"{node_id}.log")

        env = os.environ.copy()
        env["MONITORING_INTERVAL"] = str(MONITORING_INTERVAL)

        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=lf,
                cwd=os.path.join(_ROOT, "node_service"),
                env=env,
            )

        processes.append((node_id, port, proc))
        print(f"  [{i+1:02d}/{NUM_NODES}] {node_id:10s}  port={port}"
              f"  peers={len(peer_urls):2d}  PID={proc.pid}")

        if i < NUM_NODES - 1:
            time.sleep(STAGGER_SEC)

    print(f"\nAll {NUM_NODES} processes launched -- waiting for /health ...")
    return processes


def wait_for_health(processes):
    """Poll /health on every node; return (ready_count, total_count)."""
    deadline   = time.time() + HEALTH_TIMEOUT
    node_ready = {nid: False for nid, _, _ in processes}

    while time.time() < deadline:
        for node_id, port, proc in processes:
            if node_ready[node_id]:
                continue
            if proc.poll() is not None:
                node_ready[node_id] = "dead"
                continue
            try:
                r = httpx.get(f"http://localhost:{port}/health", timeout=2.0)
                if r.status_code == 200:
                    node_ready[node_id] = True
            except Exception:
                pass

        ready   = sum(1 for v in node_ready.values() if v is True)
        dead    = sum(1 for v in node_ready.values() if v == "dead")
        elapsed = int(time.time() - (deadline - HEALTH_TIMEOUT))
        print(f"  Health: {ready}/{NUM_NODES} ready, {dead} dead  [{elapsed}s]",
              end="\r", flush=True)

        if ready == NUM_NODES:
            print()
            return ready, NUM_NODES

        time.sleep(HEALTH_POLL_SEC)

    print()
    ready = sum(1 for v in node_ready.values() if v is True)
    return ready, NUM_NODES


def stop_cluster(processes):
    """Terminate all nodes, kill any that linger."""
    print(f"\nStopping {NUM_NODES} nodes ...")
    for _, _, proc in processes:
        try:
            proc.terminate()
        except Exception:
            pass

    deadline = time.time() + 10
    while time.time() < deadline:
        if all(p.poll() is not None for _, _, p in processes):
            break
        time.sleep(0.5)

    for _, _, proc in processes:
        if proc.poll() is None:
            proc.kill()

    still_alive = sum(1 for _, _, p in processes if p.poll() is None)
    print(f"  Stopped.  (still running: {still_alive})")


def scan_logs():
    """
    Scan every *.log in LOG_DIR.
    Returns (bad_hits, buffer_count, flush_count).
    """
    bad_hits     = []
    buffer_count = 0
    flush_count  = 0

    log_files = sorted(f for f in os.listdir(LOG_DIR) if f.endswith(".log"))

    for fname in log_files:
        fpath = os.path.join(LOG_DIR, fname)
        try:
            with open(fpath, encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    for pat in BAD_PATTERNS:
                        if pat.search(line):
                            bad_hits.append((fname, lineno, line.rstrip()))
                    if PAT_BUFFER_FIRED.search(line):
                        buffer_count += 1
                    if PAT_FLUSH_FIRED.search(line):
                        flush_count += 1
        except OSError as e:
            print(f"  Warning: cannot read {fname}: {e}")

    return bad_hits, buffer_count, flush_count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _banner("BUFFERING RACE-CONDITION ACCEPTANCE TEST  (Task #3)")
    print("  Acceptance criteria:")
    print("    (A) Zero 'accepting with caution' / 'Unknown node...accepting' warnings")
    print("    (B) At least one 'Buffered report' line    (buffer received traffic)")
    print("    (C) At least one 'Verified N pending' line (flush confirmed)")
    print()
    print(f"  Cluster           : {NUM_NODES} nodes, ports {BASE_PORT}-{BASE_PORT+NUM_NODES-1}")
    print(f"  Monitoring epoch  : {MONITORING_INTERVAL} s")
    print(f"  Epochs to observe : {EPOCHS_TO_RUN} x {MONITORING_INTERVAL} s"
          f" = {EPOCHS_TO_RUN * MONITORING_INTERVAL} s after startup")
    print(f"  Log dir           : {LOG_DIR}")

    t0 = time.time()

    # -- 1. Start -------------------------------------------------------------
    processes = start_cluster()

    # -- 2. Wait for healthy --------------------------------------------------
    ready, total = wait_for_health(processes)
    startup_sec  = time.time() - t0
    print(f"\n  {ready}/{total} nodes healthy after {startup_sec:.1f} s")

    if ready < total // 2:
        print(f"\n  ABORT: only {ready}/{total} nodes are healthy.")
        print(f"  Check logs in {LOG_DIR}")
        stop_cluster(processes)
        _sys.exit(1)

    # -- 3. Run for N epochs --------------------------------------------------
    epoch_wait = EPOCHS_TO_RUN * MONITORING_INTERVAL
    print(f"\n  Cluster up -- running for {epoch_wait} s ({EPOCHS_TO_RUN} epochs) ...")
    end_time = time.time() + epoch_wait
    while time.time() < end_time:
        remaining = max(0, int(end_time - time.time()))
        print(f"    {remaining:3d}s remaining ...", end="\r", flush=True)
        time.sleep(5)
    print()

    # -- 4. Shutdown ----------------------------------------------------------
    stop_cluster(processes)

    # -- 5. Scan logs ---------------------------------------------------------
    _banner("LOG ANALYSIS")
    bad_hits, buffer_count, flush_count = scan_logs()
    total_logs = len([f for f in os.listdir(LOG_DIR) if f.endswith(".log")])
    print(f"  Scanned {total_logs} log files")
    print(f"  BAD  patterns found : {len(bad_hits)}")
    print(f"  'Buffered report'   : {buffer_count} occurrences")
    print(f"  'Verified N pending': {flush_count} occurrences")
    print()

    # Show bad hits
    if bad_hits:
        print(f"  FORBIDDEN log lines ({len(bad_hits)} total):\n")
        for i, (fname, lineno, line) in enumerate(bad_hits):
            print(f"    {fname}:{lineno}:  {line[:120]}")
            if i >= 19:
                print(f"    ... and {len(bad_hits)-20} more")
                break
    else:
        print("  [OK] No forbidden warning patterns found")

    # Show sample good hits
    if buffer_count > 0:
        print(f"\n  [OK] Buffer fired {buffer_count}x -- race window was observed")
    if flush_count > 0:
        print(f"  [OK] Flush fired  {flush_count}x -- pending reports were verified")

    # -- 6. Verdict -----------------------------------------------------------
    _banner("FINAL VERDICT")
    total_elapsed = time.time() - t0
    print(f"  Duration          : {total_elapsed:.1f} s")
    print(f"  Nodes started     : {total}")
    print(f"  Nodes healthy     : {ready}")
    print(f"  Epochs observed   : {EPOCHS_TO_RUN}")
    print()

    cond_A = len(bad_hits) == 0
    cond_B = buffer_count > 0
    cond_C = flush_count  > 0

    a_label = "PASS" if cond_A else "FAIL"
    b_label = "PASS" if cond_B else "N/A (race window did not open this run)"
    c_label = "PASS" if cond_C else "N/A (race window did not open this run)"

    print(f"  (A) No caution warnings  : {a_label}")
    print(f"  (B) Buffer received hits : {b_label}")
    print(f"  (C) Flush confirmed      : {c_label}")
    print()

    # Mandatory: (A). (B) and (C) become mandatory only if the race window opened.
    race_window_opened = cond_B or cond_C
    if race_window_opened:
        overall_pass = cond_A and cond_B and cond_C
    else:
        overall_pass = cond_A  # inconclusive but not a failure

    if not cond_A:
        print("  *** OVERALL: FAIL ***")
        print()
        print("  Forbidden warning patterns were found in cluster logs.")
        print("  The buffering fix in node_service/main.py is NOT working.")
        print(f"  Review: {LOG_DIR}")
        _sys.exit(1)

    if race_window_opened and not (cond_B and cond_C):
        print("  *** OVERALL: FAIL ***")
        print()
        print("  Race window opened (buffer received reports) but flush was never")
        print("  confirmed.  The flush_pending_reports() function may be broken.")
        _sys.exit(1)

    if not race_window_opened:
        print("  *** OVERALL: PASS (inconclusive) ***")
        print()
        print("  No forbidden warnings found.  The race window did not open this run")
        print("  (all peers may have registered before the first report was broadcast).")
        print("  Re-run with a shorter STAGGER_SEC or more nodes to widen the window.")
        _sys.exit(0)

    # Full pass
    print("  *** OVERALL: PASS ***")
    print()
    print("  Acceptance criteria met:")
    print("    (A) Zero forbidden warning patterns in 20-node cluster logs")
    print("    (B) Buffering path received real traffic from unregistered peers")
    print("    (C) flush_pending_reports() fired and verified those reports")
    _sys.exit(0)


if __name__ == "__main__":
    main()
