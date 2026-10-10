#!/usr/bin/env python3
"""
scripts/collect_meta_features.py
=================================
Collect the real (rf_prob_honest, iso_norm, graph_anomaly) triples
produced by EnhancedMLConsensusEngine across a multi-epoch cluster run
with injected-fault scenarios, and write them to results/meta_features.csv.

This script is the data-collection step for the empirical meta-learner
retraining pipeline (Task #2 of the meta-learner fix).

It starts Hardhat automatically, runs three targeted experiments, then
stops Hardhat.  The resulting results/meta_features.csv is consumed by
scripts/retrain_meta_from_empirical.py (Task #3).

Experiments run
---------------
  COLLECT_HONEST  : 20 nodes, 35 websites, 0%  malicious  (baseline)
  COLLECT_MAL25   : 20 nodes, 35 websites, 25% malicious  (mild attack)
  COLLECT_MAL50   : 20 nodes, 35 websites, 50% malicious  (majority attack)

These cover the honest-node operating range AND the malicious-node range
under two realistic threat levels — giving the retrain script real
cluster centers for both classes without any hand-picked means.

Usage
-----
    python scripts/collect_meta_features.py

Requirements: Hardhat must be installable via `npx hardhat node`
              (node_modules already present in blockchain/).
"""

import asyncio
import os
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# Path setup — project root on sys.path so run_scaling_experiments imports work
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

# Ensure results/ exists before any experiment tries to write there
os.makedirs(os.path.join(_ROOT, "results"), exist_ok=True)

import logging
logging.basicConfig(
    level=logging.WARNING,          # suppress experiment INFO noise
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Targeted experiments
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    {"id": "COLLECT_HONEST", "nodes": 20, "websites": 35, "attack_rate": 0.00},
    {"id": "COLLECT_MAL25",  "nodes": 20, "websites": 35, "attack_rate": 0.25},
    {"id": "COLLECT_MAL50",  "nodes": 20, "websites": 35, "attack_rate": 0.50},
]

BLOCKCHAIN_DIR  = os.path.join(_ROOT, "blockchain")
HARDHAT_PORT    = 8545
HARDHAT_STARTUP = 12   # seconds to wait for hardhat node to be ready


# ---------------------------------------------------------------------------
# Hardhat lifecycle helpers
# ---------------------------------------------------------------------------
def _hardhat_is_up() -> bool:
    """Return True if Hardhat is already answering on HARDHAT_PORT."""
    try:
        import httpx
        r = httpx.post(
            f"http://127.0.0.1:{HARDHAT_PORT}",
            json={"jsonrpc": "2.0", "method": "eth_blockNumber", "params": [], "id": 1},
            timeout=2.0,
        )
        return r.status_code == 200
    except Exception:
        return False


def start_hardhat() -> "subprocess.Popen | None":
    """Start `npx hardhat node` as a background process.  Returns proc or None."""
    if _hardhat_is_up():
        print("  Hardhat already running on port 8545 — reusing.")
        return None
    print("  Starting Hardhat node ...", end="", flush=True)
    proc = subprocess.Popen(
        ["npx", "hardhat", "node", "--port", str(HARDHAT_PORT)],
        cwd=BLOCKCHAIN_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(HARDHAT_STARTUP * 2):
        time.sleep(0.5)
        if _hardhat_is_up():
            print(" ready.")
            return proc
    print(" timeout — proceeding anyway.")
    return proc


def stop_hardhat(proc: "subprocess.Popen | None") -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
        print("  Hardhat stopped.")
    except Exception as e:
        logger.warning(f"Could not stop Hardhat: {e}")
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 66)
    print("  META-FEATURE COLLECTION RUN")
    print("  Collecting real (rf_prob, iso_norm, graph_anomaly) triples")
    print("  from EnhancedMLConsensusEngine across 3 cluster experiments")
    print("=" * 66)
    print(f"\n  Output  : results/meta_features.csv")
    print(f"  Configs : {[e['id'] for e in EXPERIMENTS]}\n")

    # -- Start Hardhat -------------------------------------------------------
    hardhat_proc = start_hardhat()

    if not _hardhat_is_up():
        print("\n  ERROR: Hardhat not reachable on port 8545.")
        print("  Start it manually:  cd blockchain && npx hardhat node")
        sys.exit(1)

    # -- Import runner (requires Hardhat already up for Web3 init) -----------
    try:
        from run_scaling_experiments import ScalingExperimentRunner
    except Exception as e:
        print(f"\n  ERROR importing ScalingExperimentRunner: {e}")
        stop_hardhat(hardhat_proc)
        sys.exit(1)

    try:
        runner = ScalingExperimentRunner()
    except Exception as e:
        print(f"\n  ERROR creating runner: {e}")
        stop_hardhat(hardhat_proc)
        sys.exit(1)

    # -- Run experiments -----------------------------------------------------
    loop = asyncio.get_event_loop()
    rows_written = 0

    for exp in EXPERIMENTS:
        print(f"\n  [{EXPERIMENTS.index(exp)+1}/{len(EXPERIMENTS)}] "
              f"{exp['id']}  "
              f"({exp['nodes']} nodes, {int(exp['attack_rate']*100)}% malicious) ...")
        t0 = time.time()

        try:
            res = loop.run_until_complete(
                runner.run_single_experiment(
                    exp["id"],
                    exp["nodes"],
                    exp["websites"],
                    attack_rate=exp["attack_rate"],
                )
            )
            elapsed = time.time() - t0
            n_scores = len(res.get("node_ml_scores", {}))
            print(f"      done in {elapsed:.1f}s  —  {n_scores} node feature rows")

            # Write to meta_features.csv
            runner.save_meta_features_csv(res)
            rows_written += n_scores

        except Exception as e:
            print(f"      FAILED: {e}")
            logger.error(f"Experiment {exp['id']} failed", exc_info=True)

    # -- Stop Hardhat --------------------------------------------------------
    stop_hardhat(hardhat_proc)

    # -- Summary -------------------------------------------------------------
    meta_path = os.path.join(_ROOT, "results", "meta_features.csv")
    if os.path.exists(meta_path):
        import csv
        with open(meta_path, encoding="utf-8") as f:
            actual_rows = sum(1 for _ in f) - 1   # subtract header
        print(f"\n  Wrote {actual_rows} rows to {meta_path}")
        print("  Ready for:  python scripts/retrain_meta_from_empirical.py")
    else:
        print(f"\n  WARNING: {meta_path} was not created.")
        print("  Check that at least one experiment produced node_ml_scores.")

    print()


if __name__ == "__main__":
    main()
