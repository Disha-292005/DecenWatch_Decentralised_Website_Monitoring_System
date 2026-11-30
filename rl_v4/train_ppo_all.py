"""
rl_v4/train_ppo_all.py

Batch Multi-Seed PPO Training Orchestrator:
- Manages training across seeds 42-51 for Discrete and Continuous PPO
- Supports concurrent seed execution using multiprocessing
- Saves checkpoints every 50k steps to rl_v4/artifacts/checkpoints/
- Saves complete learning curves to rl_v4/artifacts/
"""

import os
import sys
import time
import json
import argparse
from typing import List, Dict, Any
import multiprocessing as mp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.train_ppo import train_ppo


def _train_ppo_seed_worker(args):
    mode, seed, total_steps, num_envs, chkpt_interval = args
    import sys
    from rl.train_detector_v3 import PlattCalibrator
    sys.modules['__main__'].PlattCalibrator = PlattCalibrator
    print(f"--> Starting PPO worker: mode={mode}, seed={seed}, total_steps={total_steps}")
    res = train_ppo(
        mode=mode,
        seed=seed,
        total_steps=total_steps,
        num_envs=num_envs,
        checkpoint_interval=chkpt_interval,
    )
    print(f"<-- Finished PPO worker: mode={mode}, seed={seed}")
    return res


def run_batch_ppo(
    mode: str = "discrete",
    seeds: List[int] = list(range(42, 52)),
    total_steps: int = 500000,
    num_envs: int = 4,
    concurrent_seeds: int = 2,
    chkpt_interval: int = 50000,
):
    print("=" * 100)
    print(f"BATCH PPO TRAINING: Mode={mode.upper()}, Seeds={seeds}, Total Steps/Seed={total_steps}")
    print(f"Concurrent Seeds={concurrent_seeds}, Envs/Seed={num_envs} (Total worker procs: {concurrent_seeds * num_envs})")
    print("=" * 100)

    start_time = time.time()
    tasks = [(mode, s, total_steps, num_envs, chkpt_interval) for s in seeds]

    # Process seeds in batches of concurrent_seeds
    ctx = mp.get_context("spawn")
    results = []

    for i in range(0, len(tasks), concurrent_seeds):
        batch = tasks[i : i + concurrent_seeds]
        print(f"\nLaunching seed batch {i // concurrent_seeds + 1}/{(len(tasks) + concurrent_seeds - 1) // concurrent_seeds}: seeds {[b[1] for b in batch]}...")
        with ctx.Pool(processes=len(batch)) as pool:
            batch_res = pool.map(_train_ppo_seed_worker, batch)
            results.extend(batch_res)

    elapsed = time.time() - start_time
    print(f"\nAll {len(seeds)} {mode} PPO runs finished in {elapsed:.1f} s ({elapsed / 60:.2f} min)!")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["discrete", "continuous"], default="discrete")
    parser.add_argument("--total-steps", type=int, default=500000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--concurrent-seeds", type=int, default=2)
    parser.add_argument("--chkpt-interval", type=int, default=50000)
    args = parser.parse_args()

    run_batch_ppo(
        mode=args.mode,
        seeds=list(range(42, 52)),
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        concurrent_seeds=args.concurrent_seeds,
        chkpt_interval=args.chkpt_interval,
    )
