"""
rl_v4/train_all_seeds.py

Orchestrates sequential training of:
1. PPO Discrete seeds 43-51 (500k steps each, matching seed 42)
2. PPO Continuous seeds 42-51 (500k steps each)
Saves checkpoints every 50k steps, JSON and CSV learning curves, and profile usage.
"""

import os
import sys
import time
import json
import argparse
from typing import List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.train_ppo import train_ppo


def train_discrete_seeds(seeds: List[int], total_steps: int = 500000, num_envs: int = 8):
    print("=" * 90)
    print(f"STARTING PPO DISCRETE TRAINING: Seeds {seeds} ({total_steps} steps/seed)")
    print("=" * 90)
    for s in seeds:
        t0 = time.time()
        print(f"\n>>> [DISCRETE SEED {s}] Starting 500k steps training...")
        res = train_ppo(
            mode="discrete",
            seed=s,
            total_steps=total_steps,
            num_envs=num_envs,
            checkpoint_interval=50000,
        )
        elapsed = time.time() - t0
        print(f"<<< [DISCRETE SEED {s}] Complete in {elapsed:.1f} s ({elapsed / 60:.2f} min). Model: {res['final_model_path']}")


def train_continuous_seeds(seeds: List[int], total_steps: int = 500000, num_envs: int = 8):
    print("=" * 90)
    print(f"STARTING PPO CONTINUOUS TRAINING: Seeds {seeds} ({total_steps} steps/seed)")
    print("=" * 90)
    for s in seeds:
        t0 = time.time()
        print(f"\n>>> [CONTINUOUS SEED {s}] Starting 500k steps training...")
        res = train_ppo(
            mode="continuous",
            seed=s,
            total_steps=total_steps,
            num_envs=num_envs,
            checkpoint_interval=50000,
        )
        elapsed = time.time() - t0
        print(f"<<< [CONTINUOUS SEED {s}] Complete in {elapsed:.1f} s ({elapsed / 60:.2f} min). Model: {res['final_model_path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, choices=["all", "discrete", "continuous"], default="all")
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--num-envs", type=int, default=8)
    args = parser.parse_args()

    start_all = time.time()
    discrete_seeds = list(range(43, 52))   # 43 to 51
    continuous_seeds = list(range(42, 52)) # 42 to 51

    if args.variant in ["all", "discrete"]:
        train_discrete_seeds(discrete_seeds, total_steps=args.steps, num_envs=args.num_envs)

    if args.variant in ["all", "continuous"]:
        train_continuous_seeds(continuous_seeds, total_steps=args.steps, num_envs=args.num_envs)

    total_elapsed = time.time() - start_all
    print("\n" + "=" * 90)
    print(f"ALL REQUESTED TRAINING COMPLETED in {total_elapsed:.1f} s ({total_elapsed / 60:.2f} min)!")
    print("=" * 90)
