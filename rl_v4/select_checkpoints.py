"""
rl_v4/select_checkpoints.py

Performs rigorous VAL-ONLY Checkpoint Selection:
- Evaluates each checkpoint (saved every 50k steps) on the 100 VAL scenarios (seeds 1500-1599)
- Selects the checkpoint achieving the highest mean reward on VAL
- Saves full validation comparison tables and profile-usage histograms
- Guarantees zero leakage: HELDOUT is never evaluated during selection
"""

import os
import sys
import glob
import re
import json
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.train_detector_v3 import PlattCalibrator
import __main__
setattr(__main__, "PlattCalibrator", PlattCalibrator)
if "__mp_main__" in sys.modules:
    setattr(sys.modules["__mp_main__"], "PlattCalibrator", PlattCalibrator)
setattr(sys.modules[__name__], "PlattCalibrator", PlattCalibrator)

from rl_v4.env_closed import (
    DecenWatchEnvV4,
    ScenarioConfig,
    build_scenario_config,
    ThreatModel,
    ACTION_PROFILES,
)
from rl_v4.models import DiscreteActorCritic, ContinuousActorCritic, OBS_DIM, NUM_PROFILES

VAL_ATTACKS = [
    "blatant",
    "flapping",
    "periodic_onoff",
    "reactive",
    "slow_poison",
    "subtle_drift",
    "flaky_only",
    "honest_only",
]


def build_val_scenarios() -> List[ScenarioConfig]:
    """Generates the fixed 100 VAL scenarios (seeds 1500-1599) under REPUTATION_ONLY."""
    scenarios = []
    for s in range(1500, 1600):
        att_role = VAL_ATTACKS[(s - 1500) % len(VAL_ATTACKS)]
        cfg = build_scenario_config(s, att_role, ThreatModel.REPUTATION_ONLY)
        if att_role == "subtle_drift":
            cfg.attack_params["subtle_variant"] = "both" if (s % 2 == 0) else "failure_only"
        elif att_role == "reactive":
            cfg.attack_params["margin"] = 0.30 if (s % 2 == 0) else 0.05
        scenarios.append(cfg)
    return scenarios


def evaluate_policy_on_val(
    agent: Any,
    mode: str,
    val_scenarios: List[ScenarioConfig],
    env: DecenWatchEnvV4,
) -> Dict[str, float]:
    """Evaluates an actor-critic agent deterministically on VAL scenarios."""
    discrete = (mode == "discrete")
    rewards = []
    containments = []
    honest_fqs = []
    flaky_fqs = []
    profile_counts = np.zeros(NUM_PROFILES, dtype=np.int64)

    for sc in val_scenarios:
        obs, _ = env.reset(sc)
        ep_rew = 0.0
        done = False
        while not done:
            if discrete:
                action = agent.act_inference(obs, deterministic=True)
                if 0 <= action < NUM_PROFILES:
                    profile_counts[action] += 1
            else:
                action = agent.act_inference(obs, deterministic=True)
                # Map continuous action to closest profile for histogram
                diffs = [abs(action[0] - p["alpha"]) + abs((action[1] - 0.60) - p["offset"]) for p in ACTION_PROFILES]
                profile_counts[int(np.argmin(diffs))] += 1

            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            ep_rew += reward

        rewards.append(ep_rew)
        containments.append(info.get("containment", 0.0))
        honest_fqs.append(info.get("honest_false_quar", 0.0))
        flaky_fqs.append(info.get("flaky_false_quar", 0.0))

    tot = max(1, int(np.sum(profile_counts)))
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_containment": float(np.mean(containments)),
        "mean_honest_fq": float(np.mean(honest_fqs)),
        "mean_flaky_fq": float(np.mean(flaky_fqs)),
        "profile_counts": [int(c) for c in profile_counts],
        "profile_fractions": [float(c / tot) for c in profile_counts],
        "max_profile_fraction": float(np.max(profile_counts) / tot),
        "collapsed": bool((np.max(profile_counts) / tot) > 0.90),
    }


def select_best_checkpoint_for_seed(
    mode: str,
    seed: int,
    val_scenarios: List[ScenarioConfig],
    env: DecenWatchEnvV4,
    chkpt_dir: str,
) -> Dict[str, Any]:
    """Scans all checkpoints for a seed, evaluates each on VAL, and returns the best."""
    chkpt_pattern = os.path.join(chkpt_dir, f"ppo_{mode}_seed{seed}", "model_step_*.pt")
    chkpt_files = glob.glob(chkpt_pattern)

    # Sort numerically by step count
    def extract_step(path):
        m = re.search(r"model_step_(\d+)\.pt", path)
        return int(m.group(1)) if m else 0

    chkpt_files = sorted(chkpt_files, key=extract_step)

    # If no step checkpoints found, fall back to final model
    if not chkpt_files:
        final_path = os.path.join(REPO_ROOT, "rl_v4", "artifacts", f"ppo_{mode}_seed{seed}_final.pt")
        if os.path.exists(final_path):
            chkpt_files = [final_path]

    discrete = (mode == "discrete")
    if discrete:
        agent = DiscreteActorCritic(obs_dim=OBS_DIM, action_dim=NUM_PROFILES)
    else:
        agent = ContinuousActorCritic(obs_dim=OBS_DIM, action_dim=4)

    results = []
    best_rew = -float("inf")
    best_entry = None

    for fpath in chkpt_files:
        step = extract_step(fpath)
        try:
            agent.load_state_dict(torch.load(fpath, map_location="cpu", weights_only=True))
        except Exception:
            agent.load_state_dict(torch.load(fpath, map_location="cpu"))
        agent.eval()

        val_metrics = evaluate_policy_on_val(agent, mode, val_scenarios, env)
        entry = {
            "checkpoint_path": fpath,
            "step": step,
            **val_metrics,
        }
        results.append(entry)

        if val_metrics["mean_reward"] > best_rew:
            best_rew = val_metrics["mean_reward"]
            best_entry = entry

    print(f"[{mode.upper()} Seed {seed}] Best checkpoint on VAL: step {best_entry['step']} (Mean Rew: {best_entry['mean_reward']:.4f})")
    return {
        "mode": mode,
        "seed": seed,
        "best_checkpoint": best_entry,
        "all_checkpoints": results,
    }


def _worker_select_seed(args: Tuple[str, int, str]) -> Tuple[str, int, Dict[str, Any]]:
    mode, seed, chkpt_base = args
    val_scenarios = build_val_scenarios()
    discrete = (mode == "discrete")
    env = DecenWatchEnvV4(discrete_actions=discrete)
    res = select_best_checkpoint_for_seed(mode, seed, val_scenarios, env, chkpt_base)
    return mode, seed, res


def run_val_selection(
    discrete_seeds: List[int] = list(range(42, 52)),
    continuous_seeds: List[int] = list(range(42, 52)),
    force_recompute: bool = False,
    num_workers: int = 6,
) -> Dict[str, Any]:
    print("=" * 90)
    print("STARTING VAL-ONLY CHECKPOINT SELECTION (100 Scenarios, Seeds 1500-1599)")
    print("=" * 90)

    chkpt_base = os.path.join(REPO_ROOT, "rl_v4", "artifacts", "checkpoints")
    artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    usage_dir = os.path.join(artifacts_dir, "profile_usage")
    os.makedirs(usage_dir, exist_ok=True)

    out_path = os.path.join(artifacts_dir, "val_checkpoint_selection.json")
    selection_summary = {"discrete": {}, "continuous": {}}
    if os.path.exists(out_path) and not force_recompute:
        try:
            with open(out_path, "r") as f:
                selection_summary = json.load(f)
        except Exception:
            pass

    # Collect tasks that need evaluation
    pending_tasks = []
    for s in discrete_seeds:
        val_usage_path = os.path.join(usage_dir, f"ppo_discrete_seed{s}_val_profile_usage.json")
        if str(s) in selection_summary.get("discrete", {}) and os.path.exists(val_usage_path) and not force_recompute:
            print(f"[DISCRETE Seed {s}] Loaded cached VAL selection (Step: {selection_summary['discrete'][str(s)]['best_checkpoint']['step']})")
        else:
            pending_tasks.append(("discrete", s, chkpt_base))

    for s in continuous_seeds:
        val_usage_path = os.path.join(usage_dir, f"ppo_continuous_seed{s}_val_profile_usage.json")
        if str(s) in selection_summary.get("continuous", {}) and os.path.exists(val_usage_path) and not force_recompute:
            print(f"[CONTINUOUS Seed {s}] Loaded cached VAL selection (Step: {selection_summary['continuous'][str(s)]['best_checkpoint']['step']})")
        else:
            pending_tasks.append(("continuous", s, chkpt_base))

    if pending_tasks:
        print(f"\nEvaluating {len(pending_tasks)} pending seeds in parallel using {num_workers} worker processes...")
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(num_workers, len(pending_tasks))) as pool:
            results = pool.map(_worker_select_seed, pending_tasks)

        for mode, seed, res in results:
            selection_summary[mode][str(seed)] = res
            val_usage_path = os.path.join(usage_dir, f"ppo_{mode}_seed{seed}_val_profile_usage.json")
            with open(val_usage_path, "w") as f:
                json.dump(res["best_checkpoint"], f, indent=2)

        with open(out_path, "w") as f:
            json.dump(selection_summary, f, indent=2)

    print(f"\nAll VAL checkpoint selections complete! Saved to {out_path}")
    return selection_summary


if __name__ == "__main__":
    run_val_selection()
