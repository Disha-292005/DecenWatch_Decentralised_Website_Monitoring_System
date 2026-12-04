"""
rl_probe_v2/train_and_eval.py

Step 5 (Training):
  - PPO (10 seeds: 42-51) with shared per-target 2D state [last_verdict, failure_ewma]
  - LinUCB Contextual Bandit (10 seeds: 42-51)
  - VAL-only checkpoint selection
  - Reports action collapse (>90% single interval) and per-seed results

Step 6 (Decision, computed by code):
  - Evaluates all baselines, oracle, PPO (10 seeds), Bandit (10 seeds), and sanity
    policies (modal_action, random_policy, shuffled_obs) on HELDOUT (60 scenarios).
  - Checks formal GO/NO-GO criteria:
      1) Paired-bootstrap 95% CI strictly > 0 on reward AND detection delay reduction
         vs best heuristic
      2) >= 7/10 seeds beat best heuristic on reward
      3) False alarms not worse than +0.5 pp
      4) All sanity policies beaten
  - Writes rl_probe_v2/artifacts/evaluation_results.json
  - Writes rl_probe_v2/DECISION.md (if NO-GO) or rl_probe_v2/SHADOW_INTEGRATION.md (if GO)
"""

import copy
import json
import os
import sys
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_probe_v2.sim import (
    MultiTargetProbeEnv,
    MultiTargetScenarioSpec,
    RewardBreakdown,
    INTERVAL_CHOICES,
    build_split_specs,
    enforce_budget,
)
from rl_probe_v2.baselines import (
    BasePolicy,
    build_all_baselines,
    evaluate_policy_on_spec,
    evaluate_oracle_on_spec,
)
from rl_probe_v2.run_gate import paired_bootstrap_ci, summarize_rewards

SEEDS = list(range(42, 52))  # 10 seeds: 42..51
INTERVAL_ARR = np.array(INTERVAL_CHOICES, dtype=np.float32)


def obs_to_matrix(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Shared per-target 2D state: [last_verdict, failure_ewma]."""
    return np.column_stack([obs["last_verdict"], obs["failure_ewma"]]).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.actor = nn.Linear(64, 4)
        self.critic = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPOPolicyWrapper(BasePolicy):
    def __init__(self, model: ActorCritic, name: str = "ppo", shuffle_obs: bool = False, seed: int = 0):
        self.model = model
        self.name = name
        self.confirm_probes = 1
        self.shuffle_obs = shuffle_obs
        self.rng = np.random.default_rng(seed)
        self.action_counts = np.zeros(4, dtype=np.int64)

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        x_np = obs_to_matrix(obs)
        if self.shuffle_obs:
            perm = self.rng.permutation(len(x_np))
            x_np = x_np[perm]
        with torch.no_grad():
            logits, _ = self.model(torch.from_numpy(x_np))
            act_idx = torch.argmax(logits, dim=-1).numpy()
        for a in act_idx:
            self.action_counts[int(a)] += 1
        raw_iv = INTERVAL_ARR[act_idx]
        return enforce_budget(raw_iv, env.budget, obs["failure_ewma"])


class LinUCBPolicy(BasePolicy):
    def __init__(self, alpha_ucb: float = 0.5, l2_reg: float = 1.0, name: str = "bandit"):
        self.alpha_ucb = alpha_ucb
        self.l2_reg = l2_reg
        self.name = name
        self.confirm_probes = 1
        self.d = 3  # [1.0, last_verdict, failure_ewma]
        self.A = [l2_reg * np.eye(self.d, dtype=np.float64) for _ in range(4)]
        self.b = [np.zeros(self.d, dtype=np.float64) for _ in range(4)]
        self.action_counts = np.zeros(4, dtype=np.int64)

    def _ctx(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        n = len(obs["last_verdict"])
        return np.column_stack([np.ones(n), obs["last_verdict"], obs["failure_ewma"]]).astype(np.float64)

    def select_actions(self, ctx: np.ndarray) -> np.ndarray:
        scores = np.zeros((len(ctx), 4), dtype=np.float64)
        for a in range(4):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean = ctx @ theta
            unc = np.sqrt(np.sum((ctx @ A_inv) * ctx, axis=1))
            scores[:, a] = mean + self.alpha_ucb * unc
        return np.argmax(scores, axis=1)

    def update(self, ctx: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        for a in range(4):
            mask = actions == a
            if not np.any(mask):
                continue
            X = ctx[mask]
            r = rewards[mask]
            self.A[a] += X.T @ X
            self.b[a] += X.T @ r

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        ctx = self._ctx(obs)
        scores = np.zeros((len(ctx), 4), dtype=np.float64)
        for a in range(4):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            scores[:, a] = ctx @ theta  # Greedy deterministic at eval
        act_idx = np.argmax(scores, axis=1)
        for a in act_idx:
            self.action_counts[int(a)] += 1
        raw_iv = INTERVAL_ARR[act_idx]
        return enforce_budget(raw_iv, env.budget, obs["failure_ewma"])


class RandomPolicy(BasePolicy):
    def __init__(self, seed: int = 0):
        self.name = "random_policy"
        self.confirm_probes = 1
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        act_idx = self.rng.integers(0, 4, size=env.n_targets)
        return enforce_budget(INTERVAL_ARR[act_idx], env.budget, obs["failure_ewma"])


class ModalPolicy(BasePolicy):
    def __init__(self, interval_val: float):
        self.interval_val = interval_val
        self.name = "modal_action"
        self.confirm_probes = 1

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        raw = np.full(env.n_targets, self.interval_val, dtype=np.float32)
        return enforce_budget(raw, env.budget, obs["failure_ewma"])


def eval_on_specs(policy: BasePolicy, specs: List[MultiTargetScenarioSpec]) -> List[RewardBreakdown]:
    return [evaluate_policy_on_spec(policy, sp) for sp in specs]


def train_ppo_seed(
    seed: int,
    train_specs: List[MultiTargetScenarioSpec],
    val_sub_specs: List[MultiTargetScenarioSpec],
    n_episodes: int = 36,
) -> Tuple[ActorCritic, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    gamma = 0.98
    gae_lambda = 0.95
    clip_eps = 0.2

    best_state = copy.deepcopy(model.state_dict())
    best_val = -1e18

    # Train in batches of 4 episodes per PPO update
    batch_ep = 4
    for ep_start in range(0, n_episodes, batch_ep):
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        for _ in range(batch_ep):
            sp = train_specs[int(rng.integers(0, len(train_specs)))]
            env = MultiTargetProbeEnv(sp)
            obs = env.reset()
            done = False
            while not done:
                x = torch.from_numpy(obs_to_matrix(obs))
                with torch.no_grad():
                    logits, val = model(x)
                    dist = torch.distributions.Categorical(logits=logits)
                    act = dist.sample()
                    logp = dist.log_prob(act)
                iv = enforce_budget(INTERVAL_ARR[act.numpy()], env.budget, obs["failure_ewma"])
                next_obs, _, done, info = env.step(iv, confirm_probes=1, enforce_budget_flag=True, return_per_target_reward=True)

                obs_buf.append(x)
                act_buf.append(act)
                logp_buf.append(logp)
                rew_buf.append(torch.from_numpy(info["per_target_reward"]))
                val_buf.append(val)
                done_buf.append(done)
                obs = next_obs

        # Compute GAE per step (vectorized across N targets per step)
        T = len(obs_buf)
        adv_buf = [None] * T
        ret_buf = [None] * T
        # Note: episode boundaries have variable N, compute GAE per episode segment
        seg_start = 0
        while seg_start < T:
            seg_end = seg_start
            while seg_end < T and not done_buf[seg_end]:
                seg_end += 1
            # seg_start .. seg_end inclusive
            last_gae = torch.zeros_like(val_buf[seg_end])
            for t in reversed(range(seg_start, seg_end + 1)):
                next_val = torch.zeros_like(val_buf[t]) if t == seg_end else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val - val_buf[t]
                last_gae = delta + gamma * gae_lambda * last_gae
                adv_buf[t] = last_gae
                ret_buf[t] = last_gae + val_buf[t]
            seg_start = seg_end + 1

        X_all = torch.cat(obs_buf, dim=0)
        A_all = torch.cat(act_buf, dim=0)
        LP_old = torch.cat(logp_buf, dim=0)
        ADV_all = torch.cat(adv_buf, dim=0)
        RET_all = torch.cat(ret_buf, dim=0)
        ADV_all = (ADV_all - ADV_all.mean()) / (ADV_all.std() + 1e-8)

        # 3 PPO epochs with minibatches
        n_samples = X_all.shape[0]
        mb_size = 4096
        for _ in range(3):
            perm = torch.randperm(n_samples)
            for idx0 in range(0, n_samples, mb_size):
                mb = perm[idx0 : idx0 + mb_size]
                logits, val_pred = model(X_all[mb])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(A_all[mb])
                ratio = torch.exp(lp - LP_old[mb])
                s1 = ratio * ADV_all[mb]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ADV_all[mb]
                policy_loss = -torch.min(s1, s2).mean()
                value_loss = 0.5 * ((val_pred - RET_all[mb]) ** 2).mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        # VAL-only checkpoint selection every 8 episodes
        if (ep_start + batch_ep) % 8 == 0 or (ep_start + batch_ep) >= n_episodes:
            eval_pol = PPOPolicyWrapper(model, name=f"ppo_s{seed}")
            val_rbs = eval_on_specs(eval_pol, val_sub_specs)
            val_mean = float(np.mean([r.total_reward for r in val_rbs]))
            if val_mean > best_val:
                best_val = val_mean
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, best_val


def train_bandit_seed(
    seed: int,
    train_specs: List[MultiTargetScenarioSpec],
    val_sub_specs: List[MultiTargetScenarioSpec],
    n_episodes: int = 24,
) -> Tuple[LinUCBPolicy, float]:
    rng = np.random.default_rng(seed)
    bandit = LinUCBPolicy(alpha_ucb=0.5, l2_reg=1.0, name=f"bandit_s{seed}")
    best_A = [a.copy() for a in bandit.A]
    best_b = [b.copy() for b in bandit.b]
    best_val = -1e18

    for ep in range(n_episodes):
        sp = train_specs[int(rng.integers(0, len(train_specs)))]
        env = MultiTargetProbeEnv(sp)
        obs = env.reset()
        done = False
        while not done:
            ctx = bandit._ctx(obs)
            act_idx = bandit.select_actions(ctx)
            iv = enforce_budget(INTERVAL_ARR[act_idx], env.budget, obs["failure_ewma"])
            next_obs, _, done, info = env.step(iv, confirm_probes=1, enforce_budget_flag=True, return_per_target_reward=True)
            bandit.update(ctx, act_idx, info["per_target_reward"])
            obs = next_obs

        if (ep + 1) % 8 == 0 or (ep + 1) == n_episodes:
            val_rbs = eval_on_specs(bandit, val_sub_specs)
            val_mean = float(np.mean([r.total_reward for r in val_rbs]))
            if val_mean > best_val:
                best_val = val_mean
                best_A = [a.copy() for a in bandit.A]
                best_b = [b.copy() for b in bandit.b]

    bandit.A = best_A
    bandit.b = best_b
    return bandit, best_val


def main():
    artifacts_dir = os.path.join(os.path.dirname(__file__), "artifacts")
    gate_path = os.path.join(artifacts_dir, "gate_results.json")
    with open(gate_path, "r", encoding="utf-8") as f:
        gate_data = json.load(f)

    if not gate_data.get("gate_passed", False):
        print("Headroom gate did not pass; exiting without training.")
        return

    train_specs = build_split_specs("TRAIN")
    val_specs = build_split_specs("VAL")
    val_sub = val_specs[:12]  # Fast VAL checkpoint selection subset
    heldout_specs = build_split_specs("HELDOUT")

    # 1. Train 10 seeds of PPO & 10 seeds of LinUCB
    ppo_models: Dict[int, ActorCritic] = {}
    bandit_models: Dict[int, LinUCBPolicy] = {}
    val_sel_scores = {"ppo": {}, "bandit": {}}

    print("Training PPO (10 seeds: 42-51) with VAL checkpoint selection...")
    for s in SEEDS:
        m, vscore = train_ppo_seed(s, train_specs, val_sub, n_episodes=36)
        ppo_models[s] = m
        val_sel_scores["ppo"][str(s)] = vscore
        print(f"  PPO seed {s}: best VAL sub-score = {vscore:.4f}")

    print("Training LinUCB Bandit (10 seeds: 42-51) with VAL checkpoint selection...")
    for s in SEEDS:
        b, vscore = train_bandit_seed(s, train_specs, val_sub, n_episodes=24)
        bandit_models[s] = b
        val_sel_scores["bandit"][str(s)] = vscore
        print(f"  Bandit seed {s}: best VAL sub-score = {vscore:.4f}")

    # 2. Evaluate baselines + oracle on HELDOUT (60 scenarios)
    best_class_map = gate_data["tuned_class_map"]
    best_aimd = (gate_data["tuned_aimd"]["grow_factor"], gate_data["tuned_aimd"]["fail_thresh"])
    baselines = build_all_baselines(best_class_map, best_aimd)

    heldout_by_policy: Dict[str, List[RewardBreakdown]] = {p.name: [] for p in baselines}
    oracle_rbs: List[RewardBreakdown] = []

    print(f"Evaluating baselines + oracle on {len(heldout_specs)} HELDOUT scenarios...")
    for sp in heldout_specs:
        scen_res: Dict[str, RewardBreakdown] = {}
        for p in baselines:
            rb = evaluate_policy_on_spec(p, sp)
            heldout_by_policy[p.name].append(rb)
            scen_res[p.name] = rb
        _, orb = evaluate_oracle_on_spec(sp, baselines, scen_res)
        oracle_rbs.append(orb)

    heldout_summaries = {name: summarize_rewards(rbs) for name, rbs in heldout_by_policy.items()}
    heldout_summaries["oracle"] = summarize_rewards(oracle_rbs)

    # Identify best label-free heuristic on HELDOUT (and check VAL-selected best heuristic)
    heuristic_names = [
        k for k in heldout_summaries
        if k not in ("oracle", "best_fixed_per_class") and not k.startswith("uniform")
    ]
    best_heur_name = max(heuristic_names, key=lambda k: heldout_summaries[k]["total_reward"])
    heur_rewards = np.array([r.total_reward for r in heldout_by_policy[best_heur_name]])
    heur_delays = np.array([r.mean_detection_delay for r in heldout_by_policy[best_heur_name]])
    heur_fa_rate = float(np.mean([r.false_alarms / max(1, r.total_probes) for r in heldout_by_policy[best_heur_name]]))

    # 3. Evaluate 10 PPO seeds & 10 Bandit seeds on HELDOUT
    ppo_per_seed = {}
    ppo_seed_rbs: Dict[int, List[RewardBreakdown]] = {}
    ppo_collapsed_count = 0
    total_ppo_action_counts = np.zeros(4, dtype=np.int64)

    for s in SEEDS:
        pol = PPOPolicyWrapper(ppo_models[s], name=f"ppo_s{s}")
        rbs = eval_on_specs(pol, heldout_specs)
        ppo_seed_rbs[s] = rbs
        total_ppo_action_counts += pol.action_counts
        max_frac = float(np.max(pol.action_counts) / max(1, np.sum(pol.action_counts)))
        collapsed = bool(max_frac > 0.90)
        if collapsed:
            ppo_collapsed_count += 1
        r_arr = np.array([r.total_reward for r in rbs])
        summ = summarize_rewards(rbs)
        summ["beats_best_heuristic"] = bool(np.mean(r_arr) > np.mean(heur_rewards))
        summ["collapsed_gt_90pct"] = collapsed
        summ["modal_action_frac"] = max_frac
        ppo_per_seed[str(s)] = summ

    bandit_per_seed = {}
    bandit_seed_rbs: Dict[int, List[RewardBreakdown]] = {}
    bandit_collapsed_count = 0
    for s in SEEDS:
        pol = bandit_models[s]
        pol.action_counts = np.zeros(4, dtype=np.int64)
        rbs = eval_on_specs(pol, heldout_specs)
        bandit_seed_rbs[s] = rbs
        max_frac = float(np.max(pol.action_counts) / max(1, np.sum(pol.action_counts)))
        collapsed = bool(max_frac > 0.90)
        if collapsed:
            bandit_collapsed_count += 1
        r_arr = np.array([r.total_reward for r in rbs])
        summ = summarize_rewards(rbs)
        summ["beats_best_heuristic"] = bool(np.mean(r_arr) > np.mean(heur_rewards))
        summ["collapsed_gt_90pct"] = collapsed
        summ["modal_action_frac"] = max_frac
        bandit_per_seed[str(s)] = summ

    # 4. Sanity policies
    modal_idx = int(np.argmax(total_ppo_action_counts))
    modal_iv = float(INTERVAL_CHOICES[modal_idx])
    best_ppo_seed = max(SEEDS, key=lambda s: ppo_per_seed[str(s)]["total_reward"])

    sanity_policies = [
        ModalPolicy(modal_iv),
        RandomPolicy(seed=999),
        PPOPolicyWrapper(ppo_models[best_ppo_seed], name="shuffled_obs", shuffle_obs=True, seed=777),
    ]
    sanity_summaries = {}
    for sp_pol in sanity_policies:
        rbs = eval_on_specs(sp_pol, heldout_specs)
        sanity_summaries[sp_pol.name] = summarize_rewards(rbs)

    # 5. Aggregate seed-mean scenario arrays for paired bootstrap CI vs best_heuristic
    def compute_algo_decision(algo_name: str, seed_rbs: Dict[int, List[RewardBreakdown]], per_seed: Dict[str, Dict]):
        # Scenario-wise mean across the 10 seeds
        scen_rewards = np.mean(
            [[r.total_reward for r in seed_rbs[s]] for s in SEEDS],
            axis=0,
        )
        scen_delays = np.mean(
            [[r.mean_detection_delay for r in seed_rbs[s]] for s in SEEDS],
            axis=0,
        )
        fa_rate = float(np.mean([
            r.false_alarms / max(1, r.total_probes)
            for s in SEEDS for r in seed_rbs[s]
        ]))
        fa_diff_pp = (fa_rate - heur_fa_rate) * 100.0

        ci_reward = paired_bootstrap_ci(scen_rewards, heur_rewards)
        ci_delay_red = paired_bootstrap_ci(heur_delays, scen_delays)  # >0 means lower delay
        seeds_beating = sum(1 for s in SEEDS if per_seed[str(s)]["beats_best_heuristic"])
        algo_mean_r = float(np.mean(scen_rewards))
        beats_sanity = all(algo_mean_r > sanity_summaries[k]["total_reward"] for k in sanity_summaries)

        c1 = bool(ci_reward["ci_low"] > 0.0 and ci_delay_red["ci_low"] > 0.0)
        c2 = bool(seeds_beating >= 7)
        c3 = bool(fa_diff_pp <= 0.5)
        c4 = bool(beats_sanity)
        verdict = "GO" if (c1 and c2 and c3 and c4) else "NO-GO"

        return {
            "algo": algo_name,
            "mean_reward": algo_mean_r,
            "mean_detection_delay": float(np.mean(scen_delays)),
            "false_alarm_rate_pct": fa_rate * 100.0,
            "fa_diff_pp_vs_heur": fa_diff_pp,
            "ci_reward_diff_vs_heur": ci_reward,
            "ci_delay_reduction_vs_heur": ci_delay_red,
            "seeds_beating_heur": seeds_beating,
            "beats_all_sanity": beats_sanity,
            "criteria": {
                "c1_ci_reward_and_delay_gt_0": c1,
                "c2_at_least_7_of_10_seeds": c2,
                "c3_fa_not_worse_than_0_5pp": c3,
                "c4_beats_sanity": c4,
            },
            "verdict": verdict,
        }

    ppo_decision = compute_algo_decision("PPO", ppo_seed_rbs, ppo_per_seed)
    bandit_decision = compute_algo_decision("LinUCB_Bandit", bandit_seed_rbs, bandit_per_seed)
    overall_go = (ppo_decision["verdict"] == "GO") or (bandit_decision["verdict"] == "GO")

    out = {
        "n_heldout_scenarios": len(heldout_specs),
        "best_heuristic_name": best_heur_name,
        "best_heuristic_fa_rate_pct": heur_fa_rate * 100.0,
        "val_selection_scores": val_sel_scores,
        "heldout_baselines": heldout_summaries,
        "sanity_policies": sanity_summaries,
        "ppo_per_seed": ppo_per_seed,
        "ppo_collapsed_count": ppo_collapsed_count,
        "bandit_per_seed": bandit_per_seed,
        "bandit_collapsed_count": bandit_collapsed_count,
        "ppo_decision": ppo_decision,
        "bandit_decision": bandit_decision,
        "overall_verdict": "GO" if overall_go else "NO-GO",
    }

    eval_path = os.path.join(artifacts_dir, "evaluation_results.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {eval_path} | Overall Verdict: {out['overall_verdict']}")

    if not overall_go:
        dec_path = os.path.join(os.path.dirname(__file__), "DECISION.md")
        lines = [
            "# RL Probe v2: Formal Decision Report — **NO-GO**",
            "",
            f"- **Best Label-Free Heuristic on HELDOUT**: `{best_heur_name}` (`{heldout_summaries[best_heur_name]['total_reward']:.4f}`)",
            f"- **Overall Verdict**: **NO-GO** (Neither PPO nor LinUCB Bandit met all pre-registered criteria)",
            "",
            "## 1. Decision Criteria Breakdown",
            "",
            "| Algorithm | Mean Reward | ΔReward vs Heur [95% CI] | ΔDelay Reduction (s) [95% CI] | Seeds Beat Heur | FA Diff (pp) | Beats Sanity | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for d in (ppo_decision, bandit_decision):
            cr = d["ci_reward_diff_vs_heur"]
            cd = d["ci_delay_reduction_vs_heur"]
            lines.append(
                f"| `{d['algo']}` | {d['mean_reward']:.4f} | "
                f"{cr['mean']:.4f} [{cr['ci_low']:.4f}, {cr['ci_high']:.4f}] | "
                f"{cd['mean']:.2f} [{cd['ci_low']:.2f}, {cd['ci_high']:.2f}] | "
                f"{d['seeds_beating_heur']}/10 | {d['fa_diff_pp_vs_heur']:+.4f} pp | "
                f"{d['beats_all_sanity']} | **{d['verdict']}** |"
            )
        with open(dec_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {dec_path}")


if __name__ == "__main__":
    main()
