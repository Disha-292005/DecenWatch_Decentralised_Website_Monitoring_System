"""
rl_v4/train_ppo.py

Vectorized Proximal Policy Optimization (PPO) Training Module:
- Supports both Discrete (16 profiles) and Continuous action spaces
- Small 64x64 MLP Actor-Critic network (< 0.1 ms inference)
- Generalized Advantage Estimation (GAE) with gamma=0.99, lambda=0.95
- Orthogonal layer initialization, gradient clipping (max_norm=0.5)
- Learning rate 3e-4, Adam optimizer, entropy coefficient 0.01
- Saves checkpoints every 50k steps to rl_v4/artifacts/checkpoints/
- Logs learning curves (total reward, containment, false quarantine, entropy)
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import (
    DecenWatchEnvV4,
    ScenarioConfig,
    build_scenario_config,
    ThreatModel,
    ACTION_PROFILES,
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
)
from rl_v4.models import DiscreteActorCritic, ContinuousActorCritic, OBS_DIM, NUM_PROFILES

TRAIN_ATTACKS = [
    "blatant",
    "flapping",
    "periodic_onoff",
    "reactive",
    "slow_poison",
    "subtle_drift",
    "flaky_only",
    "honest_only",
]


def _subproc_worker(pipe, parent_pipe, discrete_actions: bool, seed: int):
    parent_pipe.close()
    import sys
    from rl.train_detector_v3 import PlattCalibrator
    sys.modules['__main__'].PlattCalibrator = PlattCalibrator
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    env = DecenWatchEnvV4(discrete_actions=discrete_actions)
    rng = np.random.default_rng(seed)

    while True:
        try:
            cmd, data = pipe.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                done = bool(terminated or truncated)
                if done:
                    ep_seed = int(rng.integers(1000, 1500))
                    att_role = rng.choice(TRAIN_ATTACKS)
                    cfg = build_scenario_config(ep_seed, att_role, ThreatModel.REPUTATION_ONLY)
                    if att_role == "subtle_drift":
                        cfg.attack_params["subtle_variant"] = rng.choice(["failure_only", "both"])
                    elif att_role == "reactive":
                        cfg.attack_params["margin"] = rng.choice([0.05, 0.30])
                    obs, _ = env.reset(cfg)
                pipe.send((obs, reward, done, info))
            elif cmd == "reset":
                ep_seed = int(rng.integers(1000, 1500))
                att_role = rng.choice(TRAIN_ATTACKS)
                cfg = build_scenario_config(ep_seed, att_role, ThreatModel.REPUTATION_ONLY)
                if att_role == "subtle_drift":
                    cfg.attack_params["subtle_variant"] = rng.choice(["failure_only", "both"])
                elif att_role == "reactive":
                    cfg.attack_params["margin"] = rng.choice([0.05, 0.30])
                obs, _ = env.reset(cfg)
                pipe.send(obs)
            elif cmd == "close":
                break
        except (EOFError, KeyboardInterrupt):
            break


class SubprocVectorEnv:
    """Multiprocess vectorized environment manager advancing N parallel workers simultaneously."""
    def __init__(self, num_envs: int, discrete_actions: bool = True, base_seed: int = 1000):
        self.num_envs = num_envs
        self.discrete_actions = discrete_actions
        self.pipes = []
        self.procs = []

        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        for i in range(num_envs):
            p_pipe, c_pipe = ctx.Pipe()
            p = ctx.Process(
                target=_subproc_worker,
                args=(c_pipe, p_pipe, discrete_actions, base_seed + i * 17),
                daemon=True,
            )
            p.start()
            c_pipe.close()
            self.pipes.append(p_pipe)
            self.procs.append(p)

    def reset_all(self) -> np.ndarray:
        for p in self.pipes:
            p.send(("reset", None))
        obs_list = [p.recv() for p in self.pipes]
        return np.array(obs_list, dtype=np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        results = [p.recv() for p in self.pipes]
        next_obs = np.array([r[0] for r in results], dtype=np.float32)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.bool_)
        infos = [r[3] for r in results]
        return next_obs, rewards, dones, infos

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=1.0)


class VectorEnvManager:
    """Synchronous vectorized environment manager across N environments."""
    def __init__(self, num_envs: int, discrete_actions: bool = True, base_seed: int = 1000):
        self.num_envs = num_envs
        self.discrete_actions = discrete_actions
        self.base_seed = base_seed
        self.envs = [DecenWatchEnvV4(discrete_actions=discrete_actions) for _ in range(num_envs)]
        self.rng = np.random.default_rng(base_seed)

    def _sample_train_scenario(self, idx: int) -> ScenarioConfig:
        seed = int(self.rng.integers(1000, 1500))
        att_role = self.rng.choice(TRAIN_ATTACKS)
        cfg = build_scenario_config(seed, att_role, ThreatModel.REPUTATION_ONLY)
        if att_role == "subtle_drift":
            cfg.attack_params["subtle_variant"] = self.rng.choice(["failure_only", "both"])
        elif att_role == "reactive":
            cfg.attack_params["margin"] = self.rng.choice([0.05, 0.30])
        return cfg

    def reset_all(self) -> np.ndarray:
        obs_list = []
        for i, env in enumerate(self.envs):
            sc = self._sample_train_scenario(i)
            obs, _ = env.reset(sc)
            obs_list.append(obs)
        return np.array(obs_list, dtype=np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        next_obs_list = []
        rewards = []
        dones = []
        infos = []

        for i, (env, act) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            if done:
                # Auto-reset environment with a fresh scenario
                new_sc = self._sample_train_scenario(i)
                reset_obs, _ = env.reset(new_sc)
                next_obs_list.append(reset_obs)
            else:
                next_obs_list.append(obs)

            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return (
            np.array(next_obs_list, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos,
        )

    def close(self):
        pass


def decode_continuous_action(raw_act: np.ndarray) -> np.ndarray:
    raw_act = np.asarray(raw_act, dtype=np.float32).flatten()
    alpha = float(np.clip(DEFAULT_ALPHA + raw_act[0] * 0.15, 0.05, 0.50))
    off_h = float(np.clip(raw_act[1] * 0.10, -0.20, 0.20))
    off_s = float(np.clip(raw_act[2] * 0.10, -0.20, 0.20))
    off_f = float(np.clip(raw_act[3] * 0.10, -0.20, 0.20))
    return np.array([alpha, off_h, off_s, off_f], dtype=np.float32)


def train_ppo(
    mode: str = "discrete",
    seed: int = 42,
    total_steps: int = 500000,
    num_envs: int = 8,
    rollout_len: int = 128,
    num_epochs: int = 4,
    minibatch_size: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.20,
    ent_coef: float = 0.01,
    vf_coef: float = 0.50,
    max_grad_norm: float = 0.50,
    checkpoint_interval: int = 50000,
    artifacts_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs full PPO training loop for specified seed and mode."""
    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    if artifacts_dir is None:
        artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    chkpt_dir = os.path.join(artifacts_dir, "checkpoints", f"ppo_{mode}_seed{seed}")
    os.makedirs(chkpt_dir, exist_ok=True)
    usage_dir = os.path.join(artifacts_dir, "profile_usage")
    os.makedirs(usage_dir, exist_ok=True)

    discrete = (mode == "discrete")
    vec_env = SubprocVectorEnv(num_envs=num_envs, discrete_actions=discrete, base_seed=1000 + seed * 10)

    # Policy initialization
    if discrete:
        agent = DiscreteActorCritic(obs_dim=OBS_DIM, action_dim=NUM_PROFILES)
    else:
        agent = ContinuousActorCritic(obs_dim=OBS_DIM, action_dim=4)

    optimizer = optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    # Rollout buffers
    batch_size = num_envs * rollout_len
    obs_buffer = torch.zeros((rollout_len, num_envs, OBS_DIM))
    if discrete:
        action_buffer = torch.zeros((rollout_len, num_envs), dtype=torch.long)
    else:
        action_buffer = torch.zeros((rollout_len, num_envs, 4), dtype=torch.float32)
    logprob_buffer = torch.zeros((rollout_len, num_envs))
    reward_buffer = torch.zeros((rollout_len, num_envs))
    done_buffer = torch.zeros((rollout_len, num_envs))
    value_buffer = torch.zeros((rollout_len, num_envs))

    # Metric tracking
    logs = []
    global_step = 0
    next_chkpt_step = checkpoint_interval
    curr_obs = torch.tensor(vec_env.reset_all(), dtype=torch.float32)
    curr_done = torch.zeros(num_envs, dtype=torch.float32)
    profile_counts = np.zeros(NUM_PROFILES, dtype=np.int64)

    start_time = time.time()
    num_updates = total_steps // batch_size

    print(f"Starting PPO training: mode={mode}, seed={seed}, total_steps={total_steps}, batch_size={batch_size}, updates={num_updates}")

    for update in range(1, num_updates + 1):
        # 1. Collect rollout
        step_containments = []
        step_honest_fqs = []
        step_flaky_fqs = []

        for step in range(rollout_len):
            global_step += num_envs
            obs_buffer[step] = curr_obs
            done_buffer[step] = curr_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(curr_obs)
                value_buffer[step] = value.flatten()
            action_buffer[step] = action
            logprob_buffer[step] = logprob

            # Convert action for env step
            if discrete:
                env_actions = action.cpu().numpy()
                for a in env_actions:
                    if 0 <= a < NUM_PROFILES:
                        profile_counts[a] += 1
            else:
                raw_acts = action.cpu().numpy()
                env_actions = np.array([decode_continuous_action(a) for a in raw_acts], dtype=np.float32)
                # Map to closest discrete profile for histogram tracking
                for a in env_actions:
                    diffs = [abs(a[0] - p["alpha"]) + abs((a[1] - DEFAULT_HEALTHY_T) - p["offset"]) for p in ACTION_PROFILES]
                    closest_idx = int(np.argmin(diffs))
                    profile_counts[closest_idx] += 1

            next_obs, reward, done, infos = vec_env.step(env_actions)
            reward_buffer[step] = torch.tensor(reward, dtype=torch.float32)
            curr_obs = torch.tensor(next_obs, dtype=torch.float32)
            curr_done = torch.tensor(done, dtype=torch.float32)

            for info in infos:
                step_containments.append(info.get("containment", 0.0))
                step_honest_fqs.append(info.get("honest_false_quar", 0.0))
                step_flaky_fqs.append(info.get("flaky_false_quar", 0.0))
                step_honest_fqs.append(info.get("honest_false_quar", 0.0))
                step_flaky_fqs.append(info.get("flaky_false_quar", 0.0))

        # 2. Compute GAE Advantages
        with torch.no_grad():
            next_value = agent.get_value(curr_obs).reshape(1, -1)
            advantages = torch.zeros_like(reward_buffer)
            lastgaelam = 0
            for t in reversed(range(rollout_len)):
                if t == rollout_len - 1:
                    nextnonterminal = 1.0 - curr_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buffer[t + 1]
                    nextvalues = value_buffer[t + 1]
                delta = reward_buffer[t] + gamma * nextvalues * nextnonterminal - value_buffer[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + value_buffer

        # Flatten rollout buffers for minibatch updates
        b_obs = obs_buffer.reshape(-1, OBS_DIM)
        b_logprobs = logprob_buffer.reshape(-1)
        if discrete:
            b_actions = action_buffer.reshape(-1)
        else:
            b_actions = action_buffer.reshape(-1, 4)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = value_buffer.reshape(-1)

        # 3. PPO Update Epochs
        b_inds = np.arange(batch_size)
        clipfracs = []
        approx_kls = []
        entropies = []

        for epoch in range(num_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    approx_kls.append(approx_kl.item())
                    clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())

                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                # Entropy loss
                entropy_loss = entropy.mean()
                entropies.append(entropy_loss.item())

                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

        # 4. Checkpoint & Logging
        mean_rew = float(reward_buffer.mean().item())
        mean_cnt = float(np.mean(step_containments))
        mean_h_fq = float(np.mean(step_honest_fqs))
        mean_f_fq = float(np.mean(step_flaky_fqs))
        mean_ent = float(np.mean(entropies))

        log_entry = {
            "update": update,
            "global_step": global_step,
            "mean_reward": mean_rew,
            "mean_containment": mean_cnt,
            "mean_honest_fq": mean_h_fq,
            "mean_flaky_fq": mean_f_fq,
            "entropy": mean_ent,
            "approx_kl": float(np.mean(approx_kls)),
            "fps": int(global_step / (time.time() - start_time + 1e-6)),
        }
        logs.append(log_entry)

        if global_step >= next_chkpt_step or update == num_updates:
            chkpt_path = os.path.join(chkpt_dir, f"model_step_{global_step}.pt")
            torch.save(agent.state_dict(), chkpt_path)
            next_chkpt_step += checkpoint_interval

        if update % 20 == 0 or update == num_updates:
            print(f"[{mode.upper()} Seed {seed}] Step {global_step:7d}/{total_steps} | "
                  f"Rew: {mean_rew:6.2f} | Cont: {mean_cnt:.3f} | HFQ: {mean_h_fq:.4f} | "
                  f"Ent: {mean_ent:.3f} | FPS: {log_entry['fps']}")

    # Save final model, learning curves (JSON & CSV), and profile usage
    final_model_path = os.path.join(artifacts_dir, f"ppo_{mode}_seed{seed}_final.pt")
    torch.save(agent.state_dict(), final_model_path)
    
    log_path = os.path.join(artifacts_dir, f"ppo_{mode}_seed{seed}_log.json")
    with open(log_path, "w") as f:
        json.dump(logs, f, indent=2)

    csv_path = os.path.join(artifacts_dir, f"ppo_{mode}_seed{seed}_learning_curve.csv")
    with open(csv_path, "w") as f:
        f.write("update,global_step,mean_reward,mean_containment,mean_honest_fq,mean_flaky_fq,entropy,approx_kl,fps\n")
        for le in logs:
            f.write(f"{le['update']},{le['global_step']},{le['mean_reward']},{le['mean_containment']},"
                    f"{le['mean_honest_fq']},{le['mean_flaky_fq']},{le['entropy']},{le['approx_kl']},{le['fps']}\n")

    usage_path = os.path.join(usage_dir, f"ppo_{mode}_seed{seed}_train_profile_usage.json")
    tot_actions = max(1, int(np.sum(profile_counts)))
    usage_data = {
        "mode": mode,
        "seed": seed,
        "total_actions": tot_actions,
        "profile_counts": [int(c) for c in profile_counts],
        "profile_fractions": [float(c / tot_actions) for c in profile_counts],
        "max_profile_fraction": float(np.max(profile_counts) / tot_actions),
        "collapsed": bool((np.max(profile_counts) / tot_actions) > 0.90),
    }
    with open(usage_path, "w") as f:
        json.dump(usage_data, f, indent=2)

    vec_env.close()

    return {
        "mode": mode,
        "seed": seed,
        "final_model_path": final_model_path,
        "log_path": log_path,
        "csv_path": csv_path,
        "usage_path": usage_path,
        "agent": agent,
        "logs": logs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["discrete", "continuous"], default="discrete")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-steps", type=int, default=500000)
    parser.add_argument("--num-envs", type=int, default=8)
    args = parser.parse_args()

    train_ppo(mode=args.mode, seed=args.seed, total_steps=args.total_steps, num_envs=args.num_envs)
