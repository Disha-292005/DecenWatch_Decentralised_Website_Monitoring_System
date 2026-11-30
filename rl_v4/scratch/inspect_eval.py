import json

with open("rl_v4/artifacts/evaluation_results.json", "r") as f:
    d = json.load(f)

for tm_name in ["main_threat_model", "stress_threat_model"]:
    tm = d[tm_name]
    print("=" * 80)
    print("THREAT MODEL:", tm_name)
    print("=" * 80)
    print("Static Defaults: Rew = {:.4f}".format(tm["static_defaults"]["mean_reward"]))
    print("Best Static: Rew = {:.4f}".format(tm["best_static"]["mean_reward"]))
    print("PID: Rew = {:.4f}".format(tm["pid_controller"]["mean_reward"]))
    print("Per-Attack Static: Rew = {:.4f}".format(tm["per_attack_static"]["mean_reward"]))
    print("Contextual Bandit (10 seeds): Rew = {:.4f}".format(tm["contextual_bandit"]["mean_reward"]))
    print("PPO Discrete (10 seeds): Rew = {:.4f}, CI = [{:.4f}, {:.4f}]".format(
        tm["ppo_discrete"]["mean_reward"], tm["ppo_discrete"]["ci_95"][0], tm["ppo_discrete"]["ci_95"][1]))
    print("PPO Continuous (10 seeds): Rew = {:.4f}, CI = [{:.4f}, {:.4f}]".format(
        tm["ppo_continuous"]["mean_reward"], tm["ppo_continuous"]["ci_95"][0], tm["ppo_continuous"]["ci_95"][1]))
    print("Oracle: Rew = {:.4f}, CI = [{:.4f}, {:.4f}]".format(
        tm["oracle"]["mean_reward"], tm["oracle"]["ci_95"][0], tm["oracle"]["ci_95"][1]))

    print("\nPPO Discrete Per Seed:")
    for seed, v in sorted(tm["ppo_discrete"]["per_seed"].items(), key=lambda x: int(x[0])):
        print("  Seed {:2s}: Rew = {:.4f}, AttThresh = {:.4f}, HFQ = {:.6f}, WorstHonest = {:.4f}, Beat = {}, Collapsed = {} ({:.1%})".format(
            seed, v["mean_reward"], v["mean_attacker_above_threshold"], v["mean_honest_fq"],
            v["worst_honest_node_flag_rate"], v["beat_static"], v["collapsed"], v["max_profile_fraction"]))

    print("\nPPO Continuous Per Seed:")
    for seed, v in sorted(tm["ppo_continuous"]["per_seed"].items(), key=lambda x: int(x[0])):
        print("  Seed {:2s}: Rew = {:.4f}, AttThresh = {:.4f}, HFQ = {:.6f}, WorstHonest = {:.4f}, Beat = {}, Collapsed = {} ({:.1%})".format(
            seed, v["mean_reward"], v["mean_attacker_above_threshold"], v["mean_honest_fq"],
            v["worst_honest_node_flag_rate"], v["beat_static"], v["collapsed"], v["max_profile_fraction"]))

print("\n" + "=" * 80)
print("SANITY RUNS:")
print("=" * 80)
for k, v in d["sanity_runs"].items():
    print("  {}: Rew = {:.4f}, Containment = {:.4f}".format(k, v["mean_reward"], v["mean_containment"]))

print("\n" + "=" * 80)
print("ROBUSTNESS SCALING:")
print("=" * 80)
for k, v in d["robustness"].items():
    print("  {}: Static Rew = {:.4f}, PPO Rew = {:.4f}".format(k, v["static_mean_reward"], v["ppo_mean_reward"]))
