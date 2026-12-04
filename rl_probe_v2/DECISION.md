# RL Probe v2: Formal Decision Report — **NO-GO**

- **Best Label-Free Heuristic on HELDOUT**: `aimd` (`-31.2629`)
- **Overall Verdict**: **NO-GO** (Neither PPO nor LinUCB Bandit met all pre-registered criteria)

## 1. Decision Criteria Breakdown

| Algorithm | Mean Reward | ΔReward vs Heur [95% CI] | ΔDelay Reduction (s) [95% CI] | Seeds Beat Heur | FA Diff (pp) | Beats Sanity | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PPO` | -33.2217 | -1.9588 [-2.1906, -1.7466] | -2.13 [-2.35, -1.92] | 0/10 | +0.0048 pp | False | **NO-GO** |
| `LinUCB_Bandit` | -33.6647 | -2.4018 [-2.6179, -2.1731] | -1.57 [-1.73, -1.41] | 0/10 | +0.0017 pp | False | **NO-GO** |
