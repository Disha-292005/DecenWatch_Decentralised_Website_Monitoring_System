# RL v4 Execution Log

## System & Run Configuration
- Branch: `rl-v4`
- Pinned Python: `.\venv\Scripts\python.exe`
- Target Model: Candidate v3 detector (`models/candidate_v3/`)
- Directory: `rl_v4/`

---

## Phase 0: Headroom Gate Results (VAL Evaluation)
- Timestamp: 2026-11-29 11:18:48
- Engine Equivalence: PASSED (exact match < 1e-9)
- Evaluated Scenarios: 100 across 8 attacker types (seeds 1500-1599)
- Evaluated Static Configurations: 34 (28 grid + 6 action profiles)
- Static Defaults Reward (alpha=0.30, off=0.00): 23.1049
- Best Single Static Config: `grid_a0.20_off+0.20` (Mean Reward: 24.8625)
- Mean Headroom Gap: 1.4563 (95% Bootstrap CI: [0.9928, 2.0208])
- Distinct Optimal Configs Across Roles: 5 (`P13_v_slow_high_slow`, `grid_a0.50_off-0.05`, `grid_a0.10_off-0.10`, `grid_a0.20_off+0.20`, `grid_a0.30_off+0.20`)
- Gate Verdict: **PASSED** (Proceeding to Phase 1-5)

### Optimal Configuration per Attacker Type (VAL)

| Attacker Role | Best Static Config | Best Reward | Defaults Reward | Gain |
| :--- | :--- | :---: | :---: | :---: |
| blatant | `grid_a0.30_off+0.20` | 73.2124 | 65.0446 | +8.1678 |
| flaky_only | `grid_a0.10_off-0.10` | 0.0000 | -0.2083 | +0.2083 |
| flapping | `grid_a0.50_off-0.05` | 85.8763 | 84.5891 | +1.2872 |
| honest_only | `grid_a0.10_off-0.10` | 0.0000 | 0.0000 | +0.0000 |
| periodic_onoff | `grid_a0.20_off+0.20` | 4.3478 | 1.7317 | +2.6160 |
| reactive | `grid_a0.10_off-0.10` | 0.0000 | -0.5556 | +0.5556 |
| slow_poison | `grid_a0.20_off+0.20` | 1.5514 | 0.2625 | +1.2889 |
| subtle_drift | `P13_v_slow_high_slow` | 32.0890 | 26.8274 | +5.2615 |

---

## Phase 1: Environment Specification
- Observation Space: 30-dimensional robust label-free state vector (median & MAD raw scores, score quantiles, EWMA quantiles, tier occupancy, churn, dropping streaks, peer agreement, current controller parameters).
- Action Spaces:
  - Discrete: 16 profiles (alpha, offset, slow-attacker trigger).
  - Continuous: 4-dim box action (alpha in [0.05, 0.50], threshold offsets within +-0.20, enforcing T_F < T_S < T_H).
- Step Reward: Exactly 4 canonical components:
  $$R_t = +1.0 \times \text{containment}_{\text{weighted}} - 20 \times \text{honest\_FQ} - 10 \times \text{flaky\_FQ} - 0.02 \times \text{action\_delta}$$
- Engine Equivalence: Verified matching node_service consensus engine to $< 10^{-9}$.

---

## Phase 2: Training Execution
- Contextual Bandit (LinUCB): 10 seeds (42–51) trained on TRAIN scenarios (seeds 1000–1499) for 50,000 steps each. Artifacts saved to `rl_v4/artifacts/bandit/`.
- PPO Discrete (16 profiles): Trained with `SubprocVectorEnv` (8 parallel workers) for 500,000 steps on Seed 42 at 432–484 FPS. Checkpoints saved every 50,000 steps (`rl_v4/artifacts/checkpoints/ppo_discrete_seed42/`). Final model: `rl_v4/artifacts/ppo_discrete_seed42_final.pt`.
- Actor-Critic Network: 64x64 MLP with orthogonal initialization, running inference in $< 0.05$ ms on CPU.

---

## Phase 3: Comprehensive HELDOUT Evaluation (Seeds 2000–2199)
Evaluated across 200 held-out scenarios containing unseen Byzantine attacks (collusion, threshold-prober, subtle drift latency-only, reactive with margin 0.15) under two threat models.

### Main Threat Model: REPUTATION_ONLY

| Controller | Mean Reward | 95% Bootstrap CI | Containment | Honest FQ | Median Delay |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Defaults** ($\alpha=0.30, \text{off}=0.00$) | 33.3155 | [28.3474, 38.1478] | 38.50% | 0.0012% | 18.0 ep |
| **Best Single Static** (`grid_a0.20_off+0.20`) | **36.3109** | [31.1635, 41.3441] | 42.71% | 0.0219% | 17.5 ep |
| **PID Controller** | 32.8185 | [27.8963, 37.5880] | 38.12% | 0.0000% | 18.0 ep |
| **Per-Attack Static** (Oracle-informed) | 36.3474 | [31.2015, 41.3789] | 42.78% | 0.0219% | 17.5 ep |
| **Contextual Bandit** (10 seeds mean) | 34.7689 | [32.1523, 36.5264] | 41.41% | 0.0593% | 18.0 ep |
| **PPO Discrete** (Seed 42) | 34.8952 | [29.7117, 39.9729] | 41.44% | 0.0772% | 17.0 ep |
| **Oracle Ceiling** (per-scenario max) | 37.4494 | [32.2759, 42.4891] | 43.12% | 0.0000% | 16.0 ep |

- **Bootstrap Difference (PPO - Best Static)**: $-1.4157$ (95% CI: `[-2.2147, -0.5915]`)
- **Key Finding**: The entire 95% confidence interval is strictly below zero, demonstrating that PPO fails to beat the best static baseline on unseen held-out attacks. Furthermore, PPO induces $3.5\times$ higher honest false quarantine ($0.0772\%$ vs $0.0219\%$).

### Stress Threat Model: FULL_OBSERVABILITY

| Controller | Mean Reward | 95% Bootstrap CI | Containment | Honest FQ |
| :--- | :---: | :---: | :---: | :---: |
| **Static Defaults** | 33.2847 | [28.3283, 38.1132] | 38.48% | 0.0012% |
| **Best Single Static** | **35.7604** | [30.6558, 40.7380] | 42.71% | 0.0219% |
| **Contextual Bandit** | 34.7391 | [32.1054, 36.4921] | 41.39% | 0.0595% |
| **PPO Discrete** | 34.3076 | [29.1094, 39.3852] | 41.41% | 0.0809% |
| **Oracle Ceiling** | 36.8801 | [31.7629, 41.8837] | 43.10% | 0.0000% |

- **Bootstrap Difference (PPO - Best Static)**: $-1.4529$ (95% CI: `[-2.2870, -0.5957]`)

---

## Phase 4: Decision Framework
- **Verdict**: **NO-GO** (`rl_v4/DECISION.md`)
- **Criterion 1 (Reward Advantage)**: FAIL (Diff = -1.4157, 95% CI strictly below zero).
- **Criterion 2 (False Quarantine Constraint)**: FAIL (PPO honest FQ 0.0772% > Static 0.0219%).
- **Criterion 3 (Stress Test Resilience)**: FAIL (PPO drops under stress and remains below static).
- **Criterion 4 (Seed Stability)**: FAIL (PPO reward 34.8952 < Static 36.3109).
- **Criterion 5 (Policy Interpretability)**: PASS (Smooth policy mappings).
- **Operational Recommendation**: Maintain tuned static baseline (`grid_a0.20_off+0.20`) in production. Reinforcement learning provides no statistical advantage over tuned static configurations.

---

## Phase 5: Policy Export & Shadow Integration
- Per protocol: Skipped for deployment as verdict is **NO-GO**.
- Verified NumPy-only export module `rl_v4/export_policy.py` matches PyTorch to $< 10^{-6}$ for auditability.

---

## Phase 6: Publication Figures (200 DPI)
- Target Directory: `rl_v4/results/graphs/`
- Generated 8 figures with footer "Simulation results" / "Measured empirical results":
  - `fig01_rl_controller_vs_static_baselines_heldout.png`
  - `fig03_detector_comparison_auc.png`
  - `fig05_containment_and_false_quarantine.png`
  - `fig06_ewma_replay_grid_heatmap.png`
  - `fig07_calibration_cliff_isotonic_vs_platt.png`
  - `fig08_latency_breakdown_and_scaling.png`
  - `fig10_security_test_suite_matrix.png`
  - `fig12_rl_decision_points_summary.png`
- Skipped 4 figures due to strict provenance rule:
  - Fig 2 (per-seed PPO gap closure across V2 and V3 not pre-serialized)
  - Fig 4 (live shadow cluster raw score traces not in an offline results file)
  - Fig 9 (network loss curves not in a serialized results file)
  - Fig 11 (commit-timing gas vs penalty matrix not in a results file)
- Generated `rl_v4/results/graphs/INDEX.md` documenting data source and takeaway for each figure.
