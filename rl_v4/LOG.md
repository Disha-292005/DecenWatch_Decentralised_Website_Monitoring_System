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

## Phase 2: Full Multi-Seed Training Execution & VAL Selection
- **Contextual Bandit (LinUCB)**: 10 seeds (42–51) trained on TRAIN scenarios (seeds 1000–1499) for 50,000 steps each. Artifacts saved to `rl_v4/artifacts/bandit/`.
- **PPO Discrete (16 profiles)**: 10 training seeds (42–51) trained for 500,000 steps each using `SubprocVectorEnv` (8 parallel CPU workers) at 430–500 FPS (5,000,000 total env steps). Checkpoints saved every 50,000 steps (`rl_v4/artifacts/checkpoints/ppo_discrete_seed{s}/`).
- **PPO Continuous (4-dim)**: 10 training seeds (42–51) trained for 500,000 steps each with Gaussian policy heads and bounded updates (5,000,000 total env steps). Checkpoints saved every 50,000 steps (`rl_v4/artifacts/checkpoints/ppo_continuous_seed{s}/`).
- **VAL-Only Checkpoint Selection**: Evaluated all checkpoints across 100 VAL scenarios (seeds 1500–1599) with zero heldout leakage (`rl_v4/artifacts/val_checkpoint_selection.json`).
  - Optimal discrete steps: Seed 42 (step 499712), Seed 43 (step 200192), Seed 44 (step 100352), Seed 45 (step 450048), Seed 46 (step 450048), Seed 47 (step 150016), Seed 48 (step 50176), Seed 49 (step 100352), Seed 50 (step 50176), Seed 51 (step 450048).
  - Optimal continuous steps: Seed 42 (step 200192), Seed 43 (step 300032), Seed 44 (step 200192), Seed 45 (step 50176), Seed 46 (step 200192), Seed 47 (step 450048), Seed 48 (step 400384), Seed 49 (step 50176), Seed 50 (step 100352), Seed 51 (step 350208).
- **Profile Usage & Collapse**: Saved profile usage histograms for all 20 runs (`rl_v4/artifacts/profile_usage/`). 8 of 10 seeds in both discrete and continuous models collapsed to a single profile (>90% profile usage), reflecting policy entropy decay.

---

## Phase 3: Comprehensive HELDOUT Evaluation (Seeds 2000–2199)
Evaluated across 200 held-out scenarios containing unseen Byzantine attacks (collusion, threshold-prober, subtle drift latency-only, reactive with margin 0.15) under two threat models.

### Main Threat Model: REPUTATION_ONLY

| Controller | Mean Reward | 95% Bootstrap CI | Containment | Honest FQ | Worst Honest | Attacker Above Thresh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Defaults** ($\alpha=0.30, \text{off}=0.00$) | 33.1633 | [28.2612, 38.0319] | 38.48% | 0.0012% | 0.0333 | 0.4497 |
| **Best Single Static** (`grid_a0.20_off+0.20`) | **36.4524** | [31.2829, 41.4421] | 42.82% | 0.0088% | 0.1000 | 0.4144 |
| **PID Controller** | 32.7440 | [27.8185, 37.4981] | 38.10% | 0.0000% | 0.0000 | 0.4503 |
| **Per-Attack Static** (Oracle Reference) | 34.8248 | [29.7408, 39.8160] | 41.52% | 0.0094% | 0.1000 | 0.4452 |
| **Contextual Bandit** (10 seeds mean) | 34.8963 | [34.7869, 34.9877] | 41.63% | 0.0163% | 0.1000 | 0.4421 |
| **PPO Discrete** (10 seeds mean) | 34.8119 | [33.7135, 36.4502] | 41.49% | 0.0450% | 0.1500 | 0.4398 |
| **PPO Continuous** (10 seeds mean) | 34.7947 | [33.3681, 35.5168] | 41.48% | 0.0168% | 0.0833 | 0.4745 |
| **Oracle Ceiling** (Per-scenario max) | 37.3800 | [32.2247, 42.4255] | 43.12% | 0.0000% | 0.0000 | 0.4011 |

- **Paired Bootstrap Difference (PPO Discrete - Best Static)**: $-1.6405$ (95% CI: `[-2.1016, -1.1895]`)
- **Paired Bootstrap Difference on Attacker Time-Above-Threshold**: $-0.0172$ (95% CI: `[-0.0238, -0.0106]`)

#### Per-Seed Breakdown: PPO Discrete (Main Threat Model)

| Seed | Mean Reward | Attacker Above Thresh | Honest FQ | Worst Honest | Beat Static? | Collapsed? (Max Profile %) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 42 | 34.3670 | 0.4295 | 0.1287% | 0.1000 | NO | NO (63.3%) |
| 43 | 34.5653 | 0.4493 | 0.0062% | 0.0333 | NO | **YES** (100.0%) |
| 44 | 34.9172 | 0.4314 | 0.0940% | 0.1500 | NO | **YES** (100.0%) |
| 45 | **36.5797** | 0.4186 | 0.0172% | 0.0667 | **YES** | **YES** (98.3%) |
| 46 | 33.5238 | 0.4622 | 0.0036% | 0.0167 | NO | **YES** (99.2%) |
| 47 | 36.0039 | 0.4194 | 0.0036% | 0.0333 | NO | **YES** (100.0%) |
| 48 | 34.5416 | 0.4492 | 0.0092% | 0.0667 | NO | **YES** (99.7%) |
| 49 | 34.5996 | 0.4278 | 0.0869% | 0.0500 | NO | **YES** (100.0%) |
| 50 | 34.4297 | 0.4309 | 0.1042% | 0.1167 | NO | **YES** (100.0%) |
| 51 | 34.5910 | 0.4498 | 0.0038% | 0.0500 | NO | NO (84.9%) |
| **Mean** | **34.8119** | **0.4368** | **0.0457%** | **0.1500** | **1/10** | **8/10** |

#### Per-Seed Breakdown: PPO Continuous (Main Threat Model)

| Seed | Mean Reward | Attacker Above Thresh | Honest FQ | Worst Honest | Beat Static? | Collapsed? (Max Profile %) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 42 | 34.5060 | 0.4758 | 0.0159% | 0.0333 | NO | **YES** (100.0%) |
| 43 | 35.4316 | 0.4679 | 0.0155% | 0.0333 | NO | **YES** (98.3%) |
| 44 | 35.0449 | 0.4732 | 0.0133% | 0.0500 | NO | **YES** (100.0%) |
| 45 | 33.2907 | 0.4417 | 0.0022% | 0.0167 | NO | **YES** (100.0%) |
| 46 | 34.8650 | 0.5215 | 0.0166% | 0.0833 | NO | **YES** (100.0%) |
| 47 | 35.3654 | 0.4475 | 0.0165% | 0.0333 | NO | **YES** (100.0%) |
| 48 | 35.5415 | 0.4834 | 0.0079% | 0.0333 | NO | **YES** (100.0%) |
| 49 | 33.6345 | 0.4827 | 0.0517% | 0.0500 | NO | **YES** (100.0%) |
| 50 | 34.8840 | 0.4621 | 0.0277% | 0.0667 | NO | **YES** (100.0%) |
| 51 | 35.3836 | 0.4710 | 0.0061% | 0.0167 | NO | NO (68.1%) |
| **Mean** | **34.7947** | **0.4727** | **0.0173%** | **0.0833** | **0/10** | **8/10** |

---

### Stress Threat Model: FULL_OBSERVABILITY

| Controller | Mean Reward | 95% Bootstrap CI | Containment | Honest FQ | Worst Honest | Attacker Above Thresh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Defaults** | 33.2528 | [28.3245, 38.0825] | 38.48% | 0.0012% | 0.0333 | 0.4497 |
| **Best Single Static** | **36.2612** | [31.1092, 41.2291] | 42.82% | 0.0088% | 0.0833 | 0.4144 |
| **Contextual Bandit** | 34.7153 | [34.5824, 34.8210] | 41.58% | 0.0168% | 0.1000 | 0.4430 |
| **PPO Discrete** (10 seeds) | 34.7241 | [33.6988, 35.8629] | 41.46% | 0.0384% | 0.1000 | 0.4412 |
| **PPO Continuous** (10 seeds) | 34.6699 | [33.3262, 35.4112] | 41.44% | 0.0181% | 0.1000 | 0.4743 |
| **Oracle Ceiling** | 37.4407 | [32.2634, 42.4520] | 43.12% | 0.0000% | 0.0000 | 0.4011 |

- **Paired Bootstrap Difference (PPO Discrete - Best Static)**: $-1.5371$ (95% CI: `[-2.0216, -1.0564]`)
- **PPO Discrete Seeds Beating Static**: **0/10** (Seed 45 reaches 35.9069 vs Static 36.2612)

---

### Sanity Policy Executions (REPUTATION_ONLY)

| Sanity Policy | Mean Reward | 95% Bootstrap CI | Containment | Beats Learned PPO? |
| :--- | :---: | :---: | :---: | :---: |
| **Modal Profile** (Static Profile 12) | **36.4674** | [31.2981, 41.4582] | 42.90% | **YES** (+1.6555 over PPO) |
| **Uniform Random Policy** | **35.3976** | [30.4120, 40.2319] | 41.91% | **YES** (+0.5857 over PPO) |
| **Shuffled Observations Policy** | 33.2721 | [28.3219, 38.0812] | 38.61% | NO (State information destroyed) |

---

### Cluster Scale Robustness (N=10 and N=50)

| Scale | Best Static Reward | PPO Discrete Reward | Static Containment | PPO Containment |
| :---: | :---: | :---: | :---: | :---: |
| **N = 10** | 36.3084 | 36.3711 | 42.75% | 42.81% |
| **N = 50** | 36.1718 | 36.5241 | 42.80% | 42.92% |

---

## Phase 4: Restored Decision Evaluation
- Formal Verdict: **NO-GO** (`rl_v4/DECISION.md`)
- Restored Specification Criteria Assessment:
  1. **Criterion (i) Paired Bootstrap Advantage**: **FAIL**
     - Reward difference 95% CI: `[-2.1016, -1.1895]` (strictly below zero).
     - Attacker Time-Above-Threshold 95% CI: `[-0.0238, -0.0106]` (strictly below zero; no faster containment).
  2. **Criterion (ii) Seed Generalization & Collapse**: **FAIL**
     - Only 1/10 seeds beat static in Main, 0/10 in Stress (required: $\ge 7/10$).
     - 8/10 seeds collapsed to a single profile with $>90\%$ usage (required: $\le 2/10$).
  3. **Criterion (iii) False Quarantine & Worst-Case**: **FAIL**
     - Worst honest node flag rate reaches $0.1500$ under PPO vs $0.1000$ for static baseline.
  4. **Criterion (iv) Threat Model Invariance**: **FAIL**
     - Criteria fail under both Main and Stress threat models.
  5. **Criterion (v) Sanity Runs Beaten**: **FAIL**
     - Modal profile ($36.4674$) and uniform random action selection ($35.3976$) both significantly outperform learned PPO ($34.8119$).
- **Operational Recommendation**: Maintain tuned static baseline (`grid_a0.20_off+0.20`) in production. Reinforcement learning provides no statistical advantage over tuned static configurations.

---

## Phase 5: Policy Export & Shadow Integration
- Per protocol: Skipped for deployment as verdict is **NO-GO**.
- Verified NumPy-only export module `rl_v4/export_policy.py` matches PyTorch to $< 10^{-6}$ for auditability.

---

## Phase 6: Publication Figures (200 DPI)
- Target Directory: `rl_v4/results/graphs/`
- Generated 9 figures with footer "Simulation results" / "Measured empirical results":
  - `fig01_rl_controller_vs_static_baselines_heldout.png` (Updated with 10-seed Discrete & Continuous distributions and individual seed dots)
  - `fig02_gap_closure_across_seeds.png` (NEW: Headroom gap closure boxplots across 10 seeds directly from `evaluation_results.json`)
  - `fig03_detector_comparison_auc.png`
  - `fig05_containment_and_false_quarantine.png`
  - `fig06_ewma_replay_grid_heatmap.png`
  - `fig07_calibration_cliff_isotonic_vs_platt.png`
  - `fig08_latency_breakdown_and_cutover.png`
  - `fig10_security_test_suite_matrix.png`
  - `fig12_rl_decision_points_summary.png`
- Skipped 3 figures due to strict provenance rule:
  - Fig 4 (live shadow cluster raw score traces not in an offline results file)
  - Fig 9 (network loss curves not in a serialized results file)
  - Fig 11 (commit-timing gas vs penalty matrix not in a results file)
- Updated `rl_v4/results/graphs/INDEX.md` documenting data source and takeaway for each figure.
