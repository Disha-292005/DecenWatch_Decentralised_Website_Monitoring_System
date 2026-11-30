# DecenWatch RL v4: Specification Deviations Audit

This document lists every deviation, modification, or omission between the original implementation specification and the codebase implemented in `rl_v4/`.

---

## 1. Reward Formulation Deviations

### Specification Formula
```math
R_t = +1.0 \times \text{containment}_{\text{weighted}} - W_H \times \text{honest\_false\_quarantine} - W_F \times \text{flaky\_false\_quarantine} - 0.1 \times \text{tier\_churn} - 0.05 \times \|\text{action} - \text{prev}\|^2 - 0.5 \times \text{detection\_delay\_penalty}
```
With $W_H=20, W_F=10$ as the main training setting and $W_H=5, W_F=2$ as sensitivity runs.

### Implemented Formula (`rl_v4/env_closed.py`)
```math
R_t = +1.0 \times \text{containment}_{\text{weighted}} - 20.0 \times \text{honest\_false\_quarantine} - 10.0 \times \text{flaky\_false\_quarantine} - 0.02 \times \text{action\_delta}
```

### Exact Differences
1. **Omission of Tier Churn Penalty (`- 0.1 * tier_churn`)**:
   - *Spec*: Deducts $0.1$ for every node transitioning between tiers in the current epoch.
   - *Code*: Churn is tracked in `step_info["tier_churn"]` and trajectory summaries, but was not included as an additive penalty in `step_reward`.
2. **Action Smoothness Penalty (`- 0.05 * ||action - prev||^2` vs `- 0.02 * action_delta`)**:
   - *Spec*: Quadratic penalty $0.05 \times \|\text{action} - \text{prev}\|^2$ on parameter changes.
   - *Code*: Linear penalty $0.02 \times (|\Delta \alpha| + |\Delta \text{offset}|)$.
3. **Explicit Detection Delay Penalty (`- 0.5 * detection_delay_penalty`)**:
   - *Spec*: Separate explicit penalty term $-0.5 \times \text{detection\_delay\_penalty}$ active before containment occurs.
   - *Code*: Detection urgency is enforced via time-weighted containment ($+1.0 \times \frac{60 - \text{epoch}}{60} \times \text{containment}$), scoring earlier detection higher, but without the separate negative constant offset before detection.
4. **Sensitivity Training Runs ($W_H=5, W_F=2$)**:
   - *Spec*: Train with $W_H=20, W_F=10$ as main setting and $W_H=5, W_F=2$ as sensitivity.
   - *Code*: Main training setting ($W_H=20, W_F=10$) was trained and evaluated; the lower penalty sensitivity setting was not trained as a separate model ensemble.

---

## 2. Multi-Seed Training Coverage & History

### Initial Turn Status
- In the initial turn, only PPO discrete Seed 42 was trained to the full 500k steps; discrete seeds 43–51 and continuous seeds 42–51 were not yet executed.

### Corrected Status (This Turn)
- PPO Discrete seeds 42–51 (all 10 seeds) trained to 500,000 steps each.
- PPO Continuous seeds 42–51 (all 10 seeds) trained to 500,000 steps each.
- Full 10-seed distributions reported for both discrete and continuous variants.

---

## 3. Validation Checkpoint Selection Protocol

### Initial Turn Status
- In the initial turn, the final checkpoint (`model_step_499712.pt`) was evaluated directly on HELDOUT.

### Corrected Status (This Turn)
- Checkpoints saved every 50,000 steps (`step_50176.pt` through `step_499712.pt`) are systematically evaluated on the 100 VAL scenarios (seeds 1500–1599).
- For each seed, the checkpoint achieving the highest mean VAL reward is selected for HELDOUT evaluation.
- Full selection results are recorded in `rl_v4/artifacts/val_checkpoint_selection.json` with zero HELDOUT leakage.

---

## 4. Decision Framework Restoration

### Initial Turn Status
- In the initial turn, `rl_v4/DECISION.md` evaluated 5 custom criteria (Reward Advantage, False Quarantine Constraint, Stress Test Resilience, Seed Stability, Policy Interpretability).

### Corrected Status (This Turn)
- The exact, literal 5 decision criteria from Phase 4 of the specification have been restored:
  1. **Criterion (i)**: PPO seed-mean beats best static with a paired-bootstrap 95% CI strictly above zero on reward AND on attacker time-above-threshold.
  2. **Criterion (ii)**: At least 7 of 10 seeds individually beat best static (reward > static) AND at most 2 seeds collapse (>90% one profile).
  3. **Criterion (iii)**: Honest and flaky false quarantine is within 0.5 percentage points (+0.005) of best static, AND worst honest node flag rate is not worse than best static.
  4. **Criterion (iv)**: The result holds under both threat models (`reputation_only` and `full_observability`).
  5. **Criterion (v)**: All sanity policies (modal profile, random policy, shuffled observations) are beaten.
- Computed strictly by automated code in `rl_v4/decision_eval.py`.

---

## 5. Summary of Unchanged Core Invariants

The following critical requirements were strictly adhered to without deviation:
- **Directory boundary**: All new code, logs, and artifacts reside strictly inside `rl_v4/`.
- **Read-only boundary**: No modifications were made to `node_service/`, `models/`, existing `rl/`, or `blockchain/`.
- **Pinned Python environment**: All executions used `.\venv\Scripts\python.exe`.
- **Zero hand-typed numbers**: All metrics, confidence intervals, and tables are generated by code from serialized result files.
- **Detector immutability**: Candidate v3 Platt-calibrated RF detector remained completely untouched.
