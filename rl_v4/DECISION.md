# DecenWatch RL Reputation Controller: Phase 4 Restored Decision Report

- **Final Verdict**: **NO-GO**
- Evaluation Protocol: Restored Literal Specification Criteria
- Generated: 2026-11-29 21:42:08

## 1. Specification Decision Criteria Matrix

| Criterion | Specification Requirement | Observed Main | Observed Stress | Verdict |
| :--- | :--- | :---: | :---: | :---: |
| **(i) Paired Bootstrap Advantage** | Paired-bootstrap 95% CI strictly above zero on Reward AND on Attacker Time-Above-Threshold | ΔR CI: [-2.10, -1.19]<br/>ΔT CI: [-0.02, -0.01] | ΔR CI: [-2.02, -1.06]<br/>ΔT CI: [-0.03, -0.01] | **FAIL** |
| **(ii) Seed Generalization & Collapse** | $\ge 7/10$ seeds individually beat best static; $\le 2/10$ collapse (>90% one profile) | Beat: 1/10 seeds<br/>Collapsed: 8/10 | Beat: 0/10 seeds<br/>Collapsed: 8/10 | **FAIL** |
| **(iii) False Quarantine & Worst-Case** | Honest/Flaky FQ not worse by $>0.5$ pp (+0.005); worst honest node flag rate not worse | HFQ diff: +0.029 pp<br/>Worst Honest: 0.1500 vs 0.1000 | HFQ diff: +0.016 pp<br/>Worst Honest: 0.1000 vs 0.0833 | **FAIL** |
| **(iv) Threat Model Invariance** | Criteria (i), (ii), (iii) all hold under BOTH Main and Stress threat models | Main: FAIL | Stress: FAIL | **FAIL** |
| **(v) Sanity Runs Beaten** | PPO strictly beats Modal Profile, Random Policy, and Shuffled Observations | PPO (34.81) vs Modal (36.47), Random (35.40), Shuffled (33.27) | N/A | **FAIL** |

## 2. Decision Outcome & Operational Directive

### Formal Verdict: **NO-GO**

The reinforcement learning controller fails to satisfy the formal criteria established in the specification. Specifically:
- **Reward Advantage Failure**: The paired-bootstrap 95% CI on reward difference is not strictly above zero (Main: `[-2.1016, -1.1895]`).
- **Attacker Time-Above-Threshold Failure**: PPO does not achieve a statistically significant speedup in containing malicious nodes (Time diff CI: `[-0.0238, -0.0106]`).
- **Seed Generalization Failure**: Only 1/10 seeds beat the best static baseline (required: $\ge 7$), or 8 seeds collapsed to a single profile.
- **False Quarantine Failure**: Honest false quarantine difference (+0.029 pp) or worst honest node flag rate exceeds the static baseline bounds.
- **Threat Model Fragility**: Criteria fail under the full-observability stress threat model.
- **Sanity Failure**: The policy does not reliably outperform simple non-learning sanity policies.

**Operational Recommendation**: Retain the tuned static configuration (`alpha=0.20`, `offset=+0.20`) in production. Security and containment improvements are provided by Candidate v3 detector, not dynamic RL control.
