# Candidate v4 Detector Evaluation: NOT ADOPTED

- Decision Date: 2026-11-30 14:49:02
- Adoption Status: **NOT ADOPTED**
- Production Operating Detector: **Candidate v3**

## 1. Step 2.4 Adoption Criteria Audit

| Criterion | Requirement | Candidate v3 | Candidate v4 | Verdict |
| :--- | :--- | :---: | :---: | :---: |
| **Subtle Drift AUC** | v4 95% CI lower bound > v3 point estimate | 0.9864 | 0.9899 [0.9876, ...] | **PASS** |
| **Collusion AUC** | v4 95% CI lower bound > v3 point estimate | 0.9975 | 0.9989 [0.9986, ...] | **PASS** |
| **Honest False Quarantine** | Honest FQ diff <= +0.5 pp (+0.005) | 0.502% | 0.616% (Diff: +0.114 pp) | **PASS** |
| **Worst Honest Flag Rate** | v4 <= v3 across all seeds | 13.33% | 28.33% | **FAIL** |

## 2. Held-Out ROC-AUC & Flag Rate Comparison (40 Seeds, 20-200ms Base Latency)

| Attack Type | Candidate v3 AUC [95% CI] | Candidate v4 AUC [95% CI] | v4 Ablation AUC (No Fail/Agr) | v3 Detect (<0.80) | v4 Detect (<0.80) | v3 Honest Flag | v4 Honest Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **honest_only** | N/A | N/A | N/A | N/A | N/A | 0.47% | 0.83% |
| **flaky** | N/A | N/A | N/A | N/A | N/A | 0.47% | 0.95% |
| **blatant** | 0.9997 [0.9996, 0.9998] | 0.9999 [0.9998, 1.0000] | 1.0000 [1.0000, 1.0000] | 99.23% | 99.96% | 0.48% | 0.74% |
| **subtle_drift** | 0.9864 [0.9845, 0.9882] | 0.9899 [0.9876, 0.9921] | 0.9890 [0.9868, 0.9912] | 86.59% | 89.46% | 0.47% | 0.65% |
| **flapping** | 1.0000 [1.0000, 1.0000] | 1.0000 [0.9999, 1.0000] | 0.9990 [0.9987, 0.9992] | 100.00% | 100.00% | 0.49% | 0.61% |
| **onoff_periodic** | 0.9828 [0.9808, 0.9848] | 0.9841 [0.9816, 0.9866] | 0.9839 [0.9813, 0.9863] | 90.02% | 91.61% | 0.46% | 0.63% |
| **onoff_adaptive** | 1.0000 [1.0000, 1.0000] | 1.0000 [0.9999, 1.0000] | 0.9973 [0.9966, 0.9980] | 100.00% | 100.00% | 0.48% | 0.74% |
| **collusion** | 0.9975 [0.9970, 0.9980] | 0.9989 [0.9986, 0.9991] | 0.9991 [0.9988, 0.9993] | 93.62% | 95.76% | 0.45% | 0.75% |

## 3. Operational Summary

Candidate v4 did not satisfy all strict statistical criteria required for adoption. Candidate v3 remains the production shadow model. No regression is introduced into production.
