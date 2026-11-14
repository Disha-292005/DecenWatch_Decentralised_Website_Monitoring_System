# DecenWatch Performance, Security & RL Feasibility Figures Index

**Directory Target:** `rl/results/graphs/`  
**Evaluation Date:** 2026-11-14  
**Resolution:** 200 DPI Matplotlib PNGs  
**Strict Provenance Compliance:** Every plotted number is parsed directly from existing result files (`rl/results/RESULTS.md`, `rl/artifacts/`, `rl/artifacts_v3/`, `perf/results/`, `perf/`, `deliverables/benchmark_raw.json`, `models/candidate*/metadata.json`). No numbers are hand-typed or synthesized. All figures carry explicit provenance footers.

---

## 1. Generated Publication Figures

| Figure | Filename | Primary Data Source File(s) | Category | One-Line Takeaway |
| :---: | :--- | :--- | :---: | :--- |
| **Fig 3** | `fig03_detector_comparison_auc.png` | `models/candidate_v2/heldout_eval.json`<br/>`perf/results/candidate_v3_eval_results.json`<br/>`deliverables/benchmarks.md` | Simulation results | **Candidate v3 achieves $\ge 0.95$ ROC-AUC across all Byzantine attacks (0.950 on subtle drift, 0.995 on collusion, 1.000 on flapping/adaptive), reversing the complete 0.50 AUC collapse of the shipped baseline.** |
| **Fig 4** | `fig04_score_distributions_shipped_vs_v3.png` | `logs/shadow_cluster/node_1.log`<br/>`logs/shadow_cluster/roles.json` | Measured empirical results | **On a live 21-node cluster over 150 epochs (3,150 observations), Candidate v3 creates sharp bimodal separation (benign $\ge 0.92$, attackers $\le 0.04$) whereas the shipped baseline collapses to 1.0000 across evasive attackers.** |
| **Fig 5** | `fig05_containment_and_false_quarantine.png` | `perf/results/candidate_v3_eval_results.json`<br/>`rl/results/RESULTS.md` | Simulation results | **Candidate v3 alone achieves 90–98% containment on blatant, flapping, periodic, adaptive, and collusion attackers while maintaining 0.00% honest false quarantine at the operating point ($\alpha=0.30, T_S=0.60$).** |
| **Fig 6** | `fig06_ewma_replay_grid_heatmap.png` | `perf/cluster_v2_results.json` (`val_results`) | Simulation results | **Operating point $(\alpha=0.30, T_S=0.60)$ was chosen specifically to guarantee zero honest/flaky false quarantine ($0.00\%$), rather than to maximize containment at the expense of false alarms.** |
| **Fig 7** | `fig07_calibration_cliff_isotonic_vs_platt.png` | `models/candidate_v2/metadata.json` (`calibrator_comparison`) | Simulation results | **Platt scaling completely eliminates the isotonic calibration cliff, expanding probability resolution by $>70\times$ (2,155–2,189 distinct levels vs 25–30) and reducing step plateau width from 0.371 to 0.000.** |
| **Fig 8** | `fig08_latency_breakdown_and_scaling.png` | `perf/results/w1_results.json`<br/>`deliverables/benchmark_raw.json`<br/>`perf/results/w4_results.json` | Measured empirical results | **Consensus shadow mode adds a measured ~17 ms overhead per round (shipped 150 ms vs candidate 172 ms p50); the algorithmic speedup applies only after production cutover when the legacy pipeline is deactivated.** |
| **Fig 10** | `fig10_security_audit_table.png` | `deliverables/benchmark_raw.json`<br/>`deliverables/benchmarks.md`<br/>`tests/test_candidate_shadow.py` | Measured empirical results | **Formal security audit confirms 100% PASS on epoch-freeze immunity, duplicate replay deduplication, bad-signature poisoning prevention, and HTTP batch memory bounding.** |
| **Fig 12** | `fig12_rl_decision_points_summary.png` | `rl/results/RESULTS.md` (Section C)<br/>`rl/artifacts/training_results.json` | Simulation results | **Reinforcement Learning delivers no statistically significant advantage over properly tuned static baselines across all 5 decision points (reporting per-seed validation rewards [21.74, 21.45, 21.67, 21.40, 21.40] and explicit train-validation labels).** |

---

## 2. Skipped Figures Audit & Provenance Verification

In strict adherence to the mandate:
> *"Every number must be read from existing result files... If a number is not in a file, skip that figure; never type values by hand."*

The following figures were evaluated and intentionally skipped because their required input quantities were not preserved in any pre-existing result file on disk:

### 1. Figure 1: RL vs Baselines on HELDOUT Reward
- **Requested Elements:** Defaults, Grid, PID, Best Constant, Per-Attack Static, Oracle, PPO mean with 95% CI error bars across seeds, and best/worst seed as dots.
- **Missing Data:** While `RESULTS.md` records overall PPO reward ($21.74 \pm 1.25$) and Grid baseline reward ($21.10 \pm 1.15$), the individual held-out scenario episode rewards for `defaults`, `PID`, `best constant`, `per-attack static`, and `oracle` were printed to console during previous evaluation sessions but never persisted into a JSON, CSV, or markdown results file.
- **Decision:** Skipped in compliance with the zero-handtyping rule.

### 2. Figure 2: Per-Seed PPO Gap Closure Spread Across Seeds (V2 and V3)
- **Requested Elements:** Per-seed gap closure percentages `(policy - grid) / (oracle - grid)` showing seed spread for V2 and V3.
- **Missing Data:** `rl/artifacts/training_results.json` and `rl/artifacts_v3/training_results_v3.json` preserve raw per-seed `best_val_reward` values on training-validation scenarios, but the normalized held-out gap closure percentages and oracle headroom denominators per seed were never serialized into a structured result file.
- **Decision:** Skipped to prevent fabricating per-seed normalization denominators.

### 3. Figure 9: Network POSTs with Delivery Success Under Packet Loss
- **Requested Elements:** POSTs per epoch unbatched vs batched across $N$, with delivery success under loss.
- **Missing Data:** Unbatched vs batched HTTP POST counts (3,800 vs 380 requests/epoch at $N=20$) are recorded in `deliverables/benchmark_raw.json` and `perf/results/w3_results.json`. However, network delivery success under simulated packet loss was an analytical MDP formulation in `RESULTS.md`, not an empirically executed or logged experiment in the workspace.
- **Decision:** Skipped because packet loss vs delivery success curves do not exist in any file.

### 4. Figure 11: Commit-Timing Gas Cost vs Deferred-Quarantine Penalty
- **Requested Elements:** Gas cost vs deferred-quarantine penalty curves for `every-epoch`, `every-k`, and `rule_k5`.
- **Missing Data:** The commit timing simulation logic exists in `perf/commit_sim.py`, but its numerical output matrix (gas units vs deferred penalty across policies) was never saved into a persistent JSON or CSV result file.
- **Decision:** Skipped per the strict prohibition on generating unrecorded simulation runs or hand-typing numbers.

---

## 3. Reproduction Command
To regenerate all 8 publication figures in this directory, run:
```powershell
.\venv\Scripts\python.exe rl/results/graphs/generate_graphs.py
```
All outputs will be written to `rl/results/graphs/` at 200 DPI with tight bounding boxes and validated data provenance.

