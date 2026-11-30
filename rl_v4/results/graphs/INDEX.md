# DecenWatch RL v4 Publication Figures Index

- Target Directory: `rl_v4/results/graphs/`
- Resolution: 200 DPI
- Generated: 9 figures
- Skipped: 3 figures

## 1. Generated Figures

| Figure | Filename | Primary Data Source | Category | One-Line Takeaway |
| :---: | :--- | :--- | :---: | :--- |
| **Fig 1** | `fig01_rl_controller_vs_static_baselines_heldout.png` | `rl_v4/artifacts/evaluation_results.json` | Simulation results | **RL controller vs static baselines (HELDOUT): 10-seed distributions for Discrete and Continuous PPO with 95% bootstrap CIs confirm no advantage over static.** |
| **Fig 2** | `fig02_gap_closure_across_seeds.png` | `rl_v4/artifacts/evaluation_results.json` | Simulation results | **Normalized headroom gap closure distributions across 10 seeds: Discrete PPO and Continuous PPO both fail to close the headroom gap (mean closure < 0%), confirming performance deficit.** |
| **Fig 3** | `fig03_detector_comparison_auc.png` | `models/candidate_v2/heldout_eval.json`<br/>`perf/results/candidate_v3_eval_results.json` | Simulation results | **Candidate v3 achieves $\ge 0.95$ ROC-AUC across all Byzantine attacks (0.950 subtle drift, 0.995 collusion, 1.000 flapping/adaptive), reversing the 0.50 AUC collapse of shipped baseline.** |
| **Fig 5** | `fig05_containment_and_false_quarantine.png` | `perf/results/candidate_v3_eval_results.json` | Simulation results | **Candidate v3 alone achieves 90–98% containment on evasive attackers while maintaining 0.00% honest false quarantine at operating point ($\alpha=0.30, T_S=0.60$).** |
| **Fig 6** | `fig06_ewma_replay_grid_heatmap.png` | `perf/cluster_v2_results.json` (`val_results.grid_search`) | Simulation results | **Operating point $(\alpha=0.30, T_S=0.60)$ was chosen specifically to guarantee zero honest/flaky false quarantine ($0.00\%$), not simply to maximize containment.** |
| **Fig 7** | `fig07_calibration_cliff_isotonic_vs_platt.png` | `models/candidate_v2/metadata.json` (`calibrator_comparison`) | Simulation results | **Platt scaling completely eliminates the isotonic calibration cliff, expanding probability resolution by $>70\times$ and eliminating plateau width.** |
| **Fig 8** | `fig08_latency_breakdown_and_cutover.png` | `perf/results/w1_results.json`<br/>`deliverables/benchmark_raw.json` | Measured empirical results | **Consensus shadow mode adds a measured ~17 ms overhead per round (shipped 150 ms vs candidate 172 ms p50); the speedup applies only after cutover.** |
| **Fig 10** | `fig10_security_test_suite_matrix.png` | `deliverables/benchmark_raw.json`<br/>`tests/test_candidate_shadow.py` | Measured empirical results | **Formal security audit confirms 100% PASS on epoch-freeze immunity, duplicate replay deduplication, bad-signature poisoning prevention, and HTTP batch memory bounding.** |
| **Fig 12** | `fig12_rl_decision_points_summary.png` | `rl_v4/artifacts/evaluation_results.json`<br/>`rl/results/RESULTS.md` | Simulation results | **Reinforcement Learning delivers no statistically significant advantage over properly tuned static baselines across all 5 decision points (verdict: no advantage over static).** |

## 2. Skipped Figures Audit

- **Figure 4**: Skipped because Raw per-role telemetry and score distributions from live shadow cluster logs are not serialized into an offline benchmark result file.
- **Figure 9**: Skipped because Network delivery success under packet loss curves not in a serialized result file.
- **Figure 11**: Skipped because Commit timing gas cost vs deferred quarantine penalty numerical matrix not serialized in a result file.
