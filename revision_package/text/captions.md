# Figure and Table Captions

### Figure Captions
- **Figure 5.15 (F_A5_attack_sweep)**: Attack success rate (%) as a function of malicious node fraction (0% to 50%) across controlled ablation configurations (Series P2: N=50, W=50, 3 seeds, 30 measured epochs per run).
- **Figure 5.16 (F_A6_detection_ablation)**: Detection-layer offline ablation comparing F1-score and ROC-AUC (mean ± SD) across single and ensemble anomaly detectors under Stratified 5-Fold Cross-Validation on the website-monitoring dataset (Series D).
- **Figure 5.17 (F_A9_malicious_participation)**: Malicious participation share (%) across controlled ablation configurations (Series P1: N=50, W=50, Attack=20%, 5 seeds, 30 measured epochs per run), measuring the fraction of malicious node-epochs receiving ALLOW or WARN actions.

### Table Captions
- **Table 5.6 (tab:abl_ripe_mapping)**: Mapping of decentralized monitoring validation requirements to RIPE Atlas platform properties and derived telemetry features.
- **Table 5.7 (tab:abl_metric_taxonomy)**: Metric taxonomy and scope of support distinguishing detection-layer from system-layer evaluation.
- **Table 5.10 (tab:abl_config_defs)**: Controlled ablation configuration matrix and neutral replacement definitions for system components (A0 to A8).
- **Table 5.11 (tab:abl_security_summary)**: Controlled security ablation results across 30 measured epochs (Series P1: N=50, W=50, Attack=20%, 5 seeds), reporting attack success rates, malicious leader epoch counts, paired t-tests, and Holm-adjusted p-values.
- **Table 5.12 (tab:abl_mitigation_events)**: Node participation and penalty enforcement results across 1,500 node-epoch decisions per run, reporting malicious participation share, honest penalty rate, and sleeper quarantine latency.
- **Table 5.13 (tab:abl_detection_cv)**: Offline 5-fold cross-validation performance metrics across individual anomaly detectors and stacked ensemble with paired differences.
- **Table 5.13b (tab:abl_detection_hard)**: Detection-layer performance on the adversarial harder evaluation dataset (4,500 samples), comparing standard against hard evaluation across anomaly detectors.
- **Table 5.14 (tab:abl_component_overhead)**: Computational overhead of architectural components in the in-process execution harness, timed using high-precision performance counters around real calls.
- **Table 5.15 (tab:abl_t59_decomp)**: Non-causal observational decomposition of headline Table 5.9, displaying per-shard throughput, throughput ratio relative to Proof-of-Work, and latency reduction.
