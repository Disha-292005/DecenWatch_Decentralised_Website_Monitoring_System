# Data Directory Notes

- `ablation_runs.csv`: Contains historical records of exploratory and analytical runs.
  **Notice**: `throughput_value` and `latency` columns are outputs of an analytical cycle model with assumed constants; not measured; never cite.
- `security_ablation_runs.csv`: Controlled security ablation results measuring Byzantine attack success rate, malicious leader epoch counts, and mitigation enforcement across 30 measured epochs per run.
- `detection_ablation.csv`: Stratified 5-fold cross-validation performance metrics of anomaly detection models on the empirical dataset.
- `canonical.json`: Untouchable canonical thesis registry numbers.
- `canonical_table_5_9.csv`: Canonical Table 5.9 values.
- `canonical_decomposition.csv`: Non-causal observational decomposition of Table 5.9.
