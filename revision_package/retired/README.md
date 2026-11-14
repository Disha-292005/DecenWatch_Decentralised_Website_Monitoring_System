# Retired Artifacts

This directory contains experimental artifacts, figures, and historical run data that have been formally retired per reviewer revision instructions:

- `ablation_runs.csv`: Historical full ablation runs containing analytical cycle-model metrics. **Notice**: `throughput_value` and `latency` columns are outputs of an analytical cycle model with assumed constants; not measured; never cite.
- `security_ablation_runs_prev.csv`: Previous security ablation run where A4 had un-synchronized RNG tie-breaking (77.33%), A2 had 2.00%, and A6 had 0.67%; replaced by final `data/security_ablation_runs.csv` where A4 has synchronized tie-breaking (71.33%, identical to A3), A2 has 4.00%, and A6 has 0.00% (immediate exclusion).
- `F_A1_throughput_pct_of_full.png` / `.pdf`: Retired analytical throughput percent figure.
- `F_A2_latency_pct_of_full.png` / `.pdf`: Retired analytical latency percent figure.
- `F_A3_tornado_contribution.png` / `.pdf`: Retired tornado contribution figure.
- `F_A4_ladder.png` / `.pdf`: Retired progressive ladder figure.
- `F_A7_latency_stages.png` / `.pdf`: Retired latency stages figure.
- `F_A8_scale_sweep.png` / `.pdf`: Retired scale sweep analytical figure.
- `T-C1_ablation_summary.csv`: Retired summary table containing analytical model outputs.
