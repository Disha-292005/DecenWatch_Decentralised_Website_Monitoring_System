# Phase 2: Controlled Ablation Experiment Design

This protocol specifies the controlled ablation experiments designed to answer Reviewer Comment 1 and Reviewer Comment 2(b). In strict adherence to experimental rigor, all non-ablated parameters are held strictly invariant across configurations to ensure internal validity.

---

## 1. Parameters Held Invariant Across Configurations

To isolate component effects causally under controlled settings:
- **Workload & Target URLs**: Invariant website pool ($W=50$ target domains), identical request frequencies, identical simulated response profiles.
- **Node Topology**: Invariant node set ($N=50$ in primary series P1), uniform network connectivity.
- **Random Seeds**: Invariant random seeds per trial ($S \in \{42, 43, 44, 45, 46\}$ in P1; $\{42, 43, 44\}$ in sweeps). The same seed deterministically fixes node role assignments (honest vs. adversarial), synthetic probe latency noise, injected failure events, and workload arrival ordering.
- **Epoch Duration & Count**: Fixed 60-second epoch cycles, 5 epochs per benchmark run (1 initial warmup epoch discarded prior to measurement).
- **Adversary Behavior**: Mix of anomaly-generating Byzantine nodes (inflated 900 ms latency, false error reporting) and stealthy/sleeper attackers as parameterized in Chapter 5.
- **Caching & Backend Infrastructure**: Model caches, ABI cache, and isolated SQLite database instances remain active across all configurations. Hardhat local Ethereum node on port 8545 serves as the blockchain backend.
- **Host Hardware & Environment**: Dedicated test execution on the same physical host with background workloads minimized to eliminate thermal/scheduling drift. Run order is randomized via seeded permutation.

---

## 2. Experimental Series

### Series P1 (Primary Attribution Series — Mandatory)
- **Scale**: $N = 50$ monitoring nodes, $W = 50$ monitored websites.
- **Adversarial Pressure**: $20\%$ malicious nodes ($10$ malicious nodes, $40$ honest nodes).
- **Shard Allocation**: Standard sharding rule $k = \max(1, \lfloor N/5 \rfloor)$, capped at 6 (evaluates to $k=6$ shards under Table 5.7 parameters).
- **Configurations Tested**:
  - `A0`: Full integrated framework (reference).
  - `A1`: NoSharding ($k=1$ single shard containing all nodes and websites).
  - `A2`: NoRepAssign (reputation-ranked round-robin assignment replaced by seeded uniform random permutation).
  - `A3`: NoRepLeader (reputation-weighted leader election replaced by seeded uniform random selection).
  - `A4`: NoML (ML anomaly scoring removed; malicious probability fixed at constant 0.0 for all nodes).
  - `A5`: NoMitigation (quarantine, slashing, and exclusion thresholds bypassed; all nodes remain in ALLOW).
  - `A6`: NoEWMA ($\alpha = 1.0$; raw epoch score adopted without historical EWMA smoothing).
  - `A7`: NoAdaptive (Marked `NOT RUNNABLE` — no dynamic difficulty/threshold adaptation exists in proposed framework).
  - `A8`: BareBaseline (Single shard, random leader, no ML, no mitigation, $\alpha = 1.0$, simple unweighted majority).
- **Seeds**: 5 repetitions with seeds $\{42, 43, 44, 45, 46\}$.
- **Cumulative Ladder**: L0 (A8) $\rightarrow$ L1 (L0 + Sharding) $\rightarrow$ L2 (L1 + ML & Reputation Assignment/Leader) $\rightarrow$ L3 (L2 + Mitigation = A0).

### Series P2 (Adversarial Sweep)
- **Parameters**: $N = 50$, $W = 50$, seeds $\{42, 43, 44\}$.
- **Attack Levels**: $\{0\%, 10\%, 30\%, 40\%, 50\%\}$.
- **Configurations**: A0 through A6, A8. Evaluates whether relative component rankings remain stable across attack intensities.

### Series P3 (Scale Sweep)
- **Parameters**: $W = 50$, attack $= 20\%$, seeds $\{42, 43, 44\}$.
- **Node Counts**: $N \in \{20, 100\}$.
- **Configurations**: Core subset {A0, A1, A2, A4, A5, A8}.

### Series P4 (Chapter 4 Simulation Ablation)
- **Parameters**: 30 miners, 800 blocks per run, 80-block epochs, shards $\{1, 5, 10\}$, malicious fractions $\{0\%, 20\%, 30\%\}$, 4 seeds $\{0, 1, 2, 3\}$.
- **Configurations**: Full, NoSharding, NoRepAssign, NoML, NoMitigation, Bare.

### Series D (Detection Layer Offline Ablation)
- **Dataset**: Chapter 5 training dataset (8,000 samples, 75% honest / 25% malicious).
- **Validation**: Stratified 5-fold cross-validation with seed 42.
- **Models**:
  1. Random Forest alone.
  2. Isolation Forest alone.
  3. RF + IF simple probability average.
  4. Stacked RF + IF + Gradient Boosting meta-learner (Full).
- **Metrics**: Accuracy, Precision, Recall, F1-score, ROC-AUC, and subtype recall.

---

## 3. Metrics Recorded per Run (`data/ablation_runs.csv`)

For every execution $(series, config, seed)$, the harness records:
1. `run_id`: Unique trial identifier.
2. `series`: Experiment series (P1, P2, P3, P4).
3. `config`: Configuration ID (A0..A8, L0..L3).
4. `N`, `W`, `attack_pct`, `shards`, `seed`: Experimental parameters.
5. `epochs_total`, `warmup_epochs_discarded`: Epoch schedule.
6. `commit_hash`: Git commit of the execution.
7. `throughput_value`: Measured throughput.
8. `throughput_unit`: Validated monitoring reports committed to blockchain per second.
9. `consensus_latency_mean_ms`, `consensus_latency_p95_ms`: Shard consensus and commit latency.
10. `ml_overhead_ms`: Execution time of feature extraction and ML inference per batch.
11. `stage_latencies`: Instrumentation breakdown across probing, feature extraction, ML scoring, shard consensus, and blockchain commit.
12. `tp`, `fp`, `tn`, `fn`: Classification confusion matrix on injected nodes.
13. `attack_success_pct`: Percentage of epochs where malicious nodes influenced shard consensus.
14. `runtime_s`: Total wall-clock duration of the trial.
15. `status`: Execution status (`OK`, `FAILED`, or `NOT RUNNABLE`).
16. `notes`: Diagnostic metadata.

---

## 4. Statistical Methods (`src/analyze.py`)

- **Primary Presentation**: Relative results presented as **percentage of the Full-system value** ($Full = 100\%$).
- **Component Contribution Definitions**:
  $$\text{Throughput Loss (\%)} = \frac{\overline{X}_{\text{Full}} - \overline{X}_{\text{Config}}}{\overline{X}_{\text{Full}}} \times 100$$
  $$\text{Latency Increase (\%)} = \frac{\overline{Y}_{\text{Config}} - \overline{Y}_{\text{Full}}}{\overline{Y}_{\text{Full}}} \times 100$$
- **Confidence Intervals**: 95% confidence intervals on absolute values using Student's $t$-distribution ($n-1$ degrees of freedom). Ratio-of-means 95% confidence intervals computed via 10,000 paired bootstrap resamples.
- **Hypothesis Testing**: Paired two-tailed $t$-tests and Wilcoxon signed-rank tests against Full (A0) matched by seed, with Holm-Bonferroni correction across configurations.
- **Effect Size**: Cohen's $d_z$ for paired observations.
- **Classification Rule**: If the 95% bootstrap CI of a component's contribution excludes 0, it is classified as producing "a measurable effect under the controlled configuration". If the CI spans 0, it is reported as having "no detectable effect at this sample size".
- **Non-Additivity Note**: Leave-one-out percentage losses are never normalized to sum to 100%, reflecting architectural interactions. Cumulative ladder increments are presented as order-dependent additions.

---

## 5. Time Guard and Resource Protocol

1. Profile a single trial of P1 (A0, seed 42).
2. If projected runtime for P1 + P2 + P3 exceeds 8 hours:
   - Scale sweep P3 is deferred.
   - P2 attack sweep levels are reduced to $\{0\%, 30\%, 50\%\}$.
3. Series P1 and Series D are never truncated.
4. Any runtime deviation will be logged in Section 6 below.

---

## 6. Deviations Log
*(To be updated during execution if any deviations occur)*
- *Initial entry*: Plan formulated as specified. C-DYN recorded as NOT IMPLEMENTED; configuration A7 marked NOT RUNNABLE.
