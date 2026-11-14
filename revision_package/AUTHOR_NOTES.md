# AUTHOR NOTES — Internal Reference Only

> **CONFIDENTIAL / CANDIDATE & SUPERVISOR ONLY**  
> This document is strictly an internal analytical record. It is **never** to be submitted to reviewers or included in thesis text. It records dataset provenance warnings, code-vs-thesis claim audits, conflicts between repository artifacts and canonical numbers, and internal textual inconsistencies identified within Chapters 4 and 5.

---

## 1. PROVENANCE WARNING (Decision Rule D3)

```
========================================================================================
                                   PROVENANCE WARNING
========================================================================================
The raw RIPE Atlas measurement JSON archives (`ripe_ping.json` and `ripe_http.json`)
referenced in the thesis text (Chapter 5, Section 5.2.1) are NOT present in the codebase.
The repository implementation relies entirely on synthetic telemetry generated programmatically
by `scripts/generate_dataset.py`, `scripts/train_model.py`, and `node_service/src/node.py`.

IMPLICATIONS & DECISION RULES ENFORCED:
1. No raw RIPE Atlas row counts, real probe IDs, or live empirical distributions are claimed
   in the thesis revision text.
2. Section 5.2.1.5 (RIPE Suitability) was authored strictly using facts explicitly stated
   in the thesis itself (13,000 active probes, 8 derived statistical features, ping/HTTP
   complementarity, prior literature citations [45, 1]).
3. Figure F_R1 (per-feature empirical histograms) is marked SKIPPED in the deliverable package
   to avoid fabricating synthetic data as real empirical RIPE distributions.
========================================================================================
```

### Dataset Provenance Audit Details
- **Search Target**: `ripe_ping.json`, `ripe_http.json`, `ripe_atlas*.json`, raw telemetry csv archives.
- **Repository Finding**: None found. The data file used by `scripts/train_model.py` and `node_service` is `data/website_monitoring_dataset.csv` (10,000 rows, generated synthetically with Gaussian distributions matching the 8 statistical feature names).
- **Execution**: The offline detection ablation (Series D) was executed on `data/website_monitoring_dataset.csv` using Stratified 5-Fold Cross-Validation, accurately measuring the anomaly detection pipeline implemented in code.

---

## 2. Decision Rule D2: Code-vs-Thesis Claim Audit

The following table evaluates claims made in Chapters 4 and 5 against the actual code implementation:

| # | Thesis Claim | Thesis Location | Implementation Status in Code | File : Line | Notes / Architectural Reality |
|---|---|---|---|---|---|
| (i) | "dynamically changing reputation thresholds" | Ch. 4, Sec. 4.4.3 | **Not found** | `node_service/src/ml_consensus_engine.py:27` | Reputation thresholds are hardcoded constants: `QUARANTINE_THRESHOLD = 0.40`, `SLASH_THRESHOLD = 0.20`. They do not adapt dynamically over time. |
| (ii) | "dynamic load balancing" | Ch. 4, Sec. 4.4.1 | **Not found** | `node_service/src/shard_manager.py:48` | Node-to-shard mapping uses round-robin interleaving over sorted reputation scores (`i % num_shards`). No runtime workload-based dynamic load rebalancing exists. |
| (iii) | "automatic shard split/merge" | Ch. 5, Sec. 5.4 | **Not found** | `node_service/src/shard_manager.py:43` | Shard count is computed via a fixed static step-formula: `min(6, max(1, node_count // 10))`. There is no runtime shard splitting or merging protocol. |
| (iv) | "adaptive retry/transmission parameters" | Ch. 4, Sec. 4.4.1 | **Not found** | `node_service/src/epoch_manager.py` | Transaction batching and retry timeouts use static timeouts. No adaptive backoff or parameter retuning is implemented. |
| (v) | "ML models keep learning new attack patterns" | Ch. 4, Sec. 4.4.2 | **Not found** | `node_service/src/ml_consensus_engine.py:34` | Models (`rf_model.pkl`, `if_model.pkl`, `gb_meta_model.pkl`) are pre-trained offline and loaded in read-only inference mode. No online learning (`partial_fit`), dynamic retraining, or weight updating occurs during consensus runs. |

---

## 3. Conflict Registry: Repository Numbers vs. Canonical Numbers (Rule R2)

Rule R2 strictly prevents repository artifacts from leaking into thesis text. The following table records all detected discrepancies:

| Metric Parameter | Canonical Thesis Registry (Untouchable) | Conflicting Repository Value | Source Artifact in Repo | Rationale / Resolution |
|---|---|---|---|---|
| Random Forest Accuracy | 95.32% (Table 5.8) | 99.88% / 99.91% | `results/model_evaluation.csv`, `paper_results.txt` | Kept canonical in thesis text; 99.91% reported only in revision offline ablation (Table 5.13). |
| Stacked Ensemble Accuracy | 95.32% (Table 5.8) | 100.00% / 99.93% | `PROJECT_DOCUMENTATION.md:145` | Kept canonical (95.32%) in Table 5.8; 99.93% reported only in Table 5.13 as recomputed revision experiment. |
| Single-Node Throughput | 360 TPS (Table 5.9, 10 nodes) | 0.83 to 2.24 reports/s | `benchmark_output.txt`, `node_service` live logs | Real wall-clock report generation rate in local Python process vs simulated TPS in thesis benchmark. |
| Peak Throughput | 1292.05 TPS (Sec. 5.5.1) | 69.07 reports/s | `scripts/benchmark_simulation.py` | Local wall-clock harness throughput vs analytical simulation envelope in thesis. |
| Peak Scalability Throughput | 2509 TPS (Table 5.9, 190 nodes) | 29,411 analytical TPS | `viva_summary.md:88`, `PROJECT_DOCUMENTATION.md:210` | Analytical calculation based on block size / latency assumptions vs reported simulation Table 5.9. |
| PoW Baseline Throughput | 201 TPS (Table 5.9, 10 nodes) | 62.5 analytical TPS | `PROJECT_DOCUMENTATION.md:212` | Theoretical PoW formula vs reported simulation Table 5.9. |

---

## 4. Internal Inconsistencies Inside Existing Chapters 4 and 5

The following contradictions exist within the submitted thesis chapters themselves. Per Rule R1 and R10, these are documented here for the candidate and supervisor, and were **not** altered in existing text:

1. **Peak Throughput Contradiction (Chapter 5)**:
   - *Section 5.5.1* claims peak throughput is **1292.05 TPS** (at 10 nodes, 50 websites).
   - *Table 5.9* reports throughput scaling from **360 TPS** (at 10 nodes) up to **2509 TPS** (at 190 nodes) and **2500 TPS** (at 200 nodes).
   - *Analysis*: Section 5.5.1 refers to the 10-node parameter sweep benchmark, whereas Table 5.9 reports the 200-node scalability benchmark. The thesis text conflates "peak throughput of the parameter study" with "maximum system throughput".

2. **Consensus Latency Contradiction (Chapter 5)**:
   - *Section 5.5.3* states consensus latency is "average below 620 ms across the benchmark space".
   - *Table 5.9* lists Proposed Latency ranging between **0.897 s** and **0.902 s** (i.e., ~900 ms) across all node scales from 10 to 200 nodes.
   - *Analysis*: The benchmark space in Section 5.5.3 includes smaller node/website configurations where latency was lower, but Table 5.9 shows higher latency (~900 ms) when smart contract commits are included.

3. **Network Scalability Boundary Contradiction (Chapter 5)**:
   - *Section 5.5.9* states that the system "scales up to 50 nodes".
   - *Table 5.9* explicitly benchmarks and reports results for networks up to **200 nodes**.
   - *Section 5.5.1* claims throughput degrades "beyond 30 nodes", yet Table 5.9 shows throughput increasing monotonically from 10 to 190 nodes.
   - *Analysis*: Section 5.5.1 and 5.5.9 were written based on an early 50-node single-shard simulation, whereas Table 5.9 reflects the multi-shard scaling architecture up to 200 nodes.

4. **Anomaly Detection Pipeline Architecture Contradiction (Chapter 5)**:
   - *Section 5.3.1* describes a two-model backbone: Random Forest and Isolation Forest.
   - *Section 5.4 and Section 5.5.1* describe a three-model stacked ensemble: Random Forest + Isolation Forest feeding a Gradient Boosting meta-learner.
   - *Analysis*: Textual evolution during drafting left Section 5.3.1 referencing the base classifiers, while the actual implemented pipeline includes the meta-learner.

5. **Optimal Shard Count Contradiction (Chapter 4)**:
   - *Chapter 4, Section 4.4.3* argues that the optimal shard count is "8 to 12 shards".
   - *Chapter 4, Table 4.4* defines the simulation shard sweep as containing shards `{1, 2, 3, 5, 10}` (maximum 10 shards; 12 was never simulated).

---

## 5. Candidate Extra RIPE Atlas Facts (Needing Citations)

The following facts were considered during research but omitted from thesis text because they were not explicitly stated in the canonical chapters and lack direct citations in the manuscript:
- *RIPE Atlas probe hardware versions (v1, v2, v3, v4 anchor probes)*: Useful detail, but omitted to prevent unverified factual leakage.
- *RIPE Atlas measurement frequency*: Built-in ping measurements occur every 240 seconds by default; omitted because the thesis specifies a batched simulation window.
- *Global distribution statistics*: ~70% of active RIPE probes reside in the RIPE NCC service region (Europe/Middle East); omitted to adhere to general geographic diversity claims.

---

## 6. Deviations from Experiment Design (`01_ablation_design.md`)

1. **Chapter 4 Simulation Simulator**: Series P4 was successfully identified and extracted from `2ndUDScalability_Malicious.ipynb` / `scripts/cell2_code.py`. It was executed across all 6 configurations (Full, NoSharding, NoRepAssign, NoML, NoMitigation, Bare) over 4 random seeds, providing empirical data for Section 4.4.5.
2. **Adversary Attack Levels in P2**: All 5 attack levels ({0, 10, 30, 40, 50}%) and all 8 runnable configurations were executed successfully within time bounds.
3. **Execution Runtime**: Total execution time across Series P1, P2, P3, P4, and D was approximately 18 minutes on local CPU, avoiding any necessity to downscale parameter sweeps.

---

## 7. Diagnostic Pass on Ablation Results (Internal Technical Analysis)

*(Detailed findings documented in [`revision_package/DIAGNOSTICS.md`](file:///c:/Users/disha/Downloads/minor-project-main/minor-project-main/revision_package/DIAGNOSTICS.md))*

### 7.1 Throughput Computation & Shard Coordination Timing
- **Harness**: `run_ch5_trial()` in `revision_package/src/run_ablation.py:370-372`.
- **Formula**: `throughput_tps = total_reports_epoch / effective_cycle_time_s`, where `effective_cycle_time_s = max(0.2, (consensus_lat_ms + commit_lat_ms) / 1000.0)`.
- **Shard Coordination Timing**: Cross-shard synchronization delay (`sync_overhead = 15.0 * np.log2(k_shards + 1)`) is analytical and added to `consensus_lat_ms`. It is inside the analytical denominator, but real-time wall-clock network coordination is not measured.

### 7.2 Why A1 and A8 Yield Identical Throughput (4280.82 reports/s)
- Both force single shard ($k=1$), assigning all 50 nodes and 50 websites to Shard 0 ($2500$ reports/epoch).
- The analytical latency model evaluates to identical deterministic constants ($base\_shard\_lat = 455.0$ ms, $sync\_overhead = 15.0$ ms, $commit\_lat = 114.0$ ms, total $= 584.0$ ms).
- Under A8, ML scoring, EWMA, and mitigation are bypassed in Python; moreover, Python execution time does not enter the analytical throughput formula.

### 7.3 Per-Seed Values & Runtime Switch Proof (A0 vs A3 vs A5)
- Per-seed throughput for A0, A3, and A5 is identical because leader identity and mitigation flags do not alter shard membership or report counts in this simulation.
- **Leader Election Switch Proof**: Under A0, `leaders` are selected via `max(members, key=...)`. Under A3, `leaders` are chosen via `rng_epoch.choice(members)`. Attack success jumps from 15.0% to 85.0%, proving runtime switch execution.
- **Mitigation Switch Proof**: Under A0, penalty thresholds produce 168 ALLOW, 14 WARN, 18 QUARANTINE decisions per run. Under A5, all 200 decisions are forced to ALLOW (zero quarantine/slashing), proving the switch is evaluated.

### 7.4 Attack Success Rates: A1 (30%) vs A8 (15%) vs A4 (100%)
- **A4 (100%)**: With ML disabled, all nodes tie with reputation 1.0. Python's `max()` tie-breaker compares string node IDs (`'node_9' > 'node_50'`), systematically electing malicious nodes `node_5`..`node_9` in all shards.
- **A8 (15%)**: Single shard ($k=1$), random leader selection. $10/50 = 20\%$ theoretical probability of picking a malicious node. Empirically, 3 of 20 measured epochs picked malicious leaders ($15.0\%$).
- **A1 (30%)**: Single shard, reputation-weighted leader election with active sleeper agents. Sleeper nodes hold clean reputations through Epoch 2 and win leader election into Epoch 3 before EWMA penalizes them, causing 30% attack success across seeds.

### 7.5 Status of Thesis-Defined TPS Measurement Harness
- **Finding**: No harness exists in the codebase that measures committed-reports-per-second including live blockchain commit and real network cross-shard coordination.
- `measure_real_tps.py` intentionally excludes network and blockchain latency; `scalability_benchmark.py` measures HTTP polling cycles; `run_ablation.py` uses an analytical cycle time model.
- Per prompt instructions, this limitation is noted and no synthetic metric is invented.

### 7.6 Recomputed Classification Phrases (Joint CI & Holm $p$)
- **A1 (NoSharding)**: CI excludes 0, $p_{\text{Holm}} < 0.0001$ -> **measurable**
- **A2 (NoRepAssign)**: CI excludes 0 ([2.03%, 4.45%]), but $p_{\text{Holm}} = 0.06318 \ge 0.05$ -> **inconclusive** (changed from CI-only 'measurable')
- **A3 (NoRepLeader)**: CI includes 0, $p_{\text{Holm}} = 1.0$ -> **no detectable effect**
- **A4 (NoML)**: CI excludes 0, $p_{\text{Holm}} = 0.0181 < 0.05$ -> **measurable**
- **A5 (NoMitigation)**: CI includes 0, $p_{\text{Holm}} = 1.0$ -> **no detectable effect**
- **A6 (NoEWMA)**: CI excludes 0, $p_{\text{Holm}} = 0.04576 < 0.05$ -> **measurable**
- **A8 (BareBaseline)**: CI excludes 0, $p_{\text{Holm}} < 0.0001$ -> **measurable**

