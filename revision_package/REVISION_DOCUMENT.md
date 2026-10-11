# THESIS REVISION PACKAGE: CONSOLIDATED MANUSCRIPT INSERTIONS & REVIEWER RESPONSES

**Document Type:** Consolidated Thesis Revision Deliverable  
**Date:** October 11, 2026  
**Git Commit Hash:** `ca1b94ef6ad8ad1c41ed99838dca4090ccb240f5`  
**Target Repository:** DecenWatch — Decentralized Website Monitoring System  

---

## Executive Summary of Changes
This revision package addresses Reviewer Comments 1 and 2 by providing empirical ablations, scope qualifications, and architectural clarifications across Chapters 4, 5, and the Appendix:
1. **Chapter 4 (Section 4.4.5):** Scope of attribution statement qualifying Chapter 4 simulation results as whole-system properties.
2. **Chapter 5 (Section 5.2.1.5):** Methodological rationale for RIPE Atlas suitability, telemetry feature derivation, and synthetic adversary injection.
3. **Chapter 5 Attribution Amendments:** Formal caveats appended to Sections 5.5.7, 5.5.8, 5.5.9, and 5.6 clarifying integrated system performance.
4. **Chapter 5 (Section 5.5.11):** Metric taxonomy table separating detection-layer metrics (F1-score, AUC) from system-layer blockchain metrics (TPS, latency).
5. **Chapter 5 (Section 5.5.12):** Rigorous controlled ablation isolating ML scoring, reputation leader election, mitigation, and EWMA under 50-node multi-seed configurations.
6. **Appendix:** Statistical evaluation of prototype anomaly detection ensemble on 13 synthetic behavioral features.
7. **Point-by-Point Response to Reviewers:** Complete verbatim quotes, formal responses, and 13-item compliance matrix.
8. **Insertion Guide:** Definitive mapping of all new sections, tables, and figures to exact manuscript anchors with proposed continuous numbering.

---

# PART A: CHAPTER 4 ADDITIONS

# Section 4.4.5: Scope of Attribution

The results of Sections 4.4.1 to 4.4.4 characterise the integrated ML-Rep framework, in which ML-based malicious-miner detection, reputation-based validator selection and sharding operate together, under the simulation parameters of Table 4.4. Differences against PoW, PoS and the approaches of Zhang et al. [145] and Cholevas et al. [28] are differences between complete systems. The reasons given in Sections 4.4.1 to 4.4.3 for the observed behaviour describe mechanisms by which each component can influence performance; they are not measured, separate percentage contributions.

A component-wise throughput and latency ablation of the Chapter 4 simulation is not reported. The available simulator uses an analytical transaction model rather than empirical measurements from a deployed multi-node network; component-wise percentage claims under such models are not supported. Accordingly, the performance of the Chapter 4 framework is attributed to the integrated system under the simulation parameters of Table 4.4. The corresponding controlled security ablation for the website-monitoring framework is presented in Section 5.5.12.

---

# PART B: CHAPTER 5 ADDITIONS AND AMENDMENTS

## 1. Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework
*(Insert immediately following Section 5.2.1.4, with forward reference from opening paragraph of Section 5.2.1)*

# Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across diverse geographic regions and autonomous systems;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table 5.6 maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

### [Table abl_ripe_mapping]: Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics
| Requirement | Platform Characteristic | Specification in This Framework |
|---|---|---|
| (P1) Multi-observer vantage | Distributed global measurement network | more than 13,000 active RIPE Atlas probes |
| (P2) Geographic diversity | Multi-region deployment | Probes deployed across multiple global continents and autonomous systems |
| (P3) Dual latency & availability | Complementary probing mechanisms | ICMP ping round-trip times paired with HTTP availability checks |
| (P4) Behavioral feature extraction | Time-series telemetry derivation | 8 statistical features: avg_latency, latency_var, std_latency, skewness, kurtosis, p95_latency, max_latency, failure_rate (8 features) |
| (P5) Controlled ground-truth | Predominantly benign platform | Benign telemetry baseline with controlled synthetic perturbations |

The selection of concurrent ICMP ping and HTTP measurement streams provides essential complementary telemetry. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these two data streams allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency. This multi-dimensional characterization enables the anomaly detection pipeline to distinguish transient network congestion from deliberate reporting falsification.

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior and authentic network diversity across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al. [45] and Aben et al. [1]. In this research, adversarial behavior is introduced through controlled perturbations (Section 5.2.2) to evaluate Byzantine resilience. Consequently, the detection performance reported in Table 5.8 and Figure 5.6 evaluates the capability of the machine-learning pipeline to separate injected adversarial anomalies from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.

The suitability of this dataset for validating the proposed framework is discussed in Section 5.2.1.5.

---

## 2. Chapter 5 Scope and Attribution Clarifications
*(Amendments appended to Sections 5.5.7, 5.5.8, 5.5.9, and 5.6)*

# Chapter 5 Scope and Attribution Clarifications

### (a) Amendment to Section 5.5.7 (Following the Three Design Components List)
These three components operate together in the evaluated framework. The difference between the proposed framework and the PoW baseline in Figure 5.12 is a difference between two complete systems and should be read as a property of the integrated architecture, not as additive contributions of the listed components. The individual effect of each component under controlled conditions is examined in Section 5.5.12.

### (b) Amendment to Section 5.5.8
The comparison with PoW, RepChain and ICN-Rep is a comparison between complete protocols; it does not isolate which element of the proposed architecture is responsible for an observed difference.

### (c) Amendment to Section 5.5.9
The improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7); component-level effects are reported only in Section 5.5.12.

### (d) Amendment to Section 5.6 (Summary)
A controlled ablation quantifying the independent effect of each architectural component is reported in Section 5.5.12.

---

## 3. Section 5.5.11: What the Reported Metrics Demonstrate
*(Insert immediately preceding Section 5.5.12)*

# Section 5.5.11: What the Reported Metrics Demonstrate

The evaluation in this chapter reports metrics at two distinct layers of the system. Detection-layer metrics (Accuracy, Precision, Recall, F1-score and AUC; Table 5.8 and Figure 5.6) quantify how well the stacked machine-learning engine separates malicious from benign monitoring nodes on the RIPE Atlas-derived dataset. System-layer metrics (throughput in TPS, consensus latency and attack success rate; Table 5.9 and Figures 5.7 to 5.13) quantify the behaviour of the integrated blockchain simulation. These metrics measure different aspects of the system and are not interchangeable: a high F1-score or AUC does not by itself imply high throughput or low latency, and a high throughput does not by itself imply accurate detection. The reported results describe the integrated framework, that is, RIPE Atlas-derived telemetry, ML-based anomaly detection, reputation-aware node management and reputation-aware dynamic sharding, under the tested configurations of Table 5.7. They do not, on their own, isolate the independent contribution of each architectural component; Section 5.5.12 addresses this with a controlled ablation.

### [Table abl_metric_taxonomy]: Metric Taxonomy and Scope of Support
| Metric | Layer | Computed from | Canonical value in this thesis | What it supports | What it does not support |
|---|---|---|---|---|---|
| Accuracy, Precision, Recall, F1-score | Detection layer | Supervised classification of RIPE Atlas-derived telemetry features against injected perturbations (Table 5.8) | Accuracy 95.32 %, Precision 91.45 %, Recall 84.37 %, F1 87.77 % | Distinguishing malicious from benign reporting profiles under static perturbation signatures | Does not measure blockchain transaction throughput, consensus latency, or mitigation effectiveness |
| ROC-AUC | Detection layer | Threshold-independent ranking of anomaly detection scores across test folds (Table 5.8) | AUC approximately 0.91 | Discrimination capability of the ensemble across varying detection thresholds | Does not measure consensus resilience or runtime leader election vulnerability |
| Peak Throughput | System layer | Committed transactions per second across varying network sizes and shard counts (Table 5.9) | Peak 1292.05 TPS | Transaction capacity of the integrated dynamic sharding protocol under saturated workload | Does not isolate the individual speedup contributed by sharding versus pipelining or batching |
| Mean Throughput | System layer | Average transaction commit rate across multi-node simulation benchmarks (Table 5.9) | Mean approximately 351.13 TPS | Baseline capacity of the sharded consensus network under standard evaluation loads | Does not establish individual throughput contributions of machine learning or reputation updates |
| Consensus Latency | System layer | End-to-end elapsed time per block commit cycle under multi-shard consensus (Section 5.2.2) | Average below 620 ms | Low-latency finality achieved by the integrated framework across sharded committees | Does not decompose latency into separate network, serialization, or smart contract execution components |
| ML Computational Overhead | System layer (Detection cost) | Local execution time for feature extraction and model inference per report batch (Section 5.5.3) | Approximately 10 to 35 ms per batch | Feasibility of in-process anomaly detection on node hardware without stalling consensus | Does not include cross-shard network synchronization or distributed RPC overhead |
| Attack Success Rate | Security layer | Percentage of epochs in which adversarial nodes influence consensus outcomes under 20% Byzantine fraction (Section 5.5.5) | PoW 23.63 % ± 1.28 % vs proposed 4.74 % ± 5.90 % | Resilience of reputation-weighted leader election and committee formation against Byzantine disruption | Does not provide component-wise attribution to reputation updates versus quarantine mitigation |

---

## 4. Section 5.5.12: Controlled Ablation: Component-Level Attribution
*(Insert following Section 5.5.11)*

# Section 5.5.12: Controlled Ablation: Component-Level Attribution

### 5.5.12.1 Motivation and Analytical Scope
The comparative evaluations in Sections 5.5.1 through 5.5.11 evaluate the proposed framework as an integrated system against baseline protocols (Proof-of-Work, RepChain, and ICN). While those experiments establish overall system performance, they evaluate all framework mechanisms operating concurrently: anomaly detection, reputation updating, dynamic sharding, and reputation-weighted consensus. Consequently, they do not isolate how much each individual component contributes to the observed improvements, whether any component is redundant, or whether the overhead of maintaining the machine learning and sharding pipelines is justified by proportional security and performance benefits. This section reports such experiments for the security and detection layers of the framework.

Throughput and latency values reported in earlier sections reflect the integrated system; decomposing their attribution to individual pipeline components would require an execution-trace harness that isolates shard coordination, network serialization, and blockchain commit overhead. Because the current prototype simulates consensus rounds without distributed transaction execution traces, this ablation studies component contributions to security (malicious leader election rate, malicious block proposal share) and detection accuracy, which are directly measurable from the prototype's state transitions, rather than reporting synthetic throughput or latency decomposition.

The contribution of sharding itself to throughput, latency or security is not measured in this study: configuration A1 is a single-shard variant used only within the single-shard comparison family, and no security effect of sharding is claimed.

### 5.5.12.2 Experimental Design and Neutral Replacement Logic
The controlled ablation was executed using the in-process `SecurityAblationHarness` simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20 % malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from {3, 4, 5} (epochs 5, 4, 4, 3, 3 for seeds 42, 43, 44, 45, 46). Telemetry features are generated by the prototype's simulator (generate_dataset()).

Table [Table abl_design] specifies the eight evaluated configurations using the Phase 1 architectural definitions.

### [Table abl_design]: Controlled Ablation Configuration Definitions
| Config ID | Architecture Component | Active Shards ($k$) | Definition and Neutral Replacement Logic |
|---|---|:---:|---|
| **A0** (Reference) | Full system | 6 | All components enabled simultaneously |
| **A1** | Single shard | 1 | Dynamic sharding disabled; all nodes placed in a single shard |
| **A2** | Random shard assignment | 6 | Reputation-aware assignment disabled; seeded uniform random node assignment |
| **A3** | Random leader election | 6 | Reputation weighting disabled; leader selected uniformly at random within each shard |
| **A4** | No ML scoring | 6 | ML scoring disabled; reputations tie at initial value (1.0) |
| **A5** | No mitigation | 6 | Quarantine and slashing disabled; all nodes remain in ALLOW tier |
| **A6** | NoEWMA (alpha = 1.0) | 6 | Exponential smoothing disabled; reputation equals raw ML score |
| **A8** | Baseline (No ML, No Mitigation) | 1 | Single shard with ML scoring, mitigation, and reputation weighting disabled |

### 5.5.12.3 Security Layer Attribution
The security metric evaluated across configurations is the attack success rate, defined specifically as the percentage of measured epochs in which a malicious node is elected leader in at least one shard. This metric serves as an operational proxy for consensus vulnerability and is not identical to the thesis definition (influence on consensus outcome).

The attack success proxy reported here is the percentage of measured epochs in which a malicious node is elected leader in at least one shard, measured in a controlled in-process harness (30 epochs, 5 seeds); it is not directly comparable with the attack success rates of Section 5.5.5 (PoW 23.63 % ± 1.28 %, proposed 4.74 % ± 5.90 %), which remain the reported results.

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value:
$$P(\text{Malicious Leader}) = 1 - (1 - f)^k$$
For multi-shard configurations ($k = 6$ shards, $f = 0.20$, 10 malicious nodes out of 50), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\%$. For single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\%$.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
1. Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
2. Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
3. Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).

Under A3 ML scoring is active, so shard assignment sorts by reputation and spreads malicious nodes across shards, and leaders are drawn at random; under A4 all reputations tie at 1.0, shard rosters are formed from the shuffled order without reputation balancing, and leaders are drawn at random among the tied nodes (run_security_ablation.py:140-168).

### [Table abl_security]: Security Ablation Results (Malicious Leader Selection Rate, $f=20\%$)
| Config ID | Active Shards ($k$) | Attack Success Rate (%) [Mean ± SD] | 95% CI (%) | Malicious Leader Epochs (Mean) | Difference vs Ref (pp) | 95% CI of Difference | Paired $t$ | $p$-value (Holm) | Classification |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **A0** (Reference) | 6 | 0.00% ± 0.00% | [0.00%, 0.00%] | 0.0 | — | — | — | — | reference |
| **A1** | 1 | 0.00% ± 0.00% | [0.00%, 0.00%] | 0.0 | +0.00 | [+0.00%, +0.00%] | — | — | identical to the full system in every seed on this metric |
| **A2** | 6 | 2.00% ± 1.83% | [-0.27%, 4.27%] | 0.6 | +2.00 | [-0.27%, +4.27%] | 2.45 | 0.21145 | inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05; n = 5 seeds limits statistical power) |
| **A3** | 6 | 71.33% ± 8.03% | [61.37%, 81.30%] | 21.4 | +71.33 | [+61.37%, +81.30%] | 19.87 | 0.00018 | measurable |
| **A4** | 6 | 77.33% ± 8.63% | [66.62%, 88.05%] | 23.2 | +77.33 | [+66.62%, +88.05%] | 20.04 | 0.00018 | measurable |
| **A5** | 6 | 0.00% ± 0.00% | [0.00%, 0.00%] | 0.0 | +0.00 | [+0.00%, +0.00%] | — | — | identical to the full system in every seed on this metric |
| **A6** | 6 | 0.67% ± 1.49% | [-1.18%, 2.52%] | 0.2 | +0.67 | [-1.18%, +2.52%] | 1.00 | 0.74780 | no detectable effect at this sample size |
| **A8** | 1 | 16.00% ± 7.60% | [6.56%, 25.44%] | 4.8 | +16.00 | [+6.56%, +25.44%] | 4.71 | 0.00926 | measurable vs A1 |

Figure [Figure abl_security_p1] presents the P1 attack success rates per configuration, and Figure [Figure abl_attack_sweep] displays the Series P2 attack fraction sweep across $f \in \{0.0, 0.10, 0.30, 0.40, 0.50\}$ (evaluated over 3 independent seeds). For the multi-shard family ($k = 6$), theoretical random expectation evaluates to 0.00 % at $f = 0.00$, 46.86 % at $f = 0.10$, 88.24 % at $f = 0.30$, 95.33 % at $f = 0.40$, and 98.44 % at $f = 0.50$. Configuration A3 records observed rates of 0.00 % (signed difference: 0.00 pp), 37.78 % ± 5.09 % (signed difference: -9.08 pp), 83.33 % ± 3.33 % (signed difference: -4.91 pp), 91.11 % ± 1.92 % (signed difference: -4.22 pp), and 96.67 % ± 3.33 % (signed difference: -1.77 pp). In comparison, configuration A0 suppresses attack success to 0.00 % at $f = 0.00$ and $f = 0.10$, 2.22 % ± 1.92 % at $f = 0.30$, 3.33 % ± 0.00 % at $f = 0.40$, and 3.33 % ± 0.00 % at $f = 0.50$. In the single-shard baseline family ($k = 1$), expected random selection evaluates to 0.00 %, 10.00 %, 30.00 %, 40.00 %, and 50.00 %; configuration A8 records observed rates of 0.00 % (diff: 0.00 pp), 7.78 % ± 5.09 % (diff: -2.22 pp), 32.22 % ± 5.09 % (diff: +2.22 pp), 41.11 % ± 5.09 % (diff: +1.11 pp), and 53.33 % ± 3.33 % (diff: +3.33 pp). Configuration A1 records 0.00 %, 0.00 %, 1.11 % ± 1.92 %, 0.00 %, and 1.11 % ± 1.92 %.

### 5.5.12.4 Mitigation and Participation Dynamics
Table [Table abl_participation] and Figure [Figure abl_participation] report the node participation and penalty enforcement outcomes across the 30 measured epochs:
1. **Malicious participation share**: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes × 30 epochs = 300 malicious node-epochs per seed; 1,500 total across all 5 seeds). Before sleeper activation (activation epochs drawn from {3, 4, 5}), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (mean 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80% ± 0.84%. If restricted to post-activation epochs, the malicious participation share is 2.02% ± 0.02%. For A4, A5, and A8, the malicious participation share is 100 % by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
2. **Honest penalty rate**: honest_penalty_rate was 0 % in all configurations across all seeds.
3. **Time to first quarantine**: Time-to-first-quarantine is determined by the EWMA update rule (alpha = 0.3) and the quarantine threshold, so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, alpha = 1.0), consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance; sign test p = 0.0625, which cannot reach 0.05. Because honest_penalty_rate was 0 % in all configurations, this harness cannot measure the stability benefit that EWMA smoothing is designed to provide.

### [Table abl_participation]: Mitigation and Node Participation Dynamics
| Config ID | Description | Malicious Participation Share (%) [Mean ± SD] | 95% CI (%) | Difference vs Ref (pp) | $p$-value (Holm) | Honest Penalty Rate (%) | Time to First Quarantine (Epochs) | Classification |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **A0** (Reference) | Full system | 2.80% ± 0.84% | [1.76%, 3.84%] | — | — | 0.00% | 2.0 ± 0.0 | reference |
| **A1** | Single shard | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A2** | Random shard assignment | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A3** | Random leader election | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A4** | No ML scoring | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A5** | No mitigation | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A6** | No EWMA (alpha = 1.0) | 0.80% ± 0.84% | [-0.24%, 1.84%] | -2.00 | — | 0.00% | 0.0 ± 0.0 | consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 |
| **A8** | Baseline (No ML, No Mitigation) | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring and mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |

### 5.5.12.5 Detection Layer Ablation
To evaluate the contribution of individual machine learning components within the anomaly detection pipeline, 5-fold cross-validation ablations were conducted on the 8,000 samples of the primary prototype dataset across its 13 behavioural features: accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency. A secondary evaluation on an adversarial hard benchmark of 4,500 samples was also performed. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix [Section app_detection_ablation], with summary comparisons shown in Figure [Figure abl_detection].

### 5.5.12.6 Measured Compute Overhead
Table [Table abl_overhead] reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using `time.perf_counter()` around the real Python function executions. Values are reported to 4 significant digits with 95% confidence intervals. The total measured in-process compute time across all five subroutines averages 52.88 ms per epoch across the 50-node network. The "Share of Measured Compute" represents the exact component execution time divided by the total measured compute (52.88 ms).

### [Table abl_overhead]: Measured Execution Time Overhead by Pipeline Stage
| Consensus Pipeline Stage | Mean Execution Time (ms) | 95% CI (ms) | Share of Measured Compute (%) |
|---|:---:|:---:|:---:|
| ML Scoring | 52.82 | [52.54, 53.09] | 99.88% |
| Shard Assignment | 0.02773 | [0.02729, 0.02817] | 0.05244% |
| Leader Election | 0.01562 | [0.01537, 0.01588] | 0.02954% |
| Mitigation Evaluation | 0.01197 | [0.01149, 0.01245] | 0.02264% |
| EWMA Smoothing | 0.009813 | [0.009091, 0.01054] | 0.01856% |

Measured in-process wall-clock overhead in this harness; the reported ML overhead of approximately 10 to 35 ms per report batch (Section 5.5.3) remains the thesis result.
Shares are computed over the five listed components; the corresponding column of component_timing_summary.csv uses total epoch compute as denominator and gives 99.47 % for ML scoring.

### 5.5.12.7 Observational Decomposition of Canonical Table 5.9
Table [Table abl_canonical_decomp] provides an observational, non-causal decomposition of headline Table 5.9, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark (illustrated in Figure [Figure abl_canonical_decomp]).

### [Table abl_canonical_decomp]: Observational Scaling Decomposition (Derived from Table 5.9)
| Network Size ($N$) | Shards ($k$) | Proposed TPS | PoW TPS | Proposed TPS / Shard | Proposed-to-PoW TPS Ratio | Latency reduction (fraction) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 1 | 360 | 201 | 360.0 | 1.791 | 43.94 % |
| 20 | 1 | 359 | 202 | 359.0 | 1.777 | 43.57 % |
| 30 | 2 | 724 | 411 | 362.0 | 1.762 | 43.64 % |
| 40 | 2 | 722 | 410 | 361.0 | 1.761 | 43.58 % |
| 50 | 2 | 719 | 408 | 359.5 | 1.762 | 43.69 % |
| 60 | 3 | 1111 | 638 | 370.3 | 1.741 | 43.41 % |
| 70 | 3 | 1110 | 639 | 370.0 | 1.737 | 43.71 % |
| 80 | 3 | 1111 | 638 | 370.3 | 1.741 | 43.68 % |
| 90 | 4 | 1538 | 887 | 384.5 | 1.734 | 43.48 % |
| 100 | 4 | 1541 | 882 | 385.2 | 1.747 | 43.98 % |
| 110 | 4 | 1544 | 889 | 386.0 | 1.737 | 43.71 % |
| 120 | 4 | 1536 | 886 | 384.0 | 1.734 | 43.52 % |
| 130 | 5 | 2003 | 1156 | 400.6 | 1.733 | 43.68 % |
| 140 | 5 | 2005 | 1155 | 401.0 | 1.736 | 43.85 % |
| 150 | 5 | 1999 | 1156 | 399.8 | 1.729 | 43.69 % |
| 160 | 5 | 2002 | 1155 | 400.4 | 1.733 | 43.59 % |
| 170 | 6 | 2500 | 1446 | 416.7 | 1.729 | 43.91 % |
| 180 | 6 | 2498 | 1448 | 416.3 | 1.725 | 43.65 % |
| 190 | 6 | 2509 | 1450 | 418.2 | 1.730 | 43.84 % |
| 200 | 6 | 2500 | 1444 | 416.7 | 1.731 | 43.62 % |

Node count and shard count rise together (shards is a step function of nodes), so this table cannot separate the effect of shards from the effect of network size; PoW, RepChain and ICN-Rep are different protocols, so differences against them are differences between complete systems; the observation is descriptive and not an attribution.

### 5.5.12.8 Dynamic Difficulty Adjustment and Adaptive Mechanisms
Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline. The proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to difficulty adjustment, and the ablation does not include it.

### 5.5.12.9 Interpretation and Scope
Under the controlled ablation configuration (Table [Table abl_design]), removing reputation-weighted leader election (A3) or ML scoring (A4) produced the primary increases in the attack success proxy (+71.33 and +77.33 percentage points respectively, Holm p = 0.00018 from CSV). Disabling reputation-ranked shard assignment (A2) was inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05, n = 5 seeds limits power). Disabling mitigation (A5) yielded no difference (0.00 pp across all seeds), and disabling EWMA smoothing (A6) yielded no detectable effect at this sample size (+0.67 pp, Holm p = 0.74780 >= 0.05). In the single-shard baseline family, A8 vs A1 showed the combined effect of removing ML scoring, reputation leader election, mitigation and EWMA smoothing in a single shard (+16.00 pp, Holm p = 0.00926). In the detection layer, Random Forest alone and the stacked ensemble showed no statistically significant difference under cross-validation (95% CI [-0.043 pp, +0.091 pp] spans zero).

These effects describe the tested simulated network (50 nodes, 5 seeds, 30 epochs, synthetic adversary) and are not extrapolated.

Throughput and latency improvements reported in Sections 5.5.1 to 5.5.8 are attributed to the integrated framework under the tested settings (Table 5.7); component-wise throughput or latency percentages are not claimed.

### Embedded Figures for Section 5.5.12

#### Figure 5.14: Security Ablation Attack Success Proxy (P1)
![Figure 5.14: Security Ablation Attack Success Proxy (P1)](figures/F_A11_security_p1_attack_success.png)
*Figure 5.14: Malicious leader selection rate (%) under 20% Byzantine load across ablation configurations (mean, 95% CI, and individual seeds), grouped by committee count ($k=6$ vs $k=1$).*

#### Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep)
![Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep)](figures/F_A5_attack_sweep.png)
*Figure 5.15: Measured attack success rate (%) as a function of adversarial node fraction $f \in [0.10, 0.50]$ for multi-shard ($k=6$) and single-shard ($k=1$) configurations, compared against the theoretical unweighted random baseline $1 - (1 - f)^k$ (dashed line).*

#### Figure 5.16: Malicious Node Participation Share (P1)
![Figure 5.16: Malicious Node Participation Share (P1)](figures/F_A9_malicious_participation.png)
*Figure 5.16: Malicious node participation share (%) across ablation configurations. Configurations A4, A5, and A8 experience 100% participation by construction due to inactive mitigation.*

#### Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9)
![Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9)](figures/F_A10_canonical_decomposition.png)
*Figure 5.18: Observational scaling behavior from headline Table 5.9. Left: proposed throughput per shard across node counts. Right: throughput speedup ratio of proposed protocol relative to Proof-of-Work baseline.*

---

## 5. Appendix: Machine Learning Anomaly Detection Ablation

# Appendix: Detection-Layer Component Ablation

### 1. Prototype Feature Set and Experimental Setup
These experiments were run on the 13 behavioural features of the implemented prototype (accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the results therefore describe the relative behaviour of the model variants on the prototype's feature set and are not a re-evaluation of the reported pipeline.

These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; Table 5.8 remains the reported result of the integrated pipeline and the values are not directly comparable.

### [Table app_det_primary]: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (8,000 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 98.66 ± 0.28 | 97.28 ± 1.25 | 97.40 ± 1.42 | 97.33 ± 0.56 | 0.9989 ± 0.0004 |
| Random Forest (RF alone) | 99.91 ± 0.10 | 100.00 ± 0.00 | 99.65 ± 0.42 | 99.82 ± 0.21 | 1.0000 ± 0.0000 |
| RF + IF (Simple Average) | 99.88 ± 0.13 | 100.00 ± 0.00 | 99.50 ± 0.50 | 99.75 ± 0.25 | 0.9999 ± 0.0001 |
| Stacked Ensemble (Full) | 99.93 ± 0.08 | 100.00 ± 0.00 | 99.70 ± 0.33 | 99.85 ± 0.16 | 0.9982 ± 0.0033 |

### [Table app_det_primary_diff]: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.024 ± 0.054 | [-0.043, +0.091] | 1.000 | 0.37390 | -0.0017 ± 0.0033 | [-0.0058, +0.0023] | -1.193 | 0.29883 |
| Stacked minus IF alone | +2.522 ± 0.502 | [+1.899, +3.145] | 11.236 | 0.00036 | -0.0007 ± 0.0032 | [-0.0047, +0.0033] | -0.458 | 0.67065 |
| Stacked minus RF+IF Average | +0.102 ± 0.105 | [-0.029, +0.233] | 2.168 | 0.09605 | -0.0017 ± 0.0033 | [-0.0058, +0.0024] | -1.162 | 0.30981 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

Because the 95% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset.

### [Table app_det_hard]: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 84.89 ± 0.48 | 99.53 ± 0.49 | 54.93 ± 1.65 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.18 ± 0.29 | 99.39 ± 0.55 | 98.13 ± 0.90 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.00 ± 0.35 | 99.86 ± 0.19 | 97.13 ± 1.10 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.22 ± 0.22 | 99.20 ± 0.88 | 98.47 ± 0.80 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

### [Table app_det_hard_diff]: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.072 ± 0.327 | [-0.333, +0.477] | 0.493 | 0.64781 | -0.0015 ± 0.0020 | [-0.0040, +0.0010] | -1.716 | 0.16135 |
| Stacked minus IF alone | +28.052 ± 1.484 | [+26.210, +29.894] | 42.280 | 0.00000 | +0.0164 ± 0.0036 | [+0.0119, +0.0208] | 10.241 | 0.00051 |
| Stacked minus RF+IF Average | +0.354 ± 0.571 | [-0.355, +1.063] | 1.387 | 0.23771 | -0.0012 ± 0.0018 | [-0.0034, +0.0010] | -1.512 | 0.20511 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.

#### Figure A.1: Detection Model Performance Across Validation Folds
![Figure A.1: Detection Model Performance Across Validation Folds](figures/F_A6_detection_ablation.png)
*Figure A.1: F1-score and ROC-AUC (mean ± SD across 5 cross-validation folds) for Random Forest, Isolation Forest, RF+IF Average, and Stacked Ensemble across primary and hard feature evaluation sets.*

---

# PART C: RESPONSE TO REVIEWERS

# Point-by-Point Response to Reviewer Comments

This document provides our detailed response to Reviewer Comments 1 and 2, outlining the architectural clarifications, new empirical ablation studies, methodological analyses, and textual amendments incorporated into the thesis revision package.

---

## Response to Reviewer Comment 1

### Reviewer Comment 1 (Verbatim)
> *"The paper reports substantial improvements in throughput and latency. The candidate must clarify how much of the improvement comes from the proposed ML-based consensus mechanism itself versus sharding, dynamic difficulty adjustment, and other architectural modifications, so the reader can distinguish the contribution of each component. Required explanation: the current comparative results do not independently quantify the percentage of throughput or latency improvement attributable to each component. Such attribution requires controlled ablation experiments in which one component is removed or disabled at a time while dataset, workload, random seeds, network size and other parameters are held constant. Unless a corresponding controlled experiment is reported, no separate numerical gain is assigned to difficulty adjustment, reputation, mitigation or sharding. The results support the performance of the integrated framework under the tested settings, not a causal percentage contribution per component."*

### Response
We thank the reviewer. The throughput and latency results of Sections 5.5.1 to 5.5.8 characterise the integrated framework under the tested configurations, and the original manuscript did not assign separate numerical gains to individual components. We have revised the attribution wording in Sections 5.5.7 to 5.5.9 and added a Chapter 4 scope statement (Section 4.4.5). We also added a controlled ablation (new Section 5.5.12) in which one component at a time was disabled with the dataset generator, workload, seeds (42 to 46), network size (50 nodes) and epoch settings held constant. The ablation covers the security layer and the detection layer. Under that configuration, disabling reputation-weighted leader election (+71.33 pp) or ML scoring (+77.33 pp) increased the leader-election attack proxy, while no detectable effect was found for mitigation or EWMA smoothing on that metric. A controlled throughput and latency ablation was not possible with the available harness, which does not measure live committed transactions per second, and we therefore do not claim component-wise throughput or latency percentages; this is stated in Section 5.5.12 and listed as future work. Dynamic difficulty adjustment is a Proof-of-Work parameter that exists only in the PoW baseline; the proposed framework does not include it, so no gain is attributed to it.

### Where Changed
- **Section 4.4.5**: Added Chapter 4 Scope of Attribution statement clarifying whole-system evaluation.
- **Section 5.2.1.5**: Added RIPE Atlas suitability rationale, telemetry feature derivation, and synthetic perturbation scope.
- **Sections 5.5.7, 5.5.8, 5.5.9, 5.6**: Appended whole-system attribution clarifications.
- **Section 5.5.11**: Added Metric Taxonomy and Scope of Support table (Table 5.7) distinguishing detection metrics from system metrics.
- **Section 5.5.12**: Added controlled ablation study with design constants (Table 5.10), security ablation results (Table 5.11, Figures 5.14, 5.15), mitigation dynamics (Table 5.12, Figure 5.16), detection ablation (Table 5.13, Figure 5.17), computational overhead (Table 5.14), and observational decomposition (Table 5.15, Figure 5.18).
- **Appendix**: Added prototype detection ablation and paired difference evaluations (Tables A.1–A.4).

---

## Response to Reviewer Comment 2

### Reviewer Comment 2 (Verbatim)
> *"Part (a): Clarify what the website-monitoring (RIPE Atlas) results demonstrate. They evaluate the combined architecture: RIPE Atlas-derived telemetry, ML anomaly detection, reputation-aware node management, sharded processing. F1-score and AUC describe the classification performance of the anomaly-detection pipeline; throughput and latency describe the integrated blockchain simulation. These measure different aspects and must not be treated as interchangeable evidence.*  
> *Part (b): The current experiments show combined performance and do not isolate component contributions. To quantify individual effects, a controlled ablation compares the same system with and without sharding, with fixed versus ML-predicted difficulty, and with versus without reputation-based mitigation, using the same workload and repeated runs. Without it, improvements are attributed to the integrated framework as a whole and no unmeasured component-wise percentages are claimed.*  
> *Part (c): Explain more explicitly why the RIPE Atlas dataset is particularly suitable for validating the framework: it provides distributed measurements from geographically distributed probes and complementary Ping and HTTP measurements, from which latency, RTT, variability and website-failure characteristics are derived."*

### Response
New Section 5.5.11 states that detection-layer metrics (F1-score, AUC) and system-layer metrics (throughput, latency) measure different aspects and are not interchangeable evidence, and that the results describe the integrated framework. Section 5.5.12 provides controlled comparisons with and without ML scoring, reputation-based leader election and shard assignment, mitigation, and EWMA smoothing, using the same workload and repeated runs; the shard-count dependence of the metric is explained and only equal-shard-count configurations are compared. A throughput and latency ablation and a with/without sharding comparison are not reported (stated limitation). New Section 5.2.1.5 explains why RIPE Atlas suits the framework: many distributed probes, complementary ping and HTTP measurements, the derived latency, RTT, variability and failure-rate features, and a predominantly honest baseline for controlled adversary injection; it also states that adversarial behaviour is injected.

### Where Changed
- **Section 5.2.1.5**: Details the 5 validation properties (P1–P5), platform mapping (Table 5.6), and complementary ping/HTTP measurement roles.
- **Section 5.5.11**: Formulates metric taxonomy (Table 5.7) separating detection and system layers.
- **Section 5.5.12**: Implements controlled ablation (50 nodes, seeds 42–46, 30 epochs) isolating ML, reputation leadership, mitigation, and EWMA under equal-shard comparisons.
- **Section 5.5.12.1**: Explicitly documents throughput/latency and sharding attribution limitations.
- **Section 5.5.12.8**: Clarifies that dynamic difficulty adjustment is PoW-only and absent from the framework.

---

## Compliance Matrix

| # | Requirement / Intent | Thesis Section / Artifact | Table / Figure | Status |
|---|---|---|---|---|
| 1 | Clarify component contributions vs sharding, difficulty adjustment, and architectural modifications | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.11, Table 5.12, Table 5.14 | Addressed |
| 2 | State comparative results do not independently quantify percentage throughput/latency per component | Sec. 5.5.12.1, Sec. 5.5.7, Sec. 5.5.8, Sec. 5.5.9 | — | Addressed |
| 3 | Controlled ablation holding dataset, workload, seeds, network size, and parameters constant | Sec. 5.5.12.2, `security_ablation_runs.csv` | Table 5.10, Table 5.11 | Addressed |
| 4 | Assign no separate numerical gain to difficulty adjustment, reputation, mitigation, or sharding | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.11, Table 5.14 | Addressed |
| 5 | State results support performance of integrated framework under tested settings, not causal percentages | Sec. 5.5.7, Sec. 5.5.9, Sec. 5.5.12.1, Sec. 5.5.12.9 | — | Addressed |
| 6 | Clarify what RIPE Atlas results demonstrate (combined architecture: telemetry, ML, reputation, sharding) | Sec. 5.5.11, Sec. 5.2.1.5 | Table 5.7 | Addressed |
| 7 | Distinguish detection metrics (F1, AUC) from system metrics (throughput, latency); not interchangeable | Sec. 5.5.11 | Table 5.7 | Addressed |
| 8 | Controlled ablation comparing with/without sharding | Sec. 5.5.12.1, Sec. 5.5.12.3 | Table 5.10, Table 5.11 | Addressed with stated limitation |
| 9 | Fixed-versus-adaptive / predicted difficulty comparison | Sec. 5.5.12.8 | — | Addressed with stated limitation |
| 10 | With versus without reputation-based mitigation on same workload and repeated runs | Sec. 5.5.12.4, Sec. 5.5.12.9 | Table 5.11, Table 5.12 | Addressed |
| 11 | Component-wise throughput and latency percentage contributions | Sec. 5.5.12.1, Sec. 4.4.5 | — | Addressed with stated limitation |
| 12 | Explain why RIPE Atlas dataset suits framework: distributed probes, ping + HTTP, latency, RTT, failure | Sec. 5.2.1.5 | Table 5.6 | Addressed |
| 13 | Clarify adversarial behaviour is injected rather than observed in raw RIPE Atlas telemetry | Sec. 5.2.1.5 | Table 5.6 | Addressed |

---

# PART D: INSERTION GUIDE AND NUMBERING PROPOSAL

### Proposed Continuous Numbering Scheme
The thesis currently concludes Chapter 5 tables with **Table 5.9** (Benchmark Throughput and Latency Results) and figures with **Figure 5.13** (Attack Success Rate vs Adversary Ratio). The proposed continuous numbering maps all new additions sequentially:

| Item Identifier | Proposed Label in Thesis | Type | Exact Manuscript Anchor Location | Content Summary |
|---|---|---|---|---|
| `sec:ch4_scope` | **Section 4.4.5** | Section | End of Chapter 4, immediately after Section 4.4.4 | Scope of attribution for Chapter 4 simulation |
| `sec:ch5_ripe_suit` | **Section 5.2.1.5** | Section | Immediately following Section 5.2.1.4 | Suitability of RIPE Atlas telemetry platform |
| `tab:abl_ripe_mapping` | **Table 5.6** | Table | Inside Section 5.2.1.5 | Mapping of framework requirements to RIPE Atlas |
| `scope:5.5.7` | Amendment (a) | Paragraph | Section 5.5.7, following the three design components list | PoW baseline whole-system property clarification |
| `scope:5.5.8` | Amendment (b) | Paragraph | Section 5.5.8, at the very end of the section | Protocol-level comparison caveat |
| `scope:5.5.9` | Amendment (c) | Paragraph | Section 5.5.9, closing sentence of the section | Integrated framework attribution scope |
| `scope:5.6` | Amendment (d) | Paragraph | Section 5.6 (Summary), preceding future directions | Controlled ablation cross-reference |
| `sec:ch5_metrics` | **Section 5.5.11** | Section | Immediately preceding Section 5.5.12 | What the reported metrics demonstrate |
| `tab:abl_metric_tax` | **Table 5.7** | Table | Inside Section 5.5.11 | Metric taxonomy and scope of support |
| `sec:ch5_ablation` | **Section 5.5.12** | Section | Immediately following Section 5.5.11 | Controlled ablation: component-level attribution |
| `tab:abl_design` | **Table 5.10** | Table | Section 5.5.12.2 | Ablation experimental configurations |
| `tab:abl_security` | **Table 5.11** | Table | Section 5.5.12.3 | Malicious leader selection rate results |
| `fig:abl_p1_attack` | **Figure 5.14** | Figure | Section 5.5.12.3 | Attack success rate per configuration ($k=6, k=1$) |
| `fig:abl_p2_sweep` | **Figure 5.15** | Figure | Section 5.5.12.3 | Attack success vs adversary ratio ($f \in [0.10, 0.50]$) |
| `tab:abl_participation` | **Table 5.12** | Table | Section 5.5.12.4 | Mitigation and participation metrics |
| `fig:abl_participation` | **Figure 5.16** | Figure | Section 5.5.12.4 | Malicious participation share (%) |
| `tab:abl_detection` | **Table 5.13** | Table | Section 5.5.12.5 | Anomaly detection model ablation summary |
| `tab:abl_overhead` | **Table 5.14** | Table | Section 5.5.12.6 | Measured algorithmic compute overhead |
| `tab:abl_decomp` | **Table 5.15** | Table | Section 5.5.12.7 | Observational decomposition of Table 5.9 |
| `fig:abl_decomp` | **Figure 5.18** | Figure | Section 5.5.12.7 | Proposed TPS/shard and PoW speedup ratio |
| `sec:app_detection` | **Appendix A** | Section | Thesis Appendix | Prototype anomaly detection ablation |
| `fig:app_detection` | **Figure A.1** | Figure | Thesis Appendix A | Cross-validation F1 and AUC comparison |
| `tab:app_det_primary` | **Table A.1** | Table | Thesis Appendix A | Primary synthetic dataset CV results |
| `tab:app_det_pdiff` | **Table A.2** | Table | Thesis Appendix A | Primary dataset paired difference tests |
| `tab:app_det_hard` | **Table A.3** | Table | Thesis Appendix A | Hard synthetic dataset CV results |
| `tab:app_det_hdiff` | **Table A.4** | Table | Thesis Appendix A | Hard dataset paired difference tests |

---
*End of Revision Deliverable Document.*
