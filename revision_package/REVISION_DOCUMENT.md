# THESIS REVISION PACKAGE: CONSOLIDATED MANUSCRIPT INSERTIONS & REVIEWER RESPONSES

**Document Type:** Consolidated Thesis Revision Deliverable  
**Date:** October 12, 2026  
**Git Commit Hash:** `01463a2dc5a09fe985950f6179872045c3d881ec`  
**Target Repository:** DecenWatch — Decentralized Website Monitoring Framework  

---

## Executive Summary of Changes
This revision package directly addresses Reviewer Comments 1 and 2 by providing empirical ablations, scope qualifications, architectural clarifications, and verification evidence across seven consolidated parts:
- **Part A (Chapter 4 Insertions)**: Establishes the whole-system scope of attribution for the Chapter 4 simulation (Section 4.4.5).
- **Part B (Chapter 5 Additions and Amendments)**: Details RIPE Atlas suitability (Section 5.2.1.5, Table 5.10), metric taxonomy distinguishing detection from system layers (Section 5.5.11, Table 5.11), controlled ablation across eight configurations (Section 5.5.12, Tables 5.12–5.17, Figures 5.14–5.18), and scope qualifications for Sections 5.5.7, 5.5.8, 5.5.9, and 5.6.
- **Part C (Appendix A)**: Provides offline 5-fold cross-validation of the prototype anomaly detection layer on primary and hard datasets (Tables A.1–A.4, Figure 5.17).
- **Part D (Point-by-Point Response to Reviewer Comments)**: Itemized point-by-point responses to Reviewer Comments 1 and 2, along with a comprehensive compliance matrix.
- **Part E (Manuscript Insertion Guide and Label Map)**: Continuous thesis numbering scheme, manuscript anchor locations (Table E.1), and code-to-manuscript label map (Table E.2).
- **Part F (Reproducibility Guide)**: Exact random seeds, Git provenance, execution commands, platform specifications, and core dependency versions.
- **Part G (Summary of Work Completed Against the Reviewer Comments)**: Statement of scope, requirement-by-requirement mapping (Table G.1), key quantitative findings derived from CSV data, explicit list of what is not claimed, verification checks executed, and future work.

All numerical results are read directly from experimental CSV records without modification to canonical benchmark results or thesis chapters.

---

# PART A: CHAPTER 4 INSERTIONS

## Section 4.4.5: Scope of Attribution

The results of Sections 4.4.1 to 4.4.4 characterise the integrated ML-Rep framework, in which ML-based malicious-miner detection, reputation-based validator selection and sharding operate together, under the simulation parameters of Table 4.4. Differences against PoW, PoS and the approaches of Zhang et al. [145] and Cholevas et al. [28] are differences between complete systems. The reasons given in Sections 4.4.1 to 4.4.3 for the observed behaviour describe mechanisms by which each component can influence performance; they are not measured, separate percentage contributions.

A component-wise throughput and latency ablation of the Chapter 4 simulation is not reported. The available simulator uses an analytical transaction model rather than empirical measurements from a deployed multi-node network; component-wise percentage claims under such models are not supported. Accordingly, the performance of the Chapter 4 framework is attributed to the integrated system under the simulation parameters of Table 4.4. The corresponding controlled security ablation for the website-monitoring framework is presented in Section 5.5.12.

---

# PART B: CHAPTER 5 ADDITIONS AND AMENDMENTS

## Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across multiple geographic areas;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table 5.10 maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

#### Table 5.10: Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics
| Requirement | Platform Characteristic | Specification in This Framework |
|---|---|---|
| (P1) Multi-observer vantage | Distributed measurement network | more than 13,000 active RIPE Atlas probes |
| (P2) Geographic diversity | Broad geographic distribution | Probes deployed across multiple geographic areas |
| (P3) Dual latency & availability | Complementary probing mechanisms | ICMP ping round-trip times paired with HTTP availability checks |
| (P4) Behavioral feature extraction | Time-series telemetry derivation | 8 statistical features: avg_latency, latency_var, std_latency, skewness, kurtosis, p95_latency, max_latency, failure_rate (8 features) |
| (P5) Controlled ground-truth | Predominantly benign platform | Benign telemetry baseline with controlled perturbations |

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al. [45] and Aben et al. [1]. Probes and nodes are interchangeable in this evaluation; probes with insufficient measurements are excluded from the dataset. Concurrent ICMP ping round-trip time (RTT) and HTTP availability checks provide complementary telemetry streams. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these eight derived features allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency.

In this research, adversarial behavior is introduced through controlled perturbations to evaluate Byzantine resilience, modeling anomaly-generating nodes and sleeper agents. Consequently, the detection performance reported in Table 5.8 and Figure 5.6 evaluates the capability of the machine-learning pipeline to separate injected perturbations from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.

## Forward-Reference Sentence for Section 5.2.1
*(Anchor: To be appended to the opening paragraph of Section 5.2.1)*

> "The suitability of this dataset for validating the proposed framework is discussed in Section 5.2.1.5."

---

## Section 5.5.11: What the Reported Metrics Demonstrate

The evaluation in this chapter reports metrics at two distinct layers of the system. Detection-layer metrics (Accuracy, Precision, Recall, F1-score and AUC; Section 5.5.2, Table 5.8 and Section 5.3.1.16, Figure 5.6) quantify how well the stacked machine-learning engine separates malicious from benign monitoring nodes on the RIPE Atlas-derived dataset. System-layer metrics (throughput in TPS, consensus latency and attack success rate; Section 5.5.1, Section 5.5.3, Section 5.5.4, Section 5.5.5, Table 5.9 and Figures 5.7 to 5.13) quantify the behaviour of the integrated blockchain simulation. These metrics measure different aspects of the system and are not interchangeable: a high F1-score or AUC does not by itself imply high throughput or low latency, and a high throughput does not by itself imply accurate detection. The reported results describe the integrated framework, that is, RIPE Atlas-derived telemetry, ML-based anomaly detection, reputation-aware node management and reputation-aware dynamic sharding, under the tested configurations of Table 5.7. They do not, on their own, isolate the independent contribution of each architectural component; Section 5.5.12 addresses this with a controlled ablation.

#### Table 5.11: Metric Taxonomy and Scope of Support
| Metric | Layer | Computed from | Canonical value in this thesis | What it supports | What it does not support |
|---|---|---|---|---|---|
| Accuracy, Precision, Recall, F1-score | Detection layer | Supervised classification of RIPE Atlas-derived telemetry features against injected perturbations (Sec 5.5.2, Table 5.8) | Accuracy 95.32 %, Precision 91.45 %, Recall 84.37 %, F1 87.77 % | Distinguishing malicious from benign reporting profiles | Does not measure blockchain transaction throughput, consensus latency, or mitigation effectiveness |
| ROC-AUC | Detection layer | Threshold-independent ranking of anomaly detection scores across test folds (Sec 5.3.1.16, Fig. 5.6) | AUC approximately 0.91 | Discrimination capability of the ensemble across varying detection thresholds | Does not measure consensus resilience or runtime leader election vulnerability |
| Peak Throughput | System layer | Committed transactions per second across varying network sizes and shard counts (Sec 5.5.1, Table 5.9) | Peak 1292.05 TPS | Transaction capacity of the integrated dynamic sharding protocol | Does not isolate the individual speedup contributed by sharding versus pipelining or batching |
| Mean Throughput | System layer | Average transaction commit rate across multi-node simulation benchmarks (Sec 5.5.1, Table 5.9) | Mean approximately 351.13 TPS | Baseline capacity of the sharded consensus network under standard evaluation loads | Does not establish individual throughput contributions of machine learning or reputation updates |
| Consensus Latency | System layer | End-to-end elapsed time per block commit cycle under multi-shard consensus (Sec 5.5.3) | Average below 620 ms | Low-latency finality achieved by the integrated framework across sharded committees | Does not decompose latency into separate network, serialization, or smart contract execution components |
| ML Computational Overhead | System layer (Detection cost) | Local execution time for feature extraction and model inference per report batch (Sec 5.5.3) | Approximately 10 to 35 ms per report batch | Feasibility of in-process anomaly detection on node hardware without stalling consensus | Does not include cross-shard network synchronization or distributed RPC overhead |
| Attack Success Rate | Security layer | Percentage of epochs in which adversarial nodes influence consensus outcomes under 0 to 50 % adversarial density (Sec 5.5.4, Sec 5.5.5) | PoW 23.63 % ± 1.28 % vs proposed 4.74 % ± 5.90 % | Resilience of reputation-weighted leader election and committee formation against Byzantine disruption | Does not provide component-wise attribution to reputation updates versus quarantine mitigation |

---

## Section 5.5.12: Controlled Ablation: Component-Level Attribution

#### 5.5.12.1 Motivation and Analytical Scope
The comparative results of Sections 5.5.1 to 5.5.8 were obtained with all components of the proposed framework active simultaneously. They therefore characterise the integrated framework under the tested settings and do not, by themselves, assign a numerical share of the throughput or latency to any individual component. Such attribution requires controlled ablation experiments in which one component is disabled at a time while the dataset, workload, random seeds, network size and all other parameters are held constant. This section reports such experiments for the security and detection layers of the framework. Outside this ablation configuration, no component-wise percentage is claimed in this thesis.

A controlled ablation of throughput and consensus latency is not reported. The available experimental harness measures algorithm-level behaviour in a simulated environment and does not measure committed transactions per second under live blockchain commit and real cross-shard network coordination; component-wise throughput or latency percentages obtained from it would not be measurements of the system evaluated in Section 5.5.1 and are therefore not claimed. Accordingly, the throughput and latency improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7), and a controlled throughput and latency ablation on a deployed multi-node testbed is identified as future work.

The contribution of sharding itself to throughput, latency or security is not measured in this study: configuration A1 is a single-shard variant used only within the single-shard comparison family, and no security effect of sharding is claimed.

#### 5.5.12.2 Experimental Design and Neutral Replacement Logic
The controlled ablation was executed using the in-process `SecurityAblationHarness` simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20 % malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from {3, 4, 5} (epochs 5, 4, 4, 3, 3 for seeds 42, 43, 44, 45, 46). Sleeper agents count 3 nodes per seed (int(10 * 0.3) = 3 sleeper nodes). Telemetry features are generated by the prototype's simulator (generate_dataset()).

Table 5.12 specifies the eight evaluated configurations using the Phase 1 architectural definitions derived directly from the execution switches of `run_security_ablation.py`.

#### Table 5.12: Controlled Ablation Configuration Definitions
| Config ID | Architecture Component | Active Shards ($k$) | Shard Assignment | Leader Election | ML Scoring | EWMA Smoothing ($\alpha$) | Mitigation Policy | Definition and Neutral Replacement Logic |
|---|---|:---:|---|---|---|---|---|---|
| **A0** (Reference) | Full system | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Active ($\alpha = 0.3$) | Active rules | All components enabled simultaneously |
| **A1** | Single shard | 1 | Single shard | Reputation-weighted | Active (Stack) | Active ($\alpha = 0.3$) | Active rules | Dynamic sharding disabled; all nodes placed in a single shard |
| **A2** | Random shard assignment | 6 | Seeded uniform random | Reputation-weighted | Active (Stack) | Active ($\alpha = 0.3$) | Active rules | Reputation-aware assignment disabled; seeded uniform random node assignment |
| **A3** | Random leader election | 6 | Reputation-ranked round-robin | Uniform random | Active (Stack) | Active ($\alpha = 0.3$) | Active rules | Reputation weighting disabled; leader selected uniformly at random within each shard |
| **A4** | No ML scoring | 6 | Seeded round-robin (tied rep) | Uniform random (tied rep) | Disabled (fixed 1.0) | Active ($\alpha = 0.3$; inputs 1.0) | Active rules; no quarantine events (no reputation signal) | ML scoring disabled; reputations tie at 1.0; mitigation active as coded but no quarantine events occur without reputation signal |
| **A5** | No mitigation | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Active ($\alpha = 0.3$) | Disabled (all ALLOW) | Quarantine and slashing disabled; all nodes remain in ALLOW tier |
| **A6** | NoEWMA (alpha = 1.0) | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Disabled ($\alpha = 1.0$) | Active rules | Exponential smoothing disabled; reputation equals raw ML score |
| **A8** | Baseline (No ML, No Mitigation) | 1 | Single shard | Uniform random | Disabled (fixed 1.0) | Disabled ($\alpha = 1.0$) | Disabled (all ALLOW) | Single shard with ML scoring, mitigation, and reputation weighting disabled |

#### 5.5.12.3 Security Layer Attribution
The security metric evaluated across configurations is the attack success rate, defined specifically as the percentage of measured epochs in which a malicious node is elected leader in at least one shard. This metric serves as an operational proxy for consensus vulnerability and is not identical to the thesis definition (influence on consensus outcome).

The attack success proxy reported here is the percentage of measured epochs in which a malicious node is elected leader in at least one shard, measured in a controlled in-process harness (30 epochs, 5 seeds); it is not directly comparable with the attack success rates of Section 5.5.5 (PoW 23.63 % ± 1.28 %, proposed 4.74 % ± 5.90 %), which remain the reported results.

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value: $P(\text{Malicious Leader}) = 1 - (1 - f)^k$. For multi-shard configurations ($k = 6$ shards, $f = 0.20$, 10 malicious nodes out of 50), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\%$. For single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\%$.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
1. Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
2. Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
3. Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).

Under A3 ML scoring is active, so shard assignment sorts by reputation and spreads malicious nodes across shards, and leaders are drawn at random; under A4 all reputations tie at 1.0, shard rosters are formed from the shuffled order without reputation balancing, and leaders are drawn at random among the tied nodes (run_security_ablation.py:140-168).

Table 5.13 reports the empirical security outcomes, with Holm-Bonferroni step-down testing applied to control family-wise error rate ($m = 5$ for the multi-shard family: A4 with raw $p = 0.000037$, multiplier 5, Holm $p = 0.00018$; A3 with raw $p = 0.000038$, multiplier 4, Holm $p = 0.00018$; A2 with raw $p = 0.07048$, multiplier 3, Holm $p = 0.21145$; A6 with raw $p = 0.37390$, multiplier 2, Holm $p = 0.74780$; A5 zero-variance in all seeds, multiplier 1, Holm $p = 1.00000$; and $m = 1$ for single-shard A8 vs A1 with raw $p = 0.00926$, multiplier 1, Holm $p = 0.00926$).

#### Table 5.13: Security Ablation Results (Malicious Leader Selection Rate, $f=20\%$)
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

Figure 5.14 presents the P1 attack success rates per configuration, and Figure 5.15 displays the Series P2 attack fraction sweep across f in {0.00, 0.10, 0.30, 0.40, 0.50} (evaluated over 3 independent seeds per level, 15 runs per configuration in total). For each adversarial fraction f, theoretical random expectation evaluates to 1 − (1 − f)^k.
At f = 0.00, theoretical random expectation evaluates to 0.00 % for k = 6; configuration A3 (k = 6) records 0.00 % ± 0.00 % (signed difference: 0.00 pp) and configuration A0 (k = 6) records 0.00 % ± 0.00 %. In the single-shard baseline family at f = 0.00, theoretical random expectation evaluates to 0.00 % for k = 1; configuration A8 (k = 1) records 0.00 % ± 0.00 % (signed difference: 0.00 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.10, theoretical random expectation evaluates to 46.86 % for k = 6; configuration A3 (k = 6) records 37.78 % ± 5.09 % (signed difference: -9.08 pp) and configuration A0 (k = 6) records 0.00 % ± 0.00 %. In the single-shard baseline family at f = 0.10, theoretical random expectation evaluates to 10.00 % for k = 1; configuration A8 (k = 1) records 7.78 % ± 5.09 % (signed difference: -2.22 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.30, theoretical random expectation evaluates to 88.24 % for k = 6; configuration A3 (k = 6) records 83.33 % ± 3.33 % (signed difference: -4.91 pp) and configuration A0 (k = 6) records 2.22 % ± 1.92 %. In the single-shard baseline family at f = 0.30, theoretical random expectation evaluates to 30.00 % for k = 1; configuration A8 (k = 1) records 32.22 % ± 5.09 % (signed difference: +2.22 pp) and configuration A1 (k = 1) records 1.11 % ± 1.92 %.
At f = 0.40, theoretical random expectation evaluates to 95.33 % for k = 6; configuration A3 (k = 6) records 91.11 % ± 1.92 % (signed difference: -4.22 pp) and configuration A0 (k = 6) records 3.33 % ± 0.00 %. In the single-shard baseline family at f = 0.40, theoretical random expectation evaluates to 40.00 % for k = 1; configuration A8 (k = 1) records 41.11 % ± 5.09 % (signed difference: +1.11 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.50, theoretical random expectation evaluates to 98.44 % for k = 6; configuration A3 (k = 6) records 96.67 % ± 3.33 % (signed difference: -1.77 pp) and configuration A0 (k = 6) records 3.33 % ± 0.00 %. In the single-shard baseline family at f = 0.50, theoretical random expectation evaluates to 50.00 % for k = 1; configuration A8 (k = 1) records 53.33 % ± 3.33 % (signed difference: +3.33 pp) and configuration A1 (k = 1) records 1.11 % ± 1.92 %.

![Figure 5.14: Security Ablation Attack Success Proxy (P1)](figures/F_A11_security_p1_attack_success.png){width=6in}

*Figure 5.14: Security Ablation Attack Success Proxy (P1). Malicious leader selection rate (%) under 20% Byzantine load across ablation configurations (mean, 95% CI, and individual seeds), grouped by committee count ($k=6$ vs $k=1$).*

![Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep)](figures/F_A5_attack_sweep.png){width=6in}

*Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep). Measured attack success rate (%) as a function of adversarial node fraction $f \in [0.10, 0.50]$ for multi-shard ($k=6$) and single-shard ($k=1$) configurations, compared against the theoretical unweighted random baseline $1 - (1 - f)^k$ (dashed line).*

#### 5.5.12.4 Mitigation and Participation Dynamics
Table 5.14 and Figure 5.16 report the node participation and penalty enforcement outcomes across the 30 measured epochs:
1. **Malicious participation share**: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes × 30 epochs = 300 malicious node-epochs per seed; 1,500 total across all 5 seeds). Sleeper agents count 3 nodes per seed (int(10 * 0.3) = 3 sleeper nodes). Before sleeper activation (activation epochs drawn per seed from {3, 4, 5}: epoch 5 in seed 42, 4 in seeds 43 and 44, 3 in seeds 45 and 46), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (mean 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80% ± 0.84%. If restricted to post-activation epochs, the malicious participation share is 2.02% ± 0.02%. For A4, A5, and A8, the malicious participation share is 100 % by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
2. **Honest penalty rate**: honest_penalty_rate was 0 % in all configurations across all seeds.
3. **Time to first penalty (quarantine or slash)**: Time-to-first-penalty (quarantine or slash) is determined by the EWMA update rule (alpha = 0.3) and the penalty threshold, so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, alpha = 1.0), time to first penalty (quarantine or slash) is 0.0 ± 0.0 epochs across all seeds (malicious sleeper nodes receive slashing penalties in the sleeper activation epoch, where the logged raw reputation value is 0.0000), representing a consistent difference of -2.0 epochs relative to A0 (2.0 ± 0.0 epochs, where sleeper nodes receive quarantine penalties after 2 epochs of smoothing with alpha = 0.3); paired t is undefined because differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 at n = 5 seeds. Because honest_penalty_rate was 0 % in all configurations, this harness cannot measure the stability benefit that EWMA smoothing is designed to provide.

#### Table 5.14: Mitigation and Node Participation Dynamics
| Config ID | Description | Malicious Participation Share (%) [Mean ± SD] | 95% CI (%) | Difference vs Ref (pp) | $p$-value (Holm) | Honest Penalty Rate (%) | Time to First Penalty (Quarantine or Slash) [Epochs] | Classification |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **A0** (Reference) | Full system | 2.80% ± 0.84% | [1.76%, 3.84%] | — | — | 0.00% | 2.0 ± 0.0 | reference |
| **A1** | Single shard | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A2** | Random shard assignment | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A3** | Random leader election | 2.80% ± 0.84% | [1.76%, 3.84%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A4** | No ML scoring | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A5** | No mitigation | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A6** | No EWMA (alpha = 1.0) | 0.80% ± 0.84% | [-0.24%, 1.84%] | -2.00 | — | 0.00% | 0.0 ± 0.0 | consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 |
| **A8** | Baseline (No ML, No Mitigation) | 100.00% ± 0.00% | [100.00%, 100.00%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring and mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |

![Figure 5.16: Malicious Node Participation Share (P1)](figures/F_A9_malicious_participation.png){width=6in}

*Figure 5.16: Malicious Node Participation Share (P1). Malicious node participation share (%) across ablation configurations. Configurations A4, A5, and A8 experience 100% participation by construction due to inactive mitigation.*

#### 5.5.12.5 Detection Layer Ablation
To evaluate the contribution of individual machine learning components within the anomaly detection pipeline, 5-fold cross-validation ablations were conducted on the 8,000 samples of the primary prototype dataset across its 13 behavioural features: accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency. A secondary evaluation on an adversarial hard benchmark of 4,500 samples was also performed. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix Section A, with summary comparisons shown in Figure 5.17 and Table 5.15. These 13 behavioural features are those of the implemented prototype and differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the detection ablation therefore compares model variants on the prototype's feature set and is not a re-evaluation of the reported pipeline.

#### Table 5.15: Detection Layer Cross-Validation Summary
| Detector Model | Primary F1 (%) [Mean ± SD] | Primary ROC-AUC | Hard F1 (%) [Mean ± SD] | Hard ROC-AUC |
|---|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 97.33 ± 0.56 | 0.9989 ± 0.0004 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.82 ± 0.21 | 1.0000 ± 0.0000 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.75 ± 0.25 | 0.9999 ± 0.0001 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.85 ± 0.16 | 0.9982 ± 0.0033 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

#### 5.5.12.6 Measured Compute Overhead
Table 5.16 reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using `time.perf_counter()` around the real Python function executions (30 measured epochs per run, 5 seeds, 50 nodes). Values are reported to 4 significant digits with 95% confidence intervals. The total measured in-process compute time across all five subroutines averages 52.88 ms per epoch across the 50-node network. The "Share of Measured Compute" represents the exact component execution time divided by the sum of the five listed means (52.88 ms).

#### Table 5.16: Measured Execution Time Overhead by Pipeline Stage
| Consensus Pipeline Stage | Mean Execution Time (ms) | 95% CI (ms) | Share of Measured Compute (%) |
|---|:---:|:---:|:---:|
| ML Scoring | 52.82 | [52.54, 53.09] | 99.88% |
| Shard Assignment | 0.02773 | [0.02729, 0.02817] | 0.05244% |
| Leader Election | 0.01562 | [0.01537, 0.01588] | 0.02954% |
| Mitigation Evaluation | 0.01197 | [0.01149, 0.01245] | 0.02264% |
| EWMA Smoothing | 0.009813 | [0.009091, 0.01054] | 0.01856% |

Measured in-process wall-clock overhead in this harness (30 measured epochs per run, 5 seeds, 50 nodes); the reported ML overhead of approximately 10 to 35 ms per report batch (Section 5.5.3) remains the thesis result.
Shares are computed as component_mean / sum of the five listed means (sum = 52.88 ms): ML Scoring 99.88%, Shard Assignment 0.0524%, Leader Election 0.0295%, Mitigation Evaluation 0.0226%, EWMA Smoothing 0.0186%.

#### 5.5.12.7 Observational Decomposition of Canonical Table 5.9
Table 5.17 provides an observational, non-causal decomposition of headline Table 5.9, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark (illustrated in Figure 5.18).

#### Table 5.17: Observational Scaling Decomposition (Derived from Table 5.9)
| Network Size ($N$) | Shards ($k$) | Proposed TPS | PoW TPS | Proposed TPS / Shard | Proposed-to-PoW TPS Ratio | Latency reduction (%) |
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

![Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9)](figures/F_A10_canonical_decomposition.png){width=6in}

*Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9). Left: proposed throughput per shard across node counts. Right: throughput speedup ratio of proposed protocol relative to Proof-of-Work baseline.*

#### 5.5.12.8 Dynamic Difficulty Adjustment and Adaptive Mechanisms
Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline. The proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to difficulty adjustment, and the ablation does not include it.

#### 5.5.12.9 Interpretation and Scope
Under the controlled ablation configuration (Table 5.12), removing reputation-weighted leader election (A3) or ML scoring (A4) produced the primary increases in the attack success proxy (+71.33 and +77.33 percentage points respectively, Holm p = 0.00018 from CSV). Disabling reputation-ranked shard assignment (A2) was inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05, n = 5 seeds limits power). Disabling mitigation (A5) yielded no difference (0.00 pp across all seeds), and disabling EWMA smoothing (A6) yielded no detectable effect at this sample size (+0.67 pp, Holm p = 0.74780 >= 0.05). In the single-shard baseline family, A8 vs A1 showed the combined effect of removing ML scoring, reputation leader election, mitigation and EWMA smoothing in a single shard (+16.00 pp, Holm p = 0.00926). In the detection layer, Random Forest alone and the stacked ensemble showed no statistically significant difference under cross-validation (95% CI [-0.043 pp, +0.091 pp] spans zero).

These effects describe the tested simulated network (50 nodes, 5 seeds, 30 epochs, synthetic adversary) and are not extrapolated.

Throughput and latency improvements reported in Sections 5.5.1 to 5.5.8 are attributed to the integrated framework under the tested settings (Table 5.7); component-wise throughput or latency percentages are not claimed.

A zero or identical difference on the leader-election proxy (for example for A1 and A5) means that no difference was observed on this metric in these runs; it does not establish that the component has no benefit under other metrics, workloads or attack strategies.

In the detection ablation the stacked ensemble was not statistically distinguishable from Random Forest alone on either generated dataset (the 95 % confidence interval of the paired F1 difference spans zero); the ablation therefore does not show that stacking improves detection. The stacked ensemble is the pipeline reported in Table 5.8 and is retained as the design of that pipeline.

---

## Chapter 5 Scope and Attribution Clarifications

#### (a) Amendment to Section 5.5.7 (Following the Three Design Components List)
These three components operate together in the evaluated framework. The difference between the proposed framework and the PoW baseline in Figure 5.12 is a difference between two complete systems and should be read as a property of the integrated architecture, not as additive contributions of the listed components. The individual effect of each component under controlled conditions is examined in Section 5.5.12.

#### (b) Amendment to Section 5.5.8
The comparison with PoW, RepChain and ICN-Rep is a comparison between complete protocols; it does not isolate which element of the proposed architecture is responsible for an observed difference.

#### (c) Amendment to Section 5.5.9
The improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7); component-level effects are reported only in Section 5.5.12.

#### (d) Amendment to Section 5.6 (Summary)
A controlled ablation quantifying the independent effect of each architectural component is reported in Section 5.5.12.

---

# PART C: APPENDIX A — ANOMALY DETECTION LAYER ABLATION

## Appendix: Detection-Layer Component Ablation

#### 1. Prototype Feature Set and Experimental Setup
These experiments were run on the 13 behavioural features of the implemented prototype (accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the results therefore describe the relative behaviour of the model variants on the prototype's feature set and are not a re-evaluation of the reported pipeline.

These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; Table 5.8 remains the reported result of the integrated pipeline and the values are not directly comparable.

#### Table A.1: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (8,000 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 98.66 ± 0.28 | 97.28 ± 1.25 | 97.40 ± 1.42 | 97.33 ± 0.56 | 0.9989 ± 0.0004 |
| Random Forest (RF alone) | 99.91 ± 0.10 | 100.00 ± 0.00 | 99.65 ± 0.42 | 99.82 ± 0.21 | 1.0000 ± 0.0000 |
| RF + IF (Simple Average) | 99.88 ± 0.13 | 100.00 ± 0.00 | 99.50 ± 0.50 | 99.75 ± 0.25 | 0.9999 ± 0.0001 |
| Stacked Ensemble (Full) | 99.93 ± 0.08 | 100.00 ± 0.00 | 99.70 ± 0.33 | 99.85 ± 0.16 | 0.9982 ± 0.0033 |

#### Table A.2: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.024 ± 0.054 | [-0.043, +0.091] | 1.000 | 0.37390 | -0.0017 ± 0.0033 | [-0.0058, +0.0023] | -1.193 | 0.29883 |
| Stacked minus IF alone | +2.522 ± 0.502 | [+1.899, +3.145] | 11.236 | 0.00036 | -0.0007 ± 0.0032 | [-0.0047, +0.0033] | -0.458 | 0.67065 |
| Stacked minus RF+IF Average | +0.102 ± 0.105 | [-0.029, +0.233] | 2.168 | 0.09605 | -0.0017 ± 0.0033 | [-0.0058, +0.0024] | -1.162 | 0.30981 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

Because the 95% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset. Furthermore, predictions agreement across test folds confirms that Random Forest and Stacked Ensemble assign identical binary classifications on 99.9875 % of the 8,000 primary evaluation instances.

#### Table A.3: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 84.89 ± 0.48 | 99.53 ± 0.49 | 54.93 ± 1.65 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.18 ± 0.29 | 99.39 ± 0.55 | 98.13 ± 0.90 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.00 ± 0.35 | 99.86 ± 0.19 | 97.13 ± 1.10 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.22 ± 0.22 | 99.20 ± 0.88 | 98.47 ± 0.80 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

#### Table A.4: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.072 ± 0.327 | [-0.333, +0.477] | 0.493 | 0.64781 | -0.0015 ± 0.0020 | [-0.0040, +0.0010] | -1.716 | 0.16135 |
| Stacked minus IF alone | +28.052 ± 1.484 | [+26.210, +29.894] | 42.280 | 0.00000 | +0.0164 ± 0.0036 | [+0.0119, +0.0208] | 10.241 | 0.00051 |
| Stacked minus RF+IF Average | +0.354 ± 0.571 | [-0.355, +1.063] | 1.387 | 0.23771 | -0.0012 ± 0.0018 | [-0.0034, +0.0010] | -1.512 | 0.20511 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.

![Figure 5.17: Detection Model Performance Across Validation Folds](figures/F_A6_detection_ablation.png){width=6in}

*Figure 5.17: Detection Model Performance Across Validation Folds. F1-score and ROC-AUC (mean ± SD across 5 cross-validation folds) for Random Forest, Isolation Forest, RF+IF Average, and Stacked Ensemble across primary and hard feature evaluation sets.*


---

# PART D: POINT-BY-POINT RESPONSE TO REVIEWER COMMENTS

## Point-by-Point Response to Reviewer Comments

This document provides our detailed response to Reviewer Comments 1 and 2, outlining the architectural clarifications, new empirical ablation studies, methodological analyses, and textual amendments incorporated into the thesis revision package.

---

### Response to Reviewer Comment 1

#### Reviewer Comment 1 (Verbatim)
> *"The paper reports substantial improvements in throughput and latency. The candidate must clarify how much of the improvement comes from the proposed ML-based consensus mechanism itself versus sharding, dynamic difficulty adjustment, and other architectural modifications, so the reader can distinguish the contribution of each component. Required explanation: the current comparative results do not independently quantify the percentage of throughput or latency improvement attributable to each component. Such attribution requires controlled ablation experiments in which one component is removed or disabled at a time while dataset, workload, random seeds, network size and other parameters are held constant. Unless a corresponding controlled experiment is reported, no separate numerical gain is assigned to difficulty adjustment, reputation, mitigation or sharding. The results support the performance of the integrated framework under the tested settings, not a causal percentage contribution per component."*

#### Response
We thank the reviewer. The throughput and latency results of Sections 5.5.1 to 5.5.8 characterise the integrated framework under the tested configurations, and the original manuscript did not assign separate numerical gains to individual components. We have revised the attribution wording in Sections 5.5.7 to 5.5.9 and added a Chapter 4 scope statement (Section 4.4.5). We also added a controlled ablation (new Section 5.5.12) in which one component at a time was disabled with the dataset generator, workload, seeds (42 to 46), network size (50 nodes) and epoch settings held constant. The ablation covers the security layer and the detection layer. Under that configuration, disabling reputation-weighted leader election (+71.33 pp) or ML scoring (+77.33 pp) increased the leader-election attack proxy, while no detectable effect was found for mitigation or EWMA smoothing on that metric. A controlled throughput and latency ablation was not possible with the available harness, which does not measure live committed transactions per second, and we therefore do not claim component-wise throughput or latency percentages; this is stated in Section 5.5.12 and listed as future work. Dynamic difficulty adjustment is a Proof-of-Work parameter that exists only in the PoW baseline; the proposed framework does not include it, so no gain is attributed to it. A requirement-by-requirement summary is given in Part G.

#### Where Changed
- **Section 4.4.5**: Added Chapter 4 Scope of Attribution statement clarifying whole-system evaluation.
- **Section 5.2.1.5**: Added RIPE Atlas suitability rationale, telemetry feature derivation, and synthetic perturbation scope (Table 5.10).
- **Sections 5.5.7, 5.5.8, 5.5.9, 5.6**: Appended whole-system attribution clarifications.
- **Section 5.5.11**: Added Metric Taxonomy and Scope of Support table (Table 5.11) distinguishing detection metrics from system metrics.
- **Section 5.5.12**: Added controlled ablation study with design constants (Table 5.12), security ablation results (Table 5.13, Figures 5.14, 5.15), mitigation dynamics (Table 5.14, Figure 5.16), detection ablation (Table 5.15, Figure 5.17), computational overhead (Table 5.16), and observational decomposition (Table 5.17, Figure 5.18).
- **Appendix**: Added prototype detection ablation and paired difference evaluations (Tables A.1–A.4).

---

### Response to Reviewer Comment 2

#### Reviewer Comment 2 (Verbatim)
> *"Part (a): Clarify what the website-monitoring (RIPE Atlas) results demonstrate. They evaluate the combined architecture: RIPE Atlas-derived telemetry, ML anomaly detection, reputation-aware node management, sharded processing. F1-score and AUC describe the classification performance of the anomaly-detection pipeline; throughput and latency describe the integrated blockchain simulation. These measure different aspects and must not be treated as interchangeable evidence.*  
> *Part (b): The current experiments show combined performance and do not isolate component contributions. To quantify individual effects, a controlled ablation compares the same system with and without sharding, with fixed versus ML-predicted difficulty, and with versus without reputation-based mitigation, using the same workload and repeated runs. Without it, improvements are attributed to the integrated framework as a whole and no unmeasured component-wise percentages are claimed.*  
> *Part (c): Explain more explicitly why the RIPE Atlas dataset is particularly suitable for validating the framework: it provides distributed measurements from geographically distributed probes and complementary Ping and HTTP measurements, from which latency, RTT, variability and website-failure characteristics are derived."*

#### Response
New Section 5.5.11 states that detection-layer metrics (F1-score, AUC) and system-layer metrics (throughput, latency) measure different aspects and are not interchangeable evidence, and that the results describe the integrated framework. Section 5.5.12 provides controlled comparisons with and without ML scoring, reputation-based leader election and shard assignment, mitigation, and EWMA smoothing, using the same workload and repeated runs; the shard-count dependence of the metric is explained and only equal-shard-count configurations are compared. A throughput and latency ablation and a with/without sharding comparison are not reported (stated limitation). New Section 5.2.1.5 explains why RIPE Atlas suits the framework: many distributed probes, complementary ping and HTTP measurements, the derived latency, RTT, variability and failure-rate features, and a predominantly honest baseline for controlled adversary injection; it also states that adversarial behaviour is injected. A requirement-by-requirement summary is given in Part G.

#### Where Changed
- **Section 5.2.1.5**: Details the 5 validation properties (P1–P5), platform mapping (Table 5.10), and complementary ping/HTTP measurement roles.
- **Section 5.5.11**: Formulates metric taxonomy (Table 5.11) separating detection and system layers.
- **Section 5.5.12**: Implements controlled ablation (50 nodes, seeds 42–46, 30 epochs) isolating ML, reputation leadership, mitigation, and EWMA under equal-shard comparisons.
- **Section 5.5.12.1**: Explicitly documents throughput/latency and sharding attribution limitations.
- **Section 5.5.12.8**: Clarifies that dynamic difficulty adjustment is PoW-only and absent from the framework.

---

### Compliance Matrix

| # | Requirement / Intent | Thesis Section / Artifact | Table / Figure | Status |
|---|---|---|---|---|
| 1 | Clarify component contributions vs sharding, difficulty adjustment, and architectural modifications | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.12, Table 5.13, Table 5.16 | Addressed for the security and detection layers; not claimed for throughput and latency |
| 2 | State comparative results do not independently quantify percentage throughput/latency per component | Sec. 5.5.12.1, Sec. 5.5.7, Sec. 5.5.8, Sec. 5.5.9 | — | Addressed |
| 3 | Controlled ablation holding dataset, workload, seeds, network size, and parameters constant | Sec. 5.5.12.2, `security_ablation_runs.csv` | Table 5.12, Table 5.13 | Addressed |
| 4 | Assign no separate numerical gain to difficulty adjustment, reputation, mitigation, or sharding | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.13, Table 5.16 | Addressed |
| 5 | State results support performance of integrated framework under tested settings, not causal percentages | Sec. 5.5.7, Sec. 5.5.9, Sec. 5.5.12.1, Sec. 5.5.12.9 | — | Addressed |
| 6 | Clarify what RIPE Atlas results demonstrate (combined architecture: telemetry, ML, reputation, sharding) | Sec. 5.5.11, Sec. 5.2.1.5 | Table 5.11, Table 5.10 | Addressed |
| 7 | Distinguish detection metrics (F1, AUC) from system metrics (throughput, latency); not interchangeable | Sec. 5.5.11 | Table 5.11 | Addressed |
| 8 | Controlled ablation comparing with/without sharding | Sec. 5.5.12.1, Sec. 5.5.12.3 | Table 5.12, Table 5.13 | Not claimed (stated limitation) |
| 9 | Fixed-versus-adaptive / predicted difficulty comparison | Sec. 5.5.12.8 | — | Addressed: feature absent |
| 10 | With versus without reputation-based mitigation on same workload and repeated runs | Sec. 5.5.12.4, Sec. 5.5.12.9 | Table 5.13, Table 5.14 | Addressed with stated limitation: participation result is by construction; leader-election proxy shows no difference |
| 11 | Component-wise throughput and latency percentage contributions | Sec. 5.5.12.1, Sec. 4.4.5 | — | Not claimed (stated limitation) |
| 12 | Explain why RIPE Atlas dataset suits framework: distributed probes, ping + HTTP, latency, RTT, failure | Sec. 5.2.1.5 | Table 5.10 | Addressed |
| 13 | Clarify adversarial behaviour is injected rather than observed in raw RIPE Atlas telemetry | Sec. 5.2.1.5 | Table 5.10 | Addressed |

---

# PART E: MANUSCRIPT INSERTION GUIDE AND LABEL MAP

## Table E.1: Manuscript Insertion Guide and Exact Anchor Locations
The thesis currently concludes Chapter 4 with Section 4.4.4, and Chapter 5 tables with Table 5.9 and figures with Figure 5.13. The proposed continuous numbering maps all new additions sequentially:

| Item Identifier | Proposed Thesis Number | Item Type | Exact Manuscript Anchor Location | Content Summary |
|---|---|---|---|---|
| `sec:ch4_scope` | **Section 4.4.5** | Section | End of Chapter 4, immediately after Section 4.4.4 | Scope of attribution for Chapter 4 simulation |
| `sec:ch5_ripe_suit` | **Section 5.2.1.5** | Section | Chapter 5, immediately following Section 5.2.1.4 | Suitability of RIPE Atlas telemetry platform |
| `fwd:ch5_ripe_ref` | Forward Reference | Sentence | Section 5.2.1, end of opening paragraph | Forward reference to Section 5.2.1.5 |
| `tab:abl_ripe_mapping` | **Table 5.10** | Table | Inside Section 5.2.1.5 | Mapping framework requirements to RIPE Atlas |
| `sec:ch5_metrics` | **Section 5.5.11** | Section | Chapter 5, immediately preceding Section 5.5.12 | What the reported metrics demonstrate |
| `tab:abl_metric_tax` | **Table 5.11** | Table | Inside Section 5.5.11 | Metric taxonomy and scope of support |
| `sec:ch5_ablation` | **Section 5.5.12** | Section | Chapter 5, immediately following Section 5.5.11 | Controlled ablation: component-level attribution |
| `tab:abl_design` | **Table 5.12** | Table | Inside Section 5.5.12.2 | Controlled ablation configuration definitions (A0–A8) |
| `tab:abl_security` | **Table 5.13** | Table | Inside Section 5.5.12.3 | Malicious leader selection rate results ($f=20\%$) |
| `fig:abl_p1_attack` | **Figure 5.14** | Figure (F_A11) | Inside Section 5.5.12.3 | Attack success rate per configuration ($k=6, k=1$) |
| `fig:abl_p2_sweep` | **Figure 5.15** | Figure (F_A5) | Inside Section 5.5.12.3 | Attack success vs adversary ratio ($f \in [0.10, 0.50]$) |
| `tab:abl_participation` | **Table 5.14** | Table | Inside Section 5.5.12.4 | Mitigation and node participation dynamics |
| `fig:abl_participation` | **Figure 5.16** | Figure (F_A9) | Inside Section 5.5.12.4 | Malicious node participation share (%) |
| `tab:abl_detection` | **Table 5.15** | Table | Inside Section 5.5.12.5 | Anomaly detection model ablation summary |
| `tab:abl_overhead` | **Table 5.16** | Table | Inside Section 5.5.12.6 | Measured algorithmic compute overhead |
| `tab:abl_decomp` | **Table 5.17** | Table | Inside Section 5.5.12.7 | Observational scaling decomposition of Table 5.9 |
| `fig:abl_decomp` | **Figure 5.18** | Figure (F_A10) | Inside Section 5.5.12.7 | Proposed TPS/shard and PoW speedup ratio |
| `scope:5.5.7` | Amendment (a) | Paragraph | Section 5.5.7, following three design components list | PoW baseline whole-system property clarification |
| `scope:5.5.8` | Amendment (b) | Paragraph | Section 5.5.8, at the very end of the section | Protocol-level comparison caveat |
| `scope:5.5.9` | Amendment (c) | Paragraph | Section 5.5.9, closing sentence of the section | Integrated framework attribution scope |
| `scope:5.6` | Amendment (d) | Paragraph | Section 5.6 (Summary), preceding future directions | Controlled ablation cross-reference |
| `sec:app_detection` | **Appendix A** | Appendix | Thesis Appendix | Prototype anomaly detection ablation |
| `tab:app_det_primary` | **Table A.1** | Table | Inside Appendix A | Primary dataset 5-fold CV performance (8,000 samples) |
| `tab:app_det_primary_diff` | **Table A.2** | Table | Inside Appendix A | Primary dataset paired fold differences |
| `tab:app_det_hard` | **Table A.3** | Table | Inside Appendix A | Hard dataset 5-fold CV performance (4,500 samples) |
| `tab:app_det_hard_diff` | **Table A.4** | Table | Inside Appendix A | Hard dataset paired fold differences |
| `fig:abl_detection` | **Figure 5.17** | Figure (F_A6) | Inside Appendix A | Detection model performance across validation folds |
| `part:g_summary` | **Part G** | Summary Part | Not for insertion into the thesis; for reviewers and supervisor | Summary of work completed against reviewer comments |

## Table E.2: Label-to-Number Mapping Reference
| Code / LaTeX Label | Document Location | Proposed Final Number | Caption Title |
|---|---|---|---|
| `tab:abl_ripe_mapping` | Section 5.2.1.5 | **Table 5.10** | Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics |
| `tab:abl_metric_taxonomy` | Section 5.5.11 | **Table 5.11** | Metric Taxonomy and Scope of Support |
| `tab:abl_design` | Section 5.5.12.2 | **Table 5.12** | Controlled Ablation Configuration Definitions |
| `tab:abl_security` | Section 5.5.12.3 | **Table 5.13** | Security Ablation Results (Malicious Leader Selection Rate, $f=20\%$) |
| `fig:abl_p1_attack` | Section 5.5.12.3 | **Figure 5.14** | Security Ablation Attack Success Proxy (P1) |
| `fig:abl_p2_sweep` | Section 5.5.12.3 | **Figure 5.15** | Attack Success Rate vs. Adversarial Fraction (P2 Sweep) |
| `tab:abl_participation` | Section 5.5.12.4 | **Table 5.14** | Mitigation and Node Participation Dynamics |
| `fig:abl_participation` | Section 5.5.12.4 | **Figure 5.16** | Malicious Node Participation Share (P1) |
| `tab:abl_detection_summary` | Section 5.5.12.5 | **Table 5.15** | Detection Layer Cross-Validation Summary |
| `tab:abl_overhead` | Section 5.5.12.6 | **Table 5.16** | Measured Execution Time Overhead by Pipeline Stage |
| `tab:abl_canonical_decomp` | Section 5.5.12.7 | **Table 5.17** | Observational Scaling Decomposition (Derived from Table 5.9) |
| `fig:abl_decomp` | Section 5.5.12.7 | **Figure 5.18** | Observational Scaling Decomposition (Canonical Table 5.9) |
| `tab:app_det_primary` | Appendix A | **Table A.1** | Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset |
| `tab:app_det_primary_diff` | Appendix A | **Table A.2** | Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset |
| `tab:app_det_hard` | Appendix A | **Table A.3** | Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset |
| `tab:app_det_hard_diff` | Appendix A | **Table A.4** | Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset |
| `fig:abl_detection` | Appendix A | **Figure 5.17** | Detection Model Performance Across Validation Folds |
| `tab:abl_reviewers_summary` | Part G.2 | **Table G.1** | Summary of Work Completed Against Reviewer Requirements |


---

# PART F: REPRODUCIBILITY GUIDE

## 1. Random Seeds and Experimental Determinism
All empirical simulations, synthetic dataset generations, and cross-validation splits were executed with explicitly pinned pseudorandom seeds:
- **Security & Mitigation Ablation (Series P1)**: 5 seeds: `[42, 43, 44, 45, 46]` ($N = 50$ nodes, $W = 50$ websites, $f = 0.20$ adversarial ratio, 30 measured epochs following 2 warmup epochs).
- **Adversarial Pressure Sweep (Series P2)**: 3 seeds: `[42, 43, 44]` ($N = 50$ nodes, $W = 50$ websites, $f \in \{0.00, 0.10, 0.30, 0.40, 0.50\}$, 30 measured epochs per run).
- **Sleeper Node Activation Epochs**: Drawn deterministically per seed: seed 42 $\rightarrow$ epoch 5; seed 43 $\rightarrow$ epoch 4; seed 44 $\rightarrow$ epoch 4; seed 45 $\rightarrow$ epoch 3; seed 46 $\rightarrow$ epoch 3.
- **Sleeper Node Count**: 3 sleeper nodes per seed (`int(10 * 0.3) = 3` sleeper nodes).
- **Primary Detection Cross-Validation (Series D)**: `random_state = 42` (Stratified 5-Fold Cross-Validation, 8,000 samples).
- **Hard Evaluation Benchmark Generation**: `random_state = 99` (4,500 samples, noise scale = 0.15).

## 2. Git Commit Hash and Repository Provenance
- **Commit Hash (HEAD)**: `01463a2dc5a09fe985950f6179872045c3d881ec`
- **Active Branch**: `ablation-revision`
- **Canonical Dataset Baseline**: `canonical.json`, `canonical_table_5_9.csv` (SHA-256 verified immutable).
- **Single Source of Truth**: `revision_package/data/security_ablation_runs.csv` (160 runs, 0 diffs across reruns).

## 3. Execution Commands
To reproduce all experimental data, figures, tables, text snippets, and automated verification suites from scratch:
```powershell
# 1. Run empirical security and mitigation simulations (Series P1 and P2)
python revision_package/src/run_security_ablation.py

# 2. Run offline detection layer cross-validation and hard evaluation benchmark
python revision_package/src/run_detection_ablation.py

# 3. Measure in-process execution overhead using high-precision performance counters
python revision_package/src/run_timing_overhead.py

# 4. Generate all publication figures (PNG and PDF at 300 DPI)
python revision_package/src/generate_figures.py

# 5. Build cell-traceable table sources mapping
python revision_package/src/build_table_sources.py

# 6. Render all manuscript text and LaTeX snippets from CSV data
python revision_package/src/render_text.py

# 7. Execute complete verification test suite (Checks V1 through V14)
python revision_package/src/verify_numbers.py

# 8. Execute independent auditor script
python independent_check.py revision_package/text/ch5_5.5.12_ablation.md
```

## 4. Hardware Environment and Platform Specifications
- **Operating System**: Microsoft Windows 11 Enterprise / Home (64-bit, build 26100)
- **Processor Architecture**: AMD / Intel x86_64 multi-core processor
- **Memory (RAM)**: 16.0 GB or greater
- **Python Runtime**: Python 3.12.7 (tags/v3.12.7:0b05ead, Oct 1 2024, 03:06:41) [MSC v.1941 64 bit (AMD64)]

## 5. Core Software Package and Dependency Versions
| Package Name | Version | Role in Evaluation |
|---|---|---|
| `python` | `3.12.7` | Primary execution runtime |
| `pandas` | `2.2.3` | Tabular data processing and statistical aggregations |
| `numpy` | `2.1.3` | Vectorized mathematical operations and seed control |
| `scikit-learn` | `1.5.2` | Machine learning models (Random Forest, Isolation Forest, Stacking) |
| `scipy` | `1.14.1` | Statistical hypothesis testing (paired t-tests, Holm adjustments) |
| `matplotlib` | `3.9.2` | Publication figure generation (300 DPI PNG/PDF) |
| `python-docx` | `1.2.0` | Native Microsoft Word DOCX compilation and styling |
| `pandoc` | `3.9.0.2` | Markdown-to-DOCX document compilation |


---

# PART G: SUMMARY OF WORK COMPLETED AGAINST THE REVIEWER COMMENTS

### G.1 Statement of Scope
"This part summarises, for each requirement of the two reviewer comments, what was done, where it appears and what is not claimed. The headline results of Chapters 4 and 5 (Tables 5.8 and 5.9 and the associated figures) are unchanged. Every new numerical result was produced by a script from the data files listed in Part F, and every table cell of Sections 5.5.12 and the Appendix was compared by script with those files."

### G.2 Requirement-by-Requirement Table

### Table G.1: Summary of Work Completed Against Reviewer Requirements
| Requirement | What was done | Where | Status |
|---|---|---|---|
| Reviewer 1: clarify how much of the improvement comes from the ML-based consensus versus sharding, difficulty adjustment and other architectural changes | Attribution statements added: results are attributed to the integrated framework under the tested settings; differences against PoW, RepChain and ICN-Rep are described as differences between complete systems | Sec. 4.4.5, 5.5.7, 5.5.8, 5.5.9, 5.5.12.1, 5.6 | Addressed |
| Reviewer 1: controlled ablation, one component disabled at a time, dataset, workload, seeds, network size held constant | Eight configurations (A0–A6, A8), 5 seeds, 50 nodes, 10 malicious, 30 measured epochs; leader-election proxy, malicious participation and detection ablation | Sec. 5.5.12.2–5.5.12.5; Tables 5.12–5.15; Figures 5.14–5.17; Appendix | Addressed for the security and detection layers |
| Reviewer 1: no numerical gain per component unless a controlled experiment is reported | No component-wise throughput or latency percentage is claimed; the limitation and its reason are stated | Sec. 5.5.12.1 | Addressed (not claimed) |
| Reviewer 1: results support the integrated framework, not causal percentages per component | Stated in the scope notes and the interpretation section | Sec. 5.5.7, 5.5.9, 5.5.12.1, 5.5.12.9 | Addressed |
| Reviewer 1 and 2: dynamic difficulty adjustment; fixed versus predicted difficulty | The proposed framework contains no difficulty-adjustment mechanism; difficulty appears only in the PoW baseline; no gain is attributed to it | Sec. 5.5.12.8 | Addressed: feature absent |
| Reviewer 2: clarify what the RIPE Atlas-based results demonstrate | The reported results are stated to describe the integrated framework under the tested configurations | Sec. 5.5.11 | Addressed |
| Reviewer 2: F1-score and AUC versus throughput and latency are not interchangeable | Metric taxonomy with the layer, source, supported claim and unsupported claim for each metric | Sec. 5.5.11; Table 5.11 | Addressed |
| Reviewer 2: comparison with and without sharding | A single-shard variant exists only for the single-shard comparison family; the effect of sharding on throughput, latency or security is not measured | Sec. 5.5.12.1, 5.5.12.3 | Not claimed (stated limitation) |
| Reviewer 2: comparison with and without reputation-based mitigation | A5 (no mitigation): leader-election proxy identical to the full system in every seed; malicious participation 100 % by construction; honest penalty rate 0 % in all configurations | Sec. 5.5.12.3–5.5.12.4; Tables 5.13, 5.14 | Addressed with stated limitation |
| Reviewer 2: same workload and repeated runs | Same seeds (42–46), workload and network size for every configuration; runs verified deterministic | Sec. 5.5.12.2; Part F | Addressed |
| Reviewer 2: explain why RIPE Atlas suits the framework | Mapping of five framework requirements to RIPE Atlas properties (distributed probes, ping and HTTP measurements, eight derived features), and the statement that adversarial behaviour is injected | Sec. 5.2.1.5; Table 5.10 | Addressed |

### G.3 Key Quantitative Findings
Under the controlled ablation configuration, replacing reputation-weighted leader election with uniform random selection (A3) raised the leader-election attack proxy from 0.00 % to 71.33 % ± 8.03 % (Holm-adjusted p = 0.00018); disabling ML scoring (A4) raised it to 77.33 % ± 8.63 % (Holm-adjusted p = 0.00018). Disabling reputation-ranked shard assignment (A2) gave 2.00 % ± 1.83 % and was inconclusive (|d_z| = 1.095, Holm-adjusted p = 0.21145). Disabling mitigation (A5) and EWMA smoothing (A6) produced no detectable difference on this proxy (0.00 % and 0.67 %). In the detection layer the stacked ensemble was not statistically distinguishable from Random Forest alone.

### G.4 What Is Not Claimed
- "No component-wise throughput or latency percentage is claimed; the available harness does not measure committed transactions per second under live blockchain commit and cross-shard network coordination."
- "The effect of sharding on throughput, latency or security is not measured."
- "The ablation does not use real attacker data; the adversaries are simulated, and the ablation telemetry is generated by the prototype's simulator."
- "The detection ablation uses the 13 behavioural features of the implemented prototype, which differ from the eight RIPE-derived features of the reported pipeline (Table 5.8); the ablation is not a re-evaluation of that pipeline."
- "A zero or identical difference on the leader-election proxy does not establish that a component has no benefit under other metrics, workloads or attack strategies."
- "The ablation does not show that stacking improves detection over Random Forest alone."
- "A Chapter 4 component-wise ablation is not reported."

### G.5 Verification Performed
- Every numeric table cell of the new text compared by script with the CSV files (V1) and by an independent script (independent_check.py).
- Canonical Table 5.9 and canonical numbers unchanged (SHA-256 recorded in Part F).
- Default-behaviour regression test passes (flags default to the original system).
- Security series P1 rerun twice with identical output in all non-timing columns.
- First-penalty instrumentation rerun for A0 and A6 reproduced the existing CSV values exactly.
- LaTeX snippets: structure checked; not compiled (pdflatex not installed).
- Not performed: independent reproduction by another person or machine; insertion into the full thesis and compilation; ablation of throughput and latency on a deployed multi-node testbed.

### G.6 Future Work
"A controlled ablation of throughput and latency, including with and without sharding, requires a deployed multi-node testbed with live blockchain commit; evaluation on real attacker data and on the RIPE-derived eight-feature pipeline of Table 5.8 are further steps. These are identified as future work and are not claimed in this thesis."


---
*End of Consolidated Thesis Revision Deliverable Document.*
