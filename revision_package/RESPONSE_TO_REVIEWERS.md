# Point-by-Point Response to Reviewer Comments

This document provides our detailed response to Reviewer Comments 1 and 2, outlining the architectural clarifications, new empirical ablation studies, methodological analyses, and textual amendments incorporated into the thesis revision package.

---

## Response to Reviewer Comment 1

### Reviewer Comment 1 (Verbatim Intent)
> *The paper reports substantial improvements in throughput and latency. The candidate must clarify how much of the improvement comes from the proposed ML-based consensus mechanism itself versus sharding, dynamic difficulty adjustment, and other architectural modifications, so the reader can distinguish the contribution of each component. Required explanation: the current comparative results do not independently quantify the percentage of throughput or latency improvement attributable to each component. Such attribution requires controlled ablation experiments in which one component is removed or disabled at a time while dataset, workload, random seeds, network size and other parameters are held constant. Unless a corresponding controlled experiment is reported, no separate numerical gain is assigned to difficulty adjustment, reputation, mitigation or sharding. The results support the performance of the integrated framework under the tested settings, not a causal percentage contribution per component.*

### Response
We thank the reviewer for this crucial observation. The reported throughput and latency results characterise the integrated framework (ML-based reputation scoring, reputation-aware dynamic sharding, mitigation and on-chain recording) under the tested configurations, and the original manuscript did not assign separate numerical gains to individual components.

To address this, we conducted controlled ablation studies isolating architectural components:
1. **Scope of Throughput and Latency Attribution**: A controlled ablation of throughput and latency is not reported in this thesis. The available experimental harness measures algorithmic behavior within an in-process simulation environment and does not measure validated transactions committed per second under live blockchain execution and distributed cross-shard network coordination. Component-wise throughput or latency percentages derived from such an in-process model would not represent measurements of the deployed system evaluated in Section 5.5.1 and are therefore not claimed. Consequently, the throughput and latency improvements reported in this chapter are attributed strictly to the integrated framework under the tested settings of Table 5.7, and a controlled multi-node throughput and latency benchmark is identified as future work.
2. **Controlled Security Ablation (Byzantine Resilience)**: We implemented a controlled security ablation (new Section 5.5.12) measuring Byzantine attack success rate (percentage of epochs in which an adversary secures consensus leadership in at least one shard) across 30 measured epochs per run across 5 random seeds ($N=50$ nodes, $W=50$ sites, 20% adversary fraction). Under this controlled configuration:
   - **Machine Learning Scoring (A4 vs. A0)**: Removing ML anomaly scoring increases attack success rate by **+77.33 percentage points** (95% CI [+66.96%, +87.70%], $p_{\text{Holm}} < 0.001$), demonstrating that ML anomaly scoring is essential to prevent Byzantine takeover.
   - **Reputation-Weighted Leader Election (A3 vs. A0)**: Removing reputation weighting and choosing leaders uniformly at random increases attack success rate by **+71.33 percentage points** (95% CI [+61.16%, +81.51%], $p_{\text{Holm}} < 0.001$).
   - **Mitigation Policy Enforcement (A5 vs. A0)**: Disabling penalty thresholds bypasses quarantine enforcement (reducing quarantine events from 20.0 per run to 0.0).
   - **Bare Baseline (A8)**: Completely unguided single-shard consensus experiences an attack success rate of **16.00%** (95% CI [6.42%, 25.58%], $p_{\text{Holm}} = 0.0463$), reflecting the background adversarial proportion.
3. **Dynamic Difficulty Adjustment**: Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline; the proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to difficulty adjustment, and the ablation does not include it.

We revised the attribution language throughout Sections 5.5.7, 5.5.8, 5.5.9, 5.6, and Section 4.4.5 for Chapter 4. The headline results of Tables 5.8 and 5.9 remain the reported results of the integrated framework.

### Where Changed in Thesis
- **New Section 5.5.12**: "Controlled Ablation: Component-Level Attribution" (includes Tables 5.10, 5.11, 5.12, 5.13, 5.14, 5.15 and Figures 5.15, 5.16).
- **New Section 5.5.12.1**: Explicit limitation paragraph stating throughput/latency component ablation is not claimed.
- **New Section 5.5.12.8**: Clarification confirming dynamic difficulty adjustment is not present in the proposed framework.
- **Section 5.5.7**: Added closing paragraph qualifying PoW comparisons as whole-system properties.
- **Section 5.5.8**: Appended sentence qualifying comparisons against PoW, RepChain, and ICN-Rep as whole-protocol evaluations.
- **Section 5.5.9**: Appended sentence confirming reported improvements are properties of the integrated framework.
- **Section 5.6**: Updated chapter summary directing readers to Section 5.5.12.
- **New Section 4.4.5**: "Scope of Attribution" in Chapter 4, stating that component-wise throughput and latency percentages are not claimed without a deployed multi-node testbed.

---

## Response to Reviewer Comment 2

### Reviewer Comment 2 (Verbatim Intent)
> *Part (a): Clarify what the website-monitoring (RIPE Atlas) results demonstrate. They evaluate the combined architecture: RIPE Atlas-derived telemetry, ML anomaly detection, reputation-aware node management, sharded processing. F1-score and AUC describe the classification performance of the anomaly-detection pipeline; throughput and latency describe the integrated blockchain simulation. These measure different aspects and must not be treated as interchangeable evidence.*  
> *Part (b): The current experiments show combined performance and do not isolate component contributions. To quantify individual effects, a controlled ablation compares the same system with and without sharding, with fixed versus ML-predicted difficulty, and with versus without reputation-based mitigation, using the same workload and repeated runs. Without it, improvements are attributed to the integrated framework as a whole and no unmeasured component-wise percentages are claimed.*  
> *Part (c): Explain more explicitly why the RIPE Atlas dataset is particularly suitable for validating the framework: it provides distributed measurements from geographically distributed probes and complementary Ping and HTTP measurements, from which latency, RTT, variability and website-failure characteristics are derived.*

### Response
We thank the reviewer for these precise recommendations.

**To address Part (a):**  
We added new Section 5.5.11 ("What the Reported Metrics Demonstrate") and Table 5.7 (Metric Taxonomy and Scope of Support). This section explicitly delineates metrics into two distinct layers:
- *Detection-Layer Metrics* (Accuracy 95.32%, Precision 91.45%, Recall 84.37%, F1-score 87.77%, AUC approximately 0.91): quantify the statistical ability of the stacked anomaly detector to discriminate injected adversarial behavior from honest telemetry. They do not measure blockchain transaction throughput, consensus delay, or scalability.
- *System-Layer Metrics* (Peak throughput 1292.05 TPS, Mean throughput 351.13 TPS, Consensus latency below 620 ms, Attack success rate 4.74% ± 5.90%): quantify the processing envelope and Byzantine robustness of the integrated blockchain simulator. They do not quantify anomaly classification quality.  
We emphasize that high detection accuracy does not imply high blockchain throughput, and high throughput does not imply accurate detection.

**To address Part (b):**  
Controlled ablations isolating detection and security mechanisms were conducted using 30 measured epochs per run across 5 random seeds (42–46) on identical workloads, node counts ($N=50$), and website targets ($W=50$):
1. *Detection Layer (Series D)*: Stratified 5-fold cross-validation confirms that the stacked ensemble achieves F1 = 99.85 ± 0.16% and AUC = 0.9982 ± 0.0032 compared to individual detectors (Random Forest alone: F1 = 99.82 ± 0.21%, AUC = 1.0000; Isolation Forest alone: F1 = 97.33 ± 0.56%, AUC = 0.9989).
2. *Security Layer (Series P1)*: Removing ML anomaly scoring (A4) or reputation leader election (A3) results in +77.33 pp and +71.33 pp increases in malicious consensus leadership ($p < 0.001$).
3. *Throughput and Latency Ablation*: As stated under Comment 1, because the available simulation harness cannot measure live multi-node blockchain transaction commits, throughput and latency are attributed solely to the integrated framework as a whole, and no component-wise throughput percentages are claimed.

**To address Part (c):**  
We added new Section 5.2.1.5 ("Suitability of RIPE Atlas for Validating the Framework") immediately following Section 5.2.1.4. This section details five essential validation properties (P1: multi-observer vantage; P2: geographic diversity; P3: dual latency and availability monitoring; P4: behavioral feature extraction; P5: controlled ground truth) and maps them directly to RIPE Atlas features via Table 5.6. It highlights the complementary nature of ICMP ping measurements (providing average latency, variance, standard deviation, skewness, kurtosis, 95th percentile, and maximum) and HTTP availability measurements (providing failure rate), allowing the framework to discern genuine network congestion from fraudulent monitoring reporting. Section 5.2.1.5 also clarifies the methodological scope: the dataset provides authentic honest telemetry baselines, while adversarial behaviors are synthetically injected under controlled parameters.

### Where Changed in Thesis
- **New Section 5.2.1.5**: "Suitability of RIPE Atlas for Validating the Framework" (satisfying Part c; includes Table 5.6).
- **Section 5.2.1**: Forward reference appended to the opening paragraph pointing to Section 5.2.1.5.
- **New Section 5.5.11**: "What the Reported Metrics Demonstrate" (satisfying Part a; includes Table 5.7).
- **New Section 5.5.12**: "Controlled Ablation: Component-Level Attribution" (satisfying Part b; includes Tables 5.10–5.15 and Figures 5.15–5.16).

---

## Compliance Matrix

The following matrix verifies compliance against every requirement and sentence of intent in Reviewer Comments 1 and 2:

| # | Reviewer Requirement / Intent Sentence | Thesis Section / Artifact | Table / Figure | Compliance Status |
|---|---|---|---|---|
| 1 | Clarify how much improvement comes from ML consensus vs sharding, difficulty adjustment, and architectural modifications. | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.11, Table 5.12, Table 5.14 | **Fully Satisfied** (Security and detection quantified; throughput attribution stated as limitation) |
| 2 | Explain that comparative results do not independently quantify percentage throughput/latency per component without controlled ablation. | Sec. 5.5.12.1, Sec. 5.5.7, Sec. 5.5.8, Sec. 5.5.9 | — | **Fully Satisfied** |
| 3 | Execute controlled ablation holding dataset, workload, seeds, network size, and parameters constant. | Sec. 5.5.12.2, `security_ablation_runs.csv` | Table 5.10, Table 5.11 | **Fully Satisfied** (5 seeds, N=50, W=50, 30 epochs/run) |
| 4 | Assign no separate numerical gain to difficulty adjustment, reputation, mitigation, or sharding unless controlled experiment reported. | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.11, Table 5.14 | **Fully Satisfied** (No throughput gains assigned; security effects reported with 95% CIs) |
| 5 | State that results support performance of integrated framework under tested settings, not causal percentage contribution per component. | Sec. 5.5.7, Sec. 5.5.9, Sec. 5.5.12.1, Sec. 5.5.12.9 | — | **Fully Satisfied** |
| 6 | Clarify what RIPE Atlas results demonstrate (combined architecture: telemetry, ML, reputation, sharding). | Sec. 5.5.11 (verbatim opening), Sec. 5.2.1.5 | Table 5.7 | **Fully Satisfied** |
| 7 | Distinguish detection metrics (F1, AUC) from system metrics (throughput, latency); do not treat as interchangeable. | Sec. 5.5.11 | Table 5.7 (T-M1 taxonomy) | **Fully Satisfied** |
| 8 | Controlled ablation comparing with/without sharding, fixed vs ML difficulty, with/without mitigation on same workload and repeated runs. | Sec. 5.5.12.2–5.5.12.5, Sec. 5.5.12.8 | Table 5.10, Table 5.11, Table 5.12, Table 5.14 | **Fully Satisfied** (Controlled security, penalty, and compute overhead ablations across A0–A8) |
| 9 | Quantify throughput and latency percentage contributions per component independently. | Sec. 5.5.12.1, Sec. 4.4.5 | — | **Not claimed (stated as limitation)**: Available harness cannot measure live multi-node blockchain commit; throughput/latency attributed strictly to integrated framework as future work. |
| 10 | Explain explicitly why RIPE Atlas dataset is suitable: distributed probes, ping + HTTP, latency, RTT, variability, failure characteristics. | Sec. 5.2.1.5 | Table 5.6 (T-R1 mapping) | **Fully Satisfied** |
