# Point-by-Point Response to Reviewer Comments

This document provides our detailed response to Reviewer Comments 1 and 2, outlining the architectural clarifications, new empirical ablation studies, methodological analyses, and textual amendments incorporated into the thesis revision package.

---

## Response to Reviewer Comment 1

**Reviewer Comment 1 (Verbatim)**: "The paper reports substantial improvements in throughput and latency. The candidate must clarify how much of the improvement comes from the proposed ML-based consensus mechanism itself versus sharding, dynamic difficulty adjustment, and other architectural modifications, so the reader can distinguish the contribution of each component. Required explanation: the current comparative results do not independently quantify the percentage of throughput or latency improvement attributable to each component. Such attribution requires controlled ablation experiments in which one component is removed or disabled at a time while dataset, workload, random seeds, network size and other parameters are held constant. Unless a corresponding controlled experiment is reported, no separate numerical gain is assigned to difficulty adjustment, reputation, mitigation or sharding. The results support the performance of the integrated framework under the tested settings, not a causal percentage contribution per component."

**Response**: We thank the reviewer. The throughput and latency results of Sections 5.5.1 to 5.5.8 characterise the integrated framework under the tested configurations, and the original manuscript did not assign separate numerical gains to individual components. We have revised the attribution wording in Sections 5.5.7 to 5.5.9 and added a Chapter 4 scope statement (Section 4.4.5). We also added a controlled ablation (new Section 5.5.12) in which one component at a time was disabled with the dataset generator, workload, seeds (42 to 46), network size (50 nodes) and epoch settings held constant. The ablation covers the security layer and the detection layer. Under that configuration, disabling reputation-weighted leader election (+71.33 pp) or ML scoring (+77.33 pp) increased the leader-election attack proxy, while no detectable effect was found for mitigation or EWMA smoothing on that metric. A controlled throughput and latency ablation was not possible with the available harness, which does not measure live committed transactions per second, and we therefore do not claim component-wise throughput or latency percentages; this is stated in Section 5.5.12 and listed as future work. Dynamic difficulty adjustment is a Proof-of-Work parameter that exists only in the PoW baseline; the proposed framework does not include it, so no gain is attributed to it. A requirement-by-requirement summary is given in Part G.

**Where Changed**:
- **Section 4.4.5**: Added Chapter 4 Scope of Attribution statement clarifying whole-system evaluation.
- **Section 5.2.1.5**: Added RIPE Atlas suitability rationale, telemetry feature derivation, and synthetic perturbation scope (Table 5.10).
- **Sections 5.5.7, 5.5.8, 5.5.9, 5.6**: Appended whole-system attribution clarifications.
- **Section 5.5.11**: Added Metric Taxonomy and Scope of Support table (Table 5.11) distinguishing detection metrics from system metrics.
- **Section 5.5.12**: Added controlled ablation study with design constants (Table 5.12), security ablation results (Table 5.13, Table 5.14, Figures 5.14, 5.15), mitigation dynamics (Table 5.15, Figure 5.16), detection ablation (Table 5.16, Figure 5.17), computational overhead (Table 5.17), and observational decomposition (Table 5.18, Figure 5.18).
- **Appendix**: Added prototype detection ablation and paired difference evaluations (Tables A.1–A.4).

---

## Response to Reviewer Comment 2

**Reviewer Comment 2 (Verbatim)**: "Part (a): Clarify what the website-monitoring (RIPE Atlas) results demonstrate. They evaluate the combined architecture: RIPE Atlas-derived telemetry, ML anomaly detection, reputation-aware node management, sharded processing. F1-score and AUC describe the classification performance of the anomaly-detection pipeline; throughput and latency describe the integrated blockchain simulation. These measure different aspects and must not be treated as interchangeable evidence. Part (b): The current experiments show combined performance and do not isolate component contributions. To quantify individual effects, a controlled ablation compares the same system with and without sharding, with fixed versus ML-predicted difficulty, and with versus without reputation-based mitigation, using the same workload and repeated runs. Without it, improvements are attributed to the integrated framework as a whole and no unmeasured component-wise percentages are claimed. Part (c): Explain more explicitly why the RIPE Atlas dataset is particularly suitable for validating the framework: it provides distributed measurements from geographically distributed probes and complementary Ping and HTTP measurements, from which latency, RTT, variability and website-failure characteristics are derived."

**Response**: New Section 5.5.11 states that detection-layer metrics (F1-score, AUC) and system-layer metrics (throughput, latency) measure different aspects and are not interchangeable evidence, and that the results describe the integrated framework. Section 5.5.12 provides controlled comparisons with and without ML scoring, reputation-based leader election and shard assignment, mitigation, and EWMA smoothing, using the same workload and repeated runs; the shard-count dependence of the metric is explained and only equal-shard-count configurations are compared. A throughput and latency ablation and a with/without sharding comparison are not reported (stated limitation). New Section 5.2.1.5 explains why RIPE Atlas suits the framework: many distributed probes, complementary ping and HTTP measurements, the derived latency, RTT, variability and failure-rate features, and a predominantly honest baseline for controlled adversary injection; it also states that adversarial behaviour is injected. A requirement-by-requirement summary is given in Part G.

**Where Changed**:
- **Section 5.2.1.5**: Details the 5 validation properties (P1–P5), platform mapping (Table 5.10), and complementary ping/HTTP measurement roles.
- **Section 5.5.11**: Formulates metric taxonomy (Table 5.11) separating detection and system layers.
- **Section 5.5.12**: Implements controlled ablation (50 nodes, seeds 42–46, 30 epochs) isolating ML, reputation leadership, mitigation, and EWMA under equal-shard comparisons.
- **Section 5.5.12.1**: Explicitly documents throughput/latency and sharding attribution limitations.
- **Section 5.5.12.8**: Clarifies that dynamic difficulty adjustment is PoW-only and absent from the framework.

---

## Compliance Matrix

| # | Requirement / Intent | Thesis Section / Artifact | Table / Figure | Status |
|---|---|---|---|---|
| 1 | Clarify component contributions vs sharding, difficulty adjustment, and architectural modifications | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.12, Table 5.13, Table 5.14, Table 5.17 | Addressed for the security and detection layers; not claimed for throughput and latency |
| 2 | State comparative results do not independently quantify percentage throughput/latency per component | Sec. 5.5.12.1, Sec. 5.5.7, Sec. 5.5.8, Sec. 5.5.9 | — | Addressed |
| 3 | Controlled ablation holding dataset, workload, seeds, network size, and parameters constant | Sec. 5.5.12.2, `security_ablation_runs.csv` | Table 5.12, Table 5.13, Table 5.14 | Addressed |
| 4 | Assign no separate numerical gain to difficulty adjustment, reputation, mitigation, or sharding | Sec. 5.5.12.1, Sec. 5.5.12.3, Sec. 5.5.12.8 | Table 5.13, Table 5.14, Table 5.17 | Addressed |
| 5 | State results support performance of integrated framework under tested settings, not causal percentages | Sec. 5.5.7, Sec. 5.5.9, Sec. 5.5.12.1, Sec. 5.5.12.9 | — | Addressed |
| 6 | Clarify what RIPE Atlas results demonstrate (combined architecture: telemetry, ML, reputation, sharding) | Sec. 5.5.11, Sec. 5.2.1.5 | Table 5.11, Table 5.10 | Addressed |
| 7 | Distinguish detection metrics (F1, AUC) from system metrics (throughput, latency); not interchangeable | Sec. 5.5.11 | Table 5.11 | Addressed |
| 8 | Controlled ablation comparing with/without sharding | Sec. 5.5.12.1, Sec. 5.5.12.3 | Table 5.12, Table 5.13 | Not claimed (stated limitation) |
| 9 | Fixed-versus-adaptive / predicted difficulty comparison | Sec. 5.5.12.8 | — | Addressed: feature absent |
| 10 | With versus without reputation-based mitigation on same workload and repeated runs | Sec. 5.5.12.4, Sec. 5.5.12.9 | Table 5.13, Table 5.15 | Addressed with stated limitation: participation result is by construction; leader-election proxy shows no difference |
| 11 | Component-wise throughput and latency percentage contributions | Sec. 5.5.12.1, Sec. 4.4.5 | — | Not claimed (stated limitation) |
| 12 | Explain why RIPE Atlas dataset suits framework: distributed probes, ping + HTTP, latency, RTT, failure | Sec. 5.2.1.5 | Table 5.10 | Addressed |
| 13 | Clarify adversarial behaviour is injected rather than observed in raw RIPE Atlas telemetry | Sec. 5.2.1.5 | Table 5.10 | Addressed |
