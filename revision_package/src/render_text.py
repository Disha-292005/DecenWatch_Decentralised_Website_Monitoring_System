#!/usr/bin/env python3
"""
src/render_text.py
Renders insert-ready thesis text files (both Markdown .md and LaTeX .tex)
programmatically from canonical.json, canonical_table_5_9.csv, 
security_ablation_summary.csv, mitigation_metrics_summary.csv, 
component_timing_summary.csv, detection_ablation.csv, 
detection_paired_differences.csv, detection_hard_cv.csv, 
and detection_hard_paired_differences.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TEXT_DIR = os.path.join(BASE_DIR, "text")
os.makedirs(TEXT_DIR, exist_ok=True)

def render_all():
    with open(os.path.join(DATA_DIR, "canonical.json"), "r") as f:
        canon = json.load(f)

    # Load canonical benchmark table directly from CSV
    canon_df = pd.read_csv(os.path.join(DATA_DIR, "canonical_table_5_9.csv"))
    canon_df["proposed_tps_per_shard"] = canon_df["proposed_tps"] / canon_df["shards"]
    canon_df["proposed_to_pow_tps_ratio"] = canon_df["proposed_tps"] / canon_df["pow_tps"]
    canon_df["latency_reduction"] = 1.0 - (canon_df["proposed_latency_s"] / canon_df["pow_latency_s"])

    sec_sum = pd.read_csv(os.path.join(DATA_DIR, "security_ablation_summary.csv")).set_index("config")
    mit_df = pd.read_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv")).set_index("config")
    time_df = pd.read_csv(os.path.join(DATA_DIR, "component_timing_summary.csv")).set_index("component")
    det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_ablation.csv"))
    det_diff_df = pd.read_csv(os.path.join(DATA_DIR, "detection_paired_differences.csv")).set_index("comparison")
    hard_det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_cv.csv"))
    hard_diff_df = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_paired_differences.csv")).set_index("comparison")

    # -------------------------------------------------------------------------
    # D1. ch5_5.2.1.5_ripe_suitability
    # -------------------------------------------------------------------------
    md_d1 = f"""# Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across multiple geographic areas;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table 5.10 maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

### [Table abl_ripe_mapping]: Table 5.10: Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics
| Requirement | Platform Characteristic | Specification in This Framework |
|---|---|---|
| (P1) Multi-observer vantage | Distributed measurement network | {canon['ch5_probes']} |
| (P2) Geographic diversity | Broad geographic distribution | Probes deployed across multiple geographic areas |
| (P3) Dual latency & availability | Complementary probing mechanisms | ICMP ping round-trip times paired with HTTP availability checks |
| (P4) Behavioral feature extraction | Time-series telemetry derivation | 8 statistical features: {canon['ch5_features']} |
| (P5) Controlled ground-truth | Predominantly benign platform | Benign telemetry baseline with controlled perturbations |

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al. [45] and Aben et al. [1]. Probes and nodes are interchangeable in this evaluation; probes with insufficient measurements are excluded from the dataset. Concurrent ICMP ping round-trip time (RTT) and HTTP availability checks provide complementary telemetry streams. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these eight derived features allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency.

In this research, adversarial behavior is introduced through controlled perturbations to evaluate Byzantine resilience, modeling anomaly-generating nodes and sleeper agents. Consequently, the detection performance reported in Table 5.8 and Figure 5.6 evaluates the capability of the machine-learning pipeline to separate injected perturbations from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.

The suitability of this dataset for validating the proposed framework is discussed in Section 5.2.1.5.
"""

    tex_d1 = f"""\\subsection{{Suitability of RIPE Atlas for Validating the Framework}}
\\label{{sec:ch5_ripe_suitability}}

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across multiple geographic areas;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table~\\ref{{tab:ripe_mapping}} maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

\\begin{{table}}[htbp]
\\centering
\\small
\\caption{{Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics}}
\\label{{tab:ripe_mapping}}
\\begin{{tabular}}{{lll}}
\\toprule
\\textbf{{Requirement}} & \\textbf{{Platform Characteristic}} & \\textbf{{Specification in This Framework}} \\\\
\\midrule
(P1) Multi-observer vantage & Distributed measurement network & {canon['ch5_probes']} \\\\
(P2) Geographic diversity & Broad geographic distribution & Probes deployed across multiple geographic areas \\\\
(P3) Latency and availability & Complementary probing & ICMP ping round-trip times paired with HTTP checks \\\\
(P4) Feature extraction & Time-series derivation & 8 statistical features: {canon['ch5_features']} \\\\
(P5) Controlled ground-truth & Predominantly benign platform & Benign telemetry baseline with controlled perturbations \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al.~[45] and Aben et al.~[1]. Probes and nodes are interchangeable in this evaluation; probes with insufficient measurements are excluded from the dataset. Concurrent ICMP ping round-trip time (RTT) and HTTP availability checks provide complementary telemetry streams. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these eight derived features allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency.

In this research, adversarial behavior is introduced through controlled perturbations to evaluate Byzantine resilience, modeling anomaly-generating nodes and sleeper agents. Consequently, the detection performance reported in Table~\\ref{{tab:5_8}} and Figure~\\ref{{fig:5_6}} evaluates the capability of the machine-learning pipeline to separate injected perturbations from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.

The suitability of this dataset for validating the proposed framework is discussed in Section~\\ref{{sec:ch5_ripe_suitability}}.
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.2.1.5_ripe_suitability.md"), "w", encoding="utf-8") as f:
        f.write(md_d1)
    with open(os.path.join(TEXT_DIR, "ch5_5.2.1.5_ripe_suitability.tex"), "w", encoding="utf-8") as f:
        f.write(tex_d1)

    # -------------------------------------------------------------------------
    # D2. ch5_5.5.11_metric_interpretation
    # -------------------------------------------------------------------------
    md_d2 = f"""# Section 5.5.11: What the Reported Metrics Demonstrate

The evaluation in this chapter reports metrics at two distinct layers of the system. Detection-layer metrics (Accuracy, Precision, Recall, F1-score and AUC; Section 5.5.2, Table 5.8 and Section 5.3.1.16, Figure 5.6) quantify how well the stacked machine-learning engine separates malicious from benign monitoring nodes on the RIPE Atlas-derived dataset. System-layer metrics (throughput in TPS, consensus latency and attack success rate; Section 5.5.1, Section 5.5.3, Section 5.5.4, Section 5.5.5, Table 5.9 and Figures 5.7 to 5.13) quantify the behaviour of the integrated blockchain simulation. These metrics measure different aspects of the system and are not interchangeable: a high F1-score or AUC does not by itself imply high throughput or low latency, and a high throughput does not by itself imply accurate detection. The reported results describe the integrated framework, that is, RIPE Atlas-derived telemetry, ML-based anomaly detection, reputation-aware node management and reputation-aware dynamic sharding, under the tested configurations of Table 5.7. They do not, on their own, isolate the independent contribution of each architectural component; Section 5.5.12 addresses this with a controlled ablation.

### [Table abl_metric_taxonomy]: Table 5.11: Metric Taxonomy and Scope of Support
| Metric | Layer | Computed from | Canonical value in this thesis | What it supports | What it does not support |
|---|---|---|---|---|---|
| Accuracy, Precision, Recall, F1-score | Detection layer | Supervised classification of RIPE Atlas-derived telemetry features against injected perturbations (Sec 5.5.2, Table 5.8) | Accuracy 95.32 %, Precision 91.45 %, Recall 84.37 %, F1 87.77 % | Distinguishing malicious from benign reporting profiles | Does not measure blockchain transaction throughput, consensus latency, or mitigation effectiveness |
| ROC-AUC | Detection layer | Threshold-independent ranking of anomaly detection scores across test folds (Sec 5.3.1.16, Fig. 5.6) | AUC approximately 0.91 | Discrimination capability of the ensemble across varying detection thresholds | Does not measure consensus resilience or runtime leader election vulnerability |
| Peak Throughput | System layer | Committed transactions per second across varying network sizes and shard counts (Sec 5.5.1, Table 5.9) | Peak 1292.05 TPS | Transaction capacity of the integrated dynamic sharding protocol | Does not isolate the individual speedup contributed by sharding versus pipelining or batching |
| Mean Throughput | System layer | Average transaction commit rate across multi-node simulation benchmarks (Sec 5.5.1, Table 5.9) | Mean approximately 351.13 TPS | Baseline capacity of the sharded consensus network under standard evaluation loads | Does not establish individual throughput contributions of machine learning or reputation updates |
| Consensus Latency | System layer | End-to-end elapsed time per block commit cycle under multi-shard consensus (Sec 5.5.3) | Average below 620 ms | Low-latency finality achieved by the integrated framework across sharded committees | Does not decompose latency into separate network, serialization, or smart contract execution components |
| ML Computational Overhead | System layer (Detection cost) | Local execution time for feature extraction and model inference per report batch (Sec 5.5.3) | Approximately 10 to 35 ms per report batch | Feasibility of in-process anomaly detection on node hardware without stalling consensus | Does not include cross-shard network synchronization or distributed RPC overhead |
| Attack Success Rate | Security layer | Percentage of epochs in which adversarial nodes influence consensus outcomes under 0 to 50 % adversarial density (Sec 5.5.4, Sec 5.5.5) | PoW 23.63 % ± 1.28 % vs proposed 4.74 % ± 5.90 % | Resilience of reputation-weighted leader election and committee formation against Byzantine disruption | Does not provide component-wise attribution to reputation updates versus quarantine mitigation |
"""

    tex_d2 = f"""\\subsection{{What the Reported Metrics Demonstrate}}
\\label{{sec:ch5_metric_interpretation}}

The evaluation in this chapter reports metrics at two distinct layers of the system. Detection-layer metrics (Accuracy, Precision, Recall, F1-score and AUC; Section~5.5.2, Table~\\ref{{tab:5_8}} and Section~5.3.1.16, Figure~\\ref{{fig:5_6}}) quantify how well the stacked machine-learning engine separates malicious from benign monitoring nodes on the RIPE Atlas-derived dataset. System-layer metrics (throughput in TPS, consensus latency and attack success rate; Section~5.5.1, Section~5.5.3, Section~5.5.4, Section~5.5.5, Table~\\ref{{tab:5_9}} and Figures~\\ref{{fig:5_7}} to~\\ref{{fig:5_13}}) quantify the behaviour of the integrated blockchain simulation. These metrics measure different aspects of the system and are not interchangeable: a high F1-score or AUC does not by itself imply high throughput or low latency, and a high throughput does not by itself imply accurate detection. The reported results describe the integrated framework, that is, RIPE Atlas-derived telemetry, ML-based anomaly detection, reputation-aware node management and reputation-aware dynamic sharding, under the tested configurations of Table~\\ref{{tab:5_7}}. They do not, on their own, isolate the independent contribution of each architectural component; Section~\\ref{{sec:ch5_ablation}} addresses this with a controlled ablation.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.11: Metric Taxonomy and Scope of Support}}
\\label{{tab:abl_metric_taxonomy}}
\\begin{{tabular}}{{p{{2.2cm}}p{{1.8cm}}p{{3.0cm}}p{{2.2cm}}p{{3.2cm}}p{{3.2cm}}}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Layer}} & \\textbf{{Computed from}} & \\textbf{{Canonical value}} & \\textbf{{What it supports}} & \\textbf{{What it does not support}} \\\\
\\midrule
Accuracy, Precision, Recall, F1-score & Detection layer & Supervised classification on RIPE Atlas dataset (Sec~5.5.2, Table~\\ref{{tab:5_8}}) & Acc 95.32\\%, Prec 91.45\\%, Rec 84.37\\%, F1 87.77\\% & Distinguishing malicious from benign reporting profiles & Does not measure blockchain transaction throughput, latency, or mitigation \\\\
ROC-AUC & Detection layer & Anomaly ranking across test folds (Sec~5.3.1.16, Fig.~\\ref{{fig:5_6}}) & AUC $\\approx 0.91$ & Discrimination across varying detection thresholds & Does not measure consensus resilience or leader election vulnerability \\\\
Peak Throughput & System layer & Committed TPS across network sizes (Sec~5.5.1, Table~\\ref{{tab:5_9}}) & Peak 1292.05 TPS & Capacity of dynamic sharding protocol & Does not isolate speedup of sharding vs pipelining or batching \\\\
Mean Throughput & System layer & Average commit rate across benchmarks (Sec~5.5.1, Table~\\ref{{tab:5_9}}) & Mean $\\approx 351.13$ TPS & Baseline capacity under standard evaluation loads & Does not establish separate throughput shares of ML or reputation \\\\
Consensus Latency & System layer & End-to-end commit cycle time (Sec~5.5.3) & Average $< 620$ ms & Finality latency achieved across sharded committees & Does not decompose latency into network, serialization, or EVM execution \\\\
ML Overhead & System layer (Detection cost) & Local inference time per batch (Sec~5.5.3) & $\\approx 10$ to 35 ms per batch & Feasibility of local anomaly detection on node hardware & Does not include cross-shard network synchronization or RPC overhead \\\\
Attack Success Rate & Security layer & Malicious consensus influence under 0 to 50\\% adversarial density (Sec~5.5.4, Sec~5.5.5) & PoW 23.63\\% $\\pm 1.28$\\% vs Prop 4.74\\% $\\pm 5.90$\\% & Resilience of reputation-weighted leader election & Does not provide component-wise attribution to updates vs mitigation \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.5.11_metric_interpretation.md"), "w", encoding="utf-8") as f:
        f.write(md_d2)
    with open(os.path.join(TEXT_DIR, "ch5_5.5.11_metric_interpretation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_d2)

    # -------------------------------------------------------------------------
    # D3. ch5_scope_notes
    # -------------------------------------------------------------------------
    md_d3 = """# Chapter 5 Scope and Attribution Clarifications

### (a) Amendment to Section 5.5.7 (Following the Three Design Components List)
These three components operate together in the evaluated framework. The difference between the proposed framework and the PoW baseline in Figure 5.12 is a difference between two complete systems and should be read as a property of the integrated architecture, not as additive contributions of the listed components. The individual effect of each component under controlled conditions is examined in Section 5.5.12.

### (b) Amendment to Section 5.5.8
The comparison with PoW, RepChain and ICN-Rep is a comparison between complete protocols; it does not isolate which element of the proposed architecture is responsible for an observed difference.

### (c) Amendment to Section 5.5.9
The improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7); component-level effects are reported only in Section 5.5.12.

### (d) Amendment to Section 5.6 (Summary)
A controlled ablation quantifying the independent effect of each architectural component is reported in Section 5.5.12.
"""

    tex_d3 = """\\subsection{Chapter 5 Scope and Attribution Clarifications}
\\label{sec:ch5_scope_notes}

\\subsubsection{Amendment to Section 5.5.7}
These three components operate together in the evaluated framework. The difference between the proposed framework and the PoW baseline in Figure~\\ref{fig:5_12} is a difference between two complete systems and should be read as a property of the integrated architecture, not as additive contributions of the listed components. The individual effect of each component under controlled conditions is examined in Section~\\ref{sec:ch5_ablation}.

\\subsubsection{Amendment to Section 5.5.8}
The comparison with PoW, RepChain and ICN-Rep is a comparison between complete protocols; it does not isolate which element of the proposed architecture is responsible for an observed difference.

\\subsubsection{Amendment to Section 5.5.9}
The improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table~\\ref{tab:5_7}); component-level effects are reported only in Section~\\ref{sec:ch5_ablation}.

\\subsubsection{Amendment to Section 5.6}
A controlled ablation quantifying the independent effect of each architectural component is reported in Section~\\ref{sec:ch5_ablation}.
"""

    with open(os.path.join(TEXT_DIR, "ch5_scope_notes.md"), "w", encoding="utf-8") as f:
        f.write(md_d3)
    with open(os.path.join(TEXT_DIR, "ch5_scope_notes.tex"), "w", encoding="utf-8") as f:
        f.write(tex_d3)

    # -------------------------------------------------------------------------
    # D4. ch4_4.4.5_scope_and_ablation
    # -------------------------------------------------------------------------
    md_d4 = """# Section 4.4.5: Scope of Attribution

The results of Sections 4.4.1 to 4.4.4 characterise the integrated ML-Rep framework, in which ML-based malicious-miner detection, reputation-based validator selection and sharding operate together, under the simulation parameters of Table 4.4. Differences against PoW, PoS and the approaches of Zhang et al. [145] and Cholevas et al. [28] are differences between complete systems. The reasons given in Sections 4.4.1 to 4.4.3 for the observed behaviour describe mechanisms by which each component can influence performance; they are not measured, separate percentage contributions.

A component-wise throughput and latency ablation of the Chapter 4 simulation is not reported. The available simulator uses an analytical transaction model rather than empirical measurements from a deployed multi-node network; component-wise percentage claims under such models are not supported. Accordingly, the performance of the Chapter 4 framework is attributed to the integrated system under the simulation parameters of Table 4.4. The corresponding controlled security ablation for the website-monitoring framework is presented in Section 5.5.12.
"""

    tex_d4 = """\\subsection{Scope of Attribution}
\\label{sec:ch4_scope_and_ablation}

The results of Sections~4.4.1 to~4.4.4 characterise the integrated ML-Rep framework, in which ML-based malicious-miner detection, reputation-based validator selection and sharding operate together, under the simulation parameters of Table~\\ref{tab:4_4}. Differences against PoW, PoS and the approaches of Zhang et al.~[145] and Cholevas et al.~[28] are differences between complete systems. The reasons given in Sections~4.4.1 to~4.4.3 for the observed behaviour describe mechanisms by which each component can influence performance; they are not measured, separate percentage contributions.

A component-wise throughput and latency ablation of the Chapter~4 simulation is not reported. The available simulator uses an analytical transaction model rather than empirical measurements from a deployed multi-node network; component-wise percentage claims under such models are not supported. Accordingly, the performance of the Chapter~4 framework is attributed to the integrated system under the simulation parameters of Table~\\ref{tab:4_4}. The corresponding controlled security ablation for the website-monitoring framework is presented in Section~\\ref{sec:ch5_ablation}.
"""

    with open(os.path.join(TEXT_DIR, "ch4_4.4.5_scope_and_ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_d4)
    with open(os.path.join(TEXT_DIR, "ch4_4.4.5_scope_and_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_d4)

    # -------------------------------------------------------------------------
    # D5. appendix_detection_ablation
    # -------------------------------------------------------------------------
    md_d5 = f"""# Appendix: Detection-Layer Component Ablation

### 1. Prototype Feature Set and Experimental Setup
These experiments were run on the 13 behavioural features of the implemented prototype (accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the results therefore describe the relative behaviour of the model variants on the prototype's feature set and are not a re-evaluation of the reported pipeline.

These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; Table 5.8 remains the reported result of the integrated pipeline and the values are not directly comparable.

### [Table app_det_primary]: Table A.1: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (8,000 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 98.66 ± 0.28 | 97.28 ± 1.25 | 97.40 ± 1.42 | 97.33 ± 0.56 | 0.9989 ± 0.0004 |
| Random Forest (RF alone) | 99.91 ± 0.10 | 100.00 ± 0.00 | 99.65 ± 0.42 | 99.82 ± 0.21 | 1.0000 ± 0.0000 |
| RF + IF (Simple Average) | 99.88 ± 0.13 | 100.00 ± 0.00 | 99.50 ± 0.50 | 99.75 ± 0.25 | 0.9999 ± 0.0001 |
| Stacked Ensemble (Full) | 99.93 ± 0.08 | 100.00 ± 0.00 | 99.70 ± 0.33 | 99.85 ± 0.16 | 0.9982 ± 0.0033 |

### [Table app_det_primary_diff]: Table A.2: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.024 ± 0.054 | [-0.043, +0.091] | 1.000 | 0.37390 | -0.0017 ± 0.0033 | [-0.0058, +0.0023] | -1.193 | 0.29883 |
| Stacked minus IF alone | +2.522 ± 0.502 | [+1.899, +3.145] | 11.236 | 0.00036 | -0.0007 ± 0.0032 | [-0.0047, +0.0033] | -0.458 | 0.67065 |
| Stacked minus RF+IF Average | +0.102 ± 0.105 | [-0.029, +0.233] | 2.168 | 0.09605 | -0.0017 ± 0.0033 | [-0.0058, +0.0024] | -1.162 | 0.30981 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

Because the 95% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset. Furthermore, predictions agreement across test folds confirms that Random Forest and Stacked Ensemble assign identical binary classifications on 99.9875 % of the 8,000 primary evaluation instances.

### [Table app_det_hard]: Table A.3: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 84.89 ± 0.48 | 99.53 ± 0.49 | 54.93 ± 1.65 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.18 ± 0.29 | 99.39 ± 0.55 | 98.13 ± 0.90 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.00 ± 0.35 | 99.86 ± 0.19 | 97.13 ± 1.10 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.22 ± 0.22 | 99.20 ± 0.88 | 98.47 ± 0.80 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

### [Table app_det_hard_diff]: Table A.4: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.072 ± 0.327 | [-0.333, +0.477] | 0.493 | 0.64781 | -0.0015 ± 0.0020 | [-0.0040, +0.0010] | -1.716 | 0.16135 |
| Stacked minus IF alone | +28.052 ± 1.484 | [+26.210, +29.894] | 42.280 | 0.00000 | +0.0164 ± 0.0036 | [+0.0119, +0.0208] | 10.241 | 0.00051 |
| Stacked minus RF+IF Average | +0.354 ± 0.571 | [-0.355, +1.063] | 1.387 | 0.23771 | -0.0012 ± 0.0018 | [-0.0034, +0.0010] | -1.512 | 0.20511 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.
"""

    tex_d5 = f"""\\section{{Detection-Layer Component Ablation}}
\\label{{sec:appendix_detection_ablation}}

\\subsection{{Prototype Feature Set and Experimental Setup}}
These experiments were run on the 13 behavioural features of the implemented prototype (accuracy, false\\_positive\\_rate, false\\_negative\\_rate, avg\\_rt\\_error, max\\_rt\\_error, peer\\_agreement\\_rate, historical\\_accuracy, accuracy\\_std\\_dev, report\\_consistency, sudden\\_change\\_score, ssl\\_accuracy, uptime\\_deviation, rt\\_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section~5.2.1.4 used for Table~\\ref{{tab:5_8}}; the results therefore describe the relative behaviour of the model variants on the prototype's feature set and are not a re-evaluation of the reported pipeline.

These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; Table~\\ref{{tab:5_8}} remains the reported result of the integrated pipeline and the values are not directly comparable.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table A.1: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (8,000 Samples, Mean $\\pm$ SD)}}
\\label{{tab:app_det_primary}}
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{Detector Model}} & \\textbf{{Accuracy (\\%)}} & \\textbf{{Precision (\\%)}} & \\textbf{{Recall (\\%)}} & \\textbf{{F1-Score (\\%)}} & \\textbf{{ROC-AUC}} \\\\
\\midrule
Isolation Forest (IF alone) & 98.66 $\\pm$ 0.28 & 97.28 $\\pm$ 1.25 & 97.40 $\\pm$ 1.42 & 97.33 $\\pm$ 0.56 & 0.9989 $\\pm$ 0.0004 \\\\
Random Forest (RF alone) & 99.91 $\\pm$ 0.10 & 100.00 $\\pm$ 0.00 & 99.65 $\\pm$ 0.42 & 99.82 $\\pm$ 0.21 & 1.0000 $\\pm$ 0.0000 \\\\
RF + IF (Simple Average) & 99.88 $\\pm$ 0.13 & 100.00 $\\pm$ 0.00 & 99.50 $\\pm$ 0.50 & 99.75 $\\pm$ 0.25 & 0.9999 $\\pm$ 0.0001 \\\\
Stacked Ensemble (Full) & 99.93 $\\pm$ 0.08 & 100.00 $\\pm$ 0.00 & 99.70 $\\pm$ 0.33 & 99.85 $\\pm$ 0.16 & 0.9982 $\\pm$ 0.0033 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table A.2: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)}}
\\label{{tab:app_det_primary_diff}}
\\begin{{tabular}}{{lcccccccc}}
\\toprule
\\textbf{{Comparison}} & \\textbf{{F1 Diff (pp)}} & \\textbf{{95\\% CI}} & \\textbf{{Paired $t$}} & \\textbf{{$p$-value}} & \\textbf{{AUC Diff}} & \\textbf{{95\\% CI}} & \\textbf{{Paired $t$}} & \\textbf{{$p$-value}} \\\\
\\midrule
Stacked minus RF alone & +0.024 $\\pm$ 0.054 & [-0.043, +0.091] & 1.000 & 0.37390 & -0.0017 $\\pm$ 0.0033 & [-0.0058, +0.0023] & -1.193 & 0.29883 \\\\
Stacked minus IF alone & +2.522 $\\pm$ 0.502 & [+1.899, +3.145] & 11.236 & 0.00036 & -0.0007 $\\pm$ 0.0032 & [-0.0047, +0.0033] & -0.458 & 0.67065 \\\\
Stacked minus RF+IF Average & +0.102 $\\pm$ 0.105 & [-0.029, +0.233] & 2.168 & 0.09605 & -0.0017 $\\pm$ 0.0033 & [-0.0058, +0.0024] & -1.162 & 0.30981 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

Because the 95\\% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043~pp, +0.091~pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset. Furthermore, predictions agreement across test folds confirms that Random Forest and Stacked Ensemble assign identical binary classifications on 99.9875\\% of the 8,000 primary evaluation instances.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table A.3: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean $\\pm$ SD)}}
\\label{{tab:app_det_hard}}
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{Detector Model}} & \\textbf{{Accuracy (\\%)}} & \\textbf{{Precision (\\%)}} & \\textbf{{Recall (\\%)}} & \\textbf{{F1-Score (\\%)}} & \\textbf{{ROC-AUC}} \\\\
\\midrule
Isolation Forest (IF alone) & 84.89 $\\pm$ 0.48 & 99.53 $\\pm$ 0.49 & 54.93 $\\pm$ 1.65 & 70.78 $\\pm$ 1.28 & 0.9810 $\\pm$ 0.0037 \\\\
Random Forest (RF alone) & 99.18 $\\pm$ 0.29 & 99.39 $\\pm$ 0.55 & 98.13 $\\pm$ 0.90 & 98.76 $\\pm$ 0.44 & 0.9989 $\\pm$ 0.0009 \\\\
RF + IF (Simple Average) & 99.00 $\\pm$ 0.35 & 99.86 $\\pm$ 0.19 & 97.13 $\\pm$ 1.10 & 98.48 $\\pm$ 0.55 & 0.9986 $\\pm$ 0.0011 \\\\
Stacked Ensemble (Full) & 99.22 $\\pm$ 0.22 & 99.20 $\\pm$ 0.88 & 98.47 $\\pm$ 0.80 & 98.83 $\\pm$ 0.33 & 0.9974 $\\pm$ 0.0022 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table A.4: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)}}
\\label{{tab:app_det_hard_diff}}
\\begin{{tabular}}{{lcccccccc}}
\\toprule
\\textbf{{Comparison}} & \\textbf{{F1 Diff (pp)}} & \\textbf{{95\\% CI}} & \\textbf{{Paired $t$}} & \\textbf{{$p$-value}} & \\textbf{{AUC Diff}} & \\textbf{{95\\% CI}} & \\textbf{{Paired $t$}} & \\textbf{{$p$-value}} \\\\
\\midrule
Stacked minus RF alone & +0.072 $\\pm$ 0.327 & [-0.333, +0.477] & 0.493 & 0.64781 & -0.0015 $\\pm$ 0.0020 & [-0.0040, +0.0010] & -1.716 & 0.16135 \\\\
Stacked minus IF alone & +28.052 $\\pm$ 1.484 & [+26.210, +29.894] & 42.280 & 0.00000 & +0.0164 $\\pm$ 0.0036 & [+0.0119, +0.0208] & 10.241 & 0.00051 \\\\
Stacked minus RF+IF Average & +0.354 $\\pm$ 0.571 & [-0.355, +1.063] & 1.387 & 0.23771 & -0.0012 $\\pm$ 0.0018 & [-0.0034, +0.0010] & -1.512 & 0.20511 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333~pp, +0.477~pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.
"""

    with open(os.path.join(TEXT_DIR, "appendix_detection_ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_d5)
    with open(os.path.join(TEXT_DIR, "appendix_detection_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_d5)

    # -------------------------------------------------------------------------
    # B. ch5_5.5.12_ablation (Markdown and LaTeX)
    # -------------------------------------------------------------------------
    def fmt_cell(val, fmt="{:.2f}"):
        return "—" if pd.isna(val) else fmt.format(val)

    t_ml = time_df.loc["ML Scoring", "mean_time_ms"]
    t_ewma = time_df.loc["EWMA Smoothing", "mean_time_ms"]
    t_mit = time_df.loc["Mitigation Evaluation", "mean_time_ms"]
    t_assign = time_df.loc["Shard Assignment", "mean_time_ms"]
    t_ldr = time_df.loc["Leader Election", "mean_time_ms"]
    total_compute_ms = t_ml + t_ewma + t_mit + t_assign + t_ldr

    pct_ml = (t_ml / total_compute_ms) * 100.0
    pct_assign = (t_assign / total_compute_ms) * 100.0
    pct_ldr = (t_ldr / total_compute_ms) * 100.0
    pct_mit = (t_mit / total_compute_ms) * 100.0
    pct_ewma = (t_ewma / total_compute_ms) * 100.0

    decomp_rows_md = []
    decomp_rows_tex = []
    for _, r in canon_df.iterrows():
        n = int(r["nodes"])
        sh = int(r["shards"])
        p_tps = int(r["proposed_tps"])
        pow_tps = int(r["pow_tps"])
        tps_sh = float(r["proposed_tps_per_shard"])
        ratio = float(r["proposed_to_pow_tps_ratio"])
        lat_red_pct = float(r["latency_reduction"]) * 100.0
        decomp_rows_md.append(f"| {n} | {sh} | {p_tps} | {pow_tps} | {tps_sh:.1f} | {ratio:.3f} | {lat_red_pct:.2f} % |")
        decomp_rows_tex.append(f"{n} & {sh} & {p_tps} & {pow_tps} & {tps_sh:.1f} & {ratio:.3f} & {lat_red_pct:.2f}\\% \\\\")
    decomp_table_md = "\n".join(decomp_rows_md)
    decomp_table_tex = "\n".join(decomp_rows_tex)

    md_5_12 = f"""# Section 5.5.12: Controlled Ablation: Component-Level Attribution

### 5.5.12.1 Motivation and Analytical Scope
The comparative results of Sections 5.5.1 to 5.5.8 were obtained with all components of the proposed framework active simultaneously. They therefore characterise the integrated framework under the tested settings and do not, by themselves, assign a numerical share of the throughput or latency to any individual component. Such attribution requires controlled ablation experiments in which one component is disabled at a time while the dataset, workload, random seeds, network size and all other parameters are held constant. This section reports such experiments for the security and detection layers of the framework. Outside this ablation configuration, no component-wise percentage is claimed in this thesis.

A controlled ablation of throughput and consensus latency is not reported. The available experimental harness measures algorithm-level behaviour in a simulated environment and does not measure committed transactions per second under live blockchain commit and real cross-shard network coordination; component-wise throughput or latency percentages obtained from it would not be measurements of the system evaluated in Section 5.5.1 and are therefore not claimed. Accordingly, the throughput and latency improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7), and a controlled throughput and latency ablation on a deployed multi-node testbed is identified as future work.

The contribution of sharding itself to throughput, latency or security is not measured in this study: configuration A1 is a single-shard variant used only within the single-shard comparison family, and no security effect of sharding is claimed.

### 5.5.12.2 Experimental Design and Neutral Replacement Logic
The controlled ablation was executed using the in-process `SecurityAblationHarness` simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20 % malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from {{3, 4, 5}} (epochs 5, 4, 4, 3, 3 for seeds 42, 43, 44, 45, 46). Sleeper agents count 3 nodes per seed (int(10 * 0.3) = 3 sleeper nodes). Telemetry features are generated by the prototype's simulator (generate_dataset()).

Table 5.12 specifies the eight evaluated configurations using the Phase 1 architectural definitions derived directly from the execution switches of `run_security_ablation.py`.

### [Table abl_design]: Table 5.12: Controlled Ablation Configuration Definitions
| Config ID | Architecture Component | Active Shards ($k$) | Shard Assignment | Leader Election | ML Scoring | EWMA Smoothing ($\\\\alpha$) | Mitigation Policy | Definition and Neutral Replacement Logic |
|---|---|:---:|---|---|---|---|---|---|
| **A0** (Reference) | Full system | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Active ($\\\\alpha = 0.3$) | Active rules | All components enabled simultaneously |
| **A1** | Single shard | 1 | Single shard | Reputation-weighted | Active (Stack) | Active ($\\\\alpha = 0.3$) | Active rules | Dynamic sharding disabled; all nodes placed in a single shard |
| **A2** | Random shard assignment | 6 | Seeded uniform random | Reputation-weighted | Active (Stack) | Active ($\\\\alpha = 0.3$) | Active rules | Reputation-aware assignment disabled; seeded uniform random node assignment |
| **A3** | Random leader election | 6 | Reputation-ranked round-robin | Uniform random | Active (Stack) | Active ($\\\\alpha = 0.3$) | Active rules | Reputation weighting disabled; leader selected uniformly at random within each shard |
| **A4** | No ML scoring | 6 | Seeded round-robin (tied rep) | Uniform random (tied rep) | Disabled (fixed 1.0) | Active ($\\\\alpha = 0.3$; inputs 1.0) | Active rules; no quarantine events (no reputation signal) | ML scoring disabled; reputations tie at 1.0; mitigation active as coded but no quarantine events occur without reputation signal |
| **A5** | No mitigation | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Active ($\\\\alpha = 0.3$) | Disabled (all ALLOW) | Quarantine and slashing disabled; all nodes remain in ALLOW tier |
| **A6** | NoEWMA (alpha = 1.0) | 6 | Reputation-ranked round-robin | Reputation-weighted | Active (Stack) | Disabled ($\\\\alpha = 1.0$) | Active rules | Exponential smoothing disabled; reputation equals raw ML score |
| **A8** | Baseline (No ML, No Mitigation) | 1 | Single shard | Uniform random | Disabled (fixed 1.0) | Disabled ($\\\\alpha = 1.0$) | Disabled (all ALLOW) | Single shard with ML scoring, mitigation, and reputation weighting disabled |

### 5.5.12.3 Security Layer Attribution
The security metric evaluated across configurations is the attack success rate, defined specifically as the percentage of measured epochs in which a malicious node is elected leader in at least one shard. This metric serves as an operational proxy for consensus vulnerability and is not identical to the thesis definition (influence on consensus outcome).

The attack success proxy reported here is the percentage of measured epochs in which a malicious node is elected leader in at least one shard, measured in a controlled in-process harness (30 epochs, 5 seeds); it is not directly comparable with the attack success rates of Section 5.5.5 (PoW 23.63 % ± 1.28 %, proposed 4.74 % ± 5.90 %), which remain the reported results.

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value: $P(\\text{{Malicious Leader}}) = 1 - (1 - f)^k$. For multi-shard configurations ($k = 6$ shards, $f = 0.20$, 10 malicious nodes out of 50), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\\%$. For single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\\%$.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
1. Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
2. Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
3. Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).

Under A3 ML scoring is active, so shard assignment sorts by reputation and spreads malicious nodes across shards, and leaders are drawn at random; under A4 all reputations tie at 1.0, shard rosters are formed from the shuffled order without reputation balancing, and leaders are drawn at random among the tied nodes (run_security_ablation.py:140-168).

Table 5.13 reports the empirical security outcomes, with Holm-Bonferroni step-down testing applied to control family-wise error rate ($m = 5$ for the multi-shard family: A4 with raw $p = 0.000037$, multiplier 5, Holm $p = 0.00018$; A3 with raw $p = 0.000038$, multiplier 4, Holm $p = 0.00018$; A2 with raw $p = 0.07048$, multiplier 3, Holm $p = 0.21145$; A6 with raw $p = 0.37390$, multiplier 2, Holm $p = 0.74780$; A5 zero-variance in all seeds, multiplier 1, Holm $p = 1.00000$; and $m = 1$ for single-shard A8 vs A1 with raw $p = 0.00926$, multiplier 1, Holm $p = 0.00926$).

### [Table abl_security]: Table 5.13: Security Ablation Results (Malicious Leader Selection Rate, $f=20\\%$)
| Config ID | Active Shards ($k$) | Attack Success Rate (%) [Mean ± SD] | 95% CI (%) | Malicious Leader Epochs (Mean) | Difference vs Ref (pp) | 95% CI of Difference | Paired $t$ | $p$-value (Holm) | Classification |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **A0** (Reference) | 6 | {sec_sum.loc['A0']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A0']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A0']['ci95_lo']:.2f}%, {sec_sum.loc['A0']['ci95_hi']:.2f}%] | {sec_sum.loc['A0']['mal_leader_epochs_mean']:.1f} | — | — | — | — | reference |
| **A1** | 1 | {sec_sum.loc['A1']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A1']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A1']['ci95_lo']:.2f}%, {sec_sum.loc['A1']['ci95_hi']:.2f}%] | {sec_sum.loc['A1']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A1']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A1']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A1']['diff_ci95_hi']:+.2f}%] | — | — | identical to the full system in every seed on this metric |
| **A2** | 6 | {sec_sum.loc['A2']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A2']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A2']['ci95_lo']:.2f}%, {sec_sum.loc['A2']['ci95_hi']:.2f}%] | {sec_sum.loc['A2']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A2']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A2']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A2']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A2']['paired_t'])} | {fmt_cell(sec_sum.loc['A2']['p_holm'], '{:.5f}')} | inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05; n = 5 seeds limits statistical power) |
| **A3** | 6 | {sec_sum.loc['A3']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A3']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A3']['ci95_lo']:.2f}%, {sec_sum.loc['A3']['ci95_hi']:.2f}%] | {sec_sum.loc['A3']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A3']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A3']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A3']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A3']['paired_t'])} | {fmt_cell(sec_sum.loc['A3']['p_holm'], '{:.5f}')} | measurable |
| **A4** | 6 | {sec_sum.loc['A4']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A4']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A4']['ci95_lo']:.2f}%, {sec_sum.loc['A4']['ci95_hi']:.2f}%] | {sec_sum.loc['A4']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A4']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A4']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A4']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A4']['paired_t'])} | {fmt_cell(sec_sum.loc['A4']['p_holm'], '{:.5f}')} | measurable |
| **A5** | 6 | {sec_sum.loc['A5']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A5']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A5']['ci95_lo']:.2f}%, {sec_sum.loc['A5']['ci95_hi']:.2f}%] | {sec_sum.loc['A5']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A5']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A5']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A5']['diff_ci95_hi']:+.2f}%] | — | — | identical to the full system in every seed on this metric |
| **A6** | 6 | {sec_sum.loc['A6']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A6']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A6']['ci95_lo']:.2f}%, {sec_sum.loc['A6']['ci95_hi']:.2f}%] | {sec_sum.loc['A6']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A6']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A6']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A6']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A6']['paired_t'])} | {fmt_cell(sec_sum.loc['A6']['p_holm'], '{:.5f}')} | no detectable effect at this sample size |
| **A8** | 1 | {sec_sum.loc['A8']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A8']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A8']['ci95_lo']:.2f}%, {sec_sum.loc['A8']['ci95_hi']:.2f}%] | {sec_sum.loc['A8']['mal_leader_epochs_mean']:.1f} | {sec_sum.loc['A8']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A8']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A8']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A8']['paired_t'])} | {fmt_cell(sec_sum.loc['A8']['p_holm'], '{:.5f}')} | measurable vs A1 |

Figure 5.14 presents the P1 attack success rates per configuration, and Figure 5.15 displays the Series P2 attack fraction sweep across f in {{0.00, 0.10, 0.30, 0.40, 0.50}} (evaluated over 3 independent seeds per level, 15 runs per configuration in total). For each adversarial fraction f, theoretical random expectation evaluates to 1 − (1 − f)^k.
At f = 0.00, theoretical random expectation evaluates to 0.00 % for k = 6; configuration A3 (k = 6) records 0.00 % ± 0.00 % (signed difference: 0.00 pp) and configuration A0 (k = 6) records 0.00 % ± 0.00 %. In the single-shard baseline family at f = 0.00, theoretical random expectation evaluates to 0.00 % for k = 1; configuration A8 (k = 1) records 0.00 % ± 0.00 % (signed difference: 0.00 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.10, theoretical random expectation evaluates to 46.86 % for k = 6; configuration A3 (k = 6) records 37.78 % ± 5.09 % (signed difference: -9.08 pp) and configuration A0 (k = 6) records 0.00 % ± 0.00 %. In the single-shard baseline family at f = 0.10, theoretical random expectation evaluates to 10.00 % for k = 1; configuration A8 (k = 1) records 7.78 % ± 5.09 % (signed difference: -2.22 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.30, theoretical random expectation evaluates to 88.24 % for k = 6; configuration A3 (k = 6) records 83.33 % ± 3.33 % (signed difference: -4.91 pp) and configuration A0 (k = 6) records 2.22 % ± 1.92 %. In the single-shard baseline family at f = 0.30, theoretical random expectation evaluates to 30.00 % for k = 1; configuration A8 (k = 1) records 32.22 % ± 5.09 % (signed difference: +2.22 pp) and configuration A1 (k = 1) records 1.11 % ± 1.92 %.
At f = 0.40, theoretical random expectation evaluates to 95.33 % for k = 6; configuration A3 (k = 6) records 91.11 % ± 1.92 % (signed difference: -4.22 pp) and configuration A0 (k = 6) records 3.33 % ± 0.00 %. In the single-shard baseline family at f = 0.40, theoretical random expectation evaluates to 40.00 % for k = 1; configuration A8 (k = 1) records 41.11 % ± 5.09 % (signed difference: +1.11 pp) and configuration A1 (k = 1) records 0.00 % ± 0.00 %.
At f = 0.50, theoretical random expectation evaluates to 98.44 % for k = 6; configuration A3 (k = 6) records 96.67 % ± 3.33 % (signed difference: -1.77 pp) and configuration A0 (k = 6) records 3.33 % ± 0.00 %. In the single-shard baseline family at f = 0.50, theoretical random expectation evaluates to 50.00 % for k = 1; configuration A8 (k = 1) records 53.33 % ± 3.33 % (signed difference: +3.33 pp) and configuration A1 (k = 1) records 1.11 % ± 1.92 %.

### 5.5.12.4 Mitigation and Participation Dynamics
Table 5.14 and Figure 5.16 report the node participation and penalty enforcement outcomes across the 30 measured epochs:
1. **Malicious participation share**: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes × 30 epochs = 300 malicious node-epochs per seed; 1,500 total across all 5 seeds). Sleeper agents count 3 nodes per seed (int(10 * 0.3) = 3 sleeper nodes). Before sleeper activation (activation epochs drawn per seed from {{3, 4, 5}}: epoch 5 in seed 42, 4 in seeds 43 and 44, 3 in seeds 45 and 46), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (mean 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80% ± 0.84%. If restricted to post-activation epochs, the malicious participation share is 2.02% ± 0.02%. For A4, A5, and A8, the malicious participation share is 100 % by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
2. **Honest penalty rate**: honest_penalty_rate was 0 % in all configurations across all seeds.
3. **Time to first penalty (quarantine or slash)**: Time-to-first-penalty (quarantine or slash) is determined by the EWMA update rule (alpha = 0.3) and the penalty threshold, so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, alpha = 1.0), time to first penalty (quarantine or slash) is 0.0 ± 0.0 epochs across all seeds (malicious sleeper nodes receive slashing penalties in the sleeper activation epoch, where the logged raw reputation value is 0.0000), representing a consistent difference of -2.0 epochs relative to A0 (2.0 ± 0.0 epochs, where sleeper nodes receive quarantine penalties after 2 epochs of smoothing with alpha = 0.3); paired t is undefined because differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 at n = 5 seeds. Because honest_penalty_rate was 0 % in all configurations, this harness cannot measure the stability benefit that EWMA smoothing is designed to provide.

### [Table abl_participation]: Table 5.14: Mitigation and Node Participation Dynamics
| Config ID | Description | Malicious Participation Share (%) [Mean ± SD] | 95% CI (%) | Difference vs Ref (pp) | $p$-value (Holm) | Honest Penalty Rate (%) | Time to First Penalty (Quarantine or Slash) [Epochs] | Classification |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **A0** (Reference) | Full system | {mit_df.loc['A0']['mal_participation_mean']:.2f}% ± {mit_df.loc['A0']['mal_participation_sd']:.2f}% | [{mit_df.loc['A0']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A0']['mal_participation_ci_hi']:.2f}%] | — | — | 0.00% | 2.0 ± 0.0 | reference |
| **A1** | Single shard | {mit_df.loc['A1']['mal_participation_mean']:.2f}% ± {mit_df.loc['A1']['mal_participation_sd']:.2f}% | [{mit_df.loc['A1']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A1']['mal_participation_ci_hi']:.2f}%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A2** | Random shard assignment | {mit_df.loc['A2']['mal_participation_mean']:.2f}% ± {mit_df.loc['A2']['mal_participation_sd']:.2f}% | [{mit_df.loc['A2']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A2']['mal_participation_ci_hi']:.2f}%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A3** | Random leader election | {mit_df.loc['A3']['mal_participation_mean']:.2f}% ± {mit_df.loc['A3']['mal_participation_sd']:.2f}% | [{mit_df.loc['A3']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A3']['mal_participation_ci_hi']:.2f}%] | 0.00 | — | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A4** | No ML scoring | {mit_df.loc['A4']['mal_participation_mean']:.2f}% ± {mit_df.loc['A4']['mal_participation_sd']:.2f}% | [{mit_df.loc['A4']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A4']['mal_participation_ci_hi']:.2f}%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A5** | No mitigation | {mit_df.loc['A5']['mal_participation_mean']:.2f}% ± {mit_df.loc['A5']['mal_participation_sd']:.2f}% | [{mit_df.loc['A5']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A5']['mal_participation_ci_hi']:.2f}%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A6** | No EWMA (alpha = 1.0) | {mit_df.loc['A6']['mal_participation_mean']:.2f}% ± {mit_df.loc['A6']['mal_participation_sd']:.2f}% | [{mit_df.loc['A6']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A6']['mal_participation_ci_hi']:.2f}%] | -2.00 | — | 0.00% | 0.0 ± 0.0 | consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 |
| **A8** | Baseline (No ML, No Mitigation) | {mit_df.loc['A8']['mal_participation_mean']:.2f}% ± {mit_df.loc['A8']['mal_participation_sd']:.2f}% | [{mit_df.loc['A8']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A8']['mal_participation_ci_hi']:.2f}%] | +97.20 | — | 0.00% | Censored | 100 % by construction: with ML scoring and mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |

### 5.5.12.5 Detection Layer Ablation
To evaluate the contribution of individual machine learning components within the anomaly detection pipeline, 5-fold cross-validation ablations were conducted on the 8,000 samples of the primary prototype dataset across its 13 behavioural features: accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency. A secondary evaluation on an adversarial hard benchmark of 4,500 samples was also performed. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix Section A, with summary comparisons shown in Figure 5.17 and Table 5.15. These 13 behavioural features are those of the implemented prototype and differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the detection ablation therefore compares model variants on the prototype's feature set and is not a re-evaluation of the reported pipeline.

### [Table abl_detection_summary]: Table 5.15: Detection Layer Cross-Validation Summary
| Detector Model | Primary F1 (%) [Mean ± SD] | Primary ROC-AUC | Hard F1 (%) [Mean ± SD] | Hard ROC-AUC |
|---|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 97.33 ± 0.56 | 0.9989 ± 0.0004 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.82 ± 0.21 | 1.0000 ± 0.0000 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.75 ± 0.25 | 0.9999 ± 0.0001 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.85 ± 0.16 | 0.9982 ± 0.0033 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

### 5.5.12.6 Measured Compute Overhead
Table 5.16 reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using `time.perf_counter()` around the real Python function executions (30 measured epochs per run, 5 seeds, 50 nodes). Values are reported to 4 significant digits with 95% confidence intervals. The total measured in-process compute time across all five subroutines averages {total_compute_ms:.4g} ms per epoch across the 50-node network. The "Share of Measured Compute" represents the exact component execution time divided by the sum of the five listed means ({total_compute_ms:.4g} ms).

### [Table abl_overhead]: Table 5.16: Measured Execution Time Overhead by Pipeline Stage
| Consensus Pipeline Stage | Mean Execution Time (ms) | 95% CI (ms) | Share of Measured Compute (%) |
|---|:---:|:---:|:---:|
| ML Scoring | {t_ml:.4g} | [{time_df.loc['ML Scoring', 'time_ci95_lo']:.4g}, {time_df.loc['ML Scoring', 'time_ci95_hi']:.4g}] | {pct_ml:.4g}% |
| Shard Assignment | {t_assign:.4g} | [{time_df.loc['Shard Assignment', 'time_ci95_lo']:.4g}, {time_df.loc['Shard Assignment', 'time_ci95_hi']:.4g}] | {pct_assign:.4g}% |
| Leader Election | {t_ldr:.4g} | [{time_df.loc['Leader Election', 'time_ci95_lo']:.4g}, {time_df.loc['Leader Election', 'time_ci95_hi']:.4g}] | {pct_ldr:.4g}% |
| Mitigation Evaluation | {t_mit:.4g} | [{time_df.loc['Mitigation Evaluation', 'time_ci95_lo']:.4g}, {time_df.loc['Mitigation Evaluation', 'time_ci95_hi']:.4g}] | {pct_mit:.4g}% |
| EWMA Smoothing | {t_ewma:.4g} | [{time_df.loc['EWMA Smoothing', 'time_ci95_lo']:.4g}, {time_df.loc['EWMA Smoothing', 'time_ci95_hi']:.4g}] | {pct_ewma:.4g}% |

Measured in-process wall-clock overhead in this harness (30 measured epochs per run, 5 seeds, 50 nodes); the reported ML overhead of approximately 10 to 35 ms per report batch (Section 5.5.3) remains the thesis result.
Shares are computed as component_mean / sum of the five listed means (sum = {total_compute_ms:.4g} ms): ML Scoring {pct_ml:.2f}%, Shard Assignment {pct_assign:.4f}%, Leader Election {pct_ldr:.4f}%, Mitigation Evaluation {pct_mit:.4f}%, EWMA Smoothing {pct_ewma:.4f}%.

### 5.5.12.7 Observational Decomposition of Canonical Table 5.9
Table 5.17 provides an observational, non-causal decomposition of headline Table 5.9, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark (illustrated in Figure 5.18).

### [Table abl_canonical_decomp]: Table 5.17: Observational Scaling Decomposition (Derived from Table 5.9)
| Network Size ($N$) | Shards ($k$) | Proposed TPS | PoW TPS | Proposed TPS / Shard | Proposed-to-PoW TPS Ratio | Latency reduction (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
{decomp_table_md}

Node count and shard count rise together (shards is a step function of nodes), so this table cannot separate the effect of shards from the effect of network size; PoW, RepChain and ICN-Rep are different protocols, so differences against them are differences between complete systems; the observation is descriptive and not an attribution.

### 5.5.12.8 Dynamic Difficulty Adjustment and Adaptive Mechanisms
Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline. The proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to difficulty adjustment, and the ablation does not include it.

### 5.5.12.9 Interpretation and Scope
Under the controlled ablation configuration (Table 5.12), removing reputation-weighted leader election (A3) or ML scoring (A4) produced the primary increases in the attack success proxy (+71.33 and +77.33 percentage points respectively, Holm p = 0.00018 from CSV). Disabling reputation-ranked shard assignment (A2) was inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05, n = 5 seeds limits power). Disabling mitigation (A5) yielded no difference (0.00 pp across all seeds), and disabling EWMA smoothing (A6) yielded no detectable effect at this sample size (+0.67 pp, Holm p = 0.74780 >= 0.05). In the single-shard baseline family, A8 vs A1 showed the combined effect of removing ML scoring, reputation leader election, mitigation and EWMA smoothing in a single shard (+16.00 pp, Holm p = 0.00926). In the detection layer, Random Forest alone and the stacked ensemble showed no statistically significant difference under cross-validation (95% CI [-0.043 pp, +0.091 pp] spans zero).

These effects describe the tested simulated network (50 nodes, 5 seeds, 30 epochs, synthetic adversary) and are not extrapolated.

Throughput and latency improvements reported in Sections 5.5.1 to 5.5.8 are attributed to the integrated framework under the tested settings (Table 5.7); component-wise throughput or latency percentages are not claimed.

A zero or identical difference on the leader-election proxy (for example for A1 and A5) means that no difference was observed on this metric in these runs; it does not establish that the component has no benefit under other metrics, workloads or attack strategies.

In the detection ablation the stacked ensemble was not statistically distinguishable from Random Forest alone on either generated dataset (the 95 % confidence interval of the paired F1 difference spans zero); the ablation therefore does not show that stacking improves detection. The stacked ensemble is the pipeline reported in Table 5.8 and is retained as the design of that pipeline.
"""

    tex_5_12 = f"""\\subsection{{Controlled Ablation: Component-Level Attribution}}
\\label{{sec:ch5_ablation}}

\\subsubsection{{Motivation and Analytical Scope}}
The comparative results of Sections 5.5.1 to 5.5.8 were obtained with all components of the proposed framework active simultaneously. They therefore characterise the integrated framework under the tested settings and do not, by themselves, assign a numerical share of the throughput or latency to any individual component. Such attribution requires controlled ablation experiments in which one component is disabled at a time while the dataset, workload, random seeds, network size and all other parameters are held constant. This section reports such experiments for the security and detection layers of the framework. Outside this ablation configuration, no component-wise percentage is claimed in this thesis.

A controlled ablation of throughput and consensus latency is not reported. The available experimental harness measures algorithm-level behaviour in a simulated environment and does not measure committed transactions per second under live blockchain commit and real cross-shard network coordination; component-wise throughput or latency percentages obtained from it would not be measurements of the system evaluated in Section 5.5.1 and are therefore not claimed. Accordingly, the throughput and latency improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7), and a controlled throughput and latency ablation on a deployed multi-node testbed is identified as future work.

The contribution of sharding itself to throughput, latency or security is not measured in this study: configuration A1 is a single-shard variant used only within the single-shard comparison family, and no security effect of sharding is claimed.

\\subsubsection{{Experimental Design and Neutral Replacement Logic}}
The controlled ablation was executed using the in-process \\texttt{{SecurityAblationHarness}} simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20\\% malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from $\\{{3, 4, 5\\}}$ (epochs 5, 4, 4, 3, 3 for seeds 42, 43, 44, 45, 46). Sleeper agents count 3 nodes per seed (\\texttt{{int(10 * 0.3)}} = 3 sleeper nodes). Telemetry features are generated by the prototype's simulator (\\texttt{{generate\\_dataset()}}).

Table~\\ref{{tab:abl_design}} specifies the eight evaluated configurations using the Phase 1 architectural definitions derived directly from the execution switches of \\texttt{{run\\_security\\_ablation.py}}.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.12: Controlled Ablation Configuration Definitions}}
\\label{{tab:abl_design}}
\\begin{{tabular}}{{llcp{{7.5cm}}}}
\\toprule
\\textbf{{Config ID}} & \\textbf{{Architecture Component}} & \\textbf{{Shards ($k$)}} & \\textbf{{Definition and Neutral Replacement Logic}} \\\\
\\midrule
\\textbf{{A0}} (Reference) & Full system & 6 & All components enabled simultaneously \\\\
\\textbf{{A1}} & Single shard & 1 & Dynamic sharding disabled; all nodes placed in a single shard \\\\
\\textbf{{A2}} & Random shard assignment & 6 & Reputation-aware assignment disabled; seeded uniform random node assignment \\\\
\\textbf{{A3}} & Random leader election & 6 & Reputation weighting disabled; leader selected uniformly at random within each shard \\\\
\\textbf{{A4}} & No ML scoring & 6 & ML scoring disabled; reputations tie at initial value (1.0); mitigation active as coded but no quarantine events occur without reputation signal \\\\
\\textbf{{A5}} & No mitigation & 6 & Quarantine and slashing disabled; all nodes remain in ALLOW tier \\\\
\\textbf{{A6}} & NoEWMA (alpha = 1.0) & 6 & Exponential smoothing disabled; reputation equals raw ML score \\\\
\\textbf{{A8}} & Baseline (No ML, No Mitigation) & 1 & Single shard with ML scoring, mitigation, and reputation weighting disabled \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsubsection{{Security Layer Attribution}}
The security metric evaluated across configurations is the attack success rate, defined specifically as the percentage of measured epochs in which a malicious node is elected leader in at least one shard. This metric serves as an operational proxy for consensus vulnerability and is not identical to the thesis definition (influence on consensus outcome).

The attack success proxy reported here is the percentage of measured epochs in which a malicious node is elected leader in at least one shard, measured in a controlled in-process harness (30 epochs, 5 seeds); it is not directly comparable with the attack success rates of Section~5.5.5 (PoW 23.63\\% $\\pm$ 1.28\\%, proposed 4.74\\% $\\pm$ 5.90\\%), which remain the reported results.

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value:
$$P(\\text{{Malicious Leader}}) = 1 - (1 - f)^k$$
For multi-shard configurations ($k = 6$ shards, $f = 0.20$, 10 malicious nodes out of 50), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\\%$. For single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\\%$.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
\\begin{{enumerate}}
\\item Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
\\item Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
\\item Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).
\\end{{enumerate}}

Under A3 ML scoring is active, so shard assignment sorts by reputation and spreads malicious nodes across shards, and leaders are drawn at random; under A4 all reputations tie at 1.0, shard rosters are formed from the shuffled order without reputation balancing, and leaders are drawn at random among the tied nodes (run\\_security\\_ablation.py:140-168).

Table~\\ref{{tab:abl_security}} reports the empirical security outcomes, with Holm-Bonferroni step-down testing applied to control family-wise error rate ($m = 5$ for multi-shard family: A4 raw $p = 0.000037$, multiplier 5, Holm $p = 0.00018$; A3 raw $p = 0.000038$, multiplier 4, Holm $p = 0.00018$; A2 raw $p = 0.07048$, multiplier 3, Holm $p = 0.21145$; A6 raw $p = 0.37390$, multiplier 2, Holm $p = 0.74780$; A5 zero-variance in all seeds, multiplier 1, Holm $p = 1.00000$; and $m = 1$ for single-shard A8 vs A1 with raw $p = 0.00926$, multiplier 1, Holm $p = 0.00926$).

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.13: Security Ablation Results (Malicious Leader Selection Rate, $f=20\\%$)}}
\\label{{tab:abl_security}}
\\begin{{tabular}}{{lcccccccp{{3.5cm}}}}
\\toprule
\\textbf{{Config ID}} & \\textbf{{$k$}} & \\textbf{{Attack Success (\\%)}} & \\textbf{{95\\% CI}} & \\textbf{{Epochs}} & \\textbf{{Diff (pp)}} & \\textbf{{Paired $t$}} & \\textbf{{$p$ (Holm)}} & \\textbf{{Classification}} \\\\
\\midrule
\\textbf{{A0}} & 6 & {sec_sum.loc['A0']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A0']['sd_attack_pct']:.2f} & [{sec_sum.loc['A0']['ci95_lo']:.2f}, {sec_sum.loc['A0']['ci95_hi']:.2f}] & {sec_sum.loc['A0']['mal_leader_epochs_mean']:.1f} & — & — & — & reference \\\\
\\textbf{{A1}} & 1 & {sec_sum.loc['A1']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A1']['sd_attack_pct']:.2f} & [{sec_sum.loc['A1']['ci95_lo']:.2f}, {sec_sum.loc['A1']['ci95_hi']:.2f}] & {sec_sum.loc['A1']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A1']['diff_vs_a0']:+.2f} & — & — & identical to full system in every seed \\\\
\\textbf{{A2}} & 6 & {sec_sum.loc['A2']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A2']['sd_attack_pct']:.2f} & [{sec_sum.loc['A2']['ci95_lo']:.2f}, {sec_sum.loc['A2']['ci95_hi']:.2f}] & {sec_sum.loc['A2']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A2']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A2']['paired_t'])} & {fmt_cell(sec_sum.loc['A2']['p_holm'], '{:.5f}')} & inconclusive ($|d_z| = 1.095$, $p \\ge 0.05$) \\\\
\\textbf{{A3}} & 6 & {sec_sum.loc['A3']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A3']['sd_attack_pct']:.2f} & [{sec_sum.loc['A3']['ci95_lo']:.2f}, {sec_sum.loc['A3']['ci95_hi']:.2f}] & {sec_sum.loc['A3']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A3']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A3']['paired_t'])} & {fmt_cell(sec_sum.loc['A3']['p_holm'], '{:.5f}')} & measurable \\\\
\\textbf{{A4}} & 6 & {sec_sum.loc['A4']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A4']['sd_attack_pct']:.2f} & [{sec_sum.loc['A4']['ci95_lo']:.2f}, {sec_sum.loc['A4']['ci95_hi']:.2f}] & {sec_sum.loc['A4']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A4']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A4']['paired_t'])} & {fmt_cell(sec_sum.loc['A4']['p_holm'], '{:.5f}')} & measurable \\\\
\\textbf{{A5}} & 6 & {sec_sum.loc['A5']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A5']['sd_attack_pct']:.2f} & [{sec_sum.loc['A5']['ci95_lo']:.2f}, {sec_sum.loc['A5']['ci95_hi']:.2f}] & {sec_sum.loc['A5']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A5']['diff_vs_a0']:+.2f} & — & — & identical to full system in every seed \\\\
\\textbf{{A6}} & 6 & {sec_sum.loc['A6']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A6']['sd_attack_pct']:.2f} & [{sec_sum.loc['A6']['ci95_lo']:.2f}, {sec_sum.loc['A6']['ci95_hi']:.2f}] & {sec_sum.loc['A6']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A6']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A6']['paired_t'])} & {fmt_cell(sec_sum.loc['A6']['p_holm'], '{:.5f}')} & no detectable effect at this sample size \\\\
\\textbf{{A8}} & 1 & {sec_sum.loc['A8']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A8']['sd_attack_pct']:.2f} & [{sec_sum.loc['A8']['ci95_lo']:.2f}, {sec_sum.loc['A8']['ci95_hi']:.2f}] & {sec_sum.loc['A8']['mal_leader_epochs_mean']:.1f} & {sec_sum.loc['A8']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A8']['paired_t'])} & {fmt_cell(sec_sum.loc['A8']['p_holm'], '{:.5f}')} & measurable vs A1 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Figure~\\ref{{fig:5_14}} presents the P1 attack success rates per configuration, and Figure~\\ref{{fig:5_15}} displays the Series P2 attack fraction sweep across $f \\in \\{{0.00, 0.10, 0.30, 0.40, 0.50\\}}$ (evaluated over 3 independent seeds per level, 15 runs per configuration in total). For each adversarial fraction $f$, theoretical random expectation evaluates to $1 - (1 - f)^k$.
At $f = 0.00$, theoretical random expectation evaluates to 0.00\\% for $k = 6$; configuration A3 ($k = 6$) records 0.00\\% $\\pm$ 0.00\\% (signed difference: 0.00~pp) and configuration A0 ($k = 6$) records 0.00\\% $\\pm$ 0.00\\%. In the single-shard baseline family at $f = 0.00$, theoretical random expectation evaluates to 0.00\\% for $k = 1$; configuration A8 ($k = 1$) records 0.00\\% $\\pm$ 0.00\\% (signed difference: 0.00~pp) and configuration A1 ($k = 1$) records 0.00\\% $\\pm$ 0.00\\%.
At $f = 0.10$, theoretical random expectation evaluates to 46.86\\% for $k = 6$; configuration A3 ($k = 6$) records 37.78\\% $\\pm$ 5.09\\% (signed difference: -9.08~pp) and configuration A0 ($k = 6$) records 0.00\\% $\\pm$ 0.00\\%. In the single-shard baseline family at $f = 0.10$, theoretical random expectation evaluates to 10.00\\% for $k = 1$; configuration A8 ($k = 1$) records 7.78\\% $\\pm$ 5.09\\% (signed difference: -2.22~pp) and configuration A1 ($k = 1$) records 0.00\\% $\\pm$ 0.00\\%.
At $f = 0.30$, theoretical random expectation evaluates to 88.24\\% for $k = 6$; configuration A3 ($k = 6$) records 83.33\\% $\\pm$ 3.33\\% (signed difference: -4.91~pp) and configuration A0 ($k = 6$) records 2.22\\% $\\pm$ 1.92\\%. In the single-shard baseline family at $f = 0.30$, theoretical random expectation evaluates to 30.00\\% for $k = 1$; configuration A8 ($k = 1$) records 32.22\\% $\\pm$ 5.09\\% (signed difference: +2.22~pp) and configuration A1 ($k = 1$) records 1.11\\% $\\pm$ 1.92\\%.
At $f = 0.40$, theoretical random expectation evaluates to 95.33\\% for $k = 6$; configuration A3 ($k = 6$) records 91.11\\% $\\pm$ 1.92\\% (signed difference: -4.22~pp) and configuration A0 ($k = 6$) records 3.33\\% $\\pm$ 0.00\\%. In the single-shard baseline family at $f = 0.40$, theoretical random expectation evaluates to 40.00\\% for $k = 1$; configuration A8 ($k = 1$) records 41.11\\% $\\pm$ 5.09\\% (signed difference: +1.11~pp) and configuration A1 ($k = 1$) records 0.00\\% $\\pm$ 0.00\\%.
At $f = 0.50$, theoretical random expectation evaluates to 98.44\\% for $k = 6$; configuration A3 ($k = 6$) records 96.67\\% $\\pm$ 3.33\\% (signed difference: -1.77~pp) and configuration A0 ($k = 6$) records 3.33\\% $\\pm$ 0.00\\%. In the single-shard baseline family at $f = 0.50$, theoretical random expectation evaluates to 50.00\\% for $k = 1$; configuration A8 ($k = 1$) records 53.33\\% $\\pm$ 3.33\\% (signed difference: +3.33~pp) and configuration A1 ($k = 1$) records 1.11\\% $\\pm$ 1.92\\%.

\\subsubsection{{Mitigation and Participation Dynamics}}
Table~\\ref{{tab:abl_participation}} and Figure~\\ref{{fig:5_16}} report the node participation and penalty enforcement outcomes across the 30 measured epochs:
\\begin{{enumerate}}
\\item \\textbf{{Malicious participation share}}: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes $\\times$ 30 epochs = 300 malicious node-epochs per seed; 1,500 total across all 5 seeds). Sleeper agents count 3 nodes per seed (\\texttt{{int(10 * 0.3)}} = 3 sleeper nodes). Before sleeper activation (activation epochs drawn per seed from $\\{{3, 4, 5\\}}$: epoch 5 in seed 42, 4 in seeds 43 and 44, 3 in seeds 45 and 46), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (mean 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80\\% $\\pm$ 0.84\\%. If restricted to post-activation epochs, the malicious participation share is 2.02\\% $\\pm$ 0.02\\%. For A4, A5, and A8, the malicious participation share is 100\\% by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
\\item \\textbf{{Honest penalty rate}}: honest\\_penalty\\_rate was 0\\% in all configurations across all seeds.
\\item \\textbf{{Time to first penalty (quarantine or slash)}}: Time-to-first-penalty (quarantine or slash) is determined by the EWMA update rule (alpha = 0.3) and the penalty threshold, so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, alpha = 1.0), time to first penalty (quarantine or slash) is 0.0 $\\pm$ 0.0 epochs across all seeds (malicious sleeper nodes receive slashing penalties in the sleeper activation epoch, where the logged raw reputation value is 0.0000), representing a consistent difference of -2.0 epochs relative to A0 (2.0 $\\pm$ 0.0 epochs, where sleeper nodes receive quarantine penalties after 2 epochs of smoothing with alpha = 0.3); paired t is undefined because differences have zero variance; sign test p = 0.0625, which cannot reach 0.05 at n = 5 seeds. Because honest\\_penalty\\_rate was 0\\% in all configurations, this harness cannot measure the stability benefit that EWMA smoothing is designed to provide.
\\end{{enumerate}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.14: Mitigation and Node Participation Dynamics}}
\\label{{tab:abl_participation}}
\\begin{{tabular}}{{lcccccp{{4cm}}}}
\\toprule
\\textbf{{Config ID}} & \\textbf{{Participation (\\%)}} & \\textbf{{95\\% CI}} & \\textbf{{Diff (pp)}} & \\textbf{{Honest Pen (\\%)}} & \\textbf{{Penalty Epoch}} & \\textbf{{Classification}} \\\\
\\midrule
\\textbf{{A0}} & {mit_df.loc['A0']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A0']['mal_participation_sd']:.2f} & [{mit_df.loc['A0']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A0']['mal_participation_ci_hi']:.2f}] & — & 0.00 & 2.0 $\\pm$ 0.0 & reference \\\\
\\textbf{{A1}} & {mit_df.loc['A1']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A1']['mal_participation_sd']:.2f} & [{mit_df.loc['A1']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A1']['mal_participation_ci_hi']:.2f}] & 0.00 & 0.00 & 2.0 $\\pm$ 0.0 & identical to full system in every seed \\\\
\\textbf{{A2}} & {mit_df.loc['A2']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A2']['mal_participation_sd']:.2f} & [{mit_df.loc['A2']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A2']['mal_participation_ci_hi']:.2f}] & 0.00 & 0.00 & 2.0 $\\pm$ 0.0 & identical to full system in every seed \\\\
\\textbf{{A3}} & {mit_df.loc['A3']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A3']['mal_participation_sd']:.2f} & [{mit_df.loc['A3']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A3']['mal_participation_ci_hi']:.2f}] & 0.00 & 0.00 & 2.0 $\\pm$ 0.0 & identical to full system in every seed \\\\
\\textbf{{A4}} & {mit_df.loc['A4']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A4']['mal_participation_sd']:.2f} & [{mit_df.loc['A4']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A4']['mal_participation_ci_hi']:.2f}] & +97.20 & 0.00 & Censored & 100\\% by construction \\\\
\\textbf{{A5}} & {mit_df.loc['A5']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A5']['mal_participation_sd']:.2f} & [{mit_df.loc['A5']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A5']['mal_participation_ci_hi']:.2f}] & +97.20 & 0.00 & Censored & 100\\% by construction \\\\
\\textbf{{A6}} & {mit_df.loc['A6']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A6']['mal_participation_sd']:.2f} & [{mit_df.loc['A6']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A6']['mal_participation_ci_hi']:.2f}] & -2.00 & 0.00 & 0.0 $\\pm$ 0.0 & consistent diff -2.00 pp ($p = 0.0625$) \\\\
\\textbf{{A8}} & {mit_df.loc['A8']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A8']['mal_participation_sd']:.2f} & [{mit_df.loc['A8']['mal_participation_ci_lo']:.2f}, {mit_df.loc['A8']['mal_participation_ci_hi']:.2f}] & +97.20 & 0.00 & Censored & 100\\% by construction \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsubsection{{Detection Layer Ablation}}
To evaluate the contribution of individual machine learning components within the anomaly detection pipeline, 5-fold cross-validation ablations were conducted on the 8,000 samples of the primary prototype dataset across its 13 behavioural features: accuracy, false\\_positive\\_rate, false\\_negative\\_rate, avg\\_rt\\_error, max\\_rt\\_error, peer\\_agreement\\_rate, historical\\_accuracy, accuracy\\_std\\_dev, report\\_consistency, sudden\\_change\\_score, ssl\\_accuracy, uptime\\_deviation, rt\\_consistency. A secondary evaluation on an adversarial hard benchmark of 4,500 samples was also performed. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix~\\ref{{sec:appendix_detection_ablation}}, with summary comparisons shown in Figure~\\ref{{fig:5_17}} and Table~\\ref{{tab:abl_detection_summary}}. These 13 behavioural features are those of the implemented prototype and differ from the eight RIPE-derived features of Section~5.2.1.4 used for Table~5.8; the detection ablation therefore compares model variants on the prototype's feature set and is not a re-evaluation of the reported pipeline.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.15: Detection Layer Cross-Validation Summary}}
\\label{{tab:abl_detection_summary}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Detector Model}} & \\textbf{{Primary F1 (\\%)}} & \\textbf{{Primary ROC-AUC}} & \\textbf{{Hard F1 (\\%)}} & \\textbf{{Hard ROC-AUC}} \\\\
\\midrule
Isolation Forest (IF alone) & 97.33 $\\pm$ 0.56 & 0.9989 $\\pm$ 0.0004 & 70.78 $\\pm$ 1.28 & 0.9810 $\\pm$ 0.0037 \\\\
Random Forest (RF alone) & 99.82 $\\pm$ 0.21 & 1.0000 $\\pm$ 0.0000 & 98.76 $\\pm$ 0.44 & 0.9989 $\\pm$ 0.0009 \\\\
RF + IF (Simple Average) & 99.75 $\\pm$ 0.25 & 0.9999 $\\pm$ 0.0001 & 98.48 $\\pm$ 0.55 & 0.9986 $\\pm$ 0.0011 \\\\
Stacked Ensemble (Full) & 99.85 $\\pm$ 0.16 & 0.9982 $\\pm$ 0.0033 & 98.83 $\\pm$ 0.33 & 0.9974 $\\pm$ 0.0022 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsubsection{{Measured Compute Overhead}}
Table~\\ref{{tab:abl_overhead}} reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using \\texttt{{time.perf\\_counter()}} around the real Python function executions (30 measured epochs per run, 5 seeds, 50 nodes). Values are reported to 4 significant digits with 95\\% confidence intervals. The total measured in-process compute time across all five subroutines averages {total_compute_ms:.4g} ms per epoch across the 50-node network. The "Share of Measured Compute" represents the exact component execution time divided by the sum of the five listed means ({total_compute_ms:.4g} ms).

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.16: Measured Execution Time Overhead by Pipeline Stage}}
\\label{{tab:abl_overhead}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Consensus Pipeline Stage}} & \\textbf{{Mean Time (ms)}} & \\textbf{{95\\% CI (ms)}} & \\textbf{{Share of Measured Compute (\\%)}} \\\\
\\midrule
ML Scoring & {t_ml:.4g} & [{time_df.loc['ML Scoring', 'time_ci95_lo']:.4g}, {time_df.loc['ML Scoring', 'time_ci95_hi']:.4g}] & {pct_ml:.4g}\\% \\\\
Shard Assignment & {t_assign:.4g} & [{time_df.loc['Shard Assignment', 'time_ci95_lo']:.4g}, {time_df.loc['Shard Assignment', 'time_ci95_hi']:.4g}] & {pct_assign:.4g}\\% \\\\
Leader Election & {t_ldr:.4g} & [{time_df.loc['Leader Election', 'time_ci95_lo']:.4g}, {time_df.loc['Leader Election', 'time_ci95_hi']:.4g}] & {pct_ldr:.4g}\\% \\\\
Mitigation Evaluation & {t_mit:.4g} & [{time_df.loc['Mitigation Evaluation', 'time_ci95_lo']:.4g}, {time_df.loc['Mitigation Evaluation', 'time_ci95_hi']:.4g}] & {pct_mit:.4g}\\% \\\\
EWMA Smoothing & {t_ewma:.4g} & [{time_df.loc['EWMA Smoothing', 'time_ci95_lo']:.4g}, {time_df.loc['EWMA Smoothing', 'time_ci95_hi']:.4g}] & {pct_ewma:.4g}\\% \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Measured in-process wall-clock overhead in this harness (30 measured epochs per run, 5 seeds, 50 nodes); the reported ML overhead of approximately 10 to 35 ms per report batch (Section~5.5.3) remains the thesis result.
Shares are computed as component_mean / sum of the five listed means (sum = {total_compute_ms:.4g} ms): ML Scoring {pct_ml:.2f}\\%, Shard Assignment {pct_assign:.4f}\\%, Leader Election {pct_ldr:.4f}\\%, Mitigation Evaluation {pct_mit:.4f}\\%, EWMA Smoothing {pct_ewma:.4f}\\%.

\\subsubsection{{Observational Decomposition of Canonical Table 5.9}}
Table~\\ref{{tab:abl_canonical_decomp}} provides an observational, non-causal decomposition of headline Table~\\ref{{tab:5_9}}, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark (illustrated in Figure~\\ref{{fig:5_18}}).

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Table 5.17: Observational Scaling Decomposition (Derived from Table 5.9)}}
\\label{{tab:abl_canonical_decomp}}
\\begin{{tabular}}{{ccccccc}}
\\toprule
\\textbf{{Nodes}} & \\textbf{{Shards}} & \\textbf{{Proposed TPS}} & \\textbf{{PoW TPS}} & \\textbf{{Proposed TPS / Shard}} & \\textbf{{Proposed / PoW Ratio}} & \\textbf{{Latency reduction (\\%)}} \\\\
\\midrule
{decomp_table_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Node count and shard count rise together (shards is a step function of nodes), so this table cannot separate the effect of shards from the effect of network size; PoW, RepChain and ICN-Rep are different protocols, so differences against them are differences between complete systems; the observation is descriptive and not an attribution.

\\subsubsection{{Dynamic Difficulty Adjustment and Adaptive Mechanisms}}
Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline. The proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to difficulty adjustment, and the ablation does not include it.

\\subsubsection{{Interpretation and Scope}}
Under the controlled ablation configuration (Table~\\ref{{tab:abl_design}}), removing reputation-weighted leader election (A3) or ML scoring (A4) produced the primary increases in the attack success proxy (+71.33 and +77.33 percentage points respectively, Holm $p = 0.00018$ from CSV). Disabling reputation-ranked shard assignment (A2) was inconclusive ($|d_z| = 1.095$, Holm $p = 0.21145 \\ge 0.05$, $n = 5$ seeds limits power). Disabling mitigation (A5) yielded no difference (0.00 pp across all seeds), and disabling EWMA smoothing (A6) yielded no detectable effect at this sample size (+0.67 pp, Holm $p = 0.74780 \\ge 0.05$). In the single-shard baseline family, A8 vs A1 showed the combined effect of removing ML scoring, reputation leader election, mitigation and EWMA smoothing in a single shard (+16.00 pp, Holm $p = 0.00926$). In the detection layer, Random Forest alone and the stacked ensemble showed no statistically significant difference under cross-validation (95\\% CI [-0.043~pp, +0.091~pp] spans zero).

These effects describe the tested simulated network (50 nodes, 5 seeds, 30 epochs, synthetic adversary) and are not extrapolated.

Throughput and latency improvements reported in Sections~5.5.1 to~5.5.8 are attributed to the integrated framework under the tested settings (Table~\\ref{{tab:5_7}}); component-wise throughput or latency percentages are not claimed.

A zero or identical difference on the leader-election proxy (for example for A1 and A5) means that no difference was observed on this metric in these runs; it does not establish that the component has no benefit under other metrics, workloads or attack strategies.

In the detection ablation the stacked ensemble was not statistically distinguishable from Random Forest alone on either generated dataset (the 95\\% confidence interval of the paired F1 difference spans zero); the ablation therefore does not show that stacking improves detection. The stacked ensemble is the pipeline reported in Table~5.8 and is retained as the design of that pipeline.
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.5.12_ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_5_12)
    with open(os.path.join(TEXT_DIR, "ch5_5.5.12_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_5_12)

    print("All text files successfully rendered from data CSVs.")

if __name__ == "__main__":
    render_all()
