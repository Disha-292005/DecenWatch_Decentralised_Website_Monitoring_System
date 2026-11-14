# Reviewer Revision Package: Thesis Amendment Guide & Index

This package contains all insert-ready thesis amendments, empirical data, statistical analyses, and point-by-point reviewer responses prepared to address Reviewer Comments 1 and 2 for Chapters 4 and 5 of the PhD thesis.

All additions preserve the canonical reported results of the thesis (Tables 4.4, 5.8, 5.9, etc.) without modification, providing new controlled ablation evidence and methodological clarifications.

---

## Deliverable Tree

```
revision_package/
  README.md                      Index and exact insertion anchors for thesis text
  00_discovery.md                Codebase component audit and architectural discovery
  01_ablation_design.md          Experimental design protocol for controlled ablation
  RESPONSE_TO_REVIEWERS.md       Point-by-point response and compliance matrix
  AUTHOR_NOTES.md                Confidential author notes (provenance, claim audit, inconsistencies)
  REPRODUCE.md                   Exact reproduction commands, environment specs, and seeds
  VERIFICATION.md                Verification protocol and test output logs (Checks V1–V9)
  src/
    ablation_flags.md            Ablation switch specification and environment variable hooks
    run_security_ablation.py     Hardened security ablation harness (30 measured epochs, seeded RNG)
    analyze_security.py          Statistical analysis (paired t-tests, Holm p, Cohen's dz, timing)
    analyze_detection.py         Detection ablation paired differences and 95% CIs
    run_detection_ablation.py    5-fold CV anomaly detection ablation script (Series D)
    canonical_decomposition.py   Non-causal decomposition of canonical Table 5.9
    make_figures.py              Matplotlib generation script for active thesis figures (PNG + PDF)
    render_text.py               Programmatic template rendering script for insert-ready text
    verify_numbers.py            Numerical traceability and compliance verification tool
    run_ablation.py              Historical simulation script (analytical cycle model)
    analyze.py                   Historical statistical analysis script
  data/
    README.md                    Data provenance notice and column usage constraints
    canonical.json               Canonical thesis numbers registry (untouchable)
    canonical_table_5_9.csv      Canonical Table 5.9 raw data
    canonical_decomposition.csv  Observational decomposition metrics for Table 5.9
    security_ablation_runs.csv   Hardened security ablation runs (160 runs: Series P1 and P2)
    security_ablation_summary.csv Statistical summary of security configurations (mean, SD, 95% CIs)
    mitigation_metrics_summary.csv Summary of participation share, honest penalty rate, and sleeper latency
    detection_paired_differences.csv Paired per-fold detection differences (Stacked minus models) with 95% CIs
    component_timing_summary.csv In-process wall-clock compute overhead (time.perf_counter)
    detection_ablation.csv       Cross-validation results for anomaly detectors (Series D)
    ablation_runs.csv            Historical runs (contains analytical cycle model outputs; do not cite)
  figures/
    F_A5_attack_sweep            Attack success rate across malicious fractions 0–50% (PNG + PDF)
    F_A6_detection_ablation      Detection-layer F1 and ROC-AUC offline ablation (PNG + PDF)
    F_A9_malicious_participation Malicious participation share (%) across configurations (PNG + PDF)
  retired/
    F_A1_throughput_pct_of_full  Analytical throughput figure (PNG + PDF) — RETIRED
    F_A2_latency_pct_of_full     Analytical latency figure (PNG + PDF) — RETIRED
    F_A3_tornado_contribution    Analytical tornado figure (PNG + PDF) — RETIRED
    F_A4_ladder                  Analytical ladder figure (PNG + PDF) — RETIRED
    F_A7_latency_stages          Analytical stage latency figure (PNG + PDF) — RETIRED
    F_A8_scale_sweep             Analytical scale sweep figure (PNG + PDF) — RETIRED
    T-C1_ablation_summary.csv    Analytical summary table (T-C1) — RETIRED
  text/
    captions.md                  Formal figure and table captions
    ch5_5.2.1.5_ripe_suitability Insert-ready Section 5.2.1.5 (.md and .tex)
    ch5_5.5.11_metric_interpretation Insert-ready Section 5.5.11 (.md and .tex)
    ch5_5.5.12_ablation          Insert-ready Section 5.5.12 (.md and .tex)
    ch5_scope_notes              Scope and attribution amendments for Ch. 5 (.md and .tex)
    ch4_4.4.5_scope_and_ablation Insert-ready Section 4.4.5 for Ch. 4 (.md and .tex)
```

---

## Exact Insertion Anchors in Thesis Chapters

Every text snippet in `text/` is provided in paired GitHub-flavored Markdown (`.md`) and standard LaTeX (`.tex`) format. Use the exact anchors below for document insertion:

### 1. Section 5.2.1 (Forward Reference)
- **File**: `text/ch5_5.2.1.5_ripe_suitability.md` / `ch5_5.2.1.5_ripe_suitability.tex`
- **Location**: Chapter 5, Section 5.2.1 ("Dataset Overview"), end of the first paragraph.
- **Anchor Sentence**: The final sentence of paragraph 1 in Section 5.2.1.
- **Text to Append**:
  > *"The suitability of this dataset for validating the proposed framework is discussed in Section 5.2.1.5."*

### 2. New Section 5.2.1.5 ("Suitability of RIPE Atlas for Validating the Framework")
- **File**: `text/ch5_5.2.1.5_ripe_suitability.md` / `ch5_5.2.1.5_ripe_suitability.tex`
- **Location**: Chapter 5, immediately after Section 5.2.1.4 and immediately before Section 5.2.2 ("Adversarial Threat Injection").
- **Content**: 5 validation properties (P1–P5), Table 5.6 mapping requirements to RIPE Atlas, ping/HTTP complementarity analysis, and honest vs. injected adversarial scope clarifications. States only what the thesis text itself states about the dataset (no claims of raw RIPE telemetry in the ablation codebase).

### 3. New Section 5.5.11 ("What the Reported Metrics Demonstrate")
- **File**: `text/ch5_5.5.11_metric_interpretation.md` / `ch5_5.5.11_metric_interpretation.tex`
- **Location**: Chapter 5, immediately after Section 5.5.10 and immediately before new Section 5.5.12.
- **Content**: Disentanglement of detection-layer metrics (F1, AUC) from system-layer metrics (TPS, latency), verbatim opening paragraph, and Table 5.7 (metric taxonomy and scope of support).

### 4. New Section 5.5.12 ("Controlled Ablation: Component-Level Attribution")
- **File**: `text/ch5_5.5.12_ablation.md` / `ch5_5.5.12_ablation.tex`
- **Location**: Chapter 5, immediately after Section 5.5.11 and immediately before Section 5.6 ("Summary").
- **Content**: 
  - Verbatim motivation opening paragraph.
  - Verbatim throughput/latency limitation paragraph stating that a controlled throughput and latency ablation is not claimed and identified as future work on a deployed multi-node testbed.
  - Table 5.10 (Configuration definitions A0–A8).
  - Table 5.11 (Controlled security ablation summary: attack success rate mean, SD, 95% CI, paired t-test vs A0, Holm-adjusted p, Cohen's d_z, classification).
  - Table 5.12 (Mitigation penalty event counts and malicious leader epochs).
  - Table 5.13 (Detection ablation: 5-fold CV across RF, IF, Average, Stacked ensemble).
  - Table 5.14 (Computational overhead of in-process harness components via `time.perf_counter()`).
  - Table 5.15 (Observational decomposition of canonical Table 5.9 with non-causal caveat).
  - Section 5.5.12.8 (Difficulty adjustment PoW clarification using canonical numbers).
  - Figure F_A5 (Attack sweep across malicious fractions 0–50%).
  - Figure F_A6 (Detection ablation F1 and AUC).

### 5. Chapter 5 Scope Amendments (Sections 5.5.7, 5.5.8, 5.5.9, 5.6)
- **File**: `text/ch5_scope_notes.md` / `ch5_scope_notes.tex`
- **(a) Section 5.5.7**: Append after the list of three design components:
  > *"These three components operate together in the evaluated framework. The difference between the proposed framework and the PoW baseline in Figure 5.12 is a difference between two complete systems and should be read as a property of the integrated architecture, not as additive contributions of the listed components. The individual effect of each component under controlled conditions is examined in Section 5.5.12."*
- **(b) Section 5.5.8**: Append to the end of the section:
  > *"The comparison with PoW, RepChain and ICN-Rep is a comparison between complete protocols; it does not isolate which element of the proposed architecture is responsible for an observed difference."*
- **(c) Section 5.5.9**: Append to the end of the section:
  > *"The improvements reported in this chapter are attributed to the integrated framework under the tested settings (Table 5.7); component-level effects are reported only in Section 5.5.12."*
- **(d) Section 5.6 (Summary)**: Append to the summary:
  > *"A controlled ablation quantifying the independent effect of each architectural component is reported in Section 5.5.12."*

### 6. New Section 4.4.5 ("Scope of Attribution and Simulation Ablation")
- **File**: `text/ch4_4.4.5_scope_and_ablation.md` / `ch4_4.4.5_scope_and_ablation.tex`
- **Location**: Chapter 4, immediately after Section 4.4.4 and immediately before Section 4.5 ("Summary").
- **Content**: Scope of attribution distinguishing integrated ML-Rep from PoW/PoS baselines; explicitly notes the analytical simulation model limitation for throughput and latency, focusing component attribution on malicious detection, penalty enforcement, and reputation tracking.
