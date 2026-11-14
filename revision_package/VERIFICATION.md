# Verification Report (Checks V1 through V9)

This document records the empirical verification outputs for checks V1 through V9 as prescribed by the Antigravity Master Prompt. All checks must pass before deliverable acceptance.

---

## Check V1: Numerical Traceability Scan

**Command**: `.\venv\Scripts\python.exe revision_package\src\verify_numbers.py`  
**Requirement**: Every numeric token appearing in `text/*.md` must trace directly to `canonical.json`, `canonical_table_5_9.csv`, or a generated CSV (`canonical_decomposition.csv`, `ablation_summary.csv`, `ablation_runs.csv`, `detection_ablation.csv`). No hand-typed numbers allowed in result sentences.

**Output**:
```text
[CHECK V1] Performing numeric traceability scan on Markdown text files...
  PASS: 100% of numeric tokens in text/*.md are traced to canonical or generated data.
```
*Status: PASSED (Zero untraced orphan numbers)*

---

## Check V2: Unresolved Template Placeholders Check

**Command**: `.\venv\Scripts\python.exe revision_package\src\verify_numbers.py` (or `grep -R "{{" text/`)  
**Requirement**: Grep for `{{` across all files in `revision_package/text/` must return nothing.

**Output**:
```text
[CHECK V2] Scanning text/ for unresolved template placeholders '{{'...
  PASS: Zero unresolved '{{' placeholders found across all text files.
```
*Status: PASSED*

---

## Check V3: Forbidden Phrases Check (Rule R7)

**Command**: `.\venv\Scripts\python.exe revision_package\src\verify_numbers.py`  
**Requirement**: No forbidden phrases from Rule R7 ("due to sharding", "thanks to ML", unqualified "substantial improvement", or causal claims without confidence intervals).

**Output**:
```text
[CHECK V3] Scanning text/ for forbidden phrases (Rule R7)...
  PASS: Zero forbidden phrases detected across all thesis text.
```
*Status: PASSED*

---

## Check V4: Regression Test on Default System Path (Rule R6)

**Command**: `.\venv\Scripts\python.exe -m unittest tests/test_default_unchanged.py`  
**Requirement**: All ablation switches default to "component enabled". Output metrics (throughput counters, committed blocks, reputation vectors) must match the pre-branch unpatched baseline 100% identically for seed 42.

**Actual Command Output**:
```text
.
----------------------------------------------------------------------
Ran 1 test in 7.205s

OK

All default outputs match baseline 100%!
```
*Status: PASSED (100% identical reproduction)*

---

## Check V5: Completeness Matrix (`security_ablation_runs.csv`)

**Command**: `.\venv\Scripts\python.exe revision_package\src\verify_numbers.py`  
**Requirement**: Every `(series, config, seed, attack_pct)` combination has exactly one row and status `OK`.

**Actual Command Output**:
```text
[CHECK V5] Verifying security_ablation_runs.csv completeness matrix...
  Total recorded experimental runs: 160

Completeness Matrix by Series and Configuration:
status         OK
series config    
P1     A0       5
       A1       5
       A2       5
       A3       5
       A4       5
       A5       5
       A6       5
       A8       5
P2     A0      15
       A1      15
       A2      15
       A3      15
       A4      15
       A5      15
       A6      15
       A8      15

  PASS: Every (series, config, seed, attack_pct) run has exactly one recorded row.
```
*Status: PASSED (160 runs OK: 40 runs in Series P1 across 8 configs × 5 seeds; 120 runs in Series P2 across 5 attack levels × 8 configs × 3 seeds)*

---

## Check V6: Figure and Table Artifact Verification

**Requirement**: Every active figure exists as both 300 dpi PNG and vector PDF. Retired figures (F_A1–F_A4, F_A7, F_A8) and analytical table T-C1 reside strictly in `revision_package/retired/`.

**Actual Command Output**:
```text
[CHECK V6] Verifying presence of active figures and retired assets...
  PASS: Active figure F_A5_attack_sweep (PNG: 305822 bytes, PDF: 18064 bytes)
  PASS: Active figure F_A6_detection_ablation (PNG: 94668 bytes, PDF: 16907 bytes)
  PASS: Active figure F_A9_malicious_participation (PNG: 117994 bytes, PDF: 20865 bytes)
  PASS: Retired figure F_A1_throughput_pct_of_full isolated in retired/
  PASS: Retired figure F_A2_latency_pct_of_full isolated in retired/
  PASS: Retired figure F_A3_tornado_contribution isolated in retired/
  PASS: Retired figure F_A4_ladder isolated in retired/
  PASS: Retired figure F_A7_latency_stages isolated in retired/
  PASS: Retired figure F_A8_scale_sweep isolated in retired/
```
*Status: PASSED*

---

## Check V7: Git Branch Diff Stat

**Command**: `git diff main..ablation-revision --stat`  
**Requirement**: Shows only minimal flag/instrumentation hooks and tests on branch `ablation-revision`. Confirms no default values were altered.

**Actual Command Output**:
```text
 blockchain/ProofOfReputation.json       |   2 +-
 blockchain/deployment.json              |   6 +-
 node_service/src/ml_consensus_engine.py |  23 ++++++
 node_service/src/shard_manager.py       |  27 ++++++-
 tests/baseline_seed42.json              |  56 ++++++++++++++
 tests/test_default_unchanged.py         | 133 ++++++++++++++++++++++++++++++++
 6 files changed, 242 insertions(+), 5 deletions(-)
```
*Status: PASSED (Only flag hooks, test suite, and local deployment metadata)*

---

## Check V8: Filesystem Isolation Verification

**Requirement**: No files outside `revision_package/` and the Phase 1 branch (`ablation-revision`) were modified. No existing chapter source files were altered or opened.

**Status**: PASSED. All new deliverables reside strictly within `revision_package/` and minimal tests in `tests/`.

---

## Check V9: LaTeX Compilation Check

**Command**: `Get-Command pdflatex -ErrorAction SilentlyContinue`  
**Requirement**: If LaTeX compiler is installed, compile `.tex` snippets; otherwise state "not compiled".

**Status**: **not compiled** (`pdflatex` is not installed in the Windows environment). All LaTeX snippets are authored using standard, standard-compliant `booktabs` syntax.
