# Reproduction Protocol and Execution Guide

This document specifies the exact environment, dependencies, commit state, and commands required to reproduce all ablation experiments, statistical analyses, figures, and rendered thesis text in the revision package.

---

## 1. Environment and Hardware Specifications

- **Operating System**: Microsoft Windows 11 Enterprise (x64)
- **Host CPU**: AMD / Intel multi-core x86_64 architecture (8+ logical cores)
- **Host Memory (RAM)**: 16 GB+
- **Python Version**: Python 3.12.9 (virtual environment at `.\venv`)
- **Node.js / npm Version**: Node.js v20+ / npm v10+
- **Git Branch**: `ablation-revision` (commit: `94ec2a67c4ec6578065a3d02b2a647d6d311fa80`)
- **Code Provenance**: All final CSVs (`data/security_ablation_runs.csv`, `data/component_timing_summary.csv`, `data/detection_hard_cv.csv`, etc.) are generated directly by the Python scripts committed at this HEAD.

---

## 2. Dependencies and Installation

Ensure the virtual environment is activated and requirements are installed:

```powershell
# Activate Python Virtual Environment
.\venv\Scripts\Activate.ps1

# Verify Python Environment and Core Packages
.\venv\Scripts\python.exe -m pip list
# Required packages:
# - numpy (>= 1.26.0)
# - pandas (>= 2.2.0)
# - scikit-learn (>= 1.4.0)
# - scipy (>= 1.12.0)
# - matplotlib (>= 3.8.0)
# - web3 (>= 6.15.0)

# Blockchain Dependencies (for local contract deployment if running with live node)
cd blockchain
npm install
cd ..
```

---

## 3. Seed Specifications and Experimental Series

| Series ID | Network Configuration | Seeds | Epochs / Runs | Output File |
|---|---|---|---|---|
| **P1** (Primary Ablation) | $N=50$ nodes, $W=50$ sites, 20% attack, $k=6$ shards | 42, 43, 44, 45, 46 | 10 epochs (1 warmup discarded) | `data/ablation_runs.csv` |
| **P2** (Attack Sweep) | $N=50$, $W=50$, Attack $\in \{0, 10, 30, 40, 50\}\%$ | 42, 43, 44 | 10 epochs | `data/ablation_runs.csv` |
| **P3** (Scale Sweep) | $N \in \{20, 100\}$, $W=50$, 20% attack | 42, 43, 44 | 10 epochs | `data/ablation_runs.csv` |
| **P4** (Ch. 4 Simulation) | 30 miners, 800 blocks, 80-block epochs | 42, 43, 44, 45 | 10 epochs (800 blocks total) | `data/ablation_runs.csv` |
| **D** (Detection Offline) | 10,000 samples, 8 features, Stratified 5-Fold CV | 42 | 5 folds per model | `data/detection_ablation.csv` |

---

## 4. End-to-End Reproduction Pipeline

Execute the following commands in sequence from the repository root:

### Step 1: Run Regression Test (Mandatory Rule R6)
Verify that default system behavior on the ablation branch is 100% identical to the unpatched baseline:
```powershell
.\venv\Scripts\python.exe -m unittest tests/test_default_unchanged.py
# Expected output: "Ran 1 test in ...s ... OK"
```

### Step 2: Run Detection-Layer Offline Ablation (Series D)
Runs 5-fold cross-validation on the Chapter 5 anomaly dataset across Isolation Forest, Random Forest, Simple Average, and Stacked Ensemble:
```powershell
.\venv\Scripts\python.exe revision_package/src/run_detection_ablation.py
# Output: revision_package/data/detection_ablation.csv
```

### Step 3: Run Full System-Layer Ablations (Series P1, P2, P3, P4)
Executes all 245 controlled experimental runs across all switch combinations:
```powershell
.\venv\Scripts\python.exe revision_package/src/run_ablation.py
# Output: revision_package/data/ablation_runs.csv
```

### Step 4: Run Canonical Decomposition Analysis
Decomposes canonical headline Table 5.9 without causal claims:
```powershell
.\venv\Scripts\python.exe revision_package/src/canonical_decomposition.py
# Output: revision_package/data/canonical_decomposition.csv
```

### Step 5: Run Statistical Analysis
Computes means, standard deviations, 95% bootstrap confidence intervals (10,000 resamples), seed-paired t-tests, Cohen's $d_z$, Holm-adjusted $p$-values, and Wilcoxon signed-rank tests:
```powershell
.\venv\Scripts\python.exe revision_package/src/analyze.py
# Output: revision_package/data/ablation_summary.csv
```

### Step 6: Generate Figures
Generates all 8 thesis publication figures in both 300 dpi PNG and vector PDF formats:
```powershell
.\venv\Scripts\python.exe revision_package/src/make_figures.py
# Output: revision_package/figures/F_A1 through F_A8 (PNG + PDF)
```

### Step 7: Render Insert-Ready Thesis Text and LaTeX Snippets
Renders all Markdown and LaTeX chapters programmatically from canonical and generated CSV files:
```powershell
.\venv\Scripts\python.exe revision_package/src/render_text.py
# Output: revision_package/text/*.md and *.tex
```

### Step 8: Run Full Verification Suite
Executes verification checks V1 through V9:
```powershell
.\venv\Scripts\python.exe revision_package/src/verify_numbers.py
# Output: verification logs in revision_package/VERIFICATION.md
```
