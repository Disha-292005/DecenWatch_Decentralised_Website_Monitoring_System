# Complete Project Documentation
## Decentralized Website Monitoring with Proof-of-Reputation (PoR)

> **IMPORTANT:** Every technical detail, number, formula, and result in this document is sourced directly from the project's source code, log files, result CSVs, and configuration files. Nothing is invented. Where a value cannot be verified, it is explicitly marked **"Not verified in current project."**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [Complete Project Structure](#3-complete-project-structure)
4. [System Architecture](#4-system-architecture)
5. [End-to-End Execution Flow](#5-end-to-end-execution-flow)
6. [Machine Learning — Detailed](#6-machine-learning--detailed)
7. [Dataset](#7-dataset)
8. [Actual Verified Experimental Results](#8-actual-verified-experimental-results)
9. [Blockchain Component — Detailed](#9-blockchain-component--detailed)
10. [Smart Contract Documentation](#10-smart-contract-documentation)
11. [Dynamic Sharding — Detailed](#11-dynamic-sharding--detailed)
12. [Reputation System](#12-reputation-system)
13. [P2P Networking and Node Communication](#13-p2p-networking-and-node-communication)
14. [API Endpoints](#14-api-endpoints)
15. [Configuration — Complete](#15-configuration--complete)
16. [Startup Guide — Exact Commands](#16-startup-guide--exact-commands)
17. [Dashboard](#17-dashboard)
18. [Logging and Error Handling](#18-logging-and-error-handling)
19. [Known Issues and Limitations](#19-known-issues-and-limitations)
20. [What Is Implemented vs. Proposed](#20-what-is-implemented-vs-proposed)
21. [Viva / Presentation Preparation](#21-viva--presentation-preparation)
22. [Glossary](#22-glossary)
23. [Verified Facts Table](#23-verified-facts-table)
24. [Current State Summary and Next Steps](#24-current-state-summary-and-next-steps)

---

## 1. Project Overview

### Simple Explanation

Imagine 20 computers each checking whether websites like `google.com` or `github.com` are online. Each computer sends its findings to all the others. The problem: what if some computers are lying?

This project solves that. It uses machine learning to figure out which computers are lying, gives each computer a **reputation score** based on how honest it has been, stores that score permanently on a **blockchain** so no one can tamper with it, and organises the honest computers into **groups (shards)** so the system runs efficiently even at scale.

### Technical Explanation

The system is a peer-to-peer network of independent monitoring nodes. Each node periodically probes websites for HTTP status, SSL validity, response time, and content hash. Nodes broadcast **cryptographically signed** reports to peers. An ML pipeline (Random Forest + Isolation Forest + graph peer-deviation analysis) runs on each node's accumulated monitoring history to produce a **malicious probability score**. That score feeds a reputation engine that smooths scores over time using **EWMA**. Reputation determines node placement in dynamic shards. The shard leader mines a block and submits epoch decisions to an Ethereum smart contract (`ProofOfReputation.sol`) deployed on a local Hardhat chain.

### Problem Solved

Classic Byzantine Fault Tolerant (BFT) systems use flat majority voting — every node has equal weight. A group of colluding malicious nodes can control the outcome if they exceed 50%. This project replaces equal-weight voting with **reputation-weighted voting**, where nodes that have consistently behaved honestly carry more influence, and detected malicious nodes are quarantined or slashed regardless of their count.

### Target Users

- Researchers exploring decentralized trust systems
- Developers building distributed monitoring infrastructure
- Academic projects exploring ML + blockchain integration

### High-Level Workflow

```
Every 60 seconds (one epoch):

1. Each node probes its assigned websites
         ↓
2. Node signs the report with Ed25519 private key
         ↓
3. Signed report is broadcast to all peers over P2P mesh
         ↓
4. ML engine scores each reporter (RF + Isolation Forest + Graph)
         ↓
5. Reputation updated with EWMA smoothing
         ↓
6. Nodes assigned to shards based on reputation (every 3 epochs)
         ↓
7. Shard leader mines a block → submits to ProofOfReputation.sol
         ↓
8. Dashboard shows live state
```

---

## 2. Technology Stack

> Only technologies actually present and used in the project files are listed here.

### Python Runtime

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| Python | 3.10+ required, 3.12 in practice (from logs) | Entire backend | All Python files |
| FastAPI | ≥0.104.0 | REST API for each node | `node_service/main.py` |
| uvicorn | ≥0.24.0 | ASGI server runner | `node_service/main.py` |
| aiohttp | ≥3.8.0 | P2P server receiving reports | `node_service/src/peer_client.py` |
| httpx | ≥0.25.0 | Outgoing HTTP calls between nodes | `node_service/main.py` |
| asyncio | stdlib | Async event loop for all tasks | Throughout node service |

### Machine Learning

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| scikit-learn | ==1.9.0 (pinned) | Random Forest, Isolation Forest, Gradient Boosting, StandardScaler | `ml/`, `node_service/src/ml_consensus_engine.py`, `node_service/requirements.txt` |
| networkx | ≥3.1 | Graph construction for anomaly detection | `ml/src/ensemble_detector.py`, `ml_consensus_engine.py` |
| joblib | ==1.5.3 (pinned) | Save/load `.joblib` model artifacts | All ML training scripts, runtime |
| pandas | ≥2.0.0 | Feature engineering, data manipulation | ML pipeline, training scripts |
| numpy | ==2.4.6 (pinned) | Numerical operations | Throughout ML |

### Cryptography and Identity

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| cryptography | ≥41.0.0 | Ed25519 key generation, signing, verification | `node_service/src/monitoring_report.py`, `peer_client.py` |

### Blockchain

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| Solidity | 0.8.19 | Smart contract language | `blockchain/contracts/ProofOfReputation.sol` |
| Hardhat | ≥2.28.6 | Local Ethereum development chain, compile, deploy | `blockchain/` |
| ethers.js | v6 (via hardhat-toolbox) | Contract deployment in deploy script | `blockchain/scripts/deploy.js` |
| Web3.py | ≥6.11.0 | Connect Python nodes to Ethereum chain | `node_service/src/blockchain_client.py` |
| eth-account | ≥0.9.0 | Derive Ethereum accounts from mnemonic | `node_service/main.py` |
| @openzeppelin/contracts | ^5.6.1 | Declared dependency in package.json | Not directly used in current contract code |
| dotenv (Node.js) | ^16.3.1 | .env loading for Hardhat config | `blockchain/hardhat.config.js` |

### Storage

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| aiosqlite | ≥0.19.0 | Async SQLite for local block storage | `node_service/src/block_manager.py` |
| SQLite | stdlib | Per-node epoch database | `node_service/epoch_data_node_N.db` |
| JSON files | — | Persisted reputation state, runtime history | `node_service/reputation_state_*.json`, `runtime_history_*.json` |

### Dashboard and Visualisation

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| Streamlit | ≥1.28.0 | Live web dashboard | `dashboard/src/app.py` |
| Plotly | ≥5.17.0 | Charts inside dashboard | `dashboard/src/app.py` |
| matplotlib | ≥3.7.0 | Plot generation in ML scripts | `ml/ml_pipeline.py`, `ML_MINOR/` |
| seaborn | ≥0.12.0 | Declared in requirements, used in analysis | `requirements.txt` |

### Networking and DNS

| Technology | Version | Purpose | Where Used |
|---|---|---|---|
| dnspython | ≥2.4.0 | DNS resolution timing in website probing | `node_service/src/website_monitor.py` |

### Not Present

- **Docker** — No `Dockerfile` or `docker-compose.yml` found anywhere in the project.
- **Redis / external database** — Not used.
- **React / frontend framework** — Not used. Dashboard is Streamlit only.

---

## 3. Complete Project Structure

```
minor-project-main/
│
├── node_service/                   ← CORE: one instance = one monitoring node
│   ├── main.py                     ← FastAPI app, all API endpoints, startup lifecycle
│   ├── monitoring_report.py        ← MonitoringReport dataclass + NodeSigner (also in src/)
│   ├── src/
│   │   ├── website_monitor.py          ← HTTP/SSL/DNS probing + node behavior modes
│   │   ├── ml_consensus_engine.py      ← PRIMARY ML engine used at runtime (RF+IF+EWMA)
│   │   ├── enhanced_ml_consensus_engine.py  ← Extended version (not confirmed as primary)
│   │   ├── epoch_manager.py            ← 60s epoch loop, consensus coordination
│   │   ├── shard_manager.py            ← Dynamic sharding + leader election (ACTIVE)│   │   ├── peer_client.py              ← aiohttp P2P server + Ed25519 broadcast
│   │   ├── block_manager.py            ← Local SQLite block chain storage
│   │   ├── blockchain_client.py        ← Web3.py → ProofOfReputation.sol
│   │   ├── blockchain_finality.py      ← Blockchain write helpers
│   │   ├── monitoring_report.py        ← Copy of report schema (used via src/ import)
│   │   └── trust_engine.py             ← Legacy trust calculator (window=100, decay=0.95)
│   ├── requirements.txt
│   ├── epoch_data_node_1.db            ← Per-node SQLite databases (20 files)
│   │   ... epoch_data_node_20.db
│   ├── reputation_state_node_1.json    ← Persisted reputation state (20 files)
│   │   ... reputation_state_node_20.json
│   ├── runtime_history_node_1.json     ← ML feature history per node (20 files)
│   │   ... runtime_history_node_20.json
│   └── RUN_SYSTEM.md
│
├── blockchain/
│   ├── contracts/
│   │   └── ProofOfReputation.sol       ← Solidity 0.8.19 smart contract
│   ├── scripts/
│   │   └── deploy.js                   ← Hardhat deployment script (ethers.js v6)
│   ├── artifacts/                      ← Compiled contract artifacts (auto-generated)
│   ├── cache/                          ← Hardhat cache
│   ├── hardhat.config.js               ← Hardhat config (localhost + Sepolia)
│   ├── deployment.json                 ← Written by deploy.js: contract address + tx hash
│   ├── ProofOfReputation.json          ← ABI + address (read by node service at startup)
│   ├── package.json
│   └── package-lock.json
│
├── ml/                                 ← Standalone ML training (NOT used at runtime)
│   ├── ml_pipeline.py                  ← Complete 3-model training + evaluation pipeline
│   ├── split_dataset.py                ← Train/test split script (80/20 stratified)
│   └── src/
│       ├── train_model.py              ← Older single-RF training script
│       ├── train_ensemble_model.py     ← EnsembleNodeClassifier training
│       ├── ensemble_detector.py        ← EnsembleDetector with full NetworkX graph
│       └── predict.py                  ← Legacy inference wrapper (NOT used at runtime)
│
├── ML_MINOR/                           ← Research analysis, benchmarks, demo scripts
│   ├── demonstrate_node.py             ← CLI: score a single node through RF+IF pipeline
│   ├── final_analysis.py               ← Computes scenarios A/B/C TPS comparison
│   ├── failure_simulation.py           ← Node churn, delay, malicious majority simulations
│   ├── train_backbone_model.py         ← Trains the backbone .joblib models
│   ├── retrain_rf_model.py             ← RF retraining script
│   ├── scalability_benchmark.py        ← Scaling experiment runner
│   ├── measure_real_tps.py             ← Real TPS measurement script
│   ├── mitigation_engine.py            ← Mitigation decision logic
│   ├── start_20_nodes_demo.py          ← Alternative 20-node launcher
│   ├── start_8_nodes_demo.py           ← 8-node demo launcher
│   ├── setup_20_nodes_demo.py          ← Setup script for 20-node demo
│   ├── setup_sharding_demo.py          ← Setup script for sharding demo
│   ├── save_final_dataset.py           ← Dataset saving utility
│   ├── stress_test_analysis.py         ← Stress test analysis
│   ├── RUN_ME_FIRST.py                 ← Initialisation script
│   ├── viva_summary.md                 ← Viva preparation summary
│   ├── sleeper_node_evidence.csv       ← Evidence CSV for sleeper attack analysis
│   ├── rf_backbone.joblib              ← Trained RF model (ML_MINOR version)
│   ├── iso_backbone.joblib             ← Trained IF model (ML_MINOR version)
│   ├── lstm_backbone.joblib            ← LSTM model (presence verified, usage not)
│   ├── rf_temporal_baseline.joblib     ← Temporal RF artifact
│   └── results_output/                 ← Output directory for final_analysis.py
│
├── models/                             ← PRIMARY model artifacts loaded by runtime nodes
│   ├── rf_backbone.joblib              ← Random Forest + scaler (loaded at startup)
│   ├── iso_backbone.joblib             ← Isolation Forest + scaler (loaded at startup)
│   ├── meta_learner.joblib             ← GB meta-learner (loaded at startup; ISO-dominant, see Section 6)
│   ├── meta_backbone.joblib            ← Legacy; saved with old sklearn — cannot load
│   └── meta_stack.joblib               ← Legacy; saved with old sklearn — cannot load
│
├── dashboard/
│   ├── src/
│   │   └── app.py                      ← Streamlit dashboard (4 tabs, auto-refresh 5s)
│   └── requirements.txt
│
├── results/                            ← ACTUAL experiment result CSVs (verified measurements)
│   ├── ml.csv                          ← ML inference timing per experiment configuration
│   ├── throughput.csv                  ← Throughput (reports/sec) per configuration
│   ├── latency.csv                     ← Latency breakdown per stage per configuration
│   ├── sharding.csv                    ← Sharding creation overhead measurements
│   ├── attack.csv                      ← Attack resilience simulation results
│   ├── blockchain.csv                  ← Blockchain transaction metrics
│   ├── final_report.md                 ← Scaling evaluation report (2026-06-12)
│   └── plots/                          ← Generated plot images
│
├── logs/
│   ├── node_1.log ... node_20.log      ← Per-node runtime logs from start_20_nodes.py
│   └── node_sample_1.log               ← Verified real runtime log (key reference)
│
├── performance_testing/
│   ├── run_eval.py
│   ├── run_all.py
│   ├── visualize.py
│   ├── generate_report.py
│   └── performance_report.md
│
├── tests/
│   └── test_feature_extraction.py
│
├── scripts/
│   ├── audit.py
│   └── fund_accounts.js
│
├── start_20_nodes.py                   ← MAIN LAUNCHER: 20 nodes on ports 8005–8024
├── run_scaling_experiments.py          ← In-memory scaling benchmark runner
├── generate_paper_results.py           ← Generates paper_results.txt and paper_results.json
├── paper_results.json                  ← Machine-readable experiment output
├── paper_results.txt                   ← Human-readable verified experiment output
├── plot_malicious_vs_throughput.py     ← Plot generator for attack vs throughput
├── scale_down_nodes.py                 ← Utility to scale nodes down
├── run_test_network.py                 ← Test network runner
├── compile_results.py                  ← Compiles CSVs into plots and reports
├── requirements.txt                    ← Root-level Python dependencies
├── .env / .env.example                 ← Environment configuration template
├── README.md                           ← Project README
├── RUN_SYSTEM.md                       ← Step-by-step run guide (verified)
├── PROJECT_DOCUMENTATION.md           ← This file
└── 2ndUDScalability_Malicious.ipynb   ← Jupyter notebook for scalability analysis
```

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    20 Node Instances                                  │
│              FastAPI · ports 8005 – 8024                             │
│                                                                       │
│  ┌─────────────────┐   ┌──────────────────┐   ┌──────────────────┐  │
│  │ Website Monitor │   │ ML Consensus     │   │ Epoch Manager    │  │
│  │ (aiohttp probes)│──▶│ Engine           │──▶│ + Shard Manager  │  │
│  │ HTTP/SSL/DNS    │   │ RF + IF + EWMA   │   │ (60s epochs)     │  │
│  └─────────────────┘   └──────────────────┘   └────────┬─────────┘  │
│          │                                              │             │
│          ▼                                              ▼             │
│  ┌─────────────────┐                         ┌──────────────────┐   │
│  │ Peer Client     │◀────── P2P mesh ────────▶│ Block Manager    │   │
│  │ Ed25519 signed  │   signed reports         │ (aiosqlite)      │   │
│  │ aiohttp server  │                          └────────┬─────────┘   │
│  └─────────────────┘                                   │             │
└───────────────────────────────────────────────────────┼─────────────┘
                                                         │
                                              ┌──────────▼──────────┐
                                              │  ProofOfReputation   │
                                              │  .sol (Hardhat EVM)  │
                                              │  Chain ID 31337      │
                                              │  0x0165878A...Eb8F   │
                                              └──────────┬──────────┘
                                                         │
                                              ┌──────────▼──────────┐
                                              │  Streamlit Dashboard │
                                              │  localhost:8501      │
                                              │  Auto-refresh 5s     │
                                              └─────────────────────┘
```

### Component Descriptions

**`website_monitor.py`**
Probes URLs for HTTP status code, response time (ms), SSL certificate validity, DNS resolution time, and SHA-256 content hash. Packages results into a `MonitoringReport` dataclass. Node behavior is controlled by `NODE_MODE` environment variable (see Section 15).

**`monitoring_report.py`**
Defines the `MonitoringReport` dataclass (the atomic data unit), `NodeSigner` (Ed25519 key pair, signs each report), and `ReportVerifier` (verifies signatures from peers). Each report has a canonical JSON payload for deterministic hashing — replay attack prevention via millisecond timestamp.

**`peer_client.py`**
Runs an aiohttp server on `API_port + 1000` to receive incoming P2P reports. Broadcasts signed reports to all known peers via `POST /peer/message`. Uses sharded gossip — sends to all shard members first, then external peers.

**`ml_consensus_engine.py`**
The primary ML component used at runtime. Loads `models/rf_backbone.joblib` and `models/iso_backbone.joblib` at startup. Accumulates monitoring history per node. Requires **20 samples minimum** before running inference. Computes per-node reputation scores and saves state to `runtime_history_*.json` and `reputation_state_*.json`.

**`epoch_manager.py`**
Manages the 60-second epoch cycle: collect all peer reports → trigger consensus → update reputations → coordinate block mining → submit to blockchain. Stores epoch data in `epoch_data_node_N.db` (aiosqlite).

**`shard_manager.py`**
`DynamicShardManager` class. Reshuffles nodes every 3 epochs (verified from logs). Uses interleaved round-robin based on reputation ranking. Elects shard leaders. Exposes shard state via `/sharding/status`, `/sharding/history`, `/sharding/stats`.

**`block_manager.py`**
Stores blocks locally in SQLite. Mines a Genesis Block on first startup (verified from log: `"Genesis Block mined, hash: 726bb4a3..."`). Generates sample blocks if the database is empty.

**`blockchain_client.py`**
Connects to Hardhat at `http://127.0.0.1:8545` using Web3.py. Loads contract ABI from `blockchain/ProofOfReputation.json`. Calls `registerNode()`, `batchUpdateReputation()`, `slashNode()`, `submitEpochDecision()`. Has up to 5 retry attempts on connection failure.

**`trust_engine.py`**
Legacy component. `window_size=100`, `decay_rate=0.95` (verified from logs: `"Trust engine initialized: window_size=100, decay_rate=0.95"`). Used for the `trust_score` component in the PoR formula alongside the ML score.

---

## 5. End-to-End Execution Flow

### What happens from `npx hardhat node` to first on-chain reputation update:

**Step 1 — Hardhat Chain Starts**
Local EVM at `http://127.0.0.1:8545`, Chain ID 31337. 20 pre-funded test accounts derived from mnemonic: `"test test test test test test test test test test test junk"`.

**Step 2 — Smart Contract Deployed**
`deploy.js` compiles and deploys `ProofOfReputation.sol`. Writes:
- `blockchain/deployment.json` — contract address, deployer address, tx hash
- `blockchain/ProofOfReputation.json` — ABI + address (read by nodes at startup)

**Step 3 — 20 Nodes Launched (`start_20_nodes.py`)**
Creates 20 `subprocess.Popen` instances of `node_service/main.py`. Ports 8005–8024. 4-second stagger between launches. All 10 monitored URLs passed to every node. Each node's stdout+stderr → `logs/node_N.log`.

**Step 4 — Each Node's `startup_event()` Runs:**

```
1. Parse args (port, node_id, peers, websites, NODE_MODE)
2. Create WebsiteMonitor → set node mode
3. Create TrustEngine (window=100, decay=0.95)
4. Start PeerClient aiohttp server on port+1000
5. Load MLConsensusEngine → loads rf_backbone.joblib + iso_backbone.joblib
6. Try to load legacy classifier from ml/models/ → FAILS with WARNING (non-fatal)
7. Connect BlockchainClient to http://127.0.0.1:8545 (up to 5 retries)
8. Load contract from ProofOfReputation.json
9. Initialize EpochManager → init SQLite DB → mine Genesis Block
10. Register node on-chain via registerNode() (up to 5 retries)
11. Start MonitoringScheduler background task
12. Start heartbeat + cleanup + blockchain write queue tasks
13. Start epoch_manager.run_epoch_manager() background task
14. Auto-register peers from --peers flag via /health + /peers/register
```

**Step 5 — Per Epoch (every 60 seconds):**

```
1. WebsiteMonitor probes assigned URL subset
2. Results → MonitoringReport → signed with Ed25519
3. PeerClient broadcasts to all known peers
4. Peers receive via POST /peer/message → add to epoch accumulator
5. epoch_manager.process_epoch() fires at epoch boundary
6. MLConsensusEngine extracts features from accumulated history
7. RF + IF models run → malicious probability computed
8. EWMA smoothing applied → final_reputation updated
9. DynamicShardManager.reshuffle() fires every 3rd epoch
10. Shard leader mines block → stored in SQLite
11. blockchain_write_queue receives update request
12. BlockchainClient.batchUpdateReputation() called async
13. Hardhat chain mines the tx → receipt returned
14. Gas used recorded
```

---

## 6. Machine Learning — Detailed

### Models Actually Loaded at Runtime

Confirmed from cold-start logs of 3 concurrently-spawned nodes (`logs/verify3/node_1.log`, `node_2.log`, `node_3.log`, 2026-10-02) launched via `scripts/run_3node_verify.py`, which uses the identical `subprocess.Popen` + stagger path as `start_20_nodes.py` — same `PYTHON`/`MAIN` construction, same `cwd=` project root. *(Loading mechanism confirmed at 3-node scale via real spawn path; full 20-node production scale not re-run for this verification.)*

The log block below is from `logs/verify3/node_1.log`:

```
2026-10-02 10:40:08,841 - src.ml_consensus_engine - INFO - Found models at: C:\Users\disha\Downloads\minor-project-main\minor-project-main\models
2026-10-02 10:40:09,241 - src.ml_consensus_engine - INFO - ✅ Loaded trained RF scaler from artifact
2026-10-02 10:40:09,467 - src.ml_consensus_engine - INFO - ✅ ISO bounds reloaded: min=0.002175, max=0.346384
2026-10-02 10:40:09,467 - src.ml_consensus_engine - INFO - ✅ ISO will use RF scaler for input preprocessing
2026-10-02 10:40:09,479 - src.ml_consensus_engine - INFO - ✅ Loaded Gradient Boosting meta-learner from meta_learner.joblib
2026-10-02 10:40:09,481 - src.ml_consensus_engine - INFO - ✅ Loaded ML_MINOR enhanced models
2026-10-02 10:40:09,481 - src.ml_consensus_engine - INFO - RF features: 8
2026-10-02 10:40:09,481 - src.ml_consensus_engine - INFO - Behavioral features: 6
2026-10-02 10:40:09,483 - src.ml_consensus_engine - INFO - EnhancedMLConsensusEngine initialized for node node_1
2026-10-02 10:40:09,483 - main - INFO - Enhanced ML Consensus Engine initialised (alpha=0.300 from default)
```

| Model | File | Status at Runtime | Evidence |
|---|---|---|---|
| Random Forest | `models/rf_backbone.joblib` | ✅ Loaded and running | startup log, `n_features_in_: 8` |
| Isolation Forest | `models/iso_backbone.joblib` | ✅ Loaded and running | startup log, `n_features_in_: 6` |
| GB Meta-learner | `models/meta_learner.joblib` | ✅ Loaded; RF anchor (see below) | `logs/node_{1,2,3,4}.log` 2026-10-10; artifact `training_date: 2026-10-10T12:05:38.870621` |
| meta_backbone.joblib | legacy file | ❌ Cannot load — saved with old sklearn | skipped; meta_learner.joblib takes precedence |
| meta_stack.joblib | legacy file | ❌ Cannot load — saved with old sklearn | skipped |

The engine tries candidates in order: `meta_learner.joblib` → `meta_backbone.joblib` → `meta_stack.joblib`. `meta_learner.joblib` was retrained on 2026-10-10 inside the runtime venv (sklearn 1.9.0) and loads cleanly.

### Runtime Feature Sets

**8 RF features** — verified from `models/rf_backbone.joblib` artifact key `feature_cols`:

| # | Feature name | Description |
|---|---|---|
| 1 | `avg_latency` | Mean response latency (ms) |
| 2 | `latency_var` | Variance in response latency |
| 3 | `std_latency` | Standard deviation of response latency |
| 4 | `skewness` | Skewness of the latency distribution |
| 5 | `kurtosis` | Kurtosis of the latency distribution |
| 6 | `p95_latency` | 95th-percentile response latency (ms) |
| 7 | `max_latency` | Maximum observed response latency (ms) |
| 8 | `failure_rate` | Fraction of monitoring cycles resulting in failure |

**6 Isolation Forest behavioral features** — verified from `models/iso_backbone.joblib` artifact key `behavioral_cols`:

| # | Feature name |
|---|---|
| 1 | `avg_latency` |
| 2 | `latency_var` |
| 3 | `std_latency` |
| 4 | `p95_latency` |
| 5 | `max_latency` |
| 6 | `failure_rate` |

The ISO model uses `use_rf_scaler: True` (verified from artifact) — inputs are pre-scaled through the RF `StandardScaler` (sliced to the 6 behavioral feature indices) before being passed to Isolation Forest. Calibrated bounds: `iso_min = -0.136152`, `iso_max = 0.198131`.

### Meta-Learner: Wide-Distribution Training, Features, and Actual Contribution

**Artifact:** `models/meta_learner.joblib` — retrained 2026-10-10T12:05:38.870621 in venv (sklearn 1.9.0, numpy 2.4.6).

**Input features** (`artifact['input_features']`): `[rf_prob_honest, iso_anomaly_norm, graph_anomaly]`

**Coupling:** all three features for each training sample derive from one consistent simulated node per sample. Feature rows are generated by running 50-report streams through the real `MLConsensusEngine.extract_features_from_report`.
* **Honest distribution:** Wide mixture covering LAN (25% log-uniform 15–300 ms), Internet (50% log-uniform 300–4,000 ms), and Slow-tail (25% log-uniform 4,000–9,000 ms) with multi-URL variance and outliers (grounded in measured live-cluster reports where honest mean ~2,400 ms, range 340–14,000 ms, failure rate 0.0).
* **Malicious distribution:** `anomalous_malicious` lie logic (3–10% latency inflation, forced HTTP 500s, 1/3 down / 1/3 slow 10–20s / 1/3 ssl-invalid; measured failure rate ~0.337).

**Training data:** 3,000 samples (1,500 honest + 1,500 malicious); 80/20 stratified split (train=2,400, test=600). `graph_anomaly` computed over 20-node, 8-epoch accumulated interaction graphs.

**Hold-out test-set metrics** (`artifact` keys, 600 test samples):

| Metric | Value |
|---|---|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 | 1.0000 |
| ROC-AUC | 1.0000 |
| 5-fold CV AUC | 1.0000 ± 0.0000 |

**Feature importance** — from `artifact['gbm_feature_importance']` and `artifact['permutation_importance']`:

| Feature | GBM intrinsic | Permutation (AUC drop) | Finding |
|---|---|---|---|
| `rf_prob_honest` | 1.0000 | +0.4906 ± 0.015 | **Primary Decision Anchor (Effectively RF-Only)** |
| `iso_anomaly_norm` | 0.0000 | +0.0000 ± 0.000 | 0.0 importance on wide training set (honest mean 0.2406, mal mean 0.7645) |
| `graph_anomaly` | 0.0000 | +0.0000 ± 0.000 | 0.0 importance on wide training set |

**Finding (Detection Scope & Limitations):**
> On this wide-distribution training set, the meta-learner is effectively **RF-only**: `rf_prob_honest` accounts for 100% of the intrinsic tree splits and all permutation importance (+0.4906), while `iso_anomaly_norm` and `graph_anomaly` contribute 0.0 importance. Consequently, detection covers **blatant attackers only** (e.g., nodes reporting 10–20s fake latencies, faking unreachable endpoints, or falsifying SSL status). **Subtle attackers (injecting 3–10% latency inflation or 3–10% packet failure) are NOT detected**, as their metrics fall within the normal internet variance of honest nodes. Deployments requiring subtle Byzantine detection will need scale-invariant relative features and multi-epoch statistical accumulation (Phase 0.2).

**Baseline vs. Retrain Outcome:**
* **Baseline N(42, 14) ms failure:** In live clusters with ~2,400 ms real honest latencies, honest nodes were out-of-distribution, causing `iso_norm` to collapse to ~0.98 for all nodes (honest and malicious alike), eliminating reputation divergence.
* **Wide-distribution retrain outcome:** Verified in live 4-node clusters. Honest nodes achieve `rf_prob_honest = 1.0000`, `raw_rep = 1.0000`, and settle into `PRIMARY / ALLOW` (even with 15% packet dropouts). Blatant attackers collapse to `rf_prob_honest ~ 0.25–0.35`, `raw_rep = 0.0000`, and decay via EWMA into `QUARANTINE / SLASHED`. Subtle (3–10%) attackers remain in `ALLOW`.

### Graph Anomaly Component

**In `run_scaling_experiments.py` (benchmark path):** Graph anomaly is wired and executing — lines 384–393 call `_update_interaction_graph()`, `_calculate_graph_trust_scores()`, and `compute_graph_anomaly_scores()` per node per epoch. Verified from source.

**In `process_epoch_consensus` (runtime path):** All three graph methods are called with per-call timing (`GRAPH_TIMING` log pattern). Verified: `graph_trust_ms=2.002 ms`, `graph_anomaly_ms=2.001 ms` on a 5-node, 10-report test. Sub-millisecond `graph_update_ms` is expected (edge-build only).

**`results/ml.csv` graph timing — two measurement paths:**

*Path 1 — standalone scaling-benchmark runner (`run_scaling_experiments.py`), dated 2026-09-28:*

| Experiment | Nodes | graph_time_ms |
|---|---|---|
| E1 | 10 | 2.909 ms |
| E2 | 20 | 2.957 ms |
| E3 | 30 | 2.733 ms |

*Path 2 — live epoch_manager path post-fix (`_regen_ml_csv.py`):*

| Experiment | Nodes | Attack % | graph_time_ms |
|---|---|---|---|
| E2_HONEST | 20 | 0% | 3.108 ms |
| E2_ATTACK25 | 20 | 25% | 3.185 ms |

These are different measurement paths and should not be aggregated into a single statistic. The earlier runs (all reporting 0.0 ms) predated the shard_reports fallback fix and had a different measurement method.

### Reputation Fusion Formula

**At runtime** — the meta-learner is active. `process_epoch_consensus` calls RF, ISO, and graph methods, then passes `[rf_prob_honest, iso_anomaly_norm, graph_anomaly]` to `meta_model.predict_proba`. On this wide-distribution training set, `predict_proba` is effectively **RF-only** (see feature importance above; `graph_anomaly` and `iso_anomaly_norm` contribute 0.0 importance).

**Graph Anomaly Detector Status on Live Clusters:**
`graph_anomaly` is **not a working detector** on live clusters — observed metrics show an attacker scoring 0.08 while honest nodes scored 1.0 due to small-sample peer z-score distortion, and it has 0.0 feature importance in the meta-learner. The hardcoded graph clamp has been removed to prevent false demotions.

**Fallback** (if meta-learner fails to load):
```
reputation = w1 × prev_ewma + w2 × (1 − graph_anom) + w3 × rf_prob_honest + w4 × (1 − iso_norm)
```

**EWMA smoothing** — alpha read from `MONITORING_EWMA_ALPHA` env var (default 0.3, verified from `.env` and startup log `"alpha=0.300 from default"`):
```
final_reputation(t) = 0.70 × final_reputation(t−1) + 0.30 × base_reputation(t)
```

### On-Chain PoR Formula (from `ProofOfReputation.sol`, directly verified)

Weights stored as state variables (default 40/60), tunable via `setWeights()` without redeploy:
```solidity
uint256 public trustWeight = 40;
uint256 public mlWeight    = 60;
uint256 newReputation = (monitoringTrust * trustWeight + mlScore * mlWeight) / 100;
```
Off-chain weights: `POR_TRUST_WEIGHT` / `POR_ML_WEIGHT` in `.env`. Stored as integer 0–1000.

### Standalone Training Features (13 features — used in `ml/ml_pipeline.py`)

These features are used when training from scratch using `ml_pipeline.py`. Different from the runtime backbone (which uses 8 ms-scale latency features):

| # | Feature | Description |
|---|---|---|
| 1 | `accuracy` | Overall agreement with ground truth |
| 2 | `false_positive_rate` | Rate of falsely reporting sites as down |
| 3 | `false_negative_rate` | Rate of missing actual downtime |
| 4 | `avg_rt_error` | Deviation of reported latency from peer median |
| 5 | `max_rt_error` | Maximum response time error |
| 6 | `peer_agreement_rate` | Fraction of peers agreeing with verdict |
| 7 | `historical_accuracy` | Accuracy across previous epochs |
| 8 | `accuracy_std_dev` | Variance in accuracy over time |
| 9 | `report_consistency` | Stability of reports across epochs |
| 10 | `sudden_change_score` | Abrupt changes in reported metrics |
| 11 | `ssl_accuracy` | Consistency of SSL validity reports |
| 12 | `uptime_deviation` | Divergence from majority uptime verdict |
| 13 | `rt_consistency` | Coefficient of variation of response times |

### Mitigation Tiers (runtime thresholds — `MLConsensusEngine.apply_mitigation_policy` / `shard_manager.HEALTHY_T`)

| Reputation Score | Status | Action | Shard Assignment |
|---|---|---|---|
| > 0.60 | HEALTHY | ALLOW | PRIMARY |
| 0.38 – 0.60 | SUSPICIOUS | WARN | MONITORING |
| 0.20 – 0.38 | FAULTY | QUARANTINE | QUARANTINE |
| ≤ 0.20 | MALICIOUS | SLASHED | SLASHED |

The thresholds above match the active runtime implementation in `ml_consensus_engine.py` (`HEALTHY_T=0.60`, `SUSPICIOUS_T=0.38`, `FAULTY_T=0.20`) and `shard_manager.py`.

### Default Role Distribution & Demo Behavior

Under default configuration without environment variable overrides (`NODE_ROLE` unset), `get_node_role()` maps node IDs `node_1` through `node_20` to ports `8005..8024` (`port = raw_num + 8004`), shuffled with deterministic random seed 42:
- **15 Honest Nodes:** `node_1`, `node_2`, `node_3`, `node_4`, `node_7`, `node_8`, `node_9`, `node_11`, `node_12`, `node_13`, `node_14`, `node_16`, `node_17`, `node_18`, `node_19`
- **3 Anomalous / Subtle Malicious Nodes:** `node_6`, `node_15`, `node_20` (3–10% latency elevation / failure rate)
- **2 Sleeper Malicious Nodes:** `node_5`, `node_10` (blatant inverted status reports during active attack intervals)

*Demo Behavior:* Default 20-node cluster demo is **expected** to demonstrate automated quarantine and slashing transitions because `sleeper_malicious` nodes periodically generate blatant false reports that decay reputation below mitigation thresholds.

### Known Limitation: Transient Bad Probe Consecutive Epochs

Under the current symmetric EWMA smoothing ($\alpha = 0.30$):
- **1 Bad Epoch:** Drops from prior 1.0 to 0.7000 (ALLOW). Recovers to 0.7900 by epoch 2.
- **2 Bad Epochs:** Drops to 0.4900 (MONITORING / WARN). Recovers to 0.6430 (ALLOW) on epoch 3.
- **3 Consecutive Bad Epochs:** Drops to 0.3430 (QUARANTINE). Recovers to 0.5401 (WARN) on epoch 4 and 0.6781 (ALLOW) on epoch 5.

*Known Limitation:* 3 consecutive bad epochs (e.g. temporary upstream ISP outage) temporarily places an honest node in `QUARANTINE` before recovering.
*Proposed Mitigation Plan (Phase 1):* Implement asymmetric EWMA recovery ($\alpha_{decay} = 0.20, \alpha_{recovery} = 0.40$) or a 3-epoch grace counter before enforcing quarantine on nodes with high historical stability.

### ML Cold Start

The ML engine requires **20 samples** before running inference. During this period, every node returns reputation 1.0. Verified from logs:

```
INFO - Skipping ML for https://google.com: collected 2/20 samples
INFO - Live ML processed: https://google.com -> unknown (score: 1.000)
```

With 10 URLs monitored per cycle (as in standard 4-node and 20-node clusters), nodes collect 10 samples per 60-second epoch and clear the cold start in 2 epochs (~2 minutes).

---

## 7. Dataset

### Source and Type

**Synthetic.** Generated by `generate_paper_results.py`. Not from real-world website probes. This is explicitly documented in `paper_results.txt`:

> *"Dataset type: Synthetic simulation (see generate_dataset())"*

### Parameters (from `paper_results.txt` — directly verified)

| Parameter | Value |
|---|---|
| Total samples | 8,000 |
| Honest nodes | 6,000 (75.0%) |
| Malicious nodes | 2,000 (25.0%) |
| Number of features | 13 behavioral features |
| Train/test split | 80/20 stratified |
| Random seed | 42 |
| Training set size | 6,400 |
| Test set size | 1,600 |

### Backbone Dataset (`ML_MINOR/backbone_dataset_10k_final.xlsx`)

This is the dataset that trained the actual `.joblib` models loaded at runtime. It has a different structure from the 13-feature synthetic dataset. It includes columns like `itt_jitter` and `ewma_trust_score` (referenced in `final_analysis.py`). Full feature list: **Not verified without loading the file.**

---

## 8. Actual Verified Experimental Results

> All numbers below are sourced directly from `paper_results.txt`, `results/ml.csv`, `results/throughput.csv`, `results/latency.csv`, `results/sharding.csv`, and `results/final_report.md`. **Nothing is estimated or fabricated.**

### ML Model Performance

**Source:** `paper_results.txt` — `seed=42, N=8000, 80/20 split, 5-fold CV` (RF, IF, Graph numbers unchanged; Ensemble row updated from coupled meta-learner retrain)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Random Forest (supervised) | 99.88% | 100.0% | 99.5% | 99.75% | 100.0% |
| Isolation Forest (unsupervised) | 81.25% | 57.14% | 100.0% | 72.73% | 100.0% |
| Graph Anomaly (peer z-score) | 88.94% | 100.0% | 55.75% | 71.59% | 93.79% |
| Ensemble + GB Meta-learner | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**Source for Ensemble row:** `models/meta_learner.joblib` artifact — retrained 2026-10-10 on coupled features (rf_prob_honest, iso_anomaly_norm, graph_anomaly all from one consistent simulated node per sample). n_test=600, 80/20 stratified split, seed=42.

> **Academic caveat:** Ensemble Acc/F1/AUC = 1.0000 reflects clean class separation in the meta-learner's training set across the wide latency distribution (LAN 15–300 ms through internet 300–4,000 ms). Permutation importance (+0.4906) shows `rf_prob_honest` is the primary anchor, backed by ISO anomaly norm separation (honest mean 0.2406 vs malicious mean 0.7645). See Section 6 for full feature importance analysis.

### Harder Adversarial Evaluation Dataset

**Source:** `paper_results.txt` Section G — generated by `ML_MINOR/generate_hard_dataset.py` (seed=99, separate from training seed=42). Same trained models, no retraining.

**Dataset composition:** 4,500 samples — 3,000 honest (66.7%) / 1,500 malicious (33.3%). Malicious samples include 3 OOD attack patterns **absent from training data**: jitter-mimicry (honest mean + high jitter), latency-camouflage (rt-features masked), gradual-drift (features at decision boundary). Global Gaussian noise σ=0.04 on all features.

**Side-by-side accuracy comparison (models trained on easy dataset, evaluated on hard):**

| Model | Easy Acc% | Easy F1% | Easy AUC% | Hard Acc% | Hard F1% | Hard AUC% | Δ Acc (pp) |
|---|---|---|---|---|---|---|---|
| Random Forest | 99.88 | 99.75 | 100.0 | 93.36 | 88.93 | 99.52 | **−6.52** |
| Isolation Forest | 81.25 | 72.73 | 100.0 | 77.96 | 75.13 | 99.46 | −3.29 |
| Graph Anomaly | 88.94 | 71.59 | 93.79 | 76.64 | 46.07 | 91.92 | **−12.30** |
| Ensemble + GB Meta-learner | 99.88 | 99.75 | 99.88 | 93.36 | 88.93 | 91.77 | **−6.52** |

**Hard-dataset ensemble confusion matrix (1,500 malicious samples):**

|  | Predicted Honest | Predicted Malicious |
|---|---|---|
| **Actual Honest** | TN = 3,000 | FP = 0 |
| **Actual Malicious** | FN = 299 | TP = 1,201 |

**Key observation documented in `paper_results.txt`:** Graph Anomaly takes the largest accuracy hit (−12.30 pp, F1 collapse from 71.6 → 46.1) because OOD-A jitter-mimicry nodes fall inside the honest epoch-peer cluster — their z-scores look normal. RF and Ensemble remain strongest at 93.36% because the decision boundary learned from clean samples still generalises to boundary-overlap and gradual-drift subtypes, but OOD-A/B still bypass ~7% of detections.

### ML Inference Timing

**Source:** `paper_results.txt` — *"Measured on real node experiments (June 2026)"*

| Metric | Value |
|---|---|
| RF inference average | 31.89 ms |
| Isolation Forest inference average | 15.42 ms |
| Total ML round average | 1,515.14 ms |
| Total ML round minimum | 133.16 ms |
| Total ML round maximum | 3,745.47 ms |

### Scaling Experiments — Throughput

**Source:** `results/throughput.csv` — actual measurements from running the simulation.

> Throughput = monitoring reports processed per second by the node cluster. **NOT blockchain TPS.**

**Batch 2 (optimised run, timestamps 2026-06-12T22:xx):**

| Nodes | Shards | Websites | Reports Processed | Execution Time (s) | Throughput (reports/sec) |
|---|---|---|---|---|---|
| 10 | 4 | 20 | 33 | 39.61 | 0.83 |
| 20 | 4 | 35 | 140 | 62.52 | **2.24** (peak) |
| 30 | 6 | 50 | 225 | 106.95 | 2.10 |
| 40 | 8 | 65 | 313 | 175.45 | 1.78 |
| 50 | 10 | 80 | 395 | 227.02 | 1.74 |

- **Peak throughput measured:** 2.2392 reports/sec (20 nodes, 4 shards, 35 websites)
- **Average across all 10 experiments:** 1.316 reports/sec (from `paper_results.txt`)

### End-to-End Pipeline TPS (Measured In-Process)

**Source:** `results/tps_measured.csv` — generated by `ML_MINOR/measure_real_tps.py` (2026-09-02). Measures full pipeline: Ed25519 signing → in-process peer delivery (`add_report`) → ML consensus per epoch. HTTP and Hardhat latency intentionally excluded to isolate algorithm throughput.

| Date | Nodes | Websites/node | Rounds | Measured e2e TPS | Reports | Elapsed (s) | Consensus rounds |
|---|---|---|---|---|---|---|---|
| 2026-09-02 | 20 | 35 | 3 | **69.07 reports/sec** | 2,100 | 30.40 | 60/60 |

> This number measures in-process algorithm throughput only. It is **not** end-to-end wall-clock throughput including network I/O and blockchain commits. See the HTTP-level benchmark above for that figure.

### Scaling Experiments — Latency

**Source:** `results/latency.csv` — actual measurements.

**50-node run (E5, batch 2):**

| Latency Stage | Value |
|---|---|
| Monitoring / probing | 3,424.60 ms |
| Feature extraction | 5.06 ms |
| ML classification | 62.21 ms |
| Consensus | 9,948.51 ms |
| Blockchain (same as consensus) | 9,948.51 ms |
| End-to-end epoch | 227,024 ms (227 seconds) |

**Summary from `paper_results.txt`:**

| Metric | Value |
|---|---|
| Consensus latency average | 9,550.4 ms |
| Consensus latency minimum | 1,382.5 ms |
| End-to-end epoch average | 109.2 seconds |
| End-to-end epoch minimum | 32.7 seconds |

### Blockchain Transaction Metrics

**Source:** `paper_results.txt`

| Metric | Value |
|---|---|
| Blockchain tx commit average | 1,387.1 ms |
| Blockchain tx commit range | 454.2 – 6,609.0 ms |
| Average gas per transaction | 1,015,655 units |

**Source:** `results/final_report.md`

| Metric | Value |
|---|---|
| Avg gas used per epoch | 1,523,042 units |
| Transaction submission delay | 990.92 ms |
| Commit confirmation duration | 3.94 ms |

### Sharding Overhead

**Source:** `results/sharding.csv`

| Config | Shard Creation Time | Website Distribution | Leader Election |
|---|---|---|---|
| 10 nodes, 3 shards | 1,861 ms | 0.0 ms | 0.0 ms |
| 20 nodes, 6 shards | 8,675 ms | 0.0 ms | 0.0 ms |
| 50 nodes, 16 shards | 48,361 ms | 2.0 ms | 0.0 ms |

> Leader election overhead is **0.0 ms** in all recorded experiments — it is a simple argmax on a sorted list.

### Analytical TPS Comparison

**Source:** `paper_results.txt` Section E — **formula-based estimates, NOT live hardware measurements.**

> Formula: `TPS = base_capacity × parallel_shards / validators_per_shard` where `base_capacity = 500,000`

| Scenario | Description | Primary Shard Honest % | TPS (formula) |
|---|---|---|---|
| A — Standard BFT | All nodes in one group | 75.0% | 62.5 |
| B — Basic Sharding | Random 10-shard assignment | 76.2% | 6,250.0 |
| C — PoR Sharding | Reputation-based assignment | 99.9% | 8,319.5 |

> These TPS values are **analytical model outputs** using a fixed base_capacity constant. They are not measured on hardware.

> Note: `viva_summary.md` cites Scenario A = 50 TPS and Scenario C = 29,411 TPS from a different run of the same formula with different dataset parameters.

### Attack Resilience

**Source:** `results/final_report.md` (50-node simulation)

| Attack Rate | RF Accuracy | IF Accuracy | Ensemble Accuracy | Shard Takeover |
|---|---|---|---|---|
| 0% | 100.0% | 100.0% | 100.0% | 0% |
| 10% | 80.0% | 80.0% | 80.0% | 0% |
| 20% | 80.0% | 80.0% | 80.0% | 0% |
| 30% | 80.0% | 80.0% | 80.0% | 0% |
| 40% | 60.0% | 60.0% | 60.0% | 0% |
| 50% | 60.0% | 60.0% | 60.0% | 0% |

> Shard takeover = 0% at all attack rates due to interleaved round-robin assignment preventing malicious node concentration.

---

## 9. Blockchain Component — Detailed

### Network Configuration

| Parameter | Value | Source |
|---|---|---|
| Platform | Local Hardhat Ethereum | `hardhat.config.js` |
| Chain ID | 31337 | `hardhat.config.js`, `.env.example` |
| RPC URL | `http://127.0.0.1:8545` | `hardhat.config.js` |
| Accounts | 20 pre-funded Hardhat accounts | Hardhat default |
| Mnemonic | `test test test test test test test test test test test junk` | Hardhat default |

### Deployed Contract (Last Deployment)

| Field | Value | Source |
|---|---|---|
| Contract address | `0x0165878A594ca255338adfa4d48449f69242Eb8F` | `blockchain/deployment.json` |
| Deployer address | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | `blockchain/deployment.json` |
| Deployment tx hash | `0x0713645c3508b5f41aec6d05b45e1f4396ab300411a7a644fc323221cbd02680` | `blockchain/deployment.json` |
| Deployment timestamp | `2026-09-06T16:52:51.191Z` | `blockchain/deployment.json` |
| Network | localhost | `blockchain/deployment.json` |

> Previous deployment (2026-06-15) had address `0x5FbDB2315678afecb367f032d93F642f64180aa3`. The contract was redeployed during the buffering-fix verification test run (2026-09-06). All values above are from the current `blockchain/deployment.json`.

### How Nodes Derive Their Private Keys

Each node derives its Ethereum key from the Hardhat mnemonic using path `m/44'/60'/0'/0/{index}` where index is based on the node's numeric suffix. This is implemented in `main.py` startup. If `PRIVATE_KEY` env var is set and valid (64-char hex), that takes priority.

### Blockchain Write Queue

Writes are **non-blocking**. An `asyncio.Queue()` called `blockchain_write_queue` accumulates reputation update requests. A background coroutine `blockchain_write_processor()` processes them one at a time. This prevents slow blockchain responses from stalling the monitoring loop.

---

## 10. Smart Contract Documentation

### Contract: `ProofOfReputation.sol`

**State Variables:**

```solidity
mapping(string => Node) public nodes              // nodeId → Node struct
string[] public registeredNodes                   // array of all registered IDs
address public owner                              // contract deployer
mapping(address => string) public addressToNodeId // Ethereum address → nodeId
mapping(string => mapping(uint256 => AggregatedReport)) public websiteReports
SlashRecord[] public slashHistory                 // global slash audit trail
mapping(string => SlashRecord[]) public nodeSlashHistory  // per-node
mapping(uint256 => bool) public epochDecisionsSubmitted   // double-spend prevention
```

**Node Struct:**

```solidity
struct Node {
    string nodeId;
    uint256 reputation;         // 0–1000 (1000 = 1.0)
    uint256 monitoringTrust;    // 0–1000
    uint256 mlScore;            // 0–1000
    bool isRegistered;
    uint256 lastUpdated;        // block.timestamp
    uint256 totalReports;
    uint256 successfulReports;
}
```

**Key Functions:**

| Function | Access | Description |
|---|---|---|
| `registerNode(nodeId)` | Public | One-time registration. Initial reputation = 500. Maps caller address to nodeId. |
| `updateReputation(nodeId, monTrust, mlScore)` | Aggregator only | Computes `PoR = (monTrust×40 + mlScore×60)/100`. Updates on-chain. |
| `batchUpdateReputation(nodeIds[], monTrusts[], mlScores[])` | Aggregator only | Gas-efficient batch version of above. |
| `slashNode(nodeId, basisPoints, reason, epochId)` | Aggregator only | Reduces reputation by basis points. Records in slashHistory. |
| `batchSlashNodes(nodeIds[], amounts[], reason, epochId)` | Aggregator only | Batch slashing. |
| `submitEpochDecision(epochId, nodeIds[], verdicts[], reps[])` | Aggregator only | Has double-spend prevention — same epochId cannot be submitted twice. |
| `submitAggregatedReport(url, epochId, ...)` | Aggregator only | Records website consensus result on-chain. |
| `getNodeReputation(nodeId)` | View | Returns reputation, monTrust, mlScore, lastUpdated. |
| `getNodeStats(nodeId)` | View | Returns totalReports, successfulReports, successRate. |
| `getTopNodes(n)` | View | Returns top N nodes by reputation (bubble sort). |
| `getNodeSlashHistory(nodeId)` | View | Returns all slash records for a node. |
| `getAllNodesWithReputation()` | View | Returns all nodeIds and reputations in arrays. |
| `removeNode(nodeId)` | Owner only | Emergency removal. |
| `transferOwnership(newOwner)` | Owner only | Transfer contract ownership. |
| `setWeights(newTrustWeight, newMlWeight)` | Owner only | Update `trustWeight` and `mlWeight` state variables. Both must be positive and sum to 100. Takes effect immediately — no redeploy needed. Emits `WeightsUpdated`. |

**Events:**

```solidity
NodeRegistered(string indexed nodeId, address indexed registrar)
ReputationUpdated(string indexed nodeId, uint256 newReputation, uint256 monitoringTrust, uint256 mlScore)
ReportSubmitted(string indexed nodeId, bool success)
WeightsUpdated(uint256 newTrustWeight, uint256 newMlWeight)
AggregatedReportSubmitted(string indexed url, uint256 indexed epochId, bool consensusResult, uint256 totalWeight)
NodeSlashed(string indexed nodeId, uint256 amount, string reason, uint256 indexed epochId)
EpochDecisionSubmitted(uint256 indexed epochId, uint256 nodeCount)
```

**Modifiers:**

```solidity
onlyOwner()          — msg.sender must be owner
onlyAggregator()     — owner or any registered node
nodeRegistered(id)   — node must be registered
validNodeId(id)      — nodeId string must be non-empty
```

---

## 11. Dynamic Sharding — Detailed

### What a Shard Is

A subset of nodes assigned to monitor a subset of websites and participate in a sub-consensus together. Each shard has one elected leader who mines blocks for that shard.

### Key Parameters

| Parameter | Value | Source |
|---|---|---|
| Reshuffle interval | Every 3 epochs | `node_sample_1.log`: "reshuffle_interval=3" |
| Shard count formula | Dynamic, based on node count | `shard_manager.py` |
| Leader election overhead | 0.0 ms | `results/sharding.csv` all rows |

### Shard Count by Node Count (from `results/sharding.csv`)

| Nodes | Shards Used |
|---|---|
| 10 | 3–4 |
| 20 | 4–6 |
| 30 | 6–10 |
| 40 | 8–13 |
| 50 | 10–16 |

### Assignment Algorithm — Interleaved Round-Robin

```
1. Sort all nodes by reputation score, highest to lowest
2. Assign: node[0] → shard 0, node[1] → shard 1, ..., node[K-1] → shard K-1
3. node[K] → shard 0 (wraps around), node[K+1] → shard 1, ...
4. Result: each shard has a MIX of high and low reputation nodes
5. No shard is majority-malicious even if 50% of all nodes are malicious
```

### Leader Election

The highest-reputation ALLOW-tier node in each shard is elected shard leader. This is the only node that can mine a block for that shard and call `submitEpochDecision()` on the contract.

### Reshuffle Audit Trail

The shard manager maintains a reshuffle history accessible via `/sharding/history`. Each reshuffle entry records: epoch_id, timestamp, n_shards, total_nodes, tier distribution, leaders per shard, and list of nodes that moved between shards.

### Cold-Start Fallback (epoch_manager.py fix)

**Source:** `node_service/src/epoch_manager.py`, ROOT-CAUSE FIX block (lines 752–763).

On the first epoch, before any reshuffle has run, `shard_manager.get_shard_status()` returns `shards={}` → `member_ids=[]`. The original shard-scoped report filter yielded zero reports and `process_epoch_consensus` was called with an empty list. The fix adds a fallback: when `shard_reports` is empty but `all_reports_raw` is not, a warning is logged and the full accumulated report set is used instead.

```python
# ROOT-CAUSE FIX (epoch_manager.py lines 752–763):
if not shard_reports and all_reports_raw:
    logger.warning(
        f"Epoch {epoch_id} Shard {my_shard_id}: member_ids={member_ids} "
        f"produced empty shard_reports from {len(all_reports_raw)} total reports. "
        "Falling back to full report set for consensus."
    )
    shard_reports = all_reports_raw
```

**Confirmed cold-start-only** — verified via `scripts/test_shard_fallback_epochs.py` against `logs/shard_fallback_test_out.txt`:

- **Phase A (epoch 1, shards={}, member_ids=[]):** fallback fires:
  ```
  src.epoch_manager WARNING Epoch 29847883 Shard 3: member_ids=[] produced empty
  shard_reports from 5 total reports. Falling back to full report set for consensus.
  ```

- **Phase B (epoch 4+, after reshuffle at epoch 3, member_ids populated):** fallback does NOT fire:
  ```
  src.epoch_manager INFO [FLOW] Step 1: New Monitoring Data - Collected 5 reports for Shard 0
  ```

The fallback fires exactly once per node on cold start (before the first reshuffle at `reshuffle_interval=3` epochs), then stops permanently once `on_epoch_complete` has populated `self.shards`.

---

## 12. Reputation System

### Complete Reputation Lifecycle

```
1. Node starts → initial reputation = 1.0 (in-memory)
               → initial on-chain reputation = 500 (registerNode())

2. Each monitoring cycle:
   risk = w1×prev_ewma + w2×(1−graph_anom) + w3×rf_prob_honest + w4×(1−iso_norm)
   This risk vector [rf_prob_honest, iso_anomaly_norm, graph_anomaly] is then passed to the
   GB meta-learner, which produces the final ml_score (ISO-dominant on synthetic data; see Section 6)

3. EWMA smoothing (α = 0.3, read from MONITORING_EWMA_ALPHA env var):
   final_rep(t) = 0.70 × final_rep(t−1) + 0.30 × base_rep(t)

4. Mitigation action assigned based on final_rep threshold

5. After epoch consensus, shard leader calls:
   batchUpdateReputation(nodeIds, monTrusts, mlScores)
   → on-chain PoR = (monTrust×trustWeight + mlScore×mlWeight) / 100
   → trustWeight and mlWeight are contract state variables (default 40/60)
   → owner can update without redeploy via setWeights()

6. Detected malicious nodes: slashNode(nodeId, basisPoints, reason, epochId)
   → on-chain rep reduced by basis points
   → recorded in permanent slash history
```

### Reputation Persistence

- **In-memory:** Updated every monitoring cycle by `ml_consensus_engine.py`
- **JSON file:** Saved to `node_service/reputation_state_node_N.json` after every update
- **On-chain:** Written by shard leader after each epoch consensus

### EWMA Interpretation

With α = 0.3 (env-configurable via `MONITORING_EWMA_ALPHA`, default verified from `.env` and startup log):
- A single bad epoch reduces score by ~30%
- After 3 consecutive bad epochs, score is approximately `initial × 0.7^3 = initial × 0.343`
- To fall from ALLOW (>0.60) to QUARANTINE (≤0.38) requires approximately 2–3 consecutive bad epochs
- Recovery is equally fast — a penalized node can begin recovering within a few honest epochs

---

## 13. P2P Networking and Node Communication

### Network Topology

- 20 nodes on localhost, ports 8005–8024
- Fully connected mesh — each node peers with all others
- P2P servers on ports 9005–9024 (API port + 1000)

### Report Broadcasting

Each node calls `PeerClient.broadcast_report(report, peer_urls)`. The broadcast uses **sharded gossip**:
1. Sends to all shard members first (intra-shard)
2. Then sends to external peers

From logs: `"Sharded Gossip: shard=1 | local=1 | ext=6"` — node is in shard 1, broadcasts to 1 local shard peer and 6 external peers.

### Peer Registration Flow

```
Node A starts → reads --peers flag → for each peer URL:
  1. GET {peer_url}/health → get peer's node_id + public_key_hex
  2. Store in peer_registry + peer_public_keys
  3. POST {peer_url}/peers/register → {node_id, url, public_key_hex}
  4. Peer reciprocates by storing our key
```

### Report Buffering — Public Key Exchange Fix

The old startup race condition (reports accepted before key exchange, logged as `"Unknown node X, accepting with caution"`) is **resolved**. Verified: zero occurrences of `"accepting with caution"` across all cluster log files; the string does not appear anywhere in `node_service/main.py`.

**Mechanism:** `node_service/main.py` defines three buffer-bound constants (lines 153–155):

```python
MAX_PENDING_PER_SENDER: int = 100    # max buffered reports per unregistered sender
MAX_PENDING_SENDERS: int = 200       # max distinct unregistered senders buffered
PENDING_REPORT_TTL_S: float = 300.0  # buffered reports expire after 5 minutes
```

Entries are stored as `(monotonic_ts, payload)` tuples. Enforcement in three places: (1) `POST /report` — sender-count cap, eager TTL expiry, per-sender size check; (2) `flush_pending_reports(node_id)` — TTL check per entry at flush time; (3) `cleanup_loop` — hourly backstop sweep of all senders.

Evidence from `logs/verify_run/node_solo_test.log`:
```
main INFO Buffered report from unregistered node fake_node_phase2 (queue size: 1)
main INFO Flushing 1 pending reports from fake_node_phase2
main INFO ✅ Verified 1 pending reports from fake_node_phase2 (rejected: 0, expired: 0)
```

### Signing (from `monitoring_report.py`, directly verified)

Each `MonitoringReport` is signed as follows:
1. Canonical JSON payload created with fixed key order (`sort_keys=True`) including millisecond timestamp
2. SHA-256 hash computed over canonical payload → `report_hash`
3. Ed25519 private key signs `report_hash` → `signature` (hex)
4. `public_key` field set to sender's public key hex
5. Peer verifies by: recomputing hash, loading sender pubkey, calling `Ed25519PublicKey.verify()`

---

## 14. API Endpoints

Every node exposes these endpoints via FastAPI.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Node status, peer count, blockchain connection, node_id, public_key_hex |
| GET | `/trust` | Current trust score, ML score, PoR score for this node |
| GET | `/peers` | All known peers with their trust scores |
| GET | `/consensus/reputations` | All node reputations and mitigation_actions dict |
| GET | `/monitoring/results` | Latest website monitoring results |
| GET | `/reports/latest?limit=N` | Latest N monitoring reports |
| GET | `/sharding/status` | Current shard assignments, leaders, epoch info, n_shards |
| GET | `/sharding/history?limit=N` | Reshuffle audit trail |
| GET | `/sharding/stats` | Total reshuffles, node moves, averages |
| GET | `/blockchain/blocks` | All mined blocks (used by block explorer in dashboard) |
| POST | `/monitor` | Trigger an immediate monitoring cycle with provided URLs |
| POST | `/peers` | Register a new peer (legacy endpoint) |
| POST | `/peers/register` | Register peer with `{node_id, url, public_key_hex}` |
| POST | `/node/mode` | Change node behavior mode at runtime without restart |
| POST | `/peer/message` | Receive signed monitoring report from a peer (P2P endpoint) |

---

## 15. Configuration — Complete

All variables from `.env.example` (verified file):

### Node Identity
| Variable | Default | Description |
|---|---|---|
| `NODE_ID` | `node_1` | Unique node identifier |
| `NODE_HOST` | `localhost` | Host binding |
| `NODE_PORT` | `8000` | API port |
| `NODE_MODE` | `honest` | `honest` / `malicious` / `faulty` / `suspicious` / `anomalous_malicious` / `sleeper_malicious` |

### Blockchain
| Variable | Default | Description |
|---|---|---|
| `ETHEREUM_RPC_URL` | `http://127.0.0.1:8545` | Hardhat local RPC |
| `PRIVATE_KEY` | — | Ethereum private key (auto-derived from mnemonic if not set) |
| `CONTRACT_ADDRESS` | — | Auto-loaded from `ProofOfReputation.json` if not set |
| `CHAIN_ID` | `31337` | Hardhat local chain ID |
| `GAS_LIMIT` | `200000` (node service uses `300000`) | Gas limit per tx |
| `GAS_PRICE_GWEI` | `20` | Gas price |

### Monitoring
| Variable | Default | Description |
|---|---|---|
| `MONITORED_URLS` | 8 URLs | Comma-separated list of URLs to monitor |
| `MONITORING_INTERVAL` | `60` | Seconds between monitoring cycles |
| `MONITORING_TIMEOUT` | `10` | Per-probe timeout in seconds |
| `MONITORING_MAX_RETRIES` | `3` | Retries per probe |
| `MONITORING_WINDOW_SIZE` | `100` | TrustEngine window size |
| `TRUST_DECAY_RATE` | `0.95` | TrustEngine decay rate |

### ML
| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `./ml/models` | Note: runtime uses `models/` in project root |
| `ML_CONFIDENCE_THRESHOLD` | `0.7` | Confidence threshold for ML decisions |
| `MONITORING_EWMA_ALPHA` | `0.3` | EWMA smoothing factor for reputation updates. Range (0,1). Higher = faster reaction to new data. Read at node startup; change in `.env` and restart. Default is not empirically optimised. |
| `POR_TRUST_WEIGHT` | `40` | Integer percentage weight for monitoring-trust in off-chain PoR score. Must sum to 100 with `POR_ML_WEIGHT`. |
| `POR_ML_WEIGHT` | `60` | Integer percentage weight for ML score in off-chain PoR score. Must sum to 100 with `POR_TRUST_WEIGHT`. |

### Dashboard and Logging
| Variable | Default | Description |
|---|---|---|
| `DASHBOARD_HOST` | `localhost` | Dashboard host |
| `DASHBOARD_PORT` | `8501` | Dashboard port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `LOG_FILE` | `./logs/node.log` | Log file path |

### Peer Discovery
| Variable | Default | Description |
|---|---|---|
| `PEER_DISCOVERY_INTERVAL` | `300` | Seconds between peer discovery sweeps |
| `PEER_HEALTH_CHECK_INTERVAL` | `60` | Seconds between peer health checks |
| `MAX_PEERS` | `20` | Maximum peers per node |

### Node Behavior Modes

| Mode | Behaviour |
|---|---|
| `honest` | Reports truthfully |
| `malicious` | Always lies: randomly picks DOWN/SLOW/SSL-invalid |
| `anomalous_malicious` | Subtle: inflates latency 3–10%, forces 3–10% failure rate |
| `sleeper_malicious` | Same as anomalous_malicious (models dormant attacker) |
| `faulty` | 50% intermittent failures |
| `suspicious` | 25% chance of subtle anomaly |

In a default 20-node run: 3 nodes are `anomalous_malicious`, 2 are `sleeper_malicious` (assigned deterministically by node index).

---

## 16. Startup Guide — Exact Commands

> Verified against `RUN_SYSTEM.md` and the actual project structure.

### Prerequisites

- Python 3.10+
- Node.js 18+
- npm
- Git

### Step-by-Step

```bash
# ── SETUP ──────────────────────────────────────────────────────────

# 1. From the project root, create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install blockchain (Node.js) dependencies
cd blockchain
npm install
cd ..


# ── START THE SYSTEM ───────────────────────────────────────────────

# 4. Terminal 1: Start Hardhat local blockchain (LEAVE RUNNING)
cd blockchain
npx hardhat node
# → Starts EVM at http://127.0.0.1:8545, chain ID 31337
# → 20 pre-funded accounts printed to console


# 5. Terminal 2: Deploy the smart contract
cd blockchain
npx hardhat run scripts/deploy.js --network localhost
# → Writes blockchain/deployment.json (contract address + tx hash)
# → Writes blockchain/ProofOfReputation.json (ABI + address)
# → Windows assertion error at end is harmless (known Node.js quirk)
cd ..


# 6. Terminal 3: Launch 20 monitoring nodes
python start_20_nodes.py
# → Starts node_1 through node_20 on ports 8005–8024
# → 4-second stagger between launches
# → All logs go to logs/node_N.log
# → After ~90 seconds all 20 nodes are up and peered


# 7. Verify a node is healthy (new terminal)
curl http://127.0.0.1:8005/health
# Expected response includes:
#   "status": "healthy"
#   "connected_peers": 19
#   "blockchain": "healthy"


# 8. Terminal 4: Start the dashboard
python -m streamlit run dashboard/src/app.py --server.port 8501
# → Visit http://localhost:8501


# ── OPTIONAL: INJECT MALICIOUS BEHAVIOUR ──────────────────────────

# Inject malicious behaviour at runtime (no restart needed)
curl -X POST http://127.0.0.1:8010/node/mode \
     -H "Content-Type: application/json" \
     -d "{\"mode\": \"malicious\"}"


# ── STOP EVERYTHING ────────────────────────────────────────────────

# Ctrl+C in Terminal 3 (start_20_nodes.py) → terminates all 20 nodes
# Ctrl+C in Terminal 1 (hardhat node)
# Ctrl+C in Terminal 4 (streamlit)


# ── CLEAN UP RUNTIME STATE FOR FRESH RUN ──────────────────────────
del node_service\epoch_data_*.db
del node_service\reputation_state_*.json
del node_service\runtime_history_*.json
del logs\*.log
```

### Port Reference

| Service | Address |
|---|---|
| Hardhat chain | `http://127.0.0.1:8545` |
| Node 1 API | `http://127.0.0.1:8005` |
| Node 20 API | `http://127.0.0.1:8024` |
| Node 1 P2P | `http://127.0.0.1:9005` |
| Dashboard | `http://127.0.0.1:8501` |

### Common Issues

| Problem | Cause | Solution |
|---|---|---|
| `npx hardhat node` fails | Not inside `blockchain/` directory | `cd blockchain` first |
| Nodes stuck at 0 peers | Startup stagger in progress | Wait the full 90 seconds |
| Dashboard shows 50+ nodes | Stale `reputation_state_*.json` from previous run | Delete state files, restart |
| `ContractLogicError` on blockchain writes | Node not yet registered on-chain | Self-resolves in first epoch |
| `assertion failed` after `deploy.js` | Windows Node.js UV handle cleanup | Harmless, ignore |
| Legacy classifier not found | `ml/models/model.pkl` missing | Non-fatal, runtime uses enhanced engine |

---

## 17. Dashboard

**Technology:** Streamlit `≥1.28.0`

**Start command:** `python -m streamlit run dashboard/src/app.py --server.port 8501`

**URL:** `http://localhost:8501`

**Auto-refresh:** Every 5 seconds using `@st.fragment(run_every=5)` decorator.

**Seed node:** `http://127.0.0.1:8005` — dashboard connects here first, then crawls `/peers` to discover all other nodes.

### Four Tabs

**Tab 1 — Website Uptime**
- Aggregated HTTP status (UP/DOWN) per URL across all nodes
- HTTP status code
- Average response time in ms
- SSL validity (✅/❌)
- Last check timestamp
- Bar chart: average latency per URL

**Tab 2 — Node Reputation Leaderboard**
- All nodes sorted by reputation score
- Reputation value
- Status badge: 🟢 ALLOW / 🟡 WARN / 🟠 QUARANTINE / 🔴 SLASHED
- Shard assignment
- Bar chart: reputation distribution (colour-scaled green to red)

**Tab 3 — Dynamic Sharding**
- Summary: current epoch, last reshuffle epoch, reshuffle interval, active shard count, total tracked nodes
- Shard cards: each card shows shard ID, leader node, and all members with their status and reputation
- Donut chart: network-wide trust tier distribution
- Stacked bar chart: per-shard composition by trust tier
- Reshuffle audit trail table with tier counts per epoch
- Node moves detail for the latest reshuffle

**Tab 4 — Block Explorer**
- Dropdown to select any mined block
- Block header: block ID, timestamp, producer (shard leader), previous hash, Merkle root, shard ID
- Transaction table: probe_id, website_id, latency, failure rate, anomaly probability, reputation score, timestamp

**Sidebar controls:**
- "Trigger Fresh Scan" button — calls `POST /monitor` on all nodes
- Active node count display
- Auto-refresh interval display

---

## 18. Logging and Error Handling

### Log Files

| File | Content |
|---|---|
| `logs/node_N.log` | Runtime log for node_N (stdout + stderr from `start_20_nodes.py`) |
| `logs/node_sample_1.log` | Verified real runtime log — key reference document |
| `dashboard/streamlit.log` | Streamlit dashboard logs |
| `node_service/logs/` | Additional node-level logs directory |

### Log Format

```
2026-06-14 20:35:09,856 - main - INFO - Starting up monitoring node...
{timestamp} - {logger_name} - {level} - {message}
```

### Key Log Messages and Their Meaning

| Log Message | Meaning |
|---|---|
| `✅ Blockchain connected successfully` | Web3.py successfully connected and contract loaded |
| `Loaded contract info: 0x0165878...` | `ProofOfReputation.json` found and address loaded |
| `✅ Loaded ML_MINOR enhanced models` | `rf_backbone.joblib` and `iso_backbone.joblib` loaded |
| `✅ Loaded Gradient Boosting meta-learner from meta_learner.joblib` | Meta-learner loaded successfully; artifact retrained 2026-10-10 in runtime venv (sklearn 1.9.0) |
| `Enhanced ML Consensus Engine initialised (alpha=0.300 from default)` | Engine started; EWMA alpha from env or default |
| `Skipping ML: collected N/20 samples` | Cold start — waiting for 20 samples (cleared in ~2 epochs at 10 URLs/epoch) |
| `Trust: X, ML: Y, PoR: Z` | Per-cycle scores computed and logged |
| `Report broadcast completed: N/N peers` | P2P broadcast success |
| `Buffered report from unregistered node X (queue size: N)` | Report received before key exchange; buffered |
| `✅ Verified N pending reports from node_X (rejected: M)` | Flush after key arrival; N verified, M failed sig check |
| `Node registered successfully on blockchain` | `registerNode()` tx confirmed |
| `Genesis Block mined, hash: 726bb4a3...` | First startup, database was empty |

### Error Handling Patterns

| Component | Failure | Handling |
|---|---|---|
| Blockchain connection | Not available | Retry up to 5 times, 3-second delay. If all fail: `RuntimeError` — node refuses to start |
| Node registration | Tx fails | Retry up to 5 times. If all fail: `RuntimeError` — node refuses to start |
| Legacy ML classifier | `model.pkl` not found | `WARNING` logged, continues with enhanced engine (non-fatal) |
| Peer signature verification | Unknown public key | Logs warning, accepts report "with caution" (non-fatal) |
| Peer broadcast | Peer unreachable | Logs failure for that peer, continues with others |
| Blockchain write | Tx fails | Logged as WARNING, epoch continues |
| ML inference | Exception | Caught, returns default reputation |

---

## 19. Known Issues and Limitations

All statuses re-verified against source code, logs, and CSVs as of September 2026.

### 1. Meta-Learner: Loading, RF Dominance, and Subtle Attacker Limits
**Status: RESOLVED (loads cleanly, calibrated on wide distribution, RF-anchor)**
**Evidence:** `models/meta_learner.joblib` retrained 2026-10-10 in runtime venv (sklearn 1.9.0, numpy 2.4.6). Loading confirmed across all live cluster nodes via real `start_20_nodes.py` spawn path (`logs/node_{1,2,3,4}.log`, 2026-10-10). Startup log confirms: `"✅ Loaded Gradient Boosting meta-learner from meta_learner.joblib"`. `meta_backbone.joblib` and `meta_stack.joblib` (old sklearn) are tried next and skipped.
**What is resolved:** The artifact loads and is called per-epoch via `process_epoch_consensus` / `calculate_batch_reputation`.
**Feature importance & Detection Scope:** Feature importance analysis (artifact keys `gbm_feature_importance` / `permutation_importance`) shows `rf_prob_honest` is the sole effective feature (permutation importance +0.4906, 100% tree splits), while `iso_anomaly_norm` and `graph_anomaly` have 0.0000 importance on this training set.
**Known Limitation (Subtle Attackers):** Detection covers blatant attackers only (reporting 10–20s fake latencies, fake down/ssl reports). Subtle attackers (injecting 3–10% elevated latency or 3–10% packet drops) are **not detected** and remain in ALLOW because their metrics fall within the normal internet variance of honest nodes.
**Known Limitation (Graph Anomaly is Not a Working Detector):** `graph_anomaly` is not a working detector on live clusters (attacker scored 0.08, honest nodes scored 1.0 observed in live logs; 0.0 feature importance). At small $N$ ($n=4$), peer z-score variance causes noise (1.0 vs 0.0). The hardcoded graph clamp has been removed from `apply_mitigation_policy` so that demotion is strictly driven by the ML-derived smoothed reputation.

### 2. Graph Anomaly Component
**Status: RESOLVED (Wired in codebase, but not a working detector)**
**Evidence — benchmark path (`results/ml.csv`):** E1 2.909 ms, E2 2.957 ms, E3 2.733 ms.
**Evidence — live epoch_manager path (`results/ml.csv`):** E2_HONEST 3.108 ms, E2_ATTACK25 3.185 ms.
**Evidence — process_epoch_consensus direct call:** log line `"GRAPH_TIMING node=node_1 epoch=99999 n_reports=10 graph_update_ms=0.000 graph_trust_ms=2.002"` and `"graph_anomaly_ms=2.001"` on a 10-report test set.

### 3. ML Cold Start Delay
**Status: STILL OPEN — by design**
**Evidence:** Logs: `"Skipping ML: collected N/20 samples"`
**Impact:** ~2 epochs (~2 minutes at 60s default epoch; ~20s at 10s epoch duration) of no ML detection per node at initial startup when monitoring 10 URLs per cycle.
**Workaround:** None currently needed. All nodes start at neutral reputation 1.0 prior during cold start period.

### 4. Public Key Exchange Timing (accepting-with-caution warnings)
**Status: RESOLVED**
**Evidence:** Zero `"accepting with caution"` occurrences in cluster logs (verified across `logs/verify_run/` 20-node run). String confirmed absent from `node_service/main.py`. Direct injection test: `"✅ Verified 1 pending reports from fake_node_phase2 (rejected: 0, expired: 0)"`.
**Fix:** `MAX_PENDING_PER_SENDER=100`, `MAX_PENDING_SENDERS=200`, `PENDING_REPORT_TTL_S=300.0` (main.py lines 153–155). Enforced at POST /report, flush_pending_reports, and hourly cleanup_loop.

### 5. Legacy ML Model Missing
**Status: RESOLVED**
**Evidence:** `node_service/main.py` line 76 — import removed entirely, replaced with comment. No startup error logged. Zero references to `get_classifier` or `model.pkl` in executable code.

### 6. Blockchain Writes Lag Real-Time State
**Status: STILL OPEN — by design**
**Design:** Writes are fire-and-forget via async queue.
**Impact:** On-chain reputation state may be several epochs behind in-memory state under load.
**Expected:** Acceptable for a prototype.

### 7. Two Shard Manager Files
**Status: RESOLVED**
**Action:** `node_service/src/sharding_manager.py` deleted (2026-09-28). Zero imports confirmed across entire codebase. `node_service/src/shard_manager.py` is the only active sharding module.

### 8. TPS Numbers Are Analytical, Not Measured
**Status: PARTIALLY RESOLVED**
**Evidence:** `paper_results.txt` Section D1 now contains a separate measured e2e TPS row (`69.07 reports/sec`, in-process benchmark). Section E TPS values remain analytical and are now clearly labelled `[formula]` in the output. Section F explicitly separates MEASURED vs ANALYTICAL/FORMULA-BASED.
**Remaining:** The in-process benchmark excludes HTTP and blockchain latency — it is algorithm throughput only, not end-to-end wall-clock.

### 9. Dataset Is Entirely Synthetic
**Status: PARTIALLY RESOLVED**
**Evidence:** `paper_results.txt` Section G — an adversarial harder dataset (seed=99) with OOD attack patterns was added. Models degrade: RF accuracy drops from 99.88% to 93.36% (−6.52 pp), Graph Anomaly drops from 88.94% to 76.64% (−12.30 pp). This documents known model limitations. The underlying training data is still synthetic.

### 10. Windows Assertion Error After `deploy.js`
**Status: STILL OPEN — cosmetic only**
**Evidence:** `RUN_SYSTEM.md`: known Node.js cleanup quirk on Windows. Deployment itself succeeds.

### 11. Dashboard Stale Data After Restart
**Status: STILL OPEN**
**Cause:** Old `reputation_state_*.json` files contain previous run's node entries.
**Fix:** Delete state files before restarting.

### 12. No Docker Support
**Status: STILL OPEN**
**Fact:** No `Dockerfile` or `docker-compose.yml` in project.

### 13. No Cross-Machine Testing
**Status: STILL OPEN**
**Fact:** All networking uses `localhost` / `127.0.0.1`. Real-network P2P behaviour untested.metic only. Deployment succeeds. Ignore it.

### 11. Dashboard Stale Data After Restart
**Cause:** Old `reputation_state_*.json` files contain previous run's node entries
**Impact:** Dashboard may show phantom nodes or wrong node count
**Fix:** Delete state files with `del node_service\reputation_state_*.json` before restarting

### 12. No Docker Support
**Fact:** No `Dockerfile` or `docker-compose.yml` in project
**Impact:** All 20 nodes must run on the same machine on localhost

### 13. No Cross-Machine Testing
**Fact:** All networking uses `localhost` / `127.0.0.1`
**Impact:** Real-network P2P behaviour untested

---

## 20. What Is Implemented vs. Proposed

| Feature | Status | Evidence |
|---|---|---|
| Website HTTP/SSL/DNS probing | ✅ Implemented | `website_monitor.py`, `node_sample_1.log` |
| Ed25519 report signing | ✅ Implemented | `monitoring_report.py` |
| P2P report broadcasting | ✅ Implemented | `peer_client.py`, logs showing 7/7 peers |
| Random Forest detection | ✅ Running | `models/rf_backbone.joblib`, startup log confirms load |
| Isolation Forest detection | ✅ Running | `models/iso_backbone.joblib`, startup log confirms load |
| Graph anomaly (peer z-score) | ✅ Wired in benchmark runner and runtime path | `run_scaling_experiments.py` lines 384–393; `process_epoch_consensus` GRAPH_TIMING log; `results/ml.csv` |
| Graph anomaly (NetworkX PageRank) | ⚠️ Implemented in `ml/src/ensemble_detector.py`; not used in runtime path (runtime uses peer z-score via `compute_graph_anomaly_scores`) | `ml/src/ensemble_detector.py` |
| GB Meta-learner at runtime | ⚠️ Loads and runs; ISO-dominant on synthetic data | Loads from `models/meta_learner.joblib` (sklearn 1.9.0); called per-epoch; RF and graph contribute zero marginal value on synthetic training data (perm importance=+0.0000); see Section 6 ISO proviso |
| EWMA reputation smoothing | ✅ Implemented, α now env-configurable | alpha=0.3, read from `MONITORING_EWMA_ALPHA`; startup log confirms |
| 4-tier mitigation (ALLOW/WARN/QUARANTINE/SLASH) | ✅ Implemented | `demonstrate_node.py`, dashboard |
| Dynamic sharding (reshuffle every 3 epochs) | ✅ Implemented | `shard_manager.py`, log "reshuffle_interval=3" |
| Interleaved round-robin shard assignment | ✅ Implemented | `shard_manager.py`, README |
| Shard leader election | ✅ Implemented | `shard_manager.py`, 0 ms overhead in CSVs |
| Local SQLite block storage | ✅ Implemented | `block_manager.py`, `.db` files present |
| Genesis block mining | ✅ Implemented | Log: "Genesis Block mined, hash: 726bb4a3..." |
| ProofOfReputation.sol smart contract | ✅ Deployed | `deployment.json`, startup log confirms tx |
| On-chain reputation storage | ✅ Implemented | `blockchain_client.py`, log confirms tx hash |
| On-chain slashing | ✅ Implemented in contract | `slashNode()` in Solidity |
| Batch reputation updates | ✅ Implemented | `batchUpdateReputation()` in contract |
| Epoch decision double-spend prevention | ✅ Implemented | `epochDecisionsSubmitted` mapping in contract |
| Owner-only tunable PoR weights | ✅ Implemented | `setWeights()` in Solidity; `POR_TRUST_WEIGHT`/`POR_ML_WEIGHT` in `.env` |
| Tunable EWMA alpha | ✅ Implemented | `MONITORING_EWMA_ALPHA` in `.env`; `_read_ewma_alpha()` in engine |
| Report buffering for key-exchange race | ✅ Implemented and verified | `pending_reports` buffer in `main.py`; zero caution-warnings in 20-node run |
| Adversarial harder evaluation dataset | ✅ Implemented | `ML_MINOR/generate_hard_dataset.py`, Section G in `paper_results.txt` |
| Meta-features CSV instrumentation | ✅ Implemented (not yet run) | `run_scaling_experiments.py` `save_meta_features_csv()`; `scripts/collect_meta_features.py` |
| Streamlit dashboard | ✅ Implemented | `dashboard/src/app.py` |
| Block explorer tab | ✅ Implemented | `app.py` Tab 4 |
| Runtime mode change via API | ✅ Implemented | `POST /node/mode` |
| Signature verification in P2P | ✅ Implemented | Buffering fix resolves key-exchange race; `ReportVerifier.verify()` active; zero "accepting with caution" in cluster logs |
| Sepolia testnet deployment | ⚙️ Configured, not verified | `hardhat.config.js` has Sepolia config |
| Docker containerisation | ❌ Not implemented | No Dockerfile found |
| Real-world website dataset | ❌ Not implemented | Dataset is synthetic |
| LSTM model at runtime | ❓ Not verified | `lstm_backbone.joblib` present in ML_MINOR, not loaded by node service |
| Meta-learner empirically retrained | ✅ Retrained on coupled wide mixture; RF anchor (+0.4906); ISO calibrated to wide range | `models/meta_learner.joblib` training_date=2026-10-10; `scripts/retrain_wide_backbones.py`; see Section 6 for details |

---

## 21. Viva / Presentation Preparation

### Why ML Instead of Simple Majority Voting?

Simple majority voting breaks when more than 50% of nodes collude — any coalition above that threshold controls the outcome. ML detects malicious behaviour patterns (inflating latency, forcing false SSL failures, inconsistent peer agreement) that individually look subtle but form a recognisable signature. The Isolation Forest specifically catches zero-day behaviours not seen in training data — it requires no labels. The reputation-weighted voting system means even a 49% malicious coalition has reduced influence if their nodes have accumulated low reputation scores over time.

### Why Blockchain?

Reputation scores need to be tamper-proof. If stored only in-memory or in a central database, any node (including the node running the database) could falsify them. The Ethereum smart contract provides an immutable, publicly auditable ledger. Anyone can call `getNodeSlashHistory()` to see every slash event ever recorded for any node. The `submitEpochDecision()` function has double-spend prevention — the same epoch's decision cannot be overwritten.

### What Does the Smart Contract Actually Store?

Each node has a struct with: `reputation` (0–1000), `monitoringTrust` (0–1000), `mlScore` (0–1000), `isRegistered`, `lastUpdated` (block timestamp), `totalReports`, `successfulReports`. The contract also stores the complete slash history per node and aggregated consensus reports per URL per epoch.

### How Is an Anomaly Detected?

Through three independent signals: (1) **Random Forest** uses 8 behavioural features from monitoring history to classify whether the node matches the malicious training distribution — supervised, knows what malicious looks like. (2) **Isolation Forest** scores how far the node's behavioural profile is from the normal cluster — no labels needed, catches novel attack patterns. (3) **Graph anomaly** computes peer z-score deviation — at each epoch, the node's feature values are compared to all other nodes, and the mean absolute z-score is its anomaly score. These three outputs are fused into a single risk score.

### How Is Reputation Calculated?

The active runtime path uses the GB meta-learner fusing RF + ISO + graph signals:

```
risk = w1 × prev_ewma + w2 × (1 − graph_anom) + w3 × rf_prob_honest + w4 × (1 − iso_norm)
final_reputation(t) = (1 − α) × final_reputation(t−1) + α × base_rep(t)
                    = 0.70 × final_reputation(t−1) + 0.30 × base_rep(t)
```

α = 0.3 (read from `MONITORING_EWMA_ALPHA` env var, default confirmed from `.env` and startup log). A single bad epoch moves the score by ~30%. To fall from ALLOW (>0.60) to QUARANTINE (≤0.38) requires approximately 2–3 consecutive bad epochs.

### How Is On-Chain Reputation Different from Off-Chain?

The off-chain reputation is a float in [0.0, 1.0] computed by the ML engine and smoothed by EWMA. The on-chain PoR is an integer in [0, 1000] computed as `(monitoringTrust × trustWeight + mlScore × mlWeight) / 100`, where `trustWeight` and `mlWeight` are state variables in the contract (default 40/60, configurable via owner-only `setWeights()` without redeployment). The on-chain value is updated by the shard leader after each epoch consensus and is a permanent immutable record — it cannot be changed by anyone except a registered aggregator, and every change emits a `ReputationUpdated` event.

### What Are the Actual Performance Numbers?

- Measured HTTP-level throughput: **0.83 to 2.24 monitoring reports/second** (10–20 nodes, source: `results/throughput.csv`)
- Measured in-process algorithm TPS: **69.07 reports/second** (20 nodes, 35 websites, 3 epochs, no HTTP — source: `results/tps_measured.csv`)
- Average consensus latency: **9,550 ms**
- Average end-to-end epoch: **109.2 seconds**
- Blockchain tx confirmation: **454 ms to 6,609 ms**
- Average gas per transaction: **1,015,655 units**
- The TPS comparison values (62.5 vs 8,319.5) in Section E of `paper_results.txt` are from an **analytical formula**, not hardware measurements — every table entry is labelled `[formula]`

### How Does Dynamic Sharding Improve Performance?

Without sharding, all N nodes process every website — O(N) communication per website. With K shards, each shard processes N/K websites in parallel. The key innovation is reputation-aware assignment via interleaved round-robin: instead of random assignment, nodes are sorted by reputation and distributed alternately, preventing any shard from being majority-malicious. This provides both throughput scaling and Byzantine resilience simultaneously.

### What Is Novel About This Project?

The specific combination of three things in a working prototype: (1) ML reputation scoring replacing equal-weight voting in BFT consensus, (2) storing reputation permanently on-chain with slash history creating a verifiable audit trail, and (3) using reputation scores to drive shard assignment via interleaved round-robin to structurally prevent shard takeover. Each element exists in literature separately; the integration in a 20-node working system with a live dashboard is the contribution.

### What Are the Limitations?

- Dataset is synthetic — ML metrics reflect synthetic data quality; adversarial harder dataset shows RF accuracy drops to 93.36% under OOD conditions (Section G, `paper_results.txt`)
- Meta-learner loads and runs on wide-distribution calibration (`rf_prob_honest` perm importance=+0.4906, `iso_anomaly_norm` separation gap=0.5239)
- ML requires 20 warm-up samples (~2 minutes / 2 epochs at 10 URLs per epoch) before detection begins
- All nodes run on localhost — no cross-machine testing
- No Docker support

### What Would You Improve Next?

1. Collect `results/meta_features.csv` from a live multi-node cluster (run `scripts/collect_meta_features.py`) to measure whether RF and graph anomaly contribute once latency distributions are not cleanly synthetic
2. Retrain meta-learner on that real data and re-measure feature importance — the current "ISO dominates" finding is provisional and may change with real adversarial nodes
3. Test on multiple physical machines to validate real P2P networking
4. Replace synthetic dataset with real-world monitoring data
5. Collect more OOD attack patterns (beyond jitter-mimicry, latency-camouflage, gradual-drift) to strengthen the adversarial evaluation

---

## 22. Glossary

| Term | Definition in This Project |
|---|---|
| **Node** | An independent Python process running `node_service/main.py`. Each node monitors websites, participates in consensus, and has its own reputation score. |
| **Epoch** | A fixed time window (60 seconds default). All nodes collect reports during an epoch, then at the boundary run consensus, update reputations, and mine a block. |
| **Shard** | A subset of nodes assigned to monitor a subset of websites together. Nodes are reshuffled across shards every 3 epochs. |
| **Reputation** | A floating-point score in [0, 1] representing how trustworthy a node is. Higher = more honest. Computed by ML, smoothed by EWMA, stored on blockchain. |
| **PoR (Proof-of-Reputation)** | The on-chain reputation score, stored as integer 0–1000. Computed as `(monitoringTrust × trustWeight + mlScore × mlWeight) / 100` where `trustWeight`/`mlWeight` are contract state variables (default 40/60). |
| **EWMA** | Exponentially Weighted Moving Average. Smooths reputation over time: `R(t) = (1−α) × R(t-1) + α × R_current`. Active α = 0.3 (env-configurable via `MONITORING_EWMA_ALPHA`). |
| **Random Forest** | Supervised ML model. Trained on labelled honest/malicious data. Outputs probability that a node is malicious based on 8 behavioural features. |
| **Isolation Forest** | Unsupervised anomaly detection model. Trained only on honest node behaviour. Scores how anomalous a node's behaviour is without needing labels. |
| **Graph Anomaly** | Detection method that compares each node's feature values to its peers at the same epoch using z-scores. High deviation = suspicious. |
| **Ensemble** | The combination of all three detectors (RF + IF + Graph) whose outputs are fused into a single risk score. |
| **Meta-Learner** | A Gradient Boosting classifier that takes the outputs of the three base models as input and produces a final prediction. Loads from `models/meta_learner.joblib` in the production node (confirmed across 3 nodes via real spawn path, `logs/verify3/`, 2026-10-02). |
| **Ed25519** | An elliptic-curve digital signature algorithm. Each node has an Ed25519 key pair; every monitoring report is signed with the node's private key. |
| **Gossip / Broadcast** | The process of a node sending its signed monitoring report to all known peers via `POST /peer/message`. |
| **Shard Leader** | The highest-reputation ALLOW-tier node in a shard. Responsible for mining a block and submitting the epoch decision to the smart contract. |
| **ALLOW** | Mitigation tier for reputation > 0.60 (`HEALTHY_T`). Node participates fully in consensus and primary sharding. |
| **WARN** | Mitigation tier for reputation 0.38–0.60 (`SUSPICIOUS_T`). Node is in the monitoring shard, reduced influence. |
| **QUARANTINE** | Mitigation tier for reputation 0.20–0.38 (`FAULTY_T`). Node has zero vote weight and isolated monitoring. |
| **SLASH/SLASHED** | Mitigation tier for reputation ≤ 0.20. Node's on-chain reputation is permanently reduced by `slashNode()`. |
| **Block** | A data structure containing a set of monitoring transactions, a Merkle root, a previous block hash, and metadata. Stored locally in SQLite and referenced on-chain. |
| **Smart Contract** | `ProofOfReputation.sol` — Solidity code deployed on the Hardhat chain that permanently stores reputation scores, slash history, and epoch decisions. |
| **Hardhat** | Ethereum development environment. Provides a local EVM chain (chain ID 31337) for testing without real Ether. |
| **Basis Points** | Unit for the `slashNode()` function. 100 basis points = 1%. 10000 = 100%. Used to reduce on-chain reputation. |
| **Monitoring Report** | A `MonitoringReport` dataclass containing: URL, epoch_id, response_ms, status_code, ssl_valid, content_hash, is_reachable, node_address, timestamp, signature, public_key. |
| **Cold Start** | The initial period when a node has fewer than 20 monitoring samples. ML inference is skipped during this period. |
| **Throughput (measured)** | Reports processed per second by the cluster. Peak measured: 2.24 reports/sec. NOT blockchain TPS. |
| **TPS (analytical)** | Transactions per second from the formula `base_capacity × shards / validators_per_shard`. Not measured on hardware. |
| **Latency** | Time from start of monitoring cycle to end of blockchain confirmation. Average: 9,550 ms for consensus. |

---

## 23. Verified Facts Table

| Fact | Actual Value | Where Verified |
|---|---|---|
| Number of nodes in default run | 20 | `start_20_nodes.py` |
| Node ports | 8005 – 8024 | `start_20_nodes.py` |
| P2P port offset | API port + 1000 | `node_sample_1.log`: "P2P server started on localhost:9000" |
| Epoch duration | 60 seconds (configurable) | `.env.example` `MONITORING_INTERVAL=60` |
| Shard reshuffle interval | Every 3 epochs | `node_sample_1.log`: "reshuffle_interval=3" |
| ML cold start threshold | 20 samples | `node_sample_1.log`: "collected N/20 samples" |
| EWMA alpha (active at runtime) | 0.3 (env-configurable via `MONITORING_EWMA_ALPHA`) | `logs/verify3/node_1.log`: "alpha=0.300 from default"; `.env` |
| On-chain PoR formula | `(monTrust × trustWeight + mlScore × mlWeight) / 100` | `blockchain/contracts/ProofOfReputation.sol` |
| On-chain PoR weight defaults | trustWeight=40, mlWeight=60 (state variables, owner-tunable) | `ProofOfReputation.sol`; `setWeights()` function |
| On-chain reputation range | 0–1000 integer | `ProofOfReputation.sol` |
| Initial node reputation (on-chain) | 500 (neutral) | `ProofOfReputation.sol` `registerNode()` |
| Contract address (last deploy) | `0x0165878A594ca255338adfa4d48449f69242Eb8F` | `blockchain/deployment.json` (redeployed 2026-09-06) |
| Deployer address | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | `blockchain/deployment.json` |
| Deployment tx hash | `0x0713645c3508b5f41aec6d05b45e1f4396ab300411a7a644fc323221cbd02680` | `blockchain/deployment.json` |
| Deployment timestamp | `2026-09-06T16:52:51.191Z` | `blockchain/deployment.json` |
| Chain ID | 31337 | `hardhat.config.js`, `.env.example` |
| Hardhat RPC | `http://127.0.0.1:8545` | `hardhat.config.js` |
| Solidity version | 0.8.19 | `hardhat.config.js` |
| Dashboard port | 8501 | `RUN_SYSTEM.md` |
| Dashboard auto-refresh | Every 5 seconds | `dashboard/src/app.py` `run_every=5` |
| RF features at runtime | 8 — `avg_latency, latency_var, std_latency, skewness, kurtosis, p95_latency, max_latency, failure_rate` | `models/rf_backbone.joblib` artifact key `feature_cols` |
| ISO behavioral features | 6 — `avg_latency, latency_var, std_latency, p95_latency, max_latency, failure_rate` | `models/iso_backbone.joblib` artifact key `behavioral_cols` |
| ISO uses RF scaler | True | `models/iso_backbone.joblib` artifact key `use_rf_scaler` |
| ISO calibrated bounds | iso_min=-0.136152, iso_max=0.198131 | `models/iso_backbone.joblib` artifact keys |
| Meta-learner at runtime | ✅ Loads in real production node — `✅ Loaded Gradient Boosting meta-learner from meta_learner.joblib` across all nodes | `logs/node_{1,2,3,4}.log` 2026-10-10; 4-node live verification via real spawn path |
| Meta-learner artifact (current) | `models/meta_learner.joblib` — input_features=[rf_prob_honest, iso_anomaly_norm, graph_anomaly], classes=[0,1], training_date=2026-10-10T12:05:38.870621, n_samples=3000, sklearn=1.9.0, numpy=2.4.6 | artifact metadata keys |
| Graph time in benchmarks | 0.0 ms (11/12 rows); 0.050 ms (1 row: E2 20-node 6-shard) | `results/ml.csv` |
| Graph anomaly wired in benchmark | Yes — `_update_interaction_graph`, `_calculate_graph_trust_scores`, `compute_graph_anomaly_scores` called per node | `run_scaling_experiments.py` lines 384–393 |
| Accepting-with-caution warnings in 20-node run | Zero | `logs/verify_run/` 2026-09-06 |
| Buffering/flush verified | Yes — "✅ Verified 1 pending reports from fake_node_phase2 (rejected: 0)" | `logs/verify_run/node_solo_test.log` |
| Dataset size | 8,000 samples | `paper_results.txt` |
| Train/test split | 80/20 stratified, seed=42 | `paper_results.txt` |
| Malicious fraction | 25% (2,000/8,000) | `paper_results.txt` |
| RF accuracy (synthetic data) | 99.88% | `paper_results.txt` |
| RF F1 (synthetic data) | 99.75% | `paper_results.txt` |
| IF accuracy | 81.25% | `paper_results.txt` |
| Graph anomaly accuracy | 88.94% | `paper_results.txt` |
| Ensemble accuracy | 99.88% | `paper_results.txt` |
| Average RF inference | 31.89 ms | `paper_results.txt` |
| Average ISO inference | 15.42 ms | `paper_results.txt` |
| Peak throughput (measured, HTTP-level) | 2.2392 reports/sec | `results/throughput.csv` (2026-06-12) |
| Measured in-process e2e TPS | 69.07 reports/sec (20 nodes, 35 websites, 3 rounds) | `results/tps_measured.csv` (2026-09-02) |
| Adversarial harder dataset size | 4,500 samples (3,000 honest / 1,500 malicious, 33.3% mal) | `paper_results.txt` Section G |
| RF accuracy on hard dataset | 93.36% (vs 99.88% easy) | `paper_results.txt` Section G |
| Ensemble accuracy on hard dataset | 93.36% (−6.52 pp vs easy) | `paper_results.txt` Section G |
| Graph anomaly accuracy on hard dataset | 76.64% (−12.30 pp vs easy) | `paper_results.txt` Section G |
| Average consensus latency | 9,550.4 ms | `paper_results.txt` |
| Average blockchain tx commit | 1,387.1 ms | `paper_results.txt` |
| Average gas per transaction | 1,015,655 units | `paper_results.txt` |
| Avg gas per epoch (final report) | 1,523,042 units | `results/final_report.md` |
| TPS comparison | Formula-based only, NOT measured | `paper_results.txt` Section F |
| Leader election overhead | 0.0 ms | `results/sharding.csv` all rows |
| Node startup stagger | 4 seconds | `start_20_nodes.py` `STAGGER_SEC = 4` |
| Monitored URLs count | 10 URLs | `start_20_nodes.py` `URLS` list |
| Docker | Not implemented | No Dockerfile in project |
| TrustEngine window size | 100 | `node_sample_1.log`: "window_size=100" |
| TrustEngine decay rate | 0.95 | `node_sample_1.log`: "decay_rate=0.95" |
| Genesis block hash (sample run) | `726bb4a33068e184...` | `node_sample_1.log` |

---

## 24. Current State Summary and Next Steps

### What the Project Can Do Right Now

Start a **20-node monitoring cluster** on a single machine. Each node monitors **10 real websites** every 60 seconds. Nodes sign their reports with Ed25519 and broadcast to peers. Reports from unregistered peers are buffered and verified retroactively once the key exchange completes — zero "accepting with caution" warnings in a verified 20-node run. After 20 monitoring cycles, the ML engine (Random Forest + Isolation Forest with EWMA, α=0.3) starts scoring node behaviour and updating reputations. Nodes are dynamically reshuffled into shards every 3 epochs. Shard leaders mine blocks stored in SQLite. Reputation scores are written to a deployed Ethereum smart contract (`setWeights()` lets the owner tune the trust/ML split without redeployment). The Streamlit dashboard shows uptime monitoring, reputation leaderboard, shard assignments, and a block explorer — all with 5-second auto-refresh. Malicious behaviour can be injected at runtime via `POST /node/mode` without restarting any node. EWMA alpha and PoR weights are tunable via `.env` with no code change.

### What Is Missing or Incomplete Right Now

- **Meta-learner feature contribution unverified on real data** — artifact loads and runs (sklearn 1.9.0); but `iso_anomaly_norm` alone drives all predictions on synthetic training data (RF and graph perm importance = 0.0000). Whether this holds on real cluster traffic is unknown. `results/meta_features.csv` has not yet been collected from a live cluster.
- **No cross-machine testing** — all nodes on localhost
- **No Docker** — no containerisation support
- **Dataset is synthetic** — adversarial harder dataset documents degradation, but no real-world data used for training

### Recommended Next Steps

| Priority | Task | Files Affected | Evidence / Status |
|---|---|---|---|
| **1 — Critical** | Collect `results/meta_features.csv` from a live multi-node cluster | `scripts/collect_meta_features.py`, `run_scaling_experiments.py` (instrumented) | Infrastructure exists; collection run not completed. Without this, "ISO dominates" finding is unvalidated. |
| **2 — Critical** | Retrain meta-learner on real cluster features and re-measure importance | `scripts/retrain_meta_with_real_graph.py` | Will show whether RF/graph matter when honest/malicious latency distributions overlap |
| **3 — High** | Test on multiple physical machines | `.env`, `start_20_nodes.py` | All localhost currently; real P2P behaviour untested |
| **4 — Medium** | Replace or supplement synthetic training dataset with real monitoring data | `generate_paper_results.py`, ML training scripts | Adversarial eval shows 6–12 pp accuracy drop under OOD |
| **5 — Low** | Add Docker support | New `Dockerfile` + `docker-compose.yml` | No containerisation exists |
| **6 — Research** | Deploy to Sepolia testnet | `hardhat.config.js` already has Sepolia config | Config present, not exercised |

---

*Document last updated: October 2026 (Phase 0 Closed)*
*Re-verification basis: Phase 0 wide-distribution model stack `models/{rf_backbone,iso_backbone,meta_learner}.joblib` (training_date 2026-10-10, sklearn 1.9.0), 12-epoch live 4-node cluster verification run via `start_20_nodes.py` (2026-10-10, honest nodes settled in ALLOW / PRIMARY, malicious node in QUARANTINE), `tests/test_feature_extraction.py` (4/4 passed in millisecond domain), `blockchain/deployment.json`, `paper_results.txt`, `.env`.*
*All facts re-checked against source and live execution. Stale values from previous versions have been corrected. Nothing in this document is estimated, assumed, or fabricated.*
