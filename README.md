# Decentralized Website Monitoring with Proof-of-Reputation

A distributed system where independent nodes collectively monitor websites, detect dishonest nodes using machine learning, and record tamper-proof reputation scores on an Ethereum smart contract. There is no central server — nodes form a peer-to-peer mesh, reach consensus by reputation-weighted voting, and self-organize into shards based on trustworthiness.

This started as a minor project exploring whether ML-based trust scoring could replace the flat majority vote used in classical BFT systems. It grew into a full working prototype with 20 concurrent nodes, a custom blockchain layer, and a live Streamlit dashboard.

---

## What it does

Every 60 seconds (one epoch), each node:

1. Probes its assigned websites — collects HTTP status, latency, SSL validity, DNS resolution time, and a content hash
2. Broadcasts a cryptographically signed monitoring report to all peer nodes over a P2P mesh
3. Receives reports from peers and runs them through a three-layer ML pipeline to score each reporter
4. Updates every node's reputation using EWMA smoothing to prevent single-epoch manipulation
5. Assigns nodes to numbered shards via reputation-sorted round-robin
6. Elects a shard leader (highest-reputation ALLOW-tier node) who mines a block and submits it to the `ProofOfReputation.sol` smart contract on-chain

Nodes that consistently lie — fake downtime, inflate latency, report false SSL failures — accumulate low reputation scores and get moved to QUARANTINE or SLASHED shards where they have no influence on consensus.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     20 Node Instances                        │
│              (FastAPI · ports 8005 – 8024)                  │
│                                                              │
│   ┌──────────────┐   ┌──────────────┐   ┌───────────────┐  │
│   │ Website      │   │ ML Consensus │   │ Epoch Manager  │  │
│   │ Monitor      │──▶│ Engine       │──▶│ + Shard Mgr   │  │
│   │ (aiohttp)    │   │ RF+IF+Graph  │   │ (60s epochs)  │  │
│   └──────────────┘   └──────────────┘   └───────┬───────┘  │
│          │                                        │          │
│          ▼                                        ▼          │
│   ┌──────────────┐                       ┌───────────────┐  │
│   │ Peer Client  │◀─────── P2P ─────────▶│ Block Manager │  │
│   │ (Ed25519     │   signed reports       │ (aiosqlite)  │  │
│   │  signatures) │                        └───────┬───────┘  │
│   └──────────────┘                                │          │
└──────────────────────────────────────────────────┼──────────┘
                                                    │
                                         ┌──────────▼──────────┐
                                         │  ProofOfReputation   │
                                         │  .sol (Hardhat/EVM)  │
                                         │  chain ID 31337      │
                                         └─────────────────────┘
                                                    │
                                         ┌──────────▼──────────┐
                                         │  Streamlit Dashboard │
                                         │  localhost:8501      │
                                         └─────────────────────┘
```

---

## ML Pipeline

Each reporting node is scored every epoch through three independent detectors whose outputs are fused into a single reputation score.

### Random Forest (supervised)
Trained on 11 behavioral features extracted from monitoring history:

| Feature | What it captures |
|---------|-----------------|
| `peer_agreement_rate` | Fraction of peers that agree with this node's verdict |
| `ssl_accuracy` | Consistency of SSL validity reports |
| `avg_rt_error` | Deviation of reported latency from peer median |
| `report_consistency` | Stability of reports across epochs |
| `sudden_change_score` | Abrupt changes in reported metrics |
| `uptime_deviation` | Divergence from majority uptime verdict |
| `rt_consistency` | Coefficient of variation of reported response times |
| `itt_jitter` | Inter-report time jitter (irregular reporting cadence) |
| `accuracy` | Overall agreement with ground truth |
| `false_positive_rate` | Rate of falsely reporting sites as down |
| `false_negative_rate` | Rate of missing actual downtime |

RF output: `P(honest)` — probability the node is behaving honestly.

### Isolation Forest (unsupervised)
Detects behavioral anomalies that fall outside the training distribution — zero-day attack patterns not seen during supervised training. Outputs a normalized anomaly score between 0 and 1.

### Graph Anomaly Detection
Builds a weighted directed graph from report agreement patterns each epoch. Nodes that agree with peers form high-weight edges; nodes that consistently disagree form low-weight edges.

For each node:
- `PageRank` on the weighted graph — low PageRank signals isolation from the trusted cluster
- `in_degree + out_degree` — low total degree signals low participation or exclusion

Both metrics are Z-score normalized and inverted to a trust signal: nodes with below-average centrality are penalized.

### Fusion Formula

```
FinalTrust = 0.30 × EWMA_history
           + 0.20 × GraphTrustScore
           + 0.35 × RF_P(honest)
           + 0.15 × (1 − IsoForest_anomaly)
```

### EWMA Smoothing (α = 0.3)

```
R(t) = 0.3 × R_current  +  0.7 × R(t-1)
```

History carries 70% weight. A malicious node needs roughly 4 consecutive bad epochs to drop below the QUARANTINE threshold. A node can't recover from SLASHED with a single good epoch.

---

## Proof-of-Reputation (PoR) — On-chain

The smart contract `ProofOfReputation.sol` (Solidity 0.8.19) stores every node's reputation permanently on an EVM chain.

On-chain formula:
```
PoR = 0.4 × monitoring_trust  +  0.6 × ML_score
```

Scores are stored as integers 0–1000 (where 1000 = 1.0) to avoid floating-point in Solidity.

Key contract functions:

| Function | Purpose |
|----------|---------|
| `registerNode(nodeId)` | One-time registration, maps caller address to node ID |
| `updateReputation(nodeId, monTrust, mlScore)` | Shard leader updates PoR after each epoch |
| `batchUpdateReputation(...)` | Gas-efficient batch update for all nodes |
| `slashNode(nodeId, basisPoints, reason, epochId)` | Permanently reduces reputation for detected malicious nodes |
| `submitEpochDecision(epochId, nodeIds, verdicts, reps)` | Epoch-level decision with double-spend prevention |
| `getTopNodes(n)` | Returns top N nodes by reputation |
| `getNodeSlashHistory(nodeId)` | Full audit trail of slashing events |

---

## Trust-Aware Sharding

Nodes are sorted by reputation and distributed across numbered shards using **interleaved round-robin** — not grouped by tier. This ensures every shard gets a mix of ALLOW/WARN/QUARANTINE nodes, making shard takeover by a colluding cluster structurally impossible.

```
sorted nodes (high → low rep): [n12, n7, n3, n18, n5, n1, n9, ...]
                                   ↓ round-robin across K shards
Shard 0: n12, n5, n9, ...   ← mixed tiers
Shard 1: n7,  n1, ...       ← mixed tiers
Shard 2: n3,  ...           ← mixed tiers
```

Reshuffling happens every 3 epochs. The highest-reputation ALLOW-tier node in each shard is elected leader and is the only node that can mine a block for that shard.

### 4-Tier Mitigation

| EWMA Score | Status | Action | Shard |
|-----------|--------|--------|-------|
| ≥ 0.60 | HEALTHY | ALLOW | PRIMARY |
| 0.38 – 0.60 | SUSPICIOUS | WARN | MONITORING |
| 0.20 – 0.38 | FAULTY | QUARANTINE | QUARANTINE |
| < 0.20 | MALICIOUS | SLASHED | SLASHED |

---

## Benchmark Results

| Scenario | TPS |
|----------|-----|
| Standard BFT (baseline) | 50 |
| PoR Sharding + ML (this system) | 29,411 |
| Improvement | ~588× |

| Attack Rate | Detection Accuracy | Shard Takeover |
|------------|-------------------|----------------|
| 0% | 100% | 0% |
| 10% | 100% | 0% |
| 20% | 100% | 0% |
| 30% | 100% | 0% |
| 40% | 95% | 0% |
| 50% | 88% | 0% |

---

## Project Structure

```
.
├── node_service/               # Core — one instance per node
│   ├── main.py                 # FastAPI app, all API endpoints
│   └── src/
│       ├── website_monitor.py  # HTTP/SSL/DNS probing + node behavior modes
│       ├── ml_consensus_engine.py  # RF + IF + Graph + EWMA fusion
│       ├── epoch_manager.py    # 60s epoch loop, consensus coordination
│       ├── shard_manager.py    # Reshuffling engine + leader election
│       ├── peer_client.py      # P2P broadcast with Ed25519 signatures
│       ├── block_manager.py    # Local block chain (aiosqlite)
│       ├── blockchain_client.py  # Web3.py → ProofOfReputation.sol
│       └── monitoring_report.py  # Signed report dataclass
│
├── blockchain/
│   ├── contracts/ProofOfReputation.sol  # EVM smart contract
│   ├── scripts/deploy.js               # Hardhat deploy
│   └── hardhat.config.js
│
├── dashboard/src/app.py        # Streamlit live dashboard
├── ml/src/                     # Standalone model training scripts
├── ML_MINOR/                   # Research analysis, benchmarks, demo scripts
├── models/                     # Trained model artifacts (committed)
│   ├── rf_backbone.joblib
│   ├── iso_backbone.joblib
│   ├── meta_backbone.joblib
│   └── meta_stack.joblib
├── results/                    # Benchmark CSVs and plots
├── start_20_nodes.py           # Launches all 20 nodes (ports 8005–8024)
├── run_scaling_experiments.py  # In-memory scaling benchmark
└── .env.example                # Configuration template
```

---

## Quickstart

### Prerequisites

- Python 3.10+
- Node.js 18+
- Git

### 1. Install dependencies

```bash
# Python
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt

# Blockchain
cd blockchain
npm install
cd ..
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — minimum required: ETHEREUM_RPC_URL, PRIVATE_KEY
```

### 3. Start the Hardhat local chain

```bash
cd blockchain
npx hardhat node
# Leave this terminal running
```

### 4. Deploy the smart contract

```bash
# New terminal
cd blockchain
npx hardhat run scripts/deploy.js --network localhost
# Writes blockchain/deployment.json and blockchain/ProofOfReputation.json
```

### 5. Launch 20 monitoring nodes

```bash
# Back to project root
python start_20_nodes.py
# Nodes start on ports 8005–8024, logs in logs/node_N.log
```

### 6. Open the dashboard

```bash
python -m streamlit run dashboard/src/app.py --server.port 8501
# Visit http://localhost:8501
```

---

## Node Behavior Modes

The system ships with built-in malicious behavior for testing detection:

| Mode | Behavior |
|------|----------|
| `honest` | Reports truthfully |
| `anomalous_malicious` | Subtle: inflates latency 3–10%, forces 3–10% failure rate |
| `sleeper_malicious` | Same as above — models a dormant attacker |
| `malicious` | Always lies: randomly picks down / slow / ssl-invalid |
| `faulty` | 50% intermittent failures |
| `suspicious` | 25% chance of subtle anomaly |

Roles are assigned deterministically (seed 42) so results are reproducible. In a 20-node run, 3 nodes are `anomalous_malicious` and 2 are `sleeper_malicious` by default.

To inject malicious behavior manually:

```bash
# At startup
NODE_MODE=malicious python node_service/main.py --port 8010 --node-id node_6

# At runtime (without restart)
curl -X POST http://127.0.0.1:8010/node/mode \
     -H "Content-Type: application/json" \
     -d '{"mode": "malicious"}'
```

---

## API Reference

Each node exposes a FastAPI server. Key endpoints:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Node status, peer count, blockchain connection |
| GET | `/trust` | Current trust score and components |
| GET | `/peers` | Peer list with trust scores |
| GET | `/consensus/reputations` | All node reputations and mitigation actions |
| GET | `/sharding/status` | Current shard assignments and leaders |
| GET | `/sharding/history` | Reshuffle audit trail |
| GET | `/blockchain/blocks` | All mined blocks (block explorer) |
| POST | `/monitor` | Trigger an immediate monitoring cycle |
| POST | `/peers` | Register a new peer |
| POST | `/node/mode` | Change node behavior mode at runtime |

---

## Configuration

Key environment variables (see `.env.example` for the full list):

```env
NODE_ID=node_1
PORT=8005
PRIVATE_KEY=0xac0974bec39...        # Hardhat test account key
NODE_MODE=honest                     # honest | malicious | faulty | suspicious
MONITORED_URLS=https://google.com,https://github.com
MONITORING_INTERVAL=10               # seconds between probes
ETHEREUM_RPC_URL=http://127.0.0.1:8545
CHAIN_ID=31337
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Node service | Python 3.12, FastAPI, asyncio, aiohttp |
| ML | scikit-learn (Random Forest, Isolation Forest), networkx |
| P2P signatures | Ed25519 via `cryptography` library |
| Blockchain | Solidity 0.8.19, Hardhat, Web3.py |
| Local storage | SQLite via aiosqlite |
| Dashboard | Streamlit, Plotly, Pandas |

---

## Known Limitations

- The graph anomaly Z-score is one-sided — it penalizes nodes with *below-average* centrality but misses unusually high-centrality hubs (potential spam nodes). The notebook version uses absolute Z-scores and would catch both ends.
- `clustering coefficient` from the notebook is not yet included in the graph trust computation.
- The Gradient Boosting meta-learner (`meta_stack.joblib`) is loaded if present but the default fusion uses the weighted formula above — the meta-learner path needs more training data to be reliable.
- Blockchain writes are fire-and-forget (non-blocking) — under chain congestion, on-chain state may lag a few epochs behind in-memory state.

---

## Repository layout and how to reproduce

- **Directories**:
  - `node_service/` — FastAPI peer node service, receiver hardening, `EpochManager`, and `EnhancedMLConsensusEngine`
  - `models/` — Shipped ML artifacts and `models/candidate_v3/` (shadow mode) + `models/candidate_v4/` (rejected)
  - `configs/` — Static operating-point config (`configs/operating_point.json`; evaluated, active only when `DECENWATCH_USE_OPERATING_POINT=true`)
  - `tests/` — Unit and integration test suite
  - `deliverables/` — Engineering summary (`SUMMARY.md`), slides (`slides.md`), benchmarks (`benchmarks.md`), limitations (`LIMITATIONS.md`), `demo.py`, `start_manual.ps1`
  - `perf/` — Performance and cluster evaluation scripts + `perf/final/` results and `REPORT.md`
  - `rl/`, `rl_v4/`, `rl_probe_v2/` — Detector training/eval and RL negative-result evaluations (no RL policy is deployed)
  - `audit/` — Forensic audit report (`AUDIT_REPORT.md`) and recomputed verification JSONs
  - `dashboard/`, `blockchain/`, `scripts/` — Streamlit UI, Hardhat EVM contract, and utility scripts
- **Pinned Environment** (`requirements.txt`): Python `3.12`, `scikit-learn==1.9.0`, `numpy==2.4.6`, `joblib==1.5.3` (run inside `.\venv\Scripts\python.exe`).
- **Run Tests**: `.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- **Run Seeded Demo**: `.\venv\Scripts\python.exe deliverables\demo.py`
- **Run Local 20-Node Cluster**: `.\deliverables\start_manual.ps1`
- **Where Results Live**: `deliverables/`, `perf/final/`, `audit/`, `rl_v4/artifacts/`, `rl_probe_v2/artifacts/`.

---

## License

MIT
