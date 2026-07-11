# Running the System

Everything you need to go from zero to a live 20-node network in 5 steps.

---

## Prerequisites

- Python 3.10+ with `venv`
- Node.js 18+ with `npm`
- All Python and npm packages already installed

If not installed yet:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

cd blockchain && npm install && cd ..
```

---

## Step 1 — Start the Hardhat blockchain

```bash
cd blockchain
npx hardhat node
```

Leave this terminal open. It runs a local Ethereum chain at `http://127.0.0.1:8545` with 20 pre-funded test accounts.

---

## Step 2 — Deploy the smart contract

Open a second terminal:

```bash
cd blockchain
npx hardhat run scripts/deploy.js --network localhost
```

This writes `blockchain/deployment.json` and `blockchain/ProofOfReputation.json` which the node service reads at startup. The Windows assertion error at the end of this command is a known Node.js cleanup quirk — the deployment itself succeeds.

---

## Step 3 — Launch 20 monitoring nodes

From the project root:

```bash
python start_20_nodes.py
```

This starts 20 FastAPI processes on ports **8005 – 8024**, each logging to `logs/node_N.log`. Nodes stagger 4 seconds apart. After ~90 seconds all 20 are up and peered.

To verify:

```bash
curl http://127.0.0.1:8005/health
```

Expected: `"status": "healthy"`, `"connected_peers": 19`, `"blockchain": "healthy"`

---

## Step 4 — Open the dashboard

```bash
python -m streamlit run dashboard/src/app.py --server.port 8501
```

Visit **http://localhost:8501**

The dashboard auto-refreshes every 5 seconds. It shows:
- **Website Uptime** — aggregated HTTP/SSL/latency across all 20 nodes
- **Node Reputation** — live leaderboard with ALLOW / WARN / QUARANTINE / SLASHED badges
- **Dynamic Sharding** — current shard layout, per-shard composition, reshuffle history
- **Block Explorer** — every block mined, with Merkle root, producer, and full transaction detail

---

## Step 5 — (Optional) Run the attack simulation

To watch the ML engine detect and quarantine malicious nodes in real time:

```bash
python ML_MINOR/failure_simulation.py --test malicious
```

Or trigger a specific node to go malicious at runtime without restarting it:

```bash
curl -X POST http://127.0.0.1:8010/node/mode \
     -H "Content-Type: application/json" \
     -d '{"mode": "malicious"}'
```

Watch the node's reputation drop across epochs in the dashboard.

---

## Stopping everything

In the terminal running `start_20_nodes.py`, press **Ctrl+C**. All 20 node processes are terminated cleanly.

Stop the Hardhat chain and Streamlit with **Ctrl+C** in their respective terminals.

---

## Cleaning up runtime state

After stopping, if you want a fully fresh run (clean reputation state, no epoch history):

```bash
# Delete runtime-generated files
del node_service\epoch_data_*.db
del node_service\reputation_state_*.json
del node_service\runtime_history_*.json
del logs\*.log
```

The models (`models/*.joblib`), source code, and results CSVs are unaffected.

---

## Port reference

| Service | Address |
|---------|---------|
| Hardhat chain | `http://127.0.0.1:8545` |
| Nodes | `http://127.0.0.1:8005` – `http://127.0.0.1:8024` |
| Dashboard | `http://127.0.0.1:8501` |

---

## Common issues

**`npx hardhat node` fails** — make sure `cd blockchain` first and that `npm install` was run inside `blockchain/`.

**Nodes stuck at 0 peers** — the `start_20_nodes.py` stagger means early nodes have fewer peers initially. Wait the full 90 seconds.

**Dashboard shows 50 nodes** — stale `reputation_state_*.json` files from a previous run contain old node entries. Run the cleanup commands above and restart.

**`ContractLogicError` on blockchain writes** — the node is not registered on-chain yet. This self-resolves within the first epoch.

**`assertion failed` after `deploy.js`** — Windows-only Node.js UV handle cleanup issue. The deployment succeeded; ignore it.
