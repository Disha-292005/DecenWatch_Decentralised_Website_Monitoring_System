# DecenWatch: Manual Operation Guide

This guide details how to manually launch the DecenWatch peer-to-peer monitoring network and the live Streamlit dashboard on Windows using the pinned virtual environment.

---

## 1. Prerequisites & Environment

All commands must be run from the repository root using the pinned virtual environment:
- **Python Executable**: `.\venv\Scripts\python.exe`
- **Streamlit**: `.\venv\Scripts\python.exe -m streamlit`
- **Network Ports**:
  - Monitoring Nodes: `http://localhost:8005` through `http://localhost:8024` (ports 8005–8024, 20 nodes total)
  - P2P Gossip Sockets: ports 9005–9024
  - Streamlit Dashboard: `http://localhost:8501`

---

## 2. Startup Commands

### Step A: Start the 20 Monitoring Nodes
In Terminal 1:
```powershell
.\venv\Scripts\python.exe start_20_nodes.py --nodes 20 --role honest --epoch-duration 15
```
* **Flags**:
  * `--nodes 20`: Spawns 20 independent node processes (ports 8005–8024).
  * `--role honest`: Default behavior for all nodes is honest truthful reporting.
  * `--epoch-duration 15`: Consensus epoch length in seconds (defaults to 15s; production uses 60s).
* **Logs**: Node logs are saved to `logs/node_1.log` through `logs/node_20.log`.
* **Shutdown**: Press `Ctrl+C` in Terminal 1 to gracefully terminate all 20 processes.

### Step B: Start the Streamlit Dashboard
In Terminal 2:
```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard\src\app.py --server.port 8501 --server.headless true
```
* **Dashboard URL**: Open [http://localhost:8501](http://localhost:8501) in your browser.
* **Seed Node**: The dashboard automatically connects to seed node `http://127.0.0.1:8005`, queries `/peers`, and discovers all 20 nodes in the mesh.
* **Auto-Refresh**: Live metrics and shard assignments update every 5 seconds.
* **Shutdown**: Press `Ctrl+C` in Terminal 2 to stop Streamlit.

---

## 3. One-Click Automated Startup Script

For convenience, run the PowerShell script from `deliverables/`:
```powershell
.\deliverables\start_manual.ps1
```
This script launches the 20-node cluster in the background, starts Streamlit, monitors cluster health, prints the dashboard URL, and cleanly terminates all node and dashboard processes upon pressing `Ctrl+C`.

---

## 4. Manual Mode Verification

### Absence of Automated Attackers or RL Controllers
- **No Automated Attack Scripts**: By default, `start_20_nodes.py` sets `--malicious-nodes ""` and `--role honest`. No simulated attack scripts or adversarial generators (`rl/attacks.py`, `rl/attacks_v2.py`, `perf/run_shadow_cluster.py`) are active during normal startup.
- **No RL Policy Deployed**: The runtime consensus pipeline (`EnhancedMLConsensusEngine` in `node_service/src/ml_consensus_engine.py`) uses purely deterministic feature extraction and the shipped tree models (Random Forest + Isolation Forest + Meta-Learner). No reinforcement learning policy or neural controller is loaded or active in the execution path.
- **Candidate v3 in Shadow Mode**: When `models/candidate_v3` is present, the node initializes `Candidate v3` strictly in **shadow mode**. It computes scale-invariant normalized latency features and logs `SHADOW_EVAL` lines without altering any live routing, reputation scores, or tiering decisions.

### Dashboard Settings
The Streamlit dashboard (`dashboard/src/app.py`) is strictly a **read-only observer with manual controls**. It contains:
- **No auto-simulation loop**.
- **No attack injection toggle**.
- Keep the dashboard in its default state; it will automatically visualize live honest network telemetry.

---

## 5. Dashboard Controls & Manual Operation

When visiting `http://localhost:8501`, the following interactive controls and inspection tabs are available:

### Sidebar Controls
1. **`▶ Trigger Fresh Scan` Button**:
   - Manually broadcasts a monitoring probe request (`POST /monitor`) across all active nodes for target URLs (`https://google.com`, `https://github.com`, `https://httpbin.org`).
   - Forces nodes to execute an out-of-band monitoring cycle and broadcast reports.
2. **Cluster Status Indicator**: Displays count of active connected nodes (e.g. `🌐 Network: 20 active nodes`).

### Tabbed Views
1. **`🌍 Website Uptime`**:
   - Table displaying real-time probe results across all monitored websites: reachability status (`🟢 UP` / `🔴 DOWN`), HTTP status code, response time in milliseconds, SSL validity (`✅` / `❌`), and timestamp.
   - Interactive Plotly bar chart displaying average latency per website.
2. **`🛡️ Node Reputation`**:
   - Global node leaderboard sorted by reputation score (0.0 to 1.0).
   - Trust tier badge: `🟢 ALLOW`, `🟡 WARN`, `🟠 QUARANTINE`, `🔴 SLASHED`.
   - Assigned shard ID for each node.
   - Color-coded Plotly bar chart of reputation distribution.
3. **`🔷 Dynamic Sharding`**:
   - Current epoch, last reshuffle epoch, and active shard count.
   - Shard cards showing elected Shard Leader (`👑 node_X`) and member nodes.
   - Trust tier distribution donut chart and per-shard tier composition stacked bar chart.
   - Historical reshuffle audit trail and node migration table.
4. **`🔗 Block Explorer`**:
   - Dropdown selection to inspect individual mined blocks (`Block #N - Hash: ...`).
   - Header details: Block ID, Timestamp, Producer Node ID, Previous Block Hash, Merkle Root, Shard ID.
   - Table of monitoring transactions contained within each block.

---

## 6. Manual Runtime Node Injection (Optional Testing)

If you want to manually test Byzantine fault tolerance without scripts, you can change an individual node's behavior mode dynamically via its HTTP API:

```powershell
# Set node_6 to report malicious telemetry:
Invoke-RestMethod -Uri "http://127.0.0.1:8010/node/mode" -Method Post -ContentType "application/json" -Body '{"mode":"malicious"}'

# Revert node_6 back to honest behavior:
Invoke-RestMethod -Uri "http://127.0.0.1:8010/node/mode" -Method Post -ContentType "application/json" -Body '{"mode":"honest"}'
```
Available manual modes: `honest`, `malicious`, `faulty`, `suspicious`, `anomalous_malicious`.

