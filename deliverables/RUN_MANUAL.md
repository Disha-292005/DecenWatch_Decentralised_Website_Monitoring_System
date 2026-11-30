# DecenWatch: Manual Cluster & Live Attack Operation Guide

This guide provides instructions to manually launch the 20-node DecenWatch peer-to-peer monitoring network, inject live attackers and flaky nodes, inspect shadow detector telemetry, and view live results on the Streamlit dashboard.

---

## 1. Quick Start (One-Click Launch)

From PowerShell in the repository root:
```powershell
.\deliverables\start_manual.ps1
```
By default, this script:
1. Verifies/starts the local Hardhat blockchain on port `8545`.
2. Spawns **20 monitoring nodes** on ports `8005`–`8024` with:
   - **`node_10`** injected as a live **blatant** attacker (`-MaliciousNodes "node_10" -MaliciousRole "blatant"`).
   - **`node_4`** configured as a **flaky honest** node (`-FlakyNodes "node_4"` with 15% random dropouts).
   - The remaining 18 nodes running as fully honest monitors.
3. Launches the Streamlit dashboard on `http://localhost:8501`.
4. Waits for all nodes to peer and loads the dashboard.
5. Shuts down all processes cleanly when you press `Ctrl+C`.

---

## 2. Running Specific Live Attack Scenarios

You can test different adversarial attack vectors by passing parameters to `start_manual.ps1`:

### Attack Options (`-MaliciousRole`):
1. **`blatant`** (Default):
   - Node constantly reports false website status (reports UP sites as DOWN, fake response times 10,000–20,000 ms, or invalid SSL).
   - Expected Outcome: The consensus engine detects blatant lying immediately. Reputation drops to 0.0, placing `node_10` in **QUARANTINE** and then **SLASHED**.
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "node_10" -MaliciousRole "blatant" -FlakyNodes "node_4"
   ```

2. **`flapping`**:
   - Node behaves intermittently, toggling between honest and faulty behavior (50% failure rate).
   - Expected Outcome: Increased variance triggers RF and peer-agreement penalties; node drops into **MONITORING** or **QUARANTINE**.
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "node_10" -MaliciousRole "flapping" -FlakyNodes "node_4"
   ```

3. **`collusion`**:
   - Multiple colluding nodes (e.g. `node_9,node_10`) report coordinated false telemetry.
   - Expected Outcome: Peer agreement graph anomaly detection isolates the minority clique and reduces their Graph Trust scores.
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "node_9,node_10" -MaliciousRole "collusion" -FlakyNodes "node_4"
   ```

4. **`subtle_drift`**:
   - Node introduces a subtle 3–10% latency elevation and 3–10% simulated packet drop rate.
   - Expected Outcome: Isolation Forest and Candidate v3 shadow detector capture peer-relative latency drift without false alarming on honest peers.
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "node_10" -MaliciousRole "subtle_drift" -FlakyNodes "node_4"
   ```

5. **`reactive`**:
   - Adaptive adversary that monitors reputation thresholds and attempts to stay just above quarantine limits.
   - Expected Outcome: Shipped EWMA smoothing and Candidate v3 scale-invariant features track and contain the attacker over successive epochs.
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "node_10" -MaliciousRole "reactive" -FlakyNodes "node_4"
   ```

6. **Pure Honest Baseline** (Zero Attacks):
   ```powershell
   .\deliverables\start_manual.ps1 -MaliciousNodes "" -FlakyNodes ""
   ```

---

## 3. Expected Dashboard Tiers & Network Behavior

When viewing the dashboard at **`http://localhost:8501`** under the default injection:

| Node ID | Injected Behavior | Expected Trust Tier | Dashboard Status Badge | Action Taken |
| :--- | :--- | :--- | :--- | :--- |
| **`node_10`** | Blatant Attacker | **QUARANTINE / SLASHED** | 🔴 `SLASHED` or 🟠 `QUARANTINE` | Blocked from consensus, isolated from primary shard |
| **`node_4`** | Flaky Honest (15% dropouts) | **PRIMARY / MONITORING** | 🟢 `ALLOW` or 🟡 `WARN` | Retained in network; **ZERO false quarantine** |
| **All Other Nodes** | Honest Monitors | **PRIMARY** | 🟢 `ALLOW` (Reputation ~0.999) | Active in primary shard, producing blocks |

---

## 4. CLI Inspection & REST API Endpoints

While the cluster is running, you can inspect node state directly from another terminal:

### 1. Peer Discovery (`/peers`)
Verify that node `node_1` (port 8005) sees all 19 other nodes in the mesh:
```powershell
curl http://localhost:8005/peers
# Returns JSON with total_peers: 19 and peer URLs for ports 8006-8024
```

### 2. Candidate v3 Shadow Detector Status (`/shadow/status`)
Inspect real-time shadow detector output on node `node_1`:
```powershell
curl http://localhost:8005/shadow/status
```
Example JSON response:
```json
{
  "node_id": "node_1",
  "current_epoch": 12,
  "act_on_candidate": false,
  "model_hash": "9757ec17001fbd7d94e221370251787c8a0050807be18597f8c0529dcfd0be3c",
  "nodes": {
    "node_10": {
      "shipped_score": 0.0,
      "candidate_score": 0.019,
      "hypothetical_tier": "SLASHED",
      "history_epochs": [7, 8, 9, 10, 11, 12]
    },
    "node_4": {
      "shipped_score": 0.998,
      "candidate_score": 0.975,
      "hypothetical_tier": "PRIMARY",
      "history_epochs": [7, 8, 9, 10, 11, 12]
    }
  }
}
```

### 3. Consensus Reputations (`/consensus/reputations`)
Inspect consensus reputation scores across the cluster:
```powershell
curl http://localhost:8005/consensus/reputations
```

### 4. Dynamic Sharding Status (`/sharding/status`)
Inspect shard allocations, elected shard leaders, and quarantined nodes:
```powershell
curl http://localhost:8005/sharding/status
```

---

## 5. Dashboard Features & Tab Guide

Navigate to `http://localhost:8501` to explore the tabs:

1. **🌍 Website Uptime**: Real-time HTTP reachability, latency, and SSL status across monitored websites.
2. **🛡️ Node Reputation**: Global leaderboard of node reputations, tier badges, and shard assignments.
3. **👥 Detector (Shadow)**:
   - Candidate v3 model integrity verification (SHA-256 hash check).
   - Side-by-side comparison table of Shipped score vs Candidate score and hypothetical tier.
   - 60-epoch historical score trajectory chart comparing shipped vs candidate detector outputs.
4. **📊 Evaluation (Simulation)**:
   - Full evaluation report rendered from `perf/final/REPORT.md`.
   - Closed-loop RL controller benchmark table from `rl_v4/artifacts/evaluation_results.json`.
   - Plotly bar chart with 95% bootstrap confidence intervals.
   - Footnote stating: *"Simulation results; not live node traffic."*
5. **🔷 Dynamic Sharding & Block Explorer**:
   - Real-time shard allocations, elected shard leaders, and blockchain block inspection.

---

## 6. Clean Shutdown

To stop the entire cluster and dashboard:
- Simply press **`Ctrl+C`** in the PowerShell window running `start_manual.ps1`.
- The script automatically sends termination signals to all 20 node processes, Hardhat blockchain, and Streamlit dashboard.
