import subprocess
import time
import os
import requests
import signal
import sys

# Hardhat test accounts (first 8)
PRIVATE_KEYS = [
    "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
    "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d",
    "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a",
    "0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6",
    "0x47e179ec197488593b187f80a00eb0da91f1b9d0b13f8733639f19c30a34926a",
    "0x8b3a350cf5c34c9194ca85829a2df0ec3153be0318b5e2d3348e872092edffba",
    "0x92db14e403b83dfe3df233f83dfa3a0d7096f21ca9b0d6d6b8d88b2b4ec1564e",
    "0x4bbbf85ce3377467afe5d46f804f221813b2bb87f24d81f60f1fcdbf7cbf4356"
]

# 4-TIER DEMONSTRATION
# honest     -> normal behavior                    -> PRIMARY    shard (trust >= 0.60)
# suspicious -> subtle anomalies 25% of the time  -> MONITORING shard (0.38 <= trust < 0.60)
# faulty     -> intermittent failures 50% of time -> QUARANTINE shard (0.20 <= trust < 0.38)
# malicious  -> always lies (fake down/slow/ssl)  -> SLASHED    shard (trust < 0.20)
NODE_MODES = [
    "honest",      # node_sample_1  -> PRIMARY
    "honest",      # node_2  -> PRIMARY
    "suspicious",  # node_3  -> MONITORING
    "suspicious",  # node_4  -> MONITORING
    "faulty",      # node_5  -> QUARANTINE
    "faulty",      # node_6  -> QUARANTINE
    "malicious",   # node_7  -> SLASHED
    "malicious",   # node_8  -> SLASHED
]


def main():
    print("=" * 60)
    print("  4-TIER SHARDING DEMONSTRATION  --  8 Node Cluster")
    print("=" * 60)
    print()
    print("  Tier Assignment:")
    print("  [PRIMARY]    node_sample_1, node_2  -- honest")
    print("  [MONITORING] node_3, node_4  -- suspicious (25% anomalies)")
    print("  [QUARANTINE] node_5, node_6  -- faulty     (50% failures)")
    print("  [SLASHED]    node_7, node_8  -- malicious  (always lies)")
    print()

    nodes = []
    ports = range(8000, 8008)

    # Ensure logs directory exists
    if not os.path.exists("logs"):
        os.makedirs("logs")

    # Start nodes with their assigned behavior modes
    for i, port in enumerate(ports):
        node_id = "node_sample_1" if i == 0 else f"node_{i+1}"
        mode = NODE_MODES[i]
        log_file = f"logs/{node_id}.log"
        print(f"  Starting {node_id} on port {port}  mode=[{mode.upper()}]")

        env = os.environ.copy()
        env["NODE_ID"] = node_id
        env["PORT"] = str(port)
        env["PRIVATE_KEY"] = PRIVATE_KEYS[i]
        env["NODE_MODE"] = mode
        env["MONITORING_INTERVAL"] = "10"   # Fast cycles for quick tier divergence
        env["MONITORED_URLS"] = "https://google.com,https://github.com,https://httpbin.org"

        with open(log_file, "w") as f:
            p = subprocess.Popen(
                [sys.executable, "node_service/main.py"],
                env=env,
                stdout=f, stderr=f
            )
            nodes.append(p)

    print()
    print("Waiting 30 seconds for nodes to initialize and load ML models...")
    for i in range(30):
        time.sleep(1)
        if (i + 1) % 10 == 0:
            print(f"  {30 - (i + 1)} seconds remaining...")

    # Connect all nodes into a full mesh
    print("\nConnecting peers into full mesh network...")
    for port in ports:
        for target_port in ports:
            if port == target_port:
                continue
            target_id = "node_sample_1" if target_port == 8000 else f"node_{target_port - 8000 + 1}"
            peer_data = {"node_id": target_id, "host": "127.0.0.1", "port": target_port}
            try:
                requests.post(f"http://127.0.0.1:{port}/peers", json=peer_data, timeout=5)
            except Exception:
                pass

    print()
    print("Network initialized! Nodes will self-sort into tiers over ~3-5 epochs (3-5 mins).")
    print()
    print("Live monitoring:")
    print("  Dashboard : http://localhost:8501")
    print("  Node 1 API: curl http://127.0.0.1:8000/reputation")
    print()
    print("Expected final tier distribution:")
    print("  PRIMARY    -- node_sample_1, node_2  (ewma ~0.65-0.80)")
    print("  MONITORING -- node_3, node_4  (ewma ~0.40-0.58)")
    print("  QUARANTINE -- node_5, node_6  (ewma ~0.20-0.38)")
    print("  SLASHED    -- node_7, node_8  (ewma < 0.20)")
    print()
    print("Press Ctrl+C to stop all nodes.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping all nodes...")
        for p in nodes:
            try:
                p.terminate()
            except Exception:
                pass
        print("All nodes stopped.")


if __name__ == "__main__":
    main()
