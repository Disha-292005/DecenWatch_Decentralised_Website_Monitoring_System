import subprocess
import time
import os
import requests
import sys

# Hardhat test accounts (all 20)
PRIVATE_KEYS = [
    "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
    "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d",
    "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a",
    "0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6",
    "0x47e179ec197488593b187f80a00eb0da91f1b9d0b13f8733639f19c30a34926a",
    "0x8b3a350cf5c34c9194ca85829a2df0ec3153be0318b5e2d3348e872092edffba",
    "0x92db14e403b83dfe3df233f83dfa3a0d7096f21ca9b0d6d6b8d88b2b4ec1564e",
    "0x4bbbf85ce3377467afe5d46f804f221813b2bb87f24d81f60f1fcdbf7cbf4356",
    "0xdbda1821b80551c9d65939329250298aa3472ba22feea921c0cf5d620ea67b97",
    "0x2a871d0798f97d79848a013d4936a73bf4cc922c825d33c1cf7073dff6d409c6",
    "0xf214f2b2cd398c806f84e317254e0f0b801d0643303237d97a22a48e01628897",
    "0x701b615bbdfb9de65240bc28bd21bbc0d996645a3dd57e7b12bc2bdf6f192c82",
    "0xa267530f49f8280200edf313ee7af6b827f2a8bce2897751d06a843f644967b1",
    "0x47c99abed3324a2707c28affff1267e45918ec8c3f20b8aa892e8b065d2942dd",
    "0xc526ee95bf44d8fc405a158bb884d9d1238d99f0612e9f33d006bb0789009aaa",
    "0x8166f546bab6da521a8369cab06c5d2b9e46670292d85c875ee9ec20e84ffb61",
    "0xea6c44ac03bff858b476bba40716402b03e41b8e97e276d1baec7c37d42484a0",
    "0x689af8efa8c651a91ad287602527f3af2fe9f6501a7ac4b061667b5a93e037fd",
    "0xde9be858da4a475276426320d5e9262ecfc3ba460bfac56360bfa6c4c28b4ee0",
    "0xdf57089febbacf7ba0bc227dafbffa9fc08a93fdc68e1e42411a14efcf23656e"
]

NODE_MODES = ["honest"] * 20

def main():
    print("=" * 60)
    print("  SCALED 20-NODE TRUST-AWARE SHARDING DEMONSTRATION")
    print("=" * 60)
    print()
    print("  Target: 20 nodes fully sharded (honest modes)")
    print()

    nodes = []
    ports = range(8000, 8020)

    # Ensure logs directory exists
    if not os.path.exists("logs"):
        os.makedirs("logs")

    # Start 20 nodes with their assigned behavior modes
    for i, port in enumerate(ports):
        node_id = f"node_{i+1}"
        mode = NODE_MODES[i]
        log_file = f"logs/{node_id}.log"
        print(f"  Starting {node_id} on port {port}  mode=[{mode.upper()}]")

        env = os.environ.copy()
        env["NODE_ID"] = node_id
        env["PORT"] = str(port)
        env["PRIVATE_KEY"] = PRIVATE_KEYS[i]
        env["NODE_MODE"] = mode
        env["MONITORING_INTERVAL"] = "10"
        env["MONITORED_URLS"] = "https://wikipedia.org,https://mongodb.com,https://google.com,https://github.com,https://httpbin.org"

        with open(log_file, "w") as f:
            p = subprocess.Popen(
                [sys.executable, "node_service/main.py"],
                env=env,
                stdout=f, stderr=f
            )
            nodes.append(p)

    print()
    print("Waiting 45 seconds for 20 nodes to initialize and load ML models...")
    for i in range(45):
        time.sleep(1)
        if (i + 1) % 15 == 0:
            print(f"  {45 - (i + 1)} seconds remaining...")

    # Connect all nodes into a full mesh network
    print("\nConnecting peers into full mesh network...")
    for port in ports:
        for target_port in ports:
            if port == target_port:
                continue
            target_id = f"node_{target_port - 8000 + 1}"
            peer_data = {"node_id": target_id, "host": "127.0.0.1", "port": target_port}
            try:
                requests.post(f"http://127.0.0.1:{port}/peers", json=peer_data, timeout=5)
            except Exception:
                pass

    print()
    print("Network initialized! 20 nodes will sort into shards on the next consensus epochs.")
    print()
    print("Live monitoring:")
    print("  Dashboard : http://localhost:8501")
    print("  Node 1 API: curl http://127.0.0.1:8000/sharding/status")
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
