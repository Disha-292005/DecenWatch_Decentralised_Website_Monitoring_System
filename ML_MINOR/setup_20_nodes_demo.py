import json
import os
from datetime import datetime

# Setup reputations for 20 nodes (all PRIMARY/ALLOW honest nodes, no malicious nodes)
NODE_IDS = [f"node_{i}" for i in range(1, 21)]
REPUTATIONS = {f"node_{i}": round(0.80 + 0.01 * i, 2) for i in range(1, 21)}

def setup_demo():
    print("Setting up 20-node honest sharding demonstration...")
    
    node_service_dir = "node_service"
    if not os.path.exists(node_service_dir):
        print(f"Error: {node_service_dir} directory not found.")
        return

    # Master state shared by all nodes
    master_state = {
        "reputation": REPUTATIONS,
        "ewma_reputations": REPUTATIONS,
        "last_updated": datetime.now().isoformat()
    }

    # Seed reputation state for every node
    for node_id in NODE_IDS:
        state_file = os.path.join(node_service_dir, f"reputation_state_{node_id}.json")
        with open(state_file, 'w') as f:
            json.dump(master_state, f, indent=4)
        print(f"  Created state file for {node_id}")

    print("\nDemonstration setup complete for 20 nodes!")

if __name__ == "__main__":
    setup_demo()
