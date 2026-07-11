import asyncio
import os
import sys
import time
import json
import csv
import numpy as np
import logging
from web3 import Web3
from eth_account import Account
from typing import List, Dict, Tuple

# Add node_service and src directories to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "node_service")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "node_service", "src")))

# -----------------------------------------------------------------------------
# MASSIVE OPTIMIZATION 1: Global Cache for ML Models (Prevents Disk Reloading)
# -----------------------------------------------------------------------------
from src.ml_consensus_engine import EnhancedMLConsensusEngine

_MODEL_CACHE = {}
orig_load_enhanced_models = EnhancedMLConsensusEngine.load_enhanced_models

def patched_load_enhanced_models(self):
    global _MODEL_CACHE
    if "rf_model" in _MODEL_CACHE:
        self.rf_model = _MODEL_CACHE["rf_model"]
        self.rf_feature_cols = _MODEL_CACHE["rf_feature_cols"]
        self.rf_scaler = _MODEL_CACHE["rf_scaler"]
        self.iso_model = _MODEL_CACHE["iso_model"]
        self.behavioral_cols = _MODEL_CACHE["behavioral_cols"]
        self.iso_scaler = _MODEL_CACHE["iso_scaler"]
        self.iso_min = _MODEL_CACHE["iso_min"]
        self.iso_max = _MODEL_CACHE["iso_max"]
        self.meta_model = _MODEL_CACHE["meta_model"]
        self.models_loaded = True
        return

    # Call the original load method
    orig_load_enhanced_models(self)
    
    # Store in global cache
    _MODEL_CACHE["rf_model"] = self.rf_model
    _MODEL_CACHE["rf_feature_cols"] = self.rf_feature_cols
    _MODEL_CACHE["rf_scaler"] = self.rf_scaler
    _MODEL_CACHE["iso_model"] = self.iso_model
    _MODEL_CACHE["behavioral_cols"] = self.behavioral_cols
    _MODEL_CACHE["iso_scaler"] = self.iso_scaler
    _MODEL_CACHE["iso_min"] = self.iso_min
    _MODEL_CACHE["iso_max"] = self.iso_max
    _MODEL_CACHE["meta_model"] = self.meta_model

EnhancedMLConsensusEngine.load_enhanced_models = patched_load_enhanced_models

# -----------------------------------------------------------------------------
# MASSIVE OPTIMIZATION 2: Dynamic & Isolated DB Paths (Prevents Locking & Contention)
# -----------------------------------------------------------------------------
from src.epoch_manager import EpochManager

orig_epoch_manager_init = EpochManager.__init__

def patched_epoch_manager_init(self, node_id, ml_consensus_engine=None, blockchain_client=None):
    # Call original init
    orig_epoch_manager_init(self, node_id, ml_consensus_engine, blockchain_client)
    
    # Direct to unique isolated file path inside results
    temp_db_name = f"temp_{node_id}_{time.time_ns()}.db"
    self.db_path = os.path.join("performance_testing", "results", temp_db_name)
    
    # Initialize SQLite and Genesis Block
    self._init_database_sync()
    from src.block_manager import BlockManager
    self.block_manager = BlockManager(self.db_path)

EpochManager.__init__ = patched_epoch_manager_init

# -----------------------------------------------------------------------------
# MASSIVE OPTIMIZATION 3: Global ABI Cache (Prevents Contract JSON disk reload)
# -----------------------------------------------------------------------------
from src.blockchain_client import BlockchainClient

_ABI_CACHE = None
orig_load_contract = BlockchainClient._load_contract

def patched_load_contract(self):
    global _ABI_CACHE
    if _ABI_CACHE is not None:
        self.contract_abi = _ABI_CACHE
        address = self.config.get('contract_address')
        if not address:
            # Fallback file loader
            deployment_file = os.path.join(os.path.dirname(__file__), '..', '..', 'blockchain', 'deployment.json')
            if os.path.exists(deployment_file):
                with open(deployment_file, 'r') as f:
                    deployment = json.load(f)
                    address = deployment.get('contractAddress') or deployment.get('address')
        self.contract_address = Web3.to_checksum_address(address)
        self.contract = self.w3.eth.contract(
            address=self.contract_address,
            abi=self.contract_abi
        )
        return
    
    orig_load_contract(self)
    _ABI_CACHE = self.contract_abi

BlockchainClient._load_contract = patched_load_contract

# -----------------------------------------------------------------------------
# MASSIVE OPTIMIZATION 4: Global Read Caches for Blockchain client queries
# -----------------------------------------------------------------------------
_REPUTATION_CACHE = {}
_ALL_NODES_CACHE = None
_REGISTERED_NODES_CACHE = {}

orig_get_node_reputation = BlockchainClient.get_node_reputation
def patched_get_node_reputation(self, node_id: str):
    global _REPUTATION_CACHE
    if node_id in _REPUTATION_CACHE:
        return _REPUTATION_CACHE[node_id]
    res = orig_get_node_reputation(self, node_id)
    _REPUTATION_CACHE[node_id] = res
    return res

BlockchainClient.get_node_reputation = patched_get_node_reputation

_ACTIVE_NODE_IDS = None

orig_get_all_nodes = BlockchainClient.get_all_nodes
def patched_get_all_nodes(self):
    global _ACTIVE_NODE_IDS
    if _ACTIVE_NODE_IDS is not None:
        return _ACTIVE_NODE_IDS
    return orig_get_all_nodes(self)

BlockchainClient.get_all_nodes = patched_get_all_nodes

orig_is_node_registered = BlockchainClient.is_node_registered
def patched_is_node_registered(self, node_id: str):
    global _REGISTERED_NODES_CACHE
    if node_id in _REGISTERED_NODES_CACHE:
        return _REGISTERED_NODES_CACHE[node_id]
    res = orig_is_node_registered(self, node_id)
    _REGISTERED_NODES_CACHE[node_id] = res
    return res

BlockchainClient.is_node_registered = patched_is_node_registered

from src.ml_consensus_engine import MLConsensusEngine
from src.shard_manager import DynamicShardManager
from src.website_monitor import WebsiteMonitor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PerformanceEvaluator:
    def __init__(self):
        self.w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:8545"))
        if not self.w3.is_connected():
            raise ConnectionError("Hardhat node not running on port 8545! Start it first.")
        logger.info("Connected to local Hardhat blockchain")
        
        # Load contract info
        contract_path = os.path.join("blockchain", "ProofOfReputation.json")
        with open(contract_path, "r") as f:
            self.contract_json = json.load(f)
        self.contract_address = self.contract_json["address"]
        self.contract_abi = self.contract_json["abi"]
        
        # Setup results folders
        os.makedirs("performance_testing/results", exist_ok=True)
        
        # Fund wallets once
        self.wallets = self._setup_wallets(50)
        
        # Pre-instantiate node pool to reuse across runs
        self.node_pool = self._setup_node_pool(50)
        
    def _setup_wallets(self, count: int) -> List[Account]:
        deployer = self.w3.eth.accounts[0]
        Account.enable_unaudited_hdwallet_features()
        mnemonic = "test test test test test test test test test test test junk"
        
        wallets = []
        for i in range(count):
            acct = Account.from_mnemonic(mnemonic, account_path=f"m/44'/60'/0'/0/{i}")
            wallets.append(acct)
            
        logger.info(f"Funding {count} derived wallets...")
        nonce = self.w3.eth.get_transaction_count(deployer)
        for i, wallet in enumerate(wallets):
            balance = self.w3.eth.get_balance(wallet.address)
            if balance < self.w3.to_wei(5, 'ether'):
                tx = {
                    'from': deployer,
                    'to': wallet.address,
                    'value': self.w3.to_wei(10, 'ether'),
                    'nonce': nonce,
                    'gas': 21000,
                    'gasPrice': self.w3.eth.gas_price
                }
                tx_hash = self.w3.eth.send_transaction(tx)
                nonce += 1
                self.w3.eth.wait_for_transaction_receipt(tx_hash)
                
        logger.info("Wallets successfully set up and funded.")
        return wallets

    def _setup_node_pool(self, count: int) -> List[Dict]:
        logger.info(f"Pre-instantiating pool of {count} nodes...")
        pool = []
        for i in range(count):
            node_id = f"node_{i+1}"
            bc_config = {
                'rpc_url': 'http://127.0.0.1:8545',
                'contract_address': self.contract_address,
                'chain_id': 31337,
                'private_key': self.wallets[i].key.hex(),
                'gas_limit': 3000000,
                'gas_price_gwei': 20
            }
            bc = BlockchainClient(config=bc_config)
            ml = MLConsensusEngine(node_id=node_id)
            em = EpochManager(node_id=node_id, ml_consensus_engine=ml, blockchain_client=bc)
            
            # Register node on-chain once
            bc.register_node(node_id)
            
            pool.append({
                "node_id": node_id,
                "blockchain_client": bc,
                "ml_engine": ml,
                "epoch_manager": em,
                "monitor": WebsiteMonitor(),
                "mode": "honest"
            })
        logger.info("Node pool successfully initialized and registered.")
        return pool

    async def run_eval_matrix(self):
        nodes_configs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        websites_configs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        attack_percentages = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        
        headers = ["nodes", "websites", "attack_percentage", "throughput_tps", "avg_latency_ms", "p95_latency_ms", "attack_detection_rate"]
        
        # Open CSV files for writing
        f_combined = open("performance_testing/results/combined_results.csv", "w", newline="")
        f_throughput = open("performance_testing/results/throughput_results.csv", "w", newline="")
        f_latency = open("performance_testing/results/latency_results.csv", "w", newline="")
        f_attack = open("performance_testing/results/attack_detection_results.csv", "w", newline="")
        
        w_combined = csv.writer(f_combined)
        w_throughput = csv.writer(f_throughput)
        w_latency = csv.writer(f_latency)
        w_attack = csv.writer(f_attack)
        
        w_combined.writerow(headers)
        w_throughput.writerow(["nodes", "websites", "attack_percentage", "total_transactions", "execution_time", "throughput_tps"])
        w_latency.writerow(["nodes", "websites", "attack_percentage", "avg_latency_ms", "min_latency_ms", "max_latency_ms", "p95_latency_ms"])
        w_attack.writerow(["nodes", "websites", "attack_percentage", "actual_malicious", "detected_malicious", "attack_detection_rate"])
        
        total_runs = len(nodes_configs) * len(websites_configs) * len(attack_percentages)
        current_run = 0
        
        for num_nodes in nodes_configs:
            for num_websites in websites_configs:
                for attack_rate in attack_percentages:
                    current_run += 1
                    logger.info(f"[{current_run}/{total_runs}] Running config: Nodes={num_nodes}, Websites={num_websites}, Attack={attack_rate*100}%")
                    
                    # Clear blockchain read caches for this run
                    global _REPUTATION_CACHE, _ALL_NODES_CACHE, _REGISTERED_NODES_CACHE, _ACTIVE_NODE_IDS
                    _REPUTATION_CACHE.clear()
                    _ALL_NODES_CACHE = None
                    _REGISTERED_NODES_CACHE.clear()
                    _ACTIVE_NODE_IDS = [f"node_{i+1}" for i in range(num_nodes)]
                    
                    # Get required slice from the pre-instantiated pool
                    nodes = self.node_pool[:num_nodes]
                    
                    # Reset internal state and configure modes
                    for i, nd in enumerate(nodes):
                        is_malicious = (i < int(num_nodes * attack_rate))
                        nd["mode"] = "malicious" if is_malicious else "honest"
                        
                        # Reset epoch manager lists and dictionaries
                        nd["epoch_manager"].epoch_reports.clear()
                        nd["epoch_manager"].own_reports.clear()
                        nd["epoch_manager"].epoch_decisions.clear()
                        nd["epoch_manager"].submitted_epochs.clear()
                        
                        # Reset ML engine reputations and states
                        nd["ml_engine"].reputation.clear()
                        nd["ml_engine"].ewma_reputations.clear()
                        nd["ml_engine"].mitigation_actions.clear()
                        nd["ml_engine"].anomaly_probabilities.clear()
                        
                        # Setup default reputation mapping for this config's nodes
                        for other_nd in nodes:
                            nd["ml_engine"].reputation[other_nd["node_id"]] = 0.90
                            nd["ml_engine"].ewma_reputations[other_nd["node_id"]] = 0.90
                        
                    # Generate websites
                    websites = [f"https://website_{j+1:02d}.com" for j in range(num_websites)]
                    
                    # Dynamically set node_config.websites in main module so the epoch_manager is aware of them
                    import main
                    if main.node_config is None:
                        class MockNodeConfig:
                            def __init__(self, websites):
                                self.websites = websites
                        main.node_config = MockNodeConfig(websites)
                    else:
                        main.node_config.websites = websites
                    
                    # 2. Start Execution Timer
                    start_time = time.time()
                    epoch_id = int(time.time() // 60)
                    
                    # 3. Dynamic Sharding
                    for nd in nodes:
                        nd["epoch_manager"].shard_manager.on_epoch_complete(epoch_id, nd["ml_engine"], nd["blockchain_client"])
                        
                    sample_node = nodes[0]
                    shard_status = sample_node["epoch_manager"].shard_manager.get_shard_status()
                    shard_count = shard_status.get("n_shards", 1)
                    shards_info = shard_status.get("shards", {})
                    
                    # 4. Website Monitoring Simulation (GOSSIP IN SHARD)
                    latencies = []
                    total_reports = 0
                    
                    for nd in nodes:
                        node_id = nd["node_id"]
                        em = nd["epoch_manager"]
                        shard_id = em.shard_manager.get_node_shard(node_id) or 0
                        assigned_urls = em.shard_manager.get_shard_urls(shard_id, websites)
                        
                        # Generate monitoring reports
                        for url in assigned_urls:
                            total_reports += 1
                            # Simulate monitoring response
                            is_reachable = True
                            resp_time = 120.0 # Base latency
                            
                            if nd["mode"] == "malicious":
                                is_reachable = False # Lie about status
                                resp_time = 900.0 # Latency inflation
                                
                            latencies.append(resp_time)
                            
                            # Construct signed report format
                            signed_report = {
                                "url": url,
                                "response_ms": resp_time,
                                "status_code": 200 if is_reachable else 500,
                                "ssl_valid": True,
                                "is_reachable": is_reachable,
                                "node_address": node_id,
                                "epoch_id": epoch_id,
                                "signature": "0xstubsignature",
                                "report_hash": "0xstubhash"
                            }
                            
                            # Gossip: Save report to all members of this shard
                            shard_members = shards_info.get(str(shard_id), {}).get("members", [])
                            for m in shard_members:
                                member_node = next((n for n in nodes if n["node_id"] == m["node_id"]), None)
                                if member_node:
                                    member_node["epoch_manager"].epoch_reports[epoch_id].append(signed_report)
                                    
                    # 5. ML Consensus & Blockchain Recording
                    tx_latencies = []
                    tp, fn, fp, tn = 0, 0, 0, 0
                    actual_malicious = int(num_nodes * attack_rate)
                    detected_malicious = 0
                    
                    for sid in range(shard_count):
                        leader_id = sample_node["epoch_manager"].shard_manager.get_shard_leader(sid)
                        if not leader_id:
                            continue
                        leader_node = next((n for n in nodes if n["node_id"] == leader_id), None)
                        if leader_node:
                            # Measure real blockchain submission latency
                            bc_start = time.time()
                            await leader_node["epoch_manager"].process_epoch(epoch_id)
                            bc_end = time.time()
                            tx_latencies.append((bc_end - bc_start) * 1000) # milliseconds
                            
                            # Retrieve verdicts to evaluate detection rate
                            decision = leader_node["epoch_manager"].epoch_decisions.get(epoch_id * 10 + sid, {})
                            node_verdicts = decision.get("node_verdicts", {})
                            for nid, verdict in node_verdicts.items():
                                target_node = next((n for n in nodes if n["node_id"] == nid), None)
                                if target_node:
                                    if target_node["mode"] == "malicious":
                                        if verdict == "malicious":
                                            tp += 1
                                        else:
                                            fn += 1
                                    else:
                                        if verdict == "malicious":
                                            fp += 1
                                        else:
                                            tn += 1
                                            
                    detected_malicious = tp
                    attack_detection_rate = (detected_malicious / actual_malicious * 100) if actual_malicious > 0 else 100.0
                    
                    # 6. Metrics Calculations
                    execution_time = time.time() - start_time
                    throughput = total_reports / execution_time if execution_time > 0 else 0
                    
                    # Latency metrics
                    tx_avg = np.mean(tx_latencies) if tx_latencies else 0.0
                    tx_min = np.min(tx_latencies) if tx_latencies else 0.0
                    tx_max = np.max(tx_latencies) if tx_latencies else 0.0
                    tx_p95 = np.percentile(tx_latencies, 95) if tx_latencies else 0.0
                    
                    # Add monitoring and ML latency to e2e latency
                    e2e_latencies = [l + tx_avg for l in latencies]
                    avg_e2e = np.mean(e2e_latencies) if e2e_latencies else 0.0
                    min_e2e = np.min(e2e_latencies) if e2e_latencies else 0.0
                    max_e2e = np.max(e2e_latencies) if e2e_latencies else 0.0
                    p95_e2e = np.percentile(e2e_latencies, 95) if e2e_latencies else 0.0
                    
                    # Write results
                    w_combined.writerow([num_nodes, num_websites, attack_rate * 100, throughput, avg_e2e, p95_e2e, attack_detection_rate])
                    w_throughput.writerow([num_nodes, num_websites, attack_rate * 100, total_reports, execution_time, throughput])
                    w_latency.writerow([num_nodes, num_websites, attack_rate * 100, avg_e2e, min_e2e, max_e2e, p95_e2e])
                    w_attack.writerow([num_nodes, num_websites, attack_rate * 100, actual_malicious, detected_malicious, attack_detection_rate])
                    
                    # Flush files periodically
                    f_combined.flush()
                    f_throughput.flush()
                    f_latency.flush()
                    f_attack.flush()
                    
                    # Clean up temp db files for this config immediately to save disk space
                    for nd in nodes:
                        db_file = nd["epoch_manager"].db_path
                        if os.path.exists(db_file):
                            try:
                                os.remove(db_file)
                            except Exception:
                                pass
                                
        # Close files
        f_combined.close()
        f_throughput.close()
        f_latency.close()
        f_attack.close()
        
        logger.info("Evaluation matrix completed successfully.")

if __name__ == "__main__":
    runner = PerformanceEvaluator()
    asyncio.run(runner.run_eval_matrix())
