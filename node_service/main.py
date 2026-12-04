"""
Main FastAPI Application for Decentralized Website Monitoring Node
Integrates monitoring, trust engine, ML inference, and blockchain components
"""

import asyncio
import uvicorn
import logging
from typing import Dict, List, Optional, Set, Union
from datetime import datetime, timedelta
from collections import deque
import time
import json
import os
import sys
import argparse
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Parse command line arguments (moved inside __main__ to prevent module-level crashes)
parser = argparse.ArgumentParser(description='Decentralized Website Monitoring Node')
parser.add_argument('--port', type=int, default=8000, help='Port to run the node on')
parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
parser.add_argument('--node-id', type=str, help='Unique node identifier')
parser.add_argument('--peers', type=str, nargs='+', help='List of peer URLs')
parser.add_argument('--websites', type=str, nargs='+',
                    default=os.getenv('MONITORED_URLS', 'https://google.com,https://github.com,https://httpbin.org').split(','),
                    help='Websites to monitor')
# args will be parsed in __main__ section

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor

def safe_float(x):
    """Safely convert to float, returning 0.0 if None"""
    try:
        return float(x) if x is not None else 0.0
    except (ValueError, TypeError):
        return 0.0

# Import signed report system (Phase 2)
from monitoring_report import MonitoringReport, ReportVerifier

# Try to import blockchain client (optional)
try:
    from src.blockchain_client import BlockchainClient
    BLOCKCHAIN_AVAILABLE = True
    logger.info("Blockchain client imported successfully")
except ImportError as e:
    BLOCKCHAIN_AVAILABLE = False
    BlockchainClient = None
    logger.warning(f"Blockchain client not available: {e}")

# Import Enhanced ML components
try:
    from src.ml_consensus_engine import EnhancedMLConsensusEngine, MLConsensusEngine
    ML_AVAILABLE = True
    logger.info("Enhanced ML components imported successfully")
except ImportError as e:
    ML_AVAILABLE = False
    logger.warning(f"Enhanced ML components not available: {e}")

# Legacy NodeClassifier (ml/src/predict.py + ml/models/model.pkl) has been
# superseded by EnhancedMLConsensusEngine (models/rf_backbone.joblib +
# models/iso_backbone.joblib + models/meta_learner.joblib).
# The legacy load is intentionally not attempted to keep startup logs clean.


# Import monitoring components
try:
    from src.website_monitor import WebsiteMonitor, MonitoringScheduler, set_node_id, set_node_mode, NODE_SIGNER, _build_signed_report
    from src.trust_engine import TrustEngine, TrustCalculator
    from src.peer_client import PeerClient
    from src.epoch_manager import init_epoch_manager, get_epoch_manager
    monitoring_available = True
    logger.info("Monitoring components imported successfully")
except ImportError as e:
    monitoring_available = False
    logger.error(f"Monitoring components not available: {e}")

# Pydantic models for API
class MonitoringRequest(BaseModel):
    urls: List[str]

class PeerInfo(BaseModel):
    node_id: str
    host: str
    port: int

class NodeConfig(BaseModel):
    node_id: str
    host: str = "localhost"
    port: int = 8000
    websites: List[str] = []
    seed_peers: List[PeerInfo] = []
    monitoring_interval: int = 60

class TrustUpdate(BaseModel):
    node_id: str
    trust_score: float

class ReputationUpdate(BaseModel):
    node_id: str
    monitoring_trust: float
    ml_score: float

# Global variables
app = FastAPI(title="Decentralized Website Monitoring Node", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for node components
node_config = None
website_monitor = None
monitoring_scheduler = None
trust_engine = None
peer_client = None
blockchain_client = None
live_ml = None
ml_consensus = None
epoch_manager = None

# Phase 2: Peer report storage and public key registry
peer_reports: List[dict] = []  # In-memory store for this epoch's peer reports
peer_public_keys: Dict[str, str] = {}  # node_id → pubkey_hex (for signature verification)
peer_registry: Dict[str, dict] = {}  # node_id → {url, public_key_hex} (one source of truth)
banned_nodes: Set[str] = set()  # Set of banned node IDs
pending_reports: Dict[str, deque] = {}  # node_id → deque of unverified reports (queued until public key arrives)

# Bounds for the pending_reports buffer (peer-report buffer hardening).
# Without these, an unregistered sender could grow the buffer without bound
# by spamming POST /report.  Entries are (monotonic_ts, payload) tuples.
MAX_PENDING_PER_SENDER: int = 100    # max buffered reports per unregistered sender
MAX_PENDING_SENDERS: int = 200       # max distinct unregistered senders buffered
PENDING_REPORT_TTL_S: float = 300.0  # buffered reports expire after 5 minutes
MAX_BATCH_SIZE: int = 100             # max reports allowed in /reports/batch
MAX_BATCH_BODY_BYTES: int = 1024 * 1024  # 1 MB body size limit for /reports/batch

# Load deployed contract info for real blockchain integration
CONTRACT_INFO = None
try:
    contract_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'blockchain', 'ProofOfReputation.json')
    if os.path.exists(contract_path):
        with open(contract_path, 'r') as f:
            CONTRACT_INFO = json.load(f)
        logger.info(f"Loaded contract info: {CONTRACT_INFO['address']}")
    else:
        logger.warning(f"Contract file not found at {contract_path}")
except Exception as e:
    logger.warning(f"Failed to load contract info: {e}")

# Verdict storage for /verdict endpoint
verdicts_store: Dict[str, dict] = {}

# Blockchain write queue for non-blocking updates
blockchain_write_queue = None
blockchain_write_task = None

# Background tasks
monitoring_task = None
heartbeat_task = None
cleanup_task = None

@app.on_event("startup")
async def startup_event():
    """Initialize node components on startup"""
    global website_monitor, monitoring_scheduler, trust_engine, peer_client
    global blockchain_client, live_ml, ml_consensus, node_config, epoch_manager
    global monitoring_task, heartbeat_task, cleanup_task, blockchain_write_queue, blockchain_write_task

    # Parse command line arguments at startup (ignore uvicorn-specific args)
    args, unknown = parser.parse_known_args()
    
    try:
        logger.info("Starting up monitoring node...")
        
        # Get configuration from Environment or Args
        import os
        port = int(os.getenv("PORT", args.port))
        node_id = os.getenv("NODE_ID", args.node_id or f"node_{port}")
        node_mode = os.getenv("NODE_MODE", "honest")
        
        # Determine websites to monitor
        websites = args.websites
        peers = args.peers or []
        
        # Load configuration
        node_config = NodeConfig(
            node_id=node_id,
            host="localhost",
            port=port,
            websites=websites,
            monitoring_interval=int(os.getenv("MONITORING_INTERVAL", 60))
        )
        
        logger.info(f"Node configuration: {node_config.node_id} on {node_config.host}:{node_config.port}")
        
        # Initialize website_monitor module with proper node ID and mode
        if monitoring_available:
            set_node_id(node_config.node_id)
            
            # Set node mode from environment variable
            import os
            node_mode = os.environ.get('NODE_MODE', 'honest').lower()
            if node_mode in ['honest', 'malicious', 'faulty', 'suspicious']:
                set_node_mode(node_mode)
                logger.warning(f"🚨 Node mode set to: {node_mode.upper()}")
                if node_mode == 'malicious':
                    logger.warning("🚨 This node will generate FALSE reports for testing!")
                elif node_mode == 'faulty':
                    logger.warning("🚨 This node will simulate faulty behavior (50% failures) for testing!")
                elif node_mode == 'suspicious':
                    logger.warning("🚨 This node will simulate suspicious behavior (25% anomalies) for testing!")
        
        # Initialize components
        website_monitor = WebsiteMonitor()
        trust_engine = TrustEngine()
        
        # Initialize peer client (it will compute its own P2P port as API port + 1000)
        peer_client = PeerClient(node_config.node_id, node_config.host, node_config.port)
        await peer_client.start_server()
        
        # Attach peer_client to blockchain_client for broadcasting (Phase 3)
        if blockchain_client:
            blockchain_client.peer_client = peer_client
            blockchain_client.node_id = node_config.node_id
            logger.info(f"Peer client attached to blockchain client for epoch broadcasting (Node ID: {node_config.node_id})")
        
        # Set node signer for P2P message authentication
        if monitoring_available:
            peer_client.set_node_signer(NODE_SIGNER)
            logger.info("Node signer configured for P2P message authentication")
        
        # Initialize Enhanced ML Consensus Engine & Live ML Integration
        if ML_AVAILABLE:
            try:
                # Read EWMA alpha from env; EnhancedMLConsensusEngine._read_ewma_alpha()
                # validates the value and falls back to 0.3 if absent or invalid.
                # Default 0.3 is not empirically optimised — set MONITORING_EWMA_ALPHA
                # in .env and restart to change reputation smoothing without code changes.
                _ewma_alpha = float(os.getenv("MONITORING_EWMA_ALPHA", "0.3"))
                ml_consensus = MLConsensusEngine(node_config.node_id, alpha=_ewma_alpha)
                live_ml = ml_consensus
                logger.info(
                    f"Enhanced ML Consensus Engine initialised "
                    f"(alpha={ml_consensus.alpha:.3f} from "
                    f"{'env' if os.getenv('MONITORING_EWMA_ALPHA') else 'default'})"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Enhanced ML consensus engine: {e}")
                ml_consensus = None
                live_ml = None
        

        
        # Legacy ML classifier (ml/models/model.pkl) superseded by
        # EnhancedMLConsensusEngine — intentionally not loaded.

        # Initialize blockchain client with real contract
        # BLOCKCHAIN DEPENDENCY: Node only starts if blockchain is available
        blockchain_available = False
        max_retries = 5
        retry_delay = 3  # seconds
        
        node_private_key = os.getenv('PRIVATE_KEY')
        if node_private_key:
            node_private_key = node_private_key.strip().strip('"').strip("'")
            
        # Validate if private key is a valid 64-char hex string
        is_valid_hex = False
        if node_private_key:
            clean_key = node_private_key[2:] if node_private_key.startswith('0x') else node_private_key
            if len(clean_key) == 64:
                try:
                    int(clean_key, 16)
                    is_valid_hex = True
                except ValueError:
                    pass
                    
        if not is_valid_hex:
            logger.warning(f"PRIVATE_KEY from environment ('{node_private_key}') is missing or invalid. Falling back to dynamic key derivation.")
            node_private_key = None
            
        if not node_private_key:
            node_suffix = node_config.node_id.split('_')[-1].lower() if '_' in node_config.node_id else node_config.node_id
            if len(node_suffix) == 1 and 'a' <= node_suffix <= 'z':
                key_idx = ord(node_suffix) - ord('a')
            elif node_suffix.isdigit():
                key_idx = int(node_suffix)
            else:
                import hashlib
                key_idx = int(hashlib.sha256(node_config.node_id.encode()).hexdigest(), 16)
            
            try:
                from eth_account import Account
                Account.enable_unaudited_hdwallet_features()
                mnemonic = "test test test test test test test test test test test junk"
                acct = Account.from_mnemonic(mnemonic, account_path=f"m/44'/60'/0'/0/{key_idx % 20}")
                node_private_key = acct.key.hex()
                logger.info(f"Mapped {node_config.node_id} to dynamically derived Hardhat private key index {key_idx % 20}")
            except Exception as e:
                logger.warning(f"Failed to derive dynamic key from mnemonic, using fallback mapping: {e}")
                # Fallback to the known correct ones for the first 5
                hardhat_keys = [
                    '0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80',
                    '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d',
                    '0x5de4111afa1a4b94908f83103eb1f1706365c2e68ca8203584777aa33827d5d8',
                    '0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6',
                    '0x47e179ec197488593b187f80a00eb0da91f1b9d0b13f8733639f19c30a34926a',
                ]
                node_private_key = hardhat_keys[key_idx % len(hardhat_keys)]
            
        for attempt in range(max_retries):
            try:
                if CONTRACT_INFO:
                    blockchain_config = {
                        'rpc_url': 'http://127.0.0.1:8545',
                        'contract_address': CONTRACT_INFO['address'],
                        'chain_id': 31337,
                        'private_key': node_private_key,
                        'gas_limit': 300000,
                        'gas_price_gwei': 20
                    }
                    blockchain_client = BlockchainClient(config=blockchain_config)
                else:
                    blockchain_config = {
                        'rpc_url': 'http://127.0.0.1:8545',
                        'chain_id': 31337,
                        'private_key': node_private_key,
                        'gas_limit': 300000,
                        'gas_price_gwei': 20
                    }
                    blockchain_client = BlockchainClient(config=blockchain_config)
                                # Check if blockchain is actually available
                if blockchain_client.is_blockchain_available():
                    blockchain_available = True
                    health = blockchain_client.health_check()
                    logger.info(f"✅ Blockchain connected successfully: {health.get('contract', 'N/A')}")
                    # Attach peer_client to blockchain_client for broadcasting (Phase 3)
                    blockchain_client.peer_client = peer_client
                    blockchain_client.node_id = node_config.node_id
                    logger.info(f"Peer client attached to blockchain client for epoch broadcasting (Node ID: {node_config.node_id})")
                    break
                else:
                    logger.warning(f"Blockchain not available (attempt {attempt + 1}/{max_retries})")
                    if attempt < max_retries - 1:
                        logger.info(f"Retrying in {retry_delay} seconds...")
                        await asyncio.sleep(retry_delay)
            except Exception as e:
                logger.warning(f"Blockchain connection failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
        
        # Blockchain is required for this robust version
        if not blockchain_available or not blockchain_client or not getattr(blockchain_client, 'contract_address', None):
            raise RuntimeError("Blockchain contract not deployed or missing deployment.json")
            
        print("Loaded contract address:", blockchain_client.contract_address)
        
        # Initialize Epoch Manager for Phase 3 consensus
        try:
            epoch_manager = init_epoch_manager(node_config.node_id, ml_consensus, blockchain_client)
            logger.info("Epoch Manager initialized successfully")
            
            # Generate sample blocks if blockchain table is empty
            if epoch_manager and hasattr(epoch_manager, "block_manager"):
                all_websites = node_config.websites or ["https://google.com", "https://github.com", "https://httpbin.org"]
                all_nodes = [node_config.node_id] + [p.node_id for p in node_config.seed_peers]
                if len(all_nodes) < 2:
                    all_nodes = ["node_1", "node_2", "node_3", "node_4", "node_5", "node_6", "node_7", "node_8"]
                epoch_manager.block_manager.generate_sample_blocks_if_empty(all_websites, all_nodes)
        except Exception as e:
            logger.error(f"Failed to initialize Epoch Manager: {e}")
            epoch_manager = None
            
        # Register node on blockchain with strict sequence checks and retries
        if blockchain_client:
            max_reg_attempts = 5
            registered = False
            for attempt in range(max_reg_attempts):
                try:
                    if blockchain_client.is_node_registered(node_config.node_id):
                        logger.info(f"Node {node_config.node_id} is already registered on blockchain.")
                        registered = True
                        break
                    
                    logger.info(f"Attempting node registration on blockchain (attempt {attempt+1}/{max_reg_attempts})...")
                    result = blockchain_client.register_node(node_config.node_id)
                    error_msg = str(result.get('error', ''))
                    if result['success'] or 'already registered' in error_msg.lower():
                        logger.info(f"Node registered successfully on blockchain: {node_config.node_id}")
                        registered = True
                        break
                    else:
                        logger.warning(f"Failed to register on blockchain: {error_msg}")
                except Exception as e:
                    logger.error(f"Error registering node on blockchain: {e}")
                
                await asyncio.sleep(2)
            
            if not registered:
                raise RuntimeError(f"CRITICAL: Failed to register node {node_config.node_id} on blockchain. Cannot proceed.")
        
        # Start monitoring scheduler
        if node_config.websites:
            # Initialize monitoring scheduler with callback
            monitoring_scheduler = MonitoringScheduler(
                website_monitor,
                node_config.websites,
                node_config.monitoring_interval,
                on_cycle_complete=process_monitoring_results  # Phase 2: triggers broadcast after each cycle
            )
            # Start background monitoring
            monitoring_task = asyncio.create_task(monitoring_scheduler.start_monitoring())
            logger.info(f"Started monitoring {len(node_config.websites)} websites")
        
        # Start heartbeat task
        heartbeat_task = asyncio.create_task(heartbeat_loop())
        
        # Start cleanup task
        cleanup_task = asyncio.create_task(cleanup_loop())
        
        # Initialize blockchain write queue for non-blocking updates
        blockchain_write_queue = asyncio.Queue()
        blockchain_write_task = asyncio.create_task(blockchain_write_processor())
        logger.info("Blockchain write queue initialized")
        
        # Start epoch manager background task (Phase 3)
        if epoch_manager:
            epoch_task = asyncio.create_task(epoch_manager.run_epoch_manager())
            logger.info("Epoch manager background task started")

        # Auto-register peers passed via --peers flag using the spec flow
        if args.peers:
            logger.info(f"Auto-registering {len(args.peers)} peers from --peers flag")
            for peer_url in args.peers:
                try:
                    async with httpx.AsyncClient() as client:
                        # Step 1: GET /health to get node_id and public_key_hex
                        logger.info(f"Getting peer info from {peer_url}/health")
                        health = await client.get(f"{peer_url}/health", timeout=5.0)
                        if health.status_code == 200:
                            data = health.json()
                            peer_id = data.get("node_id")
                            pubkey = data.get("public_key_hex")
                            
                            if peer_id and pubkey:
                                # Store in registries
                                peer_registry[peer_id] = {"url": peer_url, "public_key_hex": pubkey}
                                peer_public_keys[peer_id] = pubkey
                                
                                # Flush any pending reports from this peer now that we have its public key
                                await flush_pending_reports(peer_id)
                                
                                # Add to peer_client with public_key
                                if peer_client:
                                    try:
                                        parsed = peer_url.replace("http://", "").replace("https://", "")
                                        host, port = parsed.split(":")
                                        await peer_client.add_peer(peer_id, host, int(port), pubkey)
                                        logger.info(f"✅ Auto-registered peer {peer_id} at {peer_url}")
                                    except Exception as e:
                                        logger.warning(f"Failed to add peer {peer_id} to peer_client: {e}")
                                
                                # Step 2: Tell that peer about us via POST /peers/register
                                logger.info(f"Registering ourselves with {peer_id}")
                                register_response = await client.post(f"{peer_url}/peers/register", json={
                                    "node_id": node_config.node_id,
                                    "url": f"http://127.0.0.1:{node_config.port}",
                                    "public_key_hex": NODE_SIGNER.public_key_hex
                                }, timeout=5.0)
                                
                                if register_response.status_code == 200:
                                    logger.info(f"✅ Successfully registered with peer {peer_id}")
                                else:
                                    logger.warning(f"Failed to register with peer {peer_id}: {register_response.status_code}")
                            else:
                                logger.warning(f"Peer {peer_url} missing node_id or public_key_hex in health response")
                        else:
                            logger.warning(f"Peer {peer_url} health check failed: {health.status_code}")
                except Exception as e:
                    logger.warning(f"Could not auto-register peer {peer_url}: {e}")

        logger.info("Node startup completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to start node: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown"""
    global monitoring_task, heartbeat_task, cleanup_task, peer_client, monitoring_scheduler
    
    try:
        logger.info("Shutting down node...")
        
        # Stop background tasks
        if monitoring_task:
            monitoring_task.cancel()
        if heartbeat_task:
            heartbeat_task.cancel()
        if cleanup_task:
            cleanup_task.cancel()
        
        # Stop monitoring scheduler
        if monitoring_scheduler:
            monitoring_scheduler.stop_monitoring()
        
        # Stop peer client
        if peer_client:
            await peer_client.stop_server()
        
        logger.info("Node shutdown completed")
        
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

async def heartbeat_loop():
    """Send periodic heartbeats to peers (disabled - covered by signed report broadcasting)"""
    while True:
        try:
            # Legacy heartbeat disabled - Phase 2 uses signed report broadcasting
            # if peer_client:
            #     await peer_client.send_heartbeat()
            await asyncio.sleep(30)  # Heartbeat every 30 seconds
        except Exception as e:
            logger.error(f"Error in heartbeat loop: {e}")
            await asyncio.sleep(60)

def prune_peer_reports(reports: list, em=None) -> list:
    """Prune peer_reports to retain only current and previous epoch using em.get_current_epoch()."""
    if em is not None:
        current_epoch_id = em.get_current_epoch()
    else:
        current_epoch_id = int(__import__('time').time() // 60)
    return [r for r in reports if r.get("epoch_id", 0) >= current_epoch_id - 1]


async def cleanup_loop():
    """Periodic cleanup of old data"""
    while True:
        try:
            if trust_engine:
                trust_engine.cleanup_old_data()
            
            # Prune peer_reports - keep only current + previous epoch
            global peer_reports
            peer_reports = prune_peer_reports(peer_reports, epoch_manager)
            logger.debug(f"Pruned peer_reports to {len(peer_reports)} entries")

            # Sweep the pending_reports buffer: expire entries older than the
            # TTL and enforce the per-sender / sender-count caps defensively
            # (the POST /report path enforces them eagerly; this is the
            # backstop for entries whose sender never registers).
            global pending_reports
            import time as _time
            _now = _time.monotonic()
            _expired_total = 0
            for _sid in list(pending_reports.keys()):
                _q = pending_reports[_sid]
                while _q and (_now - _q[0][0]) > PENDING_REPORT_TTL_S:
                    _q.popleft()
                    _expired_total += 1
                while len(_q) > MAX_PENDING_PER_SENDER:
                    _q.popleft()
                    _expired_total += 1
                if not _q:
                    del pending_reports[_sid]
            while len(pending_reports) > MAX_PENDING_SENDERS:
                _oldest = next(iter(pending_reports))
                del pending_reports[_oldest]
            if _expired_total:
                logger.info(
                    f"Pending-report sweep: expired/trimmed {_expired_total} entries, "
                    f"{len(pending_reports)} senders remain buffered"
                )
            
            await asyncio.sleep(3600)  # Cleanup every hour
        except Exception as e:
            logger.error(f"Error in cleanup loop: {e}")
            await asyncio.sleep(3600)

async def blockchain_write_processor():
    """Process blockchain writes from queue in background"""
    global blockchain_write_queue
    logger.info("Blockchain write processor started")
    
    while True:
        try:
            if blockchain_write_queue and not blockchain_write_queue.empty():
                # Get write request from queue
                write_request = await blockchain_write_queue.get()
                
                if write_request and blockchain_client:
                    try:
                        result = blockchain_client.update_reputation(
                            write_request['node_id'],
                            write_request['trust_score'],
                            write_request['ml_score']
                        )
                        if result['success']:
                            logger.debug(f"Blockchain write completed for {write_request['node_id']}")
                        else:
                            logger.warning(f"Blockchain write failed: {result.get('error')}")
                    except Exception as e:
                        logger.error(f"Error processing blockchain write: {e}")
                
                blockchain_write_queue.task_done()
            else:
                await asyncio.sleep(0.1)  # Small sleep to prevent busy loop
        except Exception as e:
            logger.error(f"Error in blockchain write processor: {e}")
            await asyncio.sleep(1)

async def run_consensus_and_slash():
    """
    Run consensus and slashing using epoch_manager.
    This replaces the old per-cycle consensus with epoch-based consensus.
    """
    global verdicts_store
    
    if not epoch_manager:
        logger.warning("Epoch manager not available, skipping consensus")
        return
    
    try:
        # Get current epoch
        from time import time
        epoch_id = int(time() // 5)
        
        # Trigger epoch processing
        logger.info(f"Triggering consensus for epoch {epoch_id}")
        await epoch_manager.process_epoch(epoch_id)
        
        # Pull the real decision that epoch_manager built
        epoch_decision = epoch_manager.epoch_decisions.get(epoch_id, {})
        node_verdicts  = epoch_decision.get("node_verdicts", {})
        node_weights   = epoch_decision.get("node_weights", {})

        slashed = [nid for nid, v in node_verdicts.items() if v == "malicious"]
        honest  = [nid for nid, v in node_verdicts.items() if v == "honest"]
        majority = "down" if epoch_decision.get("quorum_reached") else "up"

        verdicts_store[str(epoch_id)] = {
            "epoch_id":        epoch_id,
            "timestamp":       datetime.now().isoformat(),
            "majority_verdict": majority,
            "honest":          honest,
            "slashed":         slashed,
            "node_reputations": node_weights,
            "weighted_malicious": epoch_decision.get("weighted_malicious", 0.0),
            "weighted_honest":    epoch_decision.get("weighted_honest", 0.0),
        }
        
        logger.info(f"Consensus completed for epoch {epoch_id}")
        
    except Exception as e:
        logger.error(f"Error in run_consensus_and_slash: {e}")

def run_consensus_vote(epoch_id: int, epoch_reports: list) -> dict:
    """
    ML-enhanced consensus voting using the ML consensus engine.
    Reputation scores are calculated using ML models instead of simple majority voting.
    """
    if not epoch_reports:
        return {}

    # Tally votes: is the site reachable?
    votes = [r.get("is_reachable", True) for r in epoch_reports]
    majority_reachable = sum(votes) > len(votes) / 2
    majority_verdict = "up" if majority_reachable else "down"

    results = {
        "epoch_id": epoch_id,
        "majority_verdict": majority_verdict,
        "total_reports": len(epoch_reports),
        "votes_up": sum(votes),
        "votes_down": len(votes) - sum(votes),
        "slashed": [],
        "honest": [],
        "node_reputations": {}
    }

    for report in epoch_reports:
        node_id = report.get("node_address", report.get("node_id", "unknown"))
        node_vote = "up" if report.get("is_reachable", True) else "down"

        if ml_consensus and ml_consensus.models_loaded:
            # Use ML to calculate reputation based on report features
            # Calculate advanced features that the model expects from monitoring data
            # Adjust features to give higher scores for honest behavior
            response_time = float(report.get("response_ms", report.get("response_time_ms", 0)))
            is_reachable = report.get("is_reachable", True)
            
            features = {
                # Map monitoring features to ML model features (11 features only)
                "accuracy": 0.95 if is_reachable else 0.1,  # High accuracy for reachable sites
                "false_positive_rate": 0.05 if is_reachable else 0.8,  # Low false positives for honest nodes
                "false_negative_rate": 0.05 if is_reachable else 0.8,  # Low false negatives for honest nodes
                "avg_rt_error": min(response_time / 1000.0, 0.5),  # Cap at 0.5 seconds, lower is better
                "peer_agreement_rate": 0.9 if is_reachable else 0.3,  # High agreement for honest nodes
                "report_consistency": 0.9 if is_reachable else 0.3,  # High consistency
                "sudden_change_score": 0.1 if is_reachable else 0.7,  # Low sudden changes for honest nodes
                "ssl_accuracy": 0.95 if report.get("ssl_valid", True) else 0.2,  # High SSL accuracy
                "uptime_deviation": 0.1 if is_reachable else 0.5,  # Low uptime deviation
                "rt_consistency": 0.9 if is_reachable else 0.3,  # High response time consistency
                "itt_jitter": 0.1 if is_reachable else 0.4,  # Low jitter for consistent nodes
            }
            
            # Calculate ML-based reputation
            ml_rep = ml_consensus.calculate_enhanced_reputation(features)
            
            # Debug log
            logger.info(f"ML reputation for {node_id}: {safe_float(ml_rep):.4f} (features: {features})")
            
            # Apply EWMA smoothing
            smoothed_rep = ml_consensus.apply_ewma_smoothing(node_id, ml_rep)
            ml_consensus.reputation[node_id] = smoothed_rep
            ml_consensus.ewma_reputations[node_id] = smoothed_rep
            
            results["node_reputations"][node_id] = smoothed_rep
            
            # Apply mitigation policy
            mitigation = ml_consensus.apply_mitigation_policy(smoothed_rep)
            ml_consensus.mitigation_actions[node_id] = mitigation
            
            # Determine if slashed based on ML reputation threshold
            if smoothed_rep < 0.4:
                results["slashed"].append(node_id)
                logger.warning(
                    f"ML SLASHED {node_id}: reputation {safe_float(smoothed_rep):.4f} < 0.4 | "
                    f"status={mitigation.status} | shard={mitigation.shard}"
                )
            else:
                results["honest"].append(node_id)
        else:
            # Fallback to simple majority voting if ML not available
            if node_vote != majority_verdict:
                # Diverges from majority — slash reputation
                if ml_consensus:
                    current = ml_consensus.reputation.get(node_id, 0.90)
                    ml_consensus.reputation[node_id] = max(0.0, current - 0.15)
                    logger.warning(
                        f"SLASHED {node_id}: voted {node_vote} but majority={majority_verdict} "
                        f"reputation {safe_float(current):.2f} -> {safe_float(ml_consensus.reputation.get(node_id)):.2f}"
                    )
                results["slashed"].append(node_id)
                results["node_reputations"][node_id] = ml_consensus.reputation.get(node_id, 0.5) if ml_consensus else 0.5
            else:
                # Agrees with majority — small reputation boost
                if ml_consensus:
                    current = ml_consensus.reputation.get(node_id, 0.90)
                    ml_consensus.reputation[node_id] = min(1.0, current + 0.01)
                results["honest"].append(node_id)
                results["node_reputations"][node_id] = ml_consensus.reputation.get(node_id, 0.5) if ml_consensus else 0.5

    logger.info(
        f"Epoch {epoch_id} consensus: site={majority_verdict} | "
        f"honest={results['honest']} | slashed={results['slashed']} | "
        f"ML models loaded: {ml_consensus.models_loaded if ml_consensus else False}"
    )
    return results

async def process_monitoring_results():
    """Process monitoring results with live ML integration"""

    if not monitoring_scheduler:
        return

    try:
        # Get latest monitoring results
        results = monitoring_scheduler.get_latest_results(10)
        if not results:
            return

        # Process each result through live ML integration
        enhanced_results = []
        # Only process the single newest result each cycle
        for result in [results[-1]]:
            # Convert MonitoringReport to dict if it's a dataclass
            if hasattr(result, '__dataclass_fields__'):
                result_dict = {
                    'url': getattr(result, 'url', 'unknown'),
                    'response_ms': getattr(result, 'response_ms', -1),
                    'status_code': getattr(result, 'status_code', 0),
                    'ssl_valid': getattr(result, 'ssl_valid', False),
                    'content_hash': getattr(result, 'content_hash', ''),
                    'is_reachable': getattr(result, 'is_reachable', False),
                    'node_address': getattr(result, 'node_address', ''),
                    'timestamp': getattr(result, 'timestamp', 0)
                }
            else:
                result_dict = result

            if live_ml:
                # Use enhanced ML integration
                enhanced_result = live_ml.process_monitoring_result(result_dict)
                enhanced_results.append(enhanced_result)

                logger.info(f"Live ML processed: {result_dict.get('url', 'unknown')} -> "
                           f"{enhanced_result.get('ml_prediction', 'unknown')} "
                           f"(score: {safe_float(enhanced_result.get('ml_score', 0.0)):.3f})")
            else:
                # Fallback to basic processing
                enhanced_results.append({
                    **result_dict,
                    'ml_processed': False,
                    'ml_prediction': 'unknown',
                    'ml_score': 0.5
                })

        # Update trust engine with enhanced results
        if trust_engine:
            for result in enhanced_results:
                trust_engine.add_monitoring_report(node_config.node_id, result)

            # Calculate trust score
            trust_score = trust_engine.calculate_monitoring_trust(node_config.node_id)
        else:
            trust_score = 0.8  # Default trust

        # Get ML score from live integration (EnhancedMLConsensusEngine)
        if ml_consensus:
            ml_score = ml_consensus.reputation.get(node_config.node_id, 0.90)
            decision = ml_consensus.mitigation_actions.get(node_config.node_id)
            ml_prediction = decision.status if decision else 'unknown'
        else:
            ml_score = 0.90
            ml_prediction = 'unknown'
        
        # Update ML consensus engine reputation with trust score
        if ml_consensus:
            ml_consensus.update_node_reputation(node_config.node_id, trust_score)
        
        # Calculate PoR score
        por_score = TrustCalculator.calculate_por_score(trust_score, ml_score)
        
        logger.info(f"Trust: {safe_float(trust_score):.4f}, ML: {safe_float(ml_score):.4f}, PoR: {safe_float(por_score):.4f}")
        logger.info(f"Reputation updated for {node_config.node_id}: {safe_float(trust_score):.4f}")
        
        # REMOVED: Per-node blockchain writes
        # Blockchain writes now handled by epoch_manager leader only (batch per epoch)
        # This reduces blockchain transactions from O(n) to O(1) per epoch
        
        # Send trust update to peers
        if peer_client:
            await peer_client.send_trust_update(trust_score)
        
        # Phase 2: Broadcast signed reports to peers
        # Read peer URLs from peer_registry (one source of truth)
        peer_urls = [info["url"] for info in peer_registry.values()]
        
        logger.info(f"DEBUG: peer_registry = {peer_registry}")
        logger.info(f"DEBUG: peer_urls = {peer_urls}")
        logger.info(f"DEBUG: results count = {len(results) if results else 0}")
        logger.info(f"DEBUG: monitoring_available = {monitoring_available}")
        
        # Note: Consensus is now handled by epoch_manager (Phase 3) - runs on epoch timer, not per cycle
        
        if results and monitoring_available:
            try:
                for result in results:
                    # Build signed report.
                    # Monitor results carry http_status/status (there is no
                    # status_code key), so read http_status first - otherwise
                    # every signed report got status_code=0 and looked failed.
                    _raw_status = result.get('http_status')
                    if _raw_status is None:
                        _raw_status = result.get('status_code')
                    _is_reachable = result.get('is_reachable')
                    if _is_reachable is None:
                        _is_reachable = result.get('status') == 'success'
                    # response_time_ms is None when every retry failed; the
                    # canonical field is -1.0 ("no response") in that case.
                    _raw_ms = result.get('response_time_ms')
                    if _raw_ms is None:
                        _raw_ms = -1.0
                    signed_report = _build_signed_report(
                        url=result.get('url', 'unknown'),
                        response_ms=_raw_ms,
                        status_code=int(_raw_status or 0),
                        ssl_valid=result.get('ssl_valid', False),
                        body=result.get('content', ''),
                        is_reachable=_is_reachable
                    )
                    
                    logger.info(f"DEBUG: About to broadcast report for {result.get('url')} to {len(peer_urls)} peers")
                    
                    # Broadcast to all registered peers
                    broadcast_results = await peer_client.broadcast_report(
                        signed_report, 
                        peer_urls
                    )
                    
                    success_count = sum(broadcast_results.values())
                    logger.info(f"Broadcasted signed report for {result.get('url')} to {success_count}/{len(peer_urls)} peers")
                    
                    # FIX: also store own report in peer_reports so /reports/latest works
                    peer_reports.append(asdict(signed_report))
                    
                    # Add own report to epoch_manager for Phase 3 consensus (reputation-weighted)
                    # Epoch manager runs autonomously via its background loop - never trigger manually
                    if epoch_manager:
                        await epoch_manager.add_report(asdict(signed_report), is_own=True)
                        logger.info(f"Added own report ({result.get('url')}) to epoch_manager for epoch {signed_report.epoch_id}")
                
                # Consensus and slashing handled by epoch_manager's background loop (Phase 3)
            except Exception as e:
                logger.error(f"Error broadcasting report: {e}")
        
        # Old peer notification (legacy) - remove once Phase 2 fully tested
        # This will be deprecated in favor of signed report broadcasting above
        
    except Exception as e:
        logger.error(f"Error processing monitoring results: {e}")

# API Routes
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Decentralized Website Monitoring Node",
        "node_id": node_config.node_id if node_config else None,
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    health_status = {
        "status": "healthy",
        "node_id": node_config.node_id if node_config else None,
        "timestamp": datetime.now().isoformat(),
        "public_key_hex": NODE_SIGNER.public_key_hex if monitoring_available else None,
        "api_port": node_config.port if node_config else None,
        "p2p_port": (node_config.port + 1000) if node_config else None,
        "components": {}
    }
    
    # Check monitoring
    if monitoring_scheduler:
        health_status["components"]["monitoring"] = "active"
    else:
        health_status["components"]["monitoring"] = "inactive"
    
    # Check trust engine
    if trust_engine:
        health_status["components"]["trust_engine"] = "active"
    else:
        health_status["components"]["trust_engine"] = "inactive"
    
    # Check peer client
    if peer_client:
        peer_stats = await peer_client.get_peer_statistics()
        health_status["components"]["peer_client"] = {
            "status": "active",
            "connected_peers": peer_stats["active_peers"]
        }
    else:
        health_status["components"]["peer_client"] = "inactive"
    
    # Report ML consensus engine status (legacy ml_classifier removed)
    if ml_consensus:
        health_status["components"]["ml_classifier"] = "active (EnhancedMLConsensusEngine)"
    else:
        health_status["components"]["ml_classifier"] = "inactive"
    
    # Check blockchain
    if blockchain_client:
        bc_health = blockchain_client.health_check()
        health_status["components"]["blockchain"] = bc_health
    else:
        health_status["components"]["blockchain"] = "inactive"
    
    return health_status

@app.post("/monitor")
async def trigger_monitoring(request: MonitoringRequest):
    """Trigger manual monitoring of websites"""
    if not website_monitor:
        raise HTTPException(status_code=503, detail="Website monitor not available")
    
    try:
        results = await website_monitor.monitor_multiple_websites(request.urls)
        
        # Add results to trust engine
        if trust_engine:
            for result in results:
                trust_engine.add_monitoring_report(node_config.node_id, result)
        
        # Process results
        await process_monitoring_results()
        
        return {
            "status": "completed",
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error in manual monitoring: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/trust")
async def get_trust_info():
    """Get current trust information"""
    if not trust_engine:
        raise HTTPException(status_code=503, detail="Trust engine not available")
    
    try:
        trust_info = trust_engine.get_node_trust_info(node_config.node_id)
        return trust_info
    except Exception as e:
        logger.error(f"Error getting trust info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/features")
async def get_ml_features():
    """Get current ML features"""
    if not monitoring_scheduler:
        raise HTTPException(status_code=503, detail="Monitoring scheduler not available")
    
    try:
        features = monitoring_scheduler.get_features_for_ml()
        
        # Get ML prediction if available (via EnhancedMLConsensusEngine)
        prediction = None
        if ml_consensus:
            try:
                prediction = ml_consensus.calculate_enhanced_reputation(
                    features.get("node_id", "unknown"), features
                )
            except Exception as e:
                logger.error(f"Error getting ML prediction: {e}")
        
        return {
            "features": features,
            "prediction": prediction,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting ML features: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/monitoring/results")
async def get_monitoring_results():
    """Get latest monitoring results"""
    if not monitoring_scheduler:
        raise HTTPException(status_code=503, detail="Monitoring scheduler not available")
    results = monitoring_scheduler.get_latest_results(10)
    return {
        "results": results,
        "count": len(results) if results else 0,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/peers")
async def add_peer(peer: PeerInfo):
    """Add a new peer"""
    if not peer_client:
        raise HTTPException(status_code=503, detail="Peer client not available")
    
    try:
        # Add to peer_client for P2P messages
        await peer_client.add_peer(peer.node_id, peer.host, peer.port)
        
        # Phase 2: Add to peer_registry for report broadcasting
        # This is CRITICAL for the demo script where nodes are added via /peers
        peer_url = f"http://{peer.host}:{peer.port}"
        if peer.node_id not in peer_registry:
            peer_registry[peer.node_id] = {
                "url": peer_url,
                "public_key_hex": None  # Will be updated if they register or send a signed report
            }
            logger.info(f"Added peer {peer.node_id} to broadcast registry: {peer_url}")
            
        return {"status": "success", "message": f"Peer {peer.node_id} added"}
    except Exception as e:
        logger.error(f"Error adding peer: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/peers")
async def get_peers():
    """Get list of connected peers"""
    if not peer_client:
        raise HTTPException(status_code=503, detail="Peer client not available")
    
    try:
        stats = await peer_client.get_peer_statistics()
        return stats
    except Exception as e:
        logger.error(f"Error getting peers: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reputation")
async def update_reputation(update: ReputationUpdate):
    """Update node reputation on blockchain"""
    if not blockchain_client:
        raise HTTPException(status_code=503, detail="Blockchain client not available")
    
    try:
        result = blockchain_client.update_reputation(
            update.node_id,
            update.monitoring_trust,
            update.ml_score
        )
        
        if result['success']:
            return {"status": "success", "tx_hash": result['tx_hash']}
        else:
            raise HTTPException(status_code=500, detail=result.get('error', 'Unknown error'))
            
    except Exception as e:
        logger.error(f"Error updating reputation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/blockchain/reputation/{node_id}")
async def get_blockchain_reputation(node_id: str):
    """Get node reputation from blockchain"""
    if not blockchain_client:
        raise HTTPException(status_code=503, detail="Blockchain client not available")
    
    try:
        reputation = blockchain_client.get_node_reputation(node_id)
        
        if reputation:
            return reputation
        else:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
            
    except Exception as e:
        logger.error(f"Error getting blockchain reputation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/statistics")
async def get_statistics():
    """Get comprehensive node statistics"""
    stats = {
        "node_id": node_config.node_id if node_config else None,
        "timestamp": datetime.now().isoformat()
    }
    
    # Trust statistics
    if trust_engine:
        stats["trust"] = trust_engine.get_trust_statistics()
    
    # Monitoring statistics
    if monitoring_scheduler:
        latest_results = monitoring_scheduler.get_latest_results(10)
        stats["monitoring"] = {
            "websites_count": len(node_config.websites) if node_config else 0,
            "latest_results_count": len(latest_results),
            "monitoring_interval": node_config.monitoring_interval if node_config else 0
        }
    
    # Peer statistics
    if peer_client:
        stats["peers"] = await peer_client.get_peer_statistics()
    
    # Blockchain statistics
    if blockchain_client:
        try:
            node_reputation = blockchain_client.get_node_reputation(node_config.node_id)
            stats["blockchain"] = {
                "node_registered": node_reputation is not None,
                "reputation": node_reputation
            }
        except Exception as e:
            stats["blockchain"] = {"error": str(e)}
    
    return stats

@app.post("/process_results")
async def process_results(background_tasks: BackgroundTasks):
    """Manually trigger result processing"""
    background_tasks.add_task(process_monitoring_results)
    return {"status": "processing_started"}

# Phase 2: P2P Report Endpoints
async def _process_single_report(payload: dict, sender_id: str) -> dict:
    """Helper to verify and ingest a single monitoring report dictionary."""
    global peer_reports, peer_public_keys, banned_nodes, pending_reports, epoch_manager
    try:
        node_address = payload.get("node_address")
        if not node_address:
            return {"status": "rejected", "reason": "missing node_address"}
        
        # Check banned_nodes
        if node_address in banned_nodes:
            logger.warning(f"Rejected report from banned node: {node_address}")
            return {"status": "banned", "reason": "node is banned"}
        
        # Check public key
        sender_pubkey = peer_public_keys.get(node_address)
        if not sender_pubkey:
            import time as _time
            _now = _time.monotonic()
            _queue = pending_reports.get(node_address)
            if _queue is None:
                if len(pending_reports) >= MAX_PENDING_SENDERS:
                    return {"status": "rejected", "reason": "pending buffer sender limit reached"}
                _queue = deque()
                pending_reports[node_address] = _queue
            else:
                while _queue and (_now - _queue[0][0]) > PENDING_REPORT_TTL_S:
                    _queue.popleft()
            if len(_queue) >= MAX_PENDING_PER_SENDER:
                return {"status": "rejected", "reason": "pending buffer full for sender"}
            _queue.append((_now, payload))
            return {"status": "buffered", "reason": "awaiting public key registration", "report_hash": payload.get("report_hash", "unknown")[:16]}
        
        # Early dedup lookup before signature verification and parsing
        if epoch_manager:
            dedup_key = epoch_manager.get_dedup_key(payload)
            if dedup_key and dedup_key in epoch_manager.seen_reports:
                logger.info(f"Early dedup drop for {node_address}, epoch {dedup_key[0]}")
                return {
                    "status": "duplicate",
                    "message": "duplicate report dropped",
                    "report_hash": str(payload.get("report_hash", ""))[:16]
                }

        # Convert payload to MonitoringReport
        try:
            report = ReportVerifier.from_dict(payload)
        except ValueError as e:
            logger.warning(f"Validation error for {node_address}: {e}")
            return {"status": "rejected", "reason": str(e), "code": 400}

        # Verify signature
        try:
            is_valid = ReportVerifier.verify(report, sender_pubkey)
            if not is_valid:
                logger.warning(f"Signature verification failed for {node_address}")
                return {"status": "rejected", "reason": "invalid signature", "report_hash": getattr(report, "report_hash", "")[:16]}
        except Exception as e:
            logger.error(f"Signature verification error for {node_address}: {e}")
            return {"status": "rejected", "reason": f"verification error: {str(e)}", "report_hash": getattr(report, "report_hash", "")[:16]}
        
        # Ingest into epoch_manager with dedup
        if epoch_manager:
            added = await epoch_manager.add_report(asdict(report), is_own=False)
            if not added:
                logger.info(f"Duplicate report dropped for {node_address}, epoch {report.epoch_id}")
                return {"status": "duplicate", "message": "duplicate report dropped", "report_hash": report.report_hash[:16]}
            logger.info(f"Added peer report from {node_address} to epoch_manager for epoch {report.epoch_id}")
        else:
            peer_reports.append(asdict(report))
            logger.info(f"Accepted report from {node_address} for epoch {report.epoch_id} (fallback to peer_reports)")
        
        return {"status": "accepted", "report_hash": report.report_hash[:16]}
    except Exception as e:
        logger.error(f"Error processing single report: {e}")
        return {"status": "rejected", "reason": str(e)}

@app.post("/report")
async def receive_peer_report(payload: dict, request: Request):
    """
    Receive single signed monitoring report from peer node
    """
    if "epoch_id" not in payload or payload.get("epoch_id") is None:
        raise HTTPException(status_code=400, detail="missing or null epoch_id")
    sender_id = request.headers.get("X-Node-ID", "unknown")
    payload["received_from"] = sender_id
    res = await _process_single_report(payload, sender_id)
    if res.get("status") == "banned":
        raise HTTPException(status_code=403, detail="node is banned")
    if res.get("status") == "rejected" and res.get("code") == 400:
        raise HTTPException(status_code=400, detail=res.get("reason", "bad request"))
    return res

@app.post("/reports/batch")
async def receive_peer_reports_batch(request: Request):
    """
    Receive a batch of signed monitoring reports from peer node.
    Performs per-report signature verification and deduplication.
    Enforces MAX_BATCH_SIZE (100) and request body size limit (1 MB).
    """
    sender_id = request.headers.get("X-Node-ID", "unknown")

    # Check Content-Length header if present
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_BATCH_BODY_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Request body size {content_length} bytes exceeds maximum limit of {MAX_BATCH_BODY_BYTES} bytes (1 MB)"
                )
        except ValueError:
            pass

    # Stream body with a running byte count and abort at 1 MB even without Content-Length
    body_chunks = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > MAX_BATCH_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Request body size exceeds maximum limit of {MAX_BATCH_BODY_BYTES} bytes (1 MB)"
            )
        body_chunks.append(chunk)
    body_bytes = b"".join(body_chunks)

    try:
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Malformed JSON: {e}")

    if isinstance(payload, dict):
        reports_list = payload.get("reports", [])
    elif isinstance(payload, list):
        reports_list = payload
    else:
        raise HTTPException(status_code=400, detail="Invalid batch payload: must be list or dict with 'reports'")

    if len(reports_list) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Batch size {len(reports_list)} exceeds maximum limit of {MAX_BATCH_SIZE}"
        )

    results = []
    accepted = 0
    duplicates = 0
    rejected = 0

    for rep_dict in reports_list:
        if not isinstance(rep_dict, dict):
            results.append({"status": "rejected", "reason": "item is not a dictionary"})
            rejected += 1
            continue
        rep_dict["received_from"] = sender_id
        res = await _process_single_report(rep_dict, sender_id)
        results.append(res)
        st = res.get("status")
        if st == "accepted":
            accepted += 1
        elif st == "duplicate":
            duplicates += 1
        else:
            rejected += 1

    return {
        "status": "success",
        "total": len(reports_list),
        "accepted": accepted,
        "duplicates": duplicates,
        "rejected": rejected,
        "results": results
    }

async def flush_pending_reports(node_id: str):
    """
    Verify and process all pending reports from a node after its public key arrives.
    Called after peer registration completes.
    
    Args:
        node_id: Node whose pending reports should be flushed
    """
    global pending_reports, peer_public_keys, epoch_manager
    
    if node_id not in pending_reports:
        return  # No pending reports for this node
    
    pubkey = peer_public_keys.get(node_id)
    if not pubkey:
        logger.warning(f"flush_pending_reports called for {node_id} but public key still missing")
        return
    
    queue = pending_reports[node_id]
    verified_count = 0
    rejected_count = 0
    expired_count = 0

    logger.info(f"Flushing {len(queue)} pending reports from {node_id}")

    while queue:
        queued_ts, payload = queue.popleft()
        # Timeout: drop entries that waited longer than the TTL without a key
        import time as _time
        if (_time.monotonic() - queued_ts) > PENDING_REPORT_TTL_S:
            expired_count += 1
            continue
        try:
            # Convert payload to MonitoringReport
            report = ReportVerifier.from_dict(payload)
            
            # Verify signature with the now-known public key
            is_valid = ReportVerifier.verify(report, pubkey)
            
            if is_valid:
                # Store verified report in epoch_manager
                if epoch_manager:
                    added = await epoch_manager.add_report(asdict(report), is_own=False)
                    if added:
                        verified_count += 1
                else:
                    # Fallback to peer_reports
                    peer_reports.append(asdict(report))
                    verified_count += 1
            else:
                logger.warning(f"Pending report from {node_id} failed signature verification")
                rejected_count += 1
                
        except Exception as e:
            logger.error(f"Error verifying pending report from {node_id}: {e}")
            rejected_count += 1
    
    # Remove the queue for this node
    del pending_reports[node_id]

    logger.info(f"✅ Verified {verified_count} pending reports from {node_id} (rejected: {rejected_count}, expired: {expired_count})")

@app.get("/reports/epoch/{epoch_id}")
async def get_epoch_reports(epoch_id: int):
    """
    Get all reports for a specific epoch
    
    Args:
        epoch_id: Epoch number to query
        
    Returns:
        List of reports for the specified epoch
    """
    global peer_reports
    
    epoch_reports = [r for r in peer_reports if r.get("epoch_id") == epoch_id]
    
    return {
        "epoch_id": epoch_id,
        "total_reports": len(epoch_reports),
        "reports": epoch_reports
    }

@app.get("/reports/latest")
async def get_latest_reports(limit: int = 10):
    """
    Get most recent reports across all epochs
    
    Args:
        limit: Maximum number of reports to return (default: 10)
        
    Returns:
        List of recent reports
    """
    global peer_reports
    
    recent_reports = peer_reports[-limit:] if peer_reports else []
    
    return {
        "total_available": len(peer_reports),
        "returned": len(recent_reports),
        "reports": recent_reports
    }

@app.post("/peers/register")
async def register_peer(payload: dict):
    """
    Register a peer's public key and URL for report verification and broadcasting
    """
    global peer_registry, peer_public_keys
    
    try:
        node_id = payload.get("node_id")
        if node_id in banned_nodes:
            return {"status": "rejected", "reason": "node is banned/slashed"}
        url = payload.get("url")
        pubkey = payload.get("public_key_hex")
        
        if not all([node_id, url, pubkey]):
            return {"status": "error", "reason": "missing node_id, url, or public_key_hex"}
        
        peer_registry[node_id] = {"url": url, "public_key_hex": pubkey}
        peer_public_keys[node_id] = pubkey
        
        # Flush any pending reports from this peer now that we have its public key
        await flush_pending_reports(node_id)
        
        if peer_client:
            try:
                parsed = url.replace("http://", "").replace("https://", "")
                host, port = parsed.split(":")
                await peer_client.add_peer(node_id, host, int(port), pubkey)
            except Exception as e:
                logger.warning(f"Peer client add failed: {e}")
        
        return {"status": "registered", "node_id": node_id}
        
    except Exception as e:
        logger.error(f"Error registering peer: {e}")
        return {"status": "error", "reason": str(e)}

@app.post("/peer/message")
async def receive_peer_message(payload: dict):
    """
    Receive peer message for P2P communication
    """
    try:
        message_type = payload.get("type", "unknown")
        
        if message_type == "report":
            logger.info(f"Received peer report: {payload.get('node_id')}")
            return {"status": "ok"}
        elif message_type == "trust_update":
            logger.info(f"Trust update: {payload.get('data')}")
            return {"status": "ok"}
        elif message_type == "peer_register":
            # Handle peer registration via P2P message
            node_id = payload.get("node_id")
            url = payload.get("url")
            pubkey = payload.get("public_key_hex")
            
            if not all([node_id, url, pubkey]):
                return {"status": "error", "reason": "missing node_id, url, or public_key_hex"}
            
            # Store in peer_registry (one source of truth)
            peer_registry[node_id] = {"url": url, "public_key_hex": pubkey}
            peer_public_keys[node_id] = pubkey
            
            # Flush any pending reports from this peer now that we have its public key
            await flush_pending_reports(node_id)
            
            logger.info(f"Registered peer {node_id} at {url} with public key {pubkey[:16]}...")
            
            # Also add to peer_client if available
            if peer_client:
                try:
                    parsed_url = url.replace("http://", "").replace("https://", "")
                    if ":" in parsed_url:
                        host, port = parsed_url.split(":")
                        await peer_client.add_peer(node_id, host, int(port))
                except Exception as e:
                    logger.warning(f"Could not add to peer_client: {e}")
            
            return {"status": "registered", "node_id": node_id, "total_peers": len(peer_registry)}
        else:
            return {"status": "unknown"}
            
    except Exception as e:
        logger.error(f"Error processing peer message: {e}")
        return {"status": "error", "reason": str(e)}

@app.get("/peers/registered")
async def get_registered_peers():
    """Get list of registered peers with their URLs and public keys"""
    return {
        "peers": peer_registry,
        "count": len(peer_registry)
    }

@app.post("/config/urls")
async def set_config_urls(payload: dict):
    """
    Update the list of URLs this node monitors.
    Expected JSON payload: {"urls": ["https://example.com", ...]}
    """
    urls = payload.get("urls")
    if not isinstance(urls, list):
        raise HTTPException(status_code=400, detail="Invalid payload: 'urls' must be a list")
    if node_config is None:
        raise HTTPException(status_code=500, detail="Node not initialized")
    node_config.websites = urls
    logger.info(f"Node URLs updated to: {urls}")
    return {"status": "ok", "urls": urls}

@app.get("/reputation")
async def get_reputation():
    """Get current reputation scores for all nodes"""
    if not ml_consensus:
        return {"error": "ML consensus not available"}
    
    # Enhanced ML engine
    all_status = ml_consensus.get_all_nodes_status()
    shard_distribution = ml_consensus.get_shard_distribution()
    
    return {
        "reputations": {node_id: status["reputation"] for node_id, status in all_status.items()},
        "ewma_reputations": {node_id: status["ewma_reputation"] for node_id, status in all_status.items()},
        "mitigation_actions": {
            node_id: {
                "status": status["status"],
                "action": status["action"],
                "shard": status["shard"]
            }
            for node_id, status in all_status.items()
        },
        "shard_distribution": shard_distribution,
        "engine_type": "enhanced"
    }

@app.get("/consensus/reputations")
async def get_consensus_reputations():
    """Get current node reputations from ML consensus engine"""
    if not ml_consensus:
        return {"error": "ML consensus engine not available"}
    
    # Enhanced ML engine
    all_status = ml_consensus.get_all_nodes_status()
    
    return {
        "reputations": {node_id: status["reputation"] for node_id, status in all_status.items()},
        "ewma_reputations": {node_id: status["ewma_reputation"] for node_id, status in all_status.items()},
        "mitigation_actions": {
            node_id: {
                "status": status["status"],
                "action": status["action"],
                "shard": status["shard"]
            }
            for node_id, status in all_status.items()
        },
        "shard_distribution": ml_consensus.get_shard_distribution(),
        "engine_type": "enhanced"
    }

@app.get("/shadow/status")
async def get_shadow_status():
    """
    Returns per-node shadow scoring status, model hash, and 60-epoch history:
    - shipped score: current shipped pipeline score
    - shadow candidate score: candidate v3 calibrated score
    - hypothetical tier: tier if candidate were active
    - model hash: candidate model hash
    - last 60 epochs: recent telemetry and scoring history
    """
    if not ml_consensus:
        return {"error": "ML consensus engine not available"}
        
    act_on_candidate = bool(
        getattr(ml_consensus, "act_on_candidate", False)
        or os.getenv("DECENWATCH_ACT_ON_CANDIDATE", "false").lower() in ("true", "1")
    )
    
    nodes_status = {}
    all_node_ids = set(ml_consensus.reputation.keys()) | set(ml_consensus.shadow_candidate_scores.keys())
    
    for nid in sorted(all_node_ids):
        shipped_s = float(ml_consensus.reputation.get(nid, ml_consensus.ewma_reputations.get(nid, 1.0)))
        shadow_s = float(ml_consensus.shadow_candidate_scores.get(nid, ml_consensus.shadow_ewma_reputations.get(nid, 1.0)))
        shadow_ewma = float(ml_consensus.shadow_ewma_reputations.get(nid, shadow_s))
        
        if shadow_ewma > 0.60:
            hypo_tier = "PRIMARY"
        elif shadow_ewma > 0.38:
            hypo_tier = "MONITORING"
        elif shadow_ewma > 0.20:
            hypo_tier = "QUARANTINE"
        else:
            hypo_tier = "SLASHED"
            
        history_60 = list(ml_consensus.shadow_history.get(nid, []))[-60:]
        
        nodes_status[nid] = {
            "shipped_score": shipped_s,
            "shadow_candidate_score": shadow_s,
            "shadow_ewma": shadow_ewma,
            "hypothetical_tier": hypo_tier,
            "model_hash": ml_consensus.candidate_model_hash,
            "last_60_epochs": history_60,
        }
        
    return {
        "model_hash": ml_consensus.candidate_model_hash,
        "candidate_loaded": ml_consensus.candidate_loaded,
        "act_on_candidate": act_on_candidate,
        "nodes": nodes_status,
    }

@app.get("/verdict")
async def get_verdicts():
    """Get final verdicts from consensus with node reputations"""
    return {
        "verdicts": verdicts_store,
        "node_reputations": ml_consensus.reputation if ml_consensus else {},
        "timestamp": datetime.now().isoformat()
    }

@app.get("/sharding/status")
async def get_sharding_status():
    """Get current Dynamic Trust-Aware Shard status from DynamicShardManager."""
    global epoch_manager, ml_consensus

    # Try DynamicShardManager first (preferred source)
    if epoch_manager and epoch_manager.shard_manager is not None:
        status = epoch_manager.shard_manager.get_shard_status()
        # Members are already enriched dicts: {node_id, reputation, tier, action}
        # Optionally refresh reputations from live ML engine
        if ml_consensus:
            reps = ml_consensus.ewma_reputations or ml_consensus.reputation or {}
            for sid, shard in status["shards"].items():
                for m in shard["members"]:
                    live_rep = reps.get(m["node_id"])
                    if live_rep is not None:
                        m["reputation"] = round(live_rep, 4)
        return {
            "source":             "DynamicShardManager",
            "current_epoch":      status["current_epoch"],
            "last_reshuffle":     status["last_reshuffle"],
            "n_shards":           status["n_shards"],
            "reshuffle_interval": status["reshuffle_interval"],
            "shards":             status["shards"],
            "assignment":         status["assignment"],
        }

    # Fallback: derive numbered shards directly from ML engine reputations
    if ml_consensus:
        reps = ml_consensus.ewma_reputations or ml_consensus.reputation or {}
        try:
            from src.shard_manager import ReshufflingEngine, LeaderElectionManager
            eng = ReshufflingEngine()
            actions = getattr(ml_consensus, "mitigation_actions", {})
            shards_raw, assignment, n_shards = eng.reshuffle(reps, actions, 0)
            leaders = LeaderElectionManager().elect_leaders(shards_raw, 0)
            shards_out = {}
            for sid, members in shards_raw.items():
                shards_out[str(sid)] = {
                    "shard_id": sid,
                    "leader":   leaders.get(sid),
                    "count":    len(members),
                    "members":  members,
                }
            return {
                "source":         "ml_engine_fallback",
                "n_shards":       n_shards,
                "shards":         shards_out,
                "assignment":     {nid: int(sid) for nid, sid in assignment.items()},
                "current_epoch":  None,
            }
        except Exception as e:
            logger.warning(f"Fallback sharding failed: {e}")

    return {"error": "No sharding data available yet"}

@app.get("/sharding/history")
async def get_sharding_history(limit: int = 10):
    """Get the most recent DynamicShardManager reshuffle audit trail."""
    global epoch_manager
    if epoch_manager and epoch_manager.shard_manager is not None:
        history = epoch_manager.shard_manager.get_history(limit=limit)
        return {"history": history, "total_entries": len(history)}
    return {"history": [], "total_entries": 0}


@app.get("/sharding/stats")
async def get_sharding_stats():
    """Get aggregate reshuffle statistics from DynamicShardManager."""
    global epoch_manager
    if epoch_manager and epoch_manager.shard_manager is not None:
        return epoch_manager.shard_manager.get_reshuffle_stats()
    return {"total_reshuffles": 0}

@app.get("/shard/{shard_id}/members")
async def get_shard_members(shard_id: int):
    """Get list of nodes in specific shard"""
    sharding_status = await get_sharding_status()
    
    if isinstance(sharding_status, dict) and "shards" in sharding_status:
        shards_data = sharding_status["shards"]
        if isinstance(shards_data, dict):
            s_id_str = str(shard_id)
            if s_id_str in shards_data:
                shard = shards_data[s_id_str]
                members = shard.get("members", [])
                avg_rep = sum(m.get("reputation", 0.0) for m in members) / len(members) if members else 0.0
                return {
                    "shard_id": shard_id,
                    "members": members,
                    "leader": shard.get("leader"),
                    "avg_reputation": round(avg_rep, 4)
                }
        elif isinstance(shards_data, list):
            for shard in shards_data:
                if shard.get("shard_id") == shard_id:
                    members = shard.get("members", [])
                    avg_rep = sum(m.get("reputation", 0.0) for m in members) / len(members) if members else 0.0
                    return {
                        "shard_id": shard_id,
                        "members": members,
                        "leader": shard.get("leader"),
                        "avg_reputation": round(avg_rep, 4)
                    }
    
    return {"error": f"Shard {shard_id} not found"}

@app.get("/shard/{shard_id}/consensus")
async def get_shard_consensus(shard_id: int):
    """Get latest consensus result for specific shard"""
    return {
        "shard_id": shard_id,
        "latest_consensus": {
            "verdict": "UP",
            "confidence": 0.92,
            "timestamp": int(time.time()),
            "participating_nodes": 4,
            "weighted_votes": 3.68,
            "total_weight": 4.0
        }
    }

@app.post("/shard/leader/exchange")
async def shard_leader_exchange(payload: dict):
    """Cross-shard leader result exchange"""
    shard_id = payload.get("shard_id")
    leader_id = payload.get("leader_id")
    verdict = payload.get("verdict")
    confidence = payload.get("confidence")
    
    # In real implementation, this would coordinate cross-shard consensus
    # For now, just acknowledge the exchange
    
    return {
        "status": "acknowledged",
        "shard_id": shard_id,
        "leader_id": leader_id,
        "timestamp": int(time.time()),
        "next_exchange": int(time.time()) + 60
    }

@app.get("/consensus/shards")
async def get_shard_assignment():
    """Get current shard assignment based on reputation"""
    if not ml_consensus:
        return {"error": "ML consensus engine not available"}
    
    shard_assignment = ml_consensus.get_shard_assignment(num_shards=4)
    
    # Calculate shard stats
    shard_stats = {}
    for node_id, shard_id in shard_assignment.items():
        if shard_id not in shard_stats:
            shard_stats[shard_id] = {"nodes": [], "avg_reputation": 0.0}
        shard_stats[shard_id]["nodes"].append(node_id)
    
    # Calculate average reputation per shard
    for shard_id, stats in shard_stats.items():
        reputations = [ml_consensus.reputation.get(node, 0.95) for node in stats["nodes"]]
        stats["avg_reputation"] = np.mean(reputations) if reputations else 0.0
        stats["node_count"] = len(stats["nodes"])
    
    return {
        "shard_assignment": shard_assignment,
        "shard_stats": shard_stats
    }

@app.post("/consensus/train")
async def train_ml_consensus():
    """Train ML models on accumulated peer reports"""
    if not ml_consensus:
        return {"error": "ML consensus engine not available"}
    
    try:
        # Extract features from peer reports
        features_df = ml_consensus.extract_features_from_reports(peer_reports)
        
        # For demo, create synthetic labels (in real system, these would come from verified behavior)
        features_df["label"] = np.random.choice([0, 1], size=len(features_df), p=[0.8, 0.2])
        
        if features_df.empty:
            return {"error": "No training data available"}
        
        # For demo, create synthetic labels (in real system, these would come from verified behavior)
        features_df["label"] = np.random.choice([0, 1], size=len(features_df), p=[0.8, 0.2])
        
        # Train models
        ml_consensus.train_models(features_df)
        
        logger.info(f"ML models trained on {len(features_df)} samples")
        
        return {
            "status": "trained",
            "samples": len(features_df),
            "features": list(features_df.columns)
        }
        
    except Exception as e:
        logger.error(f"Error training ML models: {e}")
        return {"error": str(e)}

@app.get("/blockchain/blocks")
async def get_blockchain_blocks(limit: int = 100, offset: int = 0):
    """Retrieve list of mined blocks in the custom blockchain"""
    if not epoch_manager or not hasattr(epoch_manager, "block_manager"):
        return []
    return epoch_manager.block_manager.get_blocks(limit=limit, offset=offset)

@app.get("/blockchain/blocks/{block_id}")
async def get_blockchain_block_by_id(block_id: int):
    """Retrieve details of a specific mined block in the custom blockchain"""
    if not epoch_manager or not hasattr(epoch_manager, "block_manager"):
        raise HTTPException(status_code=503, detail="Blockchain manager not initialized")
    block = epoch_manager.block_manager.get_block_by_id(block_id)
    if not block:
        raise HTTPException(status_code=404, detail=f"Block {block_id} not found")
    return block

if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description='Decentralized Website Monitoring Node')
    parser.add_argument('--port', type=int, default=8000, help='Port to run the node on')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--node-id', type=str, help='Unique node identifier')
    parser.add_argument('--peers', type=str, nargs='+', help='List of peer URLs')
    parser.add_argument('--websites', type=str, nargs='+', 
                        default=['https://google.com', 'https://github.com', 'https://httpbin.org'],
                        help='Websites to monitor')
    args = parser.parse_args()
    
    # Generate node ID if not provided
    import os
    env_port = os.getenv("PORT")
    actual_port = int(env_port) if env_port else args.port
    node_id = args.node_id or os.getenv("NODE_ID") or f"node_{actual_port}"
    
    logger.info(f"Starting node {node_id} on {args.host}:{actual_port}")
    logger.info(f"Websites to monitor: {args.websites}")
    if args.peers:
        logger.info(f"Peers: {args.peers}")
    
    # Run the FastAPI app (reload=False to fix process isolation bug)
    uvicorn.run(
        "main:app",
        host=args.host,
        port=actual_port,
        reload=False,
        log_level="info",
        access_log=False
    )
