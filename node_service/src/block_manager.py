import os
import time
import json
import hashlib
import sqlite3
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

class BlockManager:
    """
    Manages custom blockchain blocks and monitoring transactions.
    Provides storage, cryptographic hashing, Merkle Root generation,
    verification, and block query capability.
    """
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_database()
        self._init_genesis_block()

    def _init_database(self):
        """Initialize blocks table in SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS blocks (
                    block_id INTEGER PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    merkle_root TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT "",
                    producer_id TEXT NOT NULL,
                    transactions TEXT NOT NULL,
                    hash TEXT NOT NULL
                )
            ''')
            # Handle migration for existing databases missing the 'url' column
            try:
                cursor.execute("ALTER TABLE blocks ADD COLUMN url TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                # Column already exists
                pass
            conn.commit()
            conn.close()
            logger.info("Blocks database initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize blocks database: {e}")

    def _init_genesis_block(self):
        """Create Genesis Block if the database is empty"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM blocks")
            count = cursor.fetchone()[0]
            if count == 0:
                logger.info("Blocks database is empty, mining Genesis Block...")
                genesis_timestamp = 1780992000.0  # June 2026
                genesis_prev_hash = "0" * 64
                genesis_merkle_root = "0" * 64
                genesis_shard_id = "GENESIS"
                genesis_url = "GENESIS"
                genesis_producer_id = "GENESIS"
                genesis_transactions = []
                
                header = {
                    "block_id": 0,
                    "timestamp": genesis_timestamp,
                    "prev_hash": genesis_prev_hash,
                    "merkle_root": genesis_merkle_root,
                    "shard_id": genesis_shard_id,
                    "url": genesis_url,
                    "producer_id": genesis_producer_id
                }
                genesis_hash = self.compute_block_hash(header)
                
                cursor.execute('''
                    INSERT INTO blocks (block_id, timestamp, prev_hash, merkle_root, shard_id, url, producer_id, transactions, hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    0,
                    genesis_timestamp,
                    genesis_prev_hash,
                    genesis_merkle_root,
                    genesis_shard_id,
                    genesis_url,
                    genesis_producer_id,
                    json.dumps(genesis_transactions),
                    genesis_hash
                ))
                conn.commit()
                logger.info(f"Genesis Block mined successfully! Hash: {genesis_hash}")
            conn.close()
        except Exception as e:
            logger.error(f"Failed to initialize genesis block: {e}")

    def hash_transaction(self, tx: Dict) -> str:
        """Compute SHA-256 hash of a monitoring transaction payload deterministically"""
        tx_bytes = json.dumps(tx, sort_keys=True, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(tx_bytes).hexdigest()

    def compute_block_hash(self, header: Dict) -> str:
        """Compute SHA-256 hash of the block header deterministically"""
        header_bytes = json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(header_bytes).hexdigest()

    def create_merkle_root(self, transactions: List[Dict]) -> str:
        """
        Generate Merkle Root from list of monitoring transactions.
        If no transactions exist, return a default hash of empty string.
        """
        if not transactions:
            return hashlib.sha256(b"").hexdigest()
        
        hashes = [self.hash_transaction(tx) for tx in transactions]
        while len(hashes) > 1:
            if len(hashes) % 2 != 0:
                hashes.append(hashes[-1])
            next_level = []
            for i in range(0, len(hashes), 2):
                combined = (hashes[i] + hashes[i+1]).encode('utf-8')
                next_level.append(hashlib.sha256(combined).hexdigest())
            hashes = next_level
        return hashes[0]

    def get_latest_block(self) -> Dict:
        """Retrieve the latest block from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM blocks ORDER BY block_id DESC LIMIT 1")
            row = cursor.fetchone()
            conn.close()
            if row:
                block = dict(row)
                block["transactions"] = json.loads(block["transactions"])
                return block
        except Exception as e:
            logger.error(f"Failed to get latest block: {e}")
        # Default fallback to Genesis
        return {
            "block_id": 0,
            "timestamp": 1780992000.0,
            "prev_hash": "0" * 64,
            "merkle_root": "0" * 64,
            "shard_id": "GENESIS",
            "url": "GENESIS",
            "producer_id": "GENESIS",
            "transactions": [],
            "hash": "0" * 64
        }

    def get_block_by_id(self, block_id: int) -> Optional[Dict]:
        """Retrieve block by ID from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM blocks WHERE block_id = ?", (block_id,))
            row = cursor.fetchone()
            conn.close()
            if row:
                block = dict(row)
                block["transactions"] = json.loads(block["transactions"])
                return block
        except Exception as e:
            logger.error(f"Failed to get block by ID {block_id}: {e}")
        return None

    def get_blocks(self, limit: int = 100, offset: int = 0) -> List[Dict]:
        """Retrieve blocks list with pagination"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM blocks ORDER BY block_id DESC LIMIT ? OFFSET ?", (limit, offset))
            rows = cursor.fetchall()
            conn.close()
            blocks = []
            for row in rows:
                block = dict(row)
                block["transactions"] = json.loads(block["transactions"])
                blocks.append(block)
            return blocks
        except Exception as e:
            logger.error(f"Failed to get blocks: {e}")
            return []

    def get_block_count(self) -> int:
        """Get total number of blocks mined"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM blocks")
            count = cursor.fetchone()[0]
            conn.close()
            return count
        except Exception as e:
            logger.error(f"Failed to count blocks: {e}")
            return 0

    def mine_block(self, transactions: List[Dict], shard_id: str, producer_id: str, url: str = "", block_id: Optional[int] = None, prev_hash: Optional[str] = None) -> Dict:
        """
        Package monitoring transactions into a new Block, generate Merkle Root,
        link to previous block, compute block hash, and persist to database.
        """
        try:
            # Clean transactions to ensure they match exact schema fields
            cleaned_txs = []
            for tx in transactions:
                cleaned_tx = {
                    "probe_id": str(tx.get("probe_id", tx.get("node_id", tx.get("node_address", "unknown")))),
                    "website_id": str(tx.get("website_id", tx.get("url", "unknown"))),
                    "latency": float(tx.get("latency", tx.get("response_ms", tx.get("response_time_ms", 0.0)))),
                    "failure_rate": float(tx.get("failure_rate", 1.0 if not tx.get("is_reachable", True) else 0.0)),
                    "anomaly_probability": float(tx.get("anomaly_probability", tx.get("p_malicious", 0.0))),
                    "reputation_score": float(tx.get("reputation_score", tx.get("reputation", 0.95))),
                    "timestamp": float(tx.get("timestamp", time.time()))
                }
                cleaned_txs.append(cleaned_tx)

            latest_block = self.get_latest_block()
            next_block_id = block_id if block_id is not None else (latest_block["block_id"] + 1)
            block_prev_hash = prev_hash if prev_hash is not None else latest_block["hash"]
            merkle_root = self.create_merkle_root(cleaned_txs)
            timestamp = time.time()

            header = {
                "block_id": next_block_id,
                "timestamp": timestamp,
                "prev_hash": block_prev_hash,
                "merkle_root": merkle_root,
                "shard_id": str(shard_id),
                "url": str(url),
                "producer_id": str(producer_id)
            }
            block_hash = self.compute_block_hash(header)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO blocks (block_id, timestamp, prev_hash, merkle_root, shard_id, url, producer_id, transactions, hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                next_block_id,
                timestamp,
                block_prev_hash,
                merkle_root,
                str(shard_id),
                str(url),
                str(producer_id),
                json.dumps(cleaned_txs),
                block_hash
            ))
            conn.commit()
            conn.close()
            logger.info(f"Successfully mined block #{next_block_id} (hash: {block_hash}) containing {len(cleaned_txs)} txs")
            
            return {
                "block_id": next_block_id,
                "timestamp": timestamp,
                "prev_hash": block_prev_hash,
                "merkle_root": merkle_root,
                "shard_id": shard_id,
                "url": url,
                "producer_id": producer_id,
                "transactions": cleaned_txs,
                "hash": block_hash
            }
        except Exception as e:
            logger.error(f"Failed to mine block: {e}")
            raise e

    def get_block_by_hash(self, block_hash: str) -> Optional[Dict]:
        """Retrieve block by hash from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM blocks WHERE hash = ?", (block_hash,))
            row = cursor.fetchone()
            conn.close()
            if row:
                block = dict(row)
                block["transactions"] = json.loads(block["transactions"])
                return block
        except Exception as e:
            logger.error(f"Failed to get block by hash {block_hash}: {e}")
        return None

    def verify_block(self, block: Dict, prev_block: Optional[Dict] = None) -> bool:
        """Verify block headers, hashes, and Merkle Root matches transactions"""
        try:
            # 1. Verify links
            parent_block = None
            if prev_block and block["prev_hash"] == prev_block["hash"]:
                parent_block = prev_block
            else:
                # Find parent block in database by hash
                parent_block = self.get_block_by_hash(block["prev_hash"])
                
            if not parent_block:
                # Fallback check if it is Genesis block pointing to all zeros
                if block["block_id"] == 0 and block["prev_hash"] == "0" * 64:
                    pass
                else:
                    logger.error(f"Block #{block['block_id']} parent block with hash {block['prev_hash']} not found in database")
                    return False
            else:
                if block["block_id"] <= parent_block["block_id"]:
                    logger.error(f"Block #{block['block_id']} ID must be greater than parent block ID #{parent_block['block_id']}")
                    return False

            # 2. Verify Merkle Root
            expected_merkle = self.create_merkle_root(block["transactions"])
            if block["merkle_root"] != expected_merkle:
                logger.error(f"Block #{block['block_id']} Merkle Root mismatch: expected {expected_merkle}, got {block['merkle_root']}")
                return False

            # 3. Verify Hash
            header = {
                "block_id": block["block_id"],
                "timestamp": block["timestamp"],
                "prev_hash": block["prev_hash"],
                "merkle_root": block["merkle_root"],
                "shard_id": block["shard_id"],
                "url": block.get("url", ""),
                "producer_id": block["producer_id"]
            }
            expected_hash = self.compute_block_hash(header)
            if block["hash"] != expected_hash:
                logger.error(f"Block #{block['block_id']} hash mismatch: expected {expected_hash}, got {block['hash']}")
                return False

            return True
        except Exception as e:
            logger.error(f"Error validating block: {e}")
            return False

    def generate_sample_blocks_if_empty(self, websites: List[str], node_ids: List[str]):
        """Generate historical sample blocks to simulate previous consensus cycles"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM blocks")
            count = cursor.fetchone()[0]
            conn.close()

            # If we only have the Genesis Block, populate history
            if count <= 1:
                logger.info("Generating sample block data...")
                import random
                
                # Sort websites for determinism
                sorted_websites = sorted(list(set(websites)))
                base_time = time.time() - 300
                
                for epoch_id in range(5):
                    block_time = base_time + ((epoch_id + 1) * 60)
                    
                    # Compute parent block ID for all blocks in this epoch
                    parent_block_id = epoch_id * 5
                    parent_block = self.get_block_by_id(parent_block_id)
                    prev_hash = parent_block["hash"] if parent_block else ("0" * 64)
                    
                    for shard_id in range(5):
                        if shard_id >= len(sorted_websites):
                            continue
                        site = sorted_websites[shard_id]
                        
                        txs = []
                        # Create some random transactions for this website
                        for node in node_ids:
                            latency = random.uniform(50.0, 300.0) if random.random() > 0.05 else -1.0
                            failure = 1.0 if latency == -1.0 else 0.0
                            anomaly = 0.85 if failure == 1.0 or latency > 250.0 else random.uniform(0.01, 0.1)
                            reputation = 0.98 if anomaly < 0.2 else random.uniform(0.5, 0.8)
                            
                            txs.append({
                                "probe_id": node,
                                "website_id": site,
                                "latency": latency,
                                "failure_rate": failure,
                                "anomaly_probability": anomaly,
                                "reputation_score": reputation,
                                "timestamp": block_time - random.uniform(0, 30)
                            })
                        
                        # Choose a random producer
                        producer = random.choice(node_ids)
                        
                        # Calculate deterministic block_id for this shard and epoch
                        block_id = epoch_id * 5 + shard_id + 1
                        
                        # Mine the block
                        self.mine_block(txs, str(shard_id), producer, url=site, block_id=block_id, prev_hash=prev_hash)
                    
                logger.info("Sample block data generated successfully")
        except Exception as e:
            logger.error(f"Failed to generate sample block data: {e}")
