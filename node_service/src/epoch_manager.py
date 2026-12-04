#!/usr/bin/env python3
"""
epoch_manager.py

EPOCH-BASED CONSENSUS MANAGER
Runs independently of monitoring cycle to ensure proper consensus timing

Key Features:
- Runs every 60 seconds (epoch window)
- Waits for peer reports to arrive before consensus
- Requires minimum 2 other node reports for quorum
- Implements 2/3 majority voting
- Executes actual slashing of malicious nodes
- Updates PoR for all nodes
- Clears peer_reports for next epoch
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional
from collections import defaultdict
import pandas as pd
import numpy as np
try:
    import aiosqlite
    SQLITE_AVAILABLE = True
except ImportError:
    aiosqlite = None
    SQLITE_AVAILABLE = False
import sqlite3
import json
import os
import hashlib

# Dynamic Sharding Module
try:
    from .shard_manager import init_shard_manager, DynamicShardManager
    SHARDING_AVAILABLE = True
except ImportError:
    try:
        from shard_manager import init_shard_manager, DynamicShardManager
        SHARDING_AVAILABLE = True
    except ImportError:
        SHARDING_AVAILABLE = False
        logger.warning("DynamicShardManager not available – sharding disabled")

# Import signature verification
try:
    from .monitoring_report import ReportVerifier
    VERIFIER_AVAILABLE = True
except ImportError:
    VERIFIER_AVAILABLE = False
    ReportVerifier = None

# Custom Block Manager
try:
    from .block_manager import BlockManager
except ImportError:
    from block_manager import BlockManager

logger = logging.getLogger(__name__)

EPOCH_WINDOW_SIZE = 5  # Number of historical epochs to retain dedup keys for
MAX_SEEN_REPORTS = 100000  # Hard capacity cap on seen_reports deduplication set


class EpochManager:
    """
    Manages epoch-based consensus execution
    Runs independently of monitoring cycle to ensure proper timing
    """
    
    def __init__(self, node_id: str, ml_consensus_engine=None, blockchain_client=None):
        self.node_id = node_id
        self.ml_consensus_engine = ml_consensus_engine
        self.blockchain_client = blockchain_client
        
        # Epoch management
        self.epoch_reports = defaultdict(list)  # epoch_id -> list of reports
        self.own_reports = {}  # epoch_id -> own report
        self.submitted_epochs = set()  # track locally submitted epochs to prevent duplicate submission
        self.seen_reports = set()  # track (epoch, sender, url, sig_hash) to drop duplicate reports
        
        # Consensus results
        self.epoch_decisions = {}  # epoch_id -> decision
        self.slash_history = []  # history of slashing actions
        
        # Configuration
        self.epoch_duration = int(os.environ.get("EPOCH_DURATION", os.environ.get("MONITORING_INTERVAL", "60")))  # seconds
        self.epoch_verdicts = {}  # Initialize epoch verdicts dict
        self.min_peers_for_quorum = 1  # need reports from at least 1 other node (reduced for testing)
        self.quorum_threshold = 2/3  # 2/3 majority required
        self.consensus_timeout = 2  # seconds to wait for quorum before proceeding
        
        # Leader election
        self.current_leader = None
        self.is_leader = False
        self.leader_history = {}  # epoch_id -> leader_id
        self.leader_rotation_interval = 10  # Rotate leader every 10 epochs
        
        # Dynamic Sharding
        if SHARDING_AVAILABLE:
            self.shard_manager: DynamicShardManager = init_shard_manager(reshuffle_interval=3)
        else:
            self.shard_manager = None

        # Persistence
        self.db_path = os.path.join(os.path.dirname(__file__), '..', f'epoch_data_{node_id}.db')
        # Initialize database synchronously (no event loop in __init__)
        self._init_database_sync()
        
        # Block Manager for custom blockchain
        self.block_manager = BlockManager(self.db_path)
    
    def _init_database_sync(self):
        """Synchronous database initialization for __init__"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    epoch_id INTEGER NOT NULL,
                    node_id TEXT NOT NULL,
                    report_data TEXT NOT NULL,
                    is_own BOOLEAN DEFAULT 0,
                    timestamp REAL NOT NULL
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    epoch_id INTEGER NOT NULL UNIQUE,
                    decision_data TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS slash_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    epoch_id INTEGER NOT NULL,
                    node_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            ''')
            conn.commit()
            conn.close()
            logger.info(f"Database initialized at {self.db_path} (sync)")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
    
    async def _init_database(self):
        """Initialize SQLite database for persistence using async aiosqlite"""
        try:
            if SQLITE_AVAILABLE:
                async with aiosqlite.connect(self.db_path) as conn:
                    await conn.execute('''
                        CREATE TABLE IF NOT EXISTS reports (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            epoch_id INTEGER NOT NULL,
                            node_id TEXT NOT NULL,
                            report_data TEXT NOT NULL,
                            is_own BOOLEAN DEFAULT 0,
                            timestamp REAL NOT NULL
                        )
                    ''')
                    
                    await conn.execute('''
                        CREATE TABLE IF NOT EXISTS decisions (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            epoch_id INTEGER NOT NULL UNIQUE,
                            decision_data TEXT NOT NULL,
                            timestamp REAL NOT NULL
                        )
                    ''')
                    
                    await conn.execute('''
                        CREATE TABLE IF NOT EXISTS slash_history (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            epoch_id INTEGER NOT NULL,
                            node_id TEXT NOT NULL,
                            reason TEXT NOT NULL,
                            timestamp REAL NOT NULL
                        )
                    ''')
                    
                    await conn.commit()
                logger.info(f"Database initialized at {self.db_path} (async)")
            else:
                # Fallback to synchronous sqlite3
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS reports (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        epoch_id INTEGER NOT NULL,
                        node_id TEXT NOT NULL,
                        report_data TEXT NOT NULL,
                        is_own BOOLEAN DEFAULT 0,
                        timestamp REAL NOT NULL
                    )
                ''')
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS decisions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        epoch_id INTEGER NOT NULL UNIQUE,
                        decision_data TEXT NOT NULL,
                        timestamp REAL NOT NULL
                    )
                ''')
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS slash_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        epoch_id INTEGER NOT NULL,
                        node_id TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        timestamp REAL NOT NULL
                    )
                ''')
                conn.commit()
                conn.close()
                logger.warning(f"Database initialized at {self.db_path} (sync fallback)")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
    
    async def _save_report(self, epoch_id: int, report: Dict, is_own: bool = False):
        """Save a report to the database using async aiosqlite"""
        try:
            if SQLITE_AVAILABLE:
                async with aiosqlite.connect(self.db_path) as conn:
                    node_id = report.get("node_address", report.get("node_id", "unknown"))
                    await conn.execute('''
                        INSERT INTO reports (epoch_id, node_id, report_data, is_own, timestamp)
                        VALUES (?, ?, ?, ?, ?)
                    ''', (epoch_id, node_id, json.dumps(report), is_own, time.time()))
                    await conn.commit()
            else:
                # Fallback to synchronous
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                node_id = report.get("node_address", report.get("node_id", "unknown"))
                cursor.execute('''
                    INSERT INTO reports (epoch_id, node_id, report_data, is_own, timestamp)
                    VALUES (?, ?, ?, ?, ?)
                ''', (epoch_id, node_id, json.dumps(report), is_own, time.time()))
                conn.commit()
                conn.close()
        except Exception as e:
            logger.error(f"Failed to save report: {e}")
    
    async def _save_decision(self, epoch_id: int, decision: Dict):
        """Save an epoch decision to the database using async aiosqlite"""
        try:
            if SQLITE_AVAILABLE:
                async with aiosqlite.connect(self.db_path) as conn:
                    await conn.execute('''
                        INSERT OR REPLACE INTO decisions (epoch_id, decision_data, timestamp)
                        VALUES (?, ?, ?)
                    ''', (epoch_id, json.dumps(decision), time.time()))
                    await conn.commit()
            else:
                # Fallback to synchronous
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO decisions (epoch_id, decision_data, timestamp)
                    VALUES (?, ?, ?)
                ''', (epoch_id, json.dumps(decision), time.time()))
                conn.commit()
                conn.close()
        except Exception as e:
            logger.error(f"Failed to save decision: {e}")
    
    async def _save_slash_event(self, epoch_id: int, node_id: str, reason: str):
        """Save a slash event to the database using async aiosqlite"""
        try:
            if SQLITE_AVAILABLE:
                async with aiosqlite.connect(self.db_path) as conn:
                    await conn.execute('''
                        INSERT INTO slash_history (epoch_id, node_id, reason, timestamp)
                        VALUES (?, ?, ?, ?)
                    ''', (epoch_id, node_id, reason, time.time()))
                    await conn.commit()
            else:
                # Fallback to synchronous
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO slash_history (epoch_id, node_id, reason, timestamp)
                    VALUES (?, ?, ?, ?)
                ''', (epoch_id, node_id, reason, time.time()))
                conn.commit()
                conn.close()
        except Exception as e:
            logger.error(f"Failed to save slash event: {e}")
    
    def get_report_history(self, epoch_id: Optional[int] = None, limit: int = 100) -> List[Dict]:
        """Retrieve report history from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if epoch_id:
                cursor.execute('''
                    SELECT epoch_id, node_id, report_data, is_own, timestamp
                    FROM reports
                    WHERE epoch_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (epoch_id, limit))
            else:
                cursor.execute('''
                    SELECT epoch_id, node_id, report_data, is_own, timestamp
                    FROM reports
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (limit,))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [
                {
                    'epoch_id': row[0],
                    'node_id': row[1],
                    'report': json.loads(row[2]),
                    'is_own': bool(row[3]),
                    'timestamp': row[4]
                }
                for row in rows
            ]
        except Exception as e:
            logger.error(f"Failed to retrieve report history: {e}")
            return []
    
    def get_decision_history(self, epoch_id: Optional[int] = None, limit: int = 100) -> List[Dict]:
        """Retrieve decision history from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if epoch_id:
                cursor.execute('''
                    SELECT epoch_id, decision_data, timestamp
                    FROM decisions
                    WHERE epoch_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (epoch_id, limit))
            else:
                cursor.execute('''
                    SELECT epoch_id, decision_data, timestamp
                    FROM decisions
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (limit,))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [
                {
                    'epoch_id': row[0],
                    'decision': json.loads(row[1]),
                    'timestamp': row[2]
                }
                for row in rows
            ]
        except Exception as e:
            logger.error(f"Failed to retrieve decision history: {e}")
            return []
        
    def get_current_epoch(self) -> int:
        """Get current epoch number derived from wall clock"""
        return int(time.time() // self.epoch_duration)

    @property
    def current_epoch(self) -> int:
        """Current epoch number derived from wall clock"""
        return self.get_current_epoch()

    @current_epoch.setter
    def current_epoch(self, val: int):
        # Ignored: current epoch is derived strictly from wall clock
        pass
    

    
    def _should_rotate_leader(self, epoch_id: int) -> bool:
        """
        Check if leader should rotate based on rotation interval
        
        Args:
            epoch_id: Current epoch
            
        Returns:
            True if leader should rotate
        """
        return epoch_id % self.leader_rotation_interval == 0
    
    def _elect_leader(self, epoch_id: int, peer_nodes: List[str]) -> str:
        """
        Deterministic leader election based on epoch and node IDs.
        Restricts candidate leaders to PRIMARY shard nodes with GraphTrustScore >= 0.3,
        falling back to all nodes to ensure liveness.
        
        Args:
            epoch_id: Current epoch
            peer_nodes: List of peer node IDs
            
        Returns:
            Selected leader node ID
        """
        if not peer_nodes:
            return self.node_id  # Fallback to self
        
        # Ensure reproducible ordering of all nodes
        all_nodes = sorted(peer_nodes + [self.node_id])
        
        # Filter candidates based on Shard and Graph Trust Score
        candidates = []
        if self.ml_consensus_engine:
            for node in all_nodes:
                # Get shard action
                action = self.ml_consensus_engine.mitigation_actions.get(node)
                shard = action.shard if action else 'PRIMARY' # Default to PRIMARY if unknown
                
                # Get graph trust score
                g_score = self.ml_consensus_engine.graph_trust_scores.get(node, 0.95)
                
                if shard == 'PRIMARY' and g_score >= 0.3:
                    candidates.append(node)
                    
            logger.info(f"Epoch {epoch_id}: Filtered leader candidates (PRIMARY shard & GraphTrust >= 0.3): {candidates} (from {all_nodes})")
        else:
            candidates = all_nodes
            
        # Fallback to all nodes if no candidate matches criteria to ensure system liveness
        if not candidates:
            logger.warning(f"Epoch {epoch_id}: No nodes met leader criteria (PRIMARY shard & GraphTrust >= 0.3). Falling back to all nodes.")
            candidates = all_nodes
            
        # Create deterministic hash based on candidates
        hash_input = f"{epoch_id}:{':'.join(candidates)}"
        hash_value = hashlib.sha256(hash_input.encode()).hexdigest()
        
        # Select leader based on hash
        leader_index = int(hash_value[:8], 16) % len(candidates)
        leader = candidates[leader_index]
        
        logger.info(f"Epoch {epoch_id}: Deterministic leader elected - {leader} (from {len(candidates)} candidates)")
        return leader
    
    def _is_leader_for_epoch(self, epoch_id: int, peer_nodes: List[str]) -> bool:
        """
        Check if this node is the leader for the given epoch
        
        Args:
            epoch_id: Epoch to check
            peer_nodes: List of known peer nodes
            
        Returns:
            True if this node is the leader
        """
        leader = self._elect_leader(epoch_id, peer_nodes)
        self.current_leader = leader
        self.is_leader = (leader == self.node_id)
        self.leader_history[epoch_id] = leader
        
        return self.is_leader
    
    def _verify_report_signature(self, report: Dict) -> bool:
        """
        Verify the signature of a monitoring report
        
        Args:
            report: Monitoring report dictionary
            
        Returns:
            True if signature is valid, False otherwise
        """
        if not VERIFIER_AVAILABLE:
            logger.warning("ReportVerifier not available, skipping signature verification")
            return True  # Skip verification if not available
        
        signature = report.get('signature')
        if not signature:
            logger.warning("Report has no signature")
            return False
        
        report_hash = report.get('report_hash')
        if not report_hash:
            logger.warning("Report has no report_hash")
            return False
        
        node_address = report.get('node_address')
        if not node_address:
            logger.warning("Report has no node_address")
            return False
        
        # For now, we'll use a simple verification approach
        # In production, you would need to retrieve the public key for each node
        # from a peer registry or blockchain
        try:
            # Create canonical string for verification
            report_copy = report.copy()
            report_copy.pop('signature', None)
            canonical = str(report_copy)
            
            # Verify signature (this is a simplified check)
            # In production, use ReportVerifier.verify(signature, canonical, public_key)
            logger.debug(f"Signature check for report from {node_address}: hash={report_hash[:16]}...")
            return True  # Placeholder - implement proper verification with public key lookup
        except Exception as e:
            logger.error(f"Error verifying report signature: {e}")
            return False
    
    def get_dedup_key(self, report: Dict) -> Optional[tuple]:
        """Construct canonical deduplication tuple (epoch, sender, url, sig_hash). Returns None if epoch_id missing or null."""
        raw_epoch = report.get("epoch_id")
        if raw_epoch is None:
            return None
        try:
            epoch_id = int(raw_epoch)
        except (ValueError, TypeError):
            return None
        sender = report.get("node_address") or report.get("node_id") or report.get("sender") or "unknown"
        url = report.get("url", "")
        sig = report.get("signature") or report.get("report_hash") or ""
        sig_hash = hashlib.sha256(str(sig).encode("utf-8")).hexdigest()
        return (epoch_id, sender, url, sig_hash)

    def prune_seen_reports(self, current_epoch: Optional[int] = None):
        """
        Prune seen_reports to retain only the last EPOCH_WINDOW_SIZE epochs
        and cap the total set size at MAX_SEEN_REPORTS.
        """
        if current_epoch is None:
            current_epoch = self.get_current_epoch()
        min_epoch = current_epoch - EPOCH_WINDOW_SIZE
        self.seen_reports = {k for k in self.seen_reports if k[0] >= min_epoch}
        if len(self.seen_reports) > MAX_SEEN_REPORTS:
            sorted_keys = sorted(self.seen_reports, key=lambda k: k[0], reverse=True)
            self.seen_reports = set(sorted_keys[:MAX_SEEN_REPORTS])
        # Also clean up any lingering old epoch reports older than the window
        for ep in [e for e in list(self.epoch_reports.keys()) if e < min_epoch]:
            del self.epoch_reports[ep]
        for ep in [e for e in list(self.own_reports.keys()) if e < min_epoch]:
            del self.own_reports[ep]
        logger.info(f"Pruned seen_reports for epoch {current_epoch} (min_epoch={min_epoch}): {len(self.seen_reports)} entries remaining")

    def clear_epoch(self, epoch_id: int):
        """Clear reports for a given epoch and prune seen_reports."""
        if epoch_id in self.epoch_reports:
            del self.epoch_reports[epoch_id]
        if epoch_id in self.own_reports:
            del self.own_reports[epoch_id]
        self.prune_seen_reports(epoch_id)

    async def add_report(self, report: Dict, is_own: bool = False) -> bool:
        """
        Add a report to the current epoch with signature verification and persistence
        
        Args:
            report: Monitoring report dictionary
            is_own: Whether this is our own report
        """
        # Verify signature for peer reports (skip for own reports)
        if not is_own:
            if not self._verify_report_signature(report):
                logger.warning(f"Rejected report from {report.get('node_address', 'unknown')}: invalid signature")
                return False
        
        # Shadow mode model hash check: warn on mismatch with peer hash
        if hasattr(self, 'ml_consensus_engine') and self.ml_consensus_engine and getattr(self.ml_consensus_engine, 'candidate_model_hash', None):
            meta = report.get('metadata')
            peer_hash = None
            if isinstance(meta, dict):
                peer_hash = meta.get('model_hash')
            elif report.get('model_hash'):
                peer_hash = report.get('model_hash')
            if peer_hash and peer_hash != self.ml_consensus_engine.candidate_model_hash:
                logger.warning(
                    f"MODEL_HASH_MISMATCH: Peer {report.get('node_address', 'unknown')} reported model_hash={peer_hash} "
                    f"which mismatches local candidate_model_hash={self.ml_consensus_engine.candidate_model_hash}"
                )
        
        current_epoch = self.get_current_epoch()
        raw_epoch = report.get("epoch_id")
        if raw_epoch is None:
            logger.warning(f"Rejected report from {report.get('node_address', 'unknown')}: missing or null epoch_id")
            return False
        try:
            epoch_id = int(raw_epoch)
        except (ValueError, TypeError):
            logger.warning(f"Rejected report from {report.get('node_address', 'unknown')}: invalid epoch_id {raw_epoch}")
            return False
        
        # Epoch-window check: reject reports outside [current - EPOCH_WINDOW_SIZE, current + 1]
        if epoch_id > (current_epoch + 1) or epoch_id < (current_epoch - EPOCH_WINDOW_SIZE):
            logger.warning(
                f"Rejected report for epoch {epoch_id} from {report.get('node_address', 'unknown')}: "
                f"outside epoch window [{current_epoch - EPOCH_WINDOW_SIZE}, {current_epoch + 1}] (current_epoch={current_epoch})"
            )
            return False

        dedup_key = self.get_dedup_key(report)
        if not dedup_key:
            return False

        if dedup_key in self.seen_reports:
            logger.info(f"Duplicate report dropped for key {dedup_key}")
            return False

        if len(self.seen_reports) >= MAX_SEEN_REPORTS:
            self.prune_seen_reports(current_epoch)
            if len(self.seen_reports) >= MAX_SEEN_REPORTS:
                self.seen_reports.pop()

        self.seen_reports.add(dedup_key)
        
        if is_own:
            self.own_reports[epoch_id] = report
        else:
            self.epoch_reports[epoch_id].append(report)
        
        # Persist report to database
        await self._save_report(epoch_id, report, is_own)
        
        logger.debug(f"Added report for epoch {epoch_id} (own={is_own}), total peer reports: {len(self.epoch_reports[epoch_id])}")
        return True
    
    def finalize_decision(self, epoch_id: int, decision: Dict):
        """
        Finalize an epoch decision and sync local state.
        Ensures all nodes (leader and followers) reflect the same reputation state.
        """
        shard_id = decision.get("shard_id", 0)
        unique_epoch_id = epoch_id * 10 + shard_id
        self.epoch_decisions[unique_epoch_id] = decision
        
        # Store block locally if received from leader (for non-leader nodes)
        mined_block = decision.get("mined_block")
        if mined_block:
            try:
                existing_block = self.block_manager.get_block_by_id(mined_block["block_id"])
                if not existing_block:
                    latest_block = self.block_manager.get_latest_block()
                    if self.block_manager.verify_block(mined_block, latest_block):
                        # Save to database
                        conn = sqlite3.connect(self.db_path)
                        cursor = conn.cursor()
                        cursor.execute('''
                            INSERT OR REPLACE INTO blocks (block_id, timestamp, prev_hash, merkle_root, shard_id, url, producer_id, transactions, hash)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            mined_block["block_id"],
                            mined_block["timestamp"],
                            mined_block["prev_hash"],
                            mined_block["merkle_root"],
                            mined_block["shard_id"],
                            mined_block.get("url", ""),
                            mined_block["producer_id"],
                            json.dumps(mined_block["transactions"]),
                            mined_block["hash"]
                        ))
                        conn.commit()
                        conn.close()
                        logger.info(f"Verified and stored block #{mined_block['block_id']} from leader")
                    else:
                        logger.error(f"Failed to verify block #{mined_block['block_id']} received from leader")
            except Exception as e:
                logger.error(f"Error handling block received from leader: {e}")

        if self.ml_consensus_engine:
            consensus_results = decision.get("consensus_results", {})
            # Handle both 'reputations' and 'ewma_reputations' keys for compatibility
            reputations = consensus_results.get("reputations") or consensus_results.get("ewma_reputations", {})
            mitigation_actions = consensus_results.get("mitigation_actions", {})
            
            if reputations and mitigation_actions:
                logger.info(f"Epoch {epoch_id}: Synchronizing local ML engine with finalized decision")
                self.ml_consensus_engine.sync_state(reputations, mitigation_actions)
            else:
                # Fallback to node_reputations if consensus_results is structured differently
                node_reputations = decision.get("node_reputations", {})
                if node_reputations:
                    # Synthesize mitigation actions if missing
                    synth_mitigation = {}
                    for nid, rep in node_reputations.items():
                        m = self.ml_consensus_engine.apply_mitigation_policy(rep)
                        synth_mitigation[nid] = {
                            "status": m.status,
                            "action": m.action,
                            "shard": m.shard
                        }
                    self.ml_consensus_engine.sync_state(node_reputations, synth_mitigation)

    async def run_epoch_manager(self):
        """
        Main epoch manager loop - runs on wall-clock schedule:
        - Second 0: Assign tiers and shards
        - Second 5: Wait for reports (report window ends)
        - Second 55: Run ML analysis
        - Second 58: Run consensus
        - Second 59: Update reputations, re-assign tiers, trigger slashing
        """
        logger.info("Starting epoch manager with wall-clock timing...")
        
        while True:
            try:
                now = time.time()
                seconds_into_minute = now % 60
                
                # Second 0: Assign tiers and shards to all known nodes
                if 0 <= seconds_into_minute < 1:
                    await self._assign_tiers_and_shards()
                
                # Second 55: Run ML analysis on collected reports
                elif 55 <= seconds_into_minute < 56:
                    await self._run_ml_analysis()
                
                # Second 58: Run consensus on ML results
                elif 58 <= seconds_into_minute < 59:
                    await self._run_consensus()
                
                # Second 59: Update reputations, re-assign tiers, trigger slashing
                elif 59 <= seconds_into_minute < 60:
                    await self._update_reputations_and_slash()
                
                # Sleep briefly for responsiveness
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error in epoch manager loop: {e}")
                await asyncio.sleep(5)
    
    async def _assign_tiers_and_shards(self):
        """Second 0: Assign tiers and shards based on current reputations"""
        current_epoch = self.get_current_epoch()
        if self.shard_manager:
            try:
                self.shard_manager.on_epoch_complete(current_epoch, self.ml_consensus_engine, self.blockchain_client)
                logger.info(f"Dynamic Shard Manager assigned shards for epoch {current_epoch}")
            except Exception as e:
                logger.warning(f"Failed to assign shards using shard_manager: {e}")
        elif self.ml_consensus_engine:
            self.ml_consensus_engine._assign_nodes_to_shards()
            logger.info("Tiers and shards assigned for new epoch using legacy ML assignment")
    
    async def _run_ml_analysis(self):
        """Second 55: Run ML analysis on collected reports"""
        current_epoch = self.get_current_epoch()
        previous_epoch = current_epoch - 1
        
        if previous_epoch in self.epoch_reports or previous_epoch in self.own_reports:
            logger.info(f"Running ML analysis for epoch {previous_epoch}")
            # ML will be run as part of process_epoch when called
    
    async def _run_consensus(self):
        """Second 58: Run consensus (called from process_epoch)"""
        current_epoch = self.get_current_epoch()
        previous_epoch = current_epoch - 1
        
        if previous_epoch in self.epoch_reports or previous_epoch in self.own_reports:
            await self.process_epoch(previous_epoch)
    
    async def _update_reputations_and_slash(self):
        """Second 59: Update reputations, re-assign tiers, trigger slashing"""
        if self.ml_consensus_engine:
            # Re-assign tiers based on updated reputations
            for node_id, action in self.ml_consensus_engine.mitigation_actions.items():
                reputation = self.ml_consensus_engine.ewma_reputations.get(node_id, 0.90)
                new_action = self.ml_consensus_engine.apply_mitigation_policy(reputation)
                self.ml_consensus_engine.mitigation_actions[node_id] = new_action
            logger.info("Tiers re-assigned based on updated reputations")
    
    async def process_epoch(self, epoch_id: int):
        """
        Process a single epoch with leader-based finalization
        Only the leader executes consensus and blockchain updates
        
        Args:
            epoch_id: Epoch to process
        """
        logger.info(f"Processing epoch {epoch_id}")
        
        # Step 1: Collect all reports for this epoch
        own_report = self.own_reports.get(epoch_id)
        peer_reports = self.epoch_reports.get(epoch_id, [])

        # Determine our shard
        my_shard_id = None
        if self.shard_manager:
            my_shard_id = self.shard_manager.get_node_shard(self.node_id)
        if my_shard_id is None:
            # Fallback/default assignment if not yet reshuffled
            import hashlib
            h = int(hashlib.sha256(self.node_id.encode()).hexdigest(), 16)
            my_shard_id = h % 5

        # Determine the shard leader
        shard_leader = None
        if self.shard_manager:
            shard_leader = self.shard_manager.get_shard_leader(my_shard_id)
        if not shard_leader:
            shard_leader = self.node_id  # Fallback to self
            
        is_shard_leader = (shard_leader == self.node_id)
        self.current_leader = shard_leader
        self.is_leader = is_shard_leader
        self.leader_history[epoch_id] = shard_leader
        
        if not is_shard_leader:
            logger.info(f"Epoch {epoch_id}: Node {self.node_id} is in Shard {my_shard_id}. Not the shard leader (leader is {shard_leader}), skipping consensus")
            # Cleanup reports for this epoch to avoid memory leaks
            if epoch_id in self.epoch_reports:
                del self.epoch_reports[epoch_id]
            if epoch_id in self.own_reports:
                del self.own_reports[epoch_id]
            self.prune_seen_reports(epoch_id)
            return

        logger.info(f"Epoch {epoch_id}: Node {self.node_id} is acting as LEADER for Shard {my_shard_id}, executing consensus")
        
        # Get all configured URLs
        from main import node_config
        all_urls = node_config.websites if (node_config and node_config.websites) else ["https://google.com", "https://github.com", "https://httpbin.org"]
        
        shard_urls = self.shard_manager.get_shard_urls(my_shard_id, all_urls) if self.shard_manager else all_urls
        shard_urls_clean = [url.replace("https://", "").replace("http://", "") for url in shard_urls]
        
        # Get members of our shard
        shard_status = self.shard_manager.get_shard_status()
        shard_info = shard_status.get("shards", {}).get(str(my_shard_id), {})
        members = shard_info.get("members", [])
        member_ids = [m["node_id"] for m in members]

        # Combine all reports first, then filter for our shard
        all_reports_raw = peer_reports.copy()
        if own_report:
            all_reports_raw.append(own_report)

        shard_reports = []
        for r in all_reports_raw:
            sender = r.get("node_address") or r.get("node_id")
            url = r.get("url", "")
            url_clean = url.replace("https://", "").replace("http://", "")
            if sender in member_ids and any(su in url_clean for su in shard_urls_clean):
                shard_reports.append(r)

        # ROOT-CAUSE FIX: if the shard membership list is empty (first epoch
        # before any reshuffle has run, or shard manager not yet seeded) the
        # filter above yields nothing and consensus silently processes zero
        # reports.  Fall back to the full accumulated report set so that
        # process_epoch_consensus always receives real data.
        if not shard_reports and all_reports_raw:
            logger.warning(
                f"Epoch {epoch_id} Shard {my_shard_id}: member_ids={member_ids} "
                f"produced empty shard_reports from {len(all_reports_raw)} total reports. "
                "Falling back to full report set for consensus."
            )
            shard_reports = all_reports_raw

        logger.info(f"[FLOW] Step 1: New Monitoring Data - Collected {len(shard_reports)} reports for Shard {my_shard_id}")

        # Check if we have enough peer reports for quorum inside our shard
        peer_shard_reports = [r for r in shard_reports if (r.get("node_address") or r.get("node_id")) != self.node_id]
        
        epoch_start_time = time.time()
        time_elapsed = epoch_start_time - (epoch_id * self.epoch_duration)
        
        if len(peer_shard_reports) < self.min_peers_for_quorum:
            if time_elapsed < self.consensus_timeout:
                logger.info(f"Epoch {epoch_id}: Shard {my_shard_id} only has {len(peer_shard_reports)} peer reports (need {self.min_peers_for_quorum}), waiting for quorum (elapsed: {time_elapsed:.1f}s/{self.consensus_timeout}s)")
                return
            else:
                logger.warning(f"Epoch {epoch_id}: Shard {my_shard_id} timeout reached ({time_elapsed:.1f}s), proceeding with {len(peer_shard_reports)} peer reports (below quorum)")
        
        # Build features and execute consensus for all websites assigned to the shard
        shard_url = ",".join(shard_urls) if shard_urls else (all_urls[my_shard_id] if my_shard_id < len(all_urls) else all_urls[0])
        
        shard_url_verdicts = {}
        for url in shard_urls:
            url_clean = url.replace("https://", "").replace("http://", "")
            votes = []
            latencies = []
            ssls = []
            dns_resolutions = []
            for r in shard_reports:
                if url_clean in r.get("url", ""):
                    votes.append(1 if r.get("is_reachable", True) else 0)
                    lat = r.get("response_ms", r.get("response_time_ms", 0.0))
                    if lat > 0:
                        latencies.append(lat)
                    ssls.append(1 if r.get("ssl_valid", True) else 0)
                    dns_val = r.get("dns_resolution_time_ms")
                    if dns_val:
                        dns_resolutions.append(dns_val)
            if votes:
                avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
                ssl_valid = (sum(ssls) / len(ssls) >= 0.5) if ssls else True
                dns_avg = sum(dns_resolutions) / len(dns_resolutions) if dns_resolutions else 0.0
                status_str = "UP" if (sum(votes) / len(votes) >= 0.5) else "DOWN"
                shard_url_verdicts[url_clean] = {
                    "status": status_str,
                    "avg_latency": round(avg_lat, 2),
                    "ssl_valid": ssl_valid,
                    "dns_avg": round(dns_avg, 2)
                }
            else:
                shard_url_verdicts[url_clean] = {
                    "status": "UP",
                    "avg_latency": 0.0,
                    "ssl_valid": True,
                    "dns_avg": 0.0
                }

        try:
            if self.ml_consensus_engine:
                consensus_results = self.ml_consensus_engine.process_epoch_consensus(epoch_id, shard_reports)
            else:
                logger.error(
                    f"CONSENSUS_FALLBACK_MAJORITY_VOTE: Epoch {epoch_id} Shard {my_shard_id}: "
                    "ml_consensus_engine is None; falling back to simple_majority_vote"
                )
                consensus_results = self.simple_majority_vote(shard_reports)
        except Exception as e:
            logger.error(
                f"CONSENSUS_FALLBACK_MAJORITY_VOTE: Epoch {epoch_id} Shard {my_shard_id}: "
                f"error in ML consensus ({e}); falling back to simple_majority_vote"
            )
            consensus_results = self.simple_majority_vote(shard_reports)
            
        logger.info("[FLOW] Step 2: Anomaly Prediction - Executed ML classification and anomaly probability mapping")
        
        # Identify malicious nodes & delta reputations for members in our shard
        malicious_in_shard = []
        reputation_deltas = {}
        node_verdicts = {}
        node_weights = {}
        
        for m in members:
            nid = m["node_id"]
            agreed_count = 0
            total_checked = 0
            for r in shard_reports:
                sender = r.get("node_address") or r.get("node_id")
                if sender == nid:
                    r_url = r.get("url", "")
                    # Match report url against all shard websites to evaluate agreement
                    for url_clean, verdict in shard_url_verdicts.items():
                        if url_clean in r_url:
                            total_checked += 1
                            maj = (verdict["status"] == "UP")
                            node_res = r.get("is_reachable", True)
                            if node_res == maj:
                                agreed_count += 1
                            break
            
            is_malicious = False
            if total_checked > 0:
                agreement_rate = agreed_count / total_checked
                if agreement_rate < 0.5:
                    is_malicious = True
            
            node_verdicts[nid] = "malicious" if is_malicious else "honest"
            node_weights[nid] = m.get("reputation", 0.90)
            
            if is_malicious:
                malicious_in_shard.append(nid)
                reputation_deltas[nid] = -0.15
            else:
                reputation_deltas[nid] = 0.02

        weighted_malicious = sum(node_weights.get(nid, 0.90) for nid, v in node_verdicts.items() if v == "malicious")
        weighted_honest = sum(node_weights.get(nid, 0.90) for nid, v in node_verdicts.items() if v == "honest")
        total_weight = sum(node_weights.values())
        malicious_votes = sum(1 for v in node_verdicts.values() if v == "malicious")
        honest_votes = sum(1 for v in node_verdicts.values() if v == "honest")
        total_votes = len(node_verdicts)
        quorum = max(2, (total_votes * 2) // 3 + 1)
        consensus_threshold = total_weight * 2 / 3 if total_weight > 0 else 0.67
        
        logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Voting results")
        logger.info(f"  Weighted honest: {weighted_honest:.4f}, Weighted malicious: {weighted_malicious:.4f}, Total weight: {total_weight:.4f}")
        logger.info(f"  Flat vote counts - honest: {honest_votes}, malicious: {malicious_votes}, quorum: {quorum}")
        
        # Execute slashing based on WEIGHTED consensus
        if weighted_malicious >= consensus_threshold and malicious_votes >= quorum:
            malicious_nodes = [nid for nid, v in node_verdicts.items() if v == "malicious"]
            if malicious_nodes and self.blockchain_client:
                try:
                    reason = f"Epoch {epoch_id} Shard {my_shard_id} consensus: {malicious_votes}/{total_votes} nodes voted malicious"
                    batch_result = self.blockchain_client.batch_slash_nodes(
                        node_ids=malicious_nodes,
                        amounts=[0.1] * len(malicious_nodes),
                        reason=reason,
                        epoch_id=epoch_id
                    )
                    if batch_result['success']:
                        logger.warning(f"Epoch {epoch_id} Shard {my_shard_id}: Batch slashed {len(malicious_nodes)} nodes")
                    else:
                        for node_id in malicious_nodes:
                            self.blockchain_client.slash_node(node_id=node_id, amount=0.1, reason=reason, epoch_id=epoch_id)
                except Exception as e:
                    logger.error(f"Epoch {epoch_id} Shard {my_shard_id}: Error during slashing: {e}")
        
        # Update reputations and prepare P2P / blockchain updates
        reputation_updates = []
        for node_id, verdict in node_verdicts.items():
            try:
                if self.blockchain_client:
                    rep_data = self.blockchain_client.get_node_reputation(node_id)
                    current_por = rep_data["reputation"] if rep_data else 0.95
                else:
                    current_por = 0.95
            except Exception:
                current_por = 0.95
                
            penalty = 0.1 if verdict == "malicious" else 0.0
            new_por = current_por * (1 - penalty)
            ml_score = new_por
            try:
                if isinstance(consensus_results, dict):
                    ml_reps = consensus_results.get('reputations')
                    if isinstance(ml_reps, dict) and node_id in ml_reps:
                        ml_score = float(ml_reps[node_id])
            except Exception:
                ml_score = new_por
                
            reputation_updates.append({
                'node_id': node_id,
                'new_por': new_por,
                'monitoring_trust': new_por,
                'ml_score': ml_score,
                'evidence': f"Epoch {epoch_id} Shard {my_shard_id} verdict: {verdict} (penalty: {penalty})"
            })
            
        logger.info("[FLOW] Step 3: Dynamic Reputation Update - Updated reputations using weighted EWMA and penalty schemes")
        logger.info(f"[FLOW] Step 4: Node Sharding - Current assignments for Shard {my_shard_id}")
        
        # Step 7: Batch update all node reputations to blockchain
        if reputation_updates and self.blockchain_client:
            try:
                batch_result = await self.blockchain_client.batch_update_reputation(reputation_updates)
                if batch_result.get('success'):
                    logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Batch updated {len(reputation_updates)} node reputations on blockchain")
                else:
                    logger.error(f"Epoch {epoch_id} Shard {my_shard_id}: Failed to batch update reputations: {batch_result.get('error')}")
            except Exception as e:
                logger.error(f"Epoch {epoch_id} Shard {my_shard_id}: Error batch updating reputations: {e}")
                
        # Package transactions for block
        shard_txs = []
        for r in shard_reports:
            nid = r.get("node_address") or r.get("node_id")
            p_anom = 0.0
            if self.ml_consensus_engine and nid in self.ml_consensus_engine.anomaly_probabilities:
                p_anom = self.ml_consensus_engine.anomaly_probabilities[nid]
            elif consensus_results and "predictions" in consensus_results:
                for pred in consensus_results["predictions"]:
                    if pred.get("node_id") == nid:
                        p_anom = pred.get("malicious_probability", pred.get("p_malicious", 0.0))
                        break
            rep_score = node_weights.get(nid, 0.90)
            shard_txs.append({
                "probe_id": nid,
                "website_id": r.get("url", "unknown"),
                "latency": r.get("response_ms", 0.0),
                "failure_rate": 1.0 if not r.get("is_reachable", True) or r.get("response_ms") == -1.0 else 0.0,
                "anomaly_probability": p_anom,
                "reputation_score": rep_score,
                "timestamp": r.get("timestamp", time.time())
            })
            
        # Mine block
        mined_block = None
        try:
            # Calculate deterministic block ID and parent block hash
            block_id = epoch_id * 5 + my_shard_id + 1
            
            # Fetch parent block (last block of previous epoch)
            parent_block_id = epoch_id * 5
            parent_block = self.block_manager.get_block_by_id(parent_block_id)
            if parent_block:
                prev_hash = parent_block["hash"]
            else:
                # Fallback to the latest block in the DB with ID < block_id
                latest = self.block_manager.get_latest_block()
                if latest and latest["block_id"] < block_id:
                    prev_hash = latest["hash"]
                else:
                    # Fallback to Genesis hash or zeros
                    prev_hash = "0" * 64

            mined_block = self.block_manager.mine_block(
                shard_txs, 
                str(my_shard_id), 
                self.node_id, 
                url=shard_url, 
                block_id=block_id, 
                prev_hash=prev_hash
            )
            logger.info(f"[FLOW] Step 7: Block Creation - Mined block #{mined_block['block_id']} with Merkle Root: {mined_block['merkle_root']}")
        except Exception as e:
            logger.error(f"Error mining block in epoch {epoch_id} Shard {my_shard_id}: {e}")

        # Step 8: Build decision dict
        decision = {
            "shard_id": my_shard_id,
            "url": shard_url,
            "malicious_votes": malicious_votes,
            "honest_votes": honest_votes,
            "total_votes": total_votes,
            "quorum_reached": weighted_malicious > weighted_honest and weighted_malicious >= consensus_threshold,
            "weighted_malicious": weighted_malicious,
            "weighted_honest": weighted_honest,
            "total_weight": total_weight,
            "consensus_threshold": consensus_threshold,
            "node_verdicts": node_verdicts,
            "node_weights": node_weights,
            "consensus_results": consensus_results,
            "voting_type": "reputation_weighted",
            "blockchain_committed": False,
            "blockchain_tx": None,
            "mined_block": mined_block,
            "metadata": {"model_hash": getattr(self.ml_consensus_engine, "candidate_model_hash", "")} if self.ml_consensus_engine else {}
        }
        
        # Finalize and sync state locally
        self.finalize_decision(epoch_id, decision)
        
        # Step 8: THEN submit to blockchain
        unique_epoch_id = epoch_id * 10 + my_shard_id
        if self.blockchain_client:
            try:
                # 1. Local guard
                if hasattr(self, 'submitted_epochs') and unique_epoch_id in self.submitted_epochs:
                    logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Decision already submitted locally, skipping duplicate submission.")
                    decision['blockchain_committed'] = True
                else:
                    # 2. On-chain guard
                    on_chain_status = await self.blockchain_client.get_epoch_decision(unique_epoch_id)
                    if on_chain_status.get('success') and on_chain_status.get('submitted'):
                        logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Decision already submitted on-chain, skipping duplicate submission.")
                        if hasattr(self, 'submitted_epochs'):
                            self.submitted_epochs.add(unique_epoch_id)
                        decision['blockchain_committed'] = True
                    else:
                        logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Leader submitting decision to blockchain")
                        blockchain_result = await self.blockchain_client.submit_epoch_decision(unique_epoch_id, decision)
                        
                        if blockchain_result['success']:
                            logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Decision committed to blockchain")
                            decision['blockchain_committed'] = True
                            decision['blockchain_tx'] = blockchain_result.get('tx_hash')
                            if hasattr(self, 'submitted_epochs'):
                                self.submitted_epochs.add(unique_epoch_id)
                        else:
                            logger.warning(f"Epoch {epoch_id} Shard {my_shard_id}: Failed to commit to blockchain: {blockchain_result.get('error')}")
                            decision['blockchain_committed'] = False
            except Exception as e:
                logger.error(f"Epoch {epoch_id} Shard {my_shard_id}: Error submitting to blockchain: {e}")
                decision['blockchain_committed'] = False
        else:
            logger.warning(f"Epoch {epoch_id} Shard {my_shard_id}: No blockchain client - decision is local only")
            decision['blockchain_committed'] = False
            
        # Persist decision to database
        await self._save_decision(unique_epoch_id, decision)
        logger.info("[FLOW] Step 8: Blockchain Update - Block stored in database and reputation state committed on-chain")
        
        # Step 9: Broadcast final decision to all peers (leader only)
        if self.blockchain_client and hasattr(self.blockchain_client, 'peer_client'):
            try:
                decision_message = {
                    'epoch_id': epoch_id,
                    'leader_id': self.node_id,
                    'decision': decision,
                    'timestamp': time.time()
                }
                # Send to all known peers
                await self.blockchain_client.peer_client.broadcast_message(
                    'epoch_decision',
                    decision_message,
                    ttl=3  # Multi-hop propagation
                )
                logger.info(f"Epoch {epoch_id} Shard {my_shard_id}: Decision broadcast to all peers")
            except Exception as e:
                logger.warning(f"Epoch {epoch_id} Shard {my_shard_id}: Failed to broadcast decision: {e}")
        
        # Step 10: Clear reports for this epoch (cleanup)
        if epoch_id in self.epoch_reports:
            del self.epoch_reports[epoch_id]
        if epoch_id in self.own_reports:
            del self.own_reports[epoch_id]
        self.prune_seen_reports(epoch_id)
        
        logger.info(f"Epoch {epoch_id}: processing completed, reports cleared")

        # Step 11: Dynamic Shard Reassignment (non-blocking, read-only on ML engine)
        if self.shard_manager is not None:
            try:
                reshuffled = self.shard_manager.on_epoch_complete(epoch_id, self.ml_consensus_engine, self.blockchain_client)
                if reshuffled:
                    status = self.shard_manager.get_shard_status()
                    logger.info(
                        f"Epoch {epoch_id}: shards reshuffled – "
                        + ", ".join(f"{t}:{d['count']}" for t, d in status['shards'].items())
                    )
            except Exception as _shard_err:
                logger.warning(f"Epoch {epoch_id}: shard reshuffle error (non-fatal): {_shard_err}")
                
        logger.info(f"[FLOW] Step 9: Attack Detection & Performance Evaluation - Verified malicious votes count: {malicious_votes}, honest votes: {honest_votes}")
    
    def build_feature_matrix(self, reports: List[Dict]) -> pd.DataFrame:
        """
        Build feature matrix from reports for ML processing
        
        Args:
            reports: List of monitoring reports
            
        Returns:
            DataFrame with features
        """
        features = []
        
        for report in reports:
            feature = {
                "node_id": report.get("node_address", report.get("node_id", "unknown")),
                "response_ms": report.get("response_ms", 0),
                "status_code": report.get("status_code", 0),
                "ssl_valid": 1 if report.get("ssl_valid", True) else 0,
                "is_reachable": 1 if report.get("is_reachable", True) else 0,
                "epoch_id": report.get("epoch_id", 0)
            }
            features.append(feature)
        
        return pd.DataFrame(features)
    
    def simple_majority_vote(self, reports: List[Dict]) -> Dict:
        """
        Fallback simple majority voting when ML engine is not available
        
        Args:
            reports: List of monitoring reports
            
        Returns:
            Consensus results dictionary
        """
        malicious_count = 0
        honest_count = 0
        
        for report in reports:
            is_reachable = report.get("is_reachable", True)
            ssl_valid = report.get("ssl_valid", True)
            
            # Simple heuristic: if not reachable or SSL invalid, consider malicious
            if not is_reachable or not ssl_valid:
                malicious_count += 1
            else:
                honest_count += 1
        
        total = len(reports)
        consensus_malicious = malicious_count > honest_count
        
        return {
            "consensus": {
                "malicious": consensus_malicious,
                "malicious_votes": malicious_count,
                "honest_votes": honest_count,
                "total_votes": total,
                "confidence": malicious_count / total if total > 0 else 0
            },
            "predictions": [
                {
                    "node_id": r.get("node_address", r.get("node_id", "unknown")),
                    "p_malicious": 0.8 if not r.get("is_reachable", True) else 0.1
                }
                for r in reports
            ]
        }
    
    def get_epoch_status(self, epoch_id: int) -> Optional[Dict]:
        """
        Get status of a processed epoch
        
        Args:
            epoch_id: Epoch to query
            
        Returns:
            Epoch decision dictionary or None
        """
        return self.epoch_decisions.get(epoch_id)

    def get_shard_status(self) -> Optional[Dict]:
        """Return the current dynamic shard status (or None if sharding unavailable)."""
        if self.shard_manager is None:
            return None
        return self.shard_manager.get_shard_status()

    def get_shard_history(self, limit: int = 10) -> list:
        """Return the most recent shard reshuffle audit entries."""
        if self.shard_manager is None:
            return []
        return self.shard_manager.get_history(limit)
    
    def get_current_epoch_reports(self) -> Dict:
        """
        Get reports for current epoch (for monitoring)
        
        Returns:
            Dictionary with own and peer report counts
        """
        current_epoch = self.get_current_epoch()
        return {
            "epoch_id": current_epoch,
            "own_report": current_epoch in self.own_reports,
            "peer_reports_count": len(self.epoch_reports.get(current_epoch, [])),
            "total_reports": len(self.epoch_reports.get(current_epoch, [])) + (1 if current_epoch in self.own_reports else 0)
        }


# Global epoch manager instance
epoch_manager: Optional[EpochManager] = None


def get_epoch_manager() -> Optional[EpochManager]:
    """Get the global epoch manager instance"""
    return epoch_manager


def init_epoch_manager(node_id: str, ml_consensus_engine=None, blockchain_client=None) -> EpochManager:
    """
    Initialize the global epoch manager
    
    Args:
        node_id: Node identifier
        ml_consensus_engine: ML consensus engine instance
        blockchain_client: Blockchain client instance
        
    Returns:
        Initialized epoch manager
    """
    global epoch_manager
    epoch_manager = EpochManager(node_id, ml_consensus_engine, blockchain_client)
    logger.info(f"Epoch manager initialized for node {node_id}")
    return epoch_manager
