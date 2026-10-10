#!/usr/bin/env python3
"""
scripts/test_shard_fallback_epochs.py
=======================================
Verify that the epoch_manager.process_epoch empty-member_ids fallback:
  (a) FIRES on epoch 1 (before any reshuffle, shards={}, member_ids=[])
  (b) does NOT fire on epoch 4+ (after first reshuffle, member_ids populated)

Strategy
--------
We use a single EpochManager with a 5-node cluster.  Because the epoch_manager
only processes consensus when the node IS the shard leader, we:
  1. Seed a fresh shard_manager (shards still empty), make our node the leader
     by setting a forced leader entry, then call process_epoch for epoch 1.
     At this point member_ids=[] -> fallback fires.
  2. Call on_epoch_complete to trigger the first reshuffle (epoch 3), then
     call process_epoch for epoch 4.  Now member_ids is populated from the
     reshuffle -> fallback must NOT fire.
"""

import sys, os, io, time, hashlib, copy, asyncio, logging, warnings, re
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [ROOT,
          os.path.join(ROOT, "node_service"),
          os.path.join(ROOT, "node_service", "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Log capture ───────────────────────────────────────────────────────────────
class _Cap(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []
    def emit(self, record):
        self.lines.append(self.format(record))

cap = _Cap()
cap.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
logging.getLogger().addHandler(cap)
logging.getLogger().setLevel(logging.DEBUG)
for noisy in ("urllib3", "asyncio", "aiohttp", "httpx", "web3",
              "src.website_monitor", "src.peer_client"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

from dataclasses import asdict
from src.ml_consensus_engine import MLConsensusEngine
from src.epoch_manager       import EpochManager
from src.monitoring_report   import MonitoringReport, NodeSigner
import src.monitoring_report as _mr_module

# ── Stubs ─────────────────────────────────────────────────────────────────────
class _StubBC:
    def register_node(self, *a, **k):       return True
    def get_all_nodes(self, *a, **k):       return []
    def get_node_reputation(self, *a, **k): return {"reputation": 0.9}
    def update_reputation(self, *a, **k):  return "0xfake"
    def submit_epoch_result(self, *a, **k):return "0xfake"
    def get_epoch_decision(self, *a, **k): return None
    def slash_node(self, *a, **k):          return "0xfake"
    def is_connected(self):                 return True
    @property
    def peer_client(self): return None
    @peer_client.setter
    def peer_client(self, v): pass
    @property
    def node_id(self): return "stub"
    @node_id.setter
    def node_id(self, v): pass

async def _noop(*a, **k): pass

LEADER_ID = "node_1"
ALL_NODES = [f"node_{i}" for i in range(1, 6)]
URL       = "https://httpbin.org/get"

# ── Helper: build a signed report dict ───────────────────────────────────────
_signers = {nid: NodeSigner() for nid in ALL_NODES}

def _report(nid: str, epoch_id: int) -> dict:
    r = MonitoringReport(
        url=URL, epoch_id=epoch_id,
        response_ms=50.0, status_code=200, ssl_valid=True,
        content_hash=hashlib.sha256(f"{nid}{epoch_id}".encode()).hexdigest(),
        is_reachable=True, node_address=nid,
        timestamp=time.time(),
    )
    return asdict(_signers[nid].sign_report(r))

# ── Build one EpochManager (our leader node = node_1) ────────────────────────
ml = MLConsensusEngine(node_id=LEADER_ID)
bc = _StubBC()
bc.register_node(LEADER_ID)
em = EpochManager(node_id=LEADER_ID,
                  ml_consensus_engine=ml,
                  blockchain_client=bc)
em._save_report   = _noop
em._save_decision = _noop
em.min_peers_for_quorum = 0
em.consensus_timeout    = 0

# Seed reputations so reshuffle doesn't skip due to empty map
for nid in ALL_NODES:
    ml.reputation.setdefault(nid, 0.9)
    ml.ewma_reputations.setdefault(nid, 0.9)

RESHUFFLE_INTERVAL = 3
em.shard_manager._epoch_ctrl.reshuffle_interval = RESHUFFLE_INTERVAL

print(f"EpochManager for {LEADER_ID}  reshuffle_interval={RESHUFFLE_INTERVAL}")
print(f"Initial shards: {em.shard_manager.shards}  (should be empty)")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE A — Epoch 1: shards still empty, member_ids=[], fallback must fire
# ═══════════════════════════════════════════════════════════════════════════════
EPOCH_1 = int(time.time()) // 60

# Add reports for all nodes to this epoch_manager
async def phase_a():
    for nid in ALL_NODES:
        rd = _report(nid, EPOCH_1)
        await em.add_report(copy.deepcopy(rd), is_own=(nid == LEADER_ID))

    # Force node_1 to be its own shard leader (bypass leader election)
    em.shard_manager.leaders[0] = LEADER_ID

    cap.lines.clear()
    _mr_module._epoch_override = EPOCH_1
    print(f"=== PHASE A: Epoch {EPOCH_1} (shards empty, member_ids=[]) ===")
    await em.process_epoch(EPOCH_1)

asyncio.run(phase_a())

phase_a_fallback = [l for l in cap.lines if "Falling back to full report set" in l]
phase_a_flow     = [l for l in cap.lines if "[FLOW] Step 1" in l]

print(f"  [FLOW] lines  : {len(phase_a_flow)}")
for l in phase_a_flow:
    print(f"    {l}")
print(f"  [FALLBACK] lines: {len(phase_a_fallback)}")
for l in phase_a_fallback:
    print(f"    {l}")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE B — Reshuffle at epoch 3, then run epoch 4+: fallback must NOT fire
# ═══════════════════════════════════════════════════════════════════════════════
# Trigger enough on_epoch_complete calls to force a reshuffle
EPOCH_RESHUFFLE = EPOCH_1 + RESHUFFLE_INTERVAL   # epoch 1 + 3 = epoch 4 trigger

for e in range(EPOCH_1, EPOCH_RESHUFFLE + 1):
    did_reshuffle = em.shard_manager.on_epoch_complete(e, ml, None)
    if did_reshuffle:
        print(f"  Reshuffle occurred at epoch {e}")

print(f"  Shards after reshuffle: { {k: [m['node_id'] for m in v] for k,v in em.shard_manager.shards.items()} }")
print(f"  Assignment: {em.shard_manager.assignment}")
print()

# Now run epoch_4 = EPOCH_1 + RESHUFFLE_INTERVAL (first post-reshuffle epoch)
EPOCH_4 = EPOCH_RESHUFFLE

async def phase_b():
    # Clear old epoch data
    if EPOCH_4 in em.epoch_reports:
        del em.epoch_reports[EPOCH_4]
    if EPOCH_4 in em.own_reports:
        del em.own_reports[EPOCH_4]

    # Add fresh reports
    for nid in ALL_NODES:
        rd = _report(nid, EPOCH_4)
        await em.add_report(copy.deepcopy(rd), is_own=(nid == LEADER_ID))

    # Force node_1 to be leader again
    my_shard = em.shard_manager.assignment.get(LEADER_ID, 0)
    em.shard_manager.leaders[my_shard] = LEADER_ID

    cap.lines.clear()
    _mr_module._epoch_override = EPOCH_4
    print(f"=== PHASE B: Epoch {EPOCH_4} (after reshuffle, member_ids populated) ===")
    await em.process_epoch(EPOCH_4)

asyncio.run(phase_b())
_mr_module._epoch_override = None

phase_b_fallback = [l for l in cap.lines if "Falling back to full report set" in l]
phase_b_flow     = [l for l in cap.lines if "[FLOW] Step 1" in l]

print(f"  [FLOW] lines  : {len(phase_b_flow)}")
for l in phase_b_flow:
    print(f"    {l}")
print(f"  [FALLBACK] lines: {len(phase_b_fallback)}")
for l in phase_b_fallback:
    print(f"    {l}")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# VERDICT
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 68)
print("  VERDICT")
print("=" * 68)

cond_a = len(phase_a_fallback) > 0  # fallback fired before reshuffle
cond_b = len(phase_b_fallback) == 0  # fallback absent after reshuffle

print(f"  (a) Fallback fires before reshuffle  : {'PASS' if cond_a else 'FAIL'}")
if phase_a_fallback:
    print(f"      evidence: {phase_a_fallback[0]}")
else:
    print("      WARNING: fallback line not found — check report delivery or leader assignment")

print(f"  (b) Fallback absent after reshuffle   : {'PASS' if cond_b else 'FAIL'}")
if phase_b_flow:
    print(f"      evidence: {phase_b_flow[0]}")
if phase_b_fallback:
    for l in phase_b_fallback:
        print(f"      UNEXPECTED fallback: {l}")

print()
if cond_a and cond_b:
    print("  OVERALL: PASS")
    print("  The fallback is cold-start-only.")
else:
    print("  OVERALL: FAIL")
    sys.exit(1)
