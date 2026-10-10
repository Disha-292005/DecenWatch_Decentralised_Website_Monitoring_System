# Report Buffering Flow Diagram

## Before Fix (Race Condition)

```
Node Startup Sequence (CONCURRENT):
│
├─ Thread A: Start Monitoring (line 419)
│  └─> Immediately broadcast reports to peers
│
└─ Thread B: Auto-register peers (lines 442-488)
   └─> Exchange public keys via GET /health + POST /peers/register

RACE CONDITION:
Node_2 → sends report → Node_1 receives at POST /report
                        ↓
                  peer_public_keys[node_2] = None
                        ↓
           "Unknown node node_2, accepting with caution" ⚠️
                        ↓
           Skip signature verification ⚠️
                        ↓
           Add to epoch_manager anyway ⚠️
```

## After Fix (Buffering)

```
Startup Flow:
│
├─ Node_2 starts monitoring → broadcasts report
│
└─ Node_1 receives report at POST /report
   │
   ├─ Check: peer_public_keys[node_2] exists?
   │  └─> NO
   │     └─> Buffer report in pending_reports[node_2]
   │        └─> Return {"status": "buffered"} ✅
   │
   │
   └─ Later: Auto-registration completes
      │
      ├─ GET /health → receives node_2's public key
      │
      ├─ Store: peer_public_keys[node_2] = pubkey ✅
      │
      └─> TRIGGER: await flush_pending_reports(node_2)
         │
         ├─ Pop all reports from pending_reports[node_2]
         │
         ├─ Verify each signature with pubkey
         │  │
         │  ├─ Valid? → Add to epoch_manager ✅
         │  └─ Invalid? → Reject and log ❌
         │
         └─> Log: "✅ Verified N pending reports from node_2"
```

## Three Registration Paths (All trigger flush)

```
1. AUTO-REGISTRATION (startup, line 465)
   GET /health → store pubkey → flush_pending_reports(peer_id) ✅

2. POST /peers/register (line 1338)
   Receive registration → store pubkey → flush_pending_reports(node_id) ✅

3. P2P MESSAGE HANDLER (line 1382)
   Receive peer_register message → store pubkey → flush_pending_reports(node_id) ✅
```

## Verification Flow

```
POST /report receives report
│
├─ node_address in banned_nodes?
│  └─> YES: Reject with 403 ❌
│  └─> NO: Continue
│
├─ peer_public_keys[node_address] exists?
│  │
│  ├─> NO: Buffer
│  │  └─> pending_reports[node_address].append(report)
│  │  └─> Return {"status": "buffered"} 
│  │
│  └─> YES: Verify
│     │
│     ├─> ReportVerifier.verify(report, pubkey)
│     │
│     ├─> Valid?
│     │  └─> YES: Add to epoch_manager ✅
│     │  └─> NO: Reject with "invalid signature" ❌
│     │
│     └─> Return {"status": "accepted"}
```

## Memory Management

```
pending_reports: Dict[str, deque]
│
├─ Key: node_id (string)
├─ Value: deque of report payloads (dict)
│
├─ Created: When first report from unregistered node arrives
├─ Populated: Each subsequent report from that node
├─ Flushed: When public key arrives (all reports verified)
└─ Deleted: After flush completes (queue removed from dict)

Memory: O(peers × reports_per_epoch)
        ≈ 20 nodes × 1 report = 20 reports (~50KB)
```

## Timeline Example (20-node cluster)

```
T=0s:   All nodes start
        ├─ Each node starts monitoring immediately
        └─ Auto-registration begins (async)

T=0.1s: node_1 broadcasts first report
        └─> Other nodes buffer (no pubkeys yet)

T=0.5s: node_1 completes GET /health from node_2
        ├─> peer_public_keys[node_2] = pubkey_2
        └─> flush_pending_reports(node_2)
           └─> Verify 1 buffered report ✅

T=1.0s: node_1 completes GET /health from node_3
        ├─> peer_public_keys[node_3] = pubkey_3
        └─> flush_pending_reports(node_3)
           └─> Verify 1 buffered report ✅

T=5.0s: All peers registered
        └─> All buffered reports verified ✅

T=60s:  Epoch 1 ends
        └─> Consensus runs on ALL verified reports
```

## Logs Comparison

### Before Fix (BAD):
```
INFO - Received report from node_address: node_2
WARNING - Unknown node node_2, accepting with caution ⚠️
INFO - Added peer report from node_2 to epoch_manager (unverified) ⚠️
```

### After Fix (GOOD):
```
INFO - Received report from node_address: node_2
INFO - Buffered report from unregistered node node_2 (queue size: 1) ✅
[... later, after registration ...]
INFO - Flushing 1 pending reports from node_2 ✅
INFO - ✅ Verified 1 pending reports from node_2 (rejected: 0) ✅
```
