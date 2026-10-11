# Ablation Flag Specification

This document defines the configuration flags and environment variables implemented to support controlled ablation experiments for the decentralized website monitoring and blockchain consensus framework.

All switches default to enabled (`0` or unset), ensuring 100% backward compatibility and identical behavior with the pre-revision codebase (verified by `tests/test_default_unchanged.py`).

---

## 1. Component Ablation Flags

| Config ID | Name | Environment Variable | Disabled Behavior | Neutral Replacement Logic | Default Value |
|---|---|---|---|---|---|
| **A0** | **Full** | `ABLATION_CONFIG=A0` | Reference system. All components active. | None (standard execution). | Enabled (`0`) |
| **A1** | **NoSharding** | `ABLATION_NO_SHARDING=1` or `ABLATION_CONFIG=A1` | Sharding disabled. Single shard contains all nodes and all monitored websites. | `shard_count = 1`; all nodes assigned to shard 0; leader election unchanged within the single shard. | Enabled (`0`) |
| **A2** | **NoRepAssign** | `ABLATION_NO_REP_ASSIGN=1` or `ABLATION_CONFIG=A2` | Reputation-ranked interleaved round-robin assignment disabled. | Shard count unchanged ($k$); nodes assigned to shards via seeded uniform random permutation (`ABLATION_SEED`). | Enabled (`0`) |
| **A3** | **NoRepLeader** | `ABLATION_NO_REP_LEADER=1` or `ABLATION_CONFIG=A3` | Reputation-weighted leader election disabled. | Leader chosen uniformly at random among shard members using deterministic seeded RNG (`ABLATION_SEED`). | Enabled (`0`) |
| **A4** | **NoML** | `ABLATION_NO_ML=1` or `ABLATION_CONFIG=A4` | Machine learning malicious-probability scoring removed. | Malicious probability fixed at constant 0.0 for all nodes ($P(\text{honest}) = 1.0$), resulting in neutral maximum reputation. | Enabled (`0`) |
| **A5** | **NoMitigation** | `ABLATION_NO_MITIGATION=1` or `ABLATION_CONFIG=A5` | Mitigation policies (quarantine, slashing, threshold exclusion) disabled. | All nodes bypass penalty thresholds and remain in `PRIMARY` tier / `ALLOW` action. Reputations are still computed and used for assignment and leader election. | Enabled (`0`) |
| **A6** | **NoEWMA** | `ABLATION_NO_EWMA=1` or `ABLATION_CONFIG=A6` | Exponentially Weighted Moving Average reputation smoothing disabled. | Smoothing factor $\alpha = 1.0$; raw epoch score is adopted immediately without memory of historical reputation. | Enabled (`0`) |
| **A7** | **NoAdaptive** | `ABLATION_CONFIG=A7` | Dynamic difficulty adjustment / runtime threshold adaptation disabled. | **NOT IMPLEMENTED**: Code discovery established that no dynamic consensus difficulty or threshold adaptation exists in the proposed architecture (`C-DYN: NOT IMPLEMENTED`). Configuration marked `NOT RUNNABLE`. | N/A |
| **A8** | **BareBaseline** | `ABLATION_CONFIG=A8` | All enhancement mechanisms disabled simultaneously. | Single shard ($k=1$), random leader selection, ML scoring bypassed ($P(\text{honest})=1.0$), mitigation bypassed (`ALLOW`), $\alpha=1.0$, simple majority consensus. | Enabled (`0`) |

---

## 2. Cumulative Ladder Configurations

The cumulative ladder measures the incremental impact of adding components sequentially from the bare baseline to the full system. Because component effects exhibit non-linear interactions, ladder increments are order-dependent and reported separately from leave-one-out ablations:

- **L0 (Bare Baseline)**: Equivalent to `A8` (Single shard, uniform random leader, no ML, no mitigation, $\alpha = 1.0$).
- **L1 (Sharding Only)**: `L0` + Sharding ($k$ shards, seeded random node assignment, seeded random leader election).
- **L2 (Reputation & ML Guidance)**: `L1` + ML scoring + EWMA smoothing ($\alpha = 0.3$) + reputation-ranked interleaved round-robin assignment + reputation-weighted leader election.
- **L3 (Full System)**: `L2` + Mitigation policies (quarantine, slashing, threshold exclusion). Equals `A0`.

---

## 3. Implementation Locations

- **Sharding & Assignment**: `node_service/src/shard_manager.py` (lines 103–115, 131–135, 151–163).
- **Consensus & Mitigation**: `node_service/src/ml_consensus_engine.py` (lines 530–535, 550–558, 650–656, 768–774).
- **Regression Verification**: `tests/test_default_unchanged.py` confirms that leaving all environment variables unset reproduces the exact pre-ablation baseline results across all nodes, reputations, and decisions on seed 42.
