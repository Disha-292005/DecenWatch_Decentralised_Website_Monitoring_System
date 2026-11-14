"""
rl_gossip/sim.py

Round-based gossip protocol simulator calibrated to DecenWatch peer communication
and consensus quorum specifications.

Calibrated against:
- `node_service/src/peer_client.py`:
  * Default fanout: PeerConfig.FANOUT = 3 (line 52, 403)
  * Trust-biased peer selection: lines 408-416 (active peers sorted by trust descending)
  * Broadcast report full-mesh fallback: line 474 (selected_urls = list(peer_urls))
  * Message propagation & TTL: lines 578-593 (TTL decremented, forwarded to FANOUT peers)
  * Default TTL: 2 (line 386)
  * Retries & backoff: lines 53-54, 351-379 (MAX_RETRIES=3, backoff 0.5s * 2^attempt)
  * Timeouts: MESSAGE_TIMEOUT=2.0s, REPORT_TIMEOUT=5.0s (lines 46-47)
  * Per-link latency: 5-30 ms (measured in cluster benchmarks)
- `node_service/src/epoch_manager.py`:
  * Quorum threshold: 2/3 (>= 0.67) required for consensus (lines 90, 875-876)
  * Consensus timeout / deadline D: 2.0s = 2000 ms (line 91, 774-778)
  * Epoch duration: 60s (line 87)
  * Report ingestion & verification: lines 461-533

Throughput target: > 1,000 epochs/second for N=20.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import time


@dataclass(frozen=True)
class GossipScenarioSpec:
    """Scenario configuration for a gossip epoch."""
    N: int = 20                                 # Network size (10, 20, 50, 100)
    W: int = 10                                 # Reports per node per epoch (default 10 URLs)
    loss_p: float = 0.05                        # Per-message drop probability in {0.0, 0.05, 0.20}
    churn: float = 0.10                         # Fraction of nodes offline (0.0 - 0.30)
    byzantine: float = 0.10                     # Fraction of online nodes that are Byzantine (0.0 - 0.30)
    eclipse: bool = False                       # Whether trust-biased peer selection is eclipsed
    deadline: float = 2000.0                    # Delivery deadline D in ms (consensus_timeout in epoch_manager.py:91)
    seed: int = 42                              # Random seed for determinism


@dataclass(frozen=True)
class GossipMetrics:
    """Evaluation metrics for a simulated gossip epoch."""
    quorum_success: float                       # Fraction of honest active nodes with >= 67% reports before D
    mean_delivery: float                        # Mean fraction of expected reports delivered to honest active nodes
    p95_delivery: float                         # 5th percentile (conservative lower bound) delivery fraction
    total_messages: int                         # Total message transmissions attempted
    p95_latency_ms: float                       # 95th percentile completion time among delivered reports
    eclipse_honest_delivery: float              # Fraction of honest reports delivered to other honest nodes


class GossipSimulator:
    """
    High-performance round-based gossip simulator.
    Vectorized with pure NumPy to achieve > 1,000 epochs/sec for N=20.
    """

    def __init__(self, spec: GossipScenarioSpec):
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)

    def reset_seed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def run_epoch(
        self,
        strategy: str = "log_n",
        k: Optional[int] = None,
        ttl: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> GossipMetrics:
        """
        Simulate one epoch of gossip dissemination.

        Strategies:
        - 'full_mesh': Each node sends directly to all other online nodes (k = N-1, TTL = 1)
        - 'log_n': Push gossip with k = ceil(log2 N) + 1, TTL = ceil(log2 N) + 1
        - 'sqrt_n': Push gossip with k = ceil(sqrt(N)), TTL = ceil(log2 N) + 1
        - 'push_pull': Push gossip (k=3) followed by pull phase for missing reports
        - 'trust_top3': Top-3 highest trust peers (k=3, TTL=2) from peer_client.py:408-416
        - 'custom': Custom (k, ttl) for oracle grid sweeps
        """
        rng = self.rng if seed is None else np.random.default_rng(seed)
        N = self.spec.N
        W = self.spec.W
        deadline = self.spec.deadline
        loss_p = self.spec.loss_p

        # 1. Determine online / offline nodes (Churn)
        if self.spec.churn > 0.0:
            is_online = rng.random(N) >= self.spec.churn
            if not is_online.any():
                is_online[rng.integers(0, N)] = True
        else:
            is_online = np.ones(N, dtype=bool)

        online_indices = np.where(is_online)[0]
        n_online = len(online_indices)

        # 2. Determine Byzantine nodes
        is_byzantine = np.zeros(N, dtype=bool)
        if self.spec.byzantine > 0.0 and n_online > 1:
            n_byz = int(np.floor(self.spec.byzantine * n_online))
            if n_byz > 0:
                byz_idx = rng.choice(online_indices, size=n_byz, replace=False)
                is_byzantine[byz_idx] = True

        is_honest = is_online & (~is_byzantine)
        honest_indices = np.where(is_honest)[0]
        n_honest = len(honest_indices)

        # 3. Strategy Fanout and TTL derivation
        log2_n = int(np.ceil(np.log2(max(2, N))))
        if strategy == "full_mesh":
            k_val = max(1, n_online - 1)
            ttl_val = 1
        elif strategy == "log_n":
            k_val = min(n_online - 1, log2_n + 1)
            ttl_val = log2_n + 1
        elif strategy == "sqrt_n":
            k_val = min(n_online - 1, int(np.ceil(np.sqrt(N))))
            ttl_val = log2_n + 1
        elif strategy == "push_pull":
            k_val = min(n_online - 1, 3)
            ttl_val = 3
        elif strategy == "trust_top3":
            # Calibrated from peer_client.py:403 (FANOUT=3) & line 386 (ttl=2)
            k_val = min(3, n_online - 1)
            ttl_val = 2
        elif strategy == "custom":
            k_val = min(n_online - 1, k if k is not None else 3)
            ttl_val = ttl if ttl is not None else (log2_n + 1)
        else:
            raise ValueError(f"Unknown strategy '{strategy}'")

        # 4. Peer Trust Matrix (used by trust_top3)
        if strategy == "trust_top3":
            trust_matrix = rng.random((N, N), dtype=np.float32)
            np.fill_diagonal(trust_matrix, -100.0)
            trust_matrix[:, ~is_online] = -100.0

            # Under eclipse attack, Byzantine colluders manipulate scores
            # such that honest nodes select Byzantine nodes as their top-3 peers
            if self.spec.eclipse and is_byzantine.any() and n_honest > 0:
                byz_idx = np.where(is_byzantine)[0]
                trust_matrix[honest_indices[:, None], byz_idx] = 100.0

        # 5. State tracking: arrival times of source reports at destination nodes
        # arr_time[v, s] is the arrival time of source s's reports at node v
        arr_time = np.full((N, N), np.inf, dtype=np.float32)
        arr_time[online_indices, online_indices] = 0.0

        frontier = np.zeros((N, N), dtype=bool)
        frontier[online_indices, online_indices] = True

        total_msgs = 0

        # 6. Push dissemination rounds
        for hop in range(ttl_val):
            if k_val <= 0:
                break

            # Honest nodes with newly arrived reports forward them
            # Byzantine nodes drop or delay forwarding past deadline (do not forward)
            has_reports = frontier.any(axis=1) & is_honest
            senders = np.where(has_reports)[0]
            n_senders = len(senders)
            if n_senders == 0:
                break

            if strategy == "full_mesh":
                targets = np.empty((n_senders, k_val), dtype=np.int32)
                for idx, s in enumerate(senders):
                    other = [j for j in online_indices if j != s]
                    targets[idx, :len(other)] = other
            elif strategy == "trust_top3":
                sub_trust = trust_matrix[senders]
                targets = np.argpartition(sub_trust, -k_val, axis=1)[:, -k_val:]
            else:
                # Fast vectorized random target selection without replacement
                R = rng.random((n_senders, N), dtype=np.float32)
                R[np.arange(n_senders), senders] = -1.0
                R[:, ~is_online] = -1.0
                targets = np.argpartition(R, -k_val, axis=1)[:, -k_val:]

            # Message accounting: each sender transmits its pending reports * W per target
            n_reps_pending = frontier[senders].sum(axis=1) * W
            total_msgs += int((n_reps_pending * k_val).sum())

            # Edge latency: Uniform(5.0, 30.0) ms per link
            lat = rng.uniform(5.0, 30.0, size=(n_senders, k_val)).astype(np.float32)
            lost = rng.random((n_senders, k_val)) < loss_p

            src = np.repeat(senders, k_val)
            dst = targets.ravel()
            lats = lat.ravel()
            valid = (~lost.ravel()) & is_online[dst]

            src = src[valid]
            dst = dst[valid]
            lats = lats[valid]

            if len(src) == 0:
                frontier.fill(False)
                break

            cand_arr = np.where(frontier[src], arr_time[src] + lats[:, None], np.inf).astype(np.float32)
            old_arr = arr_time.copy()
            np.minimum.at(arr_time, dst, cand_arr)
            frontier = (arr_time < old_arr) & is_online[:, None]

        # 7. Push-pull protocol: Pull round
        if strategy == "push_pull" and n_online > 1 and n_honest > 0:
            missing_mask = (arr_time[online_indices][:, online_indices] == np.inf) & (~np.eye(n_online, dtype=bool))
            need_pull = missing_mask.any(axis=1)
            pullers = online_indices[need_pull & (~is_byzantine[online_indices])]
            if len(pullers) > 0:
                k_pull = min(3, n_online - 1)
                R = rng.random((len(pullers), N), dtype=np.float32)
                R[np.arange(len(pullers)), pullers] = -1.0
                R[:, ~is_online] = -1.0
                pull_targets = np.argpartition(R, -k_pull, axis=1)[:, -k_pull:]

                # Message accounting for pull: request query + response per URL
                total_msgs += int(len(pullers) * k_pull * 2 * W)

                p_src = np.repeat(pullers, k_pull)
                p_tgt = pull_targets.ravel()
                lost_p = rng.random(len(p_src)) < loss_p
                # Byzantine nodes drop pull requests
                valid_p = (~lost_p) & (~is_byzantine[p_tgt]) & is_online[p_tgt]

                p_src = p_src[valid_p]
                p_tgt = p_tgt[valid_p]
                if len(p_src) > 0:
                    lat_p = rng.uniform(10.0, 50.0, size=len(p_src)).astype(np.float32)
                    cand_pull = np.where(arr_time[p_tgt] < np.inf, arr_time[p_tgt] + lat_p[:, None], np.inf).astype(np.float32)
                    np.minimum.at(arr_time, p_src, cand_pull)

        # 8. Compute metrics against deadline D
        delivered = (arr_time <= deadline) & (arr_time < np.inf)

        if n_honest > 1:
            expected = n_online - 1
            other_mask = ~np.eye(N, dtype=bool)
            honest_deliv_counts = (delivered[honest_indices][:, online_indices] & other_mask[honest_indices][:, online_indices]).sum(axis=1)
            deliv_fractions = honest_deliv_counts / max(1, expected)

            # Quorum success: fraction of honest nodes with >= 67% reports before deadline D
            quorum_success = float((deliv_fractions >= 0.67).mean())
            mean_deliv = float(deliv_fractions.mean())
            p95_deliv = float(np.percentile(deliv_fractions, 5))

            # Eclipse honest-to-honest delivery: fraction of honest reports reaching other honest nodes
            hh = delivered[np.ix_(honest_indices, honest_indices)]
            np.fill_diagonal(hh, False)
            eclipse_hh = float(hh.sum() / max(1, len(honest_indices) * (len(honest_indices) - 1)))
        elif n_honest == 1:
            quorum_success = 1.0
            mean_deliv = 1.0
            p95_deliv = 1.0
            eclipse_hh = 1.0
        else:
            quorum_success = 0.0
            mean_deliv = 0.0
            p95_deliv = 0.0
            eclipse_hh = 0.0

        valid_lats = arr_time[(arr_time <= deadline) & (arr_time > 0.0)]
        p95_lat = float(np.percentile(valid_lats, 95)) if len(valid_lats) > 0 else 0.0

        return GossipMetrics(
            quorum_success=quorum_success,
            mean_delivery=mean_deliv,
            p95_delivery=p95_deliv,
            total_messages=int(total_msgs),
            p95_latency_ms=p95_lat,
            eclipse_honest_delivery=eclipse_hh,
        )


def benchmark_simulator(n_epochs: int = 1000, N: int = 20) -> float:
    """Benchmark simulator throughput in epochs/sec."""
    spec = GossipScenarioSpec(N=N, W=10, loss_p=0.05, churn=0.10, byzantine=0.10, seed=42)
    sim = GossipSimulator(spec)
    t0 = time.perf_counter()
    for _ in range(n_epochs):
        sim.run_epoch(strategy="log_n")
    t1 = time.perf_counter()
    duration = t1 - t0
    rate = n_epochs / duration
    print(f"Benchmark: {n_epochs} epochs (N={N}) completed in {duration:.4f}s ({rate:.1f} epochs/sec)")
    return rate


if __name__ == "__main__":
    benchmark_simulator(1000, N=20)

