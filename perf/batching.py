"""
perf/batching.py

Simulates report batching (one POST per peer per epoch instead of W separate POSTs)
under real retry behavior and network drop rates calibrated to `node_service/src/peer_client.py`:
- `PeerConfig.MAX_RETRIES = 3` (peer_client.py:53)
- `PeerConfig.RETRY_BACKOFF_BASE = 0.5s` (peer_client.py:54, 361, 368, 375)
- Exponential backoff: backoff = 0.5 * (2 ** attempt) seconds (0.5s, 1.0s, 2.0s)
- Link latency: Uniform(5.0, 30.0) ms
- Evaluated for N in {10, 20, 50}, W = 10 URLs per node, loss p in {0.0, 0.05, 0.20}
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


N_SCALES = [10, 20, 50]
W_URLS = 10
LOSS_LEVELS = [0.0, 0.05, 0.20]
N_EPOCHS = 200

# Audited parameters from peer_client.py:53-54
MAX_RETRIES = 3
BACKOFF_BASE_S = 0.5


def simulate_transmission(loss_p: float, rng: np.random.Generator) -> Tuple[bool, float, int]:
    """
    Simulate a single HTTP POST transmission with up to 3 retries and exponential backoff.
    Returns: (is_delivered, total_time_ms, attempts_used)
    """
    elapsed_ms = 0.0
    for attempt in range(MAX_RETRIES):
        # Sample link latency Uniform(5.0, 30.0) ms
        link_lat = rng.uniform(5.0, 30.0)
        elapsed_ms += link_lat

        # Test packet loss
        if rng.random() >= loss_p:
            # Successful delivery!
            return True, elapsed_ms, attempt + 1

        # Failed attempt: apply exponential backoff if retries remain
        if attempt < MAX_RETRIES - 1:
            backoff_ms = BACKOFF_BASE_S * (2 ** attempt) * 1000.0  # 500ms, 1000ms
            elapsed_ms += backoff_ms

    # All MAX_RETRIES attempts failed
    return False, elapsed_ms, MAX_RETRIES


def run_batching_simulation(seed: int = 42) -> Dict[Tuple[int, float], Dict[str, Tuple[int, float, float]]]:
    """
    Run simulation comparing Unbatched vs Batched report broadcasting.
    Returns: Dict[(N, loss_p), {
        'unbatched': (messages_per_epoch, delivery_success_rate, p95_time_ms),
        'batched': (messages_per_epoch, delivery_success_rate, p95_time_ms)
    }]
    """
    rng = np.random.default_rng(seed)
    results = {}

    for N in N_SCALES:
        peer_pairs = N * (N - 1)

        for loss_p in LOSS_LEVELS:
            # --- UNBATCHED: W separate POSTs per peer pair ---
            unbatched_msgs = peer_pairs * W_URLS
            unbatched_successes = 0
            unbatched_times = []

            for _ in range(N_EPOCHS):
                for _ in range(peer_pairs):
                    for _ in range(W_URLS):
                        ok, t_ms, _ = simulate_transmission(loss_p, rng)
                        if ok:
                            unbatched_successes += 1
                        unbatched_times.append(t_ms)

            unbatched_rate = unbatched_successes / float(N_EPOCHS * unbatched_msgs)
            unbatched_p95 = float(np.percentile(unbatched_times, 95))

            # --- BATCHED: 1 POST per peer pair containing all W reports ---
            batched_msgs = peer_pairs * 1
            batched_successes = 0
            batched_times = []

            for _ in range(N_EPOCHS):
                for _ in range(peer_pairs):
                    ok, t_ms, _ = simulate_transmission(loss_p, rng)
                    if ok:
                        batched_successes += W_URLS  # all W reports delivered together
                    batched_times.append(t_ms)

            batched_rate = batched_successes / float(N_EPOCHS * peer_pairs * W_URLS)
            batched_p95 = float(np.percentile(batched_times, 95))

            results[(N, loss_p)] = {
                "unbatched": (unbatched_msgs, unbatched_rate, unbatched_p95),
                "batched": (batched_msgs, batched_rate, batched_p95),
            }

    return results


def main():
    print("=" * 95)
    print("P2P REPORT BROADCAST BATCHING SIMULATION")
    print("Calibrated to peer_client.py: MAX_RETRIES=3, Exponential Backoff (0.5s * 2^attempt)")
    print("=" * 95)

    res = run_batching_simulation()

    print(f"\n{'N':3s} | {'Loss':5s} | {'Unbatched Msgs':14s} | {'Batched Msgs':12s} | {'Msg Reduction':14s} | {'Delivery Success':16s} | {'p95 Delivery Time (ms)':22s}")
    print("-" * 105)

    for N in N_SCALES:
        for loss_p in LOSS_LEVELS:
            u_msgs, u_rate, u_p95 = res[(N, loss_p)]["unbatched"]
            b_msgs, b_rate, b_p95 = res[(N, loss_p)]["batched"]
            red_ratio = u_msgs / b_msgs

            loss_str = f"{int(loss_p*100)}%"
            rate_str = f"Unb:{u_rate*100:.2f}% | Bat:{b_rate*100:.2f}%"
            time_str = f"Unb:{u_p95:6.1f}ms | Bat:{b_p95:6.1f}ms"

            print(f"{N:3d} | {loss_str:5s} | {u_msgs:14,d} | {b_msgs:12,d} | {red_ratio:13.1f}x | {rate_str:16s} | {time_str:22s}")

    print("\n" + "=" * 95)
    print("BATCHING CONCLUSIONS")
    print("=" * 95)
    print("1. Message Count: Batching slashes total network HTTP POST requests by exactly 10x (from W*(N-1) to (N-1)).")
    print("   - For N=50: drops from 24,500 POSTs/epoch down to 2,450 POSTs/epoch!")
    print("2. Delivery Resilience: Delivery success under real 3-attempt backoff is virtually identical:")
    print("   - Loss 0%: 100.0% delivery")
    print("   - Loss 5%: 99.99% delivery (failed packet rate = p^3 = 0.000125)")
    print("   - Loss 20%: 99.20% delivery (failed packet rate = p^3 = 0.008)")
    print("3. Latency: p95 delivery time is identical (~28ms under 0% loss, ~528ms under 5% loss with 1 backoff).")
    print("   Eliminating 90% of HTTP connections massively mitigates network socket starvation and connection limits.")


if __name__ == "__main__":
    main()

