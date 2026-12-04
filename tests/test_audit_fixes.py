"""Unit tests for audit-fixes (F-04, F-02, F-07)."""

import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class TestF04EpochPrune(unittest.TestCase):
    def test_prune_peer_reports_uses_epoch_manager_duration_10(self):
        from node_service.main import prune_peer_reports
        from node_service.src.epoch_manager import EpochManager

        em = EpochManager("test_prune_node")
        em.epoch_duration = 10
        cur_ep = em.get_current_epoch()
        # Verify epoch_duration=10 matches int(time.time() // 10), not // 5
        expected_ep = int(time.time() // 10)
        self.assertIn(cur_ep, (expected_ep, expected_ep + 1))

        reports = [
            {"epoch_id": cur_ep - 2, "url": "https://old.com"},
            {"epoch_id": cur_ep - 1, "url": "https://prev.com"},
            {"epoch_id": cur_ep, "url": "https://curr.com"},
        ]
        pruned = prune_peer_reports(reports, em)
        kept_epochs = [r["epoch_id"] for r in pruned]
        self.assertEqual(kept_epochs, [cur_ep - 1, cur_ep])


class TestF01FlakyMaliciousCount(unittest.TestCase):
    def test_flaky_wide_latency_has_zero_malicious(self):
        from rl.attacks_v2 import ScenarioSpec
        from rl.eval_detector_v3 import generate_wide_latency_scenario

        spec = ScenarioSpec(
            N=20, epochs=5, malicious_ratio=0.20, flaky_ratio=0.15,
            attack_type="flaky", seed=2000
        )
        _, labels = generate_wide_latency_scenario(spec, 20.0, 200.0)
        mal_nodes = [nid for nid, lb in labels.items() if lb["is_malicious"]]
        self.assertEqual(len(mal_nodes), 0)


if __name__ == "__main__":
    unittest.main()
