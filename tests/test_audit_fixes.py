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


class TestF02OperatingPointFlag(unittest.TestCase):
    def test_operating_point_flag_off_parity_and_on_override(self):
        from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine

        reports = [
            {
                "node_id": f"node_{i}",
                "node_address": f"node_{i}",
                "url": "https://example.com",
                "status": "success",
                "http_status": 200,
                "response_ms": 50.0 + i,
                "response_time_ms": 50.0 + i,
                "ssl_valid": True,
                "is_reachable": True,
                "epoch_id": 1,
                "timestamp": 60.0,
            }
            for i in range(5)
        ]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DECENWATCH_USE_OPERATING_POINT", None)
            eng_default = EnhancedMLConsensusEngine("test_op_default")
            self.assertAlmostEqual(eng_default.alpha, 0.30)
            self.assertAlmostEqual(eng_default.HEALTHY_T, 0.60)
            self.assertAlmostEqual(eng_default.SUSPICIOUS_T, 0.38)
            self.assertAlmostEqual(eng_default.FAULTY_T, 0.20)
            res_default = eng_default.process_epoch_consensus(1, reports)

        with patch.dict(os.environ, {"DECENWATCH_USE_OPERATING_POINT": "false"}, clear=False):
            eng_off = EnhancedMLConsensusEngine("test_op_off")
            res_off = eng_off.process_epoch_consensus(1, reports)

        self.assertEqual(res_default["reputations"], res_off["reputations"])
        self.assertEqual(res_default["mitigation_actions"], res_off["mitigation_actions"])

        with patch.dict(os.environ, {"DECENWATCH_USE_OPERATING_POINT": "true"}, clear=False):
            eng_on = EnhancedMLConsensusEngine("test_op_on")
            self.assertAlmostEqual(eng_on.alpha, 0.10)
            self.assertAlmostEqual(eng_on.HEALTHY_T, 0.82)
            self.assertAlmostEqual(eng_on.SUSPICIOUS_T, 0.60)
            self.assertAlmostEqual(eng_on.FAULTY_T, 0.42)


class TestF07ConsensusFallbackErrorLog(unittest.IsolatedAsyncioTestCase):
    async def test_ml_exception_logs_error_on_majority_fallback(self):
        ns_dir = os.path.join(REPO_ROOT, "node_service")
        if ns_dir not in sys.path:
            sys.path.insert(0, ns_dir)
        from node_service.src.epoch_manager import EpochManager

        mock_ml = MagicMock()
        mock_ml.process_epoch_consensus.side_effect = RuntimeError("simulated ML failure")
        mock_ml.anomaly_probabilities = {}
        em = EpochManager("test_fallback_node", ml_consensus_engine=mock_ml)
        em.min_peers_for_quorum = 0

        mock_sm = MagicMock()
        mock_sm.get_node_shard.return_value = 0
        mock_sm.get_shard_leader.return_value = "test_fallback_node"
        mock_sm.get_shard_urls.return_value = ["https://example.com"]
        mock_sm.get_shard_status.return_value = {
            "shards": {"0": {"members": [{"node_id": "n1", "reputation": 0.9}]}}
        }
        em.shard_manager = mock_sm
        em.block_manager = MagicMock()
        em.block_manager.get_block_by_id.return_value = None
        em.block_manager.get_latest_block.return_value = None
        em.block_manager.mine_block.return_value = {"block_id": 51, "merkle_root": "00"}

        sample_reports = [
            {"node_address": "n1", "url": "https://example.com", "is_reachable": True, "response_ms": 50.0, "ssl_valid": True}
        ]
        em.epoch_reports[10] = sample_reports

        with self.assertLogs("node_service.src.epoch_manager", level="ERROR") as cm:
            await em.process_epoch(10)

        self.assertTrue(
            any("CONSENSUS_FALLBACK_MAJORITY_VOTE" in msg for msg in cm.output),
            f"Expected CONSENSUS_FALLBACK_MAJORITY_VOTE ERROR log, got: {cm.output}",
        )


if __name__ == "__main__":
    unittest.main()
