#!/usr/bin/env python3
"""
tests/test_canonical_report_format.py
--------------------------------------
Unit tests verifying canonical report synchronization:
1. For each attack type and flaky honest mode, response_ms == response_time_ms for non-failures,
   and response_ms == -1.0 and response_time_ms == -1.0 for failures.
2. Line 905 fix verification: extract_features_from_report reuses is_reachable derived at line 877
   without forcing agreement to 1.0 when is_reachable is omitted.
"""

import sys
import os
import unittest
import numpy as np

# Ensure root and node_service are on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "node_service")))

from src.ml_consensus_engine import MLConsensusEngine
from scripts.exp_e1_attack_matrix import AttackReportGenerator, TARGET_URLS


class TestCanonicalReportFormat(unittest.TestCase):

    def test_e1_generator_canonical_synchronization(self):
        """Verify for every attack type that failures have response_ms == -1.0 and non-failures have response_ms == response_time_ms."""
        attack_types = [
            ("blatant", "down"),
            ("blatant", "latency"),
            ("blatant", "ssl"),
            ("blatant", "mixed"),
            ("delayed_sleeper", "mixed"),
            ("faulty", "n/a"),
            ("suspicious", "n/a"),
            ("subtle", "n/a")
        ]

        # Test each attack type across multiple epochs
        for atk, lie in attack_types:
            gen = AttackReportGenerator(atk, lie_type=lie, seed=42)
            for epoch in range(1, 16):
                for url in TARGET_URLS:
                    rep, lie_applied = gen.generate_report("node_test", is_malicious=True, url=url, epoch=epoch)
                    self.assertIn("is_reachable", rep, f"Missing is_reachable in {atk}-{lie}")
                    self.assertIn("response_ms", rep, f"Missing response_ms in {atk}-{lie}")
                    self.assertIn("response_time_ms", rep, f"Missing response_time_ms in {atk}-{lie}")
                    self.assertIn("status_code", rep, f"Missing status_code in {atk}-{lie}")

                    if not rep["is_reachable"]:
                        # Failure case
                        self.assertEqual(rep["response_ms"], -1.0, f"Failure response_ms != -1.0 in {atk}-{lie} (epoch {epoch})")
                        self.assertEqual(rep["response_time_ms"], -1.0, f"Failure response_time_ms != -1.0 in {atk}-{lie} (epoch {epoch})")
                        self.assertEqual(rep["status"], "error")
                    else:
                        # Non-failure case
                        self.assertEqual(rep["response_ms"], rep["response_time_ms"], f"Non-failure response_ms != response_time_ms in {atk}-{lie}")
                        self.assertGreater(rep["response_ms"], 0.0, f"Non-failure response_ms <= 0 in {atk}-{lie}")
                        self.assertEqual(rep["status"], "success")

    def test_flaky_honest_canonical_synchronization(self):
        """Verify flaky honest dropouts have response_ms == -1.0, response_time_ms == -1.0, and non-dropouts have positive latency."""
        for dropout in [0.0, 0.15, 0.25]:
            gen = AttackReportGenerator("blatant", flaky_dropout=dropout, seed=42)
            dropouts_seen = 0
            for epoch in range(1, 16):
                for url in TARGET_URLS:
                    rep, lie_applied = gen.generate_report("honest_node", is_malicious=False, url=url, epoch=epoch)
                    if not rep["is_reachable"]:
                        dropouts_seen += 1
                        self.assertEqual(rep["response_ms"], -1.0)
                        self.assertEqual(rep["response_time_ms"], -1.0)
                        self.assertEqual(rep["status"], "error")
                        self.assertEqual(rep["status_code"], 500)
                    else:
                        self.assertEqual(rep["response_ms"], rep["response_time_ms"])
                        self.assertGreater(rep["response_ms"], 0.0)
                        self.assertEqual(rep["status"], "success")
                        self.assertEqual(rep["status_code"], 200)

            if dropout > 0.0:
                self.assertGreater(dropouts_seen, 0, f"Expected dropouts for dropout={dropout}")

    def test_line_905_engine_agreement_consistency(self):
        """Verify line 905 removal: extract_features_from_report uses is_reachable derived from status != 'error'."""
        engine = MLConsensusEngine("test_leader")
        majority_verdicts = {"https://auth.io": True}  # Consensus says UP

        # Report without explicit is_reachable key, but status='error'
        rep_error_legacy = {
            "node_id": "mal_node",
            "url": "https://auth.io",
            "status": "error",
            "http_status": 0,
            "response_time_ms": -1.0
        }

        # Extract features
        feat = engine.extract_features_from_report(rep_error_legacy, majority_verdicts=majority_verdicts)

        # Before fix, line 905 did report.get('is_reachable', True), making peer_agreement_rate = 1.0.
        # With fix, line 877 derives is_reachable = (status != 'error') -> False.
        # Since consensus is UP (True) and node is DOWN (False), agreed must be False -> agreement_rate = 0.0.
        self.assertEqual(feat["peer_agreement_rate"], 0.0, "Agreement rate should be 0.0 when reporting error against majority UP")
        self.assertEqual(feat["failure_rate"], 1.0, "Failure rate should be 1.0 for error report")


if __name__ == "__main__":
    unittest.main()

