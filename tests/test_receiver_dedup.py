"""
Unit tests for receiver deduplication in EpochManager and /report endpoint.
Verifies that duplicate reports per (epoch, sender, url, signature hash) are dropped
and that retried POST requests do not double-count reports.
"""

import os
import sys
import unittest
from unittest.mock import patch
import asyncio
import tempfile
import shutil

# Ensure node_service is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from node_service.src.epoch_manager import EpochManager
from node_service.src.monitoring_report import MonitoringReport, NodeSigner, ReportVerifier
from fastapi.testclient import TestClient
import node_service.main as main_module


class TestReceiverDedup(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.signer = NodeSigner()
        self.node_id = "test_node_sender"
        self.pubkey_hex = self.signer.public_key_hex

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        for nid in ["test_receiver", "test_http_receiver"]:
            db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service', f'epoch_data_{nid}.db'))
            if os.path.exists(db_path):
                try:
                    os.remove(db_path)
                except Exception:
                    pass

    def _create_signed_report(self, epoch_id=1, url="https://target1.example.com"):
        report = MonitoringReport(
            url=url,
            epoch_id=epoch_id,
            response_ms=125.5,
            status_code=200,
            ssl_valid=True,
            content_hash="mock_hash_abc",
            is_reachable=True,
            node_address=self.node_id
        )
        signed = self.signer.sign_report(report)
        return ReportVerifier.to_dict(signed)

    def test_epoch_manager_add_report_dedup(self):
        """Direct test of epoch_manager.add_report dropping duplicates."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            em = EpochManager("test_receiver")
            report_dict = self._create_signed_report(epoch_id=5, url="https://api.service.org")

            # 1. First submission should succeed
            first_added = loop.run_until_complete(em.add_report(report_dict, is_own=False))
            self.assertTrue(first_added, "Initial report must be accepted")
            self.assertEqual(len(em.epoch_reports[5]), 1, "Epoch reports list must contain exactly 1 report")

            # 2. Retried submission of exact same report must be dropped
            second_added = loop.run_until_complete(em.add_report(report_dict, is_own=False))
            self.assertFalse(second_added, "Duplicate report must be dropped (return False)")
            self.assertEqual(len(em.epoch_reports[5]), 1, "Duplicate report must not double-count in epoch_reports")

            # 3. Different URL in same epoch should be accepted
            different_url_report = self._create_signed_report(epoch_id=5, url="https://auth.service.org")
            diff_added = loop.run_until_complete(em.add_report(different_url_report, is_own=False))
            self.assertTrue(diff_added, "Report with different URL should be accepted")
            self.assertEqual(len(em.epoch_reports[5]), 2, "Epoch reports should now have 2 distinct reports")

            # 4. Same URL in a different epoch should be accepted
            diff_epoch_report = self._create_signed_report(epoch_id=6, url="https://api.service.org")
            diff_epoch_added = loop.run_until_complete(em.add_report(diff_epoch_report, is_own=False))
            self.assertTrue(diff_epoch_added, "Report for different epoch should be accepted")
            self.assertEqual(len(em.epoch_reports[6]), 1, "New epoch should have 1 report")
        finally:
            loop.close()

    def test_retried_http_post_does_not_double_count(self):
        """Integration test: retried HTTP POST to /report does not double-count in epoch_manager."""
        # Setup mock epoch_manager on main_module
        em = EpochManager("test_http_receiver")
        main_module.epoch_manager = em
        main_module.peer_public_keys[self.node_id] = self.pubkey_hex
        main_module.banned_nodes = set()

        client = TestClient(main_module.app)
        payload = self._create_signed_report(epoch_id=42, url="https://payment.gateway.com")

        # First POST
        response1 = client.post("/report", json=payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(response1.status_code, 200)
        self.assertEqual(response1.json().get("status"), "accepted")
        self.assertEqual(len(em.epoch_reports[42]), 1, "Report should be counted once")

        # Retried POST (same network message re-sent)
        response2 = client.post("/report", json=payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(response2.status_code, 200)
        self.assertEqual(response2.json().get("status"), "duplicate")
        self.assertEqual(len(em.epoch_reports[42]), 1, "Retried POST must NOT double-count")

    def test_seen_reports_pruning_and_window_check(self):
        """
        Verify that:
        1. seen_reports prunes keys older than current_epoch - 5 when epochs are cleared/pruned.
        2. seen_reports is strictly capped at 100,000 entries.
        3. A late report for a pruned epoch is rejected by the epoch-window check.
        4. Reports within the active epoch window are accepted.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            em = EpochManager("test_prune_receiver")

            # Ingest reports across epochs 2, 4, 5, and 10
            rep_ep2 = self._create_signed_report(epoch_id=2, url="https://ep2.test.org")
            rep_ep4 = self._create_signed_report(epoch_id=4, url="https://ep4.test.org")
            rep_ep5 = self._create_signed_report(epoch_id=5, url="https://ep5.test.org")
            rep_ep10 = self._create_signed_report(epoch_id=10, url="https://ep10.test.org")

            self.assertTrue(loop.run_until_complete(em.add_report(rep_ep2, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_ep4, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_ep5, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_ep10, is_own=False)))

            # Before pruning: all 4 epoch keys are present
            seen_epochs = {k[0] for k in em.seen_reports}
            self.assertEqual(seen_epochs, {2, 4, 5, 10})

            # Clear epoch 10: triggers prune_seen_reports(10), window is [10 - 5 = 5 .. 10]
            em.clear_epoch(10)

            # Old-epoch keys (epochs 2 and 4) must be removed
            seen_epochs_after = {k[0] for k in em.seen_reports}
            self.assertNotIn(2, seen_epochs_after, "Epoch 2 keys must be pruned")
            self.assertNotIn(4, seen_epochs_after, "Epoch 4 keys must be pruned")
            self.assertIn(5, seen_epochs_after, "Epoch 5 keys must be retained")
            self.assertIn(10, seen_epochs_after, "Epoch 10 keys must be retained")

            # Epoch-window check: late report for pruned epoch 4 must be rejected
            late_rep = self._create_signed_report(epoch_id=4, url="https://late.test.org")
            late_result = loop.run_until_complete(em.add_report(late_rep, is_own=False))
            self.assertFalse(late_result, "Late report for pruned epoch 4 must be rejected by epoch-window check")
            self.assertEqual(len(em.epoch_reports.get(4, [])), 0, "Pruned epoch reports must remain empty")

            # Report within active window (epoch 8 >= 5) must be accepted
            in_window_rep = self._create_signed_report(epoch_id=8, url="https://valid-window.test.org")
            valid_result = loop.run_until_complete(em.add_report(in_window_rep, is_own=False))
            self.assertTrue(valid_result, "Report within epoch window must be accepted")
            self.assertEqual(len(em.epoch_reports.get(8, [])), 1)

            # Test cap: add 105,000 synthetic entries to seen_reports and prune
            for i in range(105000):
                em.seen_reports.add((10, f"node_{i}", f"https://target_{i}.com", f"hash_{i}"))
            self.assertGreater(len(em.seen_reports), 100000)

            em.prune_seen_reports(10)
            self.assertEqual(len(em.seen_reports), 100000, "seen_reports must be capped at 100,000 entries")
        finally:
            loop.close()

    def test_early_dedup_before_signature_verification(self):
        """
        Verify that:
        1. A forged report (invalid signature) never adds a key to seen_reports.
        2. A valid report adds a key and is accepted.
        3. A retried valid report is dropped via early dedup lookup WITHOUT calling ReportVerifier.verify.
        """
        em = EpochManager("test_early_dedup_receiver")
        main_module.epoch_manager = em
        main_module.peer_public_keys[self.node_id] = self.pubkey_hex
        main_module.banned_nodes = set()

        client = TestClient(main_module.app)

        # 1. Forged report: tamper with signature
        forged_payload = self._create_signed_report(epoch_id=45, url="https://forged.gateway.com")
        forged_payload["signature"] = "00" * 64  # Invalid signature
        forged_key = em.get_dedup_key(forged_payload)

        resp_forged = client.post("/report", json=forged_payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp_forged.status_code, 200)
        self.assertEqual(resp_forged.json().get("status"), "rejected")
        self.assertIn("invalid signature", resp_forged.json().get("reason", ""))
        self.assertNotIn(forged_key, em.seen_reports, "Forged report key must never be added to seen_reports")

        # 2. Valid report: should verify and be accepted
        valid_payload = self._create_signed_report(epoch_id=45, url="https://forged.gateway.com")
        valid_key = em.get_dedup_key(valid_payload)

        resp_valid = client.post("/report", json=valid_payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp_valid.status_code, 200)
        self.assertEqual(resp_valid.json().get("status"), "accepted")
        self.assertIn(valid_key, em.seen_reports, "Valid report key must be added to seen_reports")

        # 3. Retried valid report: should be dropped by early dedup without calling ReportVerifier.verify
        with patch.object(ReportVerifier, "verify", side_effect=AssertionError("verify() should NOT be called for duplicate")):
            resp_retry = client.post("/report", json=valid_payload, headers={"X-Node-ID": self.node_id})
            self.assertEqual(resp_retry.status_code, 200)
            self.assertEqual(resp_retry.json().get("status"), "duplicate")
            self.assertEqual(resp_retry.json().get("message"), "duplicate report dropped")




if __name__ == "__main__":
    unittest.main()
