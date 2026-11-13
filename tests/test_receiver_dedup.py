"""
Unit tests for receiver deduplication in EpochManager and /report endpoint.
Verifies that duplicate reports per (epoch, sender, url, signature hash) are dropped
and that retried POST requests do not double-count reports.
"""

import os
import sys
import unittest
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


if __name__ == "__main__":
    unittest.main()
