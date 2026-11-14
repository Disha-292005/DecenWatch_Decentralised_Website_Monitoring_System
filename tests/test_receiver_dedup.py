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

    def _create_signed_report(self, epoch_id=None, url="https://target1.example.com"):
        if epoch_id is None:
            epoch_id = int(time.time() // 60)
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
            curr = em.get_current_epoch()
            report_dict = self._create_signed_report(epoch_id=curr, url="https://api.service.org")

            # 1. First submission should succeed
            first_added = loop.run_until_complete(em.add_report(report_dict, is_own=False))
            self.assertTrue(first_added, "Initial report must be accepted")
            self.assertEqual(len(em.epoch_reports[curr]), 1, "Epoch reports list must contain exactly 1 report")

            # 2. Retried submission of exact same report must be dropped
            second_added = loop.run_until_complete(em.add_report(report_dict, is_own=False))
            self.assertFalse(second_added, "Duplicate report must be dropped (return False)")
            self.assertEqual(len(em.epoch_reports[curr]), 1, "Duplicate report must not double-count in epoch_reports")

            # 3. Different URL in same epoch should be accepted
            different_url_report = self._create_signed_report(epoch_id=curr, url="https://auth.service.org")
            diff_added = loop.run_until_complete(em.add_report(different_url_report, is_own=False))
            self.assertTrue(diff_added, "Report with different URL should be accepted")
            self.assertEqual(len(em.epoch_reports[curr]), 2, "Epoch reports should now have 2 distinct reports")

            # 4. Same URL in a different epoch (curr + 1) should be accepted
            diff_epoch_report = self._create_signed_report(epoch_id=curr + 1, url="https://api.service.org")
            diff_epoch_added = loop.run_until_complete(em.add_report(diff_epoch_report, is_own=False))
            self.assertTrue(diff_epoch_added, "Report for different epoch should be accepted")
            self.assertEqual(len(em.epoch_reports[curr + 1]), 1, "New epoch should have 1 report")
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
        curr = em.get_current_epoch()
        payload = self._create_signed_report(epoch_id=curr, url="https://payment.gateway.com")

        # First POST
        response1 = client.post("/report", json=payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(response1.status_code, 200)
        self.assertEqual(response1.json().get("status"), "accepted")
        self.assertEqual(len(em.epoch_reports[curr]), 1, "Report should be counted once")

        # Retried POST (same network message re-sent)
        response2 = client.post("/report", json=payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(response2.status_code, 200)
        self.assertEqual(response2.json().get("status"), "duplicate")
        self.assertEqual(len(em.epoch_reports[curr]), 1, "Retried POST must NOT double-count")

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
            curr = em.get_current_epoch()

            # Ingest reports within window: curr - 5, curr - 2, curr, and curr + 1
            rep_old = self._create_signed_report(epoch_id=curr - 5, url="https://old.test.org")
            rep_mid = self._create_signed_report(epoch_id=curr - 2, url="https://mid.test.org")
            rep_curr = self._create_signed_report(epoch_id=curr, url="https://curr.test.org")
            rep_next = self._create_signed_report(epoch_id=curr + 1, url="https://next.test.org")

            self.assertTrue(loop.run_until_complete(em.add_report(rep_old, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_mid, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_curr, is_own=False)))
            self.assertTrue(loop.run_until_complete(em.add_report(rep_next, is_own=False)))

            # Before pruning: all 4 epoch keys are present
            seen_epochs = {k[0] for k in em.seen_reports}
            self.assertEqual(seen_epochs, {curr - 5, curr - 2, curr, curr + 1})

            # Add legacy keys older than curr - 5 to test pruning
            em.seen_reports.add((curr - 8, self.node_id, "https://ancient.test.org", "hash_ancient"))
            em.seen_reports.add((curr - 6, self.node_id, "https://old6.test.org", "hash_old6"))

            # Clear epoch curr: triggers prune_seen_reports(curr), window is [curr - 5 .. curr + 1]
            em.clear_epoch(curr)

            # Old-epoch keys (epochs < curr - 5) must be removed
            seen_epochs_after = {k[0] for k in em.seen_reports}
            self.assertNotIn(curr - 8, seen_epochs_after, "Epoch curr - 8 keys must be pruned")
            self.assertNotIn(curr - 6, seen_epochs_after, "Epoch curr - 6 keys must be pruned")
            self.assertIn(curr - 5, seen_epochs_after, "Epoch curr - 5 keys must be retained")
            self.assertIn(curr, seen_epochs_after, "Epoch curr keys must be retained")

            # Epoch-window check: late report for pruned epoch (curr - 6) must be rejected
            late_rep = self._create_signed_report(epoch_id=curr - 6, url="https://late.test.org")
            late_result = loop.run_until_complete(em.add_report(late_rep, is_own=False))
            self.assertFalse(late_result, "Late report for pruned epoch must be rejected by epoch-window check")

            # Report claiming future epoch beyond curr + 1 (curr + 2) must be rejected
            future_rep = self._create_signed_report(epoch_id=curr + 2, url="https://future.test.org")
            future_result = loop.run_until_complete(em.add_report(future_rep, is_own=False))
            self.assertFalse(future_result, "Future report beyond current + 1 must be rejected")

            # Report within active window (curr) must be accepted
            in_window_rep = self._create_signed_report(epoch_id=curr, url="https://valid-window.test.org")
            valid_result = loop.run_until_complete(em.add_report(in_window_rep, is_own=False))
            self.assertTrue(valid_result, "Report within epoch window must be accepted")

            # Test cap: add 105,000 synthetic entries to seen_reports and prune
            for i in range(105000):
                em.seen_reports.add((curr, f"node_{i}", f"https://target_{i}.com", f"hash_{i}"))
            self.assertGreater(len(em.seen_reports), 100000)

            em.prune_seen_reports(curr)
            self.assertEqual(len(em.seen_reports), 100000, "seen_reports must be capped at 100,000 entries")
        finally:
            loop.close()

    def test_huge_epoch_rejection_safety(self):
        """
        Verify that a validly signed report claiming a huge epoch:
        1. Is rejected by add_report.
        2. Does not change current_epoch.
        3. Does not prune existing entries in seen_reports or epoch_reports.
        4. Honest reports at the current epoch are still accepted afterwards.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            em = EpochManager("test_huge_epoch_receiver")
            curr = em.get_current_epoch()

            # 1. Accept initial honest report for current epoch
            honest1 = self._create_signed_report(epoch_id=curr, url="https://honest1.example.com")
            added1 = loop.run_until_complete(em.add_report(honest1, is_own=False))
            self.assertTrue(added1, "Initial honest report should be accepted")
            self.assertEqual(len(em.epoch_reports[curr]), 1)
            honest1_key = em.get_dedup_key(honest1)
            self.assertIn(honest1_key, em.seen_reports)

            # 2. Submit validly signed report claiming a huge epoch (e.g. curr + 999999)
            huge_epoch = curr + 999999
            huge_rep = self._create_signed_report(epoch_id=huge_epoch, url="https://malicious-future.com")
            added_huge = loop.run_until_complete(em.add_report(huge_rep, is_own=False))
            self.assertFalse(added_huge, "Report claiming huge epoch must be rejected")

            # Verify current_epoch did NOT change
            self.assertEqual(em.get_current_epoch(), curr)
            self.assertEqual(em.current_epoch, curr)

            # Verify seen_reports and epoch_reports were NOT pruned
            self.assertIn(honest1_key, em.seen_reports, "Honest report key must not be pruned")
            self.assertEqual(len(em.epoch_reports[curr]), 1, "Honest epoch reports must not be pruned")

            # 3. Honest report at current epoch is still accepted afterwards
            honest2 = self._create_signed_report(epoch_id=curr, url="https://honest2.example.com")
            added2 = loop.run_until_complete(em.add_report(honest2, is_own=False))
            self.assertTrue(added2, "Subsequent honest report must still be accepted")
            self.assertEqual(len(em.epoch_reports[curr]), 2)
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
        curr = em.get_current_epoch()

        # 1. Forged report: tamper with signature
        forged_payload = self._create_signed_report(epoch_id=curr, url="https://forged.gateway.com")
        forged_payload["signature"] = "00" * 64  # Invalid signature
        forged_key = em.get_dedup_key(forged_payload)

        resp_forged = client.post("/report", json=forged_payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp_forged.status_code, 200)
        self.assertEqual(resp_forged.json().get("status"), "rejected")
        self.assertIn("invalid signature", resp_forged.json().get("reason", ""))
        self.assertNotIn(forged_key, em.seen_reports, "Forged report key must never be added to seen_reports")

        # 2. Valid report: should verify and be accepted
        valid_payload = self._create_signed_report(epoch_id=curr, url="https://forged.gateway.com")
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

    def test_early_dedup_and_add_report_key_parity(self):
        """
        Verify that early dedup (main.py) and add_report produce identical keys
        for the same report across diverse variations, specifically including
        payloads missing epoch_id or having epoch_id=None.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            em = EpochManager("test_parity_receiver")
            main_module.epoch_manager = em
            main_module.peer_public_keys[self.node_id] = self.pubkey_hex
            main_module.banned_nodes = set()
            client = TestClient(main_module.app)

            curr = em.get_current_epoch()

            # Case 1: Standard signed payload with explicit epoch_id
            payload_std = self._create_signed_report(epoch_id=curr, url="https://parity1.example.com")
            main_key_std = em.get_dedup_key(payload_std)
            self.assertEqual(main_key_std[0], curr)
            added_std = loop.run_until_complete(em.add_report(payload_std, is_own=False))
            self.assertTrue(added_std)
            self.assertIn(main_key_std, em.seen_reports)

            # Case 2: Payload with epoch_id completely missing -> rejected (400)
            payload_no_epoch = self._create_signed_report(epoch_id=curr, url="https://parity2.example.com")
            del payload_no_epoch["epoch_id"]
            early_key_no_epoch = em.get_dedup_key(payload_no_epoch)
            self.assertIsNone(early_key_no_epoch, "Missing epoch_id must return None for dedup key")

            added_no_epoch = loop.run_until_complete(em.add_report(payload_no_epoch, is_own=False))
            self.assertFalse(added_no_epoch, "add_report must reject report with missing epoch_id")

            with self.assertRaises(ValueError):
                ReportVerifier.from_dict(payload_no_epoch)

            # Case 3: Payload with epoch_id explicitly set to None -> rejected (400)
            payload_none_epoch = self._create_signed_report(epoch_id=curr, url="https://parity3.example.com")
            payload_none_epoch["epoch_id"] = None
            early_key_none = em.get_dedup_key(payload_none_epoch)
            self.assertIsNone(early_key_none, "None epoch_id must return None for dedup key")

            added_none = loop.run_until_complete(em.add_report(payload_none_epoch, is_own=False))
            self.assertFalse(added_none, "add_report must reject report with None epoch_id")

            with self.assertRaises(ValueError):
                ReportVerifier.from_dict(payload_none_epoch)

            # Case 4: End-to-end via FastAPI client when epoch_id is missing/None from payload -> 400
            resp_missing = client.post("/report", json=payload_no_epoch, headers={"X-Node-ID": self.node_id})
            self.assertEqual(resp_missing.status_code, 400, "Missing epoch_id must be rejected with 400")

            resp_none = client.post("/report", json=payload_none_epoch, headers={"X-Node-ID": self.node_id})
            self.assertEqual(resp_none.status_code, 400, "None epoch_id must be rejected with 400")

            # Case 5: End-to-end valid report succeeds and duplicate drops
            payload_valid = self._create_signed_report(epoch_id=curr, url="https://parity-e2e.example.com")
            valid_key = em.get_dedup_key(payload_valid)
            resp1 = client.post("/report", json=payload_valid, headers={"X-Node-ID": self.node_id})
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.json().get("status"), "accepted")
            self.assertIn(valid_key, em.seen_reports)

            with patch.object(ReportVerifier, "verify", side_effect=AssertionError("verify() should NOT be called")):
                resp2 = client.post("/report", json=payload_valid, headers={"X-Node-ID": self.node_id})
                self.assertEqual(resp2.status_code, 200)
                self.assertEqual(resp2.json().get("status"), "duplicate")
                self.assertEqual(resp2.json().get("message"), "duplicate report dropped")
        finally:
            loop.close()




if __name__ == "__main__":
    unittest.main()
