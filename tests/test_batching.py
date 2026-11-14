"""
Unit and integration tests for report batching and 404 fallback.
Tests /reports/batch endpoint with mixed valid/invalid batches and deduplication,
and tests peer_client.send_reports_batch with graceful 404 fallback to /report.
"""

import os
import sys
import unittest
import asyncio
import tempfile
import shutil
from unittest.mock import patch

# Ensure paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from node_service.src.epoch_manager import EpochManager
from node_service.src.monitoring_report import MonitoringReport, NodeSigner, ReportVerifier
from node_service.src.peer_client import PeerClient
from fastapi.testclient import TestClient
import node_service.main as main_module


class TestReportBatching(unittest.TestCase):
    def setUp(self):
        self.signer = NodeSigner()
        self.node_id = "test_batch_sender"
        self.pubkey_hex = self.signer.public_key_hex
        self.node_receiver_id = "test_batch_receiver"

        # Configure main_module state
        self.em = EpochManager(self.node_receiver_id)
        main_module.epoch_manager = self.em
        main_module.peer_public_keys[self.node_id] = self.pubkey_hex
        main_module.banned_nodes = set()
        self.client = TestClient(main_module.app)

    def tearDown(self):
        db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service', f'epoch_data_{self.node_receiver_id}.db'))
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except Exception:
                pass

    def _create_signed_report(self, epoch_id=None, url="https://valid.target.com"):
        if epoch_id is None:
            epoch_id = int(time.time() // 60)
        report = MonitoringReport(
            url=url,
            epoch_id=epoch_id,
            response_ms=85.0,
            status_code=200,
            ssl_valid=True,
            content_hash="hash_valid_123",
            is_reachable=True,
            node_address=self.node_id
        )
        signed = self.signer.sign_report(report)
        return ReportVerifier.to_dict(signed)

    def test_mixed_valid_invalid_batch(self):
        """Test /reports/batch with a mixed batch containing valid and invalid reports."""
        epoch_id = self.em.get_current_epoch()

        # Report 1: valid signed report
        rep1 = self._create_signed_report(epoch_id=epoch_id, url="https://service-a.com")

        # Report 2: invalid signature (tampered signature hex)
        rep2 = self._create_signed_report(epoch_id=epoch_id, url="https://service-b.com")
        rep2["signature"] = "00" * 64  # invalid signature

        # Report 3: valid signed report
        rep3 = self._create_signed_report(epoch_id=epoch_id, url="https://service-c.com")

        batch_payload = {"reports": [rep1, rep2, rep3]}

        response = self.client.post("/reports/batch", json=batch_payload, headers={"X-Node-ID": self.node_id})
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["accepted"], 2)
        self.assertEqual(data["rejected"], 1)
        self.assertEqual(data["duplicates"], 0)

        # Verify individual results
        self.assertEqual(data["results"][0]["status"], "accepted")
        self.assertEqual(data["results"][1]["status"], "rejected")
        self.assertIn("signature", data["results"][1]["reason"].lower())
        self.assertEqual(data["results"][2]["status"], "accepted")

        # Verify epoch_manager has exactly 2 accepted reports
        stored = self.em.epoch_reports[epoch_id]
        self.assertEqual(len(stored), 2)
        stored_urls = {r["url"] for r in stored}
        self.assertIn("https://service-a.com", stored_urls)
        self.assertIn("https://service-c.com", stored_urls)
        self.assertNotIn("https://service-b.com", stored_urls)

    def test_batch_deduplication(self):
        """Test that retrying reports in a batch correctly identifies duplicates and does not double count."""
        epoch_id = self.em.get_current_epoch()
        rep1 = self._create_signed_report(epoch_id=epoch_id, url="https://service-dedup.com")
        rep2 = self._create_signed_report(epoch_id=epoch_id, url="https://service-new.com")

        # Batch 1: contains rep1
        resp1 = self.client.post("/reports/batch", json=[rep1], headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp1.status_code, 200)
        self.assertEqual(resp1.json()["accepted"], 1)
        self.assertEqual(len(self.em.epoch_reports[epoch_id]), 1)

        # Batch 2: contains rep1 (duplicate) and rep2 (new)
        resp2 = self.client.post("/reports/batch", json=[rep1, rep2], headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp2.status_code, 200)
        self.assertEqual(resp2.json()["accepted"], 1)
        self.assertEqual(resp2.json()["duplicates"], 1)

        # Total in epoch_manager must be exactly 2
        self.assertEqual(len(self.em.epoch_reports[epoch_id]), 2)

    def test_batch_size_limit_413(self):
        """Test that batches exceeding MAX_BATCH_SIZE (100) are rejected with HTTP 413."""
        # Create a batch of 101 reports
        rep = self._create_signed_report(epoch_id=self.em.get_current_epoch(), url="https://service-limit.com")
        oversized_batch = [rep] * 101

        resp = self.client.post("/reports/batch", json=oversized_batch, headers={"X-Node-ID": self.node_id})
        self.assertEqual(resp.status_code, 413, "Batch exceeding 100 items must return 413")
        self.assertIn("exceeds maximum limit", resp.json().get("detail", ""))

    def test_request_body_size_limit_413(self):
        """Test that requests exceeding 1 MB body size are rejected with HTTP 413."""
        # Create a payload exceeding 1 MB (1024 * 1024 + 100 bytes)
        large_padding = " " * (1024 * 1024 + 100)
        oversized_payload = f'{{"reports": [], "padding": "{large_padding}"}}'.encode('utf-8')

        resp = self.client.post(
            "/reports/batch",
            content=oversized_payload,
            headers={"X-Node-ID": self.node_id, "Content-Type": "application/json"}
        )
        self.assertEqual(resp.status_code, 413, "Payload exceeding 1 MB must return 413")
        self.assertIn("exceeds maximum limit", resp.json().get("detail", ""))

    def test_chunked_oversize_body_returns_413(self):
        """Test that chunked streaming payload exceeding 1 MB without Content-Length returns 413."""
        def chunk_generator():
            chunk = b" " * 65536
            for _ in range(17):  # 17 * 64 KB = 1,114,112 bytes > 1,048,576
                yield chunk

        resp = self.client.post(
            "/reports/batch",
            content=chunk_generator(),
            headers={"X-Node-ID": self.node_id, "Content-Type": "application/json"}
        )
        self.assertEqual(resp.status_code, 413, "Chunked streaming payload exceeding 1 MB must return 413")
        self.assertIn("exceeds maximum limit", resp.json().get("detail", ""))

    def test_malformed_json_returns_400(self):
        """Test that malformed JSON in /reports/batch returns 400."""
        resp = self.client.post(
            "/reports/batch",
            content=b"{malformed_json: true, unterminated",
            headers={"X-Node-ID": self.node_id, "Content-Type": "application/json"}
        )
        self.assertEqual(resp.status_code, 400, "Malformed JSON must return 400")
        self.assertIn("Malformed JSON", resp.json().get("detail", ""))

    def test_peer_client_sender_fallback_on_404(self):
        """Test that peer_client.send_reports_batch falls back to /report when peer returns 404."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            client = PeerClient("test_sender_client", 8000)
            rep1 = self._create_signed_report(epoch_id=self.em.get_current_epoch(), url="https://fb-1.com")
            rep2 = self._create_signed_report(epoch_id=self.em.get_current_epoch(), url="https://fb-2.com")

            calls = []
            class MockResponse:
                def __init__(self, status):
                    self.status = status
                async def __aenter__(self):
                    return self
                async def __aexit__(self, *args):
                    pass

            def mock_post(url, **kwargs):
                calls.append(url)
                if "/reports/batch" in url:
                    return MockResponse(404)
                return MockResponse(200)

            with patch('aiohttp.ClientSession.post', side_effect=mock_post):
                success = loop.run_until_complete(client.send_reports_batch("http://legacy-peer:8001", [rep1, rep2]))
                self.assertTrue(success, "send_reports_batch must succeed via fallback")
                self.assertIn("http://legacy-peer:8001/reports/batch", calls)
                self.assertEqual(calls.count("http://legacy-peer:8001/report"), 2)
        finally:
            loop.close()

    def test_legacy_peer_404_caching_and_ttl_expiry(self):
        """
        Test that:
        1. _send_individual_fallback exists on PeerClient.
        2. First broadcast to legacy peer gets 404, falls back to /report, and caches the 404 timestamp.
        3. Second broadcast to the legacy peer skips /reports/batch directly while TTL is active.
        4. After TTL expires (10 minutes), the peer retries /reports/batch.
        """
        import time as _time
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            client = PeerClient("test_caching_client", 8000)
            self.assertTrue(hasattr(client, "_send_individual_fallback"), "PeerClient must define _send_individual_fallback")
            self.assertTrue(callable(getattr(client, "_send_individual_fallback")))

            peer_url = "http://legacy-peer:8001"
            rep = self._create_signed_report(epoch_id=self.em.get_current_epoch(), url="https://ttl-test.com")

            calls = []
            class MockResponse:
                def __init__(self, status):
                    self.status = status
                async def __aenter__(self):
                    return self
                async def __aexit__(self, *args):
                    pass

            def mock_post(url, **kwargs):
                calls.append(url)
                if "/reports/batch" in url:
                    return MockResponse(404)
                return MockResponse(200)

            with patch('aiohttp.ClientSession.post', side_effect=mock_post):
                # 1. First broadcast: attempts /reports/batch (gets 404), caches, falls back to /report
                res1 = loop.run_until_complete(client.broadcast_reports_batch([rep], [peer_url]))
                self.assertTrue(res1.get(peer_url))
                self.assertEqual(calls.count(f"{peer_url}/reports/batch"), 1)
                self.assertEqual(calls.count(f"{peer_url}/report"), 1)
                self.assertIn(peer_url, client.legacy_batch_peers)

                # 2. Second broadcast within TTL: must skip /reports/batch entirely
                res2 = loop.run_until_complete(client.broadcast_reports_batch([rep], [peer_url]))
                self.assertTrue(res2.get(peer_url))
                # Batch count must still be 1 (skipped /reports/batch!)
                self.assertEqual(calls.count(f"{peer_url}/reports/batch"), 1, "Second broadcast must skip /reports/batch")
                self.assertEqual(calls.count(f"{peer_url}/report"), 2, "Second broadcast must call /report via fallback")

                # 3. Simulate TTL expiry: age the cached timestamp by 601 seconds (> 10 min TTL)
                client.legacy_batch_peers[peer_url] = _time.time() - 601.0

                # 3. Third broadcast: TTL expired, so it must retry /reports/batch
                res3 = loop.run_until_complete(client.broadcast_reports_batch([rep], [peer_url]))
                self.assertTrue(res3.get(peer_url))
                self.assertEqual(calls.count(f"{peer_url}/reports/batch"), 2, "Third broadcast after TTL must retry /reports/batch")
                self.assertEqual(calls.count(f"{peer_url}/report"), 3)
        finally:
            loop.close()

    def test_individual_fallback_continues_on_middle_failure(self):
        """
        Test that _send_individual_fallback:
        1. Enforces per-request timeout.
        2. Wraps each report in try/except and continues on failure (does not abort subsequent reports).
        3. Returns overall success (False if any report failed, True if all succeeded).
        """
        import aiohttp
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            client = PeerClient("test_fallback_resilience", 8000)
            peer_url = "http://test-peer:8001"
            curr = self.em.get_current_epoch()
            rep1 = self._create_signed_report(epoch_id=curr, url="https://service-1.com")
            rep2 = self._create_signed_report(epoch_id=curr, url="https://service-2-failing.com")
            rep3 = self._create_signed_report(epoch_id=curr, url="https://service-3.com")

            attempted_urls = []
            timeout_passed = []

            class MockResponse:
                def __init__(self, status):
                    self.status = status
                async def __aenter__(self):
                    return self
                async def __aexit__(self, *args):
                    pass

            def mock_post(url, **kwargs):
                payload = kwargs.get("json", {})
                target_url = payload.get("url")
                attempted_urls.append(target_url)
                if "timeout" in kwargs and isinstance(kwargs["timeout"], aiohttp.ClientTimeout):
                    timeout_passed.append(kwargs["timeout"].total)
                if target_url == "https://service-2-failing.com":
                    raise aiohttp.ClientConnectionError("Connection aborted")
                return MockResponse(200)

            async def run_test():
                async with aiohttp.ClientSession() as session:
                    with patch.object(session, 'post', side_effect=mock_post):
                        result = await client._send_individual_fallback(
                            session,
                            peer_url,
                            [rep1, rep2, rep3],
                            {"X-Node-ID": client.node_id}
                        )
                        return result

            success = loop.run_until_complete(run_test())

            # Verify that rep3 was attempted despite rep2 failing
            self.assertEqual(
                attempted_urls,
                ["https://service-1.com", "https://service-2-failing.com", "https://service-3.com"],
                "All reports must be attempted in sequence even if a middle report fails"
            )
            # Verify overall success is False because rep2 failed
            self.assertFalse(success, "Overall success must be False when one report fails")
            # Verify per-request timeout was provided for each call
            self.assertEqual(len(timeout_passed), 3, "Per-request timeout must be passed for each report")
            self.assertEqual(timeout_passed[0], 5.0, "Timeout must match PeerConfig.REPORT_TIMEOUT (5.0s)")

            # Also verify all-success case returns True
            attempted_urls.clear()
            timeout_passed.clear()

            def mock_post_all_success(url, **kwargs):
                payload = kwargs.get("json", {})
                attempted_urls.append(payload.get("url"))
                return MockResponse(200)

            async def run_success_test():
                async with aiohttp.ClientSession() as session:
                    with patch.object(session, 'post', side_effect=mock_post_all_success):
                        return await client._send_individual_fallback(
                            session,
                            peer_url,
                            [rep1, rep3],
                            {"X-Node-ID": client.node_id}
                        )

            all_ok = loop.run_until_complete(run_success_test())
            self.assertTrue(all_ok, "Overall success must be True when all reports succeed")
            self.assertEqual(len(attempted_urls), 2)
        finally:
            loop.close()


if __name__ == "__main__":
    unittest.main()
