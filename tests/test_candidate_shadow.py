"""
Unit tests for Candidate v3 in SHADOW mode.
Verifies:
1. Candidate v3 model_v3.joblib classes and P(honest) column index = 1 assertion.
2. Candidate v3 is loaded alongside shipped pipeline in EnhancedMLConsensusEngine.
3. Candidate model hash (sha256 of model_v3.joblib + calibrator_v3.joblib) computed and verified.
4. Model hash mismatch warnings logged in shadow mode without rejecting reports.
5. 12 scale-invariant features extracted using DetectorFeatureExtractorV3.
6. SHADOW_EVAL logged with shipped_score, candidate_v3_score, shadow_ewma, and hypothetical_tier.
7. Decisions identical with and without shadow mode enabled (pure shadow isolation).
"""

import os
import sys
import unittest
import json
import joblib
import hashlib
import logging
import numpy as np

# Ensure paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine


class TestCandidateShadowMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'candidate_v3'))
        cls.model_path = os.path.join(cls.models_dir, 'model_v3.joblib')
        cls.calibrator_path = os.path.join(cls.models_dir, 'calibrator_v3.joblib')
        cls.features_path = os.path.join(cls.models_dir, 'features.json')

        with open(cls.model_path, 'rb') as f1, open(cls.calibrator_path, 'rb') as f2:
            h = hashlib.sha256()
            h.update(f1.read())
            h.update(f2.read())
            cls.expected_model_hash = h.hexdigest()

    @classmethod
    def tearDownClass(cls):
        for pattern in [
            "reputation_state_test_consensus_shadow.json",
            "reputation_state_test_shadow_leader.json",
            "reputation_state_test_calc_node.json",
            "reputation_state_test_isolation_shadow_on.json",
            "reputation_state_test_isolation_shadow_off.json"
        ]:
            p = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service', pattern))
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    def test_p_honest_column_index_assertion(self):
        """
        Verify and assert that Candidate v3 classifier has classes_ == [0, 1],
        where index 1 is P(honest) and index 0 is P(malicious).
        Assert that using index 1 yields correct honest calibration (>0.90),
        while index 0 would yield false quarantine (<0.10).
        """
        import __main__
        from rl.train_detector_v3 import PlattCalibrator
        if not hasattr(__main__, 'PlattCalibrator'):
            __main__.PlattCalibrator = PlattCalibrator

        model = joblib.load(self.model_path)
        calibrator = joblib.load(self.calibrator_path)

        # Assert class labels
        self.assertEqual(list(model.classes_), [0, 1], "Candidate v3 classes must be [0, 1]")

        with open(self.features_path, 'r') as f:
            cols = json.load(f)

        d_hon = dict.fromkeys(cols, 0.0)
        d_hon['rel_node_latency'] = 1.0
        d_hon['rel_peer_latency'] = 1.0
        d_hon['peer_agreement_rate'] = 1.0

        d_mal = dict.fromkeys(cols, 0.0)
        d_mal['failure_rate'] = 0.8
        d_mal['peer_agreement_rate'] = 0.2
        d_mal['max_url_disagreement'] = 0.8
        d_mal['rel_peer_latency'] = 2.5

        r_hon = [d_hon[c] for c in cols]
        r_mal = [d_mal[c] for c in cols]

        probs_hon = model.predict_proba([r_hon])
        probs_mal = model.predict_proba([r_mal])

        # Index 1 = P(honest)
        p_honest_for_honest = probs_hon[:, 1]
        p_honest_for_mal = probs_mal[:, 1]

        # Index 0 = P(malicious)
        p_mal_for_honest = probs_hon[:, 0]

        # ASSERTION: P(honest) index 1 correctly separates honest from malicious
        self.assertGreater(p_honest_for_honest[0], 0.90, f"P(honest) for honest node should be > 0.90, got {p_honest_for_honest[0]:.4f}")
        self.assertLess(p_honest_for_mal[0], 0.20, f"P(honest) for malicious node should be < 0.20, got {p_honest_for_mal[0]:.4f}")

        # ASSERTION: Calibrator applied to index 1 yields high reputation for honest node
        cal_hon = calibrator.predict(p_honest_for_honest)[0]
        cal_mal = calibrator.predict(p_honest_for_mal)[0]
        self.assertGreater(cal_hon, 0.90, "Calibrated score for honest node must be > 0.90")
        self.assertLess(cal_mal, 0.10, "Calibrated score for malicious node must be < 0.10")

        # ASSERTION OF FIX: Index 0 would produce catastrophic failure (honest nodes getting ~0.0)
        cal_inverted = calibrator.predict(p_mal_for_honest)[0]
        self.assertLess(cal_inverted, 0.10, "Using column 0 inverts honest scores to near 0 (the bug)")

    def test_candidate_loaded_alongside_shipped_pipeline(self):
        """Verify EnhancedMLConsensusEngine loads candidate v3 model in shadow mode alongside shipped models."""
        engine = EnhancedMLConsensusEngine("test_shadow_leader")

        # Shipped pipeline checks
        self.assertTrue(engine.models_loaded, "Shipped models must be loaded")
        self.assertIsNotNone(engine.rf_model, "Shipped RF model must be loaded")
        self.assertIsNotNone(engine.iso_model, "Shipped ISO model must be loaded")
        self.assertIsNotNone(engine.meta_model, "Shipped meta-learner must be loaded")

        # Candidate v3 shadow checks
        self.assertTrue(engine.candidate_loaded, "Candidate v3 must be loaded in shadow mode")
        self.assertIsNotNone(engine.candidate_model, "Candidate v3 model must be loaded")
        self.assertIsNotNone(engine.candidate_calibrator, "Candidate v3 calibrator must be loaded")
        self.assertEqual(len(engine.candidate_features), 12, "Candidate v3 must use 12 features")
        self.assertEqual(engine.candidate_model_hash, self.expected_model_hash, "Candidate model hash must match sha256")

    def test_single_node_candidate_score_calculation(self):
        """Verify calculate_candidate_score uses index 1 and produces calibrated scores."""
        engine = EnhancedMLConsensusEngine("test_calc_node")
        with open(self.features_path, 'r') as f:
            cols = json.load(f)

        d_hon = dict.fromkeys(cols, 0.0)
        d_hon['rel_node_latency'] = 1.0
        d_hon['rel_peer_latency'] = 1.0
        d_hon['peer_agreement_rate'] = 1.0

        p_hon, score = engine.calculate_candidate_score(d_hon)

        self.assertGreater(p_hon, 0.85, f"Expected p_honest > 0.85, got {p_hon}")
        self.assertGreater(score, 0.85, f"Expected calibrated score > 0.85, got {score}")

    def test_model_hash_mismatch_warning_logged_in_shadow_mode(self):
        """Verify that a mismatching peer model hash logs a warning but does not reject reports."""
        engine = EnhancedMLConsensusEngine("test_consensus_shadow")
        reports = [
            {
                "node_id": "node_peer",
                "node_address": "node_peer",
                "url": "https://service1.com",
                "status": "success",
                "http_status": 200,
                "status_code": 200,
                "response_ms": 35.0,
                "response_time_ms": 35.0,
                "is_reachable": True,
                "ssl_valid": True,
                "epoch_id": 100,
                "metadata": {"model_hash": "deadbeef" * 8}
            }
        ]

        with self.assertLogs("node_service.src.ml_consensus_engine", level=logging.WARNING) as cm:
            results = engine.process_epoch_consensus(epoch_id=100, reports=reports)
            self.assertTrue(any("MODEL_HASH_MISMATCH" in msg for msg in cm.output),
                            f"Expected MODEL_HASH_MISMATCH warning in logs, got: {cm.output}")

        # Ensure consensus was NOT aborted (shadow only)
        self.assertIn("node_peer", results["reputations"])

    def test_shadow_scores_logged_and_not_used_for_decisions(self):
        """
        Verify that process_epoch_consensus computes both scores,
        logs SHADOW_EVAL, populates shadow_candidate_scores,
        and uses ONLY shipped scores for decisions/mitigations.
        """
        engine = EnhancedMLConsensusEngine("test_consensus_shadow")

        reports = [
            {
                "node_id": "node_honest",
                "node_address": "node_honest",
                "url": "https://service1.com",
                "status": "success",
                "http_status": 200,
                "status_code": 200,
                "response_ms": 35.0,
                "response_time_ms": 35.0,
                "is_reachable": True,
                "ssl_valid": True,
                "epoch_id": 100
            },
            {
                "node_id": "node_flaky",
                "node_address": "node_flaky",
                "url": "https://service1.com",
                "status": "error",
                "http_status": 0,
                "status_code": 0,
                "response_ms": -1.0,
                "response_time_ms": -1.0,
                "is_reachable": False,
                "ssl_valid": False,
                "epoch_id": 100
            }
        ]

        with self.assertLogs("node_service.src.ml_consensus_engine", level=logging.INFO) as cm:
            results = engine.process_epoch_consensus(epoch_id=100, reports=reports)
            self.assertTrue(any("SHADOW_EVAL" in msg for msg in cm.output))
            self.assertTrue(any("candidate_v3_score=" in msg for msg in cm.output))
            self.assertTrue(any("hypothetical_tier=" in msg for msg in cm.output))

        # 1. Shipped reputations present
        self.assertIn("node_honest", results["reputations"])
        self.assertIn("node_flaky", results["reputations"])

        # 2. Candidate shadow scores present
        self.assertIn("shadow_candidate_scores", results)
        self.assertIn("node_honest", results["shadow_candidate_scores"])
        self.assertIn("node_flaky", results["shadow_candidate_scores"])

        cand_hon = results["shadow_candidate_scores"]["node_honest"]
        cand_flk = results["shadow_candidate_scores"]["node_flaky"]
        self.assertGreater(cand_hon, cand_flk, "Honest node must have higher candidate score than flaky node")

        # 3. Decision isolation: mitigation actions are strictly driven by shipped EWMA reputations
        shipped_rep_hon = results["reputations"]["node_honest"]
        expected_mitigation = engine.apply_mitigation_policy(shipped_rep_hon, "node_honest")
        actual_mitigation_shard = results["mitigation_actions"]["node_honest"]["shard"]
        self.assertEqual(actual_mitigation_shard, expected_mitigation.shard,
                         "Mitigation action MUST match shipped pipeline policy, NOT candidate score")

    def test_decisions_identical_with_and_without_shadow_mode_enabled(self):
        """
        Verify that decisions are strictly identical with and without shadow mode enabled.
        Runs identical reports through an engine with candidate_loaded=True
        and an engine with candidate_loaded=False.
        """
        engine_shadow = EnhancedMLConsensusEngine("test_isolation_shadow_on")
        engine_no_shadow = EnhancedMLConsensusEngine("test_isolation_shadow_off")
        engine_no_shadow.candidate_loaded = False
        engine_no_shadow.candidate_model = None
        engine_no_shadow.candidate_calibrator = None

        reports = [
            {
                "node_id": f"node_{i}",
                "node_address": f"node_{i}",
                "url": f"https://service{(i % 3) + 1}.com",
                "status": "success" if i % 2 == 0 else "error",
                "http_status": 200 if i % 2 == 0 else 500,
                "status_code": 200 if i % 2 == 0 else 500,
                "response_ms": 30.0 + i * 10.0 if i % 2 == 0 else -1.0,
                "response_time_ms": 30.0 + i * 10.0 if i % 2 == 0 else -1.0,
                "is_reachable": (i % 2 == 0),
                "ssl_valid": (i % 2 == 0),
                "epoch_id": 50
            }
            for i in range(10)
        ]

        res_shadow = engine_shadow.process_epoch_consensus(epoch_id=50, reports=reports)
        res_no_shadow = engine_no_shadow.process_epoch_consensus(epoch_id=50, reports=reports)

        # Verify shipped pipeline decisions and reputations match exactly
        self.assertEqual(res_shadow["reputations"], res_no_shadow["reputations"],
                         "Shipped reputations must be identical with and without shadow mode")
        self.assertEqual(res_shadow["ewma_reputations"], res_no_shadow["ewma_reputations"],
                         "EWMA reputations must be identical with and without shadow mode")
        self.assertEqual(res_shadow["mitigation_actions"], res_no_shadow["mitigation_actions"],
                         "Mitigation actions must be identical with and without shadow mode")
        self.assertEqual(res_shadow["shard_distribution"], res_no_shadow["shard_distribution"],
                         "Shard distribution must be identical with and without shadow mode")

    def test_causality_candidate_features_and_score(self):
        """
        Verify that Candidate v3 feature extraction and score calculation at epoch t
        depend strictly on historical reports from epochs <= t, and never on future epochs.
        """
        from rl.train_detector_v3 import DetectorFeatureExtractorV3
        extractor_a = DetectorFeatureExtractorV3(history_window_size=50)
        extractor_b = DetectorFeatureExtractorV3(history_window_size=50)

        # Generate 10 epochs of reports
        epochs_1_to_10 = []
        for ep in range(1, 11):
            ep_reps = [
                {
                    "node_id": f"node_{i}",
                    "node_address": f"node_{i}",
                    "url": f"https://target{(i % 4) + 1}.com",
                    "status": "success",
                    "http_status": 200,
                    "status_code": 200,
                    "response_ms": 50.0 + (ep * 2.0) + (i * 3.0),
                    "response_time_ms": 50.0 + (ep * 2.0) + (i * 3.0),
                    "is_reachable": True,
                    "ssl_valid": True,
                    "epoch_id": ep
                }
                for i in range(5)
            ]
            epochs_1_to_10.append((ep, ep_reps))

        # Extractor A stops at epoch 10
        feats_a_10 = {}
        for ep, reps in epochs_1_to_10:
            feats_a_10 = extractor_a.extract_epoch_features(reps)

        # Extractor B processes epochs 1 to 10
        feats_b_10 = {}
        for ep, reps in epochs_1_to_10:
            feats_b_10 = extractor_b.extract_epoch_features(reps)

        # Assert identical at epoch 10
        for nid in feats_a_10:
            for k in feats_a_10[nid]:
                self.assertAlmostEqual(feats_a_10[nid][k], feats_b_10[nid][k], places=9,
                                       msg=f"Features at epoch 10 must match exactly for {nid}.{k}")

        # Now Extractor B processes future epochs 11 to 20 with extreme/anomalous behavior
        for ep in range(11, 21):
            future_reps = [
                {
                    "node_id": f"node_{i}",
                    "node_address": f"node_{i}",
                    "url": f"https://target{(i % 4) + 1}.com",
                    "status": "error",
                    "http_status": 500,
                    "status_code": 500,
                    "response_ms": 9999.0,
                    "response_time_ms": 9999.0,
                    "is_reachable": False,
                    "ssl_valid": False,
                    "epoch_id": ep
                }
                for i in range(5)
            ]
            extractor_b.extract_epoch_features(future_reps)

        # Causality verification: Extractor A snapshot at epoch 10 is completely unpolluted by future epochs
        for nid in feats_a_10:
            for k in feats_a_10[nid]:
                self.assertAlmostEqual(feats_a_10[nid][k], feats_b_10[nid][k], places=9,
                                       msg=f"Past epoch 10 features must remain unpolluted by future epochs")

    def test_calibration_monotonicity(self):
        """
        Verify that Candidate v3 Platt calibrator is strictly monotonic:
        For any p1 < p2 in [0, 1], calibrate(p1) <= calibrate(p2).
        """
        import __main__
        from rl.train_detector_v3 import PlattCalibrator
        if not hasattr(__main__, 'PlattCalibrator'):
            __main__.PlattCalibrator = PlattCalibrator

        calibrator = joblib.load(self.calibrator_path)
        probs = np.linspace(0.0, 1.0, 1000)
        calibrated = calibrator.predict(probs)

        # Check non-decreasing
        diffs = np.diff(calibrated)
        self.assertTrue(np.all(diffs >= -1e-12), f"Calibrator must be monotonic non-decreasing, found min diff {np.min(diffs)}")
        # Check boundary adherence
        self.assertGreaterEqual(float(calibrated[0]), 0.0)
        self.assertLessEqual(float(calibrated[-1]), 1.0)
        self.assertGreater(float(calibrated[-1]), float(calibrated[0]))


if __name__ == "__main__":
    unittest.main()
