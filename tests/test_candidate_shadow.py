"""
Unit tests for Candidate A in SHADOW mode.
Verifies:
1. Candidate A model_14feat.joblib classes and P(honest) column index = 1 assertion.
2. Candidate A is loaded alongside shipped pipeline in EnhancedMLConsensusEngine.
3. Both shipped scores and Candidate A shadow scores are computed and logged per epoch.
4. Candidate A scores do NOT affect consensus decisions or mitigation policies (pure shadow mode).
"""

import os
import sys
import unittest
import json
import joblib
import pickle
import numpy as np

# Ensure paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine


class TestCandidateShadowMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'candidate'))
        cls.model_path = os.path.join(cls.models_dir, 'model_14feat.joblib')
        cls.calibrator_path = os.path.join(cls.models_dir, 'calibrator_14feat.joblib')
        cls.features_path = os.path.join(cls.models_dir, 'features.json')
        cls.eval_data_path = os.path.join(cls.models_dir, 'eval_data.pkl')

    @classmethod
    def tearDownClass(cls):
        for pattern in ["reputation_state_test_consensus_shadow.json", "reputation_state_test_shadow_leader.json", "reputation_state_test_calc_node.json"]:
            p = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service', pattern))
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    def test_p_honest_column_index_assertion(self):
        """
        Verify and assert that Candidate A classifier has classes_ == [0, 1],
        where index 1 is P(honest) and index 0 is P(malicious).
        Assert that using index 1 yields correct honest calibration (>0.8),
        while index 0 would yield false quarantine (<0.2).
        """
        model = joblib.load(self.model_path)
        calibrator = joblib.load(self.calibrator_path)

        # Assert class labels
        self.assertEqual(list(model.classes_), [0, 1], "Candidate A classes must be [0, 1]")

        with open(self.eval_data_path, 'rb') as f:
            df = pickle.load(f)
        with open(self.features_path, 'r') as f:
            cols = json.load(f)['features_14']

        # Extract genuine honest and malicious validation samples
        honest_df = df[df['role'] == 'honest']
        mal_df = df[df['is_malicious'] == True]

        X_hon = honest_df[cols].values.astype(float)
        X_mal = mal_df[cols].values.astype(float)

        probs_hon = model.predict_proba(X_hon)
        probs_mal = model.predict_proba(X_mal)

        # Index 1 = P(honest)
        p_honest_for_honest = probs_hon[:, 1]
        p_honest_for_mal = probs_mal[:, 1]

        # Index 0 = P(malicious)
        p_mal_for_honest = probs_hon[:, 0]

        # ASSERTION: P(honest) index 1 correctly separates honest from malicious
        mean_p_hon = np.mean(p_honest_for_honest)
        mean_p_mal = np.mean(p_honest_for_mal)
        self.assertGreater(mean_p_hon, 0.90, f"Mean P(honest) for honest nodes should be > 0.90, got {mean_p_hon:.4f}")
        self.assertLess(mean_p_mal, 0.50, f"Mean P(honest) for malicious nodes should be < 0.50, got {mean_p_mal:.4f}")

        # ASSERTION: Calibrator applied to index 1 yields high reputation for honest nodes
        cal_hon_scores = calibrator.predict(p_honest_for_honest)
        cal_mal_scores = calibrator.predict(p_honest_for_mal)
        self.assertGreater(np.mean(cal_hon_scores), 0.90, "Calibrated score for honest nodes must be > 0.90")
        self.assertLess(np.mean(cal_mal_scores), 0.50, "Calibrated score for malicious nodes must be < 0.50")

        # ASSERTION OF FIX: Index 0 would produce catastrophic failure (honest nodes getting ~0.0)
        cal_inverted = calibrator.predict(p_mal_for_honest)
        self.assertLess(np.mean(cal_inverted), 0.10, "Using column 0 inverts honest scores to near 0 (the bug)")

    def test_candidate_loaded_alongside_shipped_pipeline(self):
        """Verify EnhancedMLConsensusEngine loads candidate model in shadow mode alongside shipped models."""
        engine = EnhancedMLConsensusEngine("test_shadow_leader")

        # Shipped pipeline checks
        self.assertTrue(engine.models_loaded, "Shipped models must be loaded")
        self.assertIsNotNone(engine.rf_model, "Shipped RF model must be loaded")
        self.assertIsNotNone(engine.iso_model, "Shipped ISO model must be loaded")
        self.assertIsNotNone(engine.meta_model, "Shipped meta-learner must be loaded")

        # Candidate A shadow checks
        self.assertTrue(engine.candidate_loaded, "Candidate A must be loaded in shadow mode")
        self.assertIsNotNone(engine.candidate_model, "Candidate A model must be loaded")
        self.assertIsNotNone(engine.candidate_calibrator, "Candidate A calibrator must be loaded")
        self.assertEqual(len(engine.candidate_features), 14, "Candidate A must use 14 features")

    def test_single_node_candidate_score_calculation(self):
        """Verify calculate_candidate_score uses index 1 and produces calibrated scores."""
        engine = EnhancedMLConsensusEngine("test_calc_node")
        with open(self.eval_data_path, 'rb') as f:
            df = pickle.load(f)
        with open(self.features_path, 'r') as f:
            cols = json.load(f)['features_14']

        honest_sample = df[df['role'] == 'honest'].iloc[0][cols].to_dict()
        p_hon, score = engine.calculate_candidate_score(honest_sample)

        self.assertGreater(p_hon, 0.85, f"Expected p_honest > 0.85, got {p_hon}")
        self.assertGreater(score, 0.85, f"Expected calibrated score > 0.85, got {score}")

    def test_shadow_scores_logged_and_not_used_for_decisions(self):
        """
        Verify that process_epoch_consensus computes both scores,
        logs SHADOW_EVAL, populates shadow_candidate_scores,
        and uses ONLY shipped scores for decisions/mitigations.
        """
        engine = EnhancedMLConsensusEngine("test_consensus_shadow")

        # Create reports for 2 nodes: node_honest and node_flaky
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

        # Run epoch consensus
        results = engine.process_epoch_consensus(epoch_id=100, reports=reports)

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


if __name__ == "__main__":
    unittest.main()
