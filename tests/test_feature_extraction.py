import os
import sys
import unittest
import numpy as np
from unittest.mock import MagicMock

# Add node_service and parent directory to sys.path for proper importing
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service')))

from node_service.src.ml_consensus_engine import MLConsensusEngine

class TestFeatureExtraction(unittest.TestCase):
    def setUp(self):
        self.node_id = "test_node"
        
        # Paths to clean up
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'node_service'))
        self.history_file = os.path.join(self.base_dir, f"runtime_history_{self.node_id}.json")
        self.state_file = os.path.join(self.base_dir, f"reputation_state_{self.node_id}.json")
        
        # Perform initial cleanup if files from old runs exist
        self._cleanup()
        
        # Initialize engine
        self.engine = MLConsensusEngine(self.node_id)

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        for path in [self.history_file, self.state_file]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def test_samples_less_than_20_skips_ml(self):
        """Test 1: When samples < 20, ML inference is skipped, returning reputation 1.0"""
        url = "https://example.com"
        
        # Feed 19 samples
        for i in range(19):
            result = {
                'url': url,
                'response_ms': 150.0,
                'status_code': 200,
                'is_reachable': True
            }
            processed_res = self.engine.process_monitoring_result(result)
            
            # For all samples < 20, ml_processed should be False and score should be 1.0
            self.assertFalse(processed_res['ml_processed'])
            self.assertEqual(processed_res['ml_prediction'], 'unknown')
            self.assertEqual(processed_res['ml_score'], 1.0)
            
        # Verify deque length is 19
        self.assertEqual(len(self.engine.monitoring_history['latencies']), 19)

    def test_samples_reaches_20_triggers_ml(self):
        """Test 2: When samples reach 20, ML inference is triggered"""
        url = "https://example.com"
        
        # Feed 19 samples first
        for i in range(19):
            result = {
                'url': url,
                'response_ms': 150.0 + (i % 5),  # introduce slight variation
                'status_code': 200,
                'is_reachable': True
            }
            self.engine.process_monitoring_result(result)
            
        # Feed the 20th sample
        result = {
            'url': url,
            'response_ms': 155.0,
            'status_code': 200,
            'is_reachable': True
        }
        
        # Mock evaluate_node to track calls
        original_evaluate_node = self.engine.evaluate_node
        self.engine.evaluate_node = MagicMock(side_effect=original_evaluate_node)
        
        processed_res = self.engine.process_monitoring_result(result)
        
        # ML inference should run
        self.assertTrue(processed_res['ml_processed'])
        self.assertIn(processed_res['ml_prediction'], ['honest', 'malicious'])
        self.engine.evaluate_node.assert_called_once()

    def test_feature_names_and_ordering(self):
        """Test 3: Feature vector exact names and ordering match RIPE Atlas training dataset"""
        url = "https://example.com"
        
        # Feed 20 samples to trigger ML
        for i in range(20):
            result = {
                'url': url,
                'response_ms': 100.0 + i * 5,  # 100 to 195 ms
                'status_code': 200,
                'is_reachable': True
            }
            self.engine.process_monitoring_result(result)
            
        # Intercept evaluate_node to check features
        mock_evaluate = MagicMock(return_value=(0.95, MagicMock(action='ALLOW')))
        self.engine.evaluate_node = mock_evaluate
        
        # Feed 21st sample to trigger evaluation again
        result = {
            'url': url,
            'response_ms': 200.0,
            'status_code': 200,
            'is_reachable': True
        }
        self.engine.process_monitoring_result(result)
        
        # Verify the features passed to evaluate_node
        mock_evaluate.assert_called_once()
        called_node_id, features_passed = mock_evaluate.call_args[0]
        
        self.assertEqual(called_node_id, self.node_id)
        
        # Expected features and order
        expected_features = [
            'avg_latency',
            'latency_var',
            'std_latency',
            'skewness',
            'kurtosis',
            'p95_latency',
            'max_latency',
            'failure_rate'
        ]
        
        # Verify key names and exact ordering
        actual_keys = list(features_passed.keys())
        self.assertEqual(actual_keys, expected_features)
        
        # Verify features are in MILLISECONDS - the unit the trained artifacts
        # (rf_backbone scaler mean avg_latency=45.15) and the docs are defined in.
        # Latencies were generated around 100-200ms -> avg stays ~152.5 ms.
        self.assertAlmostEqual(features_passed['avg_latency'], 152.5, delta=50.0)
        self.assertAlmostEqual(features_passed['max_latency'], 200.0, delta=50.0)
        self.assertEqual(features_passed['failure_rate'], 0.0)

    def test_deque_max_length_never_exceeds_50(self):
        """Test 4: Sliding window deque size never exceeds 50 entries"""
        url = "https://example.com"
        
        # Feed 60 samples
        for i in range(60):
            result = {
                'url': url,
                'response_ms': 120.0,
                'status_code': 200,
                'is_reachable': True
            }
            self.engine.process_monitoring_result(result)
            
        # Verify both deques are capped at 50
        self.assertEqual(len(self.engine.monitoring_history['latencies']), 50)
        self.assertEqual(len(self.engine.monitoring_history['successes']), 50)

if __name__ == '__main__':
    unittest.main()
