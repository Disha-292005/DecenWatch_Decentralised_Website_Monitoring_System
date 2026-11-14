import sys, os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from collections import defaultdict
from rl.attacks_v2 import ScenarioSpec, generate_scenario_v2, TARGET_URLS
from rl.eval_detector_v3 import generate_wide_latency_scenario

class CleanFeatureExtractorV3:
    def __init__(self, history_window: int = 50):
        self.history_window = history_window
        self.node_url_latencies = defaultdict(lambda: defaultdict(list))
        self.node_failure_history = defaultdict(list)
        self.node_agreement_history = defaultdict(list)
        self.node_url_agreements = defaultdict(lambda: defaultdict(list))
        self.node_verdict_history = defaultdict(list)

    def extract_epoch_features(self, reports):
        reports_by_url = defaultdict(list)
        reports_by_node = defaultdict(list)
        for r in reports:
            nid = r.get("node_id") or r.get("node_address", "unknown")
            reports_by_node[nid].append(r)
            url = r.get("url")
            if url:
                reports_by_url[url].append(r)

        majority_verdicts = {}
        peer_median_by_url = {}
        for url, u_reps in reports_by_url.items():
            votes = [1 if r.get("is_reachable", True) else 0 for r in u_reps]
            majority_verdicts[url] = (np.mean(votes) >= 0.5) if votes else True
            valid_lats = [float(r.get("response_ms", r.get("response_time_ms", -1.0))) for r in u_reps if r.get("is_reachable", True) and float(r.get("response_ms", r.get("response_time_ms", -1.0))) > 0]
            peer_median_by_url[url] = float(np.median(valid_lats)) if valid_lats else 65.0

        epoch_feats = {}
        for nid, n_reports in reports_by_node.items():
            self_ratios = []
            peer_url_ratios = []

            for r in n_reports:
                raw_lat = r.get("response_ms", r.get("response_time_ms", -1.0))
                lat = float(raw_lat) if raw_lat is not None else -1.0
                url = r.get("url")
                is_reachable = r.get("is_reachable")
                if is_reachable is None:
                    is_reachable = (r.get("status") != "error")
                status_code = int(r.get("status_code", r.get("http_status", 0)) or 0)
                is_failure = (not is_reachable or status_code == 0 or lat < 0)

                if lat > 0 and url:
                    hist = self.node_url_latencies[nid][url]
                    med_self_url = float(np.median(hist)) if len(hist) >= 3 else lat
                    self_ratios.append(lat / (med_self_url + 1e-6))
                    hist.append(lat)
                    if len(hist) > self.history_window:
                        hist.pop(0)

                    med_peer_url = peer_median_by_url.get(url, 65.0)
                    peer_url_ratios.append(lat / (med_peer_url + 1e-6))

                self.node_failure_history[nid].append(1 if is_failure else 0)
                if len(self.node_failure_history[nid]) > self.history_window:
                    self.node_failure_history[nid].pop(0)

                agreed = (is_reachable == majority_verdicts[url]) if (url and url in majority_verdicts) else True
                self.node_agreement_history[nid].append(1 if agreed else 0)
                if len(self.node_agreement_history[nid]) > self.history_window:
                    self.node_agreement_history[nid].pop(0)

                if url:
                    self.node_url_agreements[nid][url].append(1 if agreed else 0)
                    if len(self.node_url_agreements[nid][url]) > self.history_window:
                        self.node_url_agreements[nid][url].pop(0)

                self.node_verdict_history[nid].append(1 if is_reachable else 0)
                if len(self.node_verdict_history[nid]) > self.history_window:
                    self.node_verdict_history[nid].pop(0)

            # Features
            feats = {}
            feats["rel_node_latency"] = float(np.mean(self_ratios)) if self_ratios else 1.0
            feats["rel_node_latency_std"] = float(np.std(self_ratios)) if len(self_ratios) > 1 else 0.0
            feats["rel_node_latency_p95"] = float(np.percentile(self_ratios, 95)) if self_ratios else 1.0
            feats["rel_node_latency_max"] = float(np.max(self_ratios)) if self_ratios else 1.0
            feats["rel_node_sudden_change"] = abs(feats["rel_node_latency"] - 1.0)

            mean_peer_ratio = float(np.mean(peer_url_ratios)) if peer_url_ratios else 1.0
            feats["rel_peer_latency"] = mean_peer_ratio
            if peer_url_ratios and mean_peer_ratio > 0:
                normalized_peer_ratios = [r / mean_peer_ratio for r in peer_url_ratios]
                feats["rel_peer_latency_max"] = float(np.max(normalized_peer_ratios))
                feats["rel_peer_latency_std"] = float(np.std(normalized_peer_ratios))
            else:
                feats["rel_peer_latency_max"] = 1.0
                feats["rel_peer_latency_std"] = 0.0

            fails = self.node_failure_history[nid]
            feats["failure_rate"] = float(np.mean(fails)) if fails else 0.0
            agrs = self.node_agreement_history[nid]
            feats["peer_agreement_rate"] = float(np.mean(agrs)) if agrs else 1.0

            url_dis = [1.0 - float(np.mean(ag_list)) for ag_list in self.node_url_agreements[nid].values() if ag_list]
            feats["max_url_disagreement"] = float(np.max(url_dis)) if url_dis else 0.0

            verds = self.node_verdict_history[nid]
            feats["verdict_flip_frequency"] = float(np.mean(np.diff(verds) != 0)) if len(verds) >= 2 else 0.0

            epoch_feats[nid] = feats
        return epoch_feats

# Test on seed 2012 node_8
spec = ScenarioSpec(N=20, epochs=10, attack_type='honest_only', malicious_ratio=0.0, flaky_ratio=0.15, seed=2012)
reps, labs = generate_scenario_v2(spec)
ext = CleanFeatureExtractorV3(50)
for ep in range(1, 10):
    f = ext.extract_epoch_features(reps[ep])
    print(f'Epoch {ep} node_8:', {k: round(v, 4) for k, v in f['node_8'].items()})

