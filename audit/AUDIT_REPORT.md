# DecenWatch Forensic Technical Audit Report

- **Branch**: `main` (read-only audit; zero files modified outside `audit/`)
- **Python Environment**: `.\venv\Scripts\python.exe` (`sklearn 1.9.0`, `numpy 2.4.6`, `joblib 1.5.3`, `torch 2.15.0+cpu`)
- **Primary Audit Artifacts**: [`audit/audit_data.json`](./audit_data.json), [`audit/unittest_full.log`](./unittest_full.log)

---

## Findings Register (Ranked by Severity)

### HIGH Severity

- **ID**: `F-01` | **Area**: Data & Split Integrity / Detector Evaluation (`B.1`, `A.4`)
  - **Evidence**: [`rl/eval_detector_v3.py:84-86`](../rl/eval_detector_v3.py#L84-L86), [`rl/eval_detector_v4.py:85-101`](../rl/eval_detector_v4.py#L85-L101), [`audit/audit_data.json`](./audit_data.json)
  - **Details**: `generate_wide_latency_scenario()` sets `n_mal = 0` only when `spec.attack_type == "honest_only"`, omitting `"flaky"`. When invoked with `attack_type="flaky"` and `malicious_ratio=0.20`, 4 nodes are labeled `role="flaky", is_malicious=True`, yielding `roc_auc = 0.3932` on `flaky` and dragging pooled v3 ROC-AUC down from `0.9922` to `0.9055`.
  - **Why It Hurts Reliability**: Any caller using `ScenarioSpec(attack_type="flaky")` without explicitly overriding `malicious_ratio=0.0` silently corrupts ground-truth labels.
  - **Minimal Suggested Fix**: Add `if spec.attack_type in ("honest_only", "flaky"): n_mal = 0` in `generate_wide_latency_scenario()` and `generate_wide_latency_scenario_v4()`.

- **ID**: `F-02` | **Area**: Runtime Config Mismatch (`E.2`, `F.1`)
  - **Evidence**: [`configs/operating_point.json:2-9`](../configs/operating_point.json#L2-L9), [`node_service/src/ml_consensus_engine.py:164-166`](../node_service/src/ml_consensus_engine.py#L164-L166), [`node_service/src/ml_consensus_engine.py:1316-1325`](../node_service/src/ml_consensus_engine.py#L1316-L1325)
  - **Details**: `configs/operating_point.json` specifies `alpha=0.10, T_S=0.60, offset=+0.22` (`T_H=0.82, T_F=0.42`), but `ml_consensus_engine.py` hardcodes `HEALTHY_T=0.60, SUSPICIOUS_T=0.38, FAULTY_T=0.20, alpha=0.30`, and Candidate v3 shadow EWMA hardcodes `0.30` and `0.60 / 0.20`. `configs/operating_point.json` is never loaded by `node_service/`.
  - **Why It Hurts Reliability**: The production/shadow cluster runs different thresholds and EWMA smoothing than the operating point documented as the "production setting".
  - **Minimal Suggested Fix**: Load `configs/operating_point.json` (or explicit env vars) when `DECENWATCH_ACT_ON_CANDIDATE` is enabled, keeping default shipped thresholds untouched when off.

- **ID**: `F-03` | **Area**: Blockchain Shard-Epoch ID Collision (`E.6`)
  - **Evidence**: [`node_service/src/epoch_manager.py:1130`](../node_service/src/epoch_manager.py#L1130), [`node_service/src/shard_manager.py:59`](../node_service/src/shard_manager.py#L59)
  - **Details**: `unique_epoch_id = epoch_id * 10 + my_shard_id` assumes fewer than 10 shards. With `TARGET_SHARD_SIZE = 5`, at $N = 50$ nodes ($K = 10$ shards), shard 10 of `epoch_id` collides with shard 0 of `epoch_id + 1`, triggering on-chain `epochDecisionsSubmitted` rejection. Also, `ProofOfReputation.sol` has no multi-epoch `elapsedEpochs` batching (batching is OFF).
  - **Why It Hurts Reliability**: Blocks legitimate shard leaders from committing decisions at $N \ge 50$.
  - **Minimal Suggested Fix**: Use `epoch_id * 1000 + my_shard_id` (or `keccak256` key) for `unique_epoch_id`.

- **ID**: `F-04` | **Area**: Hardcoded Epoch Divisor Mismatch (`E.4`)
  - **Evidence**: [`node_service/main.py:561`](../node_service/main.py#L561), [`node_service/src/epoch_manager.py:375-385`](../node_service/src/epoch_manager.py#L375-L385)
  - **Details**: `node_service/main.py:561` hardcodes `current_epoch_id = int(time.time() // 5)` for report filtering, whereas `epoch_manager.get_current_epoch()` uses `self.epoch_duration` (default `60s`, or `10s` in `start_manual.ps1`).
  - **Why It Hurts Reliability**: Drops or misaligns reports whenever `epoch_duration != 5`.
  - **Minimal Suggested Fix**: Replace `// 5` in `node_service/main.py:561` with `epoch_manager.get_current_epoch()`.

- **ID**: `F-05` | **Area**: Generator Family Overlap & Small Detector Fit Set (`A.1`, `A.3`, `C.1`)
  - **Evidence**: [`rl/train_detector_v3.py:397-402`](../rl/train_detector_v3.py#L397-L402), [`models/candidate_v3/metadata.json`](../models/candidate_v3/metadata.json), [`rl/attacks_v2.py`](../rl/attacks_v2.py)
  - **Details**: Candidate v3 was fit on only 14 seeds (`1000..1013`) and Platt-calibrated on 6 seeds (`1014..1019`) from `ExtendedAttackReportGeneratorV2`. All HELDOUT evaluations (`2000..2039` / `2000..2199`) use the exact same synthetic generator family (`collusion` and `onoff` attack types held out, but same noise/latency distributions).
  - **Why It Hurts Reliability**: Reported AUCs (`0.950–1.000`) measure generalization across re-seeded synthetic attacks, not out-of-distribution real internet telemetry.
  - **Minimal Suggested Fix**: Clearly label all detector AUCs as synthetic-generator results and validate against collected live-network traces.

- **ID**: `F-06` | **Area**: Document-to-Data Contradictions & Single-Run Claims (`F.1`, `F.2`, `F.3`)
  - **Evidence**: [`deliverables/benchmarks.md:73-77`](../deliverables/benchmarks.md#L73-L77), [`perf/final/REPORT.md:30-41`](../perf/final/REPORT.md#L30-L41), [`rl/results/RESULTS.md:143`](../rl/results/RESULTS.md#L143), [`rl/results/graphs/generate_graphs.py:65-66`](../rl/results/graphs/generate_graphs.py#L65-L66)
  - **Details**:
    - `benchmarks.md:77` cites `0.00%` honest FQ, `1.67%` worst honest flag rate, `97.33%` collusion quarantine, and `0.9999` AUC from a single 60-epoch demo (`demo_output.txt`), conflicting with `candidate_v3_eval_results.json` (`93.33%` collusion, `0.9947` AUC) and `operating_point.json` (`41.35%` pooled containment).
    - `rl/results/RESULTS.md:143` refers to `"14-feature Random Forest detector"` for `w4_results.json`, whereas Candidate v3 uses 12 features and shipped RF uses 8.
    - `generate_graphs.py:65-66` hardcodes `shipped_auc = [1.000, 0.500, 0.500, 0.500, 0.500, 0.500]` instead of reading a serialized JSON.
    - Absolutist wording (`"Immune to memory exhaustion"`, `"proves"`, `"Production-safe parity"`) overstates bounded-window tests.
  - **Why It Hurts Reliability**: Misleads paper readers and operators about expected real-world catch rates and proof scope.
  - **Minimal Suggested Fix**: Apply the wording replacements in Section G and generate `fig03` shipped bars from serialized evaluation output.

### MEDIUM Severity

- **ID**: `F-07` | **Area**: Silent Fallback & Unenforced Model Hash Mismatch (`E.2`, `E.3`)
  - **Evidence**: [`node_service/src/epoch_manager.py:586, 926-928`](../node_service/src/epoch_manager.py#L926-L928), [`node_service/src/ml_consensus_engine.py:573-575, 1274`](../node_service/src/ml_consensus_engine.py#L1274)
  - **Details**: Consensus exceptions silently fall back to `simple_majority_vote()`; Candidate v3 load failures silently set `candidate_loaded = False`; `MODEL_HASH_MISMATCH` only logs a warning without rejecting or isolating mismatched peers.
  - **Why It Hurts Reliability**: Heterogeneous model versions or corrupted artifacts silently degrade ML consensus back to flat majority voting.
  - **Minimal Suggested Fix**: Emit an explicit health metric/alert on ML fallback and optionally gate active cutover on `model_hash` quorum.

- **ID**: `F-08` | **Area**: Test Suite Coverage Gaps (`E.1`)
  - **Evidence**: [`audit/unittest_full.log`](./unittest_full.log) (`Ran 43 tests in 22.813s. OK`)
  - **Details**: The 43 unit tests thoroughly cover batching, deduplication, epoch-freeze, feature extraction, and candidate shadow parity/causality, but do **not** test live `epoch_manager` sharded consensus end-to-end, `blockchain_client` EVM transactions, `peer_client` network gossip, `website_monitor` HTTP/DNS/SSL probing, or `dashboard/src/app.py` rendering.
  - **Why It Hurts Reliability**: Regressions in live networking, EVM settlement, or Streamlit UI are only caught manually.
  - **Minimal Suggested Fix**: Add `TestClient`/mocked integration tests for `epoch_manager` consensus, `blockchain_client` revert handling, and Streamlit `AppTest` with mocked `/health` + `/shadow/status`.

- **ID**: `F-09` | **Area**: RL Training Instability, Collapse & Reward Deviations (`C.2`, `C.3`)
  - **Evidence**: [`rl_v4/DEVIATIONS.md`](../rl_v4/DEVIATIONS.md), [`rl_v4/artifacts/val_checkpoint_selection.json`](../rl_v4/artifacts/val_checkpoint_selection.json), [`audit/audit_data.json`](./audit_data.json), [`rl_probe_v2/artifacts/evaluation_results.json`](../rl_probe_v2/artifacts/evaluation_results.json)
  - **Details**: In `rl_v4`, `8/10` PPO discrete seeds collapsed (`>90%` one profile), `ppo_continuous` entropy expanded (`3.67 -> 4.32–4.76`), VAL-selected checkpoints spanned `50,176` to `499,712` steps (pure checkpoint noise), and the reward omitted tier churn and delay penalties from the spec. In `rl_probe_v2`, `10/10` PPO seeds collapsed under a small `36`-episode/seed budget.
  - **Why It Hurts Reliability**: Leaves open whether longer training or exact spec rewards could alter probing results (though `rl_v4` already ran 500k steps/seed across 10 seeds).
  - **Minimal Suggested Fix**: Keep RL disabled (`NO-GO`); if revisiting `rl_probe_v2`, run $\ge 500$ episodes/seed with entropy regularization.

- **ID**: `F-10` | **Area**: Unboundedness Misinterpretation in Soak Test (`E.5`, `F.2`)
  - **Evidence**: [`perf/final/run_perf_suite.py:451-501`](../perf/final/run_perf_suite.py#L451-L501), [`perf/final/soak_test.json`](../perf/final/soak_test.json)
  - **Details**: The 300-epoch soak test ran in-process (`184.74 MB` → `193.41 MB`, `+8.66 MB`, `29.57 KB/epoch` steady growth), not 25 minutes of live wall-clock cluster traffic, and shows linear growth rather than asymptotic boundedness.
  - **Why It Hurts Reliability**: Long-running production nodes could still accumulate memory over multi-day runs.
  - **Minimal Suggested Fix**: Bound all per-node history dicts/lists and report soak results strictly as "300 in-process epochs, no crash, `29.57 KB/epoch` growth".

### LOW Severity

- **ID**: `F-11` | **Area**: Dashboard Staleness & Local Hardhat File Drift (`E.6`, `E.9`)
  - **Evidence**: [`dashboard/src/app.py:556`](../dashboard/src/app.py#L556), `blockchain/deployment.json`
  - **Details**: `dashboard/src/app.py` handles missing `/shadow/status` gracefully (`"Waiting for Candidate v3..."`) but does not display a staleness timestamp for cached shadow data. Hardhat local deployments modify `blockchain/deployment.json` and `blockchain/ProofOfReputation.json` in the working tree unless restored.
  - **Why It Hurts Reliability**: Operators cannot tell if shadow telemetry is stale; local deploys dirty git state.
  - **Minimal Suggested Fix**: Display last `epoch_id` / timestamp in the Shadow tab and keep Hardhat local artifacts out of tracked commits.

---

## Section A: Data and Split Integrity

1. **Seed Ranges & Disjointness Across Codebases**:
   - `rl/attacks.py:38-39`: `TRAIN_SEEDS = range(1000, 2000)`, `HELDOUT_SEEDS = range(2000, 2500)` (disjoint).
   - `rl/train_detector_v2.py:399-401`, `rl/train_detector_v3.py:397-399`: `fit_seeds = [1000..1013]` (14), `val_seeds = [1014..1019]` (6) — disjoint.
   - `rl/train_detector_v4.py:500`: `TRAIN = [1000..1499]` (or subset), `VAL = range(1500, 1515)` (15) — disjoint.
   - `rl/eval_detector_v2.py:205`, `v3.py:446`, `v4.py:82`: `HELDOUT = range(2000, 2040)` (40 seeds) — disjoint from all train/val.
   - `rl/select_operating_point.py:58-59`: `TRAIN = range(1000, 1030)` (30), `VAL = range(1500, 1515)` (15), `HELDOUT = range(2000, 2200)` — disjoint.
   - `rl_v4/headroom_gate.py:64` & `rl_v4/evaluate.py:66`: `TRAIN = 1000..1499`, `VAL = range(1500, 1600)` (100), `HELDOUT = range(2000, 2200)` (200) — disjoint.
   - `rl_probe_v2/sim.py:442-459`: `TRAIN = range(1000, 1080)` (80), `VAL = range(1500, 1540)` (40), `HELDOUT = range(2000, 2060)` (60) — disjoint.
2. **Leakage Check**: Platt calibrator in `train_detector_v3.py` is fit on `val_seeds` (`1014..1019`), tree fit on `fit_seeds` (`1000..1013`), and `configs/operating_point.json` was selected strictly on `TRAIN+VAL` (`perf/results/operating_point_grid_results.json`), leaving `HELDOUT` (`2000..2199`) untouched.
3. **Generator Overlap**: All detector splits (`v2`, `v3`, `v4`) and `rl_v4` use `ExtendedAttackReportGeneratorV2` (`rl/attacks_v2.py`). Truly held-out in `v3` training are the `collusion` and `onoff` attack classes (and in `rl_v4`, `latency_only` subtle drift and `0.15` reactive margin); all other scenarios are re-seeded draws from the same parametric generator.
4. **Label Definitions & Pre-Onset Handling**: `train_detector_v3.py:340-341` and `eval_detector_v4.py` define `is_active_attack = (is_malicious and ep >= onset)` (`wake_epoch = 5`), so pre-onset epochs (`1..4`, `1,840` node-epochs in our 20-seed audit) are **not** counted as malicious in ROC-AUC / active detection metrics. However, node-level `ewma` replay loops (`eval_detector_v4.py:265-282`) track `is_malicious` across all 60 epochs.
5. **Class Balance (Recomputed on 20 HELDOUT Seeds × 7 Clean Attack Types + `honest_only`, `audit/audit_data.json`)**: `164,400` benign node-epochs (`86.5%`), `25,760` active malicious node-epochs (`13.5%`), `1,840` pre-onset malicious node-epochs.

---

## Section B: Detector Metrics (`audit/audit_data.json` & Saved Artifacts)

1. **Recomputed Candidate v3 Metrics (20 HELDOUT Seeds `2000–2019`, Wide Latency `U(20,200) ms`, `malicious = 1`, `score = 1 - P(honest)`)**:
   - **Pooled**: `ROC-AUC = 0.9922`, `PR-AUC = 0.9806`, `Brier = 0.0098`, `ECE = 0.0025`.
   - **At `T_S = 0.60`**: `Precision = 0.9737`, `Recall = 0.9384`, `F1 = 0.9557`, `FPR = 0.0040` (`653 FP / 164,400`), `FNR = 0.0616` (`1,588 FN / 25,760`).
   - **At `< 0.80`**: `Precision = 0.9461`, `Recall = 0.9494`, `F1 = 0.9478`, `FPR = 0.0085`, `FNR = 0.0506`.
   - **Per-Attack (`audit/audit_data.json`)**: `blatant` (`0.9996` AUC / `0.9988` PR-AUC), `subtle_drift` (`0.9813` / `0.9582`), `flapping` (`1.0000` / `0.9999`), `onoff_periodic` (`0.9777` / `0.9617`), `onoff_adaptive` (`1.0000` / `0.9999`), `collusion` (`0.9958` / `0.9823`).
   - **Shipped Detector AUC Collapse**: `fig03` (`generate_graphs.py:65-66`) hardcodes `0.500` for evasive attacks rather than reading a JSON file; in code, shipped RF used raw unnormalized latency and earlier `classes_[0]` vs `classes_[1]` indexing mismatches (`ml_consensus_engine.py:686-690`).
2. **Metric Granularity Mixing**: `candidate_v3_eval_results.json` mixes node-epoch flag rates (`<0.80` per epoch: `0.60%` honest), node-level worst-case (`13.33%` = `8/60` epochs for `node_9` in seed `2019`), and node-level catch rates (`100%` on blatant/collusion, `86.67%` on subtle drift in `table3_peer_relative_rule`).
3. **Calibration (v3 Platt)**: `Brier = 0.0098`, `ECE = 0.0025`, `14,499` distinct calibrated levels (vs Isotonic's `25–30` levels and `0.271–0.371` plateau width in `models/candidate_v2/metadata.json`). Extreme bins are well-calibrated (`[0.0,0.1]` mean `0.0084` vs `0.0027` honest; `[0.9,1.0]` mean `0.9919` vs `0.9659` honest).
4. **Worst-Case Honest Node**: `candidate_v3_eval_results.json` worst honest node flag rate (`<0.80`) is `11.67%` (standard latency) and `13.33%` (wide latency, `node_9`, seed `2019`, `subtle_drift`), vs Candidate v4's `28.33%` (`candidate_v4_eval_results.json`).
5. **Sensitivity**: `operating_point_grid_results.json` shows `alpha=0.10, T_S=0.60, off=+0.22` yields `0.0%` HFQ/FFQ on TRAIN+VAL and `0.00076%` HFQ on HELDOUT, with `41.35%` containment vs `38.22%` default (`alpha=0.30, T_S=0.38`). `stress_robustness.json` passes `N=10` (`73.3%` containment), `N=50` (`73.7%`), `U(20,200)` (`0.0%` HFQ), `30%` churn, and `20%` loss (`318/400` delivered).
6. **Detection Delay**: In `rl_v4/artifacts/evaluation_results.json`, `best_static` median detection delay is `17.0` epochs (`p95 = 60.0`); `ppo_discrete` `median/p95` delay keys are `None` (unrecorded in top-level dict), with `mean_attacker_above_threshold = 0.4368` vs `best_static = 0.4199`. In `operating_point_grid_results.json`, chosen `alpha=0.10` HELDOUT delay is `35.32` (`[31.90, 38.82]`) vs baseline `32.20`.
7. **Single-Feature Dominance & Ablation**: No single v3 feature has AUC `> 0.99` (`failure_rate = 0.8850`, `peer_agreement_rate = 0.8850`, `max_url_disagreement = 0.8772`, `verdict_flip_frequency = 0.7267`; `audit/audit_data.json`). In `candidate_v4_eval_results.json`, removing `failure_rate` and `peer_agreement_rate` (`score_v4_abl`) caused flaky false quarantine to jump to `65.37%` (at `alpha=0.20`) and `77.78%` (at `alpha=0.30`).
8. **Subtle Drift & Collusion Misses**: In our 20-seed HELDOUT replay at `alpha=0.10, T_S=0.60` (`audit/audit_data.json`), `80/80` subtle-drift attackers and `60/60` collusion attackers eventually crossed `<= 0.60` (`0` missed nodes), though epoch-level recall at `0.60` was `82.90%` (`subtle_drift`) and `91.52%` (`collusion`). In `rl_v4` (including `reactive` and `periodic_onoff`), pooled containment at `alpha=0.10, T_S=0.60` is `41.35%` (`operating_point.json`).

---

## Section C: Training Quality

1. **Detector**: `model_v3` trained on `14` fit seeds + `6` val seeds (`1000..1019`) using `GradientBoostingClassifier` + `PlattCalibrator` (`val_auc = 0.9857`, `val_brier = 0.0138` in `models/candidate_v3/metadata.json`). Grouped by seed (not random row split). Top feature importances: `failure_rate` (`0.239`), `peer_agreement_rate` (`0.226`), `max_url_disagreement` (`0.159`), `rel_peer_latency` (`0.148`).
2. **RL (`rl_v4` & `rl_probe_v2`)**:
   - `rl_v4`: `500,000` steps/seed across 10 discrete + 10 continuous seeds (`976` rows/curve). Discrete entropy dropped mildly (`2.77 -> 1.95–2.55`), yet `8/10` seeds collapsed on deterministic eval; continuous entropy **increased** (`3.67 -> 4.32–4.76`). VAL checkpoint selection spanned `50,176` to `499,712` steps. Deviations documented in `rl_v4/DEVIATIONS.md`.
   - `rl_probe_v2`: `36` episodes/seed (PPO), `24` episodes/seed (LinUCB); `10/10` PPO seeds collapsed.
3. **Under-Training / Reward Artefact Assessment**: For `rl_v4`, 500k steps × 10 seeds + LinUCB is sufficient to rule out simple under-training; the failure stems from non-stationary reactive attackers and the asymmetric `-20/-10` FQ penalty favoring static conservatism. For `rl_probe_v2`, `36` episodes/seed *could* reflect under-training—settling it would require $\ge 500$ episodes/seed with entropy scheduling and per-step budget shaping.

---

## Section D: Simulator Validity

1. **Verified vs Unverified**: EWMA and 4-tier thresholds match the real engine to `0.0` (`< 1e-9`) across 5 scenarios × 600 checks (`perf/final/replay_fidelity.json`). Feature extraction (`DetectorFeatureExtractorV3`) is shared in-process, whereas P2P network delays, HTTP timeouts, packet loss, and Hardhat EVM gas/reverts are **not** simulated in `rl_v4/env_closed.py`.
2. **Sim-to-Real Gaps**: Virtual timestamps (`epoch * 60.0`), synthetic `U(20,200) ms` base latencies, uniform `U(0.05,0.30)` flaky dropout, and static URL lists never touched wide-area internet traffic.
3. **Determinism**: Running `EnhancedMLConsensusEngine` + `generate_scenario_v2(seed=301)` twice for 15 epochs produced **byte-identical** (`Determinism identical: True`) shipped and shadow scores.

---

## Section E: Pipeline and System Breakages

1. **Test Suite**: `43/43` tests pass in `22.813s` (`audit/unittest_full.log`). Uncovered: live `epoch_manager` consensus, `blockchain_client` EVM calls, `peer_client` network gossip, `website_monitor` probing, and `dashboard/src/app.py` UI.
2. **Live Path Breakage Points**: `main.py:561` (`// 5` epoch mismatch), `epoch_manager.py:1130` (`epoch_id * 10 + my_shard_id` collision at $\ge 10$ shards), `epoch_manager.py:926-928` (silent fallback to `simple_majority_vote`), `ml_consensus_engine.py:573-575` (silent disable of Candidate v3), and `ml_consensus_engine.py:1274` (`MODEL_HASH_MISMATCH` warn-only).
3. **Model Loading**: Pinned `sklearn 1.9.0`, `numpy 2.4.6`, `joblib 1.5.3`. Missing `candidate_v3` files or import errors disable shadow mode silently without crashing.
4. **Epoch/Clock & Cold Start**: Wall-clock `get_current_epoch()` blocks epoch-freeze (`[current - 5, current + 1]`). Cold-start epoch 1 has 1 sample per `(node, url)`, so rolling median equals current latency (`rel_node_latency = 1.0`).
5. **State Persistence & Memory**: `seen_reports` capped at `100,000` / 5 epochs; `shadow_history` capped at 60/node; soak test measured `+29.57 KB/epoch` over 300 synthetic epochs.
6. **Contract & Local Drift**: Commit batching is OFF (`ProofOfReputation.sol` lacks `elapsedEpochs[]`). `blockchain/deployment.json` & `ProofOfReputation.json` are clean after `git restore`.
7. **Security**: Signature verification occurs **before** storing dedup keys in `seen_reports`; `/reports/batch` enforces 1 MB streaming cap (HTTP 413) and `MAX_BATCH_SIZE = 100`; 404 cache has 10-min TTL; model-hash spoofing only logs a warning.
8. **Parity Flag**: `DECENWATCH_ACT_ON_CANDIDATE` defaults to `false`; `test_default_unchanged.py` + `test_candidate_shadow.py` (`9/9` tests OK) confirmed 100% baseline parity.
9. **Dashboard**: Handles missing/empty `/shadow/status` gracefully (`app.py:556`), read-only, footer `"Simulation results"` present. Live browser tab rendering was `UNVERIFIED` via Chrome DevTools (remote debugging disabled), though `start_manual.ps1` verified `HTTP 200 OK`.

---

## Section F: Document-to-Data Consistency

- **Conflicts**: Shadow overhead (`4.52 ms` micro-benchmark in `REPORT.md` vs `17.3–22.2 ms` E2E in `benchmarks.md` / `SUMMARY.md`); `RL` feature count (`14` in `RESULTS.md:143` vs `12` in `FEATURES_V3`); `demo_output.txt` single-seed (`4/4` caught, `0.9999` AUC) vs `operating_point.json` (`41.35%` pooled containment).
- **Overstated Words**: `"Immune to memory exhaustion"` (`benchmarks.md:73`), `"proves"` (`RESULTS.md:87`), `"Production-safe parity"` (`benchmarks.md:77`).
- **Single-Seed / Single-Run Claims**: `benchmarks.md:77` and `SUMMARY.md:36-41` rely heavily on one 60-epoch `demo_output.txt` run; `cluster_eval.json` uses 3 seeds (`301–303`).

---

## Section G: Summary

### Reliability Scorecard
| Component | Rating | Top Reason |
| :--- | :---: | :--- |
| **Detector (Candidate v3)** | **Acceptable** | Strong synthetic AUCs (`0.9922` pooled, `ECE 0.0025`), but trained on 14+6 synthetic seeds from one generator family and not yet validated on live internet traces. |
| **Operating Point (`configs/operating_point.json`)** | **Acceptable** | Rigorous TRAIN+VAL selection (`0.00%` HFQ, `41.35%` HELDOUT containment), but `node_service/` does not read `configs/operating_point.json` at runtime. |
| **Receiver Hardening** | **Solid** | 1 MB chunked streaming cap, post-sig dedup, wall-clock epoch window, and 404 cache are well-tested (`43/43` unit tests). |
| **Batching (`/reports/batch`)** | **Solid** | Verified `-98.0%` req/rep (`w2_results.json`) and `10×` cluster POST reduction (`w3_results.json`) with 404 fallback tests. |
| **Shadow Mode** | **Acceptable** | Parity (`9/9` tests) and causality verified, but fails silently on load error and warns only on `MODEL_HASH_MISMATCH`. |
| **Dashboard** | **Acceptable** | Read-only, JSON-backed Evaluation tab with `"Simulation results"` footer; lacks UI automated tests and `/shadow/status` staleness indicator. |
| **RL Evaluation (`rl_v4` + `rl_probe_v2`)** | **Solid** | Honest `NO-GO` verdicts backed by 10-seed CIs, sanity checks, and `DEVIATIONS.md`; `rl_probe_v2` had a small training budget caveat. |

### Top 10 Risks (Ranked)
1. **Runtime-config divergence (`F-02`)**: `node_service/` ignores `configs/operating_point.json`.
2. **Shard-epoch ID collision at $N \ge 50$ (`F-03`)**: `epoch_id * 10 + my_shard_id` collides at $K \ge 10$.
3. **Hardcoded `// 5` epoch divisor in `main.py:561` (`F-04`)**: Breaks when `epoch_duration != 5`.
4. **Synthetic generator monoculture (`F-05`)**: Zero out-of-distribution real-traffic detector validation.
5. **Silent consensus fallback (`F-07`)**: ML exceptions silently revert to `simple_majority_vote()`.
6. **Warn-only `MODEL_HASH_MISMATCH` (`F-07`)**: Peers with mismatched models can skew active cutover.
7. **`flaky` scenario labeling bug (`F-01`)**: `generate_wide_latency_scenario` does not zero `n_mal` for `"flaky"`.
8. **Uncovered live networking/EVM/UI paths in `tests/` (`F-08`)**.
9. **Linear memory growth in soak (`F-10`)**: `29.57 KB/epoch` over 300 in-process epochs.
10. **Paper/doc inconsistencies & single-demo overclaims (`F-06`)**.

### 10 Cheapest Fixes (Ranked by Value)
1. Replace `// 5` in `node_service/main.py:561` with `epoch_manager.get_current_epoch()`.
2. Change `epoch_id * 10 + my_shard_id` to `epoch_id * 1000 + my_shard_id` in `epoch_manager.py:1130`.
3. Add `"flaky"` to `if spec.attack_type in ("honest_only", "flaky"): n_mal = 0` in `rl/eval_detector_v3.py` & `v4.py`.
4. Wire `configs/operating_point.json` into `ml_consensus_engine.py` when `DECENWATCH_ACT_ON_CANDIDATE=true`.
5. Fix `rl/results/RESULTS.md:143` (`14-feature` → `12-feature`) and `benchmarks.md` overstated words.
6. Emit an explicit error counter/health flag when `epoch_manager` falls back to `simple_majority_vote()`.
7. Add a `/shadow/status` timestamp/staleness badge in `dashboard/src/app.py`.
8. Load `shipped_auc` from a serialized JSON in `rl/results/graphs/generate_graphs.py` instead of hardcoding `0.500`.
9. Add a unit test for `epoch_manager` + mocked `blockchain_client` + `AppTest` for `dashboard/src/app.py`.
10. Re-run `rl_probe_v2` with 500+ episodes/seed if further probing RL evidence is needed.

### Recommended Wording Changes
- **Old**: `"Immune to memory exhaustion"` / `"Immune to epoch-freeze"` (`deliverables/benchmarks.md:73, 75`)
  - **New**: `"Enforces a 1 MB streaming body cap (HTTP 413) and wall-clock epoch windowing [current - 5, current + 1]"`
- **Old**: `"Production-safe parity"` (`deliverables/benchmarks.md:77`)
  - **New**: `"Zero false quarantine in 60-epoch seeded simulation; 0.0008% HFQ on 200 HELDOUT scenarios"`
- **Old**: `"W4 proves Candidate detector inference is only 211.9 us"` (`rl/results/RESULTS.md:87`)
  - **New**: `"W4 measured Candidate detector inference at 211.9 us p50 per 20-node batch in memory"`
- **Old**: `"14-feature Random Forest detector"` (`rl/results/RESULTS.md:143`)
  - **New**: `"12-feature Gradient Boosting Candidate v3 detector"`
