# DecenWatch Engineering, Verification & Evaluation Summary

**Branch**: `docs-final-v2` (merged to `main`) | **Tests**: `47/47` unit tests passing (`python -m unittest discover -s tests -p "test_*.py"`) | **Environment**: Pinned Python 3.12 (`.\venv\Scripts\python.exe`)

---

## 1. Hardened Receiver and Batching

All measured throughput, request-reduction, and receiver-hardening gains come from deterministic non-RL systems engineering:

- **Deduplication & Signature Ordering**: Canonical dedup key `(epoch, sender, url, sig_hash)` is checked early and inserted into `seen_reports` strictly **after** Ed25519 signature verification (`node_service/main.py`, `node_service/src/epoch_manager.py`).
- **Wall-Clock Epoch Windowing**: `current_epoch` is derived from wall clock (`epoch_manager.get_current_epoch()`, also fixed in `node_service/main.py` for `F-04`), enforcing acceptance within `[current - 5, current + 1]` and pruning `seen_reports` to the last 5 epochs (100,000-entry cap) without advancing `current_epoch` on forged future-epoch payloads.
- **Batched Gossip & Size Limits**: `/reports/batch` bundles up to `MAX_BATCH_SIZE = 100` reports with a 1 MB chunked streaming body cap (returning HTTP 413 on $>1\text{ MB}$ and HTTP 400 on malformed JSON or missing/null `epoch_id`), plus peer 404 caching (10-minute TTL) and 2.0s per-request fallback timeouts.
- **Measured Impact**: Batching (`B=50`) reduced HTTP requests/report by **98.0%** (`1.000` to `0.020`, `perf/results/w2_results.json`) and cluster-wide POSTs/epoch from **3,800 to 380** at $N=20, W=10$ (`perf/results/w3_results.json`).

---

## 2. Supervised Scale-Invariant Detector v3 (Shadow Mode)

Candidate v3 is deployed in **non-disruptive shadow mode** (`DECENWATCH_ACT_ON_CANDIDATE=false` by default) alongside the shipped pipeline:

- **Architecture & Telemetry**: `GradientBoostingClassifier` + `PlattCalibrator` over **12 scale-invariant features** (`DetectorFeatureExtractorV3`), normalizing latency by each node's per-URL rolling median and peer consensus median, with SHA-256 model hash attestation (`9757ec17...`) and an independent shadow EWMA.
- **Shadow Latency Overhead**:
  - *in-process micro-benchmark (+4.52 ms)* at $N=20$ (`60.17 ms` shipped vs `64.70 ms` shadow; `perf/final/latency_throughput.json`).
  - *end-to-end round (+22.15 ms)* at $N=20, W=10$ (`150.07 ms` shipped vs `172.23 ms` shadow; `deliverables/benchmark_raw.json`).
- **Recomputed HELDOUT Detection Metrics (Synthetic `ExtendedAttackReportGeneratorV2`, Wide Latency $U(20, 200)\text{ ms}$)**:
  - **pooled, 20 seeds** (`2000–2019`, `audit/audit_data.json`): `ROC-AUC = 0.9922`, `PR-AUC = 0.9806`, `Brier = 0.0098`, `ECE = 0.0025`; at `T_S = 0.60`, `Precision = 0.9737`, `Recall = 0.9384`, `F1 = 0.9557`.
  - **per attack, 40 seeds** at `T_S = 0.60` (`2000–2039`, seed-grouped bootstrap CIs from `audit/v3_metrics_after_f01.json`; `PR-AUC` from pooled, 20 seeds in `audit/audit_data.json`): subtle-drift recall is `0.605` (`0.6050`, 95% CI `[0.5509, 0.6545]`) at `T_S = 0.60`.

| Attack Type | ROC-AUC (40-seed) | PR-AUC (20-seed) | Precision @ 0.60 | Recall @ 0.60 | F1 @ 0.60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blatant` | `0.9997` [`0.9996`, `0.9998`] | `0.9988` | `0.9928` [`0.9905`, `0.9949`] | `0.9921` [`0.9903`, `0.9938`] | `0.9924` [`0.9910`, `0.9938`] |
| `subtle_drift` | `0.9687` [`0.9627`, `0.9736`] | `0.9582` | `0.9886` [`0.9847`, `0.9919`] | `0.6050` [`0.5509`, `0.6545`] | `0.7503` [`0.7075`, `0.7874`] |
| `flapping` | `1.0000` [`1.0000`, `1.0000`] | `0.9999` | `0.9929` [`0.9905`, `0.9949`] | `1.0000` [`1.0000`, `1.0000`] | `0.9964` [`0.9952`, `0.9974`] |
| `onoff_periodic` | `0.9828` [`0.9808`, `0.9848`] | `0.9617` | `0.9922` [`0.9898`, `0.9945`] | `0.8872` [`0.8848`, `0.8896`] | `0.9368` [`0.9349`, `0.9385`] |
| `onoff_adaptive` | `1.0000` [`1.0000`, `1.0000`] | `0.9999` | `0.9926` [`0.9905`, `0.9945`] | `1.0000` [`1.0000`, `1.0000`] | `0.9963` [`0.9952`, `0.9972`] |
| `collusion` | `0.9976` [`0.9970`, `0.9981`] | `0.9823` | `0.9891` [`0.9856`, `0.9921`] | `0.9160` [`0.9123`, `0.9195`] | `0.9511` [`0.9488`, `0.9535`] |

- **Worst Honest Node Flag Rate (`score < 0.80`)**: **`0.1333`** (`13.33%`, `node_9`, seed `2019`, `subtle_drift`, `audit/v3_metrics_after_f01.json`). In non-attack scenarios, epoch-level honest flag rates are `0.0047` (`honest_only` and `flaky`) and flaky flag rates are `0.0198` (`honest_only`) and `0.0234` (`flaky`).
- **Known Weaknesses**:
  - Trained on only 14 fit + 6 val seeds from the synthetic `ExtendedAttackReportGeneratorV2` family (`models/candidate_v3/metadata.json`); no live wide-area internet trace validation yet.
  - Epoch-level recall on `subtle_drift` drops to `0.6050` at `T_S = 0.60` (`audit/v3_metrics_after_f01.json`), and subtle drift escaped single-stage containment (`0.00%` quarantine) in the 60-epoch seeded demo (`deliverables/demo_output.txt`).
  - Candidate v4 (`models/candidate_v4/NOT_ADOPTED.md`) was **rejected** because worst honest node flag rate degraded from `0.1333` to **`0.2833`** (`audit/v4_comparison_after_f01.json`).

---

## 3. Chosen Static Operating Point (`configs/operating_point.json`)

Grid search on `TRAIN+VAL` (`perf/results/operating_point_grid_results.json`) prioritized zero false quarantine of honest/flaky nodes over raw containment:

- **Selected Configuration**: **`alpha = 0.10, T_S = 0.60, offset = +0.22`** (`T_H = 0.82, T_F = 0.42`), stored in `configs/operating_point.json` (**evaluated; active only when `DECENWATCH_USE_OPERATING_POINT=true`**).
- **TRAIN+VAL Metrics**: `0.0000%` honest FQ, `0.0000%` flaky FQ, `32.53%` (`0.3253`) containment (`configs/operating_point.json`).
- **HELDOUT Metrics (200 scenarios)**: `0.0008%` (`7.58e-6`, 95% CI `[0.0, 2.27e-5]`) honest FQ, `0.0000%` flaky FQ, and **`41.35%`** (`0.4135`, 95% CI `[0.3557, 0.4701]`) pooled containment vs `38.22%` (`0.3822`) for the default baseline (`alpha=0.30, T_S=0.38`).
- **Runtime Note (`F-02`)**: `configs/operating_point.json` is evaluated; active only when `DECENWATCH_USE_OPERATING_POINT=true` (`node_service/src/ml_consensus_engine.py` retains shipped defaults `alpha=0.30, T_H=0.60, T_S=0.38, T_F=0.20` when unset/false).

---

## 4. Verification Summary

- **Unit & Integration Tests**: `47/47` tests passing (`python -m unittest discover -s tests -p "test_*.py"`), covering batching, dedup, wall-clock epoch windowing, feature extraction, operating-point parity, fallback logging, and shadow parity (`9/9` parity/causality tests).
- **Replay Fidelity**: `0.0` max EWMA divergence (`< 1e-9` tolerance) and `1.0` tier accuracy across 5 scenarios × 600 checks (`perf/final/replay_fidelity.json`).
- **3-Seed Cluster Evaluation (Simulated Localhost)**: `4/4` attackers caught with `0` honest false-positive epochs across seeds `301–303` (`perf/final/cluster_eval.json`).
- **Soak Test (In-Process Synthetic)**: `300` epochs at `20` nodes completed without crash; RSS grew from `184.74 MB` to `193.41 MB` (`+8.66 MB`, `29.57 KB/epoch` steady growth; `perf/final/soak_test.json`).
- **Security Regressions**: `6/6` checks (`epoch_freeze`, `duplicate_replay`, `signature_mismatch`, `oversized_payload`, `malformed_json`, `model_hash_mismatch`) passed (`perf/final/security_regressions.json`).

---

## 5. Reinforcement learning evaluation (negative result)

- **Scope & Simulator Verification**: RL was trained for two decision points—reputation controller (`rl_v4`: PPO discrete/continuous + LinUCB, 10 seeds each) and adaptive probing (`rl_probe_v2`: PPO + LinUCB, 10 seeds each)—while four others (closed-loop reactive attacker, gossip fanout, commit timing, early-exit gating) were evaluated only against baselines. The `rl_v4` simulator matched the real engine (`0.0` max EWMA diff across 3,000 checks; `perf/final/replay_fidelity.json`).
- **Outcome (No Policy Deployed)**: No RL policy beat the best static or heuristic baseline under preregistered `NO-GO` gates: in `rl_v4`, PPO discrete (`34.8119`) lost to Best Static (`36.4524`, diff `-1.6405`, 95% CI `[-2.1016, -1.1895]`, `1/10` seeds beat static, `8/10` collapsed; `rl_v4/artifacts/evaluation_results.json`); in `rl_probe_v2`, AIMD (`-31.2629`) beat PPO (`-33.2217`, delta `-1.9588` `[-2.1906, -1.7466]`) and LinUCB (`-33.6647`, `0/10` seeds beat AIMD, `10/10` PPO collapsed; `rl_probe_v2/artifacts/evaluation_results.json`).
- **Caveat & Future Work**: Probing RL used a small training budget (`36` episodes/seed PPO, `24` episodes/seed LinUCB; `rl_probe_v2/DECISION.md`); future work: longer RL training; AIMD-style adaptive probing.

---

## 6. Key Limitations

Audit `HIGH` findings (full register and fix status in `deliverables/LIMITATIONS.md`):
- **`F-02` (Runtime Config Divergence)**: `configs/operating_point.json` is evaluated; active only when `DECENWATCH_USE_OPERATING_POINT=true` (shipped defaults remain `alpha=0.30, T_S=0.38`).
- **`F-03` (Shard-Epoch ID Collision at $N \ge 50$)**: `epoch_id * 10 + my_shard_id` in `epoch_manager.py:1130` collides at $\ge 10$ shards; multi-epoch contract batching is also off.
- **`F-05` (Synthetic Generator Monoculture)**: Candidate v3 was trained (`14+6` seeds) and evaluated strictly on `ExtendedAttackReportGeneratorV2` without live internet telemetry.
- **`F-01`, `F-04`, `F-06`**: Mitigated on `main` / `docs-final-v2` (flaky label guard in wide-latency scenarios, wall-clock epoch divisor in `main.py`, and audited doc wording).
