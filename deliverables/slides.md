# DecenWatch: System Hardening, Supervised Shadow Mode & Audit-Verified Evaluation
## Presentation & Technical Briefing Slides

---

### Slide 1: The Problem & Contributions
**Hardening Decentralized Oracle Monitoring Under Byzantine Telemetry**

- **Byzantine & Network Challenges**:
  - Malicious nodes emit blatant false outages, flapping, periodic/adaptive on-off cycling, collusion, and subtle latency drift.
  - Unbatched full-mesh gossip generates `3,800` HTTP POSTs/epoch ($N=20, W=10$; `perf/results/w3_results.json`), while forged future epochs and pre-signature dedup enabled receiver poisoning.
- **Core Contributions**:
  1. **Hardened Receiver & Batching**: Signature-before-dedup-store, wall-clock epoch windowing, 1 MB streaming cap, `/reports/batch`.
  2. **Supervised Detector v3 (Shadow Mode)**: 12 scale-invariant features, Platt calibration, SHA-256 model attestation.
  3. **Static Operating Point**: Grid-tuned safety-first configuration in `configs/operating_point.json`.
  4. **Verification & Honest Limitations**: `47/47` tests, replay/cluster/soak/security checks, and audit-based limitations.

---

### Slide 2: Hardened Receiver & Batched Gossip
**Deterministic Non-RL Systems Engineering**

- **Deduplication & Signature Ordering**: Canonical key `(epoch, sender, url, sig_hash)` checked early and stored in `seen_reports` strictly **after** Ed25519 signature verification (`node_service/main.py`, `node_service/src/epoch_manager.py`).
- **Wall-Clock Epoch Window**: `epoch_manager.get_current_epoch()` enforces `[current - 5, current + 1]` and retains 5 epochs (100,000-entry cap) in `seen_reports`; forged future-epoch payloads are rejected without advancing `current_epoch`.
- **Payload & Batch Bounds**: `/reports/batch` (`MAX_BATCH_SIZE = 100`) enforces a 1 MB streaming body cap (HTTP 413), rejects malformed JSON or missing `epoch_id` (HTTP 400), and caches peer 404s (10-minute TTL) with 2.0s fallback timeouts.
- **Measured Gains**: Batching (`B=50`) reduced requests/report by **98.0%** (`1.000` to `0.020`, `perf/results/w2_results.json`) and cluster POSTs/epoch from `3,800` to `380` (`perf/results/w3_results.json`).

---

### Slide 3: Supervised Scale-Invariant Detector v3 (Shadow Mode)
**Architecture, Latency Overhead & Recomputed HELDOUT Metrics**

- **Scale-Invariant Shadow Pipeline**: `GradientBoostingClassifier` + `PlattCalibrator` over 12 relative features (`DetectorFeatureExtractorV3`), SHA-256 hash attestation (`9757ec17...`), and independent shadow EWMA (`DECENWATCH_ACT_ON_CANDIDATE=false`).
- **Measured Shadow Overhead**:
  - *in-process micro-benchmark (+4.52 ms)* at $N=20$ (`60.17 ms` vs `64.70 ms`; `perf/final/latency_throughput.json`).
  - *end-to-end round (+22.15 ms)* at $N=20, W=10$ (`150.07 ms` vs `172.23 ms`; `deliverables/benchmark_raw.json`).
- **Recomputed HELDOUT Metrics (Synthetic `ExtendedAttackReportGeneratorV2`, `T_S = 0.60`)**:
  - **pooled, 20 seeds** (`audit/audit_data.json`): `ROC-AUC = 0.9922`, `PR-AUC = 0.9806`, `Precision = 0.9737`, `Recall = 0.9384`, `F1 = 0.9557`.
  - **per attack, 40 seeds** (`audit/v3_metrics_after_f01.json`; `PR-AUC` from pooled, 20 seeds in `audit/audit_data.json`); subtle-drift recall is `0.605` (`0.6050`) at `T_S = 0.60`:

| Attack | ROC-AUC (40-seed) | PR-AUC (20-seed) | Precision @ 0.60 | Recall @ 0.60 | F1 @ 0.60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blatant` | `0.9997` | `0.9988` | `0.9928` | `0.9921` | `0.9924` |
| `subtle_drift` | `0.9687` | `0.9582` | `0.9886` | `0.6050` | `0.7503` |
| `flapping` | `1.0000` | `0.9999` | `0.9929` | `1.0000` | `0.9964` |
| `onoff_periodic` | `0.9828` | `0.9617` | `0.9922` | `0.8872` | `0.9368` |
| `onoff_adaptive` | `1.0000` | `0.9999` | `0.9926` | `1.0000` | `0.9963` |
| `collusion` | `0.9976` | `0.9823` | `0.9891` | `0.9160` | `0.9511` |

- **Known Weaknesses**: Worst honest node flag rate (`<0.80`) is **`13.33%`** (`node_9`, seed `2019`, `subtle_drift`; `audit/v3_metrics_after_f01.json`); `subtle_drift` epoch recall is `0.6050` (40-seed) and escaped single-stage containment in the 60-epoch demo (`deliverables/demo_output.txt`); Candidate v4 was rejected (`28.33%` worst honest rate; `audit/v4_comparison_after_f01.json`).

---

### Slide 4: Chosen Static Operating Point & Verification
**Safety-First Thresholds & Multi-Layer Test Evidence**

- **Operating Point (`configs/operating_point.json`)**: `alpha = 0.10, T_S = 0.60, offset = +0.22` (`T_H = 0.82, T_F = 0.42`) (**evaluated; active only when `DECENWATCH_USE_OPERATING_POINT=true`**), chosen on `TRAIN+VAL` (`0.0000%` honest/flaky FQ, `32.53%` containment) and achieving **`0.0008%`** (`7.58e-6`) honest FQ, `0.0%` flaky FQ, and **`41.35%`** pooled containment on 200 HELDOUT scenarios (`configs/operating_point.json`).
- **Unit & Integration Tests**: `47/47` tests passing (`python -m unittest discover -s tests -p "test_*.py"`), including `9/9` shadow parity/causality tests.
- **Replay Fidelity**: `0.0` max EWMA diff (`< 1e-9`) and `1.0` tier accuracy across 5 scenarios × 600 checks (`perf/final/replay_fidelity.json`).
- **Cluster & Security Checks**: `4/4` attackers caught with `0` honest FP epochs across simulated localhost seeds `301–303` (`perf/final/cluster_eval.json`); `6/6` security regression checks passed (`perf/final/security_regressions.json`).
- **In-Process Soak Test**: `300` synthetic epochs at `20` nodes completed without crash (`+8.66 MB` RSS, `29.57 KB/epoch` steady growth; `perf/final/soak_test.json`).

---

### Slide 5: Reinforcement learning evaluation (negative result)

- **Scope & Simulator**: RL was trained for reputation control (`rl_v4`: PPO discrete/continuous + LinUCB, 10 seeds each) and adaptive probing (`rl_probe_v2`: PPO + LinUCB, 10 seeds each); reactive attacker, gossip fanout, commit timing, and early-exit gating were evaluated only against baselines. Simulator EWMA matched the engine (`0.0` max diff; `perf/final/replay_fidelity.json`).
- **Headline Outcome (None Deployed)**: No RL policy beat the best static or heuristic baseline under preregistered `NO-GO` gates: `rl_v4` PPO (`34.8119`) lost to Best Static (`36.4524`, diff `-1.6405`, 95% CI `[-2.1016, -1.1895]`, `1/10` beat static, `8/10` collapsed; `rl_v4/artifacts/evaluation_results.json`); `rl_probe_v2` AIMD (`-31.2629`) beat PPO (`-33.2217`) and LinUCB (`-33.6647`, `0/10` beat AIMD, `10/10` PPO collapsed; `rl_probe_v2/artifacts/evaluation_results.json`).
- **Caveat & Future Work**: Probing RL used a small budget (`36` episodes/seed PPO, `24` LinUCB; `rl_probe_v2/DECISION.md`); future work: longer RL training; AIMD-style adaptive probing.

---

### Slide 6: Audit-Based Limitations & Next Steps
**Plainly Stated `HIGH` Findings (`deliverables/LIMITATIONS.md`)**

- **`F-02` Runtime Config Divergence (Partially Mitigated / Off by Default)**: `configs/operating_point.json` is evaluated; active only when `DECENWATCH_USE_OPERATING_POINT=true` (`node_service/` keeps shipped defaults `alpha=0.30, T_S=0.38` otherwise).
- **`F-03` Shard-Epoch ID Collision at $N \ge 50$ (Open)**: `epoch_id * 10 + my_shard_id` (`epoch_manager.py:1130`) collides at $\ge 10$ shards; multi-epoch contract batching is off.
- **`F-05` Synthetic Generator Monoculture (Open)**: Candidate v3 was trained (`14+6` seeds) and evaluated strictly on `ExtendedAttackReportGeneratorV2`; live internet telemetry validation is still required.
- **`F-01`, `F-04`, `F-06` (Mitigated)**: Flaky label guard, wall-clock epoch divisor in `main.py`, and audited documentation wording are fixed on `main` / `docs-final-v2`.
