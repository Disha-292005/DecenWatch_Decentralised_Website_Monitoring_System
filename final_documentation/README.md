# DecenWatch Final Documentation Package

This directory contains the canonical documentation and verified result graphs for the DecenWatch decentralized monitoring oracle with Proof-of-Reputation and Machine Learning consensus.

## Directory Structure

- [`MASTER_PROJECT_DOCUMENTATION.md`](./MASTER_PROJECT_DOCUMENTATION.md): Comprehensive end-to-end technical report covering the complete architecture from scratch (P2P networking, streaming batch ingestion, Ed25519 signing, EVM smart contracts, shipped stacked ML ensemble) through Candidate v3 scale-invariant shadow detection, Candidate v4 rejection, static operating point selection, and the exhaustive Reinforcement Learning (RL) investigation across 5 decision points.
- [`CONFERENCE_PAPER_RESULTS_AND_CONTEXT.md`](./CONFERENCE_PAPER_RESULTS_AND_CONTEXT.md): Conference-paper-ready synthesis featuring the Top 6 empirical results, Top 6 publication graphs, full paper context, and Tables I–VI ready for manuscript inclusion.
- [`graphs/`](./graphs/): Directory containing all 27 high-resolution result figures, ROC curves, calibration plots, latency scaling profiles, security audit matrices, and RL comparison plots referenced throughout the documentation.

## Key Technical Findingsc 

1. **Production Operating Point**: Static $\alpha = 0.10, T_S = 0.60, \text{offset} = +0.22 \implies T_H = 0.82, T_F = 0.42$. Safety-first optimization achieved **0.0000% false quarantine** on TRAIN+VAL (32.53% containment) and **41.35% containment** with **0.0008% honest false quarantine** on HELDOUT (`configs/operating_point.json`).
2. **Reinforcement Learning Outcome**: A closed-loop RL controller on the Candidate v3 detector (evaluated across 10 discrete seeds, 10 continuous seeds, and LinUCB contextual bandits against strategic reactive attackers) did **not** beat the best static baseline (PPO Discrete mean `34.8119` vs Best Static `36.4524`; reward difference `-1.6405`, 95% CI `[-2.1016, -1.1895]`). Static configuration was adopted for production stability.
3. **Candidate v4 Rejection**: Adding 4 causal temporal features degraded the worst honest node flag rate to **28.33%** (vs v3's **13.33%**), violating the project's strict safety threshold. Candidate v4 was formally rejected (`models/candidate_v4/NOT_ADOPTED.md`), retaining Candidate v3 in shadow mode.
4. **P2P Gossip Optimization**: Non-RL HTTP batching ($B = 50$) reduced HTTP request volume by **98.0%** with zero RL overhead.
5. **Streaming Ingest Security**: Chunked payload streaming on `/reports/batch` enforces a strict 1 MB total payload ceiling and drops individual reports exceeding 64 KB, protecting against memory-exhaustion DoS attacks.
