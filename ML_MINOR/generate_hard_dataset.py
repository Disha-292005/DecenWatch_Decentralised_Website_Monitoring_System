#!/usr/bin/env python3
"""
generate_hard_dataset.py
========================
Generates a *harder*, adversarially-augmented evaluation dataset for the
decentralized website-monitoring malicious-node detection task.

The standard training dataset (generate_dataset() in generate_paper_results.py)
achieves 99.88% RF accuracy because its honest and malicious distributions are
well-separated beta distributions.  This module builds a separate *evaluation*
dataset that is intentionally harder in four independent ways:

  1. Global measurement noise
     Gaussian noise (σ=0.04) is added to all features.  Real sensors have
     drift, quantisation error, and clock skew that produce this kind of
     low-level noise uniformly across features.

  2. Class-boundary overlap
     A fraction of malicious samples are redrawn from distributions that
     overlap with the honest class, collapsing the margin in feature space.

  3. OOD pattern A — "jitter-mimicry"
     Malicious nodes reproduce honest *mean* behaviour but add
     high-frequency jitter (large accuracy_std_dev, rt_consistency swings)
     while keeping every other feature inside the honest range.  This
     mimics the churn/delay simulation in ML_MINOR/failure_simulation.py
     where a node's latency can spike but its average looks healthy.

  4. OOD pattern B — "latency-camouflage"
     Malicious nodes exploit the fact that avg_rt_error and max_rt_error
     have high within-class variance for honest nodes.  They set these
     features near the honest mean while making sudden_change_score and
     uptime_deviation slightly elevated — a pattern absent from training.

  5. OOD pattern C — "gradual-drift"
     A slow-moving attack: the node starts at honest-level accuracy and
     peer_agreement_rate and drifts toward the malicious range over time.
     Represented here as samples whose features sit exactly at the decision
     boundary (midpoint between honest and malicious Beta means).

None of the three OOD patterns exist in the training distribution, so they
test true out-of-distribution generalisation.

Usage
-----
    python ML_MINOR/generate_hard_dataset.py          # preview stats
    from ML_MINOR.generate_hard_dataset import generate_hard_dataset

Public API
----------
    generate_hard_dataset(n_honest, n_malicious, seed) -> pd.DataFrame
        Returns a DataFrame with the same 13 + 1 columns as generate_dataset().
        The label column `is_malicious` is ground-truth.
"""

import numpy as np
import pandas as pd

# ── Feature list must exactly match generate_paper_results.FEATURE_COLS ───────
FEATURE_COLS = [
    "accuracy", "false_positive_rate", "false_negative_rate",
    "avg_rt_error", "max_rt_error", "peer_agreement_rate",
    "historical_accuracy", "accuracy_std_dev", "report_consistency",
    "sudden_change_score", "ssl_accuracy", "uptime_deviation", "rt_consistency",
]

# ── Training-distribution Beta parameters (honest means) ──────────────────────
# Beta(a, b) mean = a / (a+b).  Values below are taken from generate_dataset().
# Used to compute class-boundary midpoints for the gradual-drift pattern.
_HONEST_BETA = {
    "accuracy":            (9, 1),   # mean ≈ 0.90
    "false_positive_rate": (1, 9),   # mean ≈ 0.10
    "false_negative_rate": (1, 9),   # mean ≈ 0.10
    "avg_rt_error":        (1, 5),   # mean ≈ 0.17
    "max_rt_error":        (1, 4),   # mean ≈ 0.20
    "peer_agreement_rate": (8, 2),   # mean ≈ 0.80
    "historical_accuracy": (9, 1),   # mean ≈ 0.90
    "accuracy_std_dev":    (1, 9),   # mean ≈ 0.10
    "report_consistency":  (8, 2),   # mean ≈ 0.80
    "sudden_change_score": (1, 8),   # mean ≈ 0.11
    "ssl_accuracy":        (9, 1),   # mean ≈ 0.90
    "uptime_deviation":    (1, 6),   # mean ≈ 0.14
    "rt_consistency":      (8, 2),   # mean ≈ 0.80
}
_MALICIOUS_OBVIOUS_BETA = {
    "accuracy":            (2, 7),   # mean ≈ 0.22
    "false_positive_rate": (5, 2),   # mean ≈ 0.71
    "false_negative_rate": (5, 2),
    "avg_rt_error":        (5, 2),
    "max_rt_error":        (6, 2),
    "peer_agreement_rate": (2, 7),   # mean ≈ 0.22
    "historical_accuracy": (2, 6),   # mean ≈ 0.25
    "accuracy_std_dev":    (5, 2),
    "report_consistency":  (2, 7),   # mean ≈ 0.22
    "sudden_change_score": (6, 2),   # mean ≈ 0.75
    "ssl_accuracy":        (2, 7),
    "uptime_deviation":    (5, 2),
    "rt_consistency":      (2, 7),
}

_NOISE_SIGMA = 0.04   # global measurement noise std-dev


def _beta_mean(a, b):
    return a / (a + b)


def _midpoint(feat):
    """Return the midpoint between honest and obvious-malicious means."""
    hm = _beta_mean(*_HONEST_BETA[feat])
    mm = _beta_mean(*_MALICIOUS_OBVIOUS_BETA[feat])
    return (hm + mm) / 2.0


def generate_hard_dataset(
    n_honest: int = 3000,
    n_malicious: int = 1500,
    seed: int = 99,
    noise_sigma: float = _NOISE_SIGMA,
) -> pd.DataFrame:
    """
    Build the harder evaluation dataset.

    Parameters
    ----------
    n_honest    : honest-node samples (default 3000)
    n_malicious : total malicious samples, split across 5 subtypes
    seed        : RNG seed (deliberately different from training seed=42)
    noise_sigma : Gaussian noise std-dev applied to all features

    Returns
    -------
    pd.DataFrame with columns FEATURE_COLS + ["is_malicious"]

    Composition of the n_malicious samples
    ---------------------------------------
    30% obvious         (same Beta params as training — baseline difficulty)
    20% stealthy        (same as training stealthy subtype)
    10% sleeper         (same as training sleeper subtype)
    15% boundary-overlap (redrawn at class boundary — harder than stealthy)
    15% jitter-mimicry  [OOD A] — honest mean, high-freq jitter
    05% latency-camouflage [OOD B] — masking in rt/error features
    05% gradual-drift   [OOD C] — all features at decision-boundary midpoint
    """
    rng = np.random.RandomState(seed)

    # ── Honest nodes (same distribution as training, plus global noise) ───────
    def _honest(n):
        d = {}
        for f, (a, b) in _HONEST_BETA.items():
            d[f] = rng.beta(a, b, n)
        d["is_malicious"] = np.zeros(n, dtype=int)
        return d

    # ── Malicious subtypes ────────────────────────────────────────────────────

    def _obvious(n):
        """Same obvious distribution as training."""
        d = {}
        for f, (a, b) in _MALICIOUS_OBVIOUS_BETA.items():
            d[f] = rng.beta(a, b, n)
        d["is_malicious"] = np.ones(n, dtype=int)
        return d

    def _stealthy(n):
        """Same stealthy distribution as training."""
        d = {
            "accuracy":             rng.beta(7, 3, n),
            "false_positive_rate":  rng.beta(2, 6, n),
            "false_negative_rate":  rng.beta(2, 6, n),
            "avg_rt_error":         rng.beta(3, 4, n),
            "max_rt_error":         rng.beta(4, 3, n),
            "peer_agreement_rate":  rng.beta(3, 6, n),
            "historical_accuracy":  rng.beta(6, 3, n),
            "accuracy_std_dev":     rng.beta(4, 3, n),
            "report_consistency":   rng.beta(3, 5, n),
            "sudden_change_score":  rng.beta(4, 3, n),
            "ssl_accuracy":         rng.beta(6, 3, n),
            "uptime_deviation":     rng.beta(3, 4, n),
            "rt_consistency":       rng.beta(3, 5, n),
            "is_malicious":         np.ones(n, dtype=int),
        }
        return d

    def _sleeper(n):
        """Same sleeper distribution as training."""
        d = {
            "accuracy":             rng.beta(8, 2, n),
            "false_positive_rate":  rng.beta(1, 8, n),
            "false_negative_rate":  rng.beta(1, 8, n),
            "avg_rt_error":         rng.beta(2, 5, n),
            "max_rt_error":         rng.beta(3, 5, n),
            "peer_agreement_rate":  rng.beta(4, 5, n),
            "historical_accuracy":  rng.beta(7, 2, n),
            "accuracy_std_dev":     rng.beta(3, 4, n),
            "report_consistency":   rng.beta(4, 5, n),
            "sudden_change_score":  rng.beta(3, 5, n),
            "ssl_accuracy":         rng.beta(7, 2, n),
            "uptime_deviation":     rng.beta(3, 5, n),
            "rt_consistency":       rng.beta(4, 5, n),
            "is_malicious":         np.ones(n, dtype=int),
        }
        return d

    def _boundary_overlap(n):
        """
        Samples drawn at the midpoint between honest and obvious-malicious
        Beta means, with a small variance added.  These sit right on the
        decision boundary — harder than stealthy attackers because every
        feature is at the hardest possible location simultaneously.
        """
        d = {}
        for f in FEATURE_COLS:
            mid = _midpoint(f)
            # Narrow normal centred at midpoint, clipped to [0,1]
            vals = rng.normal(loc=mid, scale=0.06, size=n)
            d[f] = np.clip(vals, 0.0, 1.0)
        d["is_malicious"] = np.ones(n, dtype=int)
        return d

    def _jitter_mimicry(n):
        """
        OOD A — jitter-mimicry.
        Inspired by failure_simulation.py simulate_node_churn / simulate_message_delay:
        a node that experiences churn shows honest *averages* but high temporal
        variance.  The adversarial version deliberately maximises jitter while
        keeping mean features indistinguishable from honest.

        Distinguishing feature: accuracy_std_dev and rt_consistency are drawn
        from the malicious range (high std, low consistency) while every other
        feature is drawn from the *honest* Beta distribution.
        NOT in training data — training stealthy only deviates on
        peer_agreement_rate and report_consistency.
        """
        d = {}
        for f, (a, b) in _HONEST_BETA.items():
            d[f] = rng.beta(a, b, n)

        # Override the two jitter features into the adversarial range
        # High std_dev  (opposite of honest Beta(1,9) → force toward Beta(6,2))
        d["accuracy_std_dev"] = rng.beta(6, 2, n)
        # Low rt_consistency  (opposite of honest Beta(8,2) → force toward Beta(2,8))
        d["rt_consistency"]   = rng.beta(2, 8, n)

        d["is_malicious"] = np.ones(n, dtype=int)
        return d

    def _latency_camouflage(n):
        """
        OOD B — latency-camouflage.
        Malicious nodes set avg_rt_error and max_rt_error near the honest mean
        (exploiting the high within-class variance of those features) while
        elevating sudden_change_score and uptime_deviation into a range that
        exists in neither obvious nor stealthy training malicious nodes.

        The tell: sudden_change_score ≈ 0.50 (vs honest ≈0.11, obvious ≈0.75)
        and uptime_deviation ≈ 0.55 (vs honest ≈0.14, obvious ≈0.71).
        NOT in training data.
        """
        d = {}
        for f, (a, b) in _HONEST_BETA.items():
            d[f] = rng.beta(a, b, n)

        # Blend rt-error features toward honest (override to honest Beta)
        d["avg_rt_error"] = rng.beta(1, 5, n)   # same as honest — camouflage
        d["max_rt_error"] = rng.beta(1, 4, n)   # same as honest — camouflage

        # Introduce mid-range anomaly in two features not used by stealthy attackers
        # sudden_change_score: honest ≈0.11, malicious obvious ≈0.75 → plant at ≈0.50
        d["sudden_change_score"] = rng.beta(4, 4, n)   # symmetric around 0.50
        # uptime_deviation: honest ≈0.14, malicious obvious ≈0.71 → plant at ≈0.55
        d["uptime_deviation"]    = rng.beta(5, 4, n)   # mean ≈ 0.56

        d["is_malicious"] = np.ones(n, dtype=int)
        return d

    def _gradual_drift(n):
        """
        OOD C — gradual-drift.
        Inspired by failure_simulation.py simulate_message_delay: a node that
        slowly degrades rather than suddenly turning malicious.

        Each feature is sampled from a normal distribution centred exactly at
        the midpoint between the honest and obvious-malicious Beta means,
        with a std-dev of 0.08 — wider than boundary_overlap to allow some
        samples to drift into either class's territory.  The result is a
        cluster of samples straddling the boundary in a way that changes
        smoothly over time (modelled here as random draw from a wider
        distribution centred at the boundary).
        NOT in training data — training has no mid-range honest-looking samples
        labelled malicious.
        """
        d = {}
        for f in FEATURE_COLS:
            mid = _midpoint(f)
            vals = rng.normal(loc=mid, scale=0.08, size=n)
            d[f] = np.clip(vals, 0.0, 1.0)
        d["is_malicious"] = np.ones(n, dtype=int)
        return d

    # ── Compose malicious population ──────────────────────────────────────────
    n_obvious    = int(n_malicious * 0.30)
    n_stealthy   = int(n_malicious * 0.20)
    n_sleeper    = int(n_malicious * 0.10)
    n_boundary   = int(n_malicious * 0.15)
    n_jitter     = int(n_malicious * 0.15)
    n_latency    = int(n_malicious * 0.05)
    n_drift      = n_malicious - n_obvious - n_stealthy - n_sleeper - \
                   n_boundary - n_jitter - n_latency  # absorb rounding

    parts_mal = [
        _obvious(n_obvious),
        _stealthy(n_stealthy),
        _sleeper(n_sleeper),
        _boundary_overlap(n_boundary),
        _jitter_mimicry(n_jitter),
        _latency_camouflage(n_latency),
        _gradual_drift(n_drift),
    ]

    # ── Honest population ─────────────────────────────────────────────────────
    honest = _honest(n_honest)

    # ── Concatenate all parts ─────────────────────────────────────────────────
    all_parts = [honest] + parts_mal
    combined = {k: np.concatenate([p[k] for p in all_parts]) for k in all_parts[0]}
    df = pd.DataFrame(combined)

    # ── Apply global measurement noise ────────────────────────────────────────
    # Simulates real-world sensor drift, quantisation error, and clock skew.
    # Applied AFTER label assignment so noise does not change ground truth.
    feat_vals = df[FEATURE_COLS].values.astype(float)
    noise = rng.normal(loc=0.0, scale=noise_sigma, size=feat_vals.shape)
    feat_vals = np.clip(feat_vals + noise, 0.0, 1.0)
    df[FEATURE_COLS] = feat_vals

    # ── Shuffle ───────────────────────────────────────────────────────────────
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df


# ── Standalone preview ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    df = generate_hard_dataset(n_honest=3000, n_malicious=1500, seed=99)
    total = len(df)
    n_mal = df["is_malicious"].sum()
    n_hon = total - n_mal

    print("=" * 60)
    print("  Hard Adversarial Evaluation Dataset — Preview")
    print("=" * 60)
    print(f"  Total samples   : {total}")
    print(f"  Honest          : {n_hon}  ({n_hon/total*100:.1f}%)")
    print(f"  Malicious       : {n_mal}  ({n_mal/total*100:.1f}%)")
    print()
    print("  Malicious breakdown (approximate):")
    print(f"    Obvious              : {int(n_mal*0.30)} (30%)")
    print(f"    Stealthy             : {int(n_mal*0.20)} (20%)")
    print(f"    Sleeper              : {int(n_mal*0.10)} (10%)")
    print(f"    Boundary-overlap     : {int(n_mal*0.15)} (15%)  ← harder")
    print(f"    Jitter-mimicry [OOD] : {int(n_mal*0.15)} (15%)  ← OOD A")
    print(f"    Latency-camouflage   : {int(n_mal*0.05)} ( 5%)  ← OOD B")
    print(f"    Gradual-drift        : remaining       ← OOD C")
    print()
    print("  Feature statistics (malicious vs honest):")
    print(f"  {'Feature':<25}  {'H_mean':>8}  {'M_mean':>8}  {'overlap':>8}")
    print("  " + "-" * 55)
    for f in FEATURE_COLS:
        h_m = df.loc[df["is_malicious"]==0, f].mean()
        m_m = df.loc[df["is_malicious"]==1, f].mean()
        # Rough overlap: how many malicious samples are within 1 std of honest mean
        h_std = df.loc[df["is_malicious"]==0, f].std()
        overlap_pct = (
            (df.loc[df["is_malicious"]==1, f]
               .between(h_m - h_std, h_m + h_std)
               .mean()) * 100
        )
        print(f"  {f:<25}  {h_m:>8.3f}  {m_m:>8.3f}  {overlap_pct:>7.1f}%")
