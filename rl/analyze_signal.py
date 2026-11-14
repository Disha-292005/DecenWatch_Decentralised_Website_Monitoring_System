"""
rl/analyze_signal.py

Signal analysis and separability audit across all attack archetypes.
Builds 60-epoch caches for TRAIN and HELDOUT attacks (40 scenarios per attack type),
computes raw score statistics, ROC-AUC (malicious vs honest, malicious vs flaky),
and detection delay under default parameters.
"""

import os
import sys
import time
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks import (
    ScenarioSpec,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
)
from rl.cache import build_cache_parallel, load_cache, DEFAULT_CACHE_DIR

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None


def compute_quarantine_epoch(
    raw_series: np.ndarray,
    alpha: float = 0.30,
    quarantine_threshold: float = 0.38,
) -> Optional[int]:
    """
    Replicates exact EWMA smoothing (file: ml_consensus_engine.py:794-796)
    with prior=1.0 and finds the first epoch (1-indexed) where rep <= quarantine_threshold.
    """
    prior = 1.0
    for ep_idx, r in enumerate(raw_series):
        rep = alpha * float(r) + (1.0 - alpha) * prior
        prior = rep
        # In ml_consensus_engine.py:539-542: if rep > 0.38 -> MONITORING; elif rep > 0.20 -> QUARANTINE
        if rep <= quarantine_threshold:
            return ep_idx + 1
    return None


def generate_specs_for_analysis(n_per_type: int = 40, epochs: int = 60, N: int = 20) -> List[ScenarioSpec]:
    """
    Generates 40 scenario specifications per attack type in TRAIN and HELDOUT sets.
    """
    specs = []

    # 1. TRAIN_ATTACKS
    train_seed_base = list(TRAIN_SEEDS)[0]
    for type_idx, attack in enumerate(TRAIN_ATTACKS):
        for i in range(n_per_type):
            seed = train_seed_base + (type_idx * n_per_type) + i
            params = {}
            if attack == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif attack == "flapping":
                params = {"flap_interval": 1}
            elif attack == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif attack == "flaky":
                params = {"flaky_dropout": 0.20}

            specs.append(
                ScenarioSpec(
                    N=N,
                    epochs=epochs,
                    attack_type=attack,
                    malicious_ratio=(0.0 if attack in ("honest_only", "flaky") else 0.20),
                    flaky_ratio=(0.30 if attack == "flaky" else 0.15),
                    attack_params=params,
                    seed=seed,
                )
            )

    # 2. HELDOUT_ATTACKS
    heldout_seed_base = list(HELDOUT_SEEDS)[0]
    for type_idx, attack in enumerate(HELDOUT_ATTACKS):
        for i in range(n_per_type):
            seed = heldout_seed_base + (type_idx * n_per_type) + i
            params = {}
            if attack == "collusion":
                params = {"wake_epoch": 5}
            elif attack == "onoff":
                params = {"off_epochs": 5, "on_epochs": 5}

            specs.append(
                ScenarioSpec(
                    N=N,
                    epochs=epochs,
                    attack_type=attack,
                    malicious_ratio=0.20,
                    flaky_ratio=0.15,
                    attack_params=params,
                    seed=seed,
                )
            )

    return specs


def analyze_signal(specs: List[ScenarioSpec], n_workers: int = 8) -> Dict[str, Any]:
    """
    Builds caches and evaluates raw ML scores, AUC, and quarantine onset.
    """
    print(f"[1/3] Building / checking cache for {len(specs)} scenarios ({n_workers} workers)...")
    t0 = time.perf_counter()
    paths = build_cache_parallel(specs, n_workers=n_workers, overwrite=False)
    t_elapsed = time.perf_counter() - t0
    print(f"      Cache complete in {t_elapsed:.1f}s ({len(paths)} scenarios ready).\n")

    # Group specs by attack_type
    specs_by_attack: Dict[str, List[ScenarioSpec]] = {}
    for s in specs:
        specs_by_attack.setdefault(s.attack_type, []).append(s)

    report_data = {}

    print("[2/3] Analyzing telemetry distributions and signal separability...")
    for attack_type, attack_specs in specs_by_attack.items():
        honest_raws = []
        flaky_raws = []
        mal_raws = []

        # Per-node average raw scores post-onset for AUC
        node_avg_scores = []
        node_labels_mal = []  # 1 for mal, 0 for honest
        node_labels_mal_vs_flaky = []
        scores_mal_vs_flaky = []

        first_quarantine_epochs = []

        for spec in attack_specs:
            data = load_cache(spec)
            raw = data["raw_scores"]  # shape (epochs, N)
            roles = data["roles"]
            is_mal = data["is_malicious"]
            onsets = data["attack_onset_epochs"]
            n_epochs, n_nodes = raw.shape

            for col in range(n_nodes):
                role = roles[col]
                node_is_mal = is_mal[col]
                onset = onsets[col] if onsets[col] > 0 else 1

                # All raw scores across epochs
                node_raw = raw[:, col]

                if role == "honest":
                    honest_raws.extend(node_raw.tolist())
                    # Post-onset equivalent (all epochs)
                    node_avg = float(np.mean(node_raw))
                    node_avg_scores.append(node_avg)
                    node_labels_mal.append(0)

                elif role == "flaky":
                    flaky_raws.extend(node_raw.tolist())
                    node_avg = float(np.mean(node_raw))
                    scores_mal_vs_flaky.append(node_avg)
                    node_labels_mal_vs_flaky.append(0)

                elif node_is_mal:
                    # Malicious: compute raw post-onset
                    post_onset_raw = raw[onset - 1 :, col] if onset <= n_epochs else raw[:, col]
                    mal_raws.extend(post_onset_raw.tolist())

                    node_avg = float(np.mean(post_onset_raw))
                    node_avg_scores.append(node_avg)
                    node_labels_mal.append(1)

                    scores_mal_vs_flaky.append(node_avg)
                    node_labels_mal_vs_flaky.append(1)

                    # First quarantine epoch under defaults
                    q_ep = compute_quarantine_epoch(raw[:, col], alpha=0.30, quarantine_threshold=0.38)
                    if q_ep is not None:
                        first_quarantine_epochs.append(q_ep)

        # Compute ROC-AUC (lower raw score = more malicious -> invert sign for AUC)
        auc_mal_vs_hon = np.nan
        if roc_auc_score is not None and len(set(node_labels_mal)) == 2:
            auc_mal_vs_hon = float(roc_auc_score(node_labels_mal, -np.array(node_avg_scores)))

        auc_mal_vs_flaky = np.nan
        if roc_auc_score is not None and len(set(node_labels_mal_vs_flaky)) == 2:
            auc_mal_vs_flaky = float(roc_auc_score(node_labels_mal_vs_flaky, -np.array(scores_mal_vs_flaky)))

        report_data[attack_type] = {
            "honest_mean": float(np.mean(honest_raws)) if honest_raws else np.nan,
            "honest_median": float(np.median(honest_raws)) if honest_raws else np.nan,
            "flaky_mean": float(np.mean(flaky_raws)) if flaky_raws else np.nan,
            "flaky_median": float(np.median(flaky_raws)) if flaky_raws else np.nan,
            "mal_mean": float(np.mean(mal_raws)) if mal_raws else np.nan,
            "mal_median": float(np.median(mal_raws)) if mal_raws else np.nan,
            "auc_mal_vs_hon": auc_mal_vs_hon,
            "auc_mal_vs_flaky": auc_mal_vs_flaky,
            "median_quarantine_epoch": float(np.median(first_quarantine_epochs)) if first_quarantine_epochs else np.nan,
            "quarantined_pct": (len(first_quarantine_epochs) / max(1, sum(1 for y in node_labels_mal if y == 1))) * 100.0,
        }

    return report_data


def print_summary_table(report_data: Dict[str, Any]):
    print("=" * 115)
    print(f"{'Attack Archetype':<16} | {'Split':<7} | {'Honest Raw':<13} | {'Flaky Raw':<13} | {'Mal Raw':<13} | {'AUC Mal-Hon':<11} | {'AUC Mal-Flak':<12} | {'1st Quarantine Ep':<18}")
    print(f"{'':<16} | {'':<7} | {'(mean/med)':<13} | {'(mean/med)':<13} | {'(mean/med)':<13} | {'':<11} | {'':<12} | {'(med / % quarantined)'}")
    print("-" * 115)

    all_attacks = TRAIN_ATTACKS + HELDOUT_ATTACKS
    for att in all_attacks:
        if att not in report_data:
            continue
        d = report_data[att]
        split = "TRAIN" if att in TRAIN_ATTACKS else "HELDOUT"

        hon_str = f"{d['honest_mean']:.2f} / {d['honest_median']:.2f}" if not np.isnan(d['honest_mean']) else "N/A"
        flak_str = f"{d['flaky_mean']:.2f} / {d['flaky_median']:.2f}" if not np.isnan(d['flaky_mean']) else "N/A"
        mal_str = f"{d['mal_mean']:.2f} / {d['mal_median']:.2f}" if not np.isnan(d['mal_mean']) else "N/A"

        auc_h_str = f"{d['auc_mal_vs_hon']:.3f}" if not np.isnan(d['auc_mal_vs_hon']) else "N/A"
        auc_f_str = f"{d['auc_mal_vs_flaky']:.3f}" if not np.isnan(d['auc_mal_vs_flaky']) else "N/A"

        flag_h = " [!FLAG < 0.6]" if (not np.isnan(d['auc_mal_vs_hon']) and d['auc_mal_vs_hon'] < 0.6) else ""
        flag_f = " [!FLAG < 0.6]" if (not np.isnan(d['auc_mal_vs_flaky']) and d['auc_mal_vs_flaky'] < 0.6) else ""

        if not np.isnan(d["median_quarantine_epoch"]):
            q_str = f"Epoch {d['median_quarantine_epoch']:.0f} ({d['quarantined_pct']:.0f}%)"
        else:
            q_str = f"Never ({d['quarantined_pct']:.0f}%)"

        print(f"{att:<16} | {split:<7} | {hon_str:<13} | {flak_str:<13} | {mal_str:<13} | {auc_h_str + flag_h:<11} | {auc_f_str + flag_f:<12} | {q_str:<18}")

    print("=" * 115)


def main():
    print("=" * 115)
    print("DECENWATCH STEP 0: SIGNAL & SEPARABILITY AUDIT (60 EPOCHS, N=20, 280 SCENARIOS)")
    print("=" * 115)

    specs = generate_specs_for_analysis(n_per_type=40, epochs=60, N=20)
    print(f"Generated {len(specs)} scenario specifications ({len(TRAIN_ATTACKS)} train + {len(HELDOUT_ATTACKS)} held-out x 40).")

    # Use 8 workers to build caches efficiently
    report_data = analyze_signal(specs, n_workers=8)
    print_summary_table(report_data)


if __name__ == "__main__":
    main()

