# Appendix: Detection-Layer Component Ablation

### 1. Prototype Feature Set and Experimental Setup
These experiments were run on the 13 behavioural features of the implemented prototype (accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, rt_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section 5.2.1.4 used for Table 5.8; the results therefore describe the relative behaviour of the model variants on the prototype's feature set and are not a re-evaluation of the reported pipeline.

These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; Table 5.8 remains the reported result of the integrated pipeline and the values are not directly comparable.

### [Table app_det_primary]: Table A.1: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (8,000 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 98.66 ± 0.28 | 97.28 ± 1.25 | 97.40 ± 1.42 | 97.33 ± 0.56 | 0.9989 ± 0.0004 |
| Random Forest (RF alone) | 99.91 ± 0.10 | 100.00 ± 0.00 | 99.65 ± 0.42 | 99.82 ± 0.21 | 1.0000 ± 0.0000 |
| RF + IF (Simple Average) | 99.88 ± 0.13 | 100.00 ± 0.00 | 99.50 ± 0.50 | 99.75 ± 0.25 | 0.9999 ± 0.0001 |
| Stacked Ensemble (Full) | 99.93 ± 0.08 | 100.00 ± 0.00 | 99.70 ± 0.33 | 99.85 ± 0.16 | 0.9982 ± 0.0033 |

### [Table app_det_primary_diff]: Table A.2: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.024 ± 0.054 | [-0.043, +0.091] | 1.000 | 0.37390 | -0.0017 ± 0.0033 | [-0.0058, +0.0023] | -1.193 | 0.29883 |
| Stacked minus IF alone | +2.522 ± 0.502 | [+1.899, +3.145] | 11.236 | 0.00036 | -0.0007 ± 0.0032 | [-0.0047, +0.0033] | -0.458 | 0.67065 |
| Stacked minus RF+IF Average | +0.102 ± 0.105 | [-0.029, +0.233] | 2.168 | 0.09605 | -0.0017 ± 0.0033 | [-0.0058, +0.0024] | -1.162 | 0.30981 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

Because the 95% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset. Furthermore, predictions agreement across test folds confirms that Random Forest and Stacked Ensemble assign identical binary classifications on 99.9875 % of the 8,000 primary evaluation instances.

### [Table app_det_hard]: Table A.3: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 84.89 ± 0.48 | 99.53 ± 0.49 | 54.93 ± 1.65 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.18 ± 0.29 | 99.39 ± 0.55 | 98.13 ± 0.90 | 98.76 ± 0.44 | 0.9989 ± 0.0009 |
| RF + IF (Simple Average) | 99.00 ± 0.35 | 99.86 ± 0.19 | 97.13 ± 1.10 | 98.48 ± 0.55 | 0.9986 ± 0.0011 |
| Stacked Ensemble (Full) | 99.22 ± 0.22 | 99.20 ± 0.88 | 98.47 ± 0.80 | 98.83 ± 0.33 | 0.9974 ± 0.0022 |

### [Table app_det_hard_diff]: Table A.4: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.072 ± 0.327 | [-0.333, +0.477] | 0.493 | 0.64781 | -0.0015 ± 0.0020 | [-0.0040, +0.0010] | -1.716 | 0.16135 |
| Stacked minus IF alone | +28.052 ± 1.484 | [+26.210, +29.894] | 42.280 | 0.00000 | +0.0164 ± 0.0036 | [+0.0119, +0.0208] | 10.241 | 0.00051 |
| Stacked minus RF+IF Average | +0.354 ± 0.571 | [-0.355, +1.063] | 1.387 | 0.23771 | -0.0012 ± 0.0018 | [-0.0034, +0.0010] | -1.512 | 0.20511 |

Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds.

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.
