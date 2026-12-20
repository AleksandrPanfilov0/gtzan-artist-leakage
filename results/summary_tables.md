# Experiment Summary Tables

## 1. Main Comparison (3-fold CV averaged per seed, reported as mean ± std across 3 seeds)

| Experiment | Runs | Test Accuracy (%) | Macro F1 (%) | Test Loss | ECE ↓ | Mean Conf (Wrong) | GPU Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core_random_clean` | 9 | 79.06 ± 0.74 | 78.97 ± 0.78 | 0.8674 ± 0.0210 | 0.1087 ± 0.0108 | 0.740 ± 0.018 | 21.3 |
| `core_random_full` | 9 | 81.01 ± 0.45 | 80.87 ± 0.53 | 0.7470 ± 0.0122 | 0.0934 ± 0.0019 | 0.726 ± 0.013 | 20.8 |
| `core_sturm_filtered` | 9 | 60.25 ± 1.05 | 59.94 ± 1.26 | 1.7199 ± 0.1229 | 0.2489 ± 0.0106 | 0.762 ± 0.009 | 21.0 |
| `specaug_random_full` | 9 | 81.51 ± 0.72 | 81.20 ± 0.70 | 0.6841 ± 0.0107 | 0.0894 ± 0.0027 | 0.728 ± 0.004 | 21.4 |
| `specaug_sturm_filtered` | 9 | 63.18 ± 1.96 | 62.85 ± 2.04 | 1.4550 ± 0.0634 | 0.2116 ± 0.0168 | 0.738 ± 0.008 | 20.9 |

**Core Δ (Random Full − Sturm Filtered):** `+20.76` percentage points.
**Decomposition:** Fault/duplicate removal = `+1.96` pp; Pure artist/album leakage = `+18.80` pp.
**SpecAugment Δ (Random Full + SA − Sturm Filtered + SA):** `+18.34` percentage points.

## 2. Per-Class F1 Drop (H1: Random Full vs. Sturm Filtered)

| Genre | Random Full F1 (%) | Sturm Filtered F1 (%) | Δ F1 (pp) |
|---|---:|---:|---:|
| blues | 86.00 ± 0.72 | 46.87 ± 4.09 | +39.13 |
| reggae | 76.75 ± 1.10 | 41.12 ± 12.38 | +35.62 |
| rock | 58.55 ± 2.19 | 25.34 ± 1.92 | +33.20 |
| country | 78.15 ± 1.18 | 47.62 ± 5.89 | +30.53 |
| disco | 75.53 ± 1.83 | 50.22 ± 3.97 | +25.31 |
| jazz | 86.88 ± 1.12 | 66.77 ± 1.20 | +20.11 |
| hiphop | 83.42 ± 1.63 | 75.07 ± 3.93 | +8.35 |
| metal | 90.59 ± 0.85 | 82.64 ± 3.17 | +7.95 |
| classical | 92.63 ± 0.62 | 86.41 ± 1.79 | +6.22 |
| pop | 80.23 ± 1.26 | 77.34 ± 0.57 | +2.89 |
