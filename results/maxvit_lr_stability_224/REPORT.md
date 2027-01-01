# SEEDRA — Controlled MaxViT-Tiny Backbone-LR Stability Study (224 px, Development Validation)

> **Scope:** Development validation only (`classification_v4_burst_70_15_15`, `n=757`, `32` burst groups). Single intervention: MaxViT-Tiny peak backbone LR `2.5e-5 → 1.25e-5` (head LR `5e-4` unchanged) across seeds `42`, `43`, `44`. Fixed 3-SEEDRA base ensemble (`233` routed predicted licensed Usta images; `524` predictions strictly unchanged). No internal test or external photo access.
> **Caveats:** Results are measured on the same `757` development validation images (3 training seeds only). Check `bg13_c2_n093` (`n=93`, containing all `48` red good licensed Usta images) separately — gains concentrated in one group do not establish independent generalization.

## 1. Locked Development Decision (Primary: New 6-Checkpoint Probability Mean): **FAIL (RETAIN ORIGINAL SEEDRA REFERENCE)**
- **Correct ≥ 697 / 757:** `PASS` — `702/757` (old 6-ckpt mean `691/757`, Δ `+11`)
- **Defective called good ≤ 18 / 250:** `FAIL` — `27/250` (old `18/250`, Δ `+9`)
- **Macro-F1 ≥ original 6-ckpt mean (`0.8974611765`):** `PASS` — `0.9120910713` (unrounded Δ `+0.0146298948`)
- **Paired 10k group-bootstrap 95% CIs (New 6-ckpt mean − Old 6-ckpt mean):** ΔAcc `+1.45 pp` (`[-2.12, +5.14] pp`), ΔMacro-F1 `+1.46 pp` (`[-4.69, +2.95] pp`).
- **Paired 10k group-bootstrap 95% CIs (New 6-ckpt mean − 3-SEEDRA alone):** ΔAcc `+3.30 pp` (`[-2.38, +9.69] pp`), ΔMacro-F1 `+3.39 pp` (`[-5.58, +5.65] pp`).

## 2. Primary Comparison (Fixed 3-SEEDRA Base Ensemble)
| System | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-SEEDRA alone (unchanged reference) | 3 | 677/757 (89.43%) | 0.878212 | 18/250 | 54/507 | 0/48 | 81/81 | 45/93 | 632/664 (95.18%) |
| Old 6-ckpt mean (3-SEEDRA + 3 MaxViT @ 2.5e-5) | 6 | 691/757 (91.28%) | 0.897461 | 18/250 | 40/507 | 15/48 | 79/81 | 59/93 | 632/664 (95.18%) |
| **New 6-ckpt mean (3-SEEDRA + 3 MaxViT @ 1.25e-5)** | 6 | 702/757 (92.73%) | 0.912091 | 27/250 | 20/507 | 36/48 | 75/81 | 79/93 | 623/664 (93.83%) |

- **Group concentration (New 6-ckpt mean vs 3-SEEDRA):** inside `bg13_c2_n093` `45 → 79` (`+34`); outside `bg13_c2_n093` `632 → 623/664` (`-9`); groups W/L/T `1/4/27`.
- **New vs Old 6-ckpt mean transitions:** fixed `+22`, lost `-11` (net `+11`).

## 3. Seed-to-Seed Stability Check (Individual MaxViT Substituted Into Fixed 3-SEEDRA Base)
| Specialist (Substituted Into Fixed 3-SEEDRA) | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original MaxViT s42 (2.5e-5) | 4 | 703/757 (92.87%) | 0.912709 | 20/250 | 26/507 | 30/48 | 77/81 | 73/93 | 630/664 (94.88%) |
| Original MaxViT s43 (2.5e-5) | 4 | 691/757 (91.28%) | 0.900447 | 46/250 | 12/507 | 44/48 | 63/81 | 87/93 | 604/664 (90.96%) |
| Original MaxViT s44 (2.5e-5) | 4 | 679/757 (89.70%) | 0.880283 | 16/250 | 54/507 | 1/48 | 81/81 | 45/93 | 634/664 (95.48%) |
| **New MaxViT s42 (1.25e-5)** | 4 | 705/757 (93.13%) | 0.915529 | 27/250 | 17/507 | 39/48 | 75/81 | 82/93 | 623/664 (93.83%) |
| **New MaxViT s43 (1.25e-5)** | 4 | 696/757 (91.94%) | 0.904485 | 22/250 | 31/507 | 25/48 | 79/81 | 68/93 | 628/664 (94.58%) |
| **New MaxViT s44 (1.25e-5)** | 4 | 693/757 (91.55%) | 0.902540 | 40/250 | 16/507 | 40/48 | 61/81 | 83/93 | 610/664 (91.87%) |

### Across-Seed Spread & Specialist Vote Disagreement
| Metric | Original MaxViT (`2.5e-5`) | New MaxViT (`1.25e-5`) |
|---|---:|---:|
| Per-seed routed accuracy mean ± SD | `91.28% ± 1.585 pp` | `92.21% ± 0.825 pp` |
| Per-seed routed Macro-F1 mean ± SD | `0.8978 ± 0.0164` | `0.9075 ± 0.0070` |
| Per-seed Bad→Good mean ± SD | `27.33 ± 16.29` | `29.67 ± 9.29` |
| Per-seed Red Good (/48) mean ± SD | `25.00 ± 21.93` | `34.67 ± 8.39` |
| 3-seed specialist vote disagreement on 233 routed | `78/233` (`33.5%`) | `47/233` (`20.2%`) |
| 3-seed specialist vote disagreement on 48 red good | `43/48` (`89.6%`) | `18/48` (`37.5%`) |

*Note: Reduced specialist disagreement does not by itself imply better generalization — a more consistent specialist can still be consistently wrong.*

### Standalone MaxViT-Tiny Diagnostics (Red Licensed Usta Quality Ranking)
| Model | Correct / 757 | Macro-F1 | Red Usta Quality AUROC | Red Good Median `p(bad)` | Red Bad Median `p(bad)` |
|---|---:|---:|---:|---:|---:|
| Original MaxViT s42 (2.5e-5) | 650/757 | 0.8154 | 0.9375 | 38.3% | 97.6% |
| Original MaxViT s43 (2.5e-5) | 631/757 | 0.8054 | 0.8729 | 32.1% | 71.2% |
| Original MaxViT s44 (2.5e-5) | 661/757 | 0.8416 | 0.9372 | 99.4% | 100.0% |
| **New MaxViT s42 (1.25e-5)** | 643/757 | 0.8048 | 0.9306 | 30.0% | 96.0% |
| **New MaxViT s43 (1.25e-5)** | 625/757 | 0.7855 | 0.9120 | 48.0% | 97.0% |
| **New MaxViT s44 (1.25e-5)** | 637/757 | 0.8131 | 0.8951 | 27.9% | 68.8% |

## 4. Exploratory Majority Vote (Reported Separately — Does Not Override Primary Decision)
| Exploratory Majority-Vote System | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3-MaxViT majority vote (exploratory) | 6 | 705/757 (93.13%) | 0.915085 | 20/250 | 24/507 | 30/48 | 77/81 | 75/93 | 630/664 (94.88%) |
| New 3-MaxViT majority vote (exploratory) | 6 | 701/757 (92.60%) | 0.911003 | 28/250 | 20/507 | 36/48 | 74/81 | 79/93 | 622/664 (93.67%) |

## 5. Reproduction Instructions
```bash
python scripts/studies/maxvit_lr_stability.py --dry-run
python scripts/studies/maxvit_lr_stability.py
python scripts/studies/maxvit_lr_stability.py --report-only
```
