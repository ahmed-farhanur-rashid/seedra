# SEEDRA — Eight-Model Single-Seed Internal Grouped Test Comparison (v4, n = 758)

> **Single-Seed Internal Grouped Benchmark Disclosure:** Seed 42 only (`seedra_224_burst_70_15_15_v2`), evaluated on `classification_v4_burst_70_15_15` (`n = 758` across `27` whole burst groups; test ID fingerprint `9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc`; `3/758` original-RGB localization fallbacks retained in denominator). This comparison follows inspection of the prior v4 internal test evaluation (`results/internal_test_224/`). Split audit records **`61` historical preprocessing references in test**. External generalization remains unknown; Ujjal's external collection remains sealed. Historical v2 ledger (`outputs/confirmatory/`) untouched.

## 1. Eight-Model Single-Seed Comparison Table (Original Order, `n = 758`)
| # | Model | Source | Val Acc (`n=757`) | Test Correct / 758 | Test Acc | Macro-F1 | Balanced Acc | Lic / Crop / Qual Acc |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **SEEDRA (ConvNeXt-Tiny)** (`seedra`) | Reused | 673/757 (88.90%) | **650/758** | **85.75%** | **0.7653** | 76.44% | 96.97% / 95.65% / 89.97% |
| 2 | **ConvNeXt-Tiny** (`convnext_tiny`) | Evaluated | 657/757 (86.79%) | **658/758** | **86.81%** | **0.7737** | 76.63% | 98.42% / 97.63% / 89.97% |
| 3 | **DenseNet-201** (`densenet201`) | Evaluated | 644/757 (85.07%) | **624/758** | **82.32%** | **0.7199** | 70.98% | 97.36% / 94.46% / 89.18% |
| 4 | **ResNet-50** (`resnet50`) | Evaluated | 609/757 (80.45%) | **564/758** | **74.41%** | **0.6103** | 60.43% | 93.27% / 91.56% / 83.77% |
| 5 | **EfficientNetV2-S** (`tf_efficientnetv2_s`) | Evaluated | 623/757 (82.30%) | **646/758** | **85.22%** | **0.7519** | 74.70% | 98.55% / 94.20% / 91.29% |
| 6 | **DeiT-Small** (`deit_small_patch16_224`) | Evaluated | 633/757 (83.62%) | **623/758** | **82.19%** | **0.6997** | 71.47% | 98.81% / 91.69% / 90.50% |
| 7 | **Swin-Tiny** (`swin_tiny_patch4_window7_224`) | Evaluated | 643/757 (84.94%) | **674/758** | **88.92%** | **0.8085** | 79.44% | 99.21% / 97.89% / 91.82% |
| 8 | **MaxViT-Tiny** (`maxvit_tiny_tf_224`) | Reused | 650/757 (85.87%) | **649/758** | **85.62%** | **0.7545** | 75.09% | 97.63% / 93.93% / 91.29% |

- **SEEDRA Rank on Test Accuracy:** `3/8` (`650/758`, `85.75%`).
- **SEEDRA Rank on Test Macro-F1:** `3/8` (`0.765304`).
- **Protocol note:** No checkpoint selection or tuning was performed using test scores; ranks alone do not establish statistical superiority.

## 2. Quality Error Analysis & Defective Kumra Acceptance (`n = 75`)
| Model | Bad → Good / 269 | Good → Bad / 489 | Defective Kumra Accepted Good / 75 (`c1 /30`, `c5 /45`) |
|---|---:|---:|---:|
| SEEDRA (ConvNeXt-Tiny) | 74/269 (27.51%) | 2/489 (0.41%) | **43/75** (57.33%) (`c1`: 16/30, `c5`: 27/45) |
| ConvNeXt-Tiny | 72/269 (26.77%) | 4/489 (0.82%) | **42/75** (56.00%) (`c1`: 15/30, `c5`: 27/45) |
| DenseNet-201 | 66/269 (24.54%) | 16/489 (3.27%) | **27/75** (36.00%) (`c1`: 14/30, `c5`: 13/45) |
| ResNet-50 | 93/269 (34.57%) | 30/489 (6.13%) | **28/75** (37.33%) (`c1`: 18/30, `c5`: 10/45) |
| EfficientNetV2-S | 44/269 (16.36%) | 22/489 (4.50%) | **30/75** (40.00%) (`c1`: 18/30, `c5`: 12/45) |
| DeiT-Small | 63/269 (23.42%) | 9/489 (1.84%) | **40/75** (53.33%) (`c1`: 17/30, `c5`: 23/45) |
| Swin-Tiny | 58/269 (21.56%) | 4/489 (0.82%) | **31/75** (41.33%) (`c1`: 16/30, `c5`: 15/45) |
| MaxViT-Tiny | 59/269 (21.93%) | 7/489 (1.43%) | **40/75** (53.33%) (`c1`: 19/30, `c5`: 21/45) |

- **Cross-architecture defect misses:** Across all 8 models, mean defective-called-good is `66.12/269` (range `44–93`); **`20/269`** defective seeds were accepted as good by **all 8 architectures** (`35/269` by ≥ 6 models, `62/269` by ≥ 4 models).
- **Defective Kumra specifically (`75` total = `30` c1 + `45` c5):** Mean accepted as good is **`35.12/75`** (range `27–43`); **`19/75`** were accepted as good by **all 8 models** (`29/75` by ≥ 6 models, `37/75` by ≥ 4 models). Defective Kumra misses are therefore pervasive across all tested architectures rather than isolated to SEEDRA.

## 3. Paired SEEDRA Minus Baseline Comparisons (10,000 Common Whole-Group Draws, Seed 42)
- **Test burst groups per true joint class (`27` total):** `c0`=6, `c1`=8, `c2`=2, `c3`=4, `c4`=2, `c5`=2, `c6`=2, `c7`=1. **Single-group flag:** Class 7 (`unlicensed/usta/bad`, `n=65`) has only **1 test burst group (`tg_27`)**, yielding zero within-class bootstrap variance; treat all intervals below as **descriptive**.
- **Same-backbone highlight (`SEEDRA − ConvNeXt-Tiny`):** Net `-8` images (`+23` / `−31`), ΔAcc `-1.06 pp` (`[-2.97, +0.85]`), ΔMacro-F1 `-0.84 pp` (`[-3.44, +3.14]`), ΔBad→Good rate `+0.74 pp` (`[-1.63, +5.00]`), Group W/L/T `4/8/15`.

| Contrast (`SEEDRA − Baseline`) | Corrected / Lost (Net) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T |
|---|---:|---|---|---|---:|
| SEEDRA − ConvNeXt-Tiny | +23 / −31 (-8) | `-1.06 pp` (`[-2.97, +0.85]`) | `-0.84 pp` (`[-3.44, +3.14]`) | `+0.74 pp` (`[-1.63, +5.00]`) | 4/8/15 |
| SEEDRA − DenseNet-201 | +57 / −31 (+26) | `+3.43 pp` (`[+1.45, +7.28]`) | `+4.54 pp` (`[+1.23, +12.58]`) | `+2.97 pp` (`[-6.91, +13.79]`) | 12/4/11 |
| SEEDRA − ResNet-50 | +115 / −29 (+86) | `+11.35 pp` (`[+7.16, +19.00]`) | `+15.50 pp` (`[+10.18, +23.83]`) | `-7.06 pp` (`[-19.40, +2.69]`) | 16/4/7 |
| SEEDRA − EfficientNetV2-S | +52 / −48 (+4) | `+0.53 pp` (`[-2.27, +2.61]`) | `+1.34 pp` (`[-1.74, +6.82]`) | `+11.15 pp` (`[+3.24, +20.32]`) | 12/8/7 |
| SEEDRA − DeiT-Small | +59 / −32 (+27) | `+3.56 pp` (`[+1.53, +6.42]`) | `+6.56 pp` (`[+4.08, +11.10]`) | `+4.09 pp` (`[-1.13, +12.02]`) | 11/6/10 |
| SEEDRA − Swin-Tiny | +20 / −44 (-24) | `-3.17 pp` (`[-7.03, -0.13]`) | `-4.32 pp` (`[-7.81, +4.15]`) | `+5.95 pp` (`[-1.54, +13.69]`) | 6/8/13 |
| SEEDRA − MaxViT-Tiny | +42 / −41 (+1) | `+0.13 pp` (`[-3.37, +4.38]`) | `+1.08 pp` (`[-2.76, +7.72]`) | `+5.58 pp` (`[-1.16, +12.79]`) | 11/8/8 |

## 4. Per-Class Recall (%) & Confusion Matrices
| Model | c0 (n=189) | c1 (n=30) | c2 (n=62) | c3 (n=129) | c4 (n=51) | c5 (n=45) | c6 (n=187) | c7 (n=65) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SEEDRA (ConvNeXt-Tiny) | 94.2% | 46.7% | 98.4% | 83.7% | 96.1% | 35.6% | 100.0% | 56.9% |
| ConvNeXt-Tiny | 97.9% | 50.0% | 98.4% | 90.7% | 96.1% | 33.3% | 98.9% | 47.7% |
| DenseNet-201 | 94.7% | 30.0% | 93.5% | 80.6% | 82.4% | 46.7% | 98.4% | 41.5% |
| ResNet-50 | 95.2% | 13.3% | 83.9% | 65.9% | 64.7% | 42.2% | 93.6% | 24.6% |
| EfficientNetV2-S | 96.8% | 26.7% | 91.9% | 86.8% | 80.4% | 44.4% | 93.6% | 76.9% |
| DeiT-Small | 97.4% | 33.3% | 96.8% | 80.6% | 94.1% | 46.7% | 95.2% | 27.7% |
| Swin-Tiny | 98.9% | 36.7% | 98.4% | 93.8% | 94.1% | 64.4% | 98.4% | 50.8% |
| MaxViT-Tiny | 100.0% | 26.7% | 88.7% | 77.5% | 92.2% | 51.1% | 98.4% | 66.2% |

#### Confusion Matrix — SEEDRA (ConvNeXt-Tiny) (`seedra`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 178 | 1 | 3 | 0 | 5 | 0 | 2 | 0 | 189 | 94.18% |
| `c1` ['licensed', 'kumra', 'bad'] | 12 | 14 | 1 | 0 | 3 | 0 | 0 | 0 | 30 | 46.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 62 | 98.39% |
| `c3` ['licensed', 'usta', 'bad'] | 0 | 2 | 7 | 108 | 6 | 1 | 2 | 3 | 129 | 83.72% |
| `c4` ['unlicensed', 'kumra', 'good'] | 1 | 0 | 0 | 0 | 49 | 1 | 0 | 0 | 51 | 96.08% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 24 | 16 | 3 | 2 | 45 | 35.56% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 187 | 0 | 187 | 100.00% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 12 | 16 | 37 | 65 | 56.92% |

#### Confusion Matrix — ConvNeXt-Tiny (`convnext_tiny`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 185 | 2 | 1 | 0 | 1 | 0 | 0 | 0 | 189 | 97.88% |
| `c1` ['licensed', 'kumra', 'bad'] | 14 | 15 | 1 | 0 | 0 | 0 | 0 | 0 | 30 | 50.00% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 62 | 98.39% |
| `c3` ['licensed', 'usta', 'bad'] | 0 | 0 | 3 | 117 | 1 | 2 | 0 | 6 | 129 | 90.70% |
| `c4` ['unlicensed', 'kumra', 'good'] | 2 | 0 | 0 | 0 | 49 | 0 | 0 | 0 | 51 | 96.08% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 26 | 15 | 1 | 3 | 45 | 33.33% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 185 | 2 | 187 | 98.93% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 8 | 26 | 31 | 65 | 47.69% |

#### Confusion Matrix — DenseNet-201 (`densenet201`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 179 | 4 | 2 | 3 | 1 | 0 | 0 | 0 | 189 | 94.71% |
| `c1` ['licensed', 'kumra', 'bad'] | 14 | 9 | 0 | 7 | 0 | 0 | 0 | 0 | 30 | 30.00% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 58 | 0 | 0 | 0 | 2 | 1 | 62 | 93.55% |
| `c3` ['licensed', 'usta', 'bad'] | 0 | 0 | 9 | 104 | 0 | 2 | 1 | 13 | 129 | 80.62% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 0 | 0 | 42 | 4 | 4 | 1 | 51 | 82.35% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 11 | 21 | 2 | 11 | 45 | 46.67% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 184 | 3 | 187 | 98.40% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 9 | 29 | 27 | 65 | 41.54% |

#### Confusion Matrix — ResNet-50 (`resnet50`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 180 | 2 | 1 | 4 | 1 | 0 | 1 | 0 | 189 | 95.24% |
| `c1` ['licensed', 'kumra', 'bad'] | 16 | 4 | 0 | 7 | 2 | 1 | 0 | 0 | 30 | 13.33% |
| `c2` ['licensed', 'usta', 'good'] | 0 | 1 | 52 | 0 | 0 | 0 | 9 | 0 | 62 | 83.87% |
| `c3` ['licensed', 'usta', 'bad'] | 2 | 2 | 9 | 85 | 8 | 3 | 5 | 15 | 129 | 65.89% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 2 | 0 | 33 | 7 | 5 | 4 | 51 | 64.71% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 1 | 1 | 0 | 2 | 8 | 19 | 1 | 13 | 45 | 42.22% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 175 | 12 | 187 | 93.58% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 8 | 41 | 16 | 65 | 24.62% |

#### Confusion Matrix — EfficientNetV2-S (`tf_efficientnetv2_s`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 183 | 2 | 1 | 1 | 1 | 0 | 1 | 0 | 189 | 96.83% |
| `c1` ['licensed', 'kumra', 'bad'] | 18 | 8 | 0 | 4 | 0 | 0 | 0 | 0 | 30 | 26.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 57 | 2 | 0 | 0 | 2 | 0 | 62 | 91.94% |
| `c3` ['licensed', 'usta', 'bad'] | 1 | 2 | 9 | 112 | 0 | 0 | 0 | 5 | 129 | 86.82% |
| `c4` ['unlicensed', 'kumra', 'good'] | 1 | 0 | 0 | 0 | 41 | 1 | 4 | 4 | 51 | 80.39% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 1 | 11 | 20 | 1 | 12 | 45 | 44.44% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 175 | 12 | 187 | 93.58% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 11 | 4 | 50 | 65 | 76.92% |

#### Confusion Matrix — DeiT-Small (`deit_small_patch16_224`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 184 | 3 | 0 | 1 | 1 | 0 | 0 | 0 | 189 | 97.35% |
| `c1` ['licensed', 'kumra', 'bad'] | 17 | 10 | 0 | 3 | 0 | 0 | 0 | 0 | 30 | 33.33% |
| `c2` ['licensed', 'usta', 'good'] | 2 | 0 | 60 | 0 | 0 | 0 | 0 | 0 | 62 | 96.77% |
| `c3` ['licensed', 'usta', 'bad'] | 0 | 5 | 15 | 104 | 1 | 3 | 1 | 0 | 129 | 80.62% |
| `c4` ['unlicensed', 'kumra', 'good'] | 2 | 0 | 0 | 0 | 48 | 1 | 0 | 0 | 51 | 94.12% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 1 | 0 | 0 | 0 | 22 | 21 | 0 | 1 | 45 | 46.67% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 5 | 1 | 178 | 3 | 187 | 95.19% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 41 | 6 | 18 | 65 | 27.69% |

#### Confusion Matrix — Swin-Tiny (`swin_tiny_patch4_window7_224`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 187 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 189 | 98.94% |
| `c1` ['licensed', 'kumra', 'bad'] | 16 | 11 | 0 | 3 | 0 | 0 | 0 | 0 | 30 | 36.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 62 | 98.39% |
| `c3` ['licensed', 'usta', 'bad'] | 0 | 0 | 5 | 121 | 0 | 0 | 0 | 3 | 129 | 93.80% |
| `c4` ['unlicensed', 'kumra', 'good'] | 2 | 0 | 0 | 0 | 48 | 1 | 0 | 0 | 51 | 94.12% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 15 | 29 | 0 | 1 | 45 | 64.44% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 184 | 3 | 187 | 98.40% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 10 | 22 | 33 | 65 | 50.77% |

#### Confusion Matrix — MaxViT-Tiny (`maxvit_tiny_tf_224`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 189 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 189 | 100.00% |
| `c1` ['licensed', 'kumra', 'bad'] | 17 | 8 | 2 | 3 | 0 | 0 | 0 | 0 | 30 | 26.67% |
| `c2` ['licensed', 'usta', 'good'] | 4 | 0 | 55 | 0 | 0 | 0 | 3 | 0 | 62 | 88.71% |
| `c3` ['licensed', 'usta', 'bad'] | 6 | 7 | 2 | 100 | 3 | 3 | 2 | 6 | 129 | 77.52% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 0 | 0 | 47 | 4 | 0 | 0 | 51 | 92.16% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 1 | 0 | 0 | 0 | 19 | 23 | 1 | 1 | 45 | 51.11% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 184 | 3 | 187 | 98.40% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 16 | 6 | 43 | 65 | 66.15% |

## 5. Context — Previously Reported 3-Seed Ensembles (No New Computations)
- Source: `results/internal_test_224/summary.json` (kept strictly outside the single-seed 8-model table above):
  - **A** (3-SEEDRA reference ensemble (seeds 42–44)): `668/758` (`88.13%`), Macro-F1 `0.795370`, Bad→Good `67/269`, Good→Bad `1/489`.
  - **B** (Primary routed 3-SEEDRA + 3 lower-LR MaxViT mean): `651/758` (`85.88%`), Macro-F1 `0.771882`, Bad→Good `83/269`, Good→Bad `2/489`.
  - **C** (Exploratory routed 3-SEEDRA + 3 orig-LR MaxViT majority): `668/758` (`88.13%`), Macro-F1 `0.795370`, Bad→Good `67/269`, Good→Bad `1/489`.

## 6. Verification & Preprocessing Notes
- Reused runs (`2`): `seedra` (`results/internal_test_224/predictions/A_seedra_s42_test_preds.json`), `maxvit_tiny_tf_224` (`results/internal_test_224/predictions/C_maxvit_orig_s42_test_preds.json`). Newly evaluated runs (`6`): `convnext_tiny`, `densenet201`, `resnet50`, `tf_efficientnetv2_s`, `deit_small_patch16_224`, `swin_tiny_patch4_window7_224`.
- Live validation parity across all 6 newly evaluated models: `0/757` prediction mismatches (`max_prob_abs_diff = 0.00e+00`).
- SEEDRA uses head_type=revised_seedra with auxiliary foreground mask supervision (mask_loss=True, coef=0.1); all seven baselines use head_type=linear and mask_loss=False.
- EfficientNetV2-S (tf_efficientnetv2_s) uses pretrained normalization mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]; all other seven models use ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].
- All eight models share bicubic 224x224 aspect-preserving letterboxing (neutral fill 128), cropped RGB with original-RGB fallback on invalid masks, batch=4, BF16, eval + inference_mode.
- Frozen specification SHA-256: `19780283aed21b1f4d2f79fffe6eb3c7f892aa60700ff8f79802e20683e53568`

## 7. Reproduction
```bash
python scripts/studies/evaluate_internal_baselines.py --verify-only
python scripts/studies/evaluate_internal_baselines.py
```
