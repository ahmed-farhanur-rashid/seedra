# SEEDRA — DINOv3 ConvNeXt-Tiny Initialization Study (224 px Development Validation)

> **Exploratory Development Study:** Single controlled initialization change from `convnext_tiny.in12k_ft_in1k` to `convnext_tiny.dinov3_lvd1689m` (pin `39c7bb32f83c11bbb13cb23058f8852a4dac88ed`, SHA-256 `a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f`, license `dinov3-license`) under identical Campaign-2 training policy (`classification_v4_burst_70_15_15`, `3,535` train / `757` val). This is an exploratory development study following prior internal testing; internal test and Ujjal's external collection were NOT accessed. Subgroup/group diagnostics were never used for checkpoint selection.

## 1. Per-Seed & Three-Seed Validation Summary (`n = 757`, true bad = `250`, true good = `507`)
| Arm | Seed | Best Ep | Val Correct / 757 (Acc) | Macro-F1 | Bad→Good / 250 | Good→Bad / 507 | ΔAcc vs Orig | Corr / Lost (Net) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orig SEEDRA (`in12k_ft_in1k`) | 42 | 6 | 673/757 (88.90%) | 0.870054 | 22/250 (8.80%) | 56/507 (11.05%) | — | — |
| **DINOv3-Tiny SEEDRA** (`dinov3_lvd1689m`) | 42 | 5 | **646/757 (85.34%)** | **0.829498** | 35/250 (14.00%) | 61/507 (12.03%) | `-3.57 pp` | +11 / −38 (-27) |
| Orig SEEDRA (`in12k_ft_in1k`) | 43 | 16 | 663/757 (87.58%) | 0.849811 | 13/250 (5.20%) | 70/507 (13.81%) | — | — |
| **DINOv3-Tiny SEEDRA** (`dinov3_lvd1689m`) | 43 | 6 | **650/757 (85.87%)** | **0.819006** | 29/250 (11.60%) | 72/507 (14.20%) | `-1.72 pp` | +21 / −34 (-13) |
| Orig SEEDRA (`in12k_ft_in1k`) | 44 | 12 | 665/757 (87.85%) | 0.852394 | 22/250 (8.80%) | 51/507 (10.06%) | — | — |
| **DINOv3-Tiny SEEDRA** (`dinov3_lvd1689m`) | 44 | 11 | **651/757 (86.00%)** | **0.838398** | 23/250 (9.20%) | 74/507 (14.60%) | `-1.85 pp` | +30 / −44 (-14) |
| **Orig SEEDRA Mean ± SD** | 42–44 | — | **88.1110% ± 0.70%** | **0.857420 ± 0.0110** | **7.60% ± 2.08%** | 11.64% ± 1.94% | — | — |
| **DINOv3-Tiny Mean ± SD** | 42–44 | — | **85.7332% ± 0.35%** | **0.828967 ± 0.0097** | **11.60% ± 2.40%** | 13.61% ± 1.38% | **`-2.3778 pp`** | — |

## 2. Locked Development Decision Criteria (Unrounded) & Progress Toward 92%
- **Criterion 1 (Mean Acc Δ ≥ +2.00 pp):** **`FAIL`** (`-2.3778 pp`: `85.7332%` vs `88.1110%`).
- **Criterion 2 (No decrease in Mean Macro-F1):** **`FAIL`** (`-0.028452`: `0.828967` vs `0.857420`).
- **Criterion 3 (No increase in Mean Defective→Good Rate):** **`FAIL`** (`+4.0000 pp`: `11.60%` vs `7.60%`).
- **Overall Development Gate:** **`FAIL`**.
- **Progress toward 92% mean accuracy (reported separately):** `NOT REACHED` (`85.7332%`, gap `+6.2668 pp` to 92.00%).

## 3. Mean Per-Class Recall (%, 3-Seed Mean ± SD)
| Class | Support | Orig SEEDRA Recall | DINOv3-Tiny SEEDRA Recall | Δ Recall |
|---|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 179 | 99.44% ± 0.56% | 99.26% ± 0.65% | `-0.19 pp` |
| `c1` ['licensed', 'kumra', 'bad'] | 52 | 74.36% ± 17.45% | 75.64% ± 8.67% | `+1.28 pp` |
| `c2` ['licensed', 'usta', 'good'] | 97 | 49.14% ± 1.19% | 53.26% ± 5.68% | `+4.12 pp` |
| `c3` ['licensed', 'usta', 'bad'] | 128 | 97.92% ± 1.63% | 95.31% ± 3.41% | `-2.60 pp` |
| `c4` ['unlicensed', 'kumra', 'good'] | 116 | 94.25% ± 3.03% | 82.18% ± 6.97% | `-12.07 pp` |
| `c5` ['unlicensed', 'kumra', 'bad'] | 42 | 70.63% ± 6.87% | 69.05% ± 4.76% | `-1.59 pp` |
| `c6` ['unlicensed', 'usta', 'good'] | 115 | 96.23% ± 5.02% | 93.91% ± 1.74% | `-2.32 pp` |
| `c7` ['unlicensed', 'usta', 'bad'] | 28 | 98.81% ± 2.06% | 92.86% ± 7.14% | `-5.95 pp` |

## 4. Capture-Group Net Changes & Leave-One-Group-Out (LOGO) Sensitivity (`32` Val Groups)
- **LOGO ΔMean Acc range:** `[-3.3133, -0.6126] pp` | **Acc sign reversals:** `none`
- **LOGO ΔMean Macro-F1 range:** `[-0.054934, -0.010214]` | **Macro-F1 sign reversals:** `none`
- **LOGO development-criterion flips:** `none`

| Anon Group | Class | n | 3-Seed Corr / Lost (Net) | s42 / s43 / s44 Net |
|---|---:|---:|---:|---:|
| `vg_20` | c4 | 104 | +8 / −50 (-42) | -9 / -6 / -27 |
| `vg_07` | c2 | 93 | +13 / −1 (+12) | +2 / +1 / +9 |
| `vg_27` | c6 | 35 | +1 / −8 (-7) | -2 / -2 / -3 |
| `vg_09` | c3 | 44 | +0 / −5 (-5) | -2 / +0 / -3 |
| `vg_12` | c3 | 3 | +0 / −3 (-3) | -1 / +0 / -2 |
| `vg_32` | c7 | 13 | +0 / −3 (-3) | +0 / -3 / +0 |
| `vg_01` | c0 | 167 | +0 / −2 (-2) | -2 / +0 / +0 |
| `vg_05` | c1 | 51 | +22 / −20 (+2) | -12 / -1 / +15 |
| `vg_10` | c3 | 41 | +0 / −2 (-2) | +0 / +0 / -2 |
| `vg_23` | c5 | 7 | +1 / −3 (-2) | +0 / -3 / +1 |
| `vg_24` | c5 | 7 | +0 / −2 (-2) | +0 / -1 / -1 |
| `vg_25` | c5 | 6 | +5 / −3 (+2) | -1 / +0 / +3 |
| `vg_30` | c6 | 25 | +3 / −5 (-2) | -2 / +3 / -3 |
| `vg_31` | c7 | 15 | +1 / −3 (-2) | -2 / -1 / +1 |
| `vg_02` | c0 | 5 | +1 / −2 (-1) | +1 / +0 / -2 |
| `vg_03` | c0 | 4 | +1 / −0 (+1) | +1 / +0 / +0 |
| `vg_04` | c0 | 3 | +1 / −0 (+1) | +0 / +0 / +1 |
| `vg_11` | c3 | 32 | +0 / −1 (-1) | -1 / +0 / +0 |
| `vg_19` | c3 | 1 | +1 / −0 (+1) | +1 / +0 / +0 |
| `vg_28` | c6 | 30 | +1 / −0 (+1) | +0 / +1 / +0 |
| `vg_17` | c3 | 1 | +1 / −1 (+0) | +0 / +1 / -1 |
| `vg_26` | c5 | 6 | +2 / −2 (+0) | +2 / -2 / +0 |

## 5. Reproduction
```bash
python scripts/studies/seedra_dinov3_tiny.py --dry-run
python scripts/studies/seedra_dinov3_tiny.py
```
