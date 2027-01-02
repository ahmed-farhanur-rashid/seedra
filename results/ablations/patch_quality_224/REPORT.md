# SEEDRA — 224×224 Patch-Quality Readout Comparison Report (Development Validation)

> **Campaign:** `seedra_224_patch_quality_v1` (reuses the 9 unchanged reference runs read-only; runs 3 isolated `224×224` fits for `seedra_patch_quality` at seeds 42, 43, 44; `fg_hue_lab_deg=None`, `quality_cf_chroma=False`).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) and external collection remain untouched. Exploratory development comparison — no test claims.
> **CAM & Evaluation Path:** `scale_dilation_px(224, 4) = 2 px` (vs `2 px` at 224). All new study runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.

## Practical Target Assessment (Unrounded Metrics): **NOT MET**
- **Joint accuracy gain >= +2.00 pp vs original SEEDRA:** `FAIL` (`88.1110%` → `87.9789%`, Δ = `-0.1321 pp`; 95% cond. CI `[-0.02917363627219195, 0.026925535367841768]`; LOGO `[-0.015581, 0.012251]`)
- **Mean macro-F1 holds or improves:** `FAIL` (`0.857420` → `0.854708`, Δ = `-0.002712`; 95% cond. CI `[-0.05050650451327092, 0.020612383114892358]`; LOGO `[-0.04121, 0.00728]`)
- **Mean defective-as-good rate does not increase:** `FAIL` (`0.076000` → `0.080000`, Δ = `+0.004000`)

## 1. Three-Seed Arm Summary (Macro-F1 First, Joint Accuracy Second)
| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Bal. Acc | Lic / Crop / Qual Acc | Lic / Crop / Qual AUC | Qual Sens / Spec | FG (rate) / FB (rate) | NLL | Brier | ECE | AURC | Eq-Grp F1 |
|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `seedra_ref` | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 0.8510 ± 0.0185 | 0.996/0.988/0.897 | 1.0000/0.9999/0.9672 | 0.924/0.884 | 19.0 (0.076) / 59.0 (0.116) | 1.0466 | 0.2254 | 0.1060 | 0.0493 | 0.8119 |
| `convnext_tiny_ref` | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.8481 ± 0.0120 | 0.998/0.996/0.878 | 0.9997/1.0000/0.9574 | 0.911/0.862 | 22.3 (0.089) / 70.0 (0.138) | 0.9170 | 0.2227 | 0.0872 | 0.0409 | 0.8192 |
| `seedra_local_quality_ref` | 0.8593 ± 0.0136 | 0.8851 ± 0.0149 | 0.8443 ± 0.0169 | 0.996/0.999/0.889 | 0.9998/1.0000/0.9638 | 0.849/0.909 | 37.7 (0.151) / 46.3 (0.091) | 0.5471 | 0.1999 | 0.0792 | 0.0269 | 0.8068 |
| `seedra_patch_quality_224` | 0.8547 ± 0.0075 | 0.8798 ± 0.0048 | 0.8564 ± 0.0031 | 0.996/0.999/0.885 | 1.0000/1.0000/0.9419 | 0.920/0.867 | 20.0 (0.080) / 67.3 (0.133) | 0.8510 | 0.2242 | 0.1070 | 0.0621 | 0.8221 |

## 2. Coupled 10,000-Draw Paired Contrasts & Interaction (Whole-Group Bootstrap)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 | Fixed / Regressed / Persist |
|---|---|---|---|---:|---|
| **SEEDRA Patch-Quality − SEEDRA Orig** | -0.0027 (SD 0.0074) [-0.0505, +0.0206] | -0.0013 (SD 0.0066) [-0.0292, +0.0269] | -0.1956 [-0.4659, +0.0659] | +0.0103 | +22.3 / −23.3 / 67.7 |
| **SEEDRA Patch-Quality − SEEDRA Local-Quality** | -0.0046 (SD 0.0112) [-0.0446, +0.0543] | -0.0053 (SD 0.0147) [-0.0347, +0.0296] | +0.3039 [-0.0866, +0.7380] | +0.0154 | +27.7 / −31.7 / 59.3 |
| **SEEDRA Patch-Quality − ConvNeXt-Tiny Orig** | +0.0062 (SD 0.0209) [-0.0222, +0.0241] | +0.0075 (SD 0.0160) [-0.0006, +0.0145] | -0.0660 [-0.1308, +0.0028] | +0.0029 | +25.0 / −19.3 / 71.7 |
| **SEEDRA Orig − ConvNeXt-Tiny Orig** | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | -0.0073 | +28.7 / −22.0 / 68.0 |

## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)
| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| SEEDRA Patch-Quality − SEEDRA Orig | -0.0412 / -0.0027 / +0.0073 | `bg16_c1_n051` (n=51, w/o=-0.0412) | `bg11_c4_n104` (n=104, w/o=+0.0073) | -0.0156 / -0.0013 / +0.0123 |
| SEEDRA Patch-Quality − SEEDRA Local-Quality | -0.0367 / -0.0048 / +0.0377 | `bg16_c1_n051` (n=51, w/o=-0.0367) | `bg13_c2_n093` (n=93, w/o=+0.0377) | -0.0156 / -0.0053 / +0.0126 |
| SEEDRA Patch-Quality − ConvNeXt-Tiny Orig | -0.0182 / +0.0063 / +0.0245 | `bg16_c1_n051` (n=51, w/o=-0.0182) | `bg13_c2_n093` (n=93, w/o=+0.0245) | +0.0042 / +0.0075 / +0.0096 |
| SEEDRA Orig − ConvNeXt-Tiny Orig | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |

## 4. Secondary Diagnostic Failure Strata (3-Seed Mean Correct / n)
| Stratum | n | `seedra_ref` | `convnext_tiny_ref` | `seedra_local_quality_ref` | `seedra_patch_quality_224` |
|---|---:|---:|---:|---:|---:|
| Red Good Licensed Usta (`a*>20`) | 48 | 0.0/48 [0/0/0] | 1.3/48 [0/0/4] | 13.7/48 [41/0/0] | 1.0/48 [2/0/1] |
| Red Defective Licensed Usta (`a*>20`) | 81 | 80.3/81 [79/81/81] | 80.7/81 [81/81/80] | 79.0/81 [75/81/81] | 81.0/81 [81/81/81] |
| Non-Red Good Licensed Usta (`a*<=20`) | 49 | 47.7/49 (97.3%) | 46.3/49 (94.6%) | 47.3/49 (96.6%) | 47.7/49 (97.3%) |
| All Remaining Validation Observations | 628 | 586.7/628 (93.4%) | 578.3/628 (92.1%) | 577.3/628 (91.9%) | 584.0/628 (93.0%) |
| Early-Wave Unlicensed Bad Kumra (`c5`) | 26 | 13.7/26 (52.6%) | 11.3/26 (43.6%) | 11.0/26 (42.3%) | 11.0/26 (42.3%) |
| `bg13_c2_n093` | 93 | 43.7/93 (47.0%) | 43.7/93 (47.0%) | 57.0/93 (61.3%) | 44.7/93 (48.0%) |
| `bg16_c1_n051` (with crop err) | 51 | 37.7/51 (crpE=9.0) | 45.0/51 (crpE=1.7) | 40.7/51 (crpE=0.3) | 47.7/51 (crpE=0.7) |
| `bg11_c4_n104` | 104 | 97.3/104 (93.6%) | 85.7/104 (82.4%) | 93.7/104 (90.1%) | 88.3/104 (84.9%) |

## 5. Per-Seed Results, Compute, Optimizer Updates & Robustness Diagnostics
| Run | Best/End Ep | Opt Steps (Best/Total, /ep) | Macro-F1 | Acc | FG / FB | Red Good (/48) | Red Bad (/81) | NLL | Time (s) | Alloc/Res VRAM (GiB) | Mask IoU | Swap Acc (Flip) |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|---|
| `seedra_ref@s42` | 6/18 | 666/1998 (111/ep) | 0.8701 | 0.8890 | 22 / 56 | 0/48 | 79/81 | 0.7115 | 1298.9 | 0.933/— | 0.9685 | 0.8683 (0.0401) |
| `seedra_ref@s43` | 16/28 | 1776/3108 (111/ep) | 0.8498 | 0.8758 | 13 / 70 | 0/48 | 81/81 | 1.4456 | 2083.5 | 0.933/— | 0.9740 | 0.8793 (0.0198) |
| `seedra_ref@s44` | 12/24 | 1332/2664 (111/ep) | 0.8524 | 0.8785 | 22 / 51 | 0/48 | 81/81 | 0.9826 | 1735.5 | 0.933/— | 0.9733 | 0.8829 (0.0119) |
| `convnext_tiny_ref@s42` | 28/40 | 3108/4440 (111/ep) | 0.8387 | 0.8679 | 25 / 72 | 0/48 | 81/81 | 1.2731 | 2192.3 | 0.792/— | — | 0.8626 (0.0255) |
| `convnext_tiny_ref@s43` | 22/34 | 2442/3774 (111/ep) | 0.8637 | 0.8851 | 21 / 61 | 0/48 | 81/81 | 1.1255 | 1874.0 | 0.792/— | — | 0.8864 (0.0255) |
| `convnext_tiny_ref@s44` | 1/13 | 111/1443 (111/ep) | 0.8429 | 0.8639 | 21 / 77 | 4/48 | 80/81 | 0.3524 | 713.4 | 0.792/— | — | 0.8243 (0.0889) |
| `seedra_local_quality_ref@s42` | 2/14 | 222/1554 (111/ep) | 0.8749 | 0.9022 | 48 / 22 | 41/48 | 75/81 | 0.2544 | 1171.5 | 0.933/0.988 | 0.9387 | 0.8736 (0.1171) |
| `seedra_local_quality_ref@s43` | 10/22 | 1110/2442 (111/ep) | 0.8531 | 0.8771 | 29 / 63 | 0/48 | 81/81 | 0.8290 | 1830.1 | 0.933/0.988 | 0.9731 | 0.8683 (0.0269) |
| `seedra_local_quality_ref@s44` | 5/17 | 555/1887 (111/ep) | 0.8500 | 0.8758 | 36 / 54 | 0/48 | 81/81 | 0.5580 | 1413.5 | 0.933/0.988 | 0.9648 | 0.8741 (0.0203) |
| `seedra_patch_quality_224@s42` | 8/20 | 888/2220 (111/ep) | 0.8604 | 0.8811 | 22 / 65 | 2/48 | 81/81 | 0.7190 | 1725.4 | 1.245/1.432 | 0.9679 | 0.8661 (0.0339) |
| `seedra_patch_quality_224@s43` | 29/41 | 3219/4551 (111/ep) | 0.8462 | 0.8745 | 18 / 70 | 0/48 | 81/81 | 1.1588 | 3418.6 | 1.245/1.432 | 0.9780 | 0.8657 (0.0277) |
| `seedra_patch_quality_224@s44` | 6/18 | 666/1998 (111/ep) | 0.8575 | 0.8838 | 20 / 67 | 1/48 | 81/81 | 0.6752 | 1528.1 | 1.245/1.434 | 0.9646 | 0.8785 (0.0220) |

### Per-Seed Changes vs Original 224 Reference
| Comparison / Seed | Δ Macro-F1 | Δ Joint Acc | False-Good (Orig → New) | False-Bad (Orig → New) | Red Good Usta (/48) | Red Bad Usta (/81) | Non-Red Good Usta (/49) | `bg11` (/104) | Total Opt Steps (Orig → New) |
|---|---:|---:|---|---|---|---|---|---|---|
| `vs SEEDRA Orig` @ s42 | -0.0096 | -0.0079 | 22 → 22 (+0) | 56 → 65 (+9) | 0 → 2/48 | 79 → 81/81 | 47 → 49/49 | 97 → 85/104 | 1998 → 2220 |
| `vs SEEDRA Orig` @ s43 | -0.0036 | -0.0013 | 13 → 18 (+5) | 70 → 70 (+0) | 0 → 0/48 | 81 → 81/81 | 47 → 48/49 | 94 → 89/104 | 3108 → 4551 |
| `vs SEEDRA Orig` @ s44 | +0.0051 | +0.0053 | 22 → 20 (-2) | 51 → 67 (+16) | 0 → 1/48 | 81 → 81/81 | 49 → 46/49 | 101 → 91/104 | 2664 → 1998 |
| `vs Local-Quality` @ s42 | -0.0145 | -0.0211 | 48 → 22 (-26) | 22 → 65 (+43) | 41 → 2/48 | 75 → 81/81 | 49 → 49/49 | 89 → 85/104 | 1554 → 2220 |
| `vs Local-Quality` @ s43 | -0.0069 | -0.0026 | 29 → 18 (-11) | 63 → 70 (+7) | 0 → 0/48 | 81 → 81/81 | 47 → 48/49 | 91 → 89/104 | 2442 → 4551 |
| `vs Local-Quality` @ s44 | +0.0075 | +0.0079 | 36 → 20 (-16) | 54 → 67 (+13) | 0 → 1/48 | 81 → 81/81 | 46 → 46/49 | 101 → 91/104 | 1887 → 1998 |
| `vs ConvNeXt Orig` @ s42 | +0.0217 | +0.0132 | 25 → 22 (-3) | 72 → 65 (-7) | 0 → 2/48 | 81 → 81/81 | 42 → 49/49 | 89 → 85/104 | 4440 → 2220 |
| `vs ConvNeXt Orig` @ s43 | -0.0176 | -0.0106 | 21 → 18 (-3) | 61 → 70 (+9) | 0 → 0/48 | 81 → 81/81 | 49 → 48/49 | 95 → 89/104 | 3774 → 4551 |
| `vs ConvNeXt Orig` @ s44 | +0.0146 | +0.0198 | 21 → 20 (-1) | 77 → 67 (-10) | 4 → 1/48 | 80 → 81/81 | 48 → 46/49 | 73 → 91/104 | 1443 → 1998 |
