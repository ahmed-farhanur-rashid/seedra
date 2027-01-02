# SEEDRA — 384×384 Resolution Campaign Report (Development Validation)

> **Campaign:** `seedra_384_resolution_v1` (reuses the 6 unchanged original 224×224 reference runs read-only; runs 6 isolated `384×384` fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44; `fg_hue_lab_deg=None`).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) and external collection remain untouched.
> **CAM & Spatial Scaling:** `scale_dilation_px(384, 4) = 3 px` (vs `2 px` at 224). All 384 runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.

## 1. Three-Seed Arm Summary (Macro-F1 First, Joint Accuracy Second)
| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Bal. Acc | Lic / Crop / Qual | FG (rate) / FB (rate) | NLL | Brier | ECE | AURC | Eq-Grp F1 |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `seedra_ref` | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 0.8510 ± 0.0185 | 0.996/0.988/0.897 | 19.0 (0.076) / 59.0 (0.116) | 1.0466 | 0.2254 | 0.1060 | 0.0493 | 0.8119 |
| `convnext_tiny_ref` | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.8481 ± 0.0120 | 0.998/0.996/0.878 | 22.3 (0.089) / 70.0 (0.138) | 0.9170 | 0.2227 | 0.0872 | 0.0409 | 0.8192 |
| `seedra_study` | 0.8583 ± 0.0167 | 0.8780 ± 0.0153 | 0.8646 ± 0.0116 | 0.994/0.997/0.886 | 15.0 (0.060) / 71.0 (0.140) | 1.2569 | 0.2279 | 0.1106 | 0.0712 | 0.8321 |
| `convnext_tiny_study` | 0.8584 ± 0.0255 | 0.8807 ± 0.0191 | 0.8638 ± 0.0117 | 0.995/0.998/0.885 | 16.7 (0.067) / 70.3 (0.139) | 1.6118 | 0.2282 | 0.1101 | 0.0822 | 0.8368 |

## 2. Coupled 10,000-Draw Paired Contrasts & Interaction (Whole-Group Bootstrap)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 | Fixed / Regressed / Persist |
|---|---|---|---|---:|---|
| **SEEDRA 384 − SEEDRA 224** | +0.0009 (SD 0.0058) [-0.0419, +0.0303] | -0.0031 (SD 0.0084) [-0.0308, +0.0276] | +0.2103 [-0.0921, +0.5131] | +0.0202 | +20.7 / −23.0 / 69.3 |
| **ConvNeXt-Tiny 384 − ConvNeXt-Tiny 224** | +0.0099 (SD 0.0257) [-0.0260, +0.0427] | +0.0084 (SD 0.0154) [-0.0070, +0.0263] | +0.6948 [-0.0247, +1.6492] | +0.0176 | +23.7 / −17.3 / 73.0 |
| **SEEDRA 384 − ConvNeXt-Tiny 384** | -0.0001 (SD 0.0236) [-0.0195, +0.0249] | -0.0026 (SD 0.0178) [-0.0139, +0.0076] | -0.3548 [-0.8538, +0.0334] | -0.0047 | +17.0 / −19.0 / 73.3 |
| **SEEDRA 224 − ConvNeXt-Tiny 224** | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | -0.0073 | +28.7 / −22.0 / 68.0 |
| **Interaction `(S384−S224) − (C384−C224)`** | -0.0090 (SD 0.0217) [-0.0480, +0.0227] | -0.0114 (SD 0.0081) [-0.0470, +0.0210] | -0.4844 [-1.1908, +0.0938] | +0.0026 | — |

## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)
| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| SEEDRA 384 − SEEDRA 224 | -0.0306 / +0.0009 / +0.0181 | `bg16_c1_n051` (n=51, w/o=-0.0306) | `bg11_c4_n104` (n=104, w/o=+0.0181) | -0.0170 / -0.0031 / +0.0123 |
| ConvNeXt-Tiny 384 − ConvNeXt-Tiny 224 | -0.0292 / +0.0099 / +0.0334 | `bg16_c1_n051` (n=51, w/o=-0.0292) | `bg13_c2_n093` (n=93, w/o=+0.0334) | +0.0010 / +0.0084 / +0.0156 |
| SEEDRA 384 − ConvNeXt-Tiny 384 | -0.0122 / -0.0001 / +0.0216 | `bg13_c2_n093` (n=93, w/o=-0.0122) | `bg16_c1_n051` (n=51, w/o=+0.0216) | -0.0060 / -0.0027 / +0.0036 |
| SEEDRA 224 − ConvNeXt-Tiny 224 | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |

## 4. Secondary Diagnostic Failure Strata (3-Seed Mean Correct / n)
| Stratum | n | `seedra_ref` | `convnext_tiny_ref` | `seedra_study` | `convnext_tiny_study` |
|---|---:|---:|---:|---:|---:|
| Red Good Licensed Usta (`a*>20`) | 48 | 0.0/48 (0.0%) | 1.3/48 (2.8%) | 0.0/48 (0.0%) | 0.0/48 (0.0%) |
| Non-Red Good Licensed Usta (`a*<=20`) | 49 | 47.7/49 (97.3%) | 46.3/49 (94.6%) | 45.7/49 (93.2%) | 43.7/49 (89.1%) |
| Early-Wave Unlicensed Bad Kumra (`c5`) | 26 | 13.7/26 (52.6%) | 11.3/26 (43.6%) | 15.0/26 (57.7%) | 13.3/26 (51.3%) |
| `bg13_c2_n093` | 93 | 43.7/93 (47.0%) | 43.7/93 (47.0%) | 41.7/93 (44.8%) | 39.7/93 (42.7%) |
| `bg16_c1_n051` (with crop err) | 51 | 37.7/51 (crpE=9.0) | 45.0/51 (crpE=1.7) | 47.3/51 (crpE=1.7) | 48.3/51 (crpE=0.7) |
| `bg11_c4_n104` | 104 | 97.3/104 (93.6%) | 85.7/104 (82.4%) | 87.0/104 (83.7%) | 91.3/104 (87.8%) |

## 5. Per-Seed Results, Compute, Gates & Robustness Diagnostics
| Run | Best/End Ep | Macro-F1 | Acc | NLL | ECE | AURC | Time (s) | Alloc/Res VRAM (GiB) | Img/s | Mask IoU (Ent) | Swap Acc (Flip) | Gray Acc | Sat70 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| `seedra_ref@s42` | 6/18 | 0.8701 | 0.8890 | 0.7115 | 0.0915 | 0.0390 | 1298.9 | 0.933/— | 64.58 | 0.9685 | 0.8683 (0.0401) | 0.5958 | 0.8824 |
| `seedra_ref@s43` | 16/28 | 0.8498 | 0.8758 | 1.4456 | 0.1174 | 0.0865 | 2083.5 | 0.933/— | 62.46 | 0.9740 | 0.8793 (0.0198) | 0.8045 | 0.8613 |
| `seedra_ref@s44` | 12/24 | 0.8524 | 0.8785 | 0.9826 | 0.1092 | 0.0225 | 1735.5 | 0.933/— | 64.35 | 0.9733 | 0.8829 (0.0119) | 0.8177 | 0.8838 |
| `convnext_tiny_ref@s42` | 28/40 | 0.8387 | 0.8679 | 1.2731 | 0.1246 | 0.0384 | 2192.3 | 0.792/— | 94.35 | — | 0.8626 (0.0255) | 0.8507 | 0.8639 |
| `convnext_tiny_ref@s43` | 22/34 | 0.8637 | 0.8851 | 1.1255 | 0.1043 | 0.0501 | 1874.0 | 0.792/— | 93.77 | — | 0.8864 (0.0255) | 0.8481 | 0.8877 |
| `convnext_tiny_ref@s44` | 1/13 | 0.8429 | 0.8639 | 0.3524 | 0.0329 | 0.0343 | 713.4 | 0.792/— | 93.91 | — | 0.8243 (0.0889) | 0.5865 | 0.8534 |
| `seedra_study@s42` | 24/36 | 0.8773 | 0.8956 | 1.4251 | 0.0982 | 0.0803 | 2741.5 | 1.639/1.705 | 61.02 | 0.9790 (0.0248) | 0.9027 (0.0132) | 0.8653 | 0.8956 |
| `seedra_study@s43` | 8/20 | 0.8457 | 0.8679 | 1.2198 | 0.1189 | 0.0763 | 1567.7 | 1.641/1.697 | 58.33 | 0.9743 (0.0299) | 0.8661 (0.0247) | 0.7807 | 0.8811 |
| `seedra_study@s44` | 12/24 | 0.8519 | 0.8705 | 1.1258 | 0.1147 | 0.0570 | 1883.6 | 1.64/1.717 | 58.23 | 0.9760 (0.0262) | 0.8793 (0.0159) | 0.7992 | 0.8626 |
| `convnext_tiny_study@s42` | 10/22 | 0.8759 | 0.8930 | 1.3971 | 0.1014 | 0.0590 | 1294.6 | 1.257/1.328 | 85.92 | — | 0.8921 (0.0132) | 0.8692 | 0.8983 |
| `convnext_tiny_study@s43` | 16/28 | 0.8701 | 0.8904 | 1.6172 | 0.1020 | 0.1180 | 1646.4 | 1.254/1.328 | 86.01 | — | 0.8780 (0.0299) | 0.8494 | 0.8956 |
| `convnext_tiny_study@s44` | 7/19 | 0.8292 | 0.8587 | 1.8210 | 0.1270 | 0.0696 | 1118.7 | 1.254/1.326 | 85.86 | — | 0.8547 (0.0181) | 0.8322 | 0.8534 |
