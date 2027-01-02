# SEEDRA — 224×224 Colour-Balanced Counterfactual Quality Supervision Report (18-Run Development Validation Comparison)

> **Campaign:** `seedra_224_balanced_quality_cf_v1` (reuses the 6 unchanged original 224×224 reference runs read-only; runs 6 isolated `224×224` fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44; `fg_hue_lab_deg=None`, `quality_cf_chroma=True`).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) and external collection remain untouched.
> **CAM & Evaluation Path:** `scale_dilation_px(224, 4) = 2 px` (vs `2 px` at 224). All new study runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.
> **Methodological Disclosure:** This training-only counterfactual foreground chroma transfer intervention was motivated by previous development-validation error analysis (systematic misclassification of red-coated good licensed Usta validation specimens across prior 224 px and 384 px runs; and seed-to-seed instability under uniform donor sampling). Treat this as an exploratory, validation-informed study. The complete 757-image development validation cohort remains the primary evaluation target with full-cohort macro-F1 checkpoint selection; the red-seed subgroup and aspirational accuracy targets (92–94% / >=94%) were never used for checkpoint selection, filtering, sample-specific treatment, or hyperparameter tuning.

## 1. Three-Seed Arm Summary (Macro-F1 First, Joint Accuracy Second)
| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Bal. Acc | Lic / Crop / Qual Acc | Lic / Crop / Qual AUC | Qual Sens / Spec | FG (rate) / FB (rate) | NLL | Brier | ECE | AURC | Eq-Grp F1 |
|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `seedra_ref` | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 0.8510 ± 0.0185 | 0.996/0.988/0.897 | 1.0000/0.9999/0.9672 | 0.924/0.884 | 19.0 (0.076) / 59.0 (0.116) | 1.0466 | 0.2254 | 0.1060 | 0.0493 | 0.8119 |
| `convnext_tiny_ref` | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.8481 ± 0.0120 | 0.998/0.996/0.878 | 0.9997/1.0000/0.9574 | 0.911/0.862 | 22.3 (0.089) / 70.0 (0.138) | 0.9170 | 0.2227 | 0.0872 | 0.0409 | 0.8192 |
| `seedra_prev_cf` | 0.8628 ± 0.0159 | 0.8855 ± 0.0172 | 0.8595 ± 0.0172 | 0.997/0.999/0.889 | 1.0000/1.0000/0.9529 | 0.896/0.886 | 26.0 (0.104) / 58.0 (0.114) | 1.0166 | 0.2088 | 0.0983 | 0.0280 | 0.8183 |
| `convnext_tiny_prev_cf` | 0.8419 ± 0.0030 | 0.8692 ± 0.0053 | 0.8492 ± 0.0057 | 0.997/0.997/0.875 | 0.9996/1.0000/0.9531 | 0.920/0.852 | 20.0 (0.080) / 75.0 (0.148) | 1.0292 | 0.2313 | 0.0913 | 0.0725 | 0.8281 |
| `seedra_balanced` | 0.8595 ± 0.0059 | 0.8842 ± 0.0020 | 0.8584 ± 0.0138 | 0.992/0.999/0.893 | 1.0000/1.0000/0.9623 | 0.919/0.881 | 20.3 (0.081) / 60.3 (0.119) | 1.2466 | 0.2220 | 0.1070 | 0.0601 | 0.8308 |
| `convnext_tiny_balanced` | 0.8448 ± 0.0199 | 0.8701 ± 0.0111 | 0.8533 ± 0.0128 | 0.993/0.999/0.878 | 1.0000/1.0000/0.9510 | 0.927/0.855 | 18.3 (0.073) / 73.7 (0.145) | 1.1251 | 0.2399 | 0.1099 | 0.0568 | 0.7981 |

## 2. Coupled 10,000-Draw Paired Contrasts & Interaction (Whole-Group Bootstrap)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 | Fixed / Regressed / Persist |
|---|---|---|---|---:|---|
| **SEEDRA Bal-CF − SEEDRA Prev-CF** | -0.0033 (SD 0.0218) [-0.0339, +0.0581] | -0.0013 (SD 0.0186) [-0.0294, +0.0266] | +0.2300 [-0.0150, +0.5146] | +0.0125 | +26.0 / −27.0 / 60.7 |
| **SEEDRA Bal-CF − SEEDRA Orig** | +0.0021 (SD 0.0121) [-0.0379, +0.0301] | +0.0031 (SD 0.0084) [-0.0139, +0.0209] | +0.2000 [+0.0396, +0.4109] | +0.0189 | +21.3 / −19.0 / 68.7 |
| **ConvNeXt Bal-CF − ConvNeXt Prev-CF** | +0.0030 (SD 0.0176) [-0.0430, +0.0194] | +0.0009 (SD 0.0120) [-0.0070, +0.0088] | +0.0960 [-0.0158, +0.2244] | -0.0300 | +24.7 / −24.0 / 74.3 |
| **ConvNeXt Bal-CF − ConvNeXt Orig** | -0.0036 (SD 0.0331) [-0.0690, +0.0199] | -0.0022 (SD 0.0222) [-0.0157, +0.0096] | +0.2082 [-0.0076, +0.4497] | -0.0211 | +19.3 / −21.0 / 77.3 |
| **SEEDRA Bal-CF − ConvNeXt Bal-CF** | +0.0146 (SD 0.0152) [-0.0132, +0.0683] | +0.0141 (SD 0.0110) [-0.0045, +0.0361] | +0.1214 [-0.0613, +0.3536] | +0.0327 | +26.7 / −16.0 / 71.7 |
| **SEEDRA Orig − ConvNeXt Orig** | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | -0.0073 | +28.7 / −22.0 / 68.0 |
| **Interaction `(S_Bal−S_Orig) − (C_Bal−C_Orig)`** | +0.0057 (SD 0.0374) [-0.0165, +0.0409] | +0.0053 (SD 0.0270) [-0.0081, +0.0215] | -0.0082 [-0.1245, +0.1666] | +0.0400 | — |
| **Interaction `(S_Bal−S_PrevCF) − (C_Bal−C_PrevCF)`** | -0.0063 (SD 0.0093) [-0.0327, +0.0667] | -0.0022 (SD 0.0076) [-0.0283, +0.0234] | +0.1340 [-0.1213, +0.4155] | +0.0425 | — |

## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)
| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| SEEDRA Bal-CF − SEEDRA Prev-CF | -0.0190 / -0.0033 / +0.0565 | `bg11_c4_n104` (n=104, w/o=-0.0190) | `bg13_c2_n093` (n=93, w/o=+0.0565) | -0.0128 / -0.0013 / +0.0156 |
| SEEDRA Bal-CF − SEEDRA Orig | -0.0306 / +0.0020 / +0.0294 | `bg16_c1_n051` (n=51, w/o=-0.0306) | `bg13_c2_n093` (n=93, w/o=+0.0294) | -0.0061 / +0.0031 / +0.0105 |
| ConvNeXt Bal-CF − ConvNeXt Prev-CF | -0.0177 / +0.0031 / +0.0187 | `bg16_c1_n051` (n=51, w/o=-0.0177) | `bg13_c2_n093` (n=93, w/o=+0.0187) | -0.0009 / +0.0009 / +0.0040 |
| ConvNeXt Bal-CF − ConvNeXt Orig | -0.0604 / -0.0036 / +0.0208 | `bg16_c1_n051` (n=51, w/o=-0.0604) | `bg13_c2_n093` (n=93, w/o=+0.0208) | -0.0066 / -0.0022 / +0.0045 |
| SEEDRA Bal-CF − ConvNeXt Bal-CF | -0.0071 / +0.0146 / +0.0529 | `bg11_c4_n104` (n=104, w/o=-0.0071) | `bg16_c1_n051` (n=51, w/o=+0.0529) | +0.0000 / +0.0143 / +0.0181 |
| SEEDRA Orig − ConvNeXt Orig | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |

## 4. Secondary Diagnostic Failure Strata (3-Seed Mean Correct / n)
| Stratum | n | `seedra_ref` | `convnext_tiny_ref` | `seedra_prev_cf` | `convnext_tiny_prev_cf` | `seedra_balanced` | `convnext_tiny_balanced` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Red Good Licensed Usta (`a*>20`) | 48 | 0.0/48 [0/0/0] | 1.3/48 [0/0/4] | 6.3/48 [0/19/0] | 0.7/48 [0/0/2] | 0.3/48 [1/0/0] | 0.0/48 [0/0/0] |
| Red Defective Licensed Usta (`a*>20`) | 81 | 80.3/81 [79/81/81] | 80.7/81 [81/81/80] | 78.7/81 [81/74/81] | 80.3/81 [81/81/79] | 80.7/81 [80/81/81] | 79.3/81 [81/76/81] |
| Non-Red Good Licensed Usta (`a*<=20`) | 49 | 47.7/49 (97.3%) | 46.3/49 (94.6%) | 48.0/49 (98.0%) | 44.3/49 (90.5%) | 42.7/49 (87.1%) | 42.7/49 (87.1%) |
| All Remaining Validation Observations | 628 | 586.7/628 (93.4%) | 578.3/628 (92.1%) | 585.3/628 (93.2%) | 577.0/628 (91.9%) | 588.3/628 (93.7%) | 579.3/628 (92.3%) |
| Early-Wave Unlicensed Bad Kumra (`c5`) | 26 | 13.7/26 (52.6%) | 11.3/26 (43.6%) | 12.7/26 (48.7%) | 12.3/26 (47.4%) | 12.0/26 (46.2%) | 13.3/26 (51.3%) |
| `bg13_c2_n093` | 93 | 43.7/93 (47.0%) | 43.7/93 (47.0%) | 50.3/93 (54.1%) | 41.0/93 (44.1%) | 39.0/93 (41.9%) | 39.0/93 (41.9%) |
| `bg16_c1_n051` (with crop err) | 51 | 37.7/51 (crpE=9.0) | 45.0/51 (crpE=1.7) | 45.0/51 (crpE=0.3) | 46.7/51 (crpE=1.0) | 44.3/51 (crpE=1.0) | 46.0/51 (crpE=0.3) |
| `bg11_c4_n104` | 104 | 97.3/104 (93.6%) | 85.7/104 (82.4%) | 91.7/104 (88.1%) | 87.7/104 (84.3%) | 99.0/104 (95.2%) | 88.3/104 (84.9%) |

## 5. Per-Seed Results, Compute, Gates & Robustness Diagnostics
| Run | Best/End Ep | Macro-F1 | Acc | NLL | ECE | AURC | Time (s) | Alloc/Res VRAM (GiB) | Img/s | Mask IoU (Ent) | Swap Acc (Flip) | Gray Acc | Sat70 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| `seedra_ref@s42` | 6/18 | 0.8701 | 0.8890 | 0.7115 | 0.0915 | 0.0390 | 1298.9 | 0.933/— | 64.58 | 0.9685 | 0.8683 (0.0401) | 0.5958 | 0.8824 |
| `seedra_ref@s43` | 16/28 | 0.8498 | 0.8758 | 1.4456 | 0.1174 | 0.0865 | 2083.5 | 0.933/— | 62.46 | 0.9740 | 0.8793 (0.0198) | 0.8045 | 0.8613 |
| `seedra_ref@s44` | 12/24 | 0.8524 | 0.8785 | 0.9826 | 0.1092 | 0.0225 | 1735.5 | 0.933/— | 64.35 | 0.9733 | 0.8829 (0.0119) | 0.8177 | 0.8838 |
| `convnext_tiny_ref@s42` | 28/40 | 0.8387 | 0.8679 | 1.2731 | 0.1246 | 0.0384 | 2192.3 | 0.792/— | 94.35 | — | 0.8626 (0.0255) | 0.8507 | 0.8639 |
| `convnext_tiny_ref@s43` | 22/34 | 0.8637 | 0.8851 | 1.1255 | 0.1043 | 0.0501 | 1874.0 | 0.792/— | 93.77 | — | 0.8864 (0.0255) | 0.8481 | 0.8877 |
| `convnext_tiny_ref@s44` | 1/13 | 0.8429 | 0.8639 | 0.3524 | 0.0329 | 0.0343 | 713.4 | 0.792/— | 93.91 | — | 0.8243 (0.0889) | 0.5865 | 0.8534 |
| `seedra_prev_cf@s42` | 36/48 | 0.8631 | 0.8864 | 1.8887 | 0.1104 | 0.0263 | 4099.9 | 1.278/1.383 | 52.32 | 0.9787 (0.0317) | 0.8785 (0.0159) | 0.8507 | 0.8785 |
| `seedra_prev_cf@s43` | 17/29 | 0.8786 | 0.9022 | 0.5711 | 0.0769 | 0.0217 | 2617.3 | 1.277/1.342 | 48.42 | 0.9758 (0.0330) | 0.8838 (0.0326) | 0.8402 | 0.8864 |
| `seedra_prev_cf@s44` | 4/16 | 0.8468 | 0.8679 | 0.5899 | 0.1075 | 0.0359 | 1444.5 | 1.278/1.375 | 48.41 | 0.9590 (0.0438) | 0.8556 (0.0392) | 0.7199 | 0.8481 |
| `convnext_tiny_prev_cf@s42` | 6/18 | 0.8451 | 0.8745 | 0.9012 | 0.1126 | 0.0508 | 1071.8 | 1.044/1.156 | 83.48 | — | 0.8719 (0.0321) | 0.7556 | 0.8653 |
| `convnext_tiny_prev_cf@s43` | 22/34 | 0.8391 | 0.8692 | 1.8296 | 0.1241 | 0.1314 | 2012.9 | 1.044/1.156 | 84.23 | — | 0.8732 (0.0225) | 0.8349 | 0.8745 |
| `convnext_tiny_prev_cf@s44` | 1/13 | 0.8415 | 0.8639 | 0.3566 | 0.0374 | 0.0353 | 777.2 | 1.045/1.154 | 83.01 | — | 0.8269 (0.0854) | 0.5852 | 0.8534 |
| `seedra_balanced@s42` | 20/32 | 0.8591 | 0.8824 | 0.8743 | 0.1003 | 0.0365 | 3277.5 | 1.278/1.383 | 44.69 | 0.9769 (0.0300) | 0.8688 (0.0313) | 0.8256 | 0.8811 |
| `seedra_balanced@s43` | 22/34 | 0.8538 | 0.8838 | 1.3310 | 0.1123 | 0.0650 | 3464.9 | 1.277/1.342 | 45.03 | 0.9778 (0.0326) | 0.8763 (0.0198) | 0.8309 | 0.8824 |
| `seedra_balanced@s44` | 33/45 | 0.8655 | 0.8864 | 1.5344 | 0.1083 | 0.0788 | 4349.9 | 1.278/1.391 | 48.01 | 0.9775 (0.0321) | 0.8736 (0.0233) | 0.8402 | 0.8838 |
| `convnext_tiny_balanced@s42` | 16/28 | 0.8560 | 0.8771 | 1.2863 | 0.1108 | 0.0525 | 2036.2 | 1.044/1.154 | 71.14 | — | 0.8600 (0.0414) | 0.8349 | 0.8745 |
| `convnext_tiny_balanced@s43` | 4/16 | 0.8219 | 0.8573 | 0.7988 | 0.1017 | 0.0495 | 1143.3 | 1.044/1.156 | 72.54 | — | 0.7970 (0.0947) | 0.8111 | 0.8573 |
| `convnext_tiny_balanced@s44` | 12/24 | 0.8566 | 0.8758 | 1.2904 | 0.1170 | 0.0683 | 1696.1 | 1.045/1.164 | 73.44 | — | 0.8657 (0.0194) | 0.8415 | 0.8719 |

## 6. Paired Counterfactual Foreground Chroma Telemetry & Training Overhead
| Run | Elig Rate | Donor Good% / Same-Q% | Gamut Comp (mean / max) | Mean |Δa*| / |Δb*| | Orig vs CF Qual CE (mean) | CF Fwd (s/ep) | Epoch s (vs Ref) |
|---|---:|---|---:|---:|---|---:|---|
| `seedra_prev_cf@s42` | 34.8% | 49.8% / 49.6% | 23.04% / 100.00% | 6.92 / 14.45 | 0.0196 vs 0.0245 | 7.24s | 85.4s (+18.4%) |
| `seedra_prev_cf@s43` | 35.0% | 49.8% / 49.8% | 22.67% / 100.00% | 6.81 / 14.24 | 0.0230 vs 0.0320 | 7.16s | 90.2s (+21.3%) |
| `seedra_prev_cf@s44` | 35.1% | 49.8% / 50.0% | 22.87% / 99.79% | 6.82 / 14.18 | 0.0396 vs 0.0536 | 7.20s | 90.3s (+24.8%) |
| `convnext_tiny_prev_cf@s42` | 34.6% | 49.8% / 49.6% | 23.06% / 99.97% | 6.90 / 14.36 | 0.0394 vs 0.0525 | 3.12s | 59.5s (+8.7%) |
| `convnext_tiny_prev_cf@s43` | 35.0% | 49.8% / 49.6% | 22.73% / 100.00% | 6.81 / 14.28 | 0.0218 vs 0.0288 | 3.21s | 59.2s (+7.4%) |
| `convnext_tiny_prev_cf@s44` | 35.1% | 49.9% / 49.8% | 23.01% / 99.79% | 6.84 / 14.28 | 0.0545 vs 0.0739 | 3.17s | 59.8s (+8.9%) |
| `seedra_balanced@s42` | 34.7% | 49.6% / 49.8% | 24.74% / 100.00% | 7.74 / 14.43 | 0.0302 vs 0.0383 | 7.38s | 102.4s (+41.9%) |
| `seedra_balanced@s43` | 35.0% | 49.8% / 49.6% | 24.40% / 100.00% | 7.56 / 14.38 | 0.0205 vs 0.0294 | 7.44s | 101.9s (+37.0%) |
| `seedra_balanced@s44` | 34.9% | 50.3% / 50.1% | 24.32% / 100.00% | 7.58 / 14.34 | 0.0158 vs 0.0215 | 7.29s | 96.7s (+33.7%) |
| `convnext_tiny_balanced@s42` | 34.8% | 49.7% / 49.9% | 24.71% / 100.00% | 7.72 / 14.40 | 0.0254 vs 0.0359 | 3.26s | 72.7s (+32.7%) |
| `convnext_tiny_balanced@s43` | 35.2% | 49.7% / 49.6% | 24.23% / 100.00% | 7.57 / 14.33 | 0.0429 vs 0.0568 | 3.23s | 71.5s (+29.6%) |
| `convnext_tiny_balanced@s44` | 35.0% | 49.8% / 50.1% | 24.26% / 100.00% | 7.58 / 14.26 | 0.0306 vs 0.0423 | 3.18s | 70.7s (+28.8%) |

## 7. Training-Only Donor Clustering, Exposure Audit & Post-Transfer Gamut Fidelity
| Stratum | Hue Sep | Balanced? | Cluster 0 (Uniform → Bal) | Diag `a*>20` Donor (Orig → Bal) | Post-Transfer `a*>15` / `a*>20` (Bal) | Fallback Rate | Eff. Donors (Shannon) | Max Reuse/Ep |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `licensed_kumra` | 68.10° | yes | 23.2% → 24.1% | 19.8% → 20.7% | 16.5% / 8.5% | 50.8% | 821.25 | 0.867 |
| `licensed_usta` | 37.79° | yes | 14.1% → 24.9% | 11.2% → 19.5% | 17.0% / 11.0% | 50.8% | 662.7 | 1.6 |
| `unlicensed_kumra` | 4.35° | fallback | 0.0% → 0.0% | 0.0% → 0.0% | 0.0% / 0.0% | 100.0% | 1102.38 | 1.067 |
| `unlicensed_usta` | 3.71° | fallback | 0.0% → 0.0% | 0.0% → 0.0% | 0.0% / 0.0% | 100.0% | 377.73 | 2.067 |
