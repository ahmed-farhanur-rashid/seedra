# SEEDRA — 224×224 Paired Counterfactual Foreground Chroma Transfer (Quality-Only Supervision) Report

> **Campaign:** `seedra_224_quality_cf_v1` (reuses the 6 unchanged original 224×224 reference runs read-only; runs 6 isolated `224×224` fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44; `fg_hue_lab_deg=None`, `quality_cf_chroma=True`).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) and external collection remain untouched.
> **CAM & Evaluation Path:** `scale_dilation_px(224, 4) = 2 px` (vs `2 px` at 224). All new study runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.
> **Methodological Disclosure:** This training-only counterfactual foreground chroma transfer intervention was motivated by previous development-validation error analysis (systematic misclassification of red-coated good licensed Usta validation specimens across prior 224 px and 384 px runs). The complete 757-image development validation cohort remains the primary evaluation target; the red-seed subgroup is reported strictly as a secondary diagnostic and was never used for checkpoint selection, filtering, sample-specific treatment, or hyperparameter selection.

## 1. Three-Seed Arm Summary (Macro-F1 First, Joint Accuracy Second)
| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Bal. Acc | Lic / Crop / Qual | FG (rate) / FB (rate) | NLL | Brier | ECE | AURC | Eq-Grp F1 |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `seedra_ref` | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 0.8510 ± 0.0185 | 0.996/0.988/0.897 | 19.0 (0.076) / 59.0 (0.116) | 1.0466 | 0.2254 | 0.1060 | 0.0493 | 0.8119 |
| `convnext_tiny_ref` | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.8481 ± 0.0120 | 0.998/0.996/0.878 | 22.3 (0.089) / 70.0 (0.138) | 0.9170 | 0.2227 | 0.0872 | 0.0409 | 0.8192 |
| `seedra_quality` | 0.8628 ± 0.0159 | 0.8855 ± 0.0172 | 0.8595 ± 0.0172 | 0.997/0.999/0.889 | 26.0 (0.104) / 58.0 (0.114) | 1.0166 | 0.2088 | 0.0983 | 0.0280 | 0.8183 |
| `convnext_tiny_quality` | 0.8419 ± 0.0030 | 0.8692 ± 0.0053 | 0.8492 ± 0.0057 | 0.997/0.997/0.875 | 20.0 (0.080) / 75.0 (0.148) | 1.0292 | 0.2313 | 0.0913 | 0.0725 | 0.8281 |

## 2. Coupled 10,000-Draw Paired Contrasts & Interaction (Whole-Group Bootstrap)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 | Fixed / Regressed / Persist |
|---|---|---|---|---:|---|
| **SEEDRA Qual-CF − SEEDRA Orig** | +0.0054 (SD 0.0202) [-0.0572, +0.0203] | +0.0044 (SD 0.0195) [-0.0197, +0.0282] | -0.0300 [-0.1694, +0.1387] | +0.0064 | +27.7 / −24.3 / 62.3 |
| **ConvNeXt-Tiny Qual-CF − ConvNeXt-Tiny Orig** | -0.0066 (SD 0.0161) [-0.0389, +0.0115] | -0.0031 (SD 0.0115) [-0.0142, +0.0061] | +0.1122 [-0.0728, +0.3197] | +0.0089 | +13.3 / −15.7 / 83.3 |
| **SEEDRA Qual-CF − ConvNeXt-Tiny Qual-CF** | +0.0209 (SD 0.0173) [-0.0170, +0.0396] | +0.0163 (SD 0.0150) [-0.0043, +0.0361] | -0.0126 [-0.1237, +0.1309] | -0.0098 | +31.7 / −19.3 / 67.3 |
| **SEEDRA Orig − ConvNeXt-Tiny Orig** | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | -0.0073 | +28.7 / −22.0 / 68.0 |
| **Interaction `(S_CF−S_Orig) − (C_CF−C_Orig)`** | +0.0120 (SD 0.0361) [-0.0384, +0.0315] | +0.0075 (SD 0.0301) [-0.0203, +0.0367] | -0.1422 [-0.4574, +0.1713] | -0.0025 | — |

## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)
| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| SEEDRA Qual-CF − SEEDRA Orig | -0.0418 / +0.0054 / +0.0140 | `bg16_c1_n051` (n=51, w/o=-0.0418) | `bg11_c4_n104` (n=104, w/o=+0.0140) | -0.0057 / +0.0045 / +0.0138 |
| ConvNeXt-Tiny Qual-CF − ConvNeXt-Tiny Orig | -0.0427 / -0.0066 / +0.0021 | `bg16_c1_n051` (n=51, w/o=-0.0427) | `bg13_c2_n093` (n=93, w/o=+0.0021) | -0.0066 / -0.0031 / +0.0005 |
| SEEDRA Qual-CF − ConvNeXt-Tiny Qual-CF | -0.0072 / +0.0210 / +0.0268 | `bg13_c2_n093` (n=93, w/o=-0.0072) | `bg37_c7_n013` (n=13, w/o=+0.0268) | +0.0045 / +0.0164 / +0.0209 |
| SEEDRA Orig − ConvNeXt-Tiny Orig | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |

## 4. Secondary Diagnostic Failure Strata (3-Seed Mean Correct / n)
| Stratum | n | `seedra_ref` | `convnext_tiny_ref` | `seedra_quality` | `convnext_tiny_quality` |
|---|---:|---:|---:|---:|---:|
| Red Good Licensed Usta (`a*>20`) | 48 | 0.0/48 (0.0%) | 1.3/48 (2.8%) | 6.3/48 (13.2%) | 0.7/48 (1.4%) |
| Non-Red Good Licensed Usta (`a*<=20`) | 49 | 47.7/49 (97.3%) | 46.3/49 (94.6%) | 48.0/49 (98.0%) | 44.3/49 (90.5%) |
| Early-Wave Unlicensed Bad Kumra (`c5`) | 26 | 13.7/26 (52.6%) | 11.3/26 (43.6%) | 12.7/26 (48.7%) | 12.3/26 (47.4%) |
| `bg13_c2_n093` | 93 | 43.7/93 (47.0%) | 43.7/93 (47.0%) | 50.3/93 (54.1%) | 41.0/93 (44.1%) |
| `bg16_c1_n051` (with crop err) | 51 | 37.7/51 (crpE=9.0) | 45.0/51 (crpE=1.7) | 45.0/51 (crpE=0.3) | 46.7/51 (crpE=1.0) |
| `bg11_c4_n104` | 104 | 97.3/104 (93.6%) | 85.7/104 (82.4%) | 91.7/104 (88.1%) | 87.7/104 (84.3%) |

## 5. Per-Seed Results, Compute, Gates & Robustness Diagnostics
| Run | Best/End Ep | Macro-F1 | Acc | NLL | ECE | AURC | Time (s) | Alloc/Res VRAM (GiB) | Img/s | Mask IoU (Ent) | Swap Acc (Flip) | Gray Acc | Sat70 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| `seedra_ref@s42` | 6/18 | 0.8701 | 0.8890 | 0.7115 | 0.0915 | 0.0390 | 1298.9 | 0.933/— | 64.58 | 0.9685 | 0.8683 (0.0401) | 0.5958 | 0.8824 |
| `seedra_ref@s43` | 16/28 | 0.8498 | 0.8758 | 1.4456 | 0.1174 | 0.0865 | 2083.5 | 0.933/— | 62.46 | 0.9740 | 0.8793 (0.0198) | 0.8045 | 0.8613 |
| `seedra_ref@s44` | 12/24 | 0.8524 | 0.8785 | 0.9826 | 0.1092 | 0.0225 | 1735.5 | 0.933/— | 64.35 | 0.9733 | 0.8829 (0.0119) | 0.8177 | 0.8838 |
| `convnext_tiny_ref@s42` | 28/40 | 0.8387 | 0.8679 | 1.2731 | 0.1246 | 0.0384 | 2192.3 | 0.792/— | 94.35 | — | 0.8626 (0.0255) | 0.8507 | 0.8639 |
| `convnext_tiny_ref@s43` | 22/34 | 0.8637 | 0.8851 | 1.1255 | 0.1043 | 0.0501 | 1874.0 | 0.792/— | 93.77 | — | 0.8864 (0.0255) | 0.8481 | 0.8877 |
| `convnext_tiny_ref@s44` | 1/13 | 0.8429 | 0.8639 | 0.3524 | 0.0329 | 0.0343 | 713.4 | 0.792/— | 93.91 | — | 0.8243 (0.0889) | 0.5865 | 0.8534 |
| `seedra_quality@s42` | 36/48 | 0.8631 | 0.8864 | 1.8887 | 0.1104 | 0.0263 | 4099.9 | 1.278/1.383 | 52.32 | 0.9787 (0.0317) | 0.8785 (0.0159) | 0.8507 | 0.8785 |
| `seedra_quality@s43` | 17/29 | 0.8786 | 0.9022 | 0.5711 | 0.0769 | 0.0217 | 2617.3 | 1.277/1.342 | 48.42 | 0.9758 (0.0330) | 0.8838 (0.0326) | 0.8402 | 0.8864 |
| `seedra_quality@s44` | 4/16 | 0.8468 | 0.8679 | 0.5899 | 0.1075 | 0.0359 | 1444.5 | 1.278/1.375 | 48.41 | 0.9590 (0.0438) | 0.8556 (0.0392) | 0.7199 | 0.8481 |
| `convnext_tiny_quality@s42` | 6/18 | 0.8451 | 0.8745 | 0.9012 | 0.1126 | 0.0508 | 1071.8 | 1.044/1.156 | 83.48 | — | 0.8719 (0.0321) | 0.7556 | 0.8653 |
| `convnext_tiny_quality@s43` | 22/34 | 0.8391 | 0.8692 | 1.8296 | 0.1241 | 0.1314 | 2012.9 | 1.044/1.156 | 84.23 | — | 0.8732 (0.0225) | 0.8349 | 0.8745 |
| `convnext_tiny_quality@s44` | 1/13 | 0.8415 | 0.8639 | 0.3566 | 0.0374 | 0.0353 | 777.2 | 1.045/1.154 | 83.01 | — | 0.8269 (0.0854) | 0.5852 | 0.8534 |

## 6. Paired Counterfactual Foreground Chroma Telemetry & Training Overhead
| Run | Elig Rate | Donor Good% / Same-Q% | Gamut Comp (mean / max) | Mean |Δa*| / |Δb*| | Orig vs CF Qual CE (mean) | CF Fwd (s/ep) | Epoch s (vs Ref) |
|---|---:|---|---:|---:|---|---:|---|
| `seedra_quality@s42` | 34.8% | 49.8% / 49.6% | 23.04% / 100.00% | 6.92 / 14.45 | 0.0196 vs 0.0245 | 7.24s | 85.4s (+18.4%) |
| `seedra_quality@s43` | 35.0% | 49.8% / 49.8% | 22.67% / 100.00% | 6.81 / 14.24 | 0.0230 vs 0.0320 | 7.16s | 90.2s (+21.3%) |
| `seedra_quality@s44` | 35.1% | 49.8% / 50.0% | 22.87% / 99.79% | 6.82 / 14.18 | 0.0396 vs 0.0536 | 7.20s | 90.3s (+24.8%) |
| `convnext_tiny_quality@s42` | 34.6% | 49.8% / 49.6% | 23.06% / 99.97% | 6.90 / 14.36 | 0.0394 vs 0.0525 | 3.12s | 59.5s (+8.7%) |
| `convnext_tiny_quality@s43` | 35.0% | 49.8% / 49.6% | 22.73% / 100.00% | 6.81 / 14.28 | 0.0218 vs 0.0288 | 3.21s | 59.2s (+7.4%) |
| `convnext_tiny_quality@s44` | 35.1% | 49.9% / 49.8% | 23.01% / 99.79% | 6.84 / 14.28 | 0.0545 vs 0.0739 | 3.17s | 59.8s (+8.9%) |
