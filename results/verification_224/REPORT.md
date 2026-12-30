# SEEDRA — Matched 3-Seed Verification Report (224×224, Development Validation)

> **Campaign:** `seedra_224_verification_v1` (reuses immutable Campaign 2 seed-42 `seedra` and `convnext_tiny` read-only from `results/` + `models/`; all 7 new fits isolated under `results/verification_224/` and `models/verification_224/`).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, `32` whole burst super-groups across 8 classes, deterministic cropped RGB with automatic localization fallback). **Internal test (`758`) and Ujjal's external collection remain completely untouched.**
> **Primary Metric & Statistical Scope:** Image-weighted joint **Macro-F1** is reported first, followed by joint accuracy, calibration (NLL, Brier, ECE), and error counts. Paired 95% intervals use **10,000-draw coupled class-stratified whole-group bootstrap** (bootstrap seed `42`), resampling the exact same whole validation groups for both arms and all seeds in each draw and averaging the paired within-seed deltas inside each draw. Intervals are **conditional on the 32 sampled validation groups** and never treat three copies of 757 images as independent. Training-seed variability is reported separately via 3-seed sample SD (`ddof=1`). No doubled bootstrap tail fraction is computed or advertised as definitive proof.

- **Generated (UTC):** `2026-12-30T13:07:16.386605+00:00`
- **Verification code digest:** `58b68239b29d5e7b5eea2065dcf99bcad09ad41d4a9eba5615b76034255d1198`
- **Reused Campaign 2 code digest:** `a432767b15f3d4a7ad37601535d1539215577e6e65c11cda5e07a08ee50b880d`
- **Split:** `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`), cache `native_union_v1` (`acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743`), parent `classification_v2` (`23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`)

## 1. Three-Seed Arm Summary (Mean ± Sample SD, Macro-F1 First)
| Arm | Seeds | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | NLL (mean ± SD) | Brier (mean ± SD) | ECE (mean ± SD) | Errors (mean ± SD) | Eq-Grp Macro-F1 | Eq-Grp Acc |
|---|---:|---|---|---|---|---|---|---|---|
| `convnext_tiny` | 3 | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.9170 ± 0.4945 | 0.2227 ± 0.0237 | 0.0872 ± 0.0482 | 96.67 ± 8.50 | 0.8192 ± 0.0140 | 0.8309 ± 0.0182 |
| `convnext_tiny_mask` | 3 | 0.8512 ± 0.0071 | 0.8771 ± 0.0092 | 1.0732 ± 0.6231 | 0.2165 ± 0.0129 | 0.0904 ± 0.0351 | 93.00 ± 7.00 | 0.8169 ± 0.0304 | 0.8341 ± 0.0302 |
| `seedra` | 3 | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 1.0466 ± 0.3712 | 0.2254 ± 0.0179 | 0.1060 ± 0.0132 | 90.00 ± 5.29 | 0.8119 ± 0.0448 | 0.8216 ± 0.0553 |

## 2. Paired Within-Seed Contrasts (10,000-Draw Coupled Whole-Group Bootstrap)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL mean [95% CI] | Δ Brier mean [95% CI] | Δ Errors mean | Eq-Grp Δ Macro-F1 | Eq-Grp Δ Acc |
|---|---|---|---|---|---:|---:|---:|
| **Full SEEDRA − Baseline** (`seedra_minus_convnext_tiny`) | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | +0.0028 [-0.0433, +0.0530] | -6.67 | -0.0073 | -0.0093 |
| **Mask Control − Baseline** (`convnext_tiny_mask_minus_convnext_tiny`) | +0.0027 (SD 0.0064) [-0.0201, +0.0140] | +0.0048 (SD 0.0040) [-0.0065, +0.0146] | +0.1563 [-0.0044, +0.3646] | -0.0062 [-0.0223, +0.0147] | -3.67 | -0.0023 | +0.0033 |
| **Full SEEDRA − Mask Control** (`seedra_minus_convnext_tiny_mask`) | +0.0063 (SD 0.0164) [-0.0096, +0.0501] | +0.0040 (SD 0.0126) [-0.0179, +0.0262] | -0.0267 [-0.1747, +0.0792] | +0.0090 [-0.0318, +0.0494] | -3.00 | -0.0050 | -0.0126 |

## 3. Per-Seed Paired Results (All Runs, Macro-F1 First)
| Arm | Seed | Source | Best Ep | Done | Macro-F1 | Accuracy | NLL | Brier | ECE | Errors | Qual Err (FG/FB) | Eq-Grp F1 | Eq-Grp Acc | Mask IoU | Time (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `convnext_tiny` | 42 | `reuse` | 28 | 40 | 0.8387 | 0.8679 | 1.2731 | 0.2490 | 0.1246 | 100 | 97 (25/72) | 0.8041 | 0.8153 | — | 2192.3 |
| `convnext_tiny` | 43 | `fit` | 22 | 34 | 0.8637 | 0.8851 | 1.1255 | 0.2160 | 0.1043 | 87 | 82 (21/61) | 0.8217 | 0.8264 | — | 1874.0 |
| `convnext_tiny` | 44 | `fit` | 1 | 13 | 0.8429 | 0.8639 | 0.3524 | 0.2030 | 0.0329 | 103 | 98 (21/77) | 0.8318 | 0.8509 | — | 713.4 |
| `convnext_tiny_mask` | 42 | `fit` | 15 | 27 | 0.8469 | 0.8771 | 1.4177 | 0.2291 | 0.1140 | 93 | 81 (31/50) | 0.7817 | 0.7993 | 0.9759 | 1526.0 |
| `convnext_tiny_mask` | 43 | `fit` | 21 | 33 | 0.8594 | 0.8864 | 1.4481 | 0.2170 | 0.1072 | 86 | 86 (19/67) | 0.8336 | 0.8510 | 0.9775 | 1856.2 |
| `convnext_tiny_mask` | 44 | `fit` | 1 | 13 | 0.8472 | 0.8679 | 0.3540 | 0.2034 | 0.0501 | 100 | 96 (20/76) | 0.8353 | 0.8521 | 0.9186 | 733.5 |
| `seedra` | 42 | `reuse` | 6 | 18 | 0.8701 | 0.8890 | 0.7115 | 0.2066 | 0.0915 | 84 | 78 (22/56) | 0.7603 | 0.7577 | 0.9685 | 1298.9 |
| `seedra` | 43 | `fit` | 16 | 28 | 0.8498 | 0.8758 | 1.4456 | 0.2422 | 0.1174 | 94 | 83 (13/70) | 0.8416 | 0.8528 | 0.9740 | 2083.5 |
| `seedra` | 44 | `fit` | 12 | 24 | 0.8524 | 0.8785 | 0.9826 | 0.2275 | 0.1092 | 92 | 73 (22/51) | 0.8337 | 0.8541 | 0.9733 | 1735.5 |

## 4. Leave-One-Group-Out (LOGO) Sensitivity & Equal-Group Secondary Check
- *Equal-group secondary check assigns weight `1/n_g` to each image inside group `g` so every one of the 32 capture-burst groups contributes weight `1.0`.*

| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| Full SEEDRA − Baseline | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |
| Mask Control − Baseline | -0.0108 / +0.0027 / +0.0056 | `bg16_c1_n051` (n=51, w/o=-0.0108) | `bg43_c5_n007` (n=7, w/o=+0.0056) | -0.0020 / +0.0049 / +0.0073 |
| Full SEEDRA − Mask Control | +0.0024 / +0.0062 / +0.0338 | `bg11_c4_n104` (n=104, w/o=+0.0024) | `bg16_c1_n051` (n=51, w/o=+0.0338) | -0.0056 / +0.0040 / +0.0151 |

## 5. Per-Group Validation Breakdown (All 32 Groups, Ordered by Size)
| Group | Class | Wave | n | Baseline Mean Cor | Mask Ctrl Mean Cor | Full SEEDRA Mean Cor | Δ Cor (Full−Base) | Δ Cor (Mask−Base) | Δ Cor (Full−Mask) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `bg09_c0_n167` | c0 | early | 167 | 167.0 | 166.333 | 167.0 | 0.0 | -0.667 | 0.667 |
| `bg11_c4_n104` | c4 | late | 104 | 85.667 | 90.667 | 97.333 | 11.667 | 5.0 | 6.667 |
| `bg13_c2_n093` | c2 | late | 93 | 43.667 | 45.333 | 43.667 | 0.0 | 1.667 | -1.667 |
| `bg16_c1_n051` | c1 | early | 51 | 45.0 | 45.333 | 37.667 | -7.333 | 0.333 | -7.667 |
| `bg17_c3_n044` | c3 | early | 44 | 44.0 | 44.0 | 44.0 | 0.0 | 0.0 | 0.0 |
| `bg18_c3_n041` | c3 | early | 41 | 40.667 | 40.667 | 41.0 | 0.333 | 0.0 | 0.333 |
| `bg22_c6_n035` | c6 | early | 35 | 33.0 | 33.333 | 33.333 | 0.333 | 0.333 | 0.0 |
| `bg23_c3_n032` | c3 | early | 32 | 31.333 | 31.333 | 32.0 | 0.667 | 0.0 | 0.667 |
| `bg26_c6_n030` | c6 | early | 30 | 29.667 | 29.667 | 29.333 | -0.333 | 0.0 | -0.333 |
| `bg30_c6_n025` | c6 | early | 25 | 24.0 | 23.667 | 23.0 | -1.0 | -0.333 | -0.667 |
| `bg32_c6_n025` | c6 | early | 25 | 25.0 | 25.0 | 25.0 | 0.0 | 0.0 | 0.0 |
| `bg34_c5_n016` | c5 | late | 16 | 16.0 | 16.0 | 16.0 | 0.0 | 0.0 | 0.0 |
| `bg35_c7_n015` | c7 | early | 15 | 14.333 | 14.333 | 14.667 | 0.333 | 0.0 | 0.333 |
| `bg37_c7_n013` | c7 | early | 13 | 13.0 | 13.0 | 13.0 | 0.0 | 0.0 | 0.0 |
| `bg39_c4_n012` | c4 | early | 12 | 12.0 | 12.0 | 12.0 | 0.0 | 0.0 | 0.0 |
| `bg43_c5_n007` | c5 | early | 7 | 5.0 | 4.0 | 6.0 | 1.0 | -1.0 | 2.0 |
| `bg44_c5_n007` | c5 | early | 7 | 3.667 | 3.0 | 4.667 | 1.0 | -0.667 | 1.667 |
| `bg46_c5_n006` | c5 | early | 6 | 2.667 | 2.0 | 2.333 | -0.333 | -0.667 | 0.333 |
| `bg47_c5_n006` | c5 | early | 6 | 0.0 | 0.0 | 0.667 | 0.667 | 0.0 | 0.667 |
| `bg48_c0_n005` | c0 | early | 5 | 4.0 | 4.0 | 4.667 | 0.667 | 0.0 | 0.667 |
| `bg50_c2_n004` | c2 | early | 4 | 4.0 | 4.0 | 4.0 | 0.0 | 0.0 | 0.0 |
| `bg51_c0_n004` | c0 | early | 4 | 4.0 | 3.333 | 3.667 | -0.333 | -0.667 | 0.333 |
| `bg52_c0_n003` | c0 | early | 3 | 2.667 | 2.667 | 2.667 | 0.0 | 0.0 | 0.0 |
| `bg55_c3_n003` | c3 | early | 3 | 2.667 | 2.333 | 2.667 | 0.0 | -0.333 | 0.333 |
| `bg58_c3_n002` | c3 | late | 2 | 2.0 | 2.0 | 2.0 | 0.0 | 0.0 | 0.0 |
| `bg62_c3_n001` | c3 | late | 1 | 1.0 | 1.0 | 0.667 | -0.333 | 0.0 | -0.333 |
| `bg65_c3_n001` | c3 | late | 1 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 |
| `bg66_c3_n001` | c3 | late | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `bg67_c1_n001` | c1 | early | 1 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 |
| `bg71_c3_n001` | c3 | late | 1 | 0.333 | 1.0 | 0.333 | 0.0 | 0.667 | -0.667 |
| `bg72_c3_n001` | c3 | late | 1 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 |
| `bg74_c3_n001` | c3 | late | 1 | 1.0 | 1.0 | 0.667 | -0.333 | 0.0 | -0.333 |

## 6. Paired Background-Swap & Photometric Diagnostics (Shared Donors & Shifts)
| Run | Clean Acc | 3-Swap Acc (Flip) | Neutral Acc (Flip) | Tiled BG Acc | Signed CAM BG | Photo Mean Acc (Flip) | Grayscale Acc (Flip) |
|---|---:|---|---|---:|---:|---|---|
| `seedra@s42` | 0.8890 | 0.8683 (0.0401) | 0.8758 (0.0132) | 0.1229 | 0.1130 | 0.8487 (0.0623) | 0.5958 (0.3435) |
| `convnext_tiny@s42` | 0.8679 | 0.8626 (0.0255) | 0.8692 (0.0092) | 0.1704 | 0.0333 | 0.8641 (0.0355) | 0.8507 (0.0608) |
| `seedra@s43` | 0.8758 | 0.8793 (0.0198) | 0.8705 (0.0132) | 0.1797 | 0.0294 | 0.8577 (0.0390) | 0.8045 (0.0925) |
| `convnext_tiny@s43` | 0.8838 | 0.8864 (0.0255) | 0.9022 (0.0211) | 0.1136 | 0.0265 | 0.8720 (0.0367) | 0.8481 (0.0779) |
| `seedra@s44` | 0.8798 | 0.8829 (0.0119) | 0.8824 (0.0106) | 0.1229 | 0.0530 | 0.8712 (0.0331) | 0.8177 (0.1044) |
| `convnext_tiny@s44` | 0.8639 | 0.8243 (0.0889) | 0.8388 (0.0449) | 0.0608 | 0.3688 | 0.8428 (0.0794) | 0.5865 (0.4214) |
| `convnext_tiny_mask@s42` | 0.8771 | 0.8833 (0.0326) | 0.8798 (0.0423) | 0.0911 | 0.0509 | 0.8694 (0.0269) | 0.8164 (0.0885) |
| `convnext_tiny_mask@s43` | 0.8864 | 0.8868 (0.0137) | 0.8904 (0.0198) | 0.1480 | 0.0294 | 0.8734 (0.0308) | 0.8454 (0.0779) |
| `convnext_tiny_mask@s44` | 0.8679 | 0.8247 (0.0832) | 0.8349 (0.0528) | 0.0594 | 0.3648 | 0.8446 (0.0763) | 0.5826 (0.4188) |

## 7. Initialization, Dropout & Split-Field Documentation
- **`convnext_tiny`:** Pinned convnext_tiny.in12k_ft_in1k backbone + 3 direct Linear(768, 2) heads (baseline_dropout=0.0). Direct heads are initialized immediately after backbone load.
- **`convnext_tiny_mask`:** Identical pinned backbone + 3 direct Linear(768, 2) heads (baseline_dropout=0.0) initialized BEFORE ForegroundMaskHead so initial encoder and classifier head weights match convnext_tiny bit-for-bit on the same seed. ForegroundMaskHead receives 0.1 aux mask loss over encoder stages[0..2] only and never enters classification logits.
- **`seedra`:** Identical pinned backbone + RevisedSeedraReadout (gated_residual_adaptive_photometry_v2): direct native Linear(768, 2) heads (base_heads, dropout=0.0) plus gated evidence MLPs (dropout=0.1, residual gates sigmoid(-1.7346)=0.15) and post-LN adaptive photometric reliability gating. Because RevisedSeedraReadout constructs mask_head and evidence projections before base_heads, its RNG draw sequence for base_heads differs from convnext_tiny; neither original Campaign 2 arm was altered.
- **Nested `config.data.split_version = classification_v2`:** Retained strictly for `native_union_v1` cache ownership (`src/data/offline.py:load_index`); all training and validation sample IDs come exclusively from `load_split_burst` (`classification_v4_burst_70_15_15`, `119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`).
