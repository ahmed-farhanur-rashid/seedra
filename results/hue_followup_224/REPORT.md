# SEEDRA — 224×224 Foreground Lab Hue Follow-Up Report (Development Validation)

> **Campaign:** `seedra_224_hue_followup_v1` (reuses 6 unchanged reference fits read-only; runs 6 isolated `±60.92°` Lab hue fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44).
> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, 32 whole groups). Complete 757-image cohort is primary; red Usta slice (`bg13_c2_n093`, `n=48`) is secondary.
> **Hue Rule (Training-Only, Label-Independent):** Label-independent training-only shortest signed angular distance between median CIE Lab hue of high-chroma red training foregrounds (C*>20, a*>20, n=204, median=30.75 deg) and high-chroma yellow training foregrounds (C*>20, a*<=20, b*>0, n=3,253, median=91.68 deg): Uniform(-60.92, +60.92) deg in-gamut radial-chroma-compressed Lab rotation inside fg_mask within the existing 50% colour_jitter gate (skipped when mask_valid is False).

## 1. Three-Seed Summary (Macro-F1 First, Joint Accuracy Second)
| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Lic / Crop / Qual | FG / FB | NLL | Brier | ECE | Eq-Grp F1 | Red Usta /48 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `seedra_ref` | 0.8574 ± 0.0110 | 0.8811 ± 0.0070 | 0.996/0.988/0.897 | 19.0/59.0 | 1.0466 | 0.2254 | 0.1060 | 0.8119 | 0.00 |
| `convnext_tiny_ref` | 0.8485 ± 0.0134 | 0.8723 ± 0.0112 | 0.998/0.996/0.878 | 22.3/70.0 | 0.9170 | 0.2227 | 0.0872 | 0.8192 | 1.33 |
| `seedra_hue` | 0.8549 ± 0.0094 | 0.8811 ± 0.0126 | 0.990/0.994/0.894 | 28.7/51.7 | 0.8670 | 0.2083 | 0.0864 | 0.7778 | 7.00 |
| `convnext_tiny_hue` | 0.8355 ± 0.0013 | 0.8635 ± 0.0033 | 0.991/0.995/0.877 | 26.0/67.0 | 1.0318 | 0.2368 | 0.1043 | 0.7609 | 1.00 |

## 2. Coupled 10,000-Draw Paired Contrasts (Whole-Group Bootstrap, Macro-F1 First)
| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 |
|---|---|---|---|---:|
| **SEEDRA + Hue − SEEDRA Ref** | -0.0026 (SD 0.0151) [-0.0515, +0.0063] | +0.0000 (SD 0.0160) [-0.0208, +0.0166] | -0.1796 [-0.4537, +0.0959] | -0.0340 |
| **ConvNeXt-Tiny + Hue − ConvNeXt-Tiny Ref** | -0.0130 (SD 0.0140) [-0.0693, -0.0037] | -0.0088 (SD 0.0093) [-0.0216, +0.0004] | +0.1148 [-0.0424, +0.2437] | -0.0583 |
| **SEEDRA + Hue − ConvNeXt-Tiny + Hue** | +0.0194 (SD 0.0106) [-0.0148, +0.0810] | +0.0176 (SD 0.0114) [-0.0073, +0.0395] | -0.1648 [-0.3750, +0.1103] | +0.0169 |
| **SEEDRA Ref − ConvNeXt-Tiny Ref** | +0.0090 (SD 0.0226) [-0.0142, +0.0390] | +0.0088 (SD 0.0160) [-0.0188, +0.0357] | +0.1296 [-0.0990, +0.3646] | -0.0073 |

## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)
| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |
|---|---|---|---|---|
| SEEDRA + Hue − SEEDRA Ref | -0.0316 / -0.0026 / -0.0000 | `bg13_c2_n093` (n=93, w/o=-0.0316) | `bg43_c5_n007` (n=7, w/o=-0.0000) | -0.0115 / +0.0000 / +0.0031 |
| ConvNeXt-Tiny + Hue − ConvNeXt-Tiny Ref | -0.0601 / -0.0130 / -0.0107 | `bg16_c1_n051` (n=51, w/o=-0.0601) | `bg35_c7_n015` (n=15, w/o=-0.0107) | -0.0126 / -0.0089 / -0.0038 |
| SEEDRA + Hue − ConvNeXt-Tiny + Hue | +0.0036 / +0.0193 / +0.0609 | `bg11_c4_n104` (n=104, w/o=+0.0036) | `bg16_c1_n051` (n=51, w/o=+0.0609) | +0.0041 / +0.0178 / +0.0226 |
| SEEDRA Ref − ConvNeXt-Tiny Ref | -0.0066 / +0.0089 / +0.0230 | `bg11_c4_n104` (n=104, w/o=-0.0066) | `bg16_c1_n051` (n=51, w/o=+0.0230) | -0.0077 / +0.0088 / +0.0198 |
