# SEEDRA — 224 px Diagnostic Reconciliation & Foreground Hue Probe Report

- **Split:** `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`, `3,535` train / `757` val / `758` test untouched)
- **Verification ZIP SHA-256 verified:** `dc74e5ba37ea4e2eaeb2110a3407a979037c05a87d18b4312696d78ca4226c0c`
- **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY (`n=757`, 32 whole groups, 9 frozen runs across 3 arms × 3 seeds).**

## 1. Discrepancy Reconciliation (Official Val vs Photometric Identity vs BG-Swap Clean)
- **Preprocessing tensor parity:** `max_abs_image_diff = 0.0`, `max_abs_content_diff = 0.0`.
- **Photometric identity vs official val:** `0/757` mismatches across all 9 runs.
- **Root cause of the two BG-swap clean mismatches (`convnext_tiny@s43` `669 vs 670`, `seedra@s44` `666 vs 665`):** Isolated by one-factor-at-a-time traces strictly to **BF16 batch-size kernel dispatch (`batch=1` vs batched `batch=4`/`7`)** on two razor-thin ~50/50 boundary samples (`9c5f7de82cb15f59aca4d5cfa58afd34`, margin `0.00195`; `0cfece362ef7560dbf554c1189ff80ba`, margin `0.01008`). Turning on `enable_grad`, `return_aux=True`, or `use_math_sdpa=True` at `batch=1` produced bit-identical probabilities.
- **Fix applied in `src/training/campaign.py` (`run_bg_swap_diagnostic`, schema 4):** Clean and perturbed views `[rgb, neu, bgo, tiled, sw0..2]` are now evaluated together in ONE `torch.inference_mode()` batch (`0/757` clean mismatches vs official val across all 9 runs), with Grad-CAM attribution run separately. Existing saved schema-3 files remain untouched.
- **Effect on published swap flip rates across all 9 runs:** 5/9 unchanged (`0.0000`), 3/9 shift by `-0.0004` (`-1/2271` swap draw), and `seedra@s44` shifts by `+0.0013` (`+3/2271` swap draws from the single borderline image).

## 2. Training-Only Lab Hue Selection & In-Gamut Controls
- **Rule:** Label-independent training-only shortest signed angular distance between median CIE Lab hue of high-chroma red training foregrounds (C*>20, a*>20) and high-chroma yellow training foregrounds (C*>20, a*<=20, b*>0).
- **Derived angles:** high-chroma red median `30.75°` (`n=204`), yellow median `91.68°` (`n=3253`), full `Δθ = ±60.92°`, half `±30.46°`.

| Condition | Angle | Gamut-Compressed FG Frac | Mean FG Chroma Scale | Residual Hard Clip | Mean `|ΔL*|` | Max BG/Pad Diff | Invalid Masks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `identity` | `None` | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 | 0 |
| `zero_deg` | `0.0` | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0 | 0 |
| `pos_half` | `30.46` | 0.1373 | 0.9705 | 0.0000 | 0.0644 | 0 | 0 |
| `neg_half` | `-30.46` | 0.7629 | 0.6151 | 0.0000 | 0.0589 | 0 | 0 |
| `pos_full` | `60.92` | 0.3916 | 0.9030 | 0.0000 | 0.0601 | 0 | 0 |
| `neg_full` | `-60.92` | 0.7343 | 0.5396 | 0.0000 | 0.0591 | 0 | 0 |

## 3. Nine-Model Foreground Hue Sensitivity Summary (3-Seed Means ± SD)
| Arm | Condition | All Macro-F1 | All Acc | Δ Cor (+/−) | bg13 Red /48 (P(bad)) | bg13 Non-Red /45 | bg16 /51 (Crop Err) | bg11 /104 | Defective FG /250 |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| `seedra` | `identity` | 0.8574 ± 0.0110 | 0.8811 | +0.0 (+0.0/−0.0) | 0.00 (0.992) | 43.67 | 37.7 (9.0) | 97.3 | 19.0 |
| `seedra` | `zero_deg` | 0.8574 ± 0.0110 | 0.8811 | +0.0 (+0.0/−0.0) | 0.00 (0.992) | 43.67 | 37.7 (9.0) | 97.3 | 19.0 |
| `seedra` | `pos_half` | 0.7426 ± 0.0868 | 0.7926 | -67.0 (+22.7/−89.7) | 13.00 (0.461) | 43.67 | 37.3 (7.3) | 66.0 | 32.7 |
| `seedra` | `neg_half` | 0.5878 ± 0.1751 | 0.6451 | -178.7 (+9.0/−187.7) | 0.67 (0.979) | 40.33 | 15.7 (9.7) | 77.0 | 38.7 |
| `seedra` | `pos_full` | 0.6290 ± 0.1161 | 0.6675 | -161.7 (+22.0/−183.7) | 11.33 (0.750) | 36.33 | 23.3 (1.7) | 58.0 | 64.7 |
| `seedra` | `neg_full` | 0.4906 ± 0.2427 | 0.5883 | -221.7 (+18.0/−239.7) | 9.33 (0.790) | 35.00 | 12.3 (6.7) | 48.7 | 59.0 |
| `convnext_tiny` | `identity` | 0.8485 ± 0.0134 | 0.8723 | +0.0 (+0.0/−0.0) | 1.33 (0.931) | 42.33 | 45.0 (1.7) | 85.7 | 22.3 |
| `convnext_tiny` | `zero_deg` | 0.8485 ± 0.0134 | 0.8723 | +0.0 (+0.0/−0.0) | 1.33 (0.931) | 42.33 | 45.0 (1.7) | 85.7 | 22.3 |
| `convnext_tiny` | `pos_half` | 0.7615 ± 0.0421 | 0.7974 | -56.7 (+26.0/−82.7) | 16.33 (0.465) | 40.67 | 39.7 (6.3) | 54.7 | 39.7 |
| `convnext_tiny` | `neg_half` | 0.6679 ± 0.1481 | 0.7133 | -120.3 (+20.3/−140.7) | 7.33 (0.844) | 44.00 | 23.7 (2.7) | 72.3 | 56.0 |
| `convnext_tiny` | `pos_full` | 0.6078 ± 0.1339 | 0.6539 | -165.3 (+19.0/−184.3) | 12.33 (0.746) | 38.00 | 27.3 (1.7) | 32.3 | 61.3 |
| `convnext_tiny` | `neg_full` | 0.3997 ± 0.0888 | 0.5310 | -258.3 (+12.0/−270.3) | 10.33 (0.804) | 36.00 | 9.0 (1.3) | 2.0 | 82.0 |
| `convnext_tiny_mask` | `identity` | 0.8512 ± 0.0071 | 0.8771 | +0.0 (+0.0/−0.0) | 1.33 (0.932) | 44.00 | 45.3 (2.0) | 90.7 | 23.3 |
| `convnext_tiny_mask` | `zero_deg` | 0.8512 ± 0.0071 | 0.8771 | +0.0 (+0.0/−0.0) | 1.33 (0.932) | 44.00 | 45.3 (2.0) | 90.7 | 23.3 |
| `convnext_tiny_mask` | `pos_half` | 0.7534 ± 0.0489 | 0.7957 | -61.7 (+27.3/−89.0) | 18.00 (0.611) | 42.00 | 40.7 (1.3) | 55.3 | 42.0 |
| `convnext_tiny_mask` | `neg_half` | 0.6536 ± 0.1365 | 0.7151 | -122.7 (+18.0/−140.7) | 7.67 (0.840) | 44.67 | 20.7 (1.0) | 93.3 | 61.7 |
| `convnext_tiny_mask` | `pos_full` | 0.6033 ± 0.1655 | 0.6609 | -163.7 (+21.0/−184.7) | 12.67 (0.735) | 38.33 | 26.0 (0.0) | 42.7 | 61.3 |
| `convnext_tiny_mask` | `neg_full` | 0.5173 ± 0.2044 | 0.6253 | -190.7 (+17.0/−207.7) | 11.33 (0.801) | 38.00 | 15.0 (1.7) | 40.3 | 72.7 |

## 4. Follow-Up Selection: 6-Fit 224 px Foreground Lab Hue Comparison (`--hue-224`)
- **Decision:** Branch A (224 px 6-fit hue comparison) selected over 384 px because all 9/9 frozen models show reproducible directional quality reversal on `bg13_c2_n093` red Usta under `+30.46°` (`P(bad)` drops `0.992 → 0.461` on SEEDRA, `0.931 → 0.465` on ConvNeXt-Tiny, `0.932 → 0.611` on Mask Control vs `0.979/0.844/0.840` at `-30.46°`) and high-resolution defect montages confirm cracks, splits, necrotic spots, and peeled hulls remain sharp with `0.0` residual hard clipping and `~0.06` mean `L*` drift.
- **Verified readiness:** `dry_run.ready = True`, `smoke.status = ok`, `reused_references = 6`, `new_fits = 6`.
- **Estimated runtime:** `2.99 h` central (range `1.86–4.96 h`).
- **Launch & identical resume command:** `python src/train.py --hue-224`
