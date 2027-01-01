# SEEDRA Campaign 2 (`seedra_224_burst_70_15_15_v2`) — Post-Training Forensic Audit & Improvement Assessment

- **Generated (UTC):** `2026-12-29T23:59:45.149099+00:00`
- **Source commit (clean, untouched):** `92b3802cb2f7089b0926e49eb894a8750a4cd250`
- **Split:** `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`), counts `train=3535`, `val=757`, `test=758` (`native_union_v1` index `acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743`)
- **Confirmatory ledger:** `outputs/confirmatory/access.jsonl` untouched (`7` closed historical events; **zero test or external image access** during this audit).
- **Scope disclosure:** Every metric, error inventory, mechanistic probe, and montage below is strictly **internal development validation** (`n=757`, 32 indivisible burst super-groups, single seed `42`).

---

## Executive Summary of Principal Forensic Discoveries

1. **Leaderboard verified independently from saved predictions:** Full revised SEEDRA ranks **#1 of 8** (`673/757 = 88.90%`, Macro-F1 `0.8701`, Brier `0.2066`), outperforming backbone-matched `convnext_tiny` (`657/757 = 86.79%`, Macro-F1 `0.8387`, `+16` correct, 10k stratified whole-group bootstrap Acc Δ = `+2.11 pp`, 95% CI `[+0.19, +3.89 pp]`, `p=0.0388`) and all six cross-backbone baselines (`+23` to `+64` correct). Only **`+9` additional correct predictions** are required to reach `90.0%` (`682/757`).
2. **Single dominant root cause of SEEDRA's remaining errors (48/84 = 57.1%):** In `train`, **0 / 594 (`0.0%`)** of `c2` (`licensed/usta/good`) specimens are red-coated (`Lab a* > 20`), whereas **54 / 257 (`21.0%`)** of `c3` (`licensed/usta/bad`) specimens are red-coated — creating a **100% spurious training correlation `P(bad | usta, red-coated) = 54/54`**. In `val`, `c2` contains `48` red-coated specimens (all inside one late-wave burst `bg13_c2_n093`) and `49` yellow/non-red specimens. **6 of 8 models — including SEEDRA and ConvNeXt-Tiny — score literally `0 / 48 (0.0%)` on red-coated `val_c2`**, whereas SEEDRA scores **`47 / 49 (95.92%)`** on yellow/non-red `val_c2` (vs ConvNeXt-Tiny `42/49 = 85.71%`) and **`673 / 709 (94.92%)`** across all validation images outside that single brand-colour confound!
3. **SEEDRA's advantage lives specifically on unseen acquisition days:** On validation images from class–day combinations seen in training (`n=437`), all 8 models cluster tightly at `95.65–98.17%` (SEEDRA `96.11%`). On **unseen class–day combinations (`n=320`, 42.3% of val)**, **SEEDRA (`79.06%`) beats every baseline by `+4.37 pp` to `+20.00 pp`** (`convnext_tiny` `74.69%`, `maxvit_tiny` `71.88%`, `densenet201` `69.37%`, `swin_tiny` `66.87%`, `deit_small` `66.25%`, `tf_efficientnetv2_s` `64.06%`, `resnet50` `59.06%`).
4. **Critical mechanistic finding on Improvements A & B (honest scientific warning):** On `models/seedra/checkpoints/best.pt` (epoch 6), the direct backbone head **`base_only` alone already achieves `672/757 (88.77%, F1 0.8682, NLL 0.6538)`** — within 1 image of `final_full` (`673/757, 88.90%, F1 0.8701, NLL 0.7115`)! The gated evidence residual flips only **3 samples** (`+2` fixed, `-1` broken, net `+1`) while worsening NLL by `+0.0577`; zeroing the photometric gate (`r=0`) flips **0 samples** (`673/757`, NLL improves slightly `0.7115 → 0.6990`), and `crop_type` photo gate saturated at `0.974`. The three scalar residual gates barely moved from init `0.1500` (`0.1516, 0.1557, 0.1512` at ep 6; `0.1566, 0.1562, 0.1543` at ep 18). Thus **SEEDRA's `+16` gain over ConvNeXt-Tiny is overwhelmingly mediated through training-time backbone representation shaping (auxiliary FPN mask + multi-stage readout gradients + ep-6 early stopping)** rather than inference-time readout corrections — a hypothesis that **must** be isolated via controlled multi-seed ablation before making strong architectural attribution claims.
5. **Grayscale drop (`59.58%`) is an epoch-6 exposure effect, NOT a photometric-gate bug:** On grayscale validation images, `final_full` (`451/757 = 59.58%`), `base_only` (`452/757 = 59.71%`), and `nophoto_r0` (`452/757 = 59.71%`) behave identically; `225` of `306` errors are `license_status` (`223` coated `licensed/kumra` seeds misclassified as `unlicensed` when colour is stripped). ConvNeXt-Tiny reached `85.07%` on grayscale because its selected checkpoint was epoch 28 (~4.7× more grayscale training exposures than SEEDRA's epoch 6).
6. **NLL vs MaxViT-Tiny (`0.7115` vs `0.3623`) is pure out-of-wave overconfidence, NOT worse ranking:** SEEDRA already beats EVERY model on **early-wave NLL (`0.1739` vs MaxViT `0.2713`)** and **overall Brier (`0.2066` vs MaxViT `0.2095`)**. Its overall NLL penalty comes from `65/84` errors at `p >= 0.95` (mostly the `48` red-coated late `c2` errors: late-wave NLL `2.0151`). A single descriptive in-sample scalar temperature ($T=3.07$) drops SEEDRA's NLL to `0.3511`, beating MaxViT-Tiny (`0.3549` after $T=1.18$).
7. **384×384 compatibility is 100% green across all 8 models (`0.74–2.04 GiB` VRAM, `1.03–1.45×` step time), BUT resolution is NOT the primary blocker:** While `384×384` boosts high-pass foreground detail retention from `37.3% → 61.4%` and plausibly helps subtle interior spotting on `c5` (`14` errors), it **cannot** fix the `48` zero-support red-coated `c2` colour-brand shortcut.

---

## 1. Experiment Reconstruction & Independent Verification

Every model's `best.pt` SHA-256, `best_epoch`, `state.json`, `artifacts.json`, `history.json[best_epoch-1]`, `val_metrics.json`, `models/<k>/config.json`, and `val_predictions.csv` were cross-verified programmatically with **zero discrepancies** (`max |Δprob| <= 1e-6` between CSV and full-precision JSON; all 8 models' reported metrics match `best_epoch` and **not** `final_epoch`).

### Shared Locked Settings (Verified Identical Across All 8 Models)
- **Resolution & Precision:** `224×224`, `BF16` autocast, deterministic CUDA, seed `42`.
- **Optimizer & LR:** AdamW, `weight_decay = 0.03` (`0.0` on $\le 1$D/bias/GRN), backbone LR `2.5e-5`, head/readout LR `5.0e-4`, cosine LR over `50` epochs (`7.5%` linear warmup = `416` of `5,550` steps), microbatch `4 × 8` accumulation = effective batch `32`.
- **Budget & Early Stopping:** Max `50` epochs, patience `12`, checkpoint selection by val joint macro-F1 → accuracy → earliest epoch.
- **Class Weights (training `n=3,535`, unit-mean inverse-sqrt):** `c0=1.1274` (`n=368`), `c1=0.9155` (`n=558`), `c2=0.8874` (`n=594`), `c3=1.3491` (`n=257`), `c4=0.8829` (`n=600`), `c5=0.8742` (`n=612`), `c6=1.0195` (`n=450`), `c7=2.2073` (`n=96`).
- **Realized Crop-First Sampler Rates (verified over `63,630` SEEDRA training draws):** `49.79%` cropped / `50.21%` segmented (`0%` routine uncropped); four branches `24.78%` elig-crop / `25.06%` elig-seg / `25.01%` prot-crop / `25.14%` prot-seg; realized eligible transform rates: rotation `50.6%`, brightness `25.2%`, contrast `9.8%`, soft shadow `10.0%`, colour jitter `49.5%`, partial FG norm `50.1%`, grayscale `30.5%` — matching nominal targets within sampling noise.
- **Grad-CAM Regularizer:** Base weights `0.05` orig / `0.025` crop / `0.0` seg, `2 px` dilation, independent 30-epoch cosine decay reaching exact `0.0` at epoch 30 and staying exact `0.0` on epochs `30–50` (verified in `convnext_tiny`, `swin_tiny`, `tf_efficientnetv2_s` logs: `cam_decay=0.0`, `train_cam_loss=0.0`, `cam_eligible=0` from epoch 30 onward).
- **Auxiliary Mask Loss:** `0.1 × 0.5(BCE + Dice)` on `seedra` only (`0.0` on all 7 baselines).

| # | Model | Pretrained Weights (`timm`) | Params (Total=Trainable) | Best / Final Ep | Stop Reason | Val Acc (Best vs Final) | Val NLL (Best vs Final) | Duration | Peak VRAM |
|---:|---|---|---:|---|---|---|---:|---:|---:|
| 1 | `seedra` | `convnext_tiny.in12k_ft_in1k` | 28,923,603 | 6 / 18 | patience 12 | 0.8890 vs 0.8071 | 0.7115 vs 2.8175 | 1298.9s | 0.93 GiB |
| 2 | `convnext_tiny` | `convnext_tiny.in12k_ft_in1k` | 27,824,742 | 28 / 40 | patience 12 | 0.8679 vs 0.8441 | 1.2731 vs 1.6770 | 2192.3s | 0.79 GiB |
| 8 | `maxvit_tiny_tf_224` | `maxvit_tiny_tf_224.in1k` | 30,454,256 | 5 / 17 | patience 12 | 0.8587 vs 0.8111 | 0.3623 vs 0.9298 | 1315.4s | 1.19 GiB |
| 3 | `densenet201` | `densenet201.tv_in1k` | 18,333,711 | 7 / 19 | patience 12 | 0.8507 vs 0.8230 | 0.5016 vs 0.8758 | 1463.9s | 0.77 GiB |
| 7 | `swin_tiny_patch4_window7_224` | `swin_tiny_patch4_window7_224.ms_in1k` | 27,523,968 | 30 / 42 | patience 12 | 0.8494 vs 0.8309 | 1.2716 vs 1.5114 | 2423.3s | 0.82 GiB |
| 6 | `deit_small_patch16_224` | `deit_small_patch16_224.fb_in1k` | 21,667,974 | 6 / 18 | patience 12 | 0.8362 vs 0.8164 | 0.8074 vs 1.3950 | 1016.8s | 0.67 GiB |
| 5 | `tf_efficientnetv2_s` | `tf_efficientnetv2_s.in21k_ft_in1k` | 20,339,156 | 42 / 50 | max ep 50 | 0.8230 vs 0.7992 | 0.8275 vs 1.0617 | 3150.6s | 0.71 GiB |
| 4 | `resnet50` | `resnet50.a1_in1k` | 23,573,499 | 17 / 29 | patience 12 | 0.8045 vs 0.7477 | 0.5365 vs 0.7976 | 1583.8s | 0.65 GiB |

---

## 2. Revised SEEDRA Architecture Forensic Verification

### Verified Source Implementation & Exact Line References
All modules reside in [src/models/revised_seedra.py](file://<REPO>/src/models/revised_seedra.py) (`READOUT_REVISION = "gated_residual_adaptive_photometry_v2"`):
- **Direct global pathway:** `self.base_heads = nn.ModuleDict({a: nn.Linear(native_dim, 2) ...})` (`L480`), applied directly to un-detached ConvNeXt-Tiny `native` pooled features (`L624`, `base_a = self.base_heads[a](native)`). Functionally identical to `convnext_tiny`'s baseline head (`L756–765`).
- **Attribute-specific gated residual classification:** `self.residual_gate_logits` initialized at `RESIDUAL_GATE_INIT_LOGIT = math.log(0.15/0.85) = -1.734601` (`L35–36`, `L481–483`), combined in FP32 as `logits[a] = base_a.float() + torch.sigmoid(self.residual_gate_logits[a].float()) * corr_a.float()` (`L623–630`).
- **Adaptive photometric reliability gating:** 10 non-photometric evidence tokens (`d1+, d1-, d2+, d2-, m2b, m2i, m3b, m3i, native, deep`) enter 4-head cross-attention `self.attn` (`L472–476`, `L579–592`) and `z_spatial = self.out_norm(q + read)` (`L593`). Photometric Lab/HSV vector `color_stats` (`rgb_to_lab_hsv_stats`, `L342–390`) is zero-masked before and after `self.color_abs` (`L595–609`). `self.photo_gate` (`Linear(384,64) -> GELU -> Linear(64,3)`, `L461–469`) outputs `raw_rel = sigmoid(...)`, masked by `color_valid` (`L610–612`), and fused **after `out_norm`** (`z_attr = z_spatial + photo_rel.unsqueeze(-1) * color_tok.unsqueeze(1)`, `L613`). Because `self.heads[a]` (`L484–493`) contains **no LayerNorm**, subsequent normalization **cannot** cancel gating, and invalid support produces exact zero (`L611–613`; live `best.pt` check confirmed `photo_gates_max_abs = 0.0` on zero support).
- **Learned queries, FPN mask head, local deviation, regional bands, joint product:** `self.queries` (`L475`), `ForegroundMaskHead` (`L393–426`, stages 1–3 → `56×56`), `derive_soft_regions` (`L502–506`, 3×3 min-pool), `soft_local_deviation` (`L290–314`, 5×5 center-excluded), `soft_moments` (`L275–287`), and product-based 8-class joint probabilities in `src/models/classifier.py:probabilities`.
- **Optimizer group assignment (verified directly from `models/seedra/checkpoints/last.pt`):** Group 0 (`27,756,000` encoder 2D+ weights, `lr=2.5e-5`, `wd=0.03`), Group 1 (`64,128` encoder $\le 1$D/bias/GRN, `lr=2.5e-5`, `wd=0.0`), Group 2 (`1,097,504` readout 2D+ weights including `base_heads.*.weight` and `photo_gate.{0,2}.weight`, `lr=5.0e-4`, `wd=0.03`), Group 3 (`5,971` readout $\le 1$D/bias including all 3 scalar `residual_gate_logits`, `lr=5.0e-4`, `wd=0.0`). **Zero parameter-group bugs.**

### Empirical Effectiveness Audit on `models/seedra/checkpoints/best.pt` (Validation-Only Inference)

| Inference Pathway Ablation (on identical frozen `best.pt`, ep 6) | Correct / 757 | Accuracy | Macro-F1 | NLL | Brier | ECE | Flips vs Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_only` (`Linear_a(native)` alone) | 672/757 | 0.8877 | 0.8682 | 0.6538 | 0.2052 | 0.0898 | 3 (+2 / -1) |
| `correction_only` (`EvidenceMLP_a` alone) | 523/757 | 0.6909 | 0.6250 | 0.9251 | 0.4618 | 0.1745 | — |
| `final_without_photometry` (`photo_gate` forced to `0`) | 673/757 | 0.8890 | 0.8701 | 0.6990 | 0.2066 | 0.0933 | 0 (0 / 0) |
| **`final_full` (reported SEEDRA)** | **673/757** | **0.8890** | **0.8701** | **0.7115** | **0.2066** | **0.0915** | 0 |

#### Key Mechanistic Findings (Facts vs. Hypotheses)
- **Fact 1 — Residual gates barely moved:** Initialized at `0.1500`, learned values are `license=0.1516`, `crop=0.1557`, `quality=0.1512` at best epoch 6 (and only `0.1566`, `0.1562`, `0.1543` by final epoch 18). Measured gradient norm on `residual_gate_logits` is tiny (`0.0123` at ep 6 vs `5.539` on `base_heads`), and $\sigma'(-1.735)=0.1275$ further damps movement. Consequently, `|gate * corr_margin| / |base_margin|` is only **`4.55%`** (`license`), **`7.97%`** (`quality`), and **`30.68%`** (`crop`, 100% sign-aligned with `base`).
- **Fact 2 — Photometric gate did not collapse to 0, saturated on `crop_type`, and had zero decision-flip impact at ep 6:** Validation means: `license=0.559 ± 0.158`, `crop=0.974 ± 0.011` (**saturated near 1.0**), `quality=0.526 ± 0.245`. On grayscale validation, `photo_gate` reduced `license` reliability (`0.559 → 0.408`), yet forcing `photo_gate = 0` changed **0/757** clean decisions and **1/757** grayscale decisions (`451 → 452`).
- **Fact 3 — Auxiliary losses do NOT dominate backbone classification gradients:** Measured on a live validation batch at ep 6 (`best.pt`), `||∇_{stages 0..2} L_cls|| = 83.19` vs `||∇_{stages 0..2} (0.1 L_mask)|| = 0.0757` (`0.09%`) and `||∇_{stages 0..2} L_cam|| = 0.0931` (`0.11%`); cosine similarity between `∇ L_cls` and `∇ (0.1 L_mask)` on stages 0–2 is `-0.131` (ep 6) and `+0.045` (ep 18). On late training epochs (`ep 16–18`), scalar `0.1 × L_mask` (`0.0036`) exceeds scalar `L_cls` (`0.0016`) only because `train_acc` hit `99.9%` (`L_cls → 0`), not because mask loss overwhelms misclassified gradients.
- **Hypothesis (not yet proven causally):** Because `base_only` (`672/757 = 88.77%`) beats `convnext_tiny` (`657/757 = 86.79%`) by `+15` images using the exact same `Linear(768, 2)` architecture, SEEDRA's advantage came either from (a) **multi-task training regularization / representation shaping of the ConvNeXt-Tiny backbone** by the FPN mask head + multi-stage readout losses, or (b) **single-seed (`seed=42`) trajectory variance** at epoch 6. Controlled multi-seed ablations (`convnext_tiny` vs `convnext_tiny + mask_head` vs `SEEDRA`) are required to separate (a) from (b).

---

## 3. Complete Classification Error Analysis

| Rank | Model | Correct/757 | Acc | Macro-F1 | Weighted-F1 | Bal. Acc | Lic / Crop / Qual Acc | Total Err | Err `p>=0.90` / `>=0.99` | False-Good / False-Bad |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| 1 | `seedra` | 673/757 | 0.8890 | 0.8701 | 0.8821 | 0.8670 | 0.991 / 1.000 / 0.897 | 84 | 66 / 51 | 22 / 56 |
| 2 | `convnext_tiny` | 657/757 | 0.8679 | 0.8387 | 0.8595 | 0.8381 | 0.997 / 0.999 / 0.872 | 100 | 86 / 77 | 25 / 72 |
| 3 | `maxvit_tiny_tf_224` | 650/757 | 0.8587 | 0.8154 | 0.8608 | 0.8316 | 0.996 / 0.999 / 0.861 | 107 | 28 / 2 | 36 / 69 |
| 4 | `densenet201` | 644/757 | 0.8507 | 0.8224 | 0.8483 | 0.8439 | 0.997 / 0.997 / 0.851 | 113 | 32 / 0 | 15 / 98 |
| 5 | `swin_tiny_patch4_window7_224` | 643/757 | 0.8494 | 0.8168 | 0.8466 | 0.8395 | 0.996 / 1.000 / 0.852 | 114 | 99 / 79 | 19 / 93 |
| 6 | `deit_small_patch16_224` | 633/757 | 0.8362 | 0.8001 | 0.8309 | 0.8077 | 0.997 / 1.000 / 0.838 | 124 | 92 / 57 | 36 / 87 |
| 7 | `tf_efficientnetv2_s` | 623/757 | 0.8230 | 0.7826 | 0.8219 | 0.8033 | 0.988 / 0.983 / 0.848 | 134 | 73 / 33 | 21 / 94 |
| 8 | `resnet50` | 609/757 | 0.8045 | 0.7592 | 0.7941 | 0.7747 | 0.999 / 0.992 / 0.811 | 148 | 23 / 0 | 35 / 108 |

### SEEDRA Per-Class Performance (`n=757`)
| Class | Label | Support | Correct | Errors | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| c0 | `licensed/kumra/good` | 179 | 177 | 2 | 0.9725 | 0.9888 | 0.9806 |
| c1 | `licensed/kumra/bad` | 52 | 47 | 5 | 1.0000 | 0.9038 | 0.9495 |
| c2 | `licensed/usta/good` | 97 | 47 | 50 | 0.9592 | 0.4845 | 0.6438 |
| c3 | `licensed/usta/bad` | 128 | 123 | 5 | 0.7193 | 0.9609 | 0.8227 |
| c4 | `unlicensed/kumra/good` | 116 | 109 | 7 | 0.8720 | 0.9397 | 0.9046 |
| c5 | `unlicensed/kumra/bad` | 42 | 28 | 14 | 0.8000 | 0.6667 | 0.7273 |
| c6 | `unlicensed/usta/good` | 115 | 114 | 1 | 0.9744 | 0.9913 | 0.9828 |
| c7 | `unlicensed/usta/bad` | 28 | 28 | 0 | 0.9032 | 1.0000 | 0.9492 |

### SEEDRA Error Decomposition (`84` Total Errors)
- **Attribute error pattern:** Quality-only = **`77` (`91.7%`)**, License-only = **`6` (`7.1%`)**, Crop-only = **`0` (`0.0%`)**, Multi-attribute (`license+quality`) = **`1` (`1.2%`)**.
- **Top confused pairs:** `c2->c3`: 48, `c5->c4`: 14, `c4->c5`: 7, `c1->c0`: 5, `c3->c7`: 2, `c0->c4`: 2, `c2->c6`: 2, `c3->c2`: 2, `c3->c6`: 1, `c6->c7`: 1.
- **Additional correct predictions required from `673/757` (`88.90%`):** **90pct** (`682/757`, `90.09%`): **`+9`**, **92pct** (`697/757`, `92.07%`): **`+24`**, **93pct** (`705/757`, `93.13%`): **`+32`**, **95pct** (`720/757`, `95.11%`): **`+47`**.
- **Full machine-readable inventory:** `audit/error_inventory.csv` & `audit/error_inventory_seedra_84.json` (all 84 SEEDRA errors) plus `audit/validation_inventory_all_757.csv` (all 757 val records with probabilities, attribute flags, acquisition group, wave, EXIF day, crop/FG/mask stats, Lab colour stats, and all-8-model predictions).

---

## 4. Paired Sample-Level Comparisons & 10,000-Replicate Group Bootstraps

| Tier | Baseline | Both OK | Both Err | SEEDRA Only | Base Only | Δ Acc | 10k Stratified Group 95% CI (`p`) | Δ F1 | 10k Stratified F1 95% CI | 10k Unstratified Acc 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **primary** | `convnext_tiny` | 645 | 72 | 28 | 12 | +0.0211 | [+0.0019, +0.0389] (`0.0388`) | +0.0313 | [-0.0039, +0.0573] | [-0.0020, +0.0450] |
| **exploratory** | `maxvit_tiny_tf_224` | 608 | 42 | 65 | 42 | +0.0304 | [-0.0604, +0.1244] (`0.5098`) | +0.0546 | [-0.0388, +0.1362] | [-0.0924, +0.1429] |
| **exploratory** | `densenet201` | 627 | 67 | 46 | 17 | +0.0383 | [-0.0086, +0.0884] (`0.2020`) | +0.0476 | [-0.0255, +0.1063] | [-0.0148, +0.1086] |
| **exploratory** | `swin_tiny_patch4_window7_224` | 628 | 69 | 45 | 15 | +0.0396 | [-0.0079, +0.0872] (`0.1356`) | +0.0532 | [-0.0310, +0.0853] | [-0.0161, +0.1041] |
| **exploratory** | `deit_small_patch16_224` | 621 | 72 | 52 | 12 | +0.0528 | [+0.0040, +0.1003] (`0.0314`) | +0.0700 | [+0.0023, +0.1208] | [-0.0032, +0.1156] |
| **exploratory** | `tf_efficientnetv2_s` | 605 | 66 | 68 | 18 | +0.0661 | [+0.0080, +0.1329] (`0.0250`) | +0.0875 | [+0.0061, +0.1734] | [-0.0019, +0.1468] |
| **exploratory** | `resnet50` | 591 | 66 | 82 | 18 | +0.0845 | [+0.0225, +0.1465] (`0.0078`) | +0.1109 | [+0.0268, +0.2154] | [+0.0079, +0.1634] |

### Methodological Note on Small Group Counts & Missing-Class Replicates
- Validation contains **32 indivisible burst groups** with class counts `[c0:4, c1:2, c2:2, c3:11, c4:2, c5:5, c6:4, c7:2]`. Four classes (`c1, c2, c4, c7`) have only **2 independent groups**.
- Under **unstratified** whole-group resampling (`10,000` draws), **`4,493 / 10,000 (44.93%)`** replicates drop at least one class (`c1` dropped 1,240×, `c2` 1,250×, `c4` 1,288×, `c7` 1,236× — matching the theoretical $(30/32)^{32}=12.7\%$ per 2-group class). In our unstratified audit, absent classes are **excluded** from present-class macro-F1 (never scored as 0); even so, unstratified Acc CI for `seedra - convnext_tiny` widens to `[-0.20 pp, +4.50 pp]`, reflecting low group-level statistical power.
- Under **class-stratified** whole-group resampling (`0` absent classes), `seedra - convnext_tiny` reaches statistical significance on Accuracy (`+2.11 pp`, 95% CI `[+0.19, +3.89 pp]`, `p=0.0388`), NLL (`-0.5617`, `[-1.0016, -0.1883]`), and Brier (`-0.0424`, `[-0.0793, -0.0054]`), while Macro-F1 (`+3.13 pp`, `[-0.39, +5.73 pp]`, `p=0.0812`) barely includes zero.
- **Concentration of wins/losses:** Against `convnext_tiny`, SEEDRA's `+16` net advantage comes from `bg11_c4_n104` (`+8`), `bg13_c2_n093` (`+5`), `c5` early bursts (`+5`), and `c6` (`+3`), slightly offset by `-2` on `c0` and `-3` on `c3`. Against `maxvit_tiny`, the wide CI (`[-6.04, +12.44 pp]`) reflects sharp group-level trade-offs: MaxViT wins `+30` on `bg13_c2_n093` (red-coated `c2`), while SEEDRA wins `+27` on `bg11_c4_n104`, `+15` on `bg16_c1_n051`, and `+14` on `c6` (`bg30_c6_n025` `+11`).
- **Shared all-8-model errors:** **`23`** specimens are misclassified by **every single architecture** (`17` in `bg13_c2_n093` red-coated `c2`, `2` in `bg16_c1_n051`, `2` in `c5`, `1` in `bg11_c4_n104`, `1` in `bg22_c6_n035`), and **`66`** specimens (`43 + 23`) are missed by $\ge 7/8$ architectures. These labels are **never** altered; the `17` red-coated `c2` consensus errors directly reflect the zero-support training confound rather than mislabeling.

---

## 5. Training Dynamics & Why SEEDRA Peaked at Epoch 6 vs. ConvNeXt-Tiny at Epoch 28

| Model | Best / Final Ep | Ep 6 Val (Acc / F1 / NLL) | Best Val (Acc / F1 / NLL) | Train Acc @ Best (Gap) | Final Val NLL | Post-Ep4 Val F1 Std | Top-5 Epochs |
|---|---:|---|---|---|---:|---:|---|
| `seedra` | 6 / 18 | 0.8890 / 0.8701 / 0.711 | 0.8890 / 0.8701 / 0.711 | 0.9825 (+9.3 pp) | 2.817 | 0.0395 | `[6, 10, 9, 17, 13]` |
| `convnext_tiny` | 28 / 40 | 0.8653 / 0.8316 / 1.026 | 0.8679 / 0.8387 / 1.273 | 0.9989 (+13.1 pp) | 1.677 | 0.0344 | `[28, 17, 6, 29, 30]` |
| `maxvit_tiny_tf_224` | 5 / 17 | 0.8349 / 0.7871 / 0.448 | 0.8587 / 0.8154 / 0.362 | 0.9697 (+11.1 pp) | 0.930 | 0.0143 | `[5, 11, 9, 4, 3]` |
| `densenet201` | 7 / 19 | 0.8137 / 0.7734 / 0.674 | 0.8507 / 0.8224 / 0.502 | 0.8546 (+0.4 pp) | 0.876 | 0.0284 | `[7, 5, 2, 13, 3]` |
| `swin_tiny_patch4_window7_224` | 30 / 42 | 0.7900 / 0.7543 / 1.728 | 0.8494 / 0.8168 / 1.272 | 0.9983 (+14.9 pp) | 1.511 | 0.0246 | `[30, 20, 25, 11, 24]` |
| `deit_small_patch16_224` | 6 / 18 | 0.8362 / 0.8001 / 0.807 | 0.8362 / 0.8001 / 0.807 | 0.9844 (+14.8 pp) | 1.395 | 0.0236 | `[6, 9, 17, 18, 16]` |
| `tf_efficientnetv2_s` | 42 / 50 | 0.7701 / 0.7192 / 0.767 | 0.8230 / 0.7826 / 0.828 | 0.9946 (+17.2 pp) | 1.062 | 0.0253 | `[42, 31, 44, 36, 30]` |
| `resnet50` | 17 / 29 | 0.7199 / 0.6759 / 0.776 | 0.8045 / 0.7592 / 0.536 | 0.8687 (+6.4 pp) | 0.798 | 0.0372 | `[17, 13, 19, 11, 23]` |

### Forensic Explanation of SEEDRA (Ep 6) vs. ConvNeXt-Tiny (Ep 28)
- **Both models actually converged to their accuracy plateau by epoch 6:** At epoch 6, `convnext_tiny` ALREADY achieved `val_acc = 0.8653, val_f1 = 0.8316, val_nll = 1.026` — only **`2` images (`0.26 pp`)** below its epoch-28 peak (`0.8679, 0.8387`), with **worse NLL at epoch 28 (`1.273`)** and `99.89%` training accuracy!
- **Patience-reset mechanics explain the 22-epoch gap:** Because both models exhibited high epoch-to-epoch validation volatility on the out-of-wave late bursts (`post_ep4_val_f1_std = 0.0395` for SEEDRA, `0.0344` for ConvNeXt-Tiny), `convnext_tiny`'s lower epoch-6 baseline (`0.8316`) was edged out by `+0.0033` F1 at epoch 17 (`0.8350`), resetting patience 12, and again by `+0.0038` F1 at epoch 28 (`0.8387`). SEEDRA hit a much higher peak at epoch 6 (`0.8701`), which subsequent noisy epochs (`ep 10 = 0.8585`, `ep 9 = 0.8431`, `ep 17 = 0.8389`) did not surpass, triggering early stop at `6 + 12 = 18`.
- **Overfitting diagnosis (supported by evidence):** Neither model suffered from competing auxiliary losses (mask gradients are `< 0.1%` of cls gradients) nor excessive regularization. Instead, both ConvNeXt-Tiny models memorize the `3,535`-image training set rapidly (`train_acc = 95.7%` by ep 2, `98.2%` by ep 6, `99.9%` by ep 18), driving training cross-entropy toward `0` and inflating logit margins (`|base_margin| ≈ 10.5–13.1`), which produces volatile late-wave decision boundaries and exploding validation NLL (`0.380 @ ep 1 → 0.711 @ ep 6 → 2.817 @ ep 18`).

---

## 6. Acquisition Shift, Coating-Colour Shortcut & Robustness Audit

### A. Acquisition Representation Gap (Development Only)
| Condition | n | SEEDRA | ConvNeXt-T | MaxViT-T | DenseNet-201 | Swin-T | DeiT-S | EffNetV2-S | ResNet-50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Day: `UNSEEN_class_day_in_train` | 320 | 0.7906 | 0.7469 | 0.7188 | 0.6937 | 0.6687 | 0.6625 | 0.6406 | 0.5906 |
| Day: `train_has_class_day` | 437 | 0.9611 | 0.9565 | 0.9611 | 0.9657 | 0.9817 | 0.9634 | 0.9565 | 0.9611 |
| Wave: `UNSEEN_class_wave_in_train` | 205 | 0.7024 | 0.6488 | 0.7317 | 0.5756 | 0.5951 | 0.6098 | 0.6098 | 0.5220 |
| Wave: `train_has_class_wave` | 552 | 0.9583 | 0.9493 | 0.9058 | 0.9529 | 0.9438 | 0.9203 | 0.9022 | 0.9094 |
| Cohort: `early` | 536 | 0.9571 | 0.9478 | 0.9030 | 0.9515 | 0.9422 | 0.9179 | 0.8993 | 0.9086 |
| Cohort: `late` | 221 | 0.7240 | 0.6742 | 0.7511 | 0.6063 | 0.6244 | 0.6380 | 0.6380 | 0.5520 |
| Format: `HEIF|.heic` | 270 | 0.9370 | 0.9148 | 0.9000 | 0.9148 | 0.9185 | 0.9296 | 0.8741 | 0.9148 |
| Format: `MPO|.dng` | 28 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9643 | 1.0000 | 1.0000 |
| Format: `MPO|.jpg` | 459 | 0.8540 | 0.8322 | 0.8257 | 0.8039 | 0.7996 | 0.7734 | 0.7821 | 0.7277 |

### B. Discovery of the Zero-Support Red-Coated `c2` Brand-Colour Confound
- **Training (`n=3,535`):** `train_c2` (`licensed/usta/good`, `n=594`) has **`0` (`0.0%`)** red-coated seeds (`Lab a* > 20`); `train_c3` (`licensed/usta/bad`, `n=257`) has **`54` (`21.0%`)** red-coated seeds. Thus in training, **100% of red-coated usta seeds are labeled `bad`**!
- **Validation (`n=97` `c2`):** `48` red-coated `c2` seeds (all in `bg13_c2_n093`, `2026-10-01`) vs `49` yellow/non-red `c2` seeds:

| Model | Val `c2` Red-Coated (`n=48`, unseen in `train_c2`) | Val `c2` Yellow/Non-Red (`n=49`) |
|---|---:|---:|
| `seedra` | 0/48 (0.0%) | 47/49 (95.9%) |
| `convnext_tiny` | 0/48 (0.0%) | 42/49 (85.7%) |
| `maxvit_tiny_tf_224` | 30/48 (62.5%) | 47/49 (95.9%) |
| `densenet201` | 0/48 (0.0%) | 45/49 (91.8%) |
| `swin_tiny_patch4_window7_224` | 0/48 (0.0%) | 47/49 (95.9%) |
| `deit_small_patch16_224` | 0/48 (0.0%) | 47/49 (95.9%) |
| `tf_efficientnetv2_s` | 2/48 (4.2%) | 49/49 (100.0%) |
| `resnet50` | 0/48 (0.0%) | 35/49 (71.4%) |

- **Additional representation gap (`c5` early):** All 4 early `c5` val bursts (`bg43/44/46/47`, `n=26`) have only **`1`** early `c5` specimen in all of training (`611/612` training `c5` are `late`); SEEDRA makes `14` errors there (and `0` errors on late `c5`, `16/16`). Together, zero/one-shot wave-class cells account for **`75 / 84 (89.3%)`** of all SEEDRA errors! Segmentation fallback status: `0/757` fallbacks in validation.

### C. Background-Swap & Photometric Stress Diagnostics
- **Background replacement (`3-swap`):** SEEDRA achieves the **highest absolute 3-swap accuracy (`86.83%`)** and **highest neutral-fill accuracy (`87.58%`, flip `1.32%`)**, with `tiled_bg_only` near chance (`12.29%`, matching 1/8 = `12.5%`). ConvNeXt-Tiny has slightly lower 3-swap flip (`2.55%` vs SEEDRA `4.01%`) and lower stage-4 signed CAM BG mass (`3.33%` vs `11.30%`, expected because ConvNeXt-Tiny trained 28 CAM epochs vs SEEDRA's 6).
- **Exposure, WB, saturation & colour shifts:** SEEDRA beats or matches every baseline on cool WB (`88.90%` at `wb_cool10/20`, `0.8–1.8%` flip), dark exposure (`88.51%` at `ev_m070`), `sat_070` (`88.24%`), and `equalized_fg_means` (`87.58%`, #1 of 8!). SEEDRA is more sensitive than ConvNeXt-Tiny to strong brightening (`ev_p070`: `83.09%` vs `84.41%`) and **dramatically more sensitive to grayscale (`59.58%` vs `85.07%`)**, proven in Section 2 to be an epoch-6 grayscale-exposure artifact (`base_only = 59.71%`, `223/306` errors flipping coated `licensed/kumra` to `unlicensed`).

---

## 7. Resolution Audit (`224×224` vs. `384×384`) & 8-Model Compatibility

### A. Effective Foreground Resolution & Detail Retention (`n=757` Validation Crops)

| Metric | All Val Med (`224` → `384`) | SEEDRA Correct Med (`224`) | SEEDRA Error Med (`224`) | Within-`c2` Correct vs Error (`224`) | Within-`c5` Correct vs Error (`224`) |
|---|---|---|---|---|---|
| Downscale ratio | 5.45× → 3.18× | 5.25× | 6.26× (p=0.0026) | 5.72× vs 6.44× | 5.98× vs 3.82× |
| Effective FG pixels | 14,358 → 42,239 (2.94×) | 14,259 | 14,639 (p=0.625) | 18,313 vs 15,052 | 14,701 vs 12,025 |
| Effective bbox min side | 107 px → 184 px | 106 px | 108 px (p=0.976) | — | — |
| FG PSNR (dB) | 29.00 → 33.86 dB | 28.89 dB | 29.71 dB | — | — |
| High-pass texture retention | 37.3% → 61.4% | 37.2% | 37.8% (p=0.559) | 35.1% vs 37.8% | 35.1% vs 47.5% |
| Boundary gradient retention | 74.3% → 88.2% | 75.5% | 63.5% (p<1e-6) | 75.3% vs 59.4% | 76.3% vs 82.2% |
| 95th-pct fine defect retention | 35.8% → 59.4% | 36.0% | 35.5% (p=0.853) | 32.6% vs 35.0% | 34.1% vs 46.5% |

- **Balanced assessment of 384×384:** Moving from `224` to `384` yields a substantial physical signal recovery (`+2.94×` foreground pixels, high-pass texture retention `37.3% → 61.4%`, fine-defect contrast retention `35.8% → 59.4%`). Visual inspection of `montages/montage_seedra_errors.png` shows fine surface spotting/pitting on intact `c5` kumra seeds (`1d2540ea`, `c53522a9`) is noticeably softened at `224` and sharper at `384` — so `384` **plausibly** aids subtle defect errors (`c5`: 14 errors, `c4`: 7, `c1`: 5). **However**, overall `eff_fg_pixels_224` (`p=0.625`) and `hp_retention_224` (`p=0.559`) do **not** separate SEEDRA errors from correct predictions, and the apparent `c2` boundary-gradient/downscale difference is **100% confounded** by the red-coated vs yellow-coated brand shift inside `bg13_c2_n093`. Higher resolution **cannot** solve a zero-support colour-brand shortcut on its own, and no accuracy gain is claimed without a controlled trained comparison.

### B. Live 384×384 Compatibility Probe Across All 8 Models (`RTX 5070 Ti`, Pinned Weights, Synthetic Tensors)
- Zero hardcoded `224` blockers in training forward/backward logic (`DEFAULT_SIZE = 224` in `campaign.py:111`, `size = 224` defaults in `config.py:42` and `revised_seedra.py:207`, `seedra-224-review.zip` filename in `campaign.py`, and `REGION_DERIVATION_NOTE` text only). Resolution-scaled CAM dilation automatically scales `scale_dilation_px(384, 4) = 3 px`.

| Model | Direct 384 OK | CAM Grid (384) | Mask HW | CAM-Only NZ Grads (Finite) | VRAM `b=4` (224 → 384) | Step Slowdown | Special Handling Notes |
|---|---|---|---|---:|---|---:|---|
| `seedra` | `True` | `[12, 12]` | `[96, 96]` | 247 (`True`) | 0.60G → 1.32G | 1.12× | Stages `96×96, 48×48, 24×24, 12×12`; FPN mask head `96×96`; `3×3` soft erosion becomes finer (`1/96` vs `1/56` of width). |
| `convnext_tiny` | `True` | `[12, 12]` | `None` | 182 (`True`) | 0.49G → 0.94G | 1.18× | None |
| `densenet201` | `True` | `[12, 12]` | `None` | 605 (`True`) | 0.57G → 1.36G | 1.03× | None |
| `resnet50` | `True` | `[12, 12]` | `None` | 162 (`True`) | 0.41G → 0.74G | 1.45× | None |
| `tf_efficientnetv2_s` | `True` | `[12, 12]` | `None` | 453 (`True`) | 0.49G → 1.08G | 1.06× | None |
| `deit_small_patch16_224` | `True` | `[24, 24]` | `None` | 152 (`True`) | 0.42G → 1.15G | 1.42× | Bicubic interpolation of `pos_embed` (`14×14 → 24×24`, `[1, 577, 384]`); works cleanly with existing pin. |
| `swin_tiny_patch4_window7_224` | `True` | `[12, 12]` | `None` | 174 (`True`) | 0.52G → 1.09G | 1.07× | Fixed `7×7` window with dynamic padding on `96/48/24/12` grids; existing pin works cleanly. |
| `maxvit_tiny_tf_224` | `True` | `[12, 12]` | `None` | 459 (`True`) | 0.86G → 2.04G | 1.10× | `timm` auto-rescales block/grid partitions `7×7 → 12×12` and interpolates rel-pos bias tables; works cleanly with existing pin. |

---

## 8. Independent Assessment of Proposed Architectural Candidates

| Candidate | Supporting Evidence | Counterevidence | Complexity | Verification Required | Recommendation |
|---|---|---|---|---|---|
| **A. Multi-scale local deviation (`3×3, 5×5, 7×7`)** | Subtle `c5` spots span varying spatial scales; fixed `5×5` at stage 1/2 (`56×56`, `28×28`) could miss very fine `3×3` blemishes or broader discolorations. | **Strong counterevidence:** SEEDRA's entire evidence readout currently changes only **3/757** predictions (`+1` net) because residual gates stayed at `0.151`, and `57%` of errors are the red-coated `c2` shortcut where multi-scale spatial residuals at `224` cannot override a `0/594` colour prior. Stages 1 (`56×56`) and 2 (`28×28`) already span 2× effective spatial scales. | Medium (`+3×` pooling ops, extra scale weights) | Controlled 3-seed ablation after residual readout is actually active | **Investigate later** (only after fixing residual-gate utilization & hue shortcut) |
| **B. Confidence-aware foreground pooling** | Conceptually protects against bad masks or fallback images. | **Refuted by data:** Predicted vs SAM mask IoU is **identical** on SEEDRA correct (`median 0.9763`) vs error (`median 0.9754`), uncertain pixel fraction (`0.2<p<0.8`) is identical (`0.0243` vs `0.0243`), FG mean prob is identical (`0.9853` vs `0.9852`), only `3/24` low-IoU (`<0.90`) samples are errors, and there are `0` val fallbacks. | Low–Medium | None warranted unless external 200-image test reveals segmentation failures | **Reject** |
| **C. Auxiliary mask-loss decay** | `mask_iou` already hits `0.9685` at ep 6 (`0.977` by ep 18), and scalar `0.1×L_mask` (`0.0036`) exceeds scalar `train_cls_loss` (`0.0016`) by ep 18. | **Counterevidence:** Live gradient norm audit shows `||∇ (0.1 L_mask)||` is only **`0.09%`** of `||∇ L_cls||` on stages 0–2 at ep 6 (`0.0757` vs `83.19`) with near-orthogonal cosine similarity (`-0.131` at ep 6, `+0.045` at ep 18). Furthermore, early mask supervision may be a major contributor to why `seedra`'s backbone beat `convnext_tiny`! | Low | Controlled ablation (`constant 0.1` vs `cosine decay` vs `0.0`) | **Investigate later** (low priority; no evidence of gradient conflict) |
| **D. Layer-wise LR decay (LLRD)** | Both `seedra` and `convnext_tiny` memorize training to `98.2%+` by ep 6 and overfit late-wave NLL; preserving early pretrained ConvNeXt texture filters while adapting deep stages more gently could reduce overfitting and grayscale forgetting. | `backbone_lr` is already `20×` smaller than `head_lr` (`2.5e-5` vs `5e-4`); standard ConvNeXt fine-tuning often uses LLRD `0.7–0.85`, which may slow early adaptation on small datasets (`3,535`) and introduces a backbone-specific tuning knob that must be kept fair across all 8 architectures (or tested symmetrically). | Low–Medium (needs fair stage-mapping across 7 backbones) | Controlled 3-seed comparison against current uniform `2.5e-5` backbone LR | **Investigate later** (secondary to fixing hue-shortcut + multi-seed validation) |
| **E. Existing gating mechanisms (residual & photo gates)** | Residual gates stayed frozen near `0.151–0.156` (net `+1` flip, `base_only = 88.77%`), `photo_gate` saturated at `0.974` on `crop_type` and flipped **0** predictions. Adding MORE complexity on top of inactive gates would be unscientific bloat. | Do **not** blindly pile on extra modules; instead, **ablate** the existing architecture first (and if revising gates later, test whether `residual_gate` needs a higher init/LR or whether `mask_head` alone drives most of the gain). | Zero (ablation) / Low | Controlled 3-seed ablation (`convnext_tiny` vs `+mask_head` vs `SEEDRA_v2` vs `SEEDRA_no_P`) | **Do not add complexity; ablate existing mechanisms first** |

---

## 9. Calibration & Reliability Analysis (Raw Probabilities Primary)

| Model | Raw NLL | Early NLL (`n=536`) | Late NLL (`n=221`) | Brier | ECE | Entropy | AURC | Risk @ 90% / 80% Cov | Mean Conf (OK / Err) | Val-Only Desc. Temp $T$ → NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `seedra` | 0.7115 | 0.1739 | 2.0151 | 0.2066 | 0.0915 | 0.0543 | 0.0390 | 8.96% / 7.92% | 0.983 / 0.940 | $T=3.07$ → `0.3511` |
| `convnext_tiny` | 1.2731 | 0.4781 | 3.2012 | 0.2490 | 0.1246 | 0.0192 | 0.0384 | 9.69% / 7.43% | 0.997 / 0.962 | $T=4.84$ → `0.3751` |
| `maxvit_tiny_tf_224` | 0.3623 | 0.2713 | 0.5831 | 0.2095 | 0.0485 | 0.2745 | 0.0367 | 10.43% / 8.09% | 0.924 / 0.757 | $T=1.18$ → `0.3549` |
| `densenet201` | 0.5016 | 0.1815 | 1.2779 | 0.2358 | 0.0592 | 0.2656 | 0.0355 | 11.16% / 8.75% | 0.933 / 0.778 | $T=1.42$ → `0.4595` |
| `swin_tiny_patch4_window7_224` | 1.2716 | 0.3171 | 3.5865 | 0.2838 | 0.1341 | 0.0446 | 0.0879 | 12.63% / 11.55% | 0.987 / 0.954 | $T=3.70$ → `0.5053` |
| `deit_small_patch16_224` | 0.8074 | 0.3059 | 2.0237 | 0.2945 | 0.1290 | 0.0962 | 0.1009 | 13.51% / 11.39% | 0.975 / 0.916 | $T=2.35$ → `0.5011` |
| `tf_efficientnetv2_s` | 0.8275 | 0.3748 | 1.9255 | 0.2951 | 0.1212 | 0.1491 | 0.0550 | 14.10% / 10.89% | 0.962 / 0.850 | $T=2.49$ → `0.5273` |
| `resnet50` | 0.5365 | 0.3145 | 1.0750 | 0.2953 | 0.0433 | 0.5007 | 0.0840 | 17.33% / 15.02% | 0.851 / 0.722 | $T=1.05$ → `0.5356` |

- **Why SEEDRA has higher accuracy (`88.90%` vs `85.87%`) and better Brier (`0.2066` vs `0.2095`) yet worse raw NLL (`0.7115` vs `0.3623`) than MaxViT-Tiny:**
  1. SEEDRA's wrong predictions are **disproportionately overconfident**: `65 / 84 (77.4%)` of SEEDRA errors have `p_max >= 0.95` and `51 / 84 (60.7%)` have `p_max >= 0.99` (mean confidence on wrong = `0.940`, mean NLL per error = `6.24 nats`, contributing `0.692` of SEEDRA's `0.7115` total NLL!). By contrast, MaxViT-Tiny has only `13 / 107 (12.1%)` errors at `p >= 0.95` and `2 / 107 (1.9%)` at `p >= 0.99` (mean confidence on wrong = `0.757`).
  2. **Wave decomposition:** On `early` wave (`n=536`), SEEDRA achieves the **lowest NLL of all 8 models (`0.1739` vs MaxViT `0.2713`)**. Nearly the entire NLL gap occurs on `late` wave (`n=221`: SEEDRA `2.0151` vs MaxViT `0.5831`), driven by the `48` zero-support red-coated `c2` specimens where ConvNeXt-Tiny features fire `c3` (`bad`) with `p > 0.99`.
  3. **Descriptive post-hoc temperature check (in-sample val only, NOT used for selection/test):** A single scalar $T=3.07$ lowers SEEDRA's NLL from `0.7115 → 0.3511`, matching/beating MaxViT-Tiny (`0.3549` at $T=1.18$). This confirms the NLL gap is **calibration sharpness**, not inferior discriminative quality (and explains why SEEDRA still beats ConvNeXt-Tiny's NLL by `-0.5617`!).

---

## 10. Next Experiment Recommendation (Minimal, Rigorous, Publishable Plan)

### Independent Verdict Among the 4 Strategic Options
- **Option 1 (Increase resolution to 384 with current architecture):** **Do NOT do this first as a blind 8-model sweep.** While all 8 models are 384-compatible (`<= 2.04 GiB` VRAM, `1.03–1.45×` time), `384` cannot fix the `48` red-coated `c2` colour-brand shortcut, and running a full 8-model `384` campaign before proving SEEDRA's multi-seed stability and architectural attribution risks burning compute without answering the two core reviewer questions.
- **Option 2 (Add more architectural complexity at 224 first):** **REJECT.** Adding multi-scale residuals or confidence pooling when the existing residual gate only moved `0.150 → 0.152` and flipped `3` samples would weaken scientific rigor.
- **Option 3 (Targeted training/augmentation fix at 224 vs. Option 4 multi-seed verification):** **Combine Option 4 FIRST with one tiny, surgical ablation pair (total minimum: 6–8 fast runs at 224px, ~2 hours total on RTX 5070 Ti!):**

### Recommended Minimal Experimental Sequence
1. **Step A — 3-Seed Verification + Mechanistic Attribution at `224×224` (Seeds `42, 43, 44`; 7 new fits total, ~2.3 hours):**
   - **Why 3 seeds (`42, 43, 44`) are essential:** SEEDRA peaked at volatile epoch 6 (`post_ep4_val_f1_std = 0.0395`), `base_only` already got `672/757`, and the primary `seedra - convnext_tiny` Macro-F1 CI `[-0.39, +5.73 pp]` barely touches zero. Single-seed superiority (`seed=42`) will not survive peer review without 3-seed mean ± SD.
   - **Exact 7 new fits (reusing existing seed-42 `seedra` and `convnext_tiny`):**
     - `seedra` on seeds `43, 44` (`2` fits)
     - `convnext_tiny` on seeds `43, 44` (`2` fits)
     - **`convnext_tiny + mask_head_only` ablation** (ConvNeXt-Tiny + FPN `0.1` mask loss, NO evidence readout/attention/P) on seeds `42, 43, 44` (`3` fits)
   - **Scientific payoff:** Immediately settles (i) whether SEEDRA's `+2.11 pp` gain over ConvNeXt-Tiny reproduces across seeds, and (ii) whether the gain comes from **auxiliary mask supervision alone** or from **SEEDRA's evidence-driven readout**!
2. **Step B — ONLY after Step A (if targeting `> 90%` and fixing the `0/48` red-coated `c2` + grayscale `59.6%` failure):**
   - Test **one** controlled factor at a time on `seedra` vs `convnext_tiny` (3 seeds each): **(i) `384×384` paired comparison** (only 2 models first, NOT all 8, to verify if `384` genuinely lifts `c5`/subtle defects and crosses `90%` before committing to an 8-model `384` suite), AND/OR **(ii) stronger hue/colour-invariance augmentation (`hue ±60–180°` applied symmetrically to all models)** — noting carefully that wider hue jitter could interact with `license_status` (coated vs uncoated), so it must be validated cleanly on `license_status` + `quality` together! (Note: `quality` uses coating-independent texture/cracks/spots, whereas `license_status` depends on coating presence — saturation/brightness rather than specific red vs yellow hue!)
3. **Step C — Lock the winning recipe across all 8 models (or top architectures) and run ONE sealed evaluation on the 200 independent external photographs.**
