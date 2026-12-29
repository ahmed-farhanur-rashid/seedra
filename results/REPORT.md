# SEEDRA 224×224 Second Campaign — Development Validation Report

> **Campaign:** `seedra_224_burst_70_15_15_v2` (distinct from archived Campaign 1 at `results/archive/2026-12-30_campaign1_224_burst_70_15_15/`).
> **Cohort Label:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, `32` whole burst super-groups across all 8 classes, `320/757` (`42.3%`) on calendar days absent from class training, deterministic cached cropped RGB with local background and full-frame localization fallback kept in denominator, single seed `42`).
> **Split & Leakage Disclosure:** This internal grouped split keeps all 76 class-pure capture-burst super-groups indivisible (`0` cross-partition byte/pixel duplicates, `0` same-class same-day 64-bit DCT perceptual-hash `d <= 4` crossings, `0` same-day adjacent-frame crossings, `1` all-day adjacent-frame crossing across the midnight calendar-day boundary `IMG_3041`/`IMG_3042`, and `61` historical preprocessing references in internal test / `60` in val). It is **not** a session-independent or untouched confirmatory test. Historical splits (`classification_v2`, `classification_v3_70_15_15`, archived prior v4 `11bfdbac…`) and `outputs/confirmatory/access.jsonl` (7 closed events) remain untouched; the upcoming 200 independent external photographs remain completely separate for one locked post-freeze evaluation.
> **Uncertainty & Scope:** 95% CIs use 1,000-draw **class-stratified whole-group bootstrap** (sampling each class's original group count with replacement using identical draws for both arms), conditional on the sampled groups under single-seed training (`seed=42`). Any class with only 1 sampled group cannot estimate between-group variation. Classifiers accept pre-cropped RGB with localization as an upstream dependency. **Do not infer an architectural gain by comparing this 224×224 burst-grouped campaign directly to historical 512×512 or similarity-only runs.**

- **Generated (UTC):** `2026-12-29T23:20:08.226655+00:00`
- **Code digest:** `a432767b15f3d4a7ad37601535d1539215577e6e65c11cda5e07a08ee50b880d`
- **Split:** `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`), parent `classification_v2` (`23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`), `native_union_v1` (`acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743`)
- **Recorded Recipe (from per-run metadata):** `224×224`, `BF16`, AdamW (backbone `2.5e-05`, head `0.0005`, wd `0.03`), effective batch `32`, max `50` epochs (cosine LR over `50` epochs, `7.5%` warmup), patience `12`, seed `42`, CAM base `0.05` orig / `0.025` crop / `0.0` seg (independent cosine decay to exact `0.0` at epoch `30`, `0.0` thereafter, dilation `2 px` at `224×224`)
- **SEEDRA Architecture (`gated_residual_adaptive_photometry_v2`):** Direct native-backbone binary heads + attribute-specific gated evidence residuals + post-LayerNorm adaptive photometric reliability gating.
- **SEEDRA Predeclared Target:** `>= 90.0%` joint validation accuracy (`>= 682/757` correct at the selected checkpoint)
- **Region derivation note (SEEDRA):** Predicted soft support at stage-1 grid (56x56 at 224px) is eroded with a zero-padded 3x3 min-pool to obtain differentiable interior; boundary = clamp_min(support - interior, 0). Unlike historical offline per-component 0.25*radius distance-transform bands, this has fixed 1-cell boundary width at the stage-1 grid and requires no external masks at inference.

## 1. Development Validation Table (Deterministic Cropped RGB, n=757)
| # | Model | Key | Best Ep | Done | Correct/757 | Acc (95% CI) | Macro-F1 (95% CI) | Bal. Acc | Lic/Crop/Qual | Qual Err | Bad Usta Rec (Jnt/Cat) | NLL | Brier | ECE | Mask IoU | Batch (BN) | Time (s) | VRAM |
|---:|---|---|---:|---:|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| 1 | Full revised SEEDRA | `seedra` | 6 | 18 | 673/757 ✗ | 0.8890 [0.8000, 0.9655] | 0.8701 [0.7815, 0.9419] | 0.8670 | 0.991/1.000/0.897 | 78 | 0.9679/0.9808 | 0.7115 | 0.2066 | 0.0915 | 0.9685 | 4×8 (BN=0) | 1298.9 | 0.93G |
| 2 | ConvNeXt-Tiny | `convnext_tiny` | 28 | 40 | 657/757 | 0.8679 [0.7727, 0.9533] | 0.8387 [0.7521, 0.9217] | 0.8381 | 0.997/0.999/0.872 | 97 | 0.9872/0.9872 | 1.2731 | 0.2490 | 0.1246 | — | 4×8 (BN=0) | 2192.3 | 0.79G |
| 3 | DenseNet-201 | `densenet201` | 7 | 19 | 644/757 | 0.8507 [0.7496, 0.9511] | 0.8224 [0.7340, 0.9087] | 0.8439 | 0.997/0.997/0.851 | 113 | 0.9936/0.9936 | 0.5016 | 0.2358 | 0.0592 | — | 4×8 (BN=201) | 1463.9 | 0.77G |
| 4 | ResNet-50 | `resnet50` | 17 | 29 | 609/757 | 0.8045 [0.6811, 0.9220] | 0.7592 [0.6325, 0.8518] | 0.7747 | 0.999/0.992/0.811 | 143 | 0.9808/0.9808 | 0.5365 | 0.2953 | 0.0433 | — | 4×8 (BN=53) | 1583.8 | 0.65G |
| 5 | EfficientNetV2-S | `tf_efficientnetv2_s` | 42 | 50 | 623/757 | 0.8230 [0.7161, 0.9134] | 0.7826 [0.6731, 0.8624] | 0.8033 | 0.988/0.983/0.848 | 115 | 0.9744/0.9808 | 0.8275 | 0.2951 | 0.1212 | — | 4×8 (BN=110) | 3150.6 | 0.71G |
| 6 | DeiT-Small | `deit_small_patch16_224` | 6 | 18 | 633/757 | 0.8362 [0.7382, 0.9294] | 0.8001 [0.7054, 0.8738] | 0.8077 | 0.997/1.000/0.838 | 123 | 0.9615/0.9615 | 0.8074 | 0.2945 | 0.1290 | — | 4×8 (BN=0) | 1016.8 | 0.67G |
| 7 | Swin-Tiny | `swin_tiny_patch4_window7_224` | 30 | 42 | 643/757 | 0.8494 [0.7507, 0.9438] | 0.8168 [0.7407, 0.9198] | 0.8395 | 0.996/1.000/0.852 | 112 | 0.9872/0.9872 | 1.2716 | 0.2838 | 0.1341 | — | 4×8 (BN=0) | 2423.3 | 0.82G |
| 8 | MaxViT-Tiny | `maxvit_tiny_tf_224` | 5 | 17 | 650/757 | 0.8587 [0.7726, 0.9328] | 0.8154 [0.7184, 0.9013] | 0.8316 | 0.996/0.999/0.861 | 105 | 0.9615/0.9744 | 0.3623 | 0.2095 | 0.0485 | — | 4×8 (BN=34) | 1315.4 | 1.19G |

## 2. Paired Comparisons (SEEDRA minus Baseline, 1,000 Class-Stratified Whole-Group Bootstrap Draws)
- **Primary architectural comparison:** `seedra` vs `convnext_tiny` (identical `convnext_tiny` backbone; unadjusted 95% class-stratified whole-group bootstrap CI, conditional on sampled groups).
- **Validation groups per class:** `[4, 2, 2, 11, 2, 5, 4, 2]` (single-group val classes: `[]`; note that any one-group class cannot estimate between-group variation).
- **Exploratory cross-backbone comparisons:** `seedra` vs the 6 remaining baselines (`m=6`); any inferential claim across exploratory pairs requires Holm–Bonferroni family-wise adjustment (`α/6 = 0.00833` for the smallest p-value). Single-seed conditional dev intervals do not establish external generalization.

| Tier | Comparison | Outcome | Δ Correct | Δ Qual Err | Δ Bad Usta Rec | Acc Δ (95% CI) | Macro-F1 Δ (95% CI) | NLL Δ (95% CI) | Brier Δ (95% CI) |
|---|---|---|---:|---:|---:|---|---|---|---|
| **primary** | `seedra_minus_convnext_tiny` | `seedra_win` | +16 | -19 | -0.0192 | +0.0211 [+0.0022, +0.0380] | +0.0313 [-0.0036, +0.0566] | -0.5617 [-0.9589, -0.2116] | -0.0424 [-0.0781, -0.0075] |
| **exploratory** | `seedra_minus_densenet201` | `seedra_win` | +29 | -35 | -0.0256 | +0.0383 [-0.0089, +0.0874] | +0.0476 [-0.0252, +0.1041] | +0.2099 [-0.1368, +0.5896] | -0.0292 [-0.0999, +0.0483] |
| **exploratory** | `seedra_minus_resnet50` | `seedra_win` | +64 | -65 | -0.0128 | +0.0845 [+0.0185, +0.1479] | +0.1109 [+0.0224, +0.2145] | +0.1750 [-0.2789, +0.6630] | -0.0887 [-0.1771, +0.0012] |
| **exploratory** | `seedra_minus_tf_efficientnetv2_s` | `seedra_win` | +50 | -37 | -0.0064 | +0.0661 [+0.0096, +0.1314] | +0.0875 [+0.0063, +0.1705] | -0.1161 [-0.4557, +0.2172] | -0.0884 [-0.1989, +0.0082] |
| **exploratory** | `seedra_minus_deit_small_patch16_224` | `seedra_win` | +40 | -45 | +0.0064 | +0.0528 [+0.0033, +0.1008] | +0.0700 [+0.0064, +0.1236] | -0.0960 [-0.4173, +0.2315] | -0.0878 [-0.1743, +0.0005] |
| **exploratory** | `seedra_minus_swin_tiny_patch4_window7_224` | `seedra_win` | +30 | -34 | -0.0192 | +0.0396 [-0.0078, +0.0855] | +0.0532 [-0.0327, +0.0860] | -0.5601 [-0.9641, -0.0788] | -0.0772 [-0.1675, +0.0177] |
| **exploratory** | `seedra_minus_maxvit_tiny_tf_224` | `seedra_win` | +23 | -27 | +0.0064 | +0.0304 [-0.0557, +0.1182] | +0.0546 [-0.0372, +0.1314] | +0.3491 [-0.2383, +1.0055] | -0.0028 [-0.1646, +0.1562] |

### Primary Contrast (`seedra` − `convnext_tiny`) Split Across the 8 Joint Classes
| Joint Class | Support | `seedra` Correct | `convnext_tiny` Correct | Δ Correct | Δ Recall |
|---:|---:|---:|---:|---:|---:|
| c0 | 179 | 177 | 179 | -2 | -0.0112 |
| c1 | 52 | 47 | 47 | +0 | +0.0000 |
| c2 | 97 | 47 | 42 | +5 | +0.0515 |
| c3 | 128 | 123 | 126 | -3 | -0.0234 |
| c4 | 116 | 109 | 101 | +8 | +0.0690 |
| c5 | 42 | 28 | 23 | +5 | +0.1190 |
| c6 | 115 | 114 | 111 | +3 | +0.0261 |
| c7 | 28 | 28 | 28 | +0 | +0.0000 |

## 3. Descriptive Observed Dev-Val Ranking (Separate from Statistical/Generalization Claims)
1. `seedra` (Full revised SEEDRA): `673/757` (`0.8890`), Macro-F1 `0.8701`, NLL `0.7115`
2. `convnext_tiny` (ConvNeXt-Tiny): `657/757` (`0.8679`), Macro-F1 `0.8387`, NLL `1.2731`
3. `maxvit_tiny_tf_224` (MaxViT-Tiny): `650/757` (`0.8587`), Macro-F1 `0.8154`, NLL `0.3623`
4. `densenet201` (DenseNet-201): `644/757` (`0.8507`), Macro-F1 `0.8224`, NLL `0.5016`
5. `swin_tiny_patch4_window7_224` (Swin-Tiny): `643/757` (`0.8494`), Macro-F1 `0.8168`, NLL `1.2716`
6. `deit_small_patch16_224` (DeiT-Small): `633/757` (`0.8362`), Macro-F1 `0.8001`, NLL `0.8074`
7. `tf_efficientnetv2_s` (EfficientNetV2-S): `623/757` (`0.8230`), Macro-F1 `0.7826`, NLL `0.8275`
8. `resnet50` (ResNet-50): `609/757` (`0.8045`), Macro-F1 `0.7592`, NLL `0.5365`

## 4. Architecture, Normalization, Pretraining, BatchNorm & CAM Coverage Differences
| Key | Backbone | Pretraining | Norm (mean / std, interp) | Dropout | Mask Sup. | CAM Layer & Coverage |
|---|---|---|---|---|---|---|
| `seedra` | `convnext_tiny` | Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Readout MLP head dropout=0.1; backbone stochastic depth default | Yes (0.1 aux) | Encoder stage-4 NCHW (7x7x768 at 224px); stage-4 CAM covers the direct native residual pathway and deep context token, while earlier stages 1-3 deviation/regional streams and adaptively gated FP32 colour stream P bypass stage-4 |
| `convnext_tiny` | `convnext_tiny` | Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Final spatial feature map forward_features NCHW (7x7x768 at 224px) |
| `densenet201` | `densenet201` | Supervised ImageNet-1K (torchvision weights via timm densenet201.tv_in1k) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Final dense block feature map forward_features NCHW (7x7x1920 at 224px) |
| `resnet50` | `resnet50` | Supervised ImageNet-1K (timm A1 recipe) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Final residual stage layer4 NCHW feature map forward_features (7x7x2048 at 224px) |
| `tf_efficientnetv2_s` | `tf_efficientnetv2_s` | Supervised ImageNet-21K -> ImageNet-1K (TF weights) | `[0.5, 0.5, 0.5]` / `[0.5, 0.5, 0.5]`, `bicubic` | Baseline head dropout=0.0 | No | Final conv_head NCHW feature map forward_features (7x7x1280 at 224px) |
| `deit_small_patch16_224` | `deit_small_patch16_224` | Supervised ImageNet-1K (Meta DeiT-Small patch16 224px) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Penultimate transformer block output blocks[-2] BNC (197x384 at 224px; 1 CLS + 14x14 patches) feeding final block blocks[-1] (math SDPA) so CLS-token pooling retains live differentiable gradients to all 14x14 spatial patch tokens |
| `swin_tiny_patch4_window7_224` | `swin_tiny_patch4_window7_224` | Supervised ImageNet-1K (Swin Transformer V1 Tiny window7 224px) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Final stage NHWC feature map forward_features (7x7x768 at 224px); differentiated wrt live NHWC tensor first, then activation & gradient permuted together to NCHW (768x7x7) |
| `maxvit_tiny_tf_224` | `maxvit_tiny_tf_224` | Supervised ImageNet-1K (TF MaxViT-Tiny 224px) | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`, `bicubic` | Baseline head dropout=0.0 | No | Final stage NCHW feature map forward_features (7x7x512 at 224px) |

## 5. Per-Class & Wave-Stratified Recall Counts (Sparse Cells Flagged: support < 10)
### `seedra` (Full revised SEEDRA)
- **Overall per-class recalls:** c0(179):0.989, c1(52):0.904, c2(97):0.485, c3(128):0.961, c4(116):0.940, c5(42):0.667, c6(115):0.991, c7(28):1.000
- **Quality errors:** total=78 (bad→good=22, good→bad=56, by class=[0, 5, 48, 3, 7, 14, 1, 0])
- **Wave `early` (n=536):** acc=`0.9571`, macro-F1(present)=`0.8781`, NLL=`0.1739` | c0:177/179, c1:47/52, c2:4/4 [SPARSE], c3:119/120, c4:12/12, c5:12/26, c6:114/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.7240`, macro-F1(present)=`0.6367`, NLL=`2.0151` | c2:43/93, c3:4/8 [SPARSE], c4:97/104, c5:16/16
### `convnext_tiny` (ConvNeXt-Tiny)
- **Overall per-class recalls:** c0(179):1.000, c1(52):0.904, c2(97):0.433, c3(128):0.984, c4(116):0.871, c5(42):0.548, c6(115):0.965, c7(28):1.000
- **Quality errors:** total=97 (bad→good=25, good→bad=72, by class=[0, 4, 55, 2, 14, 19, 3, 0])
- **Wave `early` (n=536):** acc=`0.9478`, macro-F1(present)=`0.8421`, NLL=`0.4781` | c0:179/179, c1:47/52, c2:4/4 [SPARSE], c3:120/120, c4:12/12, c5:7/26, c6:111/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.6742`, macro-F1(present)=`0.5908`, NLL=`3.2012` | c2:38/93, c3:6/8 [SPARSE], c4:89/104, c5:16/16
### `densenet201` (DenseNet-201)
- **Overall per-class recalls:** c0(179):0.978, c1(52):0.942, c2(97):0.464, c3(128):0.992, c4(116):0.707, c5(42):0.738, c6(115):0.930, c7(28):1.000
- **Quality errors:** total=113 (bad→good=15, good→bad=98, by class=[4, 3, 52, 1, 34, 11, 8, 0])
- **Wave `early` (n=536):** acc=`0.9515`, macro-F1(present)=`0.8953`, NLL=`0.1815` | c0:175/179, c1:49/52, c2:4/4 [SPARSE], c3:120/120, c4:12/12, c5:15/26, c6:107/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.6063`, macro-F1(present)=`0.5265`, NLL=`1.2779` | c2:41/93, c3:7/8 [SPARSE], c4:70/104, c5:16/16
### `resnet50` (ResNet-50)
- **Overall per-class recalls:** c0(179):0.983, c1(52):0.519, c2(97):0.361, c3(128):0.977, c4(116):0.698, c5(42):0.738, c6(115):0.922, c7(28):1.000
- **Quality errors:** total=143 (bad→good=35, good→bad=108, by class=[2, 24, 62, 1, 35, 10, 9, 0])
- **Wave `early` (n=536):** acc=`0.9086`, macro-F1(present)=`0.8440`, NLL=`0.3145` | c0:176/179, c1:27/52, c2:4/4 [SPARSE], c3:118/120, c4:12/12, c5:16/26, c6:106/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.5520`, macro-F1(present)=`0.4825`, NLL=`1.0750` | c2:31/93, c3:7/8 [SPARSE], c4:69/104, c5:15/16
### `tf_efficientnetv2_s` (EfficientNetV2-S)
- **Overall per-class recalls:** c0(179):0.983, c1(52):0.692, c2(97):0.526, c3(128):0.969, c4(116):0.707, c5(42):0.714, c6(115):0.835, c7(28):1.000
- **Quality errors:** total=115 (bad→good=21, good→bad=94, by class=[0, 6, 46, 3, 29, 12, 19, 0])
- **Wave `early` (n=536):** acc=`0.8993`, macro-F1(present)=`0.7902`, NLL=`0.3748` | c0:176/179, c1:36/52, c2:4/4 [SPARSE], c3:116/120, c4:12/12, c5:14/26, c6:96/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.6380`, macro-F1(present)=`0.5715`, NLL=`1.9255` | c2:47/93, c3:8/8 [SPARSE], c4:70/104, c5:16/16
### `deit_small_patch16_224` (DeiT-Small)
- **Overall per-class recalls:** c0(179):0.994, c1(52):0.615, c2(97):0.485, c3(128):0.961, c4(116):0.759, c5(42):0.762, c6(115):0.922, c7(28):0.964
- **Quality errors:** total=123 (bad→good=36, good→bad=87, by class=[1, 20, 50, 5, 28, 10, 8, 1])
- **Wave `early` (n=536):** acc=`0.9179`, macro-F1(present)=`0.8289`, NLL=`0.3059` | c0:178/179, c1:32/52, c2:4/4 [SPARSE], c3:117/120, c4:12/12, c5:16/26, c6:106/115, c7:27/28
- **Wave `late` (n=221):** acc=`0.6380`, macro-F1(present)=`0.5494`, NLL=`2.0237` | c2:43/93, c3:6/8 [SPARSE], c4:76/104, c5:16/16
### `swin_tiny_patch4_window7_224` (Swin-Tiny)
- **Overall per-class recalls:** c0(179):1.000, c1(52):0.827, c2(97):0.485, c3(128):0.984, c4(116):0.733, c5(42):0.810, c6(115):0.878, c7(28):1.000
- **Quality errors:** total=112 (bad→good=19, good→bad=93, by class=[0, 9, 48, 2, 31, 8, 14, 0])
- **Wave `early` (n=536):** acc=`0.9422`, macro-F1(present)=`0.8980`, NLL=`0.3171` | c0:179/179, c1:43/52, c2:4/4 [SPARSE], c3:120/120, c4:12/12, c5:18/26, c6:101/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.6244`, macro-F1(present)=`0.5385`, NLL=`3.5865` | c2:43/93, c3:6/8 [SPARSE], c4:73/104, c5:16/16
### `maxvit_tiny_tf_224` (MaxViT-Tiny)
- **Overall per-class recalls:** c0(179):1.000, c1(52):0.615, c2(97):0.794, c3(128):0.953, c4(116):0.707, c5(42):0.714, c6(115):0.870, c7(28):1.000
- **Quality errors:** total=105 (bad→good=36, good→bad=69, by class=[0, 20, 20, 4, 34, 12, 15, 0])
- **Wave `early` (n=536):** acc=`0.9030`, macro-F1(present)=`0.8090`, NLL=`0.2713` | c0:179/179, c1:32/52, c2:4/4 [SPARSE], c3:115/120, c4:12/12, c5:14/26, c6:100/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.7511`, macro-F1(present)=`0.6422`, NLL=`0.5831` | c2:73/93, c3:7/8 [SPARSE], c4:70/104, c5:16/16

## 6. Separate Paired Background-Swap & Grad-CAM Diagnostic (Training-Only Donors)
- *Kept strictly separate from clean validation and checkpoint selection. Reports both flip rates AND absolute perturbed accuracy; Grad-CAM background mass is reported separately without post-hoc equalization. Legacy `bg_only` is labeled **Seed-Shaped Occl.** because neutral-128 foreground masking encodes silhouette shape/scale; **Tiled BG-Only** is the shape-independent seed-free tile control.*

| Key | Elig/Excl | Dil | Clean Acc | 3-Swap Acc | 3-Swap Flip | Swap JS | Neutral Acc (Flip) | Seed-Shaped Occl. Acc (Flip) | Tiled BG-Only Acc (Flip) | Signed CAM BG | Pos CAM BG |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| `seedra` | 757/0 | 2px | 0.8890 | 0.8683 | 0.0401 | 0.0115 | 0.8758 (0.0132) | 0.3250 (0.6909) | 0.1229 (0.8745) | 0.1130 | 0.1029 |
| `convnext_tiny` | 757/0 | 2px | 0.8679 | 0.8626 | 0.0255 | 0.0120 | 0.8692 (0.0092) | 0.2404 (0.7503) | 0.1704 (0.8587) | 0.0333 | 0.0303 |
| `densenet201` | 757/0 | 2px | 0.8507 | 0.8362 | 0.0379 | 0.0091 | 0.8124 (0.0489) | 0.2748 (0.7266) | 0.1876 (0.8402) | 0.3048 | 0.3154 |
| `resnet50` | 757/0 | 2px | 0.8071 | 0.7961 | 0.0727 | 0.0159 | 0.8045 (0.0581) | 0.2417 (0.8005) | 0.1176 (0.8851) | 0.1232 | 0.1365 |
| `tf_efficientnetv2_s` | 757/0 | 2px | 0.8230 | 0.8098 | 0.0920 | 0.0361 | 0.8203 (0.0766) | 0.2682 (0.7279) | 0.1678 (0.8653) | 0.1882 | 0.1868 |
| `deit_small_patch16_224` | 757/0 | 2px | 0.8362 | 0.8234 | 0.0511 | 0.0161 | 0.8322 (0.0423) | 0.2483 (0.7358) | 0.1281 (0.9102) | 0.2224 | 0.3232 |
| `swin_tiny_patch4_window7_224` | 757/0 | 2px | 0.8494 | 0.8371 | 0.0410 | 0.0171 | 0.8402 (0.0225) | 0.2906 (0.6975) | 0.2114 (0.8468) | 0.1045 | 0.1294 |
| `maxvit_tiny_tf_224` | 757/0 | 2px | 0.8573 | 0.8551 | 0.0713 | 0.0174 | 0.8613 (0.0766) | 0.2074 (0.7847) | 0.1136 (0.8705) | 0.3301 | 0.3042 |

## 7. Separate Paired Photometric Stress Diagnostic (Full Original RGB)
- *Reports both prediction flip rates AND absolute accuracy under fixed photometric shifts.*

| Key | Identity Acc | Mean Perturbed Acc | Mean Flip Rate | EV +0.70 Acc (Flip) | Sat 0.70 Acc (Flip) | Grayscale Acc (Flip) | Equalized FG Acc (Flip) |
|---|---:|---:|---:|---|---|---|---|
| `seedra` | 0.8890 | 0.8487 | 0.0623 | 0.8309 (0.0885) | 0.8824 (0.0264) | 0.5958 (0.3435) | 0.8758 (0.0476) |
| `convnext_tiny` | 0.8679 | 0.8641 | 0.0355 | 0.8441 (0.0779) | 0.8639 (0.0357) | 0.8507 (0.0608) | 0.8587 (0.0238) |
| `densenet201` | 0.8507 | 0.8342 | 0.0665 | 0.8098 (0.1242) | 0.8507 (0.0172) | 0.7820 (0.1929) | 0.8441 (0.0859) |
| `resnet50` | 0.8045 | 0.7482 | 0.1480 | 0.6473 (0.2668) | 0.7384 (0.1229) | 0.6380 (0.3263) | 0.7860 (0.1136) |
| `tf_efficientnetv2_s` | 0.8230 | 0.7936 | 0.1018 | 0.6988 (0.2299) | 0.8322 (0.0581) | 0.7926 (0.1453) | 0.7768 (0.1110) |
| `deit_small_patch16_224` | 0.8362 | 0.8248 | 0.0411 | 0.8032 (0.0885) | 0.8494 (0.0396) | 0.7913 (0.1215) | 0.8230 (0.0330) |
| `swin_tiny_patch4_window7_224` | 0.8494 | 0.8346 | 0.0523 | 0.7794 (0.0872) | 0.8454 (0.0396) | 0.8217 (0.0845) | 0.8388 (0.0542) |
| `maxvit_tiny_tf_224` | 0.8587 | 0.8327 | 0.0785 | 0.8336 (0.0978) | 0.8626 (0.0674) | 0.7279 (0.2299) | 0.8177 (0.1189) |

## 8. SEEDRA Gate Telemetry (Selected Best Checkpoint on Development Validation)
- **Effective residual gates (`sigmoid(gate_logit)`):** `license_status=0.1516`, `crop_type=0.1557`, `quality=0.1512`
- **Photometric reliability gate valid/invalid samples:** `757` valid / `0` invalid

| Slice | Valid/N | `license_status` (mean ± std) | `crop_type` (mean ± std) | `quality` (mean ± std) |
|---|---:|---|---|---|
| **Overall** | 757/757 | 0.5593 ± 0.1581 | 0.9737 ± 0.0109 | 0.5262 ± 0.2453 |
| Wave `early` | 536/536 | 0.5815 ± 0.1735 | 0.9731 ± 0.0122 | 0.5161 ± 0.2526 |
| Wave `late` | 221/221 | 0.5055 ± 0.0922 | 0.9750 ± 0.0065 | 0.5507 ± 0.2247 |
| Class `c0` | 179/179 | 0.7827 ± 0.0172 | 0.9576 ± 0.0032 | 0.3840 ± 0.0407 |
| Class `c1` | 52/52 | 0.6476 ± 0.0917 | 0.9781 ± 0.0071 | 0.8049 ± 0.0860 |
| Class `c2` | 97/97 | 0.4293 ± 0.0254 | 0.9784 ± 0.0043 | 0.5146 ± 0.2841 |
| Class `c3` | 128/128 | 0.5018 ± 0.0596 | 0.9862 ± 0.0030 | 0.8324 ± 0.1112 |
| Class `c4` | 116/116 | 0.5985 ± 0.0320 | 0.9693 ± 0.0023 | 0.4919 ± 0.0881 |
| Class `c5` | 42/42 | 0.5078 ± 0.0991 | 0.9800 ± 0.0055 | 0.7155 ± 0.1955 |
| Class `c6` | 115/115 | 0.3989 ± 0.0353 | 0.9777 ± 0.0013 | 0.2264 ± 0.0329 |
| Class `c7` | 28/28 | 0.2549 ± 0.0118 | 0.9863 ± 0.0025 | 0.6476 ± 0.1635 |

## 9. Burst-Grouped Split Audit & Historical Context
```
Split: classification_v4_burst_70_15_15 (pinned fingerprint=119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f)
Parent manifest/protocol: classification_v2 (fingerprint=23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7)
Prior v4 archive: classification_v4_burst_grouped (11bfdbacfafa...) at data/splits/archive/2026-12-29_classification_v4_burst_grouped_11bfdbac
Internal test holdout SHA-256: 9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc (internal grouped split; not untouched/session-independent)
Native index SHA-256: acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743
Requested ratios: train=70.00% val=15.00% test=15.00% | Actual: train=3535 (70.00%), val=757 (14.99%), test=758 (15.01%) [eligible=5050, quarantined_excluded=140]
Burst super-groups (76 total): train=17 val=32 test=27 (cross_partition=0)
Direct crossing counts: byte_dups=0, pixel_dups=0, dct_phash_d0=0, dct_phash_le4=36 (same_cls_same_day=0, same_cls_cross_day=1, cross_cls=35)
Adjacent same-class frame edges (|dIMG|<=1) crossing: same_day=0, all_days=1
Val vs train adjacency: same_day_adj1=0/757, all_day_adj1=1/757, diff_calendar_day=320/757 (42.3%)
Test vs train adjacency: same_day_adj1=0/758, all_day_adj1=0/758, diff_calendar_day=368/758 (48.5%)
Historical 264 preprocessing references by partition: {'test': 61, 'train': 143, 'val': 60}
Single-group classes: {'test': [7], 'train': [2, 4, 6], 'val': []}
Missing waves by partition: {'test': {'c0': ['late'], 'c1': ['late'], 'c2': ['late'], 'c3': ['late'], 'c4': ['late'], 'c5': ['late'], 'c7': ['early']}, 'train': {'c2': ['late'], 'c3': ['late'], 'c4': ['late'], 'c6': ['late']}, 'val': {'c0': ['late'], 'c1': ['late'], 'c6': ['late'], 'c7': ['late']}}
Counts by class (0..7): train=[368, 558, 594, 257, 600, 612, 450, 96] val=[179, 52, 97, 128, 116, 42, 115, 28] test=[189, 30, 62, 129, 51, 45, 187, 65]
Groups by class (0..7): train=[4, 3, 1, 3, 1, 2, 1, 2] val=[4, 2, 2, 11, 2, 5, 4, 2] test=[6, 8, 2, 4, 2, 2, 2, 1]
Wave totals by partition: {'test': {'early': 508, 'late': 249, 'unknown': 1}, 'train': {'early': 2188, 'late': 1347}, 'val': {'early': 536, 'late': 221}}
```
- **Archived Campaign 1:** `results/archive/2026-12-30_campaign1_224_burst_70_15_15/` (models: `models/archive/2026-12-30_campaign1_224_burst_70_15_15/`, review ZIP: `no-upload/archive/2026-12-30_campaign1_224_burst_70_15_15_review.zip`).
- **Historical unaugmented context:** Earlier campaigns used 64-bit DCT perceptual-hash similarity grouping only (classification_v2 75/10/15, n_val=505; classification_v3_70_15_15, n_val=757), which kept exact duplicates and all 648 near_pairs.csv links inside partitions while sharing consecutive filename runs across train and validation (680/757 within +/-1 filename number; filename proximity alone does not prove duplicate physical specimens). The archived prior v4 split (classification_v4_burst_grouped, 3,958/546/546, 11bfdbac...) is superseded by the rebalanced 70/15/15 burst-grouped split (classification_v4_burst_70_15_15, 3,535/757/758). All prior splits remain preserved as historical context.
- **Standing preprocessing FAIL decisions:** `segmentation_v1` (FAIL — min_crop_containment = 0.7000 < 0.95 (7 other criteria passed).); `proposal_union_v1/independent_box_v1` (FAIL — complete reference-box containment 62/64 (96.875%, bottom-edge shortfalls -19 px and -6 px, 0 localization fallbacks).)
