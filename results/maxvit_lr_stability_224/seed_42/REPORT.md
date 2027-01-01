# SEEDRA 224×224 Second Campaign — Development Validation Report

> **Campaign:** `seedra_224_burst_70_15_15_v2` (distinct from archived Campaign 1 at `results/archive/2026-12-30_campaign1_224_burst_70_15_15/`).
> **Cohort Label:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`classification_v4_burst_70_15_15`, `n=757`, `32` whole burst super-groups across all 8 classes, `320/757` (`42.3%`) on calendar days absent from class training, deterministic cached cropped RGB with local background and full-frame localization fallback kept in denominator, training seed `42`).
> **Split & Leakage Disclosure:** This internal grouped split keeps all 76 class-pure capture-burst super-groups indivisible (`0` cross-partition byte/pixel duplicates, `0` same-class same-day 64-bit DCT perceptual-hash `d <= 4` crossings, `0` same-day adjacent-frame crossings, `1` all-day adjacent-frame crossing across the midnight calendar-day boundary `IMG_3041`/`IMG_3042`, and `61` historical preprocessing references in internal test / `60` in val). It is **not** a session-independent or untouched confirmatory test. Historical splits (`classification_v2`, `classification_v3_70_15_15`, archived prior v4 `11bfdbac…`) and `outputs/confirmatory/access.jsonl` (7 closed events) remain untouched; the upcoming 200 independent external photographs remain completely separate for one locked post-freeze evaluation.
> **Uncertainty & Scope:** 95% CIs use 1,000-draw **class-stratified whole-group bootstrap** (bootstrap seed `42`, sampling each class's original group count with replacement using identical draws for both arms), conditional on the sampled groups under single-seed training (`training_seed=42`). Any class with only 1 sampled group cannot estimate between-group variation. Classifiers accept pre-cropped RGB with localization as an upstream dependency. **Do not infer an architectural gain by comparing this `224×224` burst-grouped campaign directly to historical 512×512 or similarity-only runs.**

- **Generated (UTC):** `2027-01-01T04:52:41.337588+00:00`
- **Code digest:** `111f25ee101a100c75424a43c1193df4eb1bd1ab8592be254d3483667138eade`
- **Split:** `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`), parent `classification_v2` (`23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`), `native_union_v1` (`acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743`)
- **Recorded Recipe (from per-run metadata):** `224×224`, `BF16`, AdamW (backbone `1.25e-05`, head `0.0005`, wd `0.03`), effective batch `32`, max `50` epochs (cosine LR over `50` epochs, `7.5%` warmup), patience `12`, training seed `42` (diagnostic/bootstrap seed `42`), CAM base `0.05` orig / `0.025` crop / `0.0` seg (independent cosine decay to exact `0.0` at epoch `30`, `0.0` thereafter, dilation `2 px` at `224×224`)
- **SEEDRA Architecture (`gated_residual_adaptive_photometry_v2`):** Direct native-backbone binary heads + attribute-specific gated evidence residuals + post-LayerNorm adaptive photometric reliability gating.
- **SEEDRA Predeclared Target:** `>= 90.0%` joint validation accuracy (`>= 682/757` correct at the selected checkpoint)
- **Region derivation note (SEEDRA):** Predicted soft support at stage-1 grid (56x56 at 224px) is eroded with a zero-padded 3x3 min-pool to obtain differentiable interior; boundary = clamp_min(support - interior, 0). Unlike historical offline per-component 0.25*radius distance-transform bands, this has fixed 1-cell boundary width at the stage-1 grid and requires no external masks at inference.

## 1. Development Validation Table (Deterministic Cropped RGB, n=757)
| # | Model | Key | Best Ep | Done | Correct/757 | Acc (95% CI) | Macro-F1 (95% CI) | Bal. Acc | Lic/Crop/Qual | Qual Err | Bad Usta Rec (Jnt/Cat) | NLL | Brier | ECE | Mask IoU | Batch (BN) | Time (s) | VRAM |
|---:|---|---|---:|---:|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| 8 | MaxViT-Tiny | `maxvit_tiny_tf_224` | 5 | 17 | 643/757 | 0.8494 [0.7560, 0.9265] | 0.8048 [0.7025, 0.8896] | 0.8266 | 0.996/1.000/0.852 | 112 | 0.9231/0.9295 | 0.3854 | 0.2226 | 0.0332 | — | 4×8 (BN=) | 1751.2 | 1.19G |

## 2. Paired Comparisons (SEEDRA minus Baseline, 1,000 Class-Stratified Whole-Group Bootstrap Draws)
- **Primary architectural comparison:** `seedra` vs `convnext_tiny` (identical `convnext_tiny` backbone; unadjusted 95% class-stratified whole-group bootstrap CI, conditional on sampled groups).
- **Validation groups per class:** `[4, 2, 2, 11, 2, 5, 4, 2]` (single-group val classes: `[]`; note that any one-group class cannot estimate between-group variation).
- **Exploratory cross-backbone comparisons:** `seedra` vs the 6 remaining baselines (`m=6`); any inferential claim across exploratory pairs requires Holm–Bonferroni family-wise adjustment (`α/6 = 0.00833` for the smallest p-value). Single-seed conditional dev intervals do not establish external generalization.

| Tier | Comparison | Outcome | Δ Correct | Δ Qual Err | Δ Bad Usta Rec | Acc Δ (95% CI) | Macro-F1 Δ (95% CI) | NLL Δ (95% CI) | Brier Δ (95% CI) |
|---|---|---|---:|---:|---:|---|---|---|---|

## 3. Descriptive Observed Dev-Val Ranking (Separate from Statistical/Generalization Claims)
1. `maxvit_tiny_tf_224` (MaxViT-Tiny): `643/757` (`0.8494`), Macro-F1 `0.8048`, NLL `0.3854`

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
### `maxvit_tiny_tf_224` (MaxViT-Tiny)
- **Overall per-class recalls:** c0(179):1.000, c1(52):0.615, c2(97):0.887, c3(128):0.906, c4(116):0.655, c5(42):0.714, c6(115):0.835, c7(28):1.000
- **Quality errors:** total=112 (bad→good=43, good→bad=69, by class=[0, 20, 11, 11, 40, 12, 18, 0])
- **Wave `early` (n=536):** acc=`0.8862`, macro-F1(present)=`0.7674`, NLL=`0.3007` | c0:179/179, c1:32/52, c2:4/4 [SPARSE], c3:110/120, c4:12/12, c5:14/26, c6:96/115, c7:28/28
- **Wave `late` (n=221):** acc=`0.7602`, macro-F1(present)=`0.6545`, NLL=`0.5909` | c2:82/93, c3:6/8 [SPARSE], c4:64/104, c5:16/16

## 6. Separate Paired Background-Swap & Grad-CAM Diagnostic (Training-Only Donors)
- *Kept strictly separate from clean validation and checkpoint selection. Reports both flip rates AND absolute perturbed accuracy; Grad-CAM background mass is reported separately without post-hoc equalization. Legacy `bg_only` is labeled **Seed-Shaped Occl.** because neutral-128 foreground masking encodes silhouette shape/scale; **Tiled BG-Only** is the shape-independent seed-free tile control.*

| Key | Elig/Excl | Dil | Clean Acc | 3-Swap Acc | 3-Swap Flip | Swap JS | Neutral Acc (Flip) | Seed-Shaped Occl. Acc (Flip) | Tiled BG-Only Acc (Flip) | Signed CAM BG | Pos CAM BG |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| `maxvit_tiny_tf_224` | 757/0 | 2px | 0.8494 | 0.8287 | 0.0757 | 0.0181 | 0.8283 (0.0766) | 0.1770 (0.8151) | 0.1096 (0.8864) | 0.3761 | 0.3511 |

## 7. Separate Paired Photometric Stress Diagnostic (Full Original RGB)
- *Reports both prediction flip rates AND absolute accuracy under fixed photometric shifts.*

| Key | Identity Acc | Mean Perturbed Acc | Mean Flip Rate | EV +0.70 Acc (Flip) | Sat 0.70 Acc (Flip) | Grayscale Acc (Flip) | Equalized FG Acc (Flip) |
|---|---:|---:|---:|---|---|---|---|
| `maxvit_tiny_tf_224` | 0.8494 | 0.8225 | 0.0940 | 0.8375 (0.1123) | 0.8520 (0.0911) | 0.6935 (0.2946) | 0.8058 (0.1295) |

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
