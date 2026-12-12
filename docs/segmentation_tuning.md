# Segmentation tuning on 80 human references

13 December 2026 · Development only · **Decision pending. No production lock.**

## Recommendation

Advance **large_fallback** to approval under the existing failure-first rule. It returned 80 masks, had one catastrophic failure, yielded usable background for 78 images and had no observed specimen pixels in those background tiles. The low-color specimen that defeated Small was recovered with 99.7% recall. The principal risk is loss of damaged tissue, especially on broken specimens. Preserve uncropped images and do not use the isolated view as the only evidence of damage.

**large_hybrid tied exactly.** Both produced identical foreground and background pixels in all 80 cases. The name tie-break puts large_fallback first. Its fallback never fired, so there is no measured advantage from enabling it at these thresholds. The recommended configuration uses SAM 2.1 Hiera Large, a validated CIELAB proposal with Sobel as secondary localization, 12% box padding, minimum proposal IoU 0.25 and minimum proposal coverage 0.00. If refinement fails it keeps a validated proposal. Missing localization still requires the existing full-frame fallback.

**small_fallback is the strongest alternative for tissue retention.** It had higher mean IoU, Dice, recall and boundary F1, and won on IoU for 55 of the 80 paired specimens. It also had one additional catastrophic failure. Changing the ranking objective after observing scores would compromise the agreed comparison. The result gives a reason to review the objective before approval, particularly if defect preservation outweighs failure count.

## Proposed independent acceptance criteria

Before any independent scoring, add **mean IoU ≥0.90 and mean Dice ≥0.94** across all 120 cases, with zero overlap credit for empty predictions. These are proposed engineering floors, subject to approval. No existing criteria were changed. IoU limits average disagreement relative to union to 10%. Dice limits average disagreement relative to the sum of mask areas to 6%. The metrics are related within each case. The Dice floor is close to the 0.947 Dice corresponding to an individual IoU of 0.90 and allows some between-case variation.

Retain all five existing requirements together. At most 6/120 catastrophic failures, mean foreground recall ≥0.95, mean BF1 ≥0.80, zero contaminated background images and usable background on at least 108/120 cases. Report damaged-class recall and inspect failures separately. Mean overlap can hide a missing half or a removed defect. These thresholds apply to cohort means and preserve the existing per-image catastrophe definition.

Only the two default Large variants, small_fallback, hybrid and small_abstain clear all seven numerical screens on tuning. This is descriptive. Independent performance remains unknown. Freeze criteria before viewing any independent evidence and resolve the approval decision first.

## All 12 configurations

| Rank | Method | IoU | Dice | Precision | Recall | BF1 | Cat. | Empty | Classical | BG | Leak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | large_fallback | 0.9325 | 0.9603 | 0.9756 | 0.9545 | 0.8514 | 1 | 0 | 0 | 78 | 0 |
| 2 | large_hybrid | 0.9325 | 0.9603 | 0.9756 | 0.9545 | 0.8514 | 1 | 0 | 0 | 78 | 0 |
| 3 | small_fallback | 0.9576 | 0.9731 | 0.9797 | 0.9734 | 0.9043 | 2 | 0 | 1 | 78 | 0 |
| 4 | hybrid | 0.9545 | 0.9682 | 0.9719 | 0.9698 | 0.9021 | 2 | 1 | 0 | 78 | 0 |
| 5 | small_abstain | 0.9545 | 0.9682 | 0.9719 | 0.9698 | 0.9021 | 2 | 1 | 0 | 78 | 0 |
| 6 | large_conservative | 0.9267 | 0.9556 | 0.9711 | 0.9510 | 0.8462 | 2 | 0 | 3 | 78 | 0 |
| 7 | lab | 0.9155 | 0.9494 | 0.9746 | 0.9362 | 0.7933 | 2 | 0 | 0 | 78 | 0 |
| 8 | large_conservative_abstain | 0.9025 | 0.9277 | 0.9421 | 0.9224 | 0.8293 | 4 | 3 | 0 | 76 | 0 |
| 9 | large_grid | 0.7794 | 0.8006 | 0.8348 | 0.7824 | 0.7395 | 15 | 11 | 0 | 67 | 0 |
| 10 | sam21 | 0.7811 | 0.8018 | 0.8361 | 0.7824 | 0.7537 | 16 | 9 | 0 | 67 | 1 |
| 11 | sobel | 0.4319 | 0.4826 | 0.4320 | 0.5499 | 0.0361 | 36 | 36 | 0 | 43 | 0 |
| 12 | grabcut | 0.4685 | 0.5208 | 0.4767 | 0.9499 | 0.2506 | 39 | 0 | 0 | 68 | 0 |

All 80 images count equally. BF1 is boundary F1 at a two-pixel tolerance on the oriented comparison grid, long edge 1,024. Cat. counts IoU <0.25 or recall <0.50. Empty means no foreground. Classical counts nonempty validated-proposal fallbacks. BG counts images with usable conservative background. Leak counts images where sampled background overlaps human foreground. A shadow in a foreground mask and specimen pixels in background tiles are different errors.

The existing ranking minimizes catastrophic count, then contaminated images. It next maximizes background availability, recall, BF1 and IoU, then orders ties by name. The ranked methods include two pairs with identical masks. The fresh Small abstention run reproduced the historical hybrid exactly, including background masks.

## Matched comparisons

| From | To | Changed | ΔIoU | ΔDice | ΔRecall | ΔBF1 | Cat. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small_abstain | small_fallback | 1 | +0.0031 | +0.0049 | +0.0036 | +0.0021 | 2 → 2 |
| large_hybrid | large_fallback | 0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 1 → 1 |
| large_conservative_abstain | large_conservative | 3 | +0.0242 | +0.0278 | +0.0286 | +0.0169 | 4 → 2 |
| large_fallback | large_conservative | 3 | -0.0058 | -0.0048 | -0.0035 | -0.0052 | 1 → 2 |
| large_fallback | small_fallback | 80 | +0.0251 | +0.0128 | +0.0189 | +0.0529 | 1 → 2 |

- **Small.** The single fallback on 5b21595b improved IoU from zero to 0.2449 and recall to 0.2876. This remained catastrophic. Nonempty output alone does not indicate recovery.
- **Large at 0.25 / 0.00.** Every refinement passed. No fallback effect could be estimated.
- **Large at 0.50 / 0.85.** Three rejected refinements were replaced. Two catastrophes were resolved relative to strict abstention. Compared with the default Large output, IoU improved from 0.4870 to 0.8605 on d49be62d, fell from 0.9270 to 0.2449 on 5b21595b and fell from 0.9858 to 0.8329 on 22e0c1ea. The stricter combination added one catastrophic failure overall.
- **Small minus Large, both with fallback.** Small won 55 cases and lost 25. Paired 95% bootstrap intervals were −0.0005 to +0.0499 for ΔIoU, −0.0060 to +0.0298 for ΔDice, −0.0052 to +0.0408 for Δrecall and +0.0159 to +0.0932 for ΔBF1. The first three intervals cross zero. One discordant catastrophe gives little evidence that the failure advantage will generalize.

Intervals use 10,000 paired resamples with replacement within each of eight joint classes, seed 20261213, percentile endpoints. They describe this tuning sample, without adjustment for multiple comparisons, model selection or annotation anchoring. The Large default mean recall interval was 0.9301–0.9752, spanning the 0.95 gate. A pass on independent data is uncertain.

## Class breakdown for the two leading policies

| Class (n=10) | Large IoU | Dice | Recall | BF1 | Small IoU | Dice | Recall | BF1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| licensed kumra good | 0.9590 | 0.9788 | 0.9876 | 0.8537 | 0.8857 | 0.9182 | 0.9219 | 0.8051 |
| licensed kumra bad | 0.8927 | 0.9362 | 0.9261 | 0.6945 | 0.9803 | 0.9900 | 0.9934 | 0.8978 |
| licensed usta good | 0.9621 | 0.9805 | 0.9667 | 0.7976 | 0.9767 | 0.9881 | 0.9846 | 0.8476 |
| licensed usta bad | 0.8757 | 0.9263 | 0.9307 | 0.7056 | 0.9772 | 0.9882 | 0.9954 | 0.8555 |
| unlicensed kumra good | 0.9606 | 0.9790 | 0.9945 | 0.9410 | 0.9762 | 0.9879 | 0.9993 | 0.9611 |
| unlicensed kumra bad | 0.9241 | 0.9498 | 0.9300 | 0.9335 | 0.9308 | 0.9536 | 0.9416 | 0.9249 |
| unlicensed usta good | 0.9833 | 0.9916 | 0.9924 | 0.9890 | 0.9834 | 0.9915 | 0.9997 | 0.9849 |
| unlicensed usta bad | 0.9022 | 0.9406 | 0.9081 | 0.8964 | 0.9503 | 0.9674 | 0.9517 | 0.9572 |

Large and Small refer to the default fallback policies. On the 40 bad-quality photographs, Large averaged 0.8987 IoU and 0.9237 recall versus 0.9596 and 0.9705 for Small. On the 40 good photographs, Large achieved 0.9662 and 0.9853 versus 0.9555 and 0.9764. Class estimates are based on ten cases each. The linked evidence includes all 96 method-by-class rows.

## Failure analysis

**Broken specimens.** The two manual split-piece references each contain two substantial connected components. On 33096a49 the Large mask missed the entire larger piece, recalled 0.4152 overall and triggered the catastrophe rule. On c8959f1c it missed the other piece, with 0.5173 recall, narrowly escaping that rule. The single-component selection in localization and refinement cannot keep two disconnected pieces unless the predicted mask joins them. In a geometry-only check of the existing 10% padded box on the comparison grid, Large would retain only 46.7% and 55.5% of the respective references. It retained the complete reference inside the padded box on the other 78 cases. This check generated no native crops.

**Damaged tissue.** Large removed pale exposed tissue on 5104888a and 55f033c2 (recall 0.5656 and 0.6981) and cut out the central lesion on a8b4f9ae. On d49be62d it removed damaged interior pixels while adding shadow. Its recall was 0.5742 and BF1 was 0.1364. These errors matter for quality classification even when catastrophic counts stay low.

**Interior loss.** Define the interior as reference pixels more than three grid pixels inside the boundary. Large lost over 5% of that interior on 7/80, all in the bad-quality group. Small did so on 3/80, including two bad-quality cases. Mean interior loss among bad-quality cases was 6.05% for Large and 2.53% for Small. This diagnostic measures missing interior pixels. There are no separate lesion or shadow annotations.

**Shadows.** Small included the dark cast shadow below b6993295 (precision 0.7841). Large included the right-hand shadow on 5ee67047 (precision 0.6366) and the lower shadow on 13f6e63f (0.7968). The area of false positives more than three pixels outside the reference exceeded 5% of reference area on nine Large cases and three Small cases. This includes other excess foreground as well as shadows.

**Contamination and missed targets.** Small point-grid SAM selected one side of 48ae744c. It admitted 471 human foreground pixels into two conservative background tiles. This was the only leaking method and case. The recommended Large policy leaked zero pixels in 66,570 sampled tiles, with no usable tiles for 5b21595b and 72621ae9. Its mean background coverage was 32.19% of the full image. Zero leakage does not guarantee that every tile is free of unrelated structures.

**Other failure modes.** Sobel abstained 36 times, with 16 coverage failures, ten border failures and ten rival components. GrabCut produced 39 catastrophes, 35 with recall at least 0.50 but very poor IoU. The inspection of 19b0e6fd showed it selecting unrelated background. The Small and Large point grids produced nine and eleven empty masks and seven and four additional nonempty catastrophes, respectively. Both grids targeted shadow on b6993295. The classical CIELAB mask alone missed substantial tissue on low-contrast examples.

## Parameter refinement

I ran the repository evaluation function used by the optimizer to rank the finite plan. The following analyses are exploratory and were kept outside that ranking.

**Acceptance thresholds.** The validated CIELAB proposal was available on all 80 cases. Replaying the decision on cached proposal and refinement masks reproduced all 480 configured localization metric records. For both sizes and both fallback policies, I tested agreement in {0.25, 0.35, 0.50, 0.65, 0.80} and proposal coverage in {0, 0.75, 0.85, 0.95}. These 80 settings include many duplicate outcomes. Small obtained its best mean IoU at the original setting. Large with fallback at 0.25 / 0.75 reached IoU 0.9371, Dice 0.9637, recall 0.9598 and BF1 0.8569. Only d49be62d changed. The gain rests on one case, so retain the default thresholds.

**Prompt padding.** I reran both sizes on CUDA at three margins with validated fallback. The 12% controls reproduced all 160 primary masks and routes. The prompt box margin is distinct from crop padding.

| Model | Box margin | IoU | Dice | Recall | BF1 | Cat. | Classical |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 12% | 0.9576 | 0.9731 | 0.9734 | 0.9043 | 2 | 1 |
| small | 4% | 0.9445 | 0.9651 | 0.9497 | 0.8936 | 2 | 1 |
| small | 25% | 0.9103 | 0.9469 | 0.9637 | 0.7618 | 2 | 30 |
| large | 12% | 0.9325 | 0.9603 | 0.9545 | 0.8514 | 1 | 0 |
| large | 4% | 0.9435 | 0.9673 | 0.9567 | 0.8783 | 1 | 0 |
| large | 25% | 0.8575 | 0.9097 | 0.9478 | 0.6934 | 2 | 25 |

Large at 4% improved IoU on 48 cases and reduced it on 32. Its mean gain of 0.0111 had a paired 95% interval of −0.0040 to +0.0271. Recall declined on 57 images. The narrower box improved 5ee67047 from 0.6296 to 0.9620 IoU but degraded 5b21595b from 0.9270 to 0.7355 and 770dbf5b from about 0.995 to 0.730. Neither margin fixed the split-piece failure. The 25% margin reduced precision for both sizes and triggered many more fallback routes. Keep 12%. A future study of multi-piece localization would address a more concrete limitation than further threshold search. No such change was made here.

## Evidence quality and scope

The 80 training specimens are group-distinct and class balanced. The sampling design enriches specific failure modes. It cannot estimate population prevalence. All 314 backed-up files, 88 saved mask versions, 80 raw hashes and 80 current reference records passed integrity checks. All corrections replayed exactly. Scoring used only the latest human-verified mask per ID.

Human review began with blinded proposals. Of 80 final references, 64 exactly matched an original mask (28 hybrid, 24 Small grid, 11 Lab, one GrabCut). This can favor the original methods. Among the remaining 16 cases Small fallback averaged 0.9042 IoU versus 0.8531 for Large, with one catastrophe each. This subset is small and selected by disagreement. It cannot eliminate anchoring bias or estimate inter-reviewer variation. Large exactly contained every human foreground pixel on zero images, while Small fallback did so on 43. Even one omitted boundary pixel fails this strict containment measure.

The original 400 cached predictions passed digest checks. Older records omit device metadata. Seven new configurations supplied 560 additional CUDA predictions, checked against raw IDs, pinned recipe, configuration, device and file digests. Both models ran in inference mode on an RTX 5070 Ti with PyTorch 2.12.0+cu130. Transformers reported its SAM2 video-to-image checkpoint type warning. The image model loaded all 357 Small and 741 Large tensors reported by the loader. The exact Small reproduction and repeated controls support consistency. The pinned Large weights have SHA-256 `dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230`.

The run used the 80-ID tuning backup allowlist in place of the shared cohort loader. Only tuning photographs, masks and predictions were used. The production selection, classification split, preprocessing code and verification cohort were untouched. The unmodified scoring and ranking implementation produced report `tune-e1959b2f4f5c6561`.

## Local evidence

[Consolidated interactive report](../outputs/reports/segmentation_v1/tuning-2026-12-13/report.html) · [Scored JSON](../outputs/reports/segmentation_v1/tuning-2026-12-13/../scores/tune-e1959b2f4f5c6561.json) · [Gallery index](../outputs/reports/segmentation_v1/tuning-2026-12-13/../failures/tune-e1959b2f4f5c6561/examples.json)

[All metrics](../outputs/reports/segmentation_v1/tuning-2026-12-13/ranking.csv) · [All classes](../outputs/reports/segmentation_v1/tuning-2026-12-13/per_class.csv) · [960 paired observations](../outputs/reports/segmentation_v1/tuning-2026-12-13/per_case.csv) · [66 comparisons](../outputs/reports/segmentation_v1/tuning-2026-12-13/paired.csv) · [Intervals](../outputs/reports/segmentation_v1/tuning-2026-12-13/intervals.csv) · [Subgroups](../outputs/reports/segmentation_v1/tuning-2026-12-13/sensitivity.csv) · [Error pixels](../outputs/reports/segmentation_v1/tuning-2026-12-13/error_pixels.csv) · [Thresholds](../outputs/reports/segmentation_v1/tuning-2026-12-13/thresholds.csv) · [Prompt sensitivity](../outputs/reports/segmentation_v1/tuning-2026-12-13/margin_cases.csv)

[Split pieces and shadows](../outputs/reports/segmentation_v1/tuning-2026-12-13/stress.png) · [Damaged tissue](../outputs/reports/segmentation_v1/tuning-2026-12-13/misses.png) · [Contamination](../outputs/reports/segmentation_v1/tuning-2026-12-13/background.png) · [Surface defects](../outputs/reports/segmentation_v1/tuning-2026-12-13/details.png) · [Boundaries](../outputs/reports/segmentation_v1/tuning-2026-12-13/boundaries.png)

The galleries and data files remain local under ignored outputs. They include research photographs and should remain private.
