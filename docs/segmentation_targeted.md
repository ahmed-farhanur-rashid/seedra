# Targeted segmentation tuning

13 December 2026 · 80 human-reviewed training specimens · Four new configurations · Approval pending

## Recommendation

**Advance fragment_individual for approval.** Separate prompts recovered both annotated fragments in both known split specimens. The method preserved all projected reference pixels inside all 80 native crop rectangles. It had zero catastrophic failures, zero sampled-background leakage, 0.9941 mean recall and 0.9166 boundary F1. No method was locked and independent performance is unknown.

The decisive evidence is better preservation of the two broken specimens. All three component-aware variants cleared every numerical gate. The individual variant had the strongest worst-case foreground recall (0.9188 versus 0.8954 joint and 0.9004 classical retention) and the best mean damaged-specimen recall. The difference in mean IoU between individual and joint was only 0.00056. Only two cases exercised the fragment path. This is a targeted engineering result, with considerable uncertainty about other kinds of breakage.

## Controlled comparison

| Method | IoU | Dice | Recall | Precision | BF1 | Cat. | Leaks | BG | Min crop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small_fallback | 0.9576 | 0.9731 | 0.9734 | 0.9797 | 0.9043 | 2 | 0 | 78 | 0.4660 |
| large_fallback | 0.9325 | 0.9603 | 0.9545 | 0.9756 | 0.8514 | 1 | 0 | 78 | 0.4660 |
| small_rescue | 0.9661 | 0.9802 | 0.9823 | 0.9836 | 0.9104 | 1 | 0 | 78 | 0.4660 |
| fragment_retain | 0.9771 | 0.9881 | 0.9935 | 0.9834 | 0.9150 | 0 | 0 | 78 | 1.0000 |
| fragment_joint | 0.9771 | 0.9881 | 0.9935 | 0.9834 | 0.9152 | 0 | 0 | 78 | 1.0000 |
| fragment_individual | 0.9776 | 0.9884 | 0.9941 | 0.9833 | 0.9166 | 0 | 0 | 78 | 1.0000 |

Each image receives equal weight. Cat. counts IoU below 0.25 or recall below 0.50. BF1 is boundary F1 within two comparison-grid pixels. Leaks counts images with any human foreground in sampled background. BG counts images with at least one conservative 16×16 background tile. Min crop is the lowest fraction of projected human foreground inside the actual native padded crop. It measures a rectangle, distinct from the mask's pixel recall. Empty predictions receive zero overlap and full-frame crop fallback.

**Independent control reproduced.** The rescue control obtained IoU 0.966084, Dice 0.980225, recall 0.982306 and BF1 0.910428. It had one catastrophe, no background leakage and 78 usable backgrounds. All 80 control masks and backgrounds were pixel-identical to the independent rule using checked Small abstention predictions followed by Large with classical fallback. The Small refinement passed 79 times. The only Large rescue, 5b21595b, raised IoU from 0.2449 to 0.9270. Both SAM sizes use the same localization proposal. The control cannot recover pieces discarded before refinement.

**Routing and scope.** The 400 original predictions and 560 named baseline predictions were reused. The four new configurations produced 320 records. The 960 original metric rows and all 80 reference fingerprints matched the archived study. The source photographs and latest references came from the tuning-only allowlist. At inference the algorithm receives image evidence and validated cached predictions only. Class and reference data enter scoring. CUDA inference from scratch on an ordinary specimen, the Large rescue and both split cases matched cached results for all four configurations including background masks and routes. The 80-case audit also matched raw and oriented RGB digests, all 314 backed-up files and all 88 reference versions.

## Fragment decisions

The inherited single-component algorithms remain as baselines. The new routes retain the original primary localization and test for one unique companion. Its foreground support comes from robust CIELAB contrast before morphological closing. It must pass the existing area, frame, aspect and fill guards, have area 0.20–3 times the primary, and have a centroid within 1.1 times the sum of the square roots of both areas. The minimum pixel distance must be at least two and at most 0.45 times the square root of the smaller area. The Euclidean distance between median CIELAB colors must be at most 20. Ambiguous multiple companions are rejected. These are conservative engineering choices informed by the known failure geometry. No new threshold sweep was performed.

- **small_rescue** uses the original Small decision (minimum proposal IoU 0.25, no additional coverage floor). On rejection it tries Large with the same prompt, then the validated classical proposal. Missing localization yields full-frame fallback.
- **fragment_retain** adds the screened classical island to the primary result. On paired cases a primary that fails the stricter component validation or touches the companion reverts to its classical anchor.
- **fragment_joint** prompts one box spanning both anchors, with 12% padding. A valid output must assign a different connected region to each anchor and keep at least 80% of the proposed SAM foreground. Small succeeded on c8959f1c. Both networks rejected the joint result on 33096a49, so that case used the two classical anchors.
- **fragment_individual** prompts each anchor separately, reusing the primary refinement. Small then Large can refine the second anchor. The secondary must remain separate even under eight-neighbor connectivity. A rejected secondary reverts to its screened classical island. Both secondary refinements here succeeded with Small. The other 78 outputs equal the rescue control.

For paired refinements, an accepted piece needs IoU ≥0.50 and coverage ≥0.65 against its own localization anchor. There is no closing or convex hull over the union. Each of the three fragment strategies produced exactly two connected regions on each split specimen.

| ID | Method | IoU | Dice | Recall | Precision | BF1 | Crop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 33096a49 | small_fallback | 0.4222 | 0.5937 | 0.4231 | 0.9947 | 0.5925 | 0.4660 |
| 33096a49 | large_fallback | 0.4151 | 0.5867 | 0.4152 | 0.9996 | 0.5775 | 0.4660 |
| 33096a49 | small_rescue | 0.4222 | 0.5937 | 0.4231 | 0.9947 | 0.5925 | 0.4660 |
| 33096a49 | fragment_retain | 0.9202 | 0.9584 | 0.9344 | 0.9838 | 0.8224 | 1.0000 |
| 33096a49 | fragment_joint | 0.8838 | 0.9383 | 0.8954 | 0.9855 | 0.6900 | 1.0000 |
| 33096a49 | fragment_individual | 0.9451 | 0.9718 | 0.9664 | 0.9772 | 0.9430 | 1.0000 |
| c8959f1c | small_fallback | 0.5165 | 0.6811 | 0.5173 | 0.9968 | 0.5722 | 0.5556 |
| c8959f1c | large_fallback | 0.5167 | 0.6814 | 0.5173 | 0.9977 | 0.5729 | 0.5556 |
| c8959f1c | small_rescue | 0.5165 | 0.6811 | 0.5173 | 0.9968 | 0.5722 | 0.5556 |
| c8959f1c | fragment_retain | 0.8983 | 0.9465 | 0.9004 | 0.9975 | 0.7084 | 1.0000 |
| c8959f1c | fragment_joint | 0.9323 | 0.9650 | 0.9396 | 0.9917 | 0.8605 | 1.0000 |
| c8959f1c | fragment_individual | 0.9158 | 0.9561 | 0.9188 | 0.9965 | 0.7149 | 1.0000 |

The control retained only 46.60% and 55.56% of the respective reference areas inside its crop. The earlier 46.67% and 55.50% were comparison-grid approximations. The new measure projects both masks to the audited native dimensions with nearest-neighbor sampling and applies the production padding and integer rounding. The individual route recovered all crop pixels, while the mask itself still missed 3.36% and 8.12% of the reference foreground. On the second specimen, joint prompting produced a cleaner boundary than individual prompting. Its BF1 was 0.8605 versus 0.7149. Individual prompting avoided the joint fallback and performed better on the first specimen.

[Compare both fragment cases](../outputs/reports/segmentation_v1/targeted-2026-12-13/fragments.png)

## Intact, damaged and disagreement subsets

| Group | Method | IoU | Dice | Recall | Precision | BF1 | Cat. | Leaks | BG | Min crop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| good | small_fallback | 0.9555 | 0.9714 | 0.9764 | 0.9706 | 0.8997 | 1 | 0 | 38 | 0.9643 |
| good | large_fallback | 0.9662 | 0.9825 | 0.9853 | 0.9808 | 0.8953 | 0 | 0 | 38 | 1.0000 |
| good | small_rescue | 0.9725 | 0.9856 | 0.9941 | 0.9783 | 0.9120 | 0 | 0 | 38 | 1.0000 |
| good | fragment_retain | 0.9725 | 0.9856 | 0.9941 | 0.9783 | 0.9120 | 0 | 0 | 38 | 1.0000 |
| good | fragment_joint | 0.9725 | 0.9856 | 0.9941 | 0.9783 | 0.9120 | 0 | 0 | 38 | 1.0000 |
| good | fragment_individual | 0.9725 | 0.9856 | 0.9941 | 0.9783 | 0.9120 | 0 | 0 | 38 | 1.0000 |
| bad | small_fallback | 0.9596 | 0.9748 | 0.9705 | 0.9889 | 0.9089 | 1 | 0 | 40 | 0.4660 |
| bad | large_fallback | 0.8987 | 0.9382 | 0.9237 | 0.9705 | 0.8075 | 1 | 0 | 40 | 0.4660 |
| bad | small_rescue | 0.9596 | 0.9748 | 0.9705 | 0.9889 | 0.9089 | 1 | 0 | 40 | 0.4660 |
| bad | fragment_retain | 0.9816 | 0.9906 | 0.9929 | 0.9886 | 0.9180 | 0 | 0 | 40 | 1.0000 |
| bad | fragment_joint | 0.9816 | 0.9905 | 0.9929 | 0.9885 | 0.9185 | 0 | 0 | 40 | 1.0000 |
| bad | fragment_individual | 0.9827 | 0.9911 | 0.9942 | 0.9884 | 0.9212 | 0 | 0 | 40 | 1.0000 |
| no_exact_original | small_fallback | 0.9042 | 0.9396 | 0.9193 | 0.9843 | 0.7525 | 1 | 0 | 16 | 0.4660 |
| no_exact_original | large_fallback | 0.8531 | 0.9078 | 0.8782 | 0.9647 | 0.6316 | 1 | 0 | 16 | 0.4660 |
| no_exact_original | small_rescue | 0.9042 | 0.9396 | 0.9193 | 0.9843 | 0.7525 | 1 | 0 | 16 | 0.4660 |
| no_exact_original | fragment_retain | 0.9592 | 0.9790 | 0.9752 | 0.9836 | 0.7754 | 0 | 0 | 16 | 1.0000 |
| no_exact_original | fragment_joint | 0.9590 | 0.9789 | 0.9752 | 0.9834 | 0.7766 | 0 | 0 | 16 | 1.0000 |
| no_exact_original | fragment_individual | 0.9618 | 0.9804 | 0.9784 | 0.9832 | 0.7834 | 0 | 0 | 16 | 1.0000 |

Good and bad are the recorded condition labels, used here as proxies for intact and damaged (40 each). The 16 no_exact_original cases differ from all five original masks. On that subset the individual variant improved IoU from 0.9042 to 0.9618 relative to Small. Both split cases are in that subset. Its BF1 of 0.7834 is below the overall 0.80 floor, which applies to the full cohort. Sixty-four accepted references match original proposals exactly. Candidate-assisted review can favor those methods. There are no independent tissue or shadow labels.

### Recommended method by joint class

| Class | IoU | Dice | Recall | Precision | BF1 | Cat. | Leaks | BG | Min crop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| licensed kumra good | 0.9539 | 0.9751 | 0.9928 | 0.9605 | 0.8544 | 0 | 0 | 9 | 1.0000 |
| licensed kumra bad | 0.9803 | 0.9900 | 0.9934 | 0.9868 | 0.8978 | 0 | 0 | 10 | 1.0000 |
| licensed usta good | 0.9767 | 0.9881 | 0.9846 | 0.9920 | 0.8476 | 0 | 0 | 10 | 1.0000 |
| licensed usta bad | 0.9772 | 0.9882 | 0.9954 | 0.9816 | 0.8555 | 0 | 0 | 10 | 1.0000 |
| unlicensed kumra good | 0.9762 | 0.9879 | 0.9993 | 0.9769 | 0.9611 | 0 | 0 | 10 | 1.0000 |
| unlicensed kumra bad | 0.9831 | 0.9914 | 0.9959 | 0.9870 | 0.9599 | 0 | 0 | 10 | 1.0000 |
| unlicensed usta good | 0.9834 | 0.9915 | 0.9997 | 0.9837 | 0.9849 | 0 | 0 | 9 | 1.0000 |
| unlicensed usta bad | 0.9902 | 0.9949 | 0.9918 | 0.9983 | 0.9715 | 0 | 0 | 10 | 1.0000 |

There are ten specimens per class. All 128 class-by-method rows and 1,280 per-image observations, including native crop coordinates, are linked below.

## Paired changes and regressions

| New method | Baseline | IoU W/T/L | ΔIoU | 95% interval | ΔDice | ΔRecall | ΔPrecision | ΔBF1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small_rescue | small_fallback | 1/79/0 | 0.0085 | 0.0000 to 0.0256 | 0.0071 | 0.0089 | 0.0038 | 0.0062 |
| small_rescue | large_fallback | 55/1/24 | 0.0336 | 0.0157 to 0.0547 | 0.0199 | 0.0278 | 0.0079 | 0.0590 |
| fragment_retain | small_fallback | 3/77/0 | 0.0195 | 0.0000 to 0.0436 | 0.0150 | 0.0200 | 0.0037 | 0.0107 |
| fragment_retain | large_fallback | 56/1/23 | 0.0446 | 0.0225 to 0.0697 | 0.0278 | 0.0390 | 0.0078 | 0.0636 |
| fragment_joint | small_fallback | 3/77/0 | 0.0195 | 0.0000 to 0.0436 | 0.0150 | 0.0200 | 0.0037 | 0.0110 |
| fragment_joint | large_fallback | 56/1/23 | 0.0446 | 0.0224 to 0.0695 | 0.0277 | 0.0390 | 0.0078 | 0.0638 |
| fragment_individual | small_fallback | 3/77/0 | 0.0201 | 0.0000 to 0.0447 | 0.0153 | 0.0207 | 0.0036 | 0.0123 |
| fragment_individual | large_fallback | 56/1/23 | 0.0452 | 0.0226 to 0.0706 | 0.0280 | 0.0396 | 0.0077 | 0.0652 |

Deltas are new minus baseline, with wins/ties/losses on IoU. Intervals use 10,000 paired percentile bootstrap resamples stratified by joint class, seed 20261213. They describe the tuning set only. The improvement over Small depends entirely on three images and its interval includes zero. The combination of known failures and a small disagreement group limits generalization claims.

- Against Small fallback the individual route improved three IoUs and tied 77. In the two split cases, precision decreased slightly as more boundary pixels were included. Against Large fallback it improved 56, tied one and lost 23. The largest drop was b6993295 (0.9672 to 0.7754), where an acceptable Small mask included a cast shadow. Rescue only runs after rejection. The next loss, 4ad270f8, was 0.0310. Cases 9a7cf012 and a506ad01 show narrower false-positive strips.
- The recommended method preserved damaged interior tissue on d49be62d and 5104888a that Large excluded. It avoided Large's shadow inclusion on 5ee67047. It still has low boundary scores on some objects, including 9b43636d (0.3567). Very small fragments, multiple ambiguous companions, dissimilar surfaces and a nearby similarly colored unrelated object remain risks.
- The individual route had zero contaminated pixels across 66,492 sampled tiles. Cases 5b21595b and 72621ae9 lacked usable background. Absence of tile leakage does not preclude shadow pixels in the foreground mask.

[Regression gallery](../outputs/reports/segmentation_v1/targeted-2026-12-13/regressions.png) · [Rescue and damaged-tissue gallery](../outputs/reports/segmentation_v1/targeted-2026-12-13/rescue.png)

## Acceptance and selection

The following mandatory criteria apply jointly in tuning and on the independently verified 120-image set. The right column records aspirational targets for later reporting only. They do not affect selection.

| Measure | Mandatory | Aspirational |
|---|---:|---:|
| Mean IoU | ≥0.90 | ≥0.95 |
| Mean Dice | ≥0.94 | ≥0.97 |
| Mean foreground recall | ≥0.95 | ≥0.98 |
| Mean BF1 | ≥0.80 | ≥0.90 |
| Catastrophic rate | ≤5% | Zero |
| Images with background contamination | Zero | Zero |
| Images with usable background | ≥90% | ≥95% |
| Every specimen's padded crop containment | ≥0.95 | 1.00 |

The proposed method met the aspirational values on tuning. Independent verification remains necessary. A single crop below 0.95 fails the mandatory screen even when average containment is excellent. Full-frame fallback keeps the image but still counts as a catastrophic segmentation failure.

Only eligible methods can be selected. When no method clears all gates the selector refuses to lock. The deterministic order first minimizes severe loss (recall below 0.80, a separate ranking diagnostic), crop failures and catastrophic count. It then maximizes worst crop containment, damaged-class recall, overall recall, BF1, IoU and Dice. Background leakage, availability and name resolve remaining ties. The criteria, scoring implementation, candidate implementation, cohort, recipe and tuning report are bound to a future selection lock. Verification recomputes the tuning evidence and evaluates the locked method against the same eight gates. No runner-up substitution follows a failed verification.

## Native representations and tests

The common half-open padded box covers every predicted piece with the existing 10% margin. Uncropped, cropped and neutral-background segmented views retain native geometry and the existing color handling. Each connected component uses its own maximum distance to define its 25% boundary band. Foreground moments include every accepted pixel, excluding gaps. Shape fill uses the sum of exterior contour areas less holes. Compactness uses all contour perimeters including holes. The descriptor dimension and SEEDRA architecture are unchanged.

Two in-memory checks at 4032×2268 and 2268×4032 verified the actual crop coordinates, retained RGB samples, neutral gaps, union supports, separate boundaries and interiors, and direct Lab/saturation moments. No dataset cache was built. The segmentation, fragment and offline test suites passed 21 tests. The verification cohort and confirmatory holdout were excluded. There is no production lock.

## Reproducibility and private evidence

The original 12-candidate score remains `tune-e1959b2f4f5c6561`. The current report is `tune-f4dadf503eab2180`. Baseline cache paths retain their prior implementation identity for the audited single-network code. New candidate artifacts record configuration, route, source metadata digest, parent cache identities, device and file hashes. The native cache implementation digest changes for the new geometry. The [manual runbook](research_runbook.md) separates candidate generation and scoring from approval and selection.

[Interactive report](../outputs/reports/segmentation_v1/targeted-2026-12-13/report.html) · [Scored JSON](../outputs/reports/segmentation_v1/targeted-2026-12-13/../scores/tune-f4dadf503eab2180.json) · [All methods](../outputs/reports/segmentation_v1/targeted-2026-12-13/overall.csv) · [Per class](../outputs/reports/segmentation_v1/targeted-2026-12-13/per_class.csv) · [Per specimen and crop](../outputs/reports/segmentation_v1/targeted-2026-12-13/per_case.csv) · [Subsets](../outputs/reports/segmentation_v1/targeted-2026-12-13/groups.csv) · [Paired statistics](../outputs/reports/segmentation_v1/targeted-2026-12-13/paired.csv) · [Paired changes per specimen](../outputs/reports/segmentation_v1/targeted-2026-12-13/paired_cases.csv) · [Native supports](../outputs/reports/segmentation_v1/targeted-2026-12-13/native_checks.csv) · [Gallery index](../outputs/reports/segmentation_v1/targeted-2026-12-13/../failures/tune-f4dadf503eab2180/examples.json)

The local report includes research photographs. Keep those artifacts private.
