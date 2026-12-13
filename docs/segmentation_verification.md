# Independent segmentation verification

14 December 2026 · Frozen method **fragment_individual** · 120 validation specimens · 8 joint classes

**FAIL · 7 of 8 criteria passed.** The native crop excluded 30.0026% of the independently traced foreground on specimen **05da22a2**. The minimum applies to every specimen. Mean crop containment of 99.7327% cannot compensate for that loss. Production preprocessing remains blocked. The method, thresholds and references are unchanged.

## Acceptance decision

| Frozen criterion | Required | Observed | Decision |
| --- | --- | --- | --- |
| Mean IoU | ≥ 0.90 | 0.976123 | PASS |
| Mean Dice | ≥ 0.94 | 0.987206 | PASS |
| Mean foreground recall | ≥ 0.95 | 0.991292 | PASS |
| Mean boundary F1 | ≥ 0.80 | 0.942151 | PASS |
| Catastrophic rate | ≤ 5% | 0/120 · 0% | PASS |
| Contaminated-background images | 0 | 0/120 | PASS |
| Usable background | ≥ 90% | 120/120 · 100% | PASS |
| Every specimen’s crop containment | ≥ 0.95 | 0.699974 minimum | FAIL |

A catastrophe means IoU below 0.25 or recall below 0.50. The crop failure had recall 0.5762 and IoU 0.5759, so it did not meet that separate definition. Of the 120 crops, 118 contained the entire projected reference, one contained 97.9290% and one failed. The crop failure rate was 0.83% (95% interval 0.021% to 4.556%). The observed minimum is a direct check on all specimens in the cohort.

**Background isolation.** No human foreground overlapped the 87,553 selected 16 × 16 background tiles (22,413,568 pixels). All 120 cases supplied at least one tile. The group-level 95% interval is 96.97% to 100% for availability and 0% to 3.03% each for contamination and catastrophic risk. Zero observations leave uncertainty about future cases. In the opposite direction, a mean of 1.5329% of predicted foreground pixels per image lay outside the reference. This includes visible shadows in some masks.

## Why the crop failed

[Inspect the crop failure](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/05da22a2.jpg) · Licensed, usta, damaged · Independent manual trace · Five additive contours

Two adjacent pieces occupy the center of the photo. The left piece is pale with a bright rim. The right piece is darker and less distinct from the surface. The human annotation covers both pieces in a single connected mask. The selected mask retained primarily the left piece. The original is 4032 × 3024. Its half-open native crop spans x = 814 to 2309 and y = 192 to 2754. It captured 2,063,772 of 2,948,355 projected reference pixels and excluded 884,583.

The archived CIELAB proposal covered 83.69% of the human foreground. The frozen companion detector found no eligible second region. The largest contrast island intersected the primary proposal and every other island had at most 409 pixels, far below the 20% area floor for a 159,797-pixel proposal. The Small refinement had IoU 0.6845 with the primary proposal, above the existing 0.25 agreement floor. It was accepted without Large rescue. The final mask covered 109,575 of 190,165 reference pixels on the comparison grid, with precision 0.9992, Dice 0.7309 and BF1 0.5909. The padded rectangle extended into the second piece but cut through it.

The same case had 1.0000 crop containment for CIELAB and for Large with classical fallback, both with recall 0.8369. GrabCut reached 0.9960 recall here but had 57 catastrophes across the cohort. These are cached comparisons only. No new prompts, parameter changes, alternative crops or reference edits were tested.

## Tuning versus verification

| Metric | Tuning | Verification | 95% CI | Change | 95% CI for change |
| --- | --- | --- | --- | --- | --- |
| IoU | 0.977612 | 0.976123 | 0.9689–0.9829 | -0.001489 | -0.0113 to +0.0084 |
| Dice | 0.988387 | 0.987206 | 0.9830–0.9912 | -0.001180 | -0.0067 to +0.0044 |
| Precision | 0.983344 | 0.984671 | 0.9799–0.9888 | +0.001327 | -0.0063 to +0.0094 |
| Recall | 0.994116 | 0.991292 | 0.9859–0.9966 | -0.002824 | -0.0091 to +0.0033 |
| Boundary F1 | 0.916593 | 0.942151 | 0.9233–0.9593 | +0.025557 | -0.0101 to +0.0607 |
| Mean crop containment | 1.000000 | 0.997327 | 0.9947–1.0000 | -0.002673 | -0.0053 to +0.0000 |

Changes are verification minus tuning. All five segmentation quality intervals for change include zero. The minimum crop fell from 1.000000 to 0.699974. Catastrophes and sampled-background leaks remained at zero, while usable backgrounds rose from 78/80 to 120/120. The tuning set informed the method design and selection. Its intervals condition on that choice and omit the effect of optimization.

**Estimation.** Scores use the oriented comparison grid with long side at most 1,024 pixels. Each image has equal weight. BF1 matches boundary pixels within two Euclidean grid pixels. Crop containment uses nearest-neighbor projection onto native coordinates and the frozen 10% padding rule. Empty predictions receive zero segmentation quality and keep a full-frame fallback crop. The absence of a mask can therefore coexist with full crop containment.

The 80 tuning and 120 verification cases come from 200 distinct near-duplicate groups. The analysis resampled whole groups with replacement within joint class and assigned annotation protocol, keeping the original stratum counts. There is one specimen per group. Mean intervals are the 2.5th and 97.5th percentiles of 10,000 draws with seed 20261214 for verification and 20261215 for tuning. Changes use independent draws. Binary event intervals use exact two-sided Clopper–Pearson limits with a binomial model over independent groups, avoiding zero-width intervals for absent events. These conditional intervals describe this balanced benchmark. They do not establish natural dataset prevalence, inter-reviewer reliability or guarantees on a future minimum.

## Annotation protocol and potential assistance bias

| Group | n | IoU | Dice | Precision | Recall | BF1 | Min crop | Crop misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent | 16 | 0.9456 | 0.9689 | 0.9866 | 0.9584 | 0.9005 | 0.699974 | 1 |
| assisted | 104 | 0.9808 | 0.9900 | 0.9844 | 0.9963 | 0.9486 | 0.979290 | 0 |

The assignment was frozen before scoring, with two independent traces and 13 assisted cases per class. All 16 independent references started blank. Of 104 assigned assisted cases, 103 started from a proposal and one was drawn manually. Nine assisted references included polygon edits, counting that manual outline. All remain in their assigned groups.

Assisted mean IoU was 0.0352 higher and recall was 0.0379 higher. Exactly 95/104 assisted references matched at least one cached mask, compared with 0/16 independent traces. Of the assisted cases, 50 matched the selected mask exactly, including all eight that started from it. The 54 differing assisted cases had mean IoU 0.9631 and BF1 0.9009. This outcome-defined subset illustrates sensitivity to agreement and cannot estimate an unbiased accuracy. The two queues cover different specimens. The small independent sample and the single large loss limit attribution of differences to assistance.

## Attributes and specimen condition

| Group | n | IoU | Dice | Precision | Recall | BF1 | Min crop | Crop misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| licensed | 60 | 0.9767 | 0.9872 | 0.9862 | 0.9905 | 0.9320 | 0.699974 | 1 |
| unlicensed | 60 | 0.9755 | 0.9872 | 0.9832 | 0.9921 | 0.9523 | 0.979290 | 0 |
| kumra | 60 | 0.9734 | 0.9862 | 0.9776 | 0.9956 | 0.9240 | 0.979290 | 0 |
| usta | 60 | 0.9789 | 0.9882 | 0.9917 | 0.9870 | 0.9603 | 0.699974 | 1 |
| intact | 60 | 0.9830 | 0.9912 | 0.9872 | 0.9957 | 0.9719 | 0.979290 | 0 |
| damaged | 60 | 0.9692 | 0.9832 | 0.9822 | 0.9869 | 0.9124 | 0.699974 | 1 |

Damaged specimens had 0.0139 lower mean IoU and 0.0595 lower BF1 than intact specimens. The largest boundary deficit among the eight classes was in licensed damaged kumra. The minimum crop occurred in licensed damaged usta. Recorded quality values good and bad are displayed as intact and damaged. Each recorded attribute is descriptive.

### 95% intervals by review protocol and condition

| Group | IoU | Dice | Precision | Recall | Boundary F1 |
| --- | --- | --- | --- | --- | --- |
| Independent | 0.9149–0.9762 | 0.9499–0.9879 | 0.9798–0.9933 | 0.9313–0.9857 | 0.8536–0.9467 |
| Assisted | 0.9744–0.9865 | 0.9866–0.9930 | 0.9790–0.9890 | 0.9925–0.9989 | 0.9281–0.9667 |
| Intact | 0.9757–0.9891 | 0.9872–0.9945 | 0.9803–0.9925 | 0.9926–0.9976 | 0.9509–0.9877 |
| Damaged | 0.9569–0.9810 | 0.9760–0.9902 | 0.9753–0.9882 | 0.9769–0.9966 | 0.8802–0.9418 |

### Joint classes

| Group | n | IoU | Dice | Precision | Recall | BF1 | Min crop | Crop misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| licensed / kumra / intact | 15 | 0.9887 | 0.9942 | 0.9900 | 0.9987 | 0.9741 | 1.000000 | 0 |
| licensed / kumra / damaged | 15 | 0.9660 | 0.9824 | 0.9692 | 0.9966 | 0.8497 | 1.000000 | 0 |
| licensed / usta / intact | 15 | 0.9893 | 0.9946 | 0.9929 | 0.9963 | 0.9851 | 1.000000 | 0 |
| licensed / usta / damaged | 15 | 0.9630 | 0.9776 | 0.9926 | 0.9704 | 0.9191 | 0.699974 | 1 |
| unlicensed / kumra / intact | 15 | 0.9681 | 0.9832 | 0.9766 | 0.9911 | 0.9393 | 0.979290 | 0 |
| unlicensed / kumra / damaged | 15 | 0.9707 | 0.9849 | 0.9747 | 0.9959 | 0.9331 | 1.000000 | 0 |
| unlicensed / usta / intact | 15 | 0.9861 | 0.9929 | 0.9892 | 0.9968 | 0.9891 | 1.000000 | 0 |
| unlicensed / usta / damaged | 15 | 0.9771 | 0.9879 | 0.9922 | 0.9846 | 0.9477 | 1.000000 | 0 |

Every displayed subgroup had zero catastrophes, zero contaminated images and 100% usable backgrounds. The class sizes are 15 each. The machine-readable tables include intervals for all classes, attributes, methods and annotation protocols.

## Representative photographs

- [05da22a2](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/05da22a2.jpg) shows the lost second piece. [8b7e60cb](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/8b7e60cb.jpg) shows the only other incomplete crop. The pale left tip extends outside the box, but 97.9290% of the reference remains.
- [14bebb5c](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/14bebb5c.jpg) has the lowest boundary F1, 0.4696. A band of cast shadow beneath the specimen entered the mask. [96d486e5](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/96d486e5.jpg) shows a similar effect under a damaged specimen. Neither contaminated the selected background tiles.
- [a95c219a](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/a95c219a.jpg) has a narrow damaged edge and a difference along its underside. The full crop retained the specimen despite 0.8351 mask recall.
- [f917a9c7](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/f917a9c7.jpg) is an independent intact trace with IoU 0.9869 and BF1 1.0000. [4b0ddf69](../outputs/reports/segmentation_v1/verification-2026-12-14/gallery/4b0ddf69.jpg) retained the dark markings on damaged tissue with recall 1.0000. Its assisted outline started from another configuration.

The galleries include the two lowest containments, examples of edge and shadow discrepancies, high-overlap examples from both protocols, and the lowest-IoU case for each method. Examples illustrate failure modes. All numerical summaries use the complete assigned cohorts.

## Descriptive comparison of cached methods

| Method | IoU | Dice | Precision | Recall | BF1 | Cat. | Leak | BG | Empty | Crop misses | Min crop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fragment_individual | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| fragment_joint | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| fragment_retain | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| grabcut | 0.4683 | 0.5291 | 0.4693 | 0.9780 | 0.2217 | 57 | 0 | 102 | 0 | 1 | 0.045028 |
| hybrid | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| lab | 0.9421 | 0.9679 | 0.9743 | 0.9672 | 0.8333 | 1 | 1 | 120 | 0 | 1 | 0.810016 |
| large_conservative | 0.9554 | 0.9749 | 0.9763 | 0.9783 | 0.8868 | 1 | 1 | 120 | 0 | 1 | 0.810016 |
| large_conservative_abstain | 0.9245 | 0.9405 | 0.9363 | 0.9459 | 0.8616 | 5 | 0 | 115 | 5 | 0 | 1.000000 |
| large_fallback | 0.9599 | 0.9787 | 0.9777 | 0.9814 | 0.8886 | 0 | 0 | 120 | 0 | 0 | 0.981515 |
| large_grid | 0.7962 | 0.8192 | 0.8651 | 0.7974 | 0.7864 | 26 | 1 | 107 | 13 | 14 | 0.000000 |
| large_hybrid | 0.9465 | 0.9638 | 0.9612 | 0.9679 | 0.8782 | 2 | 0 | 118 | 2 | 0 | 0.981515 |
| sam21 | 0.8127 | 0.8311 | 0.8652 | 0.8140 | 0.8039 | 23 | 1 | 104 | 12 | 6 | 0.463988 |
| small_abstain | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| small_fallback | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| small_rescue | 0.9761 | 0.9872 | 0.9847 | 0.9913 | 0.9422 | 0 | 0 | 120 | 0 | 1 | 0.699974 |
| sobel | 0.5562 | 0.6204 | 0.5630 | 0.6959 | 0.0339 | 36 | 0 | 85 | 35 | 0 | 1.000000 |

Cat. counts catastrophic failures, Leak counts cases with any reference foreground in sampled background, BG counts usable backgrounds, and Empty counts full-frame fallback cases. Crop misses are below 0.95. Every method was evaluated on the same 120 references.

All 120 selected routes were Small refinements. No secondary branch or Large rescue was triggered. The two-fragment behavior observed on two tuning specimens therefore received no direct positive replication here. Foreground and background arrays matched hybrid, small_abstain, small_fallback, small_rescue, fragment_retain and fragment_joint on all 120 cases. Their identical results supply no independent evidence of superiority.

large_fallback and large_hybrid met the numerical screens descriptively. Large_hybrid abstained twice, including on the failed specimen, where the full-frame fallback produced perfect rectangle containment with zero foreground recall. Neither comparator was the preselected method. Choosing either from these observations would reuse verification evidence for selection. This verification ends with the failed locked method. A revised decision would require a separate independent design.

## Integrity and reproducibility

The complete archive contains 200 accepted masks, eight earlier versions, the corresponding review records and starting masks, 111 server drafts, cohort and protocol files, selection, readiness receipt and locked tuning report. All 721 payload files were checked against the archive. The ZIP is a second copy on the same local filesystem. It does not protect against disk failure. Browser-local unsynced drafts are outside this archive.

The audit replayed every saved contour for all 208 versions, checked reviewer confirmation, source hashes, binary grids, parent links and starting mask identities, and matched the 314 files of the original tuning backup. There were no subsequent verification revisions. The frozen split, candidate and evaluation code, resolved plan, eight thresholds, blinded assignment and cached prediction metadata matched the pre-annotation receipt. The official scorer regenerated the tuning digest and scored 1,920 verification pairs. A separate arithmetic check reproduced all 1,920 comparisons using binary arrays and a discrete radius-two disk for BF1. It independently checked all 120 selected native crops.

- Archive at `no-upload/backups/segmentation_v1/complete-2026-12-14-513f11a82539/annotations.zip`
- Archive SHA-256 `45c4816054de4783a0669b89b537750dff758efa71f1915936dca26506aae5b2`
- Selection SHA-256 `5c4a1630657a9cbf3ccc4a82a13f1a34b165a6b4288c64cd9ea7b653641ed464`
- Annotation assignment SHA-256 `c656efce59ac6b9c6a74d3cda68f166da4065d5106d66a7b3cb1d2d6b67042f7`
- Tuning report SHA-256 `f4dadf503eab21805be208676b19adefef3993b25a4a95bea61cee4d3b51f7bd`
- Verification report SHA-256 `e170bbd13adacc09ca7df62334c2d15765d43634389d8cd4df79b4eaa553088b`

The private report directory contains the audit, metrics, interval estimates, per-image tables, figures, generation scripts and SHA256SUMS. No production preprocessing, classifier training, search or confirmatory evaluation was run.

## Conditional manual preprocessing commands

**Blocked by this result.** These commands document the workflow following a successful independent screen only. The existing freeze command checks the verification result and refuses this failed selection. Leave the selection and verification receipts intact.

```bash
cd /home/ahmed-farhanur-rashid/my-projects/hybrid-seed-net
set -e
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
hsn=.venv/bin/hsn
dev=configs/experiments/development.yaml
"$hsn" offline freeze --root . --config "$dev" --device cuda --dry-run
"$hsn" offline build --root . --config "$dev" --device cuda --dry-run
"$hsn" offline freeze --root . --config "$dev" --device cuda
"$hsn" offline build --root . --config "$dev" --device cuda --workers 1 --sample-per-class 2
df -h data/preprocessed
```

After a valid pass, compare the training-only storage estimate with free disk space. Continue in the same shell only if capacity is sufficient.

```bash
"$hsn" offline build --root . --config "$dev" --device cuda --workers 1
.venv/bin/python scripts/verify_dataset.py --root . --config "$dev" --workers 1
```

[Open the interactive report in the local checkout](../outputs/reports/segmentation_v1/verification-2026-12-14/report.html)
