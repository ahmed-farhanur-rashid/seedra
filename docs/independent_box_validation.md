# Independent crop validation

14 December 2026 · independent_box_v1 · proposal_union_v1 · 64 development validation specimens

**FAIL.** The predicted crop contained 62 of 64 original human rectangles (96.875%). Two crops fell short of the lower edge. Both excluded strips appear to show background. That distinction matters for explaining the failures, but both count under the approved strict rule. Production preprocessing remains blocked.

## Frozen decision

| Criterion | Approved requirement | Observed | Decision |
| --- | --- | --- | --- |
| Complete reference-box containment | 64/64 | 62/64 | FAIL |
| Localization fallbacks | 0 | 0/64 | PASS |

A crop must enclose all four edges of the submitted native-resolution rectangle. Equality counts, and a one-pixel shortfall fails. This test does not measure pixel-mask recall or allow an area tolerance. The earlier segmentation verification remains **FAIL** under its own frozen criteria. This separate study changes neither decision.

## Crop area and class results

Area is the fraction of the oriented source photograph occupied by the crop. Each specimen contributes equally. Across the 64 cases the mean was **12.77%**, the median **12.17%**, the 95th percentile **25.22%** and the maximum **36.97%**. Area is descriptive. All 64 cases used the frozen Small refinement route. There were no localization fallbacks.

| Joint class | Inside | Rate | Fallbacks | Mean | Median | P95 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| licensed / kumra / good | 8/8 | 100.0% | 0 | 7.88% | 5.60% | 14.24% | 14.64% |
| licensed / kumra / bad | 8/8 | 100.0% | 0 | 10.88% | 10.57% | 13.09% | 13.67% |
| licensed / usta / good | 7/8 | 87.5% | 0 | 8.09% | 7.00% | 12.91% | 13.08% |
| licensed / usta / bad | 8/8 | 100.0% | 0 | 21.75% | 21.40% | 26.54% | 27.03% |
| unlicensed / kumra / good | 8/8 | 100.0% | 0 | 15.32% | 14.55% | 20.66% | 22.46% |
| unlicensed / kumra / bad | 8/8 | 100.0% | 0 | 22.48% | 20.48% | 35.39% | 36.97% |
| unlicensed / usta / good | 8/8 | 100.0% | 0 | 8.65% | 7.94% | 12.42% | 12.93% |
| unlicensed / usta / bad | 7/8 | 87.5% | 0 | 7.14% | 6.13% | 12.40% | 12.50% |

The original class names good and bad denote the recorded intact and damaged conditions. Each of the two affected classes had one miss in eight cases. With so few cases per class this does not establish a systematic difference.

## Investigation of the two failures

Coordinates are recorded as left, top, right and bottom in native pixels, with exclusive right and bottom edges. Positive clearance means the crop extends beyond the human box. Negative means it falls short. Both originals are 2268 × 4032. Solid cyan denotes the human reference and dashed orange the prediction.

### 08 · 9535d03e · Licensed usta, good

- Human box `[474, 1844, 1668, 2709]`. Predicted crop `[425, 1791, 1706, 2690]`.
- Clearances are +49, +53, +38 and **−19 px**. The omitted part of the reference rectangle is 1194 × 19 px. The crop covered 97.8035% of the rectangle.
- Before inference the human box was flagged for visible space on several sides, particularly below the shadow. The missed strip shows gray textured surface below the specimen. No visible tissue or identifiable fragment is apparent in it.

![Case 08 with enlarged bottom edge and entire excluded strip](../outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/miss-9535d03e.png)

### 15 · 9e3684a4 · Unlicensed usta, bad

- Human box `[1156, 1788, 1521, 2345]`. Predicted crop `[1135, 1780, 1540, 2339]`.
- Clearances are +21, +8, +19 and **−6 px**. The omitted strip is 365 × 6 px. The crop covered 98.9228% of the rectangle.
- The photo-only review flagged extra clearance below the lower tip. The enlarged view shows a visible gap between the bottom of the specimen shadow and the crop boundary. The excluded strip appears to contain only the background surface.

![Case 15 with enlarged bottom edge and entire excluded strip](../outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/miss-9e3684a4.png)

**Interpretation.** These are verified geometric misses. The photographs support excess reference margin as a plausible explanation for both. Neither shows clear evidence that the predicted crop cut visible specimen tissue. The rectangles cannot establish tissue-level coverage. No pixel reference, substitute box, tolerance, retrospective correction or adjusted score was used. The reported lack of resize handles may have affected placement, but the records cannot establish its effect.

## Independent reference quality review

After backing up and sealing the submissions, the assistant visually reviewed all full photographs and enlarged human-box views before inference. Eighteen close edges were also examined in separate detail. The assistant screened the photographs independently of predictions. There was no second human annotation. The screen flagged noticeable surrounding margins, apparent contact or clipping at tips, and unclear fibres or detached fragments. Background in the corners of a tight rectangle around a rounded object is expected. A flag indicates uncertainty rather than a finding that an annotation is wrong.

| Photo-only review | Cases | Contained | Missed |
| --- | --- | --- | --- |
| No obvious issue | 42 | 42 | 0 |
| Possible excess background | 13 | 11 | 2 |
| Possible undercoverage | 3 | 3 | 0 |
| Uncertain edge or fragment | 6 | 6 | 0 |

Both missed rectangles were among the 13 possible excess-background cases. The 11 other boxes in this category passed. The three potential undercoverage cases also passed, illustrating why undersized references can make a containment test easier. The closest successful result was **9c49fcaf**, with 2 px of clearance on the left. In **3c2657e3**, a small pale flake sits below and left of the submitted rectangle and outside the predicted crop. Its relationship to the specimen is uncertain. The case remains a pass under the approved definition.

### Flag register

| No. | ID | Pre-score observation | Reason |
| --- | --- | --- | --- |
| 1 | c26e9dcf | possible excess background | Clear band under the lower rim, partly occupied by cast shadow. |
| 8 | 9535d03e | possible excess background | Visible margin on multiple sides, especially below the shadow. |
| 9 | 62c21c58 | possible excess background | Background on all four sides of a small bright specimen. |
| 12 | e1bccacd | possible excess background | Larger vertical margins above the top surface and below the underside. |
| 15 | 9e3684a4 | possible excess background | Substantial clearance on multiple sides, particularly below the lower tip. |
| 16 | f9dbca1e | possible excess background | Shadow extends below the thin specimen and into the lower margin. |
| 18 | 520c0a50 | uncertain edge or fragment | Fine pale fibre at left edge. Difficult to distinguish from the gray surround. |
| 19 | 1c862072 | possible excess background | Both pieces included with conspicuous lateral space, especially on the left. |
| 24 | 6fb72122 | uncertain edge or fragment | Pink upper rim nearly tangent to the box. No clear truncation at review scale. |
| 26 | 6cfebd3c | possible excess background | Lower boundary extends through a band of shadow below the dark lower surface. |
| 27 | da839922 | possible excess background | Space on both sides and beyond the lower tip, including the shadow. |
| 32 | 3c2657e3 | uncertain edge or fragment | Tiny separate pale flake outside the lower left corner. Origin uncertain. |
| 34 | 21ee39a7 | possible excess background | Horizontal clearance on the left and a shadow band on the right. |
| 36 | e89745e9 | possible excess background | Vertical clearance above and below the visible tissue, including deep lower shadow. |
| 44 | 5ee2671b | possible undercoverage | Red upper tip appears to reach or slightly cross the top edge. |
| 47 | 9c49fcaf | possible excess background | Both halves included, with excess lateral space and clearance below the lower piece. |
| 48 | 030ed5ae | possible undercoverage | Pale pointed upper tip appears to extend slightly above the top edge. |
| 49 | fab90211 | possible excess background | Noticeable clearance on several sides of the irregular pale hull. |
| 52 | de8605e7 | uncertain edge or fragment | Small pale fleck by the left edge. Unclear whether part of the seed. |
| 53 | 491595b0 | possible undercoverage | Upper ridge meets the top edge. A small amount of tissue may lie outside. |
| 59 | 93d9f607 | uncertain edge or fragment | Pale right contour nearly tangent to the edge. Fine fibres difficult to resolve. |
| 60 | 3512ffbe | uncertain edge or fragment | Very small folded tip close to the top edge, uncertain extent. |

## Integrity and reproducibility

- All 64 distinct source hashes, native dimensions, group assignments, class counts, confirmation records, reviewer fields, timestamps, coordinate bounds and revision chains were checked. There was exactly one saved record per specimen and no later revisions. Unsaved drawing attempts are not recorded.
- All specimens were from the frozen development validation partition, with eight per joint class. The 64 unique groups are disjoint from the prior 200 benchmark groups and the known challenge groups.
- The backup contains the 64 original annotation records plus approval and cohort files. A ZIP read-back and SHA-256 check matched all 66 files before and after evaluation. This local backup shares the source filesystem.
- The frozen CLI used the existing CUDA pipeline and pinned local weights. A separate calculation verified rectangle intersections, all four signed margins, area fractions, class aggregates and both acceptance checks against the official report. The same locked cohort and 64 fingerprints were used throughout. No post-score revisions or exclusions were made.
- The sealed references, blind notes and official score occupy separate files. No new production protocol was created. No thresholds, segmentation code, crop logic or references were modified. No production preprocessing, classifier training or confirmatory evaluation ran.

| Artifact | SHA-256 |
| --- | --- |
| Approved plan | `77c91df10c8f133187567b9c763618cff0feadbaf83919a6497dcc364ad84983` |
| Cohort | `1fad7e8f2f0ccf79a52f3c7ae7990a494ba0a622b1b5774b63873045678e7639` |
| Reference seal | `dc4fe2267a6d4cea43790e7652e3313dfcf1273835d308f50edf6ece674cb632` |
| Pre-inference flags | `9d77061cb4699dd6d3932882fa09459e9de6dff4dac667b8846177f5bb8ac5a1` |
| Official result | `ff1f1bb8631b6a9c032b5ed4d8a6f1bafea3fa96231953631e71fa994c3ae893` |
| Annotation ZIP | `a524ec6f9c378b63377d9a06c4a6a82ebbb09ad3223cc96acaa580c9b49044ab` |

Backup location is `no-upload/backups/independent_box_v1/completed-05f4a7cfe3e8f7ed/annotations.zip`. The private study directory contains the standalone gallery, pre-inference contact sheets, 64 paired overlay plots, two enlarged failure plots, per-image and per-class CSVs, flag register, arithmetic cross-check and report sources. Preserve the original failed result in any future work.

[Offline report and gallery](../outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/report.html) · [Per-image CSV](../outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/per-image.csv) · [Photo-only flag register](../outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/blind-flags.csv)
