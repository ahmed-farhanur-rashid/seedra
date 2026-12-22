# Evidence and design choices

[Methods](methodology.md) · [Experiments](experiments.md) · [Research authorization](../configs/production/research_v2.json)

The central question is whether the seed itself carries enough visual information to predict all three recorded labels. Two observations shaped the design. Acquisition metadata alone predicted much of the joint label, and a foreground mask could remove part of a broken seed. The study therefore compares the same photographs across three views and keeps all failures in the denominator.

## What the data can support

The collection contains 5,190 photographs. In 70 pairs, the files were byte-identical but the two records carried different crop labels. Keeping one would require choosing a label without supporting evidence. Quarantine removed 140 records and retained 5,050. All 648 eligible near-similarity edges remain inside partitions. The [allocation table](methodology.md#2-frozen-classification-split) gives the image and group counts for every class.

The 75/10/15 allocation keeps three quarters of the photographs available for fitting while reserving more images for final evaluation than for development selection. The smallest joint class has just 19 validation images and 28 confirmatory images. One additional correct prediction changes its validation recall by 5.26 percentage points. Small rank differences warrant caution. The confirmatory set includes a 66-image similarity group, so the analysis reports uncertainty by resampling whole groups alongside a prespecified sensitivity analysis. Similarity alone cannot establish common lot, session or specimen identity.

The collection record still needs confirmation of the source documents behind each label, crop names, visible defect criteria, review procedure, and whether supplier, lot, collection wave and camera session can be linked to images. Until then, interpret predictions within this collection. The images alone cannot demonstrate certification, germination or cross-site performance.

## Acquisition cues

An exploratory histogram gradient boosting classifier used the 3,787 training records and evaluated the 505 validation records. The probe used no image pixels directly. The source manifest supplied file type, EXIF orientation, dimensions, aspect ratio and bytes per pixel. Each row adds features to the preceding probe. The validation majority share was 77/505, or 15.25%.

| Available information | Exact eight-class accuracy |
|---|---:|
| File type | 28.12% |
| Add EXIF orientation | 37.43% |
| Add width, height and aspect ratio | 52.28% |
| Add bytes per pixel | 63.17% |

The probe used scikit-learn’s HistGradientBoostingClassifier with 100 maximum iterations and random state 0. File size also reflects scene content. These measurements show association with how images were collected. They cannot tell us how much a trained image classifier will rely on those cues.

The full-frame comparison retains the scene. A tighter crop increases the fraction occupied by the seed. The segmented comparison keeps that crop fixed while replacing pixels outside the predicted mask with neutral gray. Capture-specific color and sharpness may persist in every view. Examine the planned training-only logistic controls on validation, then report model errors by format and geometry with subgroup sizes. The binary mask-validity control measures whether mask failure predicts labels. It contains no outline information.

## Why 384 and 512 pixels

In the exploratory development cohort, 3,578 images had a usable pilot mask. Scaling the longer side of each full photograph to the indicated size gave the following estimated shorter side of the seed bounding box. These are geometric projections from the early masks.

| Square input | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|
| 224 | 22.8 px | 40.2 px | 126.0 px |
| 384 | 39.0 px | 69.0 px | 216.0 px |
| 512 | 52.1 px | 91.9 px | 288.0 px |

At 224, a small surface defect may occupy very few pixels. Testing 384 and 512 allocates the available training budget to two higher-detail settings. A 512 input has about 78% more pixels than a 384 input. The comparison will measure whether any accuracy gain warrants the extra computation. The study cannot estimate a performance difference against 224. Native lossless images allow both tested sizes to use the same source raster.

## Foreground and crop selection

### Why refine fragments separately

The team reviewed 80 tuning photographs, ten per joint class. A single connected component can omit a second piece of a broken seed. Breakage is itself relevant to visible condition. Small SAM refinements retained more damaged tissue on average than Large in the first comparison, while Large recovered a difficult case. The selected pipeline prompts each plausible fragment separately and uses Large when a Small refinement fails its checks.

| Selected tuning comparisons, same 80 images | IoU | Recall | Boundary F1 | Catastrophic cases |
|---|---:|---:|---:|---:|
| Sobel | 0.4319 | 0.5499 | 0.0361 | 36 |
| GrabCut | 0.4685 | 0.9499 | 0.2506 | 39 |
| Adaptive CIELAB | 0.9155 | 0.9362 | 0.7933 | 2 |
| SAM 2.1 point grid | 0.7811 | 0.7824 | 0.7537 | 16 |
| Localized Large with fallback | 0.9325 | 0.9545 | 0.8514 | 1 |
| Localized Small with fallback | 0.9576 | 0.9734 | 0.9043 | 2 |
| Small with Large rescue | 0.9661 | 0.9823 | 0.9104 | 1 |
| Joint fragment prompt | 0.9771 | 0.9935 | 0.9152 | 0 |
| Individual fragment prompts | 0.9776 | 0.9941 | 0.9166 | 0 |

All three fragment-aware approaches retained every reference pixel inside the tuning crops. The individual approach had the highest minimum foreground recall, 0.9188 compared with 0.8954 for joint prompting and 0.9004 for classical fragment retention. Only two photographs exercised the disconnected-fragment logic. Compared with Small plus fallback, IoU improved on three images and tied on 77. Sixty-four references exactly matched one of the original proposals. These results support a design choice with limited evidence about other kinds of breakage.

### Independent segmentation verification

The team froze the method before scoring 120 other development images, 15 per joint class. Sixteen references were assigned to independent tracing and 104 to blinded candidate-assisted review. Mean IoU was 0.9456 and 0.9808 respectively. Differences in case mix and annotation assistance both remain plausible. Each case had one reviewer.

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

**Overall decision — FAIL.** One incomplete crop failed the per-image minimum despite mean containment of 99.7327%. The mean IoU interval was 0.9689–0.9829 and the recall interval was 0.9859–0.9966, based on 10,000 whole-group bootstrap draws stratified by class and assigned review protocol.

IoU divides the intersection by the union. Dice divides twice the intersection by the sum of the two mask areas. Recall divides the intersection by reference area. Boundary F1 uses symmetric two-pixel matching of boundaries from 3 × 3 erosion on the comparison grid. A catastrophe means IoU below 0.25 or recall below 0.50. Empty masks receive zero overlap. Any sampled background tile touching reference tissue counts as contamination. At least one conservative tile establishes availability for this check. Relative color features have an additional minimum area requirement.

### Why crop geometry and foreground differ

The revised crop encloses the union of the classical proposal and the final mask, with 10% padding. In the original failed case, native containment rose from 69.9974% to 100% while mask recall stayed at 57.6210%. Cropping recovered both pieces in the RGB image. The segmented image still hid the tissue outside its mask.

Across the 200 previously examined cases, minimum revised native containment was 97.9290%. Mean crop area on the 120 verification photographs increased from 10.6811% to 11.0453% of the original photograph. This retrospective check used cases that informed the revision.

### Independent crop verification

A further 64 development photographs came from disjoint groups, eight per class. The reviewer drew one rectangle covering all visible pieces before the automated crops were generated. The protocol required full box containment on every image and zero localization fallbacks.

**Overall decision — FAIL.** The crop contained 62/64 boxes with zero fallbacks. The missed strips were 19 and 6 pixels tall. Both boxes had been flagged for possible excess margin before prediction. The strips appeared to contain background, but rectangles cannot establish exact tissue retention. All original references were scored unchanged.

The team authorized classification experiments under the versioned research protocol while retaining both failed decisions. The crop and segmentation comparison can reveal the net effect of masking. It cannot separate tissue loss from background removal on its own. Report fallback frequencies by development class and performance on failed masks alongside all-image results.

## Why this model

| Design choice | Rationale and limitation |
|---|---|
| DINOv3 ConvNeXt-Base | Four feature scales provide shallow spatial detail and deep context in one pass. The native pooled representation also reaches each task head directly. Model superiority remains an empirical question. |
| Signed local evidence | A small dark spot or exposed light tissue may be diluted by global averaging. Pooling both signs of local feature differences preserves sensitivity to each direction. A learned response has no verified defect subtype. |
| Boundary and interior statistics | Broken contours and surface variation can affect different regions. Separate statistics preserve this distinction, subject to mask error. |
| Native color evidence | Measured foreground color may retain information lost in resizing. A matched cropped comparison tests the effect of adding background-relative color, which can also carry acquisition cues. |
| Three learned queries | Source, crop and condition can draw on different evidence. A5 uses the same evidence at similar capacity with a shared summary. This tests the combined readout design. |
| Three binary outputs | The labels have a known three-attribute structure. Separate heads support per-attribute error analysis and produce an eight-state distribution through multiplication. This assumes conditional independence given the image. |
| Backbone comparisons | ConvNeXt V2, Swin V2 and MaxViT add a second convolutional system, a hierarchical transformer and a convolution–attention hybrid. Their pretraining also differs. |
| Fixed-class macro-F1 and exact accuracy | Macro-F1 gives rare combinations equal weight. Exact accuracy requires all three attributes to be correct on the same image. Report both with class support. |

The [experiment guide](experiments.md) links each claim to the runs that can test it. No neural accuracy, calibration improvement or architecture ranking has been established yet.
