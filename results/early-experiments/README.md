# Early development experiments

These aggregate results explain the choice of input views and segmentation method. Neural classifier comparisons are still pending. All scores are proportions unless the column is a count.

## Can acquisition cues predict the labels?

[Validation controls](controls.csv) cover two exploratory studies. Compare rows **within each study** because the split, estimator and feature extraction differ.

- On the original 3,031/757 training and validation split, logistic regression reached 72.66% exact eight-class accuracy with foreground color and 66.84% with patches outside the pilot mask. A visual check found specimen pixels in an outside patch. That score cannot isolate background signal. The mask flag alone reached 15.85%. All 48 mask failures remained in the denominator. Attribute scores decode the joint prediction.
- On the current 3,787/505 split, histogram gradient boosting with file format alone reached 28.12% exact accuracy. Adding EXIF orientation, dimensions and aspect ratio, then bytes per pixel raised it to 63.17%. Each target had its own estimator. The recorded accuracies have four decimal places and the original summary omitted macro-F1, shown as blank.

These findings motivate comparing full frames, padded crops and neutral-background images. The [design rationale](../../docs/evidence.md#why-this-model) explains why the study starts with DINOv3 ConvNeXt-Base and includes three other encoder families. The controls establish no neural model ranking.

## Which foreground method retained broken specimens?

[Segmentation results](segmentation.csv) give the 16 candidates from the targeted tuning summary and the independent verification comparison. The 80 tuning images informed selection. The 120 verification images served a separate check and the alternative methods there are descriptive. Overlap, recall, precision and boundary F1 are image means. The last four columns give catastrophic case count, contaminated image count, usable background count and minimum foreground containment in the original crop.

Individual fragment prompts retained more foreground in the worst tuning case than a joint prompt (91.88% versus 89.54%). Only two tuning cases tested disconnected fragments. The two approaches tied on verification. The team kept the frozen individual method.

**Both historical checks failed.** One original verification crop contained only 70.00% of its reference foreground. The revised crop includes the classical proposal and the refined mask, yet it contained only 62 of 64 independent reference boxes in full. Extra box margins may explain the two misses. Cropping cannot restore tissue excluded by the segmented view. See the [acceptance criteria and limitations](../../docs/evidence.md#independent-segmentation-verification) and [research authorization](../../configs/production/research_v2.json).
