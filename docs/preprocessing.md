# Native preprocessing methodology

[Current authorization and manual commands](production.md) · [Original research workflow](research_runbook.md)

The locked method `fragment_individual` failed the [independent verification](segmentation_verification.md) on minimum crop containment. The [independent box study](independent_box_validation.md) also failed. On 15 December 2026 the owner separately authorized use of the revised crop for classification research under `research_v1`. The [research_v2 record](../configs/production/research_v2.json) binds the same evidence and geometry to the revised split. All 80 tuning references and 120 verification references have been archived with their histories.

## Human decision and sample identity

Reviewers work on the oriented source and can compare blinded candidates, reject them, edit outlines or start with an empty mask. Include broken edges, surface defects and attached tissue. Exclude the frame, cast shadow and unrelated structures. Reference masks are explicitly accepted, tied to the source hash and stored separately from machine predictions. An unresolved case stays in its designated cohort.

Score the five original methods and every configured additional candidate on the 80 tuning cases. Selection uses the [eight acceptance gates and loss-aware ranking](segmentation_targeted.md#acceptance-and-selection). Only a locked choice can be scored on the 120 verification cases. Reports include per-case and aggregate IoU, Dice, foreground recall, boundary F1, catastrophic failures, contaminating pixels and tiles, foreground contamination and background coverage. Galleries show source, reference, candidate and sampled background for the lowest IoU, lowest recall, lowest boundary F1, highest contaminated tile count and highest IoU for each method. Read the measured value in the accompanying JSON when ties occur. The original screen stopped production on failure. The subsequent research authorization applies only to the versioned pipeline below and leaves that decision unchanged. The locked screen and boundary tolerance are documented in the [segmentation protocol](segmentation.md).

The audited manifest covers 5,190 source entries. The existing frozen mapping selects all 5,050 eligible IDs, with 3,787 train, 505 validation and 758 confirmatory. The writer validates the split fingerprint and complete membership. Its only path to confirmatory pixels is automated processing after protocol freeze. No confirmatory annotations, choice of parameters, galleries or training draws enter this workflow.

## On-disk contract

All paths below are relative to `data/preprocessed/`. `native_union_v1` identifies the authorized geometry. The mask-only `native_v1` namespace remains separate. An incompatible preprocessing change requires a new version. The old files are described under *Retiring the previous cache*.

| Path | Contents and coordinates |
|---|---|
| `uncropped/native_union_v1/<id>.png` | Entire native, oriented, color-managed image |
| `cropped/native_union_v1/<id>.png` | Rectangle enclosing the validated localization proposal and final segmentation together, expanded by 10% of its longest bounding-box side on each edge and clamped to the photo |
| `segmented/native_union_v1/<id>.png` | Same rectangle and pixels as cropped, with all exterior pixels set to RGB (128,128,128) |
| `masks/native_union_v1/<id>/support.png` | Native full-frame 1-bit foreground |
| `masks/native_union_v1/<id>/background.png` | Native full-frame 1-bit conservative background, spatially separate from foreground |
| `masks/native_union_v1/<id>/regions.png` | 8-bit native categorical map, with exterior 0, boundary 1 and interior 2 |
| `records/native_union_v1/` | Authorization, protocol, one record per ID, complete index and separate verification receipt |

The decoder uses file contents, corrects EXIF orientation, handles HEIF through pillow-heif and uses the first audited frame of multiframe images. Embedded ICC profiles are converted to sRGB with LittleCMS. For supported SDR NCLX encodings, the decoder applies the transfer and primary conversion after libheif decodes RGB. An unspecified primary or transfer is recorded. Untagged input is recorded as assumed sRGB. Unsupported color encodings raise an error with their metadata. Each output RGB PNG declares sRGB. Losslessness is relative to the oriented, decoded, color-managed 8-bit RGB raster. The source bytes remain authoritative for sensor precision, gamut and acquisition metadata. There is no permanent resize, sharpening, denoising or JPEG encoding. [Color conversion equations](https://www.w3.org/TR/css-color-4/#color-conversion-code)

The approved crop uses the Boolean union of the validated classical primary proposal and the final segmentation on the comparison grid. Project this union by nearest neighbor to the native raster and expand its box by the ceiling of 10% of the longer side on each edge. If either input is unavailable, retain the full frame. The union affects coordinates only. The segmented image still suppresses any tissue missing from the final foreground mask. Only foreground pixels within each piece enter its distance transform band assignment. The boundary extends to 25% of each piece’s peak distance, so different-sized pieces can have distinct interiors. Gaps and holes remain exterior. Color moments pool all foreground pixels. Shape fill uses summed outer contour areas less hole areas divided by the common tight box area. Compactness uses the summed boundary lengths, including holes, in the denominator of 4πA/P². The resulting descriptor still has six entries.

Production uses the locked automatic algorithm and its original comparison coordinates. The common grid has a maximum long side of 1,024 pixels. Sobel internally uses 512. Nearest-neighbor projection restores the predicted support to the native grid. The crop preserves exact color samples at each included pixel, including surface spots. The mask can still miss sub-grid features. The independent boundary and recall measures quantify this limitation. Human corrections are references for scoring. They never replace automatic masks in classification examples.

The region map divides foreground at one quarter of the maximum inner distance to the exterior. Native foreground photometry consists of the means and population standard deviations of scaled Lab and HSV saturation. Relative photometry subtracts the means over the conservative background, with at least 1% native-image coverage. Descriptors describe the source specimen and remain constant under the permitted geometry. Per-sample metadata records native size, exclusive-end crop coordinates, profile policy, failure reason, descriptor validity, raw SHA-256, protocol digest and six PNG digests.

**Mask failure policy.** Keep the ID, labels and partition. Uncropped and cropped both contain the full decoded photo. Segmented is a full-size uniform neutral image, with empty region and background supports and invalid photometry. The segmented classifier therefore receives no specimen evidence on those failures. Predictions on them still count in classification metrics. This avoids reintroducing the acquisition background on the hardest cases. A nonempty false-positive mask requires the human benchmark to detect it.

## Training-time transforms

Training reads the chosen native PNG directly. It applies independent 0.5 horizontal and vertical flips and samples rotation uniformly in ±15°. The rotated extent fits inside the output, including corner specimens. Optional shrinking and translation fit within the remaining canvas. The frozen suite sets both to zero. RGB downsampling uses the registered antialiased bicubic filter, supports use area averaging, and rotation uses bicubic RGB and bilinear soft supports. All planes share geometry. The square output uses neutral 128 for image padding and zero support in padding. Validation uses deterministic centered letterboxing. No photometric adjustment, grayscale conversion, random erasing, MixUp or CutMix is applied in the study matrix.

The study uses 384 and 512. ConvNeXt-DINO and ConvNeXt V2 also support 224. The 38-run reference uses Swin V2 Base and MaxViT Base at 384. ImageNet normalization applies to both ConvNeXts and Swin V2. MaxViT Base uses mean and standard deviation 0.5 for every channel. The indexed cache is shared across these resolutions. Relative color inputs and their validity bit are zeroed unless `data.background_descriptors=true`. Configuration validation forbids background descriptors with segmented images. The cropped relative-color arm intentionally reads full-image conservative background statistics.

## Storage and retiring the previous cache

The frozen manifest contains 51,765,781,722 native pixels. Uncompressed RGB equivalents are 144.63 GiB for the uncropped view, 262.75 GiB for all images and masks at a mean crop area of 20% of source pixels, and 494.16 GiB if all crops span the full source. The latter two include two packed binary masks and one byte-per-pixel region map. PNG compresses neutral areas and masks strongly. Real photographic texture, filesystem overhead, failed crops, model weights and checkpoints determine required free space. The measured storage sample is the operator's first opportunity to estimate actual capacity. As a separate checkpoint planning example, 88 million FP32 parameters require about 1.31 GiB per run for best weights plus last weights and both AdamW moments. Reserve additional space for temporary checkpoint writes, pretrained weights, reports and differences in model size.

The previous pipeline stored development-only 512-pixel masters and photometry sidecars under `data/preprocessed/gradient_b_srgb_master512_v1/` (about 13 GiB on disk). The native pipeline removes that reader and writer and computes supports and descriptors together. Historical preview thumbnails, masks awaiting review, reviewer drafts and references are distinct research artifacts. Preserve them. The old cache remains intact.

For optional retirement after the native verifier succeeds, archive just the obsolete directory to another mounted volume with sufficient space, verify the archive against its source and remove that single directory interactively. The following manual sequence never traverses a wildcard for removal.

```bash
old=gradient_b_srgb_master512_v1
read -r -p 'Existing external backup directory: ' backup_dir
test -d "$backup_dir" && test ! -e "$backup_dir/$old.tar" &&
  tar -C data/preprocessed -cf "$backup_dir/$old.tar" "$old" &&
  tar -C data/preprocessed -df "$backup_dir/$old.tar" &&
  rm -rI -- "data/preprocessed/$old"
```
