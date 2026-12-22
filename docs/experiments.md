# Experiments and controls

[Methods](methodology.md) · [Design evidence](evidence.md) · [Manual execution](runbook.md)

## Reading the comparisons

All row numbers refer to the [scheduled fits](#scheduled-fits). The first 30 use seed 42. Rows 31–38 are conditional repeats on the same development partition. The 758-image confirmatory set is reserved for the separately authorized evaluation.

| Question | Matched rows | Interpretation |
|---|---|---|
| Does tighter framing help? | 1 vs 3 and 2 vs 4 | Cropping changes both background extent and apparent specimen size. |
| Does replacing background help? | 3 vs 5 and 4 vs 6 | The two views share crop coordinates. Masking also removes any tissue missed by the segmenter. |
| Does input resolution matter? | 1 vs 2, 3 vs 4, 5 vs 6 | Within each A0 view, increase the input side from 384 to 512. Repeat on A5 and A6 with 21 vs 23 and 22 vs 24. |
| How do backbone families compare? | 1/7/10/13, 3/8/11/14, 5/9/12/15 | Compare A0 at 384 within each view. Row 16 adds a segmented ConvNeXt V2 check at 512 against 9. |
| Does adding a single evidence stream help? | 17 vs each of 18, 19, 20 | Compare each addition with the same A1 baseline. |
| Does the full readout help? | 5 vs 22 and 6 vs 24 | A6 adds evidence and capacity. Compare 21 vs 22 and 23 vs 24 for similar capacity. |
| Does the view matter with A6? | 25, 26, 22 | Compare full frame, crop and segmented input at 384. A6 can still access foreground-derived evidence across views. |
| Does a background-relative descriptor help? | 26 vs 27 | Same cropped pixels. Only row 27 enables the relative descriptor. |
| What does each stream contribute within A6? | 22 vs each of 28, 29, 30 | Remove D, M or P separately. Removing a stream also changes capacity. |
| Are the selected results consistent across seeds? | 5 + 31–32, 21 + 33–34, 22 + 35–36, 9 + 37–38 | Report the results for seeds 42, 43 and 44 separately, then their mean and sample SD. |

## Readout definitions

D denotes signed local deviation, M denotes boundary and interior moments, C denotes context, and P denotes photometry. The [mathematical definitions](methodology.md#6-seedra-mathematical-contract) specify the 192-dimensional projection width $d$ and the global bypass $g$.

| Readout | Evidence and aggregation | Comparison question |
|---|---|---|
| A0 | Native pooled representation, default zero dropout, three linear binary heads | Does the readout add value beyond fine-tuning? |
| A1 | Four unweighted spatial averages of projected stages | Does multiscale context help? |
| A2 | A1 plus D | Do local signed residuals help? |
| A3 | A1 plus M | Do band-specific moments help? |
| A4 | A1 plus P | Does explicit color help? |
| A5 | D, M, C, P in the same order as A6 with concatenation | How does shared concatenation compare with task-conditioned aggregation? |
| A6 | D, M, C, P with task queries | Full model and matched removals |

A1–A5 use the same identity and validity convention, flatten $n$ ordered tokens and apply a linear bottleneck of width $\max(1,\operatorname{round}(4d/(n+1)))$, GELU, linear to $d$ and LayerNorm. All tasks share this summary and concatenate the projected global vector $g$. The A5 bottleneck approximately matches the four attention projection matrices. Exact parameter counts and compute can differ. A0 versus A6 compares complete readouts (6,150 versus 1,167,750 parameters). The projected control also differs in capacity (309,510). A5 (1,166,465) approximately matches A6 in capacity and uses the same evidence. The comparison changes both the aggregation operation and whether each task receives a separate summary. A2, A3 and A4 each augment A1 independently. They do not form nested steps toward A6. A6 removals measure conditional contributions and also change capacity. A cropped A6 pair varies only the background descriptor switch. Uncropped and cropped RGB can still carry background even with that switch off.


The optional combination of a global reference and signed mean cancels algebraically when the same weights define both operations. This is a null control. A6 uses local references and normalized LogSumExp.

## Scheduled fits

The [executable schedule](../configs/experiments/staged.yaml) and [shared settings](../configs/experiments/native.yaml) define the following rows. The study uses three equal-weight binary losses. Checkpoint selection maximizes eight-class validation macro-F1, then exact accuracy, then favors the earlier epoch. Compare the same views, seeds and settings across models. A single-seed ranking is a screen. Record the selection rationale before committing to repeats.

| Stage | Core full runs | Conditional full runs | Other workload |
|---|---:|---:|---|
| 1. Representation | 6 | 0 | Seed 42 |
| 2. Backbones | 10 | 0 | Seed 42 |
| 3. Evidence | 14 | 0 | Seed 42 |
| 4. Optional search | 0 | 0 | Up to eight five-epoch trials and four GPU-hours per selected model |
| 5. Additional seeds | 0 | 8 | Two per selected arm |
| 6. Final evaluation | 0 | 0 | Separately authorized inference only |
| **Total** | **30** | **8** | **38 maximum full fits in this matrix** |

The [selectable menu](../configs/experiments/available.yaml) exposes all 16 backbone presets and seven DINOv3 A0–A6 rows. Eleven of 23 identities overlap the staged matrix. The remaining 12 alternatives are outside the budget. There are 50 distinct identities across both files. Do not execute both suites wholesale. The 604,800-second limit applies per matrix invocation.

Optional aggregation, photometry and A0 output-formulation controls have no separate rows in the original 38. They remain available by explicit substitution. Optional temperature reports and comparisons add zero training runs. Any full refit after search needs an explicit row allocation. Seed confirmation must repeat the selected configuration unchanged.

| Run | Stage | Encoder | Readout | Input | Pixels | Seed | Additional override |
|---:|---|---|---|---|---:|---:|---|
| 1 | representation | convnext_dino | A0 | uncropped | 384 | 42 | — |
| 2 | representation | convnext_dino | A0 | uncropped | 512 | 42 | — |
| 3 | representation | convnext_dino | A0 | cropped | 384 | 42 | — |
| 4 | representation | convnext_dino | A0 | cropped | 512 | 42 | — |
| 5 | representation | convnext_dino | A0 | segmented | 384 | 42 | — |
| 6 | representation | convnext_dino | A0 | segmented | 512 | 42 | — |
| 7 | backbones | convnext_v2 | A0 | uncropped | 384 | 42 | — |
| 8 | backbones | convnext_v2 | A0 | cropped | 384 | 42 | — |
| 9 | backbones | convnext_v2 | A0 | segmented | 384 | 42 | — |
| 10 | backbones | swinv2_base | A0 | uncropped | 384 | 42 | — |
| 11 | backbones | swinv2_base | A0 | cropped | 384 | 42 | — |
| 12 | backbones | swinv2_base | A0 | segmented | 384 | 42 | — |
| 13 | backbones | maxvit_base | A0 | uncropped | 384 | 42 | — |
| 14 | backbones | maxvit_base | A0 | cropped | 384 | 42 | — |
| 15 | backbones | maxvit_base | A0 | segmented | 384 | 42 | — |
| 16 | backbones | convnext_v2 | A0 | segmented | 512 | 42 | — |
| 17 | evidence | convnext_dino | A1 | segmented | 384 | 42 | — |
| 18 | evidence | convnext_dino | A2 | segmented | 384 | 42 | — |
| 19 | evidence | convnext_dino | A3 | segmented | 384 | 42 | — |
| 20 | evidence | convnext_dino | A4 | segmented | 384 | 42 | — |
| 21 | evidence | convnext_dino | A5 | segmented | 384 | 42 | — |
| 22 | evidence | convnext_dino | A6 | segmented | 384 | 42 | — |
| 23 | evidence | convnext_dino | A5 | segmented | 512 | 42 | — |
| 24 | evidence | convnext_dino | A6 | segmented | 512 | 42 | — |
| 25 | evidence | convnext_dino | A6 | uncropped | 384 | 42 | — |
| 26 | evidence | convnext_dino | A6 | cropped | 384 | 42 | — |
| 27 | evidence | convnext_dino | A6 | cropped | 384 | 42 | data.background_descriptors=true |
| 28 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[D] |
| 29 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[M] |
| 30 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[P] |
| 31 | confirmation | convnext_dino | A0 | segmented | 384 | 43 | — |
| 32 | confirmation | convnext_dino | A0 | segmented | 384 | 44 | — |
| 33 | confirmation | convnext_dino | A5 | segmented | 384 | 43 | — |
| 34 | confirmation | convnext_dino | A5 | segmented | 384 | 44 | — |
| 35 | confirmation | convnext_dino | A6 | segmented | 384 | 43 | — |
| 36 | confirmation | convnext_dino | A6 | segmented | 384 | 44 | — |
| 37 | confirmation | convnext_v2 | A0 | segmented | 384 | 43 | — |
| 38 | confirmation | convnext_v2 | A0 | segmented | 384 | 44 | — |

## Encoder references

Four encoders have scheduled fits. The remaining presets support separately scoped studies. The table records the checkpoint revisions and license tags in the project inventory. Verify upstream terms before use. The supported sizes reflect the registry, while the matrix determines which sizes are tested.

| Preset | Pinned checkpoint and upstream model card | Weight license | Supported square sizes | RGB normalization |
|---|---|---|---|---|
| [`resnet50`](../configs/models/resnet50.yaml) | [`resnet50.a1_in1k`](https://huggingface.co/timm/resnet50.a1_in1k/tree/767268603ca0cb0bfe326fa87277f19c419566ef) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| [`dinov3_vit_base`](../configs/models/dinov3_vit_base.yaml) | [`vit_base_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da) | dinov3-license | 224, 256, 384, 512 | ImageNet |
| [`swinv2_tiny`](../configs/models/swinv2_tiny.yaml) | [`swinv2_tiny_window8_256.ms_in1k`](https://huggingface.co/timm/swinv2_tiny_window8_256.ms_in1k/tree/9fc48f948b7a735e67e0a06a9fd5a57d9f5b26e2) | mit | 256, 512 | ImageNet |
| [`convnext_dino`](../configs/models/convnext_dino.yaml) | [`convnext_base.dinov3_lvd1689m`](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m/tree/8e953102486d832f58e073cb4080f04001bb71ca) | dinov3-license | 224, 384, 512 | ImageNet |
| [`convnext_v2`](../configs/models/convnext_v2.yaml) | [`convnextv2_base.fcmae_ft_in22k_in1k_384`](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384/tree/bea9dc139d5981aff6ce4d6d9690086e45ad8b56) | cc-by-nc-4.0 | 224, 384, 512 | ImageNet |
| [`swinv2_base`](../configs/models/swinv2_base.yaml) | [`swinv2_base_window12to24_192to384.ms_in22k_ft_in1k`](https://huggingface.co/timm/swinv2_base_window12to24_192to384.ms_in22k_ft_in1k/tree/d03ed83269d552cabb3205adcfb1234907c77fa9) | mit | 384 | ImageNet |
| [`maxvit_base`](../configs/models/maxvit_base.yaml) | [`maxvit_base_tf_384.in21k_ft_in1k`](https://huggingface.co/timm/maxvit_base_tf_384.in21k_ft_in1k/tree/bcf319b3225471c388bc680440f9fd45db74586d) | apache-2.0 | 384, 512 | half-range |
| [`resnet18`](../configs/models/resnet18.yaml) | [`resnet18.a1_in1k`](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| [`mobilenetv2_100`](../configs/models/mobilenetv2_100.yaml) | [`mobilenetv2_100.ra_in1k`](https://huggingface.co/timm/mobilenetv2_100.ra_in1k/tree/5afa12513b048c79b9147a5d210e9bdc50035481) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| [`mobilenetv3_large_100`](../configs/models/mobilenetv3_large_100.yaml) | [`mobilenetv3_large_100.ra_in1k`](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k/tree/96f46a1c52932f27492dff66c72378eb99b443a7) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| [`tf_efficientnetv2_s`](../configs/models/tf_efficientnetv2_s.yaml) | [`tf_efficientnetv2_s.in21k_ft_in1k`](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k/tree/ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e) | apache-2.0 | 224, 300, 384, 512 | half-range |
| [`convnext_tiny`](../configs/models/convnext_tiny.yaml) | [`convnext_tiny.in12k_ft_in1k`](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/tree/aa096f03029c7f0ec052013f64c819b34f8ad790) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| [`deit_small_patch16_224`](../configs/models/deit_small_patch16_224.yaml) | [`deit_small_patch16_224.fb_in1k`](https://huggingface.co/timm/deit_small_patch16_224.fb_in1k/tree/91327a9c99f98fe6b524cd4d397b7226b80e1365) | apache-2.0 | 224, 384, 512 | ImageNet |
| [`swin_tiny_patch4_window7_224`](../configs/models/swin_tiny_patch4_window7_224.yaml) | [`swin_tiny_patch4_window7_224.ms_in1k`](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k/tree/4cc3a7275b50b53a7bec45f32c236ebe64227cff) | mit | 224, 384, 512 | ImageNet |
| [`mobilevit_s`](../configs/models/mobilevit_s.yaml) | [`mobilevit_s.cvnets_in1k`](https://huggingface.co/timm/mobilevit_s.cvnets_in1k/tree/b531fe564ef88515b1aa1743ad4c40452b9f80ee) | cvnets-license | 224, 256, 384, 512 | unit RGB |
| [`maxvit_tiny_tf_224`](../configs/models/maxvit_tiny_tf_224.yaml) | [`maxvit_tiny_tf_224.in1k`](https://huggingface.co/timm/maxvit_tiny_tf_224.in1k/tree/041f2cce4d74c7539d63aa9fb85786e78072d487) | apache-2.0 | 224, 384, 512 | ImageNet |
