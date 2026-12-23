# Experiments and controls

[Methods](methodology.md) · [Design evidence](evidence.md) · [Manual execution](runbook.md)

## Reading the comparisons

All row numbers refer to the [scheduled fits](#scheduled-fits). All 39 rows use seed 42, input resolution 512 × 512, `background_descriptors=false`, the full 3,787 training images and the same 505 validation images. There are no conditional repeats or additional training seeds in the active schedule. The 758-image confirmatory set is reserved for separately authorized evaluation.

| Question | Matched rows | Interpretation |
|---|---|---|
| Does tighter framing help (A0)? | 1 vs 2 | Cropping changes both background extent and apparent specimen size. |
| Does replacing background help (A0)? | 2 vs 3 | The two views share crop coordinates. Masking also removes any tissue missed by the segmenter. |
| How do backbone families compare? | 1/4/7/10, 2/5/8/11, 3/6/9/12 | Compare A0 at 512 within each view. DINOv3 ViT-Base/16 (`dinov3_vit_base`) is the transformer comparator; Swin V2-Base is registered for 384 only and stays outside this study. |
| Does adding a single evidence stream help? | 13 vs 16, 13 vs 19, 13 vs 22 (and 14 vs 17/20/23; 15 vs 18/21/24) | Compare A1 with A2, A3 and A4 separately within each view. |
| Does task-conditioned fusion help? | 25 vs 28, 26 vs 29, 27 vs 30 | Compare A5 and A6 within each view to test fusion at similar capacity. |
| Does the full readout improve over A0? | 1 vs 28, 2 vs 29, 3 vs 30 | A0 and A6 differ in both capacity and available inputs. |
| What does each stream contribute within A6? | 28 vs 31/34/37, 29 vs 32/35/38, 30 vs 33/36/39 | Compare intact A6 with each single-stream removal (D, M or P) independently within each view. Removing a stream also changes capacity. |

Note that unsegmented A6 (uncropped and cropped views) is **not** RGB-only: it still uses mask-derived evidence streams. The earlier cropped A6 background-relative color comparison (`background_descriptors=true`) remains supported as an unscheduled capability and is excluded from the symmetric 39-row grid because the segmented view disallows background descriptors. No standalone relative-color fit is authorized.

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
| A6 | D, M, C, P with task queries | Full model and matched single-stream removals |

A1–A5 use the same identity and validity convention, flatten $n$ ordered tokens and apply a linear bottleneck of width $\max(1,\operatorname{round}(4d/(n+1)))$, GELU, linear to $d$ and LayerNorm. All tasks share this summary and concatenate the projected global vector $g$. The A5 bottleneck approximately matches the four attention projection matrices. Exact parameter counts and compute can differ. A0 versus A6 compares complete readouts (6,150 versus 1,167,750 parameters). The projected control also differs in capacity (309,510). A5 (1,166,465) approximately matches A6 in capacity and uses the same evidence. The comparison changes both the aggregation operation and whether each task receives a separate summary. A2, A3 and A4 each augment A1 independently. They do not form nested steps toward A6. A6 removals keep `variant=A6` with a single entry in `model.remove`, measure conditional contributions and also change capacity. Uncropped and cropped RGB can still carry background even with `background_descriptors=false`.


The optional combination of a global reference and signed mean cancels algebraically when the same weights define both operations. This is a null control. A6 uses local references and normalized LogSumExp.

## Scheduled fits

The [executable schedule](../configs/experiments.yaml) and [shared settings](../configs/study.yaml) define the following 39 distinct rows. The study uses the unweighted mean of three ordinary two-class cross-entropy losses. Checkpoint selection maximizes eight-class validation macro-F1, then exact accuracy, retaining the earlier epoch on exact ties. Report the 90% joint accuracy goal separately (all three attributes must be correct on the same image). Single-seed results are screens; do not imply training-seed stability or claim superiority across views, encoders or readouts without further evidence.

| Stage | Core full runs | Conditional full runs | Other workload |
|---|---:|---:|---|
| `baseline` | 3 | 0 | Seed 42, 512 px |
| `backbones` | 9 | 0 | Seed 42, 512 px |
| `evidence` | 15 | 0 | Seed 42, 512 px |
| `proposed` | 3 | 0 | Seed 42, 512 px |
| `removals` | 9 | 0 | Seed 42, 512 px |
| Optional search | 0 | 0 | Unscheduled |
| Final evaluation | 0 | 0 | Separately authorized inference only |
| **Total** | **39** | **0** | **39 distinct fits (13 per view)** |

By encoder: 30 `convnext_dino` fits and 3 each for `convnext_v2`, `dinov3_vit_base` and `maxvit_base`. By readout: 12 A0, 15 A1–A5 (3 each), 3 intact A6 and 9 single-stream A6 removals (3 each for D, M and P).

The [selectable menu](../configs/experiments.yaml) exposes all 16 encoders and seven DINOv3 A0–A6 rows. Eleven of 23 identities overlap the staged matrix (via aliases pointing to 512 px staged rows). The remaining 12 alternatives — including `swinv2_base` at 384 px — are outside the study budget. There are 51 distinct identities across both menus. Do not execute both suites wholesale. The 604,800-second limit applies per matrix invocation.

Optional aggregation, photometry, background-relative color and A0 output-formulation controls have no scheduled rows. They remain available as unscheduled options. Optional temperature reports and comparisons add zero training runs. Any multi-seed confirmation or post-search refit requires an explicit schedule update.

| Run | Stage | Label | Encoder | Variant | View | Remove |
|---:|---|---|---|---|---|---|
| 01 | baseline | convnext_dino-A0-uncropped-512 | convnext_dino | A0 | uncropped | — |
| 02 | baseline | convnext_dino-A0-cropped-512 | convnext_dino | A0 | cropped | — |
| 03 | baseline | convnext_dino-A0-segmented-512 | convnext_dino | A0 | segmented | — |
| 04 | backbones | convnext_v2-A0-uncropped-512 | convnext_v2 | A0 | uncropped | — |
| 05 | backbones | convnext_v2-A0-cropped-512 | convnext_v2 | A0 | cropped | — |
| 06 | backbones | convnext_v2-A0-segmented-512 | convnext_v2 | A0 | segmented | — |
| 07 | backbones | dinov3_vit_base-A0-uncropped-512 | dinov3_vit_base | A0 | uncropped | — |
| 08 | backbones | dinov3_vit_base-A0-cropped-512 | dinov3_vit_base | A0 | cropped | — |
| 09 | backbones | dinov3_vit_base-A0-segmented-512 | dinov3_vit_base | A0 | segmented | — |
| 10 | backbones | maxvit_base-A0-uncropped-512 | maxvit_base | A0 | uncropped | — |
| 11 | backbones | maxvit_base-A0-cropped-512 | maxvit_base | A0 | cropped | — |
| 12 | backbones | maxvit_base-A0-segmented-512 | maxvit_base | A0 | segmented | — |
| 13 | evidence | convnext_dino-A1-uncropped-512 | convnext_dino | A1 | uncropped | — |
| 14 | evidence | convnext_dino-A1-cropped-512 | convnext_dino | A1 | cropped | — |
| 15 | evidence | convnext_dino-A1-segmented-512 | convnext_dino | A1 | segmented | — |
| 16 | evidence | convnext_dino-A2-uncropped-512 | convnext_dino | A2 | uncropped | — |
| 17 | evidence | convnext_dino-A2-cropped-512 | convnext_dino | A2 | cropped | — |
| 18 | evidence | convnext_dino-A2-segmented-512 | convnext_dino | A2 | segmented | — |
| 19 | evidence | convnext_dino-A3-uncropped-512 | convnext_dino | A3 | uncropped | — |
| 20 | evidence | convnext_dino-A3-cropped-512 | convnext_dino | A3 | cropped | — |
| 21 | evidence | convnext_dino-A3-segmented-512 | convnext_dino | A3 | segmented | — |
| 22 | evidence | convnext_dino-A4-uncropped-512 | convnext_dino | A4 | uncropped | — |
| 23 | evidence | convnext_dino-A4-cropped-512 | convnext_dino | A4 | cropped | — |
| 24 | evidence | convnext_dino-A4-segmented-512 | convnext_dino | A4 | segmented | — |
| 25 | evidence | convnext_dino-A5-uncropped-512 | convnext_dino | A5 | uncropped | — |
| 26 | evidence | convnext_dino-A5-cropped-512 | convnext_dino | A5 | cropped | — |
| 27 | evidence | convnext_dino-A5-segmented-512 | convnext_dino | A5 | segmented | — |
| 28 | proposed | convnext_dino-A6-uncropped-512 | convnext_dino | A6 | uncropped | — |
| 29 | proposed | convnext_dino-A6-cropped-512 | convnext_dino | A6 | cropped | — |
| 30 | proposed | convnext_dino-A6-segmented-512 | convnext_dino | A6 | segmented | — |
| 31 | removals | convnext_dino-A6-uncropped-512-minus-d | convnext_dino | A6 | uncropped | D |
| 32 | removals | convnext_dino-A6-cropped-512-minus-d | convnext_dino | A6 | cropped | D |
| 33 | removals | convnext_dino-A6-segmented-512-minus-d | convnext_dino | A6 | segmented | D |
| 34 | removals | convnext_dino-A6-uncropped-512-minus-m | convnext_dino | A6 | uncropped | M |
| 35 | removals | convnext_dino-A6-cropped-512-minus-m | convnext_dino | A6 | cropped | M |
| 36 | removals | convnext_dino-A6-segmented-512-minus-m | convnext_dino | A6 | segmented | M |
| 37 | removals | convnext_dino-A6-uncropped-512-minus-p | convnext_dino | A6 | uncropped | P |
| 38 | removals | convnext_dino-A6-cropped-512-minus-p | convnext_dino | A6 | cropped | P |
| 39 | removals | convnext_dino-A6-segmented-512-minus-p | convnext_dino | A6 | segmented | P |

Numerical IDs order the table by architecture; execution may begin with `proposed` (`convnext_dino-A6-segmented-512`).

## Trial notes

After a meaningful attempt, add one row here. Keep the original settings in the run metadata. Edit the same study or comparison file for the next preview. The [early experiments](../results/early-experiments/) predate these fits.

| Run ID | Change and reason | Validation outcome or failure | Decision |
|---|---|---|---|

## Encoder references

Four encoders have scheduled fits. The remaining encoders support separately scoped studies. The [registry](../src/models/registry.py) defines supported sizes and normalization. [Weight pins](../src/models/pins.py) bind each encoder to one revision and SHA-256. The table links to the checkpoint revisions and records the license tags in the project inventory. Verify upstream terms before use. The supported sizes reflect the registry, while the matrix determines which sizes are tested.

| Encoder | Pinned checkpoint and upstream model card | Weight license | Supported square sizes | RGB normalization |
|---|---|---|---|---|
| `resnet50` | [`resnet50.a1_in1k`](https://huggingface.co/timm/resnet50.a1_in1k/tree/767268603ca0cb0bfe326fa87277f19c419566ef) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| `dinov3_vit_base` | [`vit_base_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da) | dinov3-license | 224, 256, 384, 512 | ImageNet |
| `swinv2_tiny` | [`swinv2_tiny_window8_256.ms_in1k`](https://huggingface.co/timm/swinv2_tiny_window8_256.ms_in1k/tree/9fc48f948b7a735e67e0a06a9fd5a57d9f5b26e2) | mit | 256, 512 | ImageNet |
| `convnext_dino` | [`convnext_base.dinov3_lvd1689m`](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m/tree/8e953102486d832f58e073cb4080f04001bb71ca) | dinov3-license | 224, 384, 512 | ImageNet |
| `convnext_v2` | [`convnextv2_base.fcmae_ft_in22k_in1k_384`](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384/tree/bea9dc139d5981aff6ce4d6d9690086e45ad8b56) | cc-by-nc-4.0 | 224, 384, 512 | ImageNet |
| `swinv2_base` | [`swinv2_base_window12to24_192to384.ms_in22k_ft_in1k`](https://huggingface.co/timm/swinv2_base_window12to24_192to384.ms_in22k_ft_in1k/tree/d03ed83269d552cabb3205adcfb1234907c77fa9) | mit | 384 | ImageNet |
| `maxvit_base` | [`maxvit_base_tf_384.in21k_ft_in1k`](https://huggingface.co/timm/maxvit_base_tf_384.in21k_ft_in1k/tree/bcf319b3225471c388bc680440f9fd45db74586d) | apache-2.0 | 384, 512 | half-range |
| `resnet18` | [`resnet18.a1_in1k`](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| `mobilenetv2_100` | [`mobilenetv2_100.ra_in1k`](https://huggingface.co/timm/mobilenetv2_100.ra_in1k/tree/5afa12513b048c79b9147a5d210e9bdc50035481) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| `mobilenetv3_large_100` | [`mobilenetv3_large_100.ra_in1k`](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k/tree/96f46a1c52932f27492dff66c72378eb99b443a7) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| `tf_efficientnetv2_s` | [`tf_efficientnetv2_s.in21k_ft_in1k`](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k/tree/ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e) | apache-2.0 | 224, 300, 384, 512 | half-range |
| `convnext_tiny` | [`convnext_tiny.in12k_ft_in1k`](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/tree/aa096f03029c7f0ec052013f64c819b34f8ad790) | apache-2.0 | 64, 224, 384, 512 | ImageNet |
| `deit_small_patch16_224` | [`deit_small_patch16_224.fb_in1k`](https://huggingface.co/timm/deit_small_patch16_224.fb_in1k/tree/91327a9c99f98fe6b524cd4d397b7226b80e1365) | apache-2.0 | 224, 384, 512 | ImageNet |
| `swin_tiny_patch4_window7_224` | [`swin_tiny_patch4_window7_224.ms_in1k`](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k/tree/4cc3a7275b50b53a7bec45f32c236ebe64227cff) | mit | 224, 384, 512 | ImageNet |
| `mobilevit_s` | [`mobilevit_s.cvnets_in1k`](https://huggingface.co/timm/mobilevit_s.cvnets_in1k/tree/b531fe564ef88515b1aa1743ad4c40452b9f80ee) | cvnets-license | 224, 256, 384, 512 | unit RGB |
| `maxvit_tiny_tf_224` | [`maxvit_tiny_tf_224.in1k`](https://huggingface.co/timm/maxvit_tiny_tf_224.in1k/tree/041f2cce4d74c7539d63aa9fb85786e78072d487) | apache-2.0 | 224, 384, 512 | ImageNet |
