# Manual research runbook

**Current status, 13 December 2026.** All 80 tuning annotations and 16 candidate evaluations are complete. The approved method `fragment_individual` is locked. Start with the [verification annotation guide](verification_annotation.md). The commands below document the full workflow. The tuning cases need no further annotation.

For verification, start the local server and open the loopback address it prints.

```bash
.venv/bin/python tools/annotate.py --root . --verification --port 8765
```

If an older server still owns port 8765, stop it in its original terminal and relaunch on the same port. Keeping the same browser and origin preserves local preferences. The server also retains drafts. Production preprocessing depends on a successful independent verification.

## 1. Environment and data identity

Commands below use Bash at the repository root. Set these variables in each terminal used for the workflow.

```bash
bin=.venv/bin
py="$bin/python"
hsn="$bin/hsn"
dev=configs/experiments/development.yaml
exp=configs/experiments/reserved.yaml
staged=configs/experiments/staged.yaml
available=configs/experiments/available.yaml
search=configs/experiments/search.yaml
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The existing environment supports annotation immediately. For a fresh installation, use Python 3.12 and uv on PATH. The existing checkout also provides `.venv/bin/uv`. This checkout's `.venv` points to a shared environment. A separate project environment keeps its other packages intact. Set the new paths in each subsequent terminal if using this installation.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-research"
uv sync --locked --extra dev --extra search --extra segmentation
bin="$UV_PROJECT_ENVIRONMENT/bin"
py="$bin/python"
hsn="$bin/hsn"
"$hsn" --help
```

`configs/default.yaml` defines `data.raw=data/raw` and `data.catalog=data/dataset.csv`. Source keys start with `licensed/` or `unlicensed/`. The CSV exists at the project data root. There is no `dataset.xlsx` in the supplied collection. The relocation receipt binds the catalog, canonical manifest and original audit metadata digests to the new root. All 5,190 source entries reconciled, including 140 quarantined records. Existing IDs, labels, near-duplicate groups, source hashes and 5,050 partition assignments are retained. The frozen split fingerprint is `c2c9f8f7999f3386e4de81e03f8eb20eb8dc695618c459a708f96384b445e918`.

```bash
"$hsn" data migration --root . --dry-run
"$hsn" data audit --root . --verify-existing --workers 2
"$hsn" segment status --root .
```

A restored checkout with the original audit bundle and relocated images can reproduce the same receipt with `"$hsn" data migration --root .`. It verifies bytes and publishes `data/manifests/primary_v1/location.json`. The source files stay in place. Preserve the manifest bundle, `data/splits/development_frozen_v1/` and `no-upload/`.

## 2. Generate development candidates and review tuning cases

Use the existing original predictions. The Small checkpoint is pinned in [methods.py](../src/segmentation/methods.py). The Large checkpoint and all three processor/configuration digests are pinned in [sam_large.json](../src/segmentation/sam_large.json). Only a fresh artifact store needs the original three commands below. Small and Large use their pinned Transformers checkpoints. Fetching requires network access and sufficient space.

```bash
"$hsn" segment prepare --root .
"$hsn" segment fetch-sam --root .
HF_HUB_OFFLINE=1 "$hsn" segment predict --root . --device cuda
```

| Candidate | Decision under study |
|---|---|
| Sobel | Historical gradient and component method |
| Adaptive CIELAB | Robust Lab background distance and plausible connected component |
| GrabCut | Rectangle-initialized GrabCut and component filtering |
| SAM 2.1 Hiera Small | Point-grid prompting |
| Original hybrid | CIELAB or Sobel localization followed by Small refinement. A rejected refinement can discard a valid proposal |
| `small_fallback` | Small refinement with a validated classical fallback |
| `large_grid` | Hiera Large with the same point-grid policy |
| `large_hybrid` | Localized Large refinement with abstention |
| `large_conservative` | Large refinement with minimum proposal overlap 0.50 IoU and recall 0.85, then validated classical fallback |
| `small_abstain` | Matched Small localization with abstention at 0.25 IoU and 0.00 proposal recall |
| `large_fallback` | Matched Large localization with validated classical fallback at 0.25 IoU and 0.00 proposal recall |
| `large_conservative_abstain` | Matched Large localization with abstention at 0.50 IoU and 0.85 proposal recall |
| `small_rescue` | Small then Large on rejection, validated classical proposal last |
| `fragment_retain` | Rescue control plus an independently screened classical companion |
| `fragment_joint` | Joint box with distinct SAM regions matched to both anchors |
| `fragment_individual` | Separate prompts with validated disjoint union and Large rescue |

Configure named alternatives in `configs/segmentation.yaml`. Entries declare the SAM size and prompt, with optional refinement agreement, proposal recall and fallback settings. To investigate another threshold pair, give it a distinct name and rerun tuning candidate generation. The finite list is the search space. For localization the underlying SAM proposal filter sets an IoU floor of 0.25. Point-grid candidates have no localization fallback or proposal filters. Restart the review server after changing the search plan. The five original slots retain their order. Adding entries after the tuning lock requires a new independent protocol. Setting `candidates: []` before tuning selects the original five-method study. Candidate artifacts include device, route, recipe/configuration identity and checksums. Rerun with the same device to recover an interrupted generation.

```bash
"$hsn" segment candidates --root . --role tune --device cuda --dry-run
"$hsn" segment fetch-large --root .
HF_HUB_OFFLINE=1 "$hsn" segment candidates --root . --role tune --device cuda
"$py" tools/annotate.py --root . --port 8765
```

Enter a reviewer name, inspect the original with **V**, then compare blinded options with **[** and **]**. Zoom and Shift-drag to pan. Adjust overlay opacity or show boundaries only. Include damaged edges, dark surface marks and attached fragments. Exclude shadows, photographic borders, unrelated structures and visible background through holes. **R** rejects a proposal. To correct one, choose add or erase, click or trace the contour, then press **C**. **Z** undoes. **Enter** accepts a verified reference. **N** leaves a case unresolved for adjudication. Use the case selector to revisit an accepted mask. The current reference opens as the starting mask. Saving appends a revision and preserves the previous record.

Originals remain viewable when individual masks are missing. Empty masks are unavailable for acceptance. Accepted references record the source hash, reviewer, timestamp, starting mask and correction history in a separate store. Crop or method identities should remain hidden during review. Agreement with a candidate used as the starting point can favor that method. Inspect the bare photograph first and again at high zoom, trace manually when proposals share an error, and record unresolved or ambiguous specimens. A blinded second review of ambiguous outlines can assess reviewer consistency. One accepted outline per specimen does not quantify inter-reviewer variation.

## 3. Select on 80 cases, verify once on 120

Tuning uses ten training specimens per joint class. Verification uses fifteen validation specimens per class with disjoint near-duplicate groups. The enriched class-balanced cohort estimates performance on this benchmark. Counts of nonempty proposals and the historical frame, shadow and broken-surface examples are available before any reference scoring. For instance, Sobel returned 44/80 nonempty tuning proposals and adaptive CIELAB returned 80/80. These counts measure availability. [Historical coverage and example overlays](segmentation.md#observed-results-before-human-verification)

```bash
"$hsn" segment status --root .
"$hsn" segment optimize --root .
"$hsn" segment failures --root . --role tune
```

The following selection and candidate generation steps are complete for this study. The eight criteria are locked. Keep the selected method and plan unchanged.

```bash
"$hsn" segment select --root .
"$hsn" segment candidates --root . --role verify --device cuda --dry-run
HF_HUB_OFFLINE=1 "$hsn" segment candidates --root . --role verify --device cuda
```

The optimizer publishes the paired tuning report and ranks every configured candidate. The per-method routes distinguish a validated classical fallback from an empty detection. Inspect per-class and per-case IoU, Dice, foreground precision/recall, complete reference containment, boundary F1 at two comparison pixels, catastrophic failures and background contamination. Catastrophic means IoU below 0.25 or recall below 0.50. The gallery includes best IoU and worst IoU, recall, boundary F1 and contaminated-tile cases. The selector enforces the [eight acceptance criteria and deterministic ranking](segmentation_targeted.md#acceptance-and-selection). It records plan, implementation, ranking winner and tuning report identity.

The verification workstation opens **Independent trace** first. Complete all 16 cases without consulting candidate masks. Switch to **Candidate-assisted** and complete the other 104. Keep identities blinded. The score command reports both groups separately alongside the pooled decision. Run it only after all 120 references are finalized.

```bash
"$hsn" segment score --root . --role verify
"$hsn" segment failures --root . --role verify
```

Inspect `verified` for the method named in `selected_on_tune`. The criteria require mean IoU ≥0.90, mean Dice ≥0.94, crop containment ≥0.95 on every specimen, catastrophic rate ≤5%, mean recall ≥0.95, mean boundary F1 ≥0.80, zero cases with foreground in sampled background, and at least one conservative background tile on ≥90% of cases. Empty predictions count in failure denominators. `outputs/reports/segmentation_v1/` contains the cohort, predictions, drafts, references, scores, galleries, selection and verification receipt. A failed independent screen ends this protocol before production. Revising the thresholds or choosing a runner-up after seeing verification requires a new independent design.

## 4. Freeze, estimate, build, verify

Proceed after a passing screen. Use the same SAM inference device as verification. Commands here include all 3,031 train, 757 validation and 1,262 confirmatory IDs once the policy is frozen. Confirmatory processing is automatic. The 16-sample measurement uses training images only.

```bash
"$hsn" offline freeze --root . --config "$dev" --device cuda --dry-run
"$hsn" offline build --root . --config "$dev" --dry-run
"$hsn" offline freeze --root . --config "$dev" --device cuda
"$hsn" offline build --root . --config "$dev" --device cuda --workers 1 --sample-per-class 2
df -h data/preprocessed
"$hsn" offline build --root . --config "$dev" --device cuda --workers 1
"$py" scripts/verify_dataset.py --root . --config "$dev" --workers 1
```

The cache stores native sRGB PNGs under `data/preprocessed/{uncropped,cropped,segmented}/native_v1/`, full-frame binary masks and region supports under `masks/native_v1/`, and per-ID descriptors, crop boxes and hashes under `records/native_v1/`. Decode applies EXIF orientation and profile conversion, and records the sRGB assumption for untagged images. The comparison mask projects to the native grid. A crop expands the foreground box by 10% of its longest side per edge. Segmented uses the identical rectangle, retaining exact decoded RGB inside the mask and RGB 128 outside. Support-grid resolution limits fidelity of very small edge features. Region and color descriptors derive from the same final mask. Background-derived features require explicit opt-in and are disabled on segmented arms.

On mask failure, uncropped and cropped both contain the full photo, segmented contains a neutral frame, and supports are empty with invalid descriptors. All classification denominators retain the ID. Report full-cohort and `mask_strata.mask_failed` results along with the strict `mask_strata.mask_passed` subset and its denominator. A passed algorithmic mask can still be inaccurate. Human references serve benchmark scoring only.

Build and verify accept 1–16 workers. Start with one for native-sized memory use. Payloads publish atomically, per-ID records commit after the PNGs, and the complete index publishes last. Rerun the same build after interruption. Resolve any named digest mismatch before resuming. The verifier checks sample coverage, source and payload hashes, geometry, coordinate equality and decoded pixel fidelity. The 51.77 billion native pixels correspond to 144.63 GiB uncropped RGB uncompressed. All image and mask planes amount to about 262.75 GiB at 20% mean crop area or 494.16 GiB at full-frame crop area before PNG compression. The training sample estimates encoded storage. Leave space for partial writes, weights and checkpoints. The old development-only 512 cache remains under `data/preprocessed/gradient_b_srgb_master512_v1/`. [Storage calculation and audited optional retirement procedure](preprocessing.md#storage-and-retiring-the-previous-cache)

## 5. Encoders, checkpoints and transforms

Every linked preset names an exact upstream revision and SHA-256 for `model.safetensors`. The checkpoint links open those revisions. Licensing labels are the upstream timm weight declarations. Review the linked license before using a model. The checkout has DINOv3 ConvNeXt-Base and SAM Small weights. Other encoder weights and SAM Large need manual fetching. Published pins are checked again against downloaded bytes before use.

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

All listed encoders use antialiased bicubic RGB resizing and three binary heads in their study presets. ImageNet means and standard deviations are (0.485, 0.456, 0.406) and (0.229, 0.224, 0.225). Half-range uses 0.5 for every mean and standard deviation. Unit RGB uses zero means and unit standard deviations. Training transforms directly from native PNGs, shares geometry with all supports, uses neutral letterboxing, horizontal and vertical flips at 0.5 each, and rotation up to ±15° with space for the entire specimen. Translation and shrinkage are optional. The protocol disables photometric changes, grayscale, erasing, MixUp and CutMix. Cached color descriptors describe the original specimen under these geometry-only transforms.

The pinned Swin V2 Tiny 8-window configuration supports 512 for the primary study. Swin V2 Base with its 384 checkpoint supports 384. The other 14 support both primary sizes. The restrictions preserve the window partitions of these exact implementations. SEEDRA uses DINOv3 ConvNeXt-Base at 384 or 512. A0 is native pooling, A1 pools stages, A2 adds local tails, A3 regional moments, A4 chromatic evidence, A5 capacity-matched concatenation and A6 learned attribute queries. The encoder and task heads are held to their configured definitions for matched comparisons. [SEEDRA and additional controls](architecture.md#seedra-and-matched-controls)

Fetch only the models approved for a run. Replace the example model with any registry preset above. The fetcher checks the pinned upstream commit and digest and reuses an identical local artifact. SAM has separate fetch commands in section 2.

```bash
model=resnet50
"$py" scripts/fetch_encoder.py --root . --model "$model"
"$hsn" profile --root . --model-preset "configs/models/$model.yaml" --set training.device=cpu --set training.precision=fp32
"$hsn" profile --root . --model-preset configs/models/seedra.yaml --set training.device=cpu --set training.precision=fp32
```

Profiling uses synthetic input and reports output shapes, parameter count, batch-one latency and FLOPs for PyTorch's registered operators. Timing is local to the requested device and precision. GPU memory feasibility of a particular training batch still requires operator measurement.

## 6. Reserve evaluation groups and approve the schedule

Choose the validation protocol before any model selection. The supplied reserved overlay hashes each frozen validation near-duplicate group into one of three roles. With fraction 0.15 it gives 530 selection images for checkpoint selection and HPO, 111 for temperature fitting and 116 for independent assessment. Each role contains all eight classes. Training uses only training IDs. The original 757 validation assignments remain in the frozen split. The test partition remains sealed. The reservation is prospective for these neural experiments. Historical development diagnostics and the segmentation benchmark have used development images. This distinction matters when interpreting the assessment.

The original 38-run proposal is available verbatim. Its original overlay uses the full validation set for selection. For a new calibrated study, apply the reservation to **all** comparable runs including baseline, ablation and confirmation. The second dry run below applies it without editing the reference proposal. These are proposals for approval.

```bash
reserved=(--set training.calibration_fraction=0.15)
"$hsn" matrix --root . --spec "$staged" --dry-run
"$hsn" matrix --root . --spec "$staged" "${reserved[@]}" --dry-run
"$hsn" matrix --root . --spec "$available" --dry-run
"$hsn" matrix --root . --spec "$available" --stage benchmark --label resnet50 --exclude-completed --dry-run
"$hsn" postprocess --root . --spec configs/experiments/postprocess.yaml --run-id PREVIEW --dry-run
"$hsn" postprocess --root . --spec configs/experiments/final.yaml --run-id PREVIEW --dry-run
```

| Specification | Planned full-training runs | Contents |
|---|---:|---|
| `staged.yaml` | 38 | 6 representation/resolution, 10 backbone, 14 evidence/control, 8 additional confirmation-seed runs |
| `available.yaml` | 23 selectable rows | 16 uncropped encoder baselines at seed 42, 384 except Swin V2 Tiny at 512. Seven matched A0–A6 segmented DINOv3 ConvNeXt runs at 384, seed 42 |
| `search.yaml` | 0 | Optional 8 short Optuna trials per approved study, up to 5 epochs per trial and 4 GPU-hours in total |
| `postprocess.yaml`, `final.yaml` | 0 | Per-run cached analysis, calibration and separately authorized confirmatory evaluation |

With the same reservation on both menus, 11 rows overlap and the union contains 50 distinct configurations. This inventory sets no execution budget. Count distinct approved configurations from the previews. Each matrix dry run prints the fully resolved configuration, stage, seed, size and exact total. A pre-cache preview uses a pending-cache fingerprint. Repeat after index publication to get the execution identities. Scope a stage with `--stage`, select one or more labels with repeated `--label`, or narrow a copied YAML. The suite's declared seed list controls seeds. [Exact 38-row reference](experiment_matrix.md) · [All 23 selectable rows](../configs/experiments/available.yaml)

## 7. Optional Optuna study, ordinary training and recovery

Use the same trial count, epochs, startup, warmup and time budget for the models being compared. TPE searches backbone LR, head LR, weight decay, baseline/readout dropout and label smoothing. Median pruning observes selection-set joint macro F1 after each committed epoch. SQLite retains suggestions, decisions, seeds and trial run IDs. A restarted process counts previous trial durations and failed/pruned trials against the original caps. A killed trial is marked failed on recovery and its elapsed wall time may include downtime. The default study directory binds the spec name and model. Give separate representations or variants distinct study names in a copied search spec. This avoids mixing incompatible protocols. At present trials are sequential on one GPU.

The following example is an optional **manual** ResNet-50 study on the uncropped view. Supply `--set data.size=512` for Swin V2 Tiny when using the shared 384 overlay. Each subsequent model needs its matching pretrained artifact. The time cap is checked at batch boundaries. An in-flight batch or checkpoint write can finish after the deadline.

```bash
export HF_HUB_OFFLINE=1
preset=configs/models/resnet50.yaml
arm=(--model-preset "$preset" --config "$exp" --set data.view=uncropped --set data.size=384)
"$hsn" tune --root . "${arm[@]}" --spec "$search" --dry-run
# Run only after approval of the separate search budget.
"$hsn" tune --root . "${arm[@]}" --spec "$search" --execute-approved-spec --allow-weights
best=outputs/studies/development_tpe-resnet50/best.yaml
"$hsn" train --root . --config "$best" --dry-run
"$hsn" train --root . --config "$best" --allow-weights
```

Ordinary training uses the same trainer independently of Optuna. The example below uses A6, segmented 384 and seed 42. To run an approved individual control, set `model.variant=A0` through `A5`. Choose the representation, size, seed, batch, accumulation, loader workers and epoch cap with repeated `--set`. The reserved preset uses full fine-tuning, separate AdamW learning rates, warmup and cosine scheduling, BF16 on CUDA, gradient clipping and early stopping. The highest selection joint macro F1 wins, then exact accuracy, then earliest epoch. Incompatible sizes, missing weights and unavailable devices fail explicitly.

```bash
arm=(--model-preset configs/models/seedra.yaml --config "$exp" --set model.variant=A6 --set data.view=segmented --set data.size=384 --set training.seed=42)
"$hsn" train --root . "${arm[@]}" --dry-run
"$hsn" train --root . "${arm[@]}" --allow-weights
"$hsn" status --root .
```

Execute a reviewed suite subset with the exact filters and overrides used in the approved preview. For example, run the six representation comparisons and a single selected registry baseline as follows. Use `--stage backbones`, `evidence` or `confirmation` for the corresponding approved reference stage, or `--stage ablation` for the seven matched controls in the availability suite.

```bash
"$hsn" matrix --root . --spec "$staged" "${reserved[@]}" --stage representation --execute-approved-spec --allow-weights
"$hsn" matrix --root . --spec "$available" --stage benchmark --label resnet50 --execute-approved-spec --allow-weights
"$hsn" status --root .
read -r -p 'Interrupted run ID from status: ' rid
"$hsn" resume --root . --run-id "$rid" --dry-run
"$hsn" resume --root . --run-id "$rid"
```

Rerunning a suite skips completed matching identities and resumes committed last checkpoints. An interrupted first epoch starts a new execution. For planned pauses, use `train --stop-after N` with the original configuration. Per-run metadata, source snapshot, environment, state and epoch history live under `outputs/runs/<id>/`. Best and last checkpoint files live under `models/<model>/<id>/`. Last includes optimizer, scheduler and RNG state. Exact recovery was verified on deterministic CPU workers at epoch boundaries. CUDA reproducibility depends on identical hardware and software. On OOM, choose a new microbatch and accumulation configuration and rerun its preview. Logs include selected epoch, samples/s, elapsed time and peak CUDA allocation.

## 8. Development analysis and final evaluation

Use run IDs from status. Development scoring includes selection groups only. The validation prediction artifact also stores reserved-group logits for the later calibration and assessment steps. Keep those labels, logits and assessment results out of model selection. Freeze architectures, seeds, checkpoints and comparison choices before examining assessment. The scheduled development workflow below evaluates once, fits temperatures on reserved examples, and reports both raw and calibrated results on separate assessment groups. It reuses valid cached evaluations and fit receipts on restart.

```bash
read -r -p 'Completed run ID from status: ' rid
"$hsn" postprocess --root . --run-id "$rid" --spec configs/experiments/postprocess.yaml --dry-run
"$hsn" postprocess --root . --run-id "$rid" --spec configs/experiments/postprocess.yaml --execute-approved-spec
```

For separate execution of those operations, use the following sequence. Retain the root-relative validation directory printed by `evaluate`. Skip inference if an appropriate cached evaluation already exists.

```bash
"$hsn" curves --root . --run-id "$rid"
"$hsn" evaluate --root . --run-id "$rid" --partition val --checkpoint best --dry-run
"$hsn" evaluate --root . --run-id "$rid" --partition val --checkpoint best
read -r -p 'Validation evaluation directory relative to repository root: ' val
"$hsn" calibrate --root . --validation "$val"
"$hsn" calibrate --root . --validation "$val" --apply-to "$val"
"$hsn" errors --root . --run-id "$rid" --limit 8
```

Calibration uses cached logits, fits one positive temperature per present binary head by minimizing its NLL, and independently fits a temperature for an explicit joint head when present. The three-head model produces eight-class probabilities by multiplying its binary probabilities. Examine joint calibration separately. Fit artifacts bind checkpoint digest, source logits and fitting IDs. The report publishes raw/calibrated head probabilities, joint vectors, derived marginals and entropy. It includes confusion matrices, exact and per-attribute accuracy, per-class support, minimum present-class recall, macro and weighted precision/recall/F1, MCC, one-vs-rest AUROC/AUPRC, NLL, Brier score, ECE, reliability diagrams, risk–coverage and AURC. Tied confidence values share one coverage threshold. Undefined binary discrimination scores are null. Figures, JSON and CSVs are under the run's evaluation and curves directories.

For single-image predictions, provide an audited development source path belonging to the cached study. Use the second command only for a supported Grad-CAM model.

```bash
read -r -p 'Audited development image path: ' image
"$hsn" predict --root . --run-id "$rid" --image "$image"
"$hsn" errors --root . --run-id "$rid" --limit 8 --cam
```

Optional `errors --cam` produces bounded development Grad-CAM sheets for ResNet-18/50, MobileNetV2 and ConvNeXt-Tiny. Optional `"$hsn" controls --root . --config "$exp"` measures frozen-cache shortcut controls after preprocessing. Use selection-only diagnostic outputs when comparing or refining models. For paired analysis give one matching evaluation per seed in each arm. The following works for one or multiple seeds entered as space-separated paths. Choose the comparison command that matches the planned contrast.

```bash
read -r -a left -p 'Left validation evaluation directories: '
read -r -a right -p 'Right validation evaluation directories: '
"$hsn" compare --root . --left "${left[@]}" --right "${right[@]}"
# Use the matching planned comparison instead when the arms differ on its factor.
"$hsn" compare --root . --left "${left[@]}" --right "${right[@]}" --vary view
"$hsn" compare --root . --left "${left[@]}" --right "${right[@]}" --vary size
```

Comparison requires matching sample IDs, targets, split and training protocol. List all planned preprocessing differences explicitly, including `--vary background_descriptors` when applicable. Architectural ablations may use the same representation. Paired estimates use 1,000 whole near-duplicate-group bootstrap draws and report percentile intervals for joint accuracy and macro F1. The JSON includes per-seed per-class and per-attribute accuracy, each arm's mean and sample SD across seeds, and paired deltas. Single-seed SD is null. Redirect stdout to a new JSON filename to retain a comparison. Individual evaluation reports provide absolute group-aware intervals. Changing the training protocol or tuning hyperparameters independently can invalidate a matched ablation.

After explicit final-checkpoint approval, use the separate final suite. The first command previews the exact checkpoint/partition intent. Registration and actual test access are separate actions. Use a checkpoint already calibrated on its reserved validation groups.

```bash
"$hsn" final-checkpoint --root . --run-id "$rid" --checkpoint best
"$hsn" postprocess --root . --run-id "$rid" --spec configs/experiments/final.yaml --dry-run
"$hsn" final-checkpoint --root . --run-id "$rid" --checkpoint best --authorize-test
"$hsn" postprocess --root . --run-id "$rid" --spec configs/experiments/final.yaml --execute-approved-spec --authorize-test
```

The ledger consumes access for the approved checkpoint before test inference. A valid cached test evaluation can be reused for calibration or resumed reporting. Failure after access consumption and before publication requires review of the ledger and incomplete run. Keep the ledger with the study records.

## 9. Engineering checks and change inventory

Run from the checkout. The browser command needs Chrome or Chromium and permission to use local loopback ports. All edits in its automated tests use a temporary synthetic collection. The optional development pass issues read-only requests for one tuning and one verification image. The GPU smoke uses two synthetic batches.

```bash
"$bin/ruff" check src tests scripts tools
"$bin/ruff" format --check src tests scripts tools
git diff --check
uv lock --check --offline
uv pip check --python "$py"
env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$py" -m pytest -q
"$py" tools/check_annotation.py --root . --read-development
smoke_parent=$(mktemp -d)
HF_HUB_OFFLINE=1 "$py" scripts/synthetic_smoke.py "$smoke_parent/project"
HF_HUB_OFFLINE=1 "$py" scripts/gpu_smoke.py
```

| Check | Observed result on 12 December 2026 |
|---|---|
| Relocation and split | 5,190 hashes matched. The original 5,050 eligible IDs retained their assignments. All 1,000 existing benchmark foreground/background pairs matched their digests. |
| Browser | Full-resolution tuning photo 4032 × 2268 and verification photo 2268 × 4032 loaded with five and four nonempty candidates respectively. The synthetic EXIF fixture passed overlay alignment, keyboard controls, candidate switching, correction, reject, skip, undo, opacity, boundary display, zoom, pan, restart recovery, reference revisions and missing-asset handling. |
| Full offline suite | 80 passed in 71.28 seconds. The worker and resume cases completed without multiprocessing deprecation warnings. |
| Synthetic CPU | Installed CLI audited 40 generated images, completed a MobileNetV2 epoch, restored the selected model and evaluated eight validation examples. Synthetic tests exercised independent calibration, one-time test authorization, cached report reuse, corruption detection and restart. |
| Models | All 16 encoders passed synthetic three-head forward and backward tests at a supported size. Forward probes succeeded for 30 of 32 primary encoder/size combinations. The two Swin V2 exceptions are enforced. SEEDRA A6 at 384 reported 88,734,214 parameters and 91,095,325,440 counted forward FLOPs. |
| Synthetic CUDA | RTX 5070 Ti BF16, one optimizer step each for ResNet-18 and DeiT-Small at 224. Peak allocated bytes were 296,103,424 and 512,470,016 respectively. These measurements cover the bounded smoke configuration only. |
| Scheduling | Verified 38 reference rows, 23 availability rows, a one-label subset, eight separately counted HPO trials and both postprocessing previews. SQLite restart used a synthetic trainer stub. |
| Packaging | The lock resolved 89 packages offline. An isolated editable installation with shared dependency files passed out-of-tree CLI, package data and dependency requirement checks across 87 distributions. Ruff lint, formatting and Git whitespace checks passed. |

The shared environment still carries an older editable distribution declaration for Hugging Face Hub 2.7.0 and an unrelated TorchCAM requirement for NumPy below 2. The updated project uses Hub 1.33.0 and its own Grad-CAM implementation. The shared environment's direct project requirements match, with 29 differences in transitive versions from the lock. The fresh, dedicated sync in section 1 gives the locked environment. The checks above used existing dependencies. A full fresh CUDA dependency installation was outside this validation.

| Area | Added or changed |
|---|---|
| Source and cache | Updated defaults, manifest location receipt, split roles, audited loaders, support-preserving transforms, selected-candidate cache and holdout registration in `src/data/`. |
| Segmentation | Added `configs/segmentation.yaml`, `src/segmentation/candidates.py`, `sam_large.json` and `tools/check_annotation.py`. Updated cohort, benchmark, review server and `tools/annotate.html`. |
| Models and training | Completed `configs/models/`, added pinned fetching and profiling in `src/models/`, and extended the classifier, run records, engine and matrix. Added `src/training/search.py` and the availability, reserved, search, postprocessing and final YAMLs in `configs/experiments/`. |
| Analysis | Added `src/evaluation/{curves,suite,temperature}.py`. Updated metrics, reporting, diagnostic filtering and controls. CLI operations share the existing Python entry points. |
| Quality and documentation | Updated `pyproject.toml`, `uv.lock`, the CLI, orchestration scripts, fixture paths, model and data tests, README and methodology guides. Added `tests/test_readiness.py` and this runbook. Explicit spawn contexts address threaded-process fork warnings. |
| Retired behavior | The former migration preview now verifies an existing relocation through a receipt. Consolidated the manual command sequence here. Historical prediction bundles, drafts, frozen manifests, private specifications and the old development cache remain available. |

The [verification handover](verification_annotation.md) supersedes this historical status for selection and prediction coverage. Human verification, production caching, actual studies, fitting, training and final reporting remain manual. The final quality, failure rates and encoded disk footprint depend on those operations.
