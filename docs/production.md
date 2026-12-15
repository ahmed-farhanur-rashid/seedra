# Production preprocessing and manual research handover

15 December 2026 · `research_v1` · cache `native_union_v1`

**The project owner authorized classification research after reviewing two failed verification decisions. Both remain FAIL.** This separate decision permits the operator to freeze and use the specified pipeline on the fixed 5,050 eligible samples. It grants no permission for confirmatory classification evaluation, threshold changes, further optimization or new annotation.

## Evidence and limitations

- [Original independent verification](segmentation_verification.md) recorded seven passing segmentation criteria and one failure. Mask-only cropping retained 69.9974% of reference foreground on `05da22a2`. The selected method and its original eight thresholds remain frozen.
- [Retrospective regression](crop_localization.md) on the original benchmark found that the proposal union included the missed piece in the crop for `05da22a2`. Foreground recall stayed at 57.6210%. The segmented image still paints the excluded tissue neutral. On `8b7e60cb` both inputs missed part of the tip, with 97.9290% native crop containment. The development regression cannot establish independent performance.
- [Independent box validation](independent_box_validation.md) recorded 62/64 entire rectangles and zero fallbacks. The strict rule required 64/64. The lower crop edges fell short by 19 native pixels on `9535d03e` and 6 on `9e3684a4`. Both boxes had been flagged for excess margin before scoring. The omitted strips appear to be background. The interface lacked resize handles, but the reason for box placement cannot be established. A pale flake on `3c2657e3` lies outside both rectangles and may be unrelated. Undersized references could conceal other misses.
- Strong aggregate segmentation performance and the appearance of the two strips motivated accepting residual risk for comparative research. A rectangle does not establish tissue-level recall. Report these limitations for all downstream comparisons. Preserve the original scores, criteria, annotations, locks, galleries and predictions unchanged.

## Authorization and cache contract

The [versioned decision](../configs/production/research_v1.json) has canonical SHA-256 `bf9ef697c81a6af7541c6f916d40ce4a98fc5bb032f333555e7935a889b5be24`. This is the digest of canonical JSON, so whitespace in the tracked file is immaterial. The [authorization checker](../src/data/production.py) accepts only this record. It binds the historical reports, locks and cohort assignments, configuration, selected variant, implementation identities, both SAM 2.1 weight and processor sets, automatic prediction receipts, catalog, manifest and complete frozen partition identity. The [writer](../src/data/offline.py) also fingerprints its runtime and authorization implementation. Other methods receive no exception to the normal verification gate.

The manual freeze writes a canonical copy of the decision and a schema-2 protocol under `data/preprocessed/records/native_union_v1/`. The authorization digest, crop implementation and writer participate in cache identity. Each offline operation checks the locked evidence, reference provenance and pretrained files. A changed artifact stops the operation. Restore the matching artifact or investigate the discrepancy before retrying. Never edit a digest to force a match.

- The builder reuses the 200 pinned development predictions with the original classical localizer. It infers the remaining cases with the frozen CUDA cascade. Human masks and rectangles never supply classifier inputs. The 1,262 confirmatory photos enter automated cache construction and checking only after manual freeze.
- Crop geometry uses the validated classical primary proposal unioned with the final mask. The native half-open rectangle expands by the ceiling of 10% of its longer side on each edge, clipped to the frame. Only the final mask controls segmentation, supports, background sampling and descriptors. The two cropped representations share one rectangle.
- Missing localization or segmentation retains the full frame. On mask failure the segmented view is neutral RGB 128, with empty supports and invalid photometry. Every eligible ID stays in its assigned partition. See the [native storage and transform contract](preprocessing.md).
- The complete index publishes last. Verification checks raw and output hashes, coordinates, PNG modes, sRGB, every decoded pixel, regional supports, conservative background and descriptors. It recovers the grid mask from nearest-neighbor expansion and replays localization and rendering without running SAM again. This checks cache consistency, not accuracy against unseen human references. Only a successful dataset check writes `verified.json` against the complete index. This receipt attests to engineering integrity and cannot change either research decision. Training checks it on opening the cache.

## Engineering validation at handover

- The 96 selected tests passed. Eight tests involving classifier fitting or Optuna were deliberately excluded. All 75 Python files passed Ruff checks and formatting. The stored SHA-256 manifests for both prior verification reports passed.
- Synthetic tests covered both inference paths, missing localization, disjoint masks, exact PNG and region geometry, descriptors, interruption before record publication, repeated freeze and build, altered evidence and data, and denial of cache use before full verification.
- A bounded in-memory CUDA replay on the single development specimen `05da22a2` produced the same six planes, descriptors and route with fresh and cached inference. The native box was `[809, 187, 3208, 2763)` with dimensions 2,399 × 2,576. Transformers warned about the SAM2 video configuration when loading the fixed SAM2 image model. All 357 weights loaded and the cached and live results agreed on this specimen.
- Both matrices resolved in dry runs, covering 38 staged entries and 23 selectable entries with some overlap, all 16 encoders and both primary sizes. The first encoder weight digest matched. The profiler's schedule was tested with a stub. Real throughput, peak memory, full encoded storage and full-dataset consistency remain unmeasured. No production freeze, bulk encode, real training or confirmatory evaluation ran.

## Consolidated manual sequence

Use Bash from the repository root in the existing environment. Run the blocks in order, stopping on errors. Repeat the setup after reopening the terminal. The first three blocks below check metadata and freeze the recipe. They do not encode photographs.

### 1. Check and freeze

```bash
py=.venv/bin/python
cfg=configs/experiments/native.yaml
common=(--root . --config "$cfg")
build=(scripts/preprocess.py build "${common[@]}" --device cuda --workers 1)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

```bash
"$py" scripts/preprocess.py freeze "${common[@]}" --device cuda --authorization research_v1 --dry-run
"$py" "${build[@]}" --dry-run
df -h data/preprocessed
```

Expect `fragment_individual`, `proposal_union_v1`, two historical FAIL values and 200 reusable predictions. The build preview should show 5,050 images. The real freeze must print the same protocol digest as the preview. The handover preview produced `b12d4c33dc0ecf973b6af28b6aa4f4cbe48530f39b98fbc478c7e6d6c9b12ca5`.

```bash
"$py" scripts/preprocess.py freeze "${common[@]}" --device cuda --authorization research_v1
```

### 2. Estimate compressed storage, then build all views

```bash
"$py" "${build[@]}" --sample-per-class 2
df -h data/preprocessed
```

This writes 16 reusable training cases and no complete index. Compare `projected_dataset_GiB` with available space. The estimate assumes similar encoded bytes per native pixel. Leave room for variation, temporary files and checkpoints. The handover dry run observed about 187 GiB free. Uncompressed equivalents are 144.63 GiB for uncropped RGB alone, 262.75 GiB for all planes at a 20% mean crop fraction and 494.16 GiB at full-frame crops. Actual encoded size is unknown. If space is insufficient, arrange more storage before continuing. Preserve all older caches.

```bash
"$py" "${build[@]}"
```

This single command writes uncropped, cropped and segmented lossless PNGs, full-frame masks and descriptors. Begin with one worker to limit native-image memory. Workers share a serialized inference path.

### 3. Monitor in a second terminal

Run this from the same repository root. The count covers committed 32-character sample IDs. The builder also prints progress every 50 samples. Stop this monitor with Ctrl+C in its own terminal.

```bash
watch -n 30 'v=native_union_v1
find "data/preprocessed/records/$v" -maxdepth 1 -name "????????????????????????????????.json" | wc -l
du -sh data/preprocessed/*/"$v"
df -h data/preprocessed
nvidia-smi'
```

### 4. Resume only if interrupted

After the first process exits, restore the setup variables from step 1 and repeat the exact build. Completed records are checked and reused. Matching orphan PNGs are reused atomically. Conflicting files fail closed. No cleanup, force flag or new freeze is required.

```bash
"$py" "${build[@]}"
```

### 5. Verify before classification

```bash
"$py" scripts/verify_dataset.py "${common[@]}" --workers 1
```

Require 5,050 images and the same index digest and fallback count as the completed build. Keep the verification output. If interrupted, repeat the verification command.

### 6. Profile throughput and GPU allocation

```bash
for variant in A0 A6
do
  for size in 384 512
  do
    "$py" scripts/experiments.py profile "${common[@]}" --model-preset configs/models/seedra.yaml \
      --training --set "model.variant=$variant" --set "data.size=$size" || break 2
  done
done
```

This manual profile uses random parameters and synthetic inputs at the configured microbatch, accumulation and BF16 precision. It uses one warmup AdamW update followed by two measured updates, with no dataset, experiment records or checkpoints. Inspect `samples_per_second`, `peak_allocated_bytes` and `peak_reserved_bytes` before launching real jobs. Allow memory headroom. These rates exclude file loading and transforms. Real epoch throughput and peak allocation appear in each run's `history.json`.

### 7. Preview and manually start the first comparison

The example scopes the existing staged matrix to the six A0 ConvNeXt-DINO representation runs, all three views at 384 and 512, seed 42. It uses the runbook's reserved calibration policy for comparability with `available.yaml`. This leaves 530 validation images for model selection, 111 for calibration and 116 for assessment within the same 757 validation assignments. Keep this setting consistent in later comparisons. The original matrix without the override uses the full validation set for selection.

```bash
first=(scripts/experiments.py matrix --root . --spec configs/experiments/staged.yaml \
  --stage representation --set training.calibration_fraction=0.15)
"$py" "${first[@]}" --dry-run
```

Confirm the six entries have a real native cache digest. The following command starts real development training only when the operator runs it. It uses the pinned local ConvNeXt-DINO weights. A repeated invocation skips completed matching runs and resumes matching interrupted runs with committed checkpoints.

```bash
"$py" "${first[@]}" --execute-approved-spec --allow-weights
"$py" scripts/experiments.py status --root .
```

This sequence stops before any additional matrix stages, hyperparameter study or confirmatory evaluation.
