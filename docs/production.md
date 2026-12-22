# SEEDRA production and classification runbook

22 December 2026 · [Methods](methodology.md) · [Exact training rows](experiment_matrix.md) · [Figures](figures/README.md)

The owner authorized the frozen automatic method for research. **Both historical decisions remain FAIL.** The original mask-only crop retained 69.9974% on `05da22a2`. The revised crop contained 62/64 independent rectangles. The two lower-edge shortfalls (19 and 6 pixels) plausibly concern excess reference margins, with uncertain detached fragments and possible unrecognized tissue loss. Improved crop extent cannot recover excluded tissue on a segmented image. Preserve the underlying [segmentation](segmentation_verification.md) and [crop](independent_box_validation.md) evidence and [authorization rationale](methodology.md#3-segmentation-and-crop-evidence).

The [research_v2 authorization](../configs/production/research_v2.json) binds the original locks, validation evidence, candidate implementation, weights, proposal localization, configuration, audited dataset and revised classification assignments. It retains the digest of [research_v1](../configs/production/research_v1.json). The pixel cache namespace stays `native_union_v1`. The protocol identity changes with the new split and authorization. There was no previous complete native cache here. The old 512 cache and 200 reusable development predictions remain intact. Leave `development.yaml` and `development_frozen_v1` in place for historical evidence.

## Script interface

The Python import and distribution names are both `seedra`. Implementation stays in `src/`. The pipeline scripts use the current directory as their default root. Pass `--root PATH` for another project. The [migration record](script_migration.md) gives the unchanged scientific identities and the new training source digest. Archived commands reproduce the historical record only. Use this sequence for current work.

| Script under `scripts/` | Responsibility |
|---|---|
| `audit_dataset.py` | Inventory, relocation checks and partition publication |
| `preprocess.py` and `verify_dataset.py` | Protocol freeze, build, sample and integrity verification |
| `profile.py` | Synthetic profiling, bounded development loading and scratch recovery |
| `train.py` and `resume.py` | One fit and recovery |
| `run_experiments.py` | Sequential planned runs and status |
| `tune.py` | Bounded development search |
| `evaluate.py` | Individual evaluation, prediction, scheduled reports and final checkpoint authorization |
| `analyze_results.py` | Stage summaries, curves, calibration, paired results, errors and classical controls |
| `segmentation.py` and `crop_validation.py` | Historical study operations, already complete |

## Consolidated manual sequence

Use Bash at the checkout root. Run one block at a time. A nonzero exit, unexpected count, missing digest, unapproved download, insufficient disk or GPU memory means **stop and investigate**. Never edit locks, manifests, receipts or access ledgers to continue. Repeat step 1 after reopening the shell. Each step assumes all preceding mandatory checks have passed. Stop at each indicated review. The two final-access commands require a separate decision even if every preceding step succeeds.

### 1. Check the environment and package

Requires Python 3.12, the editable `seedra` package, Bash, jq, uv and a BF16-capable CUDA GPU. Use the activated shared environment from the `seedra` repository root. Do not sync dependencies into the shared installation.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${XDG_CACHE_HOME:-$HOME/.cache}/seedra/matplotlib"
set -o pipefail
jq --version
uv lock --check --offline
python scripts/run_experiments.py --help
python - <<'PY'
import sys, tomllib, torch
from importlib.metadata import version
from packaging.requirements import Requirement
assert sys.version_info[:2] == (3, 12)
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
pins = p["dependencies"] + sum((p["optional-dependencies"][k] for k in ("dev","search","segmentation")), [])
for r in map(Requirement, pins):
    assert version(r.name) in r.specifier, r
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(len(pins), torch.__version__, torch.cuda.get_device_name())
PY
```

Proceed when the lock matches, matrix help lists `--stage` and the terminal shows 19 matching pins and the device. Repeat to recheck. The shared environment has an unrelated TorchCAM 0.4.1 constraint on NumPy below 2 (installed 2.5.2). Keep the project pins unchanged.

#### Relocating the checkout

The editable import finder and installation metadata point to the physical checkout. After another move, check that `.venv` still links to the intended shared environment, then refresh just this distribution from the new root. This is a one-time repair per move. No source or manifest edits are needed.

```bash
shared=$(realpath -e .venv) &&
  test -L .venv &&
  test "$shared" = "$(realpath -e "${VIRTUAL_ENV:?}")" &&
  "$shared/bin/uv" pip install --python "$shared/bin/python" --offline --no-deps \
    --no-build-isolation --reinstall-package seedra --editable . &&
  hash -r &&
  python -I -c 'from pathlib import Path; import seedra; assert Path(seedra.__file__).resolve() == Path("src/__init__.py").resolve()' &&
  python scripts/audit_dataset.py freeze --config configs/experiments/native.yaml --dry-run
```

Resolve the environment directory before appending `bin/python`. Resolving the Python symlink itself would select the system interpreter. This command installs only the editable `seedra` distribution, without creating a command-line executable. The local package build uses the shared environment's existing setuptools and wheel. Never rewrite historical report paths or change digests to accommodate a move.

### 2. Validate partitions and authorization

Requires the private manifests, historical studies and local model pins. These are metadata, file digest and synthetic math checks. They neither redraw the split nor score human references.

```bash
python scripts/audit_dataset.py freeze --config configs/experiments/native.yaml --dry-run
python -m pytest -q tests/test_final_protocol.py -k 'real_split or seedra_freeze or staged_budget or default_no'
sha256sum --quiet -c outputs/reports/segmentation_v1/verification-2026-12-14/SHA256SUMS
sha256sum --quiet -c outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/SHA256SUMS
```

Require `published=true` for `data/splits/classification_v2/{split.csv,split.json}`, four passed checks without skips, silent successful archive checks, counts 3,787/505/758, groups 3,698/488/484 and zero crossed groups. The split fingerprint is `23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`. [Aggregate manifest](classification_v2.json). Repeat on interruption. On a restored checkout missing only this new bundle, the deterministic publication command is `python scripts/audit_dataset.py freeze --config configs/experiments/native.yaml`. Never regenerate the original historical split. Proceed to live binding checks.

### 3. Preview preprocessing and storage

```bash
python scripts/preprocess.py freeze --config configs/experiments/native.yaml --device cuda --authorization research_v2 --dry-run
python scripts/preprocess.py build --config configs/experiments/native.yaml --device cuda --workers 1 --dry-run
df -h data/preprocessed
```

The live binding check reads historical receipts, configuration and weights. Require `research_v2` digest `81a280068703ad73dde0206a428f1fe9f35f5f765558883d510fe619080c7da9`, `fragment_individual`, `proposal_union_v1`, 0.10 padding, both FAIL decisions, 200 cached predictions and 5,050 inputs. The observed protocol SHA-256 was `8c50df9df06184548680c5e14962b2b2b6b93d593d39c9bc101261db6f545e9c`. No writes. Repeat freely. **Review before freezing.**

### 4. Publish the preprocessing protocol

Requires matching step 3 output and the operator's decision to proceed.

```bash
python scripts/preprocess.py freeze --config configs/experiments/native.yaml --device cuda --authorization research_v2
```

Check the same protocol digest and `authorization.json` and `protocol.json` in `data/preprocessed/records/native_union_v1/`. Rerun the same command if interrupted. A conflicting protocol must be investigated. Proceed to the small sample.

### 5. Estimate encoded size on training images

```bash
python scripts/preprocess.py build --config configs/experiments/native.yaml --device cuda --workers 1 --sample-per-class 2
df -h data/preprocessed models
```

Expect `training_sample=16`, committed reusable PNGs and records, with no complete index yet. Repeat to resume. **Stop to review** `projected_dataset_GiB` against free space. The estimate extrapolates compressed bytes per native pixel. Uncompressed equivalents are 144.63 GiB for uncropped RGB, 262.75 GiB for all planes at 20% mean area and 494.16 GiB for full-frame crops. Handover free space was about 187 GiB. Allow for compression variation, temporary writes, downloaded weights and checkpoints (roughly 1.31 GiB per 88M-parameter run, about 50 GiB for 38 such runs before overhead). Preserve old artifacts. Expand storage first if necessary.

### 6. Generate all representations

Requires sufficient disk and GPU memory. One worker bounds native-image memory. The supported range is 1–16. Inference is serialized.

```bash
python scripts/preprocess.py build --config configs/experiments/native.yaml --device cuda --workers 1
```

Monitor independently in a second terminal at the same root. Ctrl+C there ends only the monitor.

```bash
watch -n 30 'v=native_union_v1
find "data/preprocessed/records/$v" -maxdepth 1 -name "????????????????????????????????.json" | wc -l
du -sh data/preprocessed/*/"$v"
df -h data/preprocessed
nvidia-smi'
```

Require 5,050 records, the three `{uncropped,cropped,segmented}/native_union_v1` PNG trees, `masks/native_union_v1` and `records/native_union_v1/index.json` below `data/preprocessed`. Keep the printed fallback count and index hash. After any interruption wait for the writer to exit, then repeat the build command. It checks committed records and reuses matching partial PNGs. Proceed to verification.

### 7. Verify the complete dataset

```bash
python scripts/verify_dataset.py --config configs/experiments/native.yaml --workers 1
```

Require matching count, fallbacks and index digest. The verifier checks source hashes, lossless decoded pixels, geometry, aligned masks, regions and descriptors. It publishes `records/native_union_v1/verified.json` against the complete index. Repeat verification if interrupted. **Stop on discrepancies.** The engineering receipt leaves both scientific FAIL decisions unchanged.

### 8. Development checks before any substantive fit

#### 8a. Measure shortcut controls and fallback rates

Requires the verified cache. The six logistic probes fit on training rows and score the selection validation rows. Save the directory printed by the command. Inspect `development_fallbacks` in its `metrics.json` by partition and class for both failed segmentation and full-frame crop fallback. Keep every sample. The `mask_only` key means mask-validity-only (one binary flag).

```bash
python scripts/analyze_results.py controls --config configs/experiments/native.yaml
du -sh data/preprocessed/*/native_union_v1
df -h data/preprocessed outputs models
```

#### 8b. Measure and freeze the loader setting

Use the same seeded training order across views and settings. Each invocation times 20 batches after one warmup. Repeat short measurements to identify variation. Compare the sample-order hashes, samples per second, median batch wait, startup cost and memory pressure. These timings exclude model work and cannot establish GPU utilization. Watch `free -h` and `nvidia-smi` during the relevant checks.

```bash
for view in uncropped segmented; do
  for workers in 0 2 4; do
    python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml \
      --set model.variant=A0 --set "data.view=$view" --set "training.workers=$workers" --loader-batches 20 || break 2
  done
done
```

**Stop for the measured decision.** Record the observations and set `training.workers` once under `training` in `configs/experiments/native.yaml` to the selected integer. Keep that file fixed across the matrix, profiles, collector and any resumes. The resolved value enters run and paired-comparison identities. Preprocessing concurrency in steps 3–7 is independent of this choice. Confirm the selected value and retain the configuration digest before continuing.

```bash
python scripts/train.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --show-config | jq '{workers:.configuration.training.workers,fingerprint}'
sha256sum configs/experiments/native.yaml
```

#### 8c. Deterministic BF16 and GPU memory

Use the target GPU. These profiles use random parameters, one warmup and two measured optimizer updates, without real images or persistent checkpoints. The first loop covers both ends of the DINOv3 comparison. Run the second before stage 2. Check remaining stage 3 variants before their fits. Stop on unsupported deterministic kernels, invalid loss, memory pressure or missing measurements. Record throughput, peak allocated and reserved bytes and device details. Reconcile available space using measured sizes. Changing batch or accumulation requires a separate protocol decision.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for variant in A0 A6; do
  for size in 384 512; do
    python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --training --set "model.variant=$variant" --set "data.size=$size" || break 2
  done
done
```

```bash
for model in convnext_v2 swinv2_base maxvit_base; do
  python scripts/profile.py --model-preset "configs/models/$model.yaml" --config configs/experiments/native.yaml --training || break
done
python scripts/profile.py --model-preset configs/models/convnext_v2.yaml --config configs/experiments/native.yaml --set data.size=512 --training
```

```bash
for variant in A1 A2 A3 A4 A5; do
  python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --training --set "model.variant=$variant" || break
done
python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --training --set model.variant=A5 --set data.size=512
for stream in D M P; do
  python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --training --set "model.remove=[$stream]" || break
done
python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --training --set data.view=cropped --set data.background_descriptors=true
```

#### 8d. Bounded real-cache recovery check

Before stage 1, use verified weights, one accumulated training update and one validation batch. The probe saves a temporary pending checkpoint, restores model, optimizer and RNG, and checks exact validation replay. It uses the shared step and checkpoint code without running an epoch, publishing a study run or fitting calibration. It does not simulate an entire scheduler resume. The temporary directory is removed on normal exit. Record the measured checkpoint bytes, require one update, identical replay and finite validation NLL, and review disk usage again before committing to fits.

```bash
python scripts/fetch_encoder.py --root . --model convnext_dino
python scripts/profile.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --set model.variant=A0 --set data.view=uncropped --scratch-recovery --allow-weights
df -h data/preprocessed outputs models
```

### 9. Stage 1 — representation and resolution

Requires verified cache, completed step 8a–8d checks for this stage, reviewed profiles, the pinned DINOv3 ConvNeXt-Base weights and the operator's training decision. Preview first.

```bash
python scripts/fetch_encoder.py --root . --model convnext_dino
python scripts/run_experiments.py --stage representation --dry-run | jq '{full_training_runs,runs:[.runs[]|{label,seed,native_cache}]}'
```

Check six A0 seed-42 entries with the verified index digest. The local weight checker validates the existing file in `outputs/pretrained/`. If missing, review its license and use the explicit online fetch pattern in step 11. Run one row or the six sequentially.

```bash
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage representation --label convnext_dino-A0-uncropped-384
```

```bash
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage representation
python scripts/run_experiments.py --status
```

**Recovery for all training stages.** Repeat the exact `python scripts/run_experiments.py` command after the previous writer exits. The suite skips completed matching identities, resumes committed checkpoints and begins a new run if no checkpoint was committed. A repeated full stage after the individual row will reuse that row. Do not change code, runtime, weights, cache or settings mid-stage. Check `outputs/runs/<id>/{metadata,state,history,events}.json` and `models/<encoder>/<id>/{best,last}.pt`. Require `completed` for each expected row. The suite time cap is 604,800 seconds per invocation. To resume just one run shown as resumable, use this alternative.

```bash
read -rp 'Interrupted run ID > ' interrupted
python scripts/resume.py --run-id "$interrupted" --dry-run
python scripts/resume.py --run-id "$interrupted"
```

Proceed to reporting upon completion. All stage previews accept a single `--label` from their matrix, or multiple such flags for a subset.

#### Single configuration outside the matrix runner

The following direct command previews the existing segmented A6 384 seed-42 row from step 12. Use it in place of that row only at the appropriate stage. Remove `--dry-run` and pass `--allow-weights` only after reviewing completion status. Individual training creates a new run. The matrix executor checks for matching completed or interrupted runs automatically. Use `--show-config` to validate only configuration layers.

```bash
python scripts/train.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --dry-run
```

### 10. Stage 1 — aggregate raw validation results

Requires six completed identities for the current source and configuration.

```bash
python scripts/analyze_results.py stage-results --stage representation --dry-run
python scripts/analyze_results.py stage-results --execute-approved-spec --stage representation
```

Require exactly one completed run per planned row. The collector computes missing validation predictions from best checkpoints, reuses matching cached predictions and writes `outputs/reports/stages/<digest>/{summary.json,runs.csv,arms.csv}`. Check six arms and 505 selection samples per run. Curves are in each run's `curves/`, validation results in `evaluations/val-*/`. The report uses raw probabilities. For an individual completed run, inspect validation readiness with `python scripts/evaluate.py --run-id "$rid" --partition val --dry-run`. Removing `--dry-run` writes a new evaluation. The scheduled approach above reuses an existing matching receipt. Repeat the command on interruption. An ambiguous row requires review. **Review macro-F1, exact accuracy, class and attribute performance, calibration, fallback behavior and cost before stage 2.**

### 11. Stage 2 — matched backbone comparisons

Requires completed stage 1 review and step 8c profiles for all affected encoders. Check [licenses and pins](research_runbook.md#5-encoders-checkpoints-and-transforms) before downloading the three additional encoders. The environment override applies only to the fetch processes. Repeat the loop to reuse already verified files.

```bash
for model in convnext_v2 swinv2_base maxvit_base; do
  env HF_HUB_OFFLINE=0 python scripts/fetch_encoder.py --root . --model "$model" || break
done
python scripts/run_experiments.py --stage backbones --dry-run | jq '.runs[]|{label,seed,native_cache}'
```

Verify three provenance receipts under `outputs/pretrained/` and ten rows. Run sequentially and use the step 9 and 10 recovery and output rules.

```bash
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage backbones && python scripts/analyze_results.py stage-results --execute-approved-spec --stage backbones
```

Require ten arms, 505 examples each. **Review the matched comparisons.** The selectable menu can be inspected without starting additional rows.

```bash
python scripts/run_experiments.py --spec configs/experiments/available.yaml --dry-run | jq '.runs[]|{label,model,variant,resolution}'
```

### 12. Stage 3 — SEEDRA and ablations

Requires reviewed stages 1–2 and step 8c profiles for all affected variants. Use the A0 results already collected. Check 14 rows and only one relative background arm. The individual A6 command is optional before the complete suite.

```bash
python scripts/run_experiments.py --stage evidence --dry-run | jq '.runs[]|{label,background:.configuration.data.background_descriptors}'
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage evidence --label convnext_dino-A6-segmented-384
```

```bash
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage evidence && python scripts/analyze_results.py stage-results --execute-approved-spec --stage evidence
```

Check 14 completed rows and per-arm results as in steps 9–10. Resume by repeating the same commands. **Review the evidence comparisons** and decide whether to skip search. Additional supported formulations are available as previews, without any extra budget. For example, these show the two direct-joint A0 controls and the generic stage-query aggregation control.

```bash
for mode in joint joint_aux; do
  python scripts/run_experiments.py --stage representation --label convnext_dino-A0-segmented-384 --set "model.mode=$mode" --dry-run
done
python scripts/run_experiments.py --stage evidence --label convnext_dino-A6-segmented-384 --set model.variant=stage_queries --dry-run
```

For any explicitly substituted row, freeze the revised matrix separately and use the same `--spec` for training and stage reports. The built-in collector uses the precise reference identities.

### 13. Stage 4 — optional Optuna

Skip unless a matched search budget has been chosen. Example for A6 segmented 384, after stage 3 review.

```bash
python scripts/tune.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --spec configs/experiments/search.yaml --dry-run
```

Require eight trials, five epochs per trial, four GPU-hours, selection-validation macro-F1 and zero full runs. Use equal budgets and distinct study names for different bases on the same encoder. Only after the decision to spend this budget run the next command.

```bash
python scripts/tune.py --model-preset configs/models/seedra.yaml --config configs/experiments/native.yaml --spec configs/experiments/search.yaml --execute-approved-spec --allow-weights
```

Check `outputs/studies/development_tpe-convnext_dino/{protocol.json,study.sqlite3,best.yaml}` and linked run IDs. Repeat with the same settings to resume the remaining budget. Orphan running trials become failed and consume trial slots. A study without completed trials may have no winner. **Stop to review.** The winner does not automatically replace a staged row or authorize another full fit. A tuned finalist needs a separately allocated matched schedule with seed 42 and its repeats.

### 14. Stage 5 — selected additional seeds and model freeze

Requires a recorded choice of unchanged finalists after stage 3 or step 13. The default matrix offers four segmented 384 arms. Select only approved labels. For example, to repeat A6 and its A0 control use the first array. Replace it with the second assignment only if all four are selected.

```bash
selected=(--label convnext_dino-A0-segmented-384 --label convnext_dino-A6-segmented-384)
```

```bash
selected=(--label convnext_dino-A0-segmented-384 --label convnext_dino-A5-segmented-384 --label convnext_dino-A6-segmented-384 --label convnext_v2-A0-segmented-384)
```

```bash
python scripts/run_experiments.py --stage confirmation "${selected[@]}" --dry-run | jq '.runs[]|{label,seed}'
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage confirmation "${selected[@]}" && python scripts/analyze_results.py stage-results --execute-approved-spec "${selected[@]}"
python scripts/run_experiments.py --status
```

Two new rows per selected arm (43 and 44). The report deliberately omits the stage filter to include 42. Require `arms.csv` with seeds 42,43,44 and sample SD per arm. Resume as in steps 9–10 using the same labels. **Stop and record the selection** including configuration, seeds, checkpoint hashes, comparison plan and whether supplementary temperature fitting is wanted.

For each selected checkpoint, use its actual ID from the development report. **Choose exactly one policy per run and role.** Raw only is the default. Record the selected seeds and planned contrasts. No current finalist or access is implied by these examples.

```bash
read -rp 'Selected completed run ID > ' rid
policy=(--analysis-policy raw_only)
final=final
```

For the optional supplement only, fit after selection on the 505 reused validation rows. Check the `in_sample_reused_validation` label. If there are multiple validation evaluations the schedule stops. Use the specific row from the selection report and the explicit calibration commands instead. Never select a fit by directory order.

```bash
python scripts/evaluate.py --spec configs/experiments/temperature.yaml --run-id "${rid:?}" --execute-approved-spec
```

```bash
read -rp 'Exact selected validation evaluation directory relative to root > ' val
python scripts/analyze_results.py calibrate --validation "${val:?}" &&
  python scripts/analyze_results.py calibrate --validation "$val" --apply-to "$val" &&
  policy=(--analysis-policy raw_and_calibrated --validation "$val") &&
  final=temperature_final
```

For either policy, preview and retain the exact intent. Confirm the run, best checkpoint SHA-256, seed, split, holdout digest `91f2252fe1503a820ea0805625cd6f0e27b098dd614f0c159896dc276f7fbb90` and any fit and receipt hashes. The registered primary analyses use image-weighted accuracy and fixed-class macro-F1, group resampling and descriptive removal of the five largest groups. See [methods](methodology.md#9-evaluation-uncertainty-and-reproducibility).

```bash
python scripts/evaluate.py --final-checkpoint --run-id "${rid:?}" "${policy[@]}" --dry-run
python scripts/evaluate.py --run-id "${rid:?}" --spec "configs/experiments/${final:?}.yaml" --dry-run
```

### 15. Stage 6 — separately authorized confirmatory evaluation

**Stop without explicit approval of the entire family.** After approval, register every selected checkpoint before evaluating any. Repeat the registration block with the reviewed run and matching policy array for each member. Verify the entire allowlist against the saved previews. Registration is append-only. A conflicting policy or legacy authority stops execution.

```bash
python scripts/evaluate.py --final-checkpoint --run-id "${rid:?}" "${policy[@]}" --authorize-test
jq . outputs/confirmatory/allowlist.json
```

Only once the family is complete, use each registered ID with its matching spec (`final` or `temperature_final`). The first ledger entry seals the family. The calibrated schedule verifies its exact existing fit. No new fits or policy changes can follow access.

```bash
python scripts/evaluate.py --spec "configs/experiments/${final:?}.yaml" --run-id "${rid:?}" --execute-approved-spec --authorize-test
```

Verify one ledger entry per checkpoint, 758 predictions per final report, and matching access, staged and published digests. If reporting fails after staging, use the following report-only command. It never starts inference, loads images, profiles the model or fits temperatures. A recovered report explicitly omits the profile. Repeat the matching schedule for an authorized calibrated supplement after raw recovery.

```bash
python scripts/evaluate.py --recover-test-report --run-id "${rid:?}" --authorize-test
```

Preserve `outputs/confirmatory/{allowlist.json,access.jsonl}`, private `outputs/runs/<id>/staging/<access hash>/` and `evaluations/test-*/`. **If access was consumed without complete valid staging, stop for review.** Missing predictions cannot be recovered by this path. Never reset the ledger. The application lock protects ordinary execution paths and assumes trusted local artifact storage.

### 16. Calibration, statistical analysis and export

Requires completed runs. Raw calibration and uncertainty are automatically exported with validation and any authorized final evaluation. If the optional fit was chosen, step 15 also applied its existing temperatures. Do not fit after accessing final results. This paired example uses the prespecified stage 1 validation contrast at 384. It can also be run before final access. The code excludes test evaluations from paired development comparisons.

```bash
stage1=$(python scripts/analyze_results.py stage-results --execute-approved-spec --stage representation | jq -er .output)
left=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-uncropped-384")|.evaluation' "$stage1/summary.json")
right=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-cropped-384")|.evaluation' "$stage1/summary.json")
export_dir=$(mktemp -d outputs/reports/export-XXXXXXXX)
python scripts/analyze_results.py compare --left "$left" --right "$right" --vary view > "$export_dir/paired.json" &&
  cp "$stage1"/{summary.json,runs.csv,arms.csv} "$export_dir/" &&
  printf '%s\n' "$export_dir"
find "outputs/runs/${rid:?}/evaluations" -name metrics.json -o -name report.md
```

Inspect paired deltas (cropped minus uncropped), 1,000 group draws, 95% intervals, per-class and per-attribute metrics. Per-run evaluations store `metrics.json`, `metrics.csv`, `predictions.json`, `predictions.csv`, `evaluation.json`, `report.md` and figures, including reliability and risk–coverage. Optional scaled comparisons live under `calibrated-*/{raw,calibrated}/`. Validation reuse makes fitted validation calibration descriptive. Keep identifiable predictions and paths private. Repeat the export into a fresh directory after interruption. Archive the original evidence, checkpoints, study IDs, receipts, per-seed reports and source snapshot. **Stop after reporting.**
