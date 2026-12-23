# SEEDRA runbook

[Methods](methodology.md) · [Experiment matrix](experiments.md) · [Evidence and limitations](evidence.md)

Use the Python scripts from the root of a prepared checkout. The Python distribution and import package are both named `seedra`. Paths default to the current directory. Pass `--root PATH` to select another checkout.

The full workflow requires the private catalog, frozen partitions, original study receipts, archived checksums and pinned weights. Keep private records in place. The historical split reconstruction reads `no-upload/agent-reviews/results/`. Preserve the original `development_frozen_v1` bundle alongside `classification_v2`. The [research authorization](../configs/production/research_v2.json) retains the two failed checks and permits the specified classification study.

## Edit and preview

Edit [study.yaml](../configs/study.yaml) once for shared settings. For example, `training.lr` sets the head learning rate and `training.backbone_lr` sets the encoder rate. [experiments.yaml](../configs/experiments.yaml) lists the 39 active 512 × 512 comparisons under five stages (`baseline`, `backbones`, `evidence`, `proposed`, `removals`), all with seed 42 and `background_descriptors=false`. There are no conditional repeats or extra training seeds in the active schedule. The optional menu reuses a scheduled row wherever the settings match.

```bash
python scripts/run_experiments.py --dry-run | jq '{count:.full_training_runs, rows:[.runs[]|{label,seed,resolution,stage}]}'
python scripts/run_experiments.py --stage proposed --label convnext_dino-A6-segmented-512 --dry-run
```

On an interactive terminal, training renders a rate-limited Rich progress table on stderr showing stage/row, model/view, epoch, phase, batch progress, phase and session elapsed time, phase ETA, ETA to the epoch cap (from recent completed epochs including checkpoint writes; labelled as approximate on resume), throughput, loss, joint accuracy, validation macro-F1, best epoch, patience, learning rates, peak allocated VRAM and host load. Stdout stays pure JSON. Redirected stderr stays plain epoch lines. Set `SEEDRA_PROGRESS=0` to force plain stderr output on a terminal.

Check `configuration` in the single preview and each suite row. Both previews read partition metadata. A pending cache makes the training fingerprint provisional until step 7. For one-off checks, direct scripts accept explicit `--set section.field=value` arguments. The suite accepts only its declared comparisons. Record a meaningful outcome once in [trial notes](experiments.md#trial-notes).

Inspect an earlier run after editing the recipe with `python scripts/train.py --show-config --run-id "$rid"`. Evaluation and resumption read that run’s verified metadata. Stage reports match the current plan by full identity. A changed recipe or source can exclude old runs from aggregation. Resume an interrupted run by ID in its compatible environment.

Keep `configs/segmentation.yaml`, the four locks and approvals under `configs/production/`, the historical split input `configs/experiments/development.yaml` and the checksum-bound `configs/models/seedra.yaml` unchanged. The latter two are evidence only. A learning-rate change creates a distinct training identity while leaving the offline recipe intact. Changes to protected data, segmentation or crop settings require separate review.

## Script interface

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
  python scripts/audit_dataset.py freeze --dry-run
```

Resolve the environment directory before appending `bin/python`. Resolving the Python symlink itself would select the system interpreter. This command installs only the editable `seedra` distribution, without creating a command-line executable. The local package build uses the shared environment's existing setuptools and wheel. Never rewrite historical report paths or change digests to accommodate a move.

### 2. Validate partitions and authorization

Requires the private manifests, historical studies and local model pins. These are metadata, file digest and synthetic math checks. They neither redraw the split nor score human references.

```bash
python scripts/audit_dataset.py freeze --dry-run
python -m pytest -q tests/test_final_protocol.py -k 'real_split or seedra_freeze or staged_budget or default_no'
sha256sum --quiet -c outputs/reports/segmentation_v1/verification-2026-12-14/SHA256SUMS
sha256sum --quiet -c outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/SHA256SUMS
```

Require `published=true` for `data/splits/classification_v2/{split.csv,split.json}`, four passed checks without skips, silent successful archive checks, counts 3,787/505/758, groups 3,698/488/484 and zero crossed groups. The split fingerprint is `23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`. [Aggregate manifest](classification_v2.json). Repeat on interruption. On a restored checkout missing only this new bundle, the deterministic publication command is `python scripts/audit_dataset.py freeze`. Never regenerate the original historical split. Proceed to live binding checks.

### 3. Preview preprocessing and storage

```bash
python scripts/preprocess.py freeze --device cuda --authorization research_v2 --dry-run
python scripts/preprocess.py build --device cuda --workers 1 --dry-run
df -h data/preprocessed
```

The live binding check reads historical receipts, configuration and weights. Require `research_v2` digest `81a280068703ad73dde0206a428f1fe9f35f5f765558883d510fe619080c7da9`, `fragment_individual`, `proposal_union_v1`, 0.10 padding, both FAIL decisions, 200 cached predictions and 5,050 inputs. The observed protocol SHA-256 was `8c50df9df06184548680c5e14962b2b2b6b93d593d39c9bc101261db6f545e9c`. No writes. Repeat freely. **Review before freezing.**

### 4. Publish the preprocessing protocol

Requires matching step 3 output and the operator's decision to proceed.

```bash
python scripts/preprocess.py freeze --device cuda --authorization research_v2
```

Check the same protocol digest and `authorization.json` and `protocol.json` in `data/preprocessed/records/native_union_v1/`. Rerun the same command if interrupted. A conflicting protocol must be investigated. Proceed to the small sample.

### 5. Estimate encoded size on training images

```bash
python scripts/preprocess.py build --device cuda --workers 1 --sample-per-class 2
df -h data/preprocessed models
```

Expect `training_sample=16`, committed reusable PNGs and records, with no complete index yet. Repeat to resume. **Stop to review** `projected_dataset_GiB` against free space. The estimate extrapolates compressed bytes per native pixel. Uncompressed equivalents are 144.63 GiB for uncropped RGB, 262.75 GiB for all planes at 20% mean area and 494.16 GiB for full-frame crops. Handover free space was about 187 GiB. Allow for compression variation, temporary writes, downloaded weights and checkpoints (roughly 1.31 GiB per 88M-parameter run, about 51 GiB for 39 such runs before overhead). Preserve old artifacts. Expand storage first if necessary.

### 6. Generate all representations

Requires sufficient disk and GPU memory. One worker bounds native-image memory. The supported range is 1–16. Inference is serialized.

```bash
python scripts/preprocess.py build --device cuda --workers 1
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
python scripts/verify_dataset.py --workers 1
```

Require matching count, fallbacks and index digest. The verifier checks source hashes, lossless decoded pixels, geometry, aligned masks, regions and descriptors. It publishes `records/native_union_v1/verified.json` against the complete index. Repeat verification if interrupted. **Stop on discrepancies.** The engineering receipt leaves both scientific FAIL decisions unchanged.

### 8. Development checks before any substantive fit

#### 8a. Measure shortcut controls and fallback rates

Requires the verified cache. The six logistic probes fit on training rows and score the selection validation rows. Save the directory printed by the command. Inspect `development_fallbacks` in its `metrics.json` by partition and class for both failed segmentation and full-frame crop fallback. Keep every sample. The `mask_only` key means mask-validity-only (one binary flag).

```bash
python scripts/analyze_results.py controls
du -sh data/preprocessed/*/native_union_v1
df -h data/preprocessed outputs models
```

#### 8b. Measure and freeze the loader setting

Use the same seeded training order across views and settings. Each invocation times 20 batches after one warmup. Repeat short measurements to identify variation. Compare the sample-order hashes, samples per second, median batch wait, startup cost and memory pressure. These timings exclude model work and cannot establish GPU utilization. Watch `free -h` and `nvidia-smi` during the relevant checks.

```bash
for view in uncropped segmented; do
  for workers in 0 2 4; do
    python scripts/profile.py \
      --set model.variant=A0 --set "data.view=$view" --set "training.workers=$workers" --loader-batches 20 || break 2
  done
done
```

**Stop for the measured decision.** Record the observations and set `training.workers` once under `training` in `configs/study.yaml` to the selected integer. Keep that file fixed across the matrix, profiles, collector and any resumes. The resolved value enters run and paired-comparison identities. Preprocessing concurrency in steps 3–7 is independent of this choice. Confirm the selected value and retain the configuration digest before continuing.

```bash
python scripts/train.py --show-config | jq '{workers:.configuration.training.workers,fingerprint}'
sha256sum configs/study.yaml
```

#### 8c. Deterministic BF16 and GPU memory

Use the target GPU. These profiles use random parameters, one warmup and two measured optimizer updates, without real images or persistent checkpoints. The first loop covers both ends of the DINOv3 comparison. Run the second before stage 2. Check remaining stage 3 variants before their fits. Stop on unsupported deterministic kernels, invalid loss, memory pressure or missing measurements. Record throughput, peak allocated and reserved bytes and device details. Reconcile available space using measured sizes. Changing batch or accumulation requires a separate protocol decision.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for model in convnext_dino convnext_v2 dinov3_vit_base maxvit_base; do
  python scripts/profile.py --training --set "model.name=$model" --set model.variant=A0 --set data.size=512 --set model.pretrained=false || break
done
for variant in A1 A2 A3 A4 A5 A6; do
  python scripts/profile.py --training --set "model.variant=$variant" --set data.size=512 --set model.pretrained=false || break
done
```

> **Measured synthetic random-init profiles (RTX 5070 Ti, 15.47 GiB usable, BF16, deterministic, batch 8 × accumulation 4, excludes dataset I/O — not real epoch timings):**
> - `convnext_dino` A0: 71.48 img/s, 6.61 GiB peak allocated
> - `convnext_v2` A0: 30.65 img/s, 10.67 GiB peak allocated
> - `dinov3_vit_base` A0: 64.39 img/s, 4.95 GiB peak allocated
> - `maxvit_base` A0: **CUDA out of memory** at batch 8 (14.16 GiB allocated by PyTorch, 14.48 GiB incl. non-PyTorch; other processes ~280 MiB). With CLI-only diagnostic override `batch=4, accumulation=8` (same effective batch 32), `maxvit_base` A0 fit at 21.09 img/s and 10.13 GiB peak allocated. The scheduled rows remain unchanged at batch 8; running them requires a separate protocol decision (e.g., batch 4 × accumulation 8 or a larger GPU) and measurement before launch.
> - `convnext_dino` A1–A6: A1 70.99 img/s (7.01 GiB), A2 58.03 (7.51 GiB), A3 67.40 (7.01 GiB), A4 69.86 (7.01 GiB), A5 56.89 (7.52 GiB), A6 56.81 (7.52 GiB)
> - `convnext_dino` A6 removals: −D 65.49 img/s (6.76 GiB), −M 58.86 (7.49 GiB), −P 57.20 (7.52 GiB)
>
> **Measured 20-batch training loader rates at 512 px (8 workers, excludes GPU compute):** `uncropped` 32.27 img/s (warmup 13.79 s), `cropped` 149.17 img/s (11.97 s), `segmented` 165.81 img/s (11.93 s). Note the earlier 57.39 img/s (random weights, 512) and 27.11 img/s (384) figures are not active 512 epoch measurements.

#### 8d. Bounded real-cache recovery check

Before stage 1, use verified weights, one accumulated training update and one validation batch. The probe saves a temporary pending checkpoint, restores model, optimizer and RNG, and checks exact validation replay. It uses the shared step and checkpoint code without running an epoch, publishing a study run or fitting calibration. It does not simulate an entire scheduler resume. The temporary directory is removed on normal exit. Record the measured checkpoint bytes, require one update, identical replay and finite validation NLL, and review disk usage again before committing to fits.

```bash
python scripts/fetch_encoder.py --model convnext_dino
python scripts/profile.py --set model.variant=A0 --set data.view=uncropped --scratch-recovery --allow-weights
df -h data/preprocessed outputs models
```

### 9. Active 512 × 512 study execution (39 fits)

Requires verified cache, completed step 8 checks, reviewed profiles, the pinned weights for each encoder you run and the operator's decision to start. Only `convnext_dino` weights are verified locally; fetch `convnext_v2`, `dinov3_vit_base` and `maxvit_base` manually after reviewing [licenses and pins](experiments.md#encoder-references) before running `--stage backbones`.

```bash
python scripts/run_experiments.py --dry-run | jq '{count:.full_training_runs, rows:[.runs[]|{label,seed,resolution,stage}]}'
python scripts/run_experiments.py --stage proposed --label convnext_dino-A6-segmented-512 --dry-run
```

Start with the full A6 segmented fit by label, then run the remainder of `proposed` (which reuses the completed label by fingerprint). Other stage names are `baseline`, `backbones`, `evidence` and `removals`.

```bash
python scripts/run_experiments.py --stage proposed --label convnext_dino-A6-segmented-512 --execute-approved-spec --allow-weights
python scripts/run_experiments.py --stage proposed --execute-approved-spec --allow-weights
python scripts/run_experiments.py --status
python scripts/analyze_results.py stage-results --stage proposed --dry-run
python scripts/analyze_results.py stage-results --stage proposed --execute-approved-spec
```

**Planning estimate (assumptions, not observed full-epoch timings):** 10 `convnext_dino` uncropped runs at 3–4 min/epoch, 20 cropped/segmented `convnext_dino` runs at 1.5–2.25 min/epoch, and 9 other-backbone runs at 2–5 min/epoch. That yields 78–130 min for one epoch across all 39 fits, or 26–43.3 hours for 20 epochs across the full grid (excluding setup, downloads, profiling, interruptions and reporting). Replace these assumptions with observed epoch durations as soon as real runs complete.

**Recovery for all training stages.** Repeat the exact `python scripts/run_experiments.py` command after the previous writer exits. The suite skips completed matching identities, resumes committed checkpoints and begins a new run if no checkpoint was committed. A repeated full stage after the individual row will reuse that row. Do not change code, runtime, weights, cache or settings mid-stage. Check `outputs/runs/<id>/{metadata,state,history,events}.json` and `models/<encoder>/<id>/{best,last}.pt`. Require `completed` for each expected row. The suite time cap is 604,800 seconds per invocation. To resume just one run shown as resumable, use this alternative.

```bash
read -rp 'Interrupted run ID > ' interrupted
python scripts/resume.py --run-id "$interrupted" --dry-run
python scripts/resume.py --run-id "$interrupted"
```

Note that `train.py --resume "$interrupted"` accepts the same run ID. Proceed to reporting upon completion. All stage previews accept one or more `--label` arguments.

#### Single configuration outside the matrix runner

The following direct command previews the default `convnext_dino` A6 segmented 512 seed-42 configuration. Use it in place of that row only deliberately. Individual training creates a new run; the matrix executor checks for matching completed or interrupted runs automatically. Use `--show-config` to validate the recipe without the dataset.

```bash
python scripts/train.py --dry-run
```

### 10. Aggregate raw validation results

Requires completed identities for every planned row in the selected stage (3 for `baseline`, 9 for `backbones`, 15 for `evidence`, 3 for `proposed`, 9 for `removals`).

```bash
python scripts/analyze_results.py stage-results --stage baseline --dry-run
python scripts/analyze_results.py stage-results --execute-approved-spec --stage baseline
```

Require exactly one completed run per planned row. The collector computes missing validation predictions from best checkpoints, reuses matching cached predictions and writes `outputs/reports/stages/<digest>/{summary.json,runs.csv,arms.csv}`. Check 505 selection samples per run, the separately reported `joint_accuracy_goal_0_90` flag, and the `seed_policy` notice for single-seed arms. Curves are in each run's `curves/`, validation results in `evaluations/val-*/`. The report uses raw probabilities. For an individual completed run, inspect validation readiness with `python scripts/evaluate.py --run-id "$rid" --partition val --dry-run`. Removing `--dry-run` writes a new evaluation. Repeat the command on interruption. An ambiguous row requires review.

### 11. Fetch remaining encoder weights before `backbones`

Review [licenses and pins](experiments.md#encoder-references) before downloading the three additional encoders. Only `convnext_dino` is pre-verified in this checkout.

> **Blocker for `maxvit_base` rows at batch 8:** In synthetic random-init profiling under deterministic BF16 at 512 px, `maxvit_base` A0 ran out of memory at batch 8 (14.16 GiB allocated on the 16 GB RTX 5070 Ti). Its rows are kept unchanged in the 39-row schedule. Running them requires a separate protocol decision (e.g., `batch=4, accumulation=8`, which fit in diagnostic profiling at 10.13 GiB / 21.09 img/s, or a larger GPU) measured before launch.

```bash
for model in convnext_v2 dinov3_vit_base maxvit_base; do
  env HF_HUB_OFFLINE=0 python scripts/fetch_encoder.py --model "$model" || break
done
python scripts/run_experiments.py --stage backbones --dry-run | jq '.runs[]|{label,seed,native_cache}'
```

Verify three provenance receipts under `outputs/pretrained/` and nine rows. Run sequentially and use the step 9 and 10 recovery and output rules.

```bash
python scripts/run_experiments.py --execute-approved-spec --allow-weights --stage backbones && python scripts/analyze_results.py stage-results --execute-approved-spec --stage backbones
```

The optional menu can be inspected without starting additional rows.

```bash
python scripts/run_experiments.py --menu available --dry-run | jq '.runs[]|{label,model,variant,resolution}'
```

### 12. Remaining stages (`evidence`, `removals`) and optional controls

Preview and run `evidence` (15 rows) and `removals` (9 rows) using the same pattern as step 9. Additional supported formulations (including `background_descriptors=true` on unsegmented views, direct-joint A0 controls and `stage_queries`) remain available as unscheduled previews without changing the active 39-row matrix.

```bash
for mode in joint joint_aux; do
  python scripts/train.py --set model.variant=A0 --set "model.mode=$mode" --dry-run
done
python scripts/train.py --set model.variant=stage_queries --dry-run
```

These one-off previews do not change the schedule. Review and approve any substitution before changing the plan. The stage collector accepts only exact scheduled identities.

### 13. Optional Optuna (unscheduled)

Skip unless a matched search budget has been chosen. Example preview for A6 segmented 512.

```bash
python scripts/tune.py --dry-run
```

Require eight trials, five epochs per trial, four GPU-hours, selection-validation macro-F1 and zero full runs. Use equal budgets and distinct study names for different bases on the same encoder. Only after the decision to spend this budget run the next command.

```bash
python scripts/tune.py --execute-approved-spec --allow-weights
```

Check `outputs/studies/development_tpe-convnext_dino/{protocol.json,study.sqlite3,best.yaml}` and linked run IDs. Repeat with the same settings to resume the remaining budget. Orphan running trials become failed and consume trial slots. A study without completed trials may have no winner. **Stop to review.** The winner does not automatically replace a staged row or authorize another full fit. A tuned finalist needs a separately allocated matched schedule with seed 42 and its repeats.

### 14. Optional multi-seed confirmation and model freeze (unscheduled)

The active 39-row 512 × 512 schedule has **no** confirmation repeats. Multi-seed confirmation (e.g., seeds 43 and 44) requires explicitly updating [experiments.yaml](../configs/experiments.yaml) with a `confirmation:` block naming approved 512 px labels before running `--stage confirmation`. Do not imply training-seed stability from single-seed results.

Once finalists are selected from the development report, choose **exactly one policy per run and role** (raw only is the default). Record the selected seeds and planned contrasts. No current finalist or access is implied by these examples.

```bash
read -rp 'Selected completed run ID > ' rid
policy=(--analysis-policy raw_only)
final=final
```

For the optional supplement only, fit after selection on the 505 reused validation rows. Check the `in_sample_reused_validation` label. If there are multiple validation evaluations the schedule stops. Use the specific row from the selection report and the explicit calibration commands instead. Never select a fit by directory order.

```bash
python scripts/evaluate.py --report temperature --run-id "${rid:?}" --execute-approved-spec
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
python scripts/evaluate.py --run-id "${rid:?}" --report "${final:?}" --dry-run
```

### 15. Stage 6 — separately authorized confirmatory evaluation

**Stop without explicit approval of the entire family.** After approval, register every selected checkpoint before evaluating any. Repeat the registration block with the reviewed run and matching policy array for each member. Verify the entire allowlist against the saved previews. Registration is append-only. A conflicting policy or legacy authority stops execution.

```bash
python scripts/evaluate.py --final-checkpoint --run-id "${rid:?}" "${policy[@]}" --authorize-test
jq . outputs/confirmatory/allowlist.json
```

Only once the family is complete, use each registered ID with its matching report (`final` or `temperature_final`). The first ledger entry seals the family. The calibrated schedule verifies its exact existing fit. No new fits or policy changes can follow access.

```bash
python scripts/evaluate.py --report "${final:?}" --run-id "${rid:?}" --execute-approved-spec --authorize-test
```

Verify one ledger entry per checkpoint, 758 predictions per final report, and matching access, staged and published digests. If reporting fails after staging, use the following report-only command. It never starts inference, loads images, profiles the model or fits temperatures. A recovered report explicitly omits the profile. Repeat the matching schedule for an authorized calibrated supplement after raw recovery.

```bash
python scripts/evaluate.py --recover-test-report --run-id "${rid:?}" --authorize-test
```

Preserve `outputs/confirmatory/{allowlist.json,access.jsonl}`, private `outputs/runs/<id>/staging/<access hash>/` and `evaluations/test-*/`. **If access was consumed without complete valid staging, stop for review.** Missing predictions cannot be recovered by this path. Never reset the ledger. The application lock protects ordinary execution paths and assumes trusted local artifact storage.

### 16. Calibration, statistical analysis and export

Requires completed runs. Raw calibration and uncertainty are automatically exported with validation and any authorized final evaluation. If the optional fit was chosen, step 15 also applied its existing temperatures. Do not fit after accessing final results. This paired example uses the prespecified stage 1 validation contrast at 384. It can also be run before final access. The code excludes test evaluations from paired development comparisons.

```bash
stage1=$(python scripts/analyze_results.py stage-results --execute-approved-spec --stage baseline | jq -er .output)
left=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-uncropped-512")|.evaluation' "$stage1/summary.json")
right=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-cropped-512")|.evaluation' "$stage1/summary.json")
export_dir=$(mktemp -d outputs/reports/export-XXXXXXXX)
python scripts/analyze_results.py compare --left "$left" --right "$right" --vary view > "$export_dir/paired.json" &&
  cp "$stage1"/{summary.json,runs.csv,arms.csv} "$export_dir/" &&
  printf '%s\n' "$export_dir"
find "outputs/runs/${rid:?}/evaluations" -name metrics.json -o -name report.md
```

Inspect paired deltas (cropped minus uncropped), 1,000 group draws, 95% intervals, per-class and per-attribute metrics. Per-run evaluations store `metrics.json`, `metrics.csv`, `predictions.json`, `predictions.csv`, `evaluation.json`, `report.md` and figures, including reliability and risk–coverage. Optional scaled comparisons live under `calibrated-*/{raw,calibrated}/`. Validation reuse makes fitted validation calibration descriptive. Keep identifiable predictions and paths private. Repeat the export into a fresh directory after interruption. Archive the original evidence, checkpoints, study IDs, receipts, per-seed reports and source snapshot. **Stop after reporting.**


## Synthetic check

With the project installed, this example creates a temporary 40-image fixture, runs a one-epoch CPU smoke test and writes a validation report. It does not require the private dataset or grant access to it.

```bash
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python scripts/synthetic_smoke.py "$smoke_parent/project"
```

## Figure exports

```bash
python docs/figures/draw.py
```

The generator writes seven SVGs into `docs/figures/` and their PDF and 600 dpi PNG exports into `outputs/figures/`. The [figure captions](methodology.md#figures) accompany the SVGs. Use the vector files for the manuscript.
