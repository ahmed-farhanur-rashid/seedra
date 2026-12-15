# SEEDRA production and classification runbook

15 December 2026 · [Methods](methodology.md) · [Exact training rows](experiment_matrix.md) · [Figures](figures/README.md)

The owner authorized the frozen automatic method for research. **Both historical decisions remain FAIL.** The original mask-only crop retained 69.9974% on `05da22a2`. The revised crop contained 62/64 independent rectangles. The two lower-edge shortfalls (19 and 6 pixels) plausibly concern excess reference margins, with uncertain detached fragments and possible unrecognized tissue loss. Improved crop extent cannot recover excluded tissue on a segmented image. Preserve the underlying [segmentation](segmentation_verification.md) and [crop](independent_box_validation.md) evidence and [authorization rationale](methodology.md#3-segmentation-and-crop-evidence).

The [research_v2 authorization](../configs/production/research_v2.json) binds the original locks, validation evidence, candidate implementation, weights, proposal localization, configuration, audited dataset and revised classification assignments. It retains the digest of [research_v1](../configs/production/research_v1.json). The pixel cache namespace stays `native_union_v1`. The protocol identity changes with the new split and authorization. There was no previous complete native cache here. The old 512 cache and 200 reusable development predictions remain intact. Leave `development.yaml` and `development_frozen_v1` in place for historical evidence.

## Consolidated manual sequence

Use Bash at the checkout root. Run one block at a time. A nonzero exit, unexpected count, missing digest, unapproved download, insufficient disk or GPU memory means **stop and investigate**. Never edit locks, manifests, receipts or access ledgers to continue. Repeat step 1 after reopening the shell. Each step assumes all preceding mandatory checks have passed. Stop at each indicated review. The two final-access commands require a separate decision even if every preceding step succeeds.

### 1. Check the environment and define session commands

Requires Python 3.12, the existing editable CLI, Bash, jq, uv and a BF16-capable CUDA GPU. Use the activated shared environment from the `seedra` repository root. Do not sync dependencies into the shared installation.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${XDG_CACHE_HOME:-$HOME/.cache}/hsn/matplotlib"
py=python
h=hsn
base=(--root . --config configs/experiments/native.yaml)
seedra=("${base[@]}" --model-preset configs/models/seedra.yaml)
freeze=(offline freeze "${base[@]}" --device cuda --authorization research_v2)
build=(offline build "${base[@]}" --device cuda --workers 1)
study=(tune "${seedra[@]}" --spec configs/experiments/search.yaml)
hsn_matrix() { "$h" matrix --root . --spec configs/experiments/staged.yaml --stage "$@"; }
hsn_run() { hsn_matrix "$@" --execute-approved-spec --allow-weights; }
hsn_report() { "$h" stage-results --root . --execute-approved-spec "$@"; }
hsn_post() { "$h" postprocess --root . --run-id "${rid:?select a run}" --spec "configs/experiments/$1.yaml" --execute-approved-spec "${@:2}"; }
set -o pipefail
jq --version
uv lock --check --offline
"$h" --help
"$py" - <<'PY'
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

Proceed when the lock matches, CLI lists `stage-results` and the terminal shows 19 matching pins and the device. Repeat to recheck. The shared environment has an unrelated TorchCAM 0.4.1 constraint on NumPy below 2 (installed 2.5.2). Keep the project pins unchanged.

#### Relocating the checkout

The launcher should use the shared environment's own interpreter path. The editable import finder and installation metadata point to the physical checkout. After another move, check that `.venv` still links to the intended shared environment, then refresh just this distribution from the new root. This is a one-time repair per move. No source or manifest edits are needed.

```bash
shared=$(realpath -e .venv) &&
  test -L .venv &&
  test "$shared" = "$(realpath -e "${VIRTUAL_ENV:?}")" &&
  "$shared/bin/uv" pip install --python "$shared/bin/python" --offline --no-deps \
    --no-build-isolation --reinstall-package hybridseednet --editable . &&
  hash -r &&
  python -I -c 'from pathlib import Path; import src; assert Path(src.__file__).resolve() == Path("src/__init__.py").resolve()' &&
  hsn data freeze --root . --config configs/experiments/native.yaml --dry-run
```

Resolve the environment directory before appending `bin/python`. Resolving the Python symlink itself would select the system interpreter. The local package build uses the shared environment's existing setuptools and wheel. Never rewrite historical report paths or change digests to accommodate a move.

### 2. Validate partitions and authorization

Requires the private manifests, historical studies and local model pins. These are metadata, file digest and synthetic math checks. They neither redraw the split nor score human references.

```bash
"$h" data freeze "${base[@]}" --dry-run
"$py" -m pytest -q tests/test_final_protocol.py -k 'real_split or seedra_freeze or staged_budget or default_no'
sha256sum --quiet -c outputs/reports/segmentation_v1/verification-2026-12-14/SHA256SUMS
sha256sum --quiet -c outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/SHA256SUMS
```

Require `published=true` for `data/splits/classification_v2/{split.csv,split.json}`, four passed checks without skips, silent successful archive checks, counts 3,787/505/758, groups 3,698/488/484 and zero crossed groups. The split fingerprint is `23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7`. [Aggregate manifest](classification_v2.json). Repeat on interruption. On a restored checkout missing only this new bundle, the deterministic publication command is `"$h" data freeze "${base[@]}"`. Never regenerate the original historical split. Proceed to live binding checks.

### 3. Preview preprocessing and storage

```bash
"$h" "${freeze[@]}" --dry-run
"$h" "${build[@]}" --dry-run
df -h data/preprocessed
```

The live binding check reads historical receipts, configuration and weights. Require `research_v2` digest `81a280068703ad73dde0206a428f1fe9f35f5f765558883d510fe619080c7da9`, `fragment_individual`, `proposal_union_v1`, 0.10 padding, both FAIL decisions, 200 cached predictions and 5,050 inputs. The observed protocol SHA-256 was `8c50df9df06184548680c5e14962b2b2b6b93d593d39c9bc101261db6f545e9c`. No writes. Repeat freely. **Review before freezing.**

### 4. Publish the preprocessing protocol

Requires matching step 3 output and the operator's decision to proceed.

```bash
"$h" "${freeze[@]}"
```

Check the same protocol digest and `authorization.json` and `protocol.json` in `data/preprocessed/records/native_union_v1/`. Rerun the same command if interrupted. A conflicting protocol must be investigated. Proceed to the small sample.

### 5. Estimate encoded size on training images

```bash
"$h" "${build[@]}" --sample-per-class 2
df -h data/preprocessed models
```

Expect `training_sample=16`, committed reusable PNGs and records, with no complete index yet. Repeat to resume. **Stop to review** `projected_dataset_GiB` against free space. The estimate extrapolates compressed bytes per native pixel. Uncompressed equivalents are 144.63 GiB for uncropped RGB, 262.75 GiB for all planes at 20% mean area and 494.16 GiB for full-frame crops. Handover free space was about 187 GiB. Allow for compression variation, temporary writes, downloaded weights and checkpoints (roughly 1.31 GiB per 88M-parameter run, about 50 GiB for 38 such runs before overhead). Preserve old artifacts. Expand storage first if necessary.

### 6. Generate all representations

Requires sufficient disk and GPU memory. One worker bounds native-image memory. The supported range is 1–16. Inference is serialized.

```bash
"$h" "${build[@]}"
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
"$h" offline verify "${base[@]}" --workers 1
```

Require matching count, fallbacks and index digest. The verifier checks source hashes, lossless decoded pixels, geometry, aligned masks, regions and descriptors. It publishes `records/native_union_v1/verified.json` against the complete index. Repeat verification if interrupted. **Stop on discrepancies.** The engineering receipt leaves both scientific FAIL decisions unchanged.

### 8. Profile GPU memory and throughput

Requires the target training GPU. These synthetic profiles use random parameters, BF16 and the configured accumulation, one warmup and two measured optimizer updates. There is no data I/O or saved checkpoint.

```bash
for variant in A0 A6; do
  for size in 384 512; do
    "$h" profile "${seedra[@]}" --training --set "model.variant=$variant" --set "data.size=$size" || break 2
  done
done
```

Require four JSON results with positive `samples_per_second`, `peak_allocated_bytes` and `peak_reserved_bytes`. Repeat to recover. **Review memory headroom** before training. A batch or accumulation change creates a different comparison protocol. Actual loader throughput and peak memory appear in training history.

### 9. Stage 1 — representation and resolution

Requires verified cache, reviewed profiles, the pinned DINOv3 ConvNeXt-Base weights and the operator's training decision. Preview first.

```bash
"$py" scripts/fetch_encoder.py --root . --model convnext_dino
hsn_matrix representation --dry-run | jq '{full_training_runs,runs:[.runs[]|{label,seed,native_cache}]}'
```

Check six A0 seed-42 entries with the verified index digest. The local weight checker validates the existing file in `outputs/pretrained/`. If missing, review its license and use the explicit online fetch pattern in step 11. Run one row or the six sequentially.

```bash
hsn_run representation --label convnext_dino-A0-uncropped-384
```

```bash
hsn_run representation
"$h" status --root .
```

**Recovery for all training stages.** Repeat the exact `hsn_run` command after the previous writer exits. The suite skips completed matching identities, resumes committed checkpoints and begins a new run if no checkpoint was committed. A repeated full stage after the individual row will reuse that row. Do not change code, runtime, weights, cache or settings mid-stage. Check `outputs/runs/<id>/{metadata,state,history,events}.json` and `models/<encoder>/<id>/{best,last}.pt`. Require `completed` for each expected row. The suite time cap is 604,800 seconds per invocation. To resume just one run shown as resumable, use this alternative.

```bash
read -rp 'Interrupted run ID > ' interrupted
"$h" resume --root . --run-id "$interrupted" --dry-run
"$h" resume --root . --run-id "$interrupted"
```

Proceed to reporting upon completion. All stage previews accept a single `--label` from their matrix, or multiple such flags for a subset.

### 10. Stage 1 — aggregate raw validation results

Requires six completed identities for the current source and configuration.

```bash
"$h" stage-results --root . --stage representation --dry-run
hsn_report --stage representation
```

Require exactly one completed run per planned row. The collector computes missing validation predictions from best checkpoints, reuses matching cached predictions and writes `outputs/reports/stages/<digest>/{summary.json,runs.csv,arms.csv}`. Check six arms and 505 selection samples per run. Curves are in each run's `curves/`, validation results in `evaluations/val-*/`. The report uses raw probabilities. Repeat the command on interruption. An ambiguous row requires review. **Review macro-F1, exact accuracy, class and attribute performance, calibration, fallback behavior and cost before stage 2.**

### 11. Stage 2 — matched backbone comparisons

Requires completed stage 1 review. Check [licenses and pins](research_runbook.md#5-encoders-checkpoints-and-transforms) before downloading the three additional encoders. The environment override applies only to the fetch processes. Repeat the loop to reuse already verified files.

```bash
for model in convnext_v2 swinv2_base maxvit_base; do
  env HF_HUB_OFFLINE=0 "$py" scripts/fetch_encoder.py --root . --model "$model" || break
done
hsn_matrix backbones --dry-run | jq '.runs[]|{label,seed,native_cache}'
```

Verify three provenance receipts under `outputs/pretrained/` and ten rows. Run sequentially and use the step 9 and 10 recovery and output rules.

```bash
hsn_run backbones && hsn_report --stage backbones
```

Require ten arms, 505 examples each. **Review the matched comparisons.** The selectable menu can be inspected without starting additional rows.

```bash
"$h" matrix --root . --spec configs/experiments/available.yaml --dry-run | jq '.runs[]|{label,model,variant,resolution}'
```

### 12. Stage 3 — SEEDRA and ablations

Requires reviewed stages 1–2. Use the A0 results already collected. Check 14 rows and only one relative background arm. The individual A6 command is optional before the complete suite.

```bash
hsn_matrix evidence --dry-run | jq '.runs[]|{label,background:.configuration.data.background_descriptors}'
hsn_run evidence --label convnext_dino-A6-segmented-384
```

```bash
hsn_run evidence && hsn_report --stage evidence
```

Check 14 completed rows and per-arm results as in steps 9–10. Resume by repeating the same commands. **Review the evidence comparisons** and decide whether to skip search. Additional supported formulations are available as previews, without any extra budget. For example, these show the two direct-joint A0 controls and the generic stage-query aggregation control.

```bash
for mode in joint joint_aux; do
  hsn_matrix representation --label convnext_dino-A0-segmented-384 --set "model.mode=$mode" --dry-run
done
hsn_matrix evidence --label convnext_dino-A6-segmented-384 --set model.variant=stage_queries --dry-run
```

For any explicitly substituted row, freeze the revised matrix separately and use the same `--spec` for training and stage reports. The built-in collector uses the precise reference identities.

### 13. Stage 4 — optional Optuna

Skip unless a matched search budget has been chosen. Example for A6 segmented 384, after stage 3 review.

```bash
"$h" "${study[@]}" --dry-run
```

Require eight trials, five epochs per trial, four GPU-hours, selection-validation macro-F1 and zero full runs. Use equal budgets and distinct study names for different bases on the same encoder. Only after the decision to spend this budget run the next command.

```bash
"$h" "${study[@]}" --execute-approved-spec --allow-weights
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
hsn_matrix confirmation "${selected[@]}" --dry-run | jq '.runs[]|{label,seed}'
hsn_run confirmation "${selected[@]}" && hsn_report "${selected[@]}"
"$h" status --root .
```

Two new rows per selected arm (43 and 44). The report deliberately omits the stage filter to include 42. Require `arms.csv` with seeds 42,43,44 and sample SD per arm. Resume as in steps 9–10 using the same labels. **Stop and record the selection** including configuration, seeds, checkpoint hashes, comparison plan and whether supplementary temperature fitting is wanted. Per approved finalist use its actual ID from `runs.csv`.

```bash
read -rp 'Selected completed run ID > ' rid
final=final
"$h" final-checkpoint --root . --run-id "$rid"
```

The preview is read-only. Retain the printed intent, ensure the split matches step 2 and the holdout digest is `91f2252fe1503a820ea0805625cd6f0e27b098dd614f0c159896dc276f7fbb90`. **Optional only**, after selection and before test access, fit on all 505 validation records.

```bash
hsn_post temperature && final=temperature_final
```

Check `evaluations/val-*/temperature/{fit.json,fit.sha256.json}` and the `calibrated-*/provenance.json` tag `in_sample_reused_validation`. Repeat the same command to check or recover the fit. On shell restart restore the run ID and the chosen final spec. No temperature is required for the raw path.

### 15. Stage 6 — separately authorized confirmatory evaluation

**Stop here without explicit authorization.** With the final ID and policy from step 14, preview the plan. It should contain `test` by default, or `test, calibrated_test` for the already fitted supplement.

```bash
"$h" postprocess --root . --run-id "${rid:?}" --spec "configs/experiments/${final:?}.yaml" --dry-run
```

Only after separate authorization of that exact intent, register and execute it once.

```bash
"$h" final-checkpoint --root . --run-id "${rid:?}" --authorize-test &&
  hsn_post "${final:?}" --authorize-test
```

Check `outputs/confirmatory/{allowlist.json,access.jsonl}` and `outputs/runs/<id>/evaluations/test-*/`. Require all 758 examples with the approved checkpoint digest. The ledger consumes access before inference. If a valid completed receipt exists, rerunning the postprocess command reuses cached predictions. If access was consumed without a complete receipt, **stop for review**. Never clear or duplicate the ledger. Proceed only to reporting and archival.

### 16. Calibration, statistical analysis and export

Requires completed runs. Raw calibration and uncertainty are automatically exported with validation and any authorized final evaluation. If the optional fit was chosen, step 15 also applied its existing temperatures. Do not fit after accessing final results. This paired example uses the prespecified stage 1 validation contrast at 384. It can also be run before final access. The code excludes test evaluations from paired development comparisons.

```bash
stage1=$(hsn_report --stage representation | jq -er .output)
left=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-uncropped-384")|.evaluation' "$stage1/summary.json")
right=$(jq -er '.runs[]|select(.label=="convnext_dino-A0-cropped-384")|.evaluation' "$stage1/summary.json")
export_dir=$(mktemp -d outputs/reports/export-XXXXXXXX)
"$h" compare --root . --left "$left" --right "$right" --vary view > "$export_dir/paired.json" &&
  cp "$stage1"/{summary.json,runs.csv,arms.csv} "$export_dir/" &&
  printf '%s\n' "$export_dir"
find "outputs/runs/${rid:?}/evaluations" -name metrics.json -o -name report.md
```

Inspect paired deltas (cropped minus uncropped), 1,000 group draws, 95% intervals, per-class and per-attribute metrics. Per-run evaluations store `metrics.json`, `metrics.csv`, `predictions.json`, `predictions.csv`, `evaluation.json`, `report.md` and figures, including reliability and risk–coverage. Optional scaled comparisons live under `calibrated-*/{raw,calibrated}/`. Validation reuse makes fitted validation calibration descriptive. Keep identifiable predictions and paths private. Repeat the export into a fresh directory after interruption. Archive the original evidence, checkpoints, study IDs, receipts, per-seed reports and source snapshot. **Stop after reporting.**
