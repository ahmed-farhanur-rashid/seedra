# SEEDRA

**SEEDRA** (*Seed Evidence-Driven Regional Attention*) is a reproducible RGB-only multi-attribute seed classification framework. From a single colour photograph, one network jointly predicts three binary attributes in canonical schema order — `license_status` (`licensed` / `unlicensed`), `crop_type` (`kumra` / `usta`), and `quality` (`good` / `bad`) — forming 8 joint classes (`0 = licensed kumra good` through `7 = unlicensed usta bad`).

Revised SEEDRA predicts its own foreground support internally via a lightweight multi-scale FPN mask head, derives differentiable interior/boundary bands via soft erosion, extracts FP32 Lab/HSV foreground colour moments directly from RGB with sample-dependent attribute-specific reliability gating, fuses multi-stage local-deviation, regional, and deep context tokens through 4-head cross-attention, and combines attribute-specific direct native-backbone linear heads with learnably gated evidence residuals. At inference time, it accepts an ordinary RGB image with **zero** SAM, cached mask, or external metadata dependency.

**Study status · 30 December 2026** — First 224×224 eight-model campaign (`seedra_224_burst_70_15_15_v1`) completed and archived cleanly under `models/archive/2026-12-30_campaign1_224_burst_70_15_15/`, `results/archive/2026-12-30_campaign1_224_burst_70_15_15/`, and `no-upload/archive/2026-12-30_campaign1_224_burst_70_15_15_review.zip`. Second 224×224 campaign (`seedra_224_burst_70_15_15_v2`) with SEEDRA gated residual classification + adaptive photometric gating and the locked 50-epoch / patience-12 / `2.5e-5` backbone-LR schedule is implemented, verified, and ready for manual execution via `python src/train.py`. Both earlier independent preprocessing checks (`segmentation_v1` and `proposal_union_v1 / independent_box_v1`) retain their historical FAIL decisions and are documented alongside the study.

![SEEDRA architecture](docs/figures/03-seedra.svg)

| Question | Where to look |
|---|---|
| Early controls and segmentation candidate scores | [Archived early experiments](results/archive/early-experiments/) |
| Evidence and design choices | [docs/evidence.md](docs/evidence.md) |
| Methods, equations, and editable diagrams | [docs/methodology.md](docs/methodology.md) |
| Experiment design and controls | [docs/experiments.md](docs/experiments.md) |
| Historical runbook | [docs/runbook.md](docs/runbook.md) |

---

## Data Split & Scope

Of **5,190** inventoried files, **5,050** are eligible after excluding **140** quarantined records.

| Split Version | Role | Train | Validation | Test (Internal) | Distinct Groups (Tr / Va / Te) | Fingerprint |
|---|---|---:|---:|---:|---|---|
| **`classification_v4_burst_70_15_15`** *(active in `src/train.py`)* | Active burst-grouped 70/15/15 split (76 capture-burst super-groups, exact HiGHS MILP) | **3,535** (70.0%) | **757** (15.0%) | **758** (15.0%) | `17 / 32 / 27` burst super-groups | `119b450c…` |
| `classification_v4_burst_grouped` *(archived)* | Prior SA burst-grouped split (`data/splits/archive/`) | 3,958 (78.4%) | 546 (10.8%) | 546 (10.8%) | `26 / 21 / 29` burst super-groups | `11bfdbac…` |
| `classification_v3_70_15_15` *(archived)* | Prior DCT pHash similarity-only 70/15/15 split | 3,535 (70.0%) | 757 (15.0%) | 758 (15.0%) | `3,453 / 733 / 484` | `04c1d75e…` |
| `classification_v2` *(frozen parent)* | Parent protocol for `native_union_v1` | 3,787 (75.0%) | 505 (10.0%) | 758 (15.0%) | `3,698 / 488 / 484` | `23fb2b5a…` |

- `classification_v4_burst_70_15_15` keeps all **76 indivisible, class-pure capture-burst super-groups** intact (byte/pixel duplicates + 64-bit DCT perceptual hash `d == 0` + consecutive `IMG_<n>` filename runs with `gap <= 1` within class and EXIF calendar day + same-class same-day 64-bit DCT perceptual hash `d <= 4`), allocated deterministically via SciPy HiGHS MILP to exact **3,535 / 757 / 758** (`>= 15` per class in every partition, `>= 50%` per class in training, `>= 2` validation groups in all 8 classes).
- **Direct crossing & overlap disclosures:** `0` byte duplicates, `0` pixel duplicates, `0` DCT pHash `d == 0` crossings, `0` same-class same-day DCT pHash `d <= 4` crossings (`1` same-class cross-day + `35` cross-class = `36` total DCT pHash crossings), `0` same-day adjacent-frame crossings, and **`1` all-day adjacent-frame crossing** (`licensed/usta/bad/IMG_3041` on `2026-04-18 23:58` in `val` vs. `IMG_3042` on `2026-04-19 00:00` in `train` across midnight). Historical preprocessing references (`264` total) overlap partitions (`143` train / `60` val / `61` internal test), so this internal test is **not** a session-independent or untouched confirmatory holdout.
- **Independent external test:** The upcoming **200** independently collected photographs remain completely outside this manifest, preprocessing, normalization, validation, and checkpoint selection, reserved for one locked comparison of all 8 frozen models.
- Historical splits (`classification_v2`, `classification_v3_70_15_15`, archived `classification_v4_burst_grouped`) and the prior seven-model test ledger (`outputs/confirmatory/access.jsonl`, 7 closed events) remain completely untouched. This campaign performs no test inference and reports internal development validation results with class-stratified whole-group bootstrap intervals (conditional on sampled groups, single seed `42`).
- Aggregate counts for the parent split are published in [docs/classification_v2.json](docs/classification_v2.json). Primary images, specimen-level records, annotations, and checkpoints remain private.
- Source predictions reflect the recorded dataset labels; external out-of-lab generalization on unseen cameras/surfaces remains a stated limitation requiring fresh external data.

---

## Eight-Model 224×224 Matched-Baselines Suite (Campaign 2: `seedra_224_burst_70_15_15_v2`)

All eight models train at `224 × 224`, `BF16`, deterministic CUDA, AdamW (backbone LR `2.5e-5`, head LR `5e-4`, weight decay `0.03`), effective batch `32` (`4 × 8`), max `50` epochs (cosine LR over full 50 epochs with `7.5%` warmup), early-stopping patience `12`, seed `42`, under identical keyed crop-first pre-normalization RGB draws (50% cropped / 50% segmented selected first, followed by an independent 50% intact protection gate per view), inverse-square-root joint-class weighting, and independently scheduled cosine-decayed signed-magnitude Grad-CAM background supervision (`0.05` original fallback / `0.025` crop / `0.0` segmented → exact `0.0` at epoch 30 and `0.0` thereafter with no rebound, resolution-scaled `2 px` dilation). Validation uses deterministic cached cropped RGB with automatic full-frame fallback (all 757 validation images retained). Only `seedra` adds the learned FPN foreground head (`0.1` auxiliary mask loss), attribute-specific gated residual readout, and post-LayerNorm adaptive photometric reliability gating. Archived Campaign 1 artifacts remain preserved separately under `results/archive/2026-12-30_campaign1_224_burst_70_15_15/` and `models/archive/2026-12-30_campaign1_224_burst_70_15_15/`.

| Order | `--model` Key | Model | Encoder Key | Head | Normalization (`mean` / `std`) |
|---:|---|---|---|---|---|
| 1 | `seedra` | Full revised SEEDRA (`gated_residual_adaptive_photometry_v2`) | `convnext_tiny` | Direct native heads + gated FPN/residual/regional cross-attn + adaptive FP32 `P` | ImageNet (`bicubic`) |
| 2 | `convnext_tiny` | ConvNeXt-Tiny *(backbone-matched baseline)* | `convnext_tiny` | 3 binary linear heads | ImageNet (`bicubic`) |
| 3 | `densenet201` | DenseNet-201 | `densenet201` | 3 binary linear heads | ImageNet (`bicubic`) |
| 4 | `resnet50` | ResNet-50 | `resnet50` | 3 binary linear heads | ImageNet (`bicubic`) |
| 5 | `tf_efficientnetv2_s` | EfficientNetV2-S | `tf_efficientnetv2_s` | 3 binary linear heads | `0.5 / 0.5` (`bicubic`) |
| 6 | `deit_small_patch16_224` | DeiT-Small | `deit_small_patch16_224` | 3 binary linear heads | ImageNet (`bicubic`) |
| 7 | `swin_tiny_patch4_window7_224` | Swin-Tiny (V1) | `swin_tiny_patch4_window7_224` | 3 binary linear heads | ImageNet (`bicubic`) |
| 8 | `maxvit_tiny_tf_224` | MaxViT-Tiny | `maxvit_tiny_tf_224` | 3 binary linear heads | ImageNet (`bicubic`) |

---

## Repository Layout

```text
seedra/
├── configs/                  # Canonical study recipe, experiments plan, frozen production locks
├── docs/                     # Methodology, evidence, runbook, editable SVG figures
├── src/
│   ├── train.py              # Unified CLI entry point for all 8 models
│   ├── data/
│   │   ├── split_burst.py    # Deterministic burst-grouped v4 split & verified native_union_v1 binding
│   │   ├── split70.py        # Historical 70/15/15 split derivation (preserved for provenance)
│   │   └── augment.py        # Permanent toggleable augmentations, mixed-view sampler, donor bank & diagnostics
│   ├── models/
│   │   ├── revised_seedra.py # SEEDRA + 7 matched baselines, multi-architecture CAM, HF export & RGB predictor
│   │   ├── registry.py       # Pinned timm encoder registry (frozen)
│   │   └── pins.py           # Exact Hugging Face revisions & SHA-256 digests
│   ├── training/
│   │   ├── campaign.py       # 8-model queue runner, batch policy prober, evaluation, REPORT.md & review ZIP
│   │   ├── dashboard.py      # Graphical Rich Live training dashboard
│   │   └── plots.py          # Training curve & confusion matrix plots
│   ├── crop/                 # Localization & crop validation
│   ├── segmentation/         # SAM candidate generation & scoring
│   └── evaluation/           # Metrics, calibration, paired group bootstrap
├── scripts/                  # Core reusable data, weight-fetch, preprocessing & analysis utilities
├── models/<model_key>/       # HuggingFace-ready model.safetensors, config.json, README.md + checkpoints/
├── results/<model_key>/      # Per-model config.yaml, epoch_log.csv, val_metrics.json, predictions, diagnostics, PNGs
│                             # Top-level results/{summary.csv, summary.json, split_audit.json, batch_policy.json, REPORT.md}
├── outputs/                  # Gitignored local runtime caches, pinned pretrained weights & sealed audit ledgers
└── tests/                    # Full automated test suite
```

---

## Reproducibility

### 1. Environment Setup

Requires **Python 3.12** and an NVIDIA CUDA GPU supporting BF16 (verified on RTX 5070 Ti, 16 GiB).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# Optional extras (only needed if re-running SAM segmentation, RAW decoding, or Optuna tuning):
# pip install -e ".[dev,segmentation,raw,search]"
```

### 2. Fetch Pinned Pretrained Encoders

All encoders are pinned by exact Hugging Face revision and SHA-256 digest in [src/models/pins.py](src/models/pins.py) and downloaded offline into `outputs/pretrained/`. Training runs strictly with `HF_HUB_OFFLINE=1`. Check upstream weight licenses before fetching.

```bash
# Required for SEEDRA (#1) and backbone-matched baseline (#2):
python scripts/fetch_encoder.py --model convnext_tiny

# Required for the six additional matched baselines (#3–#8):
python scripts/fetch_encoder.py --model densenet201
python scripts/fetch_encoder.py --model resnet50
python scripts/fetch_encoder.py --model tf_efficientnetv2_s
python scripts/fetch_encoder.py --model deit_small_patch16_224
python scripts/fetch_encoder.py --model swin_tiny_patch4_window7_224
python scripts/fetch_encoder.py --model maxvit_tiny_tf_224

# Dry-run any pin without downloading:
python scripts/fetch_encoder.py --model convnext_tiny --dry-run
```

### 3. Dataset Audit, Burst-Grouped v4 Split & Native Cache Verification

```bash
# Audit private dataset inventory & verify parent manifest/split:
python scripts/audit_dataset.py audit --verify-existing
python scripts/audit_dataset.py migration --dry-run

# Build or verify the frozen native_union_v1 PNG & mask cache:
python scripts/preprocess.py freeze --dry-run
python scripts/preprocess.py build --dry-run
python scripts/verify_dataset.py --device cuda

# Derive / verify the burst-grouped 70/15/15 split (classification_v4_burst_70_15_15) bound to native_union_v1:
python -c "from pathlib import Path; from seedra.data.split_burst import publish_split_burst, format_split_burst_report; print(format_split_burst_report(publish_split_burst(Path('.'))))"
```

*(Historical development-only preprocessing benchmark commands, preserved for auditability:)*

```bash
python scripts/segmentation.py status
python scripts/crop_validation.py score --dry-run
```

### 4. Preflight, Dry-Run & Isolated GPU Smoke Test

Before launching full training, check model status, preview the resolved plan (zero writes), or run the isolated scratch GPU smoke test across all 8 models (writes only to a temporary directory):

```bash
python src/train.py --status
python src/train.py --dry-run
python src/train.py --model seedra --dry-run
python src/train.py --smoke
```

### 5. Training & Resuming Models

Every command can also be invoked as `python -m seedra.train ...`. Repeating a command automatically skips completed compatible fits and resumes interrupted fits from the first uncommitted epoch while refusing silent restarts if the split, policy, or code identity changed.

```bash
# Train Full Revised SEEDRA alone (does not require fetching models #3–#8):
python src/train.py --model seedra

# Train all 8 models in canonical order (SEEDRA first):
python src/train.py

# Train any specific subset in order (e.g. primary comparison pair):
python src/train.py --model seedra convnext_tiny

# Explicitly require resuming an interrupted fit:
python src/train.py --model seedra --resume

# Re-run validation, BG-swap + photometric diagnostics, plots, REPORT.md, and review ZIP only:
python src/train.py --evaluate-only
```

#### Permanent Train-Time Augmentation & Loss Toggles

All train-time augmentations and loss terms are **ON by default** (50% cropped / 50% segmented selected first, followed by an independent 50% protected intact gate per view and keyed fixed-order transforms on the eligible half) and can be disabled individually via CLI flags:

```bash
python src/train.py --model seedra \
  --no-mixed-views \
  --no-rotation \
  --no-brightness \
  --no-contrast \
  --no-soft-shadow \
  --no-colour-jitter \
  --no-fg-color-norm \
  --no-grayscale \
  --no-class-weights \
  --no-cam \
  --no-mask-loss
```

Additional runtime overrides: `--epochs 50`, `--patience 12`, `--batch-size 4`, `--accum 8`, `--workers 8`, `--seed 42`, `--size 224`, `--models-dir PATH`, `--results-dir PATH`.

### 6. Standalone RGB Inference (HuggingFace Bundle)

Trained models export directly to `models/<model_key>/` (`model.safetensors`, `config.json`, `README.md`) and run on any colour photograph without SAM, masks, or dataset access:

```python
from pathlib import Path
from PIL import Image
from seedra.models.revised_seedra import load_rgb_predictor

predictor = load_rgb_predictor(Path("models/seedra"), device="cuda")
out = predictor(Image.open("example_seed.jpg"))
print(out["prediction"], out["derived_attributes"], out["binary_probabilities"])
```

### 7. Additional Analysis, Profiling & Verification Utilities

```bash
# Profile synthetic tensors / bounded training check:
python scripts/profile.py --training --dry-run

# Inspect legacy runs, errors, calibration, or classical baselines:
python scripts/analyze_results.py --help
python scripts/evaluate.py --help
python scripts/tune.py --dry-run

# Format, lint, and run the automated test suite:
ruff check src/ scripts/ tests/
pytest -q tests/test_matched_baselines.py tests/test_final_protocol.py tests/test_config.py tests/test_seedra.py tests/test_progress.py tests/test_scripts.py tests/test_engine.py tests/test_metrics.py
```

---

## Outputs & Review Artifacts

- **`models/<model_key>/`** — Upload-ready Hugging Face bundle (`model.safetensors`, `config.json`, `README.md`) with resumable training state isolated under `models/<model_key>/checkpoints/{best.pt, last.pt}`.
- **`results/<model_key>/`** — `config.yaml`, `epoch_log.csv` (including validation NLL), `history.json`, `val_metrics.json`, `val_predictions.csv`, `bg_swap_diagnostic.json`, `photometric_diagnostic.json`, `training_curve.png`, `confusion_matrix.png`, and atomic run state files.
- **`results/`** — Combined `summary.csv`, `summary.json`, `split_audit.json`, `batch_policy.json`, `study_settings.json`, and `REPORT.md`.
- **`no-upload/seedra-224-review.zip`** — Sanitized, SHA-256-manifested review archive excluding raw images, test IDs, model weights, and local home paths.
