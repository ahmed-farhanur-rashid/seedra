# SEEDRA

**SEEDRA** (*Seed Evidence-Driven Regional Attention*) is a reproducible RGB-only multi-attribute seed classification framework. From a single colour photograph, one network jointly predicts three binary attributes in canonical schema order — `license_status` (`licensed` / `unlicensed`), `crop_type` (`kumra` / `usta`), and `quality` (`good` / `bad`) — forming 8 joint classes (`0 = licensed kumra good` through `7 = unlicensed usta bad`).

**SEEDRA-v3** (`seedra_swin_v3`) pairs a hierarchical Swin-Tiny backbone (`swin_tiny_patch4_window7_224`) with a lightweight multi-scale FPN foreground mask head, differentiable soft-eroded interior/boundary regional evidence, FP32 Lab/HSV photometric evidence with sample-dependent reliability gating, multi-stage local-deviation + regional + deep context 4-head cross-attention, and a **Supervised Convex Evidence** readout combining direct backbone logits and specialized evidence logits under auxiliary evidence supervision. At inference time, it accepts an ordinary RGB image with **zero** SAM, cached mask, or external metadata dependency.

![SEEDRA architecture](docs/figures/03-seedra.svg)

| Question | Where to look |
|---|---|
| **Main Paper Results (8 Models × 3 Seeds)** | [`results/main/2027-01-02_06-43-00_seedra_v3/REPORT.md`](results/main/2027-01-02_06-43-00_seedra_v3/REPORT.md) |
| Results directory index (`main/`, `ablations/`, `audits/`) | [`results/README.md`](results/README.md) |
| Evidence and design choices | [`docs/evidence.md`](docs/evidence.md) |
| Methods, equations, and editable diagrams | [`docs/methodology.md`](docs/methodology.md) |
| Experiment design and controls | [`docs/experiments.md`](docs/experiments.md) |
| Historical runbook | [`docs/runbook.md`](docs/runbook.md) |

---

## Main Benchmark Results (`results/main/2027-01-02_06-43-00_seedra_v3/`)

All **8 architectures** trained identically across **3 random seeds (`42, 43, 44`; 24 total fits)** at `224 × 224` on the full burst-grouped development pool (`4,292` images across `49` capture-burst super-groups) for a fixed `20`-epoch schedule (AdamW, backbone LR `2.5e-5`, head LR `5e-4`, weight decay `0.05`, label smoothing `0.05`, EMA `0.995`, effective batch `32`, BF16, zero test peeking) and evaluated on the disjoint `758`-image test partition (`27` burst super-groups).

**SEEDRA-v3 ranks #1 out of all 8 architectures on every primary metric** — single-seed mean accuracy, single-seed mean macro-F1, 3-seed ensemble accuracy, and 3-seed ensemble macro-F1 — outperforming its exact backbone-matched `Swin-Tiny` baseline by **`+1.62 pp`** mean single-seed accuracy (`+1.97 pp` mean macro-F1) and **`+1.06 pp`** ensemble accuracy (`687/758` vs. `679/758`).

| Rank | Model Key | Architecture | Mean ± SD Acc (3 seeds) | Mean ± SD Macro-F1 | 3-Seed Ens Acc (`n=758`) | 3-Seed Ens Macro-F1 | Bad→Good / 269 | Good→Bad / 489 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`seedra_swin_v3`** | **SEEDRA-v3 (Swin-Tiny, proposed)** | **90.41% ± 1.65%** | **0.8406 ± 0.0233** | **90.63%** (`687/758`) | **0.8399** | 51/269 (18.96%) | 1/489 (0.20%) |
| 2 | `maxvit_tiny_tf_224` | MaxViT-Tiny | 89.36% ± 0.33% | 0.8169 ± 0.0016 | 90.50% (`686/758`) | 0.8369 | 37/269 (13.75%) | 3/489 (0.61%) |
| 3 | `swin_tiny_patch4_window7_224` | Swin-Tiny *(backbone-matched)* | 88.79% ± 0.46% | 0.8209 ± 0.0085 | 89.58% (`679/758`) | 0.8329 | 51/269 (18.96%) | 0/489 (0.00%) |
| 4 | `convnext_tiny` | ConvNeXt-Tiny | 87.99% ± 1.52% | 0.8001 ± 0.0197 | 88.92% (`674/758`) | 0.8138 | 63/269 (23.42%) | 1/489 (0.20%) |
| 5 | `densenet201` | DenseNet-201 | 87.38% ± 0.81% | 0.7930 ± 0.0155 | 88.13% (`668/758`) | 0.8057 | 60/269 (22.30%) | 2/489 (0.41%) |
| 6 | `tf_efficientnetv2_s` | EfficientNetV2-S | 86.76% ± 1.20% | 0.7817 ± 0.0178 | 87.34% (`662/758`) | 0.7890 | 54/269 (20.07%) | 4/489 (0.82%) |
| 7 | `deit_small_patch16_224` | DeiT-Small | 86.63% ± 0.65% | 0.7905 ± 0.0123 | 87.86% (`666/758`) | 0.8092 | 59/269 (21.93%) | 1/489 (0.20%) |
| 8 | `resnet50` | ResNet-50 | 80.39% ± 0.40% | 0.6991 ± 0.0091 | 81.00% (`614/758`) | 0.7143 | 67/269 (24.91%) | 25/489 (5.11%) |

---

## Data Split & Scope

Of **5,190** inventoried files, **5,050** are eligible after excluding **140** quarantined records.

| Split Version | Role | Train | Validation | Test | Distinct Groups (Tr / Va / Te) | Fingerprint |
|---|---|---:|---:|---:|---|---|
| **`classification_v4_burst_70_15_15`** *(active)* | Burst-grouped 70/15/15 split (`76` capture-burst super-groups, exact HiGHS MILP) | **3,535** (70.0%) | **757** (15.0%) | **758** (15.0%) | `17 / 32 / 27` burst super-groups | `119b450c…` |
| `classification_v4_burst_grouped` *(archived)* | Prior SA burst-grouped split (`data/splits/archive/`) | 3,958 (78.4%) | 546 (10.8%) | 546 (10.8%) | `26 / 21 / 29` burst super-groups | `11bfdbac…` |
| `classification_v3_70_15_15` *(archived)* | Prior DCT pHash similarity-only 70/15/15 split | 3,535 (70.0%) | 757 (15.0%) | 758 (15.0%) | `3,453 / 733 / 484` | `04c1d75e…` |
| `classification_v2` *(frozen parent)* | Parent protocol for `native_union_v1` | 3,787 (75.0%) | 505 (10.0%) | 758 (15.0%) | `3,698 / 488 / 484` | `23fb2b5a…` |

- `classification_v4_burst_70_15_15` keeps all **76 indivisible, class-pure capture-burst super-groups** intact (byte/pixel duplicates + 64-bit DCT perceptual hash `d == 0` + consecutive `IMG_<n>` filename runs with `gap <= 1` within class and EXIF calendar day + same-class same-day 64-bit DCT perceptual hash `d <= 4`), allocated deterministically via SciPy HiGHS MILP to exact **3,535 / 757 / 758**.
- **Direct crossing & overlap disclosures:** `0` byte duplicates, `0` pixel duplicates, `0` DCT pHash `d == 0` crossings, `0` same-class same-day DCT pHash `d <= 4` crossings (`1` same-class cross-day + `35` cross-class = `36` total DCT pHash crossings), `0` same-day adjacent-frame crossings, and `1` cross-midnight adjacent-frame pair (`licensed/usta/bad/IMG_3041` vs. `IMG_3042`). Historical preprocessing references (`264` total) overlap partitions (`143` train / `60` val / `61` test).
- Historical splits (`classification_v2`, `classification_v3_70_15_15`, archived `classification_v4_burst_grouped`) and the prior seven-model test ledger (`outputs/confirmatory/access.jsonl`, 7 closed events) remain completely untouched.
- Aggregate counts for the parent split are published in [docs/classification_v2.json](docs/classification_v2.json). Primary images, specimen-level records, annotations, and checkpoints remain private.

---

## Repository Layout

```text
seedra/
├── configs/                                  # Canonical study recipe, experiments plan, frozen production locks
├── docs/                                     # Methodology, evidence, runbook, editable SVG figures
├── src/
│   ├── train.py                              # Unified CLI entry point (Campaign-2 suite & ablation studies)
│   ├── data/
│   │   ├── split_burst.py                    # Deterministic burst-grouped v4 split & verified native_union_v1 binding
│   │   ├── split70.py                        # Historical 70/15/15 split derivation (preserved for provenance)
│   │   └── augment.py                        # Permanent toggleable augmentations, mixed-view sampler & diagnostics
│   ├── models/
│   │   ├── revised_seedra.py                 # SEEDRA-v3, SEEDRA-v2 & 7 matched baselines, multi-arch CAM, HF export
│   │   ├── registry.py                       # Pinned timm encoder registry (frozen)
│   │   └── pins.py                           # Exact Hugging Face revisions & SHA-256 digests
│   ├── training/
│   │   ├── campaign.py                       # 8-model queue runner, evaluation, REPORT.md & sanitized review ZIP
│   │   ├── verification.py                   # 3-seed matched verification & coupled whole-group bootstrap
│   │   ├── hue_followup.py                   # Shared paired multi-seed study engine (hue, 384 px, quality CF, etc.)
│   │   ├── dashboard.py                      # Graphical Rich Live training dashboard
│   │   └── plots.py                          # Training curve, confusion matrix & reliability plots
│   ├── crop/                                 # Localization & crop validation
│   ├── segmentation/                         # SAM candidate generation & scoring
│   └── evaluation/                           # Metrics, calibration, paired group bootstrap
├── scripts/
│   ├── studies/                              # SEEDRA-v3 main benchmark (`seedra_v3_swin.py`) & controlled studies
│   ├── audits/                               # Forensic, verification & colour-probe audit scripts
│   └── *.py                                  # Core data audit, weight-fetch & preprocessing utilities
├── models/
│   ├── main/
│   │   ├── 2027-01-02_06-43-00_seedra_v3/    # PRIMARY: SEEDRA-v3 + 7 baselines × 3 seeds (HF bundles + checkpoints)
│   │   └── 2026-12-29_18-55-01/              # Historical Campaign-2 single-seed reference models
│   ├── ablations/                            # Controlled multi-seed ablation checkpoints
│   └── archive/                              # Historical archived checkpoints
├── results/
│   ├── main/
│   │   ├── 2027-01-02_06-43-00_seedra_v3/    # PRIMARY: Paper Main Results (REPORT.md, summary.csv/json, predictions)
│   │   └── 2026-12-29_18-55-01/              # Historical Campaign-2 single-seed dev validation reference
│   ├── ablations/                            # All 12 controlled ablation & exploratory study results
│   └── audits/                               # Dataset provenance & forensic audit artifacts
├── outputs/                                  # Gitignored local caches, pinned pretrained weights, reviews & ledgers
└── tests/                                    # Automated test suite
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

All encoders are pinned by exact Hugging Face revision and SHA-256 digest in [`src/models/pins.py`](src/models/pins.py) and cached offline under `outputs/pretrained/`. Training runs strictly with `HF_HUB_OFFLINE=1`.

```bash
# Required for SEEDRA-v3 (#1) and Swin-Tiny matched baseline (#3):
python scripts/fetch_encoder.py --model swin_tiny_patch4_window7_224

# Required for the remaining six matched baselines:
python scripts/fetch_encoder.py --model convnext_tiny
python scripts/fetch_encoder.py --model densenet201
python scripts/fetch_encoder.py --model resnet50
python scripts/fetch_encoder.py --model tf_efficientnetv2_s
python scripts/fetch_encoder.py --model deit_small_patch16_224
python scripts/fetch_encoder.py --model maxvit_tiny_tf_224

# Dry-run any pin without downloading:
python scripts/fetch_encoder.py --model swin_tiny_patch4_window7_224 --dry-run
```

### 3. Dataset Audit, Burst-Grouped v4 Split & Native Cache Verification

```bash
python scripts/audit_dataset.py audit --verify-existing
python scripts/preprocess.py freeze --dry-run
python scripts/preprocess.py build --dry-run
python scripts/verify_dataset.py --device cuda

# Derive / verify classification_v4_burst_70_15_15 bound to native_union_v1:
python -c "from pathlib import Path; from seedra.data.split_burst import publish_split_burst, format_split_burst_report; print(format_split_burst_report(publish_split_burst(Path('.'))))"
```

### 4. Reproduce Primary Main Results (SEEDRA-v3 + 7 Matched Baselines × 3 Seeds)

All stages automatically skip completed fits and resume interrupted fits cleanly at committed epoch boundaries.

```bash
# Stage 1: Development validation proof-of-concept (3,535 train -> 757 val; SEEDRA-v3 vs Swin-Tiny)
python scripts/studies/seedra_v3_swin.py --stage dev --seeds 42

# Stage 2: Full-development 8-model x 3-seed benchmark (4,292 train+val, fixed 20 epochs, 24 fits)
python scripts/studies/seedra_v3_swin.py --stage refit --seeds 42,43,44

# Stage 3: Disjoint test evaluation (n = 758, 27 burst groups), paired bootstrap, REPORT.md & review ZIP
python scripts/studies/seedra_v3_swin.py --stage eval-internal --seeds 42,43,44
```

Outputs write to `results/main/2027-01-02_06-43-00_seedra_v3/`, `models/main/2027-01-02_06-43-00_seedra_v3/`, and `outputs/reviews/seedra-v3-main-review.zip`.

### 5. Campaign-2 Single-Seed Dev Suite & Controlled Ablations

Every `src/train.py` command also works as `python -m seedra.train ...`:

```bash
# Preflight, status, dry-run, and isolated GPU scratch smoke test:
python src/train.py --status
python src/train.py --dry-run
python src/train.py --smoke

# Launch a fresh timestamped 8-model dev suite (writes to results/main/<YYYY-MM-DD_HH-MM-SS>/):
python src/train.py
python src/train.py --model seedra convnext_tiny
python src/train.py --resume
python src/train.py --evaluate-only

# Controlled multi-seed ablation studies (outputs isolated under results/ablations/ & models/ablations/):
python src/train.py --verify-224
python src/train.py --hue-224
python src/train.py --resolution-study
python src/train.py --quality-study
python src/train.py --balanced-quality
python src/train.py --local-quality
python src/train.py --patch-quality
python scripts/studies/seedra_dinov3_tiny.py
python scripts/studies/maxvit_routing_replication.py
python scripts/studies/maxvit_lr_stability.py
```

#### Permanent Train-Time Augmentation & Loss Toggles

All train-time augmentations and loss terms are **ON by default** (50% cropped / 50% segmented selected first, followed by an independent 50% protected intact gate per view) and can be disabled individually:

```bash
python src/train.py --model seedra \
  --no-mixed-views --no-rotation --no-brightness --no-contrast \
  --no-soft-shadow --no-colour-jitter --no-fg-color-norm --no-grayscale \
  --no-class-weights --no-cam --no-mask-loss
```

### 6. Standalone RGB Inference (HuggingFace Bundle)

Trained models export to Hugging Face bundles (`model.safetensors`, `config.json`, `README.md`) and run on any colour photograph without SAM, masks, or dataset access:

```python
from pathlib import Path
from PIL import Image
from seedra.models.revised_seedra import load_rgb_predictor

predictor = load_rgb_predictor(
    Path("models/main/2027-01-02_06-43-00_seedra_v3/seed_42/seedra_swin_v3"),
    device="cuda",
)
out = predictor(Image.open("example_seed.jpg"))
print(out["prediction"], out["derived_attributes"], out["binary_probabilities"])
```

### 7. Lint & Automated Test Suite

```bash
ruff check src/ scripts/ tests/
pytest -q tests/test_seedra_v3_swin.py tests/test_scripts.py tests/test_config.py tests/test_seedra.py tests/test_verification_224.py tests/test_hue_followup_224.py tests/test_dinov3_tiny_224.py
```
