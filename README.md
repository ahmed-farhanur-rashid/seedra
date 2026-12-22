# SEEDRA research infrastructure

The approved SEEDRA study predicts recorded source category, crop and visible condition. The frozen `classification_v2` cohort contains 3,787 training, 505 validation and 758 confirmatory images. All training and validation examples serve fitting and selection respectively. Raw predictions are primary. Optional temperature fitting reuses validation after selection.

**[Manual production handover and commands](docs/production.md)** · [Paper methodology](docs/methodology.md) · [Figures](docs/figures/README.md) · [Partition audit](docs/classification_v2.json)

The [research_v2 decision](configs/production/research_v2.json) binds `fragment_individual` and `proposal_union_v1` to the new classification assignments. Both historical failures stand. Freeze, dataset generation and training remain manual.

**Independent verification failed.** The frozen method `fragment_individual` passed seven of eight criteria. One of 120 crops retained 69.9974% of the reference foreground. [Verification report](docs/segmentation_verification.md) · [Interactive report](outputs/reports/segmentation_v1/verification-2026-12-14/report.html) · [Tuning study](docs/segmentation_targeted.md)

The separate [independent crop study](docs/independent_box_validation.md) also failed its strict containment criterion. The crop contained 62 of 64 submitted rectangles, with zero fallbacks. [Offline overlay gallery](outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/report.html) · [Original crop protocol](docs/crop_localization.md)

The staged plan has 30 primary development runs and up to eight additional seeds. All 16 encoders are available. [Exact rows](docs/experiment_matrix.md) · [Encoder registry and historical workflow](docs/research_runbook.md) · [Native cache](docs/preprocessing.md) · [Original pilot](docs/phase_two.md)

## Quickstart

Run from the `seedra` repository root with the shared Python 3.12 environment active. Both the editable distribution and Python import are `seedra`. Run the Python files under `scripts/` directly. They share the implementation in `src/`. The local `.venv` symlink points to the shared environment. Avoid dependency synchronization in this environment.

```bash
python scripts/train.py --help
python scripts/audit_dataset.py freeze --root . --config configs/experiments/native.yaml --dry-run
```

After a checkout move, follow the [editable install repair](docs/production.md#relocating-the-checkout). The model and data paths resolve relative to `--root`.

[Script migration and fingerprint checks](docs/script_migration.md) · [Stage-by-stage runbook](docs/production.md#consolidated-manual-sequence)

## Reproduce the synthetic workflow

This Linux sequence creates a new temporary project, writes 40 generated images, audits them, creates a synthetic split, trains MobileNetV2 for one CPU epoch, reloads the selected checkpoint, and writes a validation report. The final JSON gives the project, run and evaluation locations. Every invocation gets a fresh directory.

```bash
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 python scripts/synthetic_smoke.py "$smoke_parent/project"
```

## Inspect the local primary data

Run both commands from the checkout. The second previews the location receipt for the existing audit bundle. Both leave the source and the research split untouched.

```bash
python scripts/audit_dataset.py audit --root . --dry-run --exact-bytes
python scripts/audit_dataset.py migration --root . --dry-run
```

The default catalog is `data/dataset.csv`. Each source key resolves against `data.raw`, currently `data/raw`, with `licensed/` and `unlicensed/` subtrees. The verified location receipt preserves the original audit and split identities. All configuration and artifact paths resolve against the project root (the current directory by default).

## Working tree

```text
configs/                 defaults, model presets, frozen development and synthetic protocols
src/
  arguments.py config.py schema.py
  data/                  audit, image representations, partitions and datasets
  models/                encoder registry, native heads and SEEDRA evidence readout
  segmentation/          development cohort, candidates, benchmark and human review
  training/              shared engine, optional search, checkpointing and matrix
  evaluation/            calibration, metrics, reports, comparison and diagnostics
scripts/                 manual audit, segmentation, preparation, verification and experiment entry points
tools/                   local mask-review launcher and browser interface
tests/                   offline fixtures and integration checks
docs/                    dataset, architecture, methodology, experiments and handover
models/<model>/<run>/    local best.pt and last.pt
outputs/runs/<run>/      local metadata, history, validation reports and predictions
outputs/reports/         validation diagnostics, paired predictions and synthetic GPU measurements
data/                    protected primary files, optional manifests, splits and caches
no-upload/               private specifications, reviewer reports and source evidence
```

See the [22 December reporting migration and regression results](docs/script_migration.md#round-3-reporting-migration-22-december-2026) for current checks. The implementation handover preserves earlier counts and limitations. Python script examples for prediction, comparison and resume are in the reproducibility guide. [Implementation handover](docs/implementation.md) · [Reproducibility](docs/reproducibility.md) · [Dataset](docs/dataset.md) · [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md)
