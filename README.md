# HybridSeedNet research infrastructure

This package supports a primary-image study of recorded seed source category, crop and visible condition. The SEEDRA candidate and its matched baselines are implemented. Development controls exposed a foreground mask that selected a frame edge and treated the seed as background. The neural pilot stopped before training. The frozen cohort has 3,031 training, 757 validation and 1,262 confirmatory images. [Phase-two handover and reproduction](docs/phase_two.md)

**[Manual production handover and commands](docs/production.md)** · On 15 December 2026 the project owner authorized classification research with `fragment_individual` and `proposal_union_v1` under the separate [research_v1 decision](configs/production/research_v1.json). Both historical failures stand. Freeze, dataset generation and training remain manual.

**Independent verification failed.** The frozen method `fragment_individual` passed seven of eight criteria. One of 120 crops retained 69.9974% of the reference foreground. [Verification report](docs/segmentation_verification.md) · [Interactive report](outputs/reports/segmentation_v1/verification-2026-12-14/report.html) · [Tuning study](docs/segmentation_targeted.md)

The separate [independent crop study](docs/independent_box_validation.md) also failed its strict containment criterion. The crop contained 62 of 64 submitted rectangles, with zero fallbacks. [Offline overlay gallery](outputs/reports/proposal_union_v1/independent_box_v1/review-2026-12-14/report.html) · [Original crop protocol](docs/crop_localization.md)

The consolidated manual runbook covers the 16 candidate configurations, independent 120-image verification, native PNG caching, all 16 encoders, SEEDRA controls, optional Optuna, calibration and final evaluation. The 38-run reference and expanded subsets await approval. [Manual research runbook](docs/research_runbook.md) · [Cache methodology](docs/preprocessing.md) · [38-row reference](docs/experiment_matrix.md)

## Quickstart

From this checkout on Linux with Python 3.12 and uv, create a dedicated environment with the locked CUDA 13.0 builds. CPU execution also works with these builds. A fresh sync downloads the ML stack. The existing local checkout already has an installed CLI under `.venv/bin/hsn`.

```bash
uv sync --locked --extra dev --extra search --extra segmentation
.venv/bin/hsn --help
.venv/bin/hsn config --root . --model-preset configs/models/mobilenet.yaml --config configs/experiments/smoke.yaml --dry-run
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

## Reproduce the synthetic workflow

This Linux sequence creates a new temporary project, writes 40 generated images, audits them, creates a synthetic split, trains MobileNetV2 for one CPU epoch, reloads the selected checkpoint, and writes a validation report. The final JSON gives the project, run and evaluation locations. Every invocation gets a fresh directory.

```bash
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/synthetic_smoke.py "$smoke_parent/project"
```

## Inspect the local primary data

Run both commands from the checkout. The second previews the location receipt for the existing audit bundle. Both leave the source and the research split untouched.

```bash
.venv/bin/hsn data audit --root . --dry-run --exact-bytes
.venv/bin/hsn data migration --root . --dry-run
```

The default catalog is `data/dataset.csv`. Each source key resolves against `data.raw`, currently `data/raw`, with `licensed/` and `unlicensed/` subtrees. The verified location receipt preserves the original audit and split identities. All configuration and artifact paths resolve against the explicit project root.

## Working tree

```text
configs/                 defaults, model presets, frozen development and synthetic protocols
src/
  cli.py config.py schema.py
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

For the exact test record, historical inventory and limitations, see the implementation handover. CLI examples for prediction, comparison and resume are in the reproducibility guide. [Implementation handover](docs/implementation.md) · [Reproducibility](docs/reproducibility.md) · [Dataset](docs/dataset.md) · [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md)
