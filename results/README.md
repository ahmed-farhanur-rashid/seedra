# SEEDRA Results Directory

All validation results come exclusively from the frozen burst-grouped development validation split `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`, `3,535` train / `757` validation in `32` burst groups; internal test `758` and external photos untouched).

Every top-level folder under `results/` corresponds 1-to-1 to a single command or audit suite.

---

## 1. Main Highlight Runs (`results/main/<YYYY-MM-DD_HH-MM-SS>/`)

- **Fresh main run (never overwrites prior runs):** `python src/train.py` → writes to `results/main/<YYYY-MM-DD_HH-MM-SS>/` and `models/main/<YYYY-MM-DD_HH-MM-SS>/`
- **Check status / resume / re-evaluate latest main run:** `python src/train.py --status`, `python src/train.py --resume`, `python src/train.py --evaluate-only` (or target a specific run with `--run-tag <YYYY-MM-DD_HH-MM-SS>`)

### Paper Reference Run: `results/main/2026-12-29_18-55-01/` (8 Models, 224 × 224, Seed 42)
Consolidated files: `REPORT.md`, `summary.csv`, `summary.json`, `study_settings.json`, `split_audit.json`, `batch_policy.json`.

| Subfolder | Model | Val Acc (`n=757`) | Val Macro-F1 |
|---|---|---:|---:|
| `seedra/` | **SEEDRA (proposed, ConvNeXt-Tiny)** | **88.90%** (`673/757`) | **87.01%** |
| `convnext_tiny/` | ConvNeXt-Tiny (backbone-matched baseline) | 86.79% (`657/757`) | 83.87% |
| `maxvit_tiny_tf_224/` | MaxViT-Tiny | 85.87% (`650/757`) | 81.54% |
| `densenet201/` | DenseNet-201 | 85.07% (`644/757`) | 82.24% |
| `swin_tiny_patch4_window7_224/` | Swin-Tiny | 84.94% (`643/757`) | 81.68% |
| `deit_small_patch16_224/` | DeiT-Small | 83.62% (`633/757`) | 80.01% |
| `tf_efficientnetv2_s/` | EfficientNetV2-S | 82.30% (`623/757`) | 78.26% |
| `resnet50/` | ResNet-50 | 80.45% (`609/757`) | 75.92% |

---

## 2. Controlled Multi-Seed Studies (Seeds 42, 43, 44)

| Folder | Study | Reproduce Command | Primary Report |
|---|---|---|---|
| `verification_224/` | 3-seed matched verification (`SEEDRA`, `ConvNeXt-Tiny`, `ConvNeXt-Tiny + Mask`) | `python src/train.py --verify-224` | `verification_224/REPORT.md` |
| `hue_followup_224/` | Foreground `±60.92°` Lab hue augmentation study | `python src/train.py --hue-followup` | `hue_followup_224/REPORT.md` |
| `resolution_384/` | Matched `384×384` resolution comparison (`SEEDRA` & `ConvNeXt-Tiny`) | `python src/train.py --resolution-study` | `resolution_384/REPORT.md` |
| `quality_224/` | Paired foreground chroma counterfactual quality supervision | `python src/train.py --quality-study` | `quality_224/REPORT.md` |
| `balanced_quality_224/` | Colour-balanced counterfactual donor sampling study | `python src/train.py --balanced-quality-study` | `balanced_quality_224/REPORT.md` |
| `local_quality_224/` | Local quality variation readout study (`seedra_local_quality`) | `python src/train.py --local-quality` | `local_quality_224/REPORT.md` |
| `patch_quality_224/` | Patch-quality log-sum-exp readout study (`seedra_patch_quality`) | `python src/train.py --patch-quality` | `patch_quality_224/REPORT.md` |
| `maxvit_replication_224/` | MaxViT-Tiny 2-seed replication (`43`, `44`) & conditional quality routing | `python scripts/studies/maxvit_routing_replication.py` | `maxvit_replication_224/REPORT.md` |
| `maxvit_lr_stability_224/` *(generated after training)* | Controlled MaxViT-Tiny backbone-LR stability study (`2.5e-5 → 1.25e-5`, seeds `42–44`) | `python scripts/studies/maxvit_lr_stability.py` | `maxvit_lr_stability_224/REPORT.md` |
| `blinded_quality_review/` *(generated after review)* | Blinded two-pass human quality review (`224 px` vs native crop, `n=383`) | `python scripts/studies/blinded_quality_review.py` | `blinded_quality_review/REPORT.md` |

---

## 3. Diagnostic, Dataset & Forensic Audits (`results/audits/`)

| Folder | Scope | Source / Reproduce |
|---|---|---|
| `audits/initial_dataset_audit/` | Frozen dataset audit, duplicate/near-pair inventory, exploratory feature table, and development/holdout partition record (required by `src/data/{holdout,manifest}.py`, `src/crop/regression.py`, `src/segmentation/cohort.py`) | Dataset provenance record (`development_frozen_v1`) |
| `audits/post_training/` | Campaign-2 8-model forensic audit, gate verification, EXIF date/colour analysis, 384 compatibility, figures & montages | `scripts/audits/post_training/{run_forensic_audit,run_resolution_and_figures,enrich_dates_and_color,build_audit_package}.py` |
| `audits/verification/` | 3-seed verification failure-stratum & exploratory foreground hue audit | `python scripts/audits/verification/run_failure_and_hue_audit.py` |
| `audits/colour_check/` | 9-model foreground Lab hue probe & BG-swap discrepancy reconciliation | `scripts/audits/colour_check/{reconcile_discrepancy,run_hue_probe_9models,build_diagnostic_package}.py` |
