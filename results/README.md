# SEEDRA Results Directory

All experiments use the frozen burst-grouped split `classification_v4_burst_70_15_15` (`119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`, `3,535` train / `757` validation / `758` test across `76` capture-burst super-groups) and the verified `native_union_v1` cache (`acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743`).

Top-level folders are strictly separated into **three categories** (mirrored under `models/main/`, `models/ablations/`, and `models/archive/`):

```text
results/
├── main/        # Paper headline benchmark & reference main runs
├── ablations/   # Controlled multi-seed ablations & exploratory studies
└── audits/      # Dataset provenance & forensic diagnostic audits
```

---

## 1. Main Paper Results (`results/main/`)

### Primary Paper Benchmark: `results/main/2027-01-02_06-43-00_seedra_v3/`
**SEEDRA-v3 (Swin-Tiny + Supervised Convex Evidence + EMA `0.995` + Label Smoothing `0.05`) vs. 7 Matched Baselines** — all 8 architectures trained identically across 3 seeds (`42, 43, 44`; 24 total fits) on the full `4,292`-image development pool (`49` burst groups, fixed `20` epochs, zero test peeking) and evaluated once on the disjoint `758`-image test partition (`27` burst groups).

- **Headline report & tables:** `REPORT.md`, `summary.csv`, `summary.json`, `predictions/`
- **Per-seed training logs & checkpoints:** `seed_42/`, `seed_43/`, `seed_44/` (matching checkpoints under `models/main/2027-01-02_06-43-00_seedra_v3/seed_{42,43,44}/`)
- **Stage-1 dev validation proof-of-concept (`3,535 → 757`):** `dev_validation/` (checkpoints under `models/main/2027-01-02_06-43-00_seedra_v3/dev_validation/`)
- **Reproduce:**
  ```bash
  python scripts/studies/seedra_v3_swin.py --stage dev --seeds 42
  python scripts/studies/seedra_v3_swin.py --stage refit --seeds 42,43,44
  python scripts/studies/seedra_v3_swin.py --stage eval-internal --seeds 42,43,44
  ```

| Rank | Model Key | Mean ± SD Single-Seed Acc | Mean ± SD Macro-F1 | 3-Seed Ens Acc (`n=758`) | 3-Seed Ens Macro-F1 | Bad→Good / 269 | Good→Bad / 489 |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **`seedra_swin_v3`** *(proposed)* | **90.41% ± 1.65%** | **0.8406 ± 0.0233** | **90.63%** (`687/758`) | **0.8399** | 51/269 (18.96%) | 1/489 (0.20%) |
| 2 | `maxvit_tiny_tf_224` | 89.36% ± 0.33% | 0.8169 ± 0.0016 | 90.50% (`686/758`) | 0.8369 | 37/269 (13.75%) | 3/489 (0.61%) |
| 3 | `swin_tiny_patch4_window7_224` *(same backbone)* | 88.79% ± 0.46% | 0.8209 ± 0.0085 | 89.58% (`679/758`) | 0.8329 | 51/269 (18.96%) | 0/489 (0.00%) |
| 4 | `convnext_tiny` | 87.99% ± 1.52% | 0.8001 ± 0.0197 | 88.92% (`674/758`) | 0.8138 | 63/269 (23.42%) | 1/489 (0.20%) |
| 5 | `densenet201` | 87.38% ± 0.81% | 0.7930 ± 0.0155 | 88.13% (`668/758`) | 0.8057 | 60/269 (22.30%) | 2/489 (0.41%) |
| 6 | `tf_efficientnetv2_s` | 86.76% ± 1.20% | 0.7817 ± 0.0178 | 87.34% (`662/758`) | 0.7890 | 54/269 (20.07%) | 4/489 (0.82%) |
| 7 | `deit_small_patch16_224` | 86.63% ± 0.65% | 0.7905 ± 0.0123 | 87.86% (`666/758`) | 0.8092 | 59/269 (21.93%) | 1/489 (0.20%) |
| 8 | `resnet50` | 80.39% ± 0.40% | 0.6991 ± 0.0091 | 81.00% (`614/758`) | 0.7143 | 67/269 (24.91%) | 25/489 (5.11%) |

---

### Historical Campaign-2 Dev Reference: `results/main/2026-12-29_18-55-01/`
Earlier 8-model single-seed development-validation suite (`3,535` train → `757` val, seed `42`, `SEEDRA-v2` ConvNeXt-Tiny at `88.90%` val acc / `0.8701` val macro-F1). Preserved read-only as the immutable seed-42 anchor referenced by the multi-seed ablation studies below.

- **Reproduce fresh `src/train.py` run (never overwrites prior runs):** `python src/train.py` → writes to `results/main/<YYYY-MM-DD_HH-MM-SS>/` and `models/main/<YYYY-MM-DD_HH-MM-SS>/`.
- **Check status / resume / re-evaluate latest `src/train.py` run:** `python src/train.py --status`, `python src/train.py --resume`, `python src/train.py --evaluate-only`.

---

## 2. Controlled Ablations & Exploratory Studies (`results/ablations/`)

| Folder | Study | Reproduce Command | Primary Report |
|---|---|---|---|
| `ablations/verification_224/` | 3-seed matched verification (`SEEDRA-v2`, `ConvNeXt-Tiny`, `ConvNeXt-Tiny + Mask`) | `python src/train.py --verify-224` | `ablations/verification_224/REPORT.md` |
| `ablations/hue_followup_224/` | Foreground `±60.92°` Lab hue augmentation study | `python src/train.py --hue-224` | `ablations/hue_followup_224/REPORT.md` |
| `ablations/resolution_384/` | Matched `384×384` resolution comparison (`SEEDRA-v2` & `ConvNeXt-Tiny`) | `python src/train.py --resolution-study` | `ablations/resolution_384/REPORT.md` |
| `ablations/quality_224/` | Paired foreground chroma counterfactual quality supervision | `python src/train.py --quality-study` | `ablations/quality_224/REPORT.md` |
| `ablations/balanced_quality_224/` | Colour-balanced counterfactual donor sampling study | `python src/train.py --balanced-quality` | `ablations/balanced_quality_224/REPORT.md` |
| `ablations/local_quality_224/` | Local quality variation readout ablation (`seedra_local_quality`) | `python src/train.py --local-quality` | `ablations/local_quality_224/REPORT.md` |
| `ablations/patch_quality_224/` | Patch-quality log-sum-exp readout ablation (`seedra_patch_quality`) | `python src/train.py --patch-quality` | `ablations/patch_quality_224/REPORT.md` |
| `ablations/dinov3_tiny_224/` | DINOv3 ConvNeXt-Tiny initialization study (`seedra_dinov3_tiny`) | `python scripts/studies/seedra_dinov3_tiny.py` | `ablations/dinov3_tiny_224/REPORT.md` |
| `ablations/maxvit_replication_224/` | MaxViT-Tiny 2-seed replication (`43`, `44`) & conditional quality routing | `python scripts/studies/maxvit_routing_replication.py` | `ablations/maxvit_replication_224/REPORT.md` |
| `ablations/maxvit_lr_stability_224/` | Controlled MaxViT-Tiny backbone-LR stability study (`2.5e-5 → 1.25e-5`) | `python scripts/studies/maxvit_lr_stability.py` | `ablations/maxvit_lr_stability_224/REPORT.md` |
| `ablations/internal_test_224/` | Frozen `SEEDRA-v2` vs. routed MaxViT systems (`A`, `B`, `C`) on `n = 758` test | `python scripts/studies/evaluate_internal_test.py` | `ablations/internal_test_224/REPORT.md` |
| `ablations/internal_baselines_224/` | Single-seed (seed 42) 8-model Campaign-2 baseline evaluation on `n = 758` test | `python scripts/studies/evaluate_internal_baselines.py` | `ablations/internal_baselines_224/REPORT.md` |

---

## 3. Diagnostic, Dataset & Forensic Audits (`results/audits/`)

| Folder | Scope | Source / Reproduce |
|---|---|---|
| `audits/initial_dataset_audit/` | Frozen dataset audit, duplicate/near-pair inventory, exploratory feature table, and partition provenance record (required by `src/data/{holdout,manifest}.py`, `src/crop/regression.py`, `src/segmentation/cohort.py`) | Dataset provenance record (`development_frozen_v1`) |
| `audits/post_training/` | Campaign-2 8-model forensic audit, gate verification, EXIF date/colour analysis, 384 compatibility, figures & montages | `scripts/audits/post_training/{run_forensic_audit,run_resolution_and_figures,enrich_dates_and_color,build_audit_package}.py` |
| `audits/verification/` | 3-seed verification failure-stratum & exploratory foreground hue audit | `python scripts/audits/verification/run_failure_and_hue_audit.py` |
| `audits/colour_check/` | 9-model foreground Lab hue probe & BG-swap discrepancy reconciliation | `scripts/audits/colour_check/{reconcile_discrepancy,run_hue_probe_9models,build_diagnostic_package}.py` |
