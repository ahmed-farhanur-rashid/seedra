# SEEDRA — MaxViT-Tiny Conditional Quality Routing Replication (224 px, Development Validation)

> **Scope & Disclosure:** Internal development validation ONLY (`classification_v4_burst_70_15_15`, `n=757`, 32 groups). The fixed licensed-Usta routing rule was suggested by prior 757-image validation outcomes. **Seed 42 is exploratory; MaxViT seeds 43 and 44 test training variability on the same 757 validation images.** Independent generalization remains open. No internal test or external photo access.
> **Fixed Rule:** Keep base model crop & license. If and only if base joint argmax is `2` or `3` (predicted licensed Usta), sum MaxViT bad-class probabilities (`p[1]+p[3]+p[5]+p[7]`) and assign `3` (bad) if `> 0.5`, else `2` (good). Never route by truth, colour, group, wave, filename, or confidence.

## 1. Development Target Checks (Unrounded vs Same Base Models)
- **All 3 Matched Pairs (42–44: SEEDRA+MaxViT vs SEEDRA): `NOT MET`** — ΔAcc `+1.8934 pp` (`FAIL`, 95% CI `[-2.47, +6.55] pp`), ΔMacro-F1 `+2.0523 pp` (`PASS`, 95% CI `[-3.96, +3.98] pp`), ΔDefective-as-Good Rate `+3.8667 pp` (`FAIL`)
- **Replication Pairs Only (43–44: SEEDRA+MaxViT vs SEEDRA): `NOT MET`** — ΔAcc `+1.1229 pp` (`FAIL`, 95% CI `[-3.38, +5.48] pp`), ΔMacro-F1 `+1.2952 pp` (`PASS`, 95% CI `[-4.66, +3.26] pp`), ΔDefective-as-Good Rate `+5.4000 pp` (`FAIL`)
- **6-Checkpoint Ensemble (3-SEEDRA + 3-MaxViT vs 3-SEEDRA): `NOT MET`** — ΔAcc `+1.8494 pp` (`FAIL`, 95% CI `[-0.46, +4.59] pp`), ΔMacro-F1 `+1.9249 pp` (`PASS`, 95% CI `[-1.78, +3.04] pp`), ΔDefective-as-Good Rate `+0.0000 pp` (`PASS`)
- **4-Checkpoint Replay (3-SEEDRA + MaxViT 42 only vs 3-SEEDRA; separate): `NOT MET`** — ΔAcc `+3.4346 pp` (`PASS`, 95% CI `[-1.15, +8.81] pp`), ΔMacro-F1 `+3.4496 pp` (`PASS`, 95% CI `[-3.62, +5.49] pp`), ΔDefective-as-Good Rate `+0.8000 pp` (`FAIL`)

## 2. Primary Matched-Seed Comparison (42 Exploratory; 43 & 44 Replications)
| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |
|---|---:|---|---:|---:|---|---|---:|---:|---:|---|
| **Exploratory s42 — SEEDRA alone** | 1 | 0 (0.0%) | 673/757 (88.90%) | 87.01% | 22/250 (8.80%) | 56/507 (11.05%) | 0/48 | 79/81 | 43/93 | 630/664 (94.88%, F1 91.03%) |
| **Exploratory s42 — SEEDRA + MaxViT (routed)** | 2 | 220 (29.1%) | 699/757 (92.34%) | 90.57% | 24/250 (9.60%) | 28/507 (5.52%) | 30/48 | 75/81 | 71/93 | 628/664 (94.58%, F1 89.26%) |
| Exploratory s42 — SEEDRA + MaxViT (equal avg) | 2 | 0 (0.0%) | 669/757 (88.38%) | 86.06% | 25/250 (10.00%) | 60/507 (11.83%) | 0/48 | 79/81 | 44/93 | 625/664 (94.13%, F1 89.92%) |
| Exploratory s42 — MaxViT alone | 1 | 0 (0.0%) | 650/757 (85.87%) | 81.54% | 36/250 (14.40%) | 69/507 (13.61%) | 30/48 | 76/81 | 73/93 | 577/664 (86.90%, F1 80.66%) |
| Exploratory s42 — ConvNeXt alone | 1 | 0 (0.0%) | 657/757 (86.79%) | 83.87% | 25/250 (10.00%) | 72/507 (14.20%) | 0/48 | 81/81 | 38/93 | 619/664 (93.22%, F1 87.76%) |
| Exploratory s42 — ConvNeXt + MaxViT (routed) | 2 | 227 (30.0%) | 690/757 (91.15%) | 88.45% | 27/250 (10.80%) | 38/507 (7.50%) | 30/48 | 77/81 | 73/93 | 617/664 (92.92%, F1 86.86%) |
| Exploratory s42 — ConvNeXt + MaxViT (equal avg) | 2 | 0 (0.0%) | 658/757 (86.92%) | 83.83% | 25/250 (10.00%) | 73/507 (14.40%) | 0/48 | 81/81 | 40/93 | 618/664 (93.07%, F1 88.27%) |
| **Replication s43 — SEEDRA alone** | 1 | 0 (0.0%) | 663/757 (87.58%) | 84.98% | 13/250 (5.20%) | 70/507 (13.81%) | 0/48 | 81/81 | 43/93 | 620/664 (93.37%, F1 87.98%) |
| **Replication s43 — SEEDRA + MaxViT (routed)** | 2 | 236 (31.2%) | 679/757 (89.70%) | 87.47% | 41/250 (16.40%) | 26/507 (5.13%) | 44/48 | 63/81 | 87/93 | 592/664 (89.16%, F1 79.90%) |
| Replication s43 — SEEDRA + MaxViT (equal avg) | 2 | 0 (0.0%) | 664/757 (87.71%) | 85.11% | 14/250 (5.60%) | 70/507 (13.81%) | 0/48 | 81/81 | 43/93 | 621/664 (93.52%, F1 88.14%) |
| Replication s43 — MaxViT alone | 1 | 0 (0.0%) | 631/757 (83.36%) | 80.54% | 52/250 (20.80%) | 69/507 (13.61%) | 44/48 | 61/81 | 87/93 | 544/664 (81.93%, F1 72.99%) |
| Replication s43 — ConvNeXt alone | 1 | 0 (0.0%) | 670/757 (88.51%) | 86.37% | 21/250 (8.40%) | 61/507 (12.03%) | 0/48 | 81/81 | 45/93 | 625/664 (94.13%, F1 88.47%) |
| Replication s43 — ConvNeXt + MaxViT (routed) | 2 | 229 (30.3%) | 685/757 (90.49%) | 88.74% | 49/250 (19.60%) | 20/507 (3.94%) | 44/48 | 63/81 | 87/93 | 598/664 (90.06%, F1 81.19%) |
| Replication s43 — ConvNeXt + MaxViT (equal avg) | 2 | 0 (0.0%) | 668/757 (88.24%) | 85.96% | 21/250 (8.40%) | 65/507 (12.82%) | 0/48 | 81/81 | 45/93 | 623/664 (93.83%, F1 88.09%) |
| **Replication s44 — SEEDRA alone** | 1 | 0 (0.0%) | 665/757 (87.85%) | 85.24% | 22/250 (8.80%) | 51/507 (10.06%) | 0/48 | 81/81 | 45/93 | 620/664 (93.37%, F1 88.71%) |
| **Replication s44 — SEEDRA + MaxViT (routed)** | 2 | 243 (32.1%) | 666/757 (87.98%) | 85.34% | 21/250 (8.40%) | 51/507 (10.06%) | 1/48 | 81/81 | 45/93 | 621/664 (93.52%, F1 89.87%) |
| Replication s44 — SEEDRA + MaxViT (equal avg) | 2 | 0 (0.0%) | 670/757 (88.51%) | 86.17% | 17/250 (6.80%) | 56/507 (11.05%) | 0/48 | 81/81 | 45/93 | 625/664 (94.13%, F1 89.69%) |
| Replication s44 — MaxViT alone | 1 | 0 (0.0%) | 661/757 (87.32%) | 84.16% | 13/250 (5.20%) | 82/507 (16.17%) | 1/48 | 81/81 | 45/93 | 616/664 (92.77%, F1 90.24%) |
| Replication s44 — ConvNeXt alone | 1 | 0 (0.0%) | 654/757 (86.39%) | 84.29% | 21/250 (8.40%) | 77/507 (15.19%) | 4/48 | 80/81 | 48/93 | 606/664 (91.27%, F1 84.89%) |
| Replication s44 — ConvNeXt + MaxViT (routed) | 2 | 229 (30.3%) | 654/757 (86.39%) | 84.15% | 18/250 (7.20%) | 79/507 (15.58%) | 1/48 | 80/81 | 45/93 | 609/664 (91.72%, F1 86.27%) |
| Replication s44 — ConvNeXt + MaxViT (equal avg) | 2 | 0 (0.0%) | 663/757 (87.58%) | 85.04% | 12/250 (4.80%) | 80/507 (15.78%) | 0/48 | 81/81 | 44/93 | 619/664 (93.22%, F1 89.94%) |

### Matched-Seed Paired Differences (Routed − Base SEEDRA) & Per-Group Wins/Losses
| Seed (Role) | Δ Correct | Δ Acc (pp) | Δ Macro-F1 (pp) | Δ Bad→Good | Δ Good→Bad | Fixed / Lost | Group W / L / T | Changed Groups (Δ) |
|---|---:|---:|---:|---:|---:|---|---|---|
| s42 (Exploratory) | +26 | +3.43 | +3.57 | +2 | -28 | +32 / −6 | 3 / 1 / 28 | `bg13_c2_n093`(+28), `bg17_c3_n044`(-4), `bg55_c3_n003`(+1), `bg71_c3_n001`(+1) |
| s43 (Replication) | +16 | +2.11 | +2.49 | +28 | -44 | +46 / −30 | 1 / 4 / 27 | `bg13_c2_n093`(+44), `bg17_c3_n044`(-7), `bg18_c3_n041`(-11), `bg23_c3_n032`(-7), `bg55_c3_n003`(-3) |
| s44 (Replication) | +1 | +0.13 | +0.10 | -1 | +0 | +2 / −1 | 1 / 0 / 31 | `bg66_c3_n001`(+1) |

### Three-Seed Means ± SD (Seeds 42, 43, 44)
| System Family | Models | Routed | Mean Joint Acc ± SD | Mean Macro-F1 ± SD | Mean Bad→Good (/250) | Mean Good→Bad (/507) | Mean Excl `bg13` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SEEDRA alone (reference)** | 1 | 0.0% | 88.11% ± 0.70% | 85.74% ± 1.10% | 19.00 (7.60%) | 59.00 | 93.88% |
| **SEEDRA + MaxViT (routed)** | 2 | 30.8% | 90.00% ± 2.20% | 87.79% ± 2.63% | 28.67 (11.47%) | 35.00 | 92.42% |
| SEEDRA + MaxViT (equal avg) | 2 | 0.0% | 88.20% ± 0.42% | 85.78% ± 0.58% | 18.67 (7.47%) | 62.00 | 93.93% |
| MaxViT alone | 1 | 0.0% | 85.51% ± 2.00% | 82.08% ± 1.87% | 33.67 (13.47%) | 73.33 | 87.20% |
| ConvNeXt alone | 1 | 0.0% | 87.23% ± 1.12% | 84.85% ± 1.34% | 22.33 (8.93%) | 70.00 | 92.87% |
| ConvNeXt + MaxViT (routed) | 2 | 30.2% | 89.34% ± 2.58% | 87.11% ± 2.57% | 31.33 (12.53%) | 45.67 | 91.57% |
| ConvNeXt + MaxViT (equal avg) | 2 | 0.0% | 87.58% ± 0.66% | 84.95% ± 1.07% | 19.33 (7.73%) | 72.67 | 93.37% |

## 3. Multi-Seed Ensembles (3 & 6 Independent Checkpoints)
| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |
|---|---:|---|---:|---:|---|---|---:|---:|---:|---|
| 3-SEEDRA ensemble | 3 | 0 (0.0%) | 677/757 (89.43%) | 87.82% | 18/250 (7.20%) | 54/507 (10.65%) | 0/48 | 81/81 | 45/93 | 632/664 (95.18%, F1 90.57%) |
| 3-MaxViT ensemble | 3 | 0 (0.0%) | 653/757 (86.26%) | 82.79% | 25/250 (10.00%) | 79/507 (15.58%) | 9/48 | 80/81 | 53/93 | 600/664 (90.36%, F1 86.40%) |
| 3-ConvNeXt ensemble | 3 | 0 (0.0%) | 667/757 (88.11%) | 85.58% | 23/250 (9.20%) | 64/507 (12.62%) | 0/48 | 81/81 | 44/93 | 623/664 (93.83%, F1 89.39%) |
| **3-SEEDRA routed with 3-MaxViT (6 ckpts)** | 6 | 233 (30.8%) | 691/757 (91.28%) | 89.75% | 18/250 (7.20%) | 40/507 (7.89%) | 15/48 | 79/81 | 59/93 | 632/664 (95.18%, F1 90.57%) |
| 3-SEEDRA equal-avg with 3-MaxViT (6 ckpts) | 6 | 0 (0.0%) | 671/757 (88.64%) | 86.19% | 19/250 (7.60%) | 66/507 (13.02%) | 0/48 | 81/81 | 45/93 | 626/664 (94.28%, F1 89.03%) |
| 3-ConvNeXt routed with 3-MaxViT (6 ckpts) | 6 | 227 (30.0%) | 682/757 (90.09%) | 87.65% | 24/250 (9.60%) | 49/507 (9.66%) | 15/48 | 79/81 | 59/93 | 623/664 (93.83%, F1 88.53%) |
| 3-ConvNeXt equal-avg with 3-MaxViT (6 ckpts) | 6 | 0 (0.0%) | 667/757 (88.11%) | 85.63% | 19/250 (7.60%) | 71/507 (14.00%) | 0/48 | 81/81 | 44/93 | 623/664 (93.83%, F1 89.47%) |
- **6-ckpt ensemble vs 3-SEEDRA group diff:** fixed `+17`, lost `-3` (net `+14`); groups W/L/T `3/1/28` (`bg13_c2_n093`(+14), `bg17_c3_n044`(-2), `bg66_c3_n001`(+1), `bg71_c3_n001`(+1)).

### Separate Four-Checkpoint Replay (3 SEEDRA + Single MaxViT Seed 42 Only — NOT Three Independent MaxViT Runs)
| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |
|---|---:|---|---:|---:|---|---|---:|---:|---:|---|
| 3-SEEDRA routed with MaxViT 42 only (4 ckpts) | 4 | 233 (30.8%) | 703/757 (92.87%) | 91.27% | 20/250 (8.00%) | 26/507 (5.13%) | 30/48 | 77/81 | 73/93 | 630/664 (94.88%, F1 89.07%) |
| 3-ConvNeXt routed with MaxViT 42 only (4 ckpts) | 4 | 227 (30.0%) | 694/757 (91.68%) | 89.19% | 26/250 (10.40%) | 35/507 (6.90%) | 30/48 | 77/81 | 73/93 | 621/664 (93.52%, F1 87.03%) |
- **4-ckpt replay vs 3-SEEDRA group diff:** fixed `+32`, lost `-6` (net `+26`); groups W/L/T `3/1/28` (`bg13_c2_n093`(+28), `bg17_c3_n044`(-4), `bg66_c3_n001`(+1), `bg71_c3_n001`(+1)).

## 4. Reproduction Instructions
```bash
python no-upload/maxvit_routing_replication.py --dry-run
python no-upload/maxvit_routing_replication.py
python no-upload/maxvit_routing_replication.py --report-only
```
