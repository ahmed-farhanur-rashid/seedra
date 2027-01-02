# SEEDRA — Internal Grouped Test Evaluation of Three Frozen 224 px Systems (A, B, C)

> **Benchmark & Audit Disclosure:** Internal grouped benchmark (`classification_v4_burst_70_15_15`, `n = 758` across `27` whole burst groups; test ID fingerprint `9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc`). Split audit records **`61` historical preprocessing references in test** (`annotated_partitions={'test': 61, 'train': 143, 'val': 60}`); earlier 512 px models used a different historical v2 test partition. **Not a pristine independent external test.** Ujjal's external collection remains completely sealed. Historical v2 ledger (`outputs/confirmatory/`) untouched. Prior v4 test evaluations found: `none`. Localization fallbacks on test: `3/758` (kept in denominator).
> **Protocol Preservation:** Original SEEDRA (`A`) remains the development reference; `B` is the pre-registered primary comparison against `A`; `C` is exploratory only. No winner selected, calibrated, or retuned on test.

## 1. Test Performance Summary (`n = 758`)
| System | Correct / 758 (Acc) | Macro-F1 | Lic / Crop / Qual Acc | Bad→Good | Good→Bad | Routed (Changed) | ≥92% (≥698)? |
|---|---:|---:|---:|---:|---:|---:|---|
| **A** · 3-SEEDRA reference | 668/758 (88.13%) | 0.795370 | 98.81% / 97.23% / 91.03% | 67/269 (24.91%) | 1/489 (0.20%) | 0 (0 chg) | NO |
| **B** · Primary: 3-SEEDRA + 3 lower-LR MaxViT mean | 651/758 (85.88%) | 0.771882 | 98.81% / 97.23% / 88.79% | 83/269 (30.86%) | 2/489 (0.41%) | 184 (23 chg) | NO |
| **C** · Exploratory: 3-SEEDRA + 3 orig-LR MaxViT majority | 668/758 (88.13%) | 0.795370 | 98.81% / 97.23% / 91.03% | 67/269 (24.91%) | 1/489 (0.20%) | 184 (12 chg) | NO |

### Separate 92% Threshold & Defective-Acceptance Trade-Off Checks
- **System A (Reference):** ≥92% (`≥698/758`): **`NO`** (`668/758`, `88.13%`).
- **System B (Primary):** ≥92% (`≥698/758`): **`NO`** (`651/758`, `85.88%`); calls more defective seeds good than A: **`YES`** (`83` vs `67`, Δ `+16`, rate Δ `+5.95 pp`).
- **System C (Exploratory):** ≥92% (`≥698/758`): **`NO`** (`668/758`, `88.13%`); calls more defective seeds good than A: **`NO`** (`67` vs `67`, Δ `+0`, rate Δ `+0.00 pp`).

## 2. Paired Contrasts (`B − A` Primary, `C − A` Exploratory) & 10,000-Draw Group Bootstrap
- **Test burst groups per true joint class (`27` total):** `c0`=6, `c1`=8, `c2`=2, `c3`=4, `c4`=2, `c5`=2, `c6`=2, `c7`=1. **Single-group class(es): `[7]`** (class 7 has only 1 test group — resampling within class 7 has zero within-class variance, limiting bootstrap precision).

| Contrast | Routed | Changed | Corrected / Lost (Net) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T | Top-Group Share of Gains |
|---|---:|---:|---:|---|---|---|---|---:|
| **B − A** (Primary) | 184 | 23 | +3 / −20 (-17) | `-2.24 pp` (`[-5.96, -0.12]`) | `-2.35 pp` (`[-5.37, -0.14]`) | `+5.95 pp` (`[+0.00, +14.23]`) | 1/4/22 | 100.0% |
| **C − A** (Exploratory) | 184 | 12 | +6 / −6 (+0) | `+0.00 pp` (`[-1.89, +1.58]`) | `+0.00 pp` (`[-1.80, +1.88]`) | `+0.00 pp` (`[-4.37, +4.86]`) | 2/1/24 | 60.0% |

- **Changed test burst groups (`B − A`):** `tg_15` (c2, n=32): 31→30 (-1), `tg_17` (c3, n=55): 53→54 (+1), `tg_18` (c3, n=35): 32→20 (-12), `tg_19` (c3, n=26): 23→21 (-2), `tg_20` (c3, n=13): 6→3 (-3)
- **Changed test burst groups (`C − A`):** `tg_17` (c3, n=55): 53→55 (+2), `tg_18` (c3, n=35): 32→27 (-5), `tg_20` (c3, n=13): 6→9 (+3)

## 3. Per-Class Support, Recall & Confusion Matrices
#### Confusion Matrix — System A (`rows = truth 0..7, cols = pred 0..7`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 186 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 189 | 98.41% |
| `c1` ['licensed', 'kumra', 'bad'] | 15 | 14 | 0 | 1 | 0 | 0 | 0 | 0 | 30 | 46.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 62 | 98.39% |
| `c3` ['licensed', 'usta', 'bad'] | 1 | 0 | 6 | 114 | 1 | 0 | 3 | 4 | 129 | 88.37% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 0 | 0 | 51 | 0 | 0 | 0 | 51 | 100.00% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 24 | 17 | 2 | 2 | 45 | 37.78% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 186 | 1 | 187 | 99.47% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 11 | 15 | 39 | 65 | 60.00% |

#### Confusion Matrix — System B (`rows = truth 0..7, cols = pred 0..7`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 186 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 189 | 98.41% |
| `c1` ['licensed', 'kumra', 'bad'] | 15 | 14 | 0 | 1 | 0 | 0 | 0 | 0 | 30 | 46.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 60 | 1 | 0 | 0 | 0 | 0 | 62 | 96.77% |
| `c3` ['licensed', 'usta', 'bad'] | 1 | 0 | 22 | 98 | 1 | 0 | 3 | 4 | 129 | 75.97% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 0 | 0 | 51 | 0 | 0 | 0 | 51 | 100.00% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 24 | 17 | 2 | 2 | 45 | 37.78% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 186 | 1 | 187 | 99.47% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 11 | 15 | 39 | 65 | 60.00% |

#### Confusion Matrix — System C (`rows = truth 0..7, cols = pred 0..7`)
| True \ Pred | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` ['licensed', 'kumra', 'good'] | 186 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 189 | 98.41% |
| `c1` ['licensed', 'kumra', 'bad'] | 15 | 14 | 0 | 1 | 0 | 0 | 0 | 0 | 30 | 46.67% |
| `c2` ['licensed', 'usta', 'good'] | 1 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 62 | 98.39% |
| `c3` ['licensed', 'usta', 'bad'] | 1 | 0 | 6 | 114 | 1 | 0 | 3 | 4 | 129 | 88.37% |
| `c4` ['unlicensed', 'kumra', 'good'] | 0 | 0 | 0 | 0 | 51 | 0 | 0 | 0 | 51 | 100.00% |
| `c5` ['unlicensed', 'kumra', 'bad'] | 0 | 0 | 0 | 0 | 24 | 17 | 2 | 2 | 45 | 37.78% |
| `c6` ['unlicensed', 'usta', 'good'] | 0 | 0 | 0 | 0 | 0 | 0 | 186 | 1 | 187 | 99.47% |
| `c7` ['unlicensed', 'usta', 'bad'] | 0 | 0 | 0 | 0 | 0 | 11 | 15 | 39 | 65 | 60.00% |

## 4. Pre-Test Verification Audit
- All 9 Appendix checkpoints verified (run ID, seed, best epoch, `best.pt` SHA-256, split & cache digests, vocabulary).
- Saved validation replay reproduced A=`677` (`0.8782122613`), B=`702` (`0.9120910713`), C=`705` (`0.9150851281`), `233` routed / `524` untouched.
- Live 9-checkpoint validation inference parity check passed (`0/757` prediction mismatches across all 9 models).
- Frozen specification SHA-256: `0530b7483d02973c15a877dffbefd17f2abb5370fdfd6e69640217278df0148f`

## 5. Reproduction
```bash
python scripts/studies/evaluate_internal_test.py --verify-only
python scripts/studies/evaluate_internal_test.py
```
