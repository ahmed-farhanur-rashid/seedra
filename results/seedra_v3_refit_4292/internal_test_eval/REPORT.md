# SEEDRA-v3 — Matched Full-Dev (4,292) Internal Test Comparison (`n = 758`)

> **Disclosure:** All models trained identically on the `4,292` development images (`49` burst groups) for fixed `20` epochs (`backbone_lr=2.5e-05`, `label_smoothing=0.05`, `EMA=0.995`, zero test peeking). Evaluated on the disjoint `758`-image v4 internal test (`27` burst groups). Seeds: `[42, 43, 44]`. Ujjal's external collection remains sealed.

| Model | Mean ± SD Single-Seed Acc | Mean ± SD F1 | Ens Correct / 758 (Acc) | Ens Macro-F1 | Bad→Good / 269 | Good→Bad / 489 | Def Kumra→Good / 75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `seedra_swin_v3` | 90.41% ± 1.65% | 0.8406 ± 0.0233 | **687/758 (90.63%)** | **0.8399** | 51/269 (18.96%) | 1/489 (0.20%) | 30/75 |
| `swin_tiny_patch4_window7_224` | 88.79% ± 0.46% | 0.8209 ± 0.0085 | **679/758 (89.58%)** | **0.8329** | 51/269 (18.96%) | 0/489 (0.00%) | 26/75 |
| `convnext_tiny` | 87.99% ± 1.52% | 0.8001 ± 0.0197 | **674/758 (88.92%)** | **0.8138** | 63/269 (23.42%) | 1/489 (0.20%) | 35/75 |
| `maxvit_tiny_tf_224` | 89.36% ± 0.33% | 0.8169 ± 0.0016 | **686/758 (90.50%)** | **0.8369** | 37/269 (13.75%) | 3/489 (0.61%) | 29/75 |
| `tf_efficientnetv2_s` | 86.76% ± 1.20% | 0.7817 ± 0.0178 | **662/758 (87.34%)** | **0.7890** | 54/269 (20.07%) | 4/489 (0.82%) | 35/75 |
| `densenet201` | 87.38% ± 0.81% | 0.7930 ± 0.0155 | **668/758 (88.13%)** | **0.8057** | 60/269 (22.30%) | 2/489 (0.41%) | 34/75 |
| `deit_small_patch16_224` | 86.63% ± 0.65% | 0.7905 ± 0.0123 | **666/758 (87.86%)** | **0.8092** | 59/269 (21.93%) | 1/489 (0.20%) | 25/75 |
| `resnet50` | 80.39% ± 0.40% | 0.6991 ± 0.0091 | **614/758 (81.00%)** | **0.7143** | 67/269 (24.91%) | 25/489 (5.11%) | 25/75 |

## Paired `SEEDRA-v3 − Baseline` (10,000 Common Whole-Group Draws, Seed 42; Class 7 = 1 Group)
| Contrast | Net (Corr / Lost) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T |
|---|---:|---|---|---|---:|
| `seedra_swin_v3_minus_swin_tiny_patch4_window7_224` | +8 (+16 / −8) | `+1.06 pp` (`[-0.57, +4.01]`) | `+0.70 pp` (`[-1.15, +4.68]`) | `+0.00 pp` (`[-2.64, +2.01]`) | 2/2/23 |
| `seedra_swin_v3_minus_convnext_tiny` | +13 (+25 / −12) | `+1.72 pp` (`[-0.24, +4.05]`) | `+2.62 pp` (`[-0.63, +5.09]`) | `-4.46 pp` (`[-7.50, -0.43]`) | 6/2/19 |
| `seedra_swin_v3_minus_maxvit_tiny_tf_224` | +1 (+24 / −23) | `+0.13 pp` (`[-2.56, +3.35]`) | `+0.30 pp` (`[-3.08, +4.12]`) | `+5.20 pp` (`[+1.79, +9.23]`) | 6/6/15 |
| `seedra_swin_v3_minus_tf_efficientnetv2_s` | +25 (+47 / −22) | `+3.30 pp` (`[+0.57, +7.39]`) | `+5.09 pp` (`[+1.29, +10.08]`) | `-1.12 pp` (`[-5.85, +3.40]`) | 12/2/13 |
| `seedra_swin_v3_minus_densenet201` | +19 (+32 / −13) | `+2.51 pp` (`[+0.00, +6.36]`) | `+3.43 pp` (`[-0.04, +7.56]`) | `-3.35 pp` (`[-6.29, +0.41]`) | 6/4/17 |
| `seedra_swin_v3_minus_deit_small_patch16_224` | +21 (+38 / −17) | `+2.77 pp` (`[+0.27, +6.96]`) | `+3.07 pp` (`[+0.38, +8.03]`) | `-2.97 pp` (`[-7.05, +0.00]`) | 6/3/18 |
| `seedra_swin_v3_minus_resnet50` | +73 (+93 / −20) | `+9.63 pp` (`[+5.81, +17.36]`) | `+12.57 pp` (`[+8.57, +19.98]`) | `-5.95 pp` (`[-9.50, -3.72]`) | 17/2/8 |
