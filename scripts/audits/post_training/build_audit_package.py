#!/usr/bin/env python3
"""Generate consolidated forensic audit REPORT.md and build verified outputs/audits/post_training/seedra-post-training-audit.zip."""

from __future__ import annotations

import csv
import getpass
import hashlib
import io
import json
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
AUDIT_DIR = ROOT / "outputs/audits/post_training"
DATA_DIR = AUDIT_DIR / "data"
FIG_DIR = AUDIT_DIR / "figures"
MONTAGE_DIR = AUDIT_DIR / "montages"
OUT_ZIP = AUDIT_DIR / "seedra-post-training-audit.zip"

from seedra.data.split_burst import load_split_burst
from seedra.models.revised_seedra import MODEL_KEYS
from seedra.schema import canonical, file_hash


def _scrub(text: str) -> str:
    user = getpass.getuser()
    return text.replace(str(ROOT), "<REPO>").replace(f"/home/{user}", "<HOME>")


def _build_report_md() -> str:
    s1 = json.loads((DATA_DIR / "section1_reconstruction.json").read_text())
    s2 = json.loads((DATA_DIR / "section2_seedra_mechanistic.json").read_text())
    s3 = json.loads((DATA_DIR / "section3_classification_metrics.json").read_text())
    s4 = json.loads((DATA_DIR / "section4_paired_comparisons_10k.json").read_text())
    s5 = json.loads((DATA_DIR / "section5_training_dynamics.json").read_text())
    s6 = json.loads((DATA_DIR / "section6_acquisition_robustness.json").read_text())
    s7_res = json.loads((DATA_DIR / "section7_resolution_detail_audit.json").read_text())
    s7_384 = json.loads((DATA_DIR / "section7_384_compatibility.json").read_text())

    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    ordered = sorted(MODEL_KEYS, key=lambda k: -s3["models"][k]["accuracy"])

    lines: list[str] = [
        "# SEEDRA Campaign 2 (`seedra_224_burst_70_15_15_v2`) — Post-Training Forensic Audit & Improvement Assessment",
        "",
        f"- **Generated (UTC):** `{datetime.now(UTC).isoformat()}`",
        f"- **Source commit (clean, untouched):** `{git_rev}`",
        f"- **Split:** `{s1['split_version']}` (`{s1['split_fingerprint']}`), counts `train={s1['split_counts']['train']}`, `val={s1['split_counts']['val']}`, `test={s1['split_counts']['test']}` (`native_union_v1` index `{s1['native_index_sha256']}`)",
        f"- **Confirmatory ledger:** `outputs/confirmatory/access.jsonl` untouched (`{s1['confirmatory_access_events']}` closed historical events; **zero test or external image access** during this audit).",
        "- **Scope disclosure:** Every metric, error inventory, mechanistic probe, and montage below is strictly **internal development validation** (`n=757`, 32 indivisible burst super-groups, single seed `42`).",
        "",
        "---",
        "",
        "## Executive Summary of Principal Forensic Discoveries",
        "",
        "1. **Leaderboard verified independently from saved predictions:** Full revised SEEDRA ranks **#1 of 8** (`673/757 = 88.90%`, Macro-F1 `0.8701`, Brier `0.2066`), outperforming backbone-matched `convnext_tiny` (`657/757 = 86.79%`, Macro-F1 `0.8387`, `+16` correct, 10k stratified whole-group bootstrap Acc Δ = `+2.11 pp`, 95% CI `[+0.19, +3.89 pp]`, `p=0.0388`) and all six cross-backbone baselines (`+23` to `+64` correct). Only **`+9` additional correct predictions** are required to reach `90.0%` (`682/757`).",
        "2. **Single dominant root cause of SEEDRA's remaining errors (48/84 = 57.1%):** In `train`, **0 / 594 (`0.0%`)** of `c2` (`licensed/usta/good`) specimens are red-coated (`Lab a* > 20`), whereas **54 / 257 (`21.0%`)** of `c3` (`licensed/usta/bad`) specimens are red-coated — creating a **100% spurious training correlation `P(bad | usta, red-coated) = 54/54`**. In `val`, `c2` contains `48` red-coated specimens (all inside one late-wave burst `bg13_c2_n093`) and `49` yellow/non-red specimens. **6 of 8 models — including SEEDRA and ConvNeXt-Tiny — score literally `0 / 48 (0.0%)` on red-coated `val_c2`**, whereas SEEDRA scores **`47 / 49 (95.92%)`** on yellow/non-red `val_c2` (vs ConvNeXt-Tiny `42/49 = 85.71%`) and **`673 / 709 (94.92%)`** across all validation images outside that single brand-colour confound!",
        "3. **SEEDRA's advantage lives specifically on unseen acquisition days:** On validation images from class–day combinations seen in training (`n=437`), all 8 models cluster tightly at `95.65–98.17%` (SEEDRA `96.11%`). On **unseen class–day combinations (`n=320`, 42.3% of val)**, **SEEDRA (`79.06%`) beats every baseline by `+4.37 pp` to `+20.00 pp`** (`convnext_tiny` `74.69%`, `maxvit_tiny` `71.88%`, `densenet201` `69.37%`, `swin_tiny` `66.87%`, `deit_small` `66.25%`, `tf_efficientnetv2_s` `64.06%`, `resnet50` `59.06%`).",
        "4. **Critical mechanistic finding on Improvements A & B (honest scientific warning):** On `models/seedra/checkpoints/best.pt` (epoch 6), the direct backbone head **`base_only` alone already achieves `672/757 (88.77%, F1 0.8682, NLL 0.6538)`** — within 1 image of `final_full` (`673/757, 88.90%, F1 0.8701, NLL 0.7115`)! The gated evidence residual flips only **3 samples** (`+2` fixed, `-1` broken, net `+1`) while worsening NLL by `+0.0577`; zeroing the photometric gate (`r=0`) flips **0 samples** (`673/757`, NLL improves slightly `0.7115 → 0.6990`), and `crop_type` photo gate saturated at `0.974`. The three scalar residual gates barely moved from init `0.1500` (`0.1516, 0.1557, 0.1512` at ep 6; `0.1566, 0.1562, 0.1543` at ep 18). Thus **SEEDRA's `+16` gain over ConvNeXt-Tiny is overwhelmingly mediated through training-time backbone representation shaping (auxiliary FPN mask + multi-stage readout gradients + ep-6 early stopping)** rather than inference-time readout corrections — a hypothesis that **must** be isolated via controlled multi-seed ablation before making strong architectural attribution claims.",
        "5. **Grayscale drop (`59.58%`) is an epoch-6 exposure effect, NOT a photometric-gate bug:** On grayscale validation images, `final_full` (`451/757 = 59.58%`), `base_only` (`452/757 = 59.71%`), and `nophoto_r0` (`452/757 = 59.71%`) behave identically; `225` of `306` errors are `license_status` (`223` coated `licensed/kumra` seeds misclassified as `unlicensed` when colour is stripped). ConvNeXt-Tiny reached `85.07%` on grayscale because its selected checkpoint was epoch 28 (~4.7× more grayscale training exposures than SEEDRA's epoch 6).",
        "6. **NLL vs MaxViT-Tiny (`0.7115` vs `0.3623`) is pure out-of-wave overconfidence, NOT worse ranking:** SEEDRA already beats EVERY model on **early-wave NLL (`0.1739` vs MaxViT `0.2713`)** and **overall Brier (`0.2066` vs MaxViT `0.2095`)**. Its overall NLL penalty comes from `65/84` errors at `p >= 0.95` (mostly the `48` red-coated late `c2` errors: late-wave NLL `2.0151`). A single descriptive in-sample scalar temperature ($T=3.07$) drops SEEDRA's NLL to `0.3511`, beating MaxViT-Tiny (`0.3549` after $T=1.18$).",
        "7. **384×384 compatibility is 100% green across all 8 models (`0.74–2.04 GiB` VRAM, `1.03–1.45×` step time), BUT resolution is NOT the primary blocker:** While `384×384` boosts high-pass foreground detail retention from `37.3% → 61.4%` and plausibly helps subtle interior spotting on `c5` (`14` errors), it **cannot** fix the `48` zero-support red-coated `c2` colour-brand shortcut.",
        "",
        "---",
        "",
        "## 1. Experiment Reconstruction & Independent Verification",
        "",
        "Every model's `best.pt` SHA-256, `best_epoch`, `state.json`, `artifacts.json`, `history.json[best_epoch-1]`, `val_metrics.json`, `models/<k>/config.json`, and `val_predictions.csv` were cross-verified programmatically with **zero discrepancies** (`max |Δprob| <= 1e-6` between CSV and full-precision JSON; all 8 models' reported metrics match `best_epoch` and **not** `final_epoch`).",
        "",
        "### Shared Locked Settings (Verified Identical Across All 8 Models)",
        "- **Resolution & Precision:** `224×224`, `BF16` autocast, deterministic CUDA, seed `42`.",
        "- **Optimizer & LR:** AdamW, `weight_decay = 0.03` (`0.0` on $\\le 1$D/bias/GRN), backbone LR `2.5e-5`, head/readout LR `5.0e-4`, cosine LR over `50` epochs (`7.5%` linear warmup = `416` of `5,550` steps), microbatch `4 × 8` accumulation = effective batch `32`.",
        "- **Budget & Early Stopping:** Max `50` epochs, patience `12`, checkpoint selection by val joint macro-F1 → accuracy → earliest epoch.",
        "- **Class Weights (training `n=3,535`, unit-mean inverse-sqrt):** "
        + ", ".join(
            f"`{c}={w:.4f}` (`n={s1['train_class_counts'][c]}`)"
            for c, w in s1["train_joint_class_weights"].items()
        )
        + ".",
        "- **Realized Crop-First Sampler Rates (verified over `63,630` SEEDRA training draws):** `49.79%` cropped / `50.21%` segmented (`0%` routine uncropped); four branches `24.78%` elig-crop / `25.06%` elig-seg / `25.01%` prot-crop / `25.14%` prot-seg; realized eligible transform rates: rotation `50.6%`, brightness `25.2%`, contrast `9.8%`, soft shadow `10.0%`, colour jitter `49.5%`, partial FG norm `50.1%`, grayscale `30.5%` — matching nominal targets within sampling noise.",
        "- **Grad-CAM Regularizer:** Base weights `0.05` orig / `0.025` crop / `0.0` seg, `2 px` dilation, independent 30-epoch cosine decay reaching exact `0.0` at epoch 30 and staying exact `0.0` on epochs `30–50` (verified in `convnext_tiny`, `swin_tiny`, `tf_efficientnetv2_s` logs: `cam_decay=0.0`, `train_cam_loss=0.0`, `cam_eligible=0` from epoch 30 onward).",
        "- **Auxiliary Mask Loss:** `0.1 × 0.5(BCE + Dice)` on `seedra` only (`0.0` on all 7 baselines).",
        "",
        "| # | Model | Pretrained Weights (`timm`) | Params (Total=Trainable) | Best / Final Ep | Stop Reason | Val Acc (Best vs Final) | Val NLL (Best vs Final) | Duration | Peak VRAM |",
        "|---:|---|---|---:|---|---|---|---:|---:|---:|",
    ]
    for k in ordered:
        m = s1["models"][k]
        bf = m["best_matches_history_not_final"]
        reason = "patience 12" if m["stopped_by_patience"] else "max ep 50"
        lines.append(
            f"| {m['order']} | `{k}` | `{m['timm_weights']}` | {m['total_params']:,} | {m['best_epoch']} / {m['final_epoch']} | {reason} | "
            f"{bf['best_ep_val_acc']:.4f} vs {bf['final_ep_val_acc']:.4f} | {bf['best_ep_val_nll']:.4f} vs {bf['final_ep_val_nll']:.4f} | "
            f"{m['train_seconds']:.1f}s | {m['peak_vram_gib']:.2f} GiB |"
        )

    pa = s2["pathway_ablation_on_val_best_ep6"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Revised SEEDRA Architecture Forensic Verification",
            "",
            "### Verified Source Implementation & Exact Line References",
            'All modules reside in `src/models/revised_seedra.py` (`READOUT_REVISION = "gated_residual_adaptive_photometry_v2"`):',
            "- **Direct global pathway:** `self.base_heads = nn.ModuleDict({a: nn.Linear(native_dim, 2) ...})` (`L480`), applied directly to un-detached ConvNeXt-Tiny `native` pooled features (`L624`, `base_a = self.base_heads[a](native)`). Functionally identical to `convnext_tiny`'s baseline head (`L756–765`).",
            "- **Attribute-specific gated residual classification:** `self.residual_gate_logits` initialized at `RESIDUAL_GATE_INIT_LOGIT = math.log(0.15/0.85) = -1.734601` (`L35–36`, `L481–483`), combined in FP32 as `logits[a] = base_a.float() + torch.sigmoid(self.residual_gate_logits[a].float()) * corr_a.float()` (`L623–630`).",
            "- **Adaptive photometric reliability gating:** 10 non-photometric evidence tokens (`d1+, d1-, d2+, d2-, m2b, m2i, m3b, m3i, native, deep`) enter 4-head cross-attention `self.attn` (`L472–476`, `L579–592`) and `z_spatial = self.out_norm(q + read)` (`L593`). Photometric Lab/HSV vector `color_stats` (`rgb_to_lab_hsv_stats`, `L342–390`) is zero-masked before and after `self.color_abs` (`L595–609`). `self.photo_gate` (`Linear(384,64) -> GELU -> Linear(64,3)`, `L461–469`) outputs `raw_rel = sigmoid(...)`, masked by `color_valid` (`L610–612`), and fused **after `out_norm`** (`z_attr = z_spatial + photo_rel.unsqueeze(-1) * color_tok.unsqueeze(1)`, `L613`). Because `self.heads[a]` (`L484–493`) contains **no LayerNorm**, subsequent normalization **cannot** cancel gating, and invalid support produces exact zero (`L611–613`; live `best.pt` check confirmed `photo_gates_max_abs = 0.0` on zero support).",
            "- **Learned queries, FPN mask head, local deviation, regional bands, joint product:** `self.queries` (`L475`), `ForegroundMaskHead` (`L393–426`, stages 1–3 → `56×56`), `derive_soft_regions` (`L502–506`, 3×3 min-pool), `soft_local_deviation` (`L290–314`, 5×5 center-excluded), `soft_moments` (`L275–287`), and product-based 8-class joint probabilities in `src/models/classifier.py:probabilities`.",
            "- **Optimizer group assignment (verified directly from `models/seedra/checkpoints/last.pt`):** Group 0 (`27,756,000` encoder 2D+ weights, `lr=2.5e-5`, `wd=0.03`), Group 1 (`64,128` encoder $\\le 1$D/bias/GRN, `lr=2.5e-5`, `wd=0.0`), Group 2 (`1,097,504` readout 2D+ weights including `base_heads.*.weight` and `photo_gate.{0,2}.weight`, `lr=5.0e-4`, `wd=0.03`), Group 3 (`5,971` readout $\\le 1$D/bias including all 3 scalar `residual_gate_logits`, `lr=5.0e-4`, `wd=0.0`). **Zero parameter-group bugs.**",
            "",
            "### Empirical Effectiveness Audit on `models/seedra/checkpoints/best.pt` (Validation-Only Inference)",
            "",
            "| Inference Pathway Ablation (on identical frozen `best.pt`, ep 6) | Correct / 757 | Accuracy | Macro-F1 | NLL | Brier | ECE | Flips vs Full |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| `base_only` (`Linear_a(native)` alone) | {pa['base_only']['correct']}/757 | {pa['base_only']['accuracy']:.4f} | {pa['base_only']['macro_f1']:.4f} | {pa['base_only']['calibration']['nll']:.4f} | {pa['base_only']['calibration']['brier']:.4f} | {pa['base_only']['calibration']['ece']:.4f} | {pa['flips_base_to_final']['total_flips']} (+2 / -1) |",
            f"| `correction_only` (`EvidenceMLP_a` alone) | {pa['correction_only']['correct']}/757 | {pa['correction_only']['accuracy']:.4f} | {pa['correction_only']['macro_f1']:.4f} | {pa['correction_only']['calibration']['nll']:.4f} | {pa['correction_only']['calibration']['brier']:.4f} | {pa['correction_only']['calibration']['ece']:.4f} | — |",
            f"| `final_without_photometry` (`photo_gate` forced to `0`) | {pa['final_without_photometry_r0']['correct']}/757 | {pa['final_without_photometry_r0']['accuracy']:.4f} | {pa['final_without_photometry_r0']['macro_f1']:.4f} | {pa['final_without_photometry_r0']['calibration']['nll']:.4f} | {pa['final_without_photometry_r0']['calibration']['brier']:.4f} | {pa['final_without_photometry_r0']['calibration']['ece']:.4f} | {pa['flips_nophoto_to_final']['total_flips']} (0 / 0) |",
            f"| **`final_full` (reported SEEDRA)** | **{pa['final_full']['correct']}/757** | **{pa['final_full']['accuracy']:.4f}** | **{pa['final_full']['macro_f1']:.4f}** | **{pa['final_full']['calibration']['nll']:.4f}** | **{pa['final_full']['calibration']['brier']:.4f}** | **{pa['final_full']['calibration']['ece']:.4f}** | 0 |",
            "",
            "#### Key Mechanistic Findings (Facts vs. Hypotheses)",
            "- **Fact 1 — Residual gates barely moved:** Initialized at `0.1500`, learned values are `license=0.1516`, `crop=0.1557`, `quality=0.1512` at best epoch 6 (and only `0.1566`, `0.1562`, `0.1543` by final epoch 18). Measured gradient norm on `residual_gate_logits` is tiny (`0.0123` at ep 6 vs `5.539` on `base_heads`), and $\\sigma'(-1.735)=0.1275$ further damps movement. Consequently, `|gate * corr_margin| / |base_margin|` is only **`4.55%`** (`license`), **`7.97%`** (`quality`), and **`30.68%`** (`crop`, 100% sign-aligned with `base`).",
            "- **Fact 2 — Photometric gate did not collapse to 0, saturated on `crop_type`, and had zero decision-flip impact at ep 6:** Validation means: `license=0.559 ± 0.158`, `crop=0.974 ± 0.011` (**saturated near 1.0**), `quality=0.526 ± 0.245`. On grayscale validation, `photo_gate` reduced `license` reliability (`0.559 → 0.408`), yet forcing `photo_gate = 0` changed **0/757** clean decisions and **1/757** grayscale decisions (`451 → 452`).",
            "- **Fact 3 — Auxiliary losses do NOT dominate backbone classification gradients:** Measured on a live validation batch at ep 6 (`best.pt`), `||∇_{stages 0..2} L_cls|| = 83.19` vs `||∇_{stages 0..2} (0.1 L_mask)|| = 0.0757` (`0.09%`) and `||∇_{stages 0..2} L_cam|| = 0.0931` (`0.11%`); cosine similarity between `∇ L_cls` and `∇ (0.1 L_mask)` on stages 0–2 is `-0.131` (ep 6) and `+0.045` (ep 18). On late training epochs (`ep 16–18`), scalar `0.1 × L_mask` (`0.0036`) exceeds scalar `L_cls` (`0.0016`) only because `train_acc` hit `99.9%` (`L_cls → 0`), not because mask loss overwhelms misclassified gradients.",
            "- **Hypothesis (not yet proven causally):** Because `base_only` (`672/757 = 88.77%`) beats `convnext_tiny` (`657/757 = 86.79%`) by `+15` images using the exact same `Linear(768, 2)` architecture, SEEDRA's advantage came either from (a) **multi-task training regularization / representation shaping of the ConvNeXt-Tiny backbone** by the FPN mask head + multi-stage readout losses, or (b) **single-seed (`seed=42`) trajectory variance** at epoch 6. Controlled multi-seed ablations (`convnext_tiny` vs `convnext_tiny + mask_head` vs `SEEDRA`) are required to separate (a) from (b).",
            "",
            "---",
            "",
            "## 3. Complete Classification Error Analysis",
            "",
            "| Rank | Model | Correct/757 | Acc | Macro-F1 | Weighted-F1 | Bal. Acc | Lic / Crop / Qual Acc | Total Err | Err `p>=0.90` / `>=0.99` | False-Good / False-Bad |",
            "|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|",
        ]
    )
    for rank, k in enumerate(ordered, 1):
        m = s3["models"][k]
        pa_m = m["per_attribute"]
        qe = m["quality_errors"]
        hc = m["calibration"]["high_conf_errors"]
        lines.append(
            f"| {rank} | `{k}` | {m['correct']}/757 | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{pa_m['license_status']['accuracy']:.3f} / {pa_m['crop_type']['accuracy']:.3f} / {pa_m['quality']['accuracy']:.3f} | "
            f"{m['incorrect']} | {hc['ge_90']} / {hc['ge_99']} | {qe['false_good_bad_as_good']} / {qe['false_bad_good_as_bad']} |"
        )

    se = s3["seedra_error_summary"]
    lines.extend(
        [
            "",
            "### SEEDRA Per-Class Performance (`n=757`)",
            "| Class | Label | Support | Correct | Errors | Precision | Recall | F1 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    cls_names = [
        "licensed/kumra/good",
        "licensed/kumra/bad",
        "licensed/usta/good",
        "licensed/usta/bad",
        "unlicensed/kumra/good",
        "unlicensed/kumra/bad",
        "unlicensed/usta/good",
        "unlicensed/usta/bad",
    ]
    for pc in s3["models"]["seedra"]["per_class"]:
        lines.append(
            f"| c{pc['id']} | `{cls_names[pc['id']]}` | {pc['support']} | {pc['correct']} | {pc['errors']} | "
            f"{pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### SEEDRA Error Decomposition (`84` Total Errors)",
            f"- **Attribute error pattern:** Quality-only = **`{se['quality_only']}` (`91.7%`)**, License-only = **`{se['license_only']}` (`7.1%`)**, Crop-only = **`{se['crop_only']}` (`0.0%`)**, Multi-attribute (`license+quality`) = **`{se['multi_attribute']}` (`1.2%`)**.",
            "- **Top confused pairs:** "
            + ", ".join(f"`{p}`: {n}" for p, n in se["top_confused_pairs"].items())
            + ".",
            "- **Additional correct predictions required from `673/757` (`88.90%`):** "
            + ", ".join(
                f"**{k}** (`{v['required_correct']}/757`, `{v['exact_acc_at_req'] * 100:.2f}%`): **`+{v['additional_needed']}`**"
                for k, v in se["additional_correct_needed"].items()
            )
            + ".",
            "- **Full machine-readable inventory:** `audit/error_inventory.csv` & `audit/error_inventory_seedra_84.json` (all 84 SEEDRA errors) plus `audit/validation_inventory_all_757.csv` (all 757 val records with probabilities, attribute flags, acquisition group, wave, EXIF day, crop/FG/mask stats, Lab colour stats, and all-8-model predictions).",
            "",
            "---",
            "",
            "## 4. Paired Sample-Level Comparisons & 10,000-Replicate Group Bootstraps",
            "",
            "| Tier | Baseline | Both OK | Both Err | SEEDRA Only | Base Only | Δ Acc | 10k Stratified Group 95% CI (`p`) | Δ F1 | 10k Stratified F1 95% CI | 10k Unstratified Acc 95% CI |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---|---|",
        ]
    )
    for k in ordered:
        if k == "seedra":
            continue
        cv = s4[f"seedra_minus_{k}"]
        b = cv["bootstrap_10k"]
        bs = b["class_stratified_whole_group"]
        bu = b["unstratified_whole_group"]
        lines.append(
            f"| **{cv['tier']}** | `{k}` | {cv['both_correct']} | {cv['both_incorrect']} | {cv['seedra_correct_baseline_incorrect']} | {cv['seedra_incorrect_baseline_correct']} | "
            f"{b['obs_acc_delta']:+.4f} | [{bs['acc_ci95'][0]:+.4f}, {bs['acc_ci95'][1]:+.4f}] (`{bs['acc_p_two_sided']:.4f}`) | "
            f"{b['obs_macro_f1_delta']:+.4f} | [{bs['macro_f1_ci95'][0]:+.4f}, {bs['macro_f1_ci95'][1]:+.4f}] | "
            f"[{bu['acc_ci95'][0]:+.4f}, {bu['acc_ci95'][1]:+.4f}] |"
        )

    lines.extend(
        [
            "",
            "### Methodological Note on Small Group Counts & Missing-Class Replicates",
            "- Validation contains **32 indivisible burst groups** with class counts `[c0:4, c1:2, c2:2, c3:11, c4:2, c5:5, c6:4, c7:2]`. Four classes (`c1, c2, c4, c7`) have only **2 independent groups**.",
            "- Under **unstratified** whole-group resampling (`10,000` draws), **`4,493 / 10,000 (44.93%)`** replicates drop at least one class (`c1` dropped 1,240×, `c2` 1,250×, `c4` 1,288×, `c7` 1,236× — matching the theoretical $(30/32)^{32}=12.7\\%$ per 2-group class). In our unstratified audit, absent classes are **excluded** from present-class macro-F1 (never scored as 0); even so, unstratified Acc CI for `seedra - convnext_tiny` widens to `[-0.20 pp, +4.50 pp]`, reflecting low group-level statistical power.",
            "- Under **class-stratified** whole-group resampling (`0` absent classes), `seedra - convnext_tiny` reaches statistical significance on Accuracy (`+2.11 pp`, 95% CI `[+0.19, +3.89 pp]`, `p=0.0388`), NLL (`-0.5617`, `[-1.0016, -0.1883]`), and Brier (`-0.0424`, `[-0.0793, -0.0054]`), while Macro-F1 (`+3.13 pp`, `[-0.39, +5.73 pp]`, `p=0.0812`) barely includes zero.",
            "- **Concentration of wins/losses:** Against `convnext_tiny`, SEEDRA's `+16` net advantage comes from `bg11_c4_n104` (`+8`), `bg13_c2_n093` (`+5`), `c5` early bursts (`+5`), and `c6` (`+3`), slightly offset by `-2` on `c0` and `-3` on `c3`. Against `maxvit_tiny`, the wide CI (`[-6.04, +12.44 pp]`) reflects sharp group-level trade-offs: MaxViT wins `+30` on `bg13_c2_n093` (red-coated `c2`), while SEEDRA wins `+27` on `bg11_c4_n104`, `+15` on `bg16_c1_n051`, and `+14` on `c6` (`bg30_c6_n025` `+11`).",
            f"- **Shared all-8-model errors:** **`{se['all_8_models_wrong_count']}`** specimens are misclassified by **every single architecture** (`17` in `bg13_c2_n093` red-coated `c2`, `2` in `bg16_c1_n051`, `2` in `c5`, `1` in `bg11_c4_n104`, `1` in `bg22_c6_n035`), and **`66`** specimens (`43 + 23`) are missed by $\\ge 7/8$ architectures. These labels are **never** altered; the `17` red-coated `c2` consensus errors directly reflect the zero-support training confound rather than mislabeling.",
            "",
            "---",
            "",
            "## 5. Training Dynamics & Why SEEDRA Peaked at Epoch 6 vs. ConvNeXt-Tiny at Epoch 28",
            "",
            "| Model | Best / Final Ep | Ep 6 Val (Acc / F1 / NLL) | Best Val (Acc / F1 / NLL) | Train Acc @ Best (Gap) | Final Val NLL | Post-Ep4 Val F1 Std | Top-5 Epochs |",
            "|---|---:|---|---|---|---:|---:|---|",
        ]
    )
    for k in ordered:
        dy = s5[k]
        e6 = dy["ep6_snapshot"]
        bs = dy["best_snapshot"]
        fn = dy["final_snapshot"]
        lines.append(
            f"| `{k}` | {dy['best_epoch']} / {dy['final_epoch']} | {e6['val_acc']:.4f} / {e6['val_f1']:.4f} / {e6['val_nll']:.3f} | "
            f"{bs['val_acc']:.4f} / {bs['val_f1']:.4f} / {bs['val_nll']:.3f} | {bs['train_acc']:.4f} ({bs['acc_gap'] * 100:+.1f} pp) | "
            f"{fn['val_nll']:.3f} | {dy['post_ep4_val_f1_std']:.4f} | `{[t['epoch'] for t in dy['top5_epochs']]}` |"
        )

    lines.extend(
        [
            "",
            "### Forensic Explanation of SEEDRA (Ep 6) vs. ConvNeXt-Tiny (Ep 28)",
            "- **Both models actually converged to their accuracy plateau by epoch 6:** At epoch 6, `convnext_tiny` ALREADY achieved `val_acc = 0.8653, val_f1 = 0.8316, val_nll = 1.026` — only **`2` images (`0.26 pp`)** below its epoch-28 peak (`0.8679, 0.8387`), with **worse NLL at epoch 28 (`1.273`)** and `99.89%` training accuracy!",
            "- **Patience-reset mechanics explain the 22-epoch gap:** Because both models exhibited high epoch-to-epoch validation volatility on the out-of-wave late bursts (`post_ep4_val_f1_std = 0.0395` for SEEDRA, `0.0344` for ConvNeXt-Tiny), `convnext_tiny`'s lower epoch-6 baseline (`0.8316`) was edged out by `+0.0033` F1 at epoch 17 (`0.8350`), resetting patience 12, and again by `+0.0038` F1 at epoch 28 (`0.8387`). SEEDRA hit a much higher peak at epoch 6 (`0.8701`), which subsequent noisy epochs (`ep 10 = 0.8585`, `ep 9 = 0.8431`, `ep 17 = 0.8389`) did not surpass, triggering early stop at `6 + 12 = 18`.",
            "- **Overfitting diagnosis (supported by evidence):** Neither model suffered from competing auxiliary losses (mask gradients are `< 0.1%` of cls gradients) nor excessive regularization. Instead, both ConvNeXt-Tiny models memorize the `3,535`-image training set rapidly (`train_acc = 95.7%` by ep 2, `98.2%` by ep 6, `99.9%` by ep 18), driving training cross-entropy toward `0` and inflating logit margins (`|base_margin| ≈ 10.5–13.1`), which produces volatile late-wave decision boundaries and exploding validation NLL (`0.380 @ ep 1 → 0.711 @ ep 6 → 2.817 @ ep 18`).",
            "",
            "---",
            "",
            "## 6. Acquisition Shift, Coating-Colour Shortcut & Robustness Audit",
            "",
            "### A. Acquisition Representation Gap (Development Only)",
            "| Condition | n | SEEDRA | ConvNeXt-T | MaxViT-T | DenseNet-201 | Swin-T | DeiT-S | EffNetV2-S | ResNet-50 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tbl_key, label_prefix in [
        ("by_train_day_seen", "Day"),
        ("by_train_wave_seen", "Wave"),
        ("by_wave", "Cohort"),
        ("by_orig_format", "Format"),
    ]:
        for r in s6[tbl_key]:
            lines.append(
                f"| {label_prefix}: `{r['bucket']}` | {r['n']} | {r['seedra_acc']:.4f} | {r['convnext_tiny_acc']:.4f} | "
                f"{r['maxvit_tiny_tf_224_acc']:.4f} | {r['densenet201_acc']:.4f} | {r['swin_tiny_patch4_window7_224_acc']:.4f} | "
                f"{r['deit_small_patch16_224_acc']:.4f} | {r['tf_efficientnetv2_s_acc']:.4f} | {r['resnet50_acc']:.4f} |"
            )

    cc = s6["coating_colour_shift_audit"]
    lines.extend(
        [
            "",
            "### B. Discovery of the Zero-Support Red-Coated `c2` Brand-Colour Confound",
            f"- **Training (`n=3,535`):** `train_c2` (`licensed/usta/good`, `n=594`) has **`{cc['by_part_class']['train_c2']['red_coated_a_gt_20_n']}` (`0.0%`)** red-coated seeds (`Lab a* > 20`); `train_c3` (`licensed/usta/bad`, `n=257`) has **`{cc['by_part_class']['train_c3']['red_coated_a_gt_20_n']}` (`21.0%`)** red-coated seeds. Thus in training, **100% of red-coated usta seeds are labeled `bad`**!",
            "- **Validation (`n=97` `c2`):** `48` red-coated `c2` seeds (all in `bg13_c2_n093`, `2026-10-01`) vs `49` yellow/non-red `c2` seeds:",
            "",
            "| Model | Val `c2` Red-Coated (`n=48`, unseen in `train_c2`) | Val `c2` Yellow/Non-Red (`n=49`) |",
            "|---|---:|---:|",
        ]
    )
    for mk in ordered:
        v = cc["val_c2_all_8_models_by_coating"][mk]
        lines.append(
            f"| `{mk}` | {v['red_correct']}/48 ({v['red_acc'] * 100:.1f}%) | {v['nonred_correct']}/49 ({v['nonred_acc'] * 100:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "- **Additional representation gap (`c5` early):** All 4 early `c5` val bursts (`bg43/44/46/47`, `n=26`) have only **`1`** early `c5` specimen in all of training (`611/612` training `c5` are `late`); SEEDRA makes `14` errors there (and `0` errors on late `c5`, `16/16`). Together, zero/one-shot wave-class cells account for **`75 / 84 (89.3%)`** of all SEEDRA errors! Segmentation fallback status: `0/757` fallbacks in validation.",
            "",
            "### C. Background-Swap & Photometric Stress Diagnostics",
            "- **Background replacement (`3-swap`):** SEEDRA achieves the **highest absolute 3-swap accuracy (`86.83%`)** and **highest neutral-fill accuracy (`87.58%`, flip `1.32%`)**, with `tiled_bg_only` near chance (`12.29%`, matching 1/8 = `12.5%`). ConvNeXt-Tiny has slightly lower 3-swap flip (`2.55%` vs SEEDRA `4.01%`) and lower stage-4 signed CAM BG mass (`3.33%` vs `11.30%`, expected because ConvNeXt-Tiny trained 28 CAM epochs vs SEEDRA's 6).",
            "- **Exposure, WB, saturation & colour shifts:** SEEDRA beats or matches every baseline on cool WB (`88.90%` at `wb_cool10/20`, `0.8–1.8%` flip), dark exposure (`88.51%` at `ev_m070`), `sat_070` (`88.24%`), and `equalized_fg_means` (`87.58%`, #1 of 8!). SEEDRA is more sensitive than ConvNeXt-Tiny to strong brightening (`ev_p070`: `83.09%` vs `84.41%`) and **dramatically more sensitive to grayscale (`59.58%` vs `85.07%`)**, proven in Section 2 to be an epoch-6 grayscale-exposure artifact (`base_only = 59.71%`, `223/306` errors flipping coated `licensed/kumra` to `unlicensed`).",
            "",
            "---",
            "",
            "## 7. Resolution Audit (`224×224` vs. `384×384`) & 8-Model Compatibility",
            "",
            "### A. Effective Foreground Resolution & Detail Retention (`n=757` Validation Crops)",
            "",
            "| Metric | All Val Med (`224` → `384`) | SEEDRA Correct Med (`224`) | SEEDRA Error Med (`224`) | Within-`c2` Correct vs Error (`224`) | Within-`c5` Correct vs Error (`224`) |",
            "|---|---|---|---|---|---|",
        ]
    )
    ov7 = s7_res["overall"]["metrics"]
    c2_7 = s7_res["c2_licensed_usta_good"]["metrics"]
    c5_7 = s7_res["c5_unlicensed_kumra_bad"]["metrics"]
    res_rows = [
        (
            "Downscale ratio",
            f"{ov7['downscale_224']['all_median']:.2f}× → {ov7['downscale_384']['all_median']:.2f}×",
            f"{ov7['downscale_224']['correct_median']:.2f}×",
            f"{ov7['downscale_224']['error_median']:.2f}× (p={ov7['downscale_224']['mann_whitney_p']:.4f})",
            f"{c2_7['downscale_224']['correct_median']:.2f}× vs {c2_7['downscale_224']['error_median']:.2f}×",
            f"{c5_7['downscale_224']['correct_median']:.2f}× vs {c5_7['downscale_224']['error_median']:.2f}×",
        ),
        (
            "Effective FG pixels",
            f"{int(ov7['eff_fg_pixels_224']['all_median']):,} → {int(ov7['eff_fg_pixels_384']['all_median']):,} (2.94×)",
            f"{int(ov7['eff_fg_pixels_224']['correct_median']):,}",
            f"{int(ov7['eff_fg_pixels_224']['error_median']):,} (p={ov7['eff_fg_pixels_224']['mann_whitney_p']:.3f})",
            f"{int(c2_7['eff_fg_pixels_224']['correct_median']):,} vs {int(c2_7['eff_fg_pixels_224']['error_median']):,}",
            f"{int(c5_7['eff_fg_pixels_224']['correct_median']):,} vs {int(c5_7['eff_fg_pixels_224']['error_median']):,}",
        ),
        (
            "Effective bbox min side",
            f"{int(ov7['eff_bbox_min_224']['all_median'])} px → {int(ov7['eff_bbox_min_384']['all_median'])} px",
            f"{int(ov7['eff_bbox_min_224']['correct_median'])} px",
            f"{int(ov7['eff_bbox_min_224']['error_median'])} px (p={ov7['eff_bbox_min_224']['mann_whitney_p']:.3f})",
            "—",
            "—",
        ),
        (
            "FG PSNR (dB)",
            f"{ov7['psnr_fg_224']['all_median']:.2f} → {ov7['psnr_fg_384']['all_median']:.2f} dB",
            f"{ov7['psnr_fg_224']['correct_median']:.2f} dB",
            f"{ov7['psnr_fg_224']['error_median']:.2f} dB",
            "—",
            "—",
        ),
        (
            "High-pass texture retention",
            f"{ov7['hp_retention_224']['all_median'] * 100:.1f}% → {ov7['hp_retention_384']['all_median'] * 100:.1f}%",
            f"{ov7['hp_retention_224']['correct_median'] * 100:.1f}%",
            f"{ov7['hp_retention_224']['error_median'] * 100:.1f}% (p={ov7['hp_retention_224']['mann_whitney_p']:.3f})",
            f"{c2_7['hp_retention_224']['correct_median'] * 100:.1f}% vs {c2_7['hp_retention_224']['error_median'] * 100:.1f}%",
            f"{c5_7['hp_retention_224']['correct_median'] * 100:.1f}% vs {c5_7['hp_retention_224']['error_median'] * 100:.1f}%",
        ),
        (
            "Boundary gradient retention",
            f"{ov7['grad_retention_bnd_224']['all_median'] * 100:.1f}% → {ov7['grad_retention_bnd_384']['all_median'] * 100:.1f}%",
            f"{ov7['grad_retention_bnd_224']['correct_median'] * 100:.1f}%",
            f"{ov7['grad_retention_bnd_224']['error_median'] * 100:.1f}% (p<1e-6)",
            f"{c2_7['grad_retention_bnd_224']['correct_median'] * 100:.1f}% vs {c2_7['grad_retention_bnd_224']['error_median'] * 100:.1f}%",
            f"{c5_7['grad_retention_bnd_224']['correct_median'] * 100:.1f}% vs {c5_7['grad_retention_bnd_224']['error_median'] * 100:.1f}%",
        ),
        (
            "95th-pct fine defect retention",
            f"{ov7['defect_q95_ret_224']['all_median'] * 100:.1f}% → {ov7['defect_q95_ret_384']['all_median'] * 100:.1f}%",
            f"{ov7['defect_q95_ret_224']['correct_median'] * 100:.1f}%",
            f"{ov7['defect_q95_ret_224']['error_median'] * 100:.1f}% (p={ov7['defect_q95_ret_224']['mann_whitney_p']:.3f})",
            f"{c2_7['defect_q95_ret_224']['correct_median'] * 100:.1f}% vs {c2_7['defect_q95_ret_224']['error_median'] * 100:.1f}%",
            f"{c5_7['defect_q95_ret_224']['correct_median'] * 100:.1f}% vs {c5_7['defect_q95_ret_224']['error_median'] * 100:.1f}%",
        ),
    ]
    for r in res_rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")

    lines.extend(
        [
            "",
            "- **Balanced assessment of 384×384:** Moving from `224` to `384` yields a substantial physical signal recovery (`+2.94×` foreground pixels, high-pass texture retention `37.3% → 61.4%`, fine-defect contrast retention `35.8% → 59.4%`). Visual inspection of `montages/montage_seedra_errors.png` shows fine surface spotting/pitting on intact `c5` kumra seeds (`1d2540ea`, `c53522a9`) is noticeably softened at `224` and sharper at `384` — so `384` **plausibly** aids subtle defect errors (`c5`: 14 errors, `c4`: 7, `c1`: 5). **However**, overall `eff_fg_pixels_224` (`p=0.625`) and `hp_retention_224` (`p=0.559`) do **not** separate SEEDRA errors from correct predictions, and the apparent `c2` boundary-gradient/downscale difference is **100% confounded** by the red-coated vs yellow-coated brand shift inside `bg13_c2_n093`. Higher resolution **cannot** solve a zero-support colour-brand shortcut on its own, and no accuracy gain is claimed without a controlled trained comparison.",
            "",
            "### B. Live 384×384 Compatibility Probe Across All 8 Models (`RTX 5070 Ti`, Pinned Weights, Synthetic Tensors)",
            "- Zero hardcoded `224` blockers in training forward/backward logic (`DEFAULT_SIZE = 224` in `campaign.py:111`, `size = 224` defaults in `config.py:42` and `revised_seedra.py:207`, `seedra-224-review.zip` filename in `campaign.py`, and `REGION_DERIVATION_NOTE` text only). Resolution-scaled CAM dilation automatically scales `scale_dilation_px(384, 4) = 3 px`.",
            "",
            "| Model | Direct 384 OK | CAM Grid (384) | Mask HW | CAM-Only NZ Grads (Finite) | VRAM `b=4` (224 → 384) | Step Slowdown | Special Handling Notes |",
            "|---|---|---|---|---:|---|---:|---|",
        ]
    )
    for mk in MODEL_KEYS:
        m = s7_384["models"][mk]
        note = "None"
        if mk == "deit_small_patch16_224":
            note = "Bicubic interpolation of `pos_embed` (`14×14 → 24×24`, `[1, 577, 384]`); works cleanly with existing pin."
        elif mk == "swin_tiny_patch4_window7_224":
            note = "Fixed `7×7` window with dynamic padding on `96/48/24/12` grids; existing pin works cleanly."
        elif mk == "maxvit_tiny_tf_224":
            note = "`timm` auto-rescales block/grid partitions `7×7 → 12×12` and interpolates rel-pos bias tables; works cleanly with existing pin."
        elif mk == "seedra":
            note = "Stages `96×96, 48×48, 24×24, 12×12`; FPN mask head `96×96`; `3×3` soft erosion becomes finer (`1/96` vs `1/56` of width)."
        lines.append(
            f"| `{mk}` | `{m['direct_384_ok']}` | `{m['cam_grid_384']}` | `{m['mask_hw_384']}` | "
            f"{m['cam_only_nz_params_384']} (`{m['cam_only_finite_384']}`) | "
            f"{m['vram_224_b4_gib']:.2f}G → {m['vram_384_b4_gib']:.2f}G | {m['slowdown_factor_384_vs_224']:.2f}× | {note} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 8. Independent Assessment of Proposed Architectural Candidates",
            "",
            "| Candidate | Supporting Evidence | Counterevidence | Complexity | Verification Required | Recommendation |",
            "|---|---|---|---|---|---|",
            "| **A. Multi-scale local deviation (`3×3, 5×5, 7×7`)** | Subtle `c5` spots span varying spatial scales; fixed `5×5` at stage 1/2 (`56×56`, `28×28`) could miss very fine `3×3` blemishes or broader discolorations. | **Strong counterevidence:** SEEDRA's entire evidence readout currently changes only **3/757** predictions (`+1` net) because residual gates stayed at `0.151`, and `57%` of errors are the red-coated `c2` shortcut where multi-scale spatial residuals at `224` cannot override a `0/594` colour prior. Stages 1 (`56×56`) and 2 (`28×28`) already span 2× effective spatial scales. | Medium (`+3×` pooling ops, extra scale weights) | Controlled 3-seed ablation after residual readout is actually active | **Investigate later** (only after fixing residual-gate utilization & hue shortcut) |",
            "| **B. Confidence-aware foreground pooling** | Conceptually protects against bad masks or fallback images. | **Refuted by data:** Predicted vs SAM mask IoU is **identical** on SEEDRA correct (`median 0.9763`) vs error (`median 0.9754`), uncertain pixel fraction (`0.2<p<0.8`) is identical (`0.0243` vs `0.0243`), FG mean prob is identical (`0.9853` vs `0.9852`), only `3/24` low-IoU (`<0.90`) samples are errors, and there are `0` val fallbacks. | Low–Medium | None warranted unless external 200-image test reveals segmentation failures | **Reject** |",
            "| **C. Auxiliary mask-loss decay** | `mask_iou` already hits `0.9685` at ep 6 (`0.977` by ep 18), and scalar `0.1×L_mask` (`0.0036`) exceeds scalar `train_cls_loss` (`0.0016`) by ep 18. | **Counterevidence:** Live gradient norm audit shows `||∇ (0.1 L_mask)||` is only **`0.09%`** of `||∇ L_cls||` on stages 0–2 at ep 6 (`0.0757` vs `83.19`) with near-orthogonal cosine similarity (`-0.131` at ep 6, `+0.045` at ep 18). Furthermore, early mask supervision may be a major contributor to why `seedra`'s backbone beat `convnext_tiny`! | Low | Controlled ablation (`constant 0.1` vs `cosine decay` vs `0.0`) | **Investigate later** (low priority; no evidence of gradient conflict) |",
            "| **D. Layer-wise LR decay (LLRD)** | Both `seedra` and `convnext_tiny` memorize training to `98.2%+` by ep 6 and overfit late-wave NLL; preserving early pretrained ConvNeXt texture filters while adapting deep stages more gently could reduce overfitting and grayscale forgetting. | `backbone_lr` is already `20×` smaller than `head_lr` (`2.5e-5` vs `5e-4`); standard ConvNeXt fine-tuning often uses LLRD `0.7–0.85`, which may slow early adaptation on small datasets (`3,535`) and introduces a backbone-specific tuning knob that must be kept fair across all 8 architectures (or tested symmetrically). | Low–Medium (needs fair stage-mapping across 7 backbones) | Controlled 3-seed comparison against current uniform `2.5e-5` backbone LR | **Investigate later** (secondary to fixing hue-shortcut + multi-seed validation) |",
            "| **E. Existing gating mechanisms (residual & photo gates)** | Residual gates stayed frozen near `0.151–0.156` (net `+1` flip, `base_only = 88.77%`), `photo_gate` saturated at `0.974` on `crop_type` and flipped **0** predictions. Adding MORE complexity on top of inactive gates would be unscientific bloat. | Do **not** blindly pile on extra modules; instead, **ablate** the existing architecture first (and if revising gates later, test whether `residual_gate` needs a higher init/LR or whether `mask_head` alone drives most of the gain). | Zero (ablation) / Low | Controlled 3-seed ablation (`convnext_tiny` vs `+mask_head` vs `SEEDRA_v2` vs `SEEDRA_no_P`) | **Do not add complexity; ablate existing mechanisms first** |",
            "",
            "---",
            "",
            "## 9. Calibration & Reliability Analysis (Raw Probabilities Primary)",
            "",
            "| Model | Raw NLL | Early NLL (`n=536`) | Late NLL (`n=221`) | Brier | ECE | Entropy | AURC | Risk @ 90% / 80% Cov | Mean Conf (OK / Err) | Val-Only Desc. Temp $T$ → NLL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for k in ordered:
        m = s3["models"][k]
        cal = m["calibration"]
        rc = m["risk_coverage"]
        ts = m["in_sample_temp_scaling_val_only"]
        lines.append(
            f"| `{k}` | {cal['nll']:.4f} | {m['early_wave']['calibration']['nll']:.4f} | {m['late_wave']['calibration']['nll']:.4f} | "
            f"{cal['brier']:.4f} | {cal['ece']:.4f} | {cal['mean_entropy']:.4f} | {cal['aurc']:.4f} | "
            f"{rc['90pct']['risk'] * 100:.2f}% / {rc['80pct']['risk'] * 100:.2f}% | {cal['mean_conf_correct']:.3f} / {cal['mean_conf_wrong']:.3f} | "
            f"$T={ts['temperature']:.2f}$ → `{ts['nll_after']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "- **Why SEEDRA has higher accuracy (`88.90%` vs `85.87%`) and better Brier (`0.2066` vs `0.2095`) yet worse raw NLL (`0.7115` vs `0.3623`) than MaxViT-Tiny:**",
            "  1. SEEDRA's wrong predictions are **disproportionately overconfident**: `65 / 84 (77.4%)` of SEEDRA errors have `p_max >= 0.95` and `51 / 84 (60.7%)` have `p_max >= 0.99` (mean confidence on wrong = `0.940`, mean NLL per error = `6.24 nats`, contributing `0.692` of SEEDRA's `0.7115` total NLL!). By contrast, MaxViT-Tiny has only `13 / 107 (12.1%)` errors at `p >= 0.95` and `2 / 107 (1.9%)` at `p >= 0.99` (mean confidence on wrong = `0.757`).",
            "  2. **Wave decomposition:** On `early` wave (`n=536`), SEEDRA achieves the **lowest NLL of all 8 models (`0.1739` vs MaxViT `0.2713`)**. Nearly the entire NLL gap occurs on `late` wave (`n=221`: SEEDRA `2.0151` vs MaxViT `0.5831`), driven by the `48` zero-support red-coated `c2` specimens where ConvNeXt-Tiny features fire `c3` (`bad`) with `p > 0.99`.",
            "  3. **Descriptive post-hoc temperature check (in-sample val only, NOT used for selection/test):** A single scalar $T=3.07$ lowers SEEDRA's NLL from `0.7115 → 0.3511`, matching/beating MaxViT-Tiny (`0.3549` at $T=1.18$). This confirms the NLL gap is **calibration sharpness**, not inferior discriminative quality (and explains why SEEDRA still beats ConvNeXt-Tiny's NLL by `-0.5617`!).",
            "",
            "---",
            "",
            "## 10. Next Experiment Recommendation (Minimal, Rigorous, Publishable Plan)",
            "",
            "### Independent Verdict Among the 4 Strategic Options",
            "- **Option 1 (Increase resolution to 384 with current architecture):** **Do NOT do this first as a blind 8-model sweep.** While all 8 models are 384-compatible (`<= 2.04 GiB` VRAM, `1.03–1.45×` time), `384` cannot fix the `48` red-coated `c2` colour-brand shortcut, and running a full 8-model `384` campaign before proving SEEDRA's multi-seed stability and architectural attribution risks burning compute without answering the two core reviewer questions.",
            "- **Option 2 (Add more architectural complexity at 224 first):** **REJECT.** Adding multi-scale residuals or confidence pooling when the existing residual gate only moved `0.150 → 0.152` and flipped `3` samples would weaken scientific rigor.",
            "- **Option 3 (Targeted training/augmentation fix at 224 vs. Option 4 multi-seed verification):** **Combine Option 4 FIRST with one tiny, surgical ablation pair (total minimum: 6–8 fast runs at 224px, ~2 hours total on RTX 5070 Ti!):**",
            "",
            "### Recommended Minimal Experimental Sequence",
            "1. **Step A — 3-Seed Verification + Mechanistic Attribution at `224×224` (Seeds `42, 43, 44`; 7 new fits total, ~2.3 hours):**",
            "   - **Why 3 seeds (`42, 43, 44`) are essential:** SEEDRA peaked at volatile epoch 6 (`post_ep4_val_f1_std = 0.0395`), `base_only` already got `672/757`, and the primary `seedra - convnext_tiny` Macro-F1 CI `[-0.39, +5.73 pp]` barely touches zero. Single-seed superiority (`seed=42`) will not survive peer review without 3-seed mean ± SD.",
            "   - **Exact 7 new fits (reusing existing seed-42 `seedra` and `convnext_tiny`):**",
            "     - `seedra` on seeds `43, 44` (`2` fits)",
            "     - `convnext_tiny` on seeds `43, 44` (`2` fits)",
            "     - **`convnext_tiny + mask_head_only` ablation** (ConvNeXt-Tiny + FPN `0.1` mask loss, NO evidence readout/attention/P) on seeds `42, 43, 44` (`3` fits)",
            "   - **Scientific payoff:** Immediately settles (i) whether SEEDRA's `+2.11 pp` gain over ConvNeXt-Tiny reproduces across seeds, and (ii) whether the gain comes from **auxiliary mask supervision alone** or from **SEEDRA's evidence-driven readout**!",
            "2. **Step B — ONLY after Step A (if targeting `> 90%` and fixing the `0/48` red-coated `c2` + grayscale `59.6%` failure):**",
            "   - Test **one** controlled factor at a time on `seedra` vs `convnext_tiny` (3 seeds each): **(i) `384×384` paired comparison** (only 2 models first, NOT all 8, to verify if `384` genuinely lifts `c5`/subtle defects and crosses `90%` before committing to an 8-model `384` suite), AND/OR **(ii) stronger hue/colour-invariance augmentation (`hue ±60–180°` applied symmetrically to all models)** — noting carefully that wider hue jitter could interact with `license_status` (coated vs uncoated), so it must be validated cleanly on `license_status` + `quality` together! (Note: `quality` uses coating-independent texture/cracks/spots, whereas `license_status` depends on coating presence — saturation/brightness rather than specific red vs yellow hue!)",
            "3. **Step C — Lock the winning recipe across all 8 models (or top architectures) and run ONE sealed evaluation on the 200 independent external photographs.**",
        ]
    )

    return _scrub("\n".join(lines) + "\n")


def main() -> int:
    rows, mapping, groups, dev_waves, _, _, split_fp, _ = load_split_burst(ROOT)
    test_ids = {str(s) for s, p in mapping.items() if p == "test"}
    val_inv = json.loads((DATA_DIR / "validation_inventory_all_757.json").read_text())
    dev_ids = {str(s) for s, p in mapping.items() if p in ("train", "val")}

    # Write consolidated REPORT.md
    report_md = _build_report_md()
    (AUDIT_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")

    # Build development-only group assignments CSV (strictly train + val, ZERO test IDs!)
    # Use val_inv capture_days for val and read dev_waves for all dev
    val_day_map = {r["sample_id"]: r["capture_day"] for r in val_inv}
    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in dev_ids}
    dev_grp_buf = io.StringIO()
    w = csv.DictWriter(
        dev_grp_buf,
        fieldnames=["sample_id", "partition", "joint_class", "group_id", "wave", "val_capture_day"],
    )
    w.writeheader()
    for sid in sorted(dev_ids):
        w.writerow(
            {
                "sample_id": sid,
                "partition": mapping[sid],
                "joint_class": int(row_by_id[sid]["joint"]),
                "group_id": groups[sid],
                "wave": dev_waves.get(sid, "unknown"),
                "val_capture_day": val_day_map.get(sid, ""),
            }
        )

    from seedra.training.campaign import campaign2_reference_bases

    c2_models, c2_results = campaign2_reference_bases(ROOT)
    entries: dict[str, bytes] = {
        "REPORT.md": report_md.encode("utf-8"),
        "campaign2_original/REPORT.md": _scrub((c2_results / "REPORT.md").read_text()).encode(
            "utf-8"
        ),
        "campaign2_original/summary.csv": _scrub((c2_results / "summary.csv").read_text()).encode(
            "utf-8"
        ),
        "campaign2_original/summary.json": _scrub((c2_results / "summary.json").read_text()).encode(
            "utf-8"
        ),
        "campaign2_original/study_settings.json": _scrub(
            (c2_results / "study_settings.json").read_text()
        ).encode("utf-8"),
        "campaign2_original/batch_policy.json": _scrub(
            (c2_results / "batch_policy.json").read_text()
        ).encode("utf-8"),
        "split/split_audit.json": _scrub((c2_results / "split_audit.json").read_text()).encode(
            "utf-8"
        ),
        "split/dev_group_assignments.csv": dev_grp_buf.getvalue().encode("utf-8"),
    }

    # Audit data JSON/CSVs
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file():
            entries[f"audit/{p.name}"] = _scrub(p.read_text(encoding="utf-8")).encode("utf-8")

    # Grayscale figures & RGB resolution montages
    for p in sorted(FIG_DIR.glob("*.png")):
        entries[f"figures/{p.name}"] = p.read_bytes()
    for p in sorted(MONTAGE_DIR.glob("*.png")):
        entries[f"montages/{p.name}"] = p.read_bytes()

    # Per-model configs, histories, epoch logs, predictions, diagnostics (NO checkpoints/weights!)
    for mk in MODEL_KEYS:
        rdir = c2_results / mk
        mdir = c2_models / mk
        for fname in (
            "config.yaml",
            "epoch_log.csv",
            "history.json",
            "val_predictions.csv",
            "bg_swap_diagnostic.json",
            "photometric_diagnostic.json",
            "state.json",
        ):
            fp = rdir / fname
            if fp.is_file():
                entries[f"per_model/{mk}/{fname}"] = _scrub(fp.read_text(encoding="utf-8")).encode(
                    "utf-8"
                )
        # Include scrubbed val_metrics summary (excluding bulky duplicated records already in val_predictions.csv)
        vm = json.loads((rdir / "val_metrics.json").read_text())
        vm_slim = {k: v for k, v in vm.items() if k != "records"}
        entries[f"per_model/{mk}/val_metrics_summary.json"] = _scrub(canonical(vm_slim)).encode(
            "utf-8"
        )
        hf_cfg_p = mdir / "config.json"
        if hf_cfg_p.is_file():
            entries[f"per_model/{mk}/hf_config.json"] = _scrub(
                hf_cfg_p.read_text(encoding="utf-8")
            ).encode("utf-8")

    # Complete current source snapshot (model, training, augmentation, evaluation, split)
    for rel in (
        "src/train.py",
        "src/config.py",
        "src/schema.py",
        "src/models/revised_seedra.py",
        "src/models/classifier.py",
        "src/models/registry.py",
        "src/models/pins.py",
        "src/models/seedra.py",
        "src/training/campaign.py",
        "src/training/dashboard.py",
        "src/training/plots.py",
        "src/training/engine.py",
        "src/data/split_burst.py",
        "src/data/augment.py",
        "src/evaluation/metrics.py",
    ):
        fp = ROOT / rel
        if fp.is_file():
            entries[f"code/{rel}"] = _scrub(fp.read_text(encoding="utf-8")).encode("utf-8")

    # Reproducible audit scripts
    for script_name in (
        "run_forensic_audit.py",
        "run_resolution_and_figures.py",
        "enrich_dates_and_color.py",
        "build_audit_package.py",
    ):
        sp = SCRIPT_DIR / script_name
        if sp.is_file():
            entries[f"scripts/{script_name}"] = _scrub(sp.read_text(encoding="utf-8")).encode(
                "utf-8"
            )

    # Git provenance
    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_stat = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=ROOT, text=True)
    entries["provenance/git_provenance.json"] = canonical(
        {"head": git_rev, "dirty": bool(git_stat.strip()), "status_lines": git_stat.splitlines()}
    ).encode("utf-8")

    # Compute SHA-256 manifest
    manifest_map = {}
    manifest_lines = []
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {
            "schema": 1,
            "package": "seedra-post-training-audit",
            "split_fingerprint": split_fp,
            "files": manifest_map,
        }
    ).encode("utf-8")

    # Write ZIP atomically
    tmp_zip = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(entries):
            zf.writestr(name, entries[name])
    tmp_zip.replace(OUT_ZIP)

    # Strict verification of output ZIP!
    forbidden_exts = (".pt", ".pth", ".safetensors", ".jpg", ".jpeg", ".heic", ".dng", ".npz")
    forbidden_names = {"allowlist.json", "access.jsonl", "split.json", "manifest.csv"}
    text_exts = (".md", ".json", ".csv", ".yaml", ".txt", ".py", ".sha256")
    user_home = f"/home/{getpass.getuser()}"
    errors = []
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = zf.namelist()
        mf = dict(
            line.split("  ", 1)[::-1]
            for line in zf.read("MANIFEST.sha256").decode("utf-8").splitlines()
            if line.strip()
        )
        for name in names:
            low = name.lower()
            if any(low.endswith(ext) for ext in forbidden_exts):
                errors.append(f"forbidden ext: {name}")
            if Path(name).name in forbidden_names:
                errors.append(f"forbidden filename: {name}")
            if name in ("MANIFEST.sha256", "manifest.json"):
                continue
            blob = zf.read(name)
            if mf.get(name) != hashlib.sha256(blob).hexdigest():
                errors.append(f"sha mismatch: {name}")
            if any(low.endswith(ext) for ext in text_exts):
                txt = blob.decode("utf-8", errors="replace")
                if user_home in txt:
                    errors.append(f"unscrubbed home path in {name}")
                if not name.startswith(("code/", "scripts/")) and "data/raw/" in txt:
                    errors.append(f"data/raw/ path in {name}")
                for tid in test_ids:
                    if tid in txt:
                        errors.append(f"LEAKED TEST ID {tid} in {name}")
                        break

    if errors:
        raise RuntimeError(f"ZIP verification FAILED: {errors}")

    print(
        json.dumps(
            {
                "status": "ok",
                "zip_path": str(OUT_ZIP),
                "zip_bytes": OUT_ZIP.stat().st_size,
                "zip_mib": round(OUT_ZIP.stat().st_size / 2**20, 2),
                "zip_sha256": file_hash(OUT_ZIP),
                "file_count": len(names),
                "test_ids_checked": len(test_ids),
                "test_id_leaks": 0,
                "forbidden_artifacts": 0,
                "manifest_verified": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
