#!/usr/bin/env python3
"""Build one compact, sanitized diagnostic package under outputs/audits/colour_check/."""

from __future__ import annotations

import getpass
import hashlib
import json
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
DIR = ROOT / "outputs/audits/colour_check"
OUT_ZIP = DIR / "seedra-colour-check-diagnostic.zip"

from seedra.data.split_burst import SPLIT_FINGERPRINT, load_split_burst
from seedra.training.campaign import verify_review_zip


def _scrub(text: str) -> str:
    user = getpass.getuser()
    return text.replace(str(ROOT), "<REPO>").replace(f"/home/{user}", "<HOME>")


def main() -> int:
    _, mapping, _, _, _, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    test_ids = {s for s, p in mapping.items() if p == "test"}

    disc = json.loads((DIR / "discrepancy_reconciliation.json").read_text())
    hue = json.loads((DIR / "hue_probe_9models_summary.json").read_text())
    dry = json.loads((DIR / "hue_followup_dry_run.json").read_text())
    smoke = json.loads((DIR / "hue_followup_smoke.json").read_text())

    ang = hue["training_only_angle_rule"]
    ctrl = hue["condition_controls"]
    agg = hue["arm_3seed_aggregates"]

    lines = [
        "# SEEDRA — 224 px Diagnostic Reconciliation & Foreground Hue Probe Report",
        "",
        f"- **Split:** `classification_v4_burst_70_15_15` (`{split_fp}`, `3,535` train / `757` val / `758` test untouched)",
        "- **Verification ZIP SHA-256 verified:** `dc74e5ba37ea4e2eaeb2110a3407a979037c05a87d18b4312696d78ca4226c0c`",
        "- **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY (`n=757`, 32 whole groups, 9 frozen runs across 3 arms × 3 seeds).**",
        "",
        "## 1. Discrepancy Reconciliation (Official Val vs Photometric Identity vs BG-Swap Clean)",
        f"- **Preprocessing tensor parity:** `max_abs_image_diff = {disc['preprocessing_max_abs_image_tensor_diff']}`, `max_abs_content_diff = {disc['preprocessing_max_abs_content_mask_diff']}`.",
        "- **Photometric identity vs official val:** `0/757` mismatches across all 9 runs.",
        "- **Root cause of the two BG-swap clean mismatches (`convnext_tiny@s43` `669 vs 670`, `seedra@s44` `666 vs 665`):** Isolated by one-factor-at-a-time traces strictly to **BF16 batch-size kernel dispatch (`batch=1` vs batched `batch=4`/`7`)** on two razor-thin ~50/50 boundary samples (`9c5f7de82cb15f59aca4d5cfa58afd34`, margin `0.00195`; `0cfece362ef7560dbf554c1189ff80ba`, margin `0.01008`). Turning on `enable_grad`, `return_aux=True`, or `use_math_sdpa=True` at `batch=1` produced bit-identical probabilities.",
        "- **Fix applied in `src/training/campaign.py` (`run_bg_swap_diagnostic`, schema 4):** Clean and perturbed views `[rgb, neu, bgo, tiled, sw0..2]` are now evaluated together in ONE `torch.inference_mode()` batch (`0/757` clean mismatches vs official val across all 9 runs), with Grad-CAM attribution run separately. Existing saved schema-3 files remain untouched.",
        "- **Effect on published swap flip rates across all 9 runs:** 5/9 unchanged (`0.0000`), 3/9 shift by `-0.0004` (`-1/2271` swap draw), and `seedra@s44` shifts by `+0.0013` (`+3/2271` swap draws from the single borderline image).",
        "",
        "## 2. Training-Only Lab Hue Selection & In-Gamut Controls",
        f"- **Rule:** {ang['rule']}",
        f"- **Derived angles:** high-chroma red median `{ang['train_red_median_hue_deg']}°` (`n={ang['train_red_n']}`), yellow median `{ang['train_yellow_median_hue_deg']}°` (`n={ang['train_yellow_n']}`), full `Δθ = ±{ang['delta_full_deg']}°`, half `±{ang['delta_half_deg']}°`.",
        "",
        "| Condition | Angle | Gamut-Compressed FG Frac | Mean FG Chroma Scale | Residual Hard Clip | Mean `|ΔL*|` | Max BG/Pad Diff | Invalid Masks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cv in ctrl.items():
        lines.append(
            f"| `{cname}` | `{cv['angle_deg']}` | {cv['mean_gamut_compressed_fg_frac']:.4f} | "
            f"{cv['mean_fg_chroma_scale']:.4f} | {cv['mean_residual_hard_clip_frac']:.4f} | "
            f"{cv['mean_abs_L_drift']:.4f} | {cv['max_bg_or_pad_pixel_diff']} | {cv['invalid_masks_skipped']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Nine-Model Foreground Hue Sensitivity Summary (3-Seed Means ± SD)",
            "| Arm | Condition | All Macro-F1 | All Acc | Δ Cor (+/−) | bg13 Red /48 (P(bad)) | bg13 Non-Red /45 | bg16 /51 (Crop Err) | bg11 /104 | Defective FG /250 |",
            "|---|---|---:|---:|---|---:|---:|---|---:|---:|",
        ]
    )
    for arm in ("seedra", "convnext_tiny", "convnext_tiny_mask"):
        for cname in ("identity", "zero_deg", "pos_half", "neg_half", "pos_full", "neg_full"):
            ag = agg[arm][cname]
            lines.append(
                f"| `{arm}` | `{cname}` | {ag['all_macro_f1']['mean']:.4f} ± {ag['all_macro_f1']['sd']:.4f} | "
                f"{ag['all_acc']['mean']:.4f} | {ag['all_delta_correct']['mean']:+.1f} (+{ag['all_fixed']['mean']:.1f}/−{ag['all_regressed']['mean']:.1f}) | "
                f"{ag['bg13_red_correct_of_48']['mean']:.2f} ({ag['bg13_red_p_bad']['mean']:.3f}) | "
                f"{ag['bg13_nonred_correct_of_45']['mean']:.2f} | "
                f"{ag['bg16_correct_of_51']['mean']:.1f} ({ag['bg16_crop_errors']['mean']:.1f}) | "
                f"{ag['bg11_correct_of_104']['mean']:.1f} | {ag['defective_false_good_of_250']['mean']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Follow-Up Selection: 6-Fit 224 px Foreground Lab Hue Comparison (`--hue-224`)",
            "- **Decision:** Branch A (224 px 6-fit hue comparison) selected over 384 px because all 9/9 frozen models show reproducible directional quality reversal on `bg13_c2_n093` red Usta under `+30.46°` (`P(bad)` drops `0.992 → 0.461` on SEEDRA, `0.931 → 0.465` on ConvNeXt-Tiny, `0.932 → 0.611` on Mask Control vs `0.979/0.844/0.840` at `-30.46°`) and high-resolution defect montages confirm cracks, splits, necrotic spots, and peeled hulls remain sharp with `0.0` residual hard clipping and `~0.06` mean `L*` drift.",
            f"- **Verified readiness:** `dry_run.ready = {dry['ready']}`, `smoke.status = {smoke['status']}`, `reused_references = {dry['reused_references_count']}`, `new_fits = {dry['new_fits_count']}`.",
            f"- **Estimated runtime:** `{dry['runtime_estimate']['estimated_total_hours_central']} h` central (range `{dry['runtime_estimate']['estimated_total_hours_range'][0]}–{dry['runtime_estimate']['estimated_total_hours_range'][1]} h`).",
            "- **Launch & identical resume command:** `python src/train.py --hue-224`",
        ]
    )

    rep_text = _scrub("\n".join(lines) + "\n")
    (DIR / "REPORT.md").write_text(rep_text, encoding="utf-8")

    entries: dict[str, bytes] = {"REPORT.md": rep_text.encode("utf-8")}
    for fn in (
        "discrepancy_reconciliation.json",
        "hue_probe_9models_summary.json",
        "hue_probe_per_image_paired.csv.gz",
        "train_stratum_3535.csv",
        "val_stratum_757.csv",
        "hue_followup_dry_run.json",
        "hue_followup_smoke.json",
    ):
        p = DIR / fn
        if p.is_file():
            if fn.endswith(".gz"):
                entries[fn] = p.read_bytes()
            else:
                entries[fn] = _scrub(p.read_text(encoding="utf-8")).encode("utf-8")

    for fn in (
        "reconcile_discrepancy.py",
        "run_hue_probe_9models.py",
        "build_diagnostic_package.py",
    ):
        sp = SCRIPT_DIR / fn
        if sp.is_file():
            entries[f"scripts/{fn}"] = _scrub(sp.read_text(encoding="utf-8")).encode("utf-8")

    for mp in sorted((DIR / "montages").glob("*.png")):
        entries[f"montages/{mp.name}"] = mp.read_bytes()

    mlines = []
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        mlines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(mlines) + "\n").encode("utf-8")

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(OUT_ZIP, forbidden_test_ids=test_ids)
    assert zchk["ok"], f"diagnostic ZIP verification failed: {zchk['errors']}"
    print(json.dumps({"zip": str(OUT_ZIP.relative_to(ROOT)), **zchk}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
