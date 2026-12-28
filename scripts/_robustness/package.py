"""Sanitized report generation, grayscale figures, and review ZIP packager + verifier."""

from __future__ import annotations

import csv
import getpass
import io
import json
import subprocess
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seedra.schema import canonical, confined, file_hash, fingerprint
from seedra.training import runs

from .spec import (
    ANCHORS,
    FINAL_ROLE_ORDER,
    ORIGINAL_NEW_ARMS,
    TEMPORAL_ARMS,
    study_plan_document,
)

FORBIDDEN_EXTS = (".pt", ".pth", ".safetensors", ".bin", ".heic", ".jpg", ".jpeg", ".dng", ".mpo")
FORBIDDEN_NAMES = (
    "allowlist.json",
    "access.jsonl",
    "protocol.lock",
    "tiles.npz",
    "authorization_intent.json",
)
TEXT_EXTS = (".md", ".json", ".csv", ".txt", ".py", ".sh", ".patch", ".sha256", ".log")


def _safe_mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _plot_temporal_comparison(temporal: dict[str, object], out_dir: Path) -> list[Path]:
    arms = list(temporal["arms"].values())
    names = [a["arm_id"] for a in arms]
    acc = [a["late"]["joint"]["accuracy"] for a in arms]
    f1 = [a["late"]["joint"]["macro_f1_all"] for a in arms]
    f1_lo = [
        max(0.0, f1[i] - a["late"]["group_interval"]["macro_f1_ci95"][0])
        for i, a in enumerate(arms)
    ]
    f1_hi = [
        max(0.0, a["late"]["group_interval"]["macro_f1_ci95"][1] - f1[i])
        for i, a in enumerate(arms)
    ]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(10.5, 4.4), layout="constrained")
    ax.bar(x - 0.18, acc, width=0.35, color="0.72", edgecolor="0.15", label="Joint accuracy")
    ax.bar(
        x + 0.18,
        f1,
        width=0.35,
        color="0.32",
        edgecolor="0.10",
        yerr=[f1_lo, f1_hi],
        capsize=2,
        ecolor="0.0",
        label="8-class macro-F1 (95% group CI)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Temporal Late-Wave (Sep+Oct, n=1,563) — All 18 Fresh Arms")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="0.82")
    ax.legend(frameon=False, loc="upper right")
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"temporal_comparison.{ext}"
        fig.savefig(p, dpi=180)
        paths.append(p)
    plt.close(fig)
    return paths


def _plot_photometric_20(diag: dict[str, object], out_dir: Path) -> list[Path]:
    conds = list(diag["conditions"].items())
    labels = [k for k, _ in conds]
    a0 = [v["arms"]["A0"]["accuracy"] for _, v in conds]
    a6 = [v["arms"]["A6"]["accuracy"] for _, v in conds]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11.5, 4.8), layout="constrained")
    ax.plot(x, a0, marker="o", color="0.15", linewidth=1.4, label="S0 (A0 baseline)")
    ax.plot(x, a6, marker="s", linestyle="--", color="0.45", linewidth=1.4, label="S1 (A6 full)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Joint accuracy (n=505)")
    ax.set_title("Original Validation (n=505) — 20-Condition Perturbation Probe")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="0.82")
    ax.legend(frameon=False)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"photometric_20cond.{ext}"
        fig.savefig(p, dpi=180)
        paths.append(p)
    plt.close(fig)
    return paths


def _plot_behavioral(beh: dict[str, object], out_dir: Path) -> list[Path]:
    arms = beh["temporal_late_1563"]["arms"]
    names = list(arms.keys())
    swap_flip = [arms[k]["swap_mean_flip_rate"] for k in names]
    cam_bg = [
        float(
            np.mean(
                [
                    arms[k]["cam"][a]["signed_bg_mass_frac"]
                    for a in ("license_status", "crop_type", "quality")
                ]
            )
        )
        for k in names
    ]
    bg_area = [
        float(
            np.mean(
                [
                    arms[k]["cam"][a]["bg_area_frac"]
                    for a in ("license_status", "crop_type", "quality")
                ]
            )
        )
        for k in names
    ]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")
    axes[0].bar(x, swap_flip, color="0.40", edgecolor="0.10")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=35, ha="right")
    axes[0].set_ylim(0, min(1.0, max(swap_flip or [0.1]) * 1.25 + 0.05))
    axes[0].set_ylabel("Mean 3-swap flip rate")
    axes[0].set_title("Background-Swap Sensitivity (Late Wave)")
    axes[0].grid(axis="y", linestyle="--", linewidth=0.5, color="0.82")

    axes[1].bar(x, cam_bg, color="0.25", edgecolor="0.05", label="Signed-mag CAM BG mass")
    axes[1].plot(
        x, bg_area, color="0.60", linestyle="--", marker="o", markersize=3, label="BG area fraction"
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=35, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Fraction of total")
    axes[1].set_title("Mean Per-Head CAM BG Mass vs Area Fraction")
    axes[1].grid(axis="y", linestyle="--", linewidth=0.5, color="0.82")
    axes[1].legend(frameon=False, fontsize=8)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"behavioral_bg_dependence.{ext}"
        fig.savefig(p, dpi=180)
        paths.append(p)
    plt.close(fig)
    return paths


def _plot_final_summary(final_agg: dict[str, object], out_dir: Path) -> list[Path]:
    models = [final_agg["models"][r] for r in FINAL_ROLE_ORDER if r in final_agg["models"]]
    names = [m["role"] for m in models]
    acc = [m["joint"]["accuracy"] for m in models]
    f1 = [m["joint"]["macro_f1_all"] for m in models]
    f1_lo = [
        max(0.0, f1[i] - m["group_interval"]["macro_f1_ci95"][0]) for i, m in enumerate(models)
    ]
    f1_hi = [
        max(0.0, m["group_interval"]["macro_f1_ci95"][1] - f1[i]) for i, m in enumerate(models)
    ]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.0, 4.2), layout="constrained")
    ax.bar(x - 0.18, acc, width=0.35, color="0.72", edgecolor="0.15", label="Joint accuracy")
    ax.bar(
        x + 0.18,
        f1,
        width=0.35,
        color="0.28",
        edgecolor="0.05",
        yerr=[f1_lo, f1_hi],
        capsize=3,
        ecolor="0.0",
        label="8-class macro-F1 (95% group CI)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Official Final Test (n=758) — Fixed 7-Model Family (raw_only)")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="0.82")
    ax.legend(frameon=False)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"final_test_summary.{ext}"
        fig.savefig(p, dpi=180)
        paths.append(p)
    plt.close(fig)
    return paths


def _csv_bytes(rows: list[dict[str, object]]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _export_anonymized_dev_predictions(root: Path, salt: str) -> dict[str, bytes]:
    """Export anonymized development paired predictions (zero test IDs, zero raw paths)."""
    out: dict[str, bytes] = {}
    t_dir = confined(root, "outputs/robustness/temporal")
    if t_dir.is_dir():
        split_fp = ""
        sp_path = confined(root, "outputs/robustness/temporal_split.json")
        if sp_path.is_file():
            sp = json.loads(sp_path.read_text())
            t_groups = sp["groups"]
            split_fp = str(sp["fingerprint"])
        else:
            t_groups = {}
        rows = []
        for arm in TEMPORAL_ARMS:
            late_p = t_dir / arm.arm_id / "eval_late.json"
            if not late_p.is_file():
                continue
            data = json.loads(late_p.read_text())
            for r in data["records"]:
                sid = r["sample_id"]
                rows.append(
                    {
                        "arm": arm.arm_id,
                        "anon_id": fingerprint([salt, "late", split_fp, sid])[:16],
                        "anon_group": fingerprint([salt, "grp", split_fp, t_groups.get(sid, sid)])[
                            :16
                        ],
                        "truth": r["truth"],
                        "prediction": r["prediction"],
                        "p_true": round(float(r["probability"][r["truth"]]), 6),
                        "fallback": int(bool(r.get("fallback"))),
                    }
                )
        if rows:
            out["dev_predictions/temporal_late_anonymized.csv"] = _csv_bytes(rows)
    freeze_path = confined(root, "outputs/robustness/final_family_freeze.json")
    if freeze_path.is_file():
        freeze_doc = json.loads(freeze_path.read_text())
        split_fp = str(freeze_doc.get("split", ""))
        orig_groups: dict[str, str] = {}
        sp_candidates = list(confined(root, "data/splits").glob("*/split.json"))
        for sp_cand in sp_candidates:
            sp_data = json.loads(sp_cand.read_text())
            if sp_data.get("fingerprint") == split_fp:
                orig_groups = sp_data.get("groups", {})
                break
        val_rows = []
        for member in freeze_doc.get("roles", []):
            val_dir = member.get("validation_dir")
            if not val_dir:
                continue
            preds_path = confined(root, f"{val_dir}/predictions.json")
            if not preds_path.is_file():
                continue
            records = json.loads(preds_path.read_text())
            for r in records:
                if r.get("partition") != "val":
                    continue
                sid = r["sample_id"]
                val_rows.append(
                    {
                        "role": member["role"],
                        "anon_id": fingerprint([salt, "val", split_fp, sid])[:16],
                        "anon_group": fingerprint(
                            [salt, "val_grp", split_fp, orig_groups.get(sid, sid)]
                        )[:16],
                        "truth": r["truth"],
                        "prediction": r["prediction"],
                        "p_true": round(float(r["probability"][r["truth"]]), 6),
                        "fallback": int(bool(r.get("fallback"))),
                    }
                )
        if val_rows:
            out["dev_predictions/orig_val_anonymized.csv"] = _csv_bytes(val_rows)
    return out


def _render_report_md(
    status: str,
    plan_doc: dict[str, object],
    diag_20: dict[str, object] | None,
    diag_s2_s4: dict[str, object] | None,
    temporal: dict[str, object] | None,
    behavioral: dict[str, object] | None,
    final_agg: dict[str, object] | None,
    final_status_note: str,
    compute_info: dict[str, object],
) -> str:
    lines: list[str] = [
        "# SEEDRA Robustness Study & Final Evaluation Report",
        "",
        f"- **Package status:** `{status}`",
        f"- **Study plan hash:** `{fingerprint(plan_doc)}`",
        f"- **Code digest:** `{plan_doc['code_digest']}`",
        f"- **Final family status:** {final_status_note}",
        "",
        "## Ground-Truth & Provenance Limitations",
        "- The joint target encodes recorded source category (`licensed` vs `unlicensed`), crop type (`kumra` vs `usta`), and recorded quality (`good` vs `bad`). Predicting a source label does not establish legal certification; quality is not a germination assay.",
        "- Licensed seeds are commercial government-licensed coated seeds; unlicensed (*khola*) seeds are unpackaged, unbranded, sun/air-dried uncoated seeds. Multiple bags/brands/vendors were reportedly mixed. Lot, specimen, and vendor independence cannot be reconstructed from available records.",
        "- Capture date, lighting, coating, device processing, and class prevalence are partly entangled.",
        "- **Historical preprocessing FAIL decisions (both stand unchanged):**",
        "  - `segmentation_v1` verification: **FAIL** — crop containment `0.7000 < 0.95` (7 other criteria passed).",
        "  - `proposal_union_v1` / `independent_box_v1`: **FAIL** — complete reference-box containment `62/64` (`96.875%`, bottom-edge shortfalls `-19 px` and `-6 px`, 0 localization fallbacks).",
        "",
        "## Fixed Recipe & Arm Table",
        "| Arm | Cohort | Variant | View | Curriculum | Photometric Aug | BG Swap | JS Cons. | Grad-CAM | Sel. Window |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in (*TEMPORAL_ARMS, *ORIGINAL_NEW_ARMS):
        lines.append(
            f"| `{a.arm_id}` | {a.cohort} | {a.variant}{('-' + ''.join(a.remove)) if a.remove else ''} | "
            f"{a.view} | {a.curriculum} | {a.photometric_aug} | {a.bg_swap_prob if a.bg_swap_prob else '—'} | "
            f"{a.consistency_weight if a.consistency_weight else '—'} | {a.cam_weight if a.cam_weight else '—'} | "
            f"ep {a.selection_start_epoch}–30 |"
        )

    lines.extend(["", "## 1. Original Validation (n=505) — 20-Condition Diagnostic (S0 vs S1)"])
    if diag_20 is not None:
        lines.append(
            f"- Exact clean replay verified; `sat_070` = A0 `{diag_20['sat_070_verified']['A0']}`, A6 `{diag_20['sat_070_verified']['A6']}`."
        )
        lines.append(
            "- *Note:* `sat_070_rgb_only` and `sat_070_p_only` are deliberate mismatches for S1 (A6); S0 (A0) has no P stream. Grayscale does not isolate texture alone; equalized channel means may destroy real coating colour cues."
        )
        lines.append("")
        lines.append("| Condition | Clip mean | S0 (A0) Acc | S0 Flips | S1 (A6) Acc | S1 Flips |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cname, cv in diag_20["conditions"].items():
            a0 = cv["arms"]["A0"]
            a6 = cv["arms"]["A6"]
            lines.append(
                f"| `{cname}` | {cv['mean_fg_clipped_fraction']:.4f} | "
                f"{a0['accuracy']:.4f} ({a0.get('correct', '—')}/505) | {a0['flips_vs_identity']} | "
                f"{a6['accuracy']:.4f} ({a6.get('correct', '—')}/505) | {a6['flips_vs_identity']} |"
            )
    else:
        lines.append("*Not executed.*")

    if diag_s2_s4 is not None:
        lines.extend(["", "### Original Validation (n=505) — Coherent Colour Checks (S2 vs S4)"])
        lines.append("| Condition | S2 Acc | S2 Flips | S4 Acc | S4 Flips |")
        lines.append("|---|---:|---:|---:|---:|")
        for cname, cv in diag_s2_s4["conditions"].items():
            s2 = cv["arms"]["S2"]
            s4 = cv["arms"]["S4"]
            lines.append(
                f"| `{cname}` | {s2['accuracy']:.4f} | {s2['flips_vs_identity']} | {s4['accuracy']:.4f} | {s4['flips_vs_identity']} |"
            )

    lines.extend(["", "## 2. Temporal Development Stress Test — Late Wave (Sep+Oct, n=1,563)"])
    lines.append(
        "> Retrospective development analysis only. Class 3 has only 6 late-wave images; interpret sparse-class macro-F1 alongside absent-class bootstrap replicate counts."
    )
    if temporal is not None:
        lines.append("")
        lines.append(
            "| Arm | Best Ep | Val (407) Acc | Late (1,563) Acc | Late Macro-F1 | 95% Group CI (F1) | Absent-Class Reps | Late NLL |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
        for aid, a in temporal["arms"].items():
            ci = a["late"]["group_interval"]["macro_f1_ci95"]
            lines.append(
                f"| `{aid}` | {a['best_epoch']} | {a['val']['joint']['accuracy']:.4f} | "
                f"{a['late']['joint']['accuracy']:.4f} | {a['late']['joint']['macro_f1_all']:.4f} | "
                f"[{ci[0]:.4f}, {ci[1]:.4f}] | {a['late']['group_interval']['absent_class_replicates']} | "
                f"{a['late']['calibration']['nll']:.4f} |"
            )
        lines.extend(
            [
                "",
                "### Predeclared Late-Wave Paired Contrasts (1,000 whole-group draws, exploratory multiplicity)",
            ]
        )
        lines.append("| Contrast | Acc Δ | Acc 95% CI | Macro-F1 Δ | F1 95% CI |")
        lines.append("|---|---:|---|---:|---|")
        for ck, cv in temporal["late_wave_contrasts"].items():
            lines.append(
                f"| `{ck}` | {cv['accuracy_delta']:+.4f} | [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
                f"{cv['macro_f1_delta']:+.4f} | [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] |"
            )
    else:
        lines.append("*Not executed.*")

    lines.extend(["", "## 3. Behavioral Background Dependence & Grad-CAM Checks"])
    lines.append(
        "- M0/M1 retain fixed original SAM masks and foreground P descriptors; this tests classifier dependence with fixed masks, not SAM's response. The last spatial stage alone cannot see direct P or earlier token paths."
    )
    lines.append(
        "- ConvNeXt receptive fields span both seed and background; heatmaps alone cannot establish independence."
    )
    if behavioral is not None:
        lines.append("")
        lines.append("### Temporal Late Wave (n=1,563, 3 shared training-only swaps)")
        lines.append(
            "| Arm | Eligible | Excl. | Clean Acc | Swap Acc | Swap Flip | Neutral Acc | BG-Only Acc | Mean CAM BG Frac | BG Area Frac |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for aid, r in behavioral["temporal_late_1563"]["arms"].items():
            cam_m = float(
                np.mean(
                    [
                        r["cam"][a]["signed_bg_mass_frac"]
                        for a in ("license_status", "crop_type", "quality")
                    ]
                )
            )
            bg_a = float(
                np.mean(
                    [
                        r["cam"][a]["bg_area_frac"]
                        for a in ("license_status", "crop_type", "quality")
                    ]
                )
            )
            lines.append(
                f"| `{aid}` | {r['eligible']} | {r['excluded_invalid_mask']} | {r['clean_accuracy']:.4f} | "
                f"{r['swap_mean_accuracy']:.4f} | {r['swap_mean_flip_rate']:.4f} | {r['neutral_fill_accuracy']:.4f} | "
                f"{r['bg_only_accuracy']:.4f} | {cam_m:.4f} | {bg_a:.4f} |"
            )
        lines.append("")
        lines.append("### Original Validation (n=505, R0/R2/R7, 3 shared training-only swaps)")
        lines.append(
            "| Role | Eligible | Excl. | Clean Acc | Swap Acc | Swap Flip | Neutral Acc | BG-Only Acc | Mean CAM BG Frac |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for aid, r in behavioral["original_val_505"]["arms"].items():
            cam_m = float(
                np.mean(
                    [
                        r["cam"][a]["signed_bg_mass_frac"]
                        for a in ("license_status", "crop_type", "quality")
                    ]
                )
            )
            lines.append(
                f"| `{aid}` | {r['eligible']} | {r['excluded_invalid_mask']} | {r['clean_accuracy']:.4f} | "
                f"{r['swap_mean_accuracy']:.4f} | {r['swap_mean_flip_rate']:.4f} | {r['neutral_fill_accuracy']:.4f} | "
                f"{r['bg_only_accuracy']:.4f} | {cam_m:.4f} |"
            )
    else:
        lines.append("*Not executed.*")

    lines.extend(["", "## 4. Official Final Test (n=758, Fixed 7-Model Family, `raw_only`)"])
    if final_agg is not None:
        lines.append(f"- Family SHA-256: `{final_agg['family_sha256']}`")
        lines.append(f"- Holdout fingerprint: `{final_agg['holdout_fingerprint']}`")
        lines.append("")
        lines.append(
            "| Role | Variant | View | Acc | Acc 95% CI | Macro-F1 | F1 95% CI | NLL | Brier | ECE | −5 Largest Groups Acc |"
        )
        lines.append("|---|---|---|---:|---|---:|---|---:|---:|---:|---:|")
        for role in FINAL_ROLE_ORDER:
            m = final_agg["models"][role]
            gi = m["group_interval"]
            l5 = m["largest_five_group_sensitivity"]["metrics"]
            lines.append(
                f"| `{role}` | {m['variant']}{('-' + ''.join(m['remove'])) if m['remove'] else ''} | {m['view']} | "
                f"{m['joint']['accuracy']:.4f} | [{gi['accuracy_ci95'][0]:.4f}, {gi['accuracy_ci95'][1]:.4f}] | "
                f"{m['joint']['macro_f1_all']:.4f} | [{gi['macro_f1_ci95'][0]:.4f}, {gi['macro_f1_ci95'][1]:.4f}] | "
                f"{m['calibration']['nll']:.4f} | {m['calibration']['brier']:.4f} | {m['calibration']['ece']:.4f} | "
                f"{l5['accuracy']:.4f} |"
            )
        lines.extend(["", "### Predeclared Final Paired Contrasts"])
        lines.append("| Tier | Contrast | Acc Δ | Acc 95% CI | Macro-F1 Δ | F1 95% CI |")
        lines.append("|---|---|---:|---|---:|---|")
        for tier, group in (
            ("Primary", final_agg["primary_contrasts"]),
            ("Secondary", final_agg["secondary_contrasts"]),
        ):
            for ck, cv in group.items():
                lines.append(
                    f"| {tier} | `{ck}` | {cv['accuracy_delta']:+.4f} | [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
                    f"{cv['macro_f1_delta']:+.4f} | [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] |"
                )
        lines.extend(["", *["- " + c for c in final_agg["caveats"]]])
    else:
        lines.append(f"*Not completed:* {final_status_note}")

    lines.extend(
        [
            "",
            "## Compute & Storage",
            f"```json\n{json.dumps(compute_info, indent=2)}\n```",
        ]
    )
    return "\n".join(lines) + "\n"


def _scrub_paths(text: str, root: Path) -> str:
    user = getpass.getuser()
    out = text.replace(str(root), "<REPO>")
    out = out.replace(f"/home/{user}", "<HOME>")
    return out


def build_review_zip(
    root: Path,
    *,
    status: str = "complete",
    final_status_note: str = "",
    test_log_text: str = "",
    compute_info: dict[str, object] | None = None,
    output_zip: Path | None = None,
) -> Path:
    """Create sanitized transferable ZIP at no-upload/seedra-robustness-review.zip."""
    root = Path(root).resolve()
    zip_path = output_zip or confined(root, "no-upload/seedra-robustness-review.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = _safe_mkdir(confined(root, "outputs/robustness/figures"))

    def _read_opt(rel: str):
        p = confined(root, rel)
        return json.loads(p.read_text()) if p.is_file() else None

    diag_20 = _read_opt("outputs/robustness/diagnostics_20cond.json")
    diag_s2_s4 = _read_opt("outputs/robustness/diagnostics_s2_s4_colour.json")
    temporal = _read_opt("outputs/robustness/temporal_summary.json")
    behavioral = _read_opt("outputs/robustness/behavioral_summary.json")
    final_agg = _read_opt("outputs/robustness/final_test_aggregates.json")
    t_split = _read_opt("outputs/robustness/temporal_split.json")
    plan_doc = study_plan_document(root)

    entries: dict[str, bytes] = {}
    if temporal is not None:
        for p in _plot_temporal_comparison(temporal, fig_dir):
            entries[f"figures/{p.name}"] = p.read_bytes()
    if diag_20 is not None:
        for p in _plot_photometric_20(diag_20, fig_dir):
            entries[f"figures/{p.name}"] = p.read_bytes()
    if behavioral is not None:
        for p in _plot_behavioral(behavioral, fig_dir):
            entries[f"figures/{p.name}"] = p.read_bytes()
    if final_agg is not None:
        for p in _plot_final_summary(final_agg, fig_dir):
            entries[f"figures/{p.name}"] = p.read_bytes()

    report_md = _render_report_md(
        status,
        plan_doc,
        diag_20,
        diag_s2_s4,
        temporal,
        behavioral,
        final_agg,
        final_status_note or status,
        compute_info or {},
    )
    entries["REPORT.md"] = _scrub_paths(report_md, root).encode("utf-8")
    entries["study_plan.json"] = _scrub_paths(canonical(plan_doc), root).encode("utf-8")
    entries["anchors.json"] = _scrub_paths(canonical(ANCHORS), root).encode("utf-8")

    if t_split is not None:
        sanitized_split = {
            k: v
            for k, v in t_split.items()
            if k
            not in ("mapping", "groups", "excluded_early_ids", "undated_ids", "cross_wave_groups")
        }
        entries["evidence/temporal_split_counts.json"] = canonical(sanitized_split).encode("utf-8")
    if diag_20 is not None:
        entries["evidence/diagnostics_20cond.json"] = _scrub_paths(canonical(diag_20), root).encode(
            "utf-8"
        )
    if diag_s2_s4 is not None:
        entries["evidence/diagnostics_s2_s4_colour.json"] = _scrub_paths(
            canonical(diag_s2_s4), root
        ).encode("utf-8")
    if temporal is not None:
        entries["evidence/temporal_summary.json"] = _scrub_paths(canonical(temporal), root).encode(
            "utf-8"
        )
        rows = [
            {
                "arm_id": aid,
                "best_epoch": a["best_epoch"],
                "val_acc": a["val"]["joint"]["accuracy"],
                "late_acc": a["late"]["joint"]["accuracy"],
                "late_macro_f1": a["late"]["joint"]["macro_f1_all"],
                "late_f1_lo": a["late"]["group_interval"]["macro_f1_ci95"][0],
                "late_f1_hi": a["late"]["group_interval"]["macro_f1_ci95"][1],
                "absent_class_reps": a["late"]["group_interval"]["absent_class_replicates"],
                "late_nll": a["late"]["calibration"]["nll"],
                "late_brier": a["late"]["calibration"]["brier"],
                "late_ece": a["late"]["calibration"]["ece"],
            }
            for aid, a in temporal["arms"].items()
        ]
        entries["evidence/temporal_summary.csv"] = _csv_bytes(rows)
    if behavioral is not None:
        entries["evidence/behavioral_summary.json"] = _scrub_paths(
            canonical(behavioral), root
        ).encode("utf-8")
    if final_agg is not None:
        entries["evidence/final_test_aggregates.json"] = _scrub_paths(
            canonical(final_agg), root
        ).encode("utf-8")
        rows = [
            {
                "role": role,
                "variant": final_agg["models"][role]["variant"],
                "view": final_agg["models"][role]["view"],
                "accuracy": final_agg["models"][role]["joint"]["accuracy"],
                "macro_f1": final_agg["models"][role]["joint"]["macro_f1_all"],
                "nll": final_agg["models"][role]["calibration"]["nll"],
                "brier": final_agg["models"][role]["calibration"]["brier"],
                "ece": final_agg["models"][role]["calibration"]["ece"],
                "parameters": final_agg["models"][role]["parameters"],
            }
            for role in FINAL_ROLE_ORDER
            if role in final_agg["models"]
        ]
        entries["evidence/final_test_summary.csv"] = _csv_bytes(rows)

    # Anonymized dev paired predictions only.
    salt = fingerprint(["seedra_dev_anon", str(plan_doc["code_digest"])])[:16]
    entries.update(_export_anonymized_dev_predictions(root, salt))

    # Source diff + new robustness source files.
    try:
        diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        diff = b""
    entries["code/git_diff_HEAD.patch"] = _scrub_paths(
        diff.decode("utf-8", errors="replace"), root
    ).encode("utf-8")
    for p in sorted((root / "scripts/_robustness").glob("*.py")):
        entries[f"code/scripts/_robustness/{p.name}"] = _scrub_paths(p.read_text(), root).encode(
            "utf-8"
        )
    for rel in ("scripts/robustness.py", "scripts/robustness.sh", "tests/test_robustness.py"):
        fp = root / rel
        if fp.is_file():
            entries[f"code/{rel}"] = _scrub_paths(fp.read_text(), root).encode("utf-8")

    if test_log_text:
        entries["logs/tests.log"] = _scrub_paths(test_log_text, root).encode("utf-8")

    # Build SHA-256 manifest over all entries.
    import hashlib

    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "status": status, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(zip_path) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])
    return zip_path


def verify_review_zip(
    zip_path: Path,
    *,
    forbidden_test_ids: set[str] | None = None,
    forbidden_strings: tuple[str, ...] = ("/home/", "data/raw/"),
) -> dict[str, object]:
    """Strict sanitization and checksum verification of the transferable review ZIP."""
    import hashlib

    zip_path = Path(zip_path).resolve()
    errors: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "MANIFEST.sha256" not in names or "REPORT.md" not in names:
            errors.append("missing MANIFEST.sha256 or REPORT.md")
        manifest_text = (
            zf.read("MANIFEST.sha256").decode("utf-8") if "MANIFEST.sha256" in names else ""
        )
        expected_hashes: dict[str, str] = {}
        for line in manifest_text.splitlines():
            if line.strip():
                h, fname = line.split("  ", 1)
                expected_hashes[fname] = h

        for name in names:
            low = name.lower()
            if any(low.endswith(ext) for ext in FORBIDDEN_EXTS):
                errors.append(f"forbidden binary extension in ZIP: {name}")
            if any(Path(name).name == fn for fn in FORBIDDEN_NAMES):
                errors.append(f"forbidden private file in ZIP: {name}")
            if name in ("MANIFEST.sha256", "manifest.json"):
                continue
            blob = zf.read(name)
            digest = hashlib.sha256(blob).hexdigest()
            if expected_hashes.get(name) != digest:
                errors.append(f"checksum mismatch for {name}")
            if any(low.endswith(ext) for ext in TEXT_EXTS) and not name.startswith("code/"):
                text = blob.decode("utf-8", errors="replace")
                for fs in forbidden_strings:
                    if fs in text:
                        errors.append(f"forbidden private path fragment {fs!r} in {name}")
                if forbidden_test_ids:
                    for tid in forbidden_test_ids:
                        if tid in text:
                            errors.append(f"forbidden test sample_id leaked in {name}")
                            break
    return {
        "ok": not errors,
        "errors": errors,
        "file_count": len(names),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": file_hash(zip_path),
    }
