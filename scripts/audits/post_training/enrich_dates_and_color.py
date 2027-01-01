#!/usr/bin/env python3
"""Enrich audit with real dev-only EXIF dates, coating-colour shift audit, 384 internals, and crisp figure tweaks."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
AUDIT_DIR = ROOT / "outputs/audits/post_training"
DATA_DIR = AUDIT_DIR / "data"
FIG_DIR = AUDIT_DIR / "figures"
MONTAGE_DIR = AUDIT_DIR / "montages"

# Reuse montage helper cleanly
import sys

from seedra.data.offline import record_dir
from seedra.data.split_burst import _read_exif_day_and_wave, load_split_burst
from seedra.models.revised_seedra import MODEL_KEYS, RgbModel, build_model_config, get_model_spec

sys.path.insert(0, str(SCRIPT_DIR))


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    rows, mapping, groups, dev_waves, index, _, _, _ = load_split_burst(ROOT)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_ids = {s for s, p in mapping.items() if p == "val"}
    dev_ids = train_ids | val_ids
    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in dev_ids}

    # 1. Extract REAL EXIF calendar days for development (train + val) images ONLY!
    dev_days: dict[str, str] = {}
    for sid in sorted(dev_ids):
        r = row_by_id[sid]
        rel = str(r["relative_path"])
        day, _ = _read_exif_day_and_wave(ROOT / "data/raw" / rel)
        dev_days[sid] = day

    # 2. Measure coating-colour (Lab a* redness, b* yellowness, L*, S) from cached native records (dev ONLY!)
    rdir = record_dir(ROOT, "native_union_v1")
    val_inv = json.loads((DATA_DIR / "validation_inventory_all_757.json").read_text())
    inv_by_sid = {r["sample_id"]: r for r in val_inv}

    # Update capture_day in val_inv
    for r in val_inv:
        r["capture_day"] = dev_days[r["sample_id"]]

    train_cls_day = Counter()
    train_cls_wave = Counter()
    color_by_part_cls: dict[tuple[str, int], list[list[float]]] = defaultdict(list)
    c2_val_color_rows = []
    for sid in sorted(dev_ids):
        part = mapping[sid]
        r = row_by_id[sid]
        cid = int(r["joint"])
        if part == "train":
            train_cls_day[(cid, dev_days[sid])] += 1
            train_cls_wave[(cid, dev_waves[sid])] += 1
        rec = json.loads((rdir / f"{sid}.json").read_text())
        col = rec.get("color_abs")
        if part == "val":
            inv_by_sid[sid]["seg_method"] = str(rec.get("method_route") or "")
        if col is not None and len(col) >= 4:
            # native_union_v1 stores [L*/100, a*/128, b*/128, S, std_L, std_a, std_b, std_S]
            l_s, a_s, b_s, sat = col[0] * 100.0, col[1] * 128.0, col[2] * 128.0, col[3]
            color_by_part_cls[(part, cid)].append([l_s, a_s, b_s, sat])
            if part == "val":
                inv_by_sid[sid]["fg_L_star"] = round(float(l_s), 2)
                inv_by_sid[sid]["fg_a_star"] = round(float(a_s), 2)
                inv_by_sid[sid]["fg_b_star"] = round(float(b_s), 2)
                inv_by_sid[sid]["fg_sat"] = round(float(sat), 4)
                if cid == 2:
                    c2_val_color_rows.append(
                        {
                            "sample_id": sid,
                            "group_id": groups[sid],
                            "wave": dev_waves[sid],
                            "day": dev_days[sid],
                            "a_star": a_s,
                            "b_star": b_s,
                            "L_star": l_s,
                            "red_coated": bool(a_s > 20.0),
                            "seedra_correct": inv_by_sid[sid]["seedra_correct"],
                            "convnext_correct": inv_by_sid[sid]["pred_convnext_tiny"] == 2,
                            "maxvit_correct": inv_by_sid[sid]["pred_maxvit_tiny_tf_224"] == 2,
                            "n_models_wrong": inv_by_sid[sid]["n_models_wrong"],
                        }
                    )

    coating_shift_audit: dict[str, object] = {"by_part_class": {}}
    for part in ("train", "val"):
        for cid in range(8):
            arr = np.asarray(color_by_part_cls[(part, cid)], dtype=np.float64)
            if len(arr):
                red_n = int(np.sum(arr[:, 1] > 20.0))
                coating_shift_audit["by_part_class"][f"{part}_c{cid}"] = {
                    "n": len(arr),
                    "red_coated_a_gt_20_n": red_n,
                    "red_coated_frac": round(red_n / len(arr), 4),
                    "L_med": round(float(np.median(arr[:, 0])), 1),
                    "a_med": round(float(np.median(arr[:, 1])), 1),
                    "b_med": round(float(np.median(arr[:, 2])), 1),
                    "sat_med": round(float(np.median(arr[:, 3])), 3),
                }

    # Summarize c2 val by red-coated vs yellow/non-red!
    c2_red = [r for r in c2_val_color_rows if r["red_coated"]]
    c2_nonred = [r for r in c2_val_color_rows if not r["red_coated"]]
    coating_shift_audit["val_c2_by_coating_colour"] = {
        "red_coated_a_gt_20": {
            "n": len(c2_red),
            "seedra_correct": sum(1 for r in c2_red if r["seedra_correct"]),
            "seedra_acc": round(
                sum(1 for r in c2_red if r["seedra_correct"]) / max(1, len(c2_red)), 4
            ),
            "convnext_acc": round(
                sum(1 for r in c2_red if r["convnext_correct"]) / max(1, len(c2_red)), 4
            ),
            "maxvit_acc": round(
                sum(1 for r in c2_red if r["maxvit_correct"]) / max(1, len(c2_red)), 4
            ),
            "all8_wrong": sum(1 for r in c2_red if r["n_models_wrong"] == 8),
        },
        "yellow_or_nonred_a_le_20": {
            "n": len(c2_nonred),
            "seedra_correct": sum(1 for r in c2_nonred if r["seedra_correct"]),
            "seedra_acc": round(
                sum(1 for r in c2_nonred if r["seedra_correct"]) / max(1, len(c2_nonred)), 4
            ),
            "convnext_acc": round(
                sum(1 for r in c2_nonred if r["convnext_correct"]) / max(1, len(c2_nonred)), 4
            ),
            "maxvit_acc": round(
                sum(1 for r in c2_nonred if r["maxvit_correct"]) / max(1, len(c2_nonred)), 4
            ),
            "all8_wrong": sum(1 for r in c2_nonred if r["n_models_wrong"] == 8),
        },
    }
    c2_red_inv = [inv_by_sid[r["sample_id"]] for r in c2_red]
    c2_non_inv = [inv_by_sid[r["sample_id"]] for r in c2_nonred]
    coating_shift_audit["val_c2_all_8_models_by_coating"] = {
        mk: {
            "red_correct": sum(1 for x in c2_red_inv if x[f"pred_{mk}"] == 2),
            "red_acc": round(
                sum(1 for x in c2_red_inv if x[f"pred_{mk}"] == 2) / max(1, len(c2_red_inv)), 4
            ),
            "nonred_correct": sum(1 for x in c2_non_inv if x[f"pred_{mk}"] == 2),
            "nonred_acc": round(
                sum(1 for x in c2_non_inv if x[f"pred_{mk}"] == 2) / max(1, len(c2_non_inv)), 4
            ),
        }
        for mk in MODEL_KEYS
    }

    # Update section6 with real capture_day tables + coating_shift_audit
    sec6 = json.loads((DATA_DIR / "section6_acquisition_robustness.json").read_text())
    y_val = np.asarray([r["truth"] for r in val_inv], dtype=int)
    preds = {mk: np.asarray([r[f"pred_{mk}"] for r in val_inv], dtype=int) for mk in MODEL_KEYS}

    def _tbl(key_fn):
        bks = defaultdict(list)
        for i, r in enumerate(val_inv):
            bks[str(key_fn(r))].append(i)
        res = []
        for bk, idxs in sorted(bks.items()):
            ia = np.asarray(idxs)
            row = {"bucket": bk, "n": len(idxs)}
            for mk in MODEL_KEYS:
                row[f"{mk}_acc"] = round(float(np.mean(preds[mk][ia] == y_val[ia])), 4)
            res.append(row)
        return res

    sec6["by_capture_day"] = _tbl(lambda r: r["capture_day"])
    sec6["by_train_day_seen"] = _tbl(
        lambda r: (
            "train_has_class_day"
            if train_cls_day.get((r["truth"], r["capture_day"]), 0) > 0
            else "UNSEEN_class_day_in_train"
        )
    )
    by_gid = defaultdict(list)
    for i, r in enumerate(val_inv):
        by_gid[r["group_id"]].append(i)
    for g in sec6["burst_groups_32"]:
        idxs = by_gid[g["group_id"]]
        days = sorted({val_inv[i]["capture_day"] for i in idxs})
        g["days"] = days
        g["train_same_class_same_day_n"] = sum(train_cls_day.get((g["class"], d), 0) for d in days)
    sec6["coating_colour_shift_audit"] = coating_shift_audit
    _write_json(DATA_DIR / "section6_acquisition_robustness.json", sec6)

    # Re-write updated inventories with real dates & Lab colour columns
    seedra_err = [r for r in val_inv if not r["seedra_correct"]]
    _write_json(DATA_DIR / "validation_inventory_all_757.json", val_inv)
    _write_json(DATA_DIR / "error_inventory_seedra_84.json", seedra_err)
    for fname, rows_out in [
        ("error_inventory.csv", seedra_err),
        ("validation_inventory_all_757.csv", val_inv),
    ]:
        with (DATA_DIR / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

    # 3. Inspect exact 384 internal architecture parameters for DeiT, Swin, MaxViT
    c384 = json.loads((DATA_DIR / "section7_384_compatibility.json").read_text())
    for mk in ("deit_small_patch16_224", "swin_tiny_patch4_window7_224", "maxvit_tiny_tf_224"):
        sp = get_model_spec(mk)
        cfg = build_model_config(
            ROOT, sp, size=384, device="cpu", precision="fp32", pretrained=True
        )
        m = RgbModel(cfg, sp, allow_weights=True, restore=False, root=ROOT)
        enc = m.encoder
        details = {}
        if hasattr(enc, "pos_embed") and enc.pos_embed is not None:
            details["pos_embed_shape"] = list(enc.pos_embed.shape)
        if hasattr(enc, "patch_embed"):
            details["patch_grid"] = list(getattr(enc.patch_embed, "grid_size", ()))
        if hasattr(enc, "layers"):
            details["window_size"] = list(getattr(enc.layers[0].blocks[0], "window_size", ()))
            details["stage_input_resolutions"] = [list(ly.input_resolution) for ly in enc.layers]
        if hasattr(enc, "stages"):
            st_info = []
            for st in enc.stages:
                b0 = st.blocks[0]
                st_info.append(
                    {
                        "block_partition": list(getattr(b0.attn_block, "partition_size", ()))
                        if hasattr(b0, "attn_block")
                        else None,
                        "grid_partition": list(getattr(b0.attn_grid, "partition_size", ()))
                        if hasattr(b0, "attn_grid")
                        else None,
                        "attn_block_rel_pos_shape": list(
                            b0.attn_block.self_attn.rel_pos.relative_position_bias_table.shape
                        )
                        if hasattr(b0, "attn_block")
                        and hasattr(b0.attn_block, "self_attn")
                        and hasattr(b0.attn_block.self_attn, "rel_pos")
                        and hasattr(b0.attn_block.self_attn.rel_pos, "relative_position_bias_table")
                        else None,
                    }
                )
            details["maxvit_stage_windows"] = st_info
        c384["models"][mk]["internal_384_details"] = details
    _write_json(DATA_DIR / "section7_384_compatibility.json", c384)

    # 4. Polish montages (crisp short non-overlapping column titles) & fig1/fig4 margins
    def _clean_montage(title, picks, out_path):
        import cv2

        from seedra.data.augment import (
            deterministic_letterbox_rgb,
            project_aligned_planes,
            read_native_view_and_fg,
        )

        n = len(picks)
        fig, axes = plt.subplots(n, 4, figsize=(11.2, 2.55 * n), dpi=110)
        if n == 1:
            axes = np.expand_dims(axes, axis=0)
        col_titles = ["Native Crop (RGB)", "224×224 Input", "384×384 Input", "Foreground Mask"]
        for c_i, ct in enumerate(col_titles):
            axes[0, c_i].set_title(ct, fontsize=10.5, fontweight="bold", pad=8)
        for r_i, (rec, subtitle) in enumerate(picks):
            sid = rec["sample_id"]
            img_c, fg_c, _ = read_native_view_and_fg(
                ROOT, "native_union_v1", row_by_id[sid], index, "cropped"
            )
            rgb_nat = np.asarray(img_c, dtype=np.uint8)
            rgb_224, _ = deterministic_letterbox_rgb(img_c, 224, "bicubic")
            rgb_384, _ = deterministic_letterbox_rgb(img_c, 384, "bicubic")
            _, sup_384, _ = project_aligned_planes(img_c, fg_c, 384, "bicubic", angle_deg=0.0)
            overlay = rgb_384.copy().astype(np.float32)
            fg_b = sup_384 > 0.5
            overlay[~fg_b] = overlay[~fg_b] * 0.45 + 128.0 * 0.55
            contours, _ = cv2.findContours(
                fg_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
            cv2.drawContours(overlay_u8, contours, -1, (0, 255, 80), 2)
            for c_i, (panel, interp) in enumerate(
                zip(
                    [rgb_nat, rgb_224, rgb_384, overlay_u8],
                    ["bilinear", "nearest", "nearest", "bilinear"],
                    strict=True,
                )
            ):
                ax = axes[r_i, c_i]
                ax.imshow(panel, interpolation=interp)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#444444")
                    sp.set_linewidth(0.8)
            axes[r_i, 0].set_ylabel(
                subtitle, fontsize=8.2, rotation=0, labelpad=6, ha="right", va="center"
            )
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.996)
        fig.tight_layout(rect=[0.14, 0.0, 1.0, 0.985])
        fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    m1_picks = []
    for cond, cap in [
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 2 and r["n_models_wrong"] == 8, 2),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 5 and r["n_models_wrong"] >= 6, 2),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 4, 1),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 1, 1),
    ]:
        for r in sorted([r for r in val_inv if cond(r)], key=lambda r: -r["seedra_p_pred"])[:cap]:
            m1_picks.append(
                (
                    r,
                    f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} ({r['truth_label']})\nSEEDRA=c{r['seedra_pred']} (p={r['seedra_p_pred']:.2f})\nwave={r['wave']} | {r['capture_day']}\nwrong={r['n_models_wrong']}/8 | IoU={r['mask_iou']:.2f}",
                )
            )
    _clean_montage(
        "Validation Resolution Comparison — Representative SEEDRA Errors (Native vs. 224 vs. 384)",
        m1_picks,
        MONTAGE_DIR / "montage_seedra_errors.png",
    )

    m2_picks = []
    for cls_id, cap in [(4, 2), (2, 2), (5, 2)]:
        for r in sorted(
            [
                r
                for r in val_inv
                if r["seedra_correct"]
                and r["pred_convnext_tiny"] != r["truth"]
                and r["truth"] == cls_id
            ],
            key=lambda r: -r["seedra_p_true"],
        )[:cap]:
            m2_picks.append(
                (
                    r,
                    f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} ({r['truth_label']})\nSEEDRA=c{r['seedra_pred']} ✓ (p={r['seedra_p_true']:.2f})\nConvNeXt-T=c{r['pred_convnext_tiny']} ✗\nwave={r['wave']} | {r['capture_day']}",
                )
            )
    _clean_montage(
        "Validation Resolution Comparison — SEEDRA Wins Over Matched ConvNeXt-Tiny",
        m2_picks,
        MONTAGE_DIR / "montage_seedra_wins_vs_convnext.png",
    )

    m3_picks = [
        (
            r,
            f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} (lic/usta/good)\nSEEDRA=c{r['seedra_pred']} ✗ (p={r['seedra_p_pred']:.2f})\nMaxViT-T=c{r['pred_maxvit_tiny_tf_224']} ✓\nwave={r['wave']} | {r['capture_day']}",
        )
        for r in sorted(
            [
                r
                for r in val_inv
                if (not r["seedra_correct"])
                and r["pred_maxvit_tiny_tf_224"] == r["truth"]
                and r["truth"] == 2
                and r["wave"] == "late"
            ],
            key=lambda r: -r["seedra_p_pred"],
        )[:4]
    ]
    _clean_montage(
        "Validation Resolution Comparison — Late-Wave c2 Cases Where MaxViT-Tiny Beat SEEDRA",
        m3_picks,
        MONTAGE_DIR / "montage_maxvit_wins_late_c2.png",
    )

    # Polish fig1 (x-limit room for +8.45 pp) & fig4 (clear legend placement)
    sec3 = json.loads((DATA_DIR / "section3_classification_metrics.json").read_text())
    sec4 = json.loads((DATA_DIR / "section4_paired_comparisons_10k.json").read_text())
    short_names = {
        "seedra": "SEEDRA",
        "convnext_tiny": "ConvNeXt-T",
        "maxvit_tiny_tf_224": "MaxViT-T",
        "densenet201": "DenseNet-201",
        "swin_tiny_patch4_window7_224": "Swin-T",
        "deit_small_patch16_224": "DeiT-S",
        "tf_efficientnetv2_s": "EffNetV2-S",
        "resnet50": "ResNet-50",
    }
    ordered = sorted(MODEL_KEYS, key=lambda k: -sec3["models"][k]["accuracy"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200)
    y_pos = np.arange(len(ordered))
    accs = [sec3["models"][k]["accuracy"] * 100 for k in ordered]
    f1s = [sec3["models"][k]["macro_f1"] * 100 for k in ordered]
    h = 0.36
    b1 = ax1.barh(y_pos - h / 2, accs, height=h, color="#222222", label="Joint Accuracy (%)")
    ax1.barh(
        y_pos + h / 2,
        f1s,
        height=h,
        color="#999999",
        edgecolor="#222222",
        hatch="///",
        label="Macro-F1 (%)",
    )
    ax1.axvline(90.0, color="#000000", linestyle=":", linewidth=1.2, label="90% Target")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_names[k] for k in ordered])
    ax1.invert_yaxis()
    ax1.set_xlim(70, 94)
    ax1.set_xlabel("Validation Score (%)  [n=757, 32 burst groups]")
    ax1.set_title("A. Validation Leaderboard (Campaign 2)")
    for b, val in zip(b1, accs, strict=True):
        ax1.text(
            val + 0.3, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.5
        )
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    bkeys = [k for k in ordered if k != "seedra"]
    yp2 = np.arange(len(bkeys))
    deltas = [sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["obs_acc_delta"] * 100 for k in bkeys]
    lo = [
        sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["class_stratified_whole_group"]["acc_ci95"][0]
        * 100
        for k in bkeys
    ]
    hi = [
        sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["class_stratified_whole_group"]["acc_ci95"][1]
        * 100
        for k in bkeys
    ]
    ax2.axvline(0.0, color="#000000", linestyle="-", linewidth=1.0)
    ax2.errorbar(
        deltas,
        yp2,
        xerr=[np.array(deltas) - np.array(lo), np.array(hi) - np.array(deltas)],
        fmt="o",
        color="#111111",
        ecolor="#555555",
        elinewidth=1.4,
        capsize=3.5,
        markersize=5.5,
    )
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([f"vs {short_names[k]}" for k in bkeys])
    ax2.invert_yaxis()
    ax2.set_xlim(-7.5, 18.5)
    ax2.set_xlabel("Paired Accuracy Δ = SEEDRA − Baseline (pp, 95% 10k Stratified Group CI)")
    ax2.set_title("B. Paired Group-Bootstrap Advantage")
    for idx_b, (d_v, hi_v) in enumerate(zip(deltas, hi, strict=True)):
        ax2.text(hi_v + 0.35, idx_b, f"+{d_v:.2f} pp", va="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig1_leaderboard_and_paired_ci.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=200)
    xp = np.arange(len(ordered))
    w = 0.38
    ax1.bar(
        xp - w / 2,
        [sec3["models"][k]["early_wave"]["accuracy"] * 100 for k in ordered],
        width=w,
        color="#222222",
        label="Early Wave (n=536)",
    )
    ax1.bar(
        xp + w / 2,
        [sec3["models"][k]["late_wave"]["accuracy"] * 100 for k in ordered],
        width=w,
        color="#aaaaaa",
        edgecolor="#222222",
        hatch="///",
        label="Late Wave (n=221)",
    )
    ax1.set_xticks(xp)
    ax1.set_xticklabels([short_names[k] for k in ordered], rotation=35, ha="right", fontsize=7.8)
    ax1.set_ylim(45, 100)
    ax1.set_ylabel("Joint Accuracy (%)")
    ax1.set_title("A. Early vs. Late Acquisition Wave Accuracy")
    ax1.legend(fontsize=8)

    ax2.plot(
        xp,
        [
            sec6["photometric_diagnostics"][k]["conditions"]["identity"]["accuracy"] * 100
            for k in ordered
        ],
        color="#000000",
        marker="o",
        linewidth=1.8,
        label="Clean Cropped",
    )
    ax2.plot(
        xp,
        [sec6["bg_swap_diagnostics"][k]["behavioral"]["swap_mean_accuracy"] * 100 for k in ordered],
        color="#444444",
        linestyle="--",
        marker="s",
        linewidth=1.5,
        label="3-BG Swap",
    )
    ax2.plot(
        xp,
        [
            sec6["photometric_diagnostics"][k]["conditions"]["ev_p070"]["accuracy"] * 100
            for k in ordered
        ],
        color="#777777",
        linestyle="-.",
        marker="^",
        linewidth=1.5,
        label="EV +0.70",
    )
    ax2.plot(
        xp,
        [
            sec6["photometric_diagnostics"][k]["conditions"]["grayscale"]["accuracy"] * 100
            for k in ordered
        ],
        color="#000000",
        linestyle=":",
        marker="x",
        markersize=7,
        linewidth=1.8,
        label="Grayscale",
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels([short_names[k] for k in ordered], rotation=35, ha="right", fontsize=7.8)
    ax2.set_ylim(50, 94)
    ax2.set_ylabel("Perturbed Joint Accuracy (%)")
    ax2.set_title("B. Background & Photometric Stress Robustness")
    ax2.legend(fontsize=7.5, loc="lower center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig4_acquisition_and_robustness.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print("=== CAPTURE DAY & COATING COLOUR SHIFT AUDIT ===")
    print("by_train_day_seen:", json.dumps(sec6["by_train_day_seen"], indent=2))
    print("by_capture_day:", json.dumps(sec6["by_capture_day"], indent=2))
    print("coating_colour_shift_audit:", json.dumps(coating_shift_audit, indent=2))
    print("384 internals:")
    for mk in ("deit_small_patch16_224", "swin_tiny_patch4_window7_224", "maxvit_tiny_tf_224"):
        print(" ", mk, c384["models"][mk]["internal_384_details"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
