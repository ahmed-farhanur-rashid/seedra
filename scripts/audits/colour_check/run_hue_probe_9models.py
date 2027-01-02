#!/usr/bin/env python3
"""Section 3: Paired foreground-only Lab hue sensitivity probe across all 9 frozen 224 px models.

- Derives symmetric hue rotation strictly from training foreground Lab colours (label-independent).
- Applies exact float64 in-gamut radial chroma compression at fixed L* strictly inside foreground mask.
- Runs identical batch=4 inference_mode BF16 inference across all 9 frozen models.
- Saves per-image paired records, stratum tables, group/class/attribute summaries, and defect montages
  strictly under outputs/audits/colour_check/. Never touches test data or existing model/result dirs.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torchvision.transforms.functional import normalize

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/audits/colour_check"
MONTAGE_DIR = OUT_DIR / "montages"
MONTAGE_DIR.mkdir(parents=True, exist_ok=True)

from seedra.config import Config
from seedra.data.augment import (
    deterministic_letterbox_rgb,
    project_aligned_planes,
    read_native_view_and_fg,
)
from seedra.data.offline import record_dir
from seedra.data.split_burst import SPLIT_FINGERPRINT, load_split_burst
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS
from seedra.models.revised_seedra import RgbModel, get_model_spec
from seedra.schema import ATTRS, joint_id
from seedra.training.engine import initialize
from seedra.training.verification import (
    VERIFICATION_ARMS,
    VERIFICATION_SEEDS,
    VERIFICATION_SLOTS,
    _slot_bases,
)

# Exact IEC 61966-2-1 sRGB <-> CIE XYZ (D65) matrices
_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WP = _M_RGB2XYZ @ np.ones(3, dtype=np.float64)
_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def _srgb_u8_to_lab(rgb_u8_n3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb_u8_n3.astype(np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    xyz_n = (lin @ _M_RGB2XYZ.T) / _WP
    f_xyz = np.where(xyz_n > _LAB_EPS, np.cbrt(xyz_n), (_LAB_KAPPA * xyz_n + 16.0) / 116.0)
    l_s = 116.0 * f_xyz[:, 1] - 16.0
    a_s = 500.0 * (f_xyz[:, 0] - f_xyz[:, 1])
    b_s = 200.0 * (f_xyz[:, 1] - f_xyz[:, 2])
    return l_s, a_s, b_s


def _lab_to_linear_srgb(l_s: np.ndarray, a_s: np.ndarray, b_s: np.ndarray) -> np.ndarray:
    fy = (l_s + 16.0) / 116.0
    fx = fy + a_s / 500.0
    fz = fy - b_s / 200.0
    xr = np.where(fx**3 > _LAB_EPS, fx**3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = np.where(l_s > _LAB_KAPPA * _LAB_EPS, ((l_s + 16.0) / 116.0) ** 3, l_s / _LAB_KAPPA)
    zr = np.where(fz**3 > _LAB_EPS, fz**3, (116.0 * fz - 16.0) / _LAB_KAPPA)
    return (np.stack([xr, yr, zr], axis=-1) * _WP) @ _M_XYZ2RGB.T


def rotate_fg_lab_in_gamut(
    rgb_u8: np.ndarray,
    fg_mask_hw: np.ndarray,
    angle_deg: float,
    *,
    bisect_steps: int = 14,
) -> tuple[np.ndarray, dict[str, float]]:
    """Rotate foreground Lab (a*, b*) at fixed L* with exact per-pixel radial chroma gamut mapping."""
    fg = fg_mask_hw > 0.5
    if not fg.any():
        return rgb_u8.copy(), {
            "gamut_compressed_frac": 0.0,
            "mean_chroma_scale": 1.0,
            "residual_clip_frac": 0.0,
            "mean_abs_L_drift": 0.0,
            "max_abs_L_drift": 0.0,
            "max_bg_or_pad_diff": 0,
        }

    l_orig, a_orig, b_orig = _srgb_u8_to_lab(rgb_u8[fg])
    if abs(angle_deg) > 1e-9:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        a_rot = c * a_orig - s * b_orig
        b_rot = s * a_orig + c * b_orig
    else:
        a_rot, b_rot = a_orig.copy(), b_orig.copy()

    lin = _lab_to_linear_srgb(l_orig, a_rot, b_rot)
    oog = np.any((lin < -1e-6) | (lin > 1.0 + 1e-6), axis=-1)
    scales = np.ones(len(l_orig), dtype=np.float64)

    if oog.any():
        # Binary search max radial chroma scale alpha in [0, 1] at fixed L* keeping linear RGB in [0, 1]^3.
        idx_oog = np.nonzero(oog)[0]
        l_sub = l_orig[idx_oog]
        a_sub = a_rot[idx_oog]
        b_sub = b_rot[idx_oog]
        lo = np.zeros(len(idx_oog), dtype=np.float64)
        hi = np.ones(len(idx_oog), dtype=np.float64)
        for _ in range(bisect_steps):
            mid = 0.5 * (lo + hi)
            lin_m = _lab_to_linear_srgb(l_sub, mid * a_sub, mid * b_sub)
            in_g = np.all((lin_m >= 0.0) & (lin_m <= 1.0), axis=-1)
            lo = np.where(in_g, mid, lo)
            hi = np.where(in_g, hi, mid)
        scales[idx_oog] = lo
        lin[idx_oog] = _lab_to_linear_srgb(l_sub, lo * a_sub, lo * b_sub)

    residual_clip = float(np.any((lin < -1e-6) | (lin > 1.0 + 1e-6), axis=-1).mean())
    lin_c = np.clip(lin, 0.0, 1.0)
    srgb_out = np.where(
        lin_c <= 0.0031308, 12.92 * lin_c, 1.055 * np.power(lin_c, 1.0 / 2.4) - 0.055
    )
    fg_u8 = np.rint(np.clip(srgb_out * 255.0, 0.0, 255.0)).astype(np.uint8)

    # Measure post-quantization L* luminance drift strictly inside foreground
    l_after, _, _ = _srgb_u8_to_lab(fg_u8)
    l_drift = np.abs(l_after - l_orig)

    out_u8 = rgb_u8.copy()
    out_u8[fg] = fg_u8
    max_bg_diff = (
        int(np.max(np.abs(out_u8[~fg].astype(np.int16) - rgb_u8[~fg].astype(np.int16))))
        if (~fg).any()
        else 0
    )
    return out_u8, {
        "gamut_compressed_frac": float(oog.mean()),
        "mean_chroma_scale": float(scales.mean()),
        "residual_clip_frac": residual_clip,
        "mean_abs_L_drift": float(l_drift.mean()),
        "max_abs_L_drift": float(l_drift.max()),
        "max_bg_or_pad_diff": max_bg_diff,
    }


def _slice_summary(
    idxs: list[int],
    y: np.ndarray,
    p_id: np.ndarray,
    p_c: np.ndarray,
    prob_c: np.ndarray,
    p_bad_id: np.ndarray,
    p_bad_c: np.ndarray,
    p_usta_c: np.ndarray,
) -> dict[str, object]:
    if not idxs:
        return {"n": 0}
    ix = np.asarray(idxs, dtype=np.int64)
    yt, pid, pc = y[ix], p_id[ix], p_c[ix]
    ok_id = pid == yt
    ok_c = pc == yt
    fixed = int(np.sum((~ok_id) & ok_c))
    regressed = int(np.sum(ok_id & (~ok_c)))
    lic_t, lic_id, lic_c = (yt >> 2) & 1, (pid >> 2) & 1, (pc >> 2) & 1
    crp_t, crp_id, crp_c = (yt >> 1) & 1, (pid >> 1) & 1, (pc >> 1) & 1
    qua_t, qua_id, qua_c = yt & 1, pid & 1, pc & 1
    p_true = np.clip(prob_c[ix, yt], 1e-15, 1.0)
    oh = np.eye(8, dtype=np.float64)[yt]
    return {
        "n": len(ix),
        "id_correct": int(ok_id.sum()),
        "correct": int(ok_c.sum()),
        "accuracy": round(float(ok_c.mean()), 6),
        "delta_correct": int(ok_c.sum() - ok_id.sum()),
        "fixed": fixed,
        "regressed": regressed,
        "joint_flips": int(np.sum(pc != pid)),
        "license_acc": round(float(np.mean(lic_c == lic_t)), 6),
        "license_flips": int(np.sum(lic_c != lic_id)),
        "crop_acc": round(float(np.mean(crp_c == crp_t)), 6),
        "crop_errors": int(np.sum(crp_c != crp_t)),
        "crop_flips": int(np.sum(crp_c != crp_id)),
        "quality_acc": round(float(np.mean(qua_c == qua_t)), 6),
        "quality_flips": int(np.sum(qua_c != qua_id)),
        "false_good": int(np.sum((qua_t == 1) & (qua_c == 0))),
        "false_bad": int(np.sum((qua_t == 0) & (qua_c == 1))),
        "mean_p_bad_id": round(float(p_bad_id[ix].mean()), 6),
        "mean_p_bad": round(float(p_bad_c[ix].mean()), 6),
        "delta_mean_p_bad": round(float((p_bad_c[ix] - p_bad_id[ix]).mean()), 6),
        "mean_p_usta": round(float(p_usta_c[ix].mean()), 6),
        "nll": round(float(-np.mean(np.log(p_true))), 6),
        "brier": round(float(np.mean(np.sum((oh - prob_c[ix]) ** 2, axis=1))), 6),
    }


def _save_montage(
    out_path: Path,
    title: str,
    sample_indices: list[int],
    val_items: list[dict[str, object]],
    cond_order: list[tuple[str, str]],
    cond_images: dict[str, list[np.ndarray]],
) -> None:
    n_rows = len(sample_indices)
    n_cols = len(cond_order)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.75 * n_rows), dpi=160)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    for r_i, idx in enumerate(sample_indices):
        it = val_items[idx]
        for c_i, (cname, clabel) in enumerate(cond_order):
            ax = axes[r_i, c_i]
            ax.imshow(cond_images[cname][idx])
            ax.axis("off")
            if r_i == 0:
                ax.set_title(clabel, fontsize=9, fontweight="bold")
            if c_i == 0:
                ax.text(
                    0.02,
                    0.03,
                    f"c{it['truth']} {it['group_id']}\na*={it['a_star']:.1f}",
                    transform=ax.transAxes,
                    fontsize=7,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.65, "pad": 2},
                )
    plt.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    rows, mapping, groups, dev_waves, index, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    rdir = record_dir(ROOT, "native_union_v1")

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    dev_ids = set(train_ids) | set(val_ids)
    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in dev_ids}

    # --- 1. Reconstruct native foreground Lab a* > 20 stratum & lock training-only hue shift ---
    train_stratum_rows = []
    val_stratum_rows = []
    train_by_cls = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    train_by_wave = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    train_by_group = defaultdict(
        lambda: {"class": -1, "wave": "", "n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0}
    )
    val_by_cls = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    val_by_group = defaultdict(
        lambda: {"class": -1, "wave": "", "n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0}
    )

    train_red_hues: list[float] = []
    train_yellow_hues: list[float] = []

    for part, sids, out_rows, b_cls, b_grp in [
        ("train", train_ids, train_stratum_rows, train_by_cls, train_by_group),
        ("val", val_ids, val_stratum_rows, val_by_cls, val_by_group),
    ]:
        for sid in sids:
            r = row_by_id[sid]
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            wv = dev_waves[sid]
            gid = groups[sid]
            rec = json.loads((rdir / f"{sid}.json").read_text())
            valid = bool(rec["color_valid"][0]) and not bool(rec["reason"])
            col = rec.get("color_abs") or [0.0] * 8
            l_s = float(col[0]) * 100.0 if valid else None
            a_s = float(col[1]) * 128.0 if valid else None
            b_s = float(col[2]) * 128.0 if valid else None
            c_s = math.hypot(a_s, b_s) if valid else None
            hue_deg = math.degrees(math.atan2(b_s, a_s)) if valid else None
            a_gt_20 = bool(valid and a_s > 20.0)

            if part == "train" and valid:
                # Label-independent training high-chroma modes:
                # Red mode: C* > 20 and a* > 20; Yellow mode: C* > 20, a* <= 20, b* > 0
                if c_s > 20.0 and a_s > 20.0:
                    train_red_hues.append(hue_deg)
                elif c_s > 20.0 and a_s <= 20.0 and b_s > 0.0:
                    train_yellow_hues.append(hue_deg)

            out_rows.append(
                {
                    "sample_id": sid,
                    "partition": part,
                    "joint_class": cid,
                    "wave": wv,
                    "group_id": gid,
                    "color_valid": valid,
                    "fallback_reason": str(rec.get("reason") or ""),
                    "L_star": round(l_s, 3) if l_s is not None else "",
                    "a_star": round(a_s, 3) if a_s is not None else "",
                    "b_star": round(b_s, 3) if b_s is not None else "",
                    "C_star": round(c_s, 3) if c_s is not None else "",
                    "lab_hue_deg": round(hue_deg, 2) if hue_deg is not None else "",
                    "a_star_gt_20": a_gt_20,
                }
            )
            b_cls[f"c{cid}"]["n"] += 1
            b_cls[f"c{cid}"]["valid"] += int(valid)
            b_cls[f"c{cid}"]["invalid"] += int(not valid)
            b_cls[f"c{cid}"]["a_gt_20"] += int(a_gt_20)
            if part == "train":
                train_by_wave[wv]["n"] += 1
                train_by_wave[wv]["valid"] += int(valid)
                train_by_wave[wv]["invalid"] += int(not valid)
                train_by_wave[wv]["a_gt_20"] += int(a_gt_20)
            b_grp[gid]["class"] = cid
            b_grp[gid]["wave"] = wv
            b_grp[gid]["n"] += 1
            b_grp[gid]["valid"] += int(valid)
            b_grp[gid]["invalid"] += int(not valid)
            b_grp[gid]["a_gt_20"] += int(a_gt_20)

    # Save stratum CSVs
    for fn, d_rows in [
        ("train_stratum_3535.csv", train_stratum_rows),
        ("val_stratum_757.csv", val_stratum_rows),
    ]:
        with (OUT_DIR / fn).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(d_rows[0].keys()))
            w.writeheader()
            w.writerows(d_rows)

    # Verify exact c2 validation stratum (48 red, 49 non-red)
    assert val_by_cls["c2"]["n"] == 97 and val_by_cls["c2"]["a_gt_20"] == 48
    assert train_by_cls["c2"]["n"] == 594 and train_by_cls["c2"]["a_gt_20"] == 0
    assert train_by_cls["c3"]["n"] == 257 and train_by_cls["c3"]["a_gt_20"] == 54

    # Lock symmetric training-only hue rotations BEFORE evaluating any model!
    med_red = float(np.median(train_red_hues))
    med_yel = float(np.median(train_yellow_hues))
    delta_full = round((med_yel - med_red + 180.0) % 360.0 - 180.0, 2)  # +60.92 deg
    delta_half = round(delta_full / 2.0, 2)  # +30.46 deg

    angle_rule = {
        "rule": (
            "Label-independent training-only shortest signed angular distance between median CIE Lab "
            "hue of high-chroma red training foregrounds (C*>20, a*>20) and high-chroma yellow "
            "training foregrounds (C*>20, a*<=20, b*>0)."
        ),
        "train_red_n": len(train_red_hues),
        "train_red_median_hue_deg": round(med_red, 2),
        "train_yellow_n": len(train_yellow_hues),
        "train_yellow_median_hue_deg": round(med_yel, 2),
        "delta_full_deg": delta_full,
        "delta_half_deg": delta_half,
        "symmetric_conditions_deg": {
            "identity": None,
            "zero_deg": 0.0,
            "pos_half": delta_half,
            "neg_half": -delta_half,
            "pos_full": delta_full,
            "neg_full": -delta_full,
        },
    }

    # --- 2. Generate exact paired 224 px validation images for all 6 conditions once ---
    val_col_by_sid = {r["sample_id"]: r for r in val_stratum_rows}
    enc0 = ALL_ENCODERS["convnext_tiny"]
    val_items: list[dict[str, object]] = []
    for sid in val_ids:
        r = row_by_id[sid]
        rec_meta = json.loads((rdir / f"{sid}.json").read_text())
        has_valid_loc = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
        native_key = "cropped" if has_valid_loc else "uncropped"
        img, fg_u8, rec = read_native_view_and_fg(ROOT, "native_union_v1", r, index, native_key)
        rgb_u8, cnt_np = deterministic_letterbox_rgb(img, 224, enc0.interpolation)
        _, sup_np, _ = project_aligned_planes(img, fg_u8, 224, enc0.interpolation, angle_deg=0.0)
        mask_valid = (
            bool(rec["color_valid"][0]) and not bool(rec["reason"]) and (sup_np > 0.5).any()
        )
        val_items.append(
            {
                "sample_id": sid,
                "truth": joint_id([r[a] for a in ATTRS], ATTRS),
                "group_id": groups[sid],
                "wave": dev_waves[sid],
                "a_star": float(val_col_by_sid[sid]["a_star"])
                if val_col_by_sid[sid]["a_star"] != ""
                else 0.0,
                "a_star_gt_20": bool(val_col_by_sid[sid]["a_star_gt_20"]),
                "mask_valid": mask_valid,
                "rgb_u8": rgb_u8,
                "cnt_np": cnt_np,
                "sup_np": sup_np,
            }
        )

    cond_list = [
        ("identity", None, "Original"),
        ("zero_deg", 0.0, "0° Lab ctrl"),
        ("pos_half", delta_half, f"+{delta_half:.1f}°"),
        ("neg_half", -delta_half, f"-{delta_half:.1f}°"),
        ("pos_full", delta_full, f"+{delta_full:.1f}°"),
        ("neg_full", -delta_full, f"-{delta_full:.1f}°"),
    ]
    cond_images: dict[str, list[np.ndarray]] = {}
    cond_tensors: dict[str, torch.Tensor] = {}
    cond_controls: dict[str, dict[str, object]] = {}
    cnt_all = torch.stack([torch.from_numpy(it["cnt_np"]).unsqueeze(0) for it in val_items], dim=0)

    for cname, angle, _ in cond_list:
        imgs = []
        xs = []
        comp_fracs, c_scales, res_clips, l_means, l_maxs, bg_diffs = [], [], [], [], [], []
        inv_skipped = 0
        for it in val_items:
            if angle is None or not it["mask_valid"]:
                im_u8 = it["rgb_u8"]
                st = {
                    "gamut_compressed_frac": 0.0,
                    "mean_chroma_scale": 1.0,
                    "residual_clip_frac": 0.0,
                    "mean_abs_L_drift": 0.0,
                    "max_abs_L_drift": 0.0,
                    "max_bg_or_pad_diff": 0,
                }
                if angle is not None and not it["mask_valid"]:
                    inv_skipped += 1
            else:
                im_u8, st = rotate_fg_lab_in_gamut(it["rgb_u8"], it["sup_np"], angle)
            imgs.append(im_u8)
            t = torch.from_numpy(np.array(im_u8, copy=True)).permute(2, 0, 1).float() / 255.0
            xs.append(normalize(t, enc0.mean, enc0.std))
            comp_fracs.append(st["gamut_compressed_frac"])
            c_scales.append(st["mean_chroma_scale"])
            res_clips.append(st["residual_clip_frac"])
            l_means.append(st["mean_abs_L_drift"])
            l_maxs.append(st["max_abs_L_drift"])
            bg_diffs.append(st["max_bg_or_pad_diff"])
        cond_images[cname] = imgs
        cond_tensors[cname] = torch.stack(xs, dim=0)
        cond_controls[cname] = {
            "angle_deg": angle,
            "mean_gamut_compressed_fg_frac": round(float(np.mean(comp_fracs)), 6),
            "max_gamut_compressed_fg_frac": round(float(np.max(comp_fracs)), 6),
            "mean_fg_chroma_scale": round(float(np.mean(c_scales)), 6),
            "mean_residual_hard_clip_frac": round(float(np.mean(res_clips)), 6),
            "mean_abs_L_drift": round(float(np.mean(l_means)), 6),
            "max_abs_L_drift": round(float(np.max(l_maxs)), 6),
            "max_bg_or_pad_pixel_diff": int(max(bg_diffs)),
            "invalid_masks_skipped": inv_skipped,
            "denominator_samples": len(val_items),
        }

    # --- 3. Save representative before/after montages for defect inspection ---
    m_conds = [(c, lbl) for c, _, lbl in cond_list]

    def _pick(pred_fn, k: int) -> list[int]:
        pool = [i for i, it in enumerate(val_items) if pred_fn(it)]
        if len(pool) <= k:
            return pool
        step = max(1, len(pool) // k)
        return [pool[min(len(pool) - 1, j * step)] for j in range(k)]

    montage_files = {}
    for m_name, m_title, idxs in [
        (
            "bg13_c2_red_good_usta.png",
            "bg13_c2_n093 — Red (a*>20) Good Licensed Usta (In-Gamut Foreground Lab Hue Rotation)",
            _pick(lambda it: it["group_id"] == "bg13_c2_n093" and it["a_star_gt_20"], 4),
        ),
        (
            "c3_red_bad_usta_and_c7_bad_usta.png",
            "Defective Usta — c3 Red Bad Licensed (top 2) & c7 Bad Unlicensed (bottom 2)",
            _pick(lambda it: it["truth"] == 3 and it["a_star_gt_20"], 2)
            + _pick(lambda it: it["truth"] == 7, 2),
        ),
        (
            "bg16_c1_and_c5_bad_kumra.png",
            "Defective Kumra — bg16_c1_n051 Bad Licensed (top 2) & c5 Early Bad Unlicensed (bottom 2)",
            _pick(lambda it: it["group_id"] == "bg16_c1_n051", 2)
            + _pick(lambda it: it["truth"] == 5 and it["wave"] == "early", 2),
        ),
        (
            "bg11_c4_and_bg13_nonred.png",
            "bg11_c4_n104 Unlicensed Good Kumra (top 2) & bg13 Non-Red Good Usta (bottom 2)",
            _pick(lambda it: it["group_id"] == "bg11_c4_n104", 2)
            + _pick(lambda it: it["group_id"] == "bg13_c2_n093" and not it["a_star_gt_20"], 2),
        ),
    ]:
        p_out = MONTAGE_DIR / m_name
        _save_montage(p_out, m_title, idxs, val_items, m_conds, cond_images)
        montage_files[m_name] = [val_items[i]["sample_id"] for i in idxs]

    # --- 4. Run paired batch=4 inference across ALL 9 frozen models ---
    y_all = np.asarray([it["truth"] for it in val_items], dtype=int)
    g_all = [str(it["group_id"]) for it in val_items]
    uniq_groups = sorted(set(g_all))
    group_to_idxs = {g: [i for i, gg in enumerate(g_all) if gg == g] for g in uniq_groups}

    slices_def = {
        "all_757": list(range(len(val_items))),
        "bg13_c2_all": [i for i, it in enumerate(val_items) if it["group_id"] == "bg13_c2_n093"],
        "bg13_c2_a_gt_20": [
            i
            for i, it in enumerate(val_items)
            if it["group_id"] == "bg13_c2_n093" and it["a_star_gt_20"]
        ],
        "bg13_c2_a_le_20": [
            i
            for i, it in enumerate(val_items)
            if it["group_id"] == "bg13_c2_n093" and not it["a_star_gt_20"]
        ],
        "bg16_c1_n051": [i for i, it in enumerate(val_items) if it["group_id"] == "bg16_c1_n051"],
        "bg11_c4_n104": [i for i, it in enumerate(val_items) if it["group_id"] == "bg11_c4_n104"],
        "good_usta_c2_c6": [i for i, it in enumerate(val_items) if it["truth"] in (2, 6)],
        "bad_usta_c3_c7": [i for i, it in enumerate(val_items) if it["truth"] in (3, 7)],
        "good_kumra_c0_c4": [i for i, it in enumerate(val_items) if it["truth"] in (0, 4)],
        "bad_kumra_c1_c5": [i for i, it in enumerate(val_items) if it["truth"] in (1, 5)],
        "defective_all_c1_c3_c5_c7": [
            i for i, it in enumerate(val_items) if (it["truth"] & 1) == 1
        ],
        "good_all_c0_c2_c4_c6": [i for i, it in enumerate(val_items) if (it["truth"] & 1) == 0],
        "licensed_c0_to_c3": [i for i, it in enumerate(val_items) if it["truth"] < 4],
        "unlicensed_c4_to_c7": [i for i, it in enumerate(val_items) if it["truth"] >= 4],
        "c5_early": [
            i for i, it in enumerate(val_items) if it["truth"] == 5 and it["wave"] == "early"
        ],
        **{f"c{c}": [i for i, it in enumerate(val_items) if it["truth"] == c] for c in range(8)},
    }

    vm_root = ROOT / "models/ablations/verification_224"
    vr_root = ROOT / "results/ablations/verification_224"
    per_run_out: dict[str, dict[str, object]] = {}

    gz_path = OUT_DIR / "hue_probe_per_image_paired.csv.gz"
    csv_fields = [
        "arm_key",
        "seed",
        "condition",
        "angle_deg",
        "sample_id",
        "group_id",
        "wave",
        "a_star_gt_20",
        "truth",
        "prediction",
        "id_prediction",
        "correct",
        "flipped_vs_id",
        "p_unlicensed",
        "p_usta",
        "p_bad",
        "p_truth",
    ]
    with gzip.open(gz_path, "wt", newline="", encoding="utf-8") as gz_fh:
        writer = csv.DictWriter(gz_fh, fieldnames=csv_fields)
        writer.writeheader()

        for slot in VERIFICATION_SLOTS:
            mb, rb = _slot_bases(ROOT, slot, v_models_root=vm_root, v_results_root=vr_root)
            res_dir = rb / slot.arm_key
            best_pt = mb / slot.arm_key / "checkpoints/best.pt"
            spec = get_model_spec(slot.arm_key, include_controls=True)
            meta = json.loads((res_dir / "metadata.json").read_text())
            vm = json.loads((res_dir / "val_metrics.json").read_text())
            saved_pred = {str(r["sample_id"]): int(r["prediction"]) for r in vm["records"]}
            saved_prob = {
                str(r["sample_id"]): np.asarray(r["probability"], dtype=np.float64)
                for r in vm["records"]
            }

            cfg_d = dict(meta["identity"]["config"])
            cfg_d["training"] = {**cfg_d["training"], "workers": 0, "device": "cuda"}
            cfg = Config.model_validate(cfg_d)
            initialize(cfg)
            ck = torch.load(best_pt, map_location="cpu", weights_only=True)
            model = RgbModel(cfg, spec, allow_weights=False, restore=True).to("cuda").eval()
            model.load_state_dict(ck["model"], strict=True)

            cond_preds: dict[str, np.ndarray] = {}
            cond_probs: dict[str, np.ndarray] = {}
            cond_p_unlic: dict[str, np.ndarray] = {}
            cond_p_usta: dict[str, np.ndarray] = {}
            cond_p_bad: dict[str, np.ndarray] = {}

            for cname, _, _ in cond_list:
                x_all = cond_tensors[cname]
                preds_l, probs_l, pun_l, pus_l, pba_l = [], [], [], [], []
                with torch.inference_mode():
                    for i0 in range(0, len(val_items), 4):
                        xb = x_all[i0 : i0 + 4].to("cuda", non_blocking=True)
                        cb = cnt_all[i0 : i0 + 4].to("cuda", non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(xb, cb)
                        pr = probabilities(out, ATTRS)
                        preds_l.append(pr["prediction"].detach().cpu().numpy())
                        probs_l.append(pr["joint"].detach().cpu().numpy().astype(np.float64))
                        pun_l.append(
                            pr["heads"]["license_status"][:, 1]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                        pus_l.append(
                            pr["heads"]["crop_type"][:, 1].detach().cpu().numpy().astype(np.float64)
                        )
                        pba_l.append(
                            pr["heads"]["quality"][:, 1].detach().cpu().numpy().astype(np.float64)
                        )
                cond_preds[cname] = np.concatenate(preds_l)
                cond_probs[cname] = np.concatenate(probs_l)
                cond_p_unlic[cname] = np.concatenate(pun_l)
                cond_p_usta[cname] = np.concatenate(pus_l)
                cond_p_bad[cname] = np.concatenate(pba_l)

            # Verify exact identity parity vs saved official val_metrics.json!
            id_mm = sum(
                1
                for i, sid in enumerate(val_ids)
                if int(cond_preds["identity"][i]) != saved_pred[sid]
            )
            id_max_pd = max(
                float(np.max(np.abs(cond_probs["identity"][i] - saved_prob[sid])))
                for i, sid in enumerate(val_ids)
            )
            assert id_mm == 0, f"identity mismatch on {slot.label()}: {id_mm}"

            p_id = cond_preds["identity"]
            p_bad_id = cond_p_bad["identity"]
            run_conds: dict[str, object] = {}

            for cname, angle, _ in cond_list:
                pc = cond_preds[cname]
                probc = cond_probs[cname]
                pbadc = cond_p_bad[cname]
                pustac = cond_p_usta[cname]
                punlicc = cond_p_unlic[cname]

                # Write per-image paired CSV rows
                for i, it in enumerate(val_items):
                    writer.writerow(
                        {
                            "arm_key": slot.arm_key,
                            "seed": slot.seed,
                            "condition": cname,
                            "angle_deg": "" if angle is None else angle,
                            "sample_id": it["sample_id"],
                            "group_id": it["group_id"],
                            "wave": it["wave"],
                            "a_star_gt_20": int(it["a_star_gt_20"]),
                            "truth": int(y_all[i]),
                            "prediction": int(pc[i]),
                            "id_prediction": int(p_id[i]),
                            "correct": int(pc[i] == y_all[i]),
                            "flipped_vs_id": int(pc[i] != p_id[i]),
                            "p_unlicensed": f"{punlicc[i]:.8f}",
                            "p_usta": f"{pustac[i]:.8f}",
                            "p_bad": f"{pbadc[i]:.8f}",
                            "p_truth": f"{probc[i, y_all[i]]:.8f}",
                        }
                    )

                mf1 = float(
                    f1_score(y_all, pc, labels=list(range(8)), average="macro", zero_division=0)
                )
                id_mf1 = float(
                    f1_score(y_all, p_id, labels=list(range(8)), average="macro", zero_division=0)
                )

                # Group-level equal-weighted summary (32 groups = 32 units)
                g_accs_id, g_accs_c = [], []
                g_imp = g_wor = g_tie = 0
                for g in uniq_groups:
                    gi = np.asarray(group_to_idxs[g], dtype=np.int64)
                    ai = float(np.mean(p_id[gi] == y_all[gi]))
                    ac = float(np.mean(pc[gi] == y_all[gi]))
                    g_accs_id.append(ai)
                    g_accs_c.append(ac)
                    if ac > ai + 1e-12:
                        g_imp += 1
                    elif ac < ai - 1e-12:
                        g_wor += 1
                    else:
                        g_tie += 1

                slices_out = {
                    sname: _slice_summary(s_ix, y_all, p_id, pc, probc, p_bad_id, pbadc, pustac)
                    for sname, s_ix in slices_def.items()
                }
                slices_out["all_757"]["macro_f1"] = round(mf1, 6)
                slices_out["all_757"]["delta_macro_f1"] = round(mf1 - id_mf1, 6)
                slices_out["all_757"]["equal_group_acc"] = round(float(np.mean(g_accs_c)), 6)
                slices_out["all_757"]["delta_equal_group_acc"] = round(
                    float(np.mean(g_accs_c) - np.mean(g_accs_id)), 6
                )
                slices_out["all_757"]["groups_improved_worsened_tied"] = [g_imp, g_wor, g_tie]
                run_conds[cname] = slices_out

            per_run_out[slot.label()] = {
                "arm_key": slot.arm_key,
                "seed": slot.seed,
                "identity_mismatches_vs_val_metrics": id_mm,
                "identity_max_abs_prob_diff": round(id_max_pd, 8),
                "conditions": run_conds,
            }
            del model
            torch.cuda.empty_cache()

    # --- 5. Aggregate 3-seed means & sample SDs per arm × condition ---
    arm_agg: dict[str, dict[str, object]] = {}
    for arm in VERIFICATION_ARMS:
        arm_agg[arm] = {}
        for cname, _, _ in cond_list:
            runs_a = [per_run_out[f"{arm}@s{sd}"]["conditions"][cname] for sd in VERIFICATION_SEEDS]

            def _ms(path_fn, _runs=runs_a):
                vals = [float(path_fn(r)) for r in _runs]
                return {
                    "mean": round(float(np.mean(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)), 4),
                    "per_seed": [round(v, 4) for v in vals],
                }

            arm_agg[arm][cname] = {
                "all_macro_f1": _ms(lambda r: r["all_757"]["macro_f1"]),
                "all_delta_macro_f1": _ms(lambda r: r["all_757"]["delta_macro_f1"]),
                "all_acc": _ms(lambda r: r["all_757"]["accuracy"]),
                "all_delta_correct": _ms(lambda r: r["all_757"]["delta_correct"]),
                "all_fixed": _ms(lambda r: r["all_757"]["fixed"]),
                "all_regressed": _ms(lambda r: r["all_757"]["regressed"]),
                "all_nll": _ms(lambda r: r["all_757"]["nll"]),
                "all_eq_group_acc": _ms(lambda r: r["all_757"]["equal_group_acc"]),
                "bg13_red_correct_of_48": _ms(lambda r: r["bg13_c2_a_gt_20"]["correct"]),
                "bg13_red_p_bad": _ms(lambda r: r["bg13_c2_a_gt_20"]["mean_p_bad"]),
                "bg13_nonred_correct_of_45": _ms(lambda r: r["bg13_c2_a_le_20"]["correct"]),
                "bg13_nonred_p_bad": _ms(lambda r: r["bg13_c2_a_le_20"]["mean_p_bad"]),
                "bg16_correct_of_51": _ms(lambda r: r["bg16_c1_n051"]["correct"]),
                "bg16_crop_errors": _ms(lambda r: r["bg16_c1_n051"]["crop_errors"]),
                "bg16_false_good": _ms(lambda r: r["bg16_c1_n051"]["false_good"]),
                "bg11_correct_of_104": _ms(lambda r: r["bg11_c4_n104"]["correct"]),
                "bg11_p_bad": _ms(lambda r: r["bg11_c4_n104"]["mean_p_bad"]),
                "defective_false_good_of_250": _ms(
                    lambda r: r["defective_all_c1_c3_c5_c7"]["false_good"]
                ),
                "defective_false_good_rate": _ms(
                    lambda r: r["defective_all_c1_c3_c5_c7"]["false_good"] / 250.0
                ),
                "bad_usta_correct_of_156": _ms(lambda r: r["bad_usta_c3_c7"]["correct"]),
                "bad_usta_false_good": _ms(lambda r: r["bad_usta_c3_c7"]["false_good"]),
                "bad_kumra_correct_of_94": _ms(lambda r: r["bad_kumra_c1_c5"]["correct"]),
                "bad_kumra_false_good": _ms(lambda r: r["bad_kumra_c1_c5"]["false_good"]),
                "good_usta_correct_of_212": _ms(lambda r: r["good_usta_c2_c6"]["correct"]),
                "good_kumra_correct_of_295": _ms(lambda r: r["good_kumra_c0_c4"]["correct"]),
                "unlicensed_correct_of_301": _ms(lambda r: r["unlicensed_c4_to_c7"]["correct"]),
                "all_license_flips": _ms(lambda r: r["all_757"]["license_flips"]),
                "all_crop_flips": _ms(lambda r: r["all_757"]["crop_flips"]),
            }

    summary = {
        "split_fingerprint": split_fp,
        "stratum_summary": {
            "train": {
                "total": len(train_stratum_rows),
                "valid": sum(1 for r in train_stratum_rows if r["color_valid"]),
                "invalid": sum(1 for r in train_stratum_rows if not r["color_valid"]),
                "by_class": dict(sorted(train_by_cls.items())),
                "by_wave": dict(sorted(train_by_wave.items())),
                "groups_with_a_gt_20": {
                    g: v for g, v in sorted(train_by_group.items()) if v["a_gt_20"] > 0
                },
            },
            "val": {
                "total": len(val_stratum_rows),
                "valid": sum(1 for r in val_stratum_rows if r["color_valid"]),
                "invalid": sum(1 for r in val_stratum_rows if not r["color_valid"]),
                "by_class": dict(sorted(val_by_cls.items())),
                "groups_with_a_gt_20": {
                    g: v for g, v in sorted(val_by_group.items()) if v["a_gt_20"] > 0
                },
            },
        },
        "training_only_angle_rule": angle_rule,
        "condition_controls": cond_controls,
        "montages": montage_files,
        "arm_3seed_aggregates": arm_agg,
        "per_run": per_run_out,
    }
    (OUT_DIR / "hue_probe_9models_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("=== ANGLE RULE & CONTROLS ===")
    print(json.dumps(angle_rule, indent=2))
    print(json.dumps(cond_controls, indent=2))
    print("\n=== 3-SEED ARM AGGREGATES ===")
    for arm in VERIFICATION_ARMS:
        print(f"\nArm: {arm}")
        for cname, angle, _ in cond_list:
            ag = arm_agg[arm][cname]
            print(
                f"  {cname:10s} ({angle!s:>6s}) | F1={ag['all_macro_f1']['mean']:.4f}±{ag['all_macro_f1']['sd']:.4f} "
                f"acc={ag['all_acc']['mean']:.4f} dCor={ag['all_delta_correct']['mean']:+6.2f} (+{ag['all_fixed']['mean']:.1f}/-{ag['all_regressed']['mean']:.1f}) "
                f"| bg13_red={ag['bg13_red_correct_of_48']['mean']:5.2f}/48 (Pbad={ag['bg13_red_p_bad']['mean']:.3f}) "
                f"bg13_nr={ag['bg13_nonred_correct_of_45']['mean']:5.2f}/45 "
                f"| bg16_ok={ag['bg16_correct_of_51']['mean']:4.1f}/51 (crpE={ag['bg16_crop_errors']['mean']:.1f}) "
                f"| bg11_ok={ag['bg11_correct_of_104']['mean']:5.1f}/104 "
                f"| def_FG={ag['defective_false_good_of_250']['mean']:4.1f}/250"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
