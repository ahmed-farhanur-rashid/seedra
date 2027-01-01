#!/usr/bin/env python3
"""Read-only development failure stratum & exploratory foreground hue sensitivity audit.

Strictly read-only with respect to src/, configs/, data/, models/, results/.
Never touches internal test images or external evaluation images.
Writes artifacts strictly under outputs/audits/verification/.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torchvision.transforms.functional import normalize

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/audits/verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
from seedra.training.campaign import compute_quality_errors
from seedra.training.engine import initialize


def _rotate_fg_lab_hue(
    rgb_u8: np.ndarray,
    fg_mask_hw: np.ndarray,
    angle_deg: float,
) -> tuple[np.ndarray, float, int]:
    """Rotate (a*, b*) in exact float64 CIE D65 Lab strictly inside fg_mask_hw, preserving L* and background."""
    fg = fg_mask_hw > 0.5
    if not fg.any():
        return rgb_u8.copy(), 0.0, 0

    rgb_fg = rgb_u8[fg].astype(np.float64) / 255.0
    lin = np.where(rgb_fg <= 0.04045, rgb_fg / 12.92, np.power((rgb_fg + 0.055) / 1.055, 2.4))
    m_rgb2xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    m_xyz2rgb = np.linalg.inv(m_rgb2xyz)
    wp = m_rgb2xyz @ np.ones(3, dtype=np.float64)
    xyz_n = (lin @ m_rgb2xyz.T) / wp
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(xyz_n > eps, np.cbrt(xyz_n), (kappa * xyz_n + 16.0) / 116.0)
    l_fg = 116.0 * f_xyz[:, 1] - 16.0
    a_fg = 500.0 * (f_xyz[:, 0] - f_xyz[:, 1])
    b_fg = 200.0 * (f_xyz[:, 1] - f_xyz[:, 2])

    if abs(angle_deg) > 1e-9:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        a_rot = c * a_fg - s * b_fg
        b_rot = s * a_fg + c * b_fg
    else:
        a_rot, b_rot = a_fg, b_fg

    fy = (l_fg + 16.0) / 116.0
    fx = fy + a_rot / 500.0
    fz = fy - b_rot / 200.0
    xr = np.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(l_fg > kappa * eps, ((l_fg + 16.0) / 116.0) ** 3, l_fg / kappa)
    zr = np.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa)
    lin_out = (np.stack([xr, yr, zr], axis=-1) * wp) @ m_xyz2rgb.T
    clipped = np.any((lin_out < -1e-6) | (lin_out > 1.0 + 1e-6), axis=-1)
    clip_frac = float(clipped.mean())

    lin_c = np.clip(lin_out, 0.0, 1.0)
    srgb_out = np.where(
        lin_c <= 0.0031308, 12.92 * lin_c, 1.055 * np.power(lin_c, 1.0 / 2.4) - 0.055
    )
    out_u8 = rgb_u8.copy()
    out_u8[fg] = np.rint(np.clip(srgb_out * 255.0, 0.0, 255.0)).astype(np.uint8)
    max_bg_diff = (
        int(np.max(np.abs(out_u8[~fg].astype(np.int16) - rgb_u8[~fg].astype(np.int16))))
        if (~fg).any()
        else 0
    )
    return out_u8, clip_frac, max_bg_diff


def _stratum_metrics(records: list[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"n": 0}
    y = np.asarray([r["truth"] for r in records], dtype=int)
    p = np.asarray([r["pred"] for r in records], dtype=int)
    prob = np.asarray([r["prob"] for r in records], dtype=np.float64)
    p_true = prob[np.arange(len(y)), y]
    p_pred = prob[np.arange(len(y)), p]
    nll = float(-np.mean(np.log(np.clip(p_true, 1e-15, 1.0))))
    qe = compute_quality_errors(y, p, ATTRS)
    lic_acc = float(np.mean(((y >> 2) & 1) == ((p >> 2) & 1)))
    crp_acc = float(np.mean(((y >> 1) & 1) == ((p >> 1) & 1)))
    qua_acc = float(np.mean((y & 1) == (p & 1)))
    ok = p == y
    return {
        "n": len(y),
        "correct": int(ok.sum()),
        "errors": int((~ok).sum()),
        "accuracy": round(float(ok.mean()), 6),
        "license_acc": round(lic_acc, 6),
        "crop_acc": round(crp_acc, 6),
        "quality_acc": round(qua_acc, 6),
        "false_good_bad_as_good": qe["false_good_bad_as_good"],
        "false_bad_good_as_bad": qe["false_bad_good_as_bad"],
        "mean_conf_all": round(float(p_pred.mean()), 4),
        "mean_conf_errors": round(float(p_pred[~ok].mean()), 4) if (~ok).any() else None,
        "nll": round(nll, 4),
    }


def main() -> int:
    rows, mapping, groups, dev_waves, index, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    rdir = record_dir(ROOT, "native_union_v1")

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    dev_ids = set(train_ids) | set(val_ids)
    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in dev_ids}

    # --- PART 1: Recompute Lab a* > 20 descriptive stratum strictly from dev-only native metadata ---
    train_color_rows = []
    val_color_rows = []
    train_by_cls = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    train_by_cls_wave = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    train_by_group = defaultdict(
        lambda: {"class": -1, "wave": "", "n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0}
    )
    val_by_cls = defaultdict(lambda: {"n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0})
    val_by_group = defaultdict(
        lambda: {"class": -1, "wave": "", "n": 0, "valid": 0, "invalid": 0, "a_gt_20": 0}
    )

    # Collect training Lab (a*, b*) hue angles strictly from training set BEFORE touching validation!
    train_c2_angles = []
    train_c3_red_angles = []

    for part, sids, target_list, b_cls, b_grp in [
        ("train", train_ids, train_color_rows, train_by_cls, train_by_group),
        ("val", val_ids, val_color_rows, val_by_cls, val_by_group),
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
            sat = float(col[3]) if valid else None
            a_gt_20 = bool(valid and a_s > 20.0)
            hue_deg = round(math.degrees(math.atan2(b_s, a_s)), 2) if valid else None

            if part == "train" and valid:
                if cid == 2 and not a_gt_20:
                    train_c2_angles.append(math.degrees(math.atan2(b_s, a_s)))
                if cid == 3 and a_gt_20:
                    train_c3_red_angles.append(math.degrees(math.atan2(b_s, a_s)))

            target_list.append(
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
                    "sat": round(sat, 4) if sat is not None else "",
                    "lab_hue_deg": hue_deg if hue_deg is not None else "",
                    "a_star_gt_20": a_gt_20,
                }
            )
            b_cls[f"c{cid}"]["n"] += 1
            b_cls[f"c{cid}"]["valid"] += int(valid)
            b_cls[f"c{cid}"]["invalid"] += int(not valid)
            b_cls[f"c{cid}"]["a_gt_20"] += int(a_gt_20)
            if part == "train":
                key_cw = f"c{cid}_{wv}"
                train_by_cls_wave[key_cw]["n"] += 1
                train_by_cls_wave[key_cw]["valid"] += int(valid)
                train_by_cls_wave[key_cw]["invalid"] += int(not valid)
                train_by_cls_wave[key_cw]["a_gt_20"] += int(a_gt_20)
            b_grp[gid]["class"] = cid
            b_grp[gid]["wave"] = wv
            b_grp[gid]["n"] += 1
            b_grp[gid]["valid"] += int(valid)
            b_grp[gid]["invalid"] += int(not valid)
            b_grp[gid]["a_gt_20"] += int(a_gt_20)

    # Save per-training-image & per-validation-image evidence CSVs
    for fname, data_rows in [
        ("train_color_stratum_3535.csv", train_color_rows),
        ("val_color_stratum_757.csv", val_color_rows),
    ]:
        with (OUT_DIR / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data_rows[0].keys()))
            w.writeheader()
            w.writerows(data_rows)

    # Pre-specify training-only hue shift (BEFORE looking at any validation result!)
    med_hue_train_c2 = float(np.median(train_c2_angles))
    med_hue_train_c3_agt20 = float(np.median(train_c3_red_angles))
    # Signed rotation from reddish train_c3 (a*>20) toward yellowish train_c2 (a*<=20)
    delta_hue_deg = round(med_hue_train_c2 - med_hue_train_c3_agt20, 2)

    # --- PART 2: Detailed Failure Stratum Reproduction (bg13_c2_n093 & c5 early/late) ---
    from seedra.training.campaign import campaign2_reference_bases

    c2_models, c2_results = campaign2_reference_bases(ROOT)
    val_col_by_sid = {r["sample_id"]: r for r in val_color_rows}
    stratum_report = {}
    for mk in ("seedra", "convnext_tiny", "maxvit_tiny_tf_224"):
        vm = json.loads((c2_results / mk / "val_metrics.json").read_text())
        recs = []
        for r in vm["records"]:
            sid = str(r["sample_id"])
            vc = val_col_by_sid[sid]
            recs.append(
                {
                    "sample_id": sid,
                    "truth": int(r["truth"]),
                    "pred": int(r["prediction"]),
                    "prob": r["probability"],
                    "group_id": vc["group_id"],
                    "wave": vc["wave"],
                    "a_star_gt_20": vc["a_star_gt_20"],
                }
            )
        bg13 = [r for r in recs if r["group_id"] == "bg13_c2_n093"]
        bg13_gt20 = [r for r in bg13 if r["a_star_gt_20"]]
        bg13_le20 = [r for r in bg13 if not r["a_star_gt_20"]]
        c2_other = [r for r in recs if r["truth"] == 2 and r["group_id"] != "bg13_c2_n093"]
        c5_early = [r for r in recs if r["truth"] == 5 and r["wave"] == "early"]
        c5_late = [r for r in recs if r["truth"] == 5 and r["wave"] == "late"]
        stratum_report[mk] = {
            "all_val_757": _stratum_metrics(recs),
            "bg13_c2_n093_all": _stratum_metrics(bg13),
            "bg13_c2_n093_a_gt_20": _stratum_metrics(bg13_gt20),
            "bg13_c2_n093_a_le_20": _stratum_metrics(bg13_le20),
            "c2_other_group_early": _stratum_metrics(c2_other),
            "c5_early_wave": _stratum_metrics(c5_early),
            "c5_late_wave": _stratum_metrics(c5_late),
        }

    # --- PART 3: Exploratory Paired Foreground-Only Hue Sensitivity Check (Validation-Only) ---
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    conditions = [
        ("identity", None),
        ("mask_lab_roundtrip_0deg", 0.0),
        ("fg_hue_plus_dtheta", delta_hue_deg),
        ("fg_hue_minus_dtheta", -delta_hue_deg),
    ]

    # Pre-build exact deterministic 224px validation images & masks once (all 3 models use identical ImageNet bicubic norm!)
    val_items = []
    for sid in val_ids:
        r = row_by_id[sid]
        img, fg_u8, rec = read_native_view_and_fg(ROOT, "native_union_v1", r, index, "cropped")
        mask_valid = bool(rec["color_valid"][0]) and not bool(rec["reason"])
        rgb_u8, cnt_np = deterministic_letterbox_rgb(img, 224, "bicubic")
        _, sup_np, _ = project_aligned_planes(img, fg_u8, 224, "bicubic", angle_deg=0.0)
        val_items.append(
            {
                "sample_id": sid,
                "truth": joint_id([r[a] for a in ATTRS], ATTRS),
                "group_id": groups[sid],
                "wave": dev_waves[sid],
                "a_star_gt_20": val_col_by_sid[sid]["a_star_gt_20"],
                "mask_valid": mask_valid,
                "rgb_u8": rgb_u8,
                "cnt_np": cnt_np,
                "sup_np": sup_np,
            }
        )

    # Generate transformed images + verify controls once (paired across all models!)
    cond_images: dict[str, list[np.ndarray]] = {}
    cond_controls: dict[str, dict[str, object]] = {}
    for cname, angle in conditions:
        imgs_out = []
        clips = []
        max_bg_diffs = []
        invalid_skipped = 0
        for it in val_items:
            if angle is None or not it["mask_valid"]:
                imgs_out.append(it["rgb_u8"])
                clips.append(0.0)
                max_bg_diffs.append(0)
                if angle is not None and not it["mask_valid"]:
                    invalid_skipped += 1
            else:
                edited, cfrac, bg_diff = _rotate_fg_lab_hue(it["rgb_u8"], it["sup_np"], angle)
                imgs_out.append(edited)
                clips.append(cfrac)
                max_bg_diffs.append(bg_diff)
        cond_images[cname] = imgs_out
        cond_controls[cname] = {
            "angle_deg": angle,
            "mean_fg_clip_frac": round(float(np.mean(clips)), 6),
            "max_fg_clip_frac": round(float(np.max(clips)), 6),
            "max_bg_or_pad_pixel_diff": int(max(max_bg_diffs)),
            "invalid_masks_skipped": invalid_skipped,
        }

    hue_sensitivity: dict[str, object] = {
        "exploratory_note": (
            "Validation-only exploratory sensitivity check; hue shift selected strictly from "
            "training Lab chroma angles prior to evaluation. Zero training or tuning performed."
        ),
        "train_derived_hue_shift": {
            "train_c2_a_le_20_median_hue_deg": round(med_hue_train_c2, 2),
            "train_c3_a_gt_20_median_hue_deg": round(med_hue_train_c3_agt20, 2),
            "delta_hue_deg": delta_hue_deg,
            "plus_direction_note": f"+{delta_hue_deg} deg rotates reddish (a*>20) chroma toward train_c2 hue",
            "minus_direction_note": f"-{delta_hue_deg} deg rotates in equal opposite chroma direction",
        },
        "condition_controls": cond_controls,
        "models": {},
    }

    for mk in ("seedra", "convnext_tiny", "maxvit_tiny_tf_224"):
        spec = get_model_spec(mk)
        enc = ALL_ENCODERS[spec.encoder_key]
        meta = json.loads((c2_results / mk / "metadata.json").read_text())
        cfg = Config.model_validate(meta["identity"]["config"])
        d_cfg = cfg.model_dump()
        d_cfg["training"]["device"] = dev
        cfg = Config.model_validate(d_cfg)
        initialize(cfg)
        ck = torch.load(
            c2_models / mk / "checkpoints/best.pt", map_location="cpu", weights_only=True
        )
        model = RgbModel(cfg, spec, allow_weights=False, restore=True).to(dev).eval()
        model.load_state_dict(ck["model"], strict=True)

        # Load saved val_metrics predictions to verify exact identity match
        vm = json.loads((c2_results / mk / "val_metrics.json").read_text())
        saved_pred = {str(r["sample_id"]): int(r["prediction"]) for r in vm["records"]}

        per_cond_preds: dict[str, list[int]] = {}
        per_cond_probs: dict[str, list[list[float]]] = {}
        for cname, _ in conditions:
            preds_c = []
            probs_c = []
            imgs = cond_images[cname]
            with torch.inference_mode():
                for i0 in range(0, len(val_items), 4):
                    xs = []
                    cs = []
                    for j in range(i0, min(i0 + 4, len(val_items))):
                        t = (
                            torch.from_numpy(np.array(imgs[j], copy=True)).permute(2, 0, 1).float()
                            / 255.0
                        )
                        xs.append(normalize(t, enc.mean, enc.std))
                        cs.append(torch.from_numpy(val_items[j]["cnt_np"]).unsqueeze(0))
                    xb = torch.stack(xs, dim=0).to(dev)
                    cb = torch.stack(cs, dim=0).to(dev)
                    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                        out = model(xb, cb)
                    pr = probabilities(out, ATTRS)
                    preds_c.extend(pr["prediction"].detach().cpu().tolist())
                    probs_c.extend(pr["joint"].detach().cpu().tolist())
            per_cond_preds[cname] = preds_c
            per_cond_probs[cname] = probs_c

        id_mismatches = sum(
            1
            for idx_i, it in enumerate(val_items)
            if per_cond_preds["identity"][idx_i] != saved_pred[it["sample_id"]]
        )
        assert id_mismatches == 0, f"identity mismatch on {mk}: {id_mismatches}"

        m_out: dict[str, object] = {
            "identity_prediction_mismatches_vs_saved": id_mismatches,
            "conditions": {},
        }
        id_preds = per_cond_preds["identity"]
        for cname, _ in conditions:
            cp = per_cond_preds[cname]
            cpr = per_cond_probs[cname]
            recs = [
                {
                    "truth": val_items[i]["truth"],
                    "pred": cp[i],
                    "prob": cpr[i],
                }
                for i in range(len(val_items))
            ]
            fixed = sum(
                1
                for i in range(len(val_items))
                if id_preds[i] != val_items[i]["truth"] and cp[i] == val_items[i]["truth"]
            )
            broken = sum(
                1
                for i in range(len(val_items))
                if id_preds[i] == val_items[i]["truth"] and cp[i] != val_items[i]["truth"]
            )

            # Slice effects: bg13 red (48), bg13 non-red (45), unlicensed (c4-c7), truly defective (c1,c3,c5,c7), per-class
            def _slice_delta(pred_fn, _id_preds=id_preds, _cp=cp):
                idxs = [i for i, it in enumerate(val_items) if pred_fn(it)]
                ok_id = sum(1 for i in idxs if _id_preds[i] == val_items[i]["truth"])
                ok_c = sum(1 for i in idxs if _cp[i] == val_items[i]["truth"])
                fx = sum(
                    1
                    for i in idxs
                    if _id_preds[i] != val_items[i]["truth"] and _cp[i] == val_items[i]["truth"]
                )
                bk = sum(
                    1
                    for i in idxs
                    if _id_preds[i] == val_items[i]["truth"] and _cp[i] != val_items[i]["truth"]
                )
                return {
                    "n": len(idxs),
                    "id_correct": ok_id,
                    "cond_correct": ok_c,
                    "fixed": fx,
                    "newly_broken": bk,
                    "net": fx - bk,
                }

            m_out["conditions"][cname] = {
                "overall": _stratum_metrics(recs),
                "fixed_vs_identity": fixed,
                "newly_broken_vs_identity": broken,
                "net_vs_identity": fixed - broken,
                "slices": {
                    "bg13_c2_a_gt_20": _slice_delta(
                        lambda it: it["group_id"] == "bg13_c2_n093" and it["a_star_gt_20"]
                    ),
                    "bg13_c2_a_le_20": _slice_delta(
                        lambda it: it["group_id"] == "bg13_c2_n093" and not it["a_star_gt_20"]
                    ),
                    "unlicensed_c4_to_c7": _slice_delta(lambda it: it["truth"] >= 4),
                    "defective_bad_c1_c3_c5_c7": _slice_delta(lambda it: (it["truth"] & 1) == 1),
                    "licensed_c0_to_c3": _slice_delta(lambda it: it["truth"] < 4),
                },
                "by_class": {
                    f"c{c}": _slice_delta(lambda it, cid=c: it["truth"] == cid) for c in range(8)
                },
            }
        hue_sensitivity["models"][mk] = m_out
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    report_doc = {
        "split_fingerprint": split_fp,
        "train_color_stratum_summary": {
            "total": len(train_color_rows),
            "valid_support": sum(1 for r in train_color_rows if r["color_valid"]),
            "invalid_support": sum(1 for r in train_color_rows if not r["color_valid"]),
            "by_class": dict(sorted(train_by_cls.items())),
            "by_class_wave": dict(sorted(train_by_cls_wave.items())),
            "groups_with_a_gt_20": {
                gid: info for gid, info in sorted(train_by_group.items()) if info["a_gt_20"] > 0
            },
        },
        "val_color_stratum_summary": {
            "total": len(val_color_rows),
            "valid_support": sum(1 for r in val_color_rows if r["color_valid"]),
            "invalid_support": sum(1 for r in val_color_rows if not r["color_valid"]),
            "by_class": dict(sorted(val_by_cls.items())),
            "groups_with_a_gt_20": {
                gid: info for gid, info in sorted(val_by_group.items()) if info["a_gt_20"] > 0
            },
        },
        "failure_strata_reproduction": stratum_report,
        "exploratory_hue_sensitivity": hue_sensitivity,
    }
    (OUT_DIR / "failure_and_hue_audit.json").write_text(
        json.dumps(report_doc, indent=2) + "\n", encoding="utf-8"
    )

    print("=== DEV Lab a* > 20 STRATUM ===")
    print("Train by class:", json.dumps(report_doc["train_color_stratum_summary"]["by_class"]))
    print(
        "Train groups a*>20:",
        json.dumps(report_doc["train_color_stratum_summary"]["groups_with_a_gt_20"]),
    )
    print(
        "Val groups a*>20:",
        json.dumps(report_doc["val_color_stratum_summary"]["groups_with_a_gt_20"]),
    )
    print("\n=== FAILURE STRATA REPRODUCTION (SEEDRA) ===")
    print(json.dumps(stratum_report["seedra"], indent=2))
    print("\n=== EXPLORATORY HUE SENSITIVITY ===")
    print("Train-derived shift:", json.dumps(hue_sensitivity["train_derived_hue_shift"]))
    print("Controls:", json.dumps(hue_sensitivity["condition_controls"], indent=2))
    for mk, mv in hue_sensitivity["models"].items():
        print(
            f"\nModel: {mk} (identity mismatches={mv['identity_prediction_mismatches_vs_saved']})"
        )
        for cname, cv in mv["conditions"].items():
            ov = cv["overall"]
            sl = cv["slices"]
            print(
                f"  {cname:24s} acc={ov['accuracy']:.4f} ({ov['correct']}/757, +{cv['fixed_vs_identity']}/-{cv['newly_broken_vs_identity']}, net={cv['net_vs_identity']:+d}) "
                f"| bg13_a>20={sl['bg13_c2_a_gt_20']['cond_correct']}/48 bg13_a<=20={sl['bg13_c2_a_le_20']['cond_correct']}/45 "
                f"| unlic net={sl['unlicensed_c4_to_c7']['net']:+d} | bad net={sl['defective_bad_c1_c3_c5_c7']['net']:+d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
