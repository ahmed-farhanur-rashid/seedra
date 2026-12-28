"""20-condition photometric diagnostics, temporal late-wave scoring, and behavioral background checks."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize

from seedra.data.native import NEUTRAL
from seedra.data.offline import load_index, read_sample
from seedra.data.splits import read_split
from seedra.evaluation.metrics import calibration, classification
from seedra.evaluation.report import predict_batch
from seedra.evaluation.suite import validation_path
from seedra.models.classifier import Classifier, probabilities
from seedra.models.registry import ENCODERS
from seedra.schema import ATTRS, VOCAB, confined, fingerprint, joint_id
from seedra.training import runs
from seedra.training.engine import initialize

from .models import MaskedStemWrapper, gradcam_bg_penalty
from .spec import (
    ANCHORS,
    TEMPORAL_ARMS,
    TEMPORAL_CONTRASTS,
    ArmSpec,
    build_config,
    get_arm,
)
from .trainer import validate_robustness_receipt
from .transforms import (
    apply_geometry,
    apply_protected_bg_swap,
    build_behavioral_swap_bank,
    build_donor_bank,
    dilate_binary_mask,
    fast_fg_moments,
    linear_to_srgb,
    srgb_to_linear,
)

CONDITIONS_20: tuple[tuple[str, dict[str, object]], ...] = (
    ("identity", {"kind": "identity"}),
    ("ev_m035", {"kind": "gain", "rgb": [2.0**-0.35] * 3}),
    ("ev_p035", {"kind": "gain", "rgb": [2.0**0.35] * 3}),
    ("ev_m070", {"kind": "gain", "rgb": [2.0**-0.70] * 3}),
    ("ev_p070", {"kind": "gain", "rgb": [2.0**0.70] * 3}),
    ("wb_warm10", {"kind": "gain", "rgb": [1.10, 1.00, 0.90]}),
    ("wb_cool10", {"kind": "gain", "rgb": [0.90, 1.00, 1.10]}),
    ("wb_warm20", {"kind": "gain", "rgb": [1.20, 1.00, 0.80]}),
    ("wb_cool20", {"kind": "gain", "rgb": [0.80, 1.00, 1.20]}),
    ("ev_m035_wb_cool15", {"kind": "gain", "rgb": [2.0**-0.35 * g for g in (0.85, 1.00, 1.15)]}),
    ("ev_p035_wb_warm15", {"kind": "gain", "rgb": [2.0**0.35 * g for g in (1.15, 1.00, 0.85)]}),
    ("sat_070", {"kind": "saturation", "factor": 0.70}),
    ("grayscale", {"kind": "saturation", "factor": 0.0}),
    ("equalized_fg_means", {"kind": "equalized_fg_means"}),
    ("blur_1modelpx", {"kind": "blur_1modelpx"}),
    ("jpeg_q75", {"kind": "jpeg_q75"}),
    ("bg_fill_64", {"kind": "bg_fill", "value": 64}),
    ("bg_fill_192", {"kind": "bg_fill", "value": 192}),
    ("sat_070_rgb_only", {"kind": "sat_070_rgb_only", "factor": 0.70}),
    ("sat_070_p_only", {"kind": "sat_070_p_only", "factor": 0.70}),
)

COHERENT_COLOUR_14: tuple[str, ...] = tuple(name for name, _ in CONDITIONS_20[:14])


def apply_diag_condition(
    seg_rgb: np.ndarray,
    fg_crop: np.ndarray,
    base_rec: dict[str, object],
    cond: dict[str, object],
) -> tuple[np.ndarray, dict[str, object], float]:
    """Apply one diagnostic perturbation to a segmented crop. Returns (img_u8, rec, clipped_frac)."""
    kind = str(cond["kind"])
    clean_rec = dict(
        base_rec,
        color_rel=[0.0, 0.0, 0.0, 0.0],
        color_valid=[bool(base_rec["color_valid"][0]), False],
    )
    if kind == "identity":
        return seg_rgb.copy(), clean_rec, 0.0

    if kind in ("bg_fill",):
        fill = int(cond["value"])
        out = np.full_like(seg_rgb, fill)
        out[fg_crop] = seg_rgb[fg_crop]
        return out, clean_rec, 0.0

    if kind == "jpeg_q75":
        buf = io.BytesIO()
        Image.fromarray(seg_rgb).save(buf, format="JPEG", quality=75)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = np.asarray(decoded.convert("RGB")).copy()
        re_rec = dict(clean_rec, **fast_fg_moments(out, fg_crop)) if fg_crop.any() else clean_rec
        return out, re_rec, 0.0

    if kind == "blur_1modelpx":
        if not fg_crop.any():
            return seg_rgb.copy(), clean_rec, 0.0
        h, w = seg_rgb.shape[:2]
        sigma = max(0.3, max(h, w) / 512.0)
        ksize = int(2 * round(3.0 * sigma) + 1)
        if ksize % 2 == 0:
            ksize += 1
        fg_f = fg_crop.astype(np.float32)
        num = cv2.GaussianBlur(seg_rgb.astype(np.float32) * fg_f[..., None], (ksize, ksize), sigma)
        den = cv2.GaussianBlur(fg_f, (ksize, ksize), sigma)[..., None]
        blurred = np.where(den > 1e-6, num / np.maximum(den, 1e-6), float(NEUTRAL))
        out = np.full_like(seg_rgb, NEUTRAL)
        out[fg_crop] = np.rint(np.clip(blurred[fg_crop], 0, 255)).astype(np.uint8)
        re_rec = dict(clean_rec, **fast_fg_moments(out, fg_crop))
        return out, re_rec, 0.0

    # Linear-light foreground transforms.
    if not fg_crop.any():
        return seg_rgb.copy(), clean_rec, 0.0

    base_sat_kind = "saturation" if kind in ("sat_070_rgb_only", "sat_070_p_only") else kind
    out = np.full_like(seg_rgb, NEUTRAL)
    lin = srgb_to_linear(seg_rgb[fg_crop])
    if base_sat_kind == "gain":
        gains = np.asarray(cond["rgb"], dtype=np.float64)[None, :]
        shifted = lin * gains
    elif base_sat_kind == "saturation":
        f = float(cond["factor"])
        lum = (lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64))[:, None]
        shifted = lum + f * (lin - lum)
    elif base_sat_kind == "equalized_fg_means":
        lum_mean = float((lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)).mean())
        ch_means = np.maximum(lin.mean(axis=0), 1e-6)
        gains = lum_mean / ch_means
        shifted = lin * gains[None, :]
    else:
        raise ValueError(f"unknown diagnostic condition kind: {kind}")

    clipped = float(np.mean((shifted < 0.0) | (shifted > 1.0)))
    out[fg_crop] = linear_to_srgb(shifted)
    re_rec = dict(clean_rec, **fast_fg_moments(out, fg_crop))

    if kind == "sat_070_rgb_only":
        return out, clean_rec, clipped
    if kind == "sat_070_p_only":
        return seg_rgb.copy(), re_rec, clipped
    return out, re_rec, clipped


def group_bootstrap_with_absent(
    y: np.ndarray,
    preds_left: np.ndarray,
    groups: list[str],
    *,
    preds_right: np.ndarray | None = None,
    n_classes: int = 8,
    seed: int = 42,
    reps: int = 1000,
    nll_pair: tuple[np.ndarray, np.ndarray] | None = None,
    brier_pair: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Official 1,000 whole-similarity-group bootstrap with absent-class replicate tracking."""
    g_map: dict[str, int] = {}
    g_idx = np.empty(len(y), dtype=np.int64)
    for i, g in enumerate(groups):
        if g not in g_map:
            g_map[g] = len(g_map)
        g_idx[i] = g_map[g]
    n_g = len(g_map)
    n_arms = 2 if preds_right is not None else 1
    cm_g = np.zeros((n_g, n_arms, n_classes, n_classes), dtype=np.int64)
    for i in range(len(y)):
        k = g_idx[i]
        cm_g[k, 0, y[i], preds_left[i]] += 1
        if preds_right is not None:
            cm_g[k, 1, y[i], preds_right[i]] += 1

    loss_g = None
    cnt_g = np.bincount(g_idx, minlength=n_g).astype(np.int64)
    if nll_pair is not None and brier_pair is not None and preds_right is not None:
        loss_g = np.zeros((n_g, 4), dtype=np.float64)
        np.add.at(loss_g[:, 0], g_idx, nll_pair[0])
        np.add.at(loss_g[:, 1], g_idx, nll_pair[1])
        np.add.at(loss_g[:, 2], g_idx, brier_pair[0])
        np.add.at(loss_g[:, 3], g_idx, brier_pair[1])

    def stats(cm, ls=None, cnt=None):
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        acc = tp.sum(-1) / cm.sum((-1, -2))
        denom = cm.sum(-1) + cm.sum(-2)
        f1 = (2.0 * tp / np.maximum(denom, 1)).mean(-1)
        support = cm[0].sum(-1)
        if preds_right is None:
            return np.array([acc[0], f1[0]]), support
        vals = [acc[1] - acc[0], f1[1] - f1[0]]
        if ls is not None and cnt is not None:
            tot = cnt.sum()
            vals.extend([(ls[1] - ls[0]) / tot, (ls[3] - ls[2]) / tot])
        return np.array(vals), support

    obs, _ = stats(cm_g.sum(0), loss_g.sum(0) if loss_g is not None else None, cnt_g)
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, len(obs)), dtype=np.float64)
    absent_any = 0
    absent_per_class = np.zeros(n_classes, dtype=np.int64)
    for r in range(reps):
        idx = rng.integers(n_g, size=n_g)
        ls_d = loss_g[idx].sum(0) if loss_g is not None else None
        draws[r], sup = stats(cm_g[idx].sum(0), ls_d, cnt_g[idx])
        zero_mask = sup == 0
        if zero_mask.any():
            absent_any += 1
            absent_per_class += zero_mask.astype(np.int64)
    ci = np.quantile(draws, [0.025, 0.975], axis=0)

    if preds_right is None:
        return {
            "accuracy": float(obs[0]),
            "accuracy_ci95": [float(ci[0, 0]), float(ci[1, 0])],
            "macro_f1": float(obs[1]),
            "macro_f1_ci95": [float(ci[0, 1]), float(ci[1, 1])],
            "resampling_groups": n_g,
            "replicates": reps,
            "absent_class_replicates": int(absent_any),
            "absent_class_replicates_per_class": absent_per_class.tolist(),
        }

    out = {
        "accuracy_delta": float(obs[0]),
        "accuracy_ci95": [float(ci[0, 0]), float(ci[1, 0])],
        "macro_f1_delta": float(obs[1]),
        "macro_f1_ci95": [float(ci[0, 1]), float(ci[1, 1])],
        "resampling_groups": n_g,
        "replicates": reps,
        "absent_class_replicates": int(absent_any),
        "absent_class_replicates_per_class": absent_per_class.tolist(),
    }
    if loss_g is not None:
        out["nll_delta"] = float(obs[2])
        out["nll_ci95"] = [float(ci[0, 2]), float(ci[1, 2])]
        out["brier_delta"] = float(obs[3])
        out["brier_ci95"] = [float(ci[0, 3]), float(ci[1, 3])]
    return out


def _load_val_505(root: Path) -> tuple[list[str], dict[str, str], dict[str, dict[str, object]]]:
    split_csv = confined(root, "data/splits/classification_v2/split.csv")
    val_ids: list[str] = []
    group_of: dict[str, str] = {}
    with split_csv.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "val":
                val_ids.append(r["sample_id"])
                group_of[r["sample_id"]] = r["group"]
    val_ids.sort()
    val_set = set(val_ids)
    rows: dict[str, dict[str, object]] = {}
    with confined(root, "data/manifests/primary_v1/manifest.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["sample_id"] in val_set:
                rows[r["sample_id"]] = r
    if len(val_ids) != 505 or len(rows) != 505:
        raise ValueError(f"expected 505 val samples, got {len(val_ids)} / {len(rows)}")
    return val_ids, group_of, rows


def _load_seg_sample(root: Path, sid: str, cache_version: str = "native_union_v1"):
    rec = json.loads(
        confined(root, f"data/preprocessed/records/{cache_version}/{sid}.json").read_text()
    )
    seg = np.asarray(
        Image.open(
            confined(root, f"data/preprocessed/segmented/{cache_version}/{sid}.png")
        ).convert("RGB")
    )
    box = rec["box"]
    mask_dir = confined(root, f"data/preprocessed/masks/{cache_version}/{sid}")
    fg_full = np.asarray(Image.open(mask_dir / "support.png")) > 0
    reg_full = Image.open(mask_dir / "regions.png")
    fg_crop = fg_full[box[1] : box[3], box[0] : box[2]]
    reg_crop = reg_full.crop(box)
    return seg, fg_crop, reg_crop, rec


def _score_model_on_val_conditions(
    root: Path,
    model_specs: dict[str, tuple[str, object, object]],
    val_ids: list[str],
    group_of: dict[str, str],
    rows: dict[str, dict[str, object]],
    conditions: list[tuple[str, dict[str, object]]],
    *,
    cached_ref_preds: dict[str, dict[str, dict[str, object]]] | None = None,
    batch_size: int = 4,
    identity_preds_in: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    y = np.array([joint_id([rows[s][a] for a in ATTRS], ATTRS) for s in val_ids], dtype=int)
    groups = [group_of[s] for s in val_ids]
    out_conds: dict[str, object] = {}
    identity_checks: dict[str, object] = {}
    identity_preds = dict(identity_preds_in or {})

    for cname, cond in conditions:
        t0 = time.monotonic()
        arm_out = {k: {"pred": [], "prob": []} for k in model_specs}
        clip_fracs = []
        with torch.inference_mode():
            for start in range(0, len(val_ids), batch_size):
                chunk = val_ids[start : start + batch_size]
                per_arm_items: dict[str, list[dict[str, object]]] = {k: [] for k in model_specs}
                for sid in chunk:
                    seg, fg_crop, reg_crop, rec = _load_seg_sample(root, sid)
                    p_img, p_rec, clip_v = apply_diag_condition(seg, fg_crop, rec, cond)
                    clip_fracs.append(clip_v)
                    pil_img = Image.fromarray(p_img)
                    for name, (_, _, cfg) in model_specs.items():
                        it = apply_geometry(
                            pil_img, reg_crop, p_rec, cfg, train=False, force_disable_rel=True
                        )
                        per_arm_items[name].append(it)
                for name, (_, model, cfg) in model_specs.items():
                    items = per_arm_items[name]
                    x = torch.stack([it["image"] for it in items])
                    batch = None
                    if cfg.model.variant != "A0":
                        batch = {
                            k: torch.stack([it[k] for it in items])
                            for k in (
                                "content",
                                "boundary",
                                "interior",
                                "support",
                                "color_abs",
                                "color_rel",
                                "color_valid",
                            )
                        }
                        batch["mask_valid"] = torch.tensor(
                            [it["mask_valid"] for it in items], dtype=torch.bool
                        )
                    preds = predict_batch(model, x, cfg, batch)
                    for pr in preds:
                        arm_out[name]["pred"].append(pr["prediction"])
                        arm_out[name]["prob"].append(pr["probability"])

        entry: dict[str, object] = {
            "spec": cond,
            "denominators": len(val_ids),
            "mean_fg_clipped_fraction": float(np.mean(clip_fracs)),
            "max_fg_clipped_fraction": float(np.max(clip_fracs)),
            "seconds": round(time.monotonic() - t0, 2),
            "arms": {},
        }
        losses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for name in model_specs:
            pred = np.asarray(arm_out[name]["pred"], dtype=int)
            prob = np.asarray(arm_out[name]["prob"], dtype=np.float64)
            cls_m = classification(y.tolist(), pred.tolist(), 8)
            cal_m = calibration(y, prob)
            p_true = prob[np.arange(len(y)), y]
            per_nll = -np.log(np.clip(p_true, 1e-15, 1.0))
            per_br = np.sum((np.eye(8)[y] - prob) ** 2, axis=1)
            losses[name] = (pred, per_nll, per_br)
            if cname == "identity":
                identity_preds[name] = pred
                if cached_ref_preds and name in cached_ref_preds:
                    cp = cached_ref_preds[name]
                    c_pred = np.array([cp[s]["prediction"] for s in val_ids])
                    c_prob = np.array([cp[s]["probability"] for s in val_ids])
                    c_nll = float(-np.log(np.clip(c_prob[np.arange(len(y)), y], 1e-15, 1.0)).mean())
                    c_br = float(np.sum((np.eye(8)[y] - c_prob) ** 2, axis=1).mean())
                    mm = int(np.sum(pred != c_pred))
                    identity_checks[name] = {
                        "prediction_mismatches": mm,
                        "nll_diff": abs(cal_m["nll"] - c_nll),
                        "brier_diff": abs(cal_m["brier"] - c_br),
                    }
                    if (
                        mm > 0
                        or abs(cal_m["nll"] - c_nll) > 1e-3
                        or abs(cal_m["brier"] - c_br) > 1e-3
                    ):
                        raise RuntimeError(
                            f"identity replay mismatch for {name}: {identity_checks[name]}"
                        )
            flips = int(np.sum(pred != identity_preds[name])) if name in identity_preds else 0
            attr_acc = {
                a: float(np.mean(((y >> shift) & 1) == ((pred >> shift) & 1)))
                for a, shift in zip(ATTRS, (2, 1, 0))
            }
            entry["arms"][name] = {
                "correct": int(np.sum(pred == y)),
                "total": len(y),
                "accuracy": cls_m["accuracy"],
                "macro_f1": cls_m["macro_f1_all"],
                "nll": cal_m["nll"],
                "brier": cal_m["brier"],
                "ece": cal_m["ece"],
                "flips_vs_identity": flips,
                "attr_accuracy": attr_acc,
            }
        names = list(model_specs)
        if len(names) == 2:
            a, b = names[0], names[1]
            entry[f"{b}_minus_{a}"] = group_bootstrap_with_absent(
                y,
                losses[a][0],
                groups,
                preds_right=losses[b][0],
                nll_pair=(losses[a][1], losses[b][1]),
                brier_pair=(losses[a][2], losses[b][2]),
            )
        out_conds[cname] = entry
    return {"conditions": out_conds, "identity_checks": identity_checks}


def run_diagnostics_20cond(root: Path) -> dict[str, object]:
    """Run/resume 20-condition diagnostic on original S0 and S1 (reusing verified probe 1-12 if matched)."""
    root = Path(root).resolve()
    out_path = confined(root, "outputs/robustness/diagnostics_20cond.json")
    if out_path.is_file():
        return json.loads(out_path.read_text())

    val_ids, group_of, rows = _load_val_505(root)
    loaded_models: dict[str, tuple[str, object, object]] = {}
    cached_preds: dict[str, dict[str, dict[str, object]]] = {}
    for label, role in (("A0", "S0"), ("A6", "S1")):
        spec = ANCHORS[role]
        _, meta, cfg = runs.get(root, spec["run_id"])
        initialize(cfg)
        model = Classifier(cfg, restore=True).to(cfg.training.device).eval()
        runs.load_checkpoint(root, meta, "best", model)
        loaded_models[label] = (spec["run_id"], model, cfg)
        cp = json.loads(confined(root, f"{spec['val_dir']}/predictions.json").read_text())
        cached_preds[label] = {r["sample_id"]: r for r in cp}

    prior_probe_path = confined(root, "no-upload/seedra-audit/photometry_probe.json")
    reused_conditions: dict[str, object] = {}
    identity_checks: dict[str, object] = {}
    reused_12 = False
    if prior_probe_path.is_file():
        prior = json.loads(prior_probe_path.read_text())
        id_ok = (
            prior.get("reads") == "val_505_only"
            and all(
                prior.get("identity_checks", {}).get(k, {}).get("prediction_mismatches") == 0
                for k in ("A0", "A6")
            )
            and round(prior["conditions"]["sat_070"]["arms"]["A0"]["accuracy"] * 505) == 477
            and round(prior["conditions"]["sat_070"]["arms"]["A6"]["accuracy"] * 505) == 381
        )
        if id_ok and all(name in prior["conditions"] for name, _ in CONDITIONS_20[:12]):
            # Always re-verify exact clean replay on identity against saved predictions!
            check_id = _score_model_on_val_conditions(
                root,
                loaded_models,
                val_ids,
                group_of,
                rows,
                [CONDITIONS_20[0]],
                cached_ref_preds=cached_preds,
            )
            identity_checks = check_id["identity_checks"]
            for name, _ in CONDITIONS_20[:12]:
                c = dict(prior["conditions"][name])
                c["reused_from"] = "no-upload/seedra-audit/photometry_probe.json"
                for a_key in ("A0", "A6"):
                    c["arms"][a_key]["correct"] = round(c["arms"][a_key]["accuracy"] * 505)
                    c["arms"][a_key]["total"] = 505
                reused_conditions[name] = c
            reused_12 = True

    remaining = list(CONDITIONS_20[12:]) if reused_12 else list(CONDITIONS_20)
    # Build identity prediction vectors for flip counts.
    id_preds = {
        name: np.array([cached_preds[name][s]["prediction"] for s in val_ids], dtype=int)
        for name in ("A0", "A6")
    }
    fresh = _score_model_on_val_conditions(
        root,
        loaded_models,
        val_ids,
        group_of,
        rows,
        remaining,
        cached_ref_preds=cached_preds if not reused_12 else None,
        identity_preds_in=id_preds,
    )
    if not reused_12:
        identity_checks = fresh["identity_checks"]
    merged = {**reused_conditions, **fresh["conditions"]}

    sat_a0 = merged["sat_070"]["arms"]["A0"]["correct"]
    sat_a6 = merged["sat_070"]["arms"]["A6"]["correct"]
    if sat_a0 != 477 or sat_a6 != 381:
        raise ValueError(f"sat_070 mismatch vs prior anchor (477/381): got {sat_a0}/{sat_a6}")

    result = {
        "schema": 1,
        "cohort": "original_val_505",
        "reused_first_12": reused_12,
        "anchors": {"A0": ANCHORS["S0"]["run_id"], "A6": ANCHORS["S1"]["run_id"]},
        "notes": {
            "mismatch_conditions": "sat_070_rgb_only and sat_070_p_only are deliberate mismatches for A6 (S1); A0 (S0) has no P.",
            "grayscale_note": "Grayscale does not isolate texture alone.",
            "equalized_note": "Equalizing linear foreground channel means may destroy real coating colour cues.",
        },
        "identity_checks": identity_checks,
        "sat_070_verified": {"A0": f"{sat_a0}/505", "A6": f"{sat_a6}/505"},
        "conditions": merged,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runs.put_json(out_path, result)
    return result


def run_coherent_colour_checks(root: Path, run_ids_by_role: dict[str, str]) -> dict[str, object]:
    """Run coherent colour conditions (1-14) on original-split S2 and S4."""
    root = Path(root).resolve()
    out_path = confined(root, "outputs/robustness/diagnostics_s2_s4_colour.json")
    if out_path.is_file():
        return json.loads(out_path.read_text())

    val_ids, group_of, rows = _load_val_505(root)
    loaded_models: dict[str, tuple[str, object, object]] = {}
    for role in ("S2", "S4"):
        rid = run_ids_by_role[role]
        _, meta, cfg = runs.get(root, rid)
        initialize(cfg)
        model = Classifier(cfg, restore=True).to(cfg.training.device).eval()
        runs.load_checkpoint(root, meta, "best", model)
        loaded_models[role] = (rid, model, cfg)

    conds = [(n, c) for n, c in CONDITIONS_20 if n in COHERENT_COLOUR_14]
    res = _score_model_on_val_conditions(root, loaded_models, val_ids, group_of, rows, conds)
    doc = {
        "schema": 1,
        "cohort": "original_val_505",
        "models": {k: v[0] for k, v in loaded_models.items()},
        **res,
    }
    loaded_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    runs.put_json(out_path, doc)
    return doc


def _load_temporal_model(root: Path, arm: ArmSpec):
    cfg = build_config(root, arm)
    ckpt_dir = confined(root, f"models/{cfg.model.name}/robustness_temporal/{arm.arm_id}")
    initialize(cfg)
    classifier = Classifier(cfg, restore=True).to(cfg.training.device).eval()
    wrapper = (
        MaskedStemWrapper(classifier, cfg, enable_adapter=arm.val_uses_adapter())
        .to(cfg.training.device)
        .eval()
    )
    if arm.val_uses_adapter():
        ck = torch.load(ckpt_dir / "best_full.pt", map_location="cpu", weights_only=True)
        wrapper.classifier.load_state_dict(ck["model"], strict=True)
        wrapper.mask_conv.load_state_dict(ck["mask_conv"], strict=True)
    else:
        ck = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
        wrapper.classifier.load_state_dict(ck["model"], strict=True)
    return wrapper, cfg, int(ck["epoch"])


def _score_temporal_partition(
    root: Path,
    wrapper: MaskedStemWrapper,
    cfg,
    arm: ArmSpec,
    rows: list[dict[str, object]],
    groups: dict[str, str],
    *,
    batch_size: int = 4,
) -> dict[str, object]:
    index = load_index(root, cfg)
    device = cfg.training.device
    use_adapter = arm.val_uses_adapter()
    use_math = arm.use_math_sdpa
    records: list[dict[str, object]] = []
    t0 = time.monotonic()

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            items = []
            for row in chunk:
                image, regions, record = read_sample(root, cfg, row, index)
                it = apply_geometry(
                    image, regions, record, cfg, train=False, force_disable_rel=True
                )
                it["sample_id"] = row["sample_id"]
                it["truth"] = joint_id([row[a] for a in ATTRS], ATTRS)
                it["fallback"] = str(record["reason"])
                items.append(it)
            x = torch.stack([it["image"] for it in items]).to(device)
            mask = torch.stack([it["support"] for it in items]).to(device) if use_adapter else None
            batch = None
            if cfg.model.variant != "A0":
                batch = {
                    k: torch.stack([it[k] for it in items])
                    for k in (
                        "content",
                        "boundary",
                        "interior",
                        "support",
                        "color_abs",
                        "color_rel",
                        "color_valid",
                    )
                }
                batch["mask_valid"] = torch.tensor(
                    [it["mask_valid"] for it in items], dtype=torch.bool
                )
            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
            ):
                out = wrapper(
                    x, batch, mask=mask, use_mask_adapter=use_adapter, use_math_sdpa=use_math
                )
            probs = probabilities(out, cfg.model.attributes)
            for i, it in enumerate(items):
                records.append(
                    {
                        "sample_id": it["sample_id"],
                        "truth": int(it["truth"]),
                        "prediction": int(probs["prediction"][i]),
                        "probability": probs["joint"][i].tolist(),
                        "derived_attributes": {a: int(v[i]) for a, v in probs["derived"].items()},
                        "heads": {a: v[i].tolist() for a, v in probs["heads"].items()},
                        "fallback": it["fallback"],
                    }
                )
    elapsed = time.monotonic() - t0
    y = np.array([r["truth"] for r in records], dtype=int)
    p = np.array([r["prediction"] for r in records], dtype=int)
    prob = np.array([r["probability"] for r in records], dtype=np.float64)
    g_list = [groups[r["sample_id"]] for r in records]
    cls_m = classification(y.tolist(), p.tolist(), 8)
    cal_m = calibration(y, prob)
    boot = group_bootstrap_with_absent(y, p, g_list)
    attr_acc = {
        a: float(np.mean(((y >> shift) & 1) == ((p >> shift) & 1)))
        for a, shift in zip(ATTRS, (2, 1, 0))
    }
    return {
        "records": records,
        "metrics": {
            "samples": len(records),
            "seconds": round(elapsed, 2),
            "joint": cls_m,
            "calibration": cal_m,
            "group_interval": boot,
            "attribute_accuracy": attr_acc,
            "fallbacks": sum(1 for r in records if r["fallback"]),
        },
    }


def evaluate_temporal_models(root: Path, temporal_split: dict[str, object]) -> dict[str, object]:
    """Freeze-check all 18 temporal arms, then evaluate all on temporal val (407) and late (1,563)."""
    root = Path(root).resolve()
    summary_path = confined(root, "outputs/robustness/temporal_summary.json")
    if summary_path.is_file():
        return json.loads(summary_path.read_text())

    # Require ALL 18 completed before scoring late wave!
    for arm in TEMPORAL_ARMS:
        run_dir = confined(root, f"outputs/robustness/temporal/{arm.arm_id}")
        rec = validate_robustness_receipt(
            run_dir,
            expected_arm_id=arm.arm_id,
            expected_split_hash=str(temporal_split["fingerprint"]),
        )
        if rec.get("status") != "completed":
            raise ValueError(
                f"temporal arm {arm.arm_id} is not completed; refusing late-wave scoring"
            )

    cfg0 = build_config(root, TEMPORAL_ARMS[0])
    all_rows, _, _, _ = read_split(root, cfg0)
    row_by_id = {r["sample_id"]: r for r in all_rows}
    mapping = temporal_split["mapping"]
    groups = temporal_split["groups"]
    val_rows = [row_by_id[s] for s in sorted(s for s, p in mapping.items() if p == "val")]
    late_rows = [row_by_id[s] for s in sorted(s for s, p in mapping.items() if p == "late")]

    arm_summaries: dict[str, object] = {}
    late_preds: dict[str, dict[str, dict[str, object]]] = {}

    for arm in TEMPORAL_ARMS:
        run_dir = confined(root, f"outputs/robustness/temporal/{arm.arm_id}")
        val_json = run_dir / "eval_val.json"
        late_json = run_dir / "eval_late.json"
        rec = json.loads((run_dir / "robustness_receipt.json").read_text())
        if val_json.is_file() and late_json.is_file():
            val_res = json.loads(val_json.read_text())
            late_res = json.loads(late_json.read_text())
        else:
            wrapper, cfg, best_ep = _load_temporal_model(root, arm)
            val_res = _score_temporal_partition(root, wrapper, cfg, arm, val_rows, groups)
            late_res = _score_temporal_partition(root, wrapper, cfg, arm, late_rows, groups)
            val_res["best_epoch"] = best_ep
            late_res["best_epoch"] = best_ep
            runs.put_json(val_json, val_res)
            runs.put_json(late_json, late_res)
            del wrapper
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        arm_summaries[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "best_epoch": rec["best_epoch"],
            "epochs_completed": rec["epochs_completed"],
            "best_sha256": rec["best_sha256"],
            "parameters": rec["parameters"],
            "adapter_parameters": rec["adapter_parameters"],
            "total_paired_samples": rec["total_paired_samples"],
            "total_extra_forward_samples": rec["total_extra_forward_samples"],
            "val": val_res["metrics"],
            "late": late_res["metrics"],
            "deploy_input": arm.deploy_input,
        }
        late_preds[arm.arm_id] = {r["sample_id"]: r for r in late_res["records"]}

    # Predeclared paired contrasts on late wave (1,563).
    late_ids = [r["sample_id"] for r in late_rows]
    y_late = np.array(
        [joint_id([row_by_id[s][a] for a in ATTRS], ATTRS) for s in late_ids], dtype=int
    )
    g_late = [groups[s] for s in late_ids]
    contrasts: dict[str, object] = {}
    for right_id, left_id in TEMPORAL_CONTRASTS:
        p_l = np.array([late_preds[left_id][s]["prediction"] for s in late_ids], dtype=int)
        p_r = np.array([late_preds[right_id][s]["prediction"] for s in late_ids], dtype=int)
        prob_l = np.array(
            [late_preds[left_id][s]["probability"] for s in late_ids], dtype=np.float64
        )
        prob_r = np.array(
            [late_preds[right_id][s]["probability"] for s in late_ids], dtype=np.float64
        )
        idx = np.arange(len(y_late))
        nll_l = -np.log(np.clip(prob_l[idx, y_late], 1e-15, 1.0))
        nll_r = -np.log(np.clip(prob_r[idx, y_late], 1e-15, 1.0))
        oh = np.eye(8)[y_late]
        br_l = np.sum((oh - prob_l) ** 2, axis=1)
        br_r = np.sum((oh - prob_r) ** 2, axis=1)
        contrasts[f"{right_id}-{left_id}"] = {
            "right": right_id,
            "left": left_id,
            "direction": f"{right_id} minus {left_id}",
            **group_bootstrap_with_absent(
                y_late,
                p_l,
                g_late,
                preds_right=p_r,
                nll_pair=(nll_l, nll_r),
                brier_pair=(br_l, br_r),
            ),
        }

    doc = {
        "schema": 1,
        "cohort": "temporal_development_stress_test",
        "temporal_split_fingerprint": temporal_split["fingerprint"],
        "totals": temporal_split["totals"],
        "class_counts": temporal_split["class_counts"],
        "arms": arm_summaries,
        "late_wave_contrasts": contrasts,
    }
    runs.put_json(summary_path, doc)
    return doc


def _js_divergence_np(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def _eval_behavioral_one_model(
    root: Path,
    wrapper: MaskedStemWrapper,
    cfg,
    arm: ArmSpec,
    target_rows: list[dict[str, object]],
    groups: dict[str, str],
    donor_bank: dict[str, object],
    swap_bank: dict[str, object],
    *,
    dilation_px: int = 4,
    cam_enabled: bool = True,
    audit_fg_preservation: bool = True,
    max_bg_only_dilation: int = 4,
) -> dict[str, object]:
    index = load_index(root, cfg)
    device = cfg.training.device
    use_adapter = arm.val_uses_adapter()
    use_math = arm.use_math_sdpa

    swaps_by_sid = swap_bank["swaps"]
    n_swaps = int(swap_bank["n_swaps"])
    max_fg_diff = 0.0
    eligible = 0
    excluded = 0
    clean_correct = 0
    neutral_correct = 0
    bg_only_correct = 0

    swap_flip_per_spec: list[float] = []
    swap_js_per_spec: list[float] = []
    swap_acc_per_spec: list[float] = []
    swap_attr_flip_per_spec: dict[str, list[float]] = {a: [] for a in ATTRS}
    neutral_flips = 0
    neutral_js_vals: list[float] = []
    bg_only_flips = 0
    bg_only_js_vals: list[float] = []

    cam_signed_bg: dict[str, list[float]] = {a: [] for a in ATTRS}
    cam_pos_bg: dict[str, list[float]] = {a: [] for a in ATTRS}
    cam_bg_area_vals: list[float] = []
    specimen_records: dict[str, dict[str, object]] = {}

    wrapper.eval()
    for row in target_rows:
        sid = str(row["sample_id"])
        gid = str(groups[sid])
        y_true = joint_id([row[a] for a in ATTRS], ATTRS)
        attr_targets = {a: torch.tensor([VOCAB[a].index(row[a])], device=device) for a in ATTRS}
        image, regions, record = read_sample(root, cfg, row, index)
        it = apply_geometry(image, regions, record, cfg, train=False, force_disable_rel=True)
        mask_valid = bool(it["mask_valid"]) and (it["support"] > 0).any().item()

        rgb_u8 = it["rgb_u8"]
        content_np = it["content"][0].numpy()
        support_np = it["support"][0].numpy()

        def _norm_rgb(arr_u8: np.ndarray) -> torch.Tensor:
            spec = ENCODERS[cfg.model.name]
            t = torch.from_numpy(arr_u8).permute(2, 0, 1).float() / 255.0
            return normalize(t, spec.mean, spec.std).unsqueeze(0).to(device)

        def _mk_batch(cur_it=it):
            if cfg.model.variant == "A0":
                return None
            return {
                k: cur_it[k].unsqueeze(0)
                for k in (
                    "content",
                    "boundary",
                    "interior",
                    "support",
                    "color_abs",
                    "color_rel",
                    "color_valid",
                )
            } | {"mask_valid": torch.tensor([bool(cur_it["mask_valid"])], dtype=torch.bool)}

        def _predict_single(
            arr_u8: np.ndarray,
            need_cam: bool = False,
            cur_it=it,
            cur_valid=mask_valid,
            cur_targets=attr_targets,
        ):
            x = _norm_rgb(arr_u8)
            m = cur_it["support"].unsqueeze(0).to(device) if use_adapter else None
            b = _mk_batch(cur_it)
            if need_cam and cur_valid:
                wrapper.zero_grad(set_to_none=True)
                with torch.autocast(
                    device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
                ):
                    out, feats = wrapper.forward_with_features(
                        x, b, mask=m, use_mask_adapter=use_adapter, use_math_sdpa=use_math
                    )
                _, n_el, tel = gradcam_bg_penalty(
                    out,
                    feats,
                    cur_targets,
                    cur_it["content"].unsqueeze(0),
                    cur_it["support"].unsqueeze(0),
                    torch.tensor([True]),
                    ATTRS,
                    dilation_px=dilation_px,
                    create_graph=False,
                    use_math_sdpa=use_math,
                )
                probs = probabilities(out, ATTRS)
                return (
                    int(probs["prediction"][0]),
                    probs["joint"][0].detach().cpu().numpy(),
                    (n_el, tel),
                )
            with torch.inference_mode():
                with torch.autocast(
                    device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
                ):
                    out = wrapper(
                        x, b, mask=m, use_mask_adapter=use_adapter, use_math_sdpa=use_math
                    )
                probs = probabilities(out, ATTRS)
            return int(probs["prediction"][0]), probs["joint"][0].detach().cpu().numpy(), None

        p_clean, prob_clean, cam_out = _predict_single(rgb_u8, need_cam=cam_enabled)
        clean_correct += int(p_clean == y_true)
        if cam_out is not None and cam_out[0] > 0:
            tel = cam_out[1]
            cam_bg_area_vals.append(float(tel["bg_area_frac"]))
            for a in ATTRS:
                cam_signed_bg[a].append(float(tel["per_head"][a]["signed_bg_frac"]))
                cam_pos_bg[a].append(float(tel["per_head"][a]["pos_bg_frac"]))

        if not mask_valid:
            excluded += 1
            specimen_records[sid] = {
                "truth": y_true,
                "clean_pred": p_clean,
                "clean_correct": p_clean == y_true,
                "eligible": False,
                "swap_flip_rate": None,
            }
            continue

        eligible += 1
        fg_bin = support_np > 0.0
        prot = dilate_binary_mask(fg_bin, dilation_px)
        # Build all 5 non-CAM views (neutral_fill, bg_only, swap_1..n_swaps) and batch forward once.
        neutral_u8 = np.full_like(rgb_u8, NEUTRAL)
        neutral_u8[fg_bin] = rgb_u8[fg_bin]

        prot_bg = dilate_binary_mask(fg_bin, max_bg_only_dilation)
        bg_only_u8 = rgb_u8.copy()
        bg_only_u8[prot_bg] = NEUTRAL

        swap_views: list[np.ndarray] = []
        for sw in swaps_by_sid[sid][:n_swaps]:
            sw_u8, info = apply_protected_bg_swap(
                rgb_u8,
                content_np,
                support_np,
                sid,
                gid,
                donor_bank,
                rng=None,
                dilation_px=dilation_px,
                fixed_swap=sw,
            )
            if audit_fg_preservation and info["applied"]:
                diff = float(
                    np.max(np.abs(sw_u8[prot].astype(np.float32) - rgb_u8[prot].astype(np.float32)))
                )
                max_fg_diff = max(max_fg_diff, diff)
            swap_views.append(sw_u8)

        all_views = [neutral_u8, bg_only_u8, *swap_views]
        x_batch = torch.cat([_norm_rgb(v) for v in all_views], dim=0)
        n_views = len(all_views)
        m_batch = (
            it["support"].unsqueeze(0).expand(n_views, -1, -1, -1).to(device)
            if use_adapter
            else None
        )
        b_single = _mk_batch(it)
        b_batch = (
            {
                k: v.expand(n_views, *([-1] * (v.ndim - 1))) if isinstance(v, torch.Tensor) else v
                for k, v in b_single.items()
            }
            if b_single is not None
            else None
        )
        with torch.inference_mode():
            with torch.autocast(
                device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
            ):
                out_v = wrapper(
                    x_batch,
                    b_batch,
                    mask=m_batch,
                    use_mask_adapter=use_adapter,
                    use_math_sdpa=use_math,
                )
            probs_v = probabilities(out_v, ATTRS)
        preds_v = probs_v["prediction"].detach().cpu().tolist()
        joint_v = probs_v["joint"].detach().cpu().numpy()

        p_neu, prob_neu = int(preds_v[0]), joint_v[0]
        neutral_correct += int(p_neu == y_true)
        neutral_flips += int(p_neu != p_clean)
        neutral_js_vals.append(_js_divergence_np(prob_clean, prob_neu))

        p_bgo, prob_bgo = int(preds_v[1]), joint_v[1]
        bg_only_correct += int(p_bgo == y_true)
        bg_only_flips += int(p_bgo != p_clean)
        bg_only_js_vals.append(_js_divergence_np(prob_clean, prob_bgo))

        # Shared 3 swaps — average per original specimen first!
        flips_s = []
        js_s = []
        acc_s = []
        attr_flips_s = {a: [] for a in ATTRS}
        for idx_s in range(len(swap_views)):
            p_sw, prob_sw = int(preds_v[2 + idx_s]), joint_v[2 + idx_s]
            flips_s.append(float(p_sw != p_clean))
            js_s.append(_js_divergence_np(prob_clean, prob_sw))
            acc_s.append(float(p_sw == y_true))
            for a, shift in zip(ATTRS, (2, 1, 0)):
                attr_flips_s[a].append(float(((p_sw >> shift) & 1) != ((p_clean >> shift) & 1)))

        swap_flip_per_spec.append(float(np.mean(flips_s)))
        swap_js_per_spec.append(float(np.mean(js_s)))
        swap_acc_per_spec.append(float(np.mean(acc_s)))
        for a in ATTRS:
            swap_attr_flip_per_spec[a].append(float(np.mean(attr_flips_s[a])))

        specimen_records[sid] = {
            "truth": y_true,
            "clean_pred": p_clean,
            "clean_correct": p_clean == y_true,
            "eligible": True,
            "swap_flip_rate": float(np.mean(flips_s)),
            "swap_acc": float(np.mean(acc_s)),
            "neutral_correct": p_neu == y_true,
            "bg_only_correct": p_bgo == y_true,
        }

    mean_bg_area = float(np.mean(cam_bg_area_vals)) if cam_bg_area_vals else 0.0
    cam_summary = {}
    for a in ATTRS:
        ms = float(np.mean(cam_signed_bg[a])) if cam_signed_bg[a] else 0.0
        mp = float(np.mean(cam_pos_bg[a])) if cam_pos_bg[a] else 0.0
        cam_summary[a] = {
            "signed_bg_mass_frac": ms,
            "pos_bg_mass_frac": mp,
            "bg_area_frac": mean_bg_area,
            "signed_bg_enrichment": (ms / mean_bg_area) if mean_bg_area > 0 else None,
            "pos_bg_enrichment": (mp / mean_bg_area) if mean_bg_area > 0 else None,
        }

    return {
        "arm_id": arm.arm_id,
        "total": len(target_rows),
        "eligible": eligible,
        "excluded_invalid_mask": excluded,
        "clean_accuracy": clean_correct / max(1, len(target_rows)),
        "neutral_fill_accuracy": neutral_correct / max(1, eligible),
        "neutral_fill_flip_rate": neutral_flips / max(1, eligible),
        "neutral_fill_mean_js": float(np.mean(neutral_js_vals)) if neutral_js_vals else 0.0,
        "bg_only_accuracy": bg_only_correct / max(1, eligible),
        "bg_only_flip_rate": bg_only_flips / max(1, eligible),
        "bg_only_mean_js": float(np.mean(bg_only_js_vals)) if bg_only_js_vals else 0.0,
        "swap_mean_flip_rate": float(np.mean(swap_flip_per_spec)) if swap_flip_per_spec else 0.0,
        "swap_mean_js": float(np.mean(swap_js_per_spec)) if swap_js_per_spec else 0.0,
        "swap_mean_accuracy": float(np.mean(swap_acc_per_spec)) if swap_acc_per_spec else 0.0,
        "swap_attr_flip_rate": {
            a: float(np.mean(v)) if v else 0.0 for a, v in swap_attr_flip_per_spec.items()
        },
        "max_abs_fg_diff_audit": max_fg_diff,
        "cam_dilation_px": dilation_px,
        "cam": cam_summary,
        "specimen_records": specimen_records,
    }


def _select_representatives(
    by_arm: dict[str, dict[str, object]], salt: str
) -> dict[str, list[dict[str, object]]]:
    """Fixed deterministic rule selecting anonymized representative wins and failures."""
    if "R7" not in by_arm or "R0" not in by_arm:
        return {"wins": [], "failures": []}
    r7 = by_arm["R7"]["specimen_records"]
    r0 = by_arm["R0"]["specimen_records"]
    wins = []
    fails = []
    for sid in sorted(r7):
        a7, a0 = r7[sid], r0.get(sid)
        if not a7["eligible"] or a0 is None or not a0["eligible"]:
            continue
        anon = fingerprint([salt, sid])[:12]
        if (
            a7["clean_correct"]
            and a7["swap_flip_rate"] == 0.0
            and (a0["swap_flip_rate"] or 0.0) > 0.0
        ):
            wins.append(
                {
                    "anon_id": anon,
                    "truth": a7["truth"],
                    "r7_clean_correct": True,
                    "r7_swap_flip": 0.0,
                    "r0_swap_flip": a0["swap_flip_rate"],
                }
            )
        if (not a7["clean_correct"]) or (a7["swap_flip_rate"] or 0.0) >= (2.0 / 3.0):
            fails.append(
                {
                    "anon_id": anon,
                    "truth": a7["truth"],
                    "r7_clean_correct": bool(a7["clean_correct"]),
                    "r7_swap_flip": a7["swap_flip_rate"],
                    "r0_swap_flip": a0["swap_flip_rate"],
                }
            )
    wins.sort(key=lambda r: (-r["r0_swap_flip"], r["anon_id"]))
    fails.sort(
        key=lambda r: (int(r["r7_clean_correct"]), -(r["r7_swap_flip"] or 0.0), r["anon_id"])
    )
    return {"wins": wins[:5], "failures": fails[:5]}


def evaluate_behavioral(
    root: Path,
    temporal_split: dict[str, object],
    orig_run_ids: dict[str, str],
) -> dict[str, object]:
    """Run shared 3-swap behavioral checks on late-wave (R0-R9, M0-M1) and original-val (R0/R2/R7)."""
    root = Path(root).resolve()
    out_path = confined(root, "outputs/robustness/behavioral_summary.json")
    if out_path.is_file():
        return json.loads(out_path.read_text())

    cfg0 = build_config(root, get_arm("R0"))
    all_rows, orig_mapping, _, orig_split_fp = read_split(root, cfg0)
    orig_split_doc = json.loads(
        confined(root, "data/splits/classification_v2/split.json").read_text()
    )
    orig_groups = orig_split_doc["groups"]
    row_by_id = {r["sample_id"]: r for r in all_rows}

    # --- Temporal late-wave behavioral suite (R0-R9, M0-M1) ---
    t_fp = str(temporal_split["fingerprint"])
    t_map = temporal_split["mapping"]
    t_groups = temporal_split["groups"]
    t_train_ids = sorted(s for s, p in t_map.items() if p == "train")
    t_late_ids = sorted(s for s, p in t_map.items() if p == "late")
    t_forbidden = {s for s, p in t_map.items() if p != "train"}
    t_bank = build_donor_bank(
        root,
        cfg0,
        t_train_ids,
        t_groups,
        t_fp,
        confined(root, f"outputs/robustness/donor_banks/{t_fp[:16]}"),
        forbidden_ids=t_forbidden,
        max_side=cfg0.data.size,
    )
    t_swap_bank = build_behavioral_swap_bank(
        confined(root, "outputs/robustness/behavioral_swaps_temporal_late.json"),
        t_fp,
        t_late_ids,
        t_groups,
        t_bank,
        n_swaps=3,
        seed=42,
    )
    t_late_rows = [row_by_id[s] for s in t_late_ids]
    late_results: dict[str, dict[str, object]] = {}
    for arm_id in ("M0", "M1", "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"):
        cache_p = confined(root, f"outputs/robustness/behavioral/temporal_late/{arm_id}.json")
        if cache_p.is_file():
            late_results[arm_id] = json.loads(cache_p.read_text())
        else:
            arm = get_arm(arm_id)
            wrapper, cfg, _ = _load_temporal_model(root, arm)
            res = _eval_behavioral_one_model(
                root, wrapper, cfg, arm, t_late_rows, t_groups, t_bank, t_swap_bank
            )
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            runs.put_json(cache_p, res)
            late_results[arm_id] = res
            del wrapper
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    late_reps = _select_representatives(late_results, salt=f"late-{t_fp[:8]}")
    late_summary = {
        arm_id: {k: v for k, v in res.items() if k != "specimen_records"}
        for arm_id, res in late_results.items()
    }

    # Dilation sensitivity (0, 4, 8) on deterministic 200-image late subset for R0/R2/R7.
    sens_ids = t_late_ids[:200] if len(t_late_ids) > 200 else t_late_ids
    sens_rows = [row_by_id[s] for s in sens_ids]
    dilation_sens: dict[str, dict[str, object]] = {}
    for arm_id in ("R0", "R2", "R7"):
        arm = get_arm(arm_id)
        wrapper = None
        cfg = None
        dilation_sens[arm_id] = {}
        for dpx in (0, 4, 8):
            cache_p = confined(
                root, f"outputs/robustness/behavioral/dilation_sens/{arm_id}_dil_{dpx}.json"
            )
            if cache_p.is_file():
                dilation_sens[arm_id][f"dil_{dpx}"] = json.loads(cache_p.read_text())
                continue
            if wrapper is None:
                wrapper, cfg, _ = _load_temporal_model(root, arm)
            r = _eval_behavioral_one_model(
                root,
                wrapper,
                cfg,
                arm,
                sens_rows,
                t_groups,
                t_bank,
                t_swap_bank,
                dilation_px=dpx,
                cam_enabled=True,
                audit_fg_preservation=False,
                max_bg_only_dilation=dpx,
            )
            r.pop("specimen_records", None)
            entry = {
                "swap_mean_flip_rate": r["swap_mean_flip_rate"],
                "bg_only_accuracy": r["bg_only_accuracy"],
                "cam": r["cam"],
            }
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            runs.put_json(cache_p, entry)
            dilation_sens[arm_id][f"dil_{dpx}"] = entry
        if wrapper is not None:
            del wrapper
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Original-val behavioral suite (R0, R2, R7) ---
    o_train_ids = sorted(s for s, p in orig_mapping.items() if p == "train")
    o_val_ids = sorted(s for s, p in orig_mapping.items() if p == "val")
    o_forbidden = {s for s, p in orig_mapping.items() if p != "train"}
    o_bank = build_donor_bank(
        root,
        cfg0,
        o_train_ids,
        orig_groups,
        orig_split_fp,
        confined(root, f"outputs/robustness/donor_banks/{orig_split_fp[:16]}"),
        forbidden_ids=o_forbidden,
        max_side=cfg0.data.size,
    )
    o_swap_bank = build_behavioral_swap_bank(
        confined(root, "outputs/robustness/behavioral_swaps_orig_val.json"),
        orig_split_fp,
        o_val_ids,
        orig_groups,
        o_bank,
        n_swaps=3,
        seed=42,
    )
    o_val_rows = [row_by_id[s] for s in o_val_ids]
    orig_results: dict[str, dict[str, object]] = {}
    for role in ("R0", "R2", "R7"):
        cache_p = confined(root, f"outputs/robustness/behavioral/orig_val/{role}.json")
        if cache_p.is_file():
            orig_results[role] = json.loads(cache_p.read_text())
        else:
            rid = orig_run_ids[role]
            arm = get_arm(f"orig_{role}")
            _, meta, cfg = runs.get(root, rid)
            initialize(cfg)
            clf = Classifier(cfg, restore=True).to(cfg.training.device).eval()
            runs.load_checkpoint(root, meta, "best", clf)
            wrapper = (
                MaskedStemWrapper(clf, cfg, enable_adapter=False).to(cfg.training.device).eval()
            )
            res = _eval_behavioral_one_model(
                root, wrapper, cfg, arm, o_val_rows, orig_groups, o_bank, o_swap_bank
            )
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            runs.put_json(cache_p, res)
            orig_results[role] = res
            del wrapper, clf
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    orig_reps = _select_representatives(orig_results, salt=f"orig-{orig_split_fp[:8]}")
    orig_summary = {
        role: {k: v for k, v in res.items() if k != "specimen_records"}
        for role, res in orig_results.items()
    }

    doc = {
        "schema": 1,
        "notes": {
            "m_arms": "M0/M1 retain fixed original SAM masks and foreground P descriptors; this measures classifier dependence with fixed masks, not SAM's response.",
            "cam_receptive_field": "ConvNeXt receptive fields span both seed and background; heatmaps alone cannot establish independence.",
            "test_perturbed": False,
        },
        "temporal_late_1563": {
            "arms": late_summary,
            "representatives": late_reps,
            "dilation_sensitivity_subset_n": len(sens_rows),
            "dilation_sensitivity": dilation_sens,
        },
        "original_val_505": {
            "arms": orig_summary,
            "representatives": orig_reps,
        },
    }
    runs.put_json(out_path, doc)
    return doc


def ensure_original_validations(root: Path, orig_run_ids: dict[str, str]) -> dict[str, str]:
    """Ensure every original-split role has a verified cached 505-sample validation evaluation."""
    paths: dict[str, str] = {}
    for role, rid in orig_run_ids.items():
        run_dir, meta, _ = runs.get(root, rid)
        paths[role] = validation_path(root, run_dir, meta, "best")
    return paths
