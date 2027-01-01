#!/usr/bin/env python3
"""Read-only post-training forensic audit for SEEDRA Campaign 2 (seedra_224_burst_70_15_15_v2).

Strictly read-only with respect to src/, configs/, data/, models/, results/.
Never accesses test images or external evaluation images.
Writes analysis JSON/CSV artifacts exclusively under outputs/audits/post_training/data/.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from torch.nn import functional as F
from torchvision.transforms.functional import normalize

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/audits/post_training/data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from seedra.config import Config
from seedra.data.augment import (
    PHOTOMETRIC_CONDITIONS,
    AugmentPolicy,
    apply_full_rgb_photometric,
    compute_joint_class_weights,
    deterministic_letterbox_rgb,
    make_rgb_loader,
    project_aligned_planes,
    read_native_view_and_fg,
)
from seedra.data.offline import record_dir
from seedra.data.split_burst import (
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    load_split_burst,
)
from seedra.evaluation.metrics import calibration
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.revised_seedra import (
    MODEL_KEYS,
    MODEL_SPECS,
    RgbModel,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    mask_supervision_loss,
)
from seedra.schema import ATTRS, VOCAB, file_hash, fingerprint, joint_id
from seedra.training.campaign import (
    CAMPAIGN_ID,
    compute_bad_usta_recall,
    compute_quality_errors,
)
from seedra.training.engine import initialize


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _extract_dev_dates(root: Path, dev_ids: set[str]) -> dict[str, dict[str, object]]:
    """Read development-only metadata from manifest.csv & split_burst cache without touching test."""
    mpath = root / "data/manifests/primary_v1/manifest.csv"
    out: dict[str, dict[str, object]] = {}
    with mpath.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sid = str(row["sample_id"])
            if sid not in dev_ids:
                continue
            dt = str(row.get("exif_datetime") or row.get("capture_datetime") or "")
            day = dt[:10].replace(":", "-") if len(dt) >= 10 else "unknown"
            rel = str(row.get("relative_path") or "")
            ext = Path(rel).suffix.lower() if rel else str(row.get("format") or "").lower()
            out[sid] = {
                "day": day,
                "width": int(row["width"]) if row.get("width") else None,
                "height": int(row["height"]) if row.get("height") else None,
                "format": str(row.get("format") or ext or "unknown"),
                "ext": ext or "unknown",
            }
    return out


def _risk_coverage_curve(y: np.ndarray, probs: np.ndarray) -> dict[str, object]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    err = (pred != y).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    conf_s = conf[order]
    err_s = err[order]
    n = len(y)
    # Match metrics.py exact tie-aware AURC
    covs = [0.0]
    risks = [0.0]
    aurc = 0.0
    prev_c = 0.0
    cum_err = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and conf_s[j] == conf_s[i]:
            cum_err += err_s[j]
            j += 1
        c = j / n
        r = cum_err / j
        aurc += (c - prev_c) * r
        covs.append(round(c, 6))
        risks.append(round(r, 6))
        prev_c = c
        i = j

    # Risk at standard operating coverage thresholds
    at_cov = {}
    for target in (1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.50):
        k = max(1, round(target * n))
        at_cov[f"{round(target * 100)}pct"] = {
            "n_retained": k,
            "risk": round(float(err_s[:k].mean()), 6),
            "accuracy": round(float(1.0 - err_s[:k].mean()), 6),
            "min_conf": round(float(conf_s[k - 1]), 6),
        }
    return {"aurc": float(aurc), "at_coverage": at_cov, "coverages": covs, "risks": risks}


def _recompute_model_metrics(y: np.ndarray, probs: np.ndarray) -> dict[str, object]:
    p = probs.argmax(axis=1)
    labels = list(range(8))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y, p, labels=labels).tolist()
    cal = calibration(y, probs)
    rc_curve = _risk_coverage_curve(y, probs)
    conf = probs.max(axis=1)
    p_true = probs[np.arange(len(y)), y]
    nll_per = -np.log(np.clip(p_true, 1e-15, 1.0))
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-15, 1.0)), axis=1)
    wrong = p != y

    per_attr = {}
    for bit, attr in enumerate(reversed(ATTRS)):
        yt = (y >> bit) & 1
        pt = (p >> bit) & 1
        ap, ar, af1, asup = precision_recall_fscore_support(
            yt, pt, labels=[0, 1], average=None, zero_division=0
        )
        per_attr[attr] = {
            "accuracy": float(np.mean(yt == pt)),
            "errors": int(np.sum(yt != pt)),
            "macro_f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
            "pos_precision": float(ap[1]),
            "pos_recall": float(ar[1]),
            "pos_f1": float(af1[1]),
            "neg_precision": float(ap[0]),
            "neg_recall": float(ar[0]),
            "neg_f1": float(af1[0]),
            "support": [int(asup[0]), int(asup[1])],
        }

    hc_errors = {}
    for thr in (0.80, 0.90, 0.95, 0.99):
        m = wrong & (conf >= thr)
        hc_errors[f"ge_{round(thr * 100)}"] = int(m.sum())

    return {
        "samples": len(y),
        "correct": int(np.sum(~wrong)),
        "incorrect": int(np.sum(wrong)),
        "accuracy": float(np.mean(~wrong)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, p, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "mcc": float(matthews_corrcoef(y, p)),
        "per_class": [
            {
                "id": c,
                "precision": float(pr[c]),
                "recall": float(rc[c]),
                "f1": float(f1[c]),
                "support": int(sup[c]),
                "correct": int(cm[c][c]),
                "errors": int(sup[c] - cm[c][c]),
            }
            for c in labels
        ],
        "per_attribute": per_attr,
        "confusion": cm,
        "quality_errors": compute_quality_errors(y, p, ATTRS),
        "bad_usta": compute_bad_usta_recall(y, p, ATTRS),
        "calibration": {
            "nll": float(cal["nll"]),
            "brier": float(cal["brier"]),
            "ece": float(cal["ece"]),
            "aurc": float(cal["aurc"]),
            "mean_entropy": float(ent.mean()),
            "mean_conf_all": float(conf.mean()),
            "mean_conf_correct": float(conf[~wrong].mean()) if (~wrong).any() else None,
            "mean_conf_wrong": float(conf[wrong].mean()) if wrong.any() else None,
            "median_conf_wrong": float(np.median(conf[wrong])) if wrong.any() else None,
            "nll_from_correct": float(nll_per[~wrong].sum() / len(y)),
            "nll_from_wrong": float(nll_per[wrong].sum() / len(y)),
            "mean_nll_on_wrong": float(nll_per[wrong].mean()) if wrong.any() else 0.0,
            "max_nll_single": float(nll_per.max()),
            "high_conf_errors": hc_errors,
            "bins": cal["bins"],
        },
        "risk_coverage": rc_curve["at_coverage"],
    }


def _paired_bootstraps_10k(
    y: np.ndarray,
    preds_left: np.ndarray,
    preds_right: np.ndarray,
    nll_left: np.ndarray,
    nll_right: np.ndarray,
    br_left: np.ndarray,
    br_right: np.ndarray,
    groups: list[str],
    *,
    reps: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    """Run BOTH 10,000-replicate class-stratified AND unstratified whole-group paired bootstraps."""
    gid_to_idx: dict[str, int] = {}
    cm_list: list[np.ndarray] = []
    nll_g: list[list[float]] = []
    br_g: list[list[float]] = []
    g_class: list[int] = []
    for i, g in enumerate(groups):
        if g not in gid_to_idx:
            gid_to_idx[g] = len(cm_list)
            cm_list.append(np.zeros((2, 8, 8), dtype=np.int64))
            nll_g.append([0.0, 0.0])
            br_g.append([0.0, 0.0])
            g_class.append(int(y[i]))
        gi = gid_to_idx[g]
        yi = int(y[i])
        cm_list[gi][0, yi, int(preds_left[i])] += 1
        cm_list[gi][1, yi, int(preds_right[i])] += 1
        nll_g[gi][0] += float(nll_left[i])
        nll_g[gi][1] += float(nll_right[i])
        br_g[gi][0] += float(br_left[i])
        br_g[gi][1] += float(br_right[i])

    tables = np.asarray(cm_list, dtype=np.int64)  # (G, 2, 8, 8)
    g_sizes = tables[:, 0].sum(axis=(1, 2))
    nll_arr = np.asarray(nll_g, dtype=np.float64)
    br_arr = np.asarray(br_g, dtype=np.float64)
    n_groups = len(tables)

    class_to_g: dict[int, np.ndarray] = {}
    for c in range(8):
        class_to_g[c] = np.asarray([gi for gi, gc in enumerate(g_class) if gc == c], dtype=np.int64)

    def _present_f1_and_acc(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        # cm: (2, 8, 8)
        sup = cm[0].sum(axis=1)  # true class counts (identical for both arms)
        present = sup > 0
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        acc = tp.sum(-1) / np.maximum(cm.sum((-1, -2)), 1)
        denom = cm.sum(-1) + cm.sum(-2)
        f1_per_c = np.divide(
            2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0
        )
        f1_present = f1_per_c[:, present].mean(-1)
        n_missing = int(8 - present.sum())
        return acc, f1_present, n_missing

    obs_acc, obs_f1, _ = _present_f1_and_acc(tables.sum(0))

    # 1. Class-stratified whole-group bootstrap (10,000 replicates)
    rng_s = np.random.default_rng(seed)
    s_acc = np.empty(reps, dtype=np.float64)
    s_f1 = np.empty(reps, dtype=np.float64)
    s_nll = np.empty(reps, dtype=np.float64)
    s_br = np.empty(reps, dtype=np.float64)
    for r in range(reps):
        sel = np.concatenate(
            [arr[rng_s.integers(0, len(arr), size=len(arr))] for arr in class_to_g.values()]
        )
        cm_d = tables[sel].sum(0)
        a_d, f_d, _ = _present_f1_and_acc(cm_d)
        s_acc[r] = a_d[1] - a_d[0]
        s_f1[r] = f_d[1] - f_d[0]
        tot = max(1, int(g_sizes[sel].sum()))
        s_nll[r] = (nll_arr[sel, 1].sum() - nll_arr[sel, 0].sum()) / tot
        s_br[r] = (br_arr[sel, 1].sum() - br_arr[sel, 0].sum()) / tot

    # 2. Unstratified whole-group bootstrap (10,000 replicates, present-class macro-F1 only!)
    rng_u = np.random.default_rng(seed + 1000)
    u_acc = np.empty(reps, dtype=np.float64)
    u_f1_present = np.empty(reps, dtype=np.float64)
    u_f1_all8_only: list[float] = []
    u_missing_reps = 0
    u_missing_class_counts = Counter()
    for r in range(reps):
        sel = rng_u.integers(0, n_groups, size=n_groups)
        cm_d = tables[sel].sum(0)
        sup = cm_d[0].sum(axis=1)
        a_d, f_d, n_miss = _present_f1_and_acc(cm_d)
        u_acc[r] = a_d[1] - a_d[0]
        u_f1_present[r] = f_d[1] - f_d[0]
        if n_miss > 0:
            u_missing_reps += 1
            for c in range(8):
                if sup[c] == 0:
                    u_missing_class_counts[f"c{c}"] += 1
        else:
            u_f1_all8_only.append(float(f_d[1] - f_d[0]))

    def _p_two_sided(arr: np.ndarray) -> float:
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        return float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "replicates": reps,
        "obs_acc_delta": float(obs_acc[1] - obs_acc[0]),
        "obs_macro_f1_delta": float(obs_f1[1] - obs_f1[0]),
        "obs_nll_delta": float(nll_right.mean() - nll_left.mean()),
        "obs_brier_delta": float(br_right.mean() - br_left.mean()),
        "class_stratified_whole_group": {
            "absent_class_replicates": 0,
            "acc_ci95": np.quantile(s_acc, [0.025, 0.975]).tolist(),
            "acc_prob_positive": float(np.mean(s_acc > 0.0)),
            "acc_p_two_sided": _p_two_sided(s_acc),
            "macro_f1_ci95": np.quantile(s_f1, [0.025, 0.975]).tolist(),
            "macro_f1_prob_positive": float(np.mean(s_f1 > 0.0)),
            "macro_f1_p_two_sided": _p_two_sided(s_f1),
            "nll_ci95": np.quantile(s_nll, [0.025, 0.975]).tolist(),
            "brier_ci95": np.quantile(s_br, [0.025, 0.975]).tolist(),
        },
        "unstratified_whole_group": {
            "replicates_with_missing_classes": u_missing_reps,
            "replicates_with_missing_classes_frac": round(u_missing_reps / reps, 4),
            "missing_counts_by_class": dict(sorted(u_missing_class_counts.items())),
            "replicates_with_all_8_classes": len(u_f1_all8_only),
            "acc_ci95": np.quantile(u_acc, [0.025, 0.975]).tolist(),
            "macro_f1_present_classes_ci95": np.quantile(u_f1_present, [0.025, 0.975]).tolist(),
            "macro_f1_complete_8class_replicates_ci95": (
                np.quantile(u_f1_all8_only, [0.025, 0.975]).tolist() if u_f1_all8_only else None
            ),
            "note": (
                "Unstratified whole-group draws frequently omit 2-group classes (c1,c2,c4,c7); "
                "absent classes are excluded from present-class macro-F1 rather than scored as 0."
            ),
        },
    }


def _seedra_mechanistic_audit(
    root: Path,
    val_rows: list[dict[str, object]],
    index: dict[str, object],
    groups: dict[str, str],
    dev_waves: dict[str, str],
) -> dict[str, object]:
    """Validation-only mechanistic dissection of SEEDRA best.pt (ep 6) & last.pt (ep 18)."""
    spec = get_model_spec("seedra")
    from seedra.training.campaign import campaign2_reference_bases

    c2_models, c2_results = campaign2_reference_bases(root)
    meta = json.loads((c2_results / "seedra/metadata.json").read_text())
    cfg = Config.model_validate(meta["identity"]["config"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_dump = cfg.model_dump()
    cfg_dump["training"]["device"] = dev
    cfg_dump["training"]["workers"] = 0
    cfg = Config.model_validate(cfg_dump)
    initialize(cfg)

    best_pt = c2_models / "seedra/checkpoints/best.pt"
    last_pt = c2_models / "seedra/checkpoints/last.pt"
    ck_best = torch.load(best_pt, map_location="cpu", weights_only=True)
    ck_last = torch.load(last_pt, map_location="cpu", weights_only=True)

    # 1. Verify exact optimizer parameter-group assignment from saved last.pt optimizer state!
    model = RgbModel(cfg, spec, allow_weights=False, restore=True).to(dev).eval()
    model.load_state_dict(ck_best["model"], strict=True)
    named_params = list(model.named_parameters())
    opt_state_groups = ck_last["optimizer"]["param_groups"]
    # Reconstruct exact parameter assignment via optimizer_for_rgb_model
    from seedra.models.revised_seedra import optimizer_for_rgb_model

    fresh_opt = optimizer_for_rgb_model(model, cfg)
    assert len(fresh_opt.param_groups) == len(opt_state_groups)
    id_to_grp = {}
    for g_idx, g in enumerate(fresh_opt.param_groups):
        for p in g["params"]:
            id_to_grp[id(p)] = {
                "group_idx": g_idx,
                "initial_lr": float(g["lr"]),
                "saved_lr_ep18": float(opt_state_groups[g_idx]["lr"]),
                "weight_decay": float(g["weight_decay"]),
            }
    new_module_assignments = {}
    for name, p in named_params:
        if any(
            tok in name
            for tok in ("base_heads", "residual_gate_logits", "photo_gate", "mask_head.lateral.0")
        ):
            new_module_assignments[name] = {
                "shape": list(p.shape),
                "numel": p.numel(),
                **id_to_grp[id(p)],
            }
    group_summary = [
        {
            "group_idx": idx,
            "initial_lr": float(fg["lr"]),
            "ep18_lr": float(sg["lr"]),
            "weight_decay": float(fg["weight_decay"]),
            "n_tensors": len(fg["params"]),
            "n_params": sum(p.numel() for p in fg["params"]),
        }
        for idx, (fg, sg) in enumerate(zip(fresh_opt.param_groups, opt_state_groups, strict=True))
    ]

    # 2. Validation-only inference on best.pt: base vs final vs correction-only vs photo-zeroed!
    val_ids = {str(r["sample_id"]) for r in val_rows}
    loader = make_rgb_loader(
        root,
        cfg,
        val_rows,
        "val",
        policy=AugmentPolicy(mixed_views=False),
        epoch_index=0,
        index=index,
        allowed_ids=val_ids,
    )

    per_sample_mech: dict[str, dict[str, object]] = {}
    y_all = []
    base_probs_all = []
    corr_probs_all = []
    final_probs_all = []
    nophoto_probs_all = []
    margin_stats = {a: {"base_abs": [], "gcorr_abs": [], "sign_agree": 0, "n": 0} for a in ATTRS}

    ro = model.readout
    assert ro is not None

    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(dev)
            c = b["content"].to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits, aux = model(x, c, return_aux=True)

            # Also compute exact no-photometry pass by zeroing photo_gate output via temporary hook
            def _zero_photo_hook(_mod, _inp, out):
                return torch.full_like(out, -1e4)  # sigmoid(-1e4) == exact 0.0

            h_zero = ro.photo_gate.register_forward_hook(_zero_photo_hook)
            try:
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    logits_np, _ = model(x, c, return_aux=True)
            finally:
                h_zero.remove()

            pr_final = probabilities(logits, ATTRS)
            pr_base = probabilities(aux["base_logits"], ATTRS)
            pr_corr = probabilities(aux["correction_logits"], ATTRS)
            pr_np = probabilities(logits_np, ATTRS)

            # Mask confidence & IoU vs cached SAM mask
            mp = aux["mask_probs"].detach().float()
            c_s0 = aux["content_s0"].detach().float()
            t_s0 = F.interpolate(
                b["eval_support"].to(device=dev, dtype=torch.float32),
                size=mp.shape[-2:],
                mode="area",
            )
            pg = aux["photo_gates"].detach().float().cpu().numpy()
            pv = aux["photo_valid"].detach().cpu().numpy()

            for a in ATTRS:
                bl = aux["base_logits"][a].float()
                cl = aux["correction_logits"][a].float()
                ga = aux["residual_gates"][a].float()
                bm = (bl[:, 1] - bl[:, 0]).cpu().numpy()
                gcm = (ga * (cl[:, 1] - cl[:, 0])).cpu().numpy()
                margin_stats[a]["base_abs"].extend(np.abs(bm).tolist())
                margin_stats[a]["gcorr_abs"].extend(np.abs(gcm).tolist())
                margin_stats[a]["sign_agree"] += int(np.sum((bm * gcm) > 0))
                margin_stats[a]["n"] += len(bm)

            for i in range(len(x)):
                sid = str(b["sample_id"][i])
                yt = int(b["joint"][i])
                y_all.append(yt)
                base_probs_all.append(pr_base["joint"][i].cpu().numpy())
                corr_probs_all.append(pr_corr["joint"][i].cpu().numpy())
                final_probs_all.append(pr_final["joint"][i].cpu().numpy())
                nophoto_probs_all.append(pr_np["joint"][i].cpu().numpy())

                cm_i = c_s0[i, 0] > 0.5
                mp_i = mp[i, 0]
                tp_i = t_s0[i, 0] >= 0.5
                pb_i = (mp_i >= 0.5) & cm_i
                tb_i = tp_i & cm_i
                inter = float((pb_i & tb_i).sum().item())
                union = float((pb_i | tb_i).sum().item())
                iou_i = inter / max(1.0, union)
                cm_sum = max(1.0, float(cm_i.sum().item()))
                unc_i = float(((mp_i > 0.2) & (mp_i < 0.8) & cm_i).sum().item()) / cm_sum
                mp_clamped = mp_i[cm_i].clamp(1e-6, 1.0 - 1e-6)
                ment_i = float(
                    (-(mp_clamped * mp_clamped.log() + (1 - mp_clamped) * (1 - mp_clamped).log()))
                    .mean()
                    .item()
                )
                fg_conf_i = float(mp_i[pb_i].mean().item()) if pb_i.any() else 0.0
                fg_cov_i = float(pb_i.sum().item()) / cm_sum

                per_sample_mech[sid] = {
                    "base_pred": int(pr_base["prediction"][i]),
                    "corr_pred": int(pr_corr["prediction"][i]),
                    "final_pred": int(pr_final["prediction"][i]),
                    "nophoto_pred": int(pr_np["prediction"][i]),
                    "photo_valid": bool(pv[i]),
                    "photo_gates": {a: round(float(pg[i, ai]), 6) for ai, a in enumerate(ATTRS)},
                    "mask_iou": round(iou_i, 6),
                    "mask_uncertain_frac": round(unc_i, 6),
                    "mask_mean_entropy": round(ment_i, 6),
                    "mask_fg_mean_prob": round(fg_conf_i, 6),
                    "mask_fg_coverage": round(fg_cov_i, 6),
                }

    y_arr = np.asarray(y_all, dtype=int)
    p_base_arr = np.asarray(base_probs_all, dtype=np.float64)
    p_corr_arr = np.asarray(corr_probs_all, dtype=np.float64)
    p_final_arr = np.asarray(final_probs_all, dtype=np.float64)
    p_np_arr = np.asarray(nophoto_probs_all, dtype=np.float64)

    pred_base = p_base_arr.argmax(axis=1)
    pred_final = p_final_arr.argmax(axis=1)
    pred_np = p_np_arr.argmax(axis=1)

    fixed_by_corr = int(np.sum((pred_base != y_arr) & (pred_final == y_arr)))
    broken_by_corr = int(np.sum((pred_base == y_arr) & (pred_final != y_arr)))
    fixed_by_photo = int(np.sum((pred_np != y_arr) & (pred_final == y_arr)))
    broken_by_photo = int(np.sum((pred_np == y_arr) & (pred_final != y_arr)))

    # Per-class base vs final vs no-photo
    pathway_by_class = []
    for c in range(8):
        mc = y_arr == c
        pathway_by_class.append(
            {
                "class": c,
                "support": int(mc.sum()),
                "base_correct": int(np.sum(pred_base[mc] == c)),
                "corr_only_correct": int(np.sum(p_corr_arr.argmax(1)[mc] == c)),
                "nophoto_correct": int(np.sum(pred_np[mc] == c)),
                "final_correct": int(np.sum(pred_final[mc] == c)),
                "delta_final_minus_base": int(
                    np.sum(pred_final[mc] == c) - np.sum(pred_base[mc] == c)
                ),
                "delta_final_minus_nophoto": int(
                    np.sum(pred_final[mc] == c) - np.sum(pred_np[mc] == c)
                ),
            }
        )

    # 3. Grayscale forensic test on SEEDRA best.pt (why did grayscale drop to 59.58%?)
    enc_spec = ALL_ENCODERS[spec.encoder_key]
    gray_cond = dict(PHOTOMETRIC_CONDITIONS)["grayscale"]
    gray_ok_final = gray_ok_base = gray_ok_nophoto = 0
    gray_pg_list = []
    gray_err_by_attr = Counter()
    gray_err_by_cls = Counter()
    for row in val_rows:
        y_true = joint_id([row[a] for a in ATTRS], ATTRS)
        img, fg_u8, _ = read_native_view_and_fg(root, "native_union_v1", row, index, "cropped")
        rgb_u8, cnt_np = deterministic_letterbox_rgb(img, 224, enc_spec.interpolation)
        _, sup_np, _ = project_aligned_planes(
            img, fg_u8, 224, enc_spec.interpolation, angle_deg=0.0
        )
        g_u8, _ = apply_full_rgb_photometric(rgb_u8, cnt_np, sup_np, gray_cond)
        t_g = torch.from_numpy(np.array(g_u8, copy=True)).permute(2, 0, 1).float() / 255.0
        x_g = normalize(t_g, enc_spec.mean, enc_spec.std).unsqueeze(0).to(dev)
        c_g = torch.from_numpy(cnt_np).unsqueeze(0).unsqueeze(0).to(dev)
        with torch.inference_mode():
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg, ag = model(x_g, c_g, return_aux=True)
            h_z = ro.photo_gate.register_forward_hook(lambda _m, _i, o: torch.full_like(o, -1e4))
            try:
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    lg_np, _ = model(x_g, c_g, return_aux=True)
            finally:
                h_z.remove()
        pf = int(probabilities(lg, ATTRS)["prediction"][0])
        pb = int(probabilities(ag["base_logits"], ATTRS)["prediction"][0])
        pnp = int(probabilities(lg_np, ATTRS)["prediction"][0])
        gray_ok_final += int(pf == y_true)
        gray_ok_base += int(pb == y_true)
        gray_ok_nophoto += int(pnp == y_true)
        gray_pg_list.append(ag["photo_gates"][0].detach().float().cpu().tolist())
        if pf != y_true:
            gray_err_by_cls[f"c{y_true}"] += 1
            for bit, a in enumerate(reversed(ATTRS)):
                if ((pf >> bit) & 1) != ((y_true >> bit) & 1):
                    gray_err_by_attr[a] += 1

    gray_pg_arr = np.asarray(gray_pg_list, dtype=np.float64)

    # 4. Also check last.pt (ep 18) base vs final on val + gradient norms at best.pt (ep 6) & last.pt (ep 18)!
    grad_norms: dict[str, object] = {}
    sample_batch = next(iter(loader))
    x_b = sample_batch["image"].to(dev)
    c_b = sample_batch["content"].to(dev)
    sup_b = sample_batch["eval_support"].to(dev)
    mv_b = sample_batch["eval_mask_valid"].to(dev)
    attr_b = {a: sample_batch["attributes"][a].to(dev) for a in ATTRS}

    def _measure_grads(
        ckpt_label: str, state_dict: dict[str, torch.Tensor], cam_ep: int
    ) -> dict[str, object]:
        m = RgbModel(cfg, spec, allow_weights=False, restore=True).to(dev).train()
        m.load_state_dict(state_dict, strict=True)

        def _grp_norms(_m=m) -> dict[str, float]:
            buckets = defaultdict(list)
            for name, p in _m.named_parameters():
                if p.grad is None:
                    continue
                if name.startswith(
                    ("encoder.stem", "encoder.stages.0", "encoder.stages.1", "encoder.stages.2")
                ):
                    buckets["encoder_stages_0_2"].append(p.grad.float().reshape(-1))
                elif name.startswith("encoder."):
                    buckets["encoder_stage3_norm"].append(p.grad.float().reshape(-1))
                elif name.startswith("readout.mask_head"):
                    buckets["readout_mask_head"].append(p.grad.float().reshape(-1))
                elif name.startswith("readout.base_heads"):
                    buckets["readout_base_heads"].append(p.grad.float().reshape(-1))
                elif name.startswith("readout.residual_gate_logits"):
                    buckets["readout_residual_gates"].append(p.grad.float().reshape(-1))
                elif name.startswith("readout.photo_gate"):
                    buckets["readout_photo_gate"].append(p.grad.float().reshape(-1))
                else:
                    buckets["readout_evidence_other"].append(p.grad.float().reshape(-1))
            return {k: round(float(torch.cat(v).norm().item()), 6) for k, v in buckets.items()}

        def _s02_vec(_m=m) -> torch.Tensor:
            parts = []
            for name, p in _m.named_parameters():
                if name.startswith(
                    ("encoder.stem", "encoder.stages.0", "encoder.stages.1", "encoder.stages.2")
                ):
                    parts.append(
                        p.grad.float().reshape(-1)
                        if p.grad is not None
                        else torch.zeros(p.numel(), device=dev)
                    )
            return torch.cat(parts)

        # Cls loss grads
        m.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out1, _ = m(x_b, c_b, return_aux=True)
        cls_l = sum(F.cross_entropy(out1[a].float(), attr_b[a]) for a in ATTRS) / 3.0
        cls_l.backward()
        gn_cls = _grp_norms()
        v_cls = _s02_vec().detach().clone()

        # 0.1 * Mask loss grads
        m.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            _, aux2 = m(x_b, c_b, return_aux=True)
        ml, _ = mask_supervision_loss(aux2["mask_logits"], sup_b, c_b, mv_b)
        (0.1 * ml).backward()
        gn_mask = _grp_norms()
        v_mask = _s02_vec().detach().clone()

        cos_s02 = float(
            F.cosine_similarity(v_cls.unsqueeze(0), v_mask.unsqueeze(0), eps=1e-12).item()
        )

        # CAM loss grads at cam_ep (cropped view lambda = 0.025 * decay)
        from seedra.training.campaign import view_cam_lambda

        lam_c = view_cam_lambda(cam_ep, "cropped", 30)
        m.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out3, aux3 = m(x_b, c_b, return_aux=True, use_math_sdpa=True)
        cam_per, _, _ = gradcam_bg_penalty_per_sample(
            out3,
            aux3["feats"],
            attr_b,
            c_b,
            sup_b,
            mv_b,
            ATTRS,
            cam_layout=aux3["cam_layout"],
            create_graph=True,
            use_math_sdpa=True,
        )
        (lam_c * cam_per.mean()).backward()
        gn_cam = _grp_norms()

        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
        return {
            "checkpoint": ckpt_label,
            "cls_loss": round(float(cls_l.item()), 6),
            "weighted_mask_loss_0p1": round(float((0.1 * ml).item()), 6),
            "weighted_cam_loss": round(float((lam_c * cam_per.mean()).item()), 6),
            "grad_norms_cls": gn_cls,
            "grad_norms_mask_0p1": gn_mask,
            "grad_norms_cam": gn_cam,
            "cosine_sim_cls_vs_mask_stages0_2": round(cos_s02, 6),
        }

    grad_norms["best_ep6"] = _measure_grads("best_ep6", ck_best["model"], 6)
    grad_norms["last_ep18"] = _measure_grads("last_ep18", ck_last["model"], 18)

    # 5. Invalid support exact-zero check on live best.pt
    with (
        torch.inference_mode(),
        torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")),
    ):
        _, aux_inv = model(
            x_b[:2],
            c_b[:2],
            return_aux=True,
            override_support_s0=torch.zeros(2, 1, 56, 56, device=dev),
        )
    invalid_check = {
        "photo_valid": aux_inv["photo_valid"].cpu().tolist(),
        "photo_gates_max_abs": float(aux_inv["photo_gates"].abs().max().item()),
        "token_valid_sum_per_sample": aux_inv["token_valid"].sum(dim=1).cpu().tolist(),
    }

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

    return {
        "optimizer_param_groups_ep18": group_summary,
        "new_module_param_assignments": new_module_assignments,
        "best_ep6_residual_gates": {
            a: round(
                float(
                    torch.sigmoid(
                        ck_best["model"][f"readout.residual_gate_logits.{a}"].float()
                    ).item()
                ),
                6,
            )
            for a in ATTRS
        },
        "last_ep18_residual_gates": {
            a: round(
                float(
                    torch.sigmoid(
                        ck_last["model"][f"readout.residual_gate_logits.{a}"].float()
                    ).item()
                ),
                6,
            )
            for a in ATTRS
        },
        "pathway_ablation_on_val_best_ep6": {
            "base_only": _recompute_model_metrics(y_arr, p_base_arr),
            "correction_only": _recompute_model_metrics(y_arr, p_corr_arr),
            "final_without_photometry_r0": _recompute_model_metrics(y_arr, p_np_arr),
            "final_full": _recompute_model_metrics(y_arr, p_final_arr),
            "flips_base_to_final": {
                "total_flips": int(np.sum(pred_base != pred_final)),
                "fixed_by_correction": fixed_by_corr,
                "broken_by_correction": broken_by_corr,
                "net_gain_from_correction": fixed_by_corr - broken_by_corr,
            },
            "flips_nophoto_to_final": {
                "total_flips": int(np.sum(pred_np != pred_final)),
                "fixed_by_photometry": fixed_by_photo,
                "broken_by_photometry": broken_by_photo,
                "net_gain_from_photometry": fixed_by_photo - broken_by_photo,
            },
            "margin_magnitudes": {
                a: {
                    "mean_abs_base_margin": round(float(np.mean(margin_stats[a]["base_abs"])), 4),
                    "mean_abs_gated_corr_margin": round(
                        float(np.mean(margin_stats[a]["gcorr_abs"])), 4
                    ),
                    "ratio_gcorr_to_base": round(
                        float(
                            np.mean(margin_stats[a]["gcorr_abs"])
                            / max(1e-9, np.mean(margin_stats[a]["base_abs"]))
                        ),
                        4,
                    ),
                    "sign_agreement_frac": round(
                        margin_stats[a]["sign_agree"] / margin_stats[a]["n"], 4
                    ),
                }
                for a in ATTRS
            },
            "by_class": pathway_by_class,
        },
        "grayscale_forensic_best_ep6": {
            "samples": len(val_rows),
            "final_correct": gray_ok_final,
            "final_acc": round(gray_ok_final / len(val_rows), 6),
            "base_only_correct": gray_ok_base,
            "base_only_acc": round(gray_ok_base / len(val_rows), 6),
            "nophoto_r0_correct": gray_ok_nophoto,
            "nophoto_r0_acc": round(gray_ok_nophoto / len(val_rows), 6),
            "photo_gates_mean_on_grayscale": {
                a: round(float(gray_pg_arr[:, i].mean()), 6) for i, a in enumerate(ATTRS)
            },
            "photo_gates_std_on_grayscale": {
                a: round(float(gray_pg_arr[:, i].std()), 6) for i, a in enumerate(ATTRS)
            },
            "grayscale_errors_by_attribute": dict(gray_err_by_attr),
            "grayscale_errors_by_class": dict(sorted(gray_err_by_cls.items())),
        },
        "gradient_norm_audit": grad_norms,
        "invalid_support_check": invalid_check,
        "per_sample_mechanistic": per_sample_mech,
    }


def _temperature_scale_val_only(logits_like_probs: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Descriptive in-sample validation-only log-prob temperature scaling (NEVER used for selection/test)."""
    from scipy.optimize import minimize_scalar

    log_p = np.log(np.clip(logits_like_probs, 1e-15, 1.0))

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = log_p / t
        scaled -= scaled.max(axis=1, keepdims=True)
        p = np.exp(scaled)
        p /= p.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))

    res = minimize_scalar(_nll, bounds=(-4.0, 4.0), method="bounded")
    t_opt = math.exp(float(res.x))
    scaled = log_p / t_opt
    scaled -= scaled.max(axis=1, keepdims=True)
    p_cal = np.exp(scaled)
    p_cal /= p_cal.sum(axis=1, keepdims=True)
    cal_after = calibration(y, p_cal)
    return {
        "scope": "in_sample_reused_validation_descriptive_only",
        "temperature": round(t_opt, 4),
        "nll_after": round(float(cal_after["nll"]), 6),
        "brier_after": round(float(cal_after["brier"]), 6),
        "ece_after": round(float(cal_after["ece"]), 6),
    }


def main() -> int:
    rows, mapping, groups, dev_waves, index, _manifest_sha, split_fp, audit = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    assert fingerprint(index) == NATIVE_INDEX_SHA256

    train_ids = {sid for sid, p in mapping.items() if p == "train"}
    val_ids = {sid for sid, p in mapping.items() if p == "val"}
    test_ids = {sid for sid, p in mapping.items() if p == "test"}
    assert len(train_ids) == 3535 and len(val_ids) == 757 and len(test_ids) == 758
    dev_ids = train_ids | val_ids

    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in dev_ids}
    train_rows = [row_by_id[s] for s in sorted(train_ids)]
    val_rows = [row_by_id[s] for s in sorted(val_ids)]
    dev_meta = _extract_dev_dates(ROOT, dev_ids)

    # Read native_union_v1 preprocessing records for val (and train metadata counts only)
    rdir = record_dir(ROOT, "native_union_v1")
    val_preproc: dict[str, dict[str, object]] = {}
    for s in sorted(val_ids):
        rec = json.loads((rdir / f"{s}.json").read_text())
        box = rec.get("box") or rec.get("crop_box") or [0, 0, 0, 0]
        # Read actual shape/fg stats from record
        geom = rec.get("geometry") or {}
        desc = rec.get("descriptors") or {}
        val_preproc[s] = {
            "reason": str(rec.get("reason") or ""),
            "method": str(rec.get("method") or ""),
            "color_valid": rec.get("color_valid"),
            "box": box,
            "native_size": rec.get("native_size") or rec.get("size"),
            "geometry": geom,
            "descriptors": desc,
        }

    # Exact training class weights
    train_w = compute_joint_class_weights(train_rows, ATTRS).tolist()
    train_class_counts = Counter(joint_id([r[a] for a in ATTRS], ATTRS) for r in train_rows)

    # --- SECTION 1 & 3: Reconstruct all 8 models & independently recompute metrics ---
    models_recon: dict[str, dict[str, object]] = {}
    recomputed_metrics: dict[str, dict[str, object]] = {}
    preds_by_key: dict[str, np.ndarray] = {}
    probs_by_key: dict[str, np.ndarray] = {}
    val_sids_sorted = sorted(val_ids)
    y_val = np.asarray(
        [joint_id([row_by_id[s][a] for a in ATTRS], ATTRS) for s in val_sids_sorted], dtype=int
    )
    g_val = [groups[s] for s in val_sids_sorted]
    w_val = [dev_waves[s] for s in val_sids_sorted]

    dynamics_all: dict[str, dict[str, object]] = {}

    from seedra.training.campaign import campaign2_reference_bases

    c2_models, c2_results = campaign2_reference_bases(ROOT)
    for spec in MODEL_SPECS:
        k = spec.key
        res_dir = c2_results / k
        mod_dir = c2_models / k
        meta = json.loads((res_dir / "metadata.json").read_text())
        st = json.loads((res_dir / "state.json").read_text())
        arts = json.loads((res_dir / "artifacts.json").read_text())
        hist = json.loads((res_dir / "history.json").read_text())
        vm = json.loads((res_dir / "val_metrics.json").read_text())
        hf_cfg = json.loads((mod_dir / "config.json").read_text())
        best_pt = mod_dir / "checkpoints/best.pt"
        ck_best = torch.load(best_pt, map_location="cpu", weights_only=True)
        best_sha = file_hash(best_pt)

        # Verify parameter counts directly from checkpoint state_dict
        total_params = sum(int(t.numel()) for t in ck_best["model"].values())

        # Verify best-checkpoint provenance consistency
        best_ep = int(st["best_epoch"])
        assert (
            best_ep == int(ck_best["epoch"]) == int(vm["best_epoch"]) == int(hf_cfg["best_epoch"])
        )
        assert best_sha == arts["best"] == vm["best_sha256"]
        hist_best = hist[best_ep - 1]
        hist_final = hist[-1]

        # Recompute metrics from val_predictions.csv
        csv_rows = {}
        with (res_dir / "val_predictions.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                csv_rows[str(r["sample_id"])] = r
        assert sorted(csv_rows) == val_sids_sorted
        probs_arr = np.asarray(
            [[float(csv_rows[s][f"prob_{c}"]) for c in range(8)] for s in val_sids_sorted],
            dtype=np.float64,
        )
        # Verify probabilities match val_metrics.json records & predictions
        vm_by_sid = {str(r["sample_id"]): r for r in vm["records"]}
        probs_vm = np.asarray(
            [vm_by_sid[s]["probability"] for s in val_sids_sorted], dtype=np.float64
        )
        max_prob_diff = float(np.abs(probs_arr - probs_vm).max())
        # Use full-precision probabilities from val_metrics.json for exact recomputation
        rec_m = _recompute_model_metrics(y_val, probs_vm)
        # Verify exact match with reported metrics & best_epoch history!
        assert abs(rec_m["accuracy"] - vm["metrics"]["joint"]["accuracy"]) < 1e-12
        assert abs(rec_m["macro_f1"] - vm["metrics"]["joint"]["macro_f1_all"]) < 1e-12
        assert (
            abs(rec_m["calibration"]["nll"] - vm["metrics"]["joint"]["calibration"]["nll"]) < 1e-9
        )
        assert abs(rec_m["accuracy"] - hist_best["val"]["accuracy"]) < 1e-6
        assert abs(rec_m["macro_f1"] - hist_best["val"]["macro_f1"]) < 1e-6
        assert abs(rec_m["calibration"]["nll"] - hist_best["val"]["nll"]) < 1e-4

        preds_by_key[k] = probs_vm.argmax(axis=1)
        probs_by_key[k] = probs_vm

        # Aggregate actual realized sampler audit across all epochs
        view_req = Counter()
        view_act = Counter()
        branch_tot = Counter()
        gate_samp = Counter()
        gate_eff = Counter()
        elig_tot = 0
        for h in hist:
            sa = h["train"].get("sampler_audit") or {}
            for vw, cnt in (sa.get("requested_view_counts") or {}).items():
                view_req[vw] += int(cnt)
            for vw, cnt in (sa.get("actual_view_counts") or {}).items():
                view_act[vw] += int(cnt)
            for br, cnt in (sa.get("branch_counts") or {}).items():
                branch_tot[br] += int(cnt)
            for gn, cnt in (sa.get("gates_sampled") or {}).items():
                gate_samp[gn] += int(cnt)
            for gn, cnt in (sa.get("gates_effective") or {}).items():
                gate_eff[gn] += int(cnt)
            elig_tot += int(sa.get("eligible_branch_total", 0))
        tot_tr_draws = sum(view_act.values())

        cfg_tr = meta["identity"]["config"]["training"]
        pol = meta["identity"]["training_policy"]
        pin = PINS[spec.encoder_key]
        enc = ALL_ENCODERS[spec.encoder_key]

        models_recon[k] = {
            "order": spec.order,
            "key": k,
            "display_name": spec.display_name,
            "encoder_key": spec.encoder_key,
            "timm_weights": enc.weights,
            "weights_revision": pin.revision,
            "weights_sha256": pin.sha256,
            "total_params": total_params,
            "trainable_params": total_params,
            "resolution": int(meta["identity"]["config"]["data"]["size"]),
            "backbone_lr": float(cfg_tr["backbone_lr"]),
            "head_lr": float(cfg_tr["lr"]),
            "weight_decay": float(cfg_tr["weight_decay"]),
            "warmup": float(cfg_tr["warmup"]),
            "lr_schedule": str(cfg_tr["schedule"]),
            "batch": int(cfg_tr["batch"]),
            "accumulation": int(cfg_tr["accumulation"]),
            "effective_batch": int(cfg_tr["batch"]) * int(cfg_tr["accumulation"]),
            "epochs_budget": int(cfg_tr["epochs"]),
            "patience": int(cfg_tr["patience"]),
            "cam_epochs": int(pol["cam_epochs"]),
            "view_cam_base": meta["identity"]["view_cam_base"],
            "mask_loss_coeff": 0.1 if spec.mask_loss else 0.0,
            "class_weights_enabled": bool(pol["class_weights"]),
            "best_epoch": best_ep,
            "final_epoch": len(hist),
            "stopped_by_patience": bool(st.get("stopped_by_patience")),
            "train_seconds": round(sum(float(h.get("seconds", 0.0)) for h in hist), 2),
            "peak_vram_gib": round(
                max((h["train"].get("peak_cuda_bytes") or 0) for h in hist) / 2**30, 3
            ),
            "best_pt_sha256": best_sha,
            "csv_vs_json_max_prob_diff": round(max_prob_diff, 8),
            "best_matches_history_not_final": {
                "best_ep_val_acc": round(float(hist_best["val"]["accuracy"]), 6),
                "best_ep_val_nll": round(float(hist_best["val"]["nll"]), 6),
                "final_ep_val_acc": round(float(hist_final["val"]["accuracy"]), 6),
                "final_ep_val_nll": round(float(hist_final["val"]["nll"]), 6),
                "reported_matches_best": True,
            },
            "realized_sampler_rates": {
                "total_train_draws": tot_tr_draws,
                "requested_views": {
                    vw: round(c / max(1, tot_tr_draws), 4) for vw, c in sorted(view_req.items())
                },
                "actual_views": {
                    vw: round(c / max(1, tot_tr_draws), 4) for vw, c in sorted(view_act.items())
                },
                "branches": {
                    br: round(c / max(1, tot_tr_draws), 4) for br, c in sorted(branch_tot.items())
                },
                "gates_sampled_on_eligible": {
                    g: round(c / max(1, elig_tot), 4) for g, c in sorted(gate_samp.items())
                },
                "gates_effective_on_eligible": {
                    g: round(c / max(1, elig_tot), 4) for g, c in sorted(gate_eff.items())
                },
            },
        }
        recomputed_metrics[k] = {
            **rec_m,
            "early_wave": _recompute_model_metrics(
                y_val[np.asarray(w_val) == "early"], probs_vm[np.asarray(w_val) == "early"]
            ),
            "late_wave": _recompute_model_metrics(
                y_val[np.asarray(w_val) == "late"], probs_vm[np.asarray(w_val) == "late"]
            ),
            "in_sample_temp_scaling_val_only": _temperature_scale_val_only(probs_vm, y_val),
        }

        # Section 5: Training dynamics summary per model
        ep_rows = []
        for h in hist:
            tr, va = h["train"], h["val"]
            ep_rows.append(
                {
                    "epoch": int(h["epoch"]),
                    "train_loss": float(tr["loss"]),
                    "train_cls_loss": float(tr["cls_loss"]),
                    "train_mask_loss": float(tr["mask_loss"]),
                    "train_cam_loss": float(tr["cam_loss"]),
                    "train_acc": float(tr["accuracy"]),
                    "train_f1": float(tr["macro_f1"]),
                    "val_acc": float(va["accuracy"]),
                    "val_f1": float(va["macro_f1"]),
                    "val_nll": float(va["nll"]),
                    "acc_gap": float(tr["accuracy"] - va["accuracy"]),
                    "f1_gap": float(tr["macro_f1"] - va["macro_f1"]),
                    "cam_decay": float(tr["cam_telemetry"]["decay"]),
                    "cam_signed_bg": float(tr["cam_telemetry"]["signed_bg_frac"]),
                    "mask_iou": va["mask_metrics"]["mean_iou"],
                    "lr_backbone": float(h["learning_rates"][0]),
                    "lr_head": float(h["learning_rates"][-1]),
                    "seedra_gates": tr.get("seedra_gates"),
                    "val_seedra_gates": va.get("seedra_gates"),
                }
            )
        post_ep4_accs = [r["val_acc"] for r in ep_rows if r["epoch"] >= 4]
        post_ep4_f1s = [r["val_f1"] for r in ep_rows if r["epoch"] >= 4]
        top5 = sorted(ep_rows, key=lambda r: (-r["val_f1"], -r["val_acc"]))[:5]
        dynamics_all[k] = {
            "best_epoch": best_ep,
            "final_epoch": len(ep_rows),
            "ep6_snapshot": next((r for r in ep_rows if r["epoch"] == 6), None),
            "best_snapshot": ep_rows[best_ep - 1],
            "final_snapshot": ep_rows[-1],
            "post_ep4_val_acc_std": round(float(np.std(post_ep4_accs)), 4)
            if post_ep4_accs
            else None,
            "post_ep4_val_f1_std": round(float(np.std(post_ep4_f1s)), 4) if post_ep4_f1s else None,
            "post_ep4_val_acc_range": (
                [round(min(post_ep4_accs), 4), round(max(post_ep4_accs), 4)]
                if post_ep4_accs
                else None
            ),
            "top5_epochs": [
                {
                    "epoch": r["epoch"],
                    "val_acc": round(r["val_acc"], 4),
                    "val_f1": round(r["val_f1"], 4),
                    "val_nll": round(r["val_nll"], 4),
                    "train_acc": round(r["train_acc"], 4),
                }
                for r in top5
            ],
            "epochs": ep_rows,
        }

    # --- SECTION 2: SEEDRA Mechanistic Dissection (Validation-only inference) ---
    print("Running SEEDRA mechanistic audit on validation (best.pt & last.pt)...", flush=True)
    seedra_mech = _seedra_mechanistic_audit(ROOT, val_rows, index, groups, dev_waves)
    per_sample_mech = seedra_mech.pop("per_sample_mechanistic")

    # --- SECTION 3: SEEDRA Error Breakdown & Complete Machine-Readable Error Inventory ---
    p_seedra = preds_by_key["seedra"]
    prob_seedra = probs_by_key["seedra"]
    attr_pattern_counts = Counter()
    pair_counts = Counter()
    inventory_rows = []
    all_8_wrong_ids = []
    consensus_counts = Counter()

    for idx_s, sid in enumerate(val_sids_sorted):
        yt = int(y_val[idx_s])
        ps = int(p_seedra[idx_s])
        wrong_models = [k for k in MODEL_KEYS if int(preds_by_key[k][idx_s]) != yt]
        n_wrong = len(wrong_models)
        consensus_counts[n_wrong] += 1
        if n_wrong == 8:
            all_8_wrong_ids.append(sid)

        lic_err = ((ps >> 2) & 1) != ((yt >> 2) & 1)
        crop_err = ((ps >> 1) & 1) != ((yt >> 1) & 1)
        qual_err = (ps & 1) != (yt & 1)
        err_attrs = [a for a, f in zip(ATTRS, (lic_err, crop_err, qual_err), strict=True) if f]
        if ps != yt:
            key_pat = "+".join(err_attrs) if len(err_attrs) == 1 else f"multi:{'+'.join(err_attrs)}"
            attr_pattern_counts[key_pat] += 1
            pair_counts[f"c{yt}->c{ps}"] += 1

        # Read crop box & fg area from cached native record + image
        pre = val_preproc[sid]
        dm = dev_meta.get(sid, {})
        mech = per_sample_mech[sid]
        img_c, fg_c, _ = read_native_view_and_fg(
            ROOT, "native_union_v1", row_by_id[sid], index, "cropped"
        )
        cw, ch = img_c.size
        fg_bin = fg_c > 0
        fg_px = int(fg_bin.sum())
        ys_fg, xs_fg = np.where(fg_bin)
        if len(ys_fg):
            fg_bbox_w = int(xs_fg.max() - xs_fg.min() + 1)
            fg_bbox_h = int(ys_fg.max() - ys_fg.min() + 1)
        else:
            fg_bbox_w = fg_bbox_h = 0

        inventory_rows.append(
            {
                "sample_id": sid,
                "truth": yt,
                "truth_label": "/".join(
                    [
                        VOCAB["license_status"][(yt >> 2) & 1],
                        VOCAB["crop_type"][(yt >> 1) & 1],
                        VOCAB["quality"][yt & 1],
                    ]
                ),
                "seedra_pred": ps,
                "seedra_correct": bool(ps == yt),
                "seedra_p_true": round(float(prob_seedra[idx_s, yt]), 6),
                "seedra_p_pred": round(float(prob_seedra[idx_s, ps]), 6),
                "seedra_entropy": round(
                    float(
                        -np.sum(
                            prob_seedra[idx_s] * np.log(np.clip(prob_seedra[idx_s], 1e-15, 1.0))
                        )
                    ),
                    6,
                ),
                "license_error": lic_err,
                "crop_error": crop_err,
                "quality_error": qual_err,
                "error_attrs": "+".join(err_attrs) if err_attrs else "none",
                "seedra_base_pred": mech["base_pred"],
                "seedra_base_correct": bool(mech["base_pred"] == yt),
                "seedra_nophoto_pred": mech["nophoto_pred"],
                "seedra_nophoto_correct": bool(mech["nophoto_pred"] == yt),
                "photo_gate_license": mech["photo_gates"]["license_status"],
                "photo_gate_crop": mech["photo_gates"]["crop_type"],
                "photo_gate_quality": mech["photo_gates"]["quality"],
                "mask_iou": mech["mask_iou"],
                "mask_uncertain_frac": mech["mask_uncertain_frac"],
                "mask_fg_mean_prob": mech["mask_fg_mean_prob"],
                "group_id": groups[sid],
                "wave": dev_waves[sid],
                "capture_day": dm.get("day", "unknown"),
                "orig_width": dm.get("width"),
                "orig_height": dm.get("height"),
                "orig_format": dm.get("format"),
                "orig_ext": dm.get("ext"),
                "crop_width": cw,
                "crop_height": ch,
                "fg_pixels_native": fg_px,
                "fg_frac_crop": round(fg_px / max(1, cw * ch), 6),
                "fg_bbox_w_native": fg_bbox_w,
                "fg_bbox_h_native": fg_bbox_h,
                "seg_fallback": bool(pre["reason"]),
                "seg_method": pre["method"],
                "n_models_wrong": n_wrong,
                "wrong_models": ",".join(wrong_models),
                **{f"pred_{mk}": int(preds_by_key[mk][idx_s]) for mk in MODEL_KEYS},
            }
        )

    seedra_errors_only = [r for r in inventory_rows if not r["seedra_correct"]]
    targets_needed = {}
    cur_c = int(np.sum(p_seedra == y_val))
    for pct in (90, 92, 93, 95):
        req = math.ceil((pct / 100.0) * len(y_val))
        targets_needed[f"{pct}pct"] = {
            "required_correct": req,
            "current_correct": cur_c,
            "additional_needed": max(0, req - cur_c),
            "exact_acc_at_req": round(req / len(y_val), 6),
        }

    seedra_error_summary = {
        "total_errors": len(seedra_errors_only),
        "license_only": attr_pattern_counts.get("license_status", 0),
        "crop_only": attr_pattern_counts.get("crop_type", 0),
        "quality_only": attr_pattern_counts.get("quality", 0),
        "multi_attribute": sum(v for k, v in attr_pattern_counts.items() if k.startswith("multi:")),
        "attribute_error_patterns": dict(attr_pattern_counts.most_common()),
        "top_confused_pairs": dict(pair_counts.most_common()),
        "errors_by_true_class": dict(Counter(f"c{r['truth']}" for r in seedra_errors_only)),
        "additional_correct_needed": targets_needed,
        "consensus_wrong_model_count_hist": {
            str(k): int(v) for k, v in sorted(consensus_counts.items())
        },
        "all_8_models_wrong_count": len(all_8_wrong_ids),
        "all_8_models_wrong_by_class": dict(
            Counter(f"c{r['truth']}" for r in inventory_rows if r["n_models_wrong"] == 8)
        ),
        "all_8_models_wrong_by_wave": dict(
            Counter(r["wave"] for r in inventory_rows if r["n_models_wrong"] == 8)
        ),
        "all_8_models_wrong_by_group": dict(
            Counter(r["group_id"] for r in inventory_rows if r["n_models_wrong"] == 8).most_common()
        ),
        "all_8_models_wrong_ids": all_8_wrong_ids,
    }

    # --- SECTION 4: Paired Comparisons with 10,000-Replicate Bootstraps ---
    print("Running 10,000-replicate paired whole-group bootstraps...", flush=True)
    idx_ar = np.arange(len(y_val))
    oh = np.eye(8)[y_val]
    nll_s = -np.log(np.clip(prob_seedra[idx_ar, y_val], 1e-15, 1.0))
    br_s = np.sum((oh - prob_seedra) ** 2, axis=1)

    paired_comparisons: dict[str, dict[str, object]] = {}
    for spec in MODEL_SPECS:
        if spec.key == "seedra":
            continue
        k = spec.key
        pk = preds_by_key[k]
        probk = probs_by_key[k]
        nll_k = -np.log(np.clip(probk[idx_ar, y_val], 1e-15, 1.0))
        br_k = np.sum((oh - probk) ** 2, axis=1)

        s_ok = p_seedra == y_val
        k_ok = pk == y_val
        both_ok = int(np.sum(s_ok & k_ok))
        both_bad = int(np.sum((~s_ok) & (~k_ok)))
        s_only = int(np.sum(s_ok & (~k_ok)))
        k_only = int(np.sum((~s_ok) & k_ok))

        per_attr_d = {}
        for a in ATTRS:
            per_attr_d[a] = round(
                recomputed_metrics["seedra"]["per_attribute"][a]["accuracy"]
                - recomputed_metrics[k]["per_attribute"][a]["accuracy"],
                6,
            )
        per_cls_d = []
        for c in range(8):
            mc = y_val == c
            sc = int(np.sum(p_seedra[mc] == c))
            kc = int(np.sum(pk[mc] == c))
            per_cls_d.append(
                {
                    "class": c,
                    "support": int(mc.sum()),
                    "seedra_correct": sc,
                    "baseline_correct": kc,
                    "delta_correct": sc - kc,
                    "delta_recall": round((sc - kc) / max(1, int(mc.sum())), 6),
                }
            )
        # Per-group wins/losses
        by_grp = []
        for gid in sorted(set(g_val)):
            mg = np.asarray([g == gid for g in g_val])
            sc_g = int(np.sum(s_ok[mg]))
            kc_g = int(np.sum(k_ok[mg]))
            if sc_g != kc_g:
                by_grp.append(
                    {
                        "group_id": gid,
                        "class": int(y_val[mg][0]),
                        "wave": w_val[int(np.where(mg)[0][0])],
                        "size": int(mg.sum()),
                        "seedra_correct": sc_g,
                        "baseline_correct": kc_g,
                        "delta": sc_g - kc_g,
                    }
                )
        by_grp.sort(key=lambda d: -abs(d["delta"]))

        boot10k = _paired_bootstraps_10k(
            y_val, pk, p_seedra, nll_k, nll_s, br_k, br_s, g_val, reps=10_000, seed=42
        )
        paired_comparisons[f"seedra_minus_{k}"] = {
            "baseline_key": k,
            "baseline_name": spec.display_name,
            "tier": "primary" if k == "convnext_tiny" else "exploratory",
            "both_correct": both_ok,
            "both_incorrect": both_bad,
            "seedra_correct_baseline_incorrect": s_only,
            "seedra_incorrect_baseline_correct": k_only,
            "delta_correct": s_only - k_only,
            "per_attribute_acc_delta": per_attr_d,
            "per_class_delta": per_cls_d,
            "top_group_deltas": by_grp[:10],
            "bootstrap_10k": boot10k,
        }

    # --- SECTION 6: Acquisition, Wave, Date, Group, Dimension, Format, FG-Area Breakdown ---
    # Training coverage by (class, wave) and (class, day)
    train_cls_wave = Counter()
    train_cls_day = Counter()
    for r in train_rows:
        sid = str(r["sample_id"])
        cid = joint_id([r[a] for a in ATTRS], ATTRS)
        train_cls_wave[(cid, dev_waves[sid])] += 1
        train_cls_day[(cid, dev_meta[sid]["day"])] += 1

    def _group_accuracy_table(key_fn) -> list[dict[str, object]]:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(inventory_rows):
            buckets[str(key_fn(row))].append(i)
        out_rows = []
        for bk, idxs in sorted(buckets.items()):
            idx_a = np.asarray(idxs)
            entry: dict[str, object] = {"bucket": bk, "n": len(idxs)}
            for mk in MODEL_KEYS:
                entry[f"{mk}_acc"] = round(
                    float(np.mean(preds_by_key[mk][idx_a] == y_val[idx_a])), 4
                )
            out_rows.append(entry)
        return out_rows

    # Quantile bins for fg_pixels_native and crop max side
    fg_vals = np.asarray([r["fg_pixels_native"] for r in inventory_rows], dtype=np.float64)
    fg_qs = np.quantile(fg_vals, [0.25, 0.50, 0.75]).tolist()
    crop_max = np.asarray(
        [max(r["crop_width"], r["crop_height"]) for r in inventory_rows], dtype=np.float64
    )
    crop_qs = np.quantile(crop_max, [0.25, 0.50, 0.75]).tolist()

    def _qbin(val: float, qs: list[float], prefix: str) -> str:
        if val <= qs[0]:
            return f"{prefix}_Q1(<={int(qs[0])})"
        if val <= qs[1]:
            return f"{prefix}_Q2({int(qs[0])}-{int(qs[1])})"
        if val <= qs[2]:
            return f"{prefix}_Q3({int(qs[1])}-{int(qs[2])})"
        return f"{prefix}_Q4(>{int(qs[2])})"

    # Detailed 32 burst-group breakdown
    burst_group_table = []
    by_gid = defaultdict(list)
    for i, r in enumerate(inventory_rows):
        by_gid[r["group_id"]].append(i)
    for gid, idxs in sorted(by_gid.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        idx_a = np.asarray(idxs)
        r0 = inventory_rows[idxs[0]]
        cid = int(r0["truth"])
        wv = r0["wave"]
        days = sorted({inventory_rows[i]["capture_day"] for i in idxs})
        tr_same_wave = train_cls_wave.get((cid, wv), 0)
        tr_same_day = sum(train_cls_day.get((cid, d), 0) for d in days)
        entry = {
            "group_id": gid,
            "class": cid,
            "class_label": r0["truth_label"],
            "wave": wv,
            "days": days,
            "n": len(idxs),
            "train_same_class_same_wave_n": tr_same_wave,
            "train_same_class_same_day_n": tr_same_day,
            "seedra_correct": int(np.sum(preds_by_key["seedra"][idx_a] == y_val[idx_a])),
            "seedra_errors": int(np.sum(preds_by_key["seedra"][idx_a] != y_val[idx_a])),
            "all8_wrong": int(sum(1 for i in idxs if inventory_rows[i]["n_models_wrong"] == 8)),
        }
        for mk in MODEL_KEYS:
            entry[f"{mk}_acc"] = round(float(np.mean(preds_by_key[mk][idx_a] == y_val[idx_a])), 4)
        burst_group_table.append(entry)

    # Full BG-swap and full 12-condition photometric diagnostic consolidation
    bg_diag_all = {
        k: json.loads((c2_results / k / "bg_swap_diagnostic.json").read_text()) for k in MODEL_KEYS
    }
    photo_diag_all = {
        k: json.loads((c2_results / k / "photometric_diagnostic.json").read_text())
        for k in MODEL_KEYS
    }

    acquisition_audit = {
        "by_wave": _group_accuracy_table(lambda r: r["wave"]),
        "by_capture_day": _group_accuracy_table(lambda r: r["capture_day"]),
        "by_joint_class": _group_accuracy_table(lambda r: f"c{r['truth']}_{r['truth_label']}"),
        "by_orig_format": _group_accuracy_table(lambda r: f"{r['orig_format']}|{r['orig_ext']}"),
        "by_orig_dims": _group_accuracy_table(lambda r: f"{r['orig_width']}x{r['orig_height']}"),
        "by_fg_area_quartile": _group_accuracy_table(
            lambda r: _qbin(r["fg_pixels_native"], fg_qs, "fg")
        ),
        "by_crop_maxside_quartile": _group_accuracy_table(
            lambda r: _qbin(max(r["crop_width"], r["crop_height"]), crop_qs, "crop")
        ),
        "by_seg_fallback": _group_accuracy_table(lambda r: f"fallback={r['seg_fallback']}"),
        "by_train_wave_seen": _group_accuracy_table(
            lambda r: (
                "train_has_class_wave"
                if train_cls_wave.get((r["truth"], r["wave"]), 0) > 0
                else "UNSEEN_class_wave_in_train"
            )
        ),
        "by_train_day_seen": _group_accuracy_table(
            lambda r: (
                "train_has_class_day"
                if train_cls_day.get((r["truth"], r["capture_day"]), 0) > 0
                else "UNSEEN_class_day_in_train"
            )
        ),
        "burst_groups_32": burst_group_table,
        "train_class_wave_counts": {
            f"c{c}_{w}": int(cnt) for (c, w), cnt in sorted(train_cls_wave.items())
        },
        "bg_swap_diagnostics": bg_diag_all,
        "photometric_diagnostics": photo_diag_all,
    }

    # --- Write all structured artifacts ---
    _write_json(
        OUT_DIR / "section1_reconstruction.json",
        {
            "campaign": CAMPAIGN_ID,
            "split_version": SPLIT_VERSION,
            "split_fingerprint": split_fp,
            "holdout_sha256": HOLDOUT_SHA256,
            "native_index_sha256": NATIVE_INDEX_SHA256,
            "split_counts": audit["samples"],
            "train_class_counts": {f"c{c}": int(train_class_counts[c]) for c in range(8)},
            "train_joint_class_weights": {f"c{c}": round(train_w[c], 6) for c in range(8)},
            "confirmatory_access_events": len(
                (ROOT / "outputs/confirmatory/access.jsonl").read_text().splitlines()
            ),
            "models": models_recon,
        },
    )
    _write_json(OUT_DIR / "section2_seedra_mechanistic.json", seedra_mech)
    _write_json(
        OUT_DIR / "section3_classification_metrics.json",
        {"models": recomputed_metrics, "seedra_error_summary": seedra_error_summary},
    )
    _write_json(OUT_DIR / "section4_paired_comparisons_10k.json", paired_comparisons)
    _write_json(OUT_DIR / "section5_training_dynamics.json", dynamics_all)
    _write_json(OUT_DIR / "section6_acquisition_robustness.json", acquisition_audit)
    _write_json(OUT_DIR / "error_inventory_seedra_84.json", seedra_errors_only)
    _write_json(OUT_DIR / "validation_inventory_all_757.json", inventory_rows)

    with (OUT_DIR / "error_inventory.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(inventory_rows[0].keys()))
        w.writeheader()
        w.writerows(seedra_errors_only)

    with (OUT_DIR / "validation_inventory_all_757.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=list(inventory_rows[0].keys()))
        w.writeheader()
        w.writerows(inventory_rows)

    # Print crisp executive telemetry summary to stdout!
    print("=== FORENSIC AUDIT CORE COMPLETE ===")
    print("SEEDRA pathway ablation (best.pt ep6):")
    pa = seedra_mech["pathway_ablation_on_val_best_ep6"]
    for nm in ("base_only", "correction_only", "final_without_photometry_r0", "final_full"):
        m = pa[nm]
        print(
            f"  {nm:28s}: {m['correct']}/757 ({m['accuracy']:.4f}) | F1={m['macro_f1']:.4f} | NLL={m['calibration']['nll']:.4f}"
        )
    print("  Flips base->final:", pa["flips_base_to_final"])
    print("  Flips nophoto->final:", pa["flips_nophoto_to_final"])
    print("  Margin ratios:", pa["margin_magnitudes"])
    print(
        "SEEDRA grayscale forensic:",
        json.dumps(seedra_mech["grayscale_forensic_best_ep6"], indent=2),
    )
    print("SEEDRA grad norms:", json.dumps(seedra_mech["gradient_norm_audit"], indent=2))
    print("SEEDRA error summary:", json.dumps(seedra_error_summary, indent=2))
    print("Primary 10k bootstrap (seedra - convnext_tiny):")
    print(json.dumps(paired_comparisons["seedra_minus_convnext_tiny"]["bootstrap_10k"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
