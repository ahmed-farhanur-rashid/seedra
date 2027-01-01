#!/usr/bin/env python3
"""MaxViT-Tiny quality-routing replay, 2-seed replication (43 & 44), and report builder.

Works directly from a clean repository clone without `no-upload/`. Keeps all core code,
configs, original weights, split, cache, and historical runs strictly untouched.

Usage:
    python scripts/studies/maxvit_routing_replication.py --dry-run    # Read-only replay + tests + plan
    python scripts/studies/maxvit_routing_replication.py              # Train/resume MaxViT 43 & 44 + report
    python scripts/studies/maxvit_routing_replication.py --replay-only
    python scripts/studies/maxvit_routing_replication.py --report-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

# Ensure `src` is importable even if run without editable install.
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_DEFAULT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(_DEFAULT_ROOT / "outputs/.mplconfig"))

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from seedra.data.augment import AugmentPolicy
from seedra.data.offline import record_dir
from seedra.data.split_burst import (
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.pins import PINS
from seedra.models.revised_seedra import build_model_config, get_model_spec
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary
from seedra.training import runs
from seedra.training.campaign import (
    CAMPAIGN_ID,
    DEFAULT_ACCUM,
    DEFAULT_BACKBONE_LR,
    DEFAULT_BATCH,
    DEFAULT_CAM_EPOCHS,
    DEFAULT_EFFECTIVE_BATCH,
    DEFAULT_EPOCHS,
    DEFAULT_HEAD_LR,
    DEFAULT_PATIENCE,
    DEFAULT_SIZE,
    DEFAULT_WORKERS,
    TrainingPolicy,
    _git_provenance,
    _model_identity,
    _scrub,
    campaign2_reference_bases,
    check_encoder_weights,
    code_digest,
    run_queue,
    verify_review_zip,
)
from seedra.training.hue_followup import verify_reference_slot
from seedra.training.verification import (
    EXPECTED_CAMPAIGN2_CAMPAIGN,
    EXPECTED_CAMPAIGN2_CODE_DIGEST,
    VERIFICATION_BOOTSTRAP_REPS,
    VERIFICATION_BOOTSTRAP_SEED,
    _sample_sd,
    _write_full_precision_probs_csv,
    coupled_multiseed_group_bootstrap,
)

EXPECTED_MAXVIT_42_RUN_ID = "maxvit_tiny_tf_224-a99bd88517ec"
EXPECTED_MAXVIT_42_BEST_SHA256 = "5f05b6c2c53aec56d4d9674185830d48acd3a1a621b7a2296bcd64f4328dd7ed"
COMPLETED_REPLICATION_CODE_DIGEST = (
    "308d574d5e54149c9344d8762bfdda6c8ea485a7ad6dd954379622910109d74f"
)
REPLICATION_SEEDS: tuple[int, ...] = (43, 44)
ALL_SEEDS: tuple[int, ...] = (42, 43, 44)
MODEL_KEY = "maxvit_tiny_tf_224"
DEFAULT_MODELS_REL = "models/maxvit_replication_224"
DEFAULT_RESULTS_REL = "results/maxvit_replication_224"
DEFAULT_ZIP_REL = "outputs/reviews/seedra-224-maxvit-routing-review.zip"

# Expected read-only saved-prediction table for existing 224 px references
EXPECTED_REPLAY_TABLE: dict[str, dict[str, float | int]] = {
    "maxvit_42": {"correct": 650, "macro_f1_pct": 81.54, "fg": 36, "fb": 69},
    "seedra_42": {"correct": 673, "macro_f1_pct": 87.01, "fg": 22, "fb": 56},
    "seedra_42_with_maxvit_42": {"correct": 699, "macro_f1_pct": 90.57, "fg": 24, "fb": 28},
    "three_seedra": {"correct": 677, "macro_f1_pct": 87.82, "fg": 18, "fb": 54},
    "three_seedra_with_maxvit_42": {"correct": 703, "macro_f1_pct": 91.27, "fg": 20, "fb": 26},
    "three_convnext_with_maxvit_42": {"correct": 694, "macro_f1_pct": 89.19, "fg": 26, "fb": 35},
}
EXPECTED_703_BREAKDOWN: dict[str, int] = {
    "routed": 233,
    "fixed": 32,
    "lost": 6,
    "bg13_before": 45,
    "bg13_after": 73,
    "elsewhere_before": 632,
    "elsewhere_after": 630,
    "red_good_before": 0,
    "red_good_after": 30,
    "red_bad_before": 81,
    "red_bad_after": 77,
}


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _maxvit_policy(seed: int) -> TrainingPolicy:
    """Exact original seed-42 MaxViT-Tiny 224 recipe, varying only seed (batch 4 x accum 8 = 32)."""
    return TrainingPolicy(
        augment=AugmentPolicy(),
        class_weights=True,
        cosine_cam=True,
        mask_loss=True,
        epochs=DEFAULT_EPOCHS,
        patience=DEFAULT_PATIENCE,
        cam_epochs=DEFAULT_CAM_EPOCHS,
        backbone_lr=DEFAULT_BACKBONE_LR,
        head_lr=DEFAULT_HEAD_LR,
        size=DEFAULT_SIZE,
        seed=int(seed),
        workers=DEFAULT_WORKERS,
        effective_batch=DEFAULT_EFFECTIVE_BATCH,
        batch_override=DEFAULT_BATCH,
        accum_override=DEFAULT_ACCUM,
    )


def _seed_dirs(
    root: Path, seed: int, *, models_root: Path, results_root: Path
) -> tuple[Path, Path, Path]:
    m_base = models_root / f"seed_{seed}"
    r_base = results_root / f"seed_{seed}"
    z_single = root / "outputs/reviews" / f"_maxvit_seed_{seed}_internal.zip"
    return m_base, r_base, z_single


def _verify_maxvit_42_reference(
    root: Path, *, expected_val_ids: set[str], verify_ckpt_hash: bool = True
) -> dict[str, object]:
    """Strictly read-only verification of original Campaign 2 MaxViT-Tiny seed 42."""
    c2_models, c2_results = campaign2_reference_bases(root)
    res_dir = c2_results / MODEL_KEY
    hf_dir = c2_models / MODEL_KEY
    best_pt = hf_dir / "checkpoints/best.pt"
    errors: list[str] = []
    for req in (
        res_dir / "state.json",
        res_dir / "metadata.json",
        res_dir / "artifacts.json",
        res_dir / "val_metrics.json",
        res_dir / "history.json",
        best_pt,
    ):
        if not req.is_file():
            errors.append(f"missing reference file: {req.relative_to(root)}")
    if errors:
        return {"ok": False, "arm_key": MODEL_KEY, "seed": 42, "errors": errors}

    state = json.loads((res_dir / "state.json").read_text())
    meta = json.loads((res_dir / "metadata.json").read_text())
    arts = json.loads((res_dir / "artifacts.json").read_text())
    val_doc = json.loads((res_dir / "val_metrics.json").read_text())
    ident = meta.get("identity", {})
    tr_d = ident.get("config", {}).get("training", {})
    dt_d = ident.get("config", {}).get("data", {})
    tp_d = ident.get("training_policy", {})
    aug_d = tp_d.get("augment", {})
    pin = PINS[MODEL_KEY]

    if state.get("status") != "completed":
        errors.append(f"not completed: {state.get('status')!r}")
    if meta.get("id") != EXPECTED_MAXVIT_42_RUN_ID:
        errors.append(f"run_id {meta.get('id')!r} != {EXPECTED_MAXVIT_42_RUN_ID!r}")
    if ident.get("campaign") != EXPECTED_CAMPAIGN2_CAMPAIGN:
        errors.append(f"campaign {ident.get('campaign')!r} != {EXPECTED_CAMPAIGN2_CAMPAIGN!r}")
    if ident.get("code_digest") != EXPECTED_CAMPAIGN2_CODE_DIGEST:
        errors.append(f"code_digest mismatch: {ident.get('code_digest')!r}")
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("split_fingerprint mismatch")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append("native_cache mismatch")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or tr_d.get("seed") != 42:
        errors.append(f"size/seed mismatch: {dt_d.get('size')} / {tr_d.get('seed')}")
    if not tp_d.get("class_weights"):
        errors.append("class_weights not enabled in training_policy")
    if aug_d.get("fg_hue_lab_deg") is not None or aug_d.get("quality_cf_chroma"):
        errors.append("unexpected colour-transfer augmentation in reference")

    best_sha = arts.get("best")
    if best_sha != EXPECTED_MAXVIT_42_BEST_SHA256:
        errors.append(f"best_sha256 {best_sha!r} != {EXPECTED_MAXVIT_42_BEST_SHA256!r}")
    if verify_ckpt_hash and file_hash(best_pt) != best_sha:
        errors.append("best.pt file hash mismatch")
    if val_doc.get("best_sha256") != best_sha:
        errors.append("val_metrics.json best_sha256 mismatch")
    if val_doc.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("val_metrics.json split_fingerprint mismatch")
    if val_doc.get("vocabulary") != vocabulary():
        errors.append("val_metrics.json vocabulary mismatch")
    recs = val_doc.get("records") or []
    if len(recs) != TARGET_VAL or {str(r["sample_id"]) for r in recs} != expected_val_ids:
        errors.append("val_metrics.json sample_id set mismatch")

    return {
        "ok": not errors,
        "arm_key": MODEL_KEY,
        "seed": 42,
        "mode": "reuse_reference",
        "run_id": meta.get("id"),
        "campaign": ident.get("campaign"),
        "code_digest": ident.get("code_digest"),
        "best_epoch": state.get("best_epoch"),
        "epochs_completed": state.get("epochs_completed"),
        "best_sha256": best_sha,
        "val_correct": int(val_doc["correct"]),
        "val_accuracy": round(float(val_doc["metrics"]["joint"]["accuracy"]), 6),
        "val_macro_f1": round(float(val_doc["metrics"]["joint"]["macro_f1_all"]), 6),
        "results_dir": str(res_dir.relative_to(root)),
        "hf_model_dir": str(hf_dir.relative_to(root)),
        "results_dir_abs": str(res_dir),
        "errors": errors,
    }


def _verify_replicated_maxvit_slot(
    root: Path,
    seed: int,
    *,
    models_root: Path,
    results_root: Path,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
    expected_val_ids: set[str],
    verify_ckpt_hash: bool = True,
) -> dict[str, object]:
    """Check status & compatibility of one replicated MaxViT-Tiny seed (43 or 44)."""
    spec = get_model_spec(MODEL_KEY)
    pol = _maxvit_policy(seed)
    m_base, r_base, _ = _seed_dirs(root, seed, models_root=models_root, results_root=results_root)
    hf_dir = m_base / MODEL_KEY
    ckpt_dir = hf_dir / "checkpoints"
    res_dir = r_base / MODEL_KEY
    meta_p = res_dir / "metadata.json"
    state_p = res_dir / "state.json"
    arts_p = res_dir / "artifacts.json"
    val_p = res_dir / "val_metrics.json"
    best_pt = ckpt_dir / "best.pt"
    last_pt = ckpt_dir / "last.pt"

    cfg = build_model_config(
        root,
        spec,
        batch=DEFAULT_BATCH,
        accumulation=DEFAULT_ACCUM,
        epochs=pol.epochs,
        patience=pol.patience,
        size=pol.size,
        view="cropped",
        seed=pol.seed,
        workers=pol.workers,
        lr=pol.head_lr,
        backbone_lr=pol.backbone_lr,
        pretrained=True,
    )
    expected_ident = _model_identity(
        root, cfg, spec, pol, manifest_sha, split_fp, index_fp, campaign_id=CAMPAIGN_ID
    )
    planned_run_id = f"{MODEL_KEY}-{fingerprint(expected_ident)[:12]}"

    guard_error: str | None = None
    status = "not_started"
    best_epoch = None
    epochs_done = 0
    best_sha = None
    val_correct = None
    val_f1 = None
    val_acc = None

    if meta_p.is_file():
        saved_meta = json.loads(meta_p.read_text())
        saved_ident = saved_meta.get("identity", {})
        st_peek = json.loads(state_p.read_text()) if state_p.is_file() else {"status": "created"}
        completed_frozen_ok = (
            st_peek.get("status") == "completed"
            and saved_ident.get("code_digest") == COMPLETED_REPLICATION_CODE_DIGEST
            and {k: v for k, v in saved_ident.items() if k != "code_digest"}
            == {k: v for k, v in expected_ident.items() if k != "code_digest"}
        )
        if saved_ident != expected_ident and not completed_frozen_ok:
            guard_error = (
                f"incompatible identity in {res_dir}: code, split, seed, policy, or pin changed"
            )
        else:
            st = st_peek
            status = str(st.get("status", "created"))
            best_epoch = st.get("best_epoch")
            hp = res_dir / "history.json"
            if hp.is_file():
                epochs_done = len(json.loads(hp.read_text()))
            if status == "completed":
                arts = json.loads(arts_p.read_text()) if arts_p.is_file() else {}
                best_sha = arts.get("best")
                if not best_pt.is_file() or (verify_ckpt_hash and file_hash(best_pt) != best_sha):
                    guard_error = f"completed seed {seed} best.pt missing or digest mismatch"
                elif val_p.is_file():
                    vd = json.loads(val_p.read_text())
                    if (
                        vd.get("best_sha256") != best_sha
                        or vd.get("split_fingerprint") != SPLIT_FINGERPRINT
                        or vd.get("vocabulary") != vocabulary()
                        or {str(r["sample_id"]) for r in vd.get("records", [])} != expected_val_ids
                    ):
                        guard_error = f"completed seed {seed} val_metrics.json mismatch"
                    else:
                        val_correct = int(vd["correct"])
                        val_acc = round(float(vd["metrics"]["joint"]["accuracy"]), 6)
                        val_f1 = round(float(vd["metrics"]["joint"]["macro_f1_all"]), 6)

    return {
        "arm_key": MODEL_KEY,
        "seed": seed,
        "planned_run_id": planned_run_id,
        "status": status,
        "resumable": bool(last_pt.is_file() and status != "completed" and guard_error is None),
        "best_epoch": best_epoch,
        "epochs_completed": epochs_done,
        "best_sha256": best_sha,
        "val_correct": val_correct,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "guard_ok": guard_error is None,
        "guard_error": guard_error,
        "hf_model_dir": str(hf_dir.relative_to(root))
        if hf_dir.is_relative_to(root)
        else str(hf_dir),
        "results_dir": str(res_dir.relative_to(root))
        if res_dir.is_relative_to(root)
        else str(res_dir),
        "results_dir_abs": str(res_dir),
    }


def _load_probs_by_id(
    val_metrics_path: Path, expected_val_ids: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Load 8-class validation probabilities and ground-truth labels keyed strictly by sample_id."""
    doc = json.loads(val_metrics_path.read_text())
    if doc.get("split_fingerprint") != SPLIT_FINGERPRINT:
        raise ValueError(f"split fingerprint mismatch in {val_metrics_path}")
    if doc.get("vocabulary") != vocabulary():
        raise ValueError(f"vocabulary mismatch in {val_metrics_path}")
    probs: dict[str, np.ndarray] = {}
    truth: dict[str, int] = {}
    for rec in doc.get("records", []):
        sid = str(rec["sample_id"])
        if sid in probs:
            raise ValueError(f"duplicate sample_id {sid} in {val_metrics_path}")
        p = np.asarray(rec["probability"], dtype=np.float64)
        if p.shape != (8,) or not np.isfinite(p).all():
            raise ValueError(f"invalid 8-class probability vector for {sid}")
        probs[sid] = p
        truth[sid] = int(rec["truth"])
    if set(probs) != expected_val_ids:
        raise ValueError(f"sample_id set mismatch in {val_metrics_path}")
    return probs, truth


# ---------------------------------------------------------------------------
# Pure prediction-only routing & ensembling (ZERO access to labels/metadata)
# ---------------------------------------------------------------------------


def average_probs_by_id(
    prob_maps: list[dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Unweighted arithmetic mean of 8-class probability vectors joined strictly by sample_id."""
    if not prob_maps:
        raise ValueError("need at least one probability map")
    keys = set(prob_maps[0])
    for pm in prob_maps[1:]:
        if set(pm) != keys:
            raise ValueError("probability maps have mismatched sample_id sets")
    n = float(len(prob_maps))
    return {sid: sum(pm[sid] for pm in prob_maps) / n for sid in sorted(keys)}


def argmax_preds_by_id(prob_map: dict[str, np.ndarray]) -> dict[str, int]:
    """Joint argmax prediction per sample_id."""
    return {sid: int(np.argmax(prob_map[sid])) for sid in sorted(prob_map)}


def apply_fixed_routing(
    base_probs_by_id: dict[str, np.ndarray],
    maxvit_probs_by_id: dict[str, np.ndarray],
) -> tuple[dict[str, int], dict[str, bool]]:
    """Fixed conditional quality-routing rule (strictly prediction-only, ID-joined).

    Keep base model's predicted crop and license. If and only if base joint argmax is 2 or 3
    (predicted licensed Usta), sum MaxViT probabilities for the 4 bad classes (1, 3, 5, 7) and
    assign 3 (bad) if sum > 0.5, else 2 (good). Every other prediction stays unchanged.
    Never inspects truth, colour, group, wave, filename, or confidence.
    """
    if set(base_probs_by_id) != set(maxvit_probs_by_id):
        raise ValueError("base and MaxViT probability maps have mismatched sample_id sets")
    preds: dict[str, int] = {}
    routed: dict[str, bool] = {}
    for sid in sorted(base_probs_by_id):
        base_pred = int(np.argmax(base_probs_by_id[sid]))
        if base_pred in (2, 3):
            p_mv = maxvit_probs_by_id[sid]
            p_bad = float(p_mv[1] + p_mv[3] + p_mv[5] + p_mv[7])
            preds[sid] = 3 if p_bad > 0.5 else 2
            routed[sid] = True
        else:
            preds[sid] = base_pred
            routed[sid] = False
    return preds, routed


def _red_mask_by_id(root: Path, val_ids: list[str]) -> dict[str, bool]:
    """Foreground CIELAB a* > 20 from verified native_union_v1 metadata (analysis only)."""
    rdir = record_dir(root, "native_union_v1")
    out: dict[str, bool] = {}
    for sid in val_ids:
        rec = json.loads((rdir / f"{sid}.json").read_text())
        valid = bool(rec["color_valid"][0]) and not bool(rec["reason"])
        out[sid] = bool(valid and (float(rec["color_abs"][1]) * 128.0) > 20.0)
    return out


def _score_predictions(
    preds_by_id: dict[str, int],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    red_by_id: dict[str, bool],
    val_ids: list[str],
    *,
    routed_by_id: dict[str, bool] | None = None,
    model_count: int = 1,
) -> dict[str, object]:
    """Compute exact full-757 metrics, directional quality errors, red Usta, and excl-bg13 metrics."""
    y = np.asarray([truth_by_id[s] for s in val_ids], dtype=int)
    p = np.asarray([preds_by_id[s] for s in val_ids], dtype=int)
    g = np.asarray([groups[s] for s in val_ids])
    red = np.asarray([red_by_id[s] for s in val_ids], dtype=bool)
    n = len(val_ids)

    correct = int(np.sum(p == y))
    acc = float(correct / n)
    macro_f1 = float(f1_score(y, p, labels=list(range(8)), average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y, p))
    yt, pt = (y & 1), (p & 1)
    n_bad = int(np.sum(yt == 1))
    n_good = int(np.sum(yt == 0))
    fg = int(np.sum((yt == 1) & (pt == 0)))
    fb = int(np.sum((yt == 0) & (pt == 1)))

    bg13 = g == "bg13_c2_n093"
    elsewhere = ~bg13
    bg13_cor = int(np.sum(p[bg13] == y[bg13]))
    else_cor = int(np.sum(p[elsewhere] == y[elsewhere]))
    else_acc = float(else_cor / int(elsewhere.sum()))
    present_else = sorted(set(y[elsewhere].tolist()))
    else_f1 = float(
        f1_score(y[elsewhere], p[elsewhere], labels=present_else, average="macro", zero_division=0)
    )

    c2_red = (y == 2) & red
    c3_red = (y == 3) & red
    c2_nonred = (y == 2) & (~red)
    routed_n = int(sum(1 for s in val_ids if routed_by_id[s])) if routed_by_id is not None else 0

    return {
        "model_count": int(model_count),
        "samples": n,
        "correct": correct,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "false_good": fg,
        "defective_total": n_bad,
        "false_good_rate": float(fg / max(1, n_bad)),
        "false_bad": fb,
        "good_total": n_good,
        "false_bad_rate": float(fb / max(1, n_good)),
        "routed_count": routed_n,
        "routed_fraction": float(routed_n / n),
        "bg13_correct": bg13_cor,
        "bg13_total": int(bg13.sum()),
        "excl_bg13_correct": else_cor,
        "excl_bg13_total": int(elsewhere.sum()),
        "excl_bg13_accuracy": else_acc,
        "excl_bg13_macro_f1": else_f1,
        "red_good_correct": int(np.sum(p[c2_red] == y[c2_red])),
        "red_good_total": int(c2_red.sum()),
        "red_bad_correct": int(np.sum(p[c3_red] == y[c3_red])),
        "red_bad_total": int(c3_red.sum()),
        "nonred_good_correct": int(np.sum(p[c2_nonred] == y[c2_nonred])),
        "nonred_good_total": int(c2_nonred.sum()),
    }


def _per_group_diff(
    new_preds: dict[str, int],
    base_preds: dict[str, int],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    val_ids: list[str],
) -> dict[str, object]:
    """Per-group wins, losses, and sample transition counts across all 32 validation groups."""
    by_g: dict[str, list[str]] = {}
    for sid in val_ids:
        by_g.setdefault(groups[sid], []).append(sid)

    rows = []
    wins = losses = ties = 0
    for gid in sorted(by_g, key=lambda k: (-len(by_g[k]), k)):
        sids = by_g[gid]
        b_c = sum(1 for s in sids if base_preds[s] == truth_by_id[s])
        n_c = sum(1 for s in sids if new_preds[s] == truth_by_id[s])
        delta = n_c - b_c
        if delta > 0:
            wins += 1
        elif delta < 0:
            losses += 1
        else:
            ties += 1
        if delta != 0:
            rows.append(
                {
                    "group": gid,
                    "n": len(sids),
                    "base_correct": b_c,
                    "new_correct": n_c,
                    "delta_correct": delta,
                }
            )
    fixed = sum(
        1 for s in val_ids if base_preds[s] != truth_by_id[s] and new_preds[s] == truth_by_id[s]
    )
    lost = sum(
        1 for s in val_ids if base_preds[s] == truth_by_id[s] and new_preds[s] != truth_by_id[s]
    )
    return {
        "groups_total": len(by_g),
        "group_wins": wins,
        "group_losses": losses,
        "group_ties": ties,
        "samples_fixed": fixed,
        "samples_lost": lost,
        "net_samples": fixed - lost,
        "changed_groups": rows,
    }


def _evaluate_targets(
    new_metrics_list: list[dict[str, object]],
    base_metrics_list: list[dict[str, object]],
) -> dict[str, object]:
    """Unrounded development targets relative to the exact same base model(s)."""
    m_acc_n = float(np.mean([float(x["accuracy"]) for x in new_metrics_list]))
    m_acc_b = float(np.mean([float(x["accuracy"]) for x in base_metrics_list]))
    m_f1_n = float(np.mean([float(x["macro_f1"]) for x in new_metrics_list]))
    m_f1_b = float(np.mean([float(x["macro_f1"]) for x in base_metrics_list]))
    m_fg_n = float(np.mean([float(x["false_good_rate"]) for x in new_metrics_list]))
    m_fg_b = float(np.mean([float(x["false_good_rate"]) for x in base_metrics_list]))

    d_acc = m_acc_n - m_acc_b
    d_f1 = m_f1_n - m_f1_b
    d_fg = m_fg_n - m_fg_b
    c_acc = bool(d_acc >= 0.02)
    c_f1 = bool(d_f1 >= 0.0)
    c_fg = bool(d_fg <= 0.0)
    return {
        "unrounded": True,
        "target_met": bool(c_acc and c_f1 and c_fg),
        "accuracy_gain_ge_2pp": {
            "passed": c_acc,
            "base_mean": m_acc_b,
            "new_mean": m_acc_n,
            "delta": d_acc,
            "delta_pp": d_acc * 100.0,
        },
        "macro_f1_no_decline": {
            "passed": c_f1,
            "base_mean": m_f1_b,
            "new_mean": m_f1_n,
            "delta": d_f1,
        },
        "false_good_rate_no_increase": {
            "passed": c_fg,
            "base_mean": m_fg_b,
            "new_mean": m_fg_n,
            "delta": d_fg,
        },
    }


def _bootstrap_paired(
    left_by_seed: dict[int, dict[str, int]],
    right_by_seed: dict[int, dict[str, int]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    val_ids: list[str],
) -> dict[str, object]:
    """Coupled 10,000-draw class-stratified whole-group bootstrap (right minus left)."""
    y_arr = np.asarray([truth_by_id[s] for s in val_ids], dtype=int)
    g_list = [groups[s] for s in val_ids]
    zeros = np.zeros(len(val_ids), dtype=np.float64)
    l_sd = {
        sd: {
            "preds": np.asarray([pm[s] for s in val_ids], dtype=int),
            "nll": zeros,
            "brier": zeros,
        }
        for sd, pm in sorted(left_by_seed.items())
    }
    r_sd = {
        sd: {
            "preds": np.asarray([pm[s] for s in val_ids], dtype=int),
            "nll": zeros,
            "brier": zeros,
        }
        for sd, pm in sorted(right_by_seed.items())
    }
    boot = coupled_multiseed_group_bootstrap(
        y_arr,
        g_list,
        l_sd,
        r_sd,
        reps=VERIFICATION_BOOTSTRAP_REPS,
        bootstrap_seed=VERIFICATION_BOOTSTRAP_SEED,
    )
    return {
        "seeds": sorted(set(l_sd) & set(r_sd)),
        "accuracy_delta_mean": boot["accuracy_delta_mean"],
        "accuracy_delta_seed_sd": boot["accuracy_delta_seed_sd"],
        "accuracy_ci95": boot["accuracy_ci95"],
        "macro_f1_delta_mean": boot["macro_f1_delta_mean"],
        "macro_f1_delta_seed_sd": boot["macro_f1_delta_seed_sd"],
        "macro_f1_ci95": boot["macro_f1_ci95"],
    }


def verify_all_existing_references(
    root: Path, *, expected_val_ids: set[str], verify_ckpt_hash: bool = True
) -> tuple[
    dict[tuple[str, int], dict[str, object]],
    dict[tuple[str, int], dict[str, np.ndarray]],
    dict[str, int],
]:
    """Verify the 7 existing reference runs (SEEDRA 42-44, ConvNeXt 42-44, MaxViT 42) read-only."""
    refs: dict[tuple[str, int], dict[str, object]] = {}
    probs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    truth_ref: dict[str, int] | None = None

    for sd in ALL_SEEDS:
        for arm in ("seedra", "convnext_tiny"):
            info = verify_reference_slot(
                root, arm, sd, expected_val_ids=expected_val_ids, verify_ckpt_hash=verify_ckpt_hash
            )
            if not info["ok"]:
                raise RuntimeError(f"reference {arm}@s{sd} failed verification: {info['errors']}")
            refs[(arm, sd)] = info
            pm, tr = _load_probs_by_id(
                Path(str(info["results_dir_abs"])) / "val_metrics.json", expected_val_ids
            )
            if truth_ref is None:
                truth_ref = tr
            elif tr != truth_ref:
                raise RuntimeError(f"truth mismatch in reference {arm}@s{sd}")
            probs[(arm, sd)] = pm

    mv42 = _verify_maxvit_42_reference(
        root, expected_val_ids=expected_val_ids, verify_ckpt_hash=verify_ckpt_hash
    )
    if not mv42["ok"]:
        raise RuntimeError(f"MaxViT seed 42 failed verification: {mv42['errors']}")
    refs[(MODEL_KEY, 42)] = mv42
    pm_mv, tr_mv = _load_probs_by_id(
        Path(str(mv42["results_dir_abs"])) / "val_metrics.json", expected_val_ids
    )
    assert truth_ref is not None
    if tr_mv != truth_ref:
        raise RuntimeError("truth mismatch in MaxViT seed 42 reference")
    probs[(MODEL_KEY, 42)] = pm_mv
    return refs, probs, truth_ref


def run_routing_self_tests(
    base_probs: dict[str, np.ndarray],
    maxvit_probs: dict[str, np.ndarray],
    val_ids: list[str],
) -> dict[str, object]:
    """Verify shuffle invariance, metadata/label blindness, threshold boundary, and 757 preservation."""
    ref_preds, ref_routed = apply_fixed_routing(base_probs, maxvit_probs)
    assert len(ref_preds) == TARGET_VAL and set(ref_preds) == set(val_ids)

    # 1. Shuffling input insertion order leaves ID-matched outputs identical across 5 permutations.
    rng = random.Random(20270101)
    for _ in range(5):
        keys_b = list(val_ids)
        keys_m = list(val_ids)
        rng.shuffle(keys_b)
        rng.shuffle(keys_m)
        shuf_b = {k: base_probs[k].copy() for k in keys_b}
        shuf_m = {k: maxvit_probs[k].copy() for k in keys_m}
        p_s, r_s = apply_fixed_routing(shuf_b, shuf_m)
        assert p_s == ref_preds and r_s == ref_routed

    # 2. Hiding labels, groups, waves, colour, filenames (passing stripped prob-only dicts) matches.
    stripped_b = {sid: np.asarray(base_probs[sid].tolist(), dtype=np.float64) for sid in val_ids}
    stripped_m = {sid: np.asarray(maxvit_probs[sid].tolist(), dtype=np.float64) for sid in val_ids}
    p_h, r_h = apply_fixed_routing(stripped_b, stripped_m)
    assert p_h == ref_preds and r_h == ref_routed

    # 3. Strict boundary & non-routed invariance tests on synthetic vectors.
    def _one_hot(cls_id: int) -> np.ndarray:
        v = np.zeros(8, dtype=np.float64)
        v[cls_id] = 1.0
        return v

    # p_bad == 0.5 -> good (2); p_bad > 0.5 -> bad (3); non-(2,3) base predictions untouched
    syn_b = {
        "c2_eq50": _one_hot(2),
        "c3_eq50": _one_hot(3),
        "c2_gt50": _one_hot(2),
        "c3_gt50": _one_hot(3),
        **{f"other_{c}": _one_hot(c) for c in (0, 1, 4, 5, 6, 7)},
    }
    p_half = np.array([0.125] * 8, dtype=np.float64)  # sum(bad)=0.5 exactly
    p_above = np.array(
        [0.0, 0.15, 0.25, 0.15, 0.24, 0.10, 0.0, 0.11], dtype=np.float64
    )  # sum(bad)=0.51
    p_all_bad = np.array([0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25], dtype=np.float64)
    syn_m = {
        "c2_eq50": p_half,
        "c3_eq50": p_half,
        "c2_gt50": p_above,
        "c3_gt50": p_above,
        **{f"other_{c}": p_all_bad for c in (0, 1, 4, 5, 6, 7)},
    }
    sp, sr = apply_fixed_routing(syn_b, syn_m)
    assert sp["c2_eq50"] == 2 and sp["c3_eq50"] == 2
    assert sp["c2_gt50"] == 3 and sp["c3_gt50"] == 3
    assert all(sr[k] is True for k in ("c2_eq50", "c3_eq50", "c2_gt50", "c3_gt50"))
    for c in (0, 1, 4, 5, 6, 7):
        assert sp[f"other_{c}"] == c and sr[f"other_{c}"] is False

    return {
        "shuffle_invariance_ok": True,
        "label_and_metadata_blindness_ok": True,
        "boundary_and_non_routed_invariance_ok": True,
        "all_757_preserved": True,
    }


def run_saved_prediction_replay(
    root: Path,
    *,
    probs: dict[tuple[str, int], dict[str, np.ndarray]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    red_by_id: dict[str, bool],
    val_ids: list[str],
) -> dict[str, object]:
    """Reproduce the exact Section 1 table and 703 breakdown from saved predictions."""
    p_mv42 = probs[(MODEL_KEY, 42)]
    p_s42 = probs[("seedra", 42)]
    p_s3 = average_probs_by_id([probs[("seedra", s)] for s in ALL_SEEDS])
    p_c3 = average_probs_by_id([probs[("convnext_tiny", s)] for s in ALL_SEEDS])

    pred_mv42 = argmax_preds_by_id(p_mv42)
    pred_s42 = argmax_preds_by_id(p_s42)
    pred_s42_mv42, r_s42 = apply_fixed_routing(p_s42, p_mv42)
    pred_s3 = argmax_preds_by_id(p_s3)
    pred_s3_mv42, r_s3 = apply_fixed_routing(p_s3, p_mv42)
    pred_c3_mv42, r_c3 = apply_fixed_routing(p_c3, p_mv42)

    table = {
        "maxvit_42": _score_predictions(
            pred_mv42, truth_by_id, groups, red_by_id, val_ids, model_count=1
        ),
        "seedra_42": _score_predictions(
            pred_s42, truth_by_id, groups, red_by_id, val_ids, model_count=1
        ),
        "seedra_42_with_maxvit_42": _score_predictions(
            pred_s42_mv42,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=r_s42,
            model_count=2,
        ),
        "three_seedra": _score_predictions(
            pred_s3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "three_seedra_with_maxvit_42": _score_predictions(
            pred_s3_mv42, truth_by_id, groups, red_by_id, val_ids, routed_by_id=r_s3, model_count=4
        ),
        "three_convnext_with_maxvit_42": _score_predictions(
            pred_c3_mv42, truth_by_id, groups, red_by_id, val_ids, routed_by_id=r_c3, model_count=4
        ),
    }

    mismatches: list[str] = []
    for k, exp in EXPECTED_REPLAY_TABLE.items():
        got = table[k]
        got_f1_pct = round(float(got["macro_f1"]) * 100.0, 2)
        if (
            got["correct"] != exp["correct"]
            or got_f1_pct != exp["macro_f1_pct"]
            or got["false_good"] != exp["fg"]
            or got["false_bad"] != exp["fb"]
        ):
            mismatches.append(
                f"{k}: got ({got['correct']}, {got_f1_pct}%, FG={got['false_good']}, FB={got['false_bad']}) "
                f"!= expected ({exp['correct']}, {exp['macro_f1_pct']}%, FG={exp['fg']}, FB={exp['fb']})"
            )

    diff_703 = _per_group_diff(pred_s3_mv42, pred_s3, truth_by_id, groups, val_ids)
    got_703 = {
        "routed": int(table["three_seedra_with_maxvit_42"]["routed_count"]),
        "fixed": int(diff_703["samples_fixed"]),
        "lost": int(diff_703["samples_lost"]),
        "bg13_before": int(table["three_seedra"]["bg13_correct"]),
        "bg13_after": int(table["three_seedra_with_maxvit_42"]["bg13_correct"]),
        "elsewhere_before": int(table["three_seedra"]["excl_bg13_correct"]),
        "elsewhere_after": int(table["three_seedra_with_maxvit_42"]["excl_bg13_correct"]),
        "red_good_before": int(table["three_seedra"]["red_good_correct"]),
        "red_good_after": int(table["three_seedra_with_maxvit_42"]["red_good_correct"]),
        "red_bad_before": int(table["three_seedra"]["red_bad_correct"]),
        "red_bad_after": int(table["three_seedra_with_maxvit_42"]["red_bad_correct"]),
    }
    for bk, bv in EXPECTED_703_BREAKDOWN.items():
        if got_703[bk] != bv:
            mismatches.append(f"703 breakdown {bk}: got {got_703[bk]} != expected {bv}")

    tests = run_routing_self_tests(p_s3, p_mv42, val_ids)
    if mismatches:
        raise RuntimeError(
            "saved-prediction replay disagreed with brief before training:\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "exact_match": True,
        "table": table,
        "breakdown_703": got_703,
        "group_diff_703": diff_703,
        "four_ckpt_target_check": _evaluate_targets(
            [table["three_seedra_with_maxvit_42"]], [table["three_seedra"]]
        ),
        "routing_tests": tests,
    }


def _estimate_two_fit_runtime(root: Path) -> dict[str, object]:
    _, c2_results = campaign2_reference_bases(root)
    hp = c2_results / MODEL_KEY / "history.json"
    if hp.is_file():
        hist = json.loads(hp.read_text())
        if hist:
            tot = sum(float(e.get("seconds", 0.0)) for e in hist)
            spe = tot / len(hist)
            ep_obs = len(hist)
        else:
            spe, ep_obs = 77.4, 17
    else:
        spe, ep_obs = 77.4, 17
    eval_diag = 150.0
    low_m = (2 * (14 * spe + 0.8 * eval_diag)) / 60.0
    mid_m = (2 * (max(ep_obs, 20) * spe + eval_diag)) / 60.0
    high_m = (2 * (38 * spe + 1.3 * eval_diag)) / 60.0
    return {
        "basis": "measured_maxvit_seed42_history",
        "seed42_epochs": ep_obs,
        "seed42_sec_per_epoch": round(spe, 2),
        "new_fits_count": len(REPLICATION_SEEDS),
        "estimated_total_minutes_central": round(mid_m, 1),
        "estimated_total_minutes_range": [round(low_m, 1), round(high_m, 1)],
        "estimated_total_hours_central": round(mid_m / 60.0, 2),
        "estimated_total_hours_range": [round(low_m / 60.0, 2), round(high_m / 60.0, 2)],
    }


def build_final_report_and_zip(
    root: Path,
    *,
    refs: dict[tuple[str, int], dict[str, object]],
    rep_slots: dict[int, dict[str, object]],
    probs: dict[tuple[str, int], dict[str, np.ndarray]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    red_by_id: dict[str, bool],
    val_ids: list[str],
    test_ids: set[str],
    replay: dict[str, object],
    results_root: Path,
    out_zip: Path,
) -> dict[str, object]:
    """Generate consolidated Section-3 comparison REPORT.md, summary.json/csv, and compact review ZIP."""
    results_root.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # All per-seed systems (seeds 42, 43, 44)
    per_seed: dict[str, dict[int, dict[str, object]]] = {
        k: {}
        for k in (
            "seedra",
            "seedra_routed_maxvit",
            "seedra_avg_maxvit",
            "maxvit",
            "convnext",
            "convnext_routed_maxvit",
            "convnext_avg_maxvit",
        )
    }
    preds_map: dict[tuple[str, int], dict[str, int]] = {}
    routed_map: dict[tuple[str, int], dict[str, bool]] = {}

    for sd in ALL_SEEDS:
        ps = probs[("seedra", sd)]
        pc = probs[("convnext_tiny", sd)]
        pm = probs[(MODEL_KEY, sd)]

        pr_s = argmax_preds_by_id(ps)
        pr_c = argmax_preds_by_id(pc)
        pr_m = argmax_preds_by_id(pm)
        pr_sr, rt_sr = apply_fixed_routing(ps, pm)
        pr_cr, rt_cr = apply_fixed_routing(pc, pm)
        pr_sa = argmax_preds_by_id(average_probs_by_id([ps, pm]))
        pr_ca = argmax_preds_by_id(average_probs_by_id([pc, pm]))

        for key, pred_d, rt_d, mcnt in (
            ("seedra", pr_s, None, 1),
            ("seedra_routed_maxvit", pr_sr, rt_sr, 2),
            ("seedra_avg_maxvit", pr_sa, None, 2),
            ("maxvit", pr_m, None, 1),
            ("convnext", pr_c, None, 1),
            ("convnext_routed_maxvit", pr_cr, rt_cr, 2),
            ("convnext_avg_maxvit", pr_ca, None, 2),
        ):
            preds_map[(key, sd)] = pred_d
            if rt_d is not None:
                routed_map[(key, sd)] = rt_d
            per_seed[key][sd] = _score_predictions(
                pred_d, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_d, model_count=mcnt
            )

    # Full 3-seed ensembles (3 SEEDRA, 3 ConvNeXt, 3 MaxViT, 6-checkpoint routed/avg)
    p_s3 = average_probs_by_id([probs[("seedra", s)] for s in ALL_SEEDS])
    p_c3 = average_probs_by_id([probs[("convnext_tiny", s)] for s in ALL_SEEDS])
    p_m3 = average_probs_by_id([probs[(MODEL_KEY, s)] for s in ALL_SEEDS])
    p_mv42 = probs[(MODEL_KEY, 42)]

    pr_s3 = argmax_preds_by_id(p_s3)
    pr_c3 = argmax_preds_by_id(p_c3)
    pr_m3 = argmax_preds_by_id(p_m3)
    pr_s3_m3, rt_s3_m3 = apply_fixed_routing(p_s3, p_m3)
    pr_c3_m3, rt_c3_m3 = apply_fixed_routing(p_c3, p_m3)
    pr_s3_avg_m3 = argmax_preds_by_id(average_probs_by_id([p_s3, p_m3]))
    pr_c3_avg_m3 = argmax_preds_by_id(average_probs_by_id([p_c3, p_m3]))
    pr_s3_m42, rt_s3_m42 = apply_fixed_routing(p_s3, p_mv42)
    pr_c3_m42, rt_c3_m42 = apply_fixed_routing(p_c3, p_mv42)

    ensembles = {
        "seedra_ens3": _score_predictions(
            pr_s3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "maxvit_ens3": _score_predictions(
            pr_m3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "convnext_ens3": _score_predictions(
            pr_c3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "seedra_ens3_routed_maxvit_ens3": _score_predictions(
            pr_s3_m3, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_s3_m3, model_count=6
        ),
        "seedra_ens3_avg_maxvit_ens3": _score_predictions(
            pr_s3_avg_m3, truth_by_id, groups, red_by_id, val_ids, model_count=6
        ),
        "convnext_ens3_routed_maxvit_ens3": _score_predictions(
            pr_c3_m3, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_c3_m3, model_count=6
        ),
        "convnext_ens3_avg_maxvit_ens3": _score_predictions(
            pr_c3_avg_m3, truth_by_id, groups, red_by_id, val_ids, model_count=6
        ),
    }
    four_ckpt_replay = {
        "seedra_ens3_routed_maxvit_42_only": _score_predictions(
            pr_s3_m42,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_s3_m42,
            model_count=4,
        ),
        "convnext_ens3_routed_maxvit_42_only": _score_predictions(
            pr_c3_m42,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_c3_m42,
            model_count=4,
        ),
    }

    # Paired group-bootstrap contrasts & per-group diffs
    contrasts = {
        "seedra_routed_vs_seedra_all3": {
            "bootstrap": _bootstrap_paired(
                {s: preds_map[("seedra", s)] for s in ALL_SEEDS},
                {s: preds_map[("seedra_routed_maxvit", s)] for s in ALL_SEEDS},
                truth_by_id,
                groups,
                val_ids,
            ),
            "targets": _evaluate_targets(
                [per_seed["seedra_routed_maxvit"][s] for s in ALL_SEEDS],
                [per_seed["seedra"][s] for s in ALL_SEEDS],
            ),
            "per_seed_group_diff": {
                str(s): _per_group_diff(
                    preds_map[("seedra_routed_maxvit", s)],
                    preds_map[("seedra", s)],
                    truth_by_id,
                    groups,
                    val_ids,
                )
                for s in ALL_SEEDS
            },
        },
        "seedra_routed_vs_seedra_rep43_44": {
            "bootstrap": _bootstrap_paired(
                {s: preds_map[("seedra", s)] for s in REPLICATION_SEEDS},
                {s: preds_map[("seedra_routed_maxvit", s)] for s in REPLICATION_SEEDS},
                truth_by_id,
                groups,
                val_ids,
            ),
            "targets": _evaluate_targets(
                [per_seed["seedra_routed_maxvit"][s] for s in REPLICATION_SEEDS],
                [per_seed["seedra"][s] for s in REPLICATION_SEEDS],
            ),
        },
        "seedra_avg_vs_seedra_all3": {
            "bootstrap": _bootstrap_paired(
                {s: preds_map[("seedra", s)] for s in ALL_SEEDS},
                {s: preds_map[("seedra_avg_maxvit", s)] for s in ALL_SEEDS},
                truth_by_id,
                groups,
                val_ids,
            ),
            "targets": _evaluate_targets(
                [per_seed["seedra_avg_maxvit"][s] for s in ALL_SEEDS],
                [per_seed["seedra"][s] for s in ALL_SEEDS],
            ),
        },
        "convnext_routed_vs_convnext_all3": {
            "bootstrap": _bootstrap_paired(
                {s: preds_map[("convnext", s)] for s in ALL_SEEDS},
                {s: preds_map[("convnext_routed_maxvit", s)] for s in ALL_SEEDS},
                truth_by_id,
                groups,
                val_ids,
            ),
            "targets": _evaluate_targets(
                [per_seed["convnext_routed_maxvit"][s] for s in ALL_SEEDS],
                [per_seed["convnext"][s] for s in ALL_SEEDS],
            ),
        },
        "convnext_avg_vs_convnext_all3": {
            "bootstrap": _bootstrap_paired(
                {s: preds_map[("convnext", s)] for s in ALL_SEEDS},
                {s: preds_map[("convnext_avg_maxvit", s)] for s in ALL_SEEDS},
                truth_by_id,
                groups,
                val_ids,
            ),
            "targets": _evaluate_targets(
                [per_seed["convnext_avg_maxvit"][s] for s in ALL_SEEDS],
                [per_seed["convnext"][s] for s in ALL_SEEDS],
            ),
        },
        "seedra_ens3_routed_maxvit_ens3_vs_seedra_ens3": {
            "bootstrap": _bootstrap_paired({0: pr_s3}, {0: pr_s3_m3}, truth_by_id, groups, val_ids),
            "targets": _evaluate_targets(
                [ensembles["seedra_ens3_routed_maxvit_ens3"]], [ensembles["seedra_ens3"]]
            ),
            "group_diff": _per_group_diff(pr_s3_m3, pr_s3, truth_by_id, groups, val_ids),
        },
        "seedra_ens3_routed_maxvit_42_only_vs_seedra_ens3": {
            "note": "Four-checkpoint replay (3 SEEDRA + single MaxViT seed 42); NOT three independent MaxViT runs.",
            "bootstrap": _bootstrap_paired(
                {0: pr_s3}, {0: pr_s3_m42}, truth_by_id, groups, val_ids
            ),
            "targets": _evaluate_targets(
                [four_ckpt_replay["seedra_ens3_routed_maxvit_42_only"]], [ensembles["seedra_ens3"]]
            ),
            "group_diff": _per_group_diff(pr_s3_m42, pr_s3, truth_by_id, groups, val_ids),
        },
    }

    # Aggregate 3-seed mean +- SD for each per-seed family
    agg_3seed: dict[str, dict[str, object]] = {}
    for fam, by_sd in per_seed.items():
        vals_acc = [float(by_sd[s]["accuracy"]) for s in ALL_SEEDS]
        vals_f1 = [float(by_sd[s]["macro_f1"]) for s in ALL_SEEDS]
        vals_fg = [float(by_sd[s]["false_good"]) for s in ALL_SEEDS]
        vals_fgr = [float(by_sd[s]["false_good_rate"]) for s in ALL_SEEDS]
        vals_fb = [float(by_sd[s]["false_bad"]) for s in ALL_SEEDS]
        vals_ex = [float(by_sd[s]["excl_bg13_accuracy"]) for s in ALL_SEEDS]
        agg_3seed[fam] = {
            "model_count": by_sd[42]["model_count"],
            "accuracy_mean": float(np.mean(vals_acc)),
            "accuracy_sd": _sample_sd(vals_acc),
            "macro_f1_mean": float(np.mean(vals_f1)),
            "macro_f1_sd": _sample_sd(vals_f1),
            "false_good_mean": float(np.mean(vals_fg)),
            "false_good_rate_mean": float(np.mean(vals_fgr)),
            "false_bad_mean": float(np.mean(vals_fb)),
            "excl_bg13_accuracy_mean": float(np.mean(vals_ex)),
            "routed_fraction_mean": float(
                np.mean([float(by_sd[s]["routed_fraction"]) for s in ALL_SEEDS])
            ),
        }

    # Flat CSV rows
    csv_rows: list[dict[str, object]] = []
    for fam in (
        "seedra",
        "seedra_routed_maxvit",
        "seedra_avg_maxvit",
        "maxvit",
        "convnext",
        "convnext_routed_maxvit",
        "convnext_avg_maxvit",
    ):
        for sd in ALL_SEEDS:
            m = per_seed[fam][sd]
            role = "exploratory_seed42" if sd == 42 else f"replication_seed{sd}"
            csv_rows.append({"system": fam, "seed": str(sd), "role": role, **m})
    for ek, em in ensembles.items():
        csv_rows.append({"system": ek, "seed": "42_43_44", "role": "ensemble_3seed", **em})
    for rk, rm in four_ckpt_replay.items():
        csv_rows.append({"system": rk, "seed": "42_43_44+m42", "role": "four_ckpt_replay", **rm})

    csv_buf = io.StringIO()
    cw = csv.DictWriter(csv_buf, fieldnames=list(csv_rows[0].keys()))
    cw.writeheader()
    cw.writerows(csv_rows)
    with runs.atomic(results_root / "summary.csv") as tmp:
        tmp.write_text(csv_buf.getvalue(), encoding="utf-8")

    summary_doc = {
        "schema": 1,
        "study": "maxvit_quality_routing_replication_224",
        "cohort": "internal_development_validation_only",
        "development_only_disclosure": (
            "The conditional licensed-Usta quality routing rule was suggested by prior 757-image "
            "validation outcomes. Seed 42 is exploratory; MaxViT seeds 43 and 44 test training "
            "variability on the same 757 validation images. Independent generalization remains open."
        ),
        "generated_utc": _utc(),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "code_digest": code_digest(root),
        "saved_prediction_replay": replay,
        "references": {
            f"{k[0]}@s{k[1]}": {x: y for x, y in v.items() if x != "results_dir_abs"}
            for k, v in refs.items()
        },
        "replicated_maxvit_fits": {
            f"{MODEL_KEY}@s{sd}": {x: y for x, y in v.items() if x != "results_dir_abs"}
            for sd, v in rep_slots.items()
        },
        "per_seed": {
            fam: {str(sd): m for sd, m in by_sd.items()} for fam, by_sd in per_seed.items()
        },
        "aggregates_3seed": agg_3seed,
        "ensembles_6ckpt_and_3ckpt": ensembles,
        "four_checkpoint_replay_separate": four_ckpt_replay,
        "paired_contrasts": contrasts,
    }
    runs.put_json(results_root / "summary.json", summary_doc)

    # Render concise, transparent Markdown report
    def _row_md(label: str, m: dict[str, object]) -> str:
        return (
            f"| {label} | {m['model_count']} | {m['routed_count']} ({m['routed_fraction'] * 100:.1f}%) | "
            f"{m['correct']}/757 ({m['accuracy'] * 100:.2f}%) | {m['macro_f1'] * 100:.2f}% | "
            f"{m['false_good']}/{m['defective_total']} ({m['false_good_rate'] * 100:.2f}%) | "
            f"{m['false_bad']}/{m['good_total']} ({m['false_bad_rate'] * 100:.2f}%) | "
            f"{m['red_good_correct']}/48 | {m['red_bad_correct']}/81 | "
            f"{m['bg13_correct']}/93 | {m['excl_bg13_correct']}/664 ({m['excl_bg13_accuracy'] * 100:.2f}%, F1 {m['excl_bg13_macro_f1'] * 100:.2f}%) |"
        )

    def _tgt_md(name: str, tgt: dict[str, object], boot: dict[str, object]) -> str:
        verdict = "MET" if tgt["target_met"] else "NOT MET"
        a = tgt["accuracy_gain_ge_2pp"]
        f = tgt["macro_f1_no_decline"]
        fg = tgt["false_good_rate_no_increase"]
        return (
            f"- **{name}: `{verdict}`** — "
            f"ΔAcc `{a['delta_pp']:+.4f} pp` (`{'PASS' if a['passed'] else 'FAIL'}`, "
            f"95% CI `[{boot['accuracy_ci95'][0] * 100:+.2f}, {boot['accuracy_ci95'][1] * 100:+.2f}] pp`), "
            f"ΔMacro-F1 `{f['delta'] * 100:+.4f} pp` (`{'PASS' if f['passed'] else 'FAIL'}`, "
            f"95% CI `[{boot['macro_f1_ci95'][0] * 100:+.2f}, {boot['macro_f1_ci95'][1] * 100:+.2f}] pp`), "
            f"ΔDefective-as-Good Rate `{fg['delta'] * 100:+.4f} pp` (`{'PASS' if fg['passed'] else 'FAIL'}`)"
        )

    lines = [
        "# SEEDRA — MaxViT-Tiny Conditional Quality Routing Replication (224 px, Development Validation)",
        "",
        "> **Scope & Disclosure:** Internal development validation ONLY (`classification_v4_burst_70_15_15`, `n=757`, 32 groups). The fixed licensed-Usta routing rule was suggested by prior 757-image validation outcomes. **Seed 42 is exploratory; MaxViT seeds 43 and 44 test training variability on the same 757 validation images.** Independent generalization remains open. No internal test or external photo access.",
        "> **Fixed Rule:** Keep base model crop & license. If and only if base joint argmax is `2` or `3` (predicted licensed Usta), sum MaxViT bad-class probabilities (`p[1]+p[3]+p[5]+p[7]`) and assign `3` (bad) if `> 0.5`, else `2` (good). Never route by truth, colour, group, wave, filename, or confidence.",
        "",
        "## 1. Development Target Checks (Unrounded vs Same Base Models)",
        _tgt_md(
            "All 3 Matched Pairs (42–44: SEEDRA+MaxViT vs SEEDRA)",
            contrasts["seedra_routed_vs_seedra_all3"]["targets"],
            contrasts["seedra_routed_vs_seedra_all3"]["bootstrap"],
        ),
        _tgt_md(
            "Replication Pairs Only (43–44: SEEDRA+MaxViT vs SEEDRA)",
            contrasts["seedra_routed_vs_seedra_rep43_44"]["targets"],
            contrasts["seedra_routed_vs_seedra_rep43_44"]["bootstrap"],
        ),
        _tgt_md(
            "6-Checkpoint Ensemble (3-SEEDRA + 3-MaxViT vs 3-SEEDRA)",
            contrasts["seedra_ens3_routed_maxvit_ens3_vs_seedra_ens3"]["targets"],
            contrasts["seedra_ens3_routed_maxvit_ens3_vs_seedra_ens3"]["bootstrap"],
        ),
        _tgt_md(
            "4-Checkpoint Replay (3-SEEDRA + MaxViT 42 only vs 3-SEEDRA; separate)",
            contrasts["seedra_ens3_routed_maxvit_42_only_vs_seedra_ens3"]["targets"],
            contrasts["seedra_ens3_routed_maxvit_42_only_vs_seedra_ens3"]["bootstrap"],
        ),
        "",
        "## 2. Primary Matched-Seed Comparison (42 Exploratory; 43 & 44 Replications)",
        "| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |",
        "|---|---:|---|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for sd, tag in ((42, "Exploratory s42"), (43, "Replication s43"), (44, "Replication s44")):
        lines.append(_row_md(f"**{tag} — SEEDRA alone**", per_seed["seedra"][sd]))
        lines.append(
            _row_md(f"**{tag} — SEEDRA + MaxViT (routed)**", per_seed["seedra_routed_maxvit"][sd])
        )
        lines.append(
            _row_md(f"{tag} — SEEDRA + MaxViT (equal avg)", per_seed["seedra_avg_maxvit"][sd])
        )
        lines.append(_row_md(f"{tag} — MaxViT alone", per_seed["maxvit"][sd]))
        lines.append(_row_md(f"{tag} — ConvNeXt alone", per_seed["convnext"][sd]))
        lines.append(
            _row_md(f"{tag} — ConvNeXt + MaxViT (routed)", per_seed["convnext_routed_maxvit"][sd])
        )
        lines.append(
            _row_md(f"{tag} — ConvNeXt + MaxViT (equal avg)", per_seed["convnext_avg_maxvit"][sd])
        )

    lines.extend(
        [
            "",
            "### Matched-Seed Paired Differences (Routed − Base SEEDRA) & Per-Group Wins/Losses",
            "| Seed (Role) | Δ Correct | Δ Acc (pp) | Δ Macro-F1 (pp) | Δ Bad→Good | Δ Good→Bad | Fixed / Lost | Group W / L / T | Changed Groups (Δ) |",
            "|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for sd, role in ((42, "Exploratory"), (43, "Replication"), (44, "Replication")):
        b = per_seed["seedra"][sd]
        n = per_seed["seedra_routed_maxvit"][sd]
        gd = contrasts["seedra_routed_vs_seedra_all3"]["per_seed_group_diff"][str(sd)]
        chg = (
            ", ".join(f"`{g['group']}`({g['delta_correct']:+d})" for g in gd["changed_groups"])
            or "none"
        )
        lines.append(
            f"| s{sd} ({role}) | {int(n['correct']) - int(b['correct']):+d} | "
            f"{(float(n['accuracy']) - float(b['accuracy'])) * 100:+.2f} | "
            f"{(float(n['macro_f1']) - float(b['macro_f1'])) * 100:+.2f} | "
            f"{int(n['false_good']) - int(b['false_good']):+d} | "
            f"{int(n['false_bad']) - int(b['false_bad']):+d} | "
            f"+{gd['samples_fixed']} / −{gd['samples_lost']} | "
            f"{gd['group_wins']} / {gd['group_losses']} / {gd['group_ties']} | {chg} |"
        )

    lines.extend(
        [
            "",
            "### Three-Seed Means ± SD (Seeds 42, 43, 44)",
            "| System Family | Models | Routed | Mean Joint Acc ± SD | Mean Macro-F1 ± SD | Mean Bad→Good (/250) | Mean Good→Bad (/507) | Mean Excl `bg13` Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam, lbl in (
        ("seedra", "**SEEDRA alone (reference)**"),
        ("seedra_routed_maxvit", "**SEEDRA + MaxViT (routed)**"),
        ("seedra_avg_maxvit", "SEEDRA + MaxViT (equal avg)"),
        ("maxvit", "MaxViT alone"),
        ("convnext", "ConvNeXt alone"),
        ("convnext_routed_maxvit", "ConvNeXt + MaxViT (routed)"),
        ("convnext_avg_maxvit", "ConvNeXt + MaxViT (equal avg)"),
    ):
        a = agg_3seed[fam]
        lines.append(
            f"| {lbl} | {a['model_count']} | {a['routed_fraction_mean'] * 100:.1f}% | "
            f"{a['accuracy_mean'] * 100:.2f}% ± {a['accuracy_sd'] * 100:.2f}% | "
            f"{a['macro_f1_mean'] * 100:.2f}% ± {a['macro_f1_sd'] * 100:.2f}% | "
            f"{a['false_good_mean']:.2f} ({a['false_good_rate_mean'] * 100:.2f}%) | "
            f"{a['false_bad_mean']:.2f} | {a['excl_bg13_accuracy_mean'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Multi-Seed Ensembles (3 & 6 Independent Checkpoints)",
            "| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |",
            "|---|---:|---|---:|---:|---|---|---:|---:|---:|---|",
            _row_md("3-SEEDRA ensemble", ensembles["seedra_ens3"]),
            _row_md("3-MaxViT ensemble", ensembles["maxvit_ens3"]),
            _row_md("3-ConvNeXt ensemble", ensembles["convnext_ens3"]),
            _row_md(
                "**3-SEEDRA routed with 3-MaxViT (6 ckpts)**",
                ensembles["seedra_ens3_routed_maxvit_ens3"],
            ),
            _row_md(
                "3-SEEDRA equal-avg with 3-MaxViT (6 ckpts)",
                ensembles["seedra_ens3_avg_maxvit_ens3"],
            ),
            _row_md(
                "3-ConvNeXt routed with 3-MaxViT (6 ckpts)",
                ensembles["convnext_ens3_routed_maxvit_ens3"],
            ),
            _row_md(
                "3-ConvNeXt equal-avg with 3-MaxViT (6 ckpts)",
                ensembles["convnext_ens3_avg_maxvit_ens3"],
            ),
        ]
    )
    gd_ens6 = contrasts["seedra_ens3_routed_maxvit_ens3_vs_seedra_ens3"]["group_diff"]
    chg_ens6 = (
        ", ".join(f"`{g['group']}`({g['delta_correct']:+d})" for g in gd_ens6["changed_groups"])
        or "none"
    )
    lines.append(
        f"- **6-ckpt ensemble vs 3-SEEDRA group diff:** fixed `+{gd_ens6['samples_fixed']}`, "
        f"lost `-{gd_ens6['samples_lost']}` (net `{gd_ens6['net_samples']:+d}`); "
        f"groups W/L/T `{gd_ens6['group_wins']}/{gd_ens6['group_losses']}/{gd_ens6['group_ties']}` ({chg_ens6})."
    )

    gd_4c = contrasts["seedra_ens3_routed_maxvit_42_only_vs_seedra_ens3"]["group_diff"]
    chg_4c = (
        ", ".join(f"`{g['group']}`({g['delta_correct']:+d})" for g in gd_4c["changed_groups"])
        or "none"
    )
    lines.extend(
        [
            "",
            "### Separate Four-Checkpoint Replay (3 SEEDRA + Single MaxViT Seed 42 Only — NOT Three Independent MaxViT Runs)",
            "| System | Models | Routed | Joint Acc | Macro-F1 | Bad→Good (/250) | Good→Bad (/507) | Red Good | Red Bad | `bg13` | Excl `bg13` (/664) |",
            "|---|---:|---|---:|---:|---|---|---:|---:|---:|---|",
            _row_md(
                "3-SEEDRA routed with MaxViT 42 only (4 ckpts)",
                four_ckpt_replay["seedra_ens3_routed_maxvit_42_only"],
            ),
            _row_md(
                "3-ConvNeXt routed with MaxViT 42 only (4 ckpts)",
                four_ckpt_replay["convnext_ens3_routed_maxvit_42_only"],
            ),
            (
                f"- **4-ckpt replay vs 3-SEEDRA group diff:** fixed `+{gd_4c['samples_fixed']}`, "
                f"lost `-{gd_4c['samples_lost']}` (net `{gd_4c['net_samples']:+d}`); "
                f"groups W/L/T `{gd_4c['group_wins']}/{gd_4c['group_losses']}/{gd_4c['group_ties']}` ({chg_4c})."
            ),
            "",
            "## 4. Reproduction Instructions",
            "```bash",
            "python scripts/studies/maxvit_routing_replication.py --dry-run",
            "python scripts/studies/maxvit_routing_replication.py",
            "python scripts/studies/maxvit_routing_replication.py --report-only",
            "```",
        ]
    )
    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = results_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Package single compact review ZIP (excluding weights, images, and test IDs)
    salt = fingerprint(["seedra_maxvit_routing_224_anon", code_digest(root)])[:16]
    git_info, git_diff = _git_provenance(root)
    dec_buf = io.StringIO()
    dec_fields = [
        "anon_id",
        "group",
        "wave",
        "truth",
        "red_a_gt_20",
        *[f"seedra_s{s}" for s in ALL_SEEDS],
        *[f"maxvit_s{s}" for s in ALL_SEEDS],
        *[f"seedra_routed_s{s}" for s in ALL_SEEDS],
        *[f"seedra_routed_flag_s{s}" for s in ALL_SEEDS],
        *[f"convnext_s{s}" for s in ALL_SEEDS],
        *[f"convnext_routed_s{s}" for s in ALL_SEEDS],
        "seedra_ens3",
        "maxvit_ens3",
        "seedra_ens3_routed_maxvit_ens3",
        "seedra_ens3_routed_maxvit_ens3_flag",
        "seedra_ens3_routed_maxvit_42_only",
        "seedra_ens3_routed_maxvit_42_only_flag",
    ]
    dw = csv.DictWriter(dec_buf, fieldnames=dec_fields)
    dw.writeheader()
    for sid in val_ids:
        row_d: dict[str, object] = {
            "anon_id": fingerprint([salt, sid])[:16],
            "group": str(groups.get(sid, sid)),
            "wave": str(dev_waves.get(sid, "unknown")),
            "truth": int(truth_by_id[sid]),
            "red_a_gt_20": int(red_by_id[sid]),
            "seedra_ens3": int(pr_s3[sid]),
            "maxvit_ens3": int(pr_m3[sid]),
            "seedra_ens3_routed_maxvit_ens3": int(pr_s3_m3[sid]),
            "seedra_ens3_routed_maxvit_ens3_flag": int(rt_s3_m3[sid]),
            "seedra_ens3_routed_maxvit_42_only": int(pr_s3_m42[sid]),
            "seedra_ens3_routed_maxvit_42_only_flag": int(rt_s3_m42[sid]),
        }
        for s in ALL_SEEDS:
            row_d[f"seedra_s{s}"] = int(preds_map[("seedra", s)][sid])
            row_d[f"maxvit_s{s}"] = int(preds_map[("maxvit", s)][sid])
            row_d[f"seedra_routed_s{s}"] = int(preds_map[("seedra_routed_maxvit", s)][sid])
            row_d[f"seedra_routed_flag_s{s}"] = int(routed_map[("seedra_routed_maxvit", s)][sid])
            row_d[f"convnext_s{s}"] = int(preds_map[("convnext", s)][sid])
            row_d[f"convnext_routed_s{s}"] = int(preds_map[("convnext_routed_maxvit", s)][sid])
        dw.writerow(row_d)

    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "probabilities/routed_decisions_val.csv": dec_buf.getvalue().encode("utf-8"),
        "code/maxvit_routing_replication.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }

    # Include full-precision per-image probabilities with group IDs for all 9 models!
    all_runs_meta: list[tuple[str, int, Path]] = [
        *[
            (arm, sd, Path(str(refs[(arm, sd)]["results_dir_abs"])))
            for sd in ALL_SEEDS
            for arm in ("seedra", "convnext_tiny")
        ],
        (MODEL_KEY, 42, Path(str(refs[(MODEL_KEY, 42)]["results_dir_abs"]))),
        *[(MODEL_KEY, sd, Path(str(rep_slots[sd]["results_dir_abs"]))) for sd in REPLICATION_SEEDS],
    ]
    for arm, sd, rdir in all_runs_meta:
        vm = json.loads((rdir / "val_metrics.json").read_text())
        entries[f"probabilities/seed_{sd}/{arm}_val_probs.csv"] = _write_full_precision_probs_csv(
            vm["records"], groups, dev_waves, salt
        ).encode("utf-8")
        for fn in ("metadata.json", "config.yaml", "epoch_log.csv", "history.json"):
            fp = rdir / fn
            if fp.is_file():
                entries[f"per_run/seed_{sd}/{arm}/{fn}"] = _scrub(fp.read_text(), root).encode(
                    "utf-8"
                )

    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "study": "maxvit_quality_routing_replication_224", "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"review ZIP sanitization failed: {zchk['errors']}")

    return {
        "report": str(report_path.relative_to(root))
        if report_path.is_relative_to(root)
        else str(report_path),
        "summary_csv": str((results_root / "summary.csv").relative_to(root))
        if results_root.is_relative_to(root)
        else str(results_root / "summary.csv"),
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/maxvit_routing_replication.py",
        description="Reproduce saved MaxViT routing comparison and train/evaluate MaxViT seeds 43 & 44.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Read-only replay, tests, and fit plan"
    )
    parser.add_argument(
        "--replay-only", action="store_true", help="Run saved-prediction replay + tests only"
    )
    parser.add_argument(
        "--report-only", action="store_true", help="Build final report/ZIP from completed fits"
    )
    parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--zip-path", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    models_root = (
        args.models_dir.resolve()
        if args.models_dir is not None
        else confined(root, DEFAULT_MODELS_REL)
    )
    results_root = (
        args.results_dir.resolve()
        if args.results_dir is not None
        else confined(root, DEFAULT_RESULTS_REL)
    )
    out_zip = (
        args.zip_path.resolve() if args.zip_path is not None else confined(root, DEFAULT_ZIP_REL)
    )
    if out_zip == confined(root, "no-upload/seedra-224-review.zip"):
        raise SystemExit("error: refusing to overwrite shared no-upload/seedra-224-review.zip")

    _, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(root)
    assert split_fp == SPLIT_FINGERPRINT
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    val_id_set = set(val_ids)
    test_ids = {s for s, p in mapping.items() if p == "test"}
    index_fp = fingerprint(index)
    assert len(val_ids) == TARGET_VAL

    refs, probs, truth_by_id = verify_all_existing_references(
        root, expected_val_ids=val_id_set, verify_ckpt_hash=True
    )
    red_by_id = _red_mask_by_id(root, val_ids)
    replay = run_saved_prediction_replay(
        root,
        probs=probs,
        truth_by_id=truth_by_id,
        groups=groups,
        red_by_id=red_by_id,
        val_ids=val_ids,
    )

    if args.replay_only:
        print(json.dumps({"mode": "replay_only", "writes": False, "replay": replay}, indent=2))
        return 0

    wchk = check_encoder_weights(root, MODEL_KEY, verify_hash=True)
    rep_slots = {
        sd: _verify_replicated_maxvit_slot(
            root,
            sd,
            models_root=models_root,
            results_root=results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
            expected_val_ids=val_id_set,
            verify_ckpt_hash=True,
        )
        for sd in REPLICATION_SEEDS
    }
    guard_errors = [
        f"seed {sd}: {st['guard_error']}" for sd, st in rep_slots.items() if not st["guard_ok"]
    ]

    if args.dry_run:
        out = {
            "mode": "maxvit_routing_replication_dry_run",
            "writes": False,
            "ready": bool(wchk["available"] and not guard_errors and replay["exact_match"]),
            "guard_errors": guard_errors,
            "launch_command": "python scripts/studies/maxvit_routing_replication.py",
            "split_version": SPLIT_VERSION,
            "split_fingerprint": split_fp,
            "split_counts": {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": len(test_ids)},
            "native_index_sha256": index_fp,
            "encoder_weights": wchk,
            "recipe": _maxvit_policy(43).to_dict() | {"seeds_to_train": list(REPLICATION_SEEDS)},
            "verified_existing_references": {
                f"{k[0]}@s{k[1]}": {
                    "run_id": v["run_id"],
                    "best_sha256": v["best_sha256"],
                    "val_correct": v["val_correct"],
                    "val_macro_f1": v["val_macro_f1"],
                }
                for k, v in refs.items()
            },
            "planned_fits": [
                {k: v for k, v in rep_slots[sd].items() if k != "results_dir_abs"}
                for sd in REPLICATION_SEEDS
            ],
            "runtime_estimate": _estimate_two_fit_runtime(root),
            "expected_report": str((results_root / "REPORT.md").relative_to(root))
            if results_root.is_relative_to(root)
            else str(results_root / "REPORT.md"),
            "expected_review_zip": str(out_zip.relative_to(root))
            if out_zip.is_relative_to(root)
            else str(out_zip),
            "saved_prediction_replay": replay,
        }
        print(json.dumps(out, indent=2))
        return 0

    if guard_errors:
        raise SystemExit("error: guard check failed: " + "; ".join(guard_errors))
    if not wchk["available"] and not args.report_only:
        raise SystemExit(
            f"error: missing pinned weights for {MODEL_KEY}; fetch with: {wchk['fetch_command']}"
        )

    train_summaries: dict[str, object] = {}
    if not args.report_only:
        for sd in REPLICATION_SEEDS:
            m_base, r_base, z_single = _seed_dirs(
                root, sd, models_root=models_root, results_root=results_root
            )
            pol = _maxvit_policy(sd)
            # Explicitly pass models_base, results_base, AND zip_path so no-upload/seedra-224-review.zip
            # is never touched! run_queue skips already-completed fits and resumes interrupted ones.
            train_summaries[f"seed_{sd}"] = run_queue(
                root,
                model_keys=[MODEL_KEY],
                policy=pol,
                dry_run=False,
                smoke=False,
                resume_only=False,
                evaluate_only=False,
                models_base=m_base,
                results_base=r_base,
                zip_path=z_single,
            )

    # Re-verify completed replication fits and load their validation probabilities by sample_id!
    rep_slots = {
        sd: _verify_replicated_maxvit_slot(
            root,
            sd,
            models_root=models_root,
            results_root=results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
            expected_val_ids=val_id_set,
            verify_ckpt_hash=True,
        )
        for sd in REPLICATION_SEEDS
    }
    for sd in REPLICATION_SEEDS:
        st = rep_slots[sd]
        if not st["guard_ok"] or st["status"] != "completed":
            raise SystemExit(
                f"error: MaxViT seed {sd} not completed cleanly (status={st['status']!r}, err={st['guard_error']})"
            )
        pm_sd, tr_sd = _load_probs_by_id(
            Path(str(st["results_dir_abs"])) / "val_metrics.json", val_id_set
        )
        if tr_sd != truth_by_id:
            raise SystemExit(f"error: truth mismatch in replicated MaxViT seed {sd}")
        probs[(MODEL_KEY, sd)] = pm_sd

    pkg = build_final_report_and_zip(
        root,
        refs=refs,
        rep_slots=rep_slots,
        probs=probs,
        truth_by_id=truth_by_id,
        groups=groups,
        dev_waves=dev_waves,
        red_by_id=red_by_id,
        val_ids=val_ids,
        test_ids=test_ids,
        replay=replay,
        results_root=results_root,
        out_zip=out_zip,
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "trained": {k: v.get("validation_summary") for k, v in train_summaries.items()},
                **pkg,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
