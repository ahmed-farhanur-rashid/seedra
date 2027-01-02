#!/usr/bin/env python3
"""Controlled MaxViT-Tiny backbone-LR stability study (2.5e-5 -> 1.25e-5, seeds 42-44) at 224 px.

Single controlled intervention: reduce MaxViT-Tiny peak backbone LR from 2.5e-5 to 1.25e-5 while
keeping head LR at 5e-4 and every other hyperparameter, seed, split, cache, augmentation, weighting,
CAM schedule, and fixed 3-SEEDRA base ensemble identical.

Reuses all 6 existing references read-only (3 original SEEDRA + 3 original MaxViT @ 2.5e-5).
Works directly from a clean repository clone without `no-upload/`.

Usage:
    python scripts/studies/maxvit_lr_stability.py --dry-run    # Read-only replay + tests + plan
    python scripts/studies/maxvit_lr_stability.py              # Train/resume seeds 42-44 + report
    python scripts/studies/maxvit_lr_stability.py --replay-only
    python scripts/studies/maxvit_lr_stability.py --report-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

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
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from seedra.data.augment import AugmentPolicy, compute_joint_class_weights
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
from seedra.models.revised_seedra import (
    RgbModel,
    build_model_config,
    get_model_spec,
    optimizer_for_rgb_model,
)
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
    make_cosine_lr_scheduler,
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

MODEL_KEY = "maxvit_tiny_tf_224"
ALL_SEEDS: tuple[int, ...] = (42, 43, 44)
ORIG_BACKBONE_LR = DEFAULT_BACKBONE_LR  # 2.5e-5
NEW_BACKBONE_LR = 1.25e-5
HEAD_LR = DEFAULT_HEAD_LR  # 5e-4

STUDY_CAMPAIGN_ID = "seedra_224_maxvit_lr125e5_stability_v1"
DEFAULT_MODELS_REL = "models/ablations/maxvit_lr_stability_224"
DEFAULT_RESULTS_REL = "results/ablations/maxvit_lr_stability_224"
DEFAULT_ZIP_REL = "outputs/reviews/seedra-224-maxvit-lr-stability-review.zip"

EXPECTED_MAXVIT_42_RUN_ID = "maxvit_tiny_tf_224-a99bd88517ec"
EXPECTED_MAXVIT_42_BEST_SHA256 = "5f05b6c2c53aec56d4d9674185830d48acd3a1a621b7a2296bcd64f4328dd7ed"
EXPECTED_MAXVIT_REP_CODE_DIGEST = "308d574d5e54149c9344d8762bfdda6c8ea485a7ad6dd954379622910109d74f"

# Exact locked Section 1 reference counts & metrics on fixed 3-SEEDRA base
EXPECTED_SECTION1_TABLE: dict[str, dict[str, int]] = {
    "seedra_alone": {"correct": 677, "fg": 18, "fb": 54},
    "orig_maxvit_42": {"correct": 703, "fg": 20, "fb": 26},
    "orig_maxvit_43": {"correct": 691, "fg": 46, "fb": 12},
    "orig_maxvit_44": {"correct": 679, "fg": 16, "fb": 54},
    "orig_maxvit_mean3": {"correct": 691, "fg": 18, "fb": 40},
    "orig_maxvit_majority3_expl": {"correct": 705, "fg": 20, "fb": 24},
}
EXPECTED_ORIG_MEAN3_F1_DISPLAY = "0.8974611765"
EXPECTED_ORIG_MEAN3_EXCL_BG13 = 632
EXPECTED_ORIG_PER_SEED_ACC_SD_PP_ROUND3 = 1.585
EXPECTED_ROUTED_COUNT = 233

# Locked Section 3 development decision criteria (primary: new 6-checkpoint probability mean)
TARGET_MIN_CORRECT = 697
TARGET_MAX_FALSE_GOOD = 18


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _orig_maxvit_policy(seed: int) -> TrainingPolicy:
    return TrainingPolicy(
        augment=AugmentPolicy(),
        class_weights=True,
        cosine_cam=True,
        mask_loss=True,
        epochs=DEFAULT_EPOCHS,
        patience=DEFAULT_PATIENCE,
        cam_epochs=DEFAULT_CAM_EPOCHS,
        backbone_lr=ORIG_BACKBONE_LR,
        head_lr=HEAD_LR,
        size=DEFAULT_SIZE,
        seed=int(seed),
        workers=DEFAULT_WORKERS,
        effective_batch=DEFAULT_EFFECTIVE_BATCH,
        batch_override=DEFAULT_BATCH,
        accum_override=DEFAULT_ACCUM,
    )


def _new_maxvit_policy(seed: int) -> TrainingPolicy:
    """Single controlled intervention: backbone_lr 2.5e-5 -> 1.25e-5; all else identical."""
    return TrainingPolicy(
        augment=AugmentPolicy(),
        class_weights=True,
        cosine_cam=True,
        mask_loss=True,
        epochs=DEFAULT_EPOCHS,
        patience=DEFAULT_PATIENCE,
        cam_epochs=DEFAULT_CAM_EPOCHS,
        backbone_lr=NEW_BACKBONE_LR,
        head_lr=HEAD_LR,
        size=DEFAULT_SIZE,
        seed=int(seed),
        workers=DEFAULT_WORKERS,
        effective_batch=DEFAULT_EFFECTIVE_BATCH,
        batch_override=DEFAULT_BATCH,
        accum_override=DEFAULT_ACCUM,
    )


def _policy_diff(seed: int = 42) -> dict[str, dict[str, object]]:
    """Exact field-by-field diff between original and new TrainingPolicy."""
    old_d = _orig_maxvit_policy(seed).to_dict()
    new_d = _new_maxvit_policy(seed).to_dict()
    diff: dict[str, dict[str, object]] = {}
    for k in sorted(set(old_d) | set(new_d)):
        if old_d.get(k) != new_d.get(k):
            diff[k] = {"original": old_d.get(k), "new": new_d.get(k)}
    return diff


def _seed_dirs(
    root: Path, seed: int, *, models_root: Path, results_root: Path
) -> tuple[Path, Path, Path]:
    m_base = models_root / f"seed_{seed}"
    r_base = results_root / f"seed_{seed}"
    z_single = root / "outputs/reviews" / f"_maxvit_lr125e5_seed_{seed}_internal.zip"
    return m_base, r_base, z_single


def _check_output_isolation(
    root: Path, models_root: Path, results_root: Path, out_zip: Path
) -> None:
    """Refuse any path overlapping historical runs or protected review archives."""
    c2_models, c2_results = campaign2_reference_bases(root)
    forbidden_dirs = {
        confined(root, "models"),
        confined(root, "models/main"),
        c2_models,
        confined(root, "models/ablations"),
        confined(root, "models/ablations/verification_224"),
        confined(root, "models/ablations/maxvit_replication_224"),
        confined(root, "results"),
        confined(root, "results/main"),
        c2_results,
        confined(root, "results/ablations"),
        confined(root, "results/ablations/verification_224"),
        confined(root, "results/ablations/maxvit_replication_224"),
    }
    if models_root.resolve() in forbidden_dirs:
        raise ValueError(f"models_root collides with protected directory: {models_root}")
    if results_root.resolve() in forbidden_dirs:
        raise ValueError(f"results_root collides with protected directory: {results_root}")
    forbidden_zips = {
        confined(root, "no-upload/seedra-224-review.zip"),
        confined(root, "no-upload/seedra-224-verification-review.zip"),
        confined(root, "no-upload/seedra-224-maxvit-routing-review.zip"),
        confined(root, "outputs/reviews/seedra-224-maxvit-routing-review.zip"),
    }
    if out_zip.resolve() in forbidden_zips:
        raise ValueError(f"out_zip collides with protected review archive: {out_zip}")


def _load_probs_by_id(
    val_metrics_path: Path, expected_val_ids: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Load full-precision 8-class validation probabilities keyed strictly by unique sample_id."""
    doc = json.loads(val_metrics_path.read_text(encoding="utf-8"))
    if doc.get("split_fingerprint") != SPLIT_FINGERPRINT:
        raise ValueError(f"split fingerprint mismatch in {val_metrics_path}")
    if doc.get("vocabulary") != vocabulary():
        raise ValueError(f"class vocabulary mismatch in {val_metrics_path}")
    probs: dict[str, np.ndarray] = {}
    truth: dict[str, int] = {}
    for rec in doc.get("records", []):
        sid = str(rec["sample_id"])
        if sid in probs:
            raise ValueError(f"duplicate sample_id {sid} in {val_metrics_path}")
        p = np.asarray(rec["probability"], dtype=np.float64)
        if p.shape != (8,) or not np.isfinite(p).all():
            raise ValueError(f"invalid probability vector for {sid} in {val_metrics_path}")
        probs[sid] = p
        truth[sid] = int(rec["truth"])
    if set(probs) != expected_val_ids:
        missing = len(expected_val_ids - set(probs))
        extra = len(set(probs) - expected_val_ids)
        raise ValueError(
            f"sample_id set mismatch in {val_metrics_path}: missing={missing}, extra={extra}"
        )
    return probs, truth


def _verify_orig_maxvit_slot(
    root: Path, seed: int, *, expected_val_ids: set[str], verify_ckpt_hash: bool = True
) -> dict[str, object]:
    """Read-only verification of original MaxViT-Tiny (backbone_lr=2.5e-5) for seeds 42, 43, 44."""
    if seed == 42:
        c2_models, c2_results = campaign2_reference_bases(root)
        res_dir = c2_results / MODEL_KEY
        hf_dir = c2_models / MODEL_KEY
        exp_digest = EXPECTED_CAMPAIGN2_CODE_DIGEST
    else:
        res_dir = confined(
            root, f"results/ablations/maxvit_replication_224/seed_{seed}/{MODEL_KEY}"
        )
        hf_dir = confined(root, f"models/ablations/maxvit_replication_224/seed_{seed}/{MODEL_KEY}")
        exp_digest = EXPECTED_MAXVIT_REP_CODE_DIGEST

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
            errors.append(f"missing original MaxViT s{seed} file: {req.relative_to(root)}")
    if errors:
        return {"ok": False, "arm_key": MODEL_KEY, "seed": seed, "errors": errors}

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
    if seed == 42 and meta.get("id") != EXPECTED_MAXVIT_42_RUN_ID:
        errors.append(f"run_id {meta.get('id')!r} != {EXPECTED_MAXVIT_42_RUN_ID!r}")
    if ident.get("campaign") != EXPECTED_CAMPAIGN2_CAMPAIGN:
        errors.append(f"campaign {ident.get('campaign')!r} != {EXPECTED_CAMPAIGN2_CAMPAIGN!r}")
    if ident.get("code_digest") != exp_digest:
        errors.append(f"code_digest {ident.get('code_digest')!r} != {exp_digest!r}")
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("split_fingerprint mismatch")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append("native_cache mismatch")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or tr_d.get("seed") != seed:
        errors.append(f"size/seed mismatch: {dt_d.get('size')}/{tr_d.get('seed')}")
    if not math.isclose(float(tr_d.get("backbone_lr", -1)), ORIG_BACKBONE_LR, rel_tol=1e-9):
        errors.append(
            f"expected original backbone_lr {ORIG_BACKBONE_LR}, got {tr_d.get('backbone_lr')}"
        )
    if not math.isclose(float(tr_d.get("lr", -1)), HEAD_LR, rel_tol=1e-9):
        errors.append(f"expected head_lr {HEAD_LR}, got {tr_d.get('lr')}")
    if not tp_d.get("class_weights"):
        errors.append("class_weights not enabled in training_policy")
    if aug_d.get("fg_hue_lab_deg") is not None or aug_d.get("quality_cf_chroma"):
        errors.append("unexpected colour-transfer augmentation in original reference")

    best_sha = arts.get("best")
    if seed == 42 and best_sha != EXPECTED_MAXVIT_42_BEST_SHA256:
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
        "seed": seed,
        "backbone_lr": ORIG_BACKBONE_LR,
        "mode": "reuse_reference",
        "run_id": meta.get("id"),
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


def _verify_new_maxvit_slot(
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
    """Check status & identity compatibility of one new MaxViT-Tiny (backbone_lr=1.25e-5) fit."""
    spec = get_model_spec(MODEL_KEY)
    pol = _new_maxvit_policy(seed)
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
        if saved_ident != expected_ident:
            guard_error = (
                f"incompatible identity in {res_dir}: code, split, seed, LR, policy, or pin changed"
            )
        else:
            st = json.loads(state_p.read_text()) if state_p.is_file() else {"status": "created"}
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
        "backbone_lr": NEW_BACKBONE_LR,
        "head_lr": HEAD_LR,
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


def verify_all_six_references(
    root: Path, *, expected_val_ids: set[str], verify_ckpt_hash: bool = True
) -> tuple[
    dict[tuple[str, int], dict[str, object]],
    dict[tuple[str, int], dict[str, np.ndarray]],
    dict[str, int],
]:
    """Read-only verification of all 6 reference fits: original SEEDRA (42-44) & original MaxViT (42-44)."""
    refs: dict[tuple[str, int], dict[str, object]] = {}
    probs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    truth_ref: dict[str, int] | None = None

    for sd in ALL_SEEDS:
        s_info = verify_reference_slot(
            root, "seedra", sd, expected_val_ids=expected_val_ids, verify_ckpt_hash=verify_ckpt_hash
        )
        if not s_info["ok"]:
            raise RuntimeError(f"reference seedra@s{sd} failed verification: {s_info['errors']}")
        refs[("seedra", sd)] = s_info
        pm_s, tr_s = _load_probs_by_id(
            Path(str(s_info["results_dir_abs"])) / "val_metrics.json", expected_val_ids
        )
        if truth_ref is None:
            truth_ref = tr_s
        elif tr_s != truth_ref:
            raise RuntimeError(f"truth mismatch in seedra@s{sd}")
        probs[("seedra", sd)] = pm_s

        m_info = _verify_orig_maxvit_slot(
            root, sd, expected_val_ids=expected_val_ids, verify_ckpt_hash=verify_ckpt_hash
        )
        if not m_info["ok"]:
            raise RuntimeError(
                f"reference orig_maxvit@s{sd} failed verification: {m_info['errors']}"
            )
        refs[("orig_maxvit", sd)] = m_info
        pm_m, tr_m = _load_probs_by_id(
            Path(str(m_info["results_dir_abs"])) / "val_metrics.json", expected_val_ids
        )
        if tr_m != truth_ref:
            raise RuntimeError(f"truth mismatch in orig_maxvit@s{sd}")
        probs[("orig_maxvit", sd)] = pm_m

    assert truth_ref is not None
    return refs, probs, truth_ref


# ---------------------------------------------------------------------------
# Pure prediction-only routing, ensembling & stability scoring (ID-joined)
# ---------------------------------------------------------------------------


def average_probs_by_id(prob_maps: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not prob_maps:
        raise ValueError("need at least one probability map")
    keys = set(prob_maps[0])
    for pm in prob_maps[1:]:
        if set(pm) != keys:
            raise ValueError("mismatched sample_id sets across probability maps")
    n = float(len(prob_maps))
    return {sid: sum(pm[sid] for pm in prob_maps) / n for sid in sorted(keys)}


def argmax_preds_by_id(prob_map: dict[str, np.ndarray]) -> dict[str, int]:
    return {sid: int(np.argmax(prob_map[sid])) for sid in sorted(prob_map)}


def bad_prob_from_vec(p: np.ndarray) -> float:
    return float(p[1] + p[3] + p[5] + p[7])


def apply_fixed_routing(
    base_probs_by_id: dict[str, np.ndarray],
    maxvit_probs_by_id: dict[str, np.ndarray],
) -> tuple[dict[str, int], dict[str, bool]]:
    """Replace ONLY quality on base predicted licensed Usta (2 or 3); bad iff sum(bad) > 0.5."""
    if set(base_probs_by_id) != set(maxvit_probs_by_id):
        raise ValueError("base and MaxViT probability maps have mismatched sample_id sets")
    preds: dict[str, int] = {}
    routed: dict[str, bool] = {}
    for sid in sorted(base_probs_by_id):
        bp = int(np.argmax(base_probs_by_id[sid]))
        if bp in (2, 3):
            preds[sid] = 3 if bad_prob_from_vec(maxvit_probs_by_id[sid]) > 0.5 else 2
            routed[sid] = True
        else:
            preds[sid] = bp
            routed[sid] = False
    return preds, routed


def apply_majority_vote_routing(
    base_probs_by_id: dict[str, np.ndarray],
    maxvit_prob_maps: list[dict[str, np.ndarray]],
) -> tuple[dict[str, int], dict[str, bool]]:
    """Exploratory majority vote across 3 MaxViT specialists on base predicted licensed Usta."""
    if len(maxvit_prob_maps) != 3:
        raise ValueError("majority vote expects exactly 3 specialist probability maps")
    keys = set(base_probs_by_id)
    for pm in maxvit_prob_maps:
        if set(pm) != keys:
            raise ValueError("mismatched sample_id sets for majority vote")
    preds: dict[str, int] = {}
    routed: dict[str, bool] = {}
    for sid in sorted(keys):
        bp = int(np.argmax(base_probs_by_id[sid]))
        if bp in (2, 3):
            votes_bad = sum(1 for pm in maxvit_prob_maps if bad_prob_from_vec(pm[sid]) > 0.5)
            preds[sid] = 3 if votes_bad >= 2 else 2
            routed[sid] = True
        else:
            preds[sid] = bp
            routed[sid] = False
    return preds, routed


def _red_mask_by_id(root: Path, val_ids: list[str]) -> dict[str, bool]:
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


def _red_usta_quality_diagnostics(
    prob_map: dict[str, np.ndarray],
    truth_by_id: dict[str, int],
    red_by_id: dict[str, bool],
    val_ids: list[str],
) -> dict[str, object]:
    """Quality AUROC & median defect probability within 48 good + 81 defective red licensed Usta."""
    rg_probs = [
        bad_prob_from_vec(prob_map[s]) for s in val_ids if truth_by_id[s] == 2 and red_by_id[s]
    ]
    rb_probs = [
        bad_prob_from_vec(prob_map[s]) for s in val_ids if truth_by_id[s] == 3 and red_by_id[s]
    ]
    y_bin = [0] * len(rg_probs) + [1] * len(rb_probs)
    scores = rg_probs + rb_probs
    return {
        "n_red_good": len(rg_probs),
        "n_red_bad": len(rb_probs),
        "red_usta_quality_auroc": float(roc_auc_score(y_bin, scores)),
        "red_good_median_p_bad": float(np.median(rg_probs)),
        "red_bad_median_p_bad": float(np.median(rb_probs)),
    }


def _specialist_vote_disagreement(
    base_probs_by_id: dict[str, np.ndarray],
    specialist_maps_by_seed: dict[int, dict[str, np.ndarray]],
    truth_by_id: dict[str, int],
    red_by_id: dict[str, bool],
    val_ids: list[str],
) -> dict[str, object]:
    """Count cases where the 3 specialist binary quality votes disagree (233 routed & 48 red good)."""
    routed_ids = [s for s in val_ids if int(np.argmax(base_probs_by_id[s])) in (2, 3)]
    red_good_ids = [s for s in val_ids if truth_by_id[s] == 2 and red_by_id[s]]

    def _summarize(sids: list[str]) -> dict[str, object]:
        unanimous_good = 0
        unanimous_bad = 0
        disagree_3way = 0
        pair_dis = {"42_vs_43": 0, "42_vs_44": 0, "43_vs_44": 0}
        for s in sids:
            v = {sd: (bad_prob_from_vec(specialist_maps_by_seed[sd][s]) > 0.5) for sd in ALL_SEEDS}
            tot = sum(int(x) for x in v.values())
            if tot == 0:
                unanimous_good += 1
            elif tot == 3:
                unanimous_bad += 1
            else:
                disagree_3way += 1
            if v[42] != v[43]:
                pair_dis["42_vs_43"] += 1
            if v[42] != v[44]:
                pair_dis["42_vs_44"] += 1
            if v[43] != v[44]:
                pair_dis["43_vs_44"] += 1
        return {
            "n": len(sids),
            "disagree_any_of_3": disagree_3way,
            "disagree_rate": float(disagree_3way / max(1, len(sids))),
            "unanimous_good": unanimous_good,
            "unanimous_bad": unanimous_bad,
            "pairwise_disagreement": pair_dis,
        }

    return {
        "routed_233": _summarize(routed_ids),
        "red_good_48": _summarize(red_good_ids),
    }


def _per_group_diff(
    new_preds: dict[str, int],
    base_preds: dict[str, int],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    val_ids: list[str],
) -> dict[str, object]:
    by_g: dict[str, list[str]] = {}
    for sid in val_ids:
        by_g.setdefault(groups[sid], []).append(sid)
    rows = []
    wins = losses = ties = 0
    for gid in sorted(by_g, key=lambda k: (-len(by_g[k]), k)):
        sids = by_g[gid]
        bc = sum(1 for s in sids if base_preds[s] == truth_by_id[s])
        nc = sum(1 for s in sids if new_preds[s] == truth_by_id[s])
        d = nc - bc
        if d > 0:
            wins += 1
        elif d < 0:
            losses += 1
        else:
            ties += 1
        if d != 0:
            rows.append(
                {
                    "group": gid,
                    "n": len(sids),
                    "base_correct": bc,
                    "new_correct": nc,
                    "delta_correct": d,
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


def _bootstrap_paired(
    left_by_seed: dict[int, dict[str, int]],
    right_by_seed: dict[int, dict[str, int]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    val_ids: list[str],
) -> dict[str, object]:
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


def verify_optimizer_lr_and_weighting(
    root: Path, train_rows: list[dict[str, object]]
) -> dict[str, object]:
    """Verify backbone_lr=1.25e-5 reaches MaxViT backbone groups, schedule peaks cleanly, and class weights apply."""
    spec = get_model_spec(MODEL_KEY)
    pol = _new_maxvit_policy(42)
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
        pretrained=False,
        device="cpu",
        precision="fp32",
    )
    model = RgbModel(cfg, spec, allow_weights=False, restore=True, root=root)
    opt = optimizer_for_rgb_model(model, cfg)
    groups_summary = []
    for i, pg in enumerate(opt.param_groups):
        n_params = sum(p.numel() for p in pg["params"])
        groups_summary.append(
            {
                "group_index": i,
                "name": pg.get("name", f"group_{i}"),
                "lr": float(pg["lr"]),
                "weight_decay": float(pg["weight_decay"]),
                "param_count": int(n_params),
            }
        )
    bb_lrs = {g["lr"] for g in groups_summary if g["lr"] < 1e-4}
    hd_lrs = {g["lr"] for g in groups_summary if g["lr"] >= 1e-4}
    assert bb_lrs == {NEW_BACKBONE_LR}, f"unexpected backbone LRs: {groups_summary}"
    assert hd_lrs == {HEAD_LR}, f"unexpected head LRs: {groups_summary}"
    bb_params = sum(g["param_count"] for g in groups_summary if g["lr"] == NEW_BACKBONE_LR)
    hd_params = sum(g["param_count"] for g in groups_summary if g["lr"] == HEAD_LR)
    assert bb_params > 25_000_000 and hd_params > 0

    # Verify 7.5% warmup + 50-epoch cosine schedule reaches exact peak 1.25e-5 / 5e-4
    steps_per_epoch = math.ceil(len(train_rows) / DEFAULT_EFFECTIVE_BATCH)
    sched, total_steps, warmup_steps = make_cosine_lr_scheduler(opt, cfg, steps_per_epoch)
    lrs_at_peak = [
        float(groups_summary[i]["lr"]) * float(sched.lr_lambdas[i](warmup_steps))
        for i in range(len(groups_summary))
    ]
    lrs_at_end = [
        float(groups_summary[i]["lr"]) * float(sched.lr_lambdas[i](total_steps))
        for i in range(len(groups_summary))
    ]
    assert all(
        math.isclose(lrs_at_peak[i], groups_summary[i]["lr"], rel_tol=1e-6)
        for i in range(len(groups_summary))
    ), f"schedule peak mismatch: {lrs_at_peak}"
    assert all(v <= 1e-9 for v in lrs_at_end), f"cosine end LR not ~0: {lrs_at_end}"

    # Verify active TrainingPolicy.class_weights produces inverse-sqrt joint weights on train split
    jw = compute_joint_class_weights(train_rows)
    assert pol.class_weights is True and cfg.training.class_weights is False
    assert jw.shape == (8,) and all(math.isfinite(float(x)) and float(x) > 0 for x in jw)

    return {
        "ok": True,
        "param_groups": groups_summary,
        "backbone_param_count": bb_params,
        "head_param_count": hd_params,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "peak_lrs_at_warmup_end": lrs_at_peak,
        "final_lrs_at_epoch_50": [round(v, 12) for v in lrs_at_end],
        "training_policy_class_weights_active": True,
        "nested_cfg_class_weights_flag": bool(cfg.training.class_weights),
        "joint_class_weights_train": [round(float(x), 6) for x in jw.tolist()],
    }


def run_routing_and_guard_self_tests(
    base_probs: dict[str, np.ndarray],
    mv42_probs: dict[str, np.ndarray],
    val_ids: list[str],
    root: Path,
    train_rows: list[dict[str, object]],
) -> dict[str, object]:
    """Run all mandatory Section 4 tests: shuffle, duplicate/missing ID, tie rule, non-routed, LR, isolation."""
    ref_preds, ref_routed = apply_fixed_routing(base_probs, mv42_probs)
    assert len(ref_preds) == TARGET_VAL and sum(ref_routed.values()) == EXPECTED_ROUTED_COUNT

    # 1. Shuffled ID joins (5 random permutations)
    rng = random.Random(20270101_42)
    for _ in range(5):
        kb, km = list(val_ids), list(val_ids)
        rng.shuffle(kb)
        rng.shuffle(km)
        ps, rs = apply_fixed_routing({k: base_probs[k] for k in kb}, {k: mv42_probs[k] for k in km})
        assert ps == ref_preds and rs == ref_routed

    # 2. Missing ID & duplicate ID rejection
    missing_mv = {k: v for k, v in list(mv42_probs.items())[:-1]}
    missing_rejected = False
    try:
        apply_fixed_routing(base_probs, missing_mv)
    except ValueError:
        missing_rejected = True
    assert missing_rejected

    import tempfile

    dup_rejected = False
    with tempfile.TemporaryDirectory() as td:
        dup_path = Path(td) / "dup_val_metrics.json"
        rec0 = {"sample_id": val_ids[0], "truth": 0, "probability": [0.125] * 8}
        dup_path.write_text(
            json.dumps(
                {
                    "split_fingerprint": SPLIT_FINGERPRINT,
                    "vocabulary": vocabulary(),
                    "records": [rec0, rec0],
                }
            )
        )
        try:
            _load_probs_by_id(dup_path, set(val_ids))
        except ValueError:
            dup_rejected = True
    assert dup_rejected

    # 3. Unchanged non-routed cases (all 524 preserved) & exact 0.5 tie rule
    for sid in val_ids:
        if not ref_routed[sid]:
            assert ref_preds[sid] == int(np.argmax(base_probs[sid]))

    def _oh(c: int) -> np.ndarray:
        v = np.zeros(8, dtype=np.float64)
        v[c] = 1.0
        return v

    syn_b = {
        "c2_eq": _oh(2),
        "c3_eq": _oh(3),
        "c2_gt": _oh(2),
        "c3_gt": _oh(3),
        **{f"non_{c}": _oh(c) for c in (0, 1, 4, 5, 6, 7)},
    }
    p_eq = np.array([0.125] * 8, dtype=np.float64)  # bad sum == 0.5 exactly -> good (2)
    p_gt = np.array([0.0, 0.125, 0.4999, 0.125, 0.0, 0.125, 0.0, 0.1251], dtype=np.float64)
    p_bad = np.array([0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25], dtype=np.float64)
    syn_m = {
        "c2_eq": p_eq,
        "c3_eq": p_eq,
        "c2_gt": p_gt,
        "c3_gt": p_gt,
        **{f"non_{c}": p_bad for c in (0, 1, 4, 5, 6, 7)},
    }
    sp, sr = apply_fixed_routing(syn_b, syn_m)
    assert sp["c2_eq"] == 2 and sp["c3_eq"] == 2
    assert sp["c2_gt"] == 3 and sp["c3_gt"] == 3
    for c in (0, 1, 4, 5, 6, 7):
        assert sp[f"non_{c}"] == c and sr[f"non_{c}"] is False

    # 4. Output isolation guard test
    iso_rejected = False
    try:
        _, c2_res = campaign2_reference_bases(root)
        _check_output_isolation(
            root,
            confined(root, DEFAULT_MODELS_REL),
            c2_res,
            confined(root, DEFAULT_ZIP_REL),
        )
    except ValueError:
        iso_rejected = True
    assert iso_rejected

    # 5. Policy diff must contain ONLY backbone_lr
    pdiff = _policy_diff(42)
    assert list(pdiff.keys()) == ["backbone_lr"], f"unexpected policy diff: {pdiff}"

    # 6. Live optimizer parameter groups & cosine schedule verification
    lr_audit = verify_optimizer_lr_and_weighting(root, train_rows)

    return {
        "shuffle_id_join_ok": True,
        "missing_id_rejected": missing_rejected,
        "duplicate_id_rejected": dup_rejected,
        "non_routed_524_unchanged": True,
        "tie_rule_0p5_ok": True,
        "output_isolation_guard_ok": iso_rejected,
        "single_parameter_diff_ok": True,
        "policy_diff": pdiff,
        "optimizer_lr_and_weights_audit": lr_audit,
    }


def run_section1_reference_replay(
    *,
    probs: dict[tuple[str, int], dict[str, np.ndarray]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    red_by_id: dict[str, bool],
    val_ids: list[str],
) -> dict[str, object]:
    """Reproduce all 6 Section 1 rows + old SD + red-good 43-vs-44 disagreement before training."""
    p_s3 = average_probs_by_id([probs[("seedra", s)] for s in ALL_SEEDS])
    p_m3 = average_probs_by_id([probs[("orig_maxvit", s)] for s in ALL_SEEDS])
    pred_s3 = argmax_preds_by_id(p_s3)

    pr_m = {}
    rt_m = {}
    for sd in ALL_SEEDS:
        pr_m[sd], rt_m[sd] = apply_fixed_routing(p_s3, probs[("orig_maxvit", sd)])
    pr_mean3, rt_mean3 = apply_fixed_routing(p_s3, p_m3)
    pr_maj3, rt_maj3 = apply_majority_vote_routing(
        p_s3, [probs[("orig_maxvit", s)] for s in ALL_SEEDS]
    )

    table = {
        "seedra_alone": _score_predictions(
            pred_s3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "orig_maxvit_42": _score_predictions(
            pr_m[42], truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_m[42], model_count=4
        ),
        "orig_maxvit_43": _score_predictions(
            pr_m[43], truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_m[43], model_count=4
        ),
        "orig_maxvit_44": _score_predictions(
            pr_m[44], truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_m[44], model_count=4
        ),
        "orig_maxvit_mean3": _score_predictions(
            pr_mean3, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_mean3, model_count=6
        ),
        "orig_maxvit_majority3_expl": _score_predictions(
            pr_maj3, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_maj3, model_count=6
        ),
    }

    mismatches: list[str] = []
    for k, exp in EXPECTED_SECTION1_TABLE.items():
        got = table[k]
        if (
            got["correct"] != exp["correct"]
            or got["false_good"] != exp["fg"]
            or got["false_bad"] != exp["fb"]
        ):
            mismatches.append(
                f"{k}: got ({got['correct']}, FG={got['false_good']}, FB={got['false_bad']}) "
                f"!= expected ({exp['correct']}, FG={exp['fg']}, FB={exp['fb']})"
            )

    f1_disp = f"{float(table['orig_maxvit_mean3']['macro_f1']):.10f}"
    if f1_disp != EXPECTED_ORIG_MEAN3_F1_DISPLAY:
        mismatches.append(
            f"orig_maxvit_mean3 macro_f1 {f1_disp} != {EXPECTED_ORIG_MEAN3_F1_DISPLAY}"
        )
    if table["orig_maxvit_mean3"]["excl_bg13_correct"] != EXPECTED_ORIG_MEAN3_EXCL_BG13:
        mismatches.append("orig_maxvit_mean3 excl_bg13 mismatch")

    old_accs = [float(table[f"orig_maxvit_{sd}"]["accuracy"]) for sd in ALL_SEEDS]
    old_sd_pp = _sample_sd(old_accs) * 100.0
    if round(old_sd_pp, 3) != EXPECTED_ORIG_PER_SEED_ACC_SD_PP_ROUND3:
        mismatches.append(
            f"old per-seed accuracy SD {old_sd_pp:.4f} pp != {EXPECTED_ORIG_PER_SEED_ACC_SD_PP_ROUND3} pp"
        )

    vote_dis = _specialist_vote_disagreement(
        p_s3, {sd: probs[("orig_maxvit", sd)] for sd in ALL_SEEDS}, truth_by_id, red_by_id, val_ids
    )
    if vote_dis["red_good_48"]["pairwise_disagreement"]["43_vs_44"] != 43:
        mismatches.append("expected 43/48 red good disagreement between original MaxViT 43 & 44")

    if mismatches:
        raise RuntimeError(
            "Section 1 reference replay disagreed before training:\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "exact_match": True,
        "routed_count": EXPECTED_ROUTED_COUNT,
        "table": table,
        "orig_per_seed_acc_sd_pp": round(old_sd_pp, 4),
        "orig_vote_disagreement": vote_dis,
    }


def _estimate_three_fit_runtime(root: Path) -> dict[str, object]:
    """Estimate wall-clock runtime for 3 new MaxViT fits from measured original MaxViT 42-44 histories."""
    _, c2_results = campaign2_reference_bases(root)
    hist_paths = [
        c2_results / MODEL_KEY / "history.json",
        root / f"results/ablations/maxvit_replication_224/seed_43/{MODEL_KEY}/history.json",
        root / f"results/ablations/maxvit_replication_224/seed_44/{MODEL_KEY}/history.json",
    ]
    spes: list[float] = []
    eps: list[int] = []
    for hp in hist_paths:
        if hp.is_file():
            h = json.loads(hp.read_text())
            if h:
                eps.append(len(h))
                spes.append(sum(float(e.get("seconds", 0.0)) for e in h) / len(h))
    spe = float(np.mean(spes)) if spes else 77.4
    ep_mean = float(np.mean(eps)) if eps else 24.0
    eval_diag = 150.0
    # Lower backbone LR often converges slightly later (20-45 ep range)
    low_m = (3 * (18 * spe + 0.8 * eval_diag)) / 60.0
    mid_m = (3 * (max(ep_mean, 28.0) * spe + eval_diag)) / 60.0
    high_m = (3 * (48 * spe + 1.3 * eval_diag)) / 60.0
    return {
        "basis": "measured_original_maxvit_seeds_42_43_44",
        "observed_original_epochs": eps,
        "observed_sec_per_epoch_mean": round(spe, 2),
        "new_fits_count": len(ALL_SEEDS),
        "estimated_total_minutes_central": round(mid_m, 1),
        "estimated_total_minutes_range": [round(low_m, 1), round(high_m, 1)],
        "estimated_total_hours_central": round(mid_m / 60.0, 2),
        "estimated_total_hours_range": [round(low_m / 60.0, 2), round(high_m / 60.0, 2)],
    }


def _evaluate_locked_decision(
    new_mean3_metrics: dict[str, object], orig_mean3_metrics: dict[str, object]
) -> dict[str, object]:
    """Locked Section 3 three-criterion development decision (unrounded, primary 6-ckpt mean)."""
    cor_new = int(new_mean3_metrics["correct"])
    cor_old = int(orig_mean3_metrics["correct"])
    fg_new = int(new_mean3_metrics["false_good"])
    fg_old = int(orig_mean3_metrics["false_good"])
    f1_new = float(new_mean3_metrics["macro_f1"])
    f1_old = float(orig_mean3_metrics["macro_f1"])

    c1 = cor_new >= TARGET_MIN_CORRECT
    c2 = fg_new <= TARGET_MAX_FALSE_GOOD
    c3 = f1_new >= f1_old
    return {
        "unrounded": True,
        "recommended_as_92pct_candidate": bool(c1 and c2 and c3),
        "correct_ge_697": {
            "passed": c1,
            "required": TARGET_MIN_CORRECT,
            "old_6ckpt_mean": cor_old,
            "new_6ckpt_mean": cor_new,
            "delta_vs_old": cor_new - cor_old,
        },
        "false_good_le_18": {
            "passed": c2,
            "max_allowed": TARGET_MAX_FALSE_GOOD,
            "old_6ckpt_mean": fg_old,
            "new_6ckpt_mean": fg_new,
            "delta_vs_old": fg_new - fg_old,
        },
        "macro_f1_ge_orig_6ckpt_mean": {
            "passed": c3,
            "old_6ckpt_mean": f1_old,
            "new_6ckpt_mean": f1_new,
            "delta_vs_old": f1_new - f1_old,
        },
    }


def build_final_report_and_zip(
    root: Path,
    *,
    refs: dict[tuple[str, int], dict[str, object]],
    new_slots: dict[int, dict[str, object]],
    probs: dict[tuple[str, int], dict[str, np.ndarray]],
    truth_by_id: dict[str, int],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    red_by_id: dict[str, bool],
    val_ids: list[str],
    test_ids: set[str],
    replay: dict[str, object],
    spec_doc: dict[str, object],
    results_root: Path,
    out_zip: Path,
) -> dict[str, object]:
    """Generate consolidated Section-3 REPORT.md, summary.{csv,json}, and compact review ZIP."""
    results_root.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    p_s3 = average_probs_by_id([probs[("seedra", s)] for s in ALL_SEEDS])
    p_orig_m3 = average_probs_by_id([probs[("orig_maxvit", s)] for s in ALL_SEEDS])
    p_new_m3 = average_probs_by_id([probs[("new_maxvit", s)] for s in ALL_SEEDS])

    pr_s3 = argmax_preds_by_id(p_s3)
    pr_orig_mean3, rt_orig_mean3 = apply_fixed_routing(p_s3, p_orig_m3)
    pr_new_mean3, rt_new_mean3 = apply_fixed_routing(p_s3, p_new_m3)
    pr_orig_maj3, rt_orig_maj3 = apply_majority_vote_routing(
        p_s3, [probs[("orig_maxvit", s)] for s in ALL_SEEDS]
    )
    pr_new_maj3, rt_new_maj3 = apply_majority_vote_routing(
        p_s3, [probs[("new_maxvit", s)] for s in ALL_SEEDS]
    )

    per_seed_routed: dict[str, dict[int, dict[str, object]]] = {"orig": {}, "new": {}}
    per_seed_preds: dict[str, dict[int, dict[str, int]]] = {"orig": {}, "new": {}}
    standalone_mv: dict[str, dict[int, dict[str, object]]] = {"orig": {}, "new": {}}

    for tag, pkey in (("orig", "orig_maxvit"), ("new", "new_maxvit")):
        for sd in ALL_SEEDS:
            pm = probs[(pkey, sd)]
            pr_r, rt_r = apply_fixed_routing(p_s3, pm)
            per_seed_preds[tag][sd] = pr_r
            per_seed_routed[tag][sd] = _score_predictions(
                pr_r, truth_by_id, groups, red_by_id, val_ids, routed_by_id=rt_r, model_count=4
            )
            pr_alone = argmax_preds_by_id(pm)
            standalone_mv[tag][sd] = {
                **_score_predictions(
                    pr_alone, truth_by_id, groups, red_by_id, val_ids, model_count=1
                ),
                **_red_usta_quality_diagnostics(pm, truth_by_id, red_by_id, val_ids),
            }

    headline = {
        "seedra_ens3": _score_predictions(
            pr_s3, truth_by_id, groups, red_by_id, val_ids, model_count=3
        ),
        "orig_maxvit_mean3_routed": _score_predictions(
            pr_orig_mean3,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_orig_mean3,
            model_count=6,
        ),
        "new_maxvit_mean3_routed": _score_predictions(
            pr_new_mean3,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_new_mean3,
            model_count=6,
        ),
        "orig_maxvit_majority3_exploratory": _score_predictions(
            pr_orig_maj3,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_orig_maj3,
            model_count=6,
        ),
        "new_maxvit_majority3_exploratory": _score_predictions(
            pr_new_maj3,
            truth_by_id,
            groups,
            red_by_id,
            val_ids,
            routed_by_id=rt_new_maj3,
            model_count=6,
        ),
    }

    decision = _evaluate_locked_decision(
        headline["new_maxvit_mean3_routed"], headline["orig_maxvit_mean3_routed"]
    )

    # Stability statistics across 3 seeds (old vs new)
    stability: dict[str, dict[str, object]] = {}
    for tag, pkey in (("orig", "orig_maxvit"), ("new", "new_maxvit")):
        accs = [float(per_seed_routed[tag][sd]["accuracy"]) for sd in ALL_SEEDS]
        f1s = [float(per_seed_routed[tag][sd]["macro_f1"]) for sd in ALL_SEEDS]
        fgs = [float(per_seed_routed[tag][sd]["false_good"]) for sd in ALL_SEEDS]
        fbs = [float(per_seed_routed[tag][sd]["false_bad"]) for sd in ALL_SEEDS]
        rgs = [float(per_seed_routed[tag][sd]["red_good_correct"]) for sd in ALL_SEEDS]
        rbs = [float(per_seed_routed[tag][sd]["red_bad_correct"]) for sd in ALL_SEEDS]
        ex = [float(per_seed_routed[tag][sd]["excl_bg13_correct"]) for sd in ALL_SEEDS]
        stability[tag] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_sd": _sample_sd(accs),
            "accuracy_sd_pp": _sample_sd(accs) * 100.0,
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_sd": _sample_sd(f1s),
            "false_good_mean": float(np.mean(fgs)),
            "false_good_sd": _sample_sd(fgs),
            "false_bad_mean": float(np.mean(fbs)),
            "false_bad_sd": _sample_sd(fbs),
            "red_good_mean": float(np.mean(rgs)),
            "red_good_sd": _sample_sd(rgs),
            "red_bad_mean": float(np.mean(rbs)),
            "red_bad_sd": _sample_sd(rbs),
            "excl_bg13_correct_mean": float(np.mean(ex)),
            "excl_bg13_correct_sd": _sample_sd(ex),
            "vote_disagreement": _specialist_vote_disagreement(
                p_s3, {sd: probs[(pkey, sd)] for sd in ALL_SEEDS}, truth_by_id, red_by_id, val_ids
            ),
        }

    # Coupled class-stratified whole-group bootstrap comparisons
    contrasts = {
        "new_mean3_vs_orig_mean3": {
            "bootstrap": _bootstrap_paired(
                {0: pr_orig_mean3}, {0: pr_new_mean3}, truth_by_id, groups, val_ids
            ),
            "group_diff": _per_group_diff(
                pr_new_mean3, pr_orig_mean3, truth_by_id, groups, val_ids
            ),
        },
        "new_mean3_vs_seedra_ens3": {
            "bootstrap": _bootstrap_paired(
                {0: pr_s3}, {0: pr_new_mean3}, truth_by_id, groups, val_ids
            ),
            "group_diff": _per_group_diff(pr_new_mean3, pr_s3, truth_by_id, groups, val_ids),
        },
        "orig_mean3_vs_seedra_ens3": {
            "bootstrap": _bootstrap_paired(
                {0: pr_s3}, {0: pr_orig_mean3}, truth_by_id, groups, val_ids
            ),
            "group_diff": _per_group_diff(pr_orig_mean3, pr_s3, truth_by_id, groups, val_ids),
        },
        "per_seed_new_vs_orig_routed": {
            "bootstrap": _bootstrap_paired(
                per_seed_preds["orig"], per_seed_preds["new"], truth_by_id, groups, val_ids
            ),
        },
    }

    # Flat CSV summary
    csv_rows: list[dict[str, object]] = [
        {"system": "seedra_ens3", "arm": "base", "seed": "42_43_44", **headline["seedra_ens3"]},
        {
            "system": "orig_maxvit_mean3_routed",
            "arm": "orig_2.5e-5",
            "seed": "42_43_44",
            **headline["orig_maxvit_mean3_routed"],
        },
        {
            "system": "new_maxvit_mean3_routed",
            "arm": "new_1.25e-5",
            "seed": "42_43_44",
            **headline["new_maxvit_mean3_routed"],
        },
        {
            "system": "orig_maxvit_majority3_exploratory",
            "arm": "orig_2.5e-5",
            "seed": "42_43_44",
            **headline["orig_maxvit_majority3_exploratory"],
        },
        {
            "system": "new_maxvit_majority3_exploratory",
            "arm": "new_1.25e-5",
            "seed": "42_43_44",
            **headline["new_maxvit_majority3_exploratory"],
        },
    ]
    for tag, arm_lbl in (("orig", "orig_2.5e-5"), ("new", "new_1.25e-5")):
        for sd in ALL_SEEDS:
            csv_rows.append(
                {
                    "system": f"{tag}_maxvit_routed_on_seedra_ens3",
                    "arm": arm_lbl,
                    "seed": str(sd),
                    **per_seed_routed[tag][sd],
                }
            )
            csv_rows.append(
                {
                    "system": f"{tag}_maxvit_standalone",
                    "arm": arm_lbl,
                    "seed": str(sd),
                    **{
                        k: v
                        for k, v in standalone_mv[tag][sd].items()
                        if k in headline["seedra_ens3"]
                    },
                }
            )

    csv_buf = io.StringIO()
    cw = csv.DictWriter(csv_buf, fieldnames=list(csv_rows[0].keys()))
    cw.writeheader()
    cw.writerows(csv_rows)
    with runs.atomic(results_root / "summary.csv") as tmp:
        tmp.write_text(csv_buf.getvalue(), encoding="utf-8")

    summary_doc = {
        "schema": 1,
        "study": STUDY_CAMPAIGN_ID,
        "cohort": "internal_development_validation_only",
        "generated_utc": _utc(),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "code_digest": code_digest(root),
        "intervention": {"backbone_lr": {"original": ORIG_BACKBONE_LR, "new": NEW_BACKBONE_LR}},
        "section1_reference_replay": replay,
        "locked_development_decision": decision,
        "headline": headline,
        "per_seed_routed_on_seedra_ens3": {
            t: {str(s): m for s, m in d.items()} for t, d in per_seed_routed.items()
        },
        "standalone_maxvit": {
            t: {str(s): m for s, m in d.items()} for t, d in standalone_mv.items()
        },
        "stability": stability,
        "paired_contrasts": contrasts,
        "references": {
            f"{k[0]}@s{k[1]}": {x: y for x, y in v.items() if x != "results_dir_abs"}
            for k, v in refs.items()
        },
        "new_fits": {
            f"new_maxvit@s{sd}": {x: y for x, y in v.items() if x != "results_dir_abs"}
            for sd, v in new_slots.items()
        },
    }
    runs.put_json(results_root / "summary.json", summary_doc)

    # Render concise Markdown report covering every Section 3 requirement
    def _row_md(label: str, m: dict[str, object]) -> str:
        return (
            f"| {label} | {m['model_count']} | {m['correct']}/757 ({m['accuracy'] * 100:.2f}%) | "
            f"{m['macro_f1']:.6f} | {m['false_good']}/250 | {m['false_bad']}/507 | "
            f"{m['red_good_correct']}/48 | {m['red_bad_correct']}/81 | "
            f"{m['bg13_correct']}/93 | {m['excl_bg13_correct']}/664 ({m['excl_bg13_accuracy'] * 100:.2f}%) |"
        )

    verdict = (
        "PASS (CANDIDATE FOR INDEPENDENT EVALUATION)"
        if decision["recommended_as_92pct_candidate"]
        else "FAIL (RETAIN ORIGINAL SEEDRA REFERENCE)"
    )
    d1 = decision["correct_ge_697"]
    d2 = decision["false_good_le_18"]
    d3 = decision["macro_f1_ge_orig_6ckpt_mean"]
    b_nv_o = contrasts["new_mean3_vs_orig_mean3"]["bootstrap"]
    b_nv_s = contrasts["new_mean3_vs_seedra_ens3"]["bootstrap"]
    gd_nv_s = contrasts["new_mean3_vs_seedra_ens3"]["group_diff"]
    gd_nv_o = contrasts["new_mean3_vs_orig_mean3"]["group_diff"]

    lines = [
        "# SEEDRA — Controlled MaxViT-Tiny Backbone-LR Stability Study (224 px, Development Validation)",
        "",
        f"> **Scope:** Development validation only (`{SPLIT_VERSION}`, `n=757`, `32` burst groups). Single intervention: MaxViT-Tiny peak backbone LR `2.5e-5 → 1.25e-5` (head LR `5e-4` unchanged) across seeds `42`, `43`, `44`. Fixed 3-SEEDRA base ensemble (`233` routed predicted licensed Usta images; `524` predictions strictly unchanged). No internal test access.",
        "> **Caveats:** Results are measured on the same `757` development validation images (3 training seeds only). Check `bg13_c2_n093` (`n=93`, containing all `48` red good licensed Usta images) separately — gains concentrated in one group do not establish independent generalization.",
        "",
        f"## 1. Locked Development Decision (Primary: New 6-Checkpoint Probability Mean): **{verdict}**",
        f"- **Correct ≥ 697 / 757:** `{'PASS' if d1['passed'] else 'FAIL'}` — `{d1['new_6ckpt_mean']}/757` (old 6-ckpt mean `{d1['old_6ckpt_mean']}/757`, Δ `{d1['delta_vs_old']:+d}`)",
        f"- **Defective called good ≤ 18 / 250:** `{'PASS' if d2['passed'] else 'FAIL'}` — `{d2['new_6ckpt_mean']}/250` (old `{d2['old_6ckpt_mean']}/250`, Δ `{d2['delta_vs_old']:+d}`)",
        f"- **Macro-F1 ≥ original 6-ckpt mean (`{d3['old_6ckpt_mean']:.10f}`):** `{'PASS' if d3['passed'] else 'FAIL'}` — `{d3['new_6ckpt_mean']:.10f}` (unrounded Δ `{d3['delta_vs_old']:+.10f}`)",
        (
            f"- **Paired 10k group-bootstrap 95% CIs (New 6-ckpt mean − Old 6-ckpt mean):** "
            f"ΔAcc `{b_nv_o['accuracy_delta_mean'] * 100:+.2f} pp` (`[{b_nv_o['accuracy_ci95'][0] * 100:+.2f}, {b_nv_o['accuracy_ci95'][1] * 100:+.2f}] pp`), "
            f"ΔMacro-F1 `{b_nv_o['macro_f1_delta_mean'] * 100:+.2f} pp` (`[{b_nv_o['macro_f1_ci95'][0] * 100:+.2f}, {b_nv_o['macro_f1_ci95'][1] * 100:+.2f}] pp`)."
        ),
        (
            f"- **Paired 10k group-bootstrap 95% CIs (New 6-ckpt mean − 3-SEEDRA alone):** "
            f"ΔAcc `{b_nv_s['accuracy_delta_mean'] * 100:+.2f} pp` (`[{b_nv_s['accuracy_ci95'][0] * 100:+.2f}, {b_nv_s['accuracy_ci95'][1] * 100:+.2f}] pp`), "
            f"ΔMacro-F1 `{b_nv_s['macro_f1_delta_mean'] * 100:+.2f} pp` (`[{b_nv_s['macro_f1_ci95'][0] * 100:+.2f}, {b_nv_s['macro_f1_ci95'][1] * 100:+.2f}] pp`)."
        ),
        "",
        "## 2. Primary Comparison (Fixed 3-SEEDRA Base Ensemble)",
        "| System | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _row_md("3-SEEDRA alone (unchanged reference)", headline["seedra_ens3"]),
        _row_md(
            "Old 6-ckpt mean (3-SEEDRA + 3 MaxViT @ 2.5e-5)", headline["orig_maxvit_mean3_routed"]
        ),
        _row_md(
            "**New 6-ckpt mean (3-SEEDRA + 3 MaxViT @ 1.25e-5)**",
            headline["new_maxvit_mean3_routed"],
        ),
        "",
        (
            f"- **Group concentration (New 6-ckpt mean vs 3-SEEDRA):** inside `bg13_c2_n093` "
            f"`{headline['seedra_ens3']['bg13_correct']} → {headline['new_maxvit_mean3_routed']['bg13_correct']}` "
            f"(`{headline['new_maxvit_mean3_routed']['bg13_correct'] - headline['seedra_ens3']['bg13_correct']:+d}`); "
            f"outside `bg13_c2_n093` `{headline['seedra_ens3']['excl_bg13_correct']} → {headline['new_maxvit_mean3_routed']['excl_bg13_correct']}/664` "
            f"(`{headline['new_maxvit_mean3_routed']['excl_bg13_correct'] - headline['seedra_ens3']['excl_bg13_correct']:+d}`); "
            f"groups W/L/T `{gd_nv_s['group_wins']}/{gd_nv_s['group_losses']}/{gd_nv_s['group_ties']}`."
        ),
        (
            f"- **New vs Old 6-ckpt mean transitions:** fixed `+{gd_nv_o['samples_fixed']}`, "
            f"lost `-{gd_nv_o['samples_lost']}` (net `{gd_nv_o['net_samples']:+d}`)."
        ),
        "",
        "## 3. Seed-to-Seed Stability Check (Individual MaxViT Substituted Into Fixed 3-SEEDRA Base)",
        "| Specialist (Substituted Into Fixed 3-SEEDRA) | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[
            _row_md(f"Original MaxViT s{sd} (2.5e-5)", per_seed_routed["orig"][sd])
            for sd in ALL_SEEDS
        ],
        *[
            _row_md(f"**New MaxViT s{sd} (1.25e-5)**", per_seed_routed["new"][sd])
            for sd in ALL_SEEDS
        ],
        "",
        "### Across-Seed Spread & Specialist Vote Disagreement",
        "| Metric | Original MaxViT (`2.5e-5`) | New MaxViT (`1.25e-5`) |",
        "|---|---:|---:|",
        f"| Per-seed routed accuracy mean ± SD | `{stability['orig']['accuracy_mean'] * 100:.2f}% ± {stability['orig']['accuracy_sd_pp']:.3f} pp` | `{stability['new']['accuracy_mean'] * 100:.2f}% ± {stability['new']['accuracy_sd_pp']:.3f} pp` |",
        f"| Per-seed routed Macro-F1 mean ± SD | `{stability['orig']['macro_f1_mean']:.4f} ± {stability['orig']['macro_f1_sd']:.4f}` | `{stability['new']['macro_f1_mean']:.4f} ± {stability['new']['macro_f1_sd']:.4f}` |",
        f"| Per-seed Bad→Good mean ± SD | `{stability['orig']['false_good_mean']:.2f} ± {stability['orig']['false_good_sd']:.2f}` | `{stability['new']['false_good_mean']:.2f} ± {stability['new']['false_good_sd']:.2f}` |",
        f"| Per-seed Red Good (/48) mean ± SD | `{stability['orig']['red_good_mean']:.2f} ± {stability['orig']['red_good_sd']:.2f}` | `{stability['new']['red_good_mean']:.2f} ± {stability['new']['red_good_sd']:.2f}` |",
        f"| 3-seed specialist vote disagreement on 233 routed | `{stability['orig']['vote_disagreement']['routed_233']['disagree_any_of_3']}/233` (`{stability['orig']['vote_disagreement']['routed_233']['disagree_rate'] * 100:.1f}%`) | `{stability['new']['vote_disagreement']['routed_233']['disagree_any_of_3']}/233` (`{stability['new']['vote_disagreement']['routed_233']['disagree_rate'] * 100:.1f}%`) |",
        f"| 3-seed specialist vote disagreement on 48 red good | `{stability['orig']['vote_disagreement']['red_good_48']['disagree_any_of_3']}/48` (`{stability['orig']['vote_disagreement']['red_good_48']['disagree_rate'] * 100:.1f}%`) | `{stability['new']['vote_disagreement']['red_good_48']['disagree_any_of_3']}/48` (`{stability['new']['vote_disagreement']['red_good_48']['disagree_rate'] * 100:.1f}%`) |",
        "",
        "*Note: Reduced specialist disagreement does not by itself imply better generalization — a more consistent specialist can still be consistently wrong.*",
        "",
        "### Standalone MaxViT-Tiny Diagnostics (Red Licensed Usta Quality Ranking)",
        "| Model | Correct / 757 | Macro-F1 | Red Usta Quality AUROC | Red Good Median `p(bad)` | Red Bad Median `p(bad)` |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| Original MaxViT s{sd} (2.5e-5) | {standalone_mv['orig'][sd]['correct']}/757 | "
            f"{standalone_mv['orig'][sd]['macro_f1']:.4f} | "
            f"{standalone_mv['orig'][sd]['red_usta_quality_auroc']:.4f} | "
            f"{standalone_mv['orig'][sd]['red_good_median_p_bad'] * 100:.1f}% | "
            f"{standalone_mv['orig'][sd]['red_bad_median_p_bad'] * 100:.1f}% |"
            for sd in ALL_SEEDS
        ],
        *[
            f"| **New MaxViT s{sd} (1.25e-5)** | {standalone_mv['new'][sd]['correct']}/757 | "
            f"{standalone_mv['new'][sd]['macro_f1']:.4f} | "
            f"{standalone_mv['new'][sd]['red_usta_quality_auroc']:.4f} | "
            f"{standalone_mv['new'][sd]['red_good_median_p_bad'] * 100:.1f}% | "
            f"{standalone_mv['new'][sd]['red_bad_median_p_bad'] * 100:.1f}% |"
            for sd in ALL_SEEDS
        ],
        "",
        "## 4. Exploratory Majority Vote (Reported Separately — Does Not Override Primary Decision)",
        "| Exploratory Majority-Vote System | Models | Correct / 757 | Macro-F1 | Bad→Good | Good→Bad | Red Good | Red Bad | `bg13` | Excl `bg13` / 664 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _row_md(
            "Original 3-MaxViT majority vote (exploratory)",
            headline["orig_maxvit_majority3_exploratory"],
        ),
        _row_md(
            "New 3-MaxViT majority vote (exploratory)", headline["new_maxvit_majority3_exploratory"]
        ),
        "",
        "## 5. Reproduction Instructions",
        "```bash",
        "python scripts/studies/maxvit_lr_stability.py --dry-run",
        "python scripts/studies/maxvit_lr_stability.py",
        "python scripts/studies/maxvit_lr_stability.py --report-only",
        "```",
    ]
    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = results_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Build single compact review ZIP (excluding weights, photos, and all test data)
    salt = fingerprint([STUDY_CAMPAIGN_ID, code_digest(root)])[:16]
    git_info, git_diff = _git_provenance(root)

    dec_buf = io.StringIO()
    dec_fields = [
        "anon_id",
        "group",
        "wave",
        "truth",
        "red_a_gt_20",
        "seedra_ens3",
        "routed_flag",
        "orig_mean3",
        "new_mean3",
        "orig_maj3_expl",
        "new_maj3_expl",
        *[f"orig_s{s}" for s in ALL_SEEDS],
        *[f"new_s{s}" for s in ALL_SEEDS],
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
            "routed_flag": int(rt_new_mean3[sid]),
            "orig_mean3": int(pr_orig_mean3[sid]),
            "new_mean3": int(pr_new_mean3[sid]),
            "orig_maj3_expl": int(pr_orig_maj3[sid]),
            "new_maj3_expl": int(pr_new_maj3[sid]),
        }
        for s in ALL_SEEDS:
            row_d[f"orig_s{s}"] = int(per_seed_preds["orig"][s][sid])
            row_d[f"new_s{s}"] = int(per_seed_preds["new"][s][sid])
        dw.writerow(row_d)

    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "experiment_spec.json": _scrub(canonical(spec_doc), root).encode("utf-8"),
        "probabilities/routed_decisions_val.csv": dec_buf.getvalue().encode("utf-8"),
        "code/maxvit_lr_stability.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }

    all_models_meta: list[tuple[str, int, Path]] = [
        *[("seedra", sd, Path(str(refs[("seedra", sd)]["results_dir_abs"]))) for sd in ALL_SEEDS],
        *[
            ("orig_maxvit", sd, Path(str(refs[("orig_maxvit", sd)]["results_dir_abs"])))
            for sd in ALL_SEEDS
        ],
        *[("new_maxvit", sd, Path(str(new_slots[sd]["results_dir_abs"]))) for sd in ALL_SEEDS],
    ]
    for arm, sd, rdir in all_models_meta:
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
        {"schema": 1, "study": STUDY_CAMPAIGN_ID, "files": manifest_map}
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


def _move_donor_diagnostics_to_outputs(root: Path, r_base: Path, seed: int) -> None:
    """Keep results/ compact by relocating BG-swap donor-bank cache to gitignored outputs/."""
    diag_src = r_base / "_diagnostics"
    if diag_src.is_dir():
        diag_dst = (
            root / "outputs/maxvit_lr_stability_224_diagnostics" / f"seed_{seed}" / "_diagnostics"
        )
        diag_dst.parent.mkdir(parents=True, exist_ok=True)
        if diag_dst.exists():
            shutil.rmtree(diag_dst)
        shutil.move(str(diag_src), str(diag_dst))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/maxvit_lr_stability.py",
        description="Controlled MaxViT-Tiny backbone-LR stability study (2.5e-5 -> 1.25e-5, seeds 42-44).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Read-only replay, tests, and plan")
    parser.add_argument(
        "--replay-only", action="store_true", help="Run reference replay + tests only"
    )
    parser.add_argument(
        "--report-only", action="store_true", help="Build report/ZIP from completed fits"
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
    _check_output_isolation(root, models_root, results_root, out_zip)

    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(root)
    assert split_fp == SPLIT_FINGERPRINT
    train_rows = sorted(
        (r for r in rows if mapping.get(str(r["sample_id"])) == "train"),
        key=lambda r: str(r["sample_id"]),
    )
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    val_id_set = set(val_ids)
    test_ids = {s for s, p in mapping.items() if p == "test"}
    index_fp = fingerprint(index)
    assert len(train_rows) == TARGET_TRAIN and len(val_ids) == TARGET_VAL

    refs, probs, truth_by_id = verify_all_six_references(
        root, expected_val_ids=val_id_set, verify_ckpt_hash=True
    )
    red_by_id = _red_mask_by_id(root, val_ids)
    replay = run_section1_reference_replay(
        probs=probs, truth_by_id=truth_by_id, groups=groups, red_by_id=red_by_id, val_ids=val_ids
    )
    p_s3 = average_probs_by_id([probs[("seedra", s)] for s in ALL_SEEDS])
    self_tests = run_routing_and_guard_self_tests(
        p_s3, probs[("orig_maxvit", 42)], val_ids, root, train_rows
    )

    if args.replay_only:
        print(
            json.dumps(
                {
                    "mode": "replay_only",
                    "writes": False,
                    "section1_replay": replay,
                    "self_tests": self_tests,
                },
                indent=2,
            )
        )
        return 0

    wchk = check_encoder_weights(root, MODEL_KEY, verify_hash=True)
    new_slots = {
        sd: _verify_new_maxvit_slot(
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
        for sd in ALL_SEEDS
    }
    guard_errors = [
        f"seed {sd}: {st['guard_error']}" for sd, st in new_slots.items() if not st["guard_ok"]
    ]

    spec_doc = {
        "schema": 1,
        "study": STUDY_CAMPAIGN_ID,
        "created_utc": _utc(),
        "model_key": MODEL_KEY,
        "seeds": list(ALL_SEEDS),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "native_index_sha256": index_fp,
        "encoder_weights": wchk,
        "original_policy": _orig_maxvit_policy(42).to_dict(),
        "new_policy": _new_maxvit_policy(42).to_dict(),
        "policy_diff": _policy_diff(42),
        "optimizer_lr_and_weights_audit": self_tests["optimizer_lr_and_weights_audit"],
        "locked_decision_criteria": {
            "primary_system": "fixed_3_seedra_base_routed_with_mean_of_3_new_maxvit_probs",
            "min_correct": TARGET_MIN_CORRECT,
            "max_false_good": TARGET_MAX_FALSE_GOOD,
            "min_macro_f1_unrounded": float(replay["table"]["orig_maxvit_mean3"]["macro_f1"]),
        },
        "models_root": str(models_root.relative_to(root))
        if models_root.is_relative_to(root)
        else str(models_root),
        "results_root": str(results_root.relative_to(root))
        if results_root.is_relative_to(root)
        else str(results_root),
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
    }

    if args.dry_run:
        missing_fits = [
            {k: v for k, v in new_slots[sd].items() if k != "results_dir_abs"}
            for sd in ALL_SEEDS
            if new_slots[sd]["status"] != "completed"
        ]
        completed_fits = [
            {k: v for k, v in new_slots[sd].items() if k != "results_dir_abs"}
            for sd in ALL_SEEDS
            if new_slots[sd]["status"] == "completed"
        ]
        out = {
            "mode": "maxvit_lr_stability_dry_run",
            "writes": False,
            "ready": bool(wchk["available"] and not guard_errors and replay["exact_match"]),
            "guard_errors": guard_errors,
            "launch_command": "python scripts/studies/maxvit_lr_stability.py",
            "reference_fits_to_train": 0,
            "missing_new_fits_count": len(missing_fits),
            "missing_new_fits": missing_fits,
            "completed_new_fits": completed_fits,
            "verified_six_references": {
                f"{k[0]}@s{k[1]}": {
                    "run_id": v["run_id"],
                    "best_sha256": v["best_sha256"],
                    "val_correct": v["val_correct"],
                    "val_macro_f1": v["val_macro_f1"],
                }
                for k, v in refs.items()
            },
            "experiment_spec": spec_doc,
            "runtime_estimate": _estimate_three_fit_runtime(root),
            "section1_reference_replay": replay,
            "self_tests": {
                k: v for k, v in self_tests.items() if k != "optimizer_lr_and_weights_audit"
            },
        }
        print(json.dumps(out, indent=2))
        return 0

    if guard_errors:
        raise SystemExit("error: guard check failed: " + "; ".join(guard_errors))
    if not wchk["available"] and not args.report_only:
        raise SystemExit(
            f"error: missing pinned weights for {MODEL_KEY}; fetch with: {wchk['fetch_command']}"
        )

    results_root.mkdir(parents=True, exist_ok=True)
    if not (results_root / "experiment_spec.json").is_file():
        runs.put_json(results_root / "experiment_spec.json", spec_doc)

    train_summaries: dict[str, object] = {}
    if not args.report_only:
        for sd in ALL_SEEDS:
            m_base, r_base, z_single = _seed_dirs(
                root, sd, models_root=models_root, results_root=results_root
            )
            z_single.parent.mkdir(parents=True, exist_ok=True)
            pol = _new_maxvit_policy(sd)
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
            _move_donor_diagnostics_to_outputs(root, r_base, sd)

    new_slots = {
        sd: _verify_new_maxvit_slot(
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
        for sd in ALL_SEEDS
    }
    for sd in ALL_SEEDS:
        st = new_slots[sd]
        if not st["guard_ok"] or st["status"] != "completed":
            raise SystemExit(
                f"error: new MaxViT seed {sd} not completed cleanly (status={st['status']!r}, err={st['guard_error']})"
            )
        pm_sd, tr_sd = _load_probs_by_id(
            Path(str(st["results_dir_abs"])) / "val_metrics.json", val_id_set
        )
        if tr_sd != truth_by_id:
            raise SystemExit(f"error: truth mismatch in new MaxViT seed {sd}")
        probs[("new_maxvit", sd)] = pm_sd

    pkg = build_final_report_and_zip(
        root,
        refs=refs,
        new_slots=new_slots,
        probs=probs,
        truth_by_id=truth_by_id,
        groups=groups,
        dev_waves=dev_waves,
        red_by_id=red_by_id,
        val_ids=val_ids,
        test_ids=test_ids,
        replay=replay,
        spec_doc=spec_doc,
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
