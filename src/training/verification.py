"""Opt-in 3-seed matched verification queue at 224 px (SEEDRA vs ConvNeXt-Tiny vs Aux-Mask Control).

Keeps the ordinary 8-model Campaign 2 workflow and outputs completely untouched:
- Reuses Campaign 2 seed-42 `seedra` and `convnext_tiny` strictly read-only after verifying
  metadata, split fingerprint, code digest, and best.pt SHA-256.
- Runs 7 new fits in isolated per-seed destinations (`models/ablations/verification_224/seed_<S>/<arm>`
  and `results/ablations/verification_224/seed_<S>/<arm>`):
    1-4: seedra (s43), convnext_tiny (s43), seedra (s44), convnext_tiny (s44)
    5-7: convnext_tiny_mask (s42, s43, s44)
- Produces Macro-F1-first paired reporting, coupled 10,000-draw class-stratified whole-group
  bootstrap across seeds, LOGO sensitivity, equal-group-weighted secondary check, and a
  compact validation-only review ZIP (`no-upload/seedra-224-verification-review.zip`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from torch.nn import functional as F

from seedra.config import Config
from seedra.data.augment import (
    TRANSFORM_SPEC,
    AugmentPolicy,
    compute_joint_class_weights,
    make_rgb_loader,
    read_native_view_and_fg,
)
from seedra.data.split_burst import (
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    PARENT_FINGERPRINT,
    PARENT_VERSION,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.classifier import probabilities
from seedra.models.pins import PINS
from seedra.models.revised_seedra import (
    READOUT_REVISION,
    ModelSpec,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
)
from seedra.schema import ATTRS, canonical, confined, file_hash, fingerprint, joint_id
from seedra.training import runs
from seedra.training.campaign import (
    CAMPAIGN2_RUN_TAG,
    CAMPAIGN_ID,
    DEFAULT_ACCUM,
    DEFAULT_BACKBONE_LR,
    DEFAULT_BATCH,
    DEFAULT_CAM_EPOCHS,
    DEFAULT_EFFECTIVE_BATCH,
    DEFAULT_EPOCHS,
    DEFAULT_HEAD_LR,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    DEFAULT_SIZE,
    DIAGNOSTIC_SEED,
    VIEW_CAM_BASE,
    TrainingPolicy,
    _git_provenance,
    _model_identity,
    _scrub,
    campaign2_reference_bases,
    code_digest,
    evaluate_model_val,
    preflight,
    run_bg_swap_diagnostic,
    run_photometric_diagnostic,
    train_model,
    verify_review_zip,
)
from seedra.training.engine import initialize

VERIFICATION_CAMPAIGN_ID = "seedra_224_verification_v1"
EXPECTED_CAMPAIGN2_CAMPAIGN = CAMPAIGN_ID
EXPECTED_CAMPAIGN2_CODE_DIGEST = "a432767b15f3d4a7ad37601535d1539215577e6e65c11cda5e07a08ee50b880d"
VERIFICATION_SEEDS: tuple[int, ...] = (42, 43, 44)
VERIFICATION_ARMS: tuple[str, ...] = ("convnext_tiny", "convnext_tiny_mask", "seedra")
VERIFICATION_BOOTSTRAP_REPS = 10_000
VERIFICATION_BOOTSTRAP_SEED = DIAGNOSTIC_SEED
VERIFICATION_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    ("seedra_minus_convnext_tiny", "seedra", "convnext_tiny", "Full SEEDRA − Baseline"),
    (
        "convnext_tiny_mask_minus_convnext_tiny",
        "convnext_tiny_mask",
        "convnext_tiny",
        "Mask Control − Baseline",
    ),
    (
        "seedra_minus_convnext_tiny_mask",
        "seedra",
        "convnext_tiny_mask",
        "Full SEEDRA − Mask Control",
    ),
)

INIT_AND_DROPOUT_NOTES: dict[str, str] = {
    "convnext_tiny": (
        "Pinned convnext_tiny.in12k_ft_in1k backbone + 3 direct Linear(768, 2) heads "
        "(baseline_dropout=0.0). Direct heads are initialized immediately after backbone load."
    ),
    "convnext_tiny_mask": (
        "Identical pinned backbone + 3 direct Linear(768, 2) heads (baseline_dropout=0.0) "
        "initialized BEFORE ForegroundMaskHead so initial encoder and classifier head weights "
        "match convnext_tiny bit-for-bit on the same seed. ForegroundMaskHead receives 0.1 aux "
        "mask loss over encoder stages[0..2] only and never enters classification logits."
    ),
    "seedra": (
        "Identical pinned backbone + RevisedSeedraReadout (gated_residual_adaptive_photometry_v2): "
        "direct native Linear(768, 2) heads (base_heads, dropout=0.0) plus gated evidence MLPs "
        "(dropout=0.1, residual gates sigmoid(-1.7346)=0.15) and post-LN adaptive photometric "
        "reliability gating. Because RevisedSeedraReadout constructs mask_head and evidence "
        "projections before base_heads, its RNG draw sequence for base_heads differs from "
        "convnext_tiny; neither original Campaign 2 arm was altered."
    ),
}


@dataclass(frozen=True)
class VerificationSlot:
    slot_order: int
    arm_key: str
    seed: int
    mode: str  # "reuse" or "fit"
    role: str  # "full", "baseline", or "mask_control"

    def label(self) -> str:
        return f"{self.arm_key}@s{self.seed}"

    def to_dict(self) -> dict[str, object]:
        return {
            "slot_order": self.slot_order,
            "arm_key": self.arm_key,
            "seed": self.seed,
            "mode": self.mode,
            "role": self.role,
        }


# Exact 9-slot matrix: 2 reused read-only Campaign 2 fits, then 4 full/baseline fits FIRST,
# followed by the 3 auxiliary-mask control fits.
VERIFICATION_SLOTS: tuple[VerificationSlot, ...] = (
    VerificationSlot(0, "seedra", 42, "reuse", "full"),
    VerificationSlot(0, "convnext_tiny", 42, "reuse", "baseline"),
    VerificationSlot(1, "seedra", 43, "fit", "full"),
    VerificationSlot(2, "convnext_tiny", 43, "fit", "baseline"),
    VerificationSlot(3, "seedra", 44, "fit", "full"),
    VerificationSlot(4, "convnext_tiny", 44, "fit", "baseline"),
    VerificationSlot(5, "convnext_tiny_mask", 42, "fit", "mask_control"),
    VerificationSlot(6, "convnext_tiny_mask", 43, "fit", "mask_control"),
    VerificationSlot(7, "convnext_tiny_mask", 44, "fit", "mask_control"),
)

FIT_SLOTS: tuple[VerificationSlot, ...] = tuple(s for s in VERIFICATION_SLOTS if s.mode == "fit")
REUSE_SLOTS: tuple[VerificationSlot, ...] = tuple(
    s for s in VERIFICATION_SLOTS if s.mode == "reuse"
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _verification_roots(
    root: Path,
    *,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    root = Path(root).resolve()
    m_root = (
        Path(models_base).resolve()
        if models_base is not None
        else confined(root, "models/ablations/verification_224")
    )
    r_root = (
        Path(results_base).resolve()
        if results_base is not None
        else confined(root, "results/ablations/verification_224")
    )
    z_path = (
        Path(zip_path).resolve()
        if zip_path is not None
        else confined(root, "no-upload/seedra-224-verification-review.zip")
    )
    # Guard: never allow verification queue to point directly at Campaign 2 default paths!
    if m_root == confined(root, "models") or r_root == confined(root, "results"):
        raise ValueError(
            "verification queue must write to isolated verification_224 directories, "
            "not Campaign 2 root models/ or results/"
        )
    if z_path == confined(root, "no-upload/seedra-224-review.zip"):
        raise ValueError("verification queue refuses to overwrite default seedra-224-review.zip")
    return m_root, r_root, z_path


def _slot_bases(
    root: Path,
    slot: VerificationSlot,
    *,
    v_models_root: Path,
    v_results_root: Path,
) -> tuple[Path, Path]:
    """Return (models_base, results_base) for one slot (Campaign 2 read-only for reuse slots)."""
    if slot.mode == "reuse":
        return campaign2_reference_bases(root)
    return v_models_root / f"seed_{slot.seed}", v_results_root / f"seed_{slot.seed}"


def validate_verification_policy(policy: TrainingPolicy) -> None:
    """Enforce exact Campaign 2 locked recipe for matched 224 px verification."""
    errs: list[str] = []
    if policy.size != DEFAULT_SIZE:
        errs.append(f"size must be {DEFAULT_SIZE}, got {policy.size}")
    if policy.epochs != DEFAULT_EPOCHS:
        errs.append(f"epochs must be {DEFAULT_EPOCHS}, got {policy.epochs}")
    if policy.patience != DEFAULT_PATIENCE:
        errs.append(f"patience must be {DEFAULT_PATIENCE}, got {policy.patience}")
    if policy.cam_epochs != DEFAULT_CAM_EPOCHS:
        errs.append(f"cam_epochs must be {DEFAULT_CAM_EPOCHS}, got {policy.cam_epochs}")
    if not math.isclose(policy.backbone_lr, DEFAULT_BACKBONE_LR, rel_tol=1e-9):
        errs.append(f"backbone_lr must be {DEFAULT_BACKBONE_LR}, got {policy.backbone_lr}")
    if not math.isclose(policy.head_lr, DEFAULT_HEAD_LR, rel_tol=1e-9):
        errs.append(f"head_lr must be {DEFAULT_HEAD_LR}, got {policy.head_lr}")
    if policy.effective_batch != DEFAULT_EFFECTIVE_BATCH:
        errs.append(
            f"effective_batch must be {DEFAULT_EFFECTIVE_BATCH}, got {policy.effective_batch}"
        )
    if policy.batch_override not in (None, DEFAULT_BATCH):
        errs.append(f"batch_override must be None or {DEFAULT_BATCH}, got {policy.batch_override}")
    if policy.accum_override not in (None, DEFAULT_ACCUM):
        errs.append(f"accum_override must be None or {DEFAULT_ACCUM}, got {policy.accum_override}")
    if policy.seed != DEFAULT_SEED:
        errs.append(
            f"--verify-224 manages seeds {VERIFICATION_SEEDS} automatically; "
            f"do not override --seed (got {policy.seed})"
        )
    if not (policy.class_weights and policy.cosine_cam and policy.mask_loss):
        errs.append("verification requires class_weights, cosine_cam, and mask_loss all enabled")
    default_aug = AugmentPolicy().to_dict()
    if policy.augment.to_dict() != default_aug:
        errs.append("verification requires the exact default Campaign 2 augmentation policy")
    if errs:
        raise ValueError("locked verification recipe violation: " + "; ".join(errs))


def _slot_policy(base_policy: TrainingPolicy, seed: int) -> TrainingPolicy:
    return TrainingPolicy(
        augment=base_policy.augment,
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
        workers=int(base_policy.workers),
        effective_batch=DEFAULT_EFFECTIVE_BATCH,
        batch_override=DEFAULT_BATCH,
        accum_override=DEFAULT_ACCUM,
    )


def verify_reused_campaign2_slot(
    root: Path,
    arm_key: str,
    *,
    expected_val_ids: set[str] | None = None,
    verify_ckpt_hash: bool = True,
) -> dict[str, object]:
    """Strictly read-only integrity verification of one Campaign 2 seed-42 artifact."""
    root = Path(root).resolve()
    if arm_key not in ("seedra", "convnext_tiny"):
        raise ValueError(f"only seedra and convnext_tiny may be reused from Campaign 2: {arm_key}")

    c2_models, c2_results = campaign2_reference_bases(root)
    res_dir = c2_results / arm_key
    hf_dir = c2_models / arm_key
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
            errors.append(f"missing required Campaign 2 file: {req.relative_to(root)}")
    if errors:
        return {"ok": False, "arm_key": arm_key, "seed": 42, "errors": errors}

    state = json.loads((res_dir / "state.json").read_text())
    meta = json.loads((res_dir / "metadata.json").read_text())
    arts = json.loads((res_dir / "artifacts.json").read_text())
    val_doc = json.loads((res_dir / "val_metrics.json").read_text())
    ident = meta.get("identity", {})
    cfg_d = ident.get("config", {})
    tr_d = cfg_d.get("training", {})
    dt_d = cfg_d.get("data", {})
    pin = PINS["convnext_tiny"]

    if state.get("status") != "completed":
        errors.append(f"state is not completed: {state.get('status')!r}")
    if ident.get("campaign") != EXPECTED_CAMPAIGN2_CAMPAIGN:
        errors.append(f"unexpected campaign: {ident.get('campaign')!r}")
    if ident.get("code_digest") != EXPECTED_CAMPAIGN2_CODE_DIGEST:
        errors.append(f"unexpected Campaign 2 code_digest: {ident.get('code_digest')!r}")
    if ident.get("split_version") != SPLIT_VERSION:
        errors.append(f"unexpected split_version: {ident.get('split_version')!r}")
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append(f"unexpected split_fingerprint: {ident.get('split_fingerprint')!r}")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append(f"unexpected native_cache: {ident.get('native_cache')!r}")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or dt_d.get("view") != "cropped":
        errors.append(f"unexpected data config: size={dt_d.get('size')} view={dt_d.get('view')}")
    if (
        tr_d.get("seed") != 42
        or tr_d.get("epochs") != DEFAULT_EPOCHS
        or tr_d.get("patience") != DEFAULT_PATIENCE
        or tr_d.get("batch") != DEFAULT_BATCH
        or tr_d.get("accumulation") != DEFAULT_ACCUM
        or not math.isclose(float(tr_d.get("backbone_lr", -1)), DEFAULT_BACKBONE_LR, rel_tol=1e-9)
        or not math.isclose(float(tr_d.get("lr", -1)), DEFAULT_HEAD_LR, rel_tol=1e-9)
        or not math.isclose(float(tr_d.get("weight_decay", -1)), 0.03, rel_tol=1e-9)
        or ident.get("cam_epochs") != DEFAULT_CAM_EPOCHS
        or ident.get("view_cam_base") != VIEW_CAM_BASE
    ):
        errors.append("Campaign 2 hyperparameter mismatch")

    best_sha_expected = arts.get("best")
    if verify_ckpt_hash and file_hash(best_pt) != best_sha_expected:
        errors.append("best.pt SHA-256 mismatch vs artifacts.json")
    if val_doc.get("best_sha256") != best_sha_expected:
        errors.append("val_metrics.json best_sha256 mismatch vs artifacts.json")
    if val_doc.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("val_metrics.json split_fingerprint mismatch")
    records = val_doc.get("records") or []
    if len(records) != TARGET_VAL:
        errors.append(f"val_metrics.json has {len(records)} records, expected {TARGET_VAL}")
    elif expected_val_ids is not None:
        got_ids = {str(r["sample_id"]) for r in records}
        if got_ids != expected_val_ids:
            errors.append("val_metrics.json sample_id set does not match frozen split val IDs")

    return {
        "ok": not errors,
        "arm_key": arm_key,
        "seed": 42,
        "mode": "reuse",
        "run_id": meta.get("id"),
        "campaign": ident.get("campaign"),
        "code_digest": ident.get("code_digest"),
        "best_epoch": state.get("best_epoch"),
        "epochs_completed": state.get("epochs_completed"),
        "best_sha256": best_sha_expected,
        "val_macro_f1": round(float(val_doc["metrics"]["joint"]["macro_f1_all"]), 6),
        "val_accuracy": round(float(val_doc["metrics"]["joint"]["accuracy"]), 6),
        "val_nll": round(float(val_doc["metrics"]["joint"]["calibration"]["nll"]), 6),
        "val_correct": int(val_doc["correct"]),
        "results_dir": str(res_dir.relative_to(root)),
        "hf_model_dir": str(hf_dir.relative_to(root)),
        "errors": errors,
    }


def _check_fit_slot_status(
    root: Path,
    slot: VerificationSlot,
    base_policy: TrainingPolicy,
    *,
    v_models_root: Path,
    v_results_root: Path,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
) -> dict[str, object]:
    """Inspect a fit slot and guard against stale outputs or mismatched seeds."""
    spec = get_model_spec(slot.arm_key, include_controls=True)
    pol = _slot_policy(base_policy, slot.seed)
    m_base, r_base = _slot_bases(
        root, slot, v_models_root=v_models_root, v_results_root=v_results_root
    )
    hf_dir = m_base / spec.key
    ckpt_dir = hf_dir / "checkpoints"
    res_dir = r_base / spec.key
    meta_p = res_dir / "metadata.json"
    state_p = res_dir / "state.json"
    arts_p = res_dir / "artifacts.json"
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
        root,
        cfg,
        spec,
        pol,
        manifest_sha,
        split_fp,
        index_fp,
        campaign_id=VERIFICATION_CAMPAIGN_ID,
    )

    guard_error: str | None = None
    status = "not_started"
    best_epoch = None
    epochs_done = 0

    if meta_p.is_file():
        saved_meta = json.loads(meta_p.read_text())
        saved_ident = saved_meta.get("identity", {})
        saved_seed = saved_ident.get("config", {}).get("training", {}).get("seed")
        if saved_seed != slot.seed:
            guard_error = (
                f"mismatched seed in {res_dir}: found seed={saved_seed}, expected {slot.seed}"
            )
        elif saved_ident.get("campaign") != VERIFICATION_CAMPAIGN_ID:
            guard_error = (
                f"stale campaign output in {res_dir}: found {saved_ident.get('campaign')!r}"
            )
        elif saved_ident != expected_ident:
            guard_error = (
                f"incompatible identity in {res_dir} (code, split, policy, or pin changed)"
            )
        else:
            st = json.loads(state_p.read_text()) if state_p.is_file() else {"status": "created"}
            status = str(st.get("status", "created"))
            best_epoch = st.get("best_epoch")
            hist_p = res_dir / "history.json"
            if hist_p.is_file():
                epochs_done = len(json.loads(hist_p.read_text()))
            if status == "completed":
                arts = json.loads(arts_p.read_text()) if arts_p.is_file() else {}
                if not best_pt.is_file() or file_hash(best_pt) != arts.get("best"):
                    guard_error = (
                        f"completed slot {slot.label()} best.pt missing or digest mismatch"
                    )
    else:
        # Guard against stale orphan files in a supposedly fresh slot directory!
        orphans = [
            p.name
            for d in (res_dir, ckpt_dir)
            if d.is_dir()
            for p in d.iterdir()
            if p.name != ".lock"
        ]
        if orphans:
            guard_error = (
                f"stale orphan files in uninitialized slot {slot.label()}: {sorted(orphans)}"
            )

    return {
        **slot.to_dict(),
        "label": slot.label(),
        "status": status,
        "resumable": bool(last_pt.is_file() and status != "completed" and guard_error is None),
        "best_epoch": best_epoch,
        "epochs_completed": epochs_done,
        "guard_ok": guard_error is None,
        "guard_error": guard_error,
        "hf_model_dir": str(hf_dir.relative_to(root))
        if hf_dir.is_relative_to(root)
        else str(hf_dir),
        "results_dir": str(res_dir.relative_to(root))
        if res_dir.is_relative_to(root)
        else str(res_dir),
    }


def estimate_verification_runtime(root: Path) -> dict[str, object]:
    """Estimate wall-clock runtime for the 7 new fits from measured Campaign 2 logs with uncertainty."""
    root = Path(root).resolve()

    def _measured(key: str, fallback_sec_ep: float, fallback_ep: int) -> dict[str, float]:
        _, c2_results = campaign2_reference_bases(root)
        hp = c2_results / key / "history.json"
        if hp.is_file():
            hist = json.loads(hp.read_text())
            if hist:
                ep_secs = [float(h.get("seconds", 0.0)) for h in hist]
                total = float(sum(ep_secs))
                return {
                    "epochs": float(len(hist)),
                    "total_seconds": round(total, 1),
                    "sec_per_epoch_mean": round(total / len(hist), 2),
                    "sec_per_epoch_sd": round(float(np.std(ep_secs, ddof=1)), 2)
                    if len(ep_secs) > 1
                    else 0.0,
                }
        return {
            "epochs": float(fallback_ep),
            "total_seconds": round(fallback_sec_ep * fallback_ep, 1),
            "sec_per_epoch_mean": fallback_sec_ep,
            "sec_per_epoch_sd": 0.0,
        }

    m_seedra = _measured("seedra", 72.2, 18)
    m_base = _measured("convnext_tiny", 54.8, 40)
    # Auxiliary FPN mask head adds a small 3-layer conv head + BCE/Dice (no SDPA / no math SDPA).
    mask_sec_ep_est = round(m_base["sec_per_epoch_mean"] + 5.0, 2)
    eval_diag_sec_per_fit = 150.0  # val eval + 3-swap BG/CAM diag + 13-cond photometric diag

    # Expected epochs span patience-12 early stop uncertainty:
    # low: early peak (16-22 ep), central: Campaign 2 observed (18 ep seedra, 35-40 ep convnext),
    # high: late convergence up to full 50-epoch budget.
    low_s = (
        2 * (16 * m_seedra["sec_per_epoch_mean"])
        + 2 * (22 * m_base["sec_per_epoch_mean"])
        + 3 * (20 * mask_sec_ep_est)
        + 7 * 120.0
    )
    mid_s = (
        2 * (22 * m_seedra["sec_per_epoch_mean"])
        + 2 * (36 * m_base["sec_per_epoch_mean"])
        + 3 * (30 * mask_sec_ep_est)
        + 7 * eval_diag_sec_per_fit
    )
    high_s = (
        2 * (45 * m_seedra["sec_per_epoch_mean"])
        + 2 * (50 * m_base["sec_per_epoch_mean"])
        + 3 * (50 * mask_sec_ep_est)
        + 7 * 210.0
    )

    return {
        "measured_campaign2_seed42": {
            "seedra": m_seedra,
            "convnext_tiny": m_base,
            "convnext_tiny_mask_estimated_sec_per_epoch": mask_sec_ep_est,
        },
        "new_fits_count": len(FIT_SLOTS),
        "estimated_total_hours_central": round(mid_s / 3600.0, 2),
        "estimated_total_hours_range": [round(low_s / 3600.0, 2), round(high_s / 3600.0, 2)],
        "estimated_total_minutes_central": round(mid_s / 60.0, 1),
        "estimated_total_minutes_range": [round(low_s / 60.0, 1), round(high_s / 60.0, 1)],
        "uncertainty_note": (
            "Primary runtime uncertainty is patience-12 early stopping (16-50 epochs per fit). "
            "Estimates include validation inference plus paired BG-swap and photometric diagnostics "
            "(~2-3.5 min per fit) on the local RTX 5070 Ti."
        ),
    }


def _check_active_writers(root: Path, v_results_root: Path) -> None:
    """Refuse to run if any main-campaign training writer lock is currently held."""
    main_parent = confined(root, "results/main")
    lock_paths = [confined(root, "results/.training.lock")]
    if main_parent.is_dir():
        lock_paths.extend(sorted(main_parent.glob("*/.training.lock")))
    for c2_lock_path in lock_paths:
        if c2_lock_path.exists():
            c2_lock = FileLock(str(c2_lock_path), timeout=0)
            try:
                c2_lock.acquire(timeout=0)
                c2_lock.release()
            except Timeout as exc:
                raise RuntimeError(
                    f"active writer detected on main-campaign lock ({c2_lock_path}); "
                    "refusing concurrent verification execution"
                ) from exc


# ---------------------------------------------------------------------------
# Statistical analysis: coupled 10,000-draw multi-seed whole-group bootstrap,
# per-group deltas, leave-one-group-out (LOGO) sensitivity, equal-group check
# ---------------------------------------------------------------------------


def _sample_sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def _cm_scores(cm: np.ndarray, present_classes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute (accuracy, macro_f1) from confusion matrices shaped (..., 8, 8)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    acc = tp.sum(-1) / np.maximum(cm.sum((-1, -2)), 1)
    denom = cm.sum(-1) + cm.sum(-2)
    f1 = (2.0 * tp / np.maximum(denom, 1))[..., present_classes].mean(-1)
    return acc, f1


def coupled_multiseed_group_bootstrap(
    y: np.ndarray,
    groups: list[str],
    left_by_seed: dict[int, dict[str, np.ndarray]],
    right_by_seed: dict[int, dict[str, np.ndarray]],
    *,
    reps: int = VERIFICATION_BOOTSTRAP_REPS,
    bootstrap_seed: int = VERIFICATION_BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Coupled class-stratified whole-group bootstrap across paired arms and all seeds.

    In each of `reps` draws, resamples each class's whole validation groups with replacement
    and applies that EXACT SAME group draw to BOTH arms and ALL training seeds, then averages
    the within-seed paired deltas inside that draw. Training-seed variability is kept separate
    via sample SD (ddof=1) across seeds. Never computes or advertises a doubled bootstrap tail
    fraction as definitive proof.
    """
    common_seeds = sorted(set(left_by_seed) & set(right_by_seed))
    if not common_seeds:
        raise ValueError("no overlapping seeds between arms for paired bootstrap")

    gid_to_idx: dict[str, int] = {}
    group_ids: list[str] = []
    group_classes: list[set[int]] = []
    for i, g in enumerate(groups):
        if g not in gid_to_idx:
            gid_to_idx[g] = len(group_ids)
            group_ids.append(g)
            group_classes.append(set())
        group_classes[gid_to_idx[g]].add(int(y[i]))

    n_groups = len(group_ids)
    n_seeds = len(common_seeds)
    class_to_groups: dict[int, list[int]] = {}
    for gi, cs in enumerate(group_classes):
        if len(cs) != 1:
            raise ValueError(f"group {group_ids[gi]} is not class-pure: {sorted(cs)}")
        cid = next(iter(cs))
        class_to_groups.setdefault(cid, []).append(gi)

    present_classes = sorted(class_to_groups)
    class_group_arrays = [np.asarray(class_to_groups[c], dtype=np.int64) for c in present_classes]
    groups_per_class = {f"c{c}": len(class_to_groups[c]) for c in present_classes}
    single_group_classes = [int(c) for c in present_classes if len(class_to_groups[c]) == 1]

    # Build per-group, per-seed, per-arm (0=left, 1=right) tables: (G, S, 2, 8, 8)
    tables = np.zeros((n_groups, n_seeds, 2, 8, 8), dtype=np.int64)
    nll_g = np.zeros((n_groups, n_seeds, 2), dtype=np.float64)
    br_g = np.zeros((n_groups, n_seeds, 2), dtype=np.float64)
    g_sizes = np.zeros(n_groups, dtype=np.int64)

    g_idx_arr = np.asarray([gid_to_idx[g] for g in groups], dtype=np.int64)
    for gi in range(n_groups):
        g_sizes[gi] = int(np.sum(g_idx_arr == gi))

    for s_i, sd in enumerate(common_seeds):
        pl = left_by_seed[sd]["preds"]
        pr = right_by_seed[sd]["preds"]
        nl = left_by_seed[sd]["nll"]
        nr = right_by_seed[sd]["nll"]
        bl = left_by_seed[sd]["brier"]
        br = right_by_seed[sd]["brier"]
        for i in range(len(y)):
            gi = int(g_idx_arr[i])
            yi = int(y[i])
            tables[gi, s_i, 0, yi, int(pl[i])] += 1
            tables[gi, s_i, 1, yi, int(pr[i])] += 1
            nll_g[gi, s_i, 0] += float(nl[i])
            nll_g[gi, s_i, 1] += float(nr[i])
            br_g[gi, s_i, 0] += float(bl[i])
            br_g[gi, s_i, 1] += float(br[i])

    # Observed per-seed paired deltas
    obs_cm = tables.sum(axis=0)  # (S, 2, 8, 8)
    obs_acc, obs_f1 = _cm_scores(obs_cm, present_classes)  # (S, 2)
    tot_n = max(1, int(g_sizes.sum()))
    obs_nll = nll_g.sum(axis=0) / tot_n  # (S, 2)
    obs_br = br_g.sum(axis=0) / tot_n  # (S, 2)

    per_seed_deltas: dict[str, dict[str, float]] = {}
    f1_seed_d: list[float] = []
    acc_seed_d: list[float] = []
    nll_seed_d: list[float] = []
    br_seed_d: list[float] = []
    for s_i, sd in enumerate(common_seeds):
        df1 = float(obs_f1[s_i, 1] - obs_f1[s_i, 0])
        dacc = float(obs_acc[s_i, 1] - obs_acc[s_i, 0])
        dnll = float(obs_nll[s_i, 1] - obs_nll[s_i, 0])
        dbr = float(obs_br[s_i, 1] - obs_br[s_i, 0])
        f1_seed_d.append(df1)
        acc_seed_d.append(dacc)
        nll_seed_d.append(dnll)
        br_seed_d.append(dbr)
        per_seed_deltas[str(sd)] = {
            "macro_f1_delta": df1,
            "accuracy_delta": dacc,
            "nll_delta": dnll,
            "brier_delta": dbr,
        }

    # Coupled chunked bootstrap: draw identical group indices across both arms & all seeds.
    rng = np.random.default_rng(bootstrap_seed)
    f1_draws = np.empty(reps, dtype=np.float64)
    acc_draws = np.empty(reps, dtype=np.float64)
    nll_draws = np.empty(reps, dtype=np.float64)
    br_draws = np.empty(reps, dtype=np.float64)
    absent_class_replicates = 0

    chunk = 500
    for start in range(0, reps, chunk):
        end = min(reps, start + chunk)
        k = end - start
        sel_parts = [
            arr[rng.integers(0, len(arr), size=(k, len(arr)))] for arr in class_group_arrays
        ]
        sel = np.concatenate(sel_parts, axis=1)  # (k, G)
        # Sum selected groups using bincount/weight matrix: weights (k, G)
        # Faster & exact: gather and sum along group axis
        cm_d = tables[sel].sum(axis=1)  # (k, S, 2, 8, 8)
        if np.any(cm_d[:, 0, 0].sum(axis=-1)[:, present_classes] <= 0):
            absent_class_replicates += int(
                np.sum(np.any(cm_d[:, 0, 0].sum(axis=-1)[:, present_classes] <= 0, axis=1))
            )
        a_d, f_d = _cm_scores(cm_d, present_classes)  # (k, S, 2)
        # Average paired within-seed deltas inside each draw!
        f1_draws[start:end] = (f_d[:, :, 1] - f_d[:, :, 0]).mean(axis=1)
        acc_draws[start:end] = (a_d[:, :, 1] - a_d[:, :, 0]).mean(axis=1)

        tot_n_d = np.maximum(g_sizes[sel].sum(axis=1), 1)[:, None]  # (k, 1)
        nll_d = nll_g[sel].sum(axis=1) / tot_n_d[:, :, None]  # (k, S, 2)
        br_d = br_g[sel].sum(axis=1) / tot_n_d[:, :, None]  # (k, S, 2)
        nll_draws[start:end] = (nll_d[:, :, 1] - nll_d[:, :, 0]).mean(axis=1)
        br_draws[start:end] = (br_d[:, :, 1] - br_d[:, :, 0]).mean(axis=1)

    return {
        "method": "coupled_multiseed_class_stratified_whole_group_bootstrap",
        "replicates": int(reps),
        "bootstrap_seed": int(bootstrap_seed),
        "seeds_included": common_seeds,
        "resampling_groups": n_groups,
        "groups_per_class": groups_per_class,
        "single_group_classes": single_group_classes,
        "absent_class_replicates": absent_class_replicates,
        "macro_f1_delta_mean": float(np.mean(f1_seed_d)),
        "macro_f1_delta_seed_sd": _sample_sd(f1_seed_d),
        "macro_f1_ci95": np.quantile(f1_draws, [0.025, 0.975]).tolist(),
        "accuracy_delta_mean": float(np.mean(acc_seed_d)),
        "accuracy_delta_seed_sd": _sample_sd(acc_seed_d),
        "accuracy_ci95": np.quantile(acc_draws, [0.025, 0.975]).tolist(),
        "nll_delta_mean": float(np.mean(nll_seed_d)),
        "nll_delta_seed_sd": _sample_sd(nll_seed_d),
        "nll_ci95": np.quantile(nll_draws, [0.025, 0.975]).tolist(),
        "brier_delta_mean": float(np.mean(br_seed_d)),
        "brier_delta_seed_sd": _sample_sd(br_seed_d),
        "brier_ci95": np.quantile(br_draws, [0.025, 0.975]).tolist(),
        "per_seed_deltas": per_seed_deltas,
        "scope_note": (
            "95% percentile bootstrap intervals are conditional on the sampled whole validation "
            "capture-burst groups (identical group draw across both arms and all included seeds "
            "within each replicate; three copies of 757 images are never treated as independent). "
            "Training-seed variability is reported separately via sample SD (ddof=1) across seeds. "
            "No bootstrap tail fraction is doubled or interpreted as a definitive superiority p-value."
        ),
    }


def coupled_interaction_group_bootstrap(
    y: np.ndarray,
    groups: list[str],
    a_high_by_seed: dict[int, dict[str, np.ndarray]],
    a_low_by_seed: dict[int, dict[str, np.ndarray]],
    b_high_by_seed: dict[int, dict[str, np.ndarray]],
    b_low_by_seed: dict[int, dict[str, np.ndarray]],
    *,
    reps: int = VERIFICATION_BOOTSTRAP_REPS,
    bootstrap_seed: int = VERIFICATION_BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Coupled whole-group bootstrap for difference-in-differences (A_high - A_low) - (B_high - B_low).

    Uses identical class-stratified whole-group draws across all four arm-condition sets and all
    training seeds within each replicate, averaging paired seed interactions inside each draw.
    """
    common_seeds = sorted(
        set(a_high_by_seed) & set(a_low_by_seed) & set(b_high_by_seed) & set(b_low_by_seed)
    )
    if not common_seeds:
        raise ValueError("no overlapping seeds across all four cohorts for interaction bootstrap")

    gid_to_idx: dict[str, int] = {}
    group_ids: list[str] = []
    group_classes: list[set[int]] = []
    for i, g in enumerate(groups):
        if g not in gid_to_idx:
            gid_to_idx[g] = len(group_ids)
            group_ids.append(g)
            group_classes.append(set())
        group_classes[gid_to_idx[g]].add(int(y[i]))

    n_groups = len(group_ids)
    n_seeds = len(common_seeds)
    class_to_groups: dict[int, list[int]] = {}
    for gi, cs in enumerate(group_classes):
        if len(cs) != 1:
            raise ValueError(f"group {group_ids[gi]} is not class-pure: {sorted(cs)}")
        class_to_groups.setdefault(next(iter(cs)), []).append(gi)

    present_classes = sorted(class_to_groups)
    class_group_arrays = [np.asarray(class_to_groups[c], dtype=np.int64) for c in present_classes]

    # Arm axis: 0=a_low, 1=a_high, 2=b_low, 3=b_high
    series = (a_low_by_seed, a_high_by_seed, b_low_by_seed, b_high_by_seed)
    tables = np.zeros((n_groups, n_seeds, 4, 8, 8), dtype=np.int64)
    nll_g = np.zeros((n_groups, n_seeds, 4), dtype=np.float64)
    br_g = np.zeros((n_groups, n_seeds, 4), dtype=np.float64)
    g_idx_arr = np.asarray([gid_to_idx[g] for g in groups], dtype=np.int64)
    g_sizes = np.bincount(g_idx_arr, minlength=n_groups).astype(np.int64)

    for s_i, sd in enumerate(common_seeds):
        for a_i, src in enumerate(series):
            pr = src[sd]["preds"]
            nl = src[sd]["nll"]
            br = src[sd]["brier"]
            for i in range(len(y)):
                gi = int(g_idx_arr[i])
                yi = int(y[i])
                tables[gi, s_i, a_i, yi, int(pr[i])] += 1
                nll_g[gi, s_i, a_i] += float(nl[i])
                br_g[gi, s_i, a_i] += float(br[i])

    obs_acc, obs_f1 = _cm_scores(tables.sum(axis=0), present_classes)
    tot_n = max(1, int(g_sizes.sum()))
    obs_nll = nll_g.sum(axis=0) / tot_n
    obs_br = br_g.sum(axis=0) / tot_n

    per_seed: dict[str, dict[str, float]] = {}
    f1_sd_vals, acc_sd_vals, nll_sd_vals, br_sd_vals = [], [], [], []
    for s_i, sd in enumerate(common_seeds):
        if1 = float((obs_f1[s_i, 1] - obs_f1[s_i, 0]) - (obs_f1[s_i, 3] - obs_f1[s_i, 2]))
        iacc = float((obs_acc[s_i, 1] - obs_acc[s_i, 0]) - (obs_acc[s_i, 3] - obs_acc[s_i, 2]))
        inll = float((obs_nll[s_i, 1] - obs_nll[s_i, 0]) - (obs_nll[s_i, 3] - obs_nll[s_i, 2]))
        ibr = float((obs_br[s_i, 1] - obs_br[s_i, 0]) - (obs_br[s_i, 3] - obs_br[s_i, 2]))
        f1_sd_vals.append(if1)
        acc_sd_vals.append(iacc)
        nll_sd_vals.append(inll)
        br_sd_vals.append(ibr)
        per_seed[str(sd)] = {
            "macro_f1_interaction": if1,
            "accuracy_interaction": iacc,
            "nll_interaction": inll,
            "brier_interaction": ibr,
        }

    rng = np.random.default_rng(bootstrap_seed)
    f1_draws = np.empty(reps, dtype=np.float64)
    acc_draws = np.empty(reps, dtype=np.float64)
    nll_draws = np.empty(reps, dtype=np.float64)
    br_draws = np.empty(reps, dtype=np.float64)

    chunk = 500
    for start in range(0, reps, chunk):
        end = min(reps, start + chunk)
        k = end - start
        sel = np.concatenate(
            [arr[rng.integers(0, len(arr), size=(k, len(arr)))] for arr in class_group_arrays],
            axis=1,
        )
        cm_d = tables[sel].sum(axis=1)
        a_d, f_d = _cm_scores(cm_d, present_classes)
        f1_draws[start:end] = ((f_d[:, :, 1] - f_d[:, :, 0]) - (f_d[:, :, 3] - f_d[:, :, 2])).mean(
            axis=1
        )
        acc_draws[start:end] = ((a_d[:, :, 1] - a_d[:, :, 0]) - (a_d[:, :, 3] - a_d[:, :, 2])).mean(
            axis=1
        )
        tot_n_d = np.maximum(g_sizes[sel].sum(axis=1), 1)[:, None, None]
        nll_d = nll_g[sel].sum(axis=1) / tot_n_d
        br_d = br_g[sel].sum(axis=1) / tot_n_d
        nll_draws[start:end] = (
            (nll_d[:, :, 1] - nll_d[:, :, 0]) - (nll_d[:, :, 3] - nll_d[:, :, 2])
        ).mean(axis=1)
        br_draws[start:end] = (
            (br_d[:, :, 1] - br_d[:, :, 0]) - (br_d[:, :, 3] - br_d[:, :, 2])
        ).mean(axis=1)

    return {
        "method": "coupled_multiseed_interaction_whole_group_bootstrap",
        "replicates": int(reps),
        "bootstrap_seed": int(bootstrap_seed),
        "seeds_included": common_seeds,
        "resampling_groups": n_groups,
        "macro_f1_delta_mean": float(np.mean(f1_sd_vals)),
        "macro_f1_delta_seed_sd": _sample_sd(f1_sd_vals),
        "macro_f1_ci95": np.quantile(f1_draws, [0.025, 0.975]).tolist(),
        "accuracy_delta_mean": float(np.mean(acc_sd_vals)),
        "accuracy_delta_seed_sd": _sample_sd(acc_sd_vals),
        "accuracy_ci95": np.quantile(acc_draws, [0.025, 0.975]).tolist(),
        "nll_delta_mean": float(np.mean(nll_sd_vals)),
        "nll_delta_seed_sd": _sample_sd(nll_sd_vals),
        "nll_ci95": np.quantile(nll_draws, [0.025, 0.975]).tolist(),
        "brier_delta_mean": float(np.mean(br_sd_vals)),
        "brier_delta_seed_sd": _sample_sd(br_sd_vals),
        "brier_ci95": np.quantile(br_draws, [0.025, 0.975]).tolist(),
        "per_seed_interactions": per_seed,
    }


def compute_equal_group_weighted_metrics(
    y: np.ndarray,
    preds: np.ndarray,
    groups: list[str],
) -> dict[str, object]:
    """Secondary check weighting every validation group equally (weight 1/n_g per image)."""
    gid_to_idx: dict[str, int] = {}
    group_ids: list[str] = []
    for g in groups:
        if g not in gid_to_idx:
            gid_to_idx[g] = len(group_ids)
            group_ids.append(g)
    n_groups = len(group_ids)
    counts = np.zeros((n_groups, 8, 8), dtype=np.float64)
    sizes = np.zeros(n_groups, dtype=np.float64)
    for i, g in enumerate(groups):
        gi = gid_to_idx[g]
        counts[gi, int(y[i]), int(preds[i])] += 1.0
        sizes[gi] += 1.0

    # Each group contributes exact total weight 1.0 to the weighted confusion matrix.
    w_cm = (counts / np.maximum(sizes[:, None, None], 1.0)).sum(axis=0)  # (8, 8)
    present = [c for c in range(8) if w_cm[c].sum() > 0]
    tp = np.diag(w_cm)
    eq_acc = float(tp.sum() / max(w_cm.sum(), 1e-12))
    denom = w_cm.sum(axis=1) + w_cm.sum(axis=0)
    per_cls_f1 = {f"c{c}": float(2.0 * tp[c] / max(denom[c], 1e-12)) for c in present}
    eq_macro_f1 = float(np.mean([per_cls_f1[f"c{c}"] for c in present]))
    return {
        "n_groups": n_groups,
        "equal_group_macro_f1": eq_macro_f1,
        "equal_group_accuracy": eq_acc,
        "per_class_f1": per_cls_f1,
    }


def compute_group_breakdown_and_logo(
    y: np.ndarray,
    groups: list[str],
    waves: list[str],
    preds_by_arm_seed: dict[str, dict[int, np.ndarray]],
) -> dict[str, object]:
    """Per-group sizes/deltas and leave-one-group-out (LOGO) sensitivity across all 32 groups."""
    group_indices: dict[str, list[int]] = {}
    group_class: dict[str, int] = {}
    group_wave: dict[str, str] = {}
    for i, g in enumerate(groups):
        group_indices.setdefault(g, []).append(i)
        group_class[g] = int(y[i])
        group_wave[g] = str(waves[i])

    ordered_groups = sorted(group_indices, key=lambda g: (-len(group_indices[g]), g))

    # 1. Per-group table
    per_group_rows: list[dict[str, object]] = []
    for g in ordered_groups:
        idxs = np.asarray(group_indices[g], dtype=np.int64)
        n_g = len(idxs)
        yg = y[idxs]
        row: dict[str, object] = {
            "group": g,
            "class": group_class[g],
            "wave": group_wave[g],
            "size": n_g,
            "arm_mean_correct": {},
            "arm_mean_accuracy": {},
            "contrast_mean_delta_correct": {},
            "contrast_mean_delta_accuracy": {},
            "contrast_per_seed_delta_correct": {},
        }
        for arm in VERIFICATION_ARMS:
            sd_map = preds_by_arm_seed.get(arm, {})
            if sd_map:
                cors = [int(np.sum(sd_map[s][idxs] == yg)) for s in sorted(sd_map)]
                row["arm_mean_correct"][arm] = round(float(np.mean(cors)), 3)
                row["arm_mean_accuracy"][arm] = round(float(np.mean(cors)) / max(1, n_g), 6)
        for cname, right_arm, left_arm, _ in VERIFICATION_CONTRASTS:
            r_map = preds_by_arm_seed.get(right_arm, {})
            l_map = preds_by_arm_seed.get(left_arm, {})
            shared = sorted(set(r_map) & set(l_map))
            if shared:
                dc = {
                    str(s): int(np.sum(r_map[s][idxs] == yg) - np.sum(l_map[s][idxs] == yg))
                    for s in shared
                }
                mean_dc = float(np.mean(list(dc.values())))
                row["contrast_mean_delta_correct"][cname] = round(mean_dc, 3)
                row["contrast_mean_delta_accuracy"][cname] = round(mean_dc / max(1, n_g), 6)
                row["contrast_per_seed_delta_correct"][cname] = dc
        per_group_rows.append(row)

    # 2. Leave-one-group-out (LOGO) sensitivity per contrast
    logo_by_contrast: dict[str, dict[str, object]] = {}
    all_idx = np.arange(len(y))
    for cname, right_arm, left_arm, _ in VERIFICATION_CONTRASTS:
        r_map = preds_by_arm_seed.get(right_arm, {})
        l_map = preds_by_arm_seed.get(left_arm, {})
        shared = sorted(set(r_map) & set(l_map))
        if not shared:
            continue
        entries: list[dict[str, object]] = []
        for g in ordered_groups:
            keep = np.ones(len(y), dtype=bool)
            keep[group_indices[g]] = False
            yk = y[keep]
            present_k = sorted(set(yk.tolist()))
            f1_ds: list[float] = []
            acc_ds: list[float] = []
            for s in shared:
                cm_r = np.zeros((8, 8), dtype=np.int64)
                cm_l = np.zeros((8, 8), dtype=np.int64)
                np.add.at(cm_r, (yk, r_map[s][keep]), 1)
                np.add.at(cm_l, (yk, l_map[s][keep]), 1)
                ar, fr = _cm_scores(cm_r, present_k)
                al, fl = _cm_scores(cm_l, present_k)
                f1_ds.append(float(fr - fl))
                acc_ds.append(float(ar - al))
            entries.append(
                {
                    "omitted_group": g,
                    "omitted_class": group_class[g],
                    "omitted_size": len(group_indices[g]),
                    "remaining_samples": int(keep.sum()),
                    "remaining_classes": len(present_k),
                    "macro_f1_delta_mean": round(float(np.mean(f1_ds)), 6),
                    "accuracy_delta_mean": round(float(np.mean(acc_ds)), 6),
                }
            )
        f1_vals = [float(e["macro_f1_delta_mean"]) for e in entries]
        acc_vals = [float(e["accuracy_delta_mean"]) for e in entries]
        min_f1_e = min(entries, key=lambda e: float(e["macro_f1_delta_mean"]))
        max_f1_e = max(entries, key=lambda e: float(e["macro_f1_delta_mean"]))
        min_acc_e = min(entries, key=lambda e: float(e["accuracy_delta_mean"]))
        max_acc_e = max(entries, key=lambda e: float(e["accuracy_delta_mean"]))
        logo_by_contrast[cname] = {
            "seeds_included": shared,
            "groups_tested": len(entries),
            "macro_f1_delta_min": float(min(f1_vals)),
            "macro_f1_delta_median": float(np.median(f1_vals)),
            "macro_f1_delta_max": float(max(f1_vals)),
            "accuracy_delta_min": float(min(acc_vals)),
            "accuracy_delta_median": float(np.median(acc_vals)),
            "accuracy_delta_max": float(max(acc_vals)),
            "most_positive_contributor_f1": min_f1_e,
            "most_negative_contributor_f1": max_f1_e,
            "most_positive_contributor_acc": min_acc_e,
            "most_negative_contributor_acc": max_acc_e,
            "all_groups": entries,
        }
    del all_idx
    return {"per_group": per_group_rows, "logo_sensitivity": logo_by_contrast}


# ---------------------------------------------------------------------------
# Report & validation-only verification ZIP builder
# ---------------------------------------------------------------------------


def _write_full_precision_probs_csv(
    records: list[dict[str, object]],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    salt: str,
) -> str:
    """Full IEEE-754 float64 precision validation probability CSV with anonymized IDs."""
    fields = [
        "anon_id",
        "group",
        "wave",
        "truth",
        "prediction",
        "correct",
        *[f"prob_{c}" for c in range(8)],
        "p_license_unlicensed",
        "p_crop_usta",
        "p_quality_bad",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in sorted(records, key=lambda x: str(x["sample_id"])):
        sid = str(r["sample_id"])
        probs = r["probability"]
        heads = r.get("heads", {})
        row: dict[str, object] = {
            "anon_id": fingerprint([salt, sid])[:16],
            "group": str(groups.get(sid, sid)),
            "wave": str(dev_waves.get(sid, "unknown")),
            "truth": int(r["truth"]),
            "prediction": int(r["prediction"]),
            "correct": int(r["truth"] == r["prediction"]),
        }
        for c in range(8):
            row[f"prob_{c}"] = f"{float(probs[c]):.17g}"
        row["p_license_unlicensed"] = (
            f"{float(heads['license_status'][1]):.17g}" if "license_status" in heads else ""
        )
        row["p_crop_usta"] = f"{float(heads['crop_type'][1]):.17g}" if "crop_type" in heads else ""
        row["p_quality_bad"] = f"{float(heads['quality'][1]):.17g}" if "quality" in heads else ""
        w.writerow(row)
    return buf.getvalue()


def build_verification_report_and_zip(
    root: Path,
    *,
    evals_by_slot: dict[tuple[str, int], dict[str, object]],
    slot_provenance: dict[tuple[str, int], dict[str, object]],
    bg_by_slot: dict[tuple[str, int], dict[str, object]],
    photo_by_slot: dict[tuple[str, int], dict[str, object]],
    preflight_info: dict[str, object],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    test_ids: set[str],
    v_results_root: Path,
    out_zip: Path,
) -> dict[str, object]:
    """Generate results/ablations/verification_224/REPORT.md, summary.{json,csv}, and verification ZIP."""
    root = Path(root).resolve()
    v_results_root.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Align reference sample order across all completed runs
    ordered_slots = [s for s in VERIFICATION_SLOTS if (s.arm_key, s.seed) in evals_by_slot]
    if not ordered_slots:
        return {}

    ref_ev = evals_by_slot[(ordered_slots[0].arm_key, ordered_slots[0].seed)]
    ref_recs = sorted(ref_ev["records"], key=lambda x: str(x["sample_id"]))
    sids_ref = [str(x["sample_id"]) for x in ref_recs]
    y_arr = np.asarray([int(x["truth"]) for x in ref_recs], dtype=int)
    g_list = [str(groups[s]) for s in sids_ref]
    w_list = [str(dev_waves.get(s, "unknown")) for s in sids_ref]
    oh = np.eye(8, dtype=np.float64)[y_arr]
    idx_ar = np.arange(len(y_arr))

    # Extract per-arm, per-seed aligned arrays & per-run summary rows (Macro-F1 FIRST!)
    arrays_by_arm_seed: dict[str, dict[int, dict[str, np.ndarray]]] = {
        a: {} for a in VERIFICATION_ARMS
    }
    preds_by_arm_seed: dict[str, dict[int, np.ndarray]] = {a: {} for a in VERIFICATION_ARMS}
    eq_by_arm_seed: dict[str, dict[int, dict[str, object]]] = {a: {} for a in VERIFICATION_ARMS}
    per_run_rows: list[dict[str, object]] = []

    for arm in VERIFICATION_ARMS:
        for sd in VERIFICATION_SEEDS:
            key = (arm, sd)
            if key not in evals_by_slot:
                continue
            ev = evals_by_slot[key]
            recs = sorted(ev["records"], key=lambda x: str(x["sample_id"]))
            if [str(x["sample_id"]) for x in recs] != sids_ref:
                raise ValueError(f"sample_id alignment mismatch in {arm}@s{sd}")
            p_arr = np.asarray([int(x["prediction"]) for x in recs], dtype=int)
            prob_arr = np.asarray([x["probability"] for x in recs], dtype=np.float64)
            nll_vec = -np.log(np.clip(prob_arr[idx_ar, y_arr], 1e-15, 1.0))
            br_vec = np.sum((oh - prob_arr) ** 2, axis=1)
            arrays_by_arm_seed[arm][sd] = {"preds": p_arr, "nll": nll_vec, "brier": br_vec}
            preds_by_arm_seed[arm][sd] = p_arr
            eq_m = compute_equal_group_weighted_metrics(y_arr, p_arr, g_list)
            eq_by_arm_seed[arm][sd] = eq_m

            j = ev["metrics"]["joint"]
            cal = j["calibration"]
            prov = slot_provenance.get(key, {})
            per_run_rows.append(
                {
                    "arm_key": arm,
                    "seed": sd,
                    "mode": prov.get("mode", "fit"),
                    "run_id": prov.get("run_id"),
                    "best_epoch": int(ev["best_epoch"]),
                    "epochs_completed": prov.get("epochs_completed"),
                    "macro_f1": round(float(j["macro_f1_all"]), 6),
                    "accuracy": round(float(j["accuracy"]), 6),
                    "nll": round(float(cal["nll"]), 6),
                    "brier": round(float(cal["brier"]), 6),
                    "ece": round(float(cal["ece"]), 6),
                    "errors": int(ev["samples"] - ev["correct"]),
                    "correct": int(ev["correct"]),
                    "samples": int(ev["samples"]),
                    "quality_errors": int(ev["quality_errors"]["total_quality_errors"]),
                    "false_good": int(ev["quality_errors"]["false_good_bad_as_good"]),
                    "false_bad": int(ev["quality_errors"]["false_bad_good_as_bad"]),
                    "equal_group_macro_f1": round(float(eq_m["equal_group_macro_f1"]), 6),
                    "equal_group_accuracy": round(float(eq_m["equal_group_accuracy"]), 6),
                    "mask_iou": (
                        round(float(ev["mask_agreement"]["mean_iou"]), 6)
                        if ev.get("mask_agreement", {}).get("mean_iou") is not None
                        else ""
                    ),
                    "train_seconds": prov.get("train_seconds"),
                    "code_digest": prov.get("code_digest"),
                }
            )

    # 3-seed per-arm means & sample SD (ddof=1)
    arm_aggregates: dict[str, dict[str, object]] = {}
    for arm in VERIFICATION_ARMS:
        rows_a = [r for r in per_run_rows if r["arm_key"] == arm]
        if not rows_a:
            continue

        def _agg(field: str, _rows: list[dict[str, object]] = rows_a) -> dict[str, float | None]:
            vals = [float(r[field]) for r in _rows]
            return {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(_sample_sd(vals)), 6) if len(vals) >= 2 else None,
            }

        arm_aggregates[arm] = {
            "seeds": [int(r["seed"]) for r in rows_a],
            "n_seeds": len(rows_a),
            "macro_f1": _agg("macro_f1"),
            "accuracy": _agg("accuracy"),
            "nll": _agg("nll"),
            "brier": _agg("brier"),
            "ece": _agg("ece"),
            "errors": _agg("errors"),
            "equal_group_macro_f1": _agg("equal_group_macro_f1"),
            "equal_group_accuracy": _agg("equal_group_accuracy"),
        }

    # Coupled 10,000-draw paired contrasts across all 3 pairwise comparisons
    paired_contrasts: dict[str, dict[str, object]] = {}
    for cname, right_arm, left_arm, label in VERIFICATION_CONTRASTS:
        r_sd = arrays_by_arm_seed.get(right_arm, {})
        l_sd = arrays_by_arm_seed.get(left_arm, {})
        shared = sorted(set(r_sd) & set(l_sd))
        if not shared:
            continue
        boot = coupled_multiseed_group_bootstrap(
            y_arr,
            g_list,
            l_sd,
            r_sd,
            reps=VERIFICATION_BOOTSTRAP_REPS,
            bootstrap_seed=VERIFICATION_BOOTSTRAP_SEED,
        )
        # Equal-group-weighted paired deltas across shared seeds
        eq_f1_ds = [
            float(
                eq_by_arm_seed[right_arm][s]["equal_group_macro_f1"]
                - eq_by_arm_seed[left_arm][s]["equal_group_macro_f1"]
            )
            for s in shared
        ]
        eq_acc_ds = [
            float(
                eq_by_arm_seed[right_arm][s]["equal_group_accuracy"]
                - eq_by_arm_seed[left_arm][s]["equal_group_accuracy"]
            )
            for s in shared
        ]
        err_ds = [
            int((y_arr != r_sd[s]["preds"]).sum() - (y_arr != l_sd[s]["preds"]).sum())
            for s in shared
        ]
        paired_contrasts[cname] = {
            "label": label,
            "right": right_arm,
            "left": left_arm,
            "error_count_delta_mean": float(np.mean(err_ds)),
            "error_count_delta_seed_sd": _sample_sd([float(v) for v in err_ds]),
            "error_count_delta_per_seed": {str(s): err_ds[i] for i, s in enumerate(shared)},
            "equal_group_macro_f1_delta_mean": float(np.mean(eq_f1_ds)),
            "equal_group_macro_f1_delta_seed_sd": _sample_sd(eq_f1_ds),
            "equal_group_accuracy_delta_mean": float(np.mean(eq_acc_ds)),
            "equal_group_accuracy_delta_seed_sd": _sample_sd(eq_acc_ds),
            **boot,
        }

    group_and_logo = compute_group_breakdown_and_logo(y_arr, g_list, w_list, preds_by_arm_seed)

    # Write summary.csv
    csv_buf = io.StringIO()
    if per_run_rows:
        cw = csv.DictWriter(csv_buf, fieldnames=list(per_run_rows[0].keys()))
        cw.writeheader()
        cw.writerows(per_run_rows)
    with runs.atomic(v_results_root / "summary.csv") as tmp:
        tmp.write_text(csv_buf.getvalue(), encoding="utf-8")

    # Write summary.json
    summary_doc = {
        "schema": 1,
        "campaign": VERIFICATION_CAMPAIGN_ID,
        "cohort": "development_validation_only",
        "primary_metric": "image_weighted_joint_macro_f1",
        "generated_utc": _utc(),
        "code_digest": code_digest(root),
        "reused_campaign2_code_digest": EXPECTED_CAMPAIGN2_CODE_DIGEST,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": preflight_info["split_fingerprint"],
        "parent_split_fingerprint": PARENT_FINGERPRINT,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "training_seeds": list(VERIFICATION_SEEDS),
        "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
        "init_and_dropout_notes": INIT_AND_DROPOUT_NOTES,
        "runs": per_run_rows,
        "arm_aggregates": arm_aggregates,
        "paired_contrasts": paired_contrasts,
        "group_breakdown": group_and_logo["per_group"],
        "logo_sensitivity": group_and_logo["logo_sensitivity"],
        "slot_provenance": {f"{k[0]}@s{k[1]}": v for k, v in slot_provenance.items()},
    }
    runs.put_json(v_results_root / "summary.json", summary_doc)

    # Render consolidated REPORT.md (Macro-F1 FIRST throughout!)
    def _fmt_ms(d: dict[str, float | None], digits: int = 4) -> str:
        if d["mean"] is None:
            return "—"
        if d["sd"] is None:
            return f"{d['mean']:.{digits}f}"
        return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"

    lines: list[str] = [
        "# SEEDRA — Matched 3-Seed Verification Report (224×224, Development Validation)",
        "",
        f"> **Campaign:** `{VERIFICATION_CAMPAIGN_ID}` (reuses immutable Campaign 2 seed-42 `seedra` and `convnext_tiny` read-only from `results/main/{CAMPAIGN2_RUN_TAG}/` + `models/main/{CAMPAIGN2_RUN_TAG}/`; all 7 new fits isolated under `results/ablations/verification_224/` and `models/ablations/verification_224/`).",
        f"> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`{SPLIT_VERSION}`, `n={TARGET_VAL}`, `32` whole burst super-groups across 8 classes, deterministic cropped RGB with automatic localization fallback). **Internal test (`758`) remains completely untouched.**",
        f"> **Primary Metric & Statistical Scope:** Image-weighted joint **Macro-F1** is reported first, followed by joint accuracy, calibration (NLL, Brier, ECE), and error counts. Paired 95% intervals use **10,000-draw coupled class-stratified whole-group bootstrap** (bootstrap seed `{VERIFICATION_BOOTSTRAP_SEED}`), resampling the exact same whole validation groups for both arms and all seeds in each draw and averaging the paired within-seed deltas inside each draw. Intervals are **conditional on the 32 sampled validation groups** and never treat three copies of 757 images as independent. Training-seed variability is reported separately via 3-seed sample SD (`ddof=1`). No doubled bootstrap tail fraction is computed or advertised as definitive proof.",
        "",
        f"- **Generated (UTC):** `{_utc()}`",
        f"- **Verification code digest:** `{code_digest(root)}`",
        f"- **Reused Campaign 2 code digest:** `{EXPECTED_CAMPAIGN2_CODE_DIGEST}`",
        f"- **Split:** `{SPLIT_VERSION}` (`{preflight_info['split_fingerprint']}`), cache `native_union_v1` (`{NATIVE_INDEX_SHA256}`), parent `classification_v2` (`{PARENT_FINGERPRINT}`)",
        "",
        "## 1. Three-Seed Arm Summary (Mean ± Sample SD, Macro-F1 First)",
        "| Arm | Seeds | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | NLL (mean ± SD) | Brier (mean ± SD) | ECE (mean ± SD) | Errors (mean ± SD) | Eq-Grp Macro-F1 | Eq-Grp Acc |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for arm in VERIFICATION_ARMS:
        ag = arm_aggregates.get(arm)
        if not ag:
            continue
        lines.append(
            f"| `{arm}` | {ag['n_seeds']} | {_fmt_ms(ag['macro_f1'])} | "
            f"{_fmt_ms(ag['accuracy'])} | {_fmt_ms(ag['nll'])} | {_fmt_ms(ag['brier'])} | "
            f"{_fmt_ms(ag['ece'])} | {_fmt_ms(ag['errors'], 2)} | "
            f"{_fmt_ms(ag['equal_group_macro_f1'])} | {_fmt_ms(ag['equal_group_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Within-Seed Contrasts (10,000-Draw Coupled Whole-Group Bootstrap)",
            "| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL mean [95% CI] | Δ Brier mean [95% CI] | Δ Errors mean | Eq-Grp Δ Macro-F1 | Eq-Grp Δ Acc |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for cname, _, _, label in VERIFICATION_CONTRASTS:
        cv = paired_contrasts.get(cname)
        if not cv:
            continue
        f1_sd = (
            f"{cv['macro_f1_delta_seed_sd']:.4f}"
            if cv["macro_f1_delta_seed_sd"] is not None
            else "n/a"
        )
        ac_sd = (
            f"{cv['accuracy_delta_seed_sd']:.4f}"
            if cv["accuracy_delta_seed_sd"] is not None
            else "n/a"
        )
        lines.append(
            f"| **{label}** (`{cname}`) | "
            f"{cv['macro_f1_delta_mean']:+.4f} (SD {f1_sd}) [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] | "
            f"{cv['accuracy_delta_mean']:+.4f} (SD {ac_sd}) [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
            f"{cv['nll_delta_mean']:+.4f} [{cv['nll_ci95'][0]:+.4f}, {cv['nll_ci95'][1]:+.4f}] | "
            f"{cv['brier_delta_mean']:+.4f} [{cv['brier_ci95'][0]:+.4f}, {cv['brier_ci95'][1]:+.4f}] | "
            f"{cv['error_count_delta_mean']:+.2f} | "
            f"{cv['equal_group_macro_f1_delta_mean']:+.4f} | "
            f"{cv['equal_group_accuracy_delta_mean']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Seed Paired Results (All Runs, Macro-F1 First)",
            "| Arm | Seed | Source | Best Ep | Done | Macro-F1 | Accuracy | NLL | Brier | ECE | Errors | Qual Err (FG/FB) | Eq-Grp F1 | Eq-Grp Acc | Mask IoU | Time (s) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for r in per_run_rows:
        miou = f"{r['mask_iou']:.4f}" if r["mask_iou"] != "" else "—"
        tsec = f"{r['train_seconds']}" if r["train_seconds"] is not None else "—"
        lines.append(
            f"| `{r['arm_key']}` | {r['seed']} | `{r['mode']}` | {r['best_epoch']} | "
            f"{r['epochs_completed'] or '—'} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} | "
            f"{r['nll']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | {r['errors']} | "
            f"{r['quality_errors']} ({r['false_good']}/{r['false_bad']}) | "
            f"{r['equal_group_macro_f1']:.4f} | {r['equal_group_accuracy']:.4f} | {miou} | {tsec} |"
        )

    lines.extend(
        [
            "",
            "## 4. Leave-One-Group-Out (LOGO) Sensitivity & Equal-Group Secondary Check",
            "- *Equal-group secondary check assigns weight `1/n_g` to each image inside group `g` so every one of the 32 capture-burst groups contributes weight `1.0`.*",
            "",
            "| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |",
            "|---|---|---|---|---|",
        ]
    )
    for cname, _, _, label in VERIFICATION_CONTRASTS:
        lg = group_and_logo["logo_sensitivity"].get(cname)
        if not lg:
            continue
        p_g = lg["most_positive_contributor_f1"]
        n_g = lg["most_negative_contributor_f1"]
        lines.append(
            f"| {label} | {lg['macro_f1_delta_min']:+.4f} / {lg['macro_f1_delta_median']:+.4f} / {lg['macro_f1_delta_max']:+.4f} | "
            f"`{p_g['omitted_group']}` (n={p_g['omitted_size']}, w/o={p_g['macro_f1_delta_mean']:+.4f}) | "
            f"`{n_g['omitted_group']}` (n={n_g['omitted_size']}, w/o={n_g['macro_f1_delta_mean']:+.4f}) | "
            f"{lg['accuracy_delta_min']:+.4f} / {lg['accuracy_delta_median']:+.4f} / {lg['accuracy_delta_max']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Per-Group Validation Breakdown (All 32 Groups, Ordered by Size)",
            "| Group | Class | Wave | n | Baseline Mean Cor | Mask Ctrl Mean Cor | Full SEEDRA Mean Cor | Δ Cor (Full−Base) | Δ Cor (Mask−Base) | Δ Cor (Full−Mask) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g_row in group_and_logo["per_group"]:
        ac = g_row["arm_mean_correct"]
        dc = g_row["contrast_mean_delta_correct"]
        lines.append(
            f"| `{g_row['group']}` | c{g_row['class']} | {g_row['wave']} | {g_row['size']} | "
            f"{ac.get('convnext_tiny', '—')} | {ac.get('convnext_tiny_mask', '—')} | {ac.get('seedra', '—')} | "
            f"{dc.get('seedra_minus_convnext_tiny', '—')} | "
            f"{dc.get('convnext_tiny_mask_minus_convnext_tiny', '—')} | "
            f"{dc.get('seedra_minus_convnext_tiny_mask', '—')} |"
        )

    if bg_by_slot or photo_by_slot:
        lines.extend(
            [
                "",
                "## 6. Paired Background-Swap & Photometric Diagnostics (Shared Donors & Shifts)",
                "| Run | Clean Acc | 3-Swap Acc (Flip) | Neutral Acc (Flip) | Tiled BG Acc | Signed CAM BG | Photo Mean Acc (Flip) | Grayscale Acc (Flip) |",
                "|---|---:|---|---|---:|---:|---|---|",
            ]
        )
        for s in ordered_slots:
            k = (s.arm_key, s.seed)
            bg = bg_by_slot.get(k)
            ph = photo_by_slot.get(k)
            if not bg and not ph:
                continue
            b = bg["behavioral"] if bg else {}
            c = bg["cam_attribution"] if bg else {}
            cs = ph["conditions"] if ph else {}
            clean_s = f"{b['clean_accuracy']:.4f}" if b else "—"
            swap_s = f"{b['swap_mean_accuracy']:.4f} ({b['swap_mean_flip_rate']:.4f})" if b else "—"
            neu_s = (
                f"{b['neutral_fill_accuracy']:.4f} ({b['neutral_fill_flip_rate']:.4f})"
                if b
                else "—"
            )
            tiled_s = f"{b['tiled_bg_only_accuracy']:.4f}" if b else "—"
            cam_s = f"{c['mean_signed_bg_mass_frac']:.4f}" if c else "—"
            ph_s = (
                f"{ph['mean_perturbed_accuracy']:.4f} ({ph['mean_perturbed_flip_rate']:.4f})"
                if ph
                else "—"
            )
            gr_s = (
                f"{cs['grayscale']['accuracy']:.4f} ({cs['grayscale']['flip_rate']:.4f})"
                if cs
                else "—"
            )
            lines.append(
                f"| `{s.label()}` | {clean_s} | {swap_s} | {neu_s} | {tiled_s} | {cam_s} | {ph_s} | {gr_s} |"
            )

    lines.extend(
        [
            "",
            "## 7. Initialization, Dropout & Split-Field Documentation",
            *(f"- **`{arm}`:** {note}" for arm, note in INIT_AND_DROPOUT_NOTES.items()),
            (
                "- **Nested `config.data.split_version = classification_v2`:** Retained strictly for "
                "`native_union_v1` cache ownership (`src/data/offline.py:load_index`); all training "
                "and validation sample IDs come exclusively from `load_split_burst` "
                f"(`{SPLIT_VERSION}`, `{preflight_info['split_fingerprint']}`)."
            ),
        ]
    )

    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = v_results_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Build compact validation-only verification review ZIP (full-precision probabilities,
    # zero model weights, zero raw images, zero test IDs!).
    salt = fingerprint(["seedra_verification_224_val_anon", code_digest(root)])[:16]
    git_info, git_diff = _git_provenance(root)

    sanitized_evals = {
        f"{s.arm_key}_s{s.seed}": {
            ek: ev for ek, ev in evals_by_slot[(s.arm_key, s.seed)].items() if ek != "records"
        }
        for s in ordered_slots
    }
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "split_audit.json": _scrub(canonical(preflight_info["split_audit"]), root).encode("utf-8"),
        "evidence/val_metrics_by_run.json": _scrub(canonical(sanitized_evals), root).encode(
            "utf-8"
        ),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }

    settings_p = v_results_root / "verification_settings.json"
    if settings_p.is_file():
        entries["verification_settings.json"] = _scrub(settings_p.read_text(), root).encode("utf-8")

    for s in ordered_slots:
        k = (s.arm_key, s.seed)
        ev = evals_by_slot[k]
        entries[f"probabilities/seed_{s.seed}/{s.arm_key}_val_probs.csv"] = (
            _write_full_precision_probs_csv(ev["records"], groups, dev_waves, salt).encode("utf-8")
        )
        src_res = Path(slot_provenance[k]["results_dir_abs"])
        for fname in (
            "metadata.json",
            "config.yaml",
            "epoch_log.csv",
            "bg_swap_diagnostic.json",
            "photometric_diagnostic.json",
        ):
            fp = src_res / fname
            if fp.is_file():
                entries[f"per_run/seed_{s.seed}/{s.arm_key}/{fname}"] = _scrub(
                    fp.read_text(), root
                ).encode("utf-8")
        for png in ("training_curve.png", "confusion_matrix.png", "reliability_diagram.png"):
            pp = src_res / png
            if pp.is_file():
                entries[f"per_run/seed_{s.seed}/{s.arm_key}/{png}"] = pp.read_bytes()

    for rel in (
        "src/train.py",
        "src/data/split_burst.py",
        "src/data/augment.py",
        "src/models/revised_seedra.py",
        "src/training/dashboard.py",
        "src/training/plots.py",
        "src/training/campaign.py",
        "src/training/verification.py",
    ):
        fp = root / rel
        if fp.is_file():
            entries[f"code/{rel}"] = _scrub(fp.read_text(), root).encode("utf-8")

    manifest_map: dict[str, str] = {}
    manifest_lines: list[str] = []
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "campaign": VERIFICATION_CAMPAIGN_ID, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"verification review ZIP sanitization failed: {zchk['errors']}")

    return {
        "report": str(report_path.relative_to(root))
        if report_path.is_relative_to(root)
        else str(report_path),
        "summary_csv": str((v_results_root / "summary.csv").relative_to(root))
        if v_results_root.is_relative_to(root)
        else str(v_results_root / "summary.csv"),
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


# ---------------------------------------------------------------------------
# Public CLI entry points: status, dry-run, smoke, and run_verification_queue
# ---------------------------------------------------------------------------


def verification_status(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Read-only status across the 2 reused Campaign 2 runs and 7 verification fits."""
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    v_models_root, v_results_root, out_zip = _verification_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    _, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    val_ids = {s for s, p in mapping.items() if p == "val"}
    index_fp = fingerprint(index)

    reused = [
        verify_reused_campaign2_slot(
            root, s.arm_key, expected_val_ids=val_ids, verify_ckpt_hash=True
        )
        for s in REUSE_SLOTS
    ]
    fits = [
        _check_fit_slot_status(
            root,
            s,
            pol,
            v_models_root=v_models_root,
            v_results_root=v_results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
        )
        for s in FIT_SLOTS
    ]
    return {
        "campaign": VERIFICATION_CAMPAIGN_ID,
        "reused_count": len(reused),
        "reused_ok": all(r["ok"] for r in reused),
        "reused": reused,
        "fit_count": len(fits),
        "fits_completed": sum(1 for f in fits if f["status"] == "completed"),
        "fits": fits,
        "expected_report": str((v_results_root / "REPORT.md").relative_to(root))
        if v_results_root.is_relative_to(root)
        else str(v_results_root / "REPORT.md"),
        "expected_review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
    }


def run_verification_dry_run(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Read-only preview of the 2 reused + 7 new fits queue (zero writes)."""
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    validate_verification_policy(pol)
    v_models_root, v_results_root, out_zip = _verification_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    specs = [get_model_spec(a, include_controls=True) for a in VERIFICATION_ARMS]
    pf = preflight(
        root,
        selected_specs=specs,
        require_gpu=False,
        verify_weight_hashes=True,
        auto_publish_split=False,
    )
    st = verification_status(
        root, policy=pol, models_base=v_models_root, results_base=v_results_root, zip_path=out_zip
    )
    guard_errors = [
        *[f"reuse {r['arm_key']}: {r['errors']}" for r in st["reused"] if not r["ok"]],
        *[f"fit {f['label']}: {f['guard_error']}" for f in st["fits"] if not f["guard_ok"]],
    ]
    return {
        "mode": "verification_dry_run",
        "campaign": VERIFICATION_CAMPAIGN_ID,
        "writes": False,
        "ready": bool(pf["ok"] and not guard_errors and not pf["missing_selected_encoders"]),
        "guard_errors": guard_errors,
        "launch_command": "python src/train.py --verify-224",
        "resume_command": "python src/train.py --verify-224",
        "split_version": SPLIT_VERSION,
        "split_fingerprint": pf["split_fingerprint"],
        "split_counts": pf["split_counts"],
        "native_index_sha256": pf["native_index_sha256"],
        "code_digest": code_digest(root),
        "reused_campaign2_code_digest": EXPECTED_CAMPAIGN2_CODE_DIGEST,
        "encoder_pin": pf["encoder_weights"]["convnext_tiny"],
        "training_seeds": list(VERIFICATION_SEEDS),
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
        "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
        "recipe": {
            "size": DEFAULT_SIZE,
            "epochs": DEFAULT_EPOCHS,
            "patience": DEFAULT_PATIENCE,
            "cam_epochs": DEFAULT_CAM_EPOCHS,
            "batch": f"{DEFAULT_BATCH}x{DEFAULT_ACCUM}={DEFAULT_EFFECTIVE_BATCH}",
            "precision": "bf16",
            "backbone_lr": DEFAULT_BACKBONE_LR,
            "head_lr": DEFAULT_HEAD_LR,
            "weight_decay": 0.03,
            "warmup": 0.075,
            "view_cam_base": dict(VIEW_CAM_BASE),
        },
        "reused_slots_count": len(st["reused"]),
        "reused_slots": st["reused"],
        "new_fits_count": len(st["fits"]),
        "new_fits_execution_order": st["fits"],
        "runtime_estimate": estimate_verification_runtime(root),
        "init_and_dropout_notes": INIT_AND_DROPOUT_NOTES,
        "expected_report": st["expected_report"],
        "expected_review_zip": st["expected_review_zip"],
    }


def run_verification_smoke(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
) -> dict[str, object]:
    """Isolated GPU scratch smoke verifying reused seed-42 equivalence, mask control, and recovery.

    Zero writes to models/, results/, or no-upload/.
    """
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    validate_verification_policy(pol)

    specs = [get_model_spec(a, include_controls=True) for a in VERIFICATION_ARMS]
    pf = preflight(
        root,
        selected_specs=specs,
        require_gpu=True,
        verify_weight_hashes=True,
        auto_publish_split=False,
    )
    if not pf["ok"]:
        raise RuntimeError(f"preflight failed: {pf['errors']}")
    if pf["missing_selected_encoders"]:
        raise FileNotFoundError(
            f"missing pinned encoder weights: {pf['missing_selected_encoders']}"
        )

    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(root)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_ids = {s for s, p in mapping.items() if p == "val"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_ids), key=lambda r: str(r["sample_id"])
    )

    # 1. Verify Campaign 2 reused slots + exact validation inference equivalence over all 757 val images!
    reused_checks = {}
    val_equiv = {}
    for arm_key in ("seedra", "convnext_tiny"):
        rchk = verify_reused_campaign2_slot(
            root, arm_key, expected_val_ids=val_ids, verify_ckpt_hash=True
        )
        if not rchk["ok"]:
            raise RuntimeError(f"Campaign 2 reuse check failed for {arm_key}: {rchk['errors']}")
        reused_checks[arm_key] = rchk

        spec = get_model_spec(arm_key)
        c2_models, c2_results = campaign2_reference_bases(root)
        saved_meta = json.loads((c2_results / arm_key / "metadata.json").read_text())
        saved_vm = json.loads((c2_results / arm_key / "val_metrics.json").read_text())
        cfg_d = dict(saved_meta["identity"]["config"])
        cfg_d["training"] = {**cfg_d["training"], "workers": 0}
        cfg = Config.model_validate(cfg_d)
        initialize(cfg)
        ck = torch.load(
            c2_models / arm_key / "checkpoints/best.pt", map_location="cpu", weights_only=True
        )
        model = RgbModel(cfg, spec, allow_weights=False, restore=True).to("cuda").eval()
        model.load_state_dict(ck["model"], strict=True)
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
        saved_by_sid = {str(r["sample_id"]): r for r in saved_vm["records"]}
        pred_mismatches = 0
        max_prob_diff = 0.0
        seen_ids: set[str] = set()
        with torch.inference_mode():
            for b in loader:
                x = b["image"].to("cuda", non_blocking=True)
                c = b["content"].to("cuda", non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x, c)
                pr = probabilities(out, ATTRS)
                for i in range(len(x)):
                    sid = str(b["sample_id"][i])
                    seen_ids.add(sid)
                    pred_now = int(pr["prediction"][i])
                    prob_now = pr["joint"][i].detach().cpu().numpy()
                    rec_old = saved_by_sid[sid]
                    if pred_now != int(rec_old["prediction"]):
                        pred_mismatches += 1
                    diff = float(
                        np.max(
                            np.abs(prob_now - np.asarray(rec_old["probability"], dtype=np.float64))
                        )
                    )
                    max_prob_diff = max(max_prob_diff, diff)
        del model, loader
        torch.cuda.empty_cache()
        if seen_ids != val_ids or pred_mismatches != 0:
            raise RuntimeError(
                f"reused val equivalence failed for {arm_key}: "
                f"mismatches={pred_mismatches}, max_prob_diff={max_prob_diff}"
            )
        val_equiv[arm_key] = {
            "val_samples_checked": len(seen_ids),
            "prediction_mismatches": pred_mismatches,
            "max_abs_prob_diff": round(max_prob_diff, 8),
        }

    # 2. Verify pinned initial backbone state, bit-exact control/baseline init parity,
    #    data order/normalized input parity across arms, cross-seed divergence, losses,
    #    CAM path, optimizer groups, and exact mask-gradient isolation on convnext_tiny_mask!
    spec_s = get_model_spec("seedra")
    spec_b = get_model_spec("convnext_tiny")
    spec_m = get_model_spec("convnext_tiny_mask", include_controls=True)

    def _mk_cfg(spec: ModelSpec, seed: int, epochs: int = 2) -> Config:
        return build_model_config(
            root,
            spec,
            batch=DEFAULT_BATCH,
            accumulation=DEFAULT_ACCUM,
            epochs=epochs,
            patience=DEFAULT_PATIENCE,
            size=DEFAULT_SIZE,
            view="cropped",
            seed=seed,
            workers=0,
            device="cuda",
            precision="bf16",
            lr=DEFAULT_HEAD_LR,
            backbone_lr=DEFAULT_BACKBONE_LR,
            pretrained=True,
        )

    cfg_b42 = _mk_cfg(spec_b, 42)
    cfg_m42 = _mk_cfg(spec_m, 42)
    cfg_s42 = _mk_cfg(spec_s, 42)
    cfg_b43 = _mk_cfg(spec_b, 43)

    # Confirm actual loader membership matches frozen v4 split even with cfg.data.split_version=v2
    tr_loader_42a = make_rgb_loader(
        root,
        cfg_b42,
        train_rows,
        "train",
        policy=pol.augment,
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    tr_loader_42b = make_rgb_loader(
        root,
        cfg_m42,
        train_rows,
        "train",
        policy=pol.augment,
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    tr_loader_43 = make_rgb_loader(
        root,
        cfg_b43,
        train_rows,
        "train",
        policy=pol.augment,
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    b42a = next(iter(tr_loader_42a))
    b42b = next(iter(tr_loader_42b))
    b43 = next(iter(tr_loader_43))
    same_seed_input_max_diff = float((b42a["image"] - b42b["image"]).abs().max().item())
    same_seed_order_exact = b42a["sample_id"] == b42b["sample_id"]
    diff_seed_order_distinct = b42a["sample_id"] != b43["sample_id"]
    assert same_seed_order_exact and same_seed_input_max_diff == 0.0
    assert diff_seed_order_distinct
    assert len(tr_loader_42a.dataset) == TARGET_TRAIN

    initialize(cfg_b42)
    m_base = RgbModel(cfg_b42, spec_b, allow_weights=True, restore=False, root=root).to("cuda")
    initialize(cfg_m42)
    m_ctrl = RgbModel(cfg_m42, spec_m, allow_weights=True, restore=False, root=root).to("cuda")
    initialize(cfg_s42)
    m_full = RgbModel(cfg_s42, spec_s, allow_weights=True, restore=False, root=root).to("cuda")

    enc_diff_bm = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_base.encoder.parameters(), m_ctrl.encoder.parameters(), strict=True)
    )
    enc_diff_bs = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_base.encoder.parameters(), m_full.encoder.parameters(), strict=True)
    )
    head_diff_bm = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_base.heads.parameters(), m_ctrl.heads.parameters(), strict=True)
    )
    assert enc_diff_bm == 0.0 and enc_diff_bs == 0.0 and head_diff_bm == 0.0

    # Forward parity between convnext_tiny and convnext_tiny_mask at initialization!
    x_gpu = b42a["image"].to("cuda")
    c_gpu = b42a["content"].to("cuda")
    s_gpu = b42a["support"].to("cuda")
    mv_gpu = b42a["mask_valid"].to("cuda")
    m_base.eval()
    m_ctrl.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_b = m_base(x_gpu, c_gpu)
        out_m, _aux_m = m_ctrl(x_gpu, c_gpu, return_aux=True)
    init_logit_diff_bm = max(
        float((out_b[a].float() - out_m[a].float()).abs().max().item()) for a in ATTRS
    )
    assert init_logit_diff_bm == 0.0

    # Verify optimizer parameter group assignments for all 3 arms!
    opt_checks: dict[str, dict[str, object]] = {}
    for name_m, mod_m, cfg_m in [
        ("convnext_tiny", m_base, cfg_b42),
        ("convnext_tiny_mask", m_ctrl, cfg_m42),
        ("seedra", m_full, cfg_s42),
    ]:
        opt = optimizer_for_rgb_model(mod_m, cfg_m)
        id_to_lr = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
        id_to_wd = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
        enc_ok = all(
            math.isclose(id_to_lr[id(p)], DEFAULT_BACKBONE_LR)
            for n, p in mod_m.named_parameters()
            if n.startswith("encoder.")
        )
        head_ok = all(
            math.isclose(id_to_lr[id(p)], DEFAULT_HEAD_LR)
            for n, p in mod_m.named_parameters()
            if not n.startswith("encoder.")
        )
        wd_ok = all(
            math.isclose(
                id_to_wd[id(p)],
                0.0 if (p.ndim <= 1 or n.endswith(".bias") or ".grn." in n) else 0.03,
            )
            for n, p in mod_m.named_parameters()
        )
        assert enc_ok and head_ok and wd_ok
        opt_checks[name_m] = {
            "total_params": sum(p.numel() for p in mod_m.parameters()),
            "trainable_params": sum(p.numel() for p in mod_m.parameters() if p.requires_grad),
            "encoder_lr_ok": enc_ok,
            "head_lr_ok": head_ok,
            "weight_decay_exclusions_ok": wd_ok,
        }

    # Verify mask-loss-only gradients on convnext_tiny_mask:
    # MUST reach mask_head + encoder.stages.{0,1,2} and MUST NOT touch encoder.stages.3 or heads.*!
    m_ctrl.train()
    m_ctrl.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _out_m_tr, aux_m_tr = m_ctrl(x_gpu, c_gpu, return_aux=True)
    mloss, _mstats = mask_supervision_loss(aux_m_tr["mask_logits"], s_gpu, c_gpu, mv_gpu)
    (0.1 * mloss).backward()
    mh_nz = sum(
        1
        for p in m_ctrl.mask_head.parameters()
        if p.grad is not None and p.grad.abs().max().item() > 0
    )
    enc_s012_nz = sum(
        1
        for n, p in m_ctrl.encoder.named_parameters()
        if any(f"stages.{i}." in n for i in (0, 1, 2))
        and p.grad is not None
        and p.grad.abs().max().item() > 0
    )
    enc_s3_nz = sum(
        1
        for n, p in m_ctrl.encoder.named_parameters()
        if "stages.3." in n and p.grad is not None and p.grad.abs().max().item() > 0
    )
    heads_nz = sum(
        1 for p in m_ctrl.heads.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
    )
    assert mh_nz > 0 and enc_s012_nz > 0 and enc_s3_nz == 0 and heads_nz == 0

    # Verify CAM-only finite nonzero gradients AND initial class-weighted CE losses + per-head logits!
    cam_checks: dict[str, dict[str, object]] = {}
    step_semantics: dict[str, dict[str, object]] = {}
    w_joint = compute_joint_class_weights(train_rows, ATTRS).cuda()
    y_joint_gpu = b42a["joint"].to("cuda", dtype=torch.long)
    for name_m, mod_m, sp_m in [
        ("convnext_tiny", m_base, spec_b),
        ("convnext_tiny_mask", m_ctrl, spec_m),
        ("seedra", m_full, spec_s),
    ]:
        mod_m.train()
        mod_m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            om, am = mod_m(
                x_gpu, c_gpu, return_aux=True, use_math_sdpa=sp_m.needs_math_sdpa_for_cam
            )
            ce_per_attr = [
                F.cross_entropy(om[a].float(), b42a["attributes"][a].cuda(), reduction="none")
                for a in ATTRS
            ]
            ce_vec = torch.stack(ce_per_attr, dim=1).mean(dim=1)
            cls_loss_w = float((ce_vec * w_joint[y_joint_gpu]).mean().detach().item())
        cam_per, elig, tel = gradcam_bg_penalty_per_sample(
            om,
            am["feats"],
            b42a["attributes"],
            c_gpu,
            s_gpu,
            mv_gpu,
            ATTRS,
            cam_layout=am.get("cam_layout"),
            create_graph=True,
            use_math_sdpa=sp_m.needs_math_sdpa_for_cam,
        )
        cam_val = float(cam_per.mean().detach().item())
        cam_per.sum().backward()
        nz = sum(
            1 for p in mod_m.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
        )
        fin = all(
            torch.isfinite(p.grad).all().item() for p in mod_m.parameters() if p.grad is not None
        )
        assert nz > 0 and fin and int(elig.sum().item()) > 0
        cam_checks[name_m] = {
            "grid_hw": tel["grid_hw"],
            "dilation_px": tel["dilation_px"],
            "nz_params": nz,
            "all_finite": fin,
        }
        step_semantics[name_m] = {
            "weighted_cls_loss_b0": round(cls_loss_w, 6),
            "raw_cam_bg_frac_b0": round(cam_val, 6),
            "head_logit_shapes": {a: list(om[a].shape) for a in ATTRS},
            "head_logits_s0": {
                a: [round(float(v), 5) for v in om[a][0].detach().float().cpu().tolist()]
                for a in ATTRS
            },
        }
    del m_base, m_ctrl, m_full, w_joint, y_joint_gpu, x_gpu, c_gpu, s_gpu, mv_gpu
    torch.cuda.empty_cache()

    # 3. End-to-end isolated GPU training + epoch-boundary recovery + HF export + RGB reload
    #    + mismatched-seed resume rejection on convnext_tiny_mask!
    def _strat(pool: list[dict[str, object]], k: int) -> list[dict[str, object]]:
        by_c: dict[int, list[dict[str, object]]] = {c: [] for c in range(8)}
        for r in pool:
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            if len(by_c[cid]) < k:
                by_c[cid].append(r)
        return [r for c in range(8) for r in by_c[c]]

    sub_tr = _strat(train_rows, 2)
    sub_va = _strat(val_rows, 1)
    sub_map = {
        **{str(r["sample_id"]): "train" for r in sub_tr},
        **{str(r["sample_id"]): "val" for r in sub_va},
    }

    with tempfile.TemporaryDirectory(prefix="seedra_verify224_smoke_") as tmp_s:
        tmp_dir = Path(tmp_s)
        m_s42 = tmp_dir / "models/seed_42"
        r_s42 = tmp_dir / "results/seed_42"
        pol_42 = _slot_policy(pol, 42)
        cfg_sm = _mk_cfg(spec_m, 42, epochs=2)
        bp_fixed = {"batch": DEFAULT_BATCH, "accumulation": DEFAULT_ACCUM}

        r1 = train_model(
            root,
            spec_m,
            policy=pol_42,
            cfg=cfg_sm,
            rows=sub_tr + sub_va,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            batch_entry=bp_fixed,
            queue_index=1,
            queue_total=1,
            allow_weights=True,
            stop_after=1,
            max_batches=2,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            models_base=m_s42,
            results_base=r_s42,
            progress_factory=None,
            campaign_id=VERIFICATION_CAMPAIGN_ID,
        )
        assert r1["status"] == "interrupted" and r1["epoch"] == 1

        # Mismatched seed resume MUST raise ValueError!
        seed_mismatch_rejected = False
        try:
            train_model(
                root,
                spec_m,
                policy=_slot_policy(pol, 43),
                cfg=_mk_cfg(spec_m, 43, epochs=2),
                rows=sub_tr + sub_va,
                mapping=sub_map,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index=index,
                batch_entry=bp_fixed,
                allow_weights=True,
                max_batches=2,
                models_base=m_s42,
                results_base=r_s42,
                progress_factory=None,
                require_resume=True,
                campaign_id=VERIFICATION_CAMPAIGN_ID,
            )
        except ValueError:
            seed_mismatch_rejected = True
        assert seed_mismatch_rejected

        # Resume cleanly with matching seed 42 -> completes epoch 2
        r2 = train_model(
            root,
            spec_m,
            policy=pol_42,
            cfg=cfg_sm,
            rows=sub_tr + sub_va,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            batch_entry=bp_fixed,
            queue_index=1,
            queue_total=1,
            allow_weights=True,
            max_batches=2,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            models_base=m_s42,
            results_base=r_s42,
            progress_factory=None,
            require_resume=True,
            campaign_id=VERIFICATION_CAMPAIGN_ID,
        )
        assert r2["status"] == "completed" and r2["epochs_completed"] == 2

        # Evaluate val (verify mask_agreement populated) + HF export reload + RGB-only inference!
        ev_m = evaluate_model_val(
            root,
            spec_m,
            rows=sub_tr + sub_va,
            mapping=sub_map,
            groups=groups,
            dev_waves=dev_waves,
            index=index,
            split_fp=split_fp,
            models_base=m_s42,
            results_base=r_s42,
            refresh_hf=True,
        )
        assert ev_m["mask_agreement"]["mean_iou"] is not None
        assert ev_m["training_seed"] == 42

        pred_m = load_rgb_predictor(m_s42 / spec_m.key, device="cuda")
        sample_img, _, _ = read_native_view_and_fg(
            root, "native_union_v1", sub_va[0], index, "cropped"
        )
        p_out = pred_m(sample_img)
        assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
        assert p_out["mask_coverage"] is not None
        assert "residual_gates" not in p_out and "photo_gates" not in p_out
        del pred_m
        torch.cuda.empty_cache()

    return {
        "status": "ok",
        "smoke_isolated": True,
        "gpu": pf["gpu"],
        "split_fingerprint": split_fp,
        "code_digest": code_digest(root),
        "reused_campaign2_verified": {
            k: {
                "ok": v["ok"],
                "best_epoch": v["best_epoch"],
                "val_macro_f1": v["val_macro_f1"],
                "val_accuracy": v["val_accuracy"],
                "code_digest": v["code_digest"],
            }
            for k, v in reused_checks.items()
        },
        "reused_val_equivalence": val_equiv,
        "init_and_loader_equivalence": {
            "pinned_encoder_diff_base_vs_mask": enc_diff_bm,
            "pinned_encoder_diff_base_vs_seedra": enc_diff_bs,
            "direct_head_init_diff_base_vs_mask": head_diff_bm,
            "init_forward_logit_diff_base_vs_mask": init_logit_diff_bm,
            "same_seed_order_exact": same_seed_order_exact,
            "same_seed_norm_input_max_diff": same_seed_input_max_diff,
            "cross_seed_42_vs_43_order_distinct": diff_seed_order_distinct,
            "active_train_loader_size": len(tr_loader_42a.dataset),
        },
        "optimizer_group_checks": opt_checks,
        "mask_control_gradient_isolation": {
            "mask_loss_value": round(float(mloss.detach().item()), 6),
            "mask_head_nz_params": mh_nz,
            "encoder_stages_0_to_2_nz_params": enc_s012_nz,
            "encoder_stage_3_nz_params": enc_s3_nz,
            "classifier_heads_nz_params": heads_nz,
        },
        "cam_only_checks": cam_checks,
        "initial_step_semantics": step_semantics,
        "recovery_and_guards": {
            "epoch_boundary_recovery_ok": True,
            "mismatched_seed_resume_rejected": seed_mismatch_rejected,
            "hf_rgb_reload_ok": True,
            "mask_agreement_val_iou_present": True,
        },
    }


def run_verification_queue(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    resume_only: bool = False,
    evaluate_only: bool = False,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Execute or resume the opt-in 3-seed matched 224 px verification queue."""
    root = Path(root).resolve()
    if smoke and dry_run:
        raise ValueError("cannot combine --smoke and --dry-run")

    pol = policy if policy is not None else TrainingPolicy()
    validate_verification_policy(pol)

    if dry_run:
        return run_verification_dry_run(
            root,
            policy=pol,
            models_base=models_base,
            results_base=results_base,
            zip_path=zip_path,
        )
    if smoke:
        return run_verification_smoke(root, policy=pol)

    v_models_root, v_results_root, out_zip = _verification_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    v_results_root.mkdir(parents=True, exist_ok=True)
    _check_active_writers(root, v_results_root)

    with FileLock(str(v_results_root / ".verification.lock"), timeout=0):
        specs = [get_model_spec(a, include_controls=True) for a in VERIFICATION_ARMS]
        pf = preflight(
            root,
            selected_specs=specs,
            require_gpu=not evaluate_only,
            verify_weight_hashes=not evaluate_only,
            auto_publish_split=False,
        )
        if not pf["ok"]:
            raise RuntimeError(f"preflight failed: {pf['errors']}")
        if not evaluate_only and pf["missing_selected_encoders"]:
            cmds = "\n  ".join(pf["missing_fetch_commands"])
            raise FileNotFoundError(f"Missing pinned encoder weights:\n  {cmds}")

        rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, audit = load_split_burst(
            root
        )
        val_ids = {s for s, p in mapping.items() if p == "val"}
        test_ids = {s for s, p in mapping.items() if p == "test"}
        index_fp = fingerprint(index)

        # 1. Verify immutable Campaign 2 seed-42 reused runs BEFORE training anything!
        reused_info: dict[str, dict[str, object]] = {}
        for rslot in REUSE_SLOTS:
            rchk = verify_reused_campaign2_slot(
                root, rslot.arm_key, expected_val_ids=val_ids, verify_ckpt_hash=True
            )
            if not rchk["ok"]:
                raise RuntimeError(
                    f"Campaign 2 reused slot {rslot.label()} failed integrity check: {rchk['errors']}"
                )
            reused_info[rslot.arm_key] = rchk

        # 2. Verify no fit slot has mismatched seeds or stale outputs before launching!
        for fslot in FIT_SLOTS:
            chk = _check_fit_slot_status(
                root,
                fslot,
                pol,
                v_models_root=v_models_root,
                v_results_root=v_results_root,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index_fp=index_fp,
            )
            if not chk["guard_ok"]:
                raise ValueError(f"verification guard failed: {chk['guard_error']}")

        if not evaluate_only:
            runs.put_json(
                v_results_root / "verification_settings.json",
                {
                    "schema": 1,
                    "campaign": VERIFICATION_CAMPAIGN_ID,
                    "code_digest": code_digest(root),
                    "reused_campaign2_code_digest": EXPECTED_CAMPAIGN2_CODE_DIGEST,
                    "split_version": SPLIT_VERSION,
                    "split_fingerprint": split_fp,
                    "split_provenance": {
                        "active_training_split_version": SPLIT_VERSION,
                        "active_training_split_fingerprint": split_fp,
                        "native_cache_parent_split_version": PARENT_VERSION,
                        "native_cache_parent_split_fingerprint": PARENT_FINGERPRINT,
                    },
                    "native_index_sha256": NATIVE_INDEX_SHA256,
                    "holdout_sha256": HOLDOUT_SHA256,
                    "training_seeds": list(VERIFICATION_SEEDS),
                    "diagnostic_seed": DIAGNOSTIC_SEED,
                    "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
                    "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
                    "slots": [s.to_dict() for s in VERIFICATION_SLOTS],
                    "reused_campaign2": reused_info,
                    "view_cam_base": VIEW_CAM_BASE,
                    "transform_spec": TRANSFORM_SPEC,
                    "readout_revision": READOUT_REVISION,
                    "init_and_dropout_notes": INIT_AND_DROPOUT_NOTES,
                    "models": [m.to_dict() for m in specs],
                    "split_audit": audit,
                },
            )

        # 3. Train/resume the 7 new fits in exact order (4 full/baseline FIRST, 3 mask controls AFTER).
        train_results: list[dict[str, object]] = []
        bp_locked = {
            "batch": DEFAULT_BATCH,
            "accumulation": DEFAULT_ACCUM,
            "effective_batch": DEFAULT_EFFECTIVE_BATCH,
            "locked_campaign2_policy": True,
        }
        if not evaluate_only:
            for fslot in FIT_SLOTS:
                spec = get_model_spec(fslot.arm_key, include_controls=True)
                spol = _slot_policy(pol, fslot.seed)
                m_base, r_base = _slot_bases(
                    root, fslot, v_models_root=v_models_root, v_results_root=v_results_root
                )
                r_base.mkdir(parents=True, exist_ok=True)
                # Write isolated per-seed batch_policy.json
                bp_p = r_base / "batch_policy.json"
                bp_doc = (
                    json.loads(bp_p.read_text())
                    if bp_p.is_file()
                    else {"schema": 1, "effective_batch": DEFAULT_EFFECTIVE_BATCH, "models": {}}
                )
                bp_doc["models"][spec.key] = bp_locked
                runs.put_json(bp_p, bp_doc)

                res = train_model(
                    root,
                    spec,
                    policy=spol,
                    rows=rows,
                    mapping=mapping,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp_locked,
                    queue_index=fslot.slot_order,
                    queue_total=len(FIT_SLOTS),
                    allow_weights=True,
                    models_base=m_base,
                    results_base=r_base,
                    require_resume=resume_only,
                    campaign_id=VERIFICATION_CAMPAIGN_ID,
                )
                train_results.append({"slot": fslot.label(), **res})

        # 4. Collect read-only Campaign 2 evaluations + evaluate all completed new verification fits!
        evals_by_slot: dict[tuple[str, int], dict[str, object]] = {}
        slot_prov: dict[tuple[str, int], dict[str, object]] = {}
        bg_by_slot: dict[tuple[str, int], dict[str, object]] = {}
        photo_by_slot: dict[tuple[str, int], dict[str, object]] = {}

        # Reuse Campaign 2 seed-42 read-only (ZERO writes to results/ or models/)
        _, c2_results = campaign2_reference_bases(root)
        for rslot in REUSE_SLOTS:
            r_dir = c2_results / rslot.arm_key
            vm = json.loads((r_dir / "val_metrics.json").read_text())
            hist = json.loads((r_dir / "history.json").read_text())
            evals_by_slot[(rslot.arm_key, 42)] = vm
            slot_prov[(rslot.arm_key, 42)] = {
                **reused_info[rslot.arm_key],
                "train_seconds": round(sum(float(h.get("seconds", 0.0)) for h in hist), 1),
                "results_dir_abs": str(r_dir),
            }
            bg_p = r_dir / "bg_swap_diagnostic.json"
            ph_p = r_dir / "photometric_diagnostic.json"
            if bg_p.is_file():
                bg_by_slot[(rslot.arm_key, 42)] = json.loads(bg_p.read_text())
            if ph_p.is_file():
                photo_by_slot[(rslot.arm_key, 42)] = json.loads(ph_p.read_text())

        # Shared training-only donor bank for strictly paired BG-swap diagnostics across all seeds!
        shared_donor_root = confined(root, "outputs/matched_baselines/donor_banks")
        if not shared_donor_root.is_dir():
            shared_donor_root = v_results_root / "_diagnostics/donor_banks"

        for fslot in FIT_SLOTS:
            spec = get_model_spec(fslot.arm_key, include_controls=True)
            m_base, r_base = _slot_bases(
                root, fslot, v_models_root=v_models_root, v_results_root=v_results_root
            )
            res_dir = r_base / spec.key
            st_p = res_dir / "state.json"
            if not (
                st_p.is_file()
                and json.loads(st_p.read_text()).get("status") == "completed"
                and (m_base / spec.key / "checkpoints/best.pt").is_file()
            ):
                continue

            ev = evaluate_model_val(
                root,
                spec,
                rows=rows,
                mapping=mapping,
                groups=groups,
                dev_waves=dev_waves,
                index=index,
                split_fp=split_fp,
                models_base=m_base,
                results_base=r_base,
                refresh_hf=not evaluate_only,
            )
            bg_doc = run_bg_swap_diagnostic(
                root,
                [spec],
                rows=rows,
                mapping=mapping,
                groups=groups,
                index=index,
                split_fp=split_fp,
                models_base=m_base,
                results_base=r_base,
                donor_root=shared_donor_root,
            )
            ph_doc = run_photometric_diagnostic(
                root,
                [spec],
                rows=rows,
                mapping=mapping,
                index=index,
                split_fp=split_fp,
                models_base=m_base,
                results_base=r_base,
            )
            meta = json.loads((res_dir / "metadata.json").read_text())
            st_d = json.loads(st_p.read_text())
            hist = json.loads((res_dir / "history.json").read_text())
            k = (fslot.arm_key, fslot.seed)
            evals_by_slot[k] = ev
            bg_by_slot[k] = bg_doc["models"][spec.key]
            photo_by_slot[k] = ph_doc["models"][spec.key]
            slot_prov[k] = {
                "arm_key": fslot.arm_key,
                "seed": fslot.seed,
                "mode": "fit",
                "run_id": meta.get("id"),
                "campaign": VERIFICATION_CAMPAIGN_ID,
                "code_digest": meta.get("identity", {}).get("code_digest"),
                "best_epoch": st_d.get("best_epoch"),
                "epochs_completed": st_d.get("epochs_completed"),
                "train_seconds": round(sum(float(h.get("seconds", 0.0)) for h in hist), 1),
                "results_dir_abs": str(res_dir),
            }

        pkg = build_verification_report_and_zip(
            root,
            evals_by_slot=evals_by_slot,
            slot_provenance=slot_prov,
            bg_by_slot=bg_by_slot,
            photo_by_slot=photo_by_slot,
            preflight_info=pf,
            groups=groups,
            dev_waves=dev_waves,
            test_ids=test_ids,
            v_results_root=v_results_root,
            out_zip=out_zip,
        )

        return {
            "status": "completed",
            "campaign": VERIFICATION_CAMPAIGN_ID,
            "reused_slots": len(REUSE_SLOTS),
            "trained": train_results,
            "runs_in_report": len(evals_by_slot),
            **pkg,
        }


__all__ = [
    "EXPECTED_CAMPAIGN2_CAMPAIGN",
    "EXPECTED_CAMPAIGN2_CODE_DIGEST",
    "FIT_SLOTS",
    "INIT_AND_DROPOUT_NOTES",
    "REUSE_SLOTS",
    "VERIFICATION_ARMS",
    "VERIFICATION_BOOTSTRAP_REPS",
    "VERIFICATION_BOOTSTRAP_SEED",
    "VERIFICATION_CAMPAIGN_ID",
    "VERIFICATION_CONTRASTS",
    "VERIFICATION_SEEDS",
    "VERIFICATION_SLOTS",
    "VerificationSlot",
    "build_verification_report_and_zip",
    "compute_equal_group_weighted_metrics",
    "compute_group_breakdown_and_logo",
    "coupled_interaction_group_bootstrap",
    "coupled_multiseed_group_bootstrap",
    "estimate_verification_runtime",
    "run_verification_dry_run",
    "run_verification_queue",
    "run_verification_smoke",
    "validate_verification_policy",
    "verification_status",
    "verify_reused_campaign2_slot",
]
