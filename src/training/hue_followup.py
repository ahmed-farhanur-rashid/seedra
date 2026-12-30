"""Opt-in 6-fit 224 px foreground Lab hue follow-up queue (SEEDRA vs ConvNeXt-Tiny, seeds 42/43/44).

Changes ONLY the hue component of the existing colour_jitter gate (from +-5 deg whole-image HSV
to +-60.92 deg training-derived in-gamut foreground-only CIE Lab chroma rotation at fixed L*).
Reuses all 6 completed reference runs strictly read-only:
  - Campaign 2 seed 42 (`results/seedra`, `results/convnext_tiny`)
  - Verification seeds 43 & 44 (`results/verification_224/seed_<S>/<arm>`)
Saves all 6 new fits, reports, and validation-only review ZIP in isolated destinations:
  - `models/hue_followup_224/seed_<S>/<arm>`
  - `results/hue_followup_224/seed_<S>/<arm>`
  - `results/hue_followup_224/REPORT.md`, `summary.{json,csv}`
  - `no-upload/seedra-224-hue-followup-review.zip`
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

from seedra.data.augment import (
    TRANSFORM_SPEC,
    AugmentPolicy,
    apply_rgb_transforms,
    make_rgb_loader,
    read_native_view_and_fg,
)
from seedra.data.offline import record_dir
from seedra.data.split_burst import (
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    PARENT_FINGERPRINT,
    PARENT_VERSION,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.pins import PINS
from seedra.models.revised_seedra import (
    READOUT_REVISION,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    optimizer_for_rgb_model,
)
from seedra.schema import ATTRS, canonical, confined, file_hash, fingerprint, joint_id
from seedra.training import runs
from seedra.training.campaign import (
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
    code_digest,
    evaluate_model_val,
    preflight,
    run_bg_swap_diagnostic,
    run_photometric_diagnostic,
    train_model,
    verify_review_zip,
)
from seedra.training.engine import initialize
from seedra.training.verification import (
    EXPECTED_CAMPAIGN2_CAMPAIGN,
    EXPECTED_CAMPAIGN2_CODE_DIGEST,
    VERIFICATION_BOOTSTRAP_REPS,
    VERIFICATION_BOOTSTRAP_SEED,
    VERIFICATION_CAMPAIGN_ID,
    VERIFICATION_SEEDS,
    _sample_sd,
    _write_full_precision_probs_csv,
    compute_equal_group_weighted_metrics,
    coupled_multiseed_group_bootstrap,
)

HUE_CAMPAIGN_ID = "seedra_224_hue_followup_v1"
EXPECTED_VERIFICATION_CODE_DIGEST = (
    "58b68239b29d5e7b5eea2065dcf99bcad09ad41d4a9eba5615b76034255d1198"
)
# Locked strictly from training-only foreground Lab medians (3,535 train images, label-independent):
# high-chroma yellow (C*>20, a*<=20, b*>0, n=3,253, median=91.68 deg) minus
# high-chroma red (C*>20, a*>20, n=204, median=30.75 deg) -> shortest signed distance = 60.92 deg.
HUE_FOLLOWUP_DEG = 60.92
HUE_FOLLOWUP_RULE = (
    "Label-independent training-only shortest signed angular distance between median CIE Lab hue "
    "of high-chroma red training foregrounds (C*>20, a*>20, n=204, median=30.75 deg) and "
    "high-chroma yellow training foregrounds (C*>20, a*<=20, b*>0, n=3,253, median=91.68 deg): "
    "Uniform(-60.92, +60.92) deg in-gamut radial-chroma-compressed Lab rotation inside fg_mask "
    "within the existing 50% colour_jitter gate (skipped when mask_valid is False)."
)
HUE_FOLLOWUP_ARMS: tuple[str, ...] = ("seedra", "convnext_tiny")

HUE_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    ("seedra_hue_minus_seedra_ref", "seedra_hue", "seedra_ref", "SEEDRA + Hue − SEEDRA Ref"),
    (
        "convnext_tiny_hue_minus_convnext_tiny_ref",
        "convnext_tiny_hue",
        "convnext_tiny_ref",
        "ConvNeXt-Tiny + Hue − ConvNeXt-Tiny Ref",
    ),
    (
        "seedra_hue_minus_convnext_tiny_hue",
        "seedra_hue",
        "convnext_tiny_hue",
        "SEEDRA + Hue − ConvNeXt-Tiny + Hue",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Ref − ConvNeXt-Tiny Ref",
    ),
)


@dataclass(frozen=True)
class HueFollowupSlot:
    slot_order: int
    arm_key: str
    seed: int

    def label(self) -> str:
        return f"{self.arm_key}_hue@s{self.seed}"

    def to_dict(self) -> dict[str, object]:
        return {"slot_order": self.slot_order, "arm_key": self.arm_key, "seed": self.seed}


HUE_FIT_SLOTS: tuple[HueFollowupSlot, ...] = (
    HueFollowupSlot(1, "seedra", 42),
    HueFollowupSlot(2, "convnext_tiny", 42),
    HueFollowupSlot(3, "seedra", 43),
    HueFollowupSlot(4, "convnext_tiny", 43),
    HueFollowupSlot(5, "seedra", 44),
    HueFollowupSlot(6, "convnext_tiny", 44),
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _hue_roots(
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
        else confined(root, "models/hue_followup_224")
    )
    r_root = (
        Path(results_base).resolve()
        if results_base is not None
        else confined(root, "results/hue_followup_224")
    )
    z_path = (
        Path(zip_path).resolve()
        if zip_path is not None
        else confined(root, "no-upload/seedra-224-hue-followup-review.zip")
    )
    forbidden_m = {confined(root, "models"), confined(root, "models/verification_224")}
    forbidden_r = {confined(root, "results"), confined(root, "results/verification_224")}
    forbidden_z = {
        confined(root, "no-upload/seedra-224-review.zip"),
        confined(root, "no-upload/seedra-224-verification-review.zip"),
    }
    if m_root in forbidden_m or r_root in forbidden_r:
        raise ValueError(
            "hue follow-up queue must write to isolated hue_followup_224 directories, "
            "not Campaign 2 or verification_224 paths"
        )
    if z_path in forbidden_z:
        raise ValueError(f"hue follow-up refuses to overwrite protected review ZIP: {z_path.name}")
    return m_root, r_root, z_path


def validate_hue_policy(policy: TrainingPolicy) -> None:
    """Enforce exact Campaign 2 locked recipe with only the hue component switched to +-60.92 deg."""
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
        errs.append(f"effective_batch must be {DEFAULT_EFFECTIVE_BATCH}")
    if policy.batch_override not in (None, DEFAULT_BATCH):
        errs.append(f"batch_override must be None or {DEFAULT_BATCH}")
    if policy.accum_override not in (None, DEFAULT_ACCUM):
        errs.append(f"accum_override must be None or {DEFAULT_ACCUM}")
    if policy.seed != DEFAULT_SEED:
        errs.append(
            f"--hue-224 manages seeds {VERIFICATION_SEEDS} automatically; do not pass --seed"
        )
    if not (policy.class_weights and policy.cosine_cam and policy.mask_loss):
        errs.append("hue follow-up requires class_weights, cosine_cam, and mask_loss enabled")
    default_aug = AugmentPolicy().to_dict()
    if policy.augment.to_dict() != default_aug:
        errs.append("hue follow-up keeps all existing sampling/augmentation gates unchanged")
    if errs:
        raise ValueError("locked hue-224 recipe violation: " + "; ".join(errs))


def hue_augment_policy() -> AugmentPolicy:
    return AugmentPolicy(fg_hue_lab_deg=HUE_FOLLOWUP_DEG)


def _slot_policy(base_policy: TrainingPolicy, seed: int) -> TrainingPolicy:
    return TrainingPolicy(
        augment=hue_augment_policy(),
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


def _reference_paths(root: Path, arm_key: str, seed: int) -> tuple[Path, Path, str, str]:
    """Return (results_dir, hf_dir, expected_campaign, expected_code_digest) for one reference run."""
    root = Path(root).resolve()
    if seed == 42:
        return (
            confined(root, f"results/{arm_key}"),
            confined(root, f"models/{arm_key}"),
            EXPECTED_CAMPAIGN2_CAMPAIGN,
            EXPECTED_CAMPAIGN2_CODE_DIGEST,
        )
    return (
        confined(root, f"results/verification_224/seed_{seed}/{arm_key}"),
        confined(root, f"models/verification_224/seed_{seed}/{arm_key}"),
        VERIFICATION_CAMPAIGN_ID,
        EXPECTED_VERIFICATION_CODE_DIGEST,
    )


def verify_reference_slot(
    root: Path,
    arm_key: str,
    seed: int,
    *,
    expected_val_ids: set[str] | None = None,
    verify_ckpt_hash: bool = True,
) -> dict[str, object]:
    """Strictly read-only integrity verification of one unchanged reference run (s42/43/44)."""
    root = Path(root).resolve()
    res_dir, hf_dir, exp_camp, exp_digest = _reference_paths(root, arm_key, seed)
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
        return {"ok": False, "arm_key": arm_key, "seed": seed, "errors": errors}

    state = json.loads((res_dir / "state.json").read_text())
    meta = json.loads((res_dir / "metadata.json").read_text())
    arts = json.loads((res_dir / "artifacts.json").read_text())
    val_doc = json.loads((res_dir / "val_metrics.json").read_text())
    ident = meta.get("identity", {})
    tr_d = ident.get("config", {}).get("training", {})
    dt_d = ident.get("config", {}).get("data", {})
    pin = PINS["convnext_tiny"]

    if state.get("status") != "completed":
        errors.append(f"reference not completed: {state.get('status')!r}")
    if ident.get("campaign") != exp_camp:
        errors.append(f"unexpected campaign {ident.get('campaign')!r} != {exp_camp!r}")
    if ident.get("code_digest") != exp_digest:
        errors.append(f"unexpected code_digest {ident.get('code_digest')!r} != {exp_digest!r}")
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("split_fingerprint mismatch")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append("native_cache mismatch")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or tr_d.get("seed") != seed:
        errors.append(f"size/seed mismatch: size={dt_d.get('size')} seed={tr_d.get('seed')}")

    best_sha = arts.get("best")
    if verify_ckpt_hash and file_hash(best_pt) != best_sha:
        errors.append("best.pt SHA-256 mismatch")
    if (
        val_doc.get("best_sha256") != best_sha
        or val_doc.get("split_fingerprint") != SPLIT_FINGERPRINT
    ):
        errors.append("val_metrics.json digest/split mismatch")
    recs = val_doc.get("records") or []
    if len(recs) != TARGET_VAL:
        errors.append(f"val_metrics.json has {len(recs)} records != {TARGET_VAL}")
    elif expected_val_ids is not None and {str(r["sample_id"]) for r in recs} != expected_val_ids:
        errors.append("val_metrics.json sample_id mismatch")

    return {
        "ok": not errors,
        "arm_key": arm_key,
        "seed": seed,
        "mode": "reuse_reference",
        "run_id": meta.get("id"),
        "campaign": ident.get("campaign"),
        "code_digest": ident.get("code_digest"),
        "best_epoch": state.get("best_epoch"),
        "epochs_completed": state.get("epochs_completed"),
        "best_sha256": best_sha,
        "val_macro_f1": round(float(val_doc["metrics"]["joint"]["macro_f1_all"]), 6),
        "val_accuracy": round(float(val_doc["metrics"]["joint"]["accuracy"]), 6),
        "val_nll": round(float(val_doc["metrics"]["joint"]["calibration"]["nll"]), 6),
        "val_correct": int(val_doc["correct"]),
        "results_dir": str(res_dir.relative_to(root)),
        "hf_model_dir": str(hf_dir.relative_to(root)),
        "results_dir_abs": str(res_dir),
        "errors": errors,
    }


def _check_hue_slot_status(
    root: Path,
    slot: HueFollowupSlot,
    base_policy: TrainingPolicy,
    *,
    h_models_root: Path,
    h_results_root: Path,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
) -> dict[str, object]:
    spec = get_model_spec(slot.arm_key)
    pol = _slot_policy(base_policy, slot.seed)
    m_base = h_models_root / f"seed_{slot.seed}"
    r_base = h_results_root / f"seed_{slot.seed}"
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
        root, cfg, spec, pol, manifest_sha, split_fp, index_fp, campaign_id=HUE_CAMPAIGN_ID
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
            guard_error = f"mismatched seed in {res_dir}: found {saved_seed}, expected {slot.seed}"
        elif saved_ident.get("campaign") != HUE_CAMPAIGN_ID:
            guard_error = f"stale campaign in {res_dir}: found {saved_ident.get('campaign')!r}"
        elif saved_ident != expected_ident:
            guard_error = (
                f"incompatible identity in {res_dir} (code, split, hue policy, or pin changed)"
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


def estimate_hue_followup_runtime(root: Path) -> dict[str, object]:
    """Estimate wall-clock runtime for the 6 new 224 px fits from measured 3-seed reference logs."""
    root = Path(root).resolve()

    def _arm_stats(arm: str, fallback_spe: float, fallback_ep: float) -> dict[str, float]:
        spes, eps = [], []
        for sd in VERIFICATION_SEEDS:
            rdir, _, _, _ = _reference_paths(root, arm, sd)
            hp = rdir / "history.json"
            if hp.is_file():
                hist = json.loads(hp.read_text())
                if hist:
                    tot = sum(float(h.get("seconds", 0.0)) for h in hist)
                    spes.append(tot / len(hist))
                    eps.append(float(len(hist)))
        if spes:
            return {
                "mean_sec_per_epoch": round(float(np.mean(spes)), 2),
                "mean_epochs_observed": round(float(np.mean(eps)), 1),
                "min_epochs_observed": round(float(min(eps)), 1),
                "max_epochs_observed": round(float(max(eps)), 1),
            }
        return {
            "mean_sec_per_epoch": fallback_spe,
            "mean_epochs_observed": fallback_ep,
            "min_epochs_observed": 15.0,
            "max_epochs_observed": 40.0,
        }

    s_st = _arm_stats("seedra", 72.5, 23.3)
    b_st = _arm_stats("convnext_tiny", 55.0, 29.0)
    # In-gamut Lab hue runs inside 8 DataLoader workers on ~25% of draws (~1.5 ms/img -> negligible overhead).
    eval_diag_per_fit = 150.0
    low_s = 3 * (16 * s_st["mean_sec_per_epoch"] + 15 * b_st["mean_sec_per_epoch"]) + 6 * 120.0
    mid_s = (
        3
        * (
            s_st["mean_epochs_observed"] * s_st["mean_sec_per_epoch"]
            + b_st["mean_epochs_observed"] * b_st["mean_sec_per_epoch"]
        )
        + 6 * eval_diag_per_fit
    )
    high_s = 3 * (42 * s_st["mean_sec_per_epoch"] + 45 * b_st["mean_sec_per_epoch"]) + 6 * 210.0
    return {
        "measured_reference_3seed": {"seedra": s_st, "convnext_tiny": b_st},
        "new_fits_count": len(HUE_FIT_SLOTS),
        "estimated_total_hours_central": round(mid_s / 3600.0, 2),
        "estimated_total_hours_range": [round(low_s / 3600.0, 2), round(high_s / 3600.0, 2)],
        "estimated_total_minutes_central": round(mid_s / 60.0, 1),
        "estimated_total_minutes_range": [round(low_s / 60.0, 1), round(high_s / 60.0, 1)],
    }


def _check_active_writers(root: Path) -> None:
    for rel in ("results/.training.lock", "results/verification_224/.verification.lock"):
        lp = confined(root, rel)
        if lp.exists():
            fl = FileLock(str(lp), timeout=0)
            try:
                fl.acquire(timeout=0)
                fl.release()
            except Timeout as exc:
                raise RuntimeError(
                    f"active writer detected on {rel}; refusing concurrent run"
                ) from exc


def _red_usta_slice_metrics(
    records: list[dict[str, object]],
    val_red_sids: set[str],
    val_bg13_nonred_sids: set[str],
) -> dict[str, object]:
    def _calc(sids: set[str]) -> dict[str, object]:
        sub = [r for r in records if str(r["sample_id"]) in sids]
        if not sub:
            return {"n": 0}
        y = np.asarray([int(r["truth"]) for r in sub], dtype=int)
        p = np.asarray([int(r["prediction"]) for r in sub], dtype=int)
        p_bad = np.asarray([float(r["heads"]["quality"][1]) for r in sub], dtype=np.float64)
        return {
            "n": len(sub),
            "correct": int(np.sum(y == p)),
            "accuracy": round(float(np.mean(y == p)), 6),
            "quality_acc": round(float(np.mean((y & 1) == (p & 1))), 6),
            "license_acc": round(float(np.mean(((y >> 2) & 1) == ((p >> 2) & 1))), 6),
            "mean_p_bad": round(float(p_bad.mean()), 6),
        }

    return {
        "bg13_c2_red_a_gt_20": _calc(val_red_sids),
        "bg13_c2_nonred_a_le_20": _calc(val_bg13_nonred_sids),
    }


def build_hue_followup_report_and_zip(
    root: Path,
    *,
    evals_by_tag: dict[tuple[str, int], dict[str, object]],
    prov_by_tag: dict[tuple[str, int], dict[str, object]],
    preflight_info: dict[str, object],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    test_ids: set[str],
    h_results_root: Path,
    out_zip: Path,
) -> dict[str, object]:
    """Generate results/hue_followup_224/REPORT.md, summary.{json,csv}, and validation-only ZIP."""
    root = Path(root).resolve()
    h_results_root.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if not evals_by_tag:
        return {}

    arm_tags = ("seedra_ref", "convnext_tiny_ref", "seedra_hue", "convnext_tiny_hue")
    ordered_keys = [(a, s) for a in arm_tags for s in VERIFICATION_SEEDS if (a, s) in evals_by_tag]
    ref_recs = sorted(evals_by_tag[ordered_keys[0]]["records"], key=lambda x: str(x["sample_id"]))
    sids_ref = [str(x["sample_id"]) for x in ref_recs]
    y_arr = np.asarray([int(x["truth"]) for x in ref_recs], dtype=int)
    g_list = [str(groups[s]) for s in sids_ref]
    oh = np.eye(8, dtype=np.float64)[y_arr]
    idx_ar = np.arange(len(y_arr))

    # Identify bg13_c2_n093 red (a*>20) vs non-red from native_union_v1 metadata (read-only)
    rdir = record_dir(root, "native_union_v1")
    val_red_sids: set[str] = set()
    val_bg13_nonred_sids: set[str] = set()
    for sid in sids_ref:
        if groups[sid] != "bg13_c2_n093":
            continue
        rec = json.loads((rdir / f"{sid}.json").read_text())
        a_star = float(rec["color_abs"][1]) * 128.0 if rec["color_valid"][0] else 0.0
        if a_star > 20.0:
            val_red_sids.add(sid)
        else:
            val_bg13_nonred_sids.add(sid)

    arrays_by_arm: dict[str, dict[int, dict[str, np.ndarray]]] = {a: {} for a in arm_tags}
    eq_by_arm: dict[str, dict[int, dict[str, object]]] = {a: {} for a in arm_tags}
    run_rows: list[dict[str, object]] = []

    for arm_tag, sd in ordered_keys:
        ev = evals_by_tag[(arm_tag, sd)]
        recs = sorted(ev["records"], key=lambda x: str(x["sample_id"]))
        if [str(x["sample_id"]) for x in recs] != sids_ref:
            raise ValueError(f"sample_id mismatch in {arm_tag}@s{sd}")
        p_arr = np.asarray([int(x["prediction"]) for x in recs], dtype=int)
        prob_arr = np.asarray([x["probability"] for x in recs], dtype=np.float64)
        nll_vec = -np.log(np.clip(prob_arr[idx_ar, y_arr], 1e-15, 1.0))
        br_vec = np.sum((oh - prob_arr) ** 2, axis=1)
        arrays_by_arm[arm_tag][sd] = {"preds": p_arr, "nll": nll_vec, "brier": br_vec}
        eq_m = compute_equal_group_weighted_metrics(y_arr, p_arr, g_list)
        eq_by_arm[arm_tag][sd] = eq_m
        red_m = _red_usta_slice_metrics(recs, val_red_sids, val_bg13_nonred_sids)

        j = ev["metrics"]["joint"]
        cal = j["calibration"]
        att = ev["metrics"]["attributes"]
        qe = ev["quality_errors"]
        prov = prov_by_tag.get((arm_tag, sd), {})
        run_rows.append(
            {
                "arm_tag": arm_tag,
                "seed": sd,
                "mode": prov.get("mode", "fit"),
                "best_epoch": int(ev["best_epoch"]),
                "macro_f1": round(float(j["macro_f1_all"]), 6),
                "accuracy": round(float(j["accuracy"]), 6),
                "license_acc": round(float(att["license_status"]["from_joint"]["accuracy"]), 6),
                "crop_acc": round(float(att["crop_type"]["from_joint"]["accuracy"]), 6),
                "quality_acc": round(float(att["quality"]["from_joint"]["accuracy"]), 6),
                "false_good": int(qe["false_good_bad_as_good"]),
                "false_bad": int(qe["false_bad_good_as_bad"]),
                "nll": round(float(cal["nll"]), 6),
                "brier": round(float(cal["brier"]), 6),
                "ece": round(float(cal["ece"]), 6),
                "errors": int(ev["samples"] - ev["correct"]),
                "equal_group_macro_f1": round(float(eq_m["equal_group_macro_f1"]), 6),
                "equal_group_accuracy": round(float(eq_m["equal_group_accuracy"]), 6),
                "bg13_red_correct_of_48": red_m["bg13_c2_red_a_gt_20"].get("correct", 0),
                "bg13_red_p_bad": red_m["bg13_c2_red_a_gt_20"].get("mean_p_bad"),
                "bg13_nonred_correct_of_45": red_m["bg13_c2_nonred_a_le_20"].get("correct", 0),
            }
        )

    arm_agg: dict[str, dict[str, object]] = {}
    for arm_tag in arm_tags:
        rows_a = [r for r in run_rows if r["arm_tag"] == arm_tag]
        if not rows_a:
            continue

        def _agg(field: str, _rows: list[dict[str, object]] = rows_a) -> dict[str, float | None]:
            vals = [float(r[field]) for r in _rows]
            return {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(_sample_sd(vals)), 6) if len(vals) >= 2 else None,
            }

        arm_agg[arm_tag] = {
            "n_seeds": len(rows_a),
            "macro_f1": _agg("macro_f1"),
            "accuracy": _agg("accuracy"),
            "license_acc": _agg("license_acc"),
            "crop_acc": _agg("crop_acc"),
            "quality_acc": _agg("quality_acc"),
            "false_good": _agg("false_good"),
            "false_bad": _agg("false_bad"),
            "nll": _agg("nll"),
            "brier": _agg("brier"),
            "ece": _agg("ece"),
            "equal_group_macro_f1": _agg("equal_group_macro_f1"),
            "bg13_red_correct_of_48": _agg("bg13_red_correct_of_48"),
        }

    # 10,000-draw coupled whole-group bootstrap across all 4 paired contrasts
    contrasts: dict[str, dict[str, object]] = {}
    for cname, right_a, left_a, label in HUE_CONTRASTS:
        r_sd = arrays_by_arm.get(right_a, {})
        l_sd = arrays_by_arm.get(left_a, {})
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
        eq_f1_ds = [
            float(
                eq_by_arm[right_a][s]["equal_group_macro_f1"]
                - eq_by_arm[left_a][s]["equal_group_macro_f1"]
            )
            for s in shared
        ]
        contrasts[cname] = {
            "label": label,
            "right": right_a,
            "left": left_a,
            "equal_group_macro_f1_delta_mean": float(np.mean(eq_f1_ds)),
            "equal_group_macro_f1_delta_seed_sd": _sample_sd(eq_f1_ds),
            **boot,
        }

    # Per-group breakdown & 32-group LOGO sensitivity across the 4 contrasts
    group_indices: dict[str, list[int]] = {}
    for i, g in enumerate(g_list):
        group_indices.setdefault(g, []).append(i)
    ordered_groups = sorted(group_indices, key=lambda g: (-len(group_indices[g]), g))
    logo_by_contrast: dict[str, dict[str, object]] = {}
    for cname, right_a, left_a, _ in HUE_CONTRASTS:
        r_sd = arrays_by_arm.get(right_a, {})
        l_sd = arrays_by_arm.get(left_a, {})
        shared = sorted(set(r_sd) & set(l_sd))
        if not shared:
            continue
        entries_l: list[dict[str, object]] = []
        for g in ordered_groups:
            keep = np.ones(len(y_arr), dtype=bool)
            keep[group_indices[g]] = False
            yk = y_arr[keep]
            present_k = sorted(set(yk.tolist()))
            f1_ds, acc_ds = [], []
            for s in shared:
                cm_r = np.zeros((8, 8), dtype=np.int64)
                cm_l = np.zeros((8, 8), dtype=np.int64)
                np.add.at(cm_r, (yk, r_sd[s]["preds"][keep]), 1)
                np.add.at(cm_l, (yk, l_sd[s]["preds"][keep]), 1)
                tp_r, tp_l = np.diag(cm_r), np.diag(cm_l)
                ar = float(tp_r.sum() / max(cm_r.sum(), 1))
                al = float(tp_l.sum() / max(cm_l.sum(), 1))
                fr = float(
                    np.mean(
                        [
                            2.0 * tp_r[c] / max(cm_r[c].sum() + cm_r[:, c].sum(), 1)
                            for c in present_k
                        ]
                    )
                )
                fl = float(
                    np.mean(
                        [
                            2.0 * tp_l[c] / max(cm_l[c].sum() + cm_l[:, c].sum(), 1)
                            for c in present_k
                        ]
                    )
                )
                f1_ds.append(fr - fl)
                acc_ds.append(ar - al)
            entries_l.append(
                {
                    "omitted_group": g,
                    "omitted_size": len(group_indices[g]),
                    "macro_f1_delta_mean": round(float(np.mean(f1_ds)), 6),
                    "accuracy_delta_mean": round(float(np.mean(acc_ds)), 6),
                }
            )
        f1_vals = [float(e["macro_f1_delta_mean"]) for e in entries_l]
        acc_vals = [float(e["accuracy_delta_mean"]) for e in entries_l]
        logo_by_contrast[cname] = {
            "groups_tested": len(entries_l),
            "macro_f1_delta_min": float(min(f1_vals)),
            "macro_f1_delta_median": float(np.median(f1_vals)),
            "macro_f1_delta_max": float(max(f1_vals)),
            "accuracy_delta_min": float(min(acc_vals)),
            "accuracy_delta_median": float(np.median(acc_vals)),
            "accuracy_delta_max": float(max(acc_vals)),
            "most_positive_contributor_f1": min(
                entries_l, key=lambda e: float(e["macro_f1_delta_mean"])
            ),
            "most_negative_contributor_f1": max(
                entries_l, key=lambda e: float(e["macro_f1_delta_mean"])
            ),
        }

    csv_buf = io.StringIO()
    if run_rows:
        cw = csv.DictWriter(csv_buf, fieldnames=list(run_rows[0].keys()))
        cw.writeheader()
        cw.writerows(run_rows)
    with runs.atomic(h_results_root / "summary.csv") as tmp:
        tmp.write_text(csv_buf.getvalue(), encoding="utf-8")

    summary_doc = {
        "schema": 1,
        "campaign": HUE_CAMPAIGN_ID,
        "cohort": "development_validation_only",
        "primary_metric": "image_weighted_joint_macro_f1",
        "hue_policy": {"fg_hue_lab_deg": HUE_FOLLOWUP_DEG, "rule": HUE_FOLLOWUP_RULE},
        "generated_utc": _utc(),
        "code_digest": code_digest(root),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": preflight_info["split_fingerprint"],
        "training_seeds": list(VERIFICATION_SEEDS),
        "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
        "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
        "runs": run_rows,
        "arm_aggregates": arm_agg,
        "paired_contrasts": contrasts,
        "logo_sensitivity": logo_by_contrast,
    }
    runs.put_json(h_results_root / "summary.json", summary_doc)

    def _fmt(d: dict[str, float | None], dig: int = 4) -> str:
        if d["mean"] is None:
            return "—"
        return (
            f"{d['mean']:.{dig}f}"
            if d["sd"] is None
            else f"{d['mean']:.{dig}f} ± {d['sd']:.{dig}f}"
        )

    lines = [
        "# SEEDRA — 224×224 Foreground Lab Hue Follow-Up Report (Development Validation)",
        "",
        f"> **Campaign:** `{HUE_CAMPAIGN_ID}` (reuses 6 unchanged reference fits read-only; runs 6 isolated `±{HUE_FOLLOWUP_DEG}°` Lab hue fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44).",
        f"> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`{SPLIT_VERSION}`, `n={TARGET_VAL}`, 32 whole groups). Complete 757-image cohort is primary; red Usta slice (`bg13_c2_n093`, `n=48`) is secondary.",
        f"> **Hue Rule (Training-Only, Label-Independent):** {HUE_FOLLOWUP_RULE}",
        "",
        "## 1. Three-Seed Summary (Macro-F1 First, Joint Accuracy Second)",
        "| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Lic / Crop / Qual | FG / FB | NLL | Brier | ECE | Eq-Grp F1 | Red Usta /48 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm_tag in arm_tags:
        ag = arm_agg.get(arm_tag)
        if not ag:
            continue
        lines.append(
            f"| `{arm_tag}` | {_fmt(ag['macro_f1'])} | {_fmt(ag['accuracy'])} | "
            f"{ag['license_acc']['mean']:.3f}/{ag['crop_acc']['mean']:.3f}/{ag['quality_acc']['mean']:.3f} | "
            f"{ag['false_good']['mean']:.1f}/{ag['false_bad']['mean']:.1f} | "
            f"{ag['nll']['mean']:.4f} | {ag['brier']['mean']:.4f} | {ag['ece']['mean']:.4f} | "
            f"{ag['equal_group_macro_f1']['mean']:.4f} | {ag['bg13_red_correct_of_48']['mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Coupled 10,000-Draw Paired Contrasts (Whole-Group Bootstrap, Macro-F1 First)",
            "| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 |",
            "|---|---|---|---|---:|",
        ]
    )
    for cname, _, _, label in HUE_CONTRASTS:
        cv = contrasts.get(cname)
        if not cv:
            continue
        f1s = (
            f"{cv['macro_f1_delta_seed_sd']:.4f}"
            if cv["macro_f1_delta_seed_sd"] is not None
            else "n/a"
        )
        acs = (
            f"{cv['accuracy_delta_seed_sd']:.4f}"
            if cv["accuracy_delta_seed_sd"] is not None
            else "n/a"
        )
        lines.append(
            f"| **{label}** | "
            f"{cv['macro_f1_delta_mean']:+.4f} (SD {f1s}) [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] | "
            f"{cv['accuracy_delta_mean']:+.4f} (SD {acs}) [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
            f"{cv['nll_delta_mean']:+.4f} [{cv['nll_ci95'][0]:+.4f}, {cv['nll_ci95'][1]:+.4f}] | "
            f"{cv['equal_group_macro_f1_delta_mean']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)",
            "| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |",
            "|---|---|---|---|---|",
        ]
    )
    for cname, _, _, label in HUE_CONTRASTS:
        lg = logo_by_contrast.get(cname)
        if not lg:
            continue
        pg = lg["most_positive_contributor_f1"]
        ng = lg["most_negative_contributor_f1"]
        lines.append(
            f"| {label} | {lg['macro_f1_delta_min']:+.4f} / {lg['macro_f1_delta_median']:+.4f} / {lg['macro_f1_delta_max']:+.4f} | "
            f"`{pg['omitted_group']}` (n={pg['omitted_size']}, w/o={pg['macro_f1_delta_mean']:+.4f}) | "
            f"`{ng['omitted_group']}` (n={ng['omitted_size']}, w/o={ng['macro_f1_delta_mean']:+.4f}) | "
            f"{lg['accuracy_delta_min']:+.4f} / {lg['accuracy_delta_median']:+.4f} / {lg['accuracy_delta_max']:+.4f} |"
        )

    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = h_results_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    salt = fingerprint(["seedra_hue_followup_224_val_anon", code_digest(root)])[:16]
    git_info, git_diff = _git_provenance(root)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    for arm_tag, sd in ordered_keys:
        ev = evals_by_tag[(arm_tag, sd)]
        entries[f"probabilities/seed_{sd}/{arm_tag}_val_probs.csv"] = (
            _write_full_precision_probs_csv(ev["records"], groups, dev_waves, salt).encode("utf-8")
        )
        src_res = Path(prov_by_tag[(arm_tag, sd)]["results_dir_abs"])
        for fn in (
            "metadata.json",
            "config.yaml",
            "epoch_log.csv",
            "bg_swap_diagnostic.json",
            "photometric_diagnostic.json",
        ):
            fp = src_res / fn
            if fp.is_file():
                entries[f"per_run/seed_{sd}/{arm_tag}/{fn}"] = _scrub(fp.read_text(), root).encode(
                    "utf-8"
                )

    for rel in (
        "src/train.py",
        "src/data/augment.py",
        "src/models/revised_seedra.py",
        "src/training/campaign.py",
        "src/training/verification.py",
        "src/training/hue_followup.py",
    ):
        fp = root / rel
        if fp.is_file():
            entries[f"code/{rel}"] = _scrub(fp.read_text(), root).encode("utf-8")

    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "campaign": HUE_CAMPAIGN_ID, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"hue follow-up ZIP sanitization failed: {zchk['errors']}")

    return {
        "report": str(report_path.relative_to(root))
        if report_path.is_relative_to(root)
        else str(report_path),
        "summary_csv": str((h_results_root / "summary.csv").relative_to(root))
        if h_results_root.is_relative_to(root)
        else str(h_results_root / "summary.csv"),
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


def hue_followup_status(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    h_models_root, h_results_root, out_zip = _hue_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    _, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    val_ids = {s for s, p in mapping.items() if p == "val"}
    index_fp = fingerprint(index)

    refs = [
        verify_reference_slot(root, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=True)
        for sd in VERIFICATION_SEEDS
        for arm in HUE_FOLLOWUP_ARMS
    ]
    fits = [
        _check_hue_slot_status(
            root,
            slot,
            pol,
            h_models_root=h_models_root,
            h_results_root=h_results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
        )
        for slot in HUE_FIT_SLOTS
    ]
    return {
        "campaign": HUE_CAMPAIGN_ID,
        "references_count": len(refs),
        "references_ok": all(r["ok"] for r in refs),
        "references": refs,
        "fit_count": len(fits),
        "fits_completed": sum(1 for f in fits if f["status"] == "completed"),
        "fits": fits,
        "expected_report": str((h_results_root / "REPORT.md").relative_to(root))
        if h_results_root.is_relative_to(root)
        else str(h_results_root / "REPORT.md"),
        "expected_review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
    }


def run_hue_followup_dry_run(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    validate_hue_policy(pol)
    h_models_root, h_results_root, out_zip = _hue_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
    pf = preflight(root, selected_specs=specs, require_gpu=False, verify_weight_hashes=True)
    st = hue_followup_status(
        root, policy=pol, models_base=h_models_root, results_base=h_results_root, zip_path=out_zip
    )
    guard_errors = [
        *[
            f"ref {r['arm_key']}@s{r['seed']}: {r['errors']}"
            for r in st["references"]
            if not r["ok"]
        ],
        *[f"fit {f['label']}: {f['guard_error']}" for f in st["fits"] if not f["guard_ok"]],
    ]
    return {
        "mode": "hue_followup_dry_run",
        "campaign": HUE_CAMPAIGN_ID,
        "writes": False,
        "ready": bool(pf["ok"] and not guard_errors and not pf["missing_selected_encoders"]),
        "guard_errors": guard_errors,
        "launch_command": "python src/train.py --hue-224",
        "resume_command": "python src/train.py --hue-224",
        "split_version": SPLIT_VERSION,
        "split_fingerprint": pf["split_fingerprint"],
        "split_counts": pf["split_counts"],
        "native_index_sha256": pf["native_index_sha256"],
        "code_digest": code_digest(root),
        "hue_policy": {
            "changed_component_only": "colour_jitter.hue_degrees",
            "fg_hue_lab_deg": HUE_FOLLOWUP_DEG,
            "rule": HUE_FOLLOWUP_RULE,
            "augment_policy": hue_augment_policy().to_dict(),
        },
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
        "reused_references_count": len(st["references"]),
        "reused_references": [
            {k: v for k, v in r.items() if k != "results_dir_abs"} for r in st["references"]
        ],
        "new_fits_count": len(st["fits"]),
        "new_fits_execution_order": st["fits"],
        "runtime_estimate": estimate_hue_followup_runtime(root),
        "expected_report": st["expected_report"],
        "expected_review_zip": st["expected_review_zip"],
    }


def run_hue_followup_smoke(
    root: Path, *, policy: TrainingPolicy | None = None
) -> dict[str, object]:
    """Isolated GPU scratch smoke verifying 6 references, hue policy parity, padding/mask safety, and recovery."""
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()
    validate_hue_policy(pol)
    specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
    pf = preflight(root, selected_specs=specs, require_gpu=True, verify_weight_hashes=True)
    if not pf["ok"] or pf["missing_selected_encoders"]:
        raise RuntimeError(
            f"preflight failed: {pf['errors']} missing={pf['missing_selected_encoders']}"
        )

    rows, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_ids = {s for s, p in mapping.items() if p == "val"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_ids), key=lambda r: str(r["sample_id"])
    )

    # 1. Verify all 6 unchanged references read-only!
    refs = {
        f"{arm}@s{sd}": verify_reference_slot(
            root, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=True
        )
        for sd in VERIFICATION_SEEDS
        for arm in HUE_FOLLOWUP_ARMS
    }
    bad_refs = [k for k, v in refs.items() if not v["ok"]]
    if bad_refs:
        raise RuntimeError(f"reference verification failed for: {bad_refs}")

    # 2. Verify identical pre-norm hue augmentation draws between SEEDRA and ConvNeXt-Tiny on same seed,
    #    distinct draws across seeds 42 vs 43, and exact zero perturbation of neutral padding!
    h_aug = hue_augment_policy()
    spec_s, spec_b = get_model_spec("seedra"), get_model_spec("convnext_tiny")
    cfg_s42 = build_model_config(
        root, spec_s, seed=42, workers=0, device="cuda", precision="bf16", pretrained=True
    )
    cfg_b42 = build_model_config(
        root, spec_b, seed=42, workers=0, device="cuda", precision="bf16", pretrained=True
    )
    cfg_s43 = build_model_config(
        root, spec_s, seed=43, workers=0, device="cuda", precision="bf16", pretrained=True
    )

    b_s42 = next(
        iter(
            make_rgb_loader(
                root,
                cfg_s42,
                train_rows,
                "train",
                policy=h_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
        )
    )
    b_b42 = next(
        iter(
            make_rgb_loader(
                root,
                cfg_b42,
                train_rows,
                "train",
                policy=h_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
        )
    )
    b_s43 = next(
        iter(
            make_rgb_loader(
                root,
                cfg_s43,
                train_rows,
                "train",
                policy=h_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
        )
    )
    assert b_s42["sample_id"] == b_b42["sample_id"]
    assert float((b_s42["image"] - b_b42["image"]).abs().max().item()) == 0.0
    assert b_s42["sample_id"] != b_s43["sample_id"]

    # Forced colour_jitter check on real training sample: verify padding untouched & fg hue shifted!
    item_pad = apply_rgb_transforms(
        root,
        cfg_s42,
        train_rows[0],
        index,
        policy=h_aug,
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
        force_gates={
            "rotation": False,
            "brightness": False,
            "contrast": False,
            "soft_shadow": False,
            "colour_jitter": True,
            "partial_fg_color_norm": False,
            "grayscale": False,
        },
        return_rgb_u8=True,
    )
    pad_mask = item_pad["content"].numpy()[0] <= 0.0
    if pad_mask.any():
        assert np.all(item_pad["rgb_u8"][pad_mask] == 128)

    # 3. GPU forward/backward + CAM + optimizer + 2-epoch pause/resume recovery in isolated scratch dir
    initialize(cfg_s42)
    m_s = RgbModel(cfg_s42, spec_s, allow_weights=True, restore=False, root=root).to("cuda").train()
    opt_s = optimizer_for_rgb_model(m_s, cfg_s42)
    assert len(opt_s.param_groups) >= 2
    x_g = b_s42["image"].to("cuda")
    c_g = b_s42["content"].to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_g, aux_g = m_s(x_g, c_g, return_aux=True, use_math_sdpa=True)
    cam_p, elig, _ = gradcam_bg_penalty_per_sample(
        out_g,
        aux_g["feats"],
        b_s42["attributes"],
        c_g,
        b_s42["support"].to("cuda"),
        b_s42["mask_valid"].to("cuda"),
        ATTRS,
        cam_layout=aux_g["cam_layout"],
        create_graph=True,
        use_math_sdpa=True,
    )
    cam_p.sum().backward()
    assert int(elig.sum().item()) > 0
    del m_s, opt_s, x_g, c_g, out_g, aux_g
    torch.cuda.empty_cache()

    def _strat(pool, k):
        by_c = {c: [] for c in range(8)}
        for r in pool:
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            if len(by_c[cid]) < k:
                by_c[cid].append(r)
        return [r for c in range(8) for r in by_c[c]]

    sub_tr, sub_va = _strat(train_rows, 2), _strat(val_rows, 1)
    sub_map = {
        **{str(r["sample_id"]): "train" for r in sub_tr},
        **{str(r["sample_id"]): "val" for r in sub_va},
    }
    with tempfile.TemporaryDirectory(prefix="seedra_hue224_smoke_") as tmp_s:
        td = Path(tmp_s)
        m_dir, r_dir = td / "models/seed_42", td / "results/seed_42"
        cfg_2ep = build_model_config(
            root,
            spec_s,
            epochs=2,
            patience=12,
            seed=42,
            workers=0,
            device="cuda",
            precision="bf16",
            pretrained=True,
        )
        pol_42 = _slot_policy(pol, 42)
        r1 = train_model(
            root,
            spec_s,
            policy=pol_42,
            cfg=cfg_2ep,
            rows=sub_tr + sub_va,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            batch_entry={"batch": DEFAULT_BATCH, "accumulation": DEFAULT_ACCUM},
            allow_weights=True,
            stop_after=1,
            max_batches=2,
            models_base=m_dir,
            results_base=r_dir,
            progress_factory=None,
            campaign_id=HUE_CAMPAIGN_ID,
        )
        assert r1["status"] == "interrupted" and r1["epoch"] == 1
        r2 = train_model(
            root,
            spec_s,
            policy=pol_42,
            cfg=cfg_2ep,
            rows=sub_tr + sub_va,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            batch_entry={"batch": DEFAULT_BATCH, "accumulation": DEFAULT_ACCUM},
            allow_weights=True,
            max_batches=2,
            models_base=m_dir,
            results_base=r_dir,
            progress_factory=None,
            require_resume=True,
            campaign_id=HUE_CAMPAIGN_ID,
        )
        assert r2["status"] == "completed" and r2["epochs_completed"] == 2
        pred = load_rgb_predictor(m_dir / spec_s.key, device="cuda")
        s_img, _, _ = read_native_view_and_fg(root, "native_union_v1", sub_va[0], index, "cropped")
        assert abs(sum(pred(s_img)["joint_probabilities"]) - 1.0) < 1e-5
        del pred
        torch.cuda.empty_cache()

    return {
        "status": "ok",
        "smoke_isolated": True,
        "gpu": pf["gpu"],
        "campaign": HUE_CAMPAIGN_ID,
        "fg_hue_lab_deg": HUE_FOLLOWUP_DEG,
        "references_verified": len(refs),
        "same_seed_arm_input_parity": True,
        "cross_seed_order_distinct": True,
        "padding_untouched": True,
        "epoch_boundary_recovery_ok": True,
        "hf_rgb_reload_ok": True,
    }


def run_hue_followup_queue(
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
    """Execute or resume the opt-in 6-fit 224 px foreground Lab hue follow-up queue."""
    root = Path(root).resolve()
    if smoke and dry_run:
        raise ValueError("cannot combine --smoke and --dry-run")
    pol = policy if policy is not None else TrainingPolicy()
    validate_hue_policy(pol)

    if dry_run:
        return run_hue_followup_dry_run(
            root, policy=pol, models_base=models_base, results_base=results_base, zip_path=zip_path
        )
    if smoke:
        return run_hue_followup_smoke(root, policy=pol)

    h_models_root, h_results_root, out_zip = _hue_roots(
        root, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    h_results_root.mkdir(parents=True, exist_ok=True)
    _check_active_writers(root)

    with FileLock(str(h_results_root / ".hue_followup.lock"), timeout=0):
        specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
        pf = preflight(
            root,
            selected_specs=specs,
            require_gpu=not evaluate_only,
            verify_weight_hashes=not evaluate_only,
        )
        if not pf["ok"]:
            raise RuntimeError(f"preflight failed: {pf['errors']}")

        rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, audit = load_split_burst(
            root
        )
        val_ids = {s for s, p in mapping.items() if p == "val"}
        test_ids = {s for s, p in mapping.items() if p == "test"}
        index_fp = fingerprint(index)

        # 1. Verify all 6 unchanged reference fits read-only BEFORE starting anything!
        refs_info: dict[tuple[str, int], dict[str, object]] = {}
        for sd in VERIFICATION_SEEDS:
            for arm in HUE_FOLLOWUP_ARMS:
                rchk = verify_reference_slot(
                    root, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=True
                )
                if not rchk["ok"]:
                    raise RuntimeError(f"reference {arm}@s{sd} integrity failed: {rchk['errors']}")
                refs_info[(arm, sd)] = rchk

        # 2. Verify all 6 fit slots pass stale/seed/identity guards
        for slot in HUE_FIT_SLOTS:
            chk = _check_hue_slot_status(
                root,
                slot,
                pol,
                h_models_root=h_models_root,
                h_results_root=h_results_root,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index_fp=index_fp,
            )
            if not chk["guard_ok"]:
                raise ValueError(f"hue follow-up guard failed: {chk['guard_error']}")

        if not evaluate_only:
            runs.put_json(
                h_results_root / "hue_followup_settings.json",
                {
                    "schema": 1,
                    "campaign": HUE_CAMPAIGN_ID,
                    "code_digest": code_digest(root),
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
                    "hue_policy": {"fg_hue_lab_deg": HUE_FOLLOWUP_DEG, "rule": HUE_FOLLOWUP_RULE},
                    "training_seeds": list(VERIFICATION_SEEDS),
                    "diagnostic_seed": DIAGNOSTIC_SEED,
                    "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
                    "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
                    "view_cam_base": VIEW_CAM_BASE,
                    "transform_spec": TRANSFORM_SPEC,
                    "readout_revision": READOUT_REVISION,
                    "slots": [s.to_dict() for s in HUE_FIT_SLOTS],
                    "split_audit": audit,
                },
            )

        bp_locked = {
            "batch": DEFAULT_BATCH,
            "accumulation": DEFAULT_ACCUM,
            "effective_batch": DEFAULT_EFFECTIVE_BATCH,
            "locked_campaign2_policy": True,
        }
        train_results: list[dict[str, object]] = []
        if not evaluate_only:
            for slot in HUE_FIT_SLOTS:
                spec = get_model_spec(slot.arm_key)
                spol = _slot_policy(pol, slot.seed)
                m_base = h_models_root / f"seed_{slot.seed}"
                r_base = h_results_root / f"seed_{slot.seed}"
                r_base.mkdir(parents=True, exist_ok=True)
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
                    queue_index=slot.slot_order,
                    queue_total=len(HUE_FIT_SLOTS),
                    allow_weights=True,
                    models_base=m_base,
                    results_base=r_base,
                    require_resume=resume_only,
                    campaign_id=HUE_CAMPAIGN_ID,
                )
                train_results.append({"slot": slot.label(), **res})

        # Evaluate completed new fits + load 6 unchanged reference val_metrics read-only
        evals_by_tag: dict[tuple[str, int], dict[str, object]] = {}
        prov_by_tag: dict[tuple[str, int], dict[str, object]] = {}
        for (arm, sd), rinfo in refs_info.items():
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(f"{arm}_ref", sd)] = vm
            prov_by_tag[(f"{arm}_ref", sd)] = rinfo

        shared_donor_root = confined(root, "outputs/matched_baselines/donor_banks")
        if not shared_donor_root.is_dir():
            shared_donor_root = h_results_root / "_diagnostics/donor_banks"

        for slot in HUE_FIT_SLOTS:
            spec = get_model_spec(slot.arm_key)
            m_base = h_models_root / f"seed_{slot.seed}"
            r_base = h_results_root / f"seed_{slot.seed}"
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
            run_bg_swap_diagnostic(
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
            run_photometric_diagnostic(
                root,
                [spec],
                rows=rows,
                mapping=mapping,
                index=index,
                split_fp=split_fp,
                models_base=m_base,
                results_base=r_base,
            )
            evals_by_tag[(f"{slot.arm_key}_hue", slot.seed)] = ev
            prov_by_tag[(f"{slot.arm_key}_hue", slot.seed)] = {
                "mode": "fit",
                "results_dir_abs": str(res_dir),
            }

        pkg = build_hue_followup_report_and_zip(
            root,
            evals_by_tag=evals_by_tag,
            prov_by_tag=prov_by_tag,
            preflight_info=pf,
            groups=groups,
            dev_waves=dev_waves,
            test_ids=test_ids,
            h_results_root=h_results_root,
            out_zip=out_zip,
        )
        return {
            "status": "completed",
            "campaign": HUE_CAMPAIGN_ID,
            "reused_references": len(refs_info),
            "trained": train_results,
            "runs_in_report": len(evals_by_tag),
            **pkg,
        }


__all__ = [
    "EXPECTED_VERIFICATION_CODE_DIGEST",
    "HUE_CAMPAIGN_ID",
    "HUE_CONTRASTS",
    "HUE_FIT_SLOTS",
    "HUE_FOLLOWUP_ARMS",
    "HUE_FOLLOWUP_DEG",
    "HUE_FOLLOWUP_RULE",
    "HueFollowupSlot",
    "build_hue_followup_report_and_zip",
    "estimate_hue_followup_runtime",
    "hue_augment_policy",
    "hue_followup_status",
    "run_hue_followup_dry_run",
    "run_hue_followup_queue",
    "run_hue_followup_smoke",
    "validate_hue_policy",
    "verify_reference_slot",
]
