"""Unified opt-in 6-fit paired 3-seed study runner (hue follow-up, 384 resolution, quality-CF chroma).

Reuses the existing campaign training, evaluation, diagnostic, bootstrap, and export pipeline
with zero duplicated trainer code. All paired studies reuse the exact 6 unchanged original 224x224
reference runs (`seedra` and `convnext_tiny` at seeds 42, 43, 44) read-only:
  - Campaign 2 seed 42 (`results/seedra`, `results/convnext_tiny`)
  - Verification seeds 43 & 44 (`results/verification_224/seed_<S>/<arm>`)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from seedra.data.augment import (
    COLOR_CLUSTER_SPEC,
    TRANSFORM_SPEC,
    AugmentPolicy,
    apply_rgb_transforms,
    audit_fg_chroma_donor_exposure,
    build_fg_chroma_donor_bank,
    compute_joint_class_weights,
    make_rgb_loader,
    read_native_view_and_fg,
    scale_dilation_px,
)
from seedra.data.offline import record_dir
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
from seedra.models.pins import PINS
from seedra.models.revised_seedra import (
    READOUT_REVISION,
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
    _run_epoch,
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
from seedra.training.plots import save_resolution_comparison_figures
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
    coupled_interaction_group_bootstrap,
    coupled_multiseed_group_bootstrap,
)

HUE_CAMPAIGN_ID = "seedra_224_hue_followup_v1"
RESOLUTION_384_CAMPAIGN_ID = "seedra_384_resolution_v1"
QUALITY_224_CAMPAIGN_ID = "seedra_224_quality_cf_v1"
BALANCED_QUALITY_224_CAMPAIGN_ID = "seedra_224_balanced_quality_cf_v1"
EXPECTED_VERIFICATION_CODE_DIGEST = (
    "58b68239b29d5e7b5eea2065dcf99bcad09ad41d4a9eba5615b76034255d1198"
)
EXPECTED_QUALITY_CF_CODE_DIGEST = "6acdb7123cc1e4007c40ce8db707c2522e052408321bae25d9e7fd94a5dfc01b"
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

RESOLUTION_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    ("seedra_384_minus_seedra_224", "seedra_study", "seedra_ref", "SEEDRA 384 − SEEDRA 224"),
    (
        "convnext_tiny_384_minus_convnext_tiny_224",
        "convnext_tiny_study",
        "convnext_tiny_ref",
        "ConvNeXt-Tiny 384 − ConvNeXt-Tiny 224",
    ),
    (
        "seedra_384_minus_convnext_tiny_384",
        "seedra_study",
        "convnext_tiny_study",
        "SEEDRA 384 − ConvNeXt-Tiny 384",
    ),
    (
        "seedra_224_minus_convnext_tiny_224",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA 224 − ConvNeXt-Tiny 224",
    ),
)

QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "seedra_quality_minus_seedra_ref",
        "seedra_quality",
        "seedra_ref",
        "SEEDRA Qual-CF − SEEDRA Orig",
    ),
    (
        "convnext_tiny_quality_minus_convnext_tiny_ref",
        "convnext_tiny_quality",
        "convnext_tiny_ref",
        "ConvNeXt-Tiny Qual-CF − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_quality_minus_convnext_tiny_quality",
        "seedra_quality",
        "convnext_tiny_quality",
        "SEEDRA Qual-CF − ConvNeXt-Tiny Qual-CF",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

BALANCED_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "seedra_balanced_minus_seedra_prev_cf",
        "seedra_balanced",
        "seedra_prev_cf",
        "SEEDRA Bal-CF − SEEDRA Prev-CF",
    ),
    (
        "seedra_balanced_minus_seedra_ref",
        "seedra_balanced",
        "seedra_ref",
        "SEEDRA Bal-CF − SEEDRA Orig",
    ),
    (
        "convnext_tiny_balanced_minus_convnext_tiny_prev_cf",
        "convnext_tiny_balanced",
        "convnext_tiny_prev_cf",
        "ConvNeXt Bal-CF − ConvNeXt Prev-CF",
    ),
    (
        "convnext_tiny_balanced_minus_convnext_tiny_ref",
        "convnext_tiny_balanced",
        "convnext_tiny_ref",
        "ConvNeXt Bal-CF − ConvNeXt Orig",
    ),
    (
        "seedra_balanced_minus_convnext_tiny_balanced",
        "seedra_balanced",
        "convnext_tiny_balanced",
        "SEEDRA Bal-CF − ConvNeXt Bal-CF",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt Orig",
    ),
)


@dataclass(frozen=True)
class PairedStudySpec:
    campaign_id: str
    cli_flag: str
    study_suffix: str
    ref_suffix: str
    study_label: str
    ref_label: str
    size: int
    fg_hue_lab_deg: float | None
    default_models_rel: str
    default_results_rel: str
    default_zip_rel: str
    lock_name: str
    settings_name: str
    report_title: str
    include_interaction: bool
    contrasts: tuple[tuple[str, str, str, str], ...]
    quality_cf_chroma: bool = False
    quality_cf_donor_sampling: str = "uniform"
    include_prev_quality_cf_refs: bool = False
    prev_cf_suffix: str = "prev_cf"
    figure_prefix: str = "resolution"
    study_short: str = "384"
    ref_short: str = "224"
    study_plot_title: str = "224 px vs 384 px"
    interaction_short: str = "(S384−S224) − (C384−C224)"

    def augment_policy(self) -> AugmentPolicy:
        return AugmentPolicy(
            fg_hue_lab_deg=self.fg_hue_lab_deg,
            quality_cf_chroma=self.quality_cf_chroma,
            quality_cf_donor_sampling=self.quality_cf_donor_sampling,
        )

    def arm_tag_study(self, arm_key: str) -> str:
        return f"{arm_key}_{self.study_suffix}"

    def arm_tag_ref(self, arm_key: str) -> str:
        return f"{arm_key}_{self.ref_suffix}"

    def arm_tag_prev_cf(self, arm_key: str) -> str:
        return f"{arm_key}_{self.prev_cf_suffix}"


HUE_STUDY_SPEC = PairedStudySpec(
    campaign_id=HUE_CAMPAIGN_ID,
    cli_flag="--hue-224",
    study_suffix="hue",
    ref_suffix="ref",
    study_label="+ Hue (224)",
    ref_label="Ref (224)",
    size=DEFAULT_SIZE,
    fg_hue_lab_deg=HUE_FOLLOWUP_DEG,
    default_models_rel="models/hue_followup_224",
    default_results_rel="results/hue_followup_224",
    default_zip_rel="no-upload/seedra-224-hue-followup-review.zip",
    lock_name=".hue_followup.lock",
    settings_name="hue_followup_settings.json",
    report_title="SEEDRA — 224×224 Foreground Lab Hue Follow-Up Report (Development Validation)",
    include_interaction=False,
    contrasts=HUE_CONTRASTS,
)

RESOLUTION_384_SPEC = PairedStudySpec(
    campaign_id=RESOLUTION_384_CAMPAIGN_ID,
    cli_flag="--resolution-study",
    study_suffix="study",
    ref_suffix="ref",
    study_label="384×384",
    ref_label="224×224 Ref",
    size=384,
    fg_hue_lab_deg=None,
    default_models_rel="models/resolution_384",
    default_results_rel="results/resolution_384",
    default_zip_rel="no-upload/seedra-384-resolution-review.zip",
    lock_name=".resolution_384.lock",
    settings_name="resolution_study_settings.json",
    report_title="SEEDRA — 384×384 Resolution Campaign Report (Development Validation)",
    include_interaction=True,
    contrasts=RESOLUTION_CONTRASTS,
)

QUALITY_224_SPEC = PairedStudySpec(
    campaign_id=QUALITY_224_CAMPAIGN_ID,
    cli_flag="--quality-study",
    study_suffix="quality",
    ref_suffix="ref",
    study_label="Qual-CF (224)",
    ref_label="Orig (224)",
    size=DEFAULT_SIZE,
    fg_hue_lab_deg=None,
    default_models_rel="models/quality_224",
    default_results_rel="results/quality_224",
    default_zip_rel="no-upload/seedra-224-quality-review.zip",
    lock_name=".quality_224.lock",
    settings_name="quality_study_settings.json",
    report_title=(
        "SEEDRA — 224×224 Paired Counterfactual Foreground Chroma Transfer "
        "(Quality-Only Supervision) Report"
    ),
    include_interaction=True,
    contrasts=QUALITY_CONTRASTS,
    quality_cf_chroma=True,
    figure_prefix="quality",
    study_short="Qual-CF",
    ref_short="Orig 224",
    study_plot_title="224 px Original vs Paired Quality-CF Chroma Transfer",
    interaction_short="(S_CF−S_Orig) − (C_CF−C_Orig)",
)

BALANCED_QUALITY_224_SPEC = PairedStudySpec(
    campaign_id=BALANCED_QUALITY_224_CAMPAIGN_ID,
    cli_flag="--balanced-quality",
    study_suffix="balanced",
    ref_suffix="ref",
    study_label="Bal-CF (224)",
    ref_label="Orig (224)",
    size=DEFAULT_SIZE,
    fg_hue_lab_deg=None,
    default_models_rel="models/balanced_quality_224",
    default_results_rel="results/balanced_quality_224",
    default_zip_rel="no-upload/seedra-224-balanced-quality-review.zip",
    lock_name=".balanced_quality_224.lock",
    settings_name="balanced_quality_study_settings.json",
    report_title=(
        "SEEDRA — 224×224 Colour-Balanced Counterfactual Quality Supervision Report "
        "(18-Run Development Validation Comparison)"
    ),
    include_interaction=True,
    contrasts=BALANCED_QUALITY_CONTRASTS,
    quality_cf_chroma=True,
    quality_cf_donor_sampling="color_balanced",
    include_prev_quality_cf_refs=True,
    prev_cf_suffix="prev_cf",
    figure_prefix="balanced_quality",
    study_short="Bal-CF",
    ref_short="Orig 224",
    study_plot_title="224 px Original vs Uniform Qual-CF vs Colour-Balanced Qual-CF",
    interaction_short="(S_Bal−S_Orig) − (C_Bal−C_Orig)",
)


@dataclass(frozen=True)
class HueFollowupSlot:
    slot_order: int
    arm_key: str
    seed: int

    def label(self, suffix: str = "hue") -> str:
        return f"{self.arm_key}_{suffix}@s{self.seed}"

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

_PROTECTED_ROOT_MODELS = (
    "models",
    "models/verification_224",
    "models/hue_followup_224",
    "models/resolution_384",
    "models/quality_224",
    "models/balanced_quality_224",
)
_PROTECTED_ROOT_RESULTS = (
    "results",
    "results/verification_224",
    "results/hue_followup_224",
    "results/resolution_384",
    "results/quality_224",
    "results/balanced_quality_224",
)
_PROTECTED_ZIPS = (
    "no-upload/seedra-224-review.zip",
    "no-upload/seedra-224-verification-review.zip",
    "no-upload/seedra-224-hue-followup-review.zip",
    "no-upload/seedra-384-resolution-review.zip",
    "no-upload/seedra-224-quality-review.zip",
    "no-upload/seedra-224-balanced-quality-review.zip",
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _study_roots(
    root: Path,
    study: PairedStudySpec,
    *,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    root = Path(root).resolve()
    m_root = (
        Path(models_base).resolve()
        if models_base is not None
        else confined(root, study.default_models_rel)
    )
    r_root = (
        Path(results_base).resolve()
        if results_base is not None
        else confined(root, study.default_results_rel)
    )
    z_path = (
        Path(zip_path).resolve() if zip_path is not None else confined(root, study.default_zip_rel)
    )
    forbidden_m = {
        confined(root, rel) for rel in _PROTECTED_ROOT_MODELS if rel != study.default_models_rel
    }
    forbidden_r = {
        confined(root, rel) for rel in _PROTECTED_ROOT_RESULTS if rel != study.default_results_rel
    }
    forbidden_z = {confined(root, rel) for rel in _PROTECTED_ZIPS if rel != study.default_zip_rel}
    if m_root in forbidden_m or r_root in forbidden_r:
        raise ValueError(
            f"{study.campaign_id} must write to isolated {study.default_results_rel} / "
            f"{study.default_models_rel} directories, not another campaign's paths"
        )
    if z_path in forbidden_z:
        raise ValueError(f"{study.campaign_id} refuses to overwrite protected ZIP: {z_path.name}")
    return m_root, r_root, z_path


def _hue_roots(
    root: Path,
    *,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    return _study_roots(
        root, HUE_STUDY_SPEC, models_base=models_base, results_base=results_base, zip_path=zip_path
    )


def validate_paired_study_policy(policy: TrainingPolicy, study: PairedStudySpec) -> None:
    """Enforce exact frozen Campaign 2 recipe with only the study's single experimental variable."""
    errs: list[str] = []
    if policy.size != study.size:
        errs.append(f"size must be {study.size}, got {policy.size}")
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
            f"{study.cli_flag} manages seeds {VERIFICATION_SEEDS} automatically; do not pass --seed"
        )
    if not (policy.class_weights and policy.cosine_cam and policy.mask_loss):
        errs.append(f"{study.cli_flag} requires class_weights, cosine_cam, and mask_loss enabled")
    default_aug = AugmentPolicy().to_dict()
    if policy.augment.to_dict() != default_aug:
        errs.append(f"{study.cli_flag} keeps all existing sampling/augmentation gates unchanged")
    if errs:
        raise ValueError(
            f"locked {study.cli_flag.lstrip('-')} recipe violation: " + "; ".join(errs)
        )


def validate_hue_policy(policy: TrainingPolicy) -> None:
    validate_paired_study_policy(policy, HUE_STUDY_SPEC)


def hue_augment_policy() -> AugmentPolicy:
    return HUE_STUDY_SPEC.augment_policy()


def _slot_policy(base_policy: TrainingPolicy, study: PairedStudySpec, seed: int) -> TrainingPolicy:
    return TrainingPolicy(
        augment=study.augment_policy(),
        class_weights=True,
        cosine_cam=True,
        mask_loss=True,
        epochs=DEFAULT_EPOCHS,
        patience=DEFAULT_PATIENCE,
        cam_epochs=DEFAULT_CAM_EPOCHS,
        backbone_lr=DEFAULT_BACKBONE_LR,
        head_lr=DEFAULT_HEAD_LR,
        size=study.size,
        seed=int(seed),
        workers=int(base_policy.workers),
        effective_batch=DEFAULT_EFFECTIVE_BATCH,
        batch_override=DEFAULT_BATCH,
        accum_override=DEFAULT_ACCUM,
    )


def _reference_paths(root: Path, arm_key: str, seed: int) -> tuple[Path, Path, str, str]:
    """Return original 224x224 reference paths (Campaign 2 s42 + Verification s43/44; NEVER hue)."""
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
    """Strictly read-only integrity check of one original unchanged 224x224 reference run."""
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
    aug_d = ident.get("training_policy", {}).get("augment", {})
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
    if aug_d.get("fg_hue_lab_deg") is not None:
        errors.append("reference run unexpectedly used experimental fg_hue_lab_deg")
    if aug_d.get("quality_cf_chroma"):
        errors.append("reference run unexpectedly used experimental quality_cf_chroma")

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
        "size": DEFAULT_SIZE,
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


def verify_quality_cf_reference_slot(
    root: Path,
    arm_key: str,
    seed: int,
    *,
    expected_val_ids: set[str] | None = None,
    verify_ckpt_hash: bool = True,
) -> dict[str, object]:
    """Strictly read-only integrity check of one previous uniform quality-CF 224x224 reference."""
    root = Path(root).resolve()
    res_dir = confined(root, f"results/quality_224/seed_{seed}/{arm_key}")
    hf_dir = confined(root, f"models/quality_224/seed_{seed}/{arm_key}")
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
            errors.append(f"missing quality-CF reference file: {req.relative_to(root)}")
    if errors:
        return {
            "ok": False,
            "ref_tier": "prev_quality_cf_224",
            "arm_key": arm_key,
            "seed": seed,
            "errors": errors,
        }

    state = json.loads((res_dir / "state.json").read_text())
    meta = json.loads((res_dir / "metadata.json").read_text())
    arts = json.loads((res_dir / "artifacts.json").read_text())
    val_doc = json.loads((res_dir / "val_metrics.json").read_text())
    ident = meta.get("identity", {})
    tr_d = ident.get("config", {}).get("training", {})
    dt_d = ident.get("config", {}).get("data", {})
    aug_d = ident.get("training_policy", {}).get("augment", {})
    pin = PINS["convnext_tiny"]

    if state.get("status") != "completed":
        errors.append(f"quality-CF reference not completed: {state.get('status')!r}")
    if ident.get("campaign") != QUALITY_224_CAMPAIGN_ID:
        errors.append(
            f"unexpected campaign {ident.get('campaign')!r} != {QUALITY_224_CAMPAIGN_ID!r}"
        )
    if ident.get("code_digest") != EXPECTED_QUALITY_CF_CODE_DIGEST:
        errors.append(
            f"unexpected code_digest {ident.get('code_digest')!r} != {EXPECTED_QUALITY_CF_CODE_DIGEST!r}"
        )
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("split_fingerprint mismatch")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append("native_cache mismatch")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or tr_d.get("seed") != seed:
        errors.append(f"size/seed mismatch: size={dt_d.get('size')} seed={tr_d.get('seed')}")
    if aug_d.get("fg_hue_lab_deg") is not None:
        errors.append("quality-CF reference unexpectedly used fg_hue_lab_deg")
    if not aug_d.get("quality_cf_chroma"):
        errors.append("quality-CF reference missing quality_cf_chroma=True")
    if aug_d.get("quality_cf_donor_sampling") not in (None, "uniform"):
        errors.append("quality-CF reference unexpectedly used non-uniform donor sampling")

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
        "ref_tier": "prev_quality_cf_224",
        "arm_key": arm_key,
        "seed": seed,
        "size": DEFAULT_SIZE,
        "mode": "reuse_prev_cf_reference",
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


def _verify_study_references(
    root: Path,
    study: PairedStudySpec,
    *,
    expected_val_ids: set[str] | None = None,
    verify_ckpt_hash: bool = True,
) -> list[dict[str, object]]:
    """Verify all read-only historical references for a study (6 orig, or 12 orig + prev CF)."""
    refs: list[dict[str, object]] = []
    for sd in VERIFICATION_SEEDS:
        for arm in HUE_FOLLOWUP_ARMS:
            r = verify_reference_slot(
                root, arm, sd, expected_val_ids=expected_val_ids, verify_ckpt_hash=verify_ckpt_hash
            )
            refs.append({"ref_tier": "orig_224", **r})
    if study.include_prev_quality_cf_refs:
        for sd in VERIFICATION_SEEDS:
            for arm in HUE_FOLLOWUP_ARMS:
                refs.append(
                    verify_quality_cf_reference_slot(
                        root,
                        arm,
                        sd,
                        expected_val_ids=expected_val_ids,
                        verify_ckpt_hash=verify_ckpt_hash,
                    )
                )
    return refs


def _check_study_slot_status(
    root: Path,
    slot: HueFollowupSlot,
    study: PairedStudySpec,
    base_policy: TrainingPolicy,
    *,
    s_models_root: Path,
    s_results_root: Path,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
) -> dict[str, object]:
    spec = get_model_spec(slot.arm_key)
    pol = _slot_policy(base_policy, study, slot.seed)
    m_base = s_models_root / f"seed_{slot.seed}"
    r_base = s_results_root / f"seed_{slot.seed}"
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
        root, cfg, spec, pol, manifest_sha, split_fp, index_fp, campaign_id=study.campaign_id
    )

    guard_error: str | None = None
    status = "not_started"
    best_epoch = None
    epochs_done = 0

    if meta_p.is_file():
        saved_meta = json.loads(meta_p.read_text())
        saved_ident = saved_meta.get("identity", {})
        saved_seed = saved_ident.get("config", {}).get("training", {}).get("seed")
        saved_size = saved_ident.get("config", {}).get("data", {}).get("size")
        if saved_seed != slot.seed:
            guard_error = f"mismatched seed in {res_dir}: found {saved_seed}, expected {slot.seed}"
        elif saved_size != study.size:
            guard_error = (
                f"mismatched resolution in {res_dir}: found {saved_size}px, expected {study.size}px"
            )
        elif saved_ident.get("campaign") != study.campaign_id:
            guard_error = f"stale campaign in {res_dir}: found {saved_ident.get('campaign')!r}"
        elif saved_ident != expected_ident:
            guard_error = f"incompatible identity in {res_dir} (code, split, policy, resolution, or pin changed)"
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
                    guard_error = f"completed slot {slot.label(study.study_suffix)} best.pt missing or digest mismatch"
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
                f"stale orphan files in uninitialized slot {slot.label(study.study_suffix)}: "
                f"{sorted(orphans)}"
            )

    return {
        **slot.to_dict(),
        "size": study.size,
        "label": slot.label(study.study_suffix),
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


def estimate_paired_study_runtime(
    root: Path,
    study: PairedStudySpec,
    *,
    measured_sec_per_epoch: dict[str, float] | None = None,
) -> dict[str, object]:
    """Estimate wall-clock runtime for the 6 fits from measured reference logs or 384 throughput."""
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

    s_ref = _arm_stats("seedra", 72.96, 23.3)
    b_ref = _arm_stats("convnext_tiny", 54.93, 29.0)
    # Empirically measured end-to-end 384/224 epoch scaling on RTX 5070 Ti (workers=8, BF16,
    # native-PNG decode + CPU aug): ~1.10-1.13x (81.5-82.2 s/ep SEEDRA, 59.7-60.9 s/ep ConvNeXt).
    # Paired quality-CF runs ~35% extra forward/backward images per epoch (~1.15x fallback until smoke).
    area_scale = (study.size / 224.0) ** 2
    if study.size != 224:
        default_scale = min(area_scale, 1.12)
    elif study.quality_cf_chroma:
        default_scale = 1.15
    else:
        default_scale = 1.0
    s_spe = (
        float(measured_sec_per_epoch["seedra"])
        if measured_sec_per_epoch and "seedra" in measured_sec_per_epoch
        else round(s_ref["mean_sec_per_epoch"] * default_scale, 2)
    )
    b_spe = (
        float(measured_sec_per_epoch["convnext_tiny"])
        if measured_sec_per_epoch and "convnext_tiny" in measured_sec_per_epoch
        else round(b_ref["mean_sec_per_epoch"] * default_scale, 2)
    )
    eval_diag_per_fit = 150.0 if study.size == 224 else 300.0

    low_s = 3 * (16 * s_spe + 15 * b_spe) + 6 * (0.8 * eval_diag_per_fit)
    mid_s = (
        3 * (s_ref["mean_epochs_observed"] * s_spe + b_ref["mean_epochs_observed"] * b_spe)
        + 6 * eval_diag_per_fit
    )
    high_s = 3 * (42 * s_spe + 45 * b_spe) + 6 * (1.3 * eval_diag_per_fit)
    return {
        "basis": (
            "measured_end_to_end_smoke_throughput"
            if measured_sec_per_epoch
            else "measured_224_reference_logs_scaled"
        ),
        "projected_sec_per_epoch": {"seedra": round(s_spe, 2), "convnext_tiny": round(b_spe, 2)},
        "measured_reference_3seed": {"seedra": s_ref, "convnext_tiny": b_ref},
        "new_fits_count": len(HUE_FIT_SLOTS),
        "estimated_total_hours_central": round(mid_s / 3600.0, 2),
        "estimated_total_hours_range": [round(low_s / 3600.0, 2), round(high_s / 3600.0, 2)],
        "estimated_total_minutes_central": round(mid_s / 60.0, 1),
        "estimated_total_minutes_range": [round(low_s / 60.0, 1), round(high_s / 60.0, 1)],
    }


def estimate_hue_followup_runtime(root: Path) -> dict[str, object]:
    return estimate_paired_study_runtime(root, HUE_STUDY_SPEC)


def _check_active_writers(root: Path, study: PairedStudySpec) -> None:
    locks = [
        "results/.training.lock",
        "results/verification_224/.verification.lock",
        "results/hue_followup_224/.hue_followup.lock",
        "results/resolution_384/.resolution_384.lock",
        "results/quality_224/.quality_224.lock",
        "results/balanced_quality_224/.balanced_quality_224.lock",
    ]
    own_rel = f"{study.default_results_rel}/{study.lock_name}"
    for rel in locks:
        if rel == own_rel:
            continue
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


def _failure_strata_masks(
    root: Path,
    sids_ref: list[str],
    y_arr: np.ndarray,
    groups: dict[str, str],
    dev_waves: dict[str, str],
) -> dict[str, np.ndarray]:
    """Identify the six pre-specified secondary diagnostic strata from native foreground metadata."""
    rdir = record_dir(root, "native_union_v1")
    a_gt_20 = np.zeros(len(sids_ref), dtype=bool)
    for i, sid in enumerate(sids_ref):
        rec = json.loads((rdir / f"{sid}.json").read_text())
        if bool(rec["color_valid"][0]) and not bool(rec["reason"]):
            a_gt_20[i] = (float(rec["color_abs"][1]) * 128.0) > 20.0
    g_arr = np.asarray([groups[s] for s in sids_ref])
    w_arr = np.asarray([dev_waves.get(s, "unknown") for s in sids_ref])
    c2_red = (y_arr == 2) & a_gt_20
    c3_red = (y_arr == 3) & a_gt_20
    return {
        "c2_red_a_gt_20": c2_red,
        "c2_nonred_a_le_20": (y_arr == 2) & (~a_gt_20),
        "c3_red_a_gt_20": c3_red,
        "remaining_non_red_usta": ~(c2_red | c3_red),
        "c5_early_wave": (y_arr == 5) & (w_arr == "early"),
        "bg13_c2_n093": g_arr == "bg13_c2_n093",
        "bg16_c1_n051": g_arr == "bg16_c1_n051",
        "bg11_c4_n104": g_arr == "bg11_c4_n104",
    }


def _extract_quality_cf_summary(
    res_dir: Path | None,
    ref_res_dir: Path | None = None,
    best_epoch: int | None = None,
) -> dict[str, object] | None:
    """Aggregate per-epoch quality-CF telemetry and overhead vs matched original 224 reference."""
    if res_dir is None:
        return None
    hp = res_dir / "history.json"
    if not hp.is_file():
        return None
    hist = json.loads(hp.read_text())
    cf_rows = [
        (int(h["epoch"]), h["train"]["quality_cf_telemetry"], float(h.get("seconds", 0.0)))
        for h in hist
        if h.get("train", {}).get("quality_cf_telemetry")
    ]
    if not cf_rows:
        return None

    tot_samples = sum(int(t["total_samples"]) for _, t, _ in cf_rows)
    tot_applied = sum(int(t["eligible_applied"]) for _, t, _ in cf_rows)
    tot_skipped = sum(int(t["skipped_total"]) for _, t, _ in cf_rows)
    skip_totals: dict[str, int] = {}
    donor_q_totals = {"good": 0, "bad": 0}
    donor_bucket_totals: dict[str, int] = {}
    donor_mode_totals: dict[str, int] = {}
    fallback_stratum_totals: dict[str, int] = {}
    donor_strata: dict[str, dict[str, int]] = {}
    tot_same_q = 0
    tot_opp_q = 0
    tot_gamut_samples = 0
    tot_cf_fwd_s = 0.0
    tot_ep_s = 0.0
    gamut_means, gamut_maxes, da_means, db_means = [], [], [], []
    orig_all_means, orig_paired_means, cf_paired_means = [], [], []
    sampling_policy = str(cf_rows[0][1].get("donor_sampling_policy", "uniform"))

    for _, t, sec in cf_rows:
        tot_ep_s += sec
        tot_cf_fwd_s += float(t.get("cf_forward_seconds", 0.0))
        for k, v in (t.get("skipped_by_reason") or {}).items():
            skip_totals[k] = skip_totals.get(k, 0) + int(v)
        for k, v in (t.get("donor_bucket_counts") or {}).items():
            donor_bucket_totals[k] = donor_bucket_totals.get(k, 0) + int(v)
        for k, v in (t.get("donor_sampling_mode_counts") or {}).items():
            donor_mode_totals[k] = donor_mode_totals.get(k, 0) + int(v)
        for k, v in (t.get("fallback_by_stratum") or {}).items():
            fallback_stratum_totals[k] = fallback_stratum_totals.get(k, 0) + int(v)
        dq = t.get("donor_quality_counts") or {}
        donor_q_totals["good"] += int(dq.get("good", 0))
        donor_q_totals["bad"] += int(dq.get("bad", 0))
        for st_k, st_v in (t.get("donor_by_stratum") or {}).items():
            dst = donor_strata.setdefault(st_k, {"good": 0, "bad": 0})
            dst["good"] += int(st_v.get("good", 0))
            dst["bad"] += int(st_v.get("bad", 0))
        tot_same_q += int(t.get("donor_same_quality_count", 0))
        tot_opp_q += int(t.get("donor_opposite_quality_count", 0))
        tot_gamut_samples += int(t.get("gamut_compressed_samples", 0))
        gamut_means.append(float(t.get("gamut_compressed_fg_frac_mean", 0.0)))
        gamut_maxes.append(float(t.get("gamut_compressed_fg_frac_max", 0.0)))
        da_means.append(float(t.get("delta_a_abs_mean", 0.0)))
        db_means.append(float(t.get("delta_b_abs_mean", 0.0)))
        if t.get("orig_quality_ce_all_mean") is not None:
            orig_all_means.append(float(t["orig_quality_ce_all_mean"]))
        if t.get("orig_quality_ce_paired_mean") is not None:
            orig_paired_means.append(float(t["orig_quality_ce_paired_mean"]))
        if t.get("cf_quality_ce_paired_mean") is not None:
            cf_paired_means.append(float(t["cf_quality_ce_paired_mean"]))

    ep1_t = cf_rows[0][1]
    end_t = cf_rows[-1][1]
    best_t = next((t for ep, t, _ in cf_rows if best_epoch is not None and ep == best_epoch), None)

    ref_spe = None
    if ref_res_dir is not None and (ref_res_dir / "history.json").is_file():
        rhist = json.loads((ref_res_dir / "history.json").read_text())
        if rhist:
            ref_spe = sum(float(h.get("seconds", 0.0)) for h in rhist) / len(rhist)
    mean_spe = tot_ep_s / len(cf_rows)
    overhead_pct = (
        round(100.0 * (mean_spe - ref_spe) / ref_spe, 2)
        if (ref_spe is not None and ref_spe > 0)
        else None
    )

    n_app = max(1, tot_applied)
    return {
        "epochs_logged": len(cf_rows),
        "donor_sampling_policy": sampling_policy,
        "total_samples": tot_samples,
        "eligible_applied_total": tot_applied,
        "eligible_rate": round(tot_applied / max(1, tot_samples), 6),
        "skipped_total": tot_skipped,
        "skipped_by_reason": dict(sorted(skip_totals.items())),
        "donor_sampling_mode_counts": dict(sorted(donor_mode_totals.items())),
        "donor_bucket_counts": dict(sorted(donor_bucket_totals.items())),
        "fallback_by_stratum": dict(sorted(fallback_stratum_totals.items())),
        "donor_quality_counts": donor_q_totals,
        "donor_good_fraction": round(donor_q_totals["good"] / n_app, 6),
        "donor_same_quality_count": tot_same_q,
        "donor_opposite_quality_count": tot_opp_q,
        "donor_same_quality_fraction": round(tot_same_q / n_app, 6),
        "donor_by_stratum": dict(sorted(donor_strata.items())),
        "gamut_compressed_sample_fraction": round(tot_gamut_samples / n_app, 6),
        "gamut_compressed_fg_frac_mean": round(float(np.mean(gamut_means)), 6),
        "gamut_compressed_fg_frac_max": round(float(np.max(gamut_maxes)), 6),
        "delta_a_abs_mean": round(float(np.mean(da_means)), 4),
        "delta_b_abs_mean": round(float(np.mean(db_means)), 4),
        "orig_quality_ce_all_mean": round(float(np.mean(orig_all_means)), 6)
        if orig_all_means
        else None,
        "orig_quality_ce_paired_mean": round(float(np.mean(orig_paired_means)), 6)
        if orig_paired_means
        else None,
        "cf_quality_ce_paired_mean": round(float(np.mean(cf_paired_means)), 6)
        if cf_paired_means
        else None,
        "epoch1_orig_vs_cf_quality_ce": [
            ep1_t.get("orig_quality_ce_paired_mean"),
            ep1_t.get("cf_quality_ce_paired_mean"),
        ],
        "best_epoch_orig_vs_cf_quality_ce": (
            [best_t.get("orig_quality_ce_paired_mean"), best_t.get("cf_quality_ce_paired_mean")]
            if best_t
            else None
        ),
        "final_epoch_orig_vs_cf_quality_ce": [
            end_t.get("orig_quality_ce_paired_mean"),
            end_t.get("cf_quality_ce_paired_mean"),
        ],
        "cf_forward_seconds_total": round(tot_cf_fwd_s, 2),
        "cf_forward_seconds_per_epoch": round(tot_cf_fwd_s / len(cf_rows), 2),
        "mean_sec_per_epoch": round(mean_spe, 2),
        "ref_mean_sec_per_epoch": round(ref_spe, 2) if ref_spe is not None else None,
        "epoch_time_overhead_pct_vs_ref": overhead_pct,
    }


def _extract_run_compute(res_dir: Path, arm_key: str) -> dict[str, object]:
    hp = res_dir / "history.json"
    out: dict[str, object] = {
        "epochs_completed": None,
        "train_seconds": None,
        "peak_alloc_vram_gib": None,
        "peak_reserved_vram_gib": None,
        "mean_train_samples_per_sec": None,
        "total_params": 28_923_603 if arm_key == "seedra" else 27_824_742,
        "trainable_params": 28_923_603 if arm_key == "seedra" else 27_824_742,
    }
    if not hp.is_file():
        return out
    hist = json.loads(hp.read_text())
    if not hist:
        return out
    out["epochs_completed"] = len(hist)
    out["train_seconds"] = round(sum(float(h.get("seconds", 0.0)) for h in hist), 1)
    allocs = [h["train"].get("peak_cuda_bytes") for h in hist if h["train"].get("peak_cuda_bytes")]
    resvs = [
        h["train"].get("peak_cuda_reserved_bytes")
        for h in hist
        if h["train"].get("peak_cuda_reserved_bytes")
    ]
    sps = [
        float(h["train"]["samples_per_second"])
        for h in hist
        if h["train"].get("samples_per_second") is not None
    ]
    if allocs:
        out["peak_alloc_vram_gib"] = round(max(allocs) / 2**30, 3)
    if resvs:
        out["peak_reserved_vram_gib"] = round(max(resvs) / 2**30, 3)
    if sps:
        out["mean_train_samples_per_sec"] = round(float(np.mean(sps)), 2)
    return out


def build_paired_study_report_and_zip(
    root: Path,
    study: PairedStudySpec,
    *,
    evals_by_tag: dict[tuple[str, int], dict[str, object]],
    prov_by_tag: dict[tuple[str, int], dict[str, object]],
    preflight_info: dict[str, object],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    test_ids: set[str],
    s_results_root: Path,
    out_zip: Path,
    donor_exposure_audit: dict[str, object] | None = None,
) -> dict[str, object]:
    """Generate consolidated REPORT.md, summary.{json,csv}, grayscale figures, and review ZIP."""
    root = Path(root).resolve()
    s_results_root.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if not evals_by_tag:
        return {}

    if study.include_prev_quality_cf_refs:
        arm_tags: tuple[str, ...] = (
            study.arm_tag_ref("seedra"),
            study.arm_tag_ref("convnext_tiny"),
            study.arm_tag_prev_cf("seedra"),
            study.arm_tag_prev_cf("convnext_tiny"),
            study.arm_tag_study("seedra"),
            study.arm_tag_study("convnext_tiny"),
        )
    else:
        arm_tags = (
            study.arm_tag_ref("seedra"),
            study.arm_tag_ref("convnext_tiny"),
            study.arm_tag_study("seedra"),
            study.arm_tag_study("convnext_tiny"),
        )
    ordered_keys = [(a, s) for a in arm_tags for s in VERIFICATION_SEEDS if (a, s) in evals_by_tag]
    ref_recs = sorted(evals_by_tag[ordered_keys[0]]["records"], key=lambda x: str(x["sample_id"]))
    sids_ref = [str(x["sample_id"]) for x in ref_recs]
    y_arr = np.asarray([int(x["truth"]) for x in ref_recs], dtype=int)
    g_list = [str(groups[s]) for s in sids_ref]
    oh = np.eye(8, dtype=np.float64)[y_arr]
    idx_ar = np.arange(len(y_arr))
    n_defective = max(1, int(np.sum((y_arr & 1) == 1)))
    n_good = max(1, int(np.sum((y_arr & 1) == 0)))
    strata_masks = _failure_strata_masks(root, sids_ref, y_arr, groups, dev_waves)

    arrays_by_arm: dict[str, dict[int, dict[str, np.ndarray]]] = {a: {} for a in arm_tags}
    eq_by_arm: dict[str, dict[int, dict[str, object]]] = {a: {} for a in arm_tags}
    strata_by_arm_seed: dict[str, dict[str, list[dict[str, float]]]] = {
        sk: {a: [] for a in arm_tags} for sk in strata_masks
    }
    per_run_details: dict[str, dict[str, object]] = {}
    run_rows: list[dict[str, object]] = []

    for arm_tag, sd in ordered_keys:
        ev = evals_by_tag[(arm_tag, sd)]
        prov = prov_by_tag.get((arm_tag, sd), {})
        res_dir_abs = Path(prov["results_dir_abs"]) if prov.get("results_dir_abs") else None
        arm_base = "seedra" if arm_tag.startswith("seedra") else "convnext_tiny"
        comp = _extract_run_compute(res_dir_abs, arm_base) if res_dir_abs else {}

        recs = sorted(ev["records"], key=lambda x: str(x["sample_id"]))
        if [str(x["sample_id"]) for x in recs] != sids_ref:
            raise ValueError(f"sample_id mismatch in {arm_tag}@s{sd}")
        p_arr = np.asarray([int(x["prediction"]) for x in recs], dtype=int)
        prob_arr = np.asarray([x["probability"] for x in recs], dtype=np.float64)
        p_lic_arr = np.asarray(
            [float(x["heads"]["license_status"][1]) for x in recs], dtype=np.float64
        )
        p_crp_arr = np.asarray([float(x["heads"]["crop_type"][1]) for x in recs], dtype=np.float64)
        p_bad_arr = np.asarray([float(x["heads"]["quality"][1]) for x in recs], dtype=np.float64)
        y_lic = (y_arr >> 2) & 1
        y_crp = (y_arr >> 1) & 1
        y_qual = y_arr & 1
        lic_auc = float(roc_auc_score(y_lic, p_lic_arr)) if len(np.unique(y_lic)) == 2 else None
        crp_auc = float(roc_auc_score(y_crp, p_crp_arr)) if len(np.unique(y_crp)) == 2 else None
        qual_auc = float(roc_auc_score(y_qual, p_bad_arr)) if len(np.unique(y_qual)) == 2 else None
        nll_vec = -np.log(np.clip(prob_arr[idx_ar, y_arr], 1e-15, 1.0))
        br_vec = np.sum((oh - prob_arr) ** 2, axis=1)
        arrays_by_arm[arm_tag][sd] = {"preds": p_arr, "nll": nll_vec, "brier": br_vec}
        eq_m = compute_equal_group_weighted_metrics(y_arr, p_arr, g_list)
        eq_by_arm[arm_tag][sd] = eq_m

        # Secondary failure strata metrics (never excluded from primary 757)
        for sk, smask in strata_masks.items():
            n_s = int(smask.sum())
            if n_s == 0:
                continue
            ys, ps = y_arr[smask], p_arr[smask]
            cor_s = int(np.sum(ys == ps))
            crp_e = int(np.sum(((ys >> 1) & 1) != ((ps >> 1) & 1)))
            strata_by_arm_seed[sk][arm_tag].append(
                {
                    "seed": float(sd),
                    "n": float(n_s),
                    "correct": float(cor_s),
                    "accuracy": float(cor_s / n_s),
                    "crop_errors": float(crp_e),
                    "mean_p_bad": float(p_bad_arr[smask].mean()),
                }
            )

        bg_doc = (
            json.loads((res_dir_abs / "bg_swap_diagnostic.json").read_text())
            if res_dir_abs and (res_dir_abs / "bg_swap_diagnostic.json").is_file()
            else None
        )
        ph_doc = (
            json.loads((res_dir_abs / "photometric_diagnostic.json").read_text())
            if res_dir_abs and (res_dir_abs / "photometric_diagnostic.json").is_file()
            else None
        )

        j = ev["metrics"]["joint"]
        cal = j["calibration"]
        att = ev["metrics"]["attributes"]
        qe = ev["quality_errors"]
        fg_n = int(qe["false_good_bad_as_good"])
        fb_n = int(qe["false_bad_good_as_bad"])
        fg_rate = fg_n / n_defective
        fb_rate = fb_n / n_good
        qual_sens = 1.0 - fg_rate
        qual_spec = 1.0 - fb_rate
        ma = ev.get("mask_agreement") or {}
        sg = ev.get("seedra_gate_summary")
        red_s = strata_by_arm_seed["c2_red_a_gt_20"][arm_tag][-1]
        nonred_s = strata_by_arm_seed["c2_nonred_a_le_20"][arm_tag][-1]
        c3_red_s = strata_by_arm_seed["c3_red_a_gt_20"][arm_tag][-1]
        rem_s = strata_by_arm_seed["remaining_non_red_usta"][arm_tag][-1]

        ref_res_abs = None
        if study.quality_cf_chroma and arm_tag in (
            study.arm_tag_study(arm_base),
            study.arm_tag_prev_cf(arm_base),
        ):
            rp_ref = prov_by_tag.get((study.arm_tag_ref(arm_base), sd), {})
            if rp_ref.get("results_dir_abs"):
                ref_res_abs = Path(rp_ref["results_dir_abs"])
        qcf_summary = (
            _extract_quality_cf_summary(res_dir_abs, ref_res_abs, best_epoch=int(ev["best_epoch"]))
            if study.quality_cf_chroma
            else None
        )

        per_run_details[f"{arm_tag}@s{sd}"] = {
            "per_class": j["per_class"],
            "confusion": j["confusion"],
            "mask_agreement": ma,
            "seedra_gate_summary": sg,
            "quality_cf_summary": qcf_summary,
            "bg_swap_schema": bg_doc.get("schema") if bg_doc else None,
            "bg_swap_behavioral": bg_doc.get("behavioral") if bg_doc else None,
            "bg_swap_cam": bg_doc.get("cam_attribution") if bg_doc else None,
            "photometric_summary": (
                {
                    "identity_acc": ph_doc["conditions"]["identity"]["accuracy"],
                    "mean_perturbed_acc": ph_doc["mean_perturbed_accuracy"],
                    "mean_perturbed_flip": ph_doc["mean_perturbed_flip_rate"],
                    "grayscale_acc": ph_doc["conditions"]["grayscale"]["accuracy"],
                    "grayscale_flip": ph_doc["conditions"]["grayscale"]["flip_rate"],
                    "sat_070_acc": ph_doc["conditions"]["sat_070"]["accuracy"],
                    "sat_070_flip": ph_doc["conditions"]["sat_070"]["flip_rate"],
                    "equalized_fg_acc": ph_doc["conditions"]["equalized_fg_means"]["accuracy"],
                    "ev_p070_acc": ph_doc["conditions"]["ev_p070"]["accuracy"],
                }
                if ph_doc
                else None
            ),
        }

        run_rows.append(
            {
                "arm_tag": arm_tag,
                "seed": sd,
                "size": int(ev.get("image_size", DEFAULT_SIZE)),
                "mode": prov.get("mode", "fit"),
                "best_epoch": int(ev["best_epoch"]),
                "epochs_completed": comp.get("epochs_completed"),
                "macro_f1": round(float(j["macro_f1_all"]), 6),
                "accuracy": round(float(j["accuracy"]), 6),
                "balanced_accuracy": round(float(j["balanced_accuracy"]), 6),
                "license_acc": round(float(att["license_status"]["from_joint"]["accuracy"]), 6),
                "crop_acc": round(float(att["crop_type"]["from_joint"]["accuracy"]), 6),
                "quality_acc": round(float(att["quality"]["from_joint"]["accuracy"]), 6),
                "license_auc": round(lic_auc, 6) if lic_auc is not None else None,
                "crop_auc": round(crp_auc, 6) if crp_auc is not None else None,
                "quality_auc": round(qual_auc, 6) if qual_auc is not None else None,
                "quality_sensitivity": round(qual_sens, 6),
                "quality_specificity": round(qual_spec, 6),
                "false_good": fg_n,
                "false_good_rate": round(fg_rate, 6),
                "false_bad": fb_n,
                "false_bad_rate": round(fb_rate, 6),
                "nll": round(float(cal["nll"]), 6),
                "brier": round(float(cal["brier"]), 6),
                "ece": round(float(cal["ece"]), 6),
                "aurc": round(float(cal["aurc"]), 6),
                "errors": int(ev["samples"] - ev["correct"]),
                "equal_group_macro_f1": round(float(eq_m["equal_group_macro_f1"]), 6),
                "equal_group_accuracy": round(float(eq_m["equal_group_accuracy"]), 6),
                "mask_iou": round(float(ma["mean_iou"]), 6)
                if ma.get("mean_iou") is not None
                else "",
                "mask_entropy": round(float(ma["mean_entropy"]), 6)
                if ma.get("mean_entropy") is not None
                else "",
                "bg13_red_correct_of_48": int(red_s["correct"]),
                "bg13_red_p_bad": round(float(red_s["mean_p_bad"]), 6),
                "c2_nonred_correct_of_49": int(nonred_s["correct"]),
                "c3_red_correct_of_81": int(c3_red_s["correct"]),
                "remaining_non_red_usta_acc": round(float(rem_s["accuracy"]), 6),
                "train_seconds": comp.get("train_seconds"),
                "peak_alloc_vram_gib": comp.get("peak_alloc_vram_gib"),
                "peak_reserved_vram_gib": comp.get("peak_reserved_vram_gib"),
                "mean_train_samples_per_sec": comp.get("mean_train_samples_per_sec"),
                "total_params": comp.get("total_params"),
            }
        )

    arm_agg: dict[str, dict[str, object]] = {}
    for arm_tag in arm_tags:
        rows_a = [r for r in run_rows if r["arm_tag"] == arm_tag]
        if not rows_a:
            continue

        def _agg(field: str, _rows: list[dict[str, object]] = rows_a) -> dict[str, float | None]:
            vals = [float(r[field]) for r in _rows if r.get(field) not in (None, "")]
            if not vals:
                return {"mean": None, "sd": None}
            return {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(_sample_sd(vals)), 6) if len(vals) >= 2 else None,
            }

        arm_agg[arm_tag] = {
            "n_seeds": len(rows_a),
            **{
                f: _agg(f)
                for f in (
                    "macro_f1",
                    "accuracy",
                    "balanced_accuracy",
                    "license_acc",
                    "crop_acc",
                    "quality_acc",
                    "license_auc",
                    "crop_auc",
                    "quality_auc",
                    "quality_sensitivity",
                    "quality_specificity",
                    "false_good",
                    "false_good_rate",
                    "false_bad",
                    "false_bad_rate",
                    "nll",
                    "brier",
                    "ece",
                    "aurc",
                    "errors",
                    "equal_group_macro_f1",
                    "equal_group_accuracy",
                    "bg13_red_correct_of_48",
                    "c2_nonred_correct_of_49",
                    "c3_red_correct_of_81",
                    "remaining_non_red_usta_acc",
                    "train_seconds",
                    "peak_alloc_vram_gib",
                    "peak_reserved_vram_gib",
                    "mean_train_samples_per_sec",
                )
            },
        }

    # Summarize secondary diagnostic strata across seeds
    failure_strata_summary: dict[str, dict[str, dict[str, object]]] = {}
    for sk, by_a in strata_by_arm_seed.items():
        failure_strata_summary[sk] = {}
        for arm_tag, slist in by_a.items():
            if not slist:
                continue
            cors = [x["correct"] for x in slist]
            accs = [x["accuracy"] for x in slist]
            crps = [x["crop_errors"] for x in slist]
            failure_strata_summary[sk][arm_tag] = {
                "n": int(slist[0]["n"]),
                "correct_mean": round(float(np.mean(cors)), 3),
                "correct_sd": round(float(_sample_sd(cors)), 3) if len(cors) >= 2 else None,
                "accuracy_mean": round(float(np.mean(accs)), 6),
                "accuracy_sd": round(float(_sample_sd(accs)), 6) if len(accs) >= 2 else None,
                "crop_errors_mean": round(float(np.mean(crps)), 3),
                "per_seed_correct": {str(int(x["seed"])): int(x["correct"]) for x in slist},
            }

    # Coupled 10,000-draw paired contrasts + newly corrected / introduced / persistent errors
    contrasts: dict[str, dict[str, object]] = {}
    for cname, right_a, left_a, label in study.contrasts:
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
        # Error transition accounting per seed (newly corrected, newly introduced, persistent)
        transitions: dict[str, dict[str, int]] = {}
        for s in shared:
            ok_r = r_sd[s]["preds"] == y_arr
            ok_l = l_sd[s]["preds"] == y_arr
            transitions[str(s)] = {
                "both_correct": int(np.sum(ok_r & ok_l)),
                "newly_corrected": int(np.sum(ok_r & (~ok_l))),
                "newly_introduced": int(np.sum((~ok_r) & ok_l)),
                "persistent_errors": int(np.sum((~ok_r) & (~ok_l))),
            }
        contrasts[cname] = {
            "label": label,
            "right": right_a,
            "left": left_a,
            "equal_group_macro_f1_delta_mean": float(np.mean(eq_f1_ds)),
            "equal_group_macro_f1_delta_seed_sd": _sample_sd(eq_f1_ds),
            "error_transitions_per_seed": transitions,
            "error_transitions_mean": {
                k: round(float(np.mean([transitions[str(s)][k] for s in shared])), 2)
                for k in (
                    "both_correct",
                    "newly_corrected",
                    "newly_introduced",
                    "persistent_errors",
                )
            },
            **boot,
        }

    # Architecture-by-intervention interaction(s):
    #   primary: (SEEDRA_study - SEEDRA_ref) - (ConvNeXt_study - ConvNeXt_ref)
    #   secondary (for 18-run studies): (SEEDRA_study - SEEDRA_prev_cf) - (ConvNeXt_study - ConvNeXt_prev_cf)
    def _compute_interaction(ref_fn) -> dict[str, object] | None:
        s_hi = arrays_by_arm.get(study.arm_tag_study("seedra"), {})
        s_lo = arrays_by_arm.get(ref_fn("seedra"), {})
        c_hi = arrays_by_arm.get(study.arm_tag_study("convnext_tiny"), {})
        c_lo = arrays_by_arm.get(ref_fn("convnext_tiny"), {})
        shared_int = sorted(set(s_hi) & set(s_lo) & set(c_hi) & set(c_lo))
        if not shared_int:
            return None
        doc = coupled_interaction_group_bootstrap(
            y_arr,
            g_list,
            s_hi,
            s_lo,
            c_hi,
            c_lo,
            reps=VERIFICATION_BOOTSTRAP_REPS,
            bootstrap_seed=VERIFICATION_BOOTSTRAP_SEED,
        )
        eq_int = [
            float(
                (
                    eq_by_arm[study.arm_tag_study("seedra")][s]["equal_group_macro_f1"]
                    - eq_by_arm[ref_fn("seedra")][s]["equal_group_macro_f1"]
                )
                - (
                    eq_by_arm[study.arm_tag_study("convnext_tiny")][s]["equal_group_macro_f1"]
                    - eq_by_arm[ref_fn("convnext_tiny")][s]["equal_group_macro_f1"]
                )
            )
            for s in shared_int
        ]
        doc["equal_group_macro_f1_interaction_mean"] = float(np.mean(eq_int))
        doc["equal_group_macro_f1_interaction_seed_sd"] = _sample_sd(eq_int)
        return doc

    interaction_doc = _compute_interaction(study.arm_tag_ref) if study.include_interaction else None
    interaction_vs_prev_cf_doc = (
        _compute_interaction(study.arm_tag_prev_cf)
        if (study.include_interaction and study.include_prev_quality_cf_refs)
        else None
    )

    # 32-group LOGO sensitivity across the 4 contrasts
    group_indices: dict[str, list[int]] = {}
    for i, g in enumerate(g_list):
        group_indices.setdefault(g, []).append(i)
    ordered_groups = sorted(group_indices, key=lambda g: (-len(group_indices[g]), g))
    logo_by_contrast: dict[str, dict[str, object]] = {}
    for cname, right_a, left_a, _ in study.contrasts:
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
    with runs.atomic(s_results_root / "summary.csv") as tmp:
        tmp.write_text(csv_buf.getvalue(), encoding="utf-8")

    quality_cf_summary_by_run = (
        {
            rk: det["quality_cf_summary"]
            for rk, det in per_run_details.items()
            if det.get("quality_cf_summary")
        }
        if study.quality_cf_chroma
        else None
    )
    methodological_disclosure = (
        "This training-only counterfactual foreground chroma transfer intervention was motivated "
        "by previous development-validation error analysis (systematic misclassification of red-coated "
        "good licensed Usta validation specimens across prior 224 px and 384 px runs; and seed-to-seed "
        "instability under uniform donor sampling). Treat this as an exploratory, validation-informed "
        "study. The complete 757-image development validation cohort remains the primary evaluation "
        "target with full-cohort macro-F1 checkpoint selection; the red-seed subgroup and aspirational "
        "accuracy targets (92–94% / >=94%) were never used for checkpoint selection, filtering, "
        "sample-specific treatment, or hyperparameter tuning."
        if study.quality_cf_chroma
        else None
    )

    summary_doc = {
        "schema": 2,
        "campaign": study.campaign_id,
        "cohort": "development_validation_only",
        "primary_metric": "image_weighted_joint_macro_f1",
        "study_resolution": study.size,
        "reference_resolution": DEFAULT_SIZE,
        "quality_cf_chroma": bool(study.quality_cf_chroma),
        "quality_cf_donor_sampling": study.quality_cf_donor_sampling,
        "methodological_disclosure": methodological_disclosure,
        "cam_dilation_px": {
            "reference_224": scale_dilation_px(DEFAULT_SIZE, 4),
            "study": scale_dilation_px(study.size, 4),
        },
        "augment_policy": study.augment_policy().to_dict(),
        "generated_utc": _utc(),
        "code_digest": code_digest(root),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": preflight_info["split_fingerprint"],
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "training_seeds": list(VERIFICATION_SEEDS),
        "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
        "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
        "runs": run_rows,
        "arm_aggregates": arm_agg,
        "paired_contrasts": contrasts,
        "interaction": interaction_doc,
        "interaction_vs_prev_cf": interaction_vs_prev_cf_doc,
        "logo_sensitivity": logo_by_contrast,
        "failure_strata_summary": failure_strata_summary,
        "quality_cf_summary": quality_cf_summary_by_run,
        "donor_exposure_audit": donor_exposure_audit,
        "per_run_details": per_run_details,
    }
    runs.put_json(s_results_root / "summary.json", summary_doc)

    # Grayscale publication figures for paired comparison studies with interaction
    fig_dir = s_results_root / "figures"
    fig_arm_series = (
        [
            (study.arm_tag_ref("seedra"), "SEEDRA\nOrig 224"),
            (study.arm_tag_prev_cf("seedra"), "SEEDRA\nPrev-CF"),
            (study.arm_tag_study("seedra"), f"SEEDRA\n{study.study_short}"),
            (study.arm_tag_ref("convnext_tiny"), "ConvNeXt\nOrig 224"),
            (study.arm_tag_prev_cf("convnext_tiny"), "ConvNeXt\nPrev-CF"),
            (study.arm_tag_study("convnext_tiny"), f"ConvNeXt\n{study.study_short}"),
        ]
        if study.include_prev_quality_cf_refs
        else None
    )
    fig_extra_int = (
        [("Interaction (S_Bal−S_Prev)−(C_Bal−C_Prev)", interaction_vs_prev_cf_doc)]
        if interaction_vs_prev_cf_doc
        else None
    )
    fig_strata = (
        [
            ("c2_red_a_gt_20", "Red Good\nUsta (48)"),
            ("c3_red_a_gt_20", "Red Bad\nUsta (81)"),
            ("c2_nonred_a_le_20", "Non-Red\nUsta (49)"),
            ("remaining_non_red_usta", "Remaining\n(n=628)"),
            ("c5_early_wave", "Early c5\n(n=26)"),
            ("bg13_c2_n093", "bg13\n(n=93)"),
            ("bg16_c1_n051", "bg16\n(n=51)"),
            ("bg11_c4_n104", "bg11\n(n=104)"),
        ]
        if study.include_prev_quality_cf_refs
        else None
    )
    fig_files = (
        save_resolution_comparison_figures(
            summary_doc,
            fig_dir,
            file_prefix=study.figure_prefix,
            study_suffix=study.study_suffix,
            ref_suffix=study.ref_suffix,
            study_short=study.study_short,
            ref_short=study.ref_short,
            study_title=study.study_plot_title,
            interaction_label=f"Interaction {study.interaction_short}",
            arm_series=fig_arm_series,
            extra_interactions=fig_extra_int,
            stratum_specs=fig_strata,
        )
        if study.include_interaction
        else []
    )

    def _fmt(d: dict[str, float | None], dig: int = 4) -> str:
        if d["mean"] is None:
            return "—"
        return (
            f"{d['mean']:.{dig}f}"
            if d["sd"] is None
            else f"{d['mean']:.{dig}f} ± {d['sd']:.{dig}f}"
        )

    lines = [
        f"# {study.report_title}",
        "",
        f"> **Campaign:** `{study.campaign_id}` (reuses the 6 unchanged original 224×224 reference runs read-only; runs 6 isolated `{study.size}×{study.size}` fits for SEEDRA and ConvNeXt-Tiny at seeds 42, 43, 44; `fg_hue_lab_deg={study.fg_hue_lab_deg}`, `quality_cf_chroma={study.quality_cf_chroma}`).",
        f"> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`{SPLIT_VERSION}`, `n={TARGET_VAL}`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) and external collection remain untouched.",
        f"> **CAM & Evaluation Path:** `scale_dilation_px({study.size}, 4) = {scale_dilation_px(study.size, 4)} px` (vs `{scale_dilation_px(224, 4)} px` at 224). All new study runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.",
    ]
    if methodological_disclosure:
        lines.append(f"> **Methodological Disclosure:** {methodological_disclosure}")
    lines.extend(
        [
            "",
            "## 1. Three-Seed Arm Summary (Macro-F1 First, Joint Accuracy Second)",
            "| Arm | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | Bal. Acc | Lic / Crop / Qual Acc | Lic / Crop / Qual AUC | Qual Sens / Spec | FG (rate) / FB (rate) | NLL | Brier | ECE | AURC | Eq-Grp F1 |",
            "|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_tag in arm_tags:
        ag = arm_agg.get(arm_tag)
        if not ag:
            continue
        auc_s = (
            f"{ag['license_auc']['mean']:.4f}/{ag['crop_auc']['mean']:.4f}/{ag['quality_auc']['mean']:.4f}"
            if ag["quality_auc"]["mean"] is not None
            else "—"
        )
        lines.append(
            f"| `{arm_tag}` | {_fmt(ag['macro_f1'])} | {_fmt(ag['accuracy'])} | "
            f"{_fmt(ag['balanced_accuracy'])} | "
            f"{ag['license_acc']['mean']:.3f}/{ag['crop_acc']['mean']:.3f}/{ag['quality_acc']['mean']:.3f} | "
            f"{auc_s} | "
            f"{ag['quality_sensitivity']['mean']:.3f}/{ag['quality_specificity']['mean']:.3f} | "
            f"{ag['false_good']['mean']:.1f} ({ag['false_good_rate']['mean']:.3f}) / "
            f"{ag['false_bad']['mean']:.1f} ({ag['false_bad_rate']['mean']:.3f}) | "
            f"{ag['nll']['mean']:.4f} | {ag['brier']['mean']:.4f} | {ag['ece']['mean']:.4f} | "
            f"{ag['aurc']['mean']:.4f} | {ag['equal_group_macro_f1']['mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Coupled 10,000-Draw Paired Contrasts & Interaction (Whole-Group Bootstrap)",
            "| Contrast | Δ Macro-F1 mean (seed SD) [95% cond. CI] | Δ Acc mean (seed SD) [95% cond. CI] | Δ NLL [95% CI] | Eq-Grp Δ F1 | Fixed / Regressed / Persist |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for cname, _, _, label in study.contrasts:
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
        trm = cv["error_transitions_mean"]
        lines.append(
            f"| **{label}** | "
            f"{cv['macro_f1_delta_mean']:+.4f} (SD {f1s}) [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] | "
            f"{cv['accuracy_delta_mean']:+.4f} (SD {acs}) [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
            f"{cv['nll_delta_mean']:+.4f} [{cv['nll_ci95'][0]:+.4f}, {cv['nll_ci95'][1]:+.4f}] | "
            f"{cv['equal_group_macro_f1_delta_mean']:+.4f} | "
            f"+{trm['newly_corrected']:.1f} / −{trm['newly_introduced']:.1f} / {trm['persistent_errors']:.1f} |"
        )
    if interaction_doc:
        if1s = (
            f"{interaction_doc['macro_f1_delta_seed_sd']:.4f}"
            if interaction_doc["macro_f1_delta_seed_sd"] is not None
            else "n/a"
        )
        iacs = (
            f"{interaction_doc['accuracy_delta_seed_sd']:.4f}"
            if interaction_doc["accuracy_delta_seed_sd"] is not None
            else "n/a"
        )
        lines.append(
            f"| **Interaction `{study.interaction_short}`** | "
            f"{interaction_doc['macro_f1_delta_mean']:+.4f} (SD {if1s}) "
            f"[{interaction_doc['macro_f1_ci95'][0]:+.4f}, {interaction_doc['macro_f1_ci95'][1]:+.4f}] | "
            f"{interaction_doc['accuracy_delta_mean']:+.4f} (SD {iacs}) "
            f"[{interaction_doc['accuracy_ci95'][0]:+.4f}, {interaction_doc['accuracy_ci95'][1]:+.4f}] | "
            f"{interaction_doc['nll_delta_mean']:+.4f} "
            f"[{interaction_doc['nll_ci95'][0]:+.4f}, {interaction_doc['nll_ci95'][1]:+.4f}] | "
            f"{interaction_doc['equal_group_macro_f1_interaction_mean']:+.4f} | — |"
        )
    if interaction_vs_prev_cf_doc:
        pf1s = (
            f"{interaction_vs_prev_cf_doc['macro_f1_delta_seed_sd']:.4f}"
            if interaction_vs_prev_cf_doc["macro_f1_delta_seed_sd"] is not None
            else "n/a"
        )
        pacs = (
            f"{interaction_vs_prev_cf_doc['accuracy_delta_seed_sd']:.4f}"
            if interaction_vs_prev_cf_doc["accuracy_delta_seed_sd"] is not None
            else "n/a"
        )
        lines.append(
            f"| **Interaction `(S_Bal−S_PrevCF) − (C_Bal−C_PrevCF)`** | "
            f"{interaction_vs_prev_cf_doc['macro_f1_delta_mean']:+.4f} (SD {pf1s}) "
            f"[{interaction_vs_prev_cf_doc['macro_f1_ci95'][0]:+.4f}, {interaction_vs_prev_cf_doc['macro_f1_ci95'][1]:+.4f}] | "
            f"{interaction_vs_prev_cf_doc['accuracy_delta_mean']:+.4f} (SD {pacs}) "
            f"[{interaction_vs_prev_cf_doc['accuracy_ci95'][0]:+.4f}, {interaction_vs_prev_cf_doc['accuracy_ci95'][1]:+.4f}] | "
            f"{interaction_vs_prev_cf_doc['nll_delta_mean']:+.4f} "
            f"[{interaction_vs_prev_cf_doc['nll_ci95'][0]:+.4f}, {interaction_vs_prev_cf_doc['nll_ci95'][1]:+.4f}] | "
            f"{interaction_vs_prev_cf_doc['equal_group_macro_f1_interaction_mean']:+.4f} | — |"
        )

    lines.extend(
        [
            "",
            "## 3. Leave-One-Group-Out (LOGO) Group Sensitivity (32 Validation Groups)",
            "| Contrast | LOGO Δ Macro-F1 (min / median / max) | Most Positive F1 Group | Most Negative F1 Group | LOGO Δ Acc (min / median / max) |",
            "|---|---|---|---|---|",
        ]
    )
    for cname, _, _, label in study.contrasts:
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

    lines.extend(
        [
            "",
            "## 4. Secondary Diagnostic Failure Strata (3-Seed Mean Correct / n)",
            "| Stratum | n | " + " | ".join(f"`{a}`" for a in arm_tags if a in arm_agg) + " |",
            "|---|---:|" + "---:|" * sum(1 for a in arm_tags if a in arm_agg),
        ]
    )
    for sk, slabel in [
        ("c2_red_a_gt_20", "Red Good Licensed Usta (`a*>20`)"),
        ("c3_red_a_gt_20", "Red Defective Licensed Usta (`a*>20`)"),
        ("c2_nonred_a_le_20", "Non-Red Good Licensed Usta (`a*<=20`)"),
        ("remaining_non_red_usta", "All Remaining Validation Observations"),
        ("c5_early_wave", "Early-Wave Unlicensed Bad Kumra (`c5`)"),
        ("bg13_c2_n093", "`bg13_c2_n093`"),
        ("bg16_c1_n051", "`bg16_c1_n051` (with crop err)"),
        ("bg11_c4_n104", "`bg11_c4_n104`"),
    ]:
        by_a = failure_strata_summary.get(sk, {})
        n_s = next((v["n"] for v in by_a.values()), 0)
        cols = []
        for a in arm_tags:
            if a not in arm_agg:
                continue
            v = by_a.get(a)
            if not v:
                cols.append("—")
            elif sk == "bg16_c1_n051":
                cols.append(f"{v['correct_mean']:.1f}/{n_s} (crpE={v['crop_errors_mean']:.1f})")
            elif sk in ("c2_red_a_gt_20", "c3_red_a_gt_20"):
                ps = "/".join(
                    str(v["per_seed_correct"].get(str(sd), "—")) for sd in VERIFICATION_SEEDS
                )
                cols.append(f"{v['correct_mean']:.1f}/{n_s} [{ps}]")
            else:
                cols.append(f"{v['correct_mean']:.1f}/{n_s} ({v['accuracy_mean'] * 100:.1f}%)")
        lines.append(f"| {slabel} | {n_s} | " + " | ".join(cols) + " |")

    lines.extend(
        [
            "",
            "## 5. Per-Seed Results, Compute, Gates & Robustness Diagnostics",
            "| Run | Best/End Ep | Macro-F1 | Acc | NLL | ECE | AURC | Time (s) | Alloc/Res VRAM (GiB) | Img/s | Mask IoU (Ent) | Swap Acc (Flip) | Gray Acc | Sat70 Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|",
        ]
    )
    for r in run_rows:
        rk = f"{r['arm_tag']}@s{r['seed']}"
        det = per_run_details[rk]
        bgb = det.get("bg_swap_behavioral") or {}
        phs = det.get("photometric_summary") or {}
        vram_s = (
            f"{r['peak_alloc_vram_gib']}/{r['peak_reserved_vram_gib'] or '—'}"
            if r["peak_alloc_vram_gib"] is not None
            else "—"
        )
        mask_s = (
            f"{r['mask_iou']:.4f} ({r['mask_entropy']:.4f})"
            if r["mask_iou"] != "" and r["mask_entropy"] != ""
            else (f"{r['mask_iou']:.4f}" if r["mask_iou"] != "" else "—")
        )
        sw_s = f"{bgb['swap_mean_accuracy']:.4f} ({bgb['swap_mean_flip_rate']:.4f})" if bgb else "—"
        gr_s = f"{phs['grayscale_acc']:.4f}" if phs else "—"
        sa_s = f"{phs['sat_070_acc']:.4f}" if phs else "—"
        lines.append(
            f"| `{rk}` | {r['best_epoch']}/{r['epochs_completed'] or '—'} | {r['macro_f1']:.4f} | "
            f"{r['accuracy']:.4f} | {r['nll']:.4f} | {r['ece']:.4f} | {r['aurc']:.4f} | "
            f"{r['train_seconds'] or '—'} | {vram_s} | {r['mean_train_samples_per_sec'] or '—'} | "
            f"{mask_s} | {sw_s} | {gr_s} | {sa_s} |"
        )

    if quality_cf_summary_by_run:
        lines.extend(
            [
                "",
                "## 6. Paired Counterfactual Foreground Chroma Telemetry & Training Overhead",
                "| Run | Elig Rate | Donor Good% / Same-Q% | Gamut Comp (mean / max) | Mean |Δa*| / |Δb*| | Orig vs CF Qual CE (mean) | CF Fwd (s/ep) | Epoch s (vs Ref) |",
                "|---|---:|---|---:|---:|---|---:|---|",
            ]
        )
        for rk, qcf in quality_cf_summary_by_run.items():
            ov = (
                f"{qcf['mean_sec_per_epoch']:.1f}s ({qcf['epoch_time_overhead_pct_vs_ref']:+.1f}%)"
                if qcf.get("epoch_time_overhead_pct_vs_ref") is not None
                else f"{qcf['mean_sec_per_epoch']:.1f}s"
            )
            oq = (
                f"{qcf['orig_quality_ce_paired_mean']:.4f} vs {qcf['cf_quality_ce_paired_mean']:.4f}"
                if qcf.get("orig_quality_ce_paired_mean") is not None
                and qcf.get("cf_quality_ce_paired_mean") is not None
                else "—"
            )
            lines.append(
                f"| `{rk}` | {qcf['eligible_rate'] * 100:.1f}% | "
                f"{qcf['donor_good_fraction'] * 100:.1f}% / {qcf['donor_same_quality_fraction'] * 100:.1f}% | "
                f"{qcf['gamut_compressed_fg_frac_mean'] * 100:.2f}% / {qcf['gamut_compressed_fg_frac_max'] * 100:.2f}% | "
                f"{qcf['delta_a_abs_mean']:.2f} / {qcf['delta_b_abs_mean']:.2f} | "
                f"{oq} | {qcf['cf_forward_seconds_per_epoch']:.2f}s | {ov} |"
            )

    if donor_exposure_audit:
        lines.extend(
            [
                "",
                "## 7. Training-Only Donor Clustering, Exposure Audit & Post-Transfer Gamut Fidelity",
                "| Stratum | Hue Sep | Balanced? | Cluster 0 (Uniform → Bal) | Diag `a*>20` Donor (Orig → Bal) | Post-Transfer `a*>15` / `a*>20` (Bal) | Fallback Rate | Eff. Donors (Shannon) | Max Reuse/Ep |",
                "|---|---:|---|---:|---:|---|---:|---:|---:|",
            ]
        )
        cc_map = donor_exposure_audit.get("color_clustering") or {}
        su_map = (donor_exposure_audit.get("simulated_uniform") or {}).get("by_stratum") or {}
        sb_map = (donor_exposure_audit.get("simulated_color_balanced") or {}).get(
            "by_stratum"
        ) or {}
        pt_b = (donor_exposure_audit.get("post_transfer_gamut_mapped") or {}).get(
            "color_balanced"
        ) or {}
        for skey in sorted(cc_map):
            ci = cc_map[skey]
            su = su_map.get(skey, {})
            sb = sb_map.get(skey, {})
            pt = pt_b.get(skey, {})
            c0_u = float((su.get("donor_cluster_rates") or {}).get("cluster_0", 0.0)) * 100.0
            c0_b = float((sb.get("donor_cluster_rates") or {}).get("cluster_0", 0.0)) * 100.0
            r20_u = float(su.get("diag_donor_a_gt_20_rate", 0.0)) * 100.0
            r20_b = float(sb.get("diag_donor_a_gt_20_rate", 0.0)) * 100.0
            pt_s = (
                f"{pt['post_a_gt_15_rate'] * 100:.1f}% / {pt['post_a_gt_20_rate'] * 100:.1f}%"
                if pt.get("samples_evaluated")
                else "—"
            )
            lines.append(
                f"| `{skey}` | {ci['hue_separation_deg']:.2f}° | "
                f"{'yes' if ci['stratum_balanced'] else 'fallback'} | "
                f"{c0_u:.1f}% → {c0_b:.1f}% | {r20_u:.1f}% → {r20_b:.1f}% | {pt_s} | "
                f"{float(sb.get('fallback_rate', 1.0)) * 100:.1f}% | "
                f"{sb.get('effective_donors_shannon', '—')} | "
                f"{sb.get('donor_reuse_per_epoch_max', '—')} |"
            )

    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = s_results_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    salt = fingerprint([f"{study.campaign_id}_val_anon", code_digest(root)])[:16]
    git_info, git_diff = _git_provenance(root)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    if donor_exposure_audit is not None:
        audit_p = s_results_root / "donor_exposure_audit.json"
        runs.put_json(audit_p, donor_exposure_audit)
        entries["donor_exposure_audit.json"] = _scrub(canonical(donor_exposure_audit), root).encode(
            "utf-8"
        )
    sp = s_results_root / study.settings_name
    if sp.is_file():
        entries[study.settings_name] = _scrub(sp.read_text(), root).encode("utf-8")
    for fn in fig_files:
        entries[f"figures/{fn}"] = (fig_dir / fn).read_bytes()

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
            "history.json",
            "bg_swap_diagnostic.json",
            "photometric_diagnostic.json",
        ):
            fp = src_res / fn
            if fp.is_file():
                entries[f"per_run/seed_{sd}/{arm_tag}/{fn}"] = _scrub(fp.read_text(), root).encode(
                    "utf-8"
                )
        for png in ("training_curve.png", "confusion_matrix.png", "reliability_diagram.png"):
            pp = src_res / png
            if pp.is_file():
                entries[f"per_run/seed_{sd}/{arm_tag}/{png}"] = pp.read_bytes()

    for rel in (
        "src/train.py",
        "src/data/augment.py",
        "src/models/revised_seedra.py",
        "src/training/campaign.py",
        "src/training/plots.py",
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
        {"schema": 2, "campaign": study.campaign_id, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"{study.campaign_id} ZIP sanitization failed: {zchk['errors']}")

    return {
        "report": str(report_path.relative_to(root))
        if report_path.is_relative_to(root)
        else str(report_path),
        "summary_csv": str((s_results_root / "summary.csv").relative_to(root))
        if s_results_root.is_relative_to(root)
        else str(s_results_root / "summary.csv"),
        "figures": fig_files,
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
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
    return build_paired_study_report_and_zip(
        root,
        HUE_STUDY_SPEC,
        evals_by_tag=evals_by_tag,
        prov_by_tag=prov_by_tag,
        preflight_info=preflight_info,
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=h_results_root,
        out_zip=out_zip,
    )


def paired_study_status(
    root: Path,
    study: PairedStudySpec,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy(size=study.size)
    s_models_root, s_results_root, out_zip = _study_roots(
        root, study, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    _, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    val_ids = {s for s, p in mapping.items() if p == "val"}
    index_fp = fingerprint(index)

    refs = _verify_study_references(root, study, expected_val_ids=val_ids, verify_ckpt_hash=True)
    fits = [
        _check_study_slot_status(
            root,
            slot,
            study,
            pol,
            s_models_root=s_models_root,
            s_results_root=s_results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
        )
        for slot in HUE_FIT_SLOTS
    ]
    return {
        "campaign": study.campaign_id,
        "resolution": study.size,
        "references_count": len(refs),
        "references_ok": all(r["ok"] for r in refs),
        "references": refs,
        "fit_count": len(fits),
        "fits_completed": sum(1 for f in fits if f["status"] == "completed"),
        "fits": fits,
        "expected_report": str((s_results_root / "REPORT.md").relative_to(root))
        if s_results_root.is_relative_to(root)
        else str(s_results_root / "REPORT.md"),
        "expected_review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
    }


def hue_followup_status(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    return paired_study_status(
        root,
        HUE_STUDY_SPEC,
        policy=policy,
        models_base=models_base,
        results_base=results_base,
        zip_path=zip_path,
    )


def run_paired_study_dry_run(
    root: Path,
    study: PairedStudySpec,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy(size=study.size)
    validate_paired_study_policy(pol, study)
    s_models_root, s_results_root, out_zip = _study_roots(
        root, study, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
    pf = preflight(root, selected_specs=specs, require_gpu=False, verify_weight_hashes=True)
    st = paired_study_status(
        root,
        study,
        policy=pol,
        models_base=s_models_root,
        results_base=s_results_root,
        zip_path=out_zip,
    )
    guard_errors = [
        *[
            f"ref {r['arm_key']}@s{r['seed']}: {r['errors']}"
            for r in st["references"]
            if not r["ok"]
        ],
        *[f"fit {f['label']}: {f['guard_error']}" for f in st["fits"] if not f["guard_ok"]],
    ]
    cmd = f"python src/train.py {study.cli_flag}"
    out: dict[str, object] = {
        "mode": f"{study.campaign_id}_dry_run"
        if study is not HUE_STUDY_SPEC
        else "hue_followup_dry_run",
        "campaign": study.campaign_id,
        "writes": False,
        "ready": bool(pf["ok"] and not guard_errors and not pf["missing_selected_encoders"]),
        "guard_errors": guard_errors,
        "launch_command": cmd,
        "resume_command": cmd,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": pf["split_fingerprint"],
        "split_counts": pf["split_counts"],
        "native_index_sha256": pf["native_index_sha256"],
        "code_digest": code_digest(root),
        "augment_policy": study.augment_policy().to_dict(),
        "fg_hue_lab_deg": study.fg_hue_lab_deg,
        "quality_cf_chroma": bool(study.quality_cf_chroma),
        "quality_cf_donor_sampling": study.quality_cf_donor_sampling,
        "cam_dilation_px": scale_dilation_px(study.size, 4),
        "recipe": {
            "size": study.size,
            "epochs": DEFAULT_EPOCHS,
            "patience": DEFAULT_PATIENCE,
            "cam_epochs": DEFAULT_CAM_EPOCHS,
            "batch": f"{DEFAULT_BATCH}x{DEFAULT_ACCUM}={DEFAULT_EFFECTIVE_BATCH}",
            "workers": int(pol.workers),
            "precision": "bf16",
            "backbone_lr": DEFAULT_BACKBONE_LR,
            "head_lr": DEFAULT_HEAD_LR,
            "weight_decay": 0.03,
            "warmup": 0.075,
            "view_cam_base": dict(VIEW_CAM_BASE),
            "mask_loss_seedra": 0.1,
            "fg_hue_lab_deg": study.fg_hue_lab_deg,
            "quality_cf_chroma": bool(study.quality_cf_chroma),
            "quality_cf_donor_sampling": study.quality_cf_donor_sampling,
        },
        "reused_references_count": len(st["references"]),
        "reused_references": [
            {k: v for k, v in r.items() if k != "results_dir_abs"} for r in st["references"]
        ],
        "new_fits_count": len(st["fits"]),
        "new_fits_execution_order": st["fits"],
        "runtime_estimate": estimate_paired_study_runtime(root, study),
        "expected_report": st["expected_report"],
        "expected_review_zip": st["expected_review_zip"],
    }
    if study.quality_cf_chroma:
        rows_d, map_d, _, _, _, _, _, _ = load_split_burst(root)
        tr_ids_d = {s for s, p in map_d.items() if p == "train"}
        forb_ids_d = {s for s, p in map_d.items() if p != "train"}
        tr_rows_d = [r for r in rows_d if str(r["sample_id"]) in tr_ids_d]
        bank_d = build_fg_chroma_donor_bank(
            root,
            "native_union_v1",
            tr_rows_d,
            allowed_train_ids=tr_ids_d,
            forbidden_ids=forb_ids_d,
        )
        out["donor_bank_summary"] = {
            "partition": bank_d["partition"],
            "donor_count": bank_d["donor_count"],
            "skipped_invalid_mask": bank_d["skipped_invalid_mask"],
            "pool_counts": bank_d["pool_counts"],
            "val_test_overlap": 0,
            **(
                {
                    "clustering_spec": bank_d["clustering_spec"],
                    "color_clustering": bank_d["color_clustering"],
                }
                if study.quality_cf_donor_sampling == "color_balanced"
                else {}
            ),
        }
    if study is HUE_STUDY_SPEC:
        out["hue_policy"] = {
            "changed_component_only": "colour_jitter.hue_degrees",
            "fg_hue_lab_deg": HUE_FOLLOWUP_DEG,
            "rule": HUE_FOLLOWUP_RULE,
            "augment_policy": study.augment_policy().to_dict(),
        }
    return out


def run_hue_followup_dry_run(
    root: Path,
    *,
    policy: TrainingPolicy | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    return run_paired_study_dry_run(
        root,
        HUE_STUDY_SPEC,
        policy=policy,
        models_base=models_base,
        results_base=results_base,
        zip_path=zip_path,
    )


def run_paired_study_smoke(
    root: Path,
    study: PairedStudySpec,
    *,
    policy: TrainingPolicy | None = None,
) -> dict[str, object]:
    """Isolated GPU scratch smoke with real pinned weights, full optimizer-step VRAM & throughput."""
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy(size=study.size)
    validate_paired_study_policy(pol, study)
    specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
    pf = preflight(root, selected_specs=specs, require_gpu=True, verify_weight_hashes=True)
    if not pf["ok"] or pf["missing_selected_encoders"]:
        raise RuntimeError(
            f"preflight failed: {pf['errors']} missing={pf['missing_selected_encoders']}"
        )

    rows, mapping, groups, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_ids = {s for s, p in mapping.items() if p == "val"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_ids), key=lambda r: str(r["sample_id"])
    )
    assert len(train_rows) == TARGET_TRAIN and len(val_rows) == TARGET_VAL

    # 1. Verify all unchanged historical references read-only (6 orig, or 12 orig + prev CF)!
    refs_list = _verify_study_references(
        root, study, expected_val_ids=val_ids, verify_ckpt_hash=True
    )
    refs = {f"{r['ref_tier']}:{r['arm_key']}@s{r['seed']}": r for r in refs_list}
    bad_refs = [k for k, v in refs.items() if not v["ok"]]
    if bad_refs:
        raise RuntimeError(f"reference verification failed for: {bad_refs}")

    # 2. Verify same-seed arm parity, cross-seed divergence, cross-resolution parameter parity,
    #    alignment of RGB/mask/content/padding, and direct native loading!
    s_aug = study.augment_policy()
    fg_bank = None
    donor_isolation_ok = None
    if study.quality_cf_chroma:
        non_train_ids = {s for s, p in mapping.items() if p != "train"}
        fg_bank = build_fg_chroma_donor_bank(
            root,
            "native_union_v1",
            train_rows,
            allowed_train_ids=train_ids,
            forbidden_ids=non_train_ids,
        )
        assert not (set(fg_bank["donor_ids"]) & non_train_ids)
        leak_rejected = False
        try:
            build_fg_chroma_donor_bank(
                root,
                "native_union_v1",
                train_rows[:4] + val_rows[:1],
                allowed_train_ids=train_ids,
                forbidden_ids=non_train_ids,
            )
        except ValueError:
            leak_rejected = True
        assert leak_rejected
        donor_isolation_ok = True

    spec_s, spec_b = get_model_spec("seedra"), get_model_spec("convnext_tiny")
    cfg_s42 = build_model_config(
        root,
        spec_s,
        size=study.size,
        seed=42,
        workers=0,
        device="cuda",
        precision="bf16",
        pretrained=True,
    )
    cfg_b42 = build_model_config(
        root,
        spec_b,
        size=study.size,
        seed=42,
        workers=0,
        device="cuda",
        precision="bf16",
        pretrained=True,
    )
    cfg_s43 = build_model_config(
        root,
        spec_s,
        size=study.size,
        seed=43,
        workers=0,
        device="cuda",
        precision="bf16",
        pretrained=True,
    )
    cfg_224 = build_model_config(
        root,
        spec_s,
        size=224,
        seed=42,
        workers=0,
        device="cuda",
        precision="bf16",
        pretrained=True,
    )

    b_s42 = next(
        iter(
            make_rgb_loader(
                root,
                cfg_s42,
                train_rows,
                "train",
                policy=s_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
                fg_chroma_donor_bank=fg_bank,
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
                policy=s_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
                fg_chroma_donor_bank=fg_bank,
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
                policy=s_aug,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
                fg_chroma_donor_bank=fg_bank,
            )
        )
    )
    assert b_s42["sample_id"] == b_b42["sample_id"]
    assert float((b_s42["image"] - b_b42["image"]).abs().max().item()) == 0.0
    if study.quality_cf_chroma:
        assert torch.equal(b_s42["cf_valid"], b_b42["cf_valid"])
        assert b_s42["cf_donor_id"] == b_b42["cf_donor_id"]
        assert b_s42["cf_donor_bucket"] == b_b42["cf_donor_bucket"]
        assert float((b_s42["cf_image"] - b_b42["cf_image"]).abs().max().item()) == 0.0
    assert b_s42["sample_id"] != b_s43["sample_id"]
    assert tuple(b_s42["image"].shape) == (DEFAULT_BATCH, 3, study.size, study.size)

    # Cross-resolution parameter & view parity check (224 vs study.size)
    it_study = apply_rgb_transforms(
        root,
        cfg_s42,
        train_rows[0],
        index,
        policy=s_aug,
        epoch=1,
        return_rgb_u8=True,
        fg_chroma_donor_bank=fg_bank,
    )
    it_224 = apply_rgb_transforms(
        root,
        cfg_224,
        train_rows[0],
        index,
        policy=s_aug,
        epoch=1,
        return_rgb_u8=True,
        fg_chroma_donor_bank=fg_bank,
    )
    cross_res_parity = (
        it_study["requested_view"] == it_224["requested_view"]
        and it_study["actual_view"] == it_224["actual_view"]
        and it_study["protected_intact"] == it_224["protected_intact"]
        and torch.equal(it_study["gate_sampled"], it_224["gate_sampled"])
    )
    assert cross_res_parity
    pad_mask = it_study["content"].numpy()[0] <= 0.0
    if pad_mask.any():
        assert np.all(it_study["rgb_u8"][pad_mask] == 128)
        assert float(it_study["support"].numpy()[0][pad_mask].max()) == 0.0

    # 3. Verify exact stage feature shapes, param counts vs 224, all active SEEDRA branch gradients,
    #    AND real DataLoader(workers=8) end-to-end optimizer-step VRAM + throughput profiling!
    w_joint = compute_joint_class_weights(train_rows, ATTRS)
    gpu_total_gib = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    profile_by_arm: dict[str, dict[str, object]] = {}
    stage_shapes: dict[str, list[int]] = {}
    seedra_branch_grads: dict[str, bool] = {}

    for arm_name, spec_a in (("seedra", spec_s), ("convnext_tiny", spec_b)):
        cfg_ref224 = build_model_config(
            root,
            spec_a,
            size=224,
            seed=42,
            workers=0,
            device="cpu",
            precision="fp32",
            pretrained=False,
        )
        m_ref224 = RgbModel(cfg_ref224, spec_a, allow_weights=False, restore=False)
        params_224 = sum(p.numel() for p in m_ref224.parameters())
        del m_ref224

        cfg_p = build_model_config(
            root,
            spec_a,
            batch=DEFAULT_BATCH,
            accumulation=DEFAULT_ACCUM,
            epochs=DEFAULT_EPOCHS,
            patience=DEFAULT_PATIENCE,
            size=study.size,
            seed=42,
            workers=int(pol.workers),
            device="cuda",
            precision="bf16",
            lr=DEFAULT_HEAD_LR,
            backbone_lr=DEFAULT_BACKBONE_LR,
            pretrained=True,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        initialize(cfg_p)
        model = RgbModel(cfg_p, spec_a, allow_weights=True, restore=False, root=root).to("cuda")
        opt = optimizer_for_rgb_model(model, cfg_p)
        total_p = sum(p.numel() for p in model.parameters())
        trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total_p == params_224 and trainable_p == params_224

        # Inspect stage shapes & active branch gradients on SEEDRA
        if arm_name == "seedra":
            x_chk = b_s42["image"].to("cuda")
            c_chk = b_s42["content"].to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, stgs = model.encoder.forward_intermediates(x_chk)
                out_chk, aux_chk = model(x_chk, c_chk, return_aux=True, use_math_sdpa=True)
            for si, stg in enumerate(stgs, 1):
                stage_shapes[f"stage_{si}"] = list(stg.shape)
            stage_shapes["predicted_mask"] = list(aux_chk["mask_logits"].shape)
            cls_l = sum(
                F.cross_entropy(out_chk[a].float(), b_s42["attributes"][a].cuda()) for a in ATTRS
            ) / len(ATTRS)
            m_l, _ = mask_supervision_loss(
                aux_chk["mask_logits"], b_s42["support"].cuda(), c_chk, b_s42["mask_valid"].cuda()
            )
            cam_p, elig_c, cam_tel = gradcam_bg_penalty_per_sample(
                out_chk,
                aux_chk["feats"],
                b_s42["attributes"],
                c_chk,
                b_s42["support"].cuda(),
                b_s42["mask_valid"].cuda(),
                ATTRS,
                cam_layout=aux_chk["cam_layout"],
                create_graph=True,
                use_math_sdpa=True,
            )
            assert int(elig_c.sum().item()) > 0
            assert cam_tel["dilation_px"] == scale_dilation_px(study.size, 4)
            model.zero_grad(set_to_none=True)
            (cls_l + 0.1 * m_l + 0.025 * cam_p.mean()).backward()
            ro = model.readout
            seedra_branch_grads = {
                "base_heads_nz": all(
                    ro.base_heads[a].weight.grad is not None
                    and ro.base_heads[a].weight.grad.abs().max().item() > 0
                    for a in ATTRS
                ),
                "evidence_heads_nz": all(
                    ro.heads[a][0].weight.grad is not None
                    and ro.heads[a][0].weight.grad.abs().max().item() > 0
                    for a in ATTRS
                ),
                "residual_gates_nz": all(
                    ro.residual_gate_logits[a].grad is not None
                    and ro.residual_gate_logits[a].grad.abs().max().item() > 0
                    for a in ATTRS
                ),
                "photo_gate_nz": ro.photo_gate[0].weight.grad is not None
                and ro.photo_gate[0].weight.grad.abs().max().item() > 0,
                "mask_head_nz": all(
                    p.grad is not None and p.grad.abs().max().item() > 0
                    for p in ro.mask_head.parameters()
                ),
                "all_grads_finite": all(
                    torch.isfinite(p.grad).all().item()
                    for p in model.parameters()
                    if p.grad is not None
                ),
            }
            assert all(seedra_branch_grads.values())
            model.zero_grad(set_to_none=True)
            del x_chk, c_chk, stgs, out_chk, aux_chk, cls_l, m_l, cam_p
            torch.cuda.empty_cache()

        # Real DataLoader(workers=8) steady-state end-to-end throughput & full optimizer-step VRAM!
        # Keep ONE live worker iterator so worker startup overhead is measured once per epoch
        # rather than amortized over a tiny batch count.
        prof_pol = _slot_policy(pol, study, 42)
        tr_loader = make_rgb_loader(
            root,
            cfg_p,
            train_rows,
            "train",
            policy=s_aug,
            epoch_index=0,
            index=index,
            allowed_ids=train_ids,
            fg_chroma_donor_bank=fg_bank,
        )
        t_spawn0 = time.monotonic()
        tr_it = iter(tr_loader)
        warm_batches = [next(tr_it) for _ in range(8)]  # 1 full 4x8 optimizer step warmup
        tr_spawn_s = max(0.0, time.monotonic() - t_spawn0)
        _run_epoch(
            model,
            warm_batches,
            cfg_p,
            spec_a,
            prof_pol,
            epoch=1,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            joint_weights=w_joint,
            optimizer=opt,
            progress=None,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        class _SlicedIter:
            def __init__(self, it, n_b: int):
                self._it = it
                self._n = n_b

            def __len__(self) -> int:
                return self._n

            def __iter__(self):
                for _ in range(self._n):
                    yield next(self._it)

        t0 = time.monotonic()
        tr_stats = _run_epoch(
            model,
            _SlicedIter(tr_it, 48),  # 6 full 4x8 optimizer steps = 192 real native images
            cfg_p,
            spec_a,
            prof_pol,
            epoch=1,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            joint_weights=w_joint,
            optimizer=opt,
            progress=None,
        )
        torch.cuda.synchronize()
        tr_elapsed = max(1e-6, time.monotonic() - t0)
        alloc_gib = round((tr_stats["peak_cuda_bytes"] or 0) / 2**30, 3)
        resv_gib = round((tr_stats["peak_cuda_reserved_bytes"] or 0) / 2**30, 3)
        del tr_it, tr_loader, warm_batches

        va_loader = make_rgb_loader(
            root,
            cfg_p,
            val_rows,
            "val",
            policy=AugmentPolicy(mixed_views=False),
            epoch_index=0,
            index=index,
            allowed_ids=val_ids,
        )
        t_vsp0 = time.monotonic()
        va_it = iter(va_loader)
        va_warm = [next(va_it) for _ in range(2)]
        va_spawn_s = max(0.0, time.monotonic() - t_vsp0)
        _run_epoch(
            model,
            va_warm,
            cfg_p,
            spec_a,
            prof_pol,
            epoch=1,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            joint_weights=None,
            optimizer=None,
            progress=None,
        )
        torch.cuda.synchronize()
        t_v0 = time.monotonic()
        va_stats = _run_epoch(
            model,
            _SlicedIter(va_it, 32),  # 128 real native validation images steady-state
            cfg_p,
            spec_a,
            prof_pol,
            epoch=1,
            schedule_epochs=DEFAULT_CAM_EPOCHS,
            joint_weights=None,
            optimizer=None,
            progress=None,
        )
        torch.cuda.synchronize()
        va_elapsed = max(1e-6, time.monotonic() - t_v0)
        del va_it, va_loader, va_warm, model, opt
        torch.cuda.empty_cache()

        tr_ips = float(tr_stats["samples"]) / tr_elapsed
        va_ips = float(va_stats["samples"]) / va_elapsed
        proj_ep_sec = tr_spawn_s + TARGET_TRAIN / tr_ips + va_spawn_s + TARGET_VAL / va_ips + 1.5
        arm_prof: dict[str, object] = {
            "total_params": total_p,
            "trainable_params": trainable_p,
            "params_match_224": total_p == params_224,
            "peak_allocated_vram_gib": alloc_gib,
            "peak_reserved_vram_gib": resv_gib,
            "vram_headroom_gib": round(gpu_total_gib - resv_gib, 3),
            "worker_spawn_overhead_sec": round(tr_spawn_s + va_spawn_s, 2),
            "measured_train_samples": int(tr_stats["samples"]),
            "measured_train_samples_per_sec": round(tr_ips, 2),
            "measured_val_samples": int(va_stats["samples"]),
            "measured_val_samples_per_sec": round(va_ips, 2),
            "projected_sec_per_epoch": round(proj_ep_sec, 1),
        }
        if study.quality_cf_chroma:
            qcf_t = tr_stats.get("quality_cf_telemetry")
            assert qcf_t and qcf_t["eligible_applied"] > 0
            assert math.isfinite(float(qcf_t["orig_quality_ce_paired_mean"]))
            assert math.isfinite(float(qcf_t["cf_quality_ce_paired_mean"]))
            arm_prof["quality_cf_smoke_telemetry"] = qcf_t
        profile_by_arm[arm_name] = arm_prof

    # 4. Epoch-boundary recovery, resolution-mismatch rejection, HF RGB reload, and schema-4 BG swap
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
    res_mismatch_rejected = False
    with tempfile.TemporaryDirectory(prefix=f"{study.campaign_id}_smoke_") as tmp_s:
        td = Path(tmp_s)
        m_dir, r_dir = td / "models/seed_42", td / "results/seed_42"
        cfg_2ep = build_model_config(
            root,
            spec_s,
            size=study.size,
            epochs=2,
            patience=12,
            seed=42,
            workers=0,
            device="cuda",
            precision="bf16",
            pretrained=True,
        )
        pol_42 = _slot_policy(pol, study, 42)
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
            campaign_id=study.campaign_id,
        )
        assert r1["status"] == "interrupted" and r1["epoch"] == 1

        # Verify mismatched resolution or intervention policy cannot accidentally resume!
        other_size = 224 if study.size != 224 else 384
        if study.quality_cf_donor_sampling == "color_balanced":
            alt_aug = AugmentPolicy(quality_cf_chroma=True, quality_cf_donor_sampling="uniform")
            alt_size = study.size
        elif study.quality_cf_chroma:
            alt_aug = AugmentPolicy(quality_cf_chroma=False)
            alt_size = study.size
        else:
            alt_aug = s_aug
            alt_size = other_size
        try:
            train_model(
                root,
                spec_s,
                policy=TrainingPolicy(size=alt_size, augment=alt_aug, workers=0),
                cfg=build_model_config(
                    root,
                    spec_s,
                    size=alt_size,
                    epochs=2,
                    seed=42,
                    workers=0,
                    device="cuda",
                    precision="bf16",
                    pretrained=True,
                ),
                rows=sub_tr + sub_va,
                mapping=sub_map,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index=index,
                allow_weights=True,
                max_batches=2,
                models_base=m_dir,
                results_base=r_dir,
                progress_factory=None,
                require_resume=True,
                campaign_id=study.campaign_id,
            )
        except ValueError:
            res_mismatch_rejected = True
        assert res_mismatch_rejected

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
            campaign_id=study.campaign_id,
        )
        assert r2["status"] == "completed" and r2["epochs_completed"] == 2

        # Standalone HF export RGB inference & schema-4 BG-swap diagnostic at target resolution!
        pred = load_rgb_predictor(m_dir / spec_s.key, device="cuda")
        s_img, _, _ = read_native_view_and_fg(root, "native_union_v1", sub_va[0], index, "cropped")
        p_out = pred(s_img)
        assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
        del pred
        bg_smoke = run_bg_swap_diagnostic(
            root,
            [spec_s],
            rows=sub_tr + sub_va,
            mapping=sub_map,
            groups=groups,
            index=index,
            split_fp=split_fp,
            models_base=m_dir,
            results_base=r_dir,
        )
        assert bg_smoke["models"][spec_s.key]["schema"] == 4
        assert bg_smoke["models"][spec_s.key]["image_size"] == study.size
        assert bg_smoke["models"][spec_s.key]["dilation_px"] == scale_dilation_px(study.size, 4)
        torch.cuda.empty_cache()

    measured_spe = {
        arm: float(profile_by_arm[arm]["projected_sec_per_epoch"]) for arm in HUE_FOLLOWUP_ARMS
    }
    rt_est = estimate_paired_study_runtime(root, study, measured_sec_per_epoch=measured_spe)

    exposure_gain_smoke = None
    if study.quality_cf_donor_sampling == "color_balanced":
        aud_sm = audit_fg_chroma_donor_exposure(
            root,
            cfg_s42,
            train_rows,
            index,
            allowed_train_ids=train_ids,
            forbidden_ids={s for s, p in mapping.items() if p != "train"},
            seeds=VERIFICATION_SEEDS,
            epochs=2,
            transfer_sample_cap_per_stratum=0,
        )
        exposure_gain_smoke = aud_sm["exposure_gain_check"]
        assert exposure_gain_smoke["meaningful_minority_exposure_increase"] is True

    return {
        "status": "ok",
        "smoke_isolated": True,
        "gpu": pf["gpu"],
        "gpu_total_vram_gib": gpu_total_gib,
        "campaign": study.campaign_id,
        "resolution": study.size,
        "fg_hue_lab_deg": study.fg_hue_lab_deg,
        "quality_cf_chroma": bool(study.quality_cf_chroma),
        "quality_cf_donor_sampling": study.quality_cf_donor_sampling,
        "donor_isolation_ok": donor_isolation_ok,
        "exposure_gain_check": exposure_gain_smoke,
        "cam_dilation_px": scale_dilation_px(study.size, 4),
        "references_verified": len(refs),
        "stage_shapes_at_resolution": stage_shapes,
        "seedra_all_branch_gradients": seedra_branch_grads,
        "same_seed_arm_input_parity": True,
        "cross_seed_order_distinct": True,
        "cross_resolution_view_and_gate_parity": cross_res_parity,
        "padding_untouched": True,
        "policy_or_resolution_mismatch_resume_rejected": res_mismatch_rejected,
        "epoch_boundary_recovery_ok": True,
        "hf_rgb_reload_ok": True,
        "bg_swap_schema4_ok": True,
        "profiling": profile_by_arm,
        "measured_runtime_estimate": rt_est,
    }


def run_hue_followup_smoke(
    root: Path, *, policy: TrainingPolicy | None = None
) -> dict[str, object]:
    return run_paired_study_smoke(root, HUE_STUDY_SPEC, policy=policy)


def run_paired_study_queue(
    root: Path,
    study: PairedStudySpec,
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
    """Execute or resume a 6-fit paired 3-seed study (`--hue-224` or `--resolution-study`)."""
    root = Path(root).resolve()
    if smoke and dry_run:
        raise ValueError("cannot combine --smoke and --dry-run")
    pol = policy if policy is not None else TrainingPolicy(size=study.size)
    validate_paired_study_policy(pol, study)

    if dry_run:
        return run_paired_study_dry_run(
            root,
            study,
            policy=pol,
            models_base=models_base,
            results_base=results_base,
            zip_path=zip_path,
        )
    if smoke:
        return run_paired_study_smoke(root, study, policy=pol)

    s_models_root, s_results_root, out_zip = _study_roots(
        root, study, models_base=models_base, results_base=results_base, zip_path=zip_path
    )
    s_results_root.mkdir(parents=True, exist_ok=True)
    _check_active_writers(root, study)

    with FileLock(str(s_results_root / study.lock_name), timeout=0):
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

        refs_info: dict[tuple[str, int], dict[str, object]] = {}
        prev_cf_refs_info: dict[tuple[str, int], dict[str, object]] = {}
        for sd in VERIFICATION_SEEDS:
            for arm in HUE_FOLLOWUP_ARMS:
                rchk = verify_reference_slot(
                    root, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=True
                )
                if not rchk["ok"]:
                    raise RuntimeError(f"reference {arm}@s{sd} integrity failed: {rchk['errors']}")
                refs_info[(arm, sd)] = rchk
                if study.include_prev_quality_cf_refs:
                    pchk = verify_quality_cf_reference_slot(
                        root, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=True
                    )
                    if not pchk["ok"]:
                        raise RuntimeError(
                            f"prev quality-CF reference {arm}@s{sd} integrity failed: {pchk['errors']}"
                        )
                    prev_cf_refs_info[(arm, sd)] = pchk

        for slot in HUE_FIT_SLOTS:
            chk = _check_study_slot_status(
                root,
                slot,
                study,
                pol,
                s_models_root=s_models_root,
                s_results_root=s_results_root,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index_fp=index_fp,
            )
            if not chk["guard_ok"]:
                raise ValueError(f"{study.campaign_id} guard failed: {chk['guard_error']}")

        if not evaluate_only:
            runs.put_json(
                s_results_root / study.settings_name,
                {
                    "schema": 2,
                    "campaign": study.campaign_id,
                    "resolution": study.size,
                    "cam_dilation_px": scale_dilation_px(study.size, 4),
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
                    "augment_policy": study.augment_policy().to_dict(),
                    "fg_hue_lab_deg": study.fg_hue_lab_deg,
                    "quality_cf_chroma": bool(study.quality_cf_chroma),
                    "quality_cf_donor_sampling": study.quality_cf_donor_sampling,
                    "color_cluster_spec": (
                        COLOR_CLUSTER_SPEC
                        if study.quality_cf_donor_sampling == "color_balanced"
                        else None
                    ),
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
                spol = _slot_policy(pol, study, slot.seed)
                m_base = s_models_root / f"seed_{slot.seed}"
                r_base = s_results_root / f"seed_{slot.seed}"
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
                    campaign_id=study.campaign_id,
                )
                train_results.append({"slot": slot.label(study.study_suffix), **res})

        evals_by_tag: dict[tuple[str, int], dict[str, object]] = {}
        prov_by_tag: dict[tuple[str, int], dict[str, object]] = {}
        for (arm, sd), rinfo in refs_info.items():
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(study.arm_tag_ref(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_ref(arm), sd)] = rinfo
        for (arm, sd), pinfo in prev_cf_refs_info.items():
            vm = json.loads((Path(pinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(study.arm_tag_prev_cf(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_prev_cf(arm), sd)] = pinfo

        shared_donor_root = confined(root, "outputs/matched_baselines/donor_banks")
        if not shared_donor_root.is_dir():
            shared_donor_root = s_results_root / "_diagnostics/donor_banks"

        for slot in HUE_FIT_SLOTS:
            spec = get_model_spec(slot.arm_key)
            m_base = s_models_root / f"seed_{slot.seed}"
            r_base = s_results_root / f"seed_{slot.seed}"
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
            evals_by_tag[(study.arm_tag_study(slot.arm_key), slot.seed)] = ev
            prov_by_tag[(study.arm_tag_study(slot.arm_key), slot.seed)] = {
                "mode": "fit",
                "results_dir_abs": str(res_dir),
            }

        donor_exposure_audit: dict[str, object] | None = None
        if study.quality_cf_donor_sampling == "color_balanced":
            tr_ids_a = {s for s, p in mapping.items() if p == "train"}
            forb_ids_a = {s for s, p in mapping.items() if p != "train"}
            tr_rows_a = [r for r in rows if str(r["sample_id"]) in tr_ids_a]
            cfg_aud = build_model_config(
                root,
                get_model_spec("seedra"),
                size=study.size,
                seed=DEFAULT_SEED,
                workers=0,
                device="cpu",
                precision="fp32",
                pretrained=False,
            )
            donor_exposure_audit = audit_fg_chroma_donor_exposure(
                root,
                cfg_aud,
                tr_rows_a,
                index,
                allowed_train_ids=tr_ids_a,
                forbidden_ids=forb_ids_a,
                seeds=VERIFICATION_SEEDS,
                epochs=5,
                transfer_sample_cap_per_stratum=200,
            )

        pkg = build_paired_study_report_and_zip(
            root,
            study,
            evals_by_tag=evals_by_tag,
            prov_by_tag=prov_by_tag,
            preflight_info=pf,
            groups=groups,
            dev_waves=dev_waves,
            test_ids=test_ids,
            s_results_root=s_results_root,
            out_zip=out_zip,
            donor_exposure_audit=donor_exposure_audit,
        )
        return {
            "status": "completed",
            "campaign": study.campaign_id,
            "reused_references": len(refs_info) + len(prev_cf_refs_info),
            "trained": train_results,
            "runs_in_report": len(evals_by_tag),
            **pkg,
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
    return run_paired_study_queue(
        root,
        HUE_STUDY_SPEC,
        policy=policy,
        dry_run=dry_run,
        smoke=smoke,
        resume_only=resume_only,
        evaluate_only=evaluate_only,
        models_base=models_base,
        results_base=results_base,
        zip_path=zip_path,
    )


__all__ = [
    "BALANCED_QUALITY_224_CAMPAIGN_ID",
    "BALANCED_QUALITY_224_SPEC",
    "BALANCED_QUALITY_CONTRASTS",
    "EXPECTED_QUALITY_CF_CODE_DIGEST",
    "EXPECTED_VERIFICATION_CODE_DIGEST",
    "HUE_CAMPAIGN_ID",
    "HUE_CONTRASTS",
    "HUE_FIT_SLOTS",
    "HUE_FOLLOWUP_ARMS",
    "HUE_FOLLOWUP_DEG",
    "HUE_FOLLOWUP_RULE",
    "HUE_STUDY_SPEC",
    "QUALITY_224_CAMPAIGN_ID",
    "QUALITY_224_SPEC",
    "QUALITY_CONTRASTS",
    "RESOLUTION_384_CAMPAIGN_ID",
    "RESOLUTION_384_SPEC",
    "RESOLUTION_CONTRASTS",
    "HueFollowupSlot",
    "PairedStudySpec",
    "build_hue_followup_report_and_zip",
    "build_paired_study_report_and_zip",
    "estimate_hue_followup_runtime",
    "estimate_paired_study_runtime",
    "hue_augment_policy",
    "hue_followup_status",
    "paired_study_status",
    "run_hue_followup_dry_run",
    "run_hue_followup_queue",
    "run_hue_followup_smoke",
    "run_paired_study_dry_run",
    "run_paired_study_queue",
    "run_paired_study_smoke",
    "validate_hue_policy",
    "validate_paired_study_policy",
    "verify_quality_cf_reference_slot",
    "verify_reference_slot",
]
