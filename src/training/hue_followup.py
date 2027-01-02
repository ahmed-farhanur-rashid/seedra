"""Unified opt-in 6-fit paired 3-seed study runner (hue follow-up, 384 resolution, quality-CF chroma).

Reuses the existing campaign training, evaluation, diagnostic, bootstrap, and export pipeline
with zero duplicated trainer code. All paired studies reuse the exact 6 unchanged original 224x224
reference runs (`seedra` and `convnext_tiny` at seeds 42, 43, 44) read-only:
  - Campaign 2 seed 42 (`results/seedra`, `results/convnext_tiny`)
  - Verification seeds 43 & 44 (`results/ablations/verification_224/seed_<S>/<arm>`)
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
    DISABLED_LOCAL_QUALITY_PATHS,
    DISABLED_PATCH_QUALITY_PATHS,
    LOCAL_QUALITY_READOUT_REVISION,
    PATCH_QUALITY_READOUT_REVISION,
    READOUT_REVISION,
    RgbModel,
    build_model_config,
    disabled_quality_paths_for,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
    readout_revision_for,
    weighted_lse_pool,
)
from seedra.schema import ATTRS, canonical, confined, file_hash, fingerprint, joint_id
from seedra.training import runs
from seedra.training.campaign import (
    CAMPAIGN2_RUN_TAG,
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
EXTRA_TRAIN_224_CAMPAIGN_ID = "seedra_224_extra_train_v1"
LOCAL_QUALITY_224_CAMPAIGN_ID = "seedra_224_local_quality_v1"
PATCH_QUALITY_224_CAMPAIGN_ID = "seedra_224_patch_quality_v1"
EXPECTED_VERIFICATION_CODE_DIGEST = (
    "58b68239b29d5e7b5eea2065dcf99bcad09ad41d4a9eba5615b76034255d1198"
)
EXPECTED_QUALITY_CF_CODE_DIGEST = "6acdb7123cc1e4007c40ce8db707c2522e052408321bae25d9e7fd94a5dfc01b"
EXPECTED_LOCAL_QUALITY_CODE_DIGEST = (
    "996d1a6b006737f2f841327e8dbe89d39ac7cd30c76bfb693e50b029cd2c4abd"
)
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

PATCH_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "patch_quality_minus_seedra_ref",
        "seedra_patch_quality_224",
        "seedra_ref",
        "SEEDRA Patch-Quality − SEEDRA Orig",
    ),
    (
        "patch_quality_minus_local_quality_ref",
        "seedra_patch_quality_224",
        "seedra_local_quality_ref",
        "SEEDRA Patch-Quality − SEEDRA Local-Quality",
    ),
    (
        "patch_quality_minus_convnext_tiny_ref",
        "seedra_patch_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Patch-Quality − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

LOCAL_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "local_quality_minus_seedra_ref",
        "seedra_local_quality_224",
        "seedra_ref",
        "SEEDRA Local-Quality − SEEDRA Orig",
    ),
    (
        "local_quality_minus_convnext_tiny_ref",
        "seedra_local_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Local-Quality − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

PATCH_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "patch_quality_minus_seedra_ref",
        "seedra_patch_quality_224",
        "seedra_ref",
        "SEEDRA Patch-Quality − SEEDRA Orig",
    ),
    (
        "patch_quality_minus_local_quality_ref",
        "seedra_patch_quality_224",
        "seedra_local_quality_ref",
        "SEEDRA Patch-Quality − SEEDRA Local-Quality",
    ),
    (
        "patch_quality_minus_convnext_tiny_ref",
        "seedra_patch_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Patch-Quality − ConvNeXt-Tiny Orig",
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

EXTRA_TRAIN_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "seedra_extra_minus_seedra_ref",
        "seedra_extra",
        "seedra_ref",
        "SEEDRA + Extra − SEEDRA Orig",
    ),
    (
        "convnext_tiny_extra_minus_convnext_tiny_ref",
        "convnext_tiny_extra",
        "convnext_tiny_ref",
        "ConvNeXt-Tiny + Extra − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_extra_minus_convnext_tiny_extra",
        "seedra_extra",
        "convnext_tiny_extra",
        "SEEDRA + Extra − ConvNeXt-Tiny + Extra",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

PATCH_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "patch_quality_minus_seedra_ref",
        "seedra_patch_quality_224",
        "seedra_ref",
        "SEEDRA Patch-Quality − SEEDRA Orig",
    ),
    (
        "patch_quality_minus_local_quality_ref",
        "seedra_patch_quality_224",
        "seedra_local_quality_ref",
        "SEEDRA Patch-Quality − SEEDRA Local-Quality",
    ),
    (
        "patch_quality_minus_convnext_tiny_ref",
        "seedra_patch_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Patch-Quality − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

LOCAL_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "local_quality_minus_seedra_ref",
        "seedra_local_quality_224",
        "seedra_ref",
        "SEEDRA Local-Quality − SEEDRA Orig",
    ),
    (
        "local_quality_minus_convnext_tiny_ref",
        "seedra_local_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Local-Quality − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
    ),
)

PATCH_QUALITY_CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "patch_quality_minus_seedra_ref",
        "seedra_patch_quality_224",
        "seedra_ref",
        "SEEDRA Patch-Quality − SEEDRA Orig",
    ),
    (
        "patch_quality_minus_local_quality_ref",
        "seedra_patch_quality_224",
        "seedra_local_quality_ref",
        "SEEDRA Patch-Quality − SEEDRA Local-Quality",
    ),
    (
        "patch_quality_minus_convnext_tiny_ref",
        "seedra_patch_quality_224",
        "convnext_tiny_ref",
        "SEEDRA Patch-Quality − ConvNeXt-Tiny Orig",
    ),
    (
        "seedra_ref_minus_convnext_tiny_ref",
        "seedra_ref",
        "convnext_tiny_ref",
        "SEEDRA Orig − ConvNeXt-Tiny Orig",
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
    include_local_quality_refs: bool = False
    prev_cf_suffix: str = "prev_cf"
    figure_prefix: str = "resolution"
    study_short: str = "384"
    ref_short: str = "224"
    study_plot_title: str = "224 px vs 384 px"
    interaction_short: str = "(S384−S224) − (C384−C224)"
    fit_arms: tuple[str, ...] = HUE_FOLLOWUP_ARMS
    check_practical_target: bool = False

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
    default_models_rel="models/ablations/hue_followup_224",
    default_results_rel="results/ablations/hue_followup_224",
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
    default_models_rel="models/ablations/resolution_384",
    default_results_rel="results/ablations/resolution_384",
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
    default_models_rel="models/ablations/quality_224",
    default_results_rel="results/ablations/quality_224",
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
    default_models_rel="models/ablations/balanced_quality_224",
    default_results_rel="results/ablations/balanced_quality_224",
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


def make_extra_train_study_spec(tag: str) -> PairedStudySpec:
    """Build the locked 6-fit 224x224 study spec for an optional additional training manifest."""
    return PairedStudySpec(
        campaign_id=EXTRA_TRAIN_224_CAMPAIGN_ID,
        cli_flag="--extra-train-manifest",
        study_suffix="extra",
        ref_suffix="ref",
        study_label="+ Extra (224)",
        ref_label="Orig (224)",
        size=DEFAULT_SIZE,
        fg_hue_lab_deg=None,
        default_models_rel=f"models/ablations/extra_train_224/{tag}",
        default_results_rel=f"results/ablations/extra_train_224/{tag}",
        default_zip_rel=f"no-upload/seedra-224-extra-train-{tag}-review.zip",
        lock_name=".extra_train_224.lock",
        settings_name="extra_train_study_settings.json",
        report_title=(
            f"SEEDRA — 224×224 Expanded Training Pool Comparison Report ({tag}, "
            "Development Validation)"
        ),
        include_interaction=True,
        contrasts=EXTRA_TRAIN_CONTRASTS,
        quality_cf_chroma=False,
        quality_cf_donor_sampling="uniform",
        include_prev_quality_cf_refs=False,
        figure_prefix="extra_train",
        study_short="+Extra",
        ref_short="Orig 224",
        study_plot_title="224 px Original vs Expanded Training Pool",
        interaction_short="(S_Ext−S_Orig) − (C_Ext−C_Orig)",
    )


LOCAL_QUALITY_224_SPEC = PairedStudySpec(
    campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
    cli_flag="--local-quality",
    study_suffix="224",
    ref_suffix="ref",
    study_label="Local-Quality (224)",
    ref_label="Orig (224)",
    size=DEFAULT_SIZE,
    fg_hue_lab_deg=None,
    default_models_rel="models/ablations/local_quality_224",
    default_results_rel="results/ablations/local_quality_224",
    default_zip_rel="no-upload/seedra-224-local-quality-review.zip",
    lock_name=".local_quality_224.lock",
    settings_name="local_quality_study_settings.json",
    report_title=(
        "SEEDRA — 224×224 Local-Quality Readout Comparison Report (Development Validation)"
    ),
    include_interaction=False,
    contrasts=LOCAL_QUALITY_CONTRASTS,
    quality_cf_chroma=False,
    quality_cf_donor_sampling="uniform",
    include_prev_quality_cf_refs=False,
    figure_prefix="local_quality",
    study_short="Local-Qual",
    ref_short="Orig 224",
    study_plot_title="224 px Original SEEDRA & ConvNeXt-Tiny vs Local-Quality SEEDRA",
    interaction_short="",
    fit_arms=("seedra_local_quality",),
    check_practical_target=True,
)

PATCH_QUALITY_224_SPEC = PairedStudySpec(
    campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
    cli_flag="--patch-quality",
    study_suffix="224",
    ref_suffix="ref",
    study_label="Patch-Quality (224)",
    ref_label="Orig (224)",
    size=DEFAULT_SIZE,
    fg_hue_lab_deg=None,
    default_models_rel="models/ablations/patch_quality_224",
    default_results_rel="results/ablations/patch_quality_224",
    default_zip_rel="no-upload/seedra-224-patch-quality-review.zip",
    lock_name=".patch_quality_224.lock",
    settings_name="patch_quality_study_settings.json",
    report_title=(
        "SEEDRA — 224×224 Patch-Quality Readout Comparison Report (Development Validation)"
    ),
    include_interaction=False,
    contrasts=PATCH_QUALITY_CONTRASTS,
    quality_cf_chroma=False,
    quality_cf_donor_sampling="uniform",
    include_prev_quality_cf_refs=False,
    include_local_quality_refs=True,
    figure_prefix="patch_quality",
    study_short="Patch-Qual",
    ref_short="Orig 224",
    study_plot_title=(
        "224 px Original SEEDRA, ConvNeXt-Tiny & Local-Quality vs Patch-Quality SEEDRA"
    ),
    interaction_short="",
    fit_arms=("seedra_patch_quality",),
    check_practical_target=True,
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


def _study_slots(study: PairedStudySpec) -> tuple[HueFollowupSlot, ...]:
    if study.fit_arms == HUE_FOLLOWUP_ARMS:
        return HUE_FIT_SLOTS
    slots: list[HueFollowupSlot] = []
    order = 0
    for sd in VERIFICATION_SEEDS:
        for arm in study.fit_arms:
            order += 1
            slots.append(HueFollowupSlot(order, arm, sd))
    return tuple(slots)


_PROTECTED_ROOT_MODELS = (
    "models",
    "models/main",
    "models/ablations",
    f"models/main/{CAMPAIGN2_RUN_TAG}",
    "models/ablations/verification_224",
    "models/ablations/hue_followup_224",
    "models/ablations/resolution_384",
    "models/ablations/quality_224",
    "models/ablations/balanced_quality_224",
    "models/ablations/local_quality_224",
    "models/ablations/patch_quality_224",
)
_PROTECTED_ROOT_RESULTS = (
    "results",
    "results/main",
    "results/ablations",
    f"results/main/{CAMPAIGN2_RUN_TAG}",
    "results/ablations/verification_224",
    "results/ablations/hue_followup_224",
    "results/ablations/resolution_384",
    "results/ablations/quality_224",
    "results/ablations/balanced_quality_224",
    "results/ablations/local_quality_224",
    "results/ablations/patch_quality_224",
)
_PROTECTED_ZIPS = (
    "no-upload/seedra-224-review.zip",
    "no-upload/seedra-224-verification-review.zip",
    "no-upload/seedra-224-hue-followup-review.zip",
    "no-upload/seedra-384-resolution-review.zip",
    "no-upload/seedra-224-quality-review.zip",
    "no-upload/seedra-224-balanced-quality-review.zip",
    "no-upload/seedra-224-local-quality-review.zip",
    "no-upload/seedra-224-patch-quality-review.zip",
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
        c2_models, c2_results = campaign2_reference_bases(root)
        return (
            c2_results / arm_key,
            c2_models / arm_key,
            EXPECTED_CAMPAIGN2_CAMPAIGN,
            EXPECTED_CAMPAIGN2_CODE_DIGEST,
        )
    return (
        confined(root, f"results/ablations/verification_224/seed_{seed}/{arm_key}"),
        confined(root, f"models/ablations/verification_224/seed_{seed}/{arm_key}"),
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
    res_dir = confined(root, f"results/ablations/quality_224/seed_{seed}/{arm_key}")
    hf_dir = confined(root, f"models/ablations/quality_224/seed_{seed}/{arm_key}")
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


def verify_local_quality_reference_slot(
    root: Path,
    seed: int,
    *,
    expected_val_ids: set[str] | None = None,
    verify_ckpt_hash: bool = True,
) -> dict[str, object]:
    """Strictly read-only integrity check of one saved local-quality SEEDRA 224 reference."""
    root = Path(root).resolve()
    arm_key = "seedra_local_quality"
    res_dir = confined(root, f"results/ablations/local_quality_224/seed_{seed}/{arm_key}")
    hf_dir = confined(root, f"models/ablations/local_quality_224/seed_{seed}/{arm_key}")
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
            errors.append(f"missing local-quality reference file: {req.relative_to(root)}")
    if errors:
        return {
            "ok": False,
            "ref_tier": "local_quality_224",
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
    tp_d = ident.get("training_policy", {})
    aug_d = tp_d.get("augment", {})
    pin = PINS["convnext_tiny"]

    if state.get("status") != "completed":
        errors.append(f"local-quality reference not completed: {state.get('status')!r}")
    if ident.get("campaign") != LOCAL_QUALITY_224_CAMPAIGN_ID:
        errors.append(
            f"unexpected campaign {ident.get('campaign')!r} != {LOCAL_QUALITY_224_CAMPAIGN_ID!r}"
        )
    if ident.get("code_digest") != EXPECTED_LOCAL_QUALITY_CODE_DIGEST:
        errors.append(
            f"unexpected code_digest {ident.get('code_digest')!r} != "
            f"{EXPECTED_LOCAL_QUALITY_CODE_DIGEST!r}"
        )
    if ident.get("readout_revision") != LOCAL_QUALITY_READOUT_REVISION:
        errors.append(f"unexpected readout_revision: {ident.get('readout_revision')!r}")
    if ident.get("model", {}).get("key") != arm_key or not ident.get("model", {}).get(
        "local_quality"
    ):
        errors.append("local-quality model spec mismatch")
    if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
        errors.append("split_fingerprint mismatch")
    if ident.get("native_cache") != NATIVE_INDEX_SHA256:
        errors.append("native_cache mismatch")
    if ident.get("weights_revision") != pin.revision or ident.get("weights_sha256") != pin.sha256:
        errors.append("encoder weight pin mismatch")
    if dt_d.get("size") != DEFAULT_SIZE or tr_d.get("seed") != seed:
        errors.append(f"size/seed mismatch: size={dt_d.get('size')} seed={tr_d.get('seed')}")
    if not tp_d.get("class_weights"):
        errors.append("local-quality reference missing class_weights=True")
    if aug_d.get("fg_hue_lab_deg") is not None or aug_d.get("quality_cf_chroma"):
        errors.append("local-quality reference unexpectedly used colour-transfer augmentation")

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
        "ref_tier": "local_quality_224",
        "arm_key": arm_key,
        "seed": seed,
        "size": DEFAULT_SIZE,
        "mode": "reuse_local_quality_reference",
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
    """Verify all read-only historical references (6 orig, 9 with local-quality, or 12 with prev CF)."""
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
    if study.include_local_quality_refs:
        for sd in VERIFICATION_SEEDS:
            refs.append(
                verify_local_quality_reference_slot(
                    root,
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
    extra_train_identity: dict[str, object] | None = None,
) -> dict[str, object]:
    spec = get_model_spec(slot.arm_key, include_controls=True)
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
        root,
        cfg,
        spec,
        pol,
        manifest_sha,
        split_fp,
        index_fp,
        campaign_id=study.campaign_id,
        extra_train=extra_train_identity,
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
    extra_train_count: int = 0,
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
    data_scale = (TARGET_TRAIN + max(0, int(extra_train_count))) / float(TARGET_TRAIN)
    if study.size != 224:
        default_scale = min(area_scale, 1.12) * data_scale
    elif study.quality_cf_chroma:
        default_scale = 1.15 * data_scale
    else:
        default_scale = data_scale
    s_spe = next(
        (
            float(measured_sec_per_epoch[k])
            for k in ("seedra_patch_quality", "seedra_local_quality", "seedra")
            if measured_sec_per_epoch and k in measured_sec_per_epoch
        ),
        round(s_ref["mean_sec_per_epoch"] * default_scale, 2),
    )
    b_spe = (
        float(measured_sec_per_epoch["convnext_tiny"])
        if measured_sec_per_epoch and "convnext_tiny" in measured_sec_per_epoch
        else round(b_ref["mean_sec_per_epoch"] * default_scale, 2)
    )
    eval_diag_per_fit = 150.0 if study.size == 224 else 300.0
    slots = _study_slots(study)
    n_s = sum(1 for sl in slots if sl.arm_key.startswith("seedra"))
    n_b = sum(1 for sl in slots if sl.arm_key == "convnext_tiny")

    low_s = n_s * 16 * s_spe + n_b * 15 * b_spe + len(slots) * (0.8 * eval_diag_per_fit)
    mid_s = (
        n_s * s_ref["mean_epochs_observed"] * s_spe
        + n_b * b_ref["mean_epochs_observed"] * b_spe
        + len(slots) * eval_diag_per_fit
    )
    high_s = n_s * 42 * s_spe + n_b * 45 * b_spe + len(slots) * (1.3 * eval_diag_per_fit)
    proj_map = {
        arm: round(s_spe if arm.startswith("seedra") else b_spe, 2) for arm in study.fit_arms
    }
    return {
        "basis": (
            "measured_end_to_end_smoke_throughput"
            if measured_sec_per_epoch
            else "measured_224_reference_logs_scaled"
        ),
        "projected_sec_per_epoch": proj_map,
        "measured_reference_3seed": {"seedra": s_ref, "convnext_tiny": b_ref},
        "new_fits_count": len(slots),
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
        "results/ablations/verification_224/.verification.lock",
        "results/ablations/hue_followup_224/.hue_followup.lock",
        "results/ablations/resolution_384/.resolution_384.lock",
        "results/ablations/quality_224/.quality_224.lock",
        "results/ablations/balanced_quality_224/.balanced_quality_224.lock",
        "results/ablations/local_quality_224/.local_quality_224.lock",
        "results/ablations/patch_quality_224/.patch_quality_224.lock",
    ]
    main_parent = confined(root, "results/main")
    if main_parent.is_dir():
        locks.extend(
            str(lp.relative_to(root)) for lp in sorted(main_parent.glob("*/.training.lock"))
        )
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


def _extract_run_compute(
    res_dir: Path, arm_key: str, *, best_epoch: int | None = None
) -> dict[str, object]:
    hp = res_dir / "history.json"
    if arm_key == "seedra_patch_quality":
        total_p, trainable_p = 28_972_884, 28_897_039
    elif arm_key == "seedra_local_quality":
        total_p, trainable_p = 28_923_603, 28_922_064
    elif arm_key.startswith("seedra"):
        total_p, trainable_p = 28_923_603, 28_923_603
    else:
        total_p, trainable_p = 27_824_742, 27_824_742
    out: dict[str, object] = {
        "epochs_completed": None,
        "steps_per_epoch": None,
        "total_optimizer_steps": None,
        "best_epoch_optimizer_steps": None,
        "train_seconds": None,
        "peak_alloc_vram_gib": None,
        "peak_reserved_vram_gib": None,
        "mean_train_samples_per_sec": None,
        "total_params": total_p,
        "trainable_params": trainable_p,
    }
    if not hp.is_file():
        return out
    hist = json.loads(hp.read_text())
    if not hist:
        return out
    out["epochs_completed"] = len(hist)
    ep_steps = [
        int(h["train"]["optimizer_steps"])
        for h in hist
        if h.get("train", {}).get("optimizer_steps") is not None
    ]
    if ep_steps:
        out["steps_per_epoch"] = ep_steps[0]
        out["total_optimizer_steps"] = sum(ep_steps)
        if best_epoch is not None and best_epoch > 0:
            out["best_epoch_optimizer_steps"] = sum(ep_steps[: min(best_epoch, len(ep_steps))])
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
    extra_train_report: dict[str, object] | None = None,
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
            *(study.arm_tag_study(a) for a in study.fit_arms),
        )
    elif study.include_local_quality_refs:
        arm_tags = (
            study.arm_tag_ref("seedra"),
            study.arm_tag_ref("convnext_tiny"),
            study.arm_tag_ref("seedra_local_quality"),
            *(study.arm_tag_study(a) for a in study.fit_arms),
        )
    else:
        arm_tags = (
            study.arm_tag_ref("seedra"),
            study.arm_tag_ref("convnext_tiny"),
            *(study.arm_tag_study(a) for a in study.fit_arms),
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
    unrounded_by_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arm_tags}

    for arm_tag, sd in ordered_keys:
        ev = evals_by_tag[(arm_tag, sd)]
        prov = prov_by_tag.get((arm_tag, sd), {})
        res_dir_abs = Path(prov["results_dir_abs"]) if prov.get("results_dir_abs") else None
        arm_base = (
            "seedra_patch_quality"
            if arm_tag.startswith("seedra_patch_quality")
            else (
                "seedra_local_quality"
                if arm_tag.startswith("seedra_local_quality")
                else ("seedra" if arm_tag.startswith("seedra") else "convnext_tiny")
            )
        )
        comp = (
            _extract_run_compute(res_dir_abs, arm_base, best_epoch=int(ev["best_epoch"]))
            if res_dir_abs
            else {}
        )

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
        bg11_s = strata_by_arm_seed["bg11_c4_n104"][arm_tag][-1]
        rem_s = strata_by_arm_seed["remaining_non_red_usta"][arm_tag][-1]
        unrounded_by_arm[arm_tag].append(
            {
                "seed": float(sd),
                "accuracy": float(j["accuracy"]),
                "macro_f1": float(j["macro_f1_all"]),
                "false_good_rate": float(fg_rate),
                "false_good": float(fg_n),
                "false_bad_rate": float(fb_rate),
                "false_bad": float(fb_n),
                "quality_auc": float(qual_auc) if qual_auc is not None else float("nan"),
            }
        )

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
                "steps_per_epoch": comp.get("steps_per_epoch"),
                "total_optimizer_steps": comp.get("total_optimizer_steps"),
                "best_epoch_optimizer_steps": comp.get("best_epoch_optimizer_steps"),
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
                "bg11_correct_of_104": int(bg11_s["correct"]),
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
                    "bg11_correct_of_104",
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

    practical_target_doc: dict[str, object] | None = None
    if study.check_practical_target and len(study.fit_arms) == 1:
        new_tag = study.arm_tag_study(study.fit_arms[0])
        ref_tag = study.arm_tag_ref("seedra")
        new_u = unrounded_by_arm.get(new_tag) or []
        ref_u = unrounded_by_arm.get(ref_tag) or []
        if new_u and ref_u:
            mean_acc_new = float(np.mean([x["accuracy"] for x in new_u]))
            mean_acc_ref = float(np.mean([x["accuracy"] for x in ref_u]))
            mean_f1_new = float(np.mean([x["macro_f1"] for x in new_u]))
            mean_f1_ref = float(np.mean([x["macro_f1"] for x in ref_u]))
            mean_fg_new = float(np.mean([x["false_good_rate"] for x in new_u]))
            mean_fg_ref = float(np.mean([x["false_good_rate"] for x in ref_u]))
            delta_acc = mean_acc_new - mean_acc_ref
            delta_f1 = mean_f1_new - mean_f1_ref
            delta_fg_rate = mean_fg_new - mean_fg_ref
            acc_ok = bool(delta_acc >= 0.02)
            f1_ok = bool(delta_f1 >= 0.0)
            fg_ok = bool(delta_fg_rate <= 0.0)
            primary_contrast_key = f"{study.fit_arms[0].removeprefix('seedra_')}_minus_seedra_ref"
            cv_ref = contrasts.get(primary_contrast_key) or next(
                (
                    v
                    for v in contrasts.values()
                    if v.get("right") == new_tag and v.get("left") == ref_tag
                ),
                None,
            )
            lg_ref = logo_by_contrast.get(primary_contrast_key)
            practical_target_doc = {
                "exploratory_development_only": True,
                "no_test_claims": True,
                "unrounded_evaluation": True,
                "study_arm": new_tag,
                "reference_arm": ref_tag,
                "target_met": bool(acc_ok and f1_ok and fg_ok),
                "criteria": {
                    "accuracy_gain_ge_2pp": {
                        "passed": acc_ok,
                        "threshold": 0.02,
                        "study_mean": mean_acc_new,
                        "reference_mean": mean_acc_ref,
                        "delta": delta_acc,
                        "delta_pp": delta_acc * 100.0,
                    },
                    "macro_f1_holds_or_improves": {
                        "passed": f1_ok,
                        "threshold": 0.0,
                        "study_mean": mean_f1_new,
                        "reference_mean": mean_f1_ref,
                        "delta": delta_f1,
                    },
                    "false_good_rate_does_not_increase": {
                        "passed": fg_ok,
                        "threshold": 0.0,
                        "study_mean": mean_fg_new,
                        "reference_mean": mean_fg_ref,
                        "delta": delta_fg_rate,
                    },
                },
                "uncertainty": {
                    "coupled_bootstrap_accuracy_ci95": cv_ref["accuracy_ci95"] if cv_ref else None,
                    "coupled_bootstrap_macro_f1_ci95": cv_ref["macro_f1_ci95"] if cv_ref else None,
                    "logo_accuracy_delta_range": (
                        [lg_ref["accuracy_delta_min"], lg_ref["accuracy_delta_max"]]
                        if lg_ref
                        else None
                    ),
                    "logo_macro_f1_delta_range": (
                        [lg_ref["macro_f1_delta_min"], lg_ref["macro_f1_delta_max"]]
                        if lg_ref
                        else None
                    ),
                },
            }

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
        "practical_target_assessment": practical_target_doc,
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
        "extra_train_report": extra_train_report,
        "per_run_details": per_run_details,
    }
    runs.put_json(s_results_root / "summary.json", summary_doc)

    # Grayscale publication figures for paired comparison studies
    fig_dir = s_results_root / "figures"
    if study.include_prev_quality_cf_refs:
        fig_arm_series = [
            (study.arm_tag_ref("seedra"), "SEEDRA\nOrig 224"),
            (study.arm_tag_prev_cf("seedra"), "SEEDRA\nPrev-CF"),
            (study.arm_tag_study("seedra"), f"SEEDRA\n{study.study_short}"),
            (study.arm_tag_ref("convnext_tiny"), "ConvNeXt\nOrig 224"),
            (study.arm_tag_prev_cf("convnext_tiny"), "ConvNeXt\nPrev-CF"),
            (study.arm_tag_study("convnext_tiny"), f"ConvNeXt\n{study.study_short}"),
        ]
    elif study.include_local_quality_refs and study.fit_arms == ("seedra_patch_quality",):
        fig_arm_series = [
            (study.arm_tag_ref("seedra"), "SEEDRA\nOrig 224"),
            (study.arm_tag_ref("convnext_tiny"), "ConvNeXt\nOrig 224"),
            (study.arm_tag_ref("seedra_local_quality"), "SEEDRA\nLocal-Qual"),
            (study.arm_tag_study("seedra_patch_quality"), f"SEEDRA\n{study.study_short}"),
        ]
    elif study.fit_arms == ("seedra_local_quality",):
        fig_arm_series = [
            (study.arm_tag_ref("seedra"), "SEEDRA\nOrig 224"),
            (study.arm_tag_ref("convnext_tiny"), "ConvNeXt\nOrig 224"),
            (study.arm_tag_study("seedra_local_quality"), f"SEEDRA\n{study.study_short}"),
        ]
    else:
        fig_arm_series = None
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
        if (study.include_prev_quality_cf_refs or study.check_practical_target)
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
        if (study.include_interaction or study.check_practical_target)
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

    n_slots = len(_study_slots(study))
    n_refs_in_report = (
        12 if study.include_prev_quality_cf_refs else (9 if study.include_local_quality_refs else 6)
    )
    fit_arms_desc = " and ".join(study.fit_arms)
    lines = [
        f"# {study.report_title}",
        "",
        f"> **Campaign:** `{study.campaign_id}` (reuses the {n_refs_in_report} unchanged reference runs read-only; runs {n_slots} isolated `{study.size}×{study.size}` fits for `{fit_arms_desc}` at seeds 42, 43, 44; `fg_hue_lab_deg={study.fg_hue_lab_deg}`, `quality_cf_chroma={study.quality_cf_chroma}`).",
        f"> **Cohort:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`{SPLIT_VERSION}`, `n={TARGET_VAL}`, 32 whole groups). Complete 757-image cohort is primary; failure strata are secondary diagnostics. Internal test (`758`) remains untouched. Exploratory development comparison — no test claims.",
        f"> **CAM & Evaluation Path:** `scale_dilation_px({study.size}, 4) = {scale_dilation_px(study.size, 4)} px` (vs `{scale_dilation_px(224, 4)} px` at 224). All new study runs use schema-4 unified batched `inference_mode` BG-swap evaluation (`0` clean mismatch vs official val); immutable 224 references retain their original schema-3 records.",
    ]
    if methodological_disclosure:
        lines.append(f"> **Methodological Disclosure:** {methodological_disclosure}")
    if practical_target_doc is not None:
        crit = practical_target_doc["criteria"]
        unc = practical_target_doc["uncertainty"]
        verdict = "MET" if practical_target_doc["target_met"] else "NOT MET"
        lines.extend(
            [
                "",
                f"## Practical Target Assessment (Unrounded Metrics): **{verdict}**",
                f"- **Joint accuracy gain >= +2.00 pp vs original SEEDRA:** `{'PASS' if crit['accuracy_gain_ge_2pp']['passed'] else 'FAIL'}` (`{crit['accuracy_gain_ge_2pp']['reference_mean'] * 100:.4f}%` → `{crit['accuracy_gain_ge_2pp']['study_mean'] * 100:.4f}%`, Δ = `{crit['accuracy_gain_ge_2pp']['delta_pp']:+.4f} pp`; 95% cond. CI `{unc['coupled_bootstrap_accuracy_ci95']}`; LOGO `{unc['logo_accuracy_delta_range']}`)",
                f"- **Mean macro-F1 holds or improves:** `{'PASS' if crit['macro_f1_holds_or_improves']['passed'] else 'FAIL'}` (`{crit['macro_f1_holds_or_improves']['reference_mean']:.6f}` → `{crit['macro_f1_holds_or_improves']['study_mean']:.6f}`, Δ = `{crit['macro_f1_holds_or_improves']['delta']:+.6f}`; 95% cond. CI `{unc['coupled_bootstrap_macro_f1_ci95']}`; LOGO `{unc['logo_macro_f1_delta_range']}`)",
                f"- **Mean defective-as-good rate does not increase:** `{'PASS' if crit['false_good_rate_does_not_increase']['passed'] else 'FAIL'}` (`{crit['false_good_rate_does_not_increase']['reference_mean']:.6f}` → `{crit['false_good_rate_does_not_increase']['study_mean']:.6f}`, Δ = `{crit['false_good_rate_does_not_increase']['delta']:+.6f}`)",
            ]
        )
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
            "## 5. Per-Seed Results, Compute, Optimizer Updates & Robustness Diagnostics",
            "| Run | Best/End Ep | Opt Steps (Best/Total, /ep) | Macro-F1 | Acc | FG / FB | Red Good (/48) | Red Bad (/81) | NLL | Time (s) | Alloc/Res VRAM (GiB) | Mask IoU | Swap Acc (Flip) |",
            "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    run_by_key = {(r["arm_tag"], int(r["seed"])): r for r in run_rows}
    for r in run_rows:
        rk = f"{r['arm_tag']}@s{r['seed']}"
        det = per_run_details[rk]
        bgb = det.get("bg_swap_behavioral") or {}
        vram_s = (
            f"{r['peak_alloc_vram_gib']}/{r['peak_reserved_vram_gib'] or '—'}"
            if r["peak_alloc_vram_gib"] is not None
            else "—"
        )
        mask_s = f"{r['mask_iou']:.4f}" if r["mask_iou"] != "" else "—"
        sw_s = f"{bgb['swap_mean_accuracy']:.4f} ({bgb['swap_mean_flip_rate']:.4f})" if bgb else "—"
        opt_s = (
            f"{r['best_epoch_optimizer_steps'] or '—'}/{r['total_optimizer_steps']} ({r['steps_per_epoch']}/ep)"
            if r.get("total_optimizer_steps") is not None
            else "—"
        )
        lines.append(
            f"| `{rk}` | {r['best_epoch']}/{r['epochs_completed'] or '—'} | {opt_s} | {r['macro_f1']:.4f} | "
            f"{r['accuracy']:.4f} | {r['false_good']} / {r['false_bad']} | "
            f"{r['bg13_red_correct_of_48']}/48 | {r['c3_red_correct_of_81']}/81 | "
            f"{r['nll']:.4f} | {r['train_seconds'] or '—'} | {vram_s} | {mask_s} | {sw_s} |"
        )

    per_seed_deltas: list[str] = []
    if len(study.fit_arms) == 1:
        delta_pairs: list[tuple[str, str, str]] = [
            ("vs SEEDRA Orig", study.arm_tag_study(study.fit_arms[0]), study.arm_tag_ref("seedra")),
            *(
                [
                    (
                        "vs Local-Quality",
                        study.arm_tag_study(study.fit_arms[0]),
                        study.arm_tag_ref("seedra_local_quality"),
                    )
                ]
                if study.include_local_quality_refs
                else []
            ),
            (
                "vs ConvNeXt Orig",
                study.arm_tag_study(study.fit_arms[0]),
                study.arm_tag_ref("convnext_tiny"),
            ),
        ]
    else:
        delta_pairs = [
            (arm, study.arm_tag_study(arm), study.arm_tag_ref(arm)) for arm in study.fit_arms
        ]
    for pair_label, new_tag, ref_tag in delta_pairs:
        for sd in VERIFICATION_SEEDS:
            r_new = run_by_key.get((new_tag, sd))
            r_ref = run_by_key.get((ref_tag, sd))
            if not (r_new and r_ref):
                continue
            df1 = float(r_new["macro_f1"]) - float(r_ref["macro_f1"])
            dacc = float(r_new["accuracy"]) - float(r_ref["accuracy"])
            dfg = int(r_new["false_good"]) - int(r_ref["false_good"])
            dfb = int(r_new["false_bad"]) - int(r_ref["false_bad"])
            opt_pair = (
                f"{r_ref['total_optimizer_steps']} → {r_new['total_optimizer_steps']}"
                if r_ref.get("total_optimizer_steps") is not None
                and r_new.get("total_optimizer_steps") is not None
                else "—"
            )
            per_seed_deltas.append(
                f"| `{pair_label}` @ s{sd} | {df1:+.4f} | {dacc:+.4f} | "
                f"{r_ref['false_good']} → {r_new['false_good']} ({dfg:+d}) | "
                f"{r_ref['false_bad']} → {r_new['false_bad']} ({dfb:+d}) | "
                f"{r_ref['bg13_red_correct_of_48']} → {r_new['bg13_red_correct_of_48']}/48 | "
                f"{r_ref['c3_red_correct_of_81']} → {r_new['c3_red_correct_of_81']}/81 | "
                f"{r_ref['c2_nonred_correct_of_49']} → {r_new['c2_nonred_correct_of_49']}/49 | "
                f"{r_ref['bg11_correct_of_104']} → {r_new['bg11_correct_of_104']}/104 | {opt_pair} |"
            )
    if per_seed_deltas:
        lines.extend(
            [
                "",
                "### Per-Seed Changes vs Original 224 Reference",
                "| Comparison / Seed | Δ Macro-F1 | Δ Joint Acc | False-Good (Orig → New) | False-Bad (Orig → New) | Red Good Usta (/48) | Red Bad Usta (/81) | Non-Red Good Usta (/49) | `bg11` (/104) | Total Opt Steps (Orig → New) |",
                "|---|---:|---:|---|---|---|---|---|---|---|",
                *per_seed_deltas,
            ]
        )

    if extra_train_report:
        inv = extra_train_report.get("inventory_summary") or {}
        exp = extra_train_report.get("expanded_summary") or {}
        red = inv.get("foreground_redness_diagnostic") or {}
        ov_red = red.get("overall") or {}
        sched = exp.get("optimizer_schedule_impact") or {}
        lines.extend(
            [
                "",
                "## 6. Expanded Training Pool, Recalculated Class Weights & Diagnostic Redness",
                f"- **Training pool:** `{exp.get('original_train_count')}` original + `{exp.get('extra_train_count')}` extra = `{exp.get('expanded_train_count')}` (validation unchanged at `{TARGET_VAL}` identical IDs).",
                f"- **Lots / Sessions / Grades:** `{inv.get('lot_count')}` lots (`{inv.get('single_grade_lot_count')}` single-grade), `{inv.get('session_count')}` sessions, grades `{inv.get('by_grade')}`.",
                f"- **Diagnostic Foreground Redness (`a* > 20`, diagnostic only):** `{ov_red.get('red_a_gt_20', '—')}/{ov_red.get('valid_mask', '—')}` valid extra specimens (fallbacks `{ov_red.get('fallback_count', '—')}`, mean `a*={ov_red.get('mean_a_star', '—')}`).",
                f"- **Optimizer steps per epoch:** `{sched.get('original_optimizer_steps_per_epoch')}` → `{sched.get('expanded_optimizer_steps_per_epoch')}` (`{sched.get('delta_optimizer_steps_per_epoch'):+d}` steps/ep; 50-ep max `{sched.get('original_50ep_max_optimizer_steps')}` → `{sched.get('expanded_50ep_max_optimizer_steps')}`).",
                "",
                "| Class | Orig Count | Added | Expanded Count | Orig Weight | Recalculated Weight | Δ Weight |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pc in exp.get("per_class") or []:
            lines.append(
                f"| `{pc['class_id']}` ({pc['class_name']}) | {pc['original_count']} | +{pc['added_count']} | "
                f"{pc['expanded_count']} | {pc['original_weight']:.6f} | "
                f"{pc['recalculated_weight']:.6f} | {pc['weight_delta']:+.6f} |"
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
    if extra_train_report is not None:
        et_p = s_results_root / "extra_train_summary.json"
        runs.put_json(et_p, extra_train_report)
        entries["extra_train_summary.json"] = _scrub(canonical(extra_train_report), root).encode(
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
        "src/data/extra_train.py",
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
    extra_train_identity: dict[str, object] | None = None,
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
            extra_train_identity=extra_train_identity,
        )
        for slot in _study_slots(study)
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
    specs = [get_model_spec(a, include_controls=True) for a in study.fit_arms]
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
    primary_spec = get_model_spec(study.fit_arms[0], include_controls=True)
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
        "readout_revision": readout_revision_for(primary_spec),
        **(
            {"disabled_quality_paths": list(disabled_quality_paths_for(primary_spec))}
            if disabled_quality_paths_for(primary_spec)
            else {}
        ),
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
    specs = [get_model_spec(a, include_controls=True) for a in study.fit_arms]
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

    spec_primary = get_model_spec(study.fit_arms[0], include_controls=True)
    spec_s = spec_primary
    spec_b = get_model_spec("convnext_tiny")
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
    local_quality_audit: dict[str, object] | None = None
    patch_quality_audit: dict[str, object] | None = None

    smoke_arms = tuple((arm, get_model_spec(arm, include_controls=True)) for arm in study.fit_arms)
    for arm_name, spec_a in smoke_arms:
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
        trainable_224 = sum(p.numel() for p in m_ref224.parameters() if p.requires_grad)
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
        assert total_p == params_224 and trainable_p == trainable_224

        # Inspect stage shapes & active branch gradients on SEEDRA / SEEDRA local-quality
        if spec_a.head_type == "revised_seedra":
            # Pick a cropped valid-mask batch so Grad-CAM foreground/background mass is tested cleanly.
            cam_loader = make_rgb_loader(
                root,
                cfg_s42,
                train_rows[:64],
                "train",
                policy=AugmentPolicy(mixed_views=False),
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
            cam_batch = next(iter(cam_loader))
            x_chk = cam_batch["image"].to("cuda")
            c_chk = cam_batch["content"].to("cuda")
            sup_chk = cam_batch["support"].to("cuda")
            mv_chk = cam_batch["mask_valid"].to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, stgs = model.encoder.forward_intermediates(x_chk)
                out_chk, aux_chk = model(x_chk, c_chk, return_aux=True, use_math_sdpa=True)
            for si, stg in enumerate(stgs, 1):
                stage_shapes[f"stage_{si}"] = list(stg.shape)
            stage_shapes["predicted_mask"] = list(aux_chk["mask_logits"].shape)
            cls_l = sum(
                F.cross_entropy(out_chk[a].float(), cam_batch["attributes"][a].cuda())
                for a in ATTRS
            ) / len(ATTRS)
            m_l, _ = mask_supervision_loss(aux_chk["mask_logits"], sup_chk, c_chk, mv_chk)
            cam_p, elig_c, cam_tel = gradcam_bg_penalty_per_sample(
                out_chk,
                aux_chk["feats"],
                cam_batch["attributes"],
                c_chk,
                sup_chk,
                mv_chk,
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
            active_res_attrs = [a for a in ATTRS if a not in ro.inactive_gate_attrs()]
            active_mlp_attrs = (
                [a for a in ATTRS if a != "quality"] if spec_a.patch_quality else list(ATTRS)
            )
            seedra_branch_grads = {
                "base_heads_nz": all(
                    ro.base_heads[a].weight.grad is not None
                    and ro.base_heads[a].weight.grad.abs().max().item() > 0
                    for a in active_res_attrs
                ),
                "evidence_heads_nz": all(
                    ro.heads[a][0].weight.grad is not None
                    and ro.heads[a][0].weight.grad.abs().max().item() > 0
                    for a in active_mlp_attrs
                ),
                **(
                    {
                        "patch_quality_head_nz": all(
                            p.grad is not None and p.grad.abs().max().item() > 0
                            for p in ro.patch_quality_head.parameters()
                        )
                    }
                    if spec_a.patch_quality and ro.patch_quality_head is not None
                    else {}
                ),
                "residual_gates_nz": all(
                    ro.residual_gate_logits[a].grad is not None
                    and ro.residual_gate_logits[a].grad.abs().max().item() > 0
                    for a in active_res_attrs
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

            if spec_a.local_quality:
                # 1. Quality-only CE gradients to local pathway AND live stage-4 tensor
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_q, aux_q = model(x_chk, c_chk, return_aux=True, use_math_sdpa=True)
                aux_q["feats"].retain_grad()
                q_ce_only = F.cross_entropy(
                    out_q["quality"].float(), cam_batch["attributes"]["quality"].cuda()
                )
                q_ce_only.backward()
                q_stage4_gn = float(aux_q["feats"].grad.float().norm().item())
                q_proj3_gn = float(ro.proj["3"].weight.grad.float().norm().item())
                q_local_gn = float(ro.proj["0"].weight.grad.float().norm().item())
                q_reg_gn = float(ro.regional["2"].weight.grad.float().norm().item())
                q_attn_gn = float(ro.attn.in_proj_weight.grad.float().norm().item())
                q_head_gn = float(ro.heads["quality"][0].weight.grad.float().norm().item())
                q_bypassed_inactive = (
                    ro.base_heads["quality"].weight.grad is None
                    and ro.residual_gate_logits["quality"].grad is None
                    and ro.photo_gate[0].weight.grad is None
                    and (
                        ro.global_proj[0].weight.grad is None
                        or float(ro.global_proj[0].weight.grad.abs().max().item()) == 0.0
                    )
                )
                assert q_stage4_gn > 0.0 and q_proj3_gn > 0.0 and q_local_gn > 0.0
                assert q_reg_gn > 0.0 and q_attn_gn > 0.0 and q_head_gn > 0.0
                assert q_bypassed_inactive

                # 2. Quality-specific Grad-CAM map mass & 2nd-order CAM backward across 4 cropped batches
                q_cm_vals, q_bm_vals, q_sbg_vals, q_tiny_tot = [], [], [], 0
                q_cam_2nd_ok = True
                q_cam_head_gn = 0.0
                q_cam_proj3_gn = 0.0
                q_cam_enc4_gn = 0.0
                for b_i, cb in enumerate(cam_loader):
                    if b_i >= 4:
                        break
                    xb, cb_c = cb["image"].cuda(), cb["content"].cuda()
                    sb, mvb = cb["support"].cuda(), cb["mask_valid"].cuda()
                    model.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ob, axb = model(xb, cb_c, return_aux=True, use_math_sdpa=True)
                    cp_q, el_q, tel_q = gradcam_bg_penalty_per_sample(
                        ob,
                        axb["feats"],
                        cb["attributes"],
                        cb_c,
                        sb,
                        mvb,
                        ("quality",),
                        cam_layout=axb["cam_layout"],
                        create_graph=True,
                        use_math_sdpa=True,
                    )
                    if int(el_q.sum().item()) > 0:
                        qh = tel_q["per_head"]["quality"]
                        q_cm_vals.append(float(qh["content_mass"]))
                        q_bm_vals.append(float(qh["bg_mass"]))
                        q_sbg_vals.append(float(qh["signed_bg_frac"]))
                        q_tiny_tot += int(qh["tiny_mass"])
                        if b_i == 0:
                            (0.025 * cp_q.mean()).backward()
                            q_cam_2nd_ok = all(
                                torch.isfinite(p.grad).all().item()
                                for p in model.parameters()
                                if p.grad is not None
                            )
                            q_cam_head_gn = (
                                float(ro.heads["quality"][0].weight.grad.float().norm().item())
                                if ro.heads["quality"][0].weight.grad is not None
                                else 0.0
                            )
                            q_cam_proj3_gn = (
                                float(ro.proj["3"].weight.grad.float().norm().item())
                                if ro.proj["3"].weight.grad is not None
                                else 0.0
                            )
                            q_cam_enc4_gn = float(
                                model.encoder.stages[3]
                                .blocks[-1]
                                .mlp.fc2.weight.grad.float()
                                .norm()
                                .item()
                            )
                assert q_cam_2nd_ok and q_cam_head_gn > 0.0 and q_cam_proj3_gn > 0.0
                assert q_cm_vals and float(np.mean(q_cm_vals)) > 1e-4

                # 3. Empty predicted support forward & backward (no NaNs!)
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o_emp, ax_emp = model(
                        x_chk,
                        c_chk,
                        return_aux=True,
                        use_math_sdpa=True,
                        override_support_s0=torch.zeros(
                            (len(x_chk), 1, stgs[0].shape[-2], stgs[0].shape[-1]), device="cuda"
                        ),
                    )
                l_emp = sum(
                    F.cross_entropy(o_emp[a].float(), cam_batch["attributes"][a].cuda())
                    for a in ATTRS
                ) / len(ATTRS)
                l_emp.backward()
                empty_support_ok = (
                    all(torch.isfinite(o_emp[a]).all().item() for a in ATTRS)
                    and not any(ax_emp["local_has_valid"].tolist())
                    and all(
                        torch.isfinite(p.grad).all().item()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                )
                assert empty_support_ok

                # 4. Eval-mode weight-sharing parity vs original SEEDRA & bypassed-input independence
                spec_orig = get_model_spec("seedra")
                cfg_orig = build_model_config(
                    root,
                    spec_orig,
                    size=study.size,
                    seed=42,
                    workers=0,
                    device="cuda",
                    precision="bf16",
                    pretrained=True,
                )
                initialize(cfg_orig)
                m_orig = RgbModel(
                    cfg_orig, spec_orig, allow_weights=True, restore=False, root=root
                ).to("cuda")
                m_orig.load_state_dict(model.state_dict(), strict=True)
                model.eval()
                m_orig.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    olq_ev, _ = model(x_chk, c_chk, return_aux=True)
                    oor_ev, _ = m_orig(x_chk, c_chk, return_aux=True)
                    lic_diff = float(
                        (olq_ev["license_status"].float() - oor_ev["license_status"].float())
                        .abs()
                        .max()
                        .item()
                    )
                    crp_diff = float(
                        (olq_ev["crop_type"].float() - oor_ev["crop_type"].float())
                        .abs()
                        .max()
                        .item()
                    )
                    # Hold stage maps fixed; perturb native and rgb_01 -> quality must not move!
                    final_f, stgs_f = model.encoder.forward_intermediates(x_chk)
                    nat_f = model.encoder.forward_head(final_f, pre_logits=True)
                    rgb_f = model.unnormalize_rgb(x_chk)
                    q_base_out, _ = model.readout(stgs_f, nat_f, rgb_f, c_chk)
                    q_pert_out, _ = model.readout(
                        stgs_f,
                        nat_f + 5.0 * torch.randn_like(nat_f),
                        (1.0 - rgb_f).clamp(0.0, 1.0),
                        c_chk,
                    )
                    q_bypass_diff = float(
                        (q_base_out["quality"].float() - q_pert_out["quality"].float())
                        .abs()
                        .max()
                        .item()
                    )
                assert lic_diff < 1e-5 and crp_diff < 1e-5 and q_bypass_diff == 0.0
                del m_orig
                model.train()

                local_quality_audit = {
                    "readout_revision": LOCAL_QUALITY_READOUT_REVISION,
                    "disabled_quality_paths": list(DISABLED_LOCAL_QUALITY_PATHS),
                    "quality_ce_stage4_grad_norm": round(q_stage4_gn, 6),
                    "quality_ce_proj3_grad_norm": round(q_proj3_gn, 6),
                    "quality_ce_local_proj0_grad_norm": round(q_local_gn, 6),
                    "quality_ce_regional2_grad_norm": round(q_reg_gn, 6),
                    "quality_ce_attn_grad_norm": round(q_attn_gn, 6),
                    "quality_ce_head_quality_grad_norm": round(q_head_gn, 6),
                    "quality_bypassed_paths_inactive": q_bypassed_inactive,
                    "quality_cam_batches_checked": len(q_cm_vals),
                    "quality_cam_content_mass_mean": round(float(np.mean(q_cm_vals)), 6),
                    "quality_cam_content_mass_min": round(float(min(q_cm_vals)), 6),
                    "quality_cam_bg_mass_mean": round(float(np.mean(q_bm_vals)), 6),
                    "quality_cam_signed_bg_frac_mean": round(float(np.mean(q_sbg_vals)), 6),
                    "quality_cam_tiny_mass_count": q_tiny_tot,
                    "quality_cam_collapsed": bool(
                        q_tiny_tot > 0 or float(np.mean(q_cm_vals)) < 1e-4
                    ),
                    "quality_cam_2nd_order_finite": q_cam_2nd_ok,
                    "quality_cam_2nd_order_head_q_grad_norm": round(q_cam_head_gn, 6),
                    "quality_cam_2nd_order_proj3_grad_norm": round(q_cam_proj3_gn, 6),
                    "quality_cam_2nd_order_enc_s4_grad_norm": round(q_cam_enc4_gn, 6),
                    "empty_support_finite_fwd_and_bwd": empty_support_ok,
                    "eval_parity_license_max_abs_diff": lic_diff,
                    "eval_parity_crop_max_abs_diff": crp_diff,
                    "eval_quality_bypassed_input_max_abs_diff": q_bypass_diff,
                }
                del out_q, aux_q, o_emp, ax_emp

            if spec_a.patch_quality:
                # 1. Pooling edge cases (constant scores, masked-out extremes, empty grid)
                s_c = torch.full((2, 1, 28, 28), 1.5, device="cuda")
                w_s = torch.zeros((2, 1, 28, 28), device="cuda")
                w_s[0, :, 8:20, 8:20] = 0.7
                w_s[1, :, 4:10, 4:10] = 0.3
                w_c = torch.ones((2, 1, 28, 28), device="cuda")
                m_const, _ = weighted_lse_pool(s_c, w_s, w_c)
                assert float((m_const - 1.5).abs().max().item()) < 1e-5
                s_ext = torch.full((2, 1, 28, 28), 2.25, device="cuda")
                s_ext[0, :, 0, 0] = 1e6
                s_ext[0, :, 0, 1] = -1e6
                s_ext.requires_grad_(True)
                m_ext, _ = weighted_lse_pool(s_ext, w_s, w_c)
                g1_ext = torch.autograd.grad(m_ext.sum(), s_ext, create_graph=True)[0]
                g2_ext = torch.autograd.grad(g1_ext.square().sum(), s_ext)[0]
                assert float((m_ext - 2.25).abs().max().item()) < 1e-5
                assert bool(torch.isfinite(g1_ext).all()) and bool(torch.isfinite(g2_ext).all())
                assert float(g1_ext[0, 0, 0, 0].abs().item()) == 0.0
                m_zero, v_zero = weighted_lse_pool(
                    s_c, torch.zeros_like(w_s), torch.zeros_like(w_c)
                )
                assert float(m_zero.abs().max().item()) == 0.0 and not any(v_zero.tolist())

                # 2. Quality-only CE gradients to live stage-4 + all 4 stage projections + patch scorer
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_q, aux_q = model(x_chk, c_chk, return_aux=True, use_math_sdpa=True)
                aux_q["feats"].retain_grad()
                q_ce_only = F.cross_entropy(
                    out_q["quality"].float(), cam_batch["attributes"]["quality"].cuda()
                )
                q_ce_only.backward()
                q_stage4_gn = float(aux_q["feats"].grad.float().norm().item())
                q_proj_gns = {
                    f"proj_{si}": round(
                        float(ro.proj[str(si)].weight.grad.float().norm().item()), 6
                    )
                    for si in range(4)
                }
                q_patch0_gn = float(ro.patch_quality_head[0].weight.grad.float().norm().item())
                q_patch2_gn = float(ro.patch_quality_head[2].weight.grad.float().norm().item())
                q_bypassed_inactive = (
                    ro.base_heads["quality"].weight.grad is None
                    and ro.residual_gate_logits["quality"].grad is None
                    and ro.heads["quality"][0].weight.grad is None
                    and ro.photo_gate[0].weight.grad is None
                )
                assert q_stage4_gn > 0.0 and all(v > 0.0 for v in q_proj_gns.values())
                assert q_patch0_gn > 0.0 and q_patch2_gn > 0.0 and q_bypassed_inactive

                # 3. Quality-specific Grad-CAM map mass & differentiable 2nd-order CAM backward
                #    across 8 eligible cropped batches (32 real cropped images).
                q_cm_vals, q_bm_vals, q_sbg_vals, q_tiny_tot = [], [], [], 0
                q_cam_2nd_ok = True
                q_cam_p0_gn = q_cam_p2_gn = q_cam_proj3_gn = q_cam_enc4_gn = 0.0
                for b_i, cb in enumerate(cam_loader):
                    if b_i >= 8:
                        break
                    xb, cb_c = cb["image"].cuda(), cb["content"].cuda()
                    sb, mvb = cb["support"].cuda(), cb["mask_valid"].cuda()
                    model.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ob, axb = model(xb, cb_c, return_aux=True, use_math_sdpa=True)
                    cp_q, el_q, tel_q = gradcam_bg_penalty_per_sample(
                        ob,
                        axb["feats"],
                        cb["attributes"],
                        cb_c,
                        sb,
                        mvb,
                        ("quality",),
                        cam_layout=axb["cam_layout"],
                        create_graph=True,
                        use_math_sdpa=True,
                    )
                    if int(el_q.sum().item()) > 0:
                        qh = tel_q["per_head"]["quality"]
                        q_cm_vals.append(float(qh["content_mass"]))
                        q_bm_vals.append(float(qh["bg_mass"]))
                        q_sbg_vals.append(float(qh["signed_bg_frac"]))
                        q_tiny_tot += int(qh["tiny_mass"])
                        (0.025 * cp_q.mean()).backward()
                        if not all(
                            torch.isfinite(p.grad).all().item()
                            for p in model.parameters()
                            if p.grad is not None
                        ):
                            q_cam_2nd_ok = False
                        if b_i == 0:
                            q_cam_p0_gn = float(
                                ro.patch_quality_head[0].weight.grad.float().norm().item()
                            )
                            q_cam_p2_gn = float(
                                ro.patch_quality_head[2].weight.grad.float().norm().item()
                            )
                            q_cam_proj3_gn = float(ro.proj["3"].weight.grad.float().norm().item())
                            q_cam_enc4_gn = float(
                                model.encoder.stages[3]
                                .blocks[-1]
                                .mlp.fc2.weight.grad.float()
                                .norm()
                                .item()
                            )
                cam_collapsed = bool(
                    (not q_cm_vals)
                    or q_tiny_tot > 0
                    or float(np.mean(q_cm_vals)) < 1e-4
                    or not q_cam_2nd_ok
                    or q_cam_proj3_gn <= 0.0
                    or q_cam_p0_gn <= 0.0
                )
                if cam_collapsed:
                    raise RuntimeError(
                        f"patch-quality Grad-CAM collapsed: content_mass={q_cm_vals}, "
                        f"tiny_mass={q_tiny_tot}, 2nd_order_ok={q_cam_2nd_ok}"
                    )

                # 4. Empty predicted support & empty content forward/backward (no NaNs!)
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o_emp, ax_emp = model(
                        x_chk,
                        c_chk,
                        return_aux=True,
                        use_math_sdpa=True,
                        override_support_s0=torch.zeros(
                            (len(x_chk), 1, stgs[0].shape[-2], stgs[0].shape[-1]), device="cuda"
                        ),
                    )
                l_emp = sum(
                    F.cross_entropy(o_emp[a].float(), cam_batch["attributes"][a].cuda())
                    for a in ATTRS
                ) / len(ATTRS)
                l_emp.backward()
                empty_support_ok = all(
                    torch.isfinite(o_emp[a]).all().item() for a in ATTRS
                ) and all(
                    torch.isfinite(p.grad).all().item()
                    for p in model.parameters()
                    if p.grad is not None
                )
                assert empty_support_ok

                # 5. Eval-mode fixed-weight parity of unaffected license & crop heads + bypass check
                spec_orig = get_model_spec("seedra")
                cfg_orig = build_model_config(
                    root,
                    spec_orig,
                    size=study.size,
                    seed=42,
                    workers=0,
                    device="cuda",
                    precision="bf16",
                    pretrained=True,
                )
                initialize(cfg_orig)
                m_orig = RgbModel(
                    cfg_orig, spec_orig, allow_weights=True, restore=False, root=root
                ).to("cuda")
                shared_sd = {
                    k: v for k, v in model.state_dict().items() if k in m_orig.state_dict()
                }
                m_orig.load_state_dict(shared_sd, strict=True)
                model.eval()
                m_orig.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    opq_ev, _ = model(x_chk, c_chk, return_aux=True)
                    oor_ev, _ = m_orig(x_chk, c_chk, return_aux=True)
                    lic_diff = float(
                        (opq_ev["license_status"].float() - oor_ev["license_status"].float())
                        .abs()
                        .max()
                        .item()
                    )
                    crp_diff = float(
                        (opq_ev["crop_type"].float() - oor_ev["crop_type"].float())
                        .abs()
                        .max()
                        .item()
                    )
                    final_f, stgs_f = model.encoder.forward_intermediates(x_chk)
                    nat_f = model.encoder.forward_head(final_f, pre_logits=True)
                    rgb_f = model.unnormalize_rgb(x_chk)
                    q_base_out, _ = model.readout(stgs_f, nat_f, rgb_f, c_chk)
                    q_pert_out, _ = model.readout(
                        stgs_f,
                        nat_f + 5.0 * torch.randn_like(nat_f),
                        (1.0 - rgb_f).clamp(0.0, 1.0),
                        c_chk,
                    )
                    q_bypass_diff = float(
                        (q_base_out["quality"].float() - q_pert_out["quality"].float())
                        .abs()
                        .max()
                        .item()
                    )
                assert lic_diff < 1e-5 and crp_diff < 1e-5 and q_bypass_diff == 0.0
                del m_orig
                model.train()

                patch_quality_audit = {
                    "readout_revision": PATCH_QUALITY_READOUT_REVISION,
                    "disabled_quality_paths": list(DISABLED_PATCH_QUALITY_PATHS),
                    "pooling_constant_masked_empty_ok": True,
                    "quality_ce_stage4_grad_norm": round(q_stage4_gn, 6),
                    "quality_ce_stage_proj_grad_norms": q_proj_gns,
                    "quality_ce_patch_head0_grad_norm": round(q_patch0_gn, 6),
                    "quality_ce_patch_head2_grad_norm": round(q_patch2_gn, 6),
                    "quality_bypassed_paths_inactive": q_bypassed_inactive,
                    "quality_cam_batches_checked": len(q_cm_vals),
                    "quality_cam_content_mass_mean": round(float(np.mean(q_cm_vals)), 6),
                    "quality_cam_content_mass_min": round(float(min(q_cm_vals)), 6),
                    "quality_cam_bg_mass_mean": round(float(np.mean(q_bm_vals)), 6),
                    "quality_cam_signed_bg_frac_mean": round(float(np.mean(q_sbg_vals)), 6),
                    "quality_cam_tiny_mass_count": q_tiny_tot,
                    "quality_cam_collapsed": cam_collapsed,
                    "quality_cam_2nd_order_finite": q_cam_2nd_ok,
                    "quality_cam_2nd_order_patch_head0_grad_norm": round(q_cam_p0_gn, 6),
                    "quality_cam_2nd_order_patch_head2_grad_norm": round(q_cam_p2_gn, 6),
                    "quality_cam_2nd_order_proj3_grad_norm": round(q_cam_proj3_gn, 6),
                    "quality_cam_2nd_order_enc_s4_grad_norm": round(q_cam_enc4_gn, 6),
                    "empty_support_finite_fwd_and_bwd": empty_support_ok,
                    "eval_parity_license_max_abs_diff": lic_diff,
                    "eval_parity_crop_max_abs_diff": crp_diff,
                    "eval_quality_bypassed_input_max_abs_diff": q_bypass_diff,
                }
                del out_q, aux_q, o_emp, ax_emp

            model.zero_grad(set_to_none=True)
            del x_chk, c_chk, sup_chk, mv_chk, stgs, out_chk, aux_chk, cls_l, m_l, cam_p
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

        # Verify mismatched resolution, architecture, or intervention policy cannot accidentally resume!
        other_size = 224 if study.size != 224 else 384
        alt_spec = spec_s
        if spec_s.local_quality or spec_s.patch_quality:
            alt_aug = s_aug
            alt_size = other_size
        elif study.quality_cf_donor_sampling == "color_balanced":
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
                alt_spec,
                policy=TrainingPolicy(size=alt_size, augment=alt_aug, workers=0),
                cfg=build_model_config(
                    root,
                    alt_spec,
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

        # Standalone HF export RGB inference & .pt checkpoint reload parity + schema-4 BG-swap
        pred = load_rgb_predictor(m_dir / spec_s.key, device="cuda")
        pred_pt = load_rgb_predictor(m_dir / spec_s.key / "checkpoints/best.pt", device="cuda")
        s_img, _, _ = read_native_view_and_fg(root, "native_union_v1", sub_va[0], index, "cropped")
        p_out = pred(s_img)
        p_out_pt = pred_pt(s_img)
        assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
        assert p_out["prediction"] == p_out_pt["prediction"]
        assert (
            max(
                abs(a - b)
                for a, b in zip(
                    p_out["joint_probabilities"], p_out_pt["joint_probabilities"], strict=True
                )
            )
            < 1e-5
        )
        if spec_s.local_quality or spec_s.patch_quality:
            assert p_out["residual_gates"]["quality"] is None
            assert p_out["photo_gates"]["quality"] is None
            assert p_out["readout_revision"] == readout_revision_for(spec_s)
        del pred, pred_pt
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
        arm: float(profile_by_arm[arm]["projected_sec_per_epoch"]) for arm in study.fit_arms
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
        **({"local_quality_audit": local_quality_audit} if local_quality_audit is not None else {}),
        **({"patch_quality_audit": patch_quality_audit} if patch_quality_audit is not None else {}),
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
    extra_train_bundle: dict[str, object] | None = None,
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
        specs = [get_model_spec(a, include_controls=True) for a in study.fit_arms]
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
        local_refs_info: dict[tuple[str, int], dict[str, object]] = {}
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
            if study.include_local_quality_refs:
                lchk = verify_local_quality_reference_slot(
                    root, sd, expected_val_ids=val_ids, verify_ckpt_hash=True
                )
                if not lchk["ok"]:
                    raise RuntimeError(
                        f"local-quality reference seed {sd} integrity failed: {lchk['errors']}"
                    )
                local_refs_info[("seedra_local_quality", sd)] = lchk

        slots = _study_slots(study)
        extra_ident = extra_train_bundle["identity"] if extra_train_bundle is not None else None
        for slot in slots:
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
                extra_train_identity=extra_ident,
            )
            if not chk["guard_ok"]:
                raise ValueError(f"{study.campaign_id} guard failed: {chk['guard_error']}")

        if not evaluate_only:
            primary_spec = get_model_spec(study.fit_arms[0], include_controls=True)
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
                    **({"extra_train": extra_ident} if extra_ident is not None else {}),
                    "training_seeds": list(VERIFICATION_SEEDS),
                    "diagnostic_seed": DIAGNOSTIC_SEED,
                    "bootstrap_seed": VERIFICATION_BOOTSTRAP_SEED,
                    "bootstrap_replicates": VERIFICATION_BOOTSTRAP_REPS,
                    "view_cam_base": VIEW_CAM_BASE,
                    "transform_spec": TRANSFORM_SPEC,
                    "readout_revision": readout_revision_for(primary_spec) or READOUT_REVISION,
                    **(
                        {
                            "local_quality": True,
                            "disabled_quality_paths": list(
                                disabled_quality_paths_for(primary_spec)
                            ),
                        }
                        if primary_spec.local_quality
                        else (
                            {
                                "patch_quality": True,
                                "disabled_quality_paths": list(
                                    disabled_quality_paths_for(primary_spec)
                                ),
                            }
                            if primary_spec.patch_quality
                            else {}
                        )
                    ),
                    "slots": [s.to_dict() for s in slots],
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
            for slot in slots:
                spec = get_model_spec(slot.arm_key, include_controls=True)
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
                    queue_total=len(slots),
                    allow_weights=True,
                    models_base=m_base,
                    results_base=r_base,
                    require_resume=resume_only,
                    campaign_id=study.campaign_id,
                    extra_train=extra_train_bundle,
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
        for (arm, sd), linfo in local_refs_info.items():
            vm = json.loads((Path(linfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(study.arm_tag_ref(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_ref(arm), sd)] = linfo

        shared_donor_root = confined(root, "outputs/matched_baselines/donor_banks")
        if not shared_donor_root.is_dir():
            shared_donor_root = s_results_root / "_diagnostics/donor_banks"

        for slot in slots:
            spec = get_model_spec(slot.arm_key, include_controls=True)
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

        extra_train_report = (
            {
                "identity": extra_train_bundle["identity"],
                "expanded_summary": extra_train_bundle["expanded_summary"],
                "inventory_summary": extra_train_bundle["inventory_summary"],
            }
            if extra_train_bundle is not None
            else None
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
            extra_train_report=extra_train_report,
        )
        return {
            "status": "completed",
            "campaign": study.campaign_id,
            "reused_references": len(refs_info) + len(prev_cf_refs_info) + len(local_refs_info),
            "trained": train_results,
            "runs_in_report": len(evals_by_tag),
            **pkg,
        }


def run_extra_train_workflow(
    root: Path,
    manifest_csv: Path,
    *,
    policy: TrainingPolicy | None = None,
    images_root: Path | None = None,
    cache_dir: Path | None = None,
    prepare_only: bool = False,
    dry_run: bool = False,
    status_only: bool = False,
    smoke: bool = False,
    resume_only: bool = False,
    evaluate_only: bool = False,
    models_base: Path | None = None,
    results_base: Path | None = None,
    zip_path: Path | None = None,
    preprocess_fn=None,
) -> dict[str, object]:
    """Validate, optionally preprocess, dry-run, or run the 6-fit expanded-train 224 study."""
    from seedra.data.extra_train import (
        build_extra_train_bundle,
        compute_expanded_training_summary,
        load_extra_train_cache,
        preprocess_extra_train_manifest,
        summarize_extra_train_inventory,
        validate_extra_train_manifest,
    )

    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy(size=DEFAULT_SIZE)
    rows, mapping, _, _, _, _, split_fp, _ = load_split_burst(root)
    base_train_rows = sorted(
        (r for r in rows if mapping.get(str(r["sample_id"])) == "train"),
        key=lambda r: str(r["sample_id"]),
    )

    validated = validate_extra_train_manifest(
        root,
        manifest_csv,
        existing_rows=rows,
        existing_mapping=mapping,
        images_root=images_root,
    )
    study = make_extra_train_study_spec(str(validated["tag"]))
    validate_paired_study_policy(pol, study)
    expanded_summary = compute_expanded_training_summary(
        base_train_rows,
        validated["rows"],
        batch_size=DEFAULT_BATCH,
        accumulation=DEFAULT_ACCUM,
        max_epochs=DEFAULT_EPOCHS,
    )

    if prepare_only:
        if dry_run:
            raise ValueError("cannot combine --prepare-extra-cache with --dry-run")
        extra_cache = preprocess_extra_train_manifest(
            root,
            validated,
            cache_dir=cache_dir,
            device="cuda",
            dry_run=False,
            preprocess_fn=preprocess_fn,
        )
        inv = summarize_extra_train_inventory(validated, extra_cache)
        return {
            "mode": "extra_train_prepare_cache",
            "campaign": study.campaign_id,
            "training_launched": False,
            "split_version": SPLIT_VERSION,
            "split_fingerprint": split_fp,
            "extra_cache": {k: v for k, v in extra_cache.items() if k != "records"},
            "inventory_summary": inv,
            "expanded_training_summary": expanded_summary,
            "next_dry_run_command": (
                f"python src/train.py --extra-train-manifest {manifest_csv} --dry-run"
            ),
            "next_train_command": f"python src/train.py --extra-train-manifest {manifest_csv}",
        }

    if dry_run or status_only:
        cache_status = preprocess_extra_train_manifest(
            root, validated, cache_dir=cache_dir, dry_run=True
        )
        extra_cache = (
            load_extra_train_cache(root, validated, cache_dir=cache_dir, deep=False)
            if cache_status["cache_ready"]
            else None
        )
        extra_ident = (
            build_extra_train_bundle(validated, extra_cache, base_train_rows)["identity"]
            if extra_cache is not None
            else {
                "schema": validated["schema"],
                "tag": validated["tag"],
                "manifest_csv_sha256": validated["manifest_csv_sha256"],
                "inventory_sha256": validated["inventory_sha256"],
                "sample_ids_sha256": validated["sample_ids_sha256"],
                "cache_index_sha256": None,
                "extra_sample_count": validated["sample_count"],
                "expanded_train_count": expanded_summary["expanded_train_count"],
            }
        )
        inv = summarize_extra_train_inventory(validated, extra_cache)
        st = paired_study_status(
            root,
            study,
            policy=pol,
            models_base=models_base,
            results_base=results_base,
            zip_path=zip_path,
            extra_train_identity=extra_ident,
        )
        if status_only:
            return {
                **st,
                "extra_cache_status": cache_status,
                "inventory_summary": inv,
                "expanded_training_summary": expanded_summary,
            }
        specs = [get_model_spec(a) for a in HUE_FOLLOWUP_ARMS]
        pf = preflight(root, selected_specs=specs, require_gpu=False, verify_weight_hashes=True)
        guard_errors = [
            *[
                f"ref {r['arm_key']}@s{r['seed']}: {r['errors']}"
                for r in st["references"]
                if not r["ok"]
            ],
            *[f"fit {f['label']}: {f['guard_error']}" for f in st["fits"] if not f["guard_ok"]],
        ]
        rel_csv = (
            str(Path(manifest_csv).resolve().relative_to(root))
            if Path(manifest_csv).resolve().is_relative_to(root)
            else str(manifest_csv)
        )
        return {
            "mode": "extra_train_224_dry_run",
            "campaign": study.campaign_id,
            "writes": False,
            "ready": bool(pf["ok"] and not guard_errors and not pf["missing_selected_encoders"]),
            "guard_errors": guard_errors,
            "prepare_cache_command": (
                f"python src/train.py --extra-train-manifest {rel_csv} --prepare-extra-cache"
            ),
            "launch_command": f"python src/train.py --extra-train-manifest {rel_csv}",
            "split_version": SPLIT_VERSION,
            "split_fingerprint": pf["split_fingerprint"],
            "original_split_counts": pf["split_counts"],
            "validation_unchanged_count": TARGET_VAL,
            "validation_view": "cropped_rgb_with_original_fallback",
            "native_index_sha256": pf["native_index_sha256"],
            "code_digest": code_digest(root),
            "recipe": {
                "size": DEFAULT_SIZE,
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
                "class_weights_enabled": True,
                "view_cam_base": dict(VIEW_CAM_BASE),
                "mask_loss_seedra": 0.1,
                "fg_hue_lab_deg": None,
                "quality_cf_chroma": False,
            },
            "extra_cache_status": cache_status,
            "inventory_summary": inv,
            "expanded_training_summary": expanded_summary,
            "reused_references_count": len(st["references"]),
            "reused_references": [
                {k: v for k, v in r.items() if k != "results_dir_abs"} for r in st["references"]
            ],
            "new_fits_count": len(st["fits"]),
            "new_fits_execution_order": st["fits"],
            "runtime_estimate": estimate_paired_study_runtime(
                root, study, extra_train_count=int(validated["sample_count"])
            ),
            "expected_report": st["expected_report"],
            "expected_review_zip": st["expected_review_zip"],
        }

    if smoke:
        raise ValueError(
            "use --dry-run (or --prepare-extra-cache) to validate an extra manifest without training"
        )

    extra_cache = preprocess_extra_train_manifest(
        root,
        validated,
        cache_dir=cache_dir,
        device="cuda",
        dry_run=False,
        preprocess_fn=preprocess_fn,
    )
    extra_bundle = build_extra_train_bundle(validated, extra_cache, base_train_rows)
    return run_paired_study_queue(
        root,
        study,
        policy=pol,
        dry_run=False,
        smoke=False,
        resume_only=resume_only,
        evaluate_only=evaluate_only,
        models_base=models_base,
        results_base=results_base,
        zip_path=zip_path,
        extra_train_bundle=extra_bundle,
    )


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
    "EXPECTED_LOCAL_QUALITY_CODE_DIGEST",
    "EXPECTED_QUALITY_CF_CODE_DIGEST",
    "EXPECTED_VERIFICATION_CODE_DIGEST",
    "EXTRA_TRAIN_224_CAMPAIGN_ID",
    "EXTRA_TRAIN_CONTRASTS",
    "HUE_CAMPAIGN_ID",
    "HUE_CONTRASTS",
    "HUE_FIT_SLOTS",
    "HUE_FOLLOWUP_ARMS",
    "HUE_FOLLOWUP_DEG",
    "HUE_FOLLOWUP_RULE",
    "HUE_STUDY_SPEC",
    "LOCAL_QUALITY_224_CAMPAIGN_ID",
    "LOCAL_QUALITY_224_SPEC",
    "LOCAL_QUALITY_CONTRASTS",
    "PATCH_QUALITY_224_CAMPAIGN_ID",
    "PATCH_QUALITY_224_SPEC",
    "PATCH_QUALITY_CONTRASTS",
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
    "make_extra_train_study_spec",
    "paired_study_status",
    "run_extra_train_workflow",
    "run_hue_followup_dry_run",
    "run_hue_followup_queue",
    "run_hue_followup_smoke",
    "run_paired_study_dry_run",
    "run_paired_study_queue",
    "run_paired_study_smoke",
    "validate_hue_policy",
    "validate_paired_study_policy",
    "verify_local_quality_reference_slot",
    "verify_quality_cf_reference_slot",
    "verify_reference_slot",
]
