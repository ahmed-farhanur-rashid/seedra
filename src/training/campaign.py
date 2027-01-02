"""Unified 8-model matched-baselines training queue, evaluation, diagnostics, report, and review ZIP."""

from __future__ import annotations

import csv
import getpass
import hashlib
import io
import json
import math
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from filelock import FileLock
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import default_collate
from torchvision.transforms.functional import normalize

from seedra.config import Config
from seedra.data.augment import (
    PHOTOMETRIC_CONDITIONS,
    TRANSFORM_ORDER,
    TRANSFORM_SPEC,
    AugmentPolicy,
    apply_full_rgb_photometric,
    apply_protected_bg_swap,
    apply_rgb_transforms,
    build_behavioral_swap_bank,
    build_donor_bank,
    build_fg_chroma_donor_bank,
    build_tiled_bg_only_image,
    compute_joint_class_weights,
    deterministic_letterbox_rgb,
    dilate_binary_mask,
    make_rgb_loader,
    project_aligned_planes,
    read_native_view_and_fg,
    scale_dilation_px,
)
from seedra.data.native import NEUTRAL
from seedra.data.offline import record_dir
from seedra.data.split_burst import (
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    PARENT_FINGERPRINT,
    PARENT_VERSION,
    SPLIT_VERSION,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    format_split_burst_report,
    load_split_burst,
)
from seedra.evaluation.metrics import calibration, classification, summarize
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.revised_seedra import (
    MODEL_SPECS,
    READOUT_REVISION,
    REGION_DERIVATION_NOTE,
    ModelSpec,
    RgbModel,
    build_model_config,
    disabled_quality_paths_for,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
    readout_revision_for,
    save_hf_model,
)
from seedra.schema import (
    ATTRS,
    VOCAB,
    canonical,
    confined,
    file_hash,
    fingerprint,
    joint_id,
    vocabulary,
)
from seedra.training import runs
from seedra.training.dashboard import TrainingDashboard
from seedra.training.engine import initialize
from seedra.training.plots import (
    save_confusion_matrix,
    save_reliability_diagram,
    save_training_curve,
)

CAMPAIGN_ID = "seedra_224_burst_70_15_15_v2"
MAIN_MODELS_PARENT_REL = "models/main"
MAIN_RESULTS_PARENT_REL = "results/main"
CAMPAIGN2_RUN_TAG = "2026-12-29_18-55-01"
DEFAULT_EPOCHS = 50
DEFAULT_PATIENCE = 12
DEFAULT_CAM_EPOCHS = 30
DEFAULT_BACKBONE_LR = 2.5e-5
DEFAULT_HEAD_LR = 5e-4
DEFAULT_BATCH = 4
DEFAULT_ACCUM = 8
DEFAULT_EFFECTIVE_BATCH = 32
DEFAULT_SEED = 42
DIAGNOSTIC_SEED = 42
DEFAULT_SIZE = 224
DEFAULT_WORKERS = 8
SEEDRA_TARGET_CORRECT = math.ceil(0.90 * TARGET_VAL)  # 682/757 = 90.09%
SPARSE_CELL_THRESHOLD = 10
VAL_METRICS_SCHEMA = 5

VIEW_CAM_BASE: dict[str, float] = {"original": 0.05, "cropped": 0.025, "segmented": 0.0}

HISTORICAL_CONTEXT: dict[str, object] = {
    "note": (
        "Earlier campaigns used 64-bit DCT perceptual-hash similarity grouping only "
        "(classification_v2 75/10/15, n_val=505; classification_v3_70_15_15, n_val=757), which "
        "kept exact duplicates and all 648 near_pairs.csv links inside partitions while sharing "
        "consecutive filename runs across train and validation (680/757 within +/-1 filename number; "
        "filename proximity alone does not prove duplicate physical specimens). The archived prior "
        "v4 split (classification_v4_burst_grouped, 3,958/546/546, 11bfdbac...) is superseded by "
        "the rebalanced 70/15/15 burst-grouped split (classification_v4_burst_70_15_15, "
        "3,535/757/758). All prior splits remain preserved as historical context."
    ),
    "historical_preprocessing_fails": {
        "segmentation_v1": "FAIL — min_crop_containment = 0.7000 < 0.95 (7 other criteria passed).",
        "proposal_union_v1_independent_box_v1": (
            "FAIL — complete reference-box containment 62/64 (96.875%, bottom-edge shortfalls "
            "-19 px and -6 px, 0 localization fallbacks)."
        ),
    },
    "archived_locations": {
        "campaign1_models": "models/archive/2026-12-30_campaign1_224_burst_70_15_15/",
        "campaign1_results": "results/archive/2026-12-30_campaign1_224_burst_70_15_15/",
        "campaign1_review_zip": "no-upload/archive/2026-12-30_campaign1_224_burst_70_15_15_review.zip",
        "models": "models/archive/",
        "results": "results/archive/",
        "robustness_outputs": "outputs/robustness/",
        "confirmatory_test_ledger": "outputs/confirmatory/ (7 closed events, untouched)",
    },
}

FORBIDDEN_ZIP_EXTS = (".pt", ".pth", ".safetensors", ".jpg", ".jpeg", ".heic", ".dng", ".npz")
FORBIDDEN_ZIP_NAMES = frozenset({"allowlist.json", "access.jsonl", "split.json", "manifest.csv"})

EPOCH_CSV_FIELDS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "train_cls_loss",
    "train_mask_loss",
    "train_cam_loss",
    "train_acc",
    "train_macro_f1",
    "val_loss",
    "val_nll",
    "val_acc",
    "val_macro_f1",
    "lr_backbone",
    "lr_head",
    "cam_decay",
    "cam_signed_bg",
    "cam_eligible",
    "mask_iou",
    "gate_license",
    "gate_crop",
    "gate_quality",
    "val_photo_gate_license",
    "val_photo_gate_crop",
    "val_photo_gate_quality",
    "seconds",
    "peak_vram_gib",
)


@dataclass(frozen=True)
class TrainingPolicy:
    """Authoritative shared 224x224 recipe switches (permanent defaults ON, toggleable OFF via CLI)."""

    augment: AugmentPolicy = field(default_factory=AugmentPolicy)
    class_weights: bool = True
    cosine_cam: bool = True
    mask_loss: bool = True
    epochs: int = DEFAULT_EPOCHS
    patience: int = DEFAULT_PATIENCE
    cam_epochs: int = DEFAULT_CAM_EPOCHS
    backbone_lr: float = DEFAULT_BACKBONE_LR
    head_lr: float = DEFAULT_HEAD_LR
    size: int = DEFAULT_SIZE
    seed: int = DEFAULT_SEED
    workers: int = DEFAULT_WORKERS
    effective_batch: int = DEFAULT_EFFECTIVE_BATCH
    batch_override: int | None = None
    accum_override: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "augment": self.augment.to_dict(),
            "class_weights": self.class_weights,
            "cosine_cam": self.cosine_cam,
            "mask_loss": self.mask_loss,
            "epochs": self.epochs,
            "patience": self.patience,
            "cam_epochs": self.cam_epochs,
            "backbone_lr": self.backbone_lr,
            "head_lr": self.head_lr,
            "size": self.size,
            "seed": self.seed,
            "workers": self.workers,
            "effective_batch": self.effective_batch,
            "batch_override": self.batch_override,
            "accum_override": self.accum_override,
        }


def make_cosine_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int
) -> tuple[torch.optim.lr_scheduler.LambdaLR, int, int]:
    """Create the exact cfg.training.epochs (50-epoch) warmup + cosine LambdaLR scheduler."""
    total_steps = int(steps_per_epoch) * int(cfg.training.epochs)
    warm = round(total_steps * float(cfg.training.warmup))

    def _lr_factor(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if cfg.training.schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor), total_steps, warm


def code_digest(root: Path) -> str:
    """Deterministic SHA-256 over the unified training codebase."""
    root = Path(root).resolve()
    files = [
        root / "src/train.py",
        root / "src/data/split_burst.py",
        root / "src/data/augment.py",
        root / "src/data/extra_train.py",
        root / "src/models/revised_seedra.py",
        root / "src/training/dashboard.py",
        root / "src/training/plots.py",
        root / "src/training/campaign.py",
        root / "src/training/verification.py",
        root / "src/training/hue_followup.py",
    ]
    h = hashlib.sha256()
    for path in files:
        if path.is_file():
            h.update(str(path.relative_to(root)).encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def split_provenance_record(cfg: Config, split_fp: str) -> dict[str, object]:
    """Explicit provenance distinguishing active burst split from legacy cache parent split."""
    return {
        "active_training_split_version": SPLIT_VERSION,
        "active_training_split_fingerprint": split_fp,
        "native_cache_parent_split_version": str(cfg.data.split_version),
        "native_cache_parent_split_fingerprint": PARENT_FINGERPRINT,
        "split_allocation_seed": int(cfg.split.seed),
        "note": (
            "config.data.split_version retains the frozen parent protocol required by "
            "native_union_v1 cache ownership (src/data/offline.py:load_index); actual "
            "train/val partitions come strictly from load_split_burst."
        ),
    }


def cosine_cam_decay(epoch: int, schedule_epochs: int = DEFAULT_CAM_EPOCHS) -> float:
    """Cosine decay from 1.0 at epoch 1 to exact 0.0 at schedule_epochs, staying 0.0 thereafter."""
    if epoch < 1:
        raise ValueError("epoch must be >= 1")
    if schedule_epochs <= 1:
        return 1.0
    if epoch >= schedule_epochs:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / (schedule_epochs - 1)))


def view_cam_lambda(
    epoch: int, actual_view: str, schedule_epochs: int = DEFAULT_CAM_EPOCHS
) -> float:
    if actual_view not in VIEW_CAM_BASE:
        raise ValueError(f"unexpected actual_view {actual_view!r}")
    return cosine_cam_decay(epoch, schedule_epochs) * VIEW_CAM_BASE[actual_view]


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def check_encoder_weights(
    root: Path,
    encoder_key: str,
    *,
    verify_hash: bool = True,
) -> dict[str, object]:
    """Inspect whether pinned pretrained weights for one encoder exist locally and match PINS."""
    root = Path(root).resolve()
    spec = ALL_ENCODERS[encoder_key]
    pin = PINS[encoder_key]
    wdir = confined(root, f"outputs/pretrained/{spec.weights}")
    wpath = wdir / "model.safetensors"
    prov_path = wdir / "provenance.json"
    fetch_cmd = f"python scripts/fetch_encoder.py --model {encoder_key}"
    if not wpath.is_file() or not prov_path.is_file():
        return {
            "encoder_key": encoder_key,
            "timm_weights": spec.weights,
            "revision": pin.revision,
            "sha256": pin.sha256,
            "available": False,
            "reason": "missing",
            "fetch_command": fetch_cmd,
        }
    try:
        prov = json.loads(prov_path.read_text())
    except (OSError, ValueError) as exc:
        return {
            "encoder_key": encoder_key,
            "timm_weights": spec.weights,
            "revision": pin.revision,
            "sha256": pin.sha256,
            "available": False,
            "reason": f"corrupt provenance: {exc}",
            "fetch_command": fetch_cmd,
        }
    if (
        prov.get("revision") != pin.revision
        or prov.get("sha256") != pin.sha256
        or prov.get("tag") != spec.weights
    ):
        return {
            "encoder_key": encoder_key,
            "timm_weights": spec.weights,
            "revision": pin.revision,
            "sha256": pin.sha256,
            "available": False,
            "reason": "provenance pin mismatch",
            "fetch_command": fetch_cmd,
        }
    if verify_hash and file_hash(wpath) != pin.sha256:
        return {
            "encoder_key": encoder_key,
            "timm_weights": spec.weights,
            "revision": pin.revision,
            "sha256": pin.sha256,
            "available": False,
            "reason": "safetensors sha256 mismatch",
            "fetch_command": fetch_cmd,
        }
    return {
        "encoder_key": encoder_key,
        "timm_weights": spec.weights,
        "revision": pin.revision,
        "sha256": pin.sha256,
        "available": True,
        "reason": "",
        "fetch_command": fetch_cmd,
    }


def inspect_all_encoder_weights(
    root: Path,
    *,
    specs: list[ModelSpec] | tuple[ModelSpec, ...] | None = None,
    verify_hash: bool = True,
) -> dict[str, dict[str, object]]:
    """Inspect distinct encoders used by the selected specs (default: 8-model 512px suite)."""
    target_specs = specs if specs is not None else MODEL_SPECS
    seen: list[str] = []
    for spec in target_specs:
        if spec.encoder_key not in seen:
            seen.append(spec.encoder_key)
    return {k: check_encoder_weights(root, k, verify_hash=verify_hash) for k in seen}


def new_main_run_tag(root: Path | None = None) -> str:
    """Return a fresh UTC timestamp folder name (`YYYY-MM-DD_HH-MM-SS`) that never overwrites."""
    base = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")
    if root is None:
        return base
    root = Path(root).resolve()
    r_parent = root / MAIN_RESULTS_PARENT_REL
    m_parent = root / MAIN_MODELS_PARENT_REL
    tag = base
    suffix = 1
    while (r_parent / tag).exists() or (m_parent / tag).exists():
        tag = f"{base}_{suffix}"
        suffix += 1
    return tag


def latest_main_run_tag(root: Path) -> str | None:
    """Return the newest `src/train.py` run folder under `results/main/` (or `None`)."""
    r_parent = Path(root).resolve() / MAIN_RESULTS_PARENT_REL
    if not r_parent.is_dir():
        return None
    dirs = sorted(
        p.name
        for p in r_parent.iterdir()
        if p.is_dir() and not p.name.startswith(".") and not p.name.endswith("_seedra_v3")
    )
    return dirs[-1] if dirs else None


def campaign2_reference_bases(root: Path) -> tuple[Path, Path]:
    """Return immutable Campaign-2 reference `(models_base, results_base)` under `main/<tag>`."""
    root = Path(root).resolve()
    return (
        confined(root, f"{MAIN_MODELS_PARENT_REL}/{CAMPAIGN2_RUN_TAG}"),
        confined(root, f"{MAIN_RESULTS_PARENT_REL}/{CAMPAIGN2_RUN_TAG}"),
    )


def resolve_main_bases(
    root: Path,
    *,
    run_tag: str | None = None,
    prefer_latest: bool = False,
    models_base: Path | None = None,
    results_base: Path | None = None,
) -> tuple[Path, Path, str | None]:
    """Resolve `(models_base, results_base, run_tag)` under `main/<date-time>/`.

    Fresh runs generate a unique timestamped directory so previous highlight runs are never
    overwritten. `--status`, `--resume`, and `--evaluate-only` (`prefer_latest=True`) automatically
    target the latest existing `main/<date-time>/` directory unless `--run-tag` is specified.
    """
    root = Path(root).resolve()
    tag: str | None = None
    if models_base is None or results_base is None:
        if run_tag is not None:
            tag = str(run_tag).strip()
            if not tag or "/" in tag or "\\" in tag or tag in (".", ".."):
                raise ValueError(f"invalid --run-tag: {run_tag!r}")
        elif prefer_latest:
            tag = latest_main_run_tag(root) or new_main_run_tag(root)
        else:
            tag = new_main_run_tag(root)
    m_base = (
        Path(models_base).resolve()
        if models_base is not None
        else confined(root, f"{MAIN_MODELS_PARENT_REL}/{tag}")
    )
    r_base = (
        Path(results_base).resolve()
        if results_base is not None
        else confined(root, f"{MAIN_RESULTS_PARENT_REL}/{tag}")
    )
    return m_base, r_base, tag


def _model_dirs(
    root: Path,
    model_spec: ModelSpec,
    *,
    models_base: Path | None = None,
    results_base: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Return (hf_model_dir, ckpt_dir, result_dir) for one model."""
    m_root = Path(models_base).resolve() if models_base is not None else confined(root, "models")
    r_root = Path(results_base).resolve() if results_base is not None else confined(root, "results")
    hf_dir = m_root / model_spec.key
    ckpt_dir = hf_dir / "checkpoints"
    res_dir = r_root / model_spec.key
    return hf_dir, ckpt_dir, res_dir


def _model_identity(
    root: Path,
    cfg: Config,
    model_spec: ModelSpec,
    policy: TrainingPolicy,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
    *,
    campaign_id: str = CAMPAIGN_ID,
    extra_train: dict[str, object] | None = None,
) -> dict[str, object]:
    """Canonical compatibility identity covering split, policy, encoder pin, and code digest."""
    enc = ALL_ENCODERS[model_spec.encoder_key]
    ident: dict[str, object] = {
        "schema": VAL_METRICS_SCHEMA,
        "campaign": campaign_id,
        "training_seed": int(cfg.training.seed),
        "model": model_spec.to_dict(),
        "readout_revision": readout_revision_for(model_spec),
        "config": cfg.model_dump(),
        "training_policy": policy.to_dict(),
        "cam_epochs": int(policy.cam_epochs),
        "view_cam_base": VIEW_CAM_BASE,
        "transform_spec": TRANSFORM_SPEC,
        "region_derivation": REGION_DERIVATION_NOTE
        if model_spec.head_type == "revised_seedra"
        else None,
        "encoder_normalization": {
            "interpolation": enc.interpolation,
            "mean": list(enc.mean),
            "std": list(enc.std),
        },
        "code_digest": code_digest(root),
        "manifest": manifest_sha,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "parent_split_fingerprint": PARENT_FINGERPRINT,
        "split_provenance": split_provenance_record(cfg, split_fp),
        "native_cache": index_fp,
        "weights_sha256": cfg.model.weights_sha256,
        "weights_revision": cfg.model.weights_revision,
        "validation_view": "cropped_rgb_with_original_fallback",
    }
    if extra_train is not None:
        ident["extra_train"] = extra_train
    return ident


def _batch_policy_path(root: Path, results_base: Path | None = None) -> Path:
    r_root = Path(results_base).resolve() if results_base is not None else confined(root, "results")
    return r_root / "batch_policy.json"


def load_batch_policy(root: Path, *, results_base: Path | None = None) -> dict[str, object]:
    path = _batch_policy_path(root, results_base)
    if path.is_file():
        return json.loads(path.read_text())
    return {"schema": 1, "effective_batch": DEFAULT_EFFECTIVE_BATCH, "models": {}}


def _probe_model_batch_policy(
    root: Path,
    model_spec: ModelSpec,
    policy: TrainingPolicy,
    train_rows: list[dict[str, object]],
    index: dict[str, object],
    *,
    pretrained: bool = False,
) -> dict[str, object]:
    """Probe safe (microbatch, accum) preserving effective_batch=32 with worst-case CAM backward."""
    eff = int(policy.effective_batch)
    candidates: list[tuple[int, int]] = []
    for bsz in (4, 2, 1):
        if eff % bsz == 0:
            candidates.append((bsz, eff // bsz))
    if not candidates:
        candidates = [(1, eff)]

    w_joint = compute_joint_class_weights(train_rows, ATTRS) if policy.class_weights else None
    exceptions: list[str] = []

    for bsz, accum in candidates:
        cfg = build_model_config(
            root,
            model_spec,
            batch=bsz,
            accumulation=accum,
            epochs=1,
            patience=1,
            size=policy.size,
            view="cropped",
            seed=policy.seed,
            workers=0,
            device="cuda",
            precision="bf16",
            lr=policy.head_lr,
            backbone_lr=policy.backbone_lr,
            pretrained=pretrained,
        )
        try:
            torch.cuda.empty_cache()
            initialize(cfg)
            model = RgbModel(
                cfg, model_spec, allow_weights=pretrained, restore=False, root=root
            ).to("cuda")
            opt = optimizer_for_rgb_model(model, cfg)
            bn_cnt = int(model.bn_layer_count)

            items = []
            for r in train_rows[:bsz]:
                it = apply_rgb_transforms(
                    root,
                    cfg,
                    r,
                    index,
                    policy=policy.augment,
                    epoch=1,
                    force_branch="intact",
                    force_view="cropped",
                )
                it["joint"] = joint_id([r[a] for a in ATTRS], ATTRS)
                it["attributes"] = {a: VOCAB[a].index(r[a]) for a in ATTRS}
                it["sample_id"] = str(r["sample_id"])
                items.append(it)
            batch = default_collate(items)

            peak_gib = 0.0
            for pass_idx in range(2):
                if pass_idx == 1:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                stats = _run_epoch(
                    model,
                    [batch],
                    cfg,
                    model_spec,
                    policy,
                    epoch=1,
                    schedule_epochs=policy.cam_epochs,
                    joint_weights=w_joint,
                    optimizer=opt,
                    progress=None,
                    phase_label="train",
                )
                torch.cuda.synchronize()
                if pass_idx == 1 and stats["peak_cuda_bytes"]:
                    peak_gib = stats["peak_cuda_bytes"] / 2**30

            del model, opt, batch
            torch.cuda.empty_cache()
            return {
                "batch": bsz,
                "accumulation": accum,
                "effective_batch": bsz * accum,
                "peak_probe_vram_gib": round(peak_gib, 2),
                "bn_layer_count": bn_cnt,
                "bn_note": (
                    f"{bn_cnt} BatchNorm layers updated per microbatch of {bsz}"
                    if bn_cnt > 0
                    else "0 BatchNorm layers (LayerNorm/GroupNorm only)"
                ),
                "fallback_exception": "; ".join(exceptions) if exceptions else None,
                "probed_at": _utc(),
            }
        except torch.OutOfMemoryError as exc:
            exceptions.append(f"batch={bsz}x{accum} OOM: {exc}")
            torch.cuda.empty_cache()
            continue

    raise RuntimeError(
        f"model {model_spec.key} OOM across all batch candidates {candidates}: {exceptions}"
    )


def ensure_batch_policy(
    root: Path,
    selected: list[ModelSpec],
    policy: TrainingPolicy,
    train_rows: list[dict[str, object]],
    index: dict[str, object],
    *,
    results_base: Path | None = None,
    models_base: Path | None = None,
    persist: bool = True,
) -> dict[str, dict[str, object]]:
    """Resolve and persist safe batch policy per model without altering completed fits."""
    doc = load_batch_policy(root, results_base=results_base)
    models_map: dict[str, dict[str, object]] = dict(doc.get("models", {}))
    changed = False

    for spec in selected:
        _, _, res_dir = _model_dirs(root, spec, models_base=models_base, results_base=results_base)
        # Never alter an already-completed or already-started model's recorded policy!
        meta_p = res_dir / "metadata.json"
        if meta_p.is_file():
            saved_cfg = json.loads(meta_p.read_text())["identity"]["config"]["training"]
            models_map.setdefault(
                spec.key,
                {
                    "batch": int(saved_cfg["batch"]),
                    "accumulation": int(saved_cfg["accumulation"]),
                    "effective_batch": int(saved_cfg["batch"]) * int(saved_cfg["accumulation"]),
                    "preserved_from_existing_run": True,
                },
            )
            continue

        if policy.batch_override is not None or policy.accum_override is not None:
            b = int(policy.batch_override or DEFAULT_BATCH)
            a = int(policy.accum_override or max(1, policy.effective_batch // b))
            models_map[spec.key] = {
                "batch": b,
                "accumulation": a,
                "effective_batch": b * a,
                "override": True,
            }
            changed = True
            continue

        if spec.key in models_map:
            continue

        if torch.cuda.is_available():
            probed = _probe_model_batch_policy(
                root, spec, policy, train_rows, index, pretrained=False
            )
            models_map[spec.key] = probed
            changed = True
        else:
            models_map[spec.key] = {
                "batch": DEFAULT_BATCH,
                "accumulation": DEFAULT_ACCUM,
                "effective_batch": DEFAULT_BATCH * DEFAULT_ACCUM,
                "cpu_default": True,
            }
            changed = True

    if persist and changed:
        doc["schema"] = 1
        doc["effective_batch"] = int(policy.effective_batch)
        doc["models"] = models_map
        p = _batch_policy_path(root, results_base)
        p.parent.mkdir(parents=True, exist_ok=True)
        runs.put_json(p, doc)
    return models_map


def preflight(
    root: Path,
    *,
    selected_specs: list[ModelSpec] | None = None,
    require_gpu: bool = True,
    min_free_gib: float = 15.0,
    verify_weight_hashes: bool = True,
    auto_publish_split: bool = False,
) -> dict[str, object]:
    """Metadata-only preflight verifying burst-grouped split, native cache, weights, GPU, and disk."""
    root = Path(root).resolve()
    specs = selected_specs if selected_specs is not None else list(MODEL_SPECS)
    errors: list[str] = []

    profiler_ok = True
    try:
        import cProfile
        import profile as std_profile

        profiler_ok = bool(hasattr(std_profile, "Profile") and hasattr(cProfile, "Profile"))
    except (ImportError, AttributeError, OSError) as exc:
        profiler_ok = False
        errors.append(f"standard profiler import unsafe: {exc}")

    cuda_ok = torch.cuda.is_available()
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    if require_gpu and (not cuda_ok or not bf16_ok):
        errors.append("CUDA BF16 unavailable")

    rows, mapping, _, _, index, _, split_fp, audit = load_split_burst(
        root, auto_publish=auto_publish_split
    )
    index_fp = fingerprint(index)
    counts = Counter(mapping.values())
    if (
        counts["train"] != TARGET_TRAIN
        or counts["val"] != TARGET_VAL
        or counts["test"] != TARGET_TEST
    ):
        errors.append(f"unexpected burst-grouped split counts: {dict(counts)}")

    # Verify all 8 joint classes present in train and val (never inspect test labels!).
    for part in ("train", "val"):
        c_part = Counter(
            joint_id([r[a] for a in ATTRS], ATTRS)
            for r in rows
            if mapping.get(r["sample_id"]) == part
        )
        if len(c_part) != 8:
            errors.append(f"missing joint classes in {part}: {dict(c_part)}")

    # Count native mask failures strictly in dev (train / val).
    rdir = record_dir(root, "native_union_v1")
    dev_mask_failures = {"train": 0, "val": 0}
    for r in rows:
        part = mapping.get(r["sample_id"])
        if part in ("train", "val"):
            rec = json.loads((rdir / f"{r['sample_id']}.json").read_text())
            if rec["reason"]:
                dev_mask_failures[part] += 1

    all_weights = inspect_all_encoder_weights(root, specs=specs, verify_hash=verify_weight_hashes)
    selected_encoders = list(dict.fromkeys(s.encoder_key for s in specs))
    missing_selected = [k for k in selected_encoders if not all_weights[k]["available"]]
    missing_all = [k for k, info in all_weights.items() if not info["available"]]

    # Projected storage: 8 models x (~0.35 GiB safetensors + ~0.35 GiB best.pt + ~1.05 GiB last.pt) + 2 GiB
    projected_gib = round(len(specs) * 1.75 + 2.0, 2)
    free_gib = round(shutil.disk_usage(root).free / 2**30, 2)
    if free_gib < min_free_gib or free_gib < projected_gib:
        errors.append(
            f"insufficient disk space: free={free_gib} GiB, projected={projected_gib} GiB"
        )

    conf_ledger = confined(root, "outputs/confirmatory/access.jsonl")
    conf_events = len(conf_ledger.read_text().splitlines()) if conf_ledger.is_file() else 0

    return {
        "ok": not errors,
        "errors": errors,
        "profiler_import_safe": profiler_ok,
        "cuda": cuda_ok,
        "bf16": bf16_ok,
        "gpu": gpu_name,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "parent_split_fingerprint": PARENT_FINGERPRINT,
        "holdout_sha256": HOLDOUT_SHA256,
        "split_counts": dict(counts),
        "dev_mask_failures": dev_mask_failures,
        "native_index_sha256": index_fp,
        "encoder_weights": all_weights,
        "missing_selected_encoders": missing_selected,
        "missing_all_encoders": missing_all,
        "missing_fetch_commands": [all_weights[k]["fetch_command"] for k in missing_all],
        "free_gib": free_gib,
        "projected_storage_gib": projected_gib,
        "confirmatory_test_closed_events": conf_events,
        "test_accessed": False,
        "code_digest": code_digest(root),
        "split_audit": audit,
    }


def _per_sample_ce(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, object],
    attrs: list[str] | tuple[str, ...],
) -> torch.Tensor:
    terms = []
    for attr in attrs:
        z = outputs[attr].float()
        y = batch["attributes"][attr].to(device=z.device, dtype=torch.long)
        terms.append(F.cross_entropy(z, y, reduction="none"))
    return torch.stack(terms, dim=1).mean(dim=1)


def _write_epoch_log_csv(path: Path, history: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(EPOCH_CSV_FIELDS))
    writer.writeheader()
    for entry in history:
        tr = entry["train"]
        va = entry["val"]
        lrs = entry.get("learning_rates") or []
        lr_b = lrs[0] if len(lrs) >= 2 else entry.get("lr")
        lr_h = lrs[-1] if lrs else entry.get("lr")
        pk = tr.get("peak_cuda_bytes")
        tr_gates = (tr.get("seedra_gates") or {}).get("residual_gates") or {}
        va_pg = (va.get("seedra_gates") or {}).get("photo_gate_mean") or {}

        def _fmt_g(d: dict[str, object], k: str) -> str:
            v = d.get(k)
            return f"{float(v):.6f}" if v is not None else ""

        writer.writerow(
            {
                "epoch": entry["epoch"],
                "train_loss": round(float(tr["loss"]), 6),
                "train_cls_loss": round(float(tr["cls_loss"]), 6),
                "train_mask_loss": round(float(tr["mask_loss"]), 6),
                "train_cam_loss": round(float(tr["cam_loss"]), 6),
                "train_acc": round(float(tr["accuracy"]), 6),
                "train_macro_f1": round(float(tr["macro_f1"]), 6),
                "val_loss": round(float(va["loss"]), 6),
                "val_nll": round(float(va["nll"]), 6),
                "val_acc": round(float(va["accuracy"]), 6),
                "val_macro_f1": round(float(va["macro_f1"]), 6),
                "lr_backbone": f"{lr_b:.6e}" if lr_b is not None else "",
                "lr_head": f"{lr_h:.6e}" if lr_h is not None else "",
                "cam_decay": round(float(tr["cam_telemetry"]["decay"]), 6),
                "cam_signed_bg": round(float(tr["cam_telemetry"]["signed_bg_frac"]), 6),
                "cam_eligible": int(tr["cam_telemetry"]["eligible"]),
                "mask_iou": (
                    round(float(va["mask_metrics"]["mean_iou"]), 6)
                    if va["mask_metrics"]["mean_iou"] is not None
                    else ""
                ),
                "gate_license": _fmt_g(tr_gates, "license_status"),
                "gate_crop": _fmt_g(tr_gates, "crop_type"),
                "gate_quality": _fmt_g(tr_gates, "quality"),
                "val_photo_gate_license": _fmt_g(va_pg, "license_status"),
                "val_photo_gate_crop": _fmt_g(va_pg, "crop_type"),
                "val_photo_gate_quality": _fmt_g(va_pg, "quality"),
                "seconds": entry.get("seconds", ""),
                "peak_vram_gib": round(pk / 2**30, 3) if pk else "",
            }
        )
    with runs.atomic(path) as tmp:
        tmp.write_text(buf.getvalue(), encoding="utf-8")


def _run_epoch(
    model: RgbModel,
    batches,
    cfg: Config,
    model_spec: ModelSpec,
    policy: TrainingPolicy,
    *,
    epoch: int,
    schedule_epochs: int,
    joint_weights: torch.Tensor | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    progress: TrainingDashboard | None = None,
    phase_label: str = "train",
    max_batches: int | None = None,
    dilation_px: int | None = None,
) -> dict[str, object]:
    t = cfg.training
    device = t.device
    training = optimizer is not None
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train(training)
    started = time.monotonic()

    total_obj_sum = 0.0
    total_cls_sum = 0.0
    total_mask_sum = 0.0
    total_cam_sum = 0.0
    total_nll_sum = 0.0
    mask_elig_total = 0
    mask_iou_sum = 0.0
    mask_cov_sum = 0.0
    mask_by_view: dict[str, dict[str, float]] = {}

    cam_elig_total = 0
    cam_excl_total = 0
    cam_tiny_total = 0
    cam_signed_sum = 0.0
    cam_pos_sum = 0.0
    cam_ct_mass_sum = 0.0
    cam_bg_mass_sum = 0.0

    view_counts: Counter[str] = Counter()
    requested_view_counts: Counter[str] = Counter()
    branch_counts: Counter[str] = Counter()
    protected_by_actual_view: Counter[str] = Counter()
    protected_by_requested_view: Counter[str] = Counter()
    eligible_by_actual_view: Counter[str] = Counter()
    gate_sampled_counts = np.zeros(len(TRANSFORM_ORDER), dtype=np.int64)
    gate_effective_counts = np.zeros(len(TRANSFORM_ORDER), dtype=np.int64)
    eligible_no_tx = 0
    clip_vals: list[float] = []
    view_fallback_count = 0

    targets: list[int] = []
    preds: list[int] = []
    correct = 0
    fallbacks: dict[str, str] = {}
    steps = mass = 0
    total_batches = min(len(batches), max_batches) if max_batches is not None else len(batches)
    w_vec = (
        joint_weights.to(device=device, dtype=torch.float32) if joint_weights is not None else None
    )
    use_cam = bool(training and policy.cosine_cam)
    cam_decay_now = cosine_cam_decay(epoch, schedule_epochs) if use_cam else 0.0
    cam_active_now = bool(use_cam and cam_decay_now > 0.0)
    use_mask = bool(training and model_spec.mask_loss and policy.mask_loss)
    use_math_sdpa = bool(cam_active_now and model_spec.needs_math_sdpa_for_cam)
    use_quality_cf = bool(training and policy.augment.quality_cf_chroma)
    photo_gate_valid_rows: list[np.ndarray] = []
    photo_gate_invalid_n = 0

    cf_reason_counts: Counter[str] = Counter()
    cf_donor_quality_counts: Counter[str] = Counter()
    cf_donor_bucket_counts: Counter[str] = Counter()
    cf_donor_mode_counts: Counter[str] = Counter()
    cf_fallback_by_stratum: Counter[str] = Counter()
    cf_donor_stratum_counts: dict[str, dict[str, int]] = {}
    cf_applied_count = 0
    cf_same_q_count = 0
    cf_opp_q_count = 0
    cf_gamut_fracs: list[float] = []
    cf_delta_a_abs: list[float] = []
    cf_delta_b_abs: list[float] = []
    cf_orig_q_all_sum = 0.0
    cf_orig_q_paired_sum = 0.0
    cf_q_paired_sum = 0.0
    cf_orig_q_w_paired_sum = 0.0
    cf_q_w_paired_sum = 0.0
    cf_fwd_batches = 0
    cf_fwd_seconds = 0.0

    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(batches, 1):
            if max_batches is not None and batch_index > max_batches:
                break
            x = batch["image"].to(device, non_blocking=True)
            content = batch["content"].to(device, non_blocking=True)
            bsz = len(x)

            need_aux = bool(
                model_spec.head_type == "revised_seedra" or model_spec.mask_loss or cam_active_now
            )
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(t.precision == "bf16")):
                if need_aux:
                    out, aux = model(x, content, return_aux=True, use_math_sdpa=use_math_sdpa)
                else:
                    out = model(x, content, return_aux=False)
                    aux = {}
                if use_quality_cf:
                    ce_by_attr = {
                        attr: F.cross_entropy(
                            out[attr].float(),
                            batch["attributes"][attr].to(device=device, dtype=torch.long),
                            reduction="none",
                        )
                        for attr in cfg.model.attributes
                    }
                    orig_q_ce = ce_by_attr["quality"]
                    cf_orig_q_all_sum += float(orig_q_ce.detach().sum().item())
                    cf_valid_t = batch["cf_valid"].to(dtype=torch.bool)
                    cf_idx = torch.nonzero(cf_valid_t, as_tuple=False).squeeze(1)
                    if cf_idx.numel() > 0:
                        cf_x = batch["cf_image"][cf_idx].to(device, non_blocking=True)
                        cf_content = content[cf_idx]
                        t_cf0 = time.monotonic()
                        cf_out = model(cf_x, cf_content, return_aux=False)
                        cf_y_q = batch["attributes"]["quality"].to(device=device, dtype=torch.long)[
                            cf_idx
                        ]
                        cf_q_ce = F.cross_entropy(
                            cf_out["quality"].float(), cf_y_q, reduction="none"
                        )
                        cf_fwd_seconds += time.monotonic() - t_cf0
                        cf_fwd_batches += 1
                        qual_mixed = orig_q_ce.clone()
                        qual_mixed[cf_idx] = 0.5 * orig_q_ce[cf_idx] + 0.5 * cf_q_ce
                        cf_orig_q_paired_sum += float(orig_q_ce[cf_idx].detach().sum().item())
                        cf_q_paired_sum += float(cf_q_ce.detach().sum().item())
                        if w_vec is not None:
                            w_cf = w_vec[batch["joint"].to(device=device, dtype=torch.long)[cf_idx]]
                            cf_orig_q_w_paired_sum += float(
                                (orig_q_ce[cf_idx].detach() * w_cf).sum().item()
                            )
                            cf_q_w_paired_sum += float((cf_q_ce.detach() * w_cf).sum().item())
                    else:
                        qual_mixed = orig_q_ce
                    ce_vec = (
                        ce_by_attr["license_status"] + ce_by_attr["crop_type"] + qual_mixed
                    ) / 3.0
                else:
                    ce_vec = _per_sample_ce(out, batch, cfg.model.attributes)

            if training and w_vec is not None:
                y_joint = batch["joint"].to(device=device, dtype=torch.long)
                cls_vec = ce_vec * w_vec[y_joint]
            else:
                cls_vec = ce_vec
            cls_sum = cls_vec.sum()

            # Mask supervision (models with mask_loss during training; post-hoc agreement telemetry during val).
            mask_term_sum = cls_sum * 0.0
            if model_spec.mask_loss and aux.get("mask_logits") is not None:
                if use_mask:
                    m_loss, m_stats = mask_supervision_loss(
                        aux["mask_logits"], batch["support"], content, batch["mask_valid"]
                    )
                    if m_stats["eligible"] > 0:
                        mask_term_sum = 0.1 * m_loss * bsz
                        mask_elig_total += int(m_stats["eligible"])
                        mask_iou_sum += float(m_stats["iou"]) * int(m_stats["eligible"])
                        mask_cov_sum += float(m_stats["coverage"]) * int(m_stats["eligible"])
                    else:
                        mask_term_sum = m_loss * 0.0
                elif not training and "eval_support" in batch:
                    with torch.no_grad():
                        _, m_stats = mask_supervision_loss(
                            aux["mask_logits"],
                            batch["eval_support"],
                            content,
                            batch["eval_mask_valid"],
                        )
                        if m_stats["eligible"] > 0:
                            mask_elig_total += int(m_stats["eligible"])
                            mask_iou_sum += float(m_stats["iou"]) * int(m_stats["eligible"])
                            mask_cov_sum += float(m_stats["coverage"]) * int(m_stats["eligible"])

                if "actual_view" in batch:
                    sup_key = "support" if training else "eval_support"
                    mv_key = "mask_valid" if training else "eval_mask_valid"
                    if sup_key in batch and mv_key in batch:
                        with torch.no_grad():
                            mp = aux["mask_probs"].detach()
                            c_s0 = aux["content_s0"].detach()
                            t_s0 = F.interpolate(
                                batch[sup_key].to(device=device, dtype=torch.float32),
                                size=mp.shape[-2:],
                                mode="area",
                            )
                            mvs = batch[mv_key].tolist()
                            for i_s, vw in enumerate(batch["actual_view"]):
                                if not mvs[i_s]:
                                    continue
                                cm = c_s0[i_s] > 0.5
                                cm_sum = float(cm.sum().item())
                                if cm_sum < 1.0:
                                    continue
                                pb = (mp[i_s] >= 0.5) & cm
                                tb = (t_s0[i_s] >= 0.5) & cm
                                inter = float((pb & tb).sum().item())
                                union = float((pb | tb).sum().item())
                                rec_v = mask_by_view.setdefault(
                                    str(vw), {"n": 0.0, "iou_sum": 0.0, "cov_sum": 0.0}
                                )
                                rec_v["n"] += 1.0
                                rec_v["iou_sum"] += inter / max(1.0, union)
                                rec_v["cov_sum"] += float(pb.sum().item()) / cm_sum

            if (
                model_spec.head_type == "revised_seedra"
                and aux.get("photo_gates") is not None
                and aux.get("photo_valid") is not None
            ):
                with torch.no_grad():
                    pv = aux["photo_valid"].detach().cpu()
                    pg = aux["photo_gates"].detach().float().cpu().numpy()
                    v_mask = pv.numpy().astype(bool)
                    if v_mask.any():
                        photo_gate_valid_rows.append(pg[v_mask])
                    photo_gate_invalid_n += int((~v_mask).sum())

            # Cosine-decayed view-conditioned Grad-CAM penalty (all 8 models during training;
            # strictly inactive with exact 0.0 coefficient from epoch >= schedule_epochs onward).
            cam_term_sum = cls_sum * 0.0
            if cam_active_now:
                lam_list = [
                    view_cam_lambda(epoch, str(v), schedule_epochs) for v in batch["actual_view"]
                ]
                lam_vec = torch.tensor(lam_list, device=device, dtype=torch.float32)
                active_m = lam_vec > 0.0
                cam_per, _, cam_tel = gradcam_bg_penalty_per_sample(
                    out,
                    aux["feats"],
                    batch["attributes"],
                    content,
                    batch["support"],
                    batch["mask_valid"],
                    cfg.model.attributes,
                    cam_layout=aux.get("cam_layout"),
                    active_mask=active_m,
                    dilation_px=dilation_px,
                    create_graph=True,
                    use_math_sdpa=use_math_sdpa,
                )
                cam_term_sum = (lam_vec * cam_per).sum()
                n_el = int(cam_tel["eligible"])
                cam_elig_total += n_el
                cam_excl_total += int(cam_tel["excluded"])
                cam_tiny_total += int(cam_tel["tiny_mass_count"])
                if n_el > 0:
                    cam_signed_sum += float(cam_tel["signed_bg_frac"]) * n_el
                    cam_pos_sum += float(cam_tel["pos_bg_frac"]) * n_el
                    cam_ct_mass_sum += float(cam_tel["content_mass"]) * n_el
                    cam_bg_mass_sum += float(cam_tel["bg_mass"]) * n_el

            obj_sum = cls_sum + mask_term_sum + cam_term_sum
            if not torch.isfinite(obj_sum):
                raise ValueError(f"nonfinite objective in {model_spec.key} epoch {epoch}")

            if training:
                obj_sum.backward()
                mass += bsz
                if batch_index % t.accumulation == 0 or batch_index == total_batches:
                    params = [p for p in model.parameters() if p.grad is not None]
                    for p in params:
                        p.grad.div_(mass)
                    torch.nn.utils.clip_grad_norm_(params, t.clip, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    mass = 0
                    steps += 1

            total_obj_sum += float(obj_sum.detach().item())
            total_cls_sum += float(cls_sum.detach().item())
            total_mask_sum += float(mask_term_sum.detach().item())
            total_cam_sum += float(cam_term_sum.detach().item())

            if "view_fallback" in batch:
                view_fallback_count += int(batch["view_fallback"].sum().item())

            if training:
                req_views = batch.get("requested_view", batch["actual_view"])
                for rvw, vw, intact in zip(
                    req_views,
                    batch["actual_view"],
                    batch["protected_intact"].tolist(),
                    strict=True,
                ):
                    rvw_s = str(rvw)
                    vw_s = str(vw)
                    requested_view_counts[rvw_s] += 1
                    view_counts[vw_s] += 1
                    if intact:
                        protected_by_actual_view[vw_s] += 1
                        protected_by_requested_view[rvw_s] += 1
                        branch_counts[f"protected_{vw_s}"] += 1
                    else:
                        eligible_by_actual_view[vw_s] += 1
                        branch_counts[f"eligible_{vw_s}"] += 1
                if "gate_sampled" in batch:
                    gate_sampled_counts += batch["gate_sampled"].sum(dim=0).numpy()
                    gate_effective_counts += batch["gate_effective"].sum(dim=0).numpy()
                if "no_transform_applied" in batch:
                    eligible_no_tx += int(batch["no_transform_applied"].sum().item())
                if "clip_frac" in batch:
                    clip_vals.extend(float(v) for v in batch["clip_frac"].tolist())
                if use_quality_cf and "cf_valid" in batch:
                    modes_b = batch.get("cf_donor_sampling_mode", [""] * len(batch["cf_valid"]))
                    buckets_b = batch.get("cf_donor_bucket", [""] * len(batch["cf_valid"]))
                    for is_v, rsn, dq, same_q, strat, gf, da, db, dmode, dbuck in zip(
                        batch["cf_valid"].tolist(),
                        batch["cf_reason"],
                        batch["cf_donor_quality"],
                        batch["cf_donor_same_quality"].tolist(),
                        batch["cf_stratum"],
                        batch["cf_gamut_compressed_frac"].tolist(),
                        batch["cf_delta_a"].tolist(),
                        batch["cf_delta_b"].tolist(),
                        modes_b,
                        buckets_b,
                        strict=True,
                    ):
                        cf_reason_counts[str(rsn)] += 1
                        if is_v:
                            cf_applied_count += 1
                            dq_s = str(dq)
                            strat_s = str(strat)
                            dm_s = str(dmode) or "uniform"
                            db_s = str(dbuck) or "uniform"
                            cf_donor_quality_counts[dq_s] += 1
                            cf_donor_mode_counts[dm_s] += 1
                            cf_donor_bucket_counts[db_s] += 1
                            if dm_s != "color_balanced":
                                cf_fallback_by_stratum[strat_s] += 1
                            st_rec = cf_donor_stratum_counts.setdefault(
                                strat_s, {"good": 0, "bad": 0}
                            )
                            if dq_s in st_rec:
                                st_rec[dq_s] += 1
                            if same_q:
                                cf_same_q_count += 1
                            else:
                                cf_opp_q_count += 1
                            cf_gamut_fracs.append(float(gf))
                            cf_delta_a_abs.append(abs(float(da)))
                            cf_delta_b_abs.append(abs(float(db)))

            probs_out = probabilities(out, cfg.model.attributes)
            y_joint_t = batch["joint"].to(device=device, dtype=torch.long)
            p_true = probs_out["joint"].gather(1, y_joint_t[:, None]).squeeze(1).clamp_min(1e-15)
            total_nll_sum += float((-p_true.log()).sum().detach().cpu().item())

            batch_targets = batch["joint"].tolist()
            batch_preds = probs_out["prediction"].detach().cpu().tolist()
            targets.extend(batch_targets)
            preds.extend(batch_preds)
            correct += sum(p == y for p, y in zip(batch_preds, batch_targets, strict=True))
            n_seen = len(targets)
            if progress is not None:
                if training:
                    progress.set_components(
                        total_cls_sum / n_seen,
                        total_mask_sum / n_seen,
                        total_cam_sum / n_seen,
                        total_obj_sum / n_seen,
                    )
                progress.batch(
                    phase_label,
                    batch_index,
                    total_batches,
                    n_seen,
                    total_obj_sum,
                    correct,
                    steps,
                    optimizer,
                )
            fallbacks.update(
                {str(i): str(r) for i, r in zip(batch["sample_id"], batch["fallback"]) if r}
            )

    n = max(1, len(targets))
    elapsed = max(1e-6, time.monotonic() - started)
    labels = list(range(2 ** len(cfg.model.attributes)))
    attr_scores = {}
    for bit, attr in enumerate(reversed(cfg.model.attributes)):
        actual = (np.asarray(targets) >> bit) & 1
        predicted = (np.asarray(preds) >> bit) & 1
        attr_scores[attr] = classification(actual, predicted, 2)

    elig_branch_n = sum(v for k, v in branch_counts.items() if k.startswith("eligible_"))
    stats: dict[str, object] = {
        "loss": total_obj_sum / n,
        "cls_loss": total_cls_sum / n,
        "mask_loss": total_mask_sum / n,
        "cam_loss": total_cam_sum / n,
        "nll": total_nll_sum / n,
        "accuracy": float(np.mean(np.equal(preds, targets))),
        "macro_f1": float(
            f1_score(targets, preds, labels=labels, average="macro", zero_division=0)
        ),
        "attributes_from_joint": attr_scores,
        "samples": len(targets),
        "batches": total_batches,
        "optimizer_steps": steps,
        "seconds": round(elapsed, 3),
        "samples_per_second": round(len(targets) / elapsed, 2),
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated()
            if (device == "cuda" and torch.cuda.is_available())
            else None
        ),
        "peak_cuda_reserved_bytes": (
            torch.cuda.max_memory_reserved()
            if (device == "cuda" and torch.cuda.is_available())
            else None
        ),
        "fallback_count": len(fallbacks),
        "view_fallback_count": view_fallback_count,
        "mask_metrics": {
            "eligible": mask_elig_total,
            "mean_iou": (mask_iou_sum / mask_elig_total) if mask_elig_total else None,
            "mean_coverage": (mask_cov_sum / mask_elig_total) if mask_elig_total else None,
            "by_view": {
                vw: {
                    "n": int(d["n"]),
                    "mean_iou": round(d["iou_sum"] / max(1.0, d["n"]), 4),
                    "mean_coverage": round(d["cov_sum"] / max(1.0, d["n"]), 4),
                }
                for vw, d in sorted(mask_by_view.items())
            },
        },
        "cam_telemetry": {
            "active": bool(cam_active_now),
            "decay": float(cam_decay_now),
            "eligible": cam_elig_total,
            "excluded": cam_excl_total,
            "tiny_mass_count": cam_tiny_total,
            "signed_bg_frac": (cam_signed_sum / cam_elig_total) if cam_elig_total else 0.0,
            "pos_bg_frac": (cam_pos_sum / cam_elig_total) if cam_elig_total else 0.0,
            "content_mass": (cam_ct_mass_sum / cam_elig_total) if cam_elig_total else 0.0,
            "bg_mass": (cam_bg_mass_sum / cam_elig_total) if cam_elig_total else 0.0,
        },
        "seedra_gates": None,
    }
    if model_spec.head_type == "revised_seedra" and model.readout is not None:
        pg_arr = (
            np.concatenate(photo_gate_valid_rows, axis=0)
            if photo_gate_valid_rows
            else np.empty((0, len(cfg.model.attributes)), dtype=np.float32)
        )
        inactive_attrs = model.readout.inactive_gate_attrs()
        stats["seedra_gates"] = {
            "residual_gates": {
                a: (round(v, 6) if v is not None else None)
                for a, v in model.readout.effective_residual_gates().items()
            },
            "photo_valid_count": len(pg_arr),
            "photo_invalid_count": int(photo_gate_invalid_n),
            "photo_gate_mean": {
                a: (
                    None
                    if (a in inactive_attrs or not len(pg_arr))
                    else round(float(pg_arr[:, i].mean()), 6)
                )
                for i, a in enumerate(cfg.model.attributes)
            },
            "photo_gate_std": {
                a: (
                    None
                    if (a in inactive_attrs or not len(pg_arr))
                    else round(float(pg_arr[:, i].std()), 6)
                )
                for i, a in enumerate(cfg.model.attributes)
            },
            **(
                {"disabled_quality_paths": list(model.readout.disabled_quality_paths())}
                if model.readout.disabled_quality_paths()
                else {}
            ),
        }
    if training:
        stats["sampler_audit"] = {
            "policy": "crop_first_view_then_independent_protection",
            "branch_counts": dict(sorted(branch_counts.items())),
            "requested_view_counts": dict(sorted(requested_view_counts.items())),
            "actual_view_counts": dict(sorted(view_counts.items())),
            "protected_by_actual_view": {
                k: int(protected_by_actual_view[k]) for k in ("original", "cropped", "segmented")
            },
            "protected_by_requested_view": {
                k: int(protected_by_requested_view[k]) for k in ("original", "cropped", "segmented")
            },
            "eligible_by_actual_view": {
                k: int(eligible_by_actual_view[k]) for k in ("original", "cropped", "segmented")
            },
            "eligible_branch_total": int(elig_branch_n),
            "eligible_no_transform_count": int(eligible_no_tx),
            "effectively_transformed_count": int(elig_branch_n - eligible_no_tx),
            "view_fallback_count": int(view_fallback_count),
            "mean_clip_frac": float(np.mean(clip_vals)) if clip_vals else 0.0,
            "max_clip_frac": float(np.max(clip_vals)) if clip_vals else 0.0,
            "gates_sampled": {
                k: int(gate_sampled_counts[i]) for i, k in enumerate(TRANSFORM_ORDER)
            },
            "gates_effective": {
                k: int(gate_effective_counts[i]) for i, k in enumerate(TRANSFORM_ORDER)
            },
            "gates_sampled_rate_on_eligible": {
                k: round(float(gate_sampled_counts[i]) / max(1, elig_branch_n), 4)
                for i, k in enumerate(TRANSFORM_ORDER)
            },
            "gates_effective_rate_on_eligible": {
                k: round(float(gate_effective_counts[i]) / max(1, elig_branch_n), 4)
                for i, k in enumerate(TRANSFORM_ORDER)
            },
        }
        if use_quality_cf:
            n_app = max(1, cf_applied_count)
            skip_reasons = {
                k: int(v) for k, v in sorted(cf_reason_counts.items()) if k != "applied"
            }
            orig_q_paired = (cf_orig_q_paired_sum / cf_applied_count) if cf_applied_count else None
            cf_q_paired = (cf_q_paired_sum / cf_applied_count) if cf_applied_count else None
            stats["quality_cf_telemetry"] = {
                "enabled": True,
                "donor_sampling_policy": policy.augment.quality_cf_donor_sampling,
                "total_samples": len(targets),
                "eligible_applied": cf_applied_count,
                "eligible_rate": round(cf_applied_count / n, 6),
                "skipped_total": len(targets) - cf_applied_count,
                "skipped_by_reason": skip_reasons,
                "donor_sampling_mode_counts": dict(sorted(cf_donor_mode_counts.items())),
                "donor_bucket_counts": dict(sorted(cf_donor_bucket_counts.items())),
                "fallback_by_stratum": dict(sorted(cf_fallback_by_stratum.items())),
                "donor_quality_counts": {
                    "good": int(cf_donor_quality_counts.get("good", 0)),
                    "bad": int(cf_donor_quality_counts.get("bad", 0)),
                },
                "donor_good_fraction": round(cf_donor_quality_counts.get("good", 0) / n_app, 6)
                if cf_applied_count
                else None,
                "donor_same_quality_count": int(cf_same_q_count),
                "donor_opposite_quality_count": int(cf_opp_q_count),
                "donor_same_quality_fraction": round(cf_same_q_count / n_app, 6)
                if cf_applied_count
                else None,
                "donor_by_stratum": {
                    k: dict(v) for k, v in sorted(cf_donor_stratum_counts.items())
                },
                "gamut_compressed_samples": int(sum(1 for g in cf_gamut_fracs if g > 0.0)),
                "gamut_compressed_fg_frac_mean": round(float(np.mean(cf_gamut_fracs)), 6)
                if cf_gamut_fracs
                else 0.0,
                "gamut_compressed_fg_frac_max": round(float(np.max(cf_gamut_fracs)), 6)
                if cf_gamut_fracs
                else 0.0,
                "delta_a_abs_mean": round(float(np.mean(cf_delta_a_abs)), 4)
                if cf_delta_a_abs
                else 0.0,
                "delta_b_abs_mean": round(float(np.mean(cf_delta_b_abs)), 4)
                if cf_delta_b_abs
                else 0.0,
                "orig_quality_ce_all_mean": round(cf_orig_q_all_sum / n, 6),
                "orig_quality_ce_paired_mean": round(orig_q_paired, 6)
                if orig_q_paired is not None
                else None,
                "cf_quality_ce_paired_mean": round(cf_q_paired, 6)
                if cf_q_paired is not None
                else None,
                "cf_minus_orig_quality_ce": round(cf_q_paired - orig_q_paired, 6)
                if (cf_q_paired is not None and orig_q_paired is not None)
                else None,
                "orig_quality_ce_weighted_paired_mean": round(
                    cf_orig_q_w_paired_sum / cf_applied_count, 6
                )
                if (cf_applied_count and w_vec is not None)
                else None,
                "cf_quality_ce_weighted_paired_mean": round(cf_q_w_paired_sum / cf_applied_count, 6)
                if (cf_applied_count and w_vec is not None)
                else None,
                "cf_forward_batches": int(cf_fwd_batches),
                "cf_forward_seconds": round(float(cf_fwd_seconds), 3),
            }
    return stats


def _atomic_save_ckpt(
    path: Path, payload: dict[str, object], pending_path: Path | None = None
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with runs.atomic(path) as tmp:
        torch.save(payload, tmp)
        digest = file_hash(tmp)
        if pending_path is not None:
            runs.put_json(pending_path, {"last": digest, "epoch": payload["epoch"]})
    return digest


def train_model(
    root: Path,
    model_spec: ModelSpec,
    *,
    policy: TrainingPolicy | None = None,
    cfg: Config | None = None,
    rows: list[dict[str, object]] | None = None,
    mapping: dict[str, str] | None = None,
    manifest_sha: str | None = None,
    split_fp: str | None = None,
    index: dict[str, object] | None = None,
    batch_entry: dict[str, object] | None = None,
    queue_index: int = 1,
    queue_total: int = 8,
    allow_weights: bool = True,
    stop_after: int | None = None,
    max_batches: int | None = None,
    schedule_epochs: int | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    progress_factory=TrainingDashboard,
    console=None,
    require_resume: bool = False,
    campaign_id: str = CAMPAIGN_ID,
    extra_train: dict[str, object] | None = None,
) -> dict[str, object]:
    """Train or atomically resume one model, exporting HF bundle + structured results."""
    root = Path(root).resolve()
    pol = policy if policy is not None else TrainingPolicy()

    if rows is None or mapping is None or manifest_sha is None or split_fp is None or index is None:
        rows, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    index_fp = fingerprint(index)

    if cfg is None:
        b = int(batch_entry["batch"]) if batch_entry else int(pol.batch_override or DEFAULT_BATCH)
        a = (
            int(batch_entry["accumulation"])
            if batch_entry
            else int(pol.accum_override or DEFAULT_ACCUM)
        )
        cfg = build_model_config(
            root,
            model_spec,
            batch=b,
            accumulation=a,
            epochs=pol.epochs,
            patience=pol.patience,
            size=pol.size,
            view="cropped",
            seed=pol.seed,
            workers=pol.workers,
            lr=pol.head_lr,
            backbone_lr=pol.backbone_lr,
            pretrained=allow_weights,
        )

    train_ids = {sid for sid, p in mapping.items() if p == "train"}
    val_ids = {sid for sid, p in mapping.items() if p == "val"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids),
        key=lambda r: str(r["sample_id"]),
    )
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_ids),
        key=lambda r: str(r["sample_id"]),
    )
    if not train_rows or not val_rows:
        raise ValueError(f"empty train/val rows for model {model_spec.key}")

    train_index = index
    extra_ident: dict[str, object] | None = None
    if extra_train is not None:
        from seedra.data.extra_train import attach_extra_index

        extra_rows = list(extra_train["rows"])
        extra_cache = extra_train["cache"]
        extra_ident = dict(extra_train["identity"])
        if not extra_rows:
            raise ValueError("extra_train bundle contains 0 rows")
        bad_part = [str(r["sample_id"]) for r in extra_rows if r.get("partition") != "train"]
        if bad_part:
            raise ValueError(f"extra_train rows may enter training only (rejected: {bad_part[:3]})")
        extra_ids = {str(r["sample_id"]) for r in extra_rows}
        overlap = extra_ids & set(mapping)
        if overlap:
            raise ValueError(
                f"extra_train sample_ids overlap existing split partitions: {sorted(overlap)[:3]}"
            )
        if not extra_ids.issubset(set(extra_cache["records"])):
            raise ValueError("extra_train sample_ids missing from verified isolated extra cache")
        train_ids = train_ids | extra_ids
        train_rows = sorted(train_rows + extra_rows, key=lambda r: str(r["sample_id"]))
        train_index = attach_extra_index(index, extra_cache)

    ident = _model_identity(
        root,
        cfg,
        model_spec,
        pol,
        manifest_sha,
        split_fp,
        index_fp,
        campaign_id=campaign_id,
        extra_train=extra_ident,
    )
    ident_fp = fingerprint(ident)
    hf_dir, ckpt_dir, res_dir = _model_dirs(
        root, model_spec, models_base=models_base, results_base=results_base
    )
    hf_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    meta_path = res_dir / "metadata.json"
    last_pt = ckpt_dir / "last.pt"
    best_pt = ckpt_dir / "best.pt"
    pending_path = res_dir / "pending_epoch.json"
    rid = f"{model_spec.key}-{ident_fp[:12]}"

    with runs.lock(res_dir):
        if meta_path.is_file():
            saved_meta = json.loads(meta_path.read_text())
            if saved_meta.get("identity") != ident:
                raise ValueError(
                    f"model {model_spec.key} incompatible resume: split, training/augment policy, "
                    f"source, cache, or weight identity changed; refusing silent restart"
                )
            st = (
                json.loads((res_dir / "state.json").read_text())
                if (res_dir / "state.json").is_file()
                else {"status": "created"}
            )
            if st.get("status") == "completed":
                arts = json.loads((res_dir / "artifacts.json").read_text())
                if not best_pt.is_file() or file_hash(best_pt) != arts.get("best"):
                    raise ValueError(f"completed model {model_spec.key} best.pt digest mismatch")
                return {
                    "order": model_spec.order,
                    "key": model_spec.key,
                    "display_name": model_spec.display_name,
                    "id": saved_meta["id"],
                    "status": "already completed",
                    "best_epoch": st.get("best_epoch"),
                    "best_checkpoint": str(best_pt),
                    "hf_model_dir": str(hf_dir),
                    "results_dir": str(res_dir),
                }
            rid = saved_meta["id"]
            resume = last_pt.is_file()
        else:
            if require_resume:
                raise ValueError(f"model {model_spec.key} has no existing run to resume")
            if allow_weights and cfg.model.pretrained:
                wchk = check_encoder_weights(root, model_spec.encoder_key, verify_hash=True)
                if not wchk["available"]:
                    raise FileNotFoundError(
                        f"Missing or invalid pinned weights for {model_spec.key} "
                        f"({model_spec.encoder_key}: {wchk['reason']}). "
                        f"Fetch them with:\n  {wchk['fetch_command']}"
                    )
            meta = {
                "schema": 2,
                "id": rid,
                "order": model_spec.order,
                "key": model_spec.key,
                "display_name": model_spec.display_name,
                "created": _utc(),
                "fingerprint": ident_fp,
                "identity": ident,
                "paths": {
                    "hf_model_dir": str(hf_dir),
                    "best_checkpoint": str(best_pt),
                    "last_checkpoint": str(last_pt),
                    "results_dir": str(res_dir),
                },
            }
            runs.put_json(meta_path, meta)
            runs.state(res_dir, "created")
            resume = False

        if require_resume and not resume:
            raise ValueError(f"model {model_spec.key} has no committed last.pt to resume")

        initialize(cfg)
        model = RgbModel(
            cfg,
            model_spec,
            allow_weights=(allow_weights and not resume),
            restore=resume,
            root=root,
        ).to(cfg.training.device)
        opt = optimizer_for_rgb_model(model, cfg)

        batches_per_epoch = math.ceil(len(train_rows) / cfg.training.batch)
        if max_batches is not None:
            batches_per_epoch = min(batches_per_epoch, max_batches)
        steps_per_epoch = math.ceil(batches_per_epoch / cfg.training.accumulation)
        sched, _, _ = make_cosine_lr_scheduler(opt, cfg, steps_per_epoch)
        joint_w = (
            compute_joint_class_weights(train_rows, cfg.model.attributes)
            if pol.class_weights
            else None
        )

        # Write clean per-model config.yaml (matching pearl / bangla-gamba layout).
        cfg_yaml_doc = {
            "run_id": rid,
            "campaign": campaign_id,
            "training_seed": int(cfg.training.seed),
            "model_spec": model_spec.to_dict(),
            "bn_layer_count": int(model.bn_layer_count),
            "cam_layout": model.cam_layout,
            "split_version": SPLIT_VERSION,
            "split_fingerprint": split_fp,
            "split_provenance": split_provenance_record(cfg, split_fp),
            "train_sample_count": len(train_rows),
            "val_sample_count": len(val_rows),
            "steps_per_epoch": int(steps_per_epoch),
            "joint_class_weights": (
                [round(float(w), 6) for w in joint_w.tolist()] if joint_w is not None else None
            ),
            "training_policy": pol.to_dict(),
            "view_cam_base": VIEW_CAM_BASE,
            **({"extra_train": extra_ident} if extra_ident is not None else {}),
            "config": cfg.model_dump(),
        }
        with runs.atomic(res_dir / "config.yaml") as tmp:
            tmp.write_text(yaml.safe_dump(cfg_yaml_doc, sort_keys=False), encoding="utf-8")
        fg_chroma_donor_bank = (
            build_fg_chroma_donor_bank(
                root,
                cfg.data.cache_version,
                train_rows,
                allowed_train_ids=train_ids,
                forbidden_ids={sid for sid, p in mapping.items() if p != "train"},
            )
            if pol.augment.quality_cf_chroma
            else None
        )
        eff_cam_epochs = schedule_epochs if schedule_epochs is not None else pol.cam_epochs

        history: list[dict[str, object]] = []
        best_f1 = -1.0
        best_acc = -1.0
        best_epoch = 0
        digests: dict[str, str] = {}

        if resume:
            allowed: set[str] = set()
            for name in ("artifacts.json", "pending_epoch.json"):
                p = res_dir / name
                if p.is_file():
                    d = json.loads(p.read_text()).get("last")
                    if d:
                        allowed.add(d)
            last_sha = file_hash(last_pt)
            if last_sha not in allowed:
                raise ValueError(f"model {model_spec.key} last.pt digest mismatch")
            ck = torch.load(last_pt, map_location="cpu", weights_only=True)
            if ck.get("identity") != ident or ck.get("id") != rid:
                raise ValueError(f"model {model_spec.key} last.pt identity mismatch")
            model.load_state_dict(ck["model"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            if ck.get("scheduler") is not None:
                sched.load_state_dict(ck["scheduler"])
            history = ck["history"]
            best_f1 = float(ck["best_f1"])
            best_acc = float(ck["best_acc"])
            best_epoch = int(ck["best_epoch"])
            digests["last"] = last_sha
            if best_epoch == len(history) and best_epoch > 0:
                digests["best"] = _atomic_save_ckpt(
                    best_pt,
                    {
                        "schema": 1,
                        "id": rid,
                        "role": "best",
                        "model_key": model_spec.key,
                        "config": cfg.model_dump(),
                        "identity": ident,
                        "epoch": best_epoch,
                        "model": model.state_dict(),
                    },
                )
                hf_info = save_hf_model(
                    model,
                    model_spec,
                    cfg,
                    hf_dir,
                    best_epoch=best_epoch,
                    split_version=SPLIT_VERSION,
                    split_fingerprint=split_fp,
                    augment_policy=pol.to_dict(),
                )
                digests["hf_safetensors"] = hf_info["model_safetensors_sha256"]
            elif best_epoch > 0:
                digests["best"] = ck["previous_best_hash"]
                if not best_pt.is_file() or file_hash(best_pt) != digests["best"]:
                    raise ValueError(f"model {model_spec.key} previous best.pt digest mismatch")
            runs.put_json(res_dir / "artifacts.json", digests)
            runs.put_json(res_dir / "history.json", history)
            _write_epoch_log_csv(res_dir / "epoch_log.csv", history)
            runs.restore_rng(ck["rng"])

        runs.state(res_dir, "running", resumed=resume, start_epoch=len(history) + 1)
        progress = None
        try:
            if progress_factory is not None:
                progress = progress_factory(
                    cfg,
                    rid,
                    context={"key": model_spec.key, "order": model_spec.order},
                    root=root,
                    model_spec=model_spec,
                    queue_index=queue_index,
                    queue_total=queue_total,
                    epochs_done=len(history),
                    history=history,
                    console=console,
                )

            stopped_by_patience = False
            for index_ep in range(len(history), cfg.training.epochs):
                if (
                    history
                    and best_epoch > 0
                    and (len(history) - best_epoch) >= cfg.training.patience
                ):
                    stopped_by_patience = True
                    break
                epoch = index_ep + 1
                ep_start = time.monotonic()
                if progress is not None:
                    progress.epoch_start(epoch)

                tr_loader = make_rgb_loader(
                    root,
                    cfg,
                    train_rows,
                    "train",
                    policy=pol.augment,
                    epoch_index=index_ep,
                    index=train_index,
                    allowed_ids=train_ids,
                    fg_chroma_donor_bank=fg_chroma_donor_bank,
                )
                tr = _run_epoch(
                    model,
                    tr_loader,
                    cfg,
                    model_spec,
                    pol,
                    epoch=epoch,
                    schedule_epochs=eff_cam_epochs,
                    joint_weights=joint_w,
                    optimizer=opt,
                    scheduler=sched,
                    progress=progress,
                    phase_label="train",
                    max_batches=max_batches,
                )
                del tr_loader

                if progress is not None:
                    progress.phase("val")
                va_loader = make_rgb_loader(
                    root,
                    cfg,
                    val_rows,
                    "val",
                    policy=AugmentPolicy(mixed_views=False),
                    epoch_index=0,
                    index=index,
                    allowed_ids=val_ids,
                )
                va = _run_epoch(
                    model,
                    va_loader,
                    cfg,
                    model_spec,
                    pol,
                    epoch=epoch,
                    schedule_epochs=eff_cam_epochs,
                    joint_weights=None,
                    optimizer=None,
                    scheduler=None,
                    progress=progress,
                    phase_label="val",
                    max_batches=max_batches,
                )
                del va_loader

                history.append(
                    {
                        "epoch": epoch,
                        "train": tr,
                        "val": va,
                        "lr": opt.param_groups[0]["lr"],
                        "learning_rates": [g["lr"] for g in opt.param_groups],
                        "seconds": round(time.monotonic() - ep_start, 3),
                    }
                )
                # Strict selection order: val joint macro-F1 -> val joint accuracy -> earliest epoch.
                if (va["macro_f1"], va["accuracy"]) > (best_f1, best_acc):
                    best_f1 = float(va["macro_f1"])
                    best_acc = float(va["accuracy"])
                    best_epoch = epoch

                if progress is not None:
                    progress.phase("checkpoint")

                prev_best_hash = digests.get("best")
                digests["last"] = _atomic_save_ckpt(
                    last_pt,
                    {
                        "schema": 1,
                        "id": rid,
                        "role": "last",
                        "model_key": model_spec.key,
                        "config": cfg.model_dump(),
                        "identity": ident,
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": None,
                        "rng": runs.rng_state(),
                        "history": history,
                        "best_f1": best_f1,
                        "best_acc": best_acc,
                        "best_epoch": best_epoch,
                        "previous_best_hash": prev_best_hash,
                    },
                    pending_path=pending_path,
                )
                if best_epoch == epoch:
                    digests["best"] = _atomic_save_ckpt(
                        best_pt,
                        {
                            "schema": 1,
                            "id": rid,
                            "role": "best",
                            "model_key": model_spec.key,
                            "config": cfg.model_dump(),
                            "identity": ident,
                            "epoch": epoch,
                            "model": model.state_dict(),
                        },
                    )
                    hf_info = save_hf_model(
                        model,
                        model_spec,
                        cfg,
                        hf_dir,
                        best_epoch=best_epoch,
                        split_version=SPLIT_VERSION,
                        split_fingerprint=split_fp,
                        augment_policy=pol.to_dict(),
                    )
                    digests["hf_safetensors"] = hf_info["model_safetensors_sha256"]
                runs.put_json(res_dir / "artifacts.json", digests)
                runs.put_json(res_dir / "history.json", history)
                _write_epoch_log_csv(res_dir / "epoch_log.csv", history)

                if progress is not None:
                    progress.epoch_end(history, best_epoch)
                    gate_note = ""
                    if tr.get("seedra_gates"):
                        rg = tr["seedra_gates"]["residual_gates"]

                        def _fmt_gate(val: float | None) -> str:
                            return f"{val:.3f}" if val is not None else "off"

                        gate_note = (
                            f" gates=({_fmt_gate(rg.get('license_status'))},"
                            f"{_fmt_gate(rg.get('crop_type'))},{_fmt_gate(rg.get('quality'))})"
                        )
                    progress.log_plain(
                        f"[{queue_index}/{queue_total} {model_spec.key}] ep {epoch}/{cfg.training.epochs} "
                        f"tr_tot={tr['loss']:.4f} (cls={tr['cls_loss']:.4f} m={tr['mask_loss']:.4f} "
                        f"cam={tr['cam_loss']:.4f}) tr_acc={tr['accuracy']:.4f} "
                        f"va_acc={va['accuracy']:.4f} va_f1={va['macro_f1']:.4f} "
                        f"va_nll={va['nll']:.4f}{gate_note} best@ep{best_epoch}"
                    )

                if stop_after == epoch and epoch < cfg.training.epochs:
                    runs.state(
                        res_dir, "interrupted", reason="requested epoch boundary", epoch=epoch
                    )
                    return {
                        "order": model_spec.order,
                        "key": model_spec.key,
                        "display_name": model_spec.display_name,
                        "id": rid,
                        "status": "interrupted",
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                    }

                if best_epoch > 0 and (len(history) - best_epoch) >= cfg.training.patience:
                    stopped_by_patience = True
                    break

            save_training_curve(
                history,
                res_dir / "training_curve.png",
                title=f"{model_spec.display_name} ({model_spec.key}) — Dev Training & Validation",
                best_epoch=best_epoch,
            )
            runs.state(
                res_dir,
                "completed",
                best_epoch=best_epoch,
                epochs_completed=len(history),
                stopped_by_patience=stopped_by_patience,
            )
            return {
                "order": model_spec.order,
                "key": model_spec.key,
                "display_name": model_spec.display_name,
                "id": rid,
                "status": "completed",
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "best_val_accuracy": best_acc,
                "epochs_completed": len(history),
                "stopped_by_patience": stopped_by_patience,
                "best_sha256": digests["best"],
                "best_checkpoint": str(best_pt),
                "hf_model_dir": str(hf_dir),
                "results_dir": str(res_dir),
            }
        except (KeyboardInterrupt, TimeoutError) as exc:
            runs.state(res_dir, "interrupted", reason=type(exc).__name__, epoch=len(history))
            raise
        except Exception as exc:
            runs.state(res_dir, "failed", reason=str(exc), epoch=len(history))
            raise
        finally:
            if progress is not None:
                progress.close()
            if cfg.training.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()


def _group_bootstrap(
    y: np.ndarray,
    preds_left: np.ndarray,
    groups: list[str],
    *,
    preds_right: np.ndarray | None = None,
    nll_pair: tuple[np.ndarray, np.ndarray] | None = None,
    brier_pair: tuple[np.ndarray, np.ndarray] | None = None,
    reps: int = 1000,
    seed: int = DIAGNOSTIC_SEED,
    training_seed: int | None = None,
) -> dict[str, object]:
    """1,000-draw class-stratified whole-group bootstrap (single model or paired right minus left).

    Samples each class's original group count with replacement using identical group draws for
    both arms in paired comparisons. Preserves class support in every replicate so present classes
    never drop out and score zero F1. Intervals are conditional on the sampled whole groups under
    single-seed evaluation; any one-group class cannot estimate between-group variation.
    """
    gid_to_idx: dict[str, int] = {}
    cm_list: list[np.ndarray] = []
    nll_g: list[list[float]] = []
    br_g: list[list[float]] = []
    group_classes: list[set[int]] = []
    n_arm = 2 if preds_right is not None else 1

    for i, g in enumerate(groups):
        if g not in gid_to_idx:
            gid_to_idx[g] = len(cm_list)
            cm_list.append(np.zeros((n_arm, 8, 8), dtype=np.int64))
            nll_g.append([0.0, 0.0])
            br_g.append([0.0, 0.0])
            group_classes.append(set())
        gi = gid_to_idx[g]
        yi = int(y[i])
        group_classes[gi].add(yi)
        cm_list[gi][0, yi, int(preds_left[i])] += 1
        if preds_right is not None:
            cm_list[gi][1, yi, int(preds_right[i])] += 1
        if nll_pair is not None:
            nll_g[gi][0] += float(nll_pair[0][i])
            nll_g[gi][1] += float(nll_pair[1][i])
        if brier_pair is not None:
            br_g[gi][0] += float(brier_pair[0][i])
            br_g[gi][1] += float(brier_pair[1][i])

    class_to_groups: dict[int, list[int]] = {}
    for gi, cs in enumerate(group_classes):
        if len(cs) != 1:
            raise ValueError(
                f"class-stratified whole-group bootstrap requires class-pure groups; "
                f"group index {gi} spans classes {sorted(cs)}"
            )
        cid = next(iter(cs))
        class_to_groups.setdefault(cid, []).append(gi)

    present_classes = sorted(class_to_groups)
    class_group_arrays = [np.asarray(class_to_groups[c], dtype=np.int64) for c in present_classes]
    groups_per_class = {f"c{c}": len(class_to_groups[c]) for c in present_classes}
    single_group_classes = [int(c) for c in present_classes if len(class_to_groups[c]) == 1]

    tables = np.asarray(cm_list, dtype=np.int64)
    n_groups = len(tables)
    g_sizes = tables[:, 0].sum(axis=(1, 2))
    nll_arr = np.asarray(nll_g, dtype=np.float64)
    br_arr = np.asarray(br_g, dtype=np.float64)

    def _scores(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        acc = tp.sum(-1) / np.maximum(cm.sum((-1, -2)), 1)
        denom = cm.sum(-1) + cm.sum(-2)
        f1 = (2.0 * tp / np.maximum(denom, 1))[:, present_classes].mean(-1)
        return acc, f1

    obs_acc, obs_f1 = _scores(tables.sum(0))
    rng = np.random.default_rng(seed)
    acc_draws = np.empty(reps, dtype=np.float64)
    f1_draws = np.empty(reps, dtype=np.float64)
    nll_draws = np.empty(reps, dtype=np.float64) if nll_pair is not None else None
    br_draws = np.empty(reps, dtype=np.float64) if brier_pair is not None else None
    absent_class_replicates = 0

    for r in range(reps):
        sel_parts = [arr[rng.integers(0, len(arr), size=len(arr))] for arr in class_group_arrays]
        sel = np.concatenate(sel_parts)
        cm_d = tables[sel].sum(0)
        if np.any(cm_d[0].sum(axis=1)[present_classes] <= 0):
            absent_class_replicates += 1
        a_d, f_d = _scores(cm_d)
        if preds_right is None:
            acc_draws[r], f1_draws[r] = a_d[0], f_d[0]
        else:
            acc_draws[r], f1_draws[r] = a_d[1] - a_d[0], f_d[1] - f_d[0]
            tot_n = max(1, int(g_sizes[sel].sum()))
            if nll_draws is not None:
                s_nll = nll_arr[sel].sum(0) / tot_n
                nll_draws[r] = s_nll[1] - s_nll[0]
            if br_draws is not None:
                s_br = br_arr[sel].sum(0) / tot_n
                br_draws[r] = s_br[1] - s_br[0]

    single_group_warning = (
        f"Classes {single_group_classes} have only 1 sampled group and cannot estimate "
        "between-group variation under whole-group resampling."
        if single_group_classes
        else (
            "All present classes have >=2 sampled groups; note that any one-group class in a "
            "subset or alternative cohort cannot estimate between-group variation."
        )
    )

    seed_clause = (
        f"training_seed={training_seed}, bootstrap_seed={seed}"
        if training_seed is not None
        else f"bootstrap_seed={seed}"
    )
    out: dict[str, object] = {
        "method": "class_stratified_whole_group_bootstrap",
        "bootstrap_seed": int(seed),
        "training_seed": int(training_seed) if training_seed is not None else None,
        "resampling_groups": n_groups,
        "groups_per_class": groups_per_class,
        "single_group_classes": single_group_classes,
        "single_group_warning": single_group_warning,
        "absent_class_replicates": absent_class_replicates,
        "conditional_scope_note": (
            "95% percentile intervals are conditional on the sampled whole capture-burst groups "
            f"under single-seed evaluation ({seed_clause}); they do not capture seed-to-seed "
            "training variance or generalization to unseen external acquisition domains."
        ),
        "replicates": reps,
        "accuracy_ci95": np.quantile(acc_draws, [0.025, 0.975]).tolist(),
        "macro_f1_ci95": np.quantile(f1_draws, [0.025, 0.975]).tolist(),
    }
    if preds_right is None:
        out["accuracy"] = float(obs_acc[0])
        out["macro_f1"] = float(obs_f1[0])
    else:
        out["accuracy_delta"] = float(obs_acc[1] - obs_acc[0])
        out["macro_f1_delta"] = float(obs_f1[1] - obs_f1[0])
        if nll_draws is not None and nll_pair is not None:
            out["nll_delta"] = float(nll_pair[1].mean() - nll_pair[0].mean())
            out["nll_ci95"] = np.quantile(nll_draws, [0.025, 0.975]).tolist()
        if br_draws is not None and brier_pair is not None:
            out["brier_delta"] = float(brier_pair[1].mean() - brier_pair[0].mean())
            out["brier_ci95"] = np.quantile(br_draws, [0.025, 0.975]).tolist()
    return out


def _write_predictions_csv(
    path: Path,
    records: list[dict[str, object]],
    groups: dict[str, str],
    dev_waves: dict[str, str],
) -> None:
    fields = [
        "sample_id",
        "group",
        "wave",
        "truth",
        "prediction",
        "correct",
        *[f"prob_{c}" for c in range(8)],
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in sorted(records, key=lambda x: str(x["sample_id"])):
        sid = str(r["sample_id"])
        row = {
            "sample_id": sid,
            "group": str(groups.get(sid, sid)),
            "wave": str(dev_waves.get(sid, "unknown")),
            "truth": int(r["truth"]),
            "prediction": int(r["prediction"]),
            "correct": int(r["truth"] == r["prediction"]),
        }
        probs = r["probability"]
        for c in range(8):
            row[f"prob_{c}"] = f"{float(probs[c]):.6f}"
        writer.writerow(row)
    with runs.atomic(path) as tmp:
        tmp.write_text(buf.getvalue(), encoding="utf-8")


def compute_quality_errors(
    y: np.ndarray | list[int],
    p: np.ndarray | list[int],
    attrs: list[str] | tuple[str, ...] = ATTRS,
) -> dict[str, object]:
    """Compute directional quality errors from canonical schema.VOCAB['quality'] (good=0, bad=1)."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=int)
    attrs_list = list(attrs)
    q_pos = attrs_list.index("quality")
    q_shift = len(attrs_list) - 1 - q_pos
    good_idx = VOCAB["quality"].index("good")
    bad_idx = VOCAB["quality"].index("bad")
    q_true = (y_arr >> q_shift) & 1
    q_pred = (p_arr >> q_shift) & 1
    n_joint = 2 ** len(attrs_list)
    return {
        "quality_vocab": list(VOCAB["quality"]),
        "total_quality_errors": int(np.sum(q_true != q_pred)),
        "false_good_bad_as_good": int(np.sum((q_true == bad_idx) & (q_pred == good_idx))),
        "false_bad_good_as_bad": int(np.sum((q_true == good_idx) & (q_pred == bad_idx))),
        "quality_accuracy": float(np.mean(q_true == q_pred)) if len(y_arr) else 0.0,
        "errors_by_true_joint_class": [
            int(np.sum((y_arr == c) & (q_true != q_pred))) for c in range(n_joint)
        ],
    }


def compute_bad_usta_recall(
    y: np.ndarray | list[int],
    p: np.ndarray | list[int],
    attrs: list[str] | tuple[str, ...] = ATTRS,
) -> dict[str, object]:
    """Compute Bad Usta recall from canonical schema.VOCAB (joint classes c3 & c7)."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=int)
    attrs_list = list(attrs)
    c_shift = len(attrs_list) - 1 - attrs_list.index("crop_type")
    q_shift = len(attrs_list) - 1 - attrs_list.index("quality")
    usta_idx = VOCAB["crop_type"].index("usta")
    bad_idx = VOCAB["quality"].index("bad")

    y_is_bad_usta = (((y_arr >> c_shift) & 1) == usta_idx) & (((y_arr >> q_shift) & 1) == bad_idx)
    p_is_bad_usta = (((p_arr >> c_shift) & 1) == usta_idx) & (((p_arr >> q_shift) & 1) == bad_idx)
    support = int(np.sum(y_is_bad_usta))
    joint_correct = int(np.sum(y_is_bad_usta & (p_arr == y_arr)))
    category_correct = int(np.sum(y_is_bad_usta & p_is_bad_usta))

    per_class: dict[str, dict[str, object]] = {}
    for lic in VOCAB["license_status"]:
        cid = joint_id([lic, "usta", "bad"], attrs_list)
        m_c = y_arr == cid
        sup_c = int(np.sum(m_c))
        cor_c = int(np.sum(m_c & (p_arr == cid)))
        per_class[f"c{cid}_{lic}_usta_bad"] = {
            "class_id": cid,
            "support": sup_c,
            "correct": cor_c,
            "recall": float(cor_c / sup_c) if sup_c else None,
        }

    return {
        "support": support,
        "joint_correct": joint_correct,
        "joint_recall": float(joint_correct / support) if support else None,
        "category_correct": category_correct,
        "category_recall": float(category_correct / support) if support else None,
        "per_class": per_class,
    }


def _summarize_seedra_photo_gates(
    residual_gates: dict[str, float | None],
    photo_gates_rows: list[list[float]],
    photo_valid_rows: list[bool],
    records: list[dict[str, object]],
    dev_waves: dict[str, str],
    attrs: list[str] | tuple[str, ...],
    *,
    readout_revision: str = READOUT_REVISION,
    inactive_attrs: frozenset[str] = frozenset(),
    disabled_paths: tuple[str, ...] = (),
) -> dict[str, object]:
    """Summarize SEEDRA residual gates and validation photometric gate distributions by attr/class/wave."""
    pg = np.asarray(photo_gates_rows, dtype=np.float64)
    pv = np.asarray(photo_valid_rows, dtype=bool)
    y = np.asarray([int(r["truth"]) for r in records], dtype=int)
    waves = [str(dev_waves.get(str(r["sample_id"]), "unknown")) for r in records]

    def _dist(arr: np.ndarray) -> dict[str, dict[str, float] | None]:
        out: dict[str, dict[str, float] | None] = {}
        for i, a in enumerate(attrs):
            if a in inactive_attrs or len(arr) == 0:
                out[a] = None
            else:
                col = arr[:, i]
                q25, q50, q75 = np.quantile(col, [0.25, 0.50, 0.75]).tolist()
                out[a] = {
                    "mean": round(float(col.mean()), 6),
                    "std": round(float(col.std()), 6),
                    "min": round(float(col.min()), 6),
                    "q25": round(float(q25), 6),
                    "median": round(float(q50), 6),
                    "q75": round(float(q75), 6),
                    "max": round(float(col.max()), 6),
                }
        return out

    by_class: dict[str, dict[str, object]] = {}
    for c in range(2 ** len(attrs)):
        mc = y == c
        mcv = mc & pv
        by_class[f"c{c}"] = {
            "support": int(mc.sum()),
            "valid": int(mcv.sum()),
            "mean": {
                a: round(float(pg[mcv, i].mean()), 6)
                if (a not in inactive_attrs and mcv.any())
                else None
                for i, a in enumerate(attrs)
            },
            "std": {
                a: round(float(pg[mcv, i].std()), 6)
                if (a not in inactive_attrs and mcv.any())
                else None
                for i, a in enumerate(attrs)
            },
        }

    by_wave: dict[str, dict[str, object]] = {}
    for w in sorted(set(waves)):
        mw = np.asarray([wv == w for wv in waves], dtype=bool)
        mwv = mw & pv
        by_wave[w] = {
            "support": int(mw.sum()),
            "valid": int(mwv.sum()),
            "mean": {
                a: round(float(pg[mwv, i].mean()), 6)
                if (a not in inactive_attrs and mwv.any())
                else None
                for i, a in enumerate(attrs)
            },
            "std": {
                a: round(float(pg[mwv, i].std()), 6)
                if (a not in inactive_attrs and mwv.any())
                else None
                for i, a in enumerate(attrs)
            },
        }

    return {
        "readout_revision": readout_revision,
        "residual_gates": {
            a: (round(float(v), 6) if v is not None else None) for a, v in residual_gates.items()
        },
        **({"disabled_quality_paths": list(disabled_paths)} if disabled_paths else {}),
        "photo_valid_count": int(pv.sum()),
        "photo_invalid_count": int((~pv).sum()),
        "photo_gates_overall": _dist(pg[pv]),
        "photo_gates_by_class": by_class,
        "photo_gates_by_wave": by_wave,
    }


def _summarize_val_records(
    records: list[dict[str, object]],
    cfg: Config,
    model_spec: ModelSpec,
    *,
    groups: dict[str, str],
    dev_waves: dict[str, str],
    split_fp: str,
    best_epoch: int,
    best_sha: str,
    elapsed: float,
    peak_bytes: int | None,
    mask_agreement: dict[str, object],
    seedra_gate_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assemble canonical schema-v3 development validation summary from saved prediction records."""
    metrics = summarize(records, cfg)
    y = np.array([r["truth"] for r in records], dtype=int)
    p = np.array([r["prediction"] for r in records], dtype=int)
    correct_count = int(np.sum(y == p))
    g_list = [str(groups.get(r["sample_id"], r["sample_id"])) for r in records]
    boot = _group_bootstrap(
        y, p, g_list, reps=1000, seed=DIAGNOSTIC_SEED, training_seed=int(cfg.training.seed)
    )

    wave_metrics: dict[str, object] = {}
    sparse_cells: list[dict[str, object]] = []
    by_wave: dict[str, list[dict[str, object]]] = {}
    for rec in records:
        w = dev_waves.get(rec["sample_id"], "unknown")
        by_wave.setdefault(w, []).append(rec)
    for w, wrecs in sorted(by_wave.items()):
        wy = np.array([r["truth"] for r in wrecs], dtype=int)
        wp = np.array([r["prediction"] for r in wrecs], dtype=int)
        wprob = np.array([r["probability"] for r in wrecs], dtype=np.float64)
        wcls = classification(wy.tolist(), wp.tolist(), 8)
        per_cls_detail = []
        for c in range(8):
            mask_c = wy == c
            sup = int(mask_c.sum())
            cor = int(np.sum(wp[mask_c] == c)) if sup else 0
            rec_val = (cor / sup) if sup else None
            is_sparse = sup < SPARSE_CELL_THRESHOLD
            if is_sparse and sup > 0:
                sparse_cells.append({"wave": w, "class": c, "support": sup, "correct": cor})
            per_cls_detail.append(
                {
                    "class": c,
                    "support": sup,
                    "correct": cor,
                    "recall": rec_val,
                    "sparse": is_sparse,
                }
            )
        wave_metrics[w] = {
            "samples": len(wrecs),
            "correct": int(np.sum(wy == wp)),
            "joint": wcls,
            "calibration": calibration(wy, wprob),
            "per_class_recall_counts": per_cls_detail,
        }

    quality_errors = compute_quality_errors(y, p, cfg.model.attributes)
    bad_usta = compute_bad_usta_recall(y, p, cfg.model.attributes)
    fallback_count = sum(1 for r in records if r.get("fallback"))
    target_90pct = math.ceil(0.90 * len(records))
    return {
        "schema": VAL_METRICS_SCHEMA,
        "vocabulary": vocabulary(cfg.model.attributes),
        "order": model_spec.order,
        "key": model_spec.key,
        "display_name": model_spec.display_name,
        "encoder_key": model_spec.encoder_key,
        "training_seed": int(cfg.training.seed),
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "image_size": int(cfg.data.size),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "split_provenance": split_provenance_record(cfg, split_fp),
        "cohort": "development_validation",
        "best_epoch": int(best_epoch),
        "best_sha256": best_sha,
        "samples": len(records),
        "correct": correct_count,
        "fallback_count": fallback_count,
        "target_90pct_threshold": target_90pct,
        "meets_90pct_target": bool(correct_count >= target_90pct),
        "seconds": round(float(elapsed), 3),
        "peak_eval_cuda_bytes": peak_bytes,
        "eval_view": "cropped",
        "validation_view": "cropped_rgb_with_original_fallback",
        "metrics": metrics,
        "group_interval": boot,
        "wave_metrics": wave_metrics,
        "sparse_cells": sparse_cells,
        "quality_errors": quality_errors,
        "bad_usta": bad_usta,
        "mask_agreement": mask_agreement,
        "seedra_gate_summary": seedra_gate_summary,
        "records": records,
    }


def evaluate_model_val(
    root: Path,
    model_spec: ModelSpec,
    *,
    cfg: Config | None = None,
    rows: list[dict[str, object]] | None = None,
    mapping: dict[str, str] | None = None,
    groups: dict[str, str] | None = None,
    dev_waves: dict[str, str] | None = None,
    index: dict[str, object] | None = None,
    split_fp: str | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    refresh_hf: bool = True,
) -> dict[str, object]:
    """Evaluate one model's best checkpoint on deterministic cropped RGB validation (n=757)."""
    root = Path(root).resolve()
    hf_dir, ckpt_dir, res_dir = _model_dirs(
        root, model_spec, models_base=models_base, results_base=results_base
    )
    if cfg is None:
        meta_p = res_dir / "metadata.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"missing metadata.json for {model_spec.key} at {res_dir}")
        cfg = Config.model_validate(json.loads(meta_p.read_text())["identity"]["config"])

    eval_path = res_dir / "val_metrics.json"
    cm_path = res_dir / "confusion_matrix.png"
    rel_path = res_dir / "reliability_diagram.png"
    best_pt = ckpt_dir / "best.pt"
    best_sha = file_hash(best_pt)

    if (
        rows is None
        or mapping is None
        or groups is None
        or dev_waves is None
        or index is None
        or split_fp is None
    ):
        rows, mapping, groups, dev_waves, index, _, split_fp, _ = load_split_burst(root)

    expected_vocab = vocabulary(cfg.model.attributes)
    if eval_path.is_file():
        cached = json.loads(eval_path.read_text())
        if cached.get("best_sha256") == best_sha and cached.get("split_fingerprint") == split_fp:
            if (
                cached.get("schema") == VAL_METRICS_SCHEMA
                and cached.get("vocabulary") == expected_vocab
                and "bad_usta" in cached
                and cached.get("group_interval", {}).get("method")
                == "class_stratified_whole_group_bootstrap"
            ):
                if not rel_path.is_file() and cached.get("records"):
                    save_reliability_diagram(
                        [r["truth"] for r in cached["records"]],
                        [r["probability"] for r in cached["records"]],
                        rel_path,
                        title=f"{model_spec.display_name} ({model_spec.key}) — Reliability",
                        ece=float(cached["metrics"]["joint"]["calibration"]["ece"]),
                    )
                return cached
            old_schema = cached.get("schema", "legacy")
            bak_json = res_dir / f"val_metrics.schema{old_schema}.bak.json"
            if not bak_json.exists():
                shutil.copy2(eval_path, bak_json)
            if cm_path.is_file():
                bak_png = res_dir / f"confusion_matrix.schema{old_schema}.bak.png"
                if not bak_png.exists():
                    shutil.copy2(cm_path, bak_png)
            if cached.get("records"):
                doc = _summarize_val_records(
                    cached["records"],
                    cfg,
                    model_spec,
                    groups=groups,
                    dev_waves=dev_waves,
                    split_fp=split_fp,
                    best_epoch=int(cached.get("best_epoch", 0)),
                    best_sha=best_sha,
                    elapsed=float(cached.get("seconds", 0.0)),
                    peak_bytes=cached.get("peak_eval_cuda_bytes"),
                    mask_agreement=cached.get(
                        "mask_agreement",
                        {
                            "eligible": 0,
                            "mean_iou": None,
                            "mean_coverage": None,
                            "note": "Agreement against cached automatic SAM masks measures pseudo-label reproduction only.",
                        },
                    ),
                    seedra_gate_summary=cached.get("seedra_gate_summary"),
                )
                doc["regenerated_from_cache_backup"] = bak_json.name
                runs.put_json(eval_path, doc)
                _write_predictions_csv(
                    res_dir / "val_predictions.csv", doc["records"], groups, dev_waves
                )
                save_confusion_matrix(
                    doc["metrics"]["joint"]["confusion"],
                    cm_path,
                    title=(
                        f"{model_spec.display_name} ({model_spec.key}) — "
                        f"Dev Val (n={len(doc['records'])}, Acc={doc['metrics']['joint']['accuracy'] * 100:.1f}%)"
                    ),
                    attrs=cfg.model.attributes,
                )
                save_reliability_diagram(
                    [r["truth"] for r in doc["records"]],
                    [r["probability"] for r in doc["records"]],
                    rel_path,
                    title=f"{model_spec.display_name} ({model_spec.key}) — Reliability",
                    ece=float(doc["metrics"]["joint"]["calibration"]["ece"]),
                )
                return doc

    val_ids = {sid for sid, p in mapping.items() if p == "val"}
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_ids), key=lambda r: str(r["sample_id"])
    )

    initialize(cfg)
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    model = (
        RgbModel(cfg, model_spec, allow_weights=False, restore=True).to(cfg.training.device).eval()
    )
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
    records: list[dict[str, object]] = []
    mask_iou_vals: list[float] = []
    mask_cov_vals: list[float] = []
    mask_ent_vals: list[float] = []
    photo_gates_rows: list[list[float]] = []
    photo_valid_rows: list[bool] = []
    if cfg.training.device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(cfg.training.device, non_blocking=True)
            c = b["content"].to(cfg.training.device, non_blocking=True)
            with torch.autocast(
                cfg.training.device,
                dtype=torch.bfloat16,
                enabled=(cfg.training.precision == "bf16"),
            ):
                if model_spec.head_type == "revised_seedra" or model_spec.mask_loss:
                    out, aux = model(x, c, return_aux=True)
                else:
                    out, aux = model(x, c), {}
            probs = probabilities(out, cfg.model.attributes)
            if model_spec.head_type == "revised_seedra" and aux.get("photo_gates") is not None:
                photo_gates_rows.extend(aux["photo_gates"].detach().float().cpu().tolist())
                photo_valid_rows.extend(bool(v) for v in aux["photo_valid"].detach().cpu().tolist())
            if model_spec.mask_loss and aux.get("mask_probs") is not None:
                mp = aux["mask_probs"].detach()
                c_s0 = aux["content_s0"].detach()
                t_s0 = F.interpolate(
                    b["eval_support"].to(device=mp.device, dtype=torch.float32),
                    size=mp.shape[-2:],
                    mode="area",
                )
                for i_s in range(len(x)):
                    if not bool(b["eval_mask_valid"][i_s]):
                        continue
                    cm = c_s0[i_s] > 0.5
                    cm_sum = float(cm.sum().item())
                    if cm_sum < 1.0:
                        continue
                    pb = (mp[i_s] >= 0.5) & cm
                    tb = (t_s0[i_s] >= 0.5) & cm
                    inter = float((pb & tb).sum().item())
                    union = float((pb | tb).sum().item())
                    mask_iou_vals.append(inter / max(1.0, union))
                    mask_cov_vals.append(float(pb.sum().item()) / cm_sum)
                    p_cm = mp[i_s][cm].clamp(1e-6, 1.0 - 1e-6)
                    ent_cm = -(p_cm * p_cm.log() + (1.0 - p_cm) * (1.0 - p_cm).log()).mean()
                    mask_ent_vals.append(float(ent_cm.item()))

            for i in range(len(x)):
                records.append(
                    {
                        "sample_id": str(b["sample_id"][i]),
                        "truth": int(b["joint"][i]),
                        "prediction": int(probs["prediction"][i]),
                        "derived_attributes": {a: int(v[i]) for a, v in probs["derived"].items()},
                        "probability": probs["joint"][i].tolist(),
                        "heads": {a: v[i].tolist() for a, v in probs["heads"].items()},
                        "fallback": str(b["fallback"][i]),
                    }
                )
    elapsed = time.perf_counter() - started
    peak_bytes = (
        torch.cuda.max_memory_allocated()
        if (cfg.training.device == "cuda" and torch.cuda.is_available())
        else None
    )

    seedra_gate_summary = (
        _summarize_seedra_photo_gates(
            model.readout.effective_residual_gates(),
            photo_gates_rows,
            photo_valid_rows,
            records,
            dev_waves,
            cfg.model.attributes,
            readout_revision=readout_revision_for(model_spec) or READOUT_REVISION,
            inactive_attrs=model.readout.inactive_gate_attrs(),
            disabled_paths=disabled_quality_paths_for(model_spec),
        )
        if model_spec.head_type == "revised_seedra" and model.readout is not None
        else None
    )
    mask_agreement = {
        "eligible": len(mask_iou_vals),
        "mean_iou": float(np.mean(mask_iou_vals)) if mask_iou_vals else None,
        "mean_coverage": float(np.mean(mask_cov_vals)) if mask_cov_vals else None,
        "mean_entropy": float(np.mean(mask_ent_vals)) if mask_ent_vals else None,
        "note": "Agreement against cached automatic SAM masks measures pseudo-label reproduction only.",
    }
    doc = _summarize_val_records(
        records,
        cfg,
        model_spec,
        groups=groups,
        dev_waves=dev_waves,
        split_fp=split_fp,
        best_epoch=int(ck["epoch"]),
        best_sha=best_sha,
        elapsed=elapsed,
        peak_bytes=peak_bytes,
        mask_agreement=mask_agreement,
        seedra_gate_summary=seedra_gate_summary,
    )
    metrics = doc["metrics"]
    correct_count = int(doc["correct"])
    runs.put_json(eval_path, doc)
    _write_predictions_csv(res_dir / "val_predictions.csv", records, groups, dev_waves)
    save_confusion_matrix(
        metrics["joint"]["confusion"],
        cm_path,
        title=f"{model_spec.display_name} ({model_spec.key}) — Dev Val (n={len(records)}, Acc={metrics['joint']['accuracy'] * 100:.1f}%)",
        attrs=cfg.model.attributes,
    )
    save_reliability_diagram(
        [r["truth"] for r in records],
        [r["probability"] for r in records],
        rel_path,
        title=f"{model_spec.display_name} ({model_spec.key}) — Reliability",
        ece=float(metrics["joint"]["calibration"]["ece"]),
    )

    # Refresh HF model card & config.json with verified dev validation summary only when authorized
    # (never overwrite training/export artifacts during --evaluate-only).
    if refresh_hf:
        meta_doc = (
            json.loads((res_dir / "metadata.json").read_text())
            if (res_dir / "metadata.json").is_file()
            else {}
        )
        pol_dict = meta_doc.get("identity", {}).get("training_policy", {})
        save_hf_model(
            model,
            model_spec,
            cfg,
            hf_dir,
            best_epoch=int(ck["epoch"]),
            split_version=SPLIT_VERSION,
            split_fingerprint=split_fp,
            augment_policy=pol_dict,
            val_summary={
                "samples": len(records),
                "correct": correct_count,
                "accuracy": round(float(metrics["joint"]["accuracy"]), 6),
                "macro_f1_all": round(float(metrics["joint"]["macro_f1_all"]), 6),
                "balanced_accuracy": round(float(metrics["joint"]["balanced_accuracy"]), 6),
                "bad_usta_joint_recall": doc["bad_usta"]["joint_recall"],
                "bad_usta_category_recall": doc["bad_usta"]["category_recall"],
                "nll": round(float(metrics["joint"]["calibration"]["nll"]), 6),
                "brier": round(float(metrics["joint"]["calibration"]["brier"]), 6),
                "ece": round(float(metrics["joint"]["calibration"]["ece"]), 6),
            },
        )

    del model, loader
    if cfg.training.device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return doc


def _js_divergence_np(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def run_bg_swap_diagnostic(
    root: Path,
    model_specs: list[ModelSpec],
    *,
    rows: list[dict[str, object]] | None = None,
    mapping: dict[str, str] | None = None,
    groups: dict[str, str] | None = None,
    index: dict[str, object] | None = None,
    split_fp: str | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
    donor_root: Path | None = None,
) -> dict[str, object]:
    """Paired validation BG-swap + Grad-CAM diagnostic using 3 donors strictly from training."""
    root = Path(root).resolve()
    r_root = Path(results_base).resolve() if results_base is not None else confined(root, "results")

    if rows is None or mapping is None or groups is None or index is None or split_fp is None:
        rows, mapping, groups, _, index, _, split_fp, _ = load_split_burst(root)

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    forbidden = {s for s, p in mapping.items() if p != "train"}
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_rows = [row_by_id[s] for s in val_ids]

    _, _, first_res_dir = _model_dirs(
        root, model_specs[0], models_base=models_base, results_base=results_base
    )
    first_meta = first_res_dir / "metadata.json"
    if first_meta.is_file():
        cfg0 = Config.model_validate(json.loads(first_meta.read_text())["identity"]["config"])
    else:
        cfg0 = build_model_config(root, model_specs[0], pretrained=False)
    # Build/reload strictly training-only donor bank keyed to split fingerprint AND target resolution!
    size_tag = f"{split_fp[:16]}_{cfg0.data.size}" if cfg0.data.size != 512 else split_fp[:16]
    if donor_root is not None:
        donor_dir = Path(donor_root).resolve() / size_tag
    elif results_base is not None:
        donor_dir = r_root / f"_diagnostics/donor_banks/{size_tag}"
    else:
        donor_dir = confined(root, f"outputs/matched_baselines/donor_banks/{size_tag}")
    donor_bank = build_donor_bank(
        root,
        cfg0,
        train_ids,
        groups,
        split_fp,
        donor_dir,
        forbidden_ids=forbidden,
        max_side=cfg0.data.size,
    )
    swap_path = donor_dir.parent / f"behavioral_swaps_{size_tag}.json"
    swap_bank = build_behavioral_swap_bank(
        swap_path, split_fp, val_ids, groups, donor_bank, n_swaps=3, seed=DIAGNOSTIC_SEED
    )
    swaps_by_sid = swap_bank["swaps"]
    n_swaps = int(swap_bank["n_swaps"])

    results_by_key: dict[str, dict[str, object]] = {}
    for model_spec in model_specs:
        _, ckpt_dir, res_dir = _model_dirs(
            root, model_spec, models_base=models_base, results_base=results_base
        )
        best_pt = ckpt_dir / "best.pt"
        best_sha = file_hash(best_pt)
        cache_p = res_dir / "bg_swap_diagnostic.json"
        if cache_p.is_file():
            cached = json.loads(cache_p.read_text())
            if (
                cached.get("best_sha256") == best_sha
                and cached.get("split_fingerprint") == split_fp
                and cached.get("schema", 0) >= 3
            ):
                results_by_key[model_spec.key] = cached
                continue

        meta_p = res_dir / "metadata.json"
        cfg = Config.model_validate(json.loads(meta_p.read_text())["identity"]["config"])
        dil = scale_dilation_px(cfg.data.size, 4)
        enc_spec = ALL_ENCODERS[model_spec.encoder_key]

        initialize(cfg)
        ck = torch.load(best_pt, map_location="cpu", weights_only=True)
        model = (
            RgbModel(cfg, model_spec, allow_weights=False, restore=True)
            .to(cfg.training.device)
            .eval()
        )
        model.load_state_dict(ck["model"], strict=True)
        dev = cfg.training.device
        use_math = model_spec.needs_math_sdpa_for_cam

        eligible = excluded = clean_ok = neu_ok = bgo_ok = tiled_ok = 0
        neu_flips = bgo_flips = tiled_flips = 0
        view_fb_count = 0
        tiled_own_count = tiled_donor_count = 0
        swap_flips: list[float] = []
        swap_accs: list[float] = []
        swap_js: list[float] = []
        neu_js: list[float] = []
        bgo_js: list[float] = []
        tiled_js: list[float] = []
        cam_signed: dict[str, list[float]] = {a: [] for a in ATTRS}
        cam_pos: dict[str, list[float]] = {a: [] for a in ATTRS}
        cam_bg_area: list[float] = []

        def _to_x(arr_u8: np.ndarray, *, target_dev: str = dev, enc=enc_spec) -> torch.Tensor:
            t = torch.from_numpy(np.array(arr_u8, copy=True)).permute(2, 0, 1).float() / 255.0
            return normalize(t, enc.mean, enc.std).unsqueeze(0).to(target_dev)

        rec_root = record_dir(root, cfg.data.cache_version)
        for row in val_rows:
            sid = str(row["sample_id"])
            gid = str(groups[sid])
            y_true = joint_id([row[a] for a in ATTRS], ATTRS)
            attr_t = {a: torch.tensor([VOCAB[a].index(row[a])], device=dev) for a in ATTRS}

            rec_meta = json.loads((rec_root / f"{sid}.json").read_text())
            has_valid_loc = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
            if has_valid_loc:
                native_key = "cropped"
            else:
                native_key = "uncropped"
                view_fb_count += 1

            img, fg_u8, rec = read_native_view_and_fg(
                root, cfg.data.cache_version, row, index, native_key
            )
            rgb_u8, content_np = deterministic_letterbox_rgb(
                img, cfg.data.size, enc_spec.interpolation
            )
            _, support_np, _ = project_aligned_planes(
                img, fg_u8, cfg.data.size, enc_spec.interpolation, angle_deg=0.0
            )
            mask_valid = (
                bool(rec["color_valid"][0]) and not bool(rec["reason"]) and (support_np > 0).any()
            )

            x_clean = _to_x(rgb_u8)
            c_t = torch.from_numpy(content_np).unsqueeze(0).unsqueeze(0).to(dev)
            if not mask_valid:
                with torch.inference_mode():
                    with torch.autocast(
                        dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
                    ):
                        out_c = model(x_clean, c_t)
                    probs_c = probabilities(out_c, ATTRS)
                p_clean = int(probs_c["prediction"][0])
                clean_ok += int(p_clean == y_true)
                excluded += 1
                continue

            # Run CAM attribution strictly separately from behavioral clean/perturbed predictions.
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
            ):
                out_cam, aux_cam = model(x_clean, c_t, return_aux=True, use_math_sdpa=use_math)
            _, elig_c, tel_c = gradcam_bg_penalty_per_sample(
                out_cam,
                aux_cam["feats"],
                attr_t,
                c_t,
                torch.from_numpy(support_np).unsqueeze(0).unsqueeze(0).to(dev),
                torch.tensor([True], device=dev),
                ATTRS,
                cam_layout=aux_cam.get("cam_layout"),
                dilation_px=dil,
                create_graph=False,
                use_math_sdpa=use_math,
            )
            if bool(elig_c[0]):
                cam_bg_area.append(float(tel_c["bg_area_frac"]))
                for a in ATTRS:
                    cam_signed[a].append(float(tel_c["per_head"][a]["signed_bg_frac"]))
                    cam_pos[a].append(float(tel_c["per_head"][a]["pos_bg_frac"]))
            del out_cam, aux_cam

            eligible += 1
            fg_bin = support_np > 0.0
            prot = dilate_binary_mask(fg_bin, dil)
            neu_u8 = np.full_like(rgb_u8, NEUTRAL)
            neu_u8[fg_bin] = rgb_u8[fg_bin]
            # Old neutral-silhouette diagnostic: seed-shaped occlusion (grey cutout encodes silhouette & scale).
            bgo_u8 = rgb_u8.copy()
            bgo_u8[prot] = NEUTRAL

            first_sw = swaps_by_sid[sid][0]
            first_donor_entry = next(
                e for e in donor_bank["entries"] if e["sample_id"] == first_sw["donor_id"]
            )
            tiled_u8, tiled_meta = build_tiled_bg_only_image(
                rgb_u8,
                content_np,
                support_np,
                dilation_px=dil,
                fallback_donor_tile=donor_bank["tiles"][first_donor_entry["key"]],
            )
            if tiled_meta["source"] == "own_seed_free_tile":
                tiled_own_count += 1
            else:
                tiled_donor_count += 1

            swap_views = []
            for sw in swaps_by_sid[sid][:n_swaps]:
                sw_u8, _ = apply_protected_bg_swap(
                    rgb_u8,
                    content_np,
                    support_np,
                    sid,
                    gid,
                    donor_bank,
                    rng=None,
                    dilation_px=dil,
                    fixed_swap=sw,
                )
                swap_views.append(sw_u8)

            # Evaluate clean reference and perturbed views together in ONE inference_mode batch.
            all_views = [rgb_u8, neu_u8, bgo_u8, tiled_u8, *swap_views]
            x_v = torch.cat([_to_x(v) for v in all_views], dim=0)
            c_v = c_t.expand(len(all_views), -1, -1, -1)
            with torch.inference_mode():
                with torch.autocast(
                    dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
                ):
                    out_v = model(x_v, c_v)
                probs_v = probabilities(out_v, ATTRS)
            pv = probs_v["prediction"].detach().cpu().tolist()
            jv = probs_v["joint"].detach().cpu().numpy()

            p_clean = int(pv[0])
            prob_clean = jv[0]
            clean_ok += int(p_clean == y_true)

            neu_ok += int(pv[1] == y_true)
            neu_flips += int(pv[1] != p_clean)
            neu_js.append(_js_divergence_np(prob_clean, jv[1]))

            bgo_ok += int(pv[2] == y_true)
            bgo_flips += int(pv[2] != p_clean)
            bgo_js.append(_js_divergence_np(prob_clean, jv[2]))

            tiled_ok += int(pv[3] == y_true)
            tiled_flips += int(pv[3] != p_clean)
            tiled_js.append(_js_divergence_np(prob_clean, jv[3]))

            fl_s, ac_s, js_s = [], [], []
            for k_sw in range(len(swap_views)):
                p_sw, j_sw = int(pv[4 + k_sw]), jv[4 + k_sw]
                fl_s.append(float(p_sw != p_clean))
                ac_s.append(float(p_sw == y_true))
                js_s.append(_js_divergence_np(prob_clean, j_sw))
            swap_flips.append(float(np.mean(fl_s)))
            swap_accs.append(float(np.mean(ac_s)))
            swap_js.append(float(np.mean(js_s)))

        del model
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        mean_area = float(np.mean(cam_bg_area)) if cam_bg_area else 0.0
        entry = {
            "schema": 4,
            "behavioral_inference_path": "unified_batched_inference_mode_separate_cam",
            "key": model_spec.key,
            "display_name": model_spec.display_name,
            "encoder_key": model_spec.encoder_key,
            "split_fingerprint": split_fp,
            "best_sha256": best_sha,
            "image_size": int(cfg.data.size),
            "eval_view": "cropped",
            "dilation_px": dil,
            "view_fallback_count": view_fb_count,
            "total": len(val_rows),
            "eligible": eligible,
            "excluded_invalid_mask": excluded,
            "behavioral": {
                "clean_accuracy": clean_ok / max(1, len(val_rows)),
                "swap_mean_accuracy": float(np.mean(swap_accs)) if swap_accs else 0.0,
                "swap_mean_flip_rate": float(np.mean(swap_flips)) if swap_flips else 0.0,
                "swap_mean_js": float(np.mean(swap_js)) if swap_js else 0.0,
                "neutral_fill_accuracy": neu_ok / max(1, eligible),
                "neutral_fill_flip_rate": neu_flips / max(1, eligible),
                "neutral_fill_mean_js": float(np.mean(neu_js)) if neu_js else 0.0,
                "seed_shaped_occlusion_accuracy": bgo_ok / max(1, eligible),
                "seed_shaped_occlusion_flip_rate": bgo_flips / max(1, eligible),
                "seed_shaped_occlusion_mean_js": float(np.mean(bgo_js)) if bgo_js else 0.0,
                "bg_only_accuracy": bgo_ok / max(1, eligible),
                "bg_only_flip_rate": bgo_flips / max(1, eligible),
                "bg_only_mean_js": float(np.mean(bgo_js)) if bgo_js else 0.0,
                "seed_shaped_occlusion_note": (
                    "Legacy bg_only paints neutral-128 over the dilated seed mask, creating a "
                    "seed-shaped occlusion silhouette that encodes shape and scale."
                ),
                "tiled_bg_only_accuracy": tiled_ok / max(1, eligible),
                "tiled_bg_only_flip_rate": tiled_flips / max(1, eligible),
                "tiled_bg_only_mean_js": float(np.mean(tiled_js)) if tiled_js else 0.0,
                "tiled_bg_own_tile_count": tiled_own_count,
                "tiled_bg_donor_fallback_count": tiled_donor_count,
            },
            "cam_attribution": {
                "cam_layer": model_spec.cam_layer_note,
                "dilation_px": dil,
                "bg_area_frac": mean_area,
                "mean_signed_bg_mass_frac": float(
                    np.mean([np.mean(cam_signed[a]) for a in ATTRS if cam_signed[a]])
                )
                if any(cam_signed.values())
                else 0.0,
                "mean_pos_bg_mass_frac": float(
                    np.mean([np.mean(cam_pos[a]) for a in ATTRS if cam_pos[a]])
                )
                if any(cam_pos.values())
                else 0.0,
                "per_head": {
                    a: {
                        "signed_bg_mass_frac": float(np.mean(cam_signed[a]))
                        if cam_signed[a]
                        else 0.0,
                        "pos_bg_mass_frac": float(np.mean(cam_pos[a])) if cam_pos[a] else 0.0,
                    }
                    for a in ATTRS
                },
            },
        }
        runs.put_json(cache_p, entry)
        results_by_key[model_spec.key] = entry

    return {
        "schema": 2,
        "cohort": f"development_validation_{len(val_rows)}",
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "donor_source": f"training_only_{len(train_ids)}_images_3_shared_swaps",
        "donor_count": int(donor_bank["meta"]["donor_count"]),
        "separate_from_checkpoint_selection": True,
        "note": (
            "Behavioral swap flip rates and absolute perturbed accuracy measure causal sensitivity "
            "to training-only background replacement; Grad-CAM background mass is reported "
            "separately and is not post-hoc equalized across architectures."
        ),
        "models": results_by_key,
    }


def run_photometric_diagnostic(
    root: Path,
    model_specs: list[ModelSpec],
    *,
    rows: list[dict[str, object]] | None = None,
    mapping: dict[str, str] | None = None,
    index: dict[str, object] | None = None,
    split_fp: str | None = None,
    models_base: Path | None = None,
    results_base: Path | None = None,
) -> dict[str, object]:
    """Fixed paired full-RGB photometric stress diagnostics reporting BOTH flips AND absolute accuracy."""
    root = Path(root).resolve()
    if rows is None or mapping is None or index is None or split_fp is None:
        rows, mapping, _, _, index, _, split_fp, _ = load_split_burst(root)

    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_rows = [row_by_id[s] for s in val_ids]

    results_by_key: dict[str, dict[str, object]] = {}
    for model_spec in model_specs:
        _, ckpt_dir, res_dir = _model_dirs(
            root, model_spec, models_base=models_base, results_base=results_base
        )
        best_pt = ckpt_dir / "best.pt"
        best_sha = file_hash(best_pt)
        cache_p = res_dir / "photometric_diagnostic.json"
        if cache_p.is_file():
            cached = json.loads(cache_p.read_text())
            if (
                cached.get("best_sha256") == best_sha
                and cached.get("split_fingerprint") == split_fp
            ):
                results_by_key[model_spec.key] = cached
                continue

        meta_p = res_dir / "metadata.json"
        cfg = Config.model_validate(json.loads(meta_p.read_text())["identity"]["config"])
        enc_spec = ALL_ENCODERS[model_spec.encoder_key]

        initialize(cfg)
        ck = torch.load(best_pt, map_location="cpu", weights_only=True)
        model = (
            RgbModel(cfg, model_spec, allow_weights=False, restore=True)
            .to(cfg.training.device)
            .eval()
        )
        model.load_state_dict(ck["model"], strict=True)
        dev = cfg.training.device

        cond_names = [name for name, _ in PHOTOMETRIC_CONDITIONS]
        cond_ok: dict[str, int] = dict.fromkeys(cond_names, 0)
        cond_flips: dict[str, int] = dict.fromkeys(cond_names, 0)
        cond_js: dict[str, list[float]] = {c: [] for c in cond_names}
        cond_nll: dict[str, list[float]] = {c: [] for c in cond_names}
        cond_clip: dict[str, list[float]] = {c: [] for c in cond_names}
        view_fb_count = 0

        def _to_x(arr_u8: np.ndarray, *, target_dev: str = dev, enc=enc_spec) -> torch.Tensor:
            t = torch.from_numpy(np.array(arr_u8, copy=True)).permute(2, 0, 1).float() / 255.0
            return normalize(t, enc.mean, enc.std).unsqueeze(0).to(target_dev)

        rec_root = record_dir(root, cfg.data.cache_version)
        for row in val_rows:
            sid = str(row["sample_id"])
            y_true = joint_id([row[a] for a in ATTRS], ATTRS)
            rec_meta = json.loads((rec_root / f"{sid}.json").read_text())
            has_valid_loc = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
            if has_valid_loc:
                native_key = "cropped"
            else:
                native_key = "uncropped"
                view_fb_count += 1

            img, fg_u8, rec = read_native_view_and_fg(
                root, cfg.data.cache_version, row, index, native_key
            )
            rgb_u8, content_np = deterministic_letterbox_rgb(
                img, cfg.data.size, enc_spec.interpolation
            )
            _, support_np, _ = project_aligned_planes(
                img, fg_u8, cfg.data.size, enc_spec.interpolation, angle_deg=0.0
            )
            if not (bool(rec["color_valid"][0]) and not bool(rec["reason"])):
                support_np = np.zeros_like(support_np)

            tensors = []
            for cname, cdict in PHOTOMETRIC_CONDITIONS:
                pert_u8, cfrac = apply_full_rgb_photometric(rgb_u8, content_np, support_np, cdict)
                cond_clip[cname].append(cfrac)
                tensors.append(_to_x(pert_u8))

            c_t = torch.from_numpy(content_np).unsqueeze(0).unsqueeze(0).to(dev)
            # Run in chunks of 4 to stay well below VRAM limit on every encoder!
            preds_all: list[int] = []
            probs_all: list[np.ndarray] = []
            with torch.inference_mode():
                for i0 in range(0, len(tensors), 4):
                    x_b = torch.cat(tensors[i0 : i0 + 4], dim=0)
                    c_b = c_t.expand(len(x_b), -1, -1, -1)
                    with torch.autocast(
                        dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
                    ):
                        out_b = model(x_b, c_b)
                    pr_b = probabilities(out_b, ATTRS)
                    preds_all.extend(pr_b["prediction"].detach().cpu().tolist())
                    probs_all.extend(pr_b["joint"].detach().cpu().numpy())

            p_id = preds_all[0]
            j_id = probs_all[0]
            for idx_c, cname in enumerate(cond_names):
                pc = preds_all[idx_c]
                jc = probs_all[idx_c]
                cond_ok[cname] += int(pc == y_true)
                cond_flips[cname] += int(pc != p_id)
                cond_js[cname].append(_js_divergence_np(j_id, jc))
                cond_nll[cname].append(float(-math.log(max(float(jc[y_true]), 1e-15))))

        del model
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        n_val = max(1, len(val_rows))
        cond_summary: dict[str, dict[str, float]] = {}
        non_id_accs, non_id_flips = [], []
        for cname in cond_names:
            acc = cond_ok[cname] / n_val
            flp = cond_flips[cname] / n_val
            cond_summary[cname] = {
                "accuracy": acc,
                "correct": cond_ok[cname],
                "flip_rate": flp,
                "flips": cond_flips[cname],
                "mean_js": float(np.mean(cond_js[cname])),
                "nll": float(np.mean(cond_nll[cname])),
                "mean_clip_frac": float(np.mean(cond_clip[cname])),
            }
            if cname != "identity":
                non_id_accs.append(acc)
                non_id_flips.append(flp)

        entry = {
            "schema": 3,
            "key": model_spec.key,
            "display_name": model_spec.display_name,
            "split_fingerprint": split_fp,
            "best_sha256": best_sha,
            "image_size": int(cfg.data.size),
            "eval_view": "cropped",
            "view_fallback_count": view_fb_count,
            "samples": len(val_rows),
            "mean_perturbed_accuracy": float(np.mean(non_id_accs)) if non_id_accs else 0.0,
            "mean_perturbed_flip_rate": float(np.mean(non_id_flips)) if non_id_flips else 0.0,
            "conditions": cond_summary,
        }
        runs.put_json(cache_p, entry)
        results_by_key[model_spec.key] = entry

    return {
        "schema": 2,
        "cohort": f"development_validation_{len(val_rows)}",
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "separate_from_checkpoint_selection": True,
        "conditions": [name for name, _ in PHOTOMETRIC_CONDITIONS],
        "models": results_by_key,
    }


def _scrub(text: str, root: Path) -> str:
    user = getpass.getuser()
    return text.replace(str(root), "<REPO>").replace(f"/home/{user}", "<HOME>")


def _git_provenance(root: Path) -> tuple[dict[str, object], str]:
    info: dict[str, object] = {}
    diff = ""
    try:
        info["revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain=v1"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        info["dirty"] = bool(status.strip())
        info["status_lines"] = [ln for ln in status.splitlines() if ln.strip()]
        diff = subprocess.check_output(
            [
                "git",
                "diff",
                "HEAD",
                "--",
                ".",
                ":!results",
                ":!models",
                ":!data",
                ":!outputs",
                ":!no-upload",
            ],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        info["revision"] = "unavailable"
    return info, diff


def verify_review_zip(
    zip_path: Path,
    *,
    forbidden_test_ids: set[str] | None = None,
    forbidden_strings: tuple[str, ...] = ("/home/", "data/raw/"),
) -> dict[str, object]:
    """Strict sanitization and SHA-256 manifest verification for the review ZIP."""
    zip_path = Path(zip_path).resolve()
    errors: list[str] = []
    text_exts = (".md", ".json", ".csv", ".yaml", ".txt", ".patch", ".sha256")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "MANIFEST.sha256" not in names or "REPORT.md" not in names:
            errors.append("missing MANIFEST.sha256 or REPORT.md")
        manifest_text = (
            zf.read("MANIFEST.sha256").decode("utf-8") if "MANIFEST.sha256" in names else ""
        )
        expected: dict[str, str] = {}
        for line in manifest_text.splitlines():
            if line.strip():
                h, fn = line.split("  ", 1)
                expected[fn] = h
        for name in names:
            low = name.lower()
            if any(low.endswith(ext) for ext in FORBIDDEN_ZIP_EXTS):
                errors.append(f"forbidden binary extension in ZIP: {name}")
            if Path(name).name in FORBIDDEN_ZIP_NAMES:
                errors.append(f"forbidden private file in ZIP: {name}")
            if name in ("MANIFEST.sha256", "manifest.json"):
                continue
            blob = zf.read(name)
            digest = hashlib.sha256(blob).hexdigest()
            if expected.get(name) != digest:
                errors.append(f"checksum mismatch for {name}")
            if any(low.endswith(ext) for ext in text_exts):
                txt = blob.decode("utf-8", errors="replace")
                if not name.startswith(("code/", "provenance/")):
                    for fs in forbidden_strings:
                        if fs in txt:
                            errors.append(f"forbidden path fragment {fs!r} in {name}")
                else:
                    user_home = f"/home/{getpass.getuser()}"
                    if user_home in txt:
                        errors.append(f"unscrubbed home path {user_home!r} in {name}")
                if forbidden_test_ids:
                    for tid in forbidden_test_ids:
                        if tid in txt:
                            errors.append(f"forbidden test sample_id leaked in {name}")
                            break
    return {
        "ok": not errors,
        "errors": errors,
        "file_count": len(names),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": file_hash(zip_path),
    }


def build_report_and_zip(
    root: Path,
    *,
    evals_by_key: dict[str, dict[str, object]],
    bg_diag: dict[str, object] | None,
    photo_diag: dict[str, object] | None,
    preflight_info: dict[str, object],
    policy: TrainingPolicy,
    batch_policy_map: dict[str, dict[str, object]],
    groups: dict[str, str],
    dev_waves: dict[str, str],
    test_ids: set[str],
    results_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Generate results/summary.{csv,json}, results/REPORT.md, and sanitized review ZIP."""
    root = Path(root).resolve()
    r_root = Path(results_base).resolve() if results_base is not None else confined(root, "results")
    r_root.mkdir(parents=True, exist_ok=True)
    out_zip = zip_path or confined(root, f"no-upload/seedra-{policy.size}-review.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    ordered_keys = [m.key for m in MODEL_SPECS if m.key in evals_by_key]

    # Collect contemporaneous per-run provenance from each model's own metadata.json.
    per_model_provenance: dict[str, dict[str, object]] = {}
    for key in ordered_keys:
        mp = r_root / key / "metadata.json"
        if mp.is_file():
            md = json.loads(mp.read_text())
            ident = md.get("identity", {})
            per_model_provenance[key] = {
                "run_id": md.get("id"),
                "created": md.get("created"),
                "training_seed": ident.get("config", {}).get("training", {}).get("seed"),
                "size": ident.get("config", {}).get("data", {}).get("size"),
                "validation_view": ident.get(
                    "validation_view", "cropped_rgb_with_original_fallback"
                ),
                "view_cam_base": ident.get("view_cam_base"),
                "epochs": ident.get("config", {}).get("training", {}).get("epochs"),
                "patience": ident.get("config", {}).get("training", {}).get("patience"),
                "cam_epochs": ident.get("cam_epochs", DEFAULT_CAM_EPOCHS),
                "backbone_lr": ident.get("config", {}).get("training", {}).get("backbone_lr"),
                "head_lr": ident.get("config", {}).get("training", {}).get("lr"),
                "readout_revision": ident.get("readout_revision"),
            }

    # Paired bootstrap contrasts: SEEDRA minus matched ConvNeXt-Tiny (primary) + 6 exploratory baselines.
    primary_right = "seedra"
    primary_left = "convnext_tiny"
    contrasts: dict[str, dict[str, object]] = {}
    per_class_diff_primary: list[dict[str, object]] = []
    if primary_right in evals_by_key:
        er = evals_by_key[primary_right]
        rr = sorted(er["records"], key=lambda x: x["sample_id"])
        sids_r = [x["sample_id"] for x in rr]
        y_arr = np.array([x["truth"] for x in rr], dtype=int)
        pr_arr = np.array([x["prediction"] for x in rr], dtype=int)
        probr = np.array([x["probability"] for x in rr], dtype=np.float64)
        idx = np.arange(len(y_arr))
        oh = np.eye(8)[y_arr]
        nll_r = -np.log(np.clip(probr[idx, y_arr], 1e-15, 1.0))
        br_r = np.sum((oh - probr) ** 2, axis=1)
        g_list = [str(groups.get(s, s)) for s in sids_r]

        for mspec in MODEL_SPECS:
            if mspec.key == primary_right or mspec.key not in evals_by_key:
                continue
            el = evals_by_key[mspec.key]
            rl = sorted(el["records"], key=lambda x: x["sample_id"])
            assert [x["sample_id"] for x in rl] == sids_r
            pl_arr = np.array([x["prediction"] for x in rl], dtype=int)
            probl = np.array([x["probability"] for x in rl], dtype=np.float64)
            nll_l = -np.log(np.clip(probl[idx, y_arr], 1e-15, 1.0))
            br_l = np.sum((oh - probl) ** 2, axis=1)

            boot = _group_bootstrap(
                y_arr,
                pl_arr,
                g_list,
                preds_right=pr_arr,
                nll_pair=(nll_l, nll_r),
                brier_pair=(br_l, br_r),
                reps=1000,
                seed=DIAGNOSTIC_SEED,
                training_seed=policy.seed,
            )
            acc_d = float(boot["accuracy_delta"])
            outcome = (
                "tie" if abs(acc_d) < 1e-12 else ("seedra_win" if acc_d > 0 else "baseline_win")
            )
            tier = "primary" if mspec.key == primary_left else "exploratory"
            per_cls_split = []
            for c in range(8):
                mc = y_arr == c
                sup = int(mc.sum())
                sr_ok = int(np.sum(pr_arr[mc] == c))
                bl_ok = int(np.sum(pl_arr[mc] == c))
                per_cls_split.append(
                    {
                        "class": c,
                        "support": sup,
                        "seedra_correct": sr_ok,
                        "baseline_correct": bl_ok,
                        "delta_correct": sr_ok - bl_ok,
                        "delta_recall": (sr_ok - bl_ok) / max(1, sup),
                    }
                )
            if mspec.key == primary_left:
                per_class_diff_primary = per_cls_split

            bu_r = er.get("bad_usta", {}).get("joint_recall")
            bu_l = el.get("bad_usta", {}).get("joint_recall")
            bu_delta = float(bu_r - bu_l) if (bu_r is not None and bu_l is not None) else None
            qerr_delta = int(
                er["quality_errors"]["total_quality_errors"]
                - el["quality_errors"]["total_quality_errors"]
            )

            contrasts[f"{primary_right}_minus_{mspec.key}"] = {
                "tier": tier,
                "right": primary_right,
                "left": mspec.key,
                "left_display_name": mspec.display_name,
                "same_backbone": mspec.key == primary_left,
                "outcome": outcome,
                "correct_delta": int(er["correct"] - el["correct"]),
                "quality_error_delta": qerr_delta,
                "bad_usta_joint_recall_delta": bu_delta,
                "per_class_split": per_cls_split,
                **boot,
            }

    # Gather training compute telemetry & histories.
    histories: dict[str, list[dict[str, object]]] = {}
    compute_by_key: dict[str, dict[str, object]] = {}
    for key in ordered_keys:
        hp = r_root / key / "history.json"
        if hp.is_file():
            hist = json.loads(hp.read_text())
            histories[key] = hist
            train_s = sum(float(h.get("seconds", 0.0)) for h in hist)
            peak_b = max((h["train"].get("peak_cuda_bytes") or 0) for h in hist) if hist else 0
            cam_elig = sum(int(h["train"]["cam_telemetry"]["eligible"]) for h in hist)
            cam_loss_ep1 = hist[0]["train"]["cam_loss"] if hist else 0.0
            compute_by_key[key] = {
                "epochs_completed": len(hist),
                "train_seconds": round(train_s, 1),
                "peak_train_vram_gib": round(peak_b / 2**30, 2) if peak_b else None,
                "total_cam_eligible_draws": cam_elig,
                "ep1_cam_loss": round(float(cam_loss_ep1), 6),
            }

    # Build summary.csv and summary.json.
    summary_rows: list[dict[str, object]] = []
    for key in ordered_keys:
        ms = get_model_spec(key)
        ev = evals_by_key[key]
        j = ev["metrics"]["joint"]
        cal = j["calibration"]
        gi = ev["group_interval"]
        att = ev["metrics"]["attributes"]
        bp = batch_policy_map.get(key, {})
        rc = compute_by_key.get(key, {})
        summary_rows.append(
            {
                "order": ms.order,
                "key": key,
                "display_name": ms.display_name,
                "encoder_key": ms.encoder_key,
                "head_type": ms.head_type,
                "best_epoch": ev["best_epoch"],
                "epochs_completed": rc.get("epochs_completed"),
                "correct": ev["correct"],
                "samples": ev["samples"],
                "meets_90pct": ev["meets_90pct_target"],
                "accuracy": round(float(j["accuracy"]), 6),
                "acc_ci_low": round(float(gi["accuracy_ci95"][0]), 6),
                "acc_ci_high": round(float(gi["accuracy_ci95"][1]), 6),
                "macro_f1_all": round(float(j["macro_f1_all"]), 6),
                "f1_ci_low": round(float(gi["macro_f1_ci95"][0]), 6),
                "f1_ci_high": round(float(gi["macro_f1_ci95"][1]), 6),
                "balanced_accuracy": round(float(j["balanced_accuracy"]), 6),
                "license_acc": round(float(att["license_status"]["from_joint"]["accuracy"]), 6),
                "crop_acc": round(float(att["crop_type"]["from_joint"]["accuracy"]), 6),
                "quality_acc": round(float(att["quality"]["from_joint"]["accuracy"]), 6),
                "quality_errors": ev["quality_errors"]["total_quality_errors"],
                "bad_usta_joint_recall": (
                    round(float(ev["bad_usta"]["joint_recall"]), 6)
                    if ev.get("bad_usta", {}).get("joint_recall") is not None
                    else ""
                ),
                "bad_usta_category_recall": (
                    round(float(ev["bad_usta"]["category_recall"]), 6)
                    if ev.get("bad_usta", {}).get("category_recall") is not None
                    else ""
                ),
                "eval_view": ev.get("eval_view", "original"),
                "val_fallbacks": ev.get("fallback_count", 0),
                "nll": round(float(cal["nll"]), 6),
                "brier": round(float(cal["brier"]), 6),
                "ece": round(float(cal["ece"]), 6),
                "aurc": round(float(cal["aurc"]), 6),
                "mask_iou": (
                    round(float(ev["mask_agreement"]["mean_iou"]), 6)
                    if ev["mask_agreement"]["mean_iou"] is not None
                    else ""
                ),
                "batch": bp.get("batch", DEFAULT_BATCH),
                "accumulation": bp.get("accumulation", DEFAULT_ACCUM),
                "bn_layers": bp.get("bn_layer_count", ""),
                "train_seconds": rc.get("train_seconds"),
                "peak_vram_gib": rc.get("peak_train_vram_gib"),
            }
        )

    sum_csv_buf = io.StringIO()
    if summary_rows:
        sw = csv.DictWriter(sum_csv_buf, fieldnames=list(summary_rows[0].keys()))
        sw.writeheader()
        sw.writerows(summary_rows)
    with runs.atomic(r_root / "summary.csv") as tmp:
        tmp.write_text(sum_csv_buf.getvalue(), encoding="utf-8")

    # Separate observed ranking (strictly descriptive, NOT external generalization claim).
    ranking = sorted(
        [
            {
                "key": r["key"],
                "display_name": r["display_name"],
                "correct": r["correct"],
                "accuracy": r["accuracy"],
                "macro_f1_all": r["macro_f1_all"],
                "nll": r["nll"],
            }
            for r in summary_rows
        ],
        key=lambda x: (-float(x["accuracy"]), -float(x["macro_f1_all"]), float(x["nll"])),
    )

    first_prov = per_model_provenance.get(ordered_keys[0], {}) if ordered_keys else {}
    rec_size = first_prov.get("size") or policy.size
    rec_seed = first_prov.get("training_seed")
    if rec_seed is None:
        rec_seed = policy.seed
    rec_cam = first_prov.get("view_cam_base") or VIEW_CAM_BASE
    rec_epochs = first_prov.get("epochs") or policy.epochs
    rec_patience = first_prov.get("patience") or policy.patience
    rec_cam_epochs = first_prov.get("cam_epochs") or policy.cam_epochs
    rec_bb_lr = first_prov.get("backbone_lr") or policy.backbone_lr
    rec_hd_lr = first_prov.get("head_lr") or policy.head_lr
    rec_dil = scale_dilation_px(int(rec_size), 4)

    summary_json = {
        "schema": VAL_METRICS_SCHEMA,
        "campaign": CAMPAIGN_ID,
        "cohort": "development_validation",
        "exploratory_only": True,
        "training_seed": int(rec_seed),
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "bootstrap_seed": DIAGNOSTIC_SEED,
        "image_size": int(rec_size),
        "uncertainty_method": "class_stratified_whole_group_bootstrap",
        "multiple_comparison_policy": (
            "Primary architectural contrast is seedra minus convnext_tiny (same backbone, unadjusted 95% "
            "class-stratified whole-group bootstrap CI). The six cross-backbone baseline contrasts are "
            "exploratory; any inferential claim across them requires Holm-Bonferroni family-wise adjustment "
            "across m=6 exploratory pairs (nominal alpha/m = 0.05/6 = 0.00833 for the smallest p-value). "
            f"Intervals are conditional on the sampled capture-burst groups under single-seed training "
            f"(training_seed={rec_seed}, bootstrap_seed={DIAGNOSTIC_SEED}); any class with only 1 "
            "sampled group cannot estimate between-group variation."
        ),
        "generated_utc": _utc(),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": preflight_info["split_fingerprint"],
        "parent_split_fingerprint": PARENT_FINGERPRINT,
        "holdout_sha256": HOLDOUT_SHA256,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "training_policy": policy.to_dict(),
        "per_model_provenance": per_model_provenance,
        "models_completed": len(ordered_keys),
        "unique_models": ordered_keys,
        "seedra_target": {"ratio": 0.90, "min_correct": SEEDRA_TARGET_CORRECT, "total": TARGET_VAL},
        "models": summary_rows,
        "observed_dev_ranking_descriptive_only": ranking,
        "paired_contrasts": contrasts,
        "primary_per_class_split": per_class_diff_primary,
        "historical_context": HISTORICAL_CONTEXT,
    }
    runs.put_json(r_root / "summary.json", summary_json)

    # Render comprehensive REPORT.md.
    sa = preflight_info["split_audit"]
    vl_a = sa["val_leakage_audit"]
    adj_a = sa["adjacent_same_class_frame_edges_crossing"]
    ann_a = sa["annotated_partitions"]
    lines: list[str] = [
        f"# SEEDRA {rec_size}×{rec_size} Second Campaign — Development Validation Report",
        "",
        f"> **Campaign:** `{CAMPAIGN_ID}` (distinct from archived Campaign 1 at `results/archive/2026-12-30_campaign1_224_burst_70_15_15/`).",
        f"> **Cohort Label:** **INTERNAL DEVELOPMENT VALIDATION ONLY** (`{SPLIT_VERSION}`, `n={TARGET_VAL}`, `{sa['distinct_groups']['val']}` whole burst super-groups across all 8 classes, `{vl_a['different_calendar_day_from_train']}/{vl_a['samples']}` (`{vl_a['different_calendar_day_frac']:.1%}`) on calendar days absent from class training, deterministic cached cropped RGB with local background and full-frame localization fallback kept in denominator, training seed `{rec_seed}`).",
        f"> **Split & Leakage Disclosure:** This internal grouped split keeps all 76 class-pure capture-burst super-groups indivisible (`0` cross-partition byte/pixel duplicates, `0` same-class same-day 64-bit DCT perceptual-hash `d <= 4` crossings, `0` same-day adjacent-frame crossings, `{adj_a['all_days']}` all-day adjacent-frame crossing across the midnight calendar-day boundary `IMG_3041`/`IMG_3042`, and `{ann_a.get('test', 0)}` historical preprocessing references in internal test / `{ann_a.get('val', 0)}` in val). Historical splits (`classification_v2`, `classification_v3_70_15_15`, archived prior v4 `11bfdbac…`) and `outputs/confirmatory/access.jsonl` (7 closed events) remain untouched.",
        f"> **Uncertainty & Scope:** 95% CIs use 1,000-draw **class-stratified whole-group bootstrap** (bootstrap seed `{DIAGNOSTIC_SEED}`, sampling each class's original group count with replacement using identical draws for both arms), conditional on the sampled groups under single-seed training (`training_seed={rec_seed}`). Any class with only 1 sampled group cannot estimate between-group variation. Classifiers accept pre-cropped RGB with localization as an upstream dependency. **Do not infer an architectural gain by comparing this `{rec_size}×{rec_size}` burst-grouped campaign directly to historical 512×512 or similarity-only runs.**",
        "",
        f"- **Generated (UTC):** `{_utc()}`",
        f"- **Code digest:** `{code_digest(root)}`",
        f"- **Split:** `{SPLIT_VERSION}` (`{preflight_info['split_fingerprint']}`), parent `classification_v2` (`{PARENT_FINGERPRINT}`), `native_union_v1` (`{NATIVE_INDEX_SHA256}`)",
        f"- **Recorded Recipe (from per-run metadata):** `{rec_size}×{rec_size}`, `BF16`, AdamW (backbone `{rec_bb_lr:g}`, head `{rec_hd_lr:g}`, wd `0.03`), effective batch `{policy.effective_batch}`, max `{rec_epochs}` epochs (cosine LR over `{rec_epochs}` epochs, `7.5%` warmup), patience `{rec_patience}`, training seed `{rec_seed}` (diagnostic/bootstrap seed `{DIAGNOSTIC_SEED}`), CAM base `{rec_cam['original']}` orig / `{rec_cam['cropped']}` crop / `{rec_cam['segmented']}` seg (independent cosine decay to exact `0.0` at epoch `{rec_cam_epochs}`, `0.0` thereafter, dilation `{rec_dil} px` at `{rec_size}×{rec_size}`)",
        f"- **SEEDRA Architecture (`{READOUT_REVISION}`):** Direct native-backbone binary heads + attribute-specific gated evidence residuals + post-LayerNorm adaptive photometric reliability gating.",
        f"- **SEEDRA Predeclared Target:** `>= 90.0%` joint validation accuracy (`>= {SEEDRA_TARGET_CORRECT}/{TARGET_VAL}` correct at the selected checkpoint)",
        f"- **Region derivation note (SEEDRA):** {REGION_DERIVATION_NOTE}",
        "",
        f"## 1. Development Validation Table (Deterministic Cropped RGB, n={TARGET_VAL})",
        f"| # | Model | Key | Best Ep | Done | Correct/{TARGET_VAL} | Acc (95% CI) | Macro-F1 (95% CI) | Bal. Acc | Lic/Crop/Qual | Qual Err | Bad Usta Rec (Jnt/Cat) | NLL | Brier | ECE | Mask IoU | Batch (BN) | Time (s) | VRAM |",
        "|---:|---|---|---:|---:|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in summary_rows:
        miou_s = f"{r['mask_iou']:.4f}" if r["mask_iou"] != "" else "—"
        vram_s = f"{r['peak_vram_gib']:.2f}G" if r["peak_vram_gib"] is not None else "n/a"
        bn_s = f"{r['batch']}×{r['accumulation']} (BN={r['bn_layers']})"
        bu_s = (
            f"{r['bad_usta_joint_recall']:.4f}/{r['bad_usta_category_recall']:.4f}"
            if r["bad_usta_joint_recall"] != ""
            else "—"
        )
        flag = (
            " ✓"
            if (r["key"] == primary_right and r["meets_90pct"])
            else (" ✗" if r["key"] == primary_right else "")
        )
        lines.append(
            f"| {r['order']} | {r['display_name']} | `{r['key']}` | {r['best_epoch']} | {r['epochs_completed']} | "
            f"{r['correct']}/{r['samples']}{flag} | "
            f"{r['accuracy']:.4f} [{r['acc_ci_low']:.4f}, {r['acc_ci_high']:.4f}] | "
            f"{r['macro_f1_all']:.4f} [{r['f1_ci_low']:.4f}, {r['f1_ci_high']:.4f}] | "
            f"{r['balanced_accuracy']:.4f} | {r['license_acc']:.3f}/{r['crop_acc']:.3f}/{r['quality_acc']:.3f} | "
            f"{r['quality_errors']} | {bu_s} | {r['nll']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | "
            f"{miou_s} | {bn_s} | {r['train_seconds']} | {vram_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Comparisons (SEEDRA minus Baseline, 1,000 Class-Stratified Whole-Group Bootstrap Draws)",
            f"- **Primary architectural comparison:** `{primary_right}` vs `{primary_left}` (identical `convnext_tiny` backbone; unadjusted 95% class-stratified whole-group bootstrap CI, conditional on sampled groups).",
            f"- **Validation groups per class:** `{sa['partition_groups_per_class']['val']}` (single-group val classes: `{sa['single_group_classes']['val']}`; note that any one-group class cannot estimate between-group variation).",
            "- **Exploratory cross-backbone comparisons:** `seedra` vs the 6 remaining baselines (`m=6`); any inferential claim across exploratory pairs requires Holm–Bonferroni family-wise adjustment (`α/6 = 0.00833` for the smallest p-value). Single-seed conditional dev intervals do not establish external generalization.",
            "",
            "| Tier | Comparison | Outcome | Δ Correct | Δ Qual Err | Δ Bad Usta Rec | Acc Δ (95% CI) | Macro-F1 Δ (95% CI) | NLL Δ (95% CI) | Brier Δ (95% CI) |",
            "|---|---|---|---:|---:|---:|---|---|---|---|",
        ]
    )
    for ck, cv in contrasts.items():
        bu_d_s = (
            f"{cv['bad_usta_joint_recall_delta']:+.4f}"
            if cv.get("bad_usta_joint_recall_delta") is not None
            else "—"
        )
        lines.append(
            f"| **{cv['tier']}** | `{ck}` | `{cv['outcome']}` | {cv['correct_delta']:+d} | "
            f"{cv['quality_error_delta']:+d} | {bu_d_s} | "
            f"{cv['accuracy_delta']:+.4f} [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
            f"{cv['macro_f1_delta']:+.4f} [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] | "
            f"{cv['nll_delta']:+.4f} [{cv['nll_ci95'][0]:+.4f}, {cv['nll_ci95'][1]:+.4f}] | "
            f"{cv['brier_delta']:+.4f} [{cv['brier_ci95'][0]:+.4f}, {cv['brier_ci95'][1]:+.4f}] |"
        )

    if per_class_diff_primary:
        lines.extend(
            [
                "",
                f"### Primary Contrast (`{primary_right}` − `{primary_left}`) Split Across the 8 Joint Classes",
                f"| Joint Class | Support | `{primary_right}` Correct | `{primary_left}` Correct | Δ Correct | Δ Recall |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row_c in per_class_diff_primary:
            lines.append(
                f"| c{row_c['class']} | {row_c['support']} | {row_c['seedra_correct']} | "
                f"{row_c['baseline_correct']} | {row_c['delta_correct']:+d} | {row_c['delta_recall']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Descriptive Observed Dev-Val Ranking (Separate from Statistical/Generalization Claims)",
        ]
    )
    for rank_i, item in enumerate(ranking, 1):
        lines.append(
            f"{rank_i}. `{item['key']}` ({item['display_name']}): "
            f"`{item['correct']}/{TARGET_VAL}` (`{item['accuracy']:.4f}`), "
            f"Macro-F1 `{item['macro_f1_all']:.4f}`, NLL `{item['nll']:.4f}`"
        )

    lines.extend(
        [
            "",
            "## 4. Architecture, Normalization, Pretraining, BatchNorm & CAM Coverage Differences",
            "| Key | Backbone | Pretraining | Norm (mean / std, interp) | Dropout | Mask Sup. | CAM Layer & Coverage |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for ms in MODEL_SPECS:
        enc = ALL_ENCODERS[ms.encoder_key]
        lines.append(
            f"| `{ms.key}` | `{ms.encoder_key}` | {ms.pretraining} | "
            f"`{list(enc.mean)}` / `{list(enc.std)}`, `{enc.interpolation}` | "
            f"{ms.dropout_note} | {'Yes (0.1 aux)' if ms.mask_loss else 'No'} | {ms.cam_layer_note} |"
        )

    lines.extend(
        ["", "## 5. Per-Class & Wave-Stratified Recall Counts (Sparse Cells Flagged: support < 10)"]
    )
    for key in ordered_keys:
        ev = evals_by_key[key]
        j = ev["metrics"]["joint"]
        recalls = ", ".join(f"c{c['id']}({c['support']}):{c['recall']:.3f}" for c in j["per_class"])
        lines.append(f"### `{key}` ({ev['display_name']})")
        lines.append(f"- **Overall per-class recalls:** {recalls}")
        lines.append(
            f"- **Quality errors:** total={ev['quality_errors']['total_quality_errors']} "
            f"(bad→good={ev['quality_errors']['false_good_bad_as_good']}, "
            f"good→bad={ev['quality_errors']['false_bad_good_as_bad']}, "
            f"by class={ev['quality_errors']['errors_by_true_joint_class']})"
        )
        for w, wm in sorted(ev["wave_metrics"].items()):
            cells_s = ", ".join(
                f"c{c['class']}:{c['correct']}/{c['support']}"
                + (" [SPARSE]" if c["sparse"] and c["support"] > 0 else "")
                for c in wm["per_class_recall_counts"]
                if c["support"] > 0
            )
            lines.append(
                f"- **Wave `{w}` (n={wm['samples']}):** acc=`{wm['joint']['accuracy']:.4f}`, "
                f"macro-F1(present)=`{wm['joint']['macro_f1_present']:.4f}`, "
                f"NLL=`{wm['calibration']['nll']:.4f}` | {cells_s}"
            )

    if bg_diag is not None:
        lines.extend(
            [
                "",
                "## 6. Separate Paired Background-Swap & Grad-CAM Diagnostic (Training-Only Donors)",
                "- *Kept strictly separate from clean validation and checkpoint selection. Reports both flip rates AND absolute perturbed accuracy; Grad-CAM background mass is reported separately without post-hoc equalization. Legacy `bg_only` is labeled **Seed-Shaped Occl.** because neutral-128 foreground masking encodes silhouette shape/scale; **Tiled BG-Only** is the shape-independent seed-free tile control.*",
                "",
                "| Key | Elig/Excl | Dil | Clean Acc | 3-Swap Acc | 3-Swap Flip | Swap JS | Neutral Acc (Flip) | Seed-Shaped Occl. Acc (Flip) | Tiled BG-Only Acc (Flip) | Signed CAM BG | Pos CAM BG |",
                "|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|",
            ]
        )
        for key in ordered_keys:
            entry = bg_diag["models"].get(key)
            if not entry:
                continue
            b = entry["behavioral"]
            c = entry["cam_attribution"]
            t_acc = b.get("tiled_bg_only_accuracy")
            t_flp = b.get("tiled_bg_only_flip_rate")
            tiled_s = f"{t_acc:.4f} ({t_flp:.4f})" if t_acc is not None else "—"
            lines.append(
                f"| `{key}` | {entry['eligible']}/{entry['excluded_invalid_mask']} | "
                f"{entry.get('dilation_px', 4)}px | "
                f"{b['clean_accuracy']:.4f} | {b['swap_mean_accuracy']:.4f} | "
                f"{b['swap_mean_flip_rate']:.4f} | {b['swap_mean_js']:.4f} | "
                f"{b['neutral_fill_accuracy']:.4f} ({b['neutral_fill_flip_rate']:.4f}) | "
                f"{b['bg_only_accuracy']:.4f} ({b['bg_only_flip_rate']:.4f}) | "
                f"{tiled_s} | "
                f"{c['mean_signed_bg_mass_frac']:.4f} | {c['mean_pos_bg_mass_frac']:.4f} |"
            )

    if photo_diag is not None:
        lines.extend(
            [
                "",
                "## 7. Separate Paired Photometric Stress Diagnostic (Full Original RGB)",
                "- *Reports both prediction flip rates AND absolute accuracy under fixed photometric shifts.*",
                "",
                "| Key | Identity Acc | Mean Perturbed Acc | Mean Flip Rate | EV +0.70 Acc (Flip) | Sat 0.70 Acc (Flip) | Grayscale Acc (Flip) | Equalized FG Acc (Flip) |",
                "|---|---:|---:|---:|---|---|---|---|",
            ]
        )
        for key in ordered_keys:
            entry = photo_diag["models"].get(key)
            if not entry:
                continue
            cs = entry["conditions"]
            lines.append(
                f"| `{key}` | {cs['identity']['accuracy']:.4f} | "
                f"{entry['mean_perturbed_accuracy']:.4f} | {entry['mean_perturbed_flip_rate']:.4f} | "
                f"{cs['ev_p070']['accuracy']:.4f} ({cs['ev_p070']['flip_rate']:.4f}) | "
                f"{cs['sat_070']['accuracy']:.4f} ({cs['sat_070']['flip_rate']:.4f}) | "
                f"{cs['grayscale']['accuracy']:.4f} ({cs['grayscale']['flip_rate']:.4f}) | "
                f"{cs['equalized_fg_means']['accuracy']:.4f} ({cs['equalized_fg_means']['flip_rate']:.4f}) |"
            )

    seedra_ev = evals_by_key.get("seedra")
    if seedra_ev and seedra_ev.get("seedra_gate_summary"):
        gs = seedra_ev["seedra_gate_summary"]
        rg = gs["residual_gates"]
        lines.extend(
            [
                "",
                "## 8. SEEDRA Gate Telemetry (Selected Best Checkpoint on Development Validation)",
                f"- **Effective residual gates (`sigmoid(gate_logit)`):** `license_status={rg['license_status']:.4f}`, `crop_type={rg['crop_type']:.4f}`, `quality={rg['quality']:.4f}`",
                f"- **Photometric reliability gate valid/invalid samples:** `{gs['photo_valid_count']}` valid / `{gs['photo_invalid_count']}` invalid",
                "",
                "| Slice | Valid/N | `license_status` (mean ± std) | `crop_type` (mean ± std) | `quality` (mean ± std) |",
                "|---|---:|---|---|---|",
            ]
        )
        ov = gs["photo_gates_overall"]

        def _fmt_ov(a: str) -> str:
            d = ov.get(a)
            return f"{d['mean']:.4f} ± {d['std']:.4f}" if d else "—"

        lines.append(
            f"| **Overall** | {gs['photo_valid_count']}/{gs['photo_valid_count'] + gs['photo_invalid_count']} | "
            f"{_fmt_ov('license_status')} | {_fmt_ov('crop_type')} | {_fmt_ov('quality')} |"
        )
        for w_name, wd in sorted(gs["photo_gates_by_wave"].items()):
            cols = [
                f"{wd['mean'][a]:.4f} ± {wd['std'][a]:.4f}"
                if wd["mean"].get(a) is not None
                else "—"
                for a in ATTRS
            ]
            lines.append(
                f"| Wave `{w_name}` | {wd['valid']}/{wd['support']} | {cols[0]} | {cols[1]} | {cols[2]} |"
            )
        for c_name, cd in gs["photo_gates_by_class"].items():
            cols = [
                f"{cd['mean'][a]:.4f} ± {cd['std'][a]:.4f}"
                if cd["mean"].get(a) is not None
                else "—"
                for a in ATTRS
            ]
            lines.append(
                f"| Class `{c_name}` | {cd['valid']}/{cd['support']} | {cols[0]} | {cols[1]} | {cols[2]} |"
            )

    lines.extend(
        [
            "",
            "## 9. Burst-Grouped Split Audit & Historical Context",
            "```",
            format_split_burst_report(
                {
                    "version": SPLIT_VERSION,
                    "fingerprint": preflight_info["split_fingerprint"],
                    "parent_fingerprint": PARENT_FINGERPRINT,
                    "holdout_sha256": HOLDOUT_SHA256,
                    "native_index_sha256": NATIVE_INDEX_SHA256,
                    "audit": preflight_info["split_audit"],
                }
            ),
            "```",
            f"- **Archived Campaign 1:** `{HISTORICAL_CONTEXT['archived_locations']['campaign1_results']}` (models: `{HISTORICAL_CONTEXT['archived_locations']['campaign1_models']}`, review ZIP: `{HISTORICAL_CONTEXT['archived_locations']['campaign1_review_zip']}`).",
            f"- **Historical unaugmented context:** {HISTORICAL_CONTEXT['note']}",
            f"- **Standing preprocessing FAIL decisions:** `segmentation_v1` ({HISTORICAL_CONTEXT['historical_preprocessing_fails']['segmentation_v1']}); `proposal_union_v1/independent_box_v1` ({HISTORICAL_CONTEXT['historical_preprocessing_fails']['proposal_union_v1_independent_box_v1']})",
        ]
    )

    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = r_root / "REPORT.md"
    with runs.atomic(report_path) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Anonymized paired validation predictions CSV (never leaks sample_ids or test IDs!).
    salt = fingerprint(["seedra_matched_baselines_val_anon", code_digest(root)])[:16]
    val_csv_buf = io.StringIO()
    pred_fields = ["anon_id", "wave", "truth", *[f"{k}_pred" for k in ordered_keys]]
    writer = csv.DictWriter(val_csv_buf, fieldnames=pred_fields)
    writer.writeheader()
    if ordered_keys:
        ref_recs = sorted(evals_by_key[ordered_keys[0]]["records"], key=lambda x: x["sample_id"])
        pred_maps = {
            k: {r["sample_id"]: r["prediction"] for r in evals_by_key[k]["records"]}
            for k in ordered_keys
        }
        for rec in ref_recs:
            sid = rec["sample_id"]
            row_out = {
                "anon_id": fingerprint([salt, sid])[:16],
                "wave": dev_waves.get(sid, "unknown"),
                "truth": rec["truth"],
            }
            for k in ordered_keys:
                row_out[f"{k}_pred"] = pred_maps[k][sid]
            writer.writerow(row_out)

    git_info, git_diff = _git_provenance(root)
    sanitized_evals = {
        k: {ek: ev for ek, ev in evals_by_key[k].items() if ek != "records"} for k in ordered_keys
    }

    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": sum_csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_json), root).encode("utf-8"),
        "split_audit.json": _scrub(canonical(preflight_info["split_audit"]), root).encode("utf-8"),
        "batch_policy.json": _scrub(canonical(batch_policy_map), root).encode("utf-8"),
        "evidence/val_metrics_by_model.json": _scrub(canonical(sanitized_evals), root).encode(
            "utf-8"
        ),
        "evidence/training_histories.json": _scrub(canonical(histories), root).encode("utf-8"),
        "evidence/val_predictions_anonymized.csv": val_csv_buf.getvalue().encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    if bg_diag is not None:
        entries["evidence/bg_swap_diagnostic.json"] = _scrub(canonical(bg_diag), root).encode(
            "utf-8"
        )
    if photo_diag is not None:
        entries["evidence/photometric_diagnostic.json"] = _scrub(
            canonical(photo_diag), root
        ).encode("utf-8")

    # Include per-model epoch logs & plots in the review ZIP.
    for k in ordered_keys:
        ep_csv = r_root / k / "epoch_log.csv"
        if ep_csv.is_file():
            entries[f"per_model/{k}/epoch_log.csv"] = _scrub(ep_csv.read_text(), root).encode(
                "utf-8"
            )
        cfg_y = r_root / k / "config.yaml"
        if cfg_y.is_file():
            entries[f"per_model/{k}/config.yaml"] = _scrub(cfg_y.read_text(), root).encode("utf-8")
        for png in ("training_curve.png", "confusion_matrix.png", "reliability_diagram.png"):
            pp = r_root / k / png
            if pp.is_file():
                entries[f"per_model/{k}/{png}"] = pp.read_bytes()

    for rel in (
        "src/train.py",
        "src/data/split_burst.py",
        "src/data/augment.py",
        "src/models/revised_seedra.py",
        "src/training/dashboard.py",
        "src/training/plots.py",
        "src/training/campaign.py",
        "src/training/verification.py",
        "src/training/hue_followup.py",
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
        {
            "schema": VAL_METRICS_SCHEMA,
            "campaign": CAMPAIGN_ID,
            "files": manifest_map,
        }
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
        "summary_csv": str((r_root / "summary.csv").relative_to(root))
        if r_root.is_relative_to(root)
        else str(r_root / "summary.csv"),
        "review_zip": str(out_zip.relative_to(root))
        if out_zip.is_relative_to(root)
        else str(out_zip),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


def run_smoke(
    root: Path,
    selected: list[ModelSpec],
    policy: TrainingPolicy,
) -> dict[str, object]:
    """Bounded isolated GPU scratch smoke across selected models (ZERO writes to models/ or results/)."""
    root = Path(root).resolve()
    pf = preflight(
        root,
        selected_specs=selected,
        require_gpu=True,
        verify_weight_hashes=True,
        auto_publish_split=False,
    )
    if not pf["ok"]:
        raise RuntimeError(f"preflight failed: {pf['errors']}")

    rows, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(root)
    train_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "train"),
        key=lambda r: str(r["sample_id"]),
    )
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"),
        key=lambda r: str(r["sample_id"]),
    )

    def _stratified(pool: list[dict[str, object]], per_cls: int) -> list[dict[str, object]]:
        by_c: dict[int, list[dict[str, object]]] = {c: [] for c in range(8)}
        for r in pool:
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            if len(by_c[cid]) < per_cls:
                by_c[cid].append(r)
        return [r for c in range(8) for r in by_c[c]]

    smoke_train = _stratified(train_rows, 2)
    smoke_val = _stratified(val_rows, 1)
    smoke_map = {
        **{str(r["sample_id"]): "train" for r in smoke_train},
        **{str(r["sample_id"]): "val" for r in smoke_val},
    }

    gpu_total_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if torch.cuda.is_available()
        else None
    )
    per_model: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="seedra_224_smoke_") as tmp_s:
        tmp_dir = Path(tmp_s)
        m_base = tmp_dir / "models"
        r_base = tmp_dir / "results"

        # 1. Verify safe batch policy probe & CAM-only finite nonzero gradients for EVERY selected model!
        for idx_m, spec in enumerate(selected, 1):
            w_avail = bool(pf["encoder_weights"][spec.encoder_key]["available"])
            bp = _probe_model_batch_policy(
                root, spec, policy, train_rows, index, pretrained=w_avail
            )
            rcfg = build_model_config(
                root,
                spec,
                batch=int(bp["batch"]),
                accumulation=1,
                epochs=2 if spec.key == "seedra" else 1,
                patience=2 if spec.key == "seedra" else 1,
                size=policy.size,
                view="cropped",
                seed=policy.seed,
                workers=0,
                device="cuda",
                precision="bf16",
                lr=policy.head_lr,
                backbone_lr=policy.backbone_lr,
                pretrained=w_avail,
            )
            # Explicit CAM-only backward check to trainable parameters!
            initialize(rcfg)
            cam_m = (
                RgbModel(rcfg, spec, allow_weights=w_avail, restore=False, root=root)
                .to("cuda")
                .train()
            )
            total_params = sum(p.numel() for p in cam_m.parameters())
            trainable_params = sum(p.numel() for p in cam_m.parameters() if p.requires_grad)
            items = []
            for r in smoke_train[:2]:
                it = apply_rgb_transforms(
                    root,
                    rcfg,
                    r,
                    index,
                    policy=policy.augment,
                    epoch=1,
                    force_branch="intact",
                    force_view="cropped",
                )
                it["attributes"] = {a: VOCAB[a].index(r[a]) for a in ATTRS}
                items.append(it)
            b_cam = default_collate(items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_c, aux_c = cam_m(
                    b_cam["image"].cuda(),
                    b_cam["content"].cuda(),
                    return_aux=True,
                    use_math_sdpa=spec.needs_math_sdpa_for_cam,
                )
            cam_per, elig_c, tel_c = gradcam_bg_penalty_per_sample(
                out_c,
                aux_c["feats"],
                b_cam["attributes"],
                b_cam["content"].cuda(),
                b_cam["support"].cuda(),
                b_cam["mask_valid"].cuda(),
                ATTRS,
                cam_layout=aux_c.get("cam_layout"),
                create_graph=True,
                use_math_sdpa=spec.needs_math_sdpa_for_cam,
            )
            cam_m.zero_grad(set_to_none=True)
            cam_per.sum().backward()
            nz_params = sum(
                1
                for p in cam_m.parameters()
                if p.grad is not None and p.grad.abs().max().item() > 0
            )
            all_fin = all(
                torch.isfinite(p.grad).all().item()
                for p in cam_m.parameters()
                if p.grad is not None
            )
            if nz_params == 0 or not all_fin or int(elig_c.sum().item()) == 0:
                raise RuntimeError(
                    f"CAM-only backward check failed for {spec.key}: nz={nz_params}, finite={all_fin}"
                )

            seedra_gate_check: dict[str, object] | None = None
            if spec.head_type == "revised_seedra" and cam_m.readout is not None:
                cam_m.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_g, aux_g = cam_m(
                        b_cam["image"].cuda(),
                        b_cam["content"].cuda(),
                        return_aux=True,
                        use_math_sdpa=False,
                    )
                cls_l = sum(
                    F.cross_entropy(out_g[a].float(), b_cam["attributes"][a].cuda()) for a in ATTRS
                ) / len(ATTRS)
                cls_l.backward()
                base_nz = all(
                    cam_m.readout.base_heads[a].weight.grad is not None
                    and cam_m.readout.base_heads[a].weight.grad.abs().max().item() > 0
                    for a in ATTRS
                )
                corr_nz = all(
                    cam_m.readout.heads[a][0].weight.grad is not None
                    and cam_m.readout.heads[a][0].weight.grad.abs().max().item() > 0
                    for a in ATTRS
                )
                rg_nz = all(
                    cam_m.readout.residual_gate_logits[a].grad is not None
                    and cam_m.readout.residual_gate_logits[a].grad.abs().max().item() > 0
                    for a in ATTRS
                )
                pg_nz = (
                    cam_m.readout.photo_gate[0].weight.grad is not None
                    and cam_m.readout.photo_gate[0].weight.grad.abs().max().item() > 0
                )
                all_g_fin = all(
                    torch.isfinite(p.grad).all().item()
                    for p in cam_m.parameters()
                    if p.grad is not None
                )
                if not (base_nz and corr_nz and rg_nz and pg_nz and all_g_fin):
                    raise RuntimeError(
                        f"SEEDRA pathway/gate gradient check failed: base={base_nz}, "
                        f"corr={corr_nz}, rg={rg_nz}, pg={pg_nz}, finite={all_g_fin}"
                    )
                seedra_gate_check = {
                    "base_heads_nz_grad": base_nz,
                    "correction_heads_nz_grad": corr_nz,
                    "residual_gates_nz_grad": rg_nz,
                    "photo_gate_nz_grad": pg_nz,
                    "all_grads_finite": all_g_fin,
                    "init_residual_gates": {
                        a: round(v, 4) for a, v in cam_m.readout.effective_residual_gates().items()
                    },
                    "sample_photo_gates_mean": [
                        round(float(v), 4)
                        for v in aux_g["photo_gates"].detach().float().mean(dim=0).cpu().tolist()
                    ],
                }
                del out_g, aux_g, cls_l

            del cam_m, b_cam, out_c, aux_c
            torch.cuda.empty_cache()

            # 2. Scratch training + epoch-boundary recovery (for SEEDRA) + HF export + RGB predictor!
            recovery_verified = False
            if spec.key == "seedra":
                r_pause = train_model(
                    root,
                    spec,
                    policy=policy,
                    cfg=rcfg,
                    rows=smoke_train + smoke_val,
                    mapping=smoke_map,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp,
                    queue_index=idx_m,
                    queue_total=len(selected),
                    allow_weights=w_avail,
                    stop_after=1,
                    max_batches=2,
                    schedule_epochs=policy.cam_epochs,
                    models_base=m_base,
                    results_base=r_base,
                    progress_factory=None,
                )
                assert r_pause["status"] == "interrupted" and r_pause["epoch"] == 1
                res = train_model(
                    root,
                    spec,
                    policy=policy,
                    cfg=rcfg,
                    rows=smoke_train + smoke_val,
                    mapping=smoke_map,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp,
                    queue_index=idx_m,
                    queue_total=len(selected),
                    allow_weights=w_avail,
                    max_batches=2,
                    schedule_epochs=policy.cam_epochs,
                    models_base=m_base,
                    results_base=r_base,
                    progress_factory=None,
                    require_resume=True,
                )
                assert res["status"] == "completed" and res["epochs_completed"] == 2
                recovery_verified = True
            else:
                res = train_model(
                    root,
                    spec,
                    policy=policy,
                    cfg=rcfg,
                    rows=smoke_train + smoke_val,
                    mapping=smoke_map,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp,
                    queue_index=idx_m,
                    queue_total=len(selected),
                    allow_weights=w_avail,
                    max_batches=2,
                    schedule_epochs=policy.cam_epochs,
                    models_base=m_base,
                    results_base=r_base,
                    progress_factory=None,
                )
            # Reload from HF directory (model.safetensors + config.json) & verify RGB inference!
            pred = load_rgb_predictor(m_base / spec.key, device="cuda")
            sample_img, _, _ = read_native_view_and_fg(
                root, "native_union_v1", smoke_val[0], index, "cropped"
            )
            p_out = pred(sample_img)
            assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
            del pred
            torch.cuda.empty_cache()

            peak_vram = bp["peak_probe_vram_gib"]
            per_model[spec.key] = {
                "order": spec.order,
                "encoder_key": spec.encoder_key,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "weights_tested": "pinned_pretrained" if w_avail else "untrained_architecture_only",
                "safe_batch_policy": f"{bp['batch']}x{bp['accumulation']}={bp['effective_batch']}",
                "probe_peak_vram_gib": peak_vram,
                "vram_headroom_gib": (
                    round(gpu_total_gib - peak_vram, 2)
                    if (gpu_total_gib is not None and peak_vram is not None)
                    else None
                ),
                "bn_layers": bp["bn_layer_count"],
                "cam_grid": tel_c["grid_hw"],
                "dilation_px": tel_c["dilation_px"],
                "cam_only_nz_params": nz_params,
                "cam_only_all_finite": all_fin,
                "seedra_gate_check": seedra_gate_check,
                "checkpoint_recovery_verified": recovery_verified,
                "hf_bundle_ok": (m_base / spec.key / "model.safetensors").is_file()
                and (m_base / spec.key / "config.json").is_file()
                and (m_base / spec.key / "README.md").is_file(),
                "epoch_log_csv_ok": (r_base / spec.key / "epoch_log.csv").is_file(),
                "status": res["status"],
            }

    return {
        "status": "ok",
        "smoke_isolated": True,
        "gpu": pf["gpu"],
        "gpu_total_vram_gib": gpu_total_gib,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "missing_pretrained_fetch_commands": pf["missing_fetch_commands"],
        "models": per_model,
    }


def _preview_queue(
    root: Path,
    selected: list[ModelSpec],
    policy: TrainingPolicy,
    *,
    models_base: Path | None = None,
    results_base: Path | None = None,
) -> dict[str, object]:
    pf = preflight(
        root,
        selected_specs=selected,
        require_gpu=False,
        verify_weight_hashes=False,
        auto_publish_split=False,
    )
    bp_doc = load_batch_policy(root, results_base=results_base)
    bp_models = bp_doc.get("models", {})
    plan_rows = []
    for spec in selected:
        hf_dir, _, res_dir = _model_dirs(
            root, spec, models_base=models_base, results_base=results_base
        )
        st = (
            json.loads((res_dir / "state.json").read_text()).get("status")
            if (res_dir / "state.json").is_file()
            else "not_started"
        )
        bp = bp_models.get(spec.key, {})
        b = int(policy.batch_override or bp.get("batch", DEFAULT_BATCH))
        a = int(
            policy.accum_override or bp.get("accumulation", max(1, policy.effective_batch // b))
        )
        w_info = pf["encoder_weights"][spec.encoder_key]
        enc = ALL_ENCODERS[spec.encoder_key]
        plan_rows.append(
            {
                "order": spec.order,
                "key": spec.key,
                "display_name": spec.display_name,
                "encoder_key": spec.encoder_key,
                "timm_weights": enc.weights,
                "head_type": spec.head_type,
                "mask_loss": bool(spec.mask_loss and policy.mask_loss),
                "cosine_cam": bool(policy.cosine_cam),
                "view_cam_base": (
                    dict(VIEW_CAM_BASE)
                    if policy.cosine_cam
                    else {"original": 0.0, "cropped": 0.0, "segmented": 0.0}
                ),
                "class_weights": bool(policy.class_weights),
                "normalization": {
                    "mean": list(enc.mean),
                    "std": list(enc.std),
                    "interp": enc.interpolation,
                },
                "weights_revision": w_info["revision"],
                "weights_sha256": w_info["sha256"],
                "weights_available": w_info["available"],
                "fetch_command": None if w_info["available"] else w_info["fetch_command"],
                "batch": f"{b}x{a}={b * a}",
                "size": policy.size,
                "eval_view": "cropped",
                "epochs": policy.epochs,
                "patience": policy.patience,
                "lr_backbone": policy.backbone_lr,
                "lr_head": policy.head_lr,
                "lr_schedule": "cosine",
                "lr_horizon_epochs": policy.epochs,
                "cam_horizon_epochs": policy.cam_epochs,
                "readout_revision": (
                    READOUT_REVISION if spec.head_type == "revised_seedra" else None
                ),
                "status": st,
                "hf_model_dir": str(hf_dir.relative_to(root))
                if hf_dir.is_relative_to(root)
                else str(hf_dir),
                "results_dir": str(res_dir.relative_to(root))
                if res_dir.is_relative_to(root)
                else str(res_dir),
            }
        )
    r_rel = (
        str(Path(results_base).resolve().relative_to(root))
        if (results_base is not None and Path(results_base).resolve().is_relative_to(root))
        else "results"
    )
    return {
        "mode": "dry_run",
        "campaign": CAMPAIGN_ID,
        "writes": False,
        "training_seed": int(policy.seed),
        "diagnostic_seed": DIAGNOSTIC_SEED,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": pf["split_fingerprint"],
        "split_counts": pf["split_counts"],
        "split_provenance": {
            "active_training_split_version": SPLIT_VERSION,
            "active_training_split_fingerprint": pf["split_fingerprint"],
            "native_cache_parent_split_version": PARENT_VERSION,
            "native_cache_parent_split_fingerprint": PARENT_FINGERPRINT,
        },
        "training_policy": policy.to_dict(),
        "view_cam_base": dict(VIEW_CAM_BASE),
        "dilation_px": scale_dilation_px(policy.size, 4),
        "schedule": {
            "epochs": policy.epochs,
            "patience": policy.patience,
            "lr_schedule": "cosine",
            "lr_warmup_frac": 0.075,
            "lr_backbone": policy.backbone_lr,
            "lr_head": policy.head_lr,
            "lr_horizon_epochs": policy.epochs,
            "cam_schedule": "cosine",
            "cam_horizon_epochs": policy.cam_epochs,
            "cam_post_horizon_behavior": "exact_zero_no_rebound",
            "view_cam_base": dict(VIEW_CAM_BASE),
        },
        "models": plan_rows,
        "missing_fetch_commands": pf["missing_fetch_commands"],
        "expected_report": f"{r_rel}/REPORT.md",
        "expected_summary_csv": f"{r_rel}/summary.csv",
        "expected_review_zip": f"no-upload/seedra-{policy.size}-review.zip",
    }


def run_queue(
    root: Path,
    *,
    model_keys: list[str] | tuple[str, ...] = ("all",),
    policy: TrainingPolicy | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    resume_only: bool = False,
    evaluate_only: bool = False,
    models_base: Path | None = None,
    results_base: Path | None = None,
    run_tag: str | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Top-level entry point called by src/train.py."""
    root = Path(root).resolve()

    if smoke and dry_run:
        raise ValueError("cannot combine --smoke and --dry-run")

    # Resolve selected models preserving canonical order when "all" is given,
    # or exact user-specified order without duplicates.
    if not model_keys or "all" in model_keys:
        selected = list(MODEL_SPECS)
    else:
        seen: set[str] = set()
        selected = []
        for k in model_keys:
            spec = get_model_spec(k)
            if spec.key not in seen:
                seen.add(spec.key)
                selected.append(spec)

    pol = policy if policy is not None else TrainingPolicy()

    if smoke:
        return run_smoke(root, selected, pol)

    m_root, r_root, active_tag = resolve_main_bases(
        root,
        run_tag=run_tag,
        prefer_latest=(resume_only or evaluate_only),
        models_base=models_base,
        results_base=results_base,
    )

    if dry_run:
        out = _preview_queue(root, selected, pol, models_base=m_root, results_base=r_root)
        if active_tag is not None:
            out["run_tag"] = active_tag
        return out

    models_base = m_root
    results_base = r_root
    r_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(r_root / ".training.lock"), timeout=0):
        # Verify the published burst-grouped v4 split (or publish if missing on a fresh checkout).
        load_split_burst(root, auto_publish=True)
        pf = preflight(
            root,
            selected_specs=selected,
            require_gpu=not evaluate_only,
            verify_weight_hashes=not evaluate_only,
            auto_publish_split=False,
        )
        if not pf["ok"]:
            raise RuntimeError(f"preflight failed: {pf['errors']}")

        rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, audit = load_split_burst(
            root
        )
        train_rows = sorted(
            (r for r in rows if mapping.get(r["sample_id"]) == "train"),
            key=lambda r: str(r["sample_id"]),
        )
        test_ids = {s for s, p in mapping.items() if p == "test"}

        # NEVER overwrite training settings or batch policy during --evaluate-only!
        if not evaluate_only:
            runs.put_json(
                r_root / "split_audit.json",
                {
                    "version": SPLIT_VERSION,
                    "fingerprint": split_fp,
                    "parent_version": PARENT_VERSION,
                    "parent_fingerprint": PARENT_FINGERPRINT,
                    "holdout_sha256": HOLDOUT_SHA256,
                    "native_index_sha256": NATIVE_INDEX_SHA256,
                    "audit": audit,
                },
            )
            runs.put_json(
                r_root / "study_settings.json",
                {
                    "schema": VAL_METRICS_SCHEMA,
                    "campaign": CAMPAIGN_ID,
                    "training_seed": int(pol.seed),
                    "diagnostic_seed": DIAGNOSTIC_SEED,
                    "code_digest": code_digest(root),
                    "split_version": SPLIT_VERSION,
                    "split_fingerprint": split_fp,
                    "split_provenance": {
                        "active_training_split_version": SPLIT_VERSION,
                        "active_training_split_fingerprint": split_fp,
                        "native_cache_parent_split_version": PARENT_VERSION,
                        "native_cache_parent_split_fingerprint": PARENT_FINGERPRINT,
                    },
                    "training_policy": pol.to_dict(),
                    "view_cam_base": VIEW_CAM_BASE,
                    "transform_spec": TRANSFORM_SPEC,
                    "region_derivation": REGION_DERIVATION_NOTE,
                    "readout_revision": READOUT_REVISION,
                    "models": [m.to_dict() for m in MODEL_SPECS],
                },
            )

        # Determine which selected models actually have weights (or are already completed) before probing.
        runnable_specs: list[ModelSpec] = []
        missing_before_train: list[str] = []
        if not evaluate_only:
            for spec in selected:
                _, _, res_dir = _model_dirs(
                    root, spec, models_base=models_base, results_base=results_base
                )
                st_p = res_dir / "state.json"
                already_done = (
                    st_p.is_file() and json.loads(st_p.read_text()).get("status") == "completed"
                )
                if already_done or pf["encoder_weights"][spec.encoder_key]["available"]:
                    runnable_specs.append(spec)
                else:
                    missing_before_train.append(
                        pf["encoder_weights"][spec.encoder_key]["fetch_command"]
                    )
            if missing_before_train and not runnable_specs:
                cmds = "\n  ".join(dict.fromkeys(missing_before_train))
                raise FileNotFoundError(
                    f"Missing pinned pretrained weights for selected models. Fetch them first:\n  {cmds}"
                )

        # Resolve safe batch policy (strictly read-only during --evaluate-only!).
        if evaluate_only:
            bp_map = load_batch_policy(root, results_base=results_base).get("models", {})
        else:
            bp_map = ensure_batch_policy(
                root,
                runnable_specs,
                pol,
                train_rows,
                index,
                results_base=results_base,
                models_base=models_base,
                persist=True,
            )

        train_results: list[dict[str, object]] = []
        completed_specs: list[ModelSpec] = []
        missing_encountered: list[str] = list(missing_before_train)

        if not evaluate_only:
            for idx_m, spec in enumerate(runnable_specs, 1):
                res = train_model(
                    root,
                    spec,
                    policy=pol,
                    rows=rows,
                    mapping=mapping,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp_map.get(spec.key),
                    queue_index=idx_m,
                    queue_total=len(runnable_specs),
                    allow_weights=True,
                    models_base=models_base,
                    results_base=results_base,
                    require_resume=resume_only,
                )
                train_results.append(res)
                if res["status"] in ("completed", "already completed"):
                    completed_specs.append(spec)
        else:
            for spec in selected:
                _, ckpt_dir, _ = _model_dirs(
                    root, spec, models_base=models_base, results_base=results_base
                )
                if (ckpt_dir / "best.pt").is_file():
                    completed_specs.append(spec)

        # Evaluate ALL completed models present in results/.
        all_completed: list[ModelSpec] = []
        for spec in MODEL_SPECS:
            _, ckpt_dir, res_dir = _model_dirs(
                root, spec, models_base=models_base, results_base=results_base
            )
            st_p = res_dir / "state.json"
            if (
                (ckpt_dir / "best.pt").is_file()
                and st_p.is_file()
                and json.loads(st_p.read_text()).get("status") == "completed"
            ):
                all_completed.append(spec)

        evals_by_key: dict[str, dict[str, object]] = {}
        for spec in all_completed:
            evals_by_key[spec.key] = evaluate_model_val(
                root,
                spec,
                rows=rows,
                mapping=mapping,
                groups=groups,
                dev_waves=dev_waves,
                index=index,
                split_fp=split_fp,
                models_base=models_base,
                results_base=results_base,
                refresh_hf=not evaluate_only,
            )

        bg_diag = (
            run_bg_swap_diagnostic(
                root,
                all_completed,
                rows=rows,
                mapping=mapping,
                groups=groups,
                index=index,
                split_fp=split_fp,
                models_base=models_base,
                results_base=results_base,
            )
            if all_completed
            else None
        )
        photo_diag = (
            run_photometric_diagnostic(
                root,
                all_completed,
                rows=rows,
                mapping=mapping,
                index=index,
                split_fp=split_fp,
                models_base=models_base,
                results_base=results_base,
            )
            if all_completed
            else None
        )

        pkg = (
            build_report_and_zip(
                root,
                evals_by_key=evals_by_key,
                bg_diag=bg_diag,
                photo_diag=photo_diag,
                preflight_info=pf,
                policy=pol,
                batch_policy_map=bp_map,
                groups=groups,
                dev_waves=dev_waves,
                test_ids=test_ids,
                results_base=results_base,
                zip_path=zip_path,
            )
            if evals_by_key
            else {}
        )

        status = "partial_missing_weights" if missing_encountered else "completed"
        if missing_encountered and not train_results:
            cmds = "\n  ".join(dict.fromkeys(missing_encountered))
            raise FileNotFoundError(
                f"Missing pinned pretrained weights for selected models. Fetch them first:\n  {cmds}"
            )

        return {
            "status": status,
            "trained": train_results,
            "missing_fetch_commands": list(dict.fromkeys(missing_encountered)),
            "validation_summary": {
                k: {
                    "best_epoch": ev["best_epoch"],
                    "correct": f"{ev['correct']}/{ev['samples']}",
                    "accuracy": round(float(ev["metrics"]["joint"]["accuracy"]), 4),
                    "macro_f1": round(float(ev["metrics"]["joint"]["macro_f1_all"]), 4),
                    "nll": round(float(ev["metrics"]["joint"]["calibration"]["nll"]), 4),
                }
                for k, ev in evals_by_key.items()
            },
            **pkg,
        }


__all__ = [
    "CAMPAIGN2_RUN_TAG",
    "CAMPAIGN_ID",
    "DEFAULT_ACCUM",
    "DEFAULT_BACKBONE_LR",
    "DEFAULT_BATCH",
    "DEFAULT_CAM_EPOCHS",
    "DEFAULT_EFFECTIVE_BATCH",
    "DEFAULT_EPOCHS",
    "DEFAULT_HEAD_LR",
    "DEFAULT_PATIENCE",
    "DEFAULT_SEED",
    "DEFAULT_SIZE",
    "DEFAULT_WORKERS",
    "DIAGNOSTIC_SEED",
    "HISTORICAL_CONTEXT",
    "MAIN_MODELS_PARENT_REL",
    "MAIN_RESULTS_PARENT_REL",
    "SEEDRA_TARGET_CORRECT",
    "VAL_METRICS_SCHEMA",
    "VIEW_CAM_BASE",
    "TrainingPolicy",
    "build_report_and_zip",
    "campaign2_reference_bases",
    "check_encoder_weights",
    "code_digest",
    "compute_bad_usta_recall",
    "compute_quality_errors",
    "cosine_cam_decay",
    "ensure_batch_policy",
    "evaluate_model_val",
    "inspect_all_encoder_weights",
    "latest_main_run_tag",
    "load_batch_policy",
    "make_cosine_lr_scheduler",
    "new_main_run_tag",
    "preflight",
    "resolve_main_bases",
    "run_bg_swap_diagnostic",
    "run_photometric_diagnostic",
    "run_queue",
    "run_smoke",
    "split_provenance_record",
    "train_model",
    "verify_review_zip",
    "view_cam_lambda",
]
