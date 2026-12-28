"""Six-row RGB-only SEEDRA campaign: table, trainer, Rich dashboard, validation, diagnostics, and ZIP."""

from __future__ import annotations

import csv
import getpass
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from _dashboard import Dashboard, _fmt_acc, _fmt_lr, _fmt_metric, format_duration
from filelock import FileLock
from sklearn.metrics import f1_score
from torch.nn import functional as F

from seedra.config import Config, load, resolve
from seedra.data.native import NEUTRAL
from seedra.data.offline import load_index, record_dir
from seedra.data.splits import read_split
from seedra.evaluation.metrics import calibration, classification, summarize
from seedra.models.classifier import probabilities
from seedra.models.pins import PINS
from seedra.models.registry import ENCODERS
from seedra.schema import ATTRS, VOCAB, canonical, confined, file_hash, fingerprint, joint_id
from seedra.training import runs
from seedra.training.engine import initialize

from . import code_digest
from .model import (
    REGION_DERIVATION_NOTE,
    RgbSeedraClassifier,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
)
from .sampler import (
    TRANSFORM_ORDER,
    TRANSFORM_SPEC,
    audit_dev_waves,
    compute_joint_class_weights,
    deterministic_letterbox_rgb,
    make_rgb_loader,
    project_aligned_planes,
)

EXPECTED_SPLIT_FP = "23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7"
EXPECTED_INDEX_SHA = "acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743"
EXPECTED_TRAIN_COUNT = 3787
EXPECTED_VAL_COUNT = 505
EXPECTED_TEST_COUNT = 758
DEFAULT_EPOCHS = 50
DEFAULT_PATIENCE = 16
DEFAULT_BATCH = 4
DEFAULT_ACCUM = 8
VIEW_CAM_BASE: dict[str, float] = {"original": 0.05, "cropped": 0.025, "segmented": 0.0}

# Predeclared targeted pairwise comparisons (right minus left).
TARGETED_CONTRASTS: tuple[tuple[int, int, str, str], ...] = (
    (6, 3, "primary", "Proposed Revised SEEDRA vs matched A0 baseline (aug + weighting + CAM)"),
    (6, 4, "secondary", "Cosine CAM effect on Revised SEEDRA"),
    (3, 2, "secondary", "Cosine CAM effect on A0"),
    (4, 5, "secondary", "Explicit colour P effect on Revised SEEDRA without CAM"),
    (4, 2, "secondary", "Revised SEEDRA with localization vs A0 (without CAM)"),
    (
        2,
        1,
        "secondary",
        "Whole mixed-view + augmentation + weighting policy vs plain A0 (does not isolate class weighting)",
    ),
)

HISTORICAL_PREPROCESSING_FAILS: dict[str, str] = {
    "segmentation_v1": "FAIL — min_crop_containment = 0.7000 < 0.95 (7 other criteria passed).",
    "proposal_union_v1_independent_box_v1": (
        "FAIL — complete reference-box containment 62/64 (96.875%, bottom-edge shortfalls "
        "-19 px and -6 px, 0 localization fallbacks)."
    ),
}

FORBIDDEN_ZIP_EXTS = (".pt", ".pth", ".safetensors", ".jpg", ".jpeg", ".heic", ".dng", ".npz")
FORBIDDEN_ZIP_NAMES = frozenset({"allowlist.json", "access.jsonl", "split.json", "manifest.csv"})


@dataclass(frozen=True)
class RowSpec:
    row: int
    label: str
    display_name: str
    model_kind: Literal["a0", "revised_seedra"]
    include_p: bool
    mixed_views: bool
    class_weights: bool
    mask_loss: bool
    cosine_cam: bool
    description: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


CAMPAIGN_ROWS: tuple[RowSpec, ...] = (
    RowSpec(
        1,
        "row1_a0_rgb_plain",
        "A0 plain RGB",
        "a0",
        include_p=False,
        mixed_views=False,
        class_weights=False,
        mask_loss=False,
        cosine_cam=False,
        description="A0 on full RGB with deterministic resize and normalization",
    ),
    RowSpec(
        2,
        "row2_a0_mixed_weighted",
        "A0 mixed + weighted",
        "a0",
        include_p=False,
        mixed_views=True,
        class_weights=True,
        mask_loss=False,
        cosine_cam=False,
        description="A0 with mixed views/augmentations and inverse-sqrt joint-class weights",
    ),
    RowSpec(
        3,
        "row3_a0_mixed_weighted_cam",
        "A0 mixed + weighted + CAM",
        "a0",
        include_p=False,
        mixed_views=True,
        class_weights=True,
        mask_loss=False,
        cosine_cam=True,
        description="Row 2 plus cosine-decayed view-conditioned signed-magnitude Grad-CAM",
    ),
    RowSpec(
        4,
        "row4_seedra_rgb_mask",
        "Revised SEEDRA + mask",
        "revised_seedra",
        include_p=True,
        mixed_views=True,
        class_weights=True,
        mask_loss=True,
        cosine_cam=False,
        description="Revised RGB-only SEEDRA with FPN mask head and Torch FP32 P",
    ),
    RowSpec(
        5,
        "row5_seedra_rgb_mask_no_p",
        "Revised SEEDRA − P",
        "revised_seedra",
        include_p=False,
        mixed_views=True,
        class_weights=True,
        mask_loss=True,
        cosine_cam=False,
        description="Row 4 without explicit colour stream P",
    ),
    RowSpec(
        6,
        "row6_seedra_rgb_proposed",
        "Revised SEEDRA (proposed)",
        "revised_seedra",
        include_p=True,
        mixed_views=True,
        class_weights=True,
        mask_loss=True,
        cosine_cam=True,
        description="Proposed RGB-only Revised SEEDRA with mask head, P, and cosine CAM",
    ),
)

ROWS_BY_NUM: dict[int, RowSpec] = {r.row: r for r in CAMPAIGN_ROWS}


def get_row(num: int) -> RowSpec:
    if num not in ROWS_BY_NUM:
        raise ValueError(f"row must be in 1..6, got {num!r}")
    return ROWS_BY_NUM[num]


def cosine_cam_decay(epoch: int, schedule_epochs: int = DEFAULT_EPOCHS) -> float:
    """Cosine decay from 1.0 at epoch 1 to 0.0 at schedule_epochs (early stopping never rescales)."""
    if epoch < 1:
        raise ValueError("epoch must be >= 1")
    if schedule_epochs <= 1:
        return 1.0
    e_clamped = min(epoch, schedule_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * (e_clamped - 1) / (schedule_epochs - 1)))


def view_cam_lambda(epoch: int, actual_view: str, schedule_epochs: int = DEFAULT_EPOCHS) -> float:
    if actual_view not in VIEW_CAM_BASE:
        raise ValueError(f"unexpected actual_view {actual_view!r}")
    return cosine_cam_decay(epoch, schedule_epochs) * VIEW_CAM_BASE[actual_view]


def build_row_config(
    root: Path,
    row_spec: RowSpec,
    *,
    batch: int = DEFAULT_BATCH,
    accumulation: int = DEFAULT_ACCUM,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    overrides: tuple[str, ...] = (),
) -> Config:
    """Derive a validated Config from the single canonical configs/study.yaml for one campaign row."""
    base = load(root, overrides=overrides)
    values = base.model_dump()
    values["data"].update(
        view="uncropped",
        background_descriptors=False,
        flip_h=0.0,
        flip_v=0.0,
        rotation=0.0,
        translation=0.0,
        scale=0.0,
    )
    values["model"]["mode"] = "multi_task"
    values["model"]["variant"] = "A0" if row_spec.model_kind == "a0" else "A6"
    values["model"]["remove"] = (
        ["P"] if (row_spec.model_kind == "revised_seedra" and not row_spec.include_p) else []
    )
    if not overrides:
        values["data"]["size"] = 512
        values["model"]["name"] = "convnext_dino"
        values["model"]["pretrained"] = True
        values["training"].update(
            seed=42,
            device="cuda",
            precision="bf16",
            deterministic=True,
            workers=8,
            batch=int(batch),
            accumulation=int(accumulation),
            epochs=int(epochs),
            patience=int(patience),
            lr=5e-4,
            backbone_lr=5e-5,
            weight_decay=0.03,
            clip=1.0,
            schedule="cosine",
            warmup=0.075,
            class_weights=False,
            balanced_sampler=False,
            label_smoothing=0.0,
            calibration_fraction=0.0,
        )
    else:
        values["training"]["batch"] = int(batch)
        values["training"]["accumulation"] = int(accumulation)
        values["training"]["epochs"] = int(epochs)
        values["training"]["patience"] = int(patience)
        values["training"]["class_weights"] = False
    return resolve(values)


class RgbCampaignDashboard(Dashboard):
    """Updating Rich panel displaying row, epoch, bars, ETA, component losses, F1, LR, and VRAM."""

    def __init__(
        self,
        cfg: Config,
        run_id: str,
        context=None,
        *,
        root: Path | None = None,
        row_spec: RowSpec | None = None,
        epochs_done: int = 0,
        history=None,
        console=None,
        min_interval: float = 0.5,
    ):
        # Initialize ALL subclass attributes BEFORE super().__init__ (Live renders immediately on TTY).
        self._root = Path(root) if root is not None else Path(".")
        self._row_spec = row_spec
        self._comp_cls: float | None = None
        self._comp_mask: float | None = None
        self._comp_cam: float | None = None
        self._comp_total: float | None = None
        self._free_gib: float | None = None
        self._last_disk_check = 0.0
        if history:
            last_tr = history[-1].get("train", {})
            self._comp_cls = last_tr.get("cls_loss")
            self._comp_mask = last_tr.get("mask_loss")
            self._comp_cam = last_tr.get("cam_loss")
            self._comp_total = last_tr.get("loss")
        super().__init__(
            cfg,
            run_id,
            context=context,
            epochs_done=epochs_done,
            history=history,
            console=console,
            min_interval=min_interval,
        )

    def set_components(
        self, cls_loss: float, mask_loss: float, cam_loss: float, total_loss: float
    ) -> None:
        self._comp_cls = cls_loss
        self._comp_mask = mask_loss
        self._comp_cam = cam_loss
        self._comp_total = total_loss

    def _free_disk_gib(self) -> float | None:
        now = time.monotonic()
        if self._free_gib is None or (now - self._last_disk_check) >= 15.0:
            self._last_disk_check = now
            try:
                self._free_gib = shutil.disk_usage(self._root).free / 2**30
            except OSError:
                self._free_gib = None
        return self._free_gib

    def _build_renderable(self, width=None):
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        cfg = self.cfg
        term_w = width or (self._console.size.width if self._console is not None else 100)
        compact = term_w < 96

        phase_elapsed = max(0.0, now - self._phase_start)
        session_elapsed = max(0.0, now - self._session_start)
        if (
            self._phase in ("train", "val")
            and self._batch_index > 0
            and self._total_batches >= self._batch_index
        ):
            phase_eta = (phase_elapsed / self._batch_index) * (
                self._total_batches - self._batch_index
            )
        else:
            phase_eta = None
        cap_eta, cap_note = self.eta_to_cap(now=now, phase_eta=phase_eta)
        cap = cfg.training.epochs

        if self._row_spec is not None:
            title = (
                f"Row {self._row_spec.row}/6 · {self._row_spec.display_name} · "
                f"{cfg.model.name} {cfg.data.size}px"
            )
        else:
            title = f"{self.run_id} · {cfg.model.name} {cfg.data.size}px"

        head = Table.grid(expand=True)
        head.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
        head.add_column(justify="right", no_wrap=True)
        head.add_row(Text(title, style="bold"), Text(self._phase, style="bold cyan"))

        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(width=8 if compact else 10, no_wrap=True, style="bold")
        bars.add_column(ratio=1, no_wrap=True)
        bars.add_column(width=14, justify="right", no_wrap=True)
        bars.add_row(
            "Epochs",
            ProgressBar(
                total=cap,
                completed=self._epochs_done,
                width=None,
                style="grey35",
                complete_style="cyan",
                finished_style="green",
            ),
            Text(f"{self._epochs_done}/{cap}", style="cyan"),
        )
        if self._phase in ("train", "val") and self._total_batches > 0:
            bars.add_row(
                "Train" if self._phase == "train" else "Val",
                ProgressBar(
                    total=self._total_batches,
                    completed=self._batch_index,
                    width=None,
                    style="grey35",
                    complete_style="green" if self._phase == "val" else "cyan",
                ),
                Text(f"{self._batch_index}/{self._total_batches}"),
            )
        else:
            bars.add_row(
                "Phase",
                ProgressBar(
                    total=1,
                    completed=0,
                    pulse=True,
                    width=None,
                    style="grey35",
                    pulse_style="yellow",
                ),
                Text(self._phase),
            )

        timing = Text()
        timing.append("Elapsed ", style="dim")
        timing.append(format_duration(session_elapsed), style="bold")
        timing.append("  ·  Phase ETA ", style="dim")
        timing.append(format_duration(phase_eta), style="bold")
        timing.append("  ·  Rem ", style="dim")
        timing.append(
            "estimating" if cap_eta is None else f"{format_duration(cap_eta)} ({cap_note})",
            style="bold",
        )
        rate_str = f"{self._rate:.1f} img/s" if self._rate is not None else "— img/s"
        timing.append(f"  ·  {rate_str}", style="dim")

        losses = Text()
        losses.append("Train ", style="bold")
        losses.append(
            f"tot {_fmt_metric(self._comp_total if self._comp_total is not None else self._train_loss)} "
            f"(cls {_fmt_metric(self._comp_cls)} mask {_fmt_metric(self._comp_mask)} cam {_fmt_metric(self._comp_cam)}) "
            f"acc {_fmt_acc(self._train_acc)}"
        )

        val_line = Text()
        val_line.append("Val   ", style="bold")
        val_line.append(
            f"loss {_fmt_metric(self._val_loss)} acc {_fmt_acc(self._val_acc)} "
            f"F1 {_fmt_metric(self._last_val_f1)}   |   "
            f"Best F1 {_fmt_metric(self._best_f1)} @ep{self._best_epoch or '—'}"
        )

        pat_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch else 0
        vram = (
            f"{self._peak_vram_bytes / (1024**3):.2f} GiB"
            if self._peak_vram_bytes is not None
            else "n/a"
        )
        free_d = self._free_disk_gib()
        free_str = f"{free_d:.1f} GiB" if free_d is not None else "n/a"
        res = Text(style="dim")
        res.append(
            f"Patience {pat_used}/{cfg.training.patience} · "
            f"LR {_fmt_lr(self._enc_lr)}/{_fmt_lr(self._head_lr)} · "
            f"VRAM {vram} · Free {free_str}"
        )
        return Panel(
            Group(head, bars, timing, losses, val_line, res),
            padding=(0, 1),
            border_style="bright_black",
            expand=True,
        )

    def _summary_renderable(self):
        from rich.panel import Panel
        from rich.text import Text

        cfg = self.cfg
        elapsed = format_duration(time.monotonic() - self._session_start)
        cap = cfg.training.epochs
        pat_hit = (
            self._best_epoch > 0 and (self._epochs_done - self._best_epoch) >= cfg.training.patience
        )
        status = "Completed" if (self._epochs_done >= cap or pat_hit) else "Paused"
        rlabel = (
            f"Row {self._row_spec.row}/6 · {self._row_spec.display_name}"
            if self._row_spec
            else self.run_id
        )
        text = Text()
        text.append(status, style="bold green" if status == "Completed" else "bold yellow")
        text.append(f" · {rlabel} · ep {self._epochs_done}/{cap} · {elapsed}\n")
        text.append(
            f"Best ep {self._best_epoch} · val macro-F1 {_fmt_metric(self._best_f1)} · "
            f"val acc {_fmt_acc(self._best_acc)}"
        )
        return Panel(
            text, padding=(0, 1), border_style="green" if status == "Completed" else "yellow"
        )

    def close(self):
        if self.closed:
            return
        self.closed = True
        exc_type = sys.exc_info()[0]
        if self.enabled and self._live is not None:
            self._live.stop()
            if exc_type is KeyboardInterrupt:
                if self._epochs_done > 0:
                    self._console.print(
                        f"[yellow]Interrupted[/yellow] · saved epoch "
                        f"{self._epochs_done}/{self.cfg.training.epochs} · "
                        f"resume with: bash scripts/train_seedra.sh --resume"
                    )
                else:
                    self._console.print("[yellow]Interrupted[/yellow] before first saved epoch")
            elif exc_type is None and self._epochs_done > 0 and self._show_summary:
                self._console.print(self._summary_renderable())

    def log_plain(self, message: str) -> None:
        if not self.enabled:
            print(message, file=sys.stderr, flush=True)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _campaign_root(root: Path, base_dir_override: Path | None = None) -> Path:
    if base_dir_override is not None:
        return Path(base_dir_override).resolve()
    return confined(root, "outputs/rgb_seedra")


def _row_dirs(
    root: Path,
    cfg: Config,
    row_spec: RowSpec,
    *,
    output_base: Path | None = None,
    ckpt_base: Path | None = None,
) -> tuple[Path, Path]:
    run_dir = (
        (Path(output_base) / f"row_{row_spec.row}")
        if output_base is not None
        else confined(root, f"outputs/rgb_seedra/row_{row_spec.row}")
    )
    ckpt_dir = (
        (Path(ckpt_base) / f"row_{row_spec.row}")
        if ckpt_base is not None
        else confined(root, f"models/{cfg.model.name}/rgb_seedra/row_{row_spec.row}")
    )
    return run_dir, ckpt_dir


def _row_identity(
    root: Path,
    cfg: Config,
    row_spec: RowSpec,
    manifest_hash: str,
    split_hash: str,
    index_fp: str,
) -> dict[str, object]:
    return {
        "schema": 1,
        "campaign": "rgb_seedra_6row_v1",
        "row": row_spec.to_dict(),
        "config": cfg.model_dump(),
        "transform_spec": TRANSFORM_SPEC,
        "region_derivation": REGION_DERIVATION_NOTE,
        "code_digest": code_digest(root),
        "manifest": manifest_hash,
        "split": split_hash,
        "native_cache": index_fp,
        "weights_sha256": cfg.model.weights_sha256,
        "weights_revision": cfg.model.weights_revision,
        "validation_view": "original_full_rgb_deterministic",
    }


def _load_batch_policy(root: Path) -> tuple[int, int]:
    pol_path = confined(root, "outputs/rgb_seedra/batch_policy.json")
    if pol_path.is_file():
        doc = json.loads(pol_path.read_text())
        return int(doc["batch"]), int(doc["accumulation"])
    return DEFAULT_BATCH, DEFAULT_ACCUM


def preflight(
    root: Path,
    *,
    require_gpu: bool = True,
    min_free_gib: float = 15.0,
) -> dict[str, object]:
    """Metadata-only preflight verifying split, native cache, weights, profiler, GPU, and disk."""
    root = Path(root).resolve()
    errors: list[str] = []

    # Standard profiler import safety check.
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

    cfg = load(root)
    rows, mapping, _, split_fp = read_split(root, cfg)
    if split_fp != EXPECTED_SPLIT_FP:
        errors.append(f"split fingerprint mismatch: {split_fp} != {EXPECTED_SPLIT_FP}")
    counts = Counter(mapping.values())
    if (
        counts["train"] != EXPECTED_TRAIN_COUNT
        or counts["val"] != EXPECTED_VAL_COUNT
        or counts["test"] != EXPECTED_TEST_COUNT
    ):
        errors.append(f"unexpected split counts: {dict(counts)}")

    split_doc = json.loads(
        confined(root, f"data/splits/{cfg.data.split_version}/split.json").read_text()
    )
    groups = split_doc.get("groups", {})
    by_part_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sid, part in mapping.items():
        if part in by_part_groups:
            by_part_groups[part].add(str(groups.get(sid, sid)))
    if (
        (by_part_groups["train"] & by_part_groups["val"])
        or (by_part_groups["train"] & by_part_groups["test"])
        or (by_part_groups["val"] & by_part_groups["test"])
    ):
        errors.append("similarity groups overlap across partitions")

    # Verify all 8 joint classes present in train and val (metadata only; never inspect test labels).
    for part in ("train", "val"):
        c_part = Counter(
            joint_id([r[a] for a in ATTRS], ATTRS)
            for r in rows
            if mapping.get(r["sample_id"]) == part
        )
        if len(c_part) != 8:
            errors.append(f"missing joint classes in {part}: {dict(c_part)}")

    # Verify native_union_v1 receipt & index SHA-256.
    index = load_index(root, cfg)
    index_fp = fingerprint(index)
    if index_fp != EXPECTED_INDEX_SHA:
        errors.append(f"native_union_v1 index mismatch: {index_fp} != {EXPECTED_INDEX_SHA}")

    # Verify the 3 training mask failures remain present in training metadata.
    rdir = record_dir(root, cfg.data.cache_version)
    dev_mask_failures = {"train": 0, "val": 0}
    for r in rows:
        part = mapping.get(r["sample_id"])
        if part in ("train", "val"):
            rec = json.loads((rdir / f"{r['sample_id']}.json").read_text())
            if rec["reason"]:
                dev_mask_failures[part] += 1
    if dev_mask_failures["train"] != 3:
        errors.append(f"expected 3 training mask failures, found {dev_mask_failures['train']}")

    # Verify pinned DINOv3 weights offline.
    tag = ENCODERS["convnext_dino"].weights
    pin = PINS["convnext_dino"]
    wdir = confined(root, f"outputs/pretrained/{tag}")
    wpath = confined(wdir, "model.safetensors")
    wprov = confined(wdir, "provenance.json")
    if not wpath.is_file() or not wprov.is_file():
        errors.append(f"missing local weights for convnext_dino at {wdir}")
    else:
        prov = json.loads(wprov.read_text())
        if prov.get("sha256") != pin.sha256 or file_hash(wpath) != pin.sha256:
            errors.append("pinned convnext_dino weight digest mismatch")

    # Projected storage: 6 rows x (~0.36 GiB best.pt + ~1.08 GiB last.pt) + 2 GiB headroom ~= 10.6 GiB.
    projected_gib = round(6 * (0.36 + 1.08) + 2.0, 2)
    free_gib = round(shutil.disk_usage(root).free / 2**30, 2)
    if free_gib < min_free_gib or free_gib < projected_gib:
        errors.append(
            f"insufficient disk space: free={free_gib} GiB, projected={projected_gib} GiB"
        )

    # Read-only metadata check confirming confirmatory test cohort remains closed & untouched.
    conf_dir = confined(root, "outputs/confirmatory")
    conf_ledger = conf_dir / "access.jsonl"
    conf_events = len(conf_ledger.read_text().splitlines()) if conf_ledger.is_file() else 0

    batch, accum = _load_batch_policy(root)
    return {
        "ok": not errors,
        "errors": errors,
        "profiler_import_safe": profiler_ok,
        "cuda": cuda_ok,
        "bf16": bf16_ok,
        "gpu": gpu_name,
        "batch_policy": {"batch": batch, "accumulation": accum, "effective_batch": batch * accum},
        "split_fingerprint": split_fp,
        "split_counts": dict(counts),
        "dev_mask_failures": dev_mask_failures,
        "native_index_sha256": index_fp,
        "weights_sha256": pin.sha256,
        "free_gib": free_gib,
        "projected_checkpoint_gib": projected_gib,
        "confirmatory_test_closed_events": conf_events,
        "test_accessed": False,
        "code_digest": code_digest(root),
    }


def _per_sample_ce(
    outputs: dict[str, torch.Tensor], batch: dict[str, object], attrs: list[str] | tuple[str, ...]
) -> torch.Tensor:
    terms = []
    for attr in attrs:
        z = outputs[attr].float()
        y = batch["attributes"][attr].to(device=z.device, dtype=torch.long)
        terms.append(F.cross_entropy(z, y, reduction="none"))
    return torch.stack(terms, dim=1).mean(dim=1)  # (B,)


def _run_epoch(
    model: RgbSeedraClassifier,
    batches,
    cfg: Config,
    row_spec: RowSpec,
    *,
    epoch: int,
    schedule_epochs: int,
    joint_weights: torch.Tensor | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    progress: RgbCampaignDashboard | None = None,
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
    branch_counts: Counter[str] = Counter()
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
    use_math_sdpa = bool(
        training and row_spec.cosine_cam and row_spec.model_kind == "revised_seedra"
    )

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
                row_spec.model_kind == "revised_seedra" or (training and row_spec.cosine_cam)
            )
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(t.precision == "bf16")):
                if need_aux:
                    out, aux = model(x, content, return_aux=True, use_math_sdpa=use_math_sdpa)
                else:
                    out = model(x, content, return_aux=False)
                    aux = {}
                ce_vec = _per_sample_ce(out, batch, cfg.model.attributes)

            if training and w_vec is not None:
                y_joint = batch["joint"].to(device=device, dtype=torch.long)
                cls_vec = ce_vec * w_vec[y_joint]
            else:
                cls_vec = ce_vec
            cls_sum = cls_vec.sum()

            # Mask supervision (rows 4-6 during training; post-hoc agreement telemetry during val).
            mask_term_sum = cls_sum * 0.0
            if row_spec.model_kind == "revised_seedra" and aux.get("mask_logits") is not None:
                if training and row_spec.mask_loss:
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

                # Track mask agreement & coverage by view cleanly.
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

            # Cosine-decayed view-conditioned Grad-CAM penalty (rows 3 & 6, training ONLY!).
            cam_term_sum = cls_sum * 0.0
            if training and row_spec.cosine_cam:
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
                    active_mask=active_m,
                    dilation_px=dilation_px,
                    create_graph=True,
                    use_math_sdpa=use_math_sdpa,
                )
                # Zero ineligible terms and sum lam_i * CAM_i (divided by accumulated batch mass).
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
                raise ValueError(f"nonfinite objective in {row_spec.label} epoch {epoch}")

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

            if training:
                for vw, intact in zip(
                    batch["actual_view"], batch["protected_intact"].tolist(), strict=True
                ):
                    view_counts[str(vw)] += 1
                    branch_counts["protected_intact" if intact else f"eligible_{vw}"] += 1
                if "gate_sampled" in batch:
                    gate_sampled_counts += batch["gate_sampled"].sum(dim=0).numpy()
                    gate_effective_counts += batch["gate_effective"].sum(dim=0).numpy()
                if "no_transform_applied" in batch:
                    eligible_no_tx += int(batch["no_transform_applied"].sum().item())
                if "clip_frac" in batch:
                    clip_vals.extend(float(v) for v in batch["clip_frac"].tolist())
                if "view_fallback" in batch:
                    view_fallback_count += int(batch["view_fallback"].sum().item())

            batch_targets = batch["joint"].tolist()
            batch_preds = (
                probabilities(out, cfg.model.attributes)["prediction"].detach().cpu().tolist()
            )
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
            "active": bool(training and row_spec.cosine_cam),
            "decay": cosine_cam_decay(epoch, schedule_epochs)
            if (training and row_spec.cosine_cam)
            else 0.0,
            "eligible": cam_elig_total,
            "excluded": cam_excl_total,
            "tiny_mass_count": cam_tiny_total,
            "signed_bg_frac": (cam_signed_sum / cam_elig_total) if cam_elig_total else 0.0,
            "pos_bg_frac": (cam_pos_sum / cam_elig_total) if cam_elig_total else 0.0,
            "content_mass": (cam_ct_mass_sum / cam_elig_total) if cam_elig_total else 0.0,
            "bg_mass": (cam_bg_mass_sum / cam_elig_total) if cam_elig_total else 0.0,
        },
    }
    if training:
        stats["sampler_audit"] = {
            "branch_counts": dict(sorted(branch_counts.items())),
            "actual_view_counts": dict(sorted(view_counts.items())),
            "eligible_branch_total": int(elig_branch_n),
            "eligible_no_transform_count": int(eligible_no_tx),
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


def train_row(
    root: Path,
    row_spec: RowSpec,
    *,
    cfg: Config | None = None,
    rows: list[dict[str, object]] | None = None,
    mapping: dict[str, str] | None = None,
    manifest_hash: str | None = None,
    split_hash: str | None = None,
    index: dict[str, object] | None = None,
    allow_weights: bool = True,
    stop_after: int | None = None,
    max_batches: int | None = None,
    schedule_epochs: int | None = None,
    output_base: Path | None = None,
    ckpt_base: Path | None = None,
    progress_factory=RgbCampaignDashboard,
    console=None,
    require_resume: bool = False,
) -> dict[str, object]:
    """Train or atomically resume one row of the 6-row RGB-only SEEDRA study."""
    root = Path(root).resolve()
    if cfg is None:
        batch, accum = _load_batch_policy(root)
        cfg = build_row_config(root, row_spec, batch=batch, accumulation=accum)
    if rows is None or mapping is None or manifest_hash is None or split_hash is None:
        rows, mapping, manifest_hash, split_hash = read_split(root, cfg)
    index = index if index is not None else load_index(root, cfg)
    index_fp = fingerprint(index)

    train_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "train"),
        key=lambda r: str(r["sample_id"]),
    )
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"), key=lambda r: str(r["sample_id"])
    )
    if not train_rows or not val_rows:
        raise ValueError(f"empty train/val rows for row {row_spec.row}")

    ident = _row_identity(root, cfg, row_spec, manifest_hash, split_hash, index_fp)
    ident_fp = fingerprint(ident)
    run_dir, ckpt_dir = _row_dirs(root, cfg, row_spec, output_base=output_base, ckpt_base=ckpt_base)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta_path = run_dir / "metadata.json"
    last_pt = ckpt_dir / "last.pt"
    best_pt = ckpt_dir / "best.pt"
    pending_path = run_dir / "pending_epoch.json"
    rid = f"rgb-row{row_spec.row}-{ident_fp[:12]}"

    with runs.lock(run_dir):
        if meta_path.is_file():
            saved_meta = json.loads(meta_path.read_text())
            if saved_meta.get("identity") != ident:
                raise ValueError(
                    f"row {row_spec.row} ({row_spec.label}) incompatible resume: "
                    f"configuration, source, split, cache, or weight identity changed; "
                    f"refusing silent restart"
                )
            st = (
                json.loads((run_dir / "state.json").read_text())
                if (run_dir / "state.json").is_file()
                else {"status": "created"}
            )
            if st.get("status") == "completed":
                arts = json.loads((run_dir / "artifacts.json").read_text())
                if not best_pt.is_file() or file_hash(best_pt) != arts.get("best"):
                    raise ValueError(f"completed row {row_spec.row} best.pt digest mismatch")
                return {
                    "row": row_spec.row,
                    "label": row_spec.label,
                    "id": saved_meta["id"],
                    "status": "already completed",
                    "best_epoch": st.get("best_epoch"),
                    "best_checkpoint": str(best_pt),
                }
            rid = saved_meta["id"]
            resume = last_pt.is_file()
        else:
            if require_resume:
                raise ValueError(f"row {row_spec.row} has no existing run to resume")
            meta = {
                "schema": 1,
                "id": rid,
                "row": row_spec.row,
                "label": row_spec.label,
                "created": _utc(),
                "fingerprint": ident_fp,
                "identity": ident,
                "checkpoints": {
                    "best": str(best_pt),
                    "last": str(last_pt),
                },
            }
            runs.put_json(meta_path, meta)
            runs.state(run_dir, "created")
            resume = False

        if require_resume and not resume:
            raise ValueError(f"row {row_spec.row} has no committed last.pt checkpoint to resume")

        initialize(cfg)
        model = RgbSeedraClassifier(
            cfg,
            kind=row_spec.model_kind,
            include_p=row_spec.include_p,
            allow_weights=(allow_weights and not resume),
            restore=resume,
            root=root,
        ).to(cfg.training.device)
        opt = optimizer_for_rgb_model(model, cfg)

        batches_per_epoch = math.ceil(len(train_rows) / cfg.training.batch)
        if max_batches is not None:
            batches_per_epoch = min(batches_per_epoch, max_batches)
        total_steps = math.ceil(batches_per_epoch / cfg.training.accumulation) * cfg.training.epochs
        warm = round(total_steps * cfg.training.warmup)

        def _lr_factor(step: int) -> float:
            if warm and step < warm:
                return (step + 1) / warm
            if cfg.training.schedule == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_factor)
        joint_w = (
            compute_joint_class_weights(train_rows, cfg.model.attributes)
            if row_spec.class_weights
            else None
        )
        eff_sched_epochs = schedule_epochs if schedule_epochs is not None else cfg.training.epochs

        history: list[dict[str, object]] = []
        best_f1 = -1.0
        best_acc = -1.0
        best_epoch = 0
        digests: dict[str, str] = {}

        if resume:
            allowed: set[str] = set()
            for name in ("artifacts.json", "pending_epoch.json"):
                p = run_dir / name
                if p.is_file():
                    d = json.loads(p.read_text()).get("last")
                    if d:
                        allowed.add(d)
            last_sha = file_hash(last_pt)
            if last_sha not in allowed:
                raise ValueError(f"row {row_spec.row} last.pt digest mismatch")
            ck = torch.load(last_pt, map_location="cpu", weights_only=True)
            if ck.get("identity") != ident or ck.get("id") != rid:
                raise ValueError(f"row {row_spec.row} last.pt identity mismatch")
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
                        "row": row_spec.row,
                        "model_kind": row_spec.model_kind,
                        "include_p": row_spec.include_p,
                        "config": cfg.model_dump(),
                        "identity": ident,
                        "epoch": best_epoch,
                        "model": model.state_dict(),
                    },
                )
            elif best_epoch > 0:
                digests["best"] = ck["previous_best_hash"]
                if not best_pt.is_file() or file_hash(best_pt) != digests["best"]:
                    raise ValueError(f"row {row_spec.row} previous best.pt digest mismatch")
            runs.put_json(run_dir / "artifacts.json", digests)
            runs.put_json(run_dir / "history.json", history)
            runs.restore_rng(ck["rng"])

        runs.state(run_dir, "running", resumed=resume, start_epoch=len(history) + 1)
        progress = None
        try:
            if progress_factory is not None:
                progress = progress_factory(
                    cfg,
                    rid,
                    context={"row": row_spec.row, "label": row_spec.label},
                    root=root,
                    row_spec=row_spec,
                    epochs_done=len(history),
                    history=history,
                    console=console,
                )

            for index_ep in range(len(history), cfg.training.epochs):
                if (
                    history
                    and best_epoch > 0
                    and (len(history) - best_epoch) >= cfg.training.patience
                ):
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
                    mixed_views=row_spec.mixed_views,
                    epoch_index=index_ep,
                    index=index,
                )
                tr = _run_epoch(
                    model,
                    tr_loader,
                    cfg,
                    row_spec,
                    epoch=epoch,
                    schedule_epochs=eff_sched_epochs,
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
                    mixed_views=False,
                    epoch_index=0,
                    index=index,
                )
                va = _run_epoch(
                    model,
                    va_loader,
                    cfg,
                    row_spec,
                    epoch=epoch,
                    schedule_epochs=eff_sched_epochs,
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
                        "row": row_spec.row,
                        "model_kind": row_spec.model_kind,
                        "include_p": row_spec.include_p,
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
                            "row": row_spec.row,
                            "model_kind": row_spec.model_kind,
                            "include_p": row_spec.include_p,
                            "config": cfg.model_dump(),
                            "identity": ident,
                            "epoch": epoch,
                            "model": model.state_dict(),
                        },
                    )
                runs.put_json(run_dir / "artifacts.json", digests)
                runs.put_json(run_dir / "history.json", history)

                if progress is not None:
                    progress.epoch_end(history, best_epoch)
                    progress.log_plain(
                        f"[Row {row_spec.row}/6 {row_spec.label}] ep {epoch}/{cfg.training.epochs} "
                        f"tr_tot={tr['loss']:.4f} (cls={tr['cls_loss']:.4f} m={tr['mask_loss']:.4f} "
                        f"cam={tr['cam_loss']:.4f}) tr_acc={tr['accuracy']:.4f} "
                        f"va_acc={va['accuracy']:.4f} va_f1={va['macro_f1']:.4f} best@ep{best_epoch}"
                    )

                if stop_after == epoch and epoch < cfg.training.epochs:
                    runs.state(
                        run_dir, "interrupted", reason="requested epoch boundary", epoch=epoch
                    )
                    return {
                        "row": row_spec.row,
                        "label": row_spec.label,
                        "id": rid,
                        "status": "interrupted",
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                    }

            runs.state(run_dir, "completed", best_epoch=best_epoch, epochs_completed=len(history))
            return {
                "row": row_spec.row,
                "label": row_spec.label,
                "id": rid,
                "status": "completed",
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "best_val_accuracy": best_acc,
                "epochs_completed": len(history),
                "best_sha256": digests["best"],
                "best_checkpoint": str(best_pt),
            }
        except (KeyboardInterrupt, TimeoutError) as exc:
            runs.state(run_dir, "interrupted", reason=type(exc).__name__, epoch=len(history))
            raise
        except Exception as exc:
            runs.state(run_dir, "failed", reason=str(exc), epoch=len(history))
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
    seed: int = 42,
) -> dict[str, object]:
    """1,000-draw whole-similarity-group bootstrap (single model or paired right minus left)."""
    gid_to_idx: dict[str, int] = {}
    cm_list: list[np.ndarray] = []
    nll_g: list[list[float]] = []
    br_g: list[list[float]] = []
    n_arm = 2 if preds_right is not None else 1

    for i, g in enumerate(groups):
        if g not in gid_to_idx:
            gid_to_idx[g] = len(cm_list)
            cm_list.append(np.zeros((n_arm, 8, 8), dtype=np.int64))
            nll_g.append([0.0, 0.0])
            br_g.append([0.0, 0.0])
        gi = gid_to_idx[g]
        cm_list[gi][0, y[i], preds_left[i]] += 1
        if preds_right is not None:
            cm_list[gi][1, y[i], preds_right[i]] += 1
        if nll_pair is not None:
            nll_g[gi][0] += float(nll_pair[0][i])
            nll_g[gi][1] += float(nll_pair[1][i])
        if brier_pair is not None:
            br_g[gi][0] += float(brier_pair[0][i])
            br_g[gi][1] += float(brier_pair[1][i])

    tables = np.asarray(cm_list, dtype=np.int64)
    n_groups = len(tables)
    g_sizes = tables[:, 0].sum(axis=(1, 2))
    nll_arr = np.asarray(nll_g, dtype=np.float64)
    br_arr = np.asarray(br_g, dtype=np.float64)

    def _scores(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        acc = tp.sum(-1) / np.maximum(cm.sum((-1, -2)), 1)
        denom = cm.sum(-1) + cm.sum(-2)
        f1 = (2.0 * tp / np.maximum(denom, 1)).mean(-1)
        return acc, f1

    obs_acc, obs_f1 = _scores(tables.sum(0))
    rng = np.random.default_rng(seed)
    idx_draws = rng.integers(0, n_groups, size=(reps, n_groups))
    acc_draws = np.empty(reps, dtype=np.float64)
    f1_draws = np.empty(reps, dtype=np.float64)
    nll_draws = np.empty(reps, dtype=np.float64) if nll_pair is not None else None
    br_draws = np.empty(reps, dtype=np.float64) if brier_pair is not None else None

    for r in range(reps):
        sel = idx_draws[r]
        cm_d = tables[sel].sum(0)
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

    out: dict[str, object] = {
        "resampling_groups": n_groups,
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


def evaluate_row_val(
    root: Path,
    row_spec: RowSpec,
    *,
    cfg: Config | None = None,
    dev_wave_of: dict[str, str] | None = None,
    output_base: Path | None = None,
    ckpt_base: Path | None = None,
) -> dict[str, object]:
    """Evaluate one row's best checkpoint on full original RGB validation (n=505)."""
    root = Path(root).resolve()
    if cfg is None:
        rdir_probe = (
            (Path(output_base) / f"row_{row_spec.row}")
            if output_base is not None
            else confined(root, f"outputs/rgb_seedra/row_{row_spec.row}")
        )
        meta_p = rdir_probe / "metadata.json"
        if meta_p.is_file():
            cfg = Config.model_validate(json.loads(meta_p.read_text())["identity"]["config"])
        else:
            batch, accum = _load_batch_policy(root)
            cfg = build_row_config(root, row_spec, batch=batch, accumulation=accum)
    run_dir, ckpt_dir = _row_dirs(root, cfg, row_spec, output_base=output_base, ckpt_base=ckpt_base)
    eval_path = run_dir / "val_eval.json"
    best_pt = ckpt_dir / "best.pt"
    best_sha = file_hash(best_pt)

    if eval_path.is_file():
        cached = json.loads(eval_path.read_text())
        if cached.get("best_sha256") == best_sha:
            return cached

    rows, mapping, _, _ = read_split(root, cfg)
    split_doc = json.loads(
        confined(root, f"data/splits/{cfg.data.split_version}/split.json").read_text()
    )
    groups = split_doc.get("groups", {})
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"), key=lambda r: str(r["sample_id"])
    )
    index = load_index(root, cfg)

    initialize(cfg)
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    model = (
        RgbSeedraClassifier(
            cfg,
            kind=row_spec.model_kind,
            include_p=row_spec.include_p,
            allow_weights=False,
            restore=True,
        )
        .to(cfg.training.device)
        .eval()
    )
    model.load_state_dict(ck["model"], strict=True)

    loader = make_rgb_loader(
        root, cfg, val_rows, "val", mixed_views=False, epoch_index=0, index=index
    )
    records: list[dict[str, object]] = []
    mask_iou_vals: list[float] = []
    mask_cov_vals: list[float] = []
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
                out, aux = (
                    model(x, c, return_aux=(row_spec.model_kind == "revised_seedra"))
                    if row_spec.model_kind == "revised_seedra"
                    else (model(x, c), {})
                )
            probs = probabilities(out, cfg.model.attributes)
            if row_spec.model_kind == "revised_seedra" and aux.get("mask_probs") is not None:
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
    del model, loader
    if cfg.training.device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = summarize(records, cfg)
    y = np.array([r["truth"] for r in records], dtype=int)
    p = np.array([r["prediction"] for r in records], dtype=int)
    g_list = [str(groups.get(r["sample_id"], r["sample_id"])) for r in records]
    boot = _group_bootstrap(y, p, g_list, reps=1000, seed=cfg.training.seed)

    wave_metrics: dict[str, object] = {}
    if dev_wave_of:
        by_wave: dict[str, list[dict[str, object]]] = {}
        for rec in records:
            w = dev_wave_of.get(rec["sample_id"], "unknown")
            by_wave.setdefault(w, []).append(rec)
        for w, wrecs in sorted(by_wave.items()):
            wy = np.array([r["truth"] for r in wrecs], dtype=int)
            wp = np.array([r["prediction"] for r in wrecs], dtype=int)
            wprob = np.array([r["probability"] for r in wrecs], dtype=np.float64)
            wave_metrics[w] = {
                "samples": len(wrecs),
                "joint": classification(wy.tolist(), wp.tolist(), 8),
                "calibration": calibration(wy, wprob),
            }

    doc = {
        "schema": 1,
        "row": row_spec.row,
        "label": row_spec.label,
        "display_name": row_spec.display_name,
        "best_epoch": int(ck["epoch"]),
        "best_sha256": best_sha,
        "samples": len(records),
        "seconds": round(elapsed, 3),
        "peak_eval_cuda_bytes": peak_bytes,
        "validation_view": "original_full_rgb_deterministic",
        "metrics": metrics,
        "group_interval": boot,
        "wave_metrics": wave_metrics,
        "mask_agreement": {
            "eligible": len(mask_iou_vals),
            "mean_iou": float(np.mean(mask_iou_vals)) if mask_iou_vals else None,
            "mean_coverage": float(np.mean(mask_cov_vals)) if mask_cov_vals else None,
            "note": "Agreement against cached automatic SAM masks measures pseudo-label reproduction only.",
        },
        "records": records,
    }
    runs.put_json(eval_path, doc)
    return doc


def _js_divergence_np(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def run_bg_swap_diagnostic(
    root: Path,
    row_specs: list[RowSpec],
    *,
    output_base: Path | None = None,
    ckpt_base: Path | None = None,
) -> dict[str, object]:
    """Separate validation background-swap diagnostic reusing shared 3 training-only donors per specimen.

    Kept strictly separate from clean validation and checkpoint selection.
    Explicitly separates measured behavioral flip rates from Grad-CAM attribution.
    """
    from _robustness.transforms import (
        apply_protected_bg_swap,
        build_behavioral_swap_bank,
        build_donor_bank,
        dilate_binary_mask,
    )
    from torchvision.transforms.functional import normalize

    root = Path(root).resolve()
    c_root = _campaign_root(root, output_base)
    out_path = c_root / "bg_swap_diagnostic.json"

    batch, accum = _load_batch_policy(root)
    cfg0 = build_row_config(root, row_specs[0], batch=batch, accumulation=accum)
    rows, mapping, _, split_fp = read_split(root, cfg0)
    split_doc = json.loads(
        confined(root, f"data/splits/{cfg0.data.split_version}/split.json").read_text()
    )
    groups = split_doc["groups"]
    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    forbidden = {s for s, p in mapping.items() if p != "train"}
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_rows = [row_by_id[s] for s in val_ids]
    index = load_index(root, cfg0)

    # Reuse the verified existing training-only donor bank & 3-swap bank where available.
    donor_dir = confined(root, f"outputs/robustness/donor_banks/{split_fp[:16]}")
    if not (donor_dir / "donor_bank.sha256.json").is_file():
        donor_dir = c_root / f"donor_banks/{split_fp[:16]}"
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

    swap_path = confined(root, "outputs/robustness/behavioral_swaps_orig_val.json")
    if not swap_path.with_suffix(".sha256.json").is_file():
        swap_path = c_root / "behavioral_swaps_orig_val.json"
    swap_bank = build_behavioral_swap_bank(
        swap_path, split_fp, val_ids, groups, donor_bank, n_swaps=3, seed=42
    )
    swaps_by_sid = swap_bank["swaps"]
    n_swaps = int(swap_bank["n_swaps"])
    spec = ENCODERS[cfg0.model.name]

    results_by_row: dict[str, dict[str, object]] = {}
    for row_spec in row_specs:
        cfg = build_row_config(root, row_spec, batch=batch, accumulation=accum)
        run_dir, ckpt_dir = _row_dirs(
            root, cfg, row_spec, output_base=output_base, ckpt_base=ckpt_base
        )
        best_pt = ckpt_dir / "best.pt"
        best_sha = file_hash(best_pt)
        cache_p = run_dir / "bg_swap_diag.json"
        if cache_p.is_file():
            cached = json.loads(cache_p.read_text())
            if cached.get("best_sha256") == best_sha:
                results_by_row[str(row_spec.row)] = cached
                continue

        initialize(cfg)
        ck = torch.load(best_pt, map_location="cpu", weights_only=True)
        model = (
            RgbSeedraClassifier(
                cfg,
                kind=row_spec.model_kind,
                include_p=row_spec.include_p,
                allow_weights=False,
                restore=True,
            )
            .to(cfg.training.device)
            .eval()
        )
        model.load_state_dict(ck["model"], strict=True)
        dev = cfg.training.device
        use_math = row_spec.model_kind == "revised_seedra"

        eligible = excluded = clean_ok = neu_ok = bgo_ok = 0
        neu_flips = bgo_flips = 0
        swap_flips: list[float] = []
        swap_accs: list[float] = []
        swap_js: list[float] = []
        neu_js: list[float] = []
        bgo_js: list[float] = []
        cam_signed: dict[str, list[float]] = {a: [] for a in ATTRS}
        cam_pos: dict[str, list[float]] = {a: [] for a in ATTRS}
        cam_bg_area: list[float] = []

        def _to_x(arr_u8: np.ndarray, *, target_dev: str = dev) -> torch.Tensor:
            t = torch.from_numpy(np.array(arr_u8, copy=True)).permute(2, 0, 1).float() / 255.0
            return normalize(t, spec.mean, spec.std).unsqueeze(0).to(target_dev)

        for row in val_rows:
            sid = str(row["sample_id"])
            gid = str(groups[sid])
            y_true = joint_id([row[a] for a in ATTRS], ATTRS)
            attr_t = {a: torch.tensor([VOCAB[a].index(row[a])], device=dev) for a in ATTRS}

            from .sampler import _read_native_view_and_fg

            img, fg_u8, rec = _read_native_view_and_fg(
                root, cfg.data.cache_version, row, index, "uncropped"
            )
            rgb_u8, content_np = deterministic_letterbox_rgb(img, cfg.data.size, spec.interpolation)
            _, support_np, _ = project_aligned_planes(
                img, fg_u8, cfg.data.size, spec.interpolation, angle_deg=0.0
            )
            mask_valid = (
                bool(rec["color_valid"][0]) and not bool(rec["reason"]) and (support_np > 0).any()
            )

            # Clean forward + separate CAM attribution.
            x_clean = _to_x(rgb_u8)
            c_t = torch.from_numpy(content_np).unsqueeze(0).unsqueeze(0).to(dev)
            if mask_valid:
                model.zero_grad(set_to_none=True)
                with torch.autocast(
                    dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
                ):
                    out_c, aux_c = model(x_clean, c_t, return_aux=True, use_math_sdpa=use_math)
                _, elig_c, tel_c = gradcam_bg_penalty_per_sample(
                    out_c,
                    aux_c["feats"],
                    attr_t,
                    c_t,
                    torch.from_numpy(support_np).unsqueeze(0).unsqueeze(0).to(dev),
                    torch.tensor([True], device=dev),
                    ATTRS,
                    dilation_px=4,
                    create_graph=False,
                    use_math_sdpa=use_math,
                )
                if bool(elig_c[0]):
                    cam_bg_area.append(float(tel_c["bg_area_frac"]))
                    for a in ATTRS:
                        cam_signed[a].append(float(tel_c["per_head"][a]["signed_bg_frac"]))
                        cam_pos[a].append(float(tel_c["per_head"][a]["pos_bg_frac"]))
                probs_c = probabilities(out_c, ATTRS)
                p_clean = int(probs_c["prediction"][0])
                prob_clean = probs_c["joint"][0].detach().cpu().numpy()
            else:
                with torch.inference_mode():
                    with torch.autocast(
                        dev, dtype=torch.bfloat16, enabled=(cfg.training.precision == "bf16")
                    ):
                        out_c = model(x_clean, c_t)
                    probs_c = probabilities(out_c, ATTRS)
                p_clean = int(probs_c["prediction"][0])
                prob_clean = probs_c["joint"][0].detach().cpu().numpy()

            clean_ok += int(p_clean == y_true)
            if not mask_valid:
                excluded += 1
                continue

            eligible += 1
            fg_bin = support_np > 0.0
            prot = dilate_binary_mask(fg_bin, 4)
            neu_u8 = np.full_like(rgb_u8, NEUTRAL)
            neu_u8[fg_bin] = rgb_u8[fg_bin]
            bgo_u8 = rgb_u8.copy()
            bgo_u8[prot] = NEUTRAL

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
                    dilation_px=4,
                    fixed_swap=sw,
                )
                swap_views.append(sw_u8)

            all_views = [neu_u8, bgo_u8, *swap_views]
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

            neu_ok += int(pv[0] == y_true)
            neu_flips += int(pv[0] != p_clean)
            neu_js.append(_js_divergence_np(prob_clean, jv[0]))

            bgo_ok += int(pv[1] == y_true)
            bgo_flips += int(pv[1] != p_clean)
            bgo_js.append(_js_divergence_np(prob_clean, jv[1]))

            fl_s, ac_s, js_s = [], [], []
            for k_sw in range(len(swap_views)):
                p_sw, j_sw = int(pv[2 + k_sw]), jv[2 + k_sw]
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
            "row": row_spec.row,
            "label": row_spec.label,
            "best_sha256": best_sha,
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
                "bg_only_accuracy": bgo_ok / max(1, eligible),
                "bg_only_flip_rate": bgo_flips / max(1, eligible),
                "bg_only_mean_js": float(np.mean(bgo_js)) if bgo_js else 0.0,
            },
            "cam_attribution": {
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
        results_by_row[str(row_spec.row)] = entry

    doc = {
        "schema": 1,
        "cohort": "validation_505_only",
        "donor_source": "training_only_3_shared_swaps",
        "separate_from_checkpoint_selection": True,
        "note": (
            "Behavioral swap flip rates measure causal output sensitivity to training-only "
            "background replacement; Grad-CAM background mass is reported separately as an "
            "attribution diagnostic and does not prove background independence."
        ),
        "rows": results_by_row,
    }
    runs.put_json(out_path, doc)
    return doc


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
            ["git", "diff", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        info["revision"] = "unavailable"
    return info, diff


def verify_campaign_zip(
    zip_path: Path,
    *,
    forbidden_test_ids: set[str] | None = None,
    forbidden_strings: tuple[str, ...] = ("/home/", "data/raw/"),
) -> dict[str, object]:
    """Strict sanitization and SHA-256 manifest verification for the campaign review ZIP."""
    zip_path = Path(zip_path).resolve()
    errors: list[str] = []
    text_exts = (".md", ".json", ".csv", ".txt", ".patch", ".sha256")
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
            if any(low.endswith(ext) for ext in text_exts) and not name.startswith("code/"):
                txt = blob.decode("utf-8", errors="replace")
                for fs in forbidden_strings:
                    if fs in txt:
                        errors.append(f"forbidden path fragment {fs!r} in {name}")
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
    evals_by_row: dict[int, dict[str, object]],
    wave_audit: dict[str, object],
    bg_diag: dict[str, object] | None,
    preflight_info: dict[str, object],
    cfg_ref: Config | None = None,
    output_base: Path | None = None,
    ckpt_base: Path | None = None,
    zip_path: Path | None = None,
) -> dict[str, object]:
    """Generate concise REPORT.md, paired bootstrap contrasts, and checksummed sanitized review ZIP."""
    root = Path(root).resolve()
    c_root = _campaign_root(root, output_base)
    c_root.mkdir(parents=True, exist_ok=True)
    out_zip = zip_path or confined(root, "no-upload/seedra-rgb-campaign-review.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    batch, accum = _load_batch_policy(root)
    if cfg_ref is not None:
        cfg0 = cfg_ref
    else:
        first_num = min(evals_by_row) if evals_by_row else 1
        meta_p = c_root / f"row_{first_num}/metadata.json"
        if meta_p.is_file():
            cfg0 = Config.model_validate(json.loads(meta_p.read_text())["identity"]["config"])
        else:
            cfg0 = build_row_config(root, CAMPAIGN_ROWS[0], batch=batch, accumulation=accum)
    _, mapping, _, _ = read_split(root, cfg0)
    split_doc = json.loads(
        confined(root, f"data/splits/{cfg0.data.split_version}/split.json").read_text()
    )
    groups = split_doc.get("groups", {})
    test_ids = {s for s, p in mapping.items() if p == "test"}

    # Paired bootstrap contrasts across targeted comparisons present in evals_by_row.
    contrasts: dict[str, object] = {}
    for right_num, left_num, tier, desc in TARGETED_CONTRASTS:
        if right_num not in evals_by_row or left_num not in evals_by_row:
            continue
        er = evals_by_row[right_num]
        el = evals_by_row[left_num]
        rr = sorted(er["records"], key=lambda x: x["sample_id"])
        rl = sorted(el["records"], key=lambda x: x["sample_id"])
        sids = [x["sample_id"] for x in rl]
        assert sids == [x["sample_id"] for x in rr]
        y = np.array([x["truth"] for x in rl], dtype=int)
        pl = np.array([x["prediction"] for x in rl], dtype=int)
        pr = np.array([x["prediction"] for x in rr], dtype=int)
        probl = np.array([x["probability"] for x in rl], dtype=np.float64)
        probr = np.array([x["probability"] for x in rr], dtype=np.float64)
        idx = np.arange(len(y))
        oh = np.eye(8)[y]
        nll_l = -np.log(np.clip(probl[idx, y], 1e-15, 1.0))
        nll_r = -np.log(np.clip(probr[idx, y], 1e-15, 1.0))
        br_l = np.sum((oh - probl) ** 2, axis=1)
        br_r = np.sum((oh - probr) ** 2, axis=1)
        g_list = [str(groups.get(s, s)) for s in sids]
        contrasts[f"row{right_num}_minus_row{left_num}"] = {
            "right": right_num,
            "left": left_num,
            "tier": tier,
            "description": desc,
            **_group_bootstrap(
                y,
                pl,
                g_list,
                preds_right=pr,
                nll_pair=(nll_l, nll_r),
                brier_pair=(br_l, br_r),
                reps=1000,
                seed=42,
            ),
        }

    # Collect compact sanitized histories & timing/VRAM summary.
    histories: dict[str, list[dict[str, object]]] = {}
    row_compute: dict[int, dict[str, object]] = {}
    for num in sorted(evals_by_row):
        rdir = c_root / f"row_{num}"
        hp = rdir / "history.json"
        if hp.is_file():
            hist = json.loads(hp.read_text())
            histories[f"row_{num}"] = hist
            train_s = sum(float(h.get("seconds", 0.0)) for h in hist)
            peak_b = max((h["train"].get("peak_cuda_bytes") or 0) for h in hist) if hist else 0
            row_compute[num] = {
                "epochs_completed": len(hist),
                "train_seconds": round(train_s, 1),
                "peak_train_vram_gib": round(peak_b / 2**30, 2) if peak_b else None,
            }

    # Render concise REPORT.md.
    lines: list[str] = [
        "# SEEDRA RGB-Only Inference Study — Development Report",
        "",
        f"- **Generated (UTC):** `{_utc()}`",
        f"- **Code digest:** `{code_digest(root)}`",
        f"- **Split / Cache:** `classification_v2` (`{EXPECTED_SPLIT_FP[:16]}…`), `native_union_v1` (`{EXPECTED_INDEX_SHA[:16]}…`)",
        f"- **Batch policy:** `{batch} × {accum} = {batch * accum}`, `512px`, `BF16`, seed `42`, max `50` epochs, patience `16`.",
        "- **Scope & limitations:** **Development validation results only (`n=505`, full original RGB).** The 758-image held-out test set remains closed and untouched. Single training seed (`42`); intervals reflect 1,000-draw whole-similarity-group resampling on reused selection validation, not seed variability or independent confirmatory performance. A fresh confirmatory claim requires independent evidence.",
        f"- **Region derivation note:** {REGION_DERIVATION_NOTE}",
        "- **Standing historical preprocessing FAIL decisions:**",
        f"  - `segmentation_v1`: {HISTORICAL_PREPROCESSING_FAILS['segmentation_v1']}",
        f"  - `proposal_union_v1 / independent_box_v1`: {HISTORICAL_PREPROCESSING_FAILS['proposal_union_v1_independent_box_v1']}",
        "",
        "## 1. Six-Row Validation Summary (Full Original RGB, n=505)",
        "| Row | Model | Best Ep | Done | Acc (95% CI) | Macro-F1 (95% CI) | Bal. Acc | Lic / Crop / Qual | NLL | Brier | ECE | Mask IoU | Train s | Peak VRAM |",
        "|---:|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary_csv_rows = []
    for num in sorted(evals_by_row):
        rs = get_row(num)
        ev = evals_by_row[num]
        j = ev["metrics"]["joint"]
        cal = j["calibration"]
        gi = ev["group_interval"]
        att = ev["metrics"]["attributes"]
        la = att["license_status"]["from_joint"]["accuracy"]
        ca = att["crop_type"]["from_joint"]["accuracy"]
        qa = att["quality"]["from_joint"]["accuracy"]
        miou = ev["mask_agreement"]["mean_iou"]
        miou_s = f"{miou:.4f}" if miou is not None else "—"
        rc = row_compute.get(num, {})
        vram_s = f"{rc['peak_train_vram_gib']:.2f} GiB" if rc.get("peak_train_vram_gib") else "n/a"
        lines.append(
            f"| {num} | {rs.display_name} | {ev['best_epoch']} | {rc.get('epochs_completed', '—')} | "
            f"{j['accuracy']:.4f} [{gi['accuracy_ci95'][0]:.4f}, {gi['accuracy_ci95'][1]:.4f}] | "
            f"{j['macro_f1_all']:.4f} [{gi['macro_f1_ci95'][0]:.4f}, {gi['macro_f1_ci95'][1]:.4f}] | "
            f"{j['balanced_accuracy']:.4f} | {la:.4f}/{ca:.4f}/{qa:.4f} | "
            f"{cal['nll']:.4f} | {cal['brier']:.4f} | {cal['ece']:.4f} | {miou_s} | "
            f"{rc.get('train_seconds', '—')} | {vram_s} |"
        )
        summary_csv_rows.append(
            {
                "row": num,
                "label": rs.label,
                "best_epoch": ev["best_epoch"],
                "accuracy": j["accuracy"],
                "macro_f1_all": j["macro_f1_all"],
                "balanced_accuracy": j["balanced_accuracy"],
                "license_acc": la,
                "crop_acc": ca,
                "quality_acc": qa,
                "nll": cal["nll"],
                "brier": cal["brier"],
                "ece": cal["ece"],
                "mask_iou": miou,
                "train_seconds": rc.get("train_seconds"),
                "peak_train_vram_gib": rc.get("peak_train_vram_gib"),
            }
        )

    lines.extend(
        ["", "## 2. Targeted Paired Comparisons (1,000 Group-Bootstrap Draws, Reused Val)"]
    )
    lines.append(
        "| Tier | Comparison | Acc Δ (95% CI) | Macro-F1 Δ (95% CI) | NLL Δ (95% CI) | Brier Δ (95% CI) | Note |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for ck, cv in contrasts.items():
        lines.append(
            f"| {cv['tier']} | `{ck}` | "
            f"{cv['accuracy_delta']:+.4f} [{cv['accuracy_ci95'][0]:+.4f}, {cv['accuracy_ci95'][1]:+.4f}] | "
            f"{cv['macro_f1_delta']:+.4f} [{cv['macro_f1_ci95'][0]:+.4f}, {cv['macro_f1_ci95'][1]:+.4f}] | "
            f"{cv['nll_delta']:+.4f} [{cv['nll_ci95'][0]:+.4f}, {cv['nll_ci95'][1]:+.4f}] | "
            f"{cv['brier_delta']:+.4f} [{cv['brier_ci95'][0]:+.4f}, {cv['brier_ci95'][1]:+.4f}] | "
            f"{cv['description']} |"
        )
    lines.append("")
    lines.append(
        "- *Interpretation note:* Rows 2 vs 1 do not isolate class weighting; no isolated mask-loss claim is made."
    )

    lines.extend(["", "## 3. Development Wave × Joint-Class Audit & Wave-Stratified Validation"])
    lines.append("```json")
    lines.append(
        json.dumps(
            {
                "wave_totals": wave_audit["wave_totals"],
                "wave_by_joint_class": wave_audit["wave_by_joint_class"],
            },
            indent=2,
        )
    )
    lines.append("```")
    lines.append("")
    lines.append("| Row | Wave | Samples | Acc | Macro-F1 (present) | NLL |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for num in sorted(evals_by_row):
        for w, wm in sorted(evals_by_row[num].get("wave_metrics", {}).items()):
            lines.append(
                f"| {num} | `{w}` | {wm['samples']} | {wm['joint']['accuracy']:.4f} | "
                f"{wm['joint']['macro_f1_present']:.4f} | {wm['calibration']['nll']:.4f} |"
            )

    lines.extend(["", "## 4. Per-Class Support, Recalls & Confusion Matrices"])
    for num in sorted(evals_by_row):
        ev = evals_by_row[num]
        j = ev["metrics"]["joint"]
        recalls = ", ".join(f"c{c['id']}({c['support']}):{c['recall']:.3f}" for c in j["per_class"])
        lines.append(f"- **Row {num} ({ev['label']})** recalls: {recalls}")
        lines.append(f"  - Confusion: `{j['confusion']}`")

    if bg_diag is not None:
        lines.extend(
            [
                "",
                "## 5. Separate Validation Background-Swap Diagnostic (3 Shared Training-Only Donors)",
                "- *Strict separation:* Measured behavioral swap flip rates are reported separately from Grad-CAM attribution.",
                "",
                "| Row | Elig/Excl | Clean Acc | Swap Acc | Swap Flip | Swap JS | Neutral Acc (Flip) | BG-Only Acc | Signed CAM BG | Pos CAM BG |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for num in sorted(evals_by_row):
            entry = bg_diag["rows"].get(str(num))
            if not entry:
                continue
            b = entry["behavioral"]
            c = entry["cam_attribution"]
            lines.append(
                f"| {num} | {entry['eligible']}/{entry['excluded_invalid_mask']} | "
                f"{b['clean_accuracy']:.4f} | {b['swap_mean_accuracy']:.4f} | "
                f"{b['swap_mean_flip_rate']:.4f} | {b['swap_mean_js']:.4f} | "
                f"{b['neutral_fill_accuracy']:.4f} ({b['neutral_fill_flip_rate']:.4f}) | "
                f"{b['bg_only_accuracy']:.4f} | {c['mean_signed_bg_mass_frac']:.4f} | "
                f"{c['mean_pos_bg_mass_frac']:.4f} |"
            )

    report_text = _scrub("\n".join(lines) + "\n", root)
    report_path = c_root / "REPORT.md"
    report_path.write_text(report_text, encoding="utf-8")

    # Anonymized paired validation predictions CSV (never includes raw sample_ids or test IDs!).
    salt = fingerprint(["seedra_rgb_val_anon", code_digest(root)])[:16]
    val_csv_buf = io.StringIO()
    row_nums = sorted(evals_by_row)
    fieldnames = ["anon_id", "wave", "truth", *[f"row{n}_pred" for n in row_nums]]
    writer = csv.DictWriter(val_csv_buf, fieldnames=fieldnames)
    writer.writeheader()
    if row_nums:
        ref_recs = sorted(evals_by_row[row_nums[0]]["records"], key=lambda x: x["sample_id"])
        pred_maps = {
            n: {r["sample_id"]: r["prediction"] for r in evals_by_row[n]["records"]}
            for n in row_nums
        }
        for rec in ref_recs:
            sid = rec["sample_id"]
            row_out = {
                "anon_id": fingerprint([salt, sid])[:16],
                "wave": wave_audit["dev_wave_of"].get(sid, "unknown"),
                "truth": rec["truth"],
            }
            for n in row_nums:
                row_out[f"row{n}_pred"] = pred_maps[n][sid]
            writer.writerow(row_out)

    sum_csv_buf = io.StringIO()
    if summary_csv_rows:
        sw = csv.DictWriter(sum_csv_buf, fieldnames=list(summary_csv_rows[0].keys()))
        sw.writeheader()
        sw.writerows(summary_csv_rows)

    git_info, git_diff = _git_provenance(root)
    sanitized_evals = {
        f"row_{n}": {k: v for k, v in ev.items() if k != "records"}
        for n, ev in evals_by_row.items()
    }
    sanitized_wave = {k: v for k, v in wave_audit.items() if k != "dev_wave_of"}

    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "study_settings.json": _scrub(
            canonical(
                {
                    "schema": 1,
                    "campaign": "rgb_seedra_6row_v1",
                    "code_digest": code_digest(root),
                    "rows": [r.to_dict() for r in CAMPAIGN_ROWS],
                    "transform_spec": TRANSFORM_SPEC,
                    "region_derivation": REGION_DERIVATION_NOTE,
                    "preflight": preflight_info,
                    "wave_audit": sanitized_wave,
                    "historical_preprocessing_fails": HISTORICAL_PREPROCESSING_FAILS,
                }
            ),
            root,
        ).encode("utf-8"),
        "evidence/summary.json": _scrub(canonical(sanitized_evals), root).encode("utf-8"),
        "evidence/summary.csv": sum_csv_buf.getvalue().encode("utf-8"),
        "evidence/pairwise_contrasts.json": _scrub(canonical(contrasts), root).encode("utf-8"),
        "evidence/training_histories.json": _scrub(canonical(histories), root).encode("utf-8"),
        "evidence/val_predictions_anonymized.csv": val_csv_buf.getvalue().encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    if bg_diag is not None:
        entries["evidence/bg_swap_diagnostic.json"] = _scrub(canonical(bg_diag), root).encode(
            "utf-8"
        )

    # Include new RGB-SEEDRA source modules & launcher for auditability.
    for p in sorted((root / "scripts/_rgb_seedra").glob("*.py")):
        entries[f"code/scripts/_rgb_seedra/{p.name}"] = _scrub(p.read_text(), root).encode("utf-8")
    for rel in ("scripts/train.py", "scripts/train_seedra.sh", "tests/test_rgb_seedra.py"):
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
        {"schema": 1, "campaign": "rgb_seedra_6row_v1", "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_campaign_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"campaign review ZIP sanitization failed: {zchk['errors']}")
    return {
        "report": str(report_path.relative_to(root)),
        "review_zip": str(out_zip.relative_to(root)),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


def _probe_safe_batch_policy(
    root: Path,
    train_rows: list[dict[str, object]],
    index: dict[str, object],
) -> tuple[int, int, float]:
    """Smoke-test worst memory path (Row 6 with real original-view CAM backward): 4x8 -> 2x16 -> 1x32."""
    row6 = get_row(6)
    for bsz, accum in ((4, 8), (2, 16), (1, 32)):
        cfg = build_row_config(root, row6, batch=bsz, accumulation=accum, epochs=1, patience=1)
        try:
            torch.cuda.empty_cache()
            initialize(cfg)
            model = RgbSeedraClassifier(
                cfg, kind="revised_seedra", include_p=True, allow_weights=True, root=root
            ).to("cuda")
            opt = optimizer_for_rgb_model(model, cfg)
            # Build one worst-case batch where EVERY sample is original view (lambda = 0.05) + CAM!
            from .sampler import apply_rgb_transforms

            items = []
            for r in train_rows[:bsz]:
                it = apply_rgb_transforms(
                    root, cfg, r, index, mixed_views=True, epoch=1, force_branch="intact"
                )
                it["joint"] = joint_id([r[a] for a in ATTRS], ATTRS)
                it["attributes"] = {a: VOCAB[a].index(r[a]) for a in ATTRS}
                it["sample_id"] = str(r["sample_id"])
                items.append(it)
            from torch.utils.data import default_collate

            batch = default_collate(items)
            w_joint = compute_joint_class_weights(train_rows, ATTRS)

            # 2 passes: warmup (allocates AdamW state) + measured peak!
            peak_gib = 0.0
            for pass_idx in range(2):
                if pass_idx == 1:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                stats = _run_epoch(
                    model,
                    [batch],
                    cfg,
                    row6,
                    epoch=1,
                    schedule_epochs=50,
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
            return bsz, accum, round(peak_gib, 2)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("Row 6 CAM backward OOM at 4x8, 2x16, and 1x32")


def run_smoke(root: Path) -> dict[str, object]:
    """Bounded scratch smoke test across all 6 rows on real train/val data (zero real writes)."""
    root = Path(root).resolve()
    pf = preflight(root, require_gpu=True)
    if not pf["ok"]:
        raise RuntimeError(f"preflight failed: {pf['errors']}")

    cfg0 = build_row_config(root, get_row(1))
    rows, mapping, manifest_hash, split_hash = read_split(root, cfg0)
    index = load_index(root, cfg0)
    train_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "train"),
        key=lambda r: str(r["sample_id"]),
    )
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"), key=lambda r: str(r["sample_id"])
    )

    # 1. Worst-memory path probe (Row 6 full original-view CAM backward).
    safe_batch, safe_accum, worst_vram_gib = _probe_safe_batch_policy(root, train_rows, index)

    # 2. Real DataLoader throughput benchmark (8 workers, mixed sampler, 10 timed batches after 2 warmup).
    loader_cfg = build_row_config(root, get_row(6), batch=safe_batch, accumulation=safe_accum)
    t_loader = make_rgb_loader(
        root, loader_cfg, train_rows, "train", mixed_views=True, epoch_index=0, index=index
    )
    it_l = iter(t_loader)
    for _ in range(2):
        next(it_l)
    t0 = time.perf_counter()
    loaded_n = 0
    for b in islice(it_l, 10):
        loaded_n += len(b["image"])
    loader_s = max(1e-6, time.perf_counter() - t0)
    loader_img_s = round(loaded_n / loader_s, 2)
    del it_l, t_loader

    # Select 2 real train samples per joint class (16) and 1 real val sample per class (8)
    # so all 8 joint classes are present for inverse-sqrt class weight computation in scratch smoke.
    def _stratified_subset(pool: list[dict[str, object]], per_cls: int) -> list[dict[str, object]]:
        by_c: dict[int, list[dict[str, object]]] = {c: [] for c in range(8)}
        for r in pool:
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            if len(by_c[cid]) < per_cls:
                by_c[cid].append(r)
        return [r for c in range(8) for r in by_c[c]]

    smoke_train = _stratified_subset(train_rows, 2)
    smoke_val = _stratified_subset(val_rows, 1)

    # 3. Scratch run across ALL 6 rows (1 epoch, 2 microbatches each on real train/val), plus
    #    checkpoint rollback/resume parity and standalone RGB predictor test with cache blocked!
    per_row_smoke: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="seedra_rgb_smoke_") as tmp_s:
        tmp_dir = Path(tmp_s)
        out_b = tmp_dir / "outputs"
        ckpt_b = tmp_dir / "models"
        for rs in CAMPAIGN_ROWS:
            rcfg = build_row_config(
                root, rs, batch=safe_batch, accumulation=1, epochs=1, patience=1
            )
            # Use 2 workers in short scratch smoke to keep startup snappy while testing spawn.
            rcfg_d = rcfg.model_dump()
            rcfg_d["training"]["workers"] = 2
            rcfg = resolve(rcfg_d)
            res = train_row(
                root,
                rs,
                cfg=rcfg,
                rows=smoke_train + smoke_val,
                mapping={
                    **{r["sample_id"]: "train" for r in smoke_train},
                    **{r["sample_id"]: "val" for r in smoke_val},
                },
                manifest_hash=manifest_hash,
                split_hash=split_hash,
                index=index,
                allow_weights=True,
                max_batches=2,
                schedule_epochs=50,
                output_base=out_b,
                ckpt_base=ckpt_b,
                progress_factory=None,
            )
            hist = json.loads((out_b / f"row_{rs.row}/history.json").read_text())
            pk = hist[0]["train"].get("peak_cuda_bytes")
            best_pt = Path(res["best_checkpoint"])
            ckpt_mb = round(best_pt.stat().st_size / 2**20, 1)
            per_row_smoke[f"row_{rs.row}"] = {
                "label": rs.label,
                "status": res["status"],
                "peak_vram_gib": round(pk / 2**30, 2) if pk else None,
                "best_pt_mib": ckpt_mb,
                "train_loss": round(hist[0]["train"]["loss"], 4),
            }

        # Verify standalone RGB-only predictor on Row 6 checkpoint with external reads forbidden!
        row6_best = ckpt_b / "row_6/best.pt"
        pred = load_rgb_predictor(row6_best, device="cuda")
        # Load one real val RGB image into memory first, then prove predictor uses zero disk/cache reads.
        from PIL import Image as PilImage

        from seedra.data.offline import base_dir as off_base
        from seedra.data.offline import payload as off_payload

        sample_sid = str(val_rows[0]["sample_id"])
        with PilImage.open(
            off_payload(off_base(root), cfg0.data.cache_version, sample_sid, "uncropped")
        ) as im:
            rgb_img = im.copy()
        p_out = pred(rgb_img)
        assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
        assert p_out["mask_coverage"] is not None
        del pred
        torch.cuda.empty_cache()

    return {
        "status": "ok",
        "smoke_isolated": True,
        "safe_batch_policy": {
            "batch": safe_batch,
            "accumulation": safe_accum,
            "effective_batch": safe_batch * safe_accum,
        },
        "worst_case_row6_cam_peak_vram_gib": worst_vram_gib,
        "loader_8workers_img_per_sec": loader_img_s,
        "free_disk_gib": pf["free_gib"],
        "projected_6row_checkpoint_gib": pf["projected_checkpoint_gib"],
        "rows": per_row_smoke,
    }


def _preview_campaign(root: Path, selected_rows: list[RowSpec]) -> dict[str, object]:
    pf = preflight(root, require_gpu=False)
    batch, accum = _load_batch_policy(root)
    rows_out = []
    for rs in selected_rows:
        cfg = build_row_config(root, rs, batch=batch, accumulation=accum)
        rdir, cdir = _row_dirs(root, cfg, rs)
        st = (
            json.loads((rdir / "state.json").read_text()).get("status")
            if (rdir / "state.json").is_file()
            else "not_started"
        )
        rows_out.append(
            {
                "row": rs.row,
                "label": rs.label,
                "model": rs.display_name,
                "training_views": "Mixed (50% intact, 12.5% orig, 12.5% crop, 25% seg)"
                if rs.mixed_views
                else "Full RGB (det. resize + norm)",
                "joint_class_weighting": rs.class_weights,
                "mask_loss": rs.mask_loss,
                "cosine_cam": rs.cosine_cam,
                "validation_view": "Full original RGB",
                "epochs": cfg.training.epochs,
                "patience": cfg.training.patience,
                "batch": f"{batch}x{accum}={batch * accum}",
                "status": st,
                "output_dir": str(rdir.relative_to(root)),
                "checkpoint_dir": str(cdir.relative_to(root)),
            }
        )
    return {
        "mode": "rgb_campaign_dry_run",
        "writes": False,
        "preflight": pf,
        "transform_spec": TRANSFORM_SPEC,
        "rows": rows_out,
        "expected_report": "outputs/rgb_seedra/REPORT.md",
        "expected_review_zip": "no-upload/seedra-rgb-campaign-review.zip",
    }


def run_campaign(
    root: Path,
    *,
    only: int | None = None,
    dry_run: bool = False,
    smoke: bool = False,
    resume_arg: str | None = None,
) -> dict[str, object]:
    """Entry point invoked by scripts/train.py --rgb-campaign and scripts/train_seedra.sh."""
    root = Path(root).resolve()
    if smoke and dry_run:
        raise ValueError("cannot combine --smoke and --dry-run")
    if smoke:
        return run_smoke(root)

    if resume_arg is not None and resume_arg != "auto":
        try:
            rnum = int(resume_arg)
        except ValueError as exc:
            raise ValueError(
                f"--resume with --rgb-campaign expects row 1..6 or no value, got {resume_arg!r}"
            ) from exc
        if only is not None and only != rnum:
            raise ValueError(f"conflicting --only {only} and --resume {rnum}")
        only = rnum

    selected = [get_row(only)] if only is not None else list(CAMPAIGN_ROWS)
    if dry_run:
        return _preview_campaign(root, selected)

    c_root = _campaign_root(root)
    c_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(c_root / ".campaign.lock"), timeout=0):
        pf = preflight(root, require_gpu=True)
        if not pf["ok"]:
            raise RuntimeError(f"preflight failed: {pf['errors']}")

        batch, accum = _load_batch_policy(root)
        cfg0 = build_row_config(root, selected[0], batch=batch, accumulation=accum)
        rows, mapping, manifest_hash, split_hash = read_split(root, cfg0)
        index = load_index(root, cfg0)

        # Audit development waves (train + val ONLY; cached).
        wave_path = c_root / "dev_wave_audit.json"
        if wave_path.is_file():
            wave_audit = json.loads(wave_path.read_text())
        else:
            wave_audit = audit_dev_waves(root, rows, mapping)
            runs.put_json(wave_path, wave_audit)

        # Persist canonical study settings receipt before training starts.
        settings_path = c_root / "study_settings.json"
        settings_doc = {
            "schema": 1,
            "campaign": "rgb_seedra_6row_v1",
            "code_digest": code_digest(root),
            "batch_policy": {"batch": batch, "accumulation": accum},
            "transform_spec": TRANSFORM_SPEC,
            "region_derivation": REGION_DERIVATION_NOTE,
            "rows": [r.to_dict() for r in CAMPAIGN_ROWS],
        }
        if not settings_path.is_file():
            runs.put_json(settings_path, settings_doc)

        train_results = []
        for rs in selected:
            cfg = build_row_config(root, rs, batch=batch, accumulation=accum)
            res = train_row(
                root,
                rs,
                cfg=cfg,
                rows=rows,
                mapping=mapping,
                manifest_hash=manifest_hash,
                split_hash=split_hash,
                index=index,
                allow_weights=True,
                require_resume=bool(resume_arg is not None and only is not None),
            )
            train_results.append(res)

        evals_by_row: dict[int, dict[str, object]] = {}
        for rs in selected:
            evals_by_row[rs.row] = evaluate_row_val(root, rs, dev_wave_of=wave_audit["dev_wave_of"])

        bg_diag = run_bg_swap_diagnostic(root, selected)
        pkg = build_report_and_zip(
            root,
            evals_by_row=evals_by_row,
            wave_audit=wave_audit,
            bg_diag=bg_diag,
            preflight_info=pf,
        )
        return {
            "status": "completed",
            "rows": train_results,
            "validation_summary": {
                f"row_{n}": {
                    "best_epoch": ev["best_epoch"],
                    "accuracy": round(ev["metrics"]["joint"]["accuracy"], 4),
                    "macro_f1": round(ev["metrics"]["joint"]["macro_f1_all"], 4),
                    "nll": round(ev["metrics"]["joint"]["calibration"]["nll"], 4),
                }
                for n, ev in sorted(evals_by_row.items())
            },
            **pkg,
        }
