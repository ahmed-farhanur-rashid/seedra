#!/usr/bin/env python3
"""SEEDRA-v3 (Swin-Tiny + Supervised Convex Evidence + EMA + Label Smoothing) Study Pipeline.

Clean, reviewer-defensible two-stage workflow keeping all prior results, checkpoints,
outputs/confirmatory/, and Ujjal's external collection completely untouched:

  Stage 1 (--stage dev):
      Matched dev comparison on train (3,535) -> val (757), ZERO test access.
      Compares SEEDRA-v3 (Swin-Tiny) vs matched Swin-Tiny baseline under identical
      label_smoothing=0.05, EMA(0.995), weight_decay=0.05, 30-epoch cosine LR & CAM,
      batch=16x2=32, BF16. Verifies evidence gate activation, val_nll calibration,
      and fixed epoch-30 EMA stability before committing to full-dev refit.

  Stage 2 (--stage refit):
      Matched full-dev training on train+val (4,292 images = 49 burst groups, strictly
      disjoint from all 758 test images) for a fixed 30-epoch cosine + EMA schedule
      (ZERO test peeking). Eliminates the single-wave train confound (c1/c5/c2/c4)
      fairly across SEEDRA-v3 and all 7 matched baselines.

  Stage 3 (--stage eval-internal):
      Explicit opt-in frozen evaluation of completed Stage-2 EMA checkpoints on the
      disjoint 758-image v4 internal test set, with full paired 10,000-draw whole-group
      bootstrap CIs and verified sanitized review ZIP.

Usage:
    python scripts/studies/seedra_v3_swin.py --stage dev --verify-only
    python scripts/studies/seedra_v3_swin.py --stage dev --seeds 42
    python scripts/studies/seedra_v3_swin.py --stage dev --seeds 42,43,44
    python scripts/studies/seedra_v3_swin.py --stage refit --seeds 42
    python scripts/studies/seedra_v3_swin.py --stage eval-internal --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import sys
import tempfile
import time
import zipfile
from collections import Counter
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
import timm
import torch
from filelock import FileLock
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from seedra.config import Config
from seedra.data.augment import AugmentPolicy, make_rgb_loader
from seedra.data.datasets import worker_seed
from seedra.data.split_burst import (
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.revised_seedra import (
    ModelSpec,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    mask_supervision_loss,
    optimizer_for_rgb_model,
    readout_revision_for,
)
from seedra.schema import ATTRS, canonical, confined, file_hash, fingerprint, joint_id, vocabulary
from seedra.training import runs
from seedra.training.campaign import (
    VIEW_CAM_BASE,
    _git_provenance,
    _scrub,
    check_encoder_weights,
    compute_joint_class_weights,
    make_cosine_lr_scheduler,
    verify_review_zip,
)
from seedra.training.dashboard import TrainingDashboard
from seedra.training.engine import initialize

# Reuse exact deterministic test inference & bootstrap helpers from evaluate_internal_test.py
_EIT_SPEC = importlib.util.spec_from_file_location(
    "evaluate_internal_test", Path(__file__).resolve().parent / "evaluate_internal_test.py"
)
assert _EIT_SPEC is not None and _EIT_SPEC.loader is not None
_EIT = importlib.util.module_from_spec(_EIT_SPEC)
sys.modules[_EIT_SPEC.name] = _EIT
_EIT_SPEC.loader.exec_module(_EIT)

_DeterministicEvalDataset = _EIT._DeterministicEvalDataset
score_system = _EIT.score_system
paired_contrast_with_bootstrap = _EIT.paired_contrast_with_bootstrap

STUDY_VERSION = "seedra_v3_swin_ema_ls005_v1"
DEV_MODELS: tuple[str, ...] = ("seedra_swin_v3", "swin_tiny_patch4_window7_224")
REFIT_MODELS: tuple[str, ...] = (
    "seedra_swin_v3",
    "swin_tiny_patch4_window7_224",
    "convnext_tiny",
    "maxvit_tiny_tf_224",
    "tf_efficientnetv2_s",
    "densenet201",
    "deit_small_patch16_224",
    "resnet50",
)

# Shared locked v3 training hyperparameters (applied uniformly to SEEDRA-v3 and ALL baselines!)
V3_SIZE = 224
V3_EPOCHS = 30
V3_CAM_EPOCHS = 30
V3_BATCH = 16
V3_ACCUM = 2  # effective batch = 32
V3_WORKERS = 8
V3_BACKBONE_LR = 3e-5
V3_HEAD_LR = 5e-4
V3_WEIGHT_DECAY = 0.05
V3_WARMUP = 0.10
V3_LABEL_SMOOTHING = 0.05
V3_EMA_DECAY = 0.995
V3_MASK_COEF = 0.1
V3_EVIDENCE_AUX_COEF = 0.35
# Dev-calibrated Stage-2 refit schedule on 4,292 images (20 ep x 135 steps = 2,700 updates)
REFIT_EPOCHS = 20
REFIT_CAM_EPOCHS = 20
REFIT_BACKBONE_LR = 2.5e-5
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42


def _utc() -> str:
    return datetime.now(UTC).isoformat()


class ModelEMA:
    """FP32 exponential moving average of model parameters & buffers with warmup."""

    def __init__(self, model: nn.Module, decay: float = V3_EMA_DECAY) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in msd.items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, object], device: str | torch.device) -> None:
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        self.shadow = {k: v.to(device=device) for k, v in state["shadow"].items()}

    def export_model_state(self, template: nn.Module) -> dict[str, torch.Tensor]:
        msd = template.state_dict()
        return {k: self.shadow[k].to(device="cpu", dtype=msd[k].dtype) for k in msd}


def _stage_schedule(stage: str) -> tuple[int, int, float]:
    if stage == "refit_4292":
        return REFIT_EPOCHS, REFIT_CAM_EPOCHS, REFIT_BACKBONE_LR
    return V3_EPOCHS, V3_CAM_EPOCHS, V3_BACKBONE_LR


def _v3_config(
    root: Path,
    spec: ModelSpec,
    *,
    seed: int,
    stage: str = "dev",
    device: str = "cuda",
    precision: str = "bf16",
) -> Config:
    epochs, _cam_ep, b_lr = _stage_schedule(stage)
    cfg = build_model_config(
        root,
        spec,
        batch=V3_BATCH,
        accumulation=V3_ACCUM,
        epochs=epochs,
        patience=epochs,  # full cosine schedule
        size=V3_SIZE,
        view="cropped",
        seed=seed,
        workers=V3_WORKERS,
        device=device,
        precision=precision,
        lr=V3_HEAD_LR,
        backbone_lr=b_lr,
        pretrained=True,
    )
    dump = cfg.model_dump()
    dump["training"]["weight_decay"] = V3_WEIGHT_DECAY
    dump["training"]["warmup"] = V3_WARMUP
    dump["training"]["label_smoothing"] = V3_LABEL_SMOOTHING
    return Config.model_validate(dump)


def _v3_spec_dict(
    spec: ModelSpec, *, stage: str, seed: int, split_fp: str, index_fp: str
) -> dict[str, object]:
    epochs, cam_epochs, b_lr = _stage_schedule(stage)
    return {
        "study": STUDY_VERSION,
        "stage": stage,
        "model_key": spec.key,
        "encoder_key": spec.encoder_key,
        "head_type": spec.head_type,
        "readout_revision": readout_revision_for(spec),
        "weights_revision": PINS[spec.encoder_key].revision,
        "weights_sha256": PINS[spec.encoder_key].sha256,
        "seed": seed,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "native_index_sha256": index_fp,
        "size": V3_SIZE,
        "epochs": epochs,
        "cam_epochs": cam_epochs,
        "batch": V3_BATCH,
        "accum": V3_ACCUM,
        "backbone_lr": b_lr,
        "head_lr": V3_HEAD_LR,
        "weight_decay": V3_WEIGHT_DECAY,
        "warmup": V3_WARMUP,
        "label_smoothing": V3_LABEL_SMOOTHING,
        "ema_decay": V3_EMA_DECAY,
        "mask_coef": V3_MASK_COEF if spec.mask_loss else 0.0,
        "evidence_aux_coef": V3_EVIDENCE_AUX_COEF if spec.supervised_evidence else 0.0,
        "view_cam_base": dict(VIEW_CAM_BASE),
        "augment": AugmentPolicy().to_dict(),
    }


def _cam_decay_coef(epoch_1based: int, cam_epochs: int = V3_CAM_EPOCHS) -> float:
    if epoch_1based > cam_epochs:
        return 0.0
    progress = (epoch_1based - 1) / max(1, cam_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _per_sample_ce_smooth(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    attrs: list[str] | tuple[str, ...],
    *,
    label_smoothing: float,
) -> torch.Tensor:
    terms = []
    for a in attrs:
        z = outputs[a].float()
        y = targets[a].to(device=z.device, dtype=torch.long)
        terms.append(F.cross_entropy(z, y, reduction="none", label_smoothing=label_smoothing))
    return torch.stack(terms, dim=1).mean(dim=1)


def _eval_state_dict(
    root: Path,
    cfg: Config,
    spec: ModelSpec,
    state_dict: dict[str, torch.Tensor],
    rows: list[dict[str, object]],
    index: dict[str, object],
    *,
    expected_ids: frozenset[str],
    partition_label: str,
) -> dict[str, object]:
    """Deterministic 224 px cropped-RGB evaluation matching evaluate_internal_test.py exactly."""
    model = RgbModel(cfg, spec, allow_weights=False, restore=True).to(cfg.training.device).eval()
    model.load_state_dict(state_dict, strict=True)
    ds = _DeterministicEvalDataset(
        root, cfg, rows, index, expected_ids=expected_ids, partition_label=partition_label
    )

    loader = DataLoader(
        ds,
        batch_size=int(cfg.training.batch),
        shuffle=False,
        num_workers=int(cfg.training.workers),
        multiprocessing_context="spawn" if int(cfg.training.workers) > 0 else None,
        persistent_workers=False,
        pin_memory=(cfg.training.device == "cuda"),
        worker_init_fn=worker_seed,
    )
    records: list[dict[str, object]] = []
    nll_sum = 0.0
    fb_count = 0
    with torch.inference_mode():
        for b in loader:
            x = b["image"].to(cfg.training.device, non_blocking=True)
            c = b["content"].to(cfg.training.device, non_blocking=True)
            with torch.autocast(
                cfg.training.device,
                dtype=torch.bfloat16,
                enabled=(cfg.training.precision == "bf16"),
            ):
                if spec.head_type == "revised_seedra" or spec.mask_loss:
                    out, _ = model(x, c, return_aux=True)
                else:
                    out = model(x, c)
            probs = probabilities(out, cfg.model.attributes)
            joint_p = probs["joint"].clamp_min(1e-12)
            yj = b["joint"].to(device=joint_p.device, dtype=torch.long)
            nll_sum += float((-joint_p.gather(1, yj[:, None]).squeeze(1).log()).sum().item())
            for i in range(len(x)):
                vf = bool(b["view_fallback"][i])
                fb_count += int(vf)
                records.append(
                    {
                        "sample_id": str(b["sample_id"][i]),
                        "truth": int(b["joint"][i]),
                        "prediction": int(probs["prediction"][i]),
                        "probability": probs["joint"][i].tolist(),
                        "actual_view": str(b["actual_view"][i]),
                        "view_fallback": vf,
                        "fallback": str(b["fallback"][i]),
                    }
                )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_arr = np.asarray([r["truth"] for r in records], dtype=int)
    p_arr = np.asarray([r["prediction"] for r in records], dtype=int)
    yt, pt = (y_arr & 1), (p_arr & 1)
    tb = int(np.sum(yt == 1))
    tg = int(np.sum(yt == 0))
    return {
        "samples": len(records),
        "correct": int(np.sum(y_arr == p_arr)),
        "accuracy": float(np.mean(y_arr == p_arr)),
        "macro_f1": float(
            f1_score(y_arr, p_arr, labels=list(range(8)), average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, p_arr)),
        "nll": float(nll_sum / max(1, len(records))),
        "bad_called_good": int(np.sum((yt == 1) & (pt == 0))),
        "true_bad_total": tb,
        "bad_called_good_rate": float(np.sum((yt == 1) & (pt == 0)) / max(1, tb)),
        "good_called_bad": int(np.sum((yt == 0) & (pt == 1))),
        "true_good_total": tg,
        "fallback_count": fb_count,
        "records": records,
    }


def _train_one_v3(
    root: Path,
    spec: ModelSpec,
    *,
    stage: str,
    seed: int,
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]] | None,
    index: dict[str, object],
    split_fp: str,
    index_fp: str,
    models_base: Path,
    results_base: Path,
    queue_idx: int,
    queue_total: int,
) -> dict[str, object]:
    """Train or atomically resume one SEEDRA-v3 / matched-baseline model with EMA & label smoothing."""
    total_epochs, cam_epochs, _b_lr = _stage_schedule(stage)
    cfg = _v3_config(root, spec, seed=seed, stage=stage, device="cuda", precision="bf16")
    ident = _v3_spec_dict(spec, stage=stage, seed=seed, split_fp=split_fp, index_fp=index_fp)
    ident_fp = fingerprint(ident)
    rid = f"{spec.key}-{ident_fp[:12]}"

    mdir = models_base / f"seed_{seed}" / spec.key
    ckpt_dir = mdir / "checkpoints"
    rdir = results_base / f"seed_{seed}" / spec.key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    meta_p = rdir / "metadata.json"
    state_p = rdir / "state.json"
    last_pt = ckpt_dir / "last.pt"
    best_pt = ckpt_dir / "best.pt"
    final_ema_pt = ckpt_dir / "final_ema.pt"

    with runs.lock(rdir):
        if meta_p.is_file():
            saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if saved_meta.get("identity") != ident:
                raise RuntimeError(
                    f"{spec.key} seed {seed}: incompatible resume (frozen spec changed); refusing restart"
                )
            st = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}
            if st.get("status") == "completed":
                target_pt = best_pt if val_rows is not None else final_ema_pt
                arts = json.loads((rdir / "artifacts.json").read_text(encoding="utf-8"))
                key_name = "best" if val_rows is not None else "final_ema"
                if not target_pt.is_file() or file_hash(target_pt) != arts.get(key_name):
                    raise RuntimeError(
                        f"{spec.key} seed {seed}: completed checkpoint digest mismatch"
                    )
                return {
                    "id": saved_meta["id"],
                    "status": "already_completed",
                    "best_epoch": st.get("best_epoch"),
                    "results_dir": str(rdir),
                    "models_dir": str(mdir),
                }
            rid = saved_meta["id"]
            resume = last_pt.is_file()
        else:
            wchk = check_encoder_weights(root, spec.encoder_key, verify_hash=True)
            if not wchk["available"]:
                raise FileNotFoundError(
                    f"missing weights for {spec.encoder_key}: {wchk['fetch_command']}"
                )
            runs.put_json(
                meta_p,
                {
                    "schema": 1,
                    "id": rid,
                    "key": spec.key,
                    "display_name": spec.display_name,
                    "created": _utc(),
                    "fingerprint": ident_fp,
                    "identity": ident,
                },
            )
            runs.state(rdir, "created")
            resume = False

        initialize(cfg)
        model = RgbModel(cfg, spec, allow_weights=(not resume), restore=resume, root=root).to(
            cfg.training.device
        )
        ema = ModelEMA(model, decay=V3_EMA_DECAY)
        opt = optimizer_for_rgb_model(model, cfg)

        batches_per_epoch = math.ceil(len(train_rows) / V3_BATCH)
        steps_per_epoch = math.ceil(batches_per_epoch / V3_ACCUM)
        sched, _, _ = make_cosine_lr_scheduler(opt, cfg, steps_per_epoch)
        joint_w = compute_joint_class_weights(train_rows, cfg.model.attributes).to(
            cfg.training.device
        )
        aug_policy = AugmentPolicy()

        start_epoch = 1
        history: list[dict[str, object]] = []
        best_f1 = -1.0
        best_acc = -1.0
        best_epoch = 0

        if resume:
            ck = torch.load(last_pt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"], strict=True)
            ema.load_state_dict(ck["ema"], device=cfg.training.device)
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            random.setstate(ck["rng"]["python"])
            np.random.set_state(ck["rng"]["numpy"])
            torch.set_rng_state(ck["rng"]["torch"])
            if torch.cuda.is_available() and ck["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            start_epoch = int(ck["epoch"]) + 1
            history = list(ck.get("history", []))
            best_f1 = float(ck.get("best_f1", -1.0))
            best_acc = float(ck.get("best_acc", -1.0))
            best_epoch = int(ck.get("best_epoch", 0))

        train_ids = {str(r["sample_id"]) for r in train_rows}
        val_id_fset = (
            frozenset(str(r["sample_id"]) for r in val_rows) if val_rows is not None else None
        )
        train_eval_total = len(train_rows)

        dash_history: list[dict[str, object]] = [
            {
                "epoch": h["epoch"],
                "train": {
                    "loss": h["train_loss"],
                    "accuracy": h["train_acc"],
                    "cls_loss": h["train_cls_loss"],
                    "mask_loss": h["train_mask_loss"],
                    "cam_loss": h["train_cam_loss"],
                },
                "val": {
                    "loss": h.get("val_ema_nll", h["train_loss"]),
                    "nll": h.get("val_ema_nll", h["train_loss"]),
                    "accuracy": h.get("val_ema_acc", h["train_acc"]),
                    "macro_f1": h.get("val_ema_f1", h["train_acc"]),
                },
                "seconds": h.get("seconds", 0.0),
            }
            for h in history
        ]
        progress = TrainingDashboard(
            cfg,
            rid,
            context={"key": spec.key, "order": spec.order},
            root=root,
            model_spec=spec,
            queue_index=queue_idx,
            queue_total=queue_total,
            epochs_done=len(history),
            history=dash_history,
        )
        try:
            for ep in range(start_epoch, total_epochs + 1):
                t0 = time.perf_counter()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                model.train()
                cam_decay = _cam_decay_coef(ep, cam_epochs)
                loader = make_rgb_loader(
                    root,
                    cfg,
                    train_rows,
                    "train",
                    policy=aug_policy,
                    epoch_index=ep - 1,
                    index=index,
                    allowed_ids=train_ids,
                )
                opt.zero_grad(set_to_none=True)

                tr_loss_s = tr_cls_s = tr_ev_s = tr_mask_s = tr_cam_s = 0.0
                tr_corr = tr_n = 0
                pending_n = 0
                accum_micros = 0
                opt_steps = 0
                progress.epoch_start(ep)

                for b_idx, b in enumerate(loader, 1):
                    x = b["image"].to(cfg.training.device, non_blocking=True)
                    c = b["content"].to(cfg.training.device, non_blocking=True)
                    bsz = len(x)
                    cam_w = (
                        torch.tensor(
                            [VIEW_CAM_BASE.get(str(v), 0.0) * cam_decay for v in b["actual_view"]],
                            device=cfg.training.device,
                            dtype=torch.float32,
                        )
                        if cam_decay > 0.0
                        else None
                    )
                    need_cam = cam_w is not None and bool((cam_w > 0.0).any().item())
                    need_aux = bool(
                        spec.head_type == "revised_seedra" or spec.mask_loss or need_cam
                    )
                    use_math = bool(spec.needs_math_sdpa_for_cam and need_cam)

                    with torch.autocast(
                        cfg.training.device,
                        dtype=torch.bfloat16,
                        enabled=(cfg.training.precision == "bf16"),
                    ):
                        if need_aux:
                            out, aux = model(x, c, return_aux=True, use_math_sdpa=use_math)
                        else:
                            out = model(x, c)
                            aux = None

                    per_s_cls = _per_sample_ce_smooth(
                        out,
                        b["attributes"],
                        cfg.model.attributes,
                        label_smoothing=V3_LABEL_SMOOTHING,
                    )
                    w_s = joint_w[b["joint"].to(device=cfg.training.device, dtype=torch.long)]
                    cls_loss = (per_s_cls * w_s).mean()

                    ev_loss = cls_loss.new_zeros(())
                    if (
                        spec.supervised_evidence
                        and aux is not None
                        and aux.get("correction_logits")
                    ):
                        ev_logits = {a: aux["correction_logits"][a] for a in cfg.model.attributes}
                        per_s_ev = _per_sample_ce_smooth(
                            ev_logits,
                            b["attributes"],
                            cfg.model.attributes,
                            label_smoothing=V3_LABEL_SMOOTHING,
                        )
                        ev_loss = (per_s_ev * w_s).mean()

                    mask_loss = cls_loss.new_zeros(())
                    if spec.mask_loss and aux is not None and aux.get("mask_logits") is not None:
                        mask_loss, _ = mask_supervision_loss(
                            aux["mask_logits"], b["support"], c, b["mask_valid"]
                        )

                    cam_loss = cls_loss.new_zeros(())
                    if need_cam and aux is not None and cam_w is not None:
                        cam_per, _, _ = gradcam_bg_penalty_per_sample(
                            out,
                            aux["feats"],
                            b["attributes"],
                            c,
                            b["support"],
                            b["mask_valid"],
                            cfg.model.attributes,
                            cam_layout=aux.get("cam_layout"),
                            active_mask=(cam_w > 0.0),
                            create_graph=True,
                            use_math_sdpa=use_math,
                        )
                        cam_loss = (cam_per * cam_w).mean()

                    total_loss = (
                        cls_loss
                        + (V3_EVIDENCE_AUX_COEF * ev_loss if spec.supervised_evidence else 0.0)
                        + (V3_MASK_COEF * mask_loss if spec.mask_loss else 0.0)
                        + cam_loss
                    )

                    # Exact sample-weighted accumulation across possibly incomplete final macro-batch
                    is_last = b_idx == batches_per_epoch
                    if is_last and (pending_n + bsz) < (V3_BATCH * V3_ACCUM):
                        # Scale by exact microbatch share of this macro-batch on final step
                        rem = len(train_rows) - (b_idx - 1 - accum_micros) * V3_BATCH
                        scale = float(bsz / max(1, rem))
                    else:
                        scale = float(bsz / (V3_BATCH * V3_ACCUM))
                    (total_loss * scale).backward()
                    pending_n += bsz
                    accum_micros += 1

                    if accum_micros == V3_ACCUM or is_last:
                        nn.utils.clip_grad_norm_(model.parameters(), float(cfg.training.clip))
                        opt.step()
                        sched.step()
                        ema.update(model)
                        opt.zero_grad(set_to_none=True)
                        pending_n = 0
                        accum_micros = 0
                        opt_steps += 1

                    with torch.no_grad():
                        pr = probabilities(out, cfg.model.attributes)
                        yj = b["joint"].to(device=cfg.training.device, dtype=torch.long)
                        tr_corr += int((pr["prediction"] == yj).sum().item())
                        tr_n += bsz
                        tr_loss_s += float(total_loss.item()) * bsz
                        tr_cls_s += float(cls_loss.item()) * bsz
                        tr_ev_s += float(ev_loss.item()) * bsz
                        tr_mask_s += float(mask_loss.item()) * bsz
                        tr_cam_s += float(cam_loss.item()) * bsz
                    progress.set_components(
                        tr_cls_s / tr_n, tr_mask_s / tr_n, tr_cam_s / tr_n, tr_loss_s / tr_n
                    )
                    progress.batch(
                        "train",
                        b_idx,
                        batches_per_epoch,
                        tr_n,
                        tr_loss_s,
                        tr_corr,
                        opt_steps,
                        optimizer=opt,
                    )

                assert tr_n == train_eval_total
                peak_vram = (
                    float(torch.cuda.max_memory_allocated() / 2**30)
                    if torch.cuda.is_available()
                    else 0.0
                )
                gates = (
                    model.readout.effective_residual_gates() if model.readout is not None else {}
                )
                ep_rec: dict[str, object] = {
                    "epoch": ep,
                    "train_loss": round(tr_loss_s / tr_n, 6),
                    "train_cls_loss": round(tr_cls_s / tr_n, 6),
                    "train_ev_loss": round(tr_ev_s / tr_n, 6),
                    "train_mask_loss": round(tr_mask_s / tr_n, 6),
                    "train_cam_loss": round(tr_cam_s / tr_n, 6),
                    "train_acc": round(tr_corr / tr_n, 6),
                    "lr_backbone": float(opt.param_groups[0]["lr"]),
                    "lr_head": float(opt.param_groups[-1]["lr"]),
                    "cam_decay": round(cam_decay, 6),
                    "gates": gates,
                    "peak_vram_gib": round(peak_vram, 3),
                }

                ema_sd = ema.export_model_state(model)
                if val_rows is not None and val_id_fset is not None:
                    progress.phase("val")
                    ev_ema = _eval_state_dict(
                        root,
                        cfg,
                        spec,
                        ema_sd,
                        val_rows,
                        index,
                        expected_ids=val_id_fset,
                        partition_label="val_ema",
                    )
                    ep_rec.update(
                        val_ema_acc=round(ev_ema["accuracy"], 6),
                        val_ema_f1=round(ev_ema["macro_f1"], 6),
                        val_ema_nll=round(ev_ema["nll"], 6),
                        val_ema_fg=int(ev_ema["bad_called_good"]),
                        val_ema_fb=int(ev_ema["good_called_bad"]),
                    )
                    improved = (ev_ema["macro_f1"] > best_f1 + 1e-12) or (
                        abs(ev_ema["macro_f1"] - best_f1) <= 1e-12 and ev_ema["accuracy"] > best_acc
                    )
                    if improved:
                        best_f1 = float(ev_ema["macro_f1"])
                        best_acc = float(ev_ema["accuracy"])
                        best_epoch = ep
                        with runs.atomic(best_pt) as tmp:
                            torch.save({"epoch": ep, "model": ema_sd, "ema": True}, tmp)
                        runs.put_json(
                            rdir / "val_best_ema.json",
                            {
                                "epoch": ep,
                                "model_key": spec.key,
                                "seed": seed,
                                "split_fingerprint": SPLIT_FINGERPRINT,
                                "vocabulary": vocabulary(),
                                **{k: v for k, v in ev_ema.items()},
                            },
                        )
                    if ep == total_epochs:
                        runs.put_json(
                            rdir / "val_final_ep30_ema.json",
                            {
                                "epoch": ep,
                                "model_key": spec.key,
                                "seed": seed,
                                "split_fingerprint": SPLIT_FINGERPRINT,
                                "vocabulary": vocabulary(),
                                **{k: v for k, v in ev_ema.items()},
                            },
                        )

                ep_rec["seconds"] = round(time.perf_counter() - t0, 2)
                history.append(ep_rec)

                # Atomic epoch-boundary checkpoint commit
                rng_snap = {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                }
                with runs.atomic(last_pt) as tmp:
                    torch.save(
                        {
                            "epoch": ep,
                            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "ema": ema.state_dict(),
                            "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(),
                            "rng": rng_snap,
                            "history": history,
                            "best_f1": best_f1,
                            "best_acc": best_acc,
                            "best_epoch": best_epoch,
                        },
                        tmp,
                    )
                runs.put_json(rdir / "history.json", {"epochs": history})
                runs.state(
                    rdir,
                    "running",
                    epoch=ep,
                    best_epoch=best_epoch if val_rows is not None else ep,
                )
                dash_history.append(
                    {
                        "epoch": ep,
                        "train": {
                            "loss": ep_rec["train_loss"],
                            "accuracy": ep_rec["train_acc"],
                            "cls_loss": ep_rec["train_cls_loss"],
                            "mask_loss": ep_rec["train_mask_loss"],
                            "cam_loss": ep_rec["train_cam_loss"],
                        },
                        "val": {
                            "loss": ep_rec.get("val_ema_nll", ep_rec["train_loss"]),
                            "nll": ep_rec.get("val_ema_nll", ep_rec["train_loss"]),
                            "accuracy": ep_rec.get("val_ema_acc", ep_rec["train_acc"]),
                            "macro_f1": ep_rec.get("val_ema_f1", ep_rec["train_acc"]),
                        },
                        "seconds": ep_rec["seconds"],
                    }
                )
                progress.epoch_end(dash_history, best_epoch if val_rows is not None else ep)
                if not progress.enabled:
                    val_str = (
                        f" | val_ema acc={ep_rec['val_ema_acc'] * 100:.2f}% f1={ep_rec['val_ema_f1']:.4f} nll={ep_rec['val_ema_nll']:.4f} fg={ep_rec['val_ema_fg']}"
                        if "val_ema_acc" in ep_rec
                        else ""
                    )
                    print(
                        f"[{spec.key} s{seed} ep {ep:02d}/{total_epochs}] "
                        f"tr_acc={ep_rec['train_acc'] * 100:.1f}% tr_loss={ep_rec['train_loss']:.4f}"
                        f"{val_str} ({ep_rec['seconds']:.1f}s)",
                        file=sys.stderr,
                    )

            # Final epoch EMA checkpoint export
            final_ema_sd = ema.export_model_state(model)
            with runs.atomic(final_ema_pt) as tmp:
                torch.save({"epoch": total_epochs, "model": final_ema_sd, "ema": True}, tmp)
            arts = {"final_ema": file_hash(final_ema_pt)}
            if best_pt.is_file():
                arts["best"] = file_hash(best_pt)
            runs.put_json(rdir / "artifacts.json", arts)
            runs.state(
                rdir,
                "completed",
                epoch=total_epochs,
                best_epoch=best_epoch if val_rows is not None else total_epochs,
            )
            return {
                "id": rid,
                "status": "completed",
                "best_epoch": best_epoch if val_rows is not None else total_epochs,
                "best_val_macro_f1": best_f1 if val_rows is not None else None,
                "best_val_acc": best_acc if val_rows is not None else None,
                "artifacts": arts,
                "results_dir": str(rdir),
                "models_dir": str(mdir),
            }
        finally:
            progress.close()
            del model, ema, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_preflight_verification(root: Path) -> dict[str, object]:
    """Verify Swin-Tiny SEEDRA-v3 adapter parity, live NHWC Grad-CAM, aux evidence grads, EMA, and speed."""
    spec_v3 = get_model_spec("seedra_swin_v3", include_controls=True)
    spec_base = get_model_spec("swin_tiny_patch4_window7_224")

    # 1. Verify all 7 encoder weights are cached & valid
    wchecks = {
        k: check_encoder_weights(
            root, get_model_spec(k, include_controls=True).encoder_key, verify_hash=True
        )
        for k in REFIT_MODELS
    }
    if not all(v["available"] for v in wchecks.values()):
        missing = [k for k, v in wchecks.items() if not v["available"]]
        raise RuntimeError(f"missing pinned weights for: {missing}")

    # 2. Verify native Swin-Tiny pooling parity vs official timm
    st_path = confined(
        root,
        "outputs/pretrained/"
        + ALL_ENCODERS["swin_tiny_patch4_window7_224"].weights
        + "/model.safetensors",
    )
    cfg_cpu = _v3_config(root, spec_v3, seed=42, device="cpu", precision="fp32")
    initialize(cfg_cpu)
    m_cpu = RgbModel(cfg_cpu, spec_v3, allow_weights=True, root=root).eval()
    official = timm.create_model(
        ALL_ENCODERS["swin_tiny_patch4_window7_224"].weights,
        pretrained=True,
        num_classes=0,
        img_size=224,
        pretrained_cfg_overlay={"file": str(st_path), "hf_hub_id": None, "url": None},
    ).eval()
    torch.manual_seed(20270101)
    x_cpu = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        fin, stg = m_cpu.encoder.forward_intermediates(x_cpu)
        nat = m_cpu.encoder.forward_head(fin, pre_logits=True)
        nat_off = official(x_cpu)
    native_pool_diff = float((nat - nat_off).abs().max().item())
    assert native_pool_diff == 0.0, f"Swin-Tiny native pool diff={native_pool_diff}"
    stage_shapes = [list(s.shape) for s in stg]
    assert stage_shapes == [[2, 96, 56, 56], [2, 192, 28, 28], [2, 384, 14, 14], [2, 768, 7, 7]]
    n_params_v3 = sum(p.numel() for p in m_cpu.parameters())
    del m_cpu, official

    # 3. Verify live CUDA BF16 forward + classification + aux evidence + mask + NHWC CAM + EMA + restore + speed
    rows, mapping, _, _, index, _, split_fp, _ = load_split_burst(root)
    assert split_fp == SPLIT_FINGERPRINT
    train_ids = {s for s, p in mapping.items() if p == "train"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    joint_w = compute_joint_class_weights(train_rows, ATTRS).cuda()

    cfg_gpu = _v3_config(root, spec_v3, seed=42, device="cuda", precision="bf16")
    cfg_gpu_w0 = Config.model_validate(
        {**cfg_gpu.model_dump(), "training": {**cfg_gpu.training.model_dump(), "workers": 0}}
    )
    loader = make_rgb_loader(
        root,
        cfg_gpu_w0,
        train_rows,
        "train",
        policy=AugmentPolicy(),
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    batch = next(iter(loader))

    initialize(cfg_gpu)
    model = RgbModel(cfg_gpu, spec_v3, allow_weights=True, root=root).cuda().train()
    ema = ModelEMA(model, decay=V3_EMA_DECAY)
    opt = optimizer_for_rgb_model(model, cfg_gpu)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    x = batch["image"].cuda()
    c = batch["content"].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, aux = model(x, c, return_aux=True, use_math_sdpa=True)

    assert aux["cam_layout"]["format"] == "NHWC"
    assert tuple(aux["feats"].shape) == (V3_BATCH, 7, 7, 768)

    w_s = joint_w[batch["joint"].cuda().long()]
    cls_loss = (
        _per_sample_ce_smooth(out, batch["attributes"], ATTRS, label_smoothing=V3_LABEL_SMOOTHING)
        * w_s
    ).mean()
    ev_logits = {a: aux["correction_logits"][a] for a in ATTRS}
    ev_loss = (
        _per_sample_ce_smooth(
            ev_logits, batch["attributes"], ATTRS, label_smoothing=V3_LABEL_SMOOTHING
        )
        * w_s
    ).mean()
    mask_loss, mask_st = mask_supervision_loss(
        aux["mask_logits"], batch["support"], c, batch["mask_valid"]
    )
    cam_w = torch.tensor(
        [VIEW_CAM_BASE.get(str(v), 0.0) for v in batch["actual_view"]],
        device="cuda",
        dtype=torch.float32,
    )
    cam_per, _, cam_tel = gradcam_bg_penalty_per_sample(
        out,
        aux["feats"],
        batch["attributes"],
        c,
        batch["support"],
        batch["mask_valid"],
        ATTRS,
        cam_layout=aux["cam_layout"],
        active_mask=(cam_w > 0.0),
        create_graph=True,
        use_math_sdpa=True,
    )
    cam_loss = (cam_per * cam_w).mean()
    total = cls_loss + V3_EVIDENCE_AUX_COEF * ev_loss + V3_MASK_COEF * mask_loss + cam_loss
    assert torch.isfinite(total).item()

    opt.zero_grad(set_to_none=True)
    total.backward()

    def _gn(mod: nn.Module, pred) -> float:
        ns = [
            float(p.grad.detach().float().norm().item())
            for n, p in mod.named_parameters()
            if pred(n) and p.grad is not None
        ]
        return float(np.sqrt(sum(v * v for v in ns))) if ns else 0.0

    g_enc = _gn(model, lambda n: n.startswith("encoder."))
    g_base = _gn(model, lambda n: "base_heads" in n)
    g_read = _gn(
        model, lambda n: n.startswith("readout.") and "base_heads" not in n and "mask_head" not in n
    )
    g_mask = _gn(model, lambda n: "mask_head" in n)
    g_gate = _gn(model, lambda n: "residual_gate_logits" in n)
    assert min(g_enc, g_base, g_read, g_mask, g_gate) > 0.0
    assert all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )

    opt.step()
    ema.update(model)
    step_sec = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated() / 2**30)

    # EMA export + reload parity check
    ema_sd = ema.export_model_state(model)
    with tempfile.TemporaryDirectory() as td:
        p_ck = Path(td) / "ema.pt"
        torch.save({"model": ema_sd}, p_ck)
        m2 = RgbModel(cfg_gpu, spec_v3, allow_weights=False, restore=True).cuda().eval()
        m2.load_state_dict(
            torch.load(p_ck, map_location="cpu", weights_only=True)["model"], strict=True
        )
        m3 = RgbModel(cfg_gpu, spec_v3, allow_weights=False, restore=True).cuda().eval()
        m3.load_state_dict(ema_sd, strict=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o2 = m2(x, c)
            o3 = m3(x, c)
        reload_diff = max(float((o2[a].float() - o3[a].float()).abs().max().item()) for a in ATTRS)
    assert reload_diff == 0.0

    # Also verify plain Swin-Tiny baseline parameter count
    cfg_b = _v3_config(root, spec_base, seed=42, device="cpu", precision="fp32")
    mb = RgbModel(cfg_b, spec_base, allow_weights=True, root=root)
    n_params_base = sum(p.numel() for p in mb.parameters())
    del model, m2, m3, mb, opt, ema
    torch.cuda.empty_cache()

    return {
        "ready": True,
        "all_8_encoder_weights_verified": True,
        "swin_native_pool_diff_vs_official_timm": native_pool_diff,
        "stage_shapes": stage_shapes,
        "params": {"seedra_swin_v3": n_params_v3, "swin_tiny_baseline": n_params_base},
        "scratch_cuda_bf16": {
            "batch_size": V3_BATCH,
            "accum": V3_ACCUM,
            "cls_loss": round(float(cls_loss.item()), 6),
            "ev_aux_loss": round(float(ev_loss.item()), 6),
            "mask_loss": round(float(mask_loss.item()), 6),
            "mask_eligible": int(mask_st["eligible"]),
            "cam_loss": round(float(cam_loss.item()), 6),
            "cam_eligible": int(cam_tel["eligible"]),
            "grad_norms": {
                "encoder": round(g_enc, 4),
                "base_heads": round(g_base, 4),
                "evidence_readout": round(g_read, 4),
                "mask_head": round(g_mask, 4),
                "residual_gates": round(g_gate, 4),
            },
            "ema_reload_max_diff": reload_diff,
            "peak_vram_gib": round(peak_vram, 3),
            "first_batch_sec": round(step_sec, 3),
        },
        "dev_stage_plan": {
            "models": list(DEV_MODELS),
            "train_samples": TARGET_TRAIN,
            "val_samples": TARGET_VAL,
            "test_accessed": False,
        },
        "refit_stage_plan": {
            "models": list(REFIT_MODELS),
            "train_plus_val_samples": TARGET_TRAIN + TARGET_VAL,
            "train_plus_val_groups": 49,
            "disjoint_test_samples": TARGET_TEST,
            "test_accessed_during_training": False,
        },
    }


def _summarize_dev(
    root: Path, results_root: Path, seeds: list[int], val_ids: list[str], groups: dict[str, str]
) -> dict[str, object]:
    """Summarize Stage 1 dev comparison (SEEDRA-v3 Swin-Tiny vs matched Swin-Tiny baseline)."""
    summary: dict[str, object] = {
        "stage": "dev",
        "seeds": seeds,
        "models": {},
        "paired_vs_swin": {},
    }
    by_model_seed_best: dict[tuple[str, int], dict[str, object]] = {}
    by_model_seed_ep30: dict[tuple[str, int], dict[str, object]] = {}

    for mk in DEV_MODELS:
        rows_m = []
        for sd in seeds:
            rdir = results_root / f"seed_{sd}" / mk
            vb = json.loads((rdir / "val_best_ema.json").read_text(encoding="utf-8"))
            vf = json.loads((rdir / "val_final_ep30_ema.json").read_text(encoding="utf-8"))
            hist = json.loads((rdir / "history.json").read_text(encoding="utf-8"))["epochs"]
            b_hist = next(h for h in hist if int(h["epoch"]) == int(vb["epoch"]))
            by_model_seed_best[(mk, sd)] = vb
            by_model_seed_ep30[(mk, sd)] = vf
            rows_m.append(
                {
                    "seed": sd,
                    "best_epoch": int(vb["epoch"]),
                    "best_acc": float(vb["accuracy"]),
                    "best_correct": int(vb["correct"]),
                    "best_f1": float(vb["macro_f1"]),
                    "best_nll": float(vb["nll"]),
                    "best_fg": int(vb["bad_called_good"]),
                    "best_fb": int(vb["good_called_bad"]),
                    "ep30_acc": float(vf["accuracy"]),
                    "ep30_correct": int(vf["correct"]),
                    "ep30_f1": float(vf["macro_f1"]),
                    "ep30_nll": float(vf["nll"]),
                    "ep30_fg": int(vf["bad_called_good"]),
                    "gates_at_best": b_hist.get("gates", {}),
                }
            )
        summary["models"][mk] = {
            "per_seed": rows_m,
            "mean_best_acc": float(np.mean([r["best_acc"] for r in rows_m])),
            "mean_best_f1": float(np.mean([r["best_f1"] for r in rows_m])),
            "mean_best_nll": float(np.mean([r["best_nll"] for r in rows_m])),
            "mean_best_fg": float(np.mean([r["best_fg"] for r in rows_m])),
            "mean_ep30_acc": float(np.mean([r["ep30_acc"] for r in rows_m])),
            "mean_ep30_f1": float(np.mean([r["ep30_f1"] for r in rows_m])),
            "mean_ep30_nll": float(np.mean([r["ep30_nll"] for r in rows_m])),
            "mean_ep30_fg": float(np.mean([r["ep30_fg"] for r in rows_m])),
        }

    # Write REPORT.md & summary.json
    lines = [
        "# SEEDRA-v3 (Swin-Tiny) — Stage 1 Development Validation Comparison (`n = 757`)",
        "",
        "| Model | Seed | Best Ep | Best EMA Acc (/757) | Best F1 | Best NLL | Best Bad→Good | Ep30 EMA Acc (/757) | Ep30 F1 | Ep30 NLL | Gates (lic/crop/qual) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mk in DEV_MODELS:
        for r in summary["models"][mk]["per_seed"]:
            g = r["gates_at_best"]
            g_str = (
                f"{g['license_status']:.3f}/{g['crop_type']:.3f}/{g['quality']:.3f}" if g else "—"
            )
            lines.append(
                f"| `{mk}` | {r['seed']} | {r['best_epoch']} | "
                f"{r['best_acc'] * 100:.2f}% ({r['best_correct']}) | {r['best_f1']:.4f} | {r['best_nll']:.4f} | "
                f"{r['best_fg']}/250 | {r['ep30_acc'] * 100:.2f}% ({r['ep30_correct']}) | "
                f"{r['ep30_f1']:.4f} | {r['ep30_nll']:.4f} | {g_str} |"
            )
    runs.put_json(results_root / "summary.json", summary)
    with runs.atomic(results_root / "REPORT.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _eval_refit_internal_test(
    root: Path,
    *,
    models_root: Path,
    results_root: Path,
    out_zip: Path,
    model_keys: list[str],
    seeds: list[int],
    rows: list[dict[str, object]],
    mapping: dict[str, str],
    groups: dict[str, str],
    index: dict[str, object],
    split_fp: str,
) -> dict[str, object]:
    """Stage 3: Frozen single-pass evaluation of 4,292-refit EMA checkpoints on disjoint test (n=758)."""
    test_ids = sorted(s for s, p in mapping.items() if p == "test")
    test_id_set = set(test_ids)
    test_id_fset = frozenset(test_ids)
    all_raw_ids = set(mapping.keys())
    test_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in test_id_set), key=lambda r: str(r["sample_id"])
    )
    test_truth = {str(r["sample_id"]): joint_id([r[a] for a in ATTRS], ATTRS) for r in test_rows}

    # Consistent anonymous IDs & groups
    salt = fingerprint([STUDY_VERSION, split_fp, HOLDOUT_SHA256])[:16]
    unique_tg = sorted(
        {groups[s] for s in test_ids},
        key=lambda g: (
            Counter(test_truth[s] for s in test_ids if groups[s] == g).most_common(1)[0][0],
            -sum(1 for s in test_ids if groups[s] == g),
            fingerprint([salt, "group", g]),
        ),
    )
    anon_g_of = {g: f"tg_{i:02d}" for i, g in enumerate(unique_tg, 1)}
    anon_g_by_id = {s: anon_g_of[groups[s]] for s in test_ids}
    anon_id_by_sid = {s: fingerprint([salt, "sample", s])[:16] for s in test_ids}

    eval_dir = results_root / "internal_test_eval"
    pred_dir = eval_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    probs_by_ms: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    scores_by_ms: dict[tuple[str, int], dict[str, object]] = {}
    unrouted = dict.fromkeys(test_ids, False)

    for mk in model_keys:
        spec = get_model_spec(mk, include_controls=True)
        for sd in seeds:
            ckpt_p = models_root / f"seed_{sd}" / mk / "checkpoints/final_ema.pt"
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"missing refit EMA checkpoint: {ckpt_p}")
            pred_p = pred_dir / f"{mk}_s{sd}_test_preds.json"
            ckpt_sha = file_hash(ckpt_p)
            if pred_p.is_file():
                doc = json.loads(pred_p.read_text(encoding="utf-8"))
                if doc.get("ckpt_sha256") != ckpt_sha:
                    raise RuntimeError(f"stale cached test prediction in {pred_p}")
            else:
                cfg = _v3_config(
                    root, spec, seed=sd, stage="refit_4292", device="cuda", precision="bf16"
                )
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                ev = _eval_state_dict(
                    root,
                    cfg,
                    spec,
                    ck["model"],
                    test_rows,
                    index,
                    expected_ids=test_id_fset,
                    partition_label="v4_internal_test_refit4292",
                )
                doc = {
                    "model_key": mk,
                    "seed": sd,
                    "ckpt_sha256": ckpt_sha,
                    "split_fingerprint": split_fp,
                    **ev,
                }
                runs.put_json(pred_p, doc)
            pm = {
                str(r["sample_id"]): np.asarray(r["probability"], dtype=np.float64)
                for r in doc["records"]
            }
            preds = {s: int(np.argmax(pm[s])) for s in test_ids}
            probs_by_ms[(mk, sd)] = pm
            scores_by_ms[(mk, sd)] = score_system(
                preds, test_truth, test_ids, routed_by_id=unrouted
            )

    # Aggregate single-seed mean ± SD + 3-seed ensemble (when >= 2 seeds available)
    ddof = 1 if len(seeds) >= 2 else 0
    dk_ids = [s for s in test_ids if test_truth[s] in (1, 5)]
    model_summaries: dict[str, dict[str, object]] = {}
    ens_preds_by_model: dict[str, dict[str, int]] = {}
    for mk in model_keys:
        per_s = {f"seed_{sd}": scores_by_ms[(mk, sd)] for sd in seeds}
        accs_s = [scores_by_ms[(mk, sd)]["accuracy"] for sd in seeds]
        f1s_s = [scores_by_ms[(mk, sd)]["macro_f1"] for sd in seeds]
        fgs_s = [scores_by_ms[(mk, sd)]["bad_called_good"] for sd in seeds]
        fgrs_s = [scores_by_ms[(mk, sd)]["bad_called_good_rate"] for sd in seeds]
        fbs_s = [scores_by_ms[(mk, sd)]["good_called_bad"] for sd in seeds]
        ens_probs = {
            s: np.mean([probs_by_ms[(mk, sd)][s] for sd in seeds], axis=0) for s in test_ids
        }
        ens_preds = {s: int(np.argmax(ens_probs[s])) for s in test_ids}
        ens_preds_by_model[mk] = ens_preds
        ens_sc = score_system(ens_preds, test_truth, test_ids, routed_by_id=unrouted)
        ens_dk_good = sum(1 for s in dk_ids if (ens_preds[s] & 1) == 0)
        model_summaries[mk] = {
            "per_seed": per_s,
            "mean_accuracy": float(np.mean(accs_s)),
            "sd_accuracy": float(np.std(accs_s, ddof=ddof)),
            "mean_macro_f1": float(np.mean(f1s_s)),
            "sd_macro_f1": float(np.std(f1s_s, ddof=ddof)),
            "mean_bad_called_good": float(np.mean(fgs_s)),
            "sd_bad_called_good": float(np.std(fgs_s, ddof=ddof)),
            "mean_bad_called_good_rate": float(np.mean(fgrs_s)),
            "mean_good_called_bad": float(np.mean(fbs_s)),
            "ensemble": ens_sc,
            "ensemble_defective_kumra_accepted_good": ens_dk_good,
        }

    # Paired SEEDRA-v3 minus each baseline (on ensemble / seed-42 predictions)
    contrasts = {}
    if "seedra_swin_v3" in ens_preds_by_model:
        for mk in model_keys:
            if mk == "seedra_swin_v3":
                continue
            contrasts[f"seedra_swin_v3_minus_{mk}"] = paired_contrast_with_bootstrap(
                ens_preds_by_model[mk],
                ens_preds_by_model["seedra_swin_v3"],
                unrouted,
                test_truth,
                anon_g_by_id,
                test_ids,
                reps=BOOTSTRAP_REPS,
                seed=BOOTSTRAP_SEED,
            )

    summary_doc = {
        "schema": 1,
        "study": STUDY_VERSION,
        "stage": "eval_internal_refit_4292",
        "generated_utc": _utc(),
        "disclosure": (
            f"Matched full-development refit (4,292 train+val images = 49 burst groups, fixed "
            f"{REFIT_EPOCHS}-epoch cosine + EMA + label_smoothing=0.05, zero test peeking during "
            f"fitting), evaluated on the disjoint 758-image v4 internal grouped test (27 burst "
            f"groups; 61 historical preprocessing refs). Prior v2 internal test inspection is "
            f"disclosed; Ujjal's external collection remains completely sealed."
        ),
        "seeds": seeds,
        "models": model_summaries,
        "paired_contrasts": contrasts,
    }
    runs.put_json(eval_dir / "summary.json", summary_doc)

    # Write publication-ready summary.csv
    scsv = io.StringIO()
    sflds = [
        "model",
        "mean_acc",
        "sd_acc",
        "mean_f1",
        "sd_f1",
        "mean_bad_called_good",
        "ens_correct",
        "ens_acc",
        "ens_f1",
        "ens_bad_called_good",
        "ens_good_called_bad",
        "ens_def_kumra_good",
    ]
    sw = csv.DictWriter(scsv, fieldnames=sflds)
    sw.writeheader()
    for mk in model_keys:
        ms = model_summaries[mk]
        es = ms["ensemble"]
        sw.writerow(
            {
                "model": mk,
                "mean_acc": ms["mean_accuracy"],
                "sd_acc": ms["sd_accuracy"],
                "mean_f1": ms["mean_macro_f1"],
                "sd_f1": ms["sd_macro_f1"],
                "mean_bad_called_good": ms["mean_bad_called_good"],
                "ens_correct": es["correct"],
                "ens_acc": es["accuracy"],
                "ens_f1": es["macro_f1"],
                "ens_bad_called_good": es["bad_called_good"],
                "ens_good_called_bad": es["good_called_bad"],
                "ens_def_kumra_good": ms["ensemble_defective_kumra_accepted_good"],
            }
        )
    with runs.atomic(eval_dir / "summary.csv") as tmp:
        tmp.write_text(scsv.getvalue(), encoding="utf-8")

    lines = [
        "# SEEDRA-v3 — Matched Full-Dev (4,292) Internal Test Comparison (`n = 758`)",
        "",
        f"> **Disclosure:** All models trained identically on the `4,292` development images (`49` burst groups) for fixed `{REFIT_EPOCHS}` epochs (`backbone_lr={REFIT_BACKBONE_LR:.1e}`, `label_smoothing=0.05`, `EMA=0.995`, zero test peeking). Evaluated on the disjoint `758`-image v4 internal test (`27` burst groups). Seeds: `{seeds}`. Ujjal's external collection remains sealed.",
        "",
        "| Model | Mean ± SD Single-Seed Acc | Mean ± SD F1 | Ens Correct / 758 (Acc) | Ens Macro-F1 | Bad→Good / 269 | Good→Bad / 489 | Def Kumra→Good / 75 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in model_keys:
        ms = model_summaries[mk]
        es = ms["ensemble"]
        lines.append(
            f"| `{mk}` | {ms['mean_accuracy'] * 100:.2f}% ± {ms['sd_accuracy'] * 100:.2f}% | "
            f"{ms['mean_macro_f1']:.4f} ± {ms['sd_macro_f1']:.4f} | "
            f"**{es['correct']}/758 ({es['accuracy'] * 100:.2f}%)** | **{es['macro_f1']:.4f}** | "
            f"{es['bad_called_good']}/269 ({es['bad_called_good_rate'] * 100:.2f}%) | "
            f"{es['good_called_bad']}/489 ({es['good_called_bad_rate'] * 100:.2f}%) | "
            f"{ms['ensemble_defective_kumra_accepted_good']}/75 |"
        )
    if contrasts:
        lines.extend(
            [
                "",
                "## Paired `SEEDRA-v3 − Baseline` (10,000 Common Whole-Group Draws, Seed 42; Class 7 = 1 Group)",
                "| Contrast | Net (Corr / Lost) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T |",
                "|---|---:|---|---|---|---:|",
            ]
        )
        for ck_name, c in contrasts.items():
            b = c["bootstrap"]
            lines.append(
                f"| `{ck_name}` | {c['net_correct']:+d} (+{c['corrected']} / −{c['lost']}) | "
                f"`{b['accuracy_delta_observed'] * 100:+.2f} pp` (`[{b['accuracy_delta_ci95'][0] * 100:+.2f}, {b['accuracy_delta_ci95'][1] * 100:+.2f}]`) | "
                f"`{b['macro_f1_delta_observed'] * 100:+.2f} pp` (`[{b['macro_f1_delta_ci95'][0] * 100:+.2f}, {b['macro_f1_delta_ci95'][1] * 100:+.2f}]`) | "
                f"`{b['bad_called_good_rate_delta_observed'] * 100:+.2f} pp` (`[{b['bad_called_good_rate_delta_ci95'][0] * 100:+.2f}, {b['bad_called_good_rate_delta_ci95'][1] * 100:+.2f}]`) | "
                f"{c['group_wins']}/{c['group_losses']}/{c['group_ties']} |"
            )
    report_text = _scrub("\n".join(lines) + "\n", root)
    with runs.atomic(eval_dir / "REPORT.md") as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Package verified sanitized review ZIP
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    git_info, git_diff = _git_provenance(root)
    buf = io.StringIO()
    flds = ["anon_id", "anon_group", "truth", *[f"pred_{mk}" for mk in model_keys]]
    w = csv.DictWriter(buf, fieldnames=flds)
    w.writeheader()
    for s in test_ids:
        row = {"anon_id": anon_id_by_sid[s], "anon_group": anon_g_by_id[s], "truth": test_truth[s]}
        for mk in model_keys:
            row[f"pred_{mk}"] = ens_preds_by_model[mk][s]
        w.writerow(row)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": scsv.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "predictions/anon_preds.csv": buf.getvalue().encode("utf-8"),
        "code/seedra_v3_swin.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    mlines = []
    mmap = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        mmap[name] = d
        mlines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(mlines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "study": STUDY_VERSION, "files": mmap}
    ).encode("utf-8")
    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])
    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_id_set)
    if not zchk["ok"]:
        raise RuntimeError(f"ZIP verification failed: {zchk['errors']}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        for name in zf.namelist():
            if name.startswith(("code/", "provenance/")):
                continue
            txt = zf.read(name).decode("utf-8", errors="replace")
            for raw_id in all_raw_ids:
                if raw_id in txt:
                    raise RuntimeError(f"raw ID {raw_id} leaked in {name}")
            for raw_g in unique_tg:
                if raw_g in txt:
                    raise RuntimeError(f"raw group {raw_g} leaked in {name}")

    return {
        "report": str((eval_dir / "REPORT.md").relative_to(root)),
        "summary_json": str((eval_dir / "summary.json").relative_to(root)),
        "review_zip": str(out_zip.relative_to(root)),
        "review_zip_sha256": zchk["zip_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/seedra_v3_swin.py",
        description="SEEDRA-v3 (Swin-Tiny + Supervised Evidence + EMA + Label Smoothing) pipeline.",
    )
    parser.add_argument(
        "--stage",
        choices=("dev", "refit", "eval-internal"),
        default="dev",
        help="dev: 3,535->757 validation proof | refit: 4,292 full-dev fixed 30ep | eval-internal: disjoint 758 test",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Run preflight verification only"
    )
    parser.add_argument(
        "--seeds", default="42,43,44", help="Comma-separated seeds (default: 42,43,44)"
    )
    parser.add_argument("--models", default="", help="Optional comma-separated model keys")
    parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.verify_only:
        out = run_preflight_verification(root)
        print(json.dumps(out, indent=2))
        return 0

    rows, mapping, groups, _dev_waves, index, _msha, split_fp, _audit = load_split_burst(root)
    if split_fp != SPLIT_FINGERPRINT or fingerprint(index) != NATIVE_INDEX_SHA256:
        raise RuntimeError("split or cache fingerprint mismatch")
    index_fp = NATIVE_INDEX_SHA256

    if args.stage == "dev":
        models = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            if args.models
            else list(DEV_MODELS)
        )
        m_root = confined(root, "models/seedra_v3_dev")
        r_root = confined(root, "results/seedra_v3_dev")
        r_root.mkdir(parents=True, exist_ok=True)
        train_ids = {s for s, p in mapping.items() if p == "train"}
        val_ids = sorted(s for s, p in mapping.items() if p == "val")
        train_rows = sorted(
            (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
        )
        val_rows = sorted(
            (r for r in rows if str(r["sample_id"]) in set(val_ids)),
            key=lambda r: str(r["sample_id"]),
        )
        with FileLock(str(r_root / ".v3_dev.lock"), timeout=0):
            queue = [(mk, sd) for sd in seeds for mk in models]
            for idx, (mk, sd) in enumerate(queue, 1):
                spec = get_model_spec(mk, include_controls=True)
                _train_one_v3(
                    root,
                    spec,
                    stage="dev",
                    seed=sd,
                    train_rows=train_rows,
                    val_rows=val_rows,
                    index=index,
                    split_fp=split_fp,
                    index_fp=index_fp,
                    models_base=m_root,
                    results_base=r_root,
                    queue_idx=idx,
                    queue_total=len(queue),
                )
            if set(DEV_MODELS).issubset(set(models)):
                summary = _summarize_dev(root, r_root, seeds, val_ids, groups)
                print(
                    json.dumps(
                        {"status": "completed", "stage": "dev", "summary": summary}, indent=2
                    )
                )
        return 0

    if args.stage == "refit":
        models = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            if args.models
            else list(REFIT_MODELS)
        )
        m_root = confined(root, "models/seedra_v3_refit_4292")
        r_root = confined(root, "results/seedra_v3_refit_4292")
        r_root.mkdir(parents=True, exist_ok=True)
        dev_ids = {s for s, p in mapping.items() if p in ("train", "val")}
        test_ids = {s for s, p in mapping.items() if p == "test"}
        assert len(dev_ids) == TARGET_TRAIN + TARGET_VAL and not (dev_ids & test_ids)
        dev_rows = sorted(
            (r for r in rows if str(r["sample_id"]) in dev_ids), key=lambda r: str(r["sample_id"])
        )
        with FileLock(str(r_root / ".v3_refit.lock"), timeout=0):
            queue = [(mk, sd) for mk in models for sd in seeds]
            done = []
            for idx, (mk, sd) in enumerate(queue, 1):
                spec = get_model_spec(mk, include_controls=True)
                res = _train_one_v3(
                    root,
                    spec,
                    stage="refit_4292",
                    seed=sd,
                    train_rows=dev_rows,
                    val_rows=None,
                    index=index,
                    split_fp=split_fp,
                    index_fp=index_fp,
                    models_base=m_root,
                    results_base=r_root,
                    queue_idx=idx,
                    queue_total=len(queue),
                )
                done.append({"model": mk, "seed": sd, **res})
            print(
                json.dumps({"status": "completed", "stage": "refit_4292", "fits": done}, indent=2)
            )
        return 0

    # Stage 3: explicit opt-in frozen evaluation on disjoint 758 internal test
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(REFIT_MODELS)
    )
    m_root = confined(root, "models/seedra_v3_refit_4292")
    r_root = confined(root, "results/seedra_v3_refit_4292")
    out_zip = confined(root, "outputs/reviews/seedra-v3-refit4292-internal-review.zip")
    pkg = _eval_refit_internal_test(
        root,
        models_root=m_root,
        results_root=r_root,
        out_zip=out_zip,
        model_keys=models,
        seeds=seeds,
        rows=rows,
        mapping=mapping,
        groups=groups,
        index=index,
        split_fp=split_fp,
    )
    print(json.dumps({"status": "completed", "stage": "eval_internal", **pkg}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
