"""Cohesive robustness trainer, resumable checkpoints, receipts, and standalone RGB verifier."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from seedra.data.datasets import worker_seed
from seedra.data.offline import load_index, read_sample
from seedra.evaluation.metrics import classification
from seedra.models.classifier import Classifier, probabilities
from seedra.models.registry import ENCODERS
from seedra.schema import VOCAB, canonical, confined, file_hash, joint_id
from seedra.training import runs
from seedra.training.engine import initialize

from . import code_digest
from .display import RobustnessDashboard
from .models import (
    MaskedStemWrapper,
    gradcam_bg_penalty,
    optimizer_with_adapter,
    paired_js_consistency,
)
from .spec import ArmSpec, build_config
from .transforms import (
    apply_geometry,
    apply_photometric_aug,
    apply_protected_bg_swap,
    build_donor_bank,
    fast_fg_moments,
    keyed_rng,
    load_donor_bank,
    make_segmented_full_frame,
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def append_event(root: Path, event: dict[str, object]) -> None:
    log_path = confined(root, "outputs/robustness/events.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"at": _utc(), **event}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(canonical(record) + "\n")
        f.flush()


class RobustnessDataset(Dataset):
    """Dataset supporting segmented crops, full-frame curriculum, photometric aug, and bg swap."""

    def __init__(
        self,
        root: Path,
        cfg,
        rows: list[dict[str, object]],
        groups: dict[str, str],
        arm: ArmSpec,
        partition: str,
        epoch_index: int,
        *,
        donor_bank: dict[str, object] | None = None,
        donor_bank_dir: Path | None = None,
        phase_override: dict[str, object] | None = None,
        split_hash: str = "",
    ):
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.rows = rows
        self.groups = groups
        self.arm = arm
        self.partition = partition
        self.train = partition == "train"
        self.epoch_index = epoch_index
        self.epoch = epoch_index + 1
        self.donor_bank = donor_bank
        self.donor_bank_dir = Path(donor_bank_dir).resolve() if donor_bank_dir is not None else None
        self.split_hash = split_hash
        self.index = load_index(self.root, cfg)
        self.phase = (
            phase_override if phase_override is not None else arm.phase_for_epoch(self.epoch)
        )
        if partition != "train":
            # Validation / late-wave always run in deployment mode.
            self.phase = {
                "phase_name": "eval",
                "input_mode": "segmented" if arm.view == "segmented" else "uncropped_rgb",
                "use_adapter": arm.val_uses_adapter(),
                "mask_dropout": 0.0,
                "swap_active": False,
                "consistency_active": False,
                "cam_active": False,
            }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, object]:
        row = self.rows[i]
        sid = str(row["sample_id"])
        gid = str(self.groups.get(sid, sid))
        image, regions, record = read_sample(self.root, self.cfg, row, self.index)
        mask_valid = bool(record["color_valid"][0]) and not bool(record["reason"])
        input_mode = str(self.phase["input_mode"])

        # Prepare source image plane for the active phase.
        clipped = 0.0
        photo_applied = False
        if input_mode == "segmented_full":
            src_img = make_segmented_full_frame(image, regions, mask_valid)
        else:
            src_img = image

        # S3–S5 foreground-only linear-light photometric augmentation.
        if self.train and self.arm.photometric_aug and mask_valid:
            photo_rng = keyed_rng(self.cfg.training.seed, "photo", self.split_hash, self.epoch, sid)
            seg_arr = np.asarray(src_img)
            fg_arr = np.asarray(regions) != 0
            aug_arr, clipped, photo_applied, _ = apply_photometric_aug(seg_arr, fg_arr, photo_rng)
            if photo_applied:
                src_img = Image.fromarray(aug_arr)
                m = fast_fg_moments(aug_arr, fg_arr)
                record = dict(record, **m)
            else:
                record = dict(
                    record, color_rel=[0.0, 0.0, 0.0, 0.0], color_valid=[mask_valid, False]
                )
        elif self.arm.photometric_aug:
            record = dict(record, color_rel=[0.0, 0.0, 0.0, 0.0], color_valid=[mask_valid, False])

        # Independent deterministic geometry RNG stream (matched across paired arms!).
        geom_rng = (
            keyed_rng(self.cfg.training.seed, "geom", self.split_hash, self.epoch, sid)
            if self.train
            else None
        )
        items = apply_geometry(
            src_img,
            regions,
            record,
            self.cfg,
            train=self.train,
            rng=geom_rng,
            force_disable_rel=self.arm.photometric_aug,
        )

        # 4th-channel mask tensor (whole-mask dropout during phase 2).
        support_t = items["support"]
        mask_dropped = False
        if self.phase["use_adapter"]:
            if not mask_valid:
                ch4 = torch.zeros_like(support_t)
            else:
                drop_p = float(self.phase["mask_dropout"]) if self.train else 0.0
                if drop_p > 0.0:
                    drop_rng = keyed_rng(
                        self.cfg.training.seed, "mask_drop", self.split_hash, self.epoch, sid
                    )
                    if drop_rng.random() < drop_p:
                        ch4 = torch.zeros_like(support_t)
                        mask_dropped = True
                    else:
                        ch4 = support_t.clone()
                else:
                    ch4 = support_t.clone()
        else:
            ch4 = torch.zeros_like(support_t)

        # Protected background replacement (training-only cross-group donor).
        edit_image = items["image"]
        is_paired = False
        swap_reason = ""
        swap_edited_frac = 0.0
        if self.train and self.phase["swap_active"]:
            if self.donor_bank is None:
                if self.donor_bank_dir is None:
                    raise ValueError("bg_swap active without donor bank")
                self.donor_bank = load_donor_bank(
                    self.donor_bank_dir, expected_split_hash=self.split_hash
                )
            swap_rng = keyed_rng(
                self.cfg.training.seed, "bg_swap", self.split_hash, self.epoch, sid
            )
            if swap_rng.random() < self.arm.bg_swap_prob:
                swapped_u8, swap_info = apply_protected_bg_swap(
                    items["rgb_u8"],
                    items["content"][0].numpy(),
                    items["support"][0].numpy(),
                    sid,
                    gid,
                    self.donor_bank,
                    swap_rng,
                )
                if swap_info["applied"]:
                    spec = ENCODERS[self.cfg.model.name]
                    edit_t = torch.from_numpy(swapped_u8).permute(2, 0, 1).float() / 255.0
                    from torchvision.transforms.functional import normalize

                    edit_image = normalize(edit_t, spec.mean, spec.std)
                    is_paired = True
                    swap_edited_frac = float(swap_info["edited_frac"])
                else:
                    swap_reason = str(swap_info["reason"])

        attrs = self.cfg.model.attributes
        return {
            "image": items["image"],
            "edit_image": edit_image,
            "is_paired": is_paired,
            "swap_reason": swap_reason,
            "swap_edited_frac": swap_edited_frac,
            "ch4_mask": ch4,
            "mask_dropped": mask_dropped,
            "content": items["content"],
            "boundary": items["boundary"],
            "interior": items["interior"],
            "support": support_t,
            "color_abs": items["color_abs"],
            "color_rel": items["color_rel"],
            "color_valid": items["color_valid"],
            "mask_valid": bool(mask_valid),
            "fallback": str(record["reason"]),
            "photo_applied": bool(photo_applied),
            "photo_clipped": float(clipped),
            "sample_id": sid,
            "path": str(row["relative_path"]),
            "joint": joint_id([row[a] for a in attrs], attrs),
            "attributes": {a: VOCAB[a].index(row[a]) for a in attrs},
        }


def _make_loader(
    root: Path,
    cfg,
    rows: list[dict[str, object]],
    groups: dict[str, str],
    arm: ArmSpec,
    partition: str,
    epoch_index: int,
    *,
    donor_bank: dict[str, object] | None = None,
    donor_bank_dir: Path | None = None,
    phase_override: dict[str, object] | None = None,
    split_hash: str = "",
) -> DataLoader:
    train = partition == "train"
    gen = torch.Generator().manual_seed(cfg.training.seed + epoch_index)
    ds = RobustnessDataset(
        root,
        cfg,
        rows,
        groups,
        arm,
        partition,
        epoch_index,
        donor_bank=donor_bank,
        donor_bank_dir=donor_bank_dir,
        phase_override=phase_override,
        split_hash=split_hash,
    )
    return DataLoader(
        ds,
        batch_size=cfg.training.batch,
        shuffle=train,
        num_workers=cfg.training.workers,
        multiprocessing_context="spawn" if cfg.training.workers else None,
        pin_memory=cfg.training.device == "cuda",
        worker_init_fn=worker_seed,
        generator=gen,
    )


def _per_sample_ce(
    outputs: dict[str, torch.Tensor], batch: dict[str, object], attrs
) -> torch.Tensor:
    terms = []
    for a in attrs:
        z = outputs[a].float()
        y = batch["attributes"][a].to(z.device, dtype=torch.long)
        terms.append(F.cross_entropy(z, y, reduction="none"))
    return torch.stack(terms, dim=1).mean(dim=1)  # (B,)


def _run_epoch(
    wrapper: MaskedStemWrapper,
    batches,
    cfg,
    arm: ArmSpec,
    phase_info: dict[str, object],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    *,
    progress: RobustnessDashboard | None = None,
    phase_label: str = "train",
    dilation_px: int | None = None,
) -> dict[str, object]:
    t = cfg.training
    device = t.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    training = optimizer is not None
    wrapper.train(training)
    started = time.monotonic()

    total_task = 0.0
    total_js = 0.0
    total_cam = 0.0
    cam_eligible_total = 0
    cam_excluded_total = 0
    cam_tiny_mass_total = 0
    cam_pos_sum = 0.0
    cam_ct_mass_sum = 0.0
    cam_bg_mass_sum = 0.0
    cam_bg_area_sum = 0.0
    cam_fg_area_sum = 0.0
    cam_batches = 0

    paired_count = 0
    swap_skip_reasons: dict[str, int] = {}
    swap_edited_fracs: list[float] = []
    photo_applied_count = 0
    photo_clip_vals: list[float] = []
    mask_dropped_count = 0
    extra_forwards = 0

    correct = 0
    targets: list[int] = []
    preds: list[int] = []
    fallbacks: dict[str, str] = {}
    steps = mass = 0

    use_adapter = bool(phase_info["use_adapter"])
    use_cam = bool(training and phase_info["cam_active"])
    use_js = bool(training and phase_info["consistency_active"])
    use_math = bool(arm.use_math_sdpa)

    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(batches, 1):
            x = batch["image"].to(device, non_blocking=True)
            mask = batch["ch4_mask"].to(device, non_blocking=True) if use_adapter else None
            bsz = len(x)

            with torch.autocast(device, dtype=torch.bfloat16, enabled=t.precision == "bf16"):
                out, feats = wrapper.forward_with_features(
                    x, batch, mask=mask, use_mask_adapter=use_adapter, use_math_sdpa=use_math
                )
                ce_orig = _per_sample_ce(out, batch, cfg.model.attributes)

            paired_mask = batch["is_paired"].to(device=device, dtype=torch.bool)
            n_paired = int(paired_mask.sum().item())
            paired_count += n_paired

            for applied, clip_v in zip(
                batch["photo_applied"].tolist(), batch["photo_clipped"].tolist()
            ):
                if applied:
                    photo_applied_count += 1
                    photo_clip_vals.append(float(clip_v))
            mask_dropped_count += int(batch["mask_dropped"].sum().item())
            for r in batch["swap_reason"]:
                if r:
                    swap_skip_reasons[r] = swap_skip_reasons.get(r, 0) + 1
            for flag, ef in zip(batch["is_paired"].tolist(), batch["swap_edited_frac"].tolist()):
                if flag:
                    swap_edited_fracs.append(float(ef))

            if training and n_paired > 0:
                extra_forwards += n_paired
                x_edit = batch["edit_image"][paired_mask.cpu()].to(device, non_blocking=True)
                mask_edit = mask[paired_mask] if (mask is not None) else None
                sub_batch = None
                if wrapper.classifier.evidence is not None:
                    pm_cpu = paired_mask.cpu()
                    sub_batch = {
                        k: v[pm_cpu]
                        if isinstance(v, torch.Tensor)
                        else [v[j] for j in range(bsz) if pm_cpu[j]]
                        for k, v in batch.items()
                        if k != "attributes"
                    }
                    sub_batch["attributes"] = {a: v[pm_cpu] for a, v in batch["attributes"].items()}
                with torch.autocast(device, dtype=torch.bfloat16, enabled=t.precision == "bf16"):
                    out_edit, _ = wrapper.forward_with_features(
                        x_edit,
                        sub_batch,
                        mask=mask_edit,
                        use_mask_adapter=use_adapter,
                        use_math_sdpa=use_math,
                    )
                sub_targets = {
                    "attributes": {a: v[paired_mask.cpu()] for a, v in batch["attributes"].items()}
                }
                ce_edit = _per_sample_ce(out_edit, sub_targets, cfg.model.attributes)
                ce_pair = 0.5 * (ce_orig[paired_mask] + ce_edit)
                task_sum = ce_orig[~paired_mask].sum() + ce_pair.sum()

                if use_js:
                    out_orig_sub = {a: v[paired_mask] for a, v in out.items()}
                    js_vals = paired_js_consistency(out_orig_sub, out_edit, cfg.model.attributes)
                    js_sum = js_vals.sum() * float(arm.consistency_weight)
                else:
                    js_sum = ce_orig.sum() * 0.0
            else:
                task_sum = ce_orig.sum()
                js_sum = ce_orig.sum() * 0.0

            cam_sum = ce_orig.sum() * 0.0
            if use_cam:
                cam_loss, n_elig, cam_tel = gradcam_bg_penalty(
                    out,
                    feats,
                    batch["attributes"],
                    batch["content"],
                    batch["support"],
                    batch["mask_valid"],
                    cfg.model.attributes,
                    dilation_px=dilation_px,
                    create_graph=True,
                    use_math_sdpa=use_math,
                )
                if n_elig > 0:
                    cam_sum = cam_loss * (n_elig * float(arm.cam_weight))
                    cam_eligible_total += n_elig
                    cam_pos_sum += cam_tel["pos_bg_frac"] * n_elig
                    cam_ct_mass_sum += cam_tel["content_mass"] * n_elig
                    cam_bg_mass_sum += cam_tel["bg_mass"] * n_elig
                    cam_bg_area_sum += cam_tel["bg_area_frac"] * n_elig
                    cam_fg_area_sum += cam_tel["fg_area_frac"] * n_elig
                cam_excluded_total += int(cam_tel["excluded"])
                cam_tiny_mass_total += int(cam_tel["tiny_mass_count"])
                cam_batches += 1

            total_obj = task_sum + js_sum + cam_sum
            if not torch.isfinite(total_obj):
                raise ValueError("nonfinite robustness objective")

            if training:
                total_obj.backward()
                mass += bsz
                if batch_index % t.accumulation == 0 or batch_index == len(batches):
                    params = [p for p in wrapper.parameters() if p.grad is not None]
                    for p in params:
                        p.grad.div_(mass)
                    torch.nn.utils.clip_grad_norm_(params, t.clip, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    mass = 0
                    steps += 1

            total_task += float(task_sum.detach().item())
            total_js += float(js_sum.detach().item())
            total_cam += float(cam_sum.detach().item())
            batch_targets = batch["joint"].tolist()
            batch_preds = (
                probabilities(out, cfg.model.attributes)["prediction"].detach().cpu().tolist()
            )
            targets.extend(batch_targets)
            preds.extend(batch_preds)
            if progress is not None:
                correct += sum(p == y for p, y in zip(batch_preds, batch_targets, strict=True))
                progress.batch(
                    phase_label,
                    batch_index,
                    len(batches),
                    len(targets),
                    total_task,
                    correct,
                    steps,
                    optimizer,
                )
            fallbacks.update({i: r for i, r in zip(batch["sample_id"], batch["fallback"]) if r})

    n = len(targets)
    labels = list(range(2 ** len(cfg.model.attributes)))
    attr_scores = {}
    for bit, attribute in enumerate(reversed(cfg.model.attributes)):
        actual = (np.asarray(targets) >> bit) & 1
        predicted = (np.asarray(preds) >> bit) & 1
        attr_scores[attribute] = classification(actual, predicted, 2)

    elapsed = max(1e-6, time.monotonic() - started)
    out_stats: dict[str, object] = {
        "attributes_from_joint": attr_scores,
        "loss": total_task / n,
        "task_loss": total_task / n,
        "js_loss": total_js / max(1, paired_count) if (paired_count and use_js) else 0.0,
        "cam_loss": (total_cam / max(1, cam_eligible_total) / max(1e-9, arm.cam_weight))
        if (cam_eligible_total and use_cam)
        else 0.0,
        "total_loss": (total_task + total_js + total_cam) / n,
        "accuracy": float(np.mean(np.equal(preds, targets))),
        "macro_f1": float(
            f1_score(targets, preds, labels=labels, average="macro", zero_division=0)
        ),
        "samples": n,
        "paired_samples": paired_count,
        "extra_forward_samples": extra_forwards,
        "swap_skips": swap_skip_reasons,
        "swap_mean_edited_frac": float(np.mean(swap_edited_fracs)) if swap_edited_fracs else 0.0,
        "photo_applied": photo_applied_count,
        "photo_mean_clipped": float(np.mean(photo_clip_vals)) if photo_clip_vals else 0.0,
        "photo_max_clipped": float(np.max(photo_clip_vals)) if photo_clip_vals else 0.0,
        "mask_dropped": mask_dropped_count,
        "cam_telemetry": {
            "active": use_cam,
            "eligible": cam_eligible_total,
            "excluded": cam_excluded_total,
            "tiny_mass_count": cam_tiny_mass_total,
            "pos_bg_frac": cam_pos_sum / max(1, cam_eligible_total) if cam_eligible_total else 0.0,
            "content_mass": cam_ct_mass_sum / max(1, cam_eligible_total)
            if cam_eligible_total
            else 0.0,
            "bg_mass": cam_bg_mass_sum / max(1, cam_eligible_total) if cam_eligible_total else 0.0,
            "bg_area_frac": cam_bg_area_sum / max(1, cam_eligible_total)
            if cam_eligible_total
            else 0.0,
            "fg_area_frac": cam_fg_area_sum / max(1, cam_eligible_total)
            if cam_eligible_total
            else 0.0,
        },
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "optimizer_steps": steps,
        "batches": len(batches),
        "seconds": elapsed,
        "samples_per_second": n / elapsed,
        "fallbacks": fallbacks,
    }
    return out_stats


def _save_role_ckpt(
    root: Path, meta: dict[str, object], role: str, model, cohort: str, **extra
) -> str:
    """Use runs.save for original-split runs (checked by official eval); atomic save for temporal runs."""
    if cohort == "original":
        return runs.save(root, meta, role, model, **extra)
    path = confined(root, str(meta["checkpoints"][role]))
    payload = {
        "schema": 1,
        "id": meta["id"],
        "role": role,
        "identity": meta["identity"],
        "model": model.state_dict(),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with runs.atomic(path) as tmp:
        torch.save(payload, tmp)
        return file_hash(tmp)


def _save_state(
    path: Path,
    pending_json: Path,
    *,
    wrapper: MaskedStemWrapper,
    meta_id: str,
    arm: ArmSpec,
    epoch: int,
    optimizer,
    scheduler,
    history,
    best,
    best_epoch,
    previous_best_hash,
    previous_best_full_hash,
) -> str:
    payload = {
        "schema": 1,
        "kind": "robustness_state",
        "id": meta_id,
        "arm_id": arm.arm_id,
        "epoch": epoch,
        "model": wrapper.export_rgb_state_dict(),
        "mask_conv": wrapper.mask_conv.state_dict() if wrapper.mask_conv is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": runs.rng_state(),
        "history": history,
        "best": best,
        "best_epoch": best_epoch,
        "previous_best_hash": previous_best_hash,
        "previous_best_full_hash": previous_best_full_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with runs.atomic(path) as tmp:
        torch.save(payload, tmp)
        digest = file_hash(tmp)
        runs.put_json(pending_json, {"state": digest, "epoch": epoch})
    return digest


def _save_full_best(
    path: Path, wrapper: MaskedStemWrapper, meta_id: str, arm: ArmSpec, epoch: int
) -> str:
    payload = {
        "schema": 1,
        "kind": "robustness_full_best",
        "id": meta_id,
        "arm_id": arm.arm_id,
        "epoch": epoch,
        "model": wrapper.export_rgb_state_dict(),
        "mask_conv": wrapper.mask_conv.state_dict() if wrapper.mask_conv is not None else None,
    }
    with runs.atomic(path) as tmp:
        torch.save(payload, tmp)
        return file_hash(tmp)


def _load_registry(root: Path) -> dict[str, str]:
    path = confined(root, "outputs/robustness/original_runs.json")
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def _set_registry(root: Path, arm_id: str, rid: str) -> None:
    path = confined(root, "outputs/robustness/original_runs.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    reg = _load_registry(root)
    if arm_id in reg and reg[arm_id] != rid:
        raise ValueError(f"conflicting run ID for {arm_id}: {reg[arm_id]} vs {rid}")
    reg[arm_id] = rid
    runs.put_json(path, reg)


def validate_robustness_receipt(
    run_dir: Path,
    *,
    expected_arm_id: str,
    expected_code_digest: str | None = None,
    expected_split_hash: str | None = None,
) -> dict[str, object]:
    """Validate robustness_receipt.json and its SHA-256 sidecar."""
    rec_path = run_dir / "robustness_receipt.json"
    sha_path = run_dir / "robustness_receipt.sha256.json"
    if not rec_path.is_file() or not sha_path.is_file():
        raise ValueError(f"missing robustness receipt in {run_dir}")
    sha_rec = json.loads(sha_path.read_text())
    if file_hash(rec_path) != sha_rec.get("sha256"):
        raise ValueError(f"robustness receipt digest mismatch in {run_dir}")
    rec = json.loads(rec_path.read_text())
    if rec.get("arm_id") != expected_arm_id:
        raise ValueError(f"receipt arm mismatch: {rec.get('arm_id')} != {expected_arm_id}")
    if expected_code_digest is not None and rec.get("code_digest") != expected_code_digest:
        raise ValueError(
            f"receipt code_digest mismatch for {expected_arm_id}: "
            f"{rec.get('code_digest')} != {expected_code_digest}"
        )
    if expected_split_hash is not None and rec.get("data_assignment_hash") != expected_split_hash:
        raise ValueError(f"receipt data_assignment_hash mismatch for {expected_arm_id}")
    return rec


def _write_receipt(run_dir: Path, receipt: dict[str, object]) -> None:
    rec_path = run_dir / "robustness_receipt.json"
    sha_path = run_dir / "robustness_receipt.sha256.json"
    runs.put_json(rec_path, receipt)
    runs.put_json(sha_path, {"sha256": file_hash(rec_path)})


def verify_standalone_rgb(ckpt_path: Path, cfg, *, device: str | None = None) -> dict[str, object]:
    """Prove a raw-only RGB checkpoint loads strictly into unmodified Classifier and accepts RGB tensor alone."""
    dev = device or cfg.training.device
    value = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = value.get("model", value)
    if any("mask_conv" in k for k in state):
        raise ValueError(f"RGB export contains forbidden mask_conv keys: {ckpt_path}")
    model = Classifier(cfg, restore=True).to(dev).eval()
    model.load_state_dict(state, strict=True)
    x = torch.randn(2, 3, cfg.data.size, cfg.data.size, device=dev)
    with torch.inference_mode():
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"):
            out = model(
                x
            )  # Standalone RGB tensor ONLY — no batch, mask, box, stats, path, metadata.
        probs = probabilities(out, cfg.model.attributes)
    if not all(torch.isfinite(v).all() for v in out.values()):
        raise ValueError("standalone RGB inference produced nonfinite logits")
    if not torch.isfinite(probs["joint"]).all():
        raise ValueError("standalone RGB inference produced nonfinite probabilities")
    return {
        "ok": True,
        "checkpoint": str(ckpt_path.name),
        "variant": cfg.model.variant,
        "size": cfg.data.size,
        "params": sum(p.numel() for p in model.parameters()),
    }


def _arm_directories(
    root: Path, arm: ArmSpec, cfg, *, run_id: str | None = None
) -> tuple[Path, Path]:
    if arm.cohort == "temporal":
        run_dir = confined(root, f"outputs/robustness/temporal/{arm.arm_id}")
        ckpt_dir = confined(root, f"models/{cfg.model.name}/robustness_temporal/{arm.arm_id}")
        return run_dir, ckpt_dir
    if run_id is None:
        raise ValueError("original cohort run requires run_id")
    run_dir = runs.run_path(root, run_id)
    ckpt_dir = confined(root, f"models/{cfg.model.name}/{run_id}")
    return run_dir, ckpt_dir


def train_arm(
    root: Path,
    arm: ArmSpec,
    *,
    rows: list[dict[str, object]],
    mapping: dict[str, str],
    groups: dict[str, str],
    split_hash: str,
    plan_hash: str,
    cfg=None,
    donor_bank: dict[str, object] | None = None,
    stop_after: int | None = None,
    suite_context: dict[str, object] | None = None,
    manifest_hash: str = "",
    allow_weights: bool = True,
    progress_factory: Callable | None = RobustnessDashboard,
    dilation_px: int | None = None,
) -> dict[str, object]:
    """Train or atomically resume one temporal or original-split robustness arm."""
    root = Path(root).resolve()
    cfg = cfg if cfg is not None else build_config(root, arm)
    cur_code = code_digest(root)

    train_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "train"), key=lambda r: r["sample_id"]
    )
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"), key=lambda r: r["sample_id"]
    )
    if not train_rows or not val_rows:
        raise ValueError(f"empty train/val rows for {arm.arm_id}")

    donor_bank_dir: Path | None = None
    if arm.bg_swap_prob > 0.0 and donor_bank is None:
        bank_dir = confined(root, f"outputs/robustness/donor_banks/{split_hash[:16]}")
        forbidden = {r["sample_id"] for r in rows if mapping.get(r["sample_id"]) != "train"}
        build_donor_bank(
            root,
            cfg,
            [r["sample_id"] for r in train_rows],
            groups,
            split_hash,
            bank_dir,
            forbidden_ids=forbidden,
            max_side=cfg.data.size,
        )
        donor_bank_dir = bank_dir
        donor_bank = None

    # Locate existing run (if resuming or already completed).
    resume = False
    meta = None
    if arm.cohort == "original":
        reg = _load_registry(root)
        if arm.arm_id in reg:
            rid = reg[arm.arm_id]
            run_dir, meta, saved_cfg = runs.get(root, rid)
            if saved_cfg.model_dump() != cfg.model_dump():
                raise ValueError(f"saved config mismatch for {arm.arm_id} ({rid})")
            rec = validate_robustness_receipt(
                run_dir,
                expected_arm_id=arm.arm_id,
                expected_code_digest=cur_code,
                expected_split_hash=split_hash,
            )
            if rec.get("status") == "completed":
                return {
                    "arm_id": arm.arm_id,
                    "id": rid,
                    "status": "already completed",
                    "best_epoch": rec["best_epoch"],
                }
            _, ckpt_dir = _arm_directories(root, arm, cfg, run_id=rid)
            resume = (ckpt_dir / "robustness_state.pt").is_file()
        else:
            ident = runs.identity(cfg, manifest_hash, split_hash, root)
            run_dir, meta = runs.create(root, cfg, ident)
            rid = meta["id"]
            _set_registry(root, arm.arm_id, rid)
            _, ckpt_dir = _arm_directories(root, arm, cfg, run_id=rid)
    else:
        run_dir, ckpt_dir = _arm_directories(root, arm, cfg)
        rid = f"temporal-{arm.arm_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / "robustness_receipt.json").is_file():
            rec = validate_robustness_receipt(
                run_dir,
                expected_arm_id=arm.arm_id,
                expected_code_digest=cur_code,
                expected_split_hash=split_hash,
            )
            if rec.get("status") == "completed":
                return {
                    "arm_id": arm.arm_id,
                    "id": rid,
                    "status": "already completed",
                    "best_epoch": rec["best_epoch"],
                }
            resume = (ckpt_dir / "robustness_state.pt").is_file()
        meta = {
            "id": rid,
            "identity": {
                "schema": 1,
                "cohort": "temporal",
                "arm_id": arm.arm_id,
                "split": split_hash,
                "config": cfg.model_dump(),
                "code_digest": cur_code,
            },
            "checkpoints": {
                "best": (ckpt_dir / "best.pt").relative_to(root).as_posix(),
                "last": (ckpt_dir / "last.pt").relative_to(root).as_posix(),
            },
        }

    state_pt = ckpt_dir / "robustness_state.pt"
    pending_json = run_dir / "pending_state.json"
    best_full_pt = ckpt_dir / "best_full.pt"

    with runs.lock(run_dir):
        initialize(cfg)
        classifier = Classifier(
            cfg,
            allow_weights=allow_weights and not resume,
            restore=resume,
            root=root,
        ).to(cfg.training.device)
        wrapper = MaskedStemWrapper(classifier, cfg, enable_adapter=arm.use_mask_adapter).to(
            cfg.training.device
        )
        opt = optimizer_with_adapter(wrapper, cfg)
        batches_per_epoch = math.ceil(len(train_rows) / cfg.training.batch)
        total_steps = math.ceil(batches_per_epoch / cfg.training.accumulation) * cfg.training.epochs
        warm = round(total_steps * cfg.training.warmup)

        def lr_factor(step: int) -> float:
            if warm and step < warm:
                return (step + 1) / warm
            if cfg.training.schedule == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        history: list[dict[str, object]] = []
        best = -1.0
        best_epoch = 0
        digests: dict[str, str] = {}
        best_full_hash: str | None = None
        state_hash: str | None = None

        if resume and state_pt.is_file():
            pend = json.loads(pending_json.read_text()) if pending_json.is_file() else {}
            state_hash = file_hash(state_pt)
            if pend and pend.get("state") != state_hash:
                raise ValueError(f"pending_state digest mismatch for {arm.arm_id}")
            ck = torch.load(state_pt, map_location="cpu", weights_only=True)
            if ck.get("arm_id") != arm.arm_id or ck.get("id") != rid:
                raise ValueError(f"incompatible robustness_state.pt for {arm.arm_id}")
            wrapper.classifier.load_state_dict(ck["model"], strict=True)
            if wrapper.mask_conv is not None and ck.get("mask_conv") is not None:
                wrapper.mask_conv.load_state_dict(ck["mask_conv"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            if ck.get("scheduler") is not None:
                sched.load_state_dict(ck["scheduler"])
            history = ck["history"]
            best = ck["best"]
            best_epoch = ck["best_epoch"]
            best_full_hash = ck.get("previous_best_full_hash")
            if best_epoch > 0 and best_epoch == len(history):
                digests["best"] = _save_role_ckpt(
                    root, meta, "best", wrapper.classifier, arm.cohort, epoch=best_epoch
                )
                if arm.curriculum == "mask_always":
                    best_full_hash = _save_full_best(best_full_pt, wrapper, rid, arm, best_epoch)
            elif best_epoch > 0:
                digests["best"] = ck["previous_best_hash"]
                if digests["best"] != file_hash(ckpt_dir / "best.pt"):
                    raise ValueError(f"previous best.pt digest mismatch for {arm.arm_id}")
            digests["last"] = _save_role_ckpt(
                root, meta, "last", wrapper.classifier, arm.cohort, epoch=len(history)
            )
            runs.put_json(run_dir / "artifacts.json", digests)
            runs.put_json(run_dir / "history.json", history)
            runs.restore_rng(ck["rng"])
            append_event(
                root, {"event": "resume", "arm_id": arm.arm_id, "id": rid, "epoch": len(history)}
            )
        else:
            append_event(
                root, {"event": "start", "arm_id": arm.arm_id, "id": rid, "cohort": arm.cohort}
            )

        # Persist initial in-progress receipt before epoch loop.
        def write_current_receipt(status: str):
            total_extra = sum(h["train"]["extra_forward_samples"] for h in history)
            total_paired = sum(h["train"]["paired_samples"] for h in history)
            _write_receipt(
                run_dir,
                {
                    "schema": 1,
                    "arm_id": arm.arm_id,
                    "cohort": arm.cohort,
                    "base_role": arm.base_role,
                    "id": rid,
                    "status": status,
                    "code_digest": cur_code,
                    "study_plan_hash": plan_hash,
                    "data_assignment_hash": split_hash,
                    "recipe": arm.to_dict(),
                    "config": cfg.model_dump(),
                    "epochs_completed": len(history),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best if best_epoch > 0 else None,
                    "best_sha256": digests.get("best"),
                    "best_full_sha256": best_full_hash,
                    "last_sha256": digests.get("last"),
                    "state_sha256": state_hash,
                    "total_paired_samples": total_paired,
                    "total_extra_forward_samples": total_extra,
                    "parameters": sum(p.numel() for p in wrapper.classifier.parameters()),
                    "adapter_parameters": sum(p.numel() for p in wrapper.mask_conv.parameters())
                    if wrapper.mask_conv is not None
                    else 0,
                },
            )

        runs.state(run_dir, "running")
        write_current_receipt("running")

        progress = None
        try:
            if progress_factory is not None:
                ctx = dict(suite_context or {}, cohort=arm.cohort)
                progress = progress_factory(
                    cfg,
                    rid,
                    context=ctx,
                    root=root,
                    arm_id=arm.arm_id,
                    selection_start_epoch=arm.selection_start_epoch,
                    epochs_done=len(history),
                    history=history,
                )

            for index in range(len(history), cfg.training.epochs):
                epoch = index + 1
                # Patience applies strictly within [selection_start_epoch, epochs].
                if (
                    epoch > arm.selection_start_epoch
                    and best_epoch >= arm.selection_start_epoch
                    and (len(history) - best_epoch) >= cfg.training.patience
                ):
                    break
                phase_info = arm.phase_for_epoch(epoch)
                if progress is not None:
                    progress.set_curriculum_phase(str(phase_info["phase_name"]))
                    progress.epoch_start(epoch)
                ep_start = time.monotonic()

                tr_loader = _make_loader(
                    root,
                    cfg,
                    train_rows,
                    groups,
                    arm,
                    "train",
                    index,
                    donor_bank=donor_bank,
                    donor_bank_dir=donor_bank_dir,
                    phase_override=phase_info,
                    split_hash=split_hash,
                )
                tr = _run_epoch(
                    wrapper,
                    tr_loader,
                    cfg,
                    arm,
                    phase_info,
                    optimizer=opt,
                    scheduler=sched,
                    progress=progress,
                    phase_label="train",
                    dilation_px=dilation_px,
                )
                if progress is not None:
                    progress.phase("val")
                va_loader = _make_loader(
                    root,
                    cfg,
                    val_rows,
                    groups,
                    arm,
                    "val",
                    index,
                    split_hash=split_hash,
                )
                va_phase = {
                    "phase_name": "eval",
                    "input_mode": "segmented" if arm.view == "segmented" else "uncropped_rgb",
                    "use_adapter": arm.val_uses_adapter(),
                    "mask_dropout": 0.0,
                    "swap_active": False,
                    "consistency_active": False,
                    "cam_active": False,
                }
                va = _run_epoch(
                    wrapper,
                    va_loader,
                    cfg,
                    arm,
                    va_phase,
                    progress=progress,
                    phase_label="val",
                    dilation_px=dilation_px,
                )
                history.append(
                    {
                        "epoch": epoch,
                        "phase": phase_info,
                        "train": tr,
                        "val": va,
                        "lr": opt.param_groups[0]["lr"],
                        "learning_rates": [g["lr"] for g in opt.param_groups],
                        "seconds": time.monotonic() - ep_start,
                    }
                )
                eligible_sel = epoch >= arm.selection_start_epoch
                if eligible_sel:
                    prev_acc = (
                        history[best_epoch - 1]["val"]["accuracy"]
                        if best_epoch >= arm.selection_start_epoch
                        else -1.0
                    )
                    if (va["macro_f1"], va["accuracy"]) > (best, prev_acc):
                        best = va["macro_f1"]
                        best_epoch = epoch

                if progress is not None:
                    progress.phase("checkpoint")
                if best_epoch == epoch:
                    digests["best"] = _save_role_ckpt(
                        root, meta, "best", wrapper.classifier, arm.cohort, epoch=epoch
                    )
                    if arm.curriculum == "mask_always":
                        best_full_hash = _save_full_best(best_full_pt, wrapper, rid, arm, epoch)
                digests["last"] = _save_role_ckpt(
                    root, meta, "last", wrapper.classifier, arm.cohort, epoch=epoch
                )
                state_hash = _save_state(
                    state_pt,
                    pending_json,
                    wrapper=wrapper,
                    meta_id=rid,
                    arm=arm,
                    epoch=epoch,
                    optimizer=opt,
                    scheduler=sched,
                    history=history,
                    best=best,
                    best_epoch=best_epoch,
                    previous_best_hash=digests.get("best"),
                    previous_best_full_hash=best_full_hash,
                )
                runs.put_json(run_dir / "artifacts.json", digests)
                runs.put_json(run_dir / "history.json", history)
                write_current_receipt("running")
                if progress is not None:
                    progress.epoch_end(history, best_epoch)
                    progress.log_plain(
                        f"[{arm.arm_id}/{arm.cohort}] ep {epoch}/{cfg.training.epochs} "
                        f"({phase_info['phase_name']}) tr_acc={tr['accuracy']:.4f} "
                        f"va_acc={va['accuracy']:.4f} va_f1={va['macro_f1']:.4f} best@ep{best_epoch}"
                    )
                if stop_after == epoch and epoch < cfg.training.epochs:
                    runs.state(run_dir, "interrupted", reason="requested epoch boundary")
                    write_current_receipt("interrupted")
                    append_event(
                        root,
                        {"event": "interrupted", "arm_id": arm.arm_id, "id": rid, "epoch": epoch},
                    )
                    return {
                        "arm_id": arm.arm_id,
                        "id": rid,
                        "status": "interrupted",
                        "epoch": epoch,
                    }

            if best_epoch == 0:
                raise ValueError(f"no eligible best epoch selected for {arm.arm_id}")

            # Verify RGB-only export for all standalone RGB (A0, non-R3) arms.
            if cfg.model.variant == "A0" and not arm.val_uses_adapter():
                verify_standalone_rgb(ckpt_dir / "best.pt", cfg)

            runs.state(run_dir, "completed", best_epoch=best_epoch)
            write_current_receipt("completed")
            append_event(
                root,
                {"event": "completed", "arm_id": arm.arm_id, "id": rid, "best_epoch": best_epoch},
            )
            return {
                "arm_id": arm.arm_id,
                "id": rid,
                "status": "completed",
                "best_epoch": best_epoch,
                "best_val_macro_f1": best,
                "best_sha256": digests["best"],
            }
        except (KeyboardInterrupt, TimeoutError) as exc:
            runs.state(run_dir, "interrupted", reason=type(exc).__name__)
            write_current_receipt("interrupted")
            append_event(
                root,
                {
                    "event": "interrupted",
                    "arm_id": arm.arm_id,
                    "id": rid,
                    "reason": type(exc).__name__,
                },
            )
            raise
        except Exception as exc:
            runs.state(run_dir, "failed", reason=str(exc))
            write_current_receipt("failed")
            append_event(
                root, {"event": "failed", "arm_id": arm.arm_id, "id": rid, "reason": str(exc)}
            )
            raise
        finally:
            if progress is not None:
                progress.close()
            if cfg.training.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
