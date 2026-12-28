"""Canonical study specification, anchors, recipes, config builder, and preflight checks."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch

from seedra.config import load, resolve
from seedra.data import holdout
from seedra.data.offline import load_index
from seedra.data.splits import read_split
from seedra.models.pins import PINS
from seedra.models.registry import ENCODERS
from seedra.schema import canonical, confined, file_hash, fingerprint
from seedra.training import runs

from . import code_digest

ANCHORS: dict[str, object] = {
    "split_version": "classification_v2",
    "split_fingerprint": "23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7",
    "holdout_fingerprint": "91f2252fe1503a820ea0805625cd6f0e27b098dd614f0c159896dc276f7fbb90",
    "split_counts": {"train": 3787, "val": 505, "test": 758},
    "group_counts": {"train": 3698, "val": 488, "test": 484},
    "cache_version": "native_union_v1",
    "native_index_sha256": "acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743",
    "encoder": "convnext_dino",
    "encoder_weights": "convnext_base.dinov3_lvd1689m",
    "S0": {
        "role": "S0",
        "run_id": "bd90e246dc86-0f521d33e0d5",
        "best_epoch": 22,
        "best_sha256": "1fdd7c50574f901b98b359fda9ff6b7107bb020b71f5d9ebd3da1857f2279e01",
        "val_dir": "outputs/runs/bd90e246dc86-0f521d33e0d5/evaluations/val-8dfa3033b66d",
        "val_predictions_sha256": "27b5331c5c60500309f49fb380ecd53825a575429ed4c66ba4e554ea2491fd25",
        "val_correct": 504,
        "val_total": 505,
        "sat_070_correct": 477,
    },
    "S1": {
        "role": "S1",
        "run_id": "31ef98d00f25-45f43883c060",
        "best_epoch": 17,
        "best_sha256": "55a3d9e44e5cb87eca9889c2a993b2ef50155b712301183276c3c18c4d5bf03b",
        "val_dir": "outputs/runs/31ef98d00f25-45f43883c060/evaluations/val-240d29eddc7b",
        "val_predictions_sha256": "9286d8aca4149646a348f3bac2f15d069f3033be8d8d7471b185b9d21d18aef7",
        "val_correct": 505,
        "val_total": 505,
        "sat_070_correct": 381,
    },
    "historical_preprocessing_fails": {
        "segmentation_v1": {
            "decision": "FAIL",
            "failed_gate": "min_crop_containment",
            "observed": 0.6999740533280423,
            "threshold": 0.95,
            "other_gates_passed": 7,
        },
        "proposal_union_v1_independent_box_v1": {
            "decision": "FAIL",
            "failed_gate": "complete_reference_box_containment",
            "observed": "62/64",
            "rate": 0.96875,
            "shortfalls_px": [-19, -6],
            "localization_fallbacks": 0,
        },
    },
}

TEMPORAL_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("M1", "M0"),
    ("R2", "R1"),
    ("R4", "R0"),
    ("R5", "R4"),
    ("R6", "R0"),
    ("R7", "R8"),
    ("R7", "R9"),
    ("S1", "S0"),
    ("S2", "S1"),
    ("S4", "S1"),
    ("S3", "S0"),
    ("S5", "S2"),
)

FINAL_PRIMARY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("S1", "S0"),
    ("R7", "R0"),
)

FINAL_SECONDARY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("R2", "R0"),
    ("S2", "S1"),
    ("S4", "S1"),
)

FINAL_ROLE_ORDER: tuple[str, ...] = ("S0", "S1", "S2", "S4", "R0", "R2", "R7")

CurriculumKind = Literal["none", "segmented_to_rgb", "v_3phase", "mask_always"]


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    cohort: Literal["temporal", "original"]
    base_role: str
    variant: Literal["A0", "A6"]
    view: Literal["segmented", "uncropped"]
    remove: tuple[str, ...] = ()
    photometric_aug: bool = False
    curriculum: CurriculumKind = "none"
    use_mask_adapter: bool = False
    bg_swap_prob: float = 0.0
    bg_swap_start_epoch: int = 999
    consistency_weight: float = 0.0
    cam_weight: float = 0.0
    cam_start_epoch: int = 999
    selection_start_epoch: int = 1
    use_math_sdpa: bool = False
    phase1_end: int = 5
    phase2_end: int = 12
    deploy_input: str = "full_rgb"
    description: str = ""

    def phase_for_epoch(self, epoch: int) -> dict[str, object]:
        """Return effective training input and auxiliary policy for 1-indexed epoch."""
        if epoch < 1:
            raise ValueError("epoch must be >= 1")
        if self.curriculum == "v_3phase":
            if epoch <= self.phase1_end:
                input_mode = "segmented_full"
                adapter = False
                mask_dropout = 0.0
                phase_name = "phase1_seg_full"
            elif epoch <= self.phase2_end:
                input_mode = "uncropped_rgb"
                adapter = self.use_mask_adapter
                span = max(1, self.phase2_end - self.phase1_end - 1)
                mask_dropout = 0.75 * (epoch - self.phase1_end - 1) / span
                phase_name = "phase2_rgb_mask"
            else:
                input_mode = "uncropped_rgb"
                adapter = False
                mask_dropout = 0.0
                phase_name = "phase3_rgb_only"
        elif self.curriculum == "segmented_to_rgb":
            if epoch <= self.phase1_end:
                input_mode = "segmented_full"
                phase_name = "phase1_seg_full"
            else:
                input_mode = "uncropped_rgb"
                phase_name = "phase2_rgb_only"
            adapter = False
            mask_dropout = 0.0
        elif self.curriculum == "mask_always":
            input_mode = "uncropped_rgb"
            adapter = self.use_mask_adapter
            mask_dropout = 0.0
            phase_name = "mask_always"
        else:
            input_mode = "segmented" if self.view == "segmented" else "uncropped_rgb"
            adapter = False
            mask_dropout = 0.0
            phase_name = "standard"
        swap_active = self.bg_swap_prob > 0.0 and epoch >= self.bg_swap_start_epoch
        cam_active = self.cam_weight > 0.0 and epoch >= self.cam_start_epoch
        return {
            "phase_name": phase_name,
            "input_mode": input_mode,
            "use_adapter": bool(adapter),
            "mask_dropout": float(mask_dropout),
            "swap_active": bool(swap_active),
            "consistency_active": bool(swap_active and self.consistency_weight > 0.0),
            "cam_active": bool(cam_active),
        }

    def val_uses_adapter(self) -> bool:
        return self.curriculum == "mask_always" and self.use_mask_adapter

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["remove"] = list(self.remove)
        return d


def _temporal_specs() -> tuple[ArmSpec, ...]:
    return (
        ArmSpec(
            "S0",
            "temporal",
            "S0",
            "A0",
            "segmented",
            deploy_input="segmented_crop_rgb",
            description="A0 baseline on segmented crop",
        ),
        ArmSpec(
            "S1",
            "temporal",
            "S1",
            "A6",
            "segmented",
            deploy_input="segmented_crop_plus_a6_evidence",
            description="Full A6 on segmented crop",
        ),
        ArmSpec(
            "S2",
            "temporal",
            "S2",
            "A6",
            "segmented",
            remove=("P",),
            deploy_input="segmented_crop_plus_a6_no_p",
            description="A6 minus P on segmented crop",
        ),
        ArmSpec(
            "S3",
            "temporal",
            "S3",
            "A0",
            "segmented",
            photometric_aug=True,
            deploy_input="segmented_crop_rgb",
            description="S0 plus mild foreground linear-light photometric augmentation",
        ),
        ArmSpec(
            "S4",
            "temporal",
            "S4",
            "A6",
            "segmented",
            photometric_aug=True,
            deploy_input="segmented_crop_plus_a6_evidence",
            description="S1 plus mild foreground linear-light photometric augmentation",
        ),
        ArmSpec(
            "S5",
            "temporal",
            "S5",
            "A6",
            "segmented",
            remove=("P",),
            photometric_aug=True,
            deploy_input="segmented_crop_plus_a6_no_p",
            description="S2 plus mild foreground linear-light photometric augmentation",
        ),
        ArmSpec(
            "M0",
            "temporal",
            "M0",
            "A6",
            "uncropped",
            use_math_sdpa=True,
            deploy_input="full_rgb_plus_a6_evidence",
            description="Full A6 on unmasked full-frame RGB (math SDPA matched with M1)",
        ),
        ArmSpec(
            "M1",
            "temporal",
            "M1",
            "A6",
            "uncropped",
            cam_weight=0.10,
            cam_start_epoch=1,
            use_math_sdpa=True,
            deploy_input="full_rgb_plus_a6_evidence",
            description="M0 with signed-magnitude Grad-CAM background penalty",
        ),
        ArmSpec(
            "R0",
            "temporal",
            "R0",
            "A0",
            "uncropped",
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="A0 unmodified full-frame RGB (ep 13-30 selection window)",
        ),
        ArmSpec(
            "R1",
            "temporal",
            "R1",
            "A0",
            "uncropped",
            curriculum="segmented_to_rgb",
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="Segmented full frame ep 1-5 then full RGB, no 4th channel",
        ),
        ArmSpec(
            "R2",
            "temporal",
            "R2",
            "A0",
            "uncropped",
            curriculum="v_3phase",
            use_mask_adapter=True,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="V 3-phase curriculum: seg -> RGB+mask (dropout 0->0.75) -> RGB",
        ),
        ArmSpec(
            "R3",
            "temporal",
            "R3",
            "A0",
            "uncropped",
            curriculum="mask_always",
            use_mask_adapter=True,
            selection_start_epoch=13,
            deploy_input="full_rgb_plus_4ch_mask",
            description="Full RGB + 4th-channel mask throughout (positive control)",
        ),
        ArmSpec(
            "R4",
            "temporal",
            "R4",
            "A0",
            "uncropped",
            bg_swap_prob=0.5,
            bg_swap_start_epoch=1,
            consistency_weight=0.0,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R0 plus protected background replacement with paired CE",
        ),
        ArmSpec(
            "R5",
            "temporal",
            "R5",
            "A0",
            "uncropped",
            bg_swap_prob=0.5,
            bg_swap_start_epoch=1,
            consistency_weight=0.5,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R4 plus 0.5x mean JS divergence consistency",
        ),
        ArmSpec(
            "R6",
            "temporal",
            "R6",
            "A0",
            "uncropped",
            cam_weight=0.10,
            cam_start_epoch=1,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R0 plus signed-magnitude Grad-CAM background penalty",
        ),
        ArmSpec(
            "R7",
            "temporal",
            "R7",
            "A0",
            "uncropped",
            curriculum="v_3phase",
            use_mask_adapter=True,
            bg_swap_prob=0.5,
            bg_swap_start_epoch=6,
            consistency_weight=0.5,
            cam_weight=0.10,
            cam_start_epoch=6,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R2 plus protected bg swap, JS consistency, and Grad-CAM (from ep 6)",
        ),
        ArmSpec(
            "R8",
            "temporal",
            "R8",
            "A0",
            "uncropped",
            curriculum="v_3phase",
            use_mask_adapter=True,
            bg_swap_prob=0.5,
            bg_swap_start_epoch=6,
            consistency_weight=0.5,
            cam_weight=0.0,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R7 without Grad-CAM penalty",
        ),
        ArmSpec(
            "R9",
            "temporal",
            "R9",
            "A0",
            "uncropped",
            bg_swap_prob=0.5,
            bg_swap_start_epoch=6,
            consistency_weight=0.5,
            cam_weight=0.10,
            cam_start_epoch=6,
            selection_start_epoch=13,
            deploy_input="full_rgb",
            description="R7 without curriculum (full RGB from ep 1, aux active ep 6)",
        ),
    )


def _original_new_specs() -> tuple[ArmSpec, ...]:
    by_id = {a.arm_id: a for a in _temporal_specs()}
    specs = []
    for role in ("S2", "S4", "R0", "R2", "R7"):
        base = by_id[role]
        specs.append(
            ArmSpec(
                arm_id=f"orig_{role}",
                cohort="original",
                base_role=role,
                variant=base.variant,
                view=base.view,
                remove=base.remove,
                photometric_aug=base.photometric_aug,
                curriculum=base.curriculum,
                use_mask_adapter=base.use_mask_adapter,
                bg_swap_prob=base.bg_swap_prob,
                bg_swap_start_epoch=base.bg_swap_start_epoch,
                consistency_weight=base.consistency_weight,
                cam_weight=base.cam_weight,
                cam_start_epoch=base.cam_start_epoch,
                selection_start_epoch=base.selection_start_epoch,
                use_math_sdpa=base.use_math_sdpa,
                phase1_end=base.phase1_end,
                phase2_end=base.phase2_end,
                deploy_input=base.deploy_input,
                description=f"Original-split final fit ({role}): {base.description}",
            )
        )
    return tuple(specs)


TEMPORAL_ARMS: tuple[ArmSpec, ...] = _temporal_specs()
ORIGINAL_NEW_ARMS: tuple[ArmSpec, ...] = _original_new_specs()
ALL_ARMS: dict[str, ArmSpec] = {a.arm_id: a for a in (*TEMPORAL_ARMS, *ORIGINAL_NEW_ARMS)}


def get_arm(arm_id: str) -> ArmSpec:
    if arm_id not in ALL_ARMS:
        raise ValueError(f"unknown robustness arm: {arm_id}")
    return ALL_ARMS[arm_id]


def build_config(root: Path, arm: ArmSpec, *, overrides: tuple[str, ...] = ()):
    """Build a strict validated Config from configs/study.yaml for an ArmSpec."""
    base = load(root, overrides=overrides)
    values = base.model_dump()
    values["data"]["view"] = arm.view
    values["data"]["background_descriptors"] = False
    values["model"]["variant"] = arm.variant
    values["model"]["mode"] = "multi_task"
    values["model"]["remove"] = list(arm.remove)
    if not overrides:
        values["model"]["name"] = "convnext_dino"
        values["model"]["pretrained"] = True
        values["data"]["size"] = 512
        values["training"].update(
            seed=42,
            epochs=30,
            patience=8,
            batch=4,
            accumulation=8,
            workers=8,
            lr=5e-4,
            backbone_lr=5e-5,
            precision="bf16",
            device="cuda",
            deterministic=True,
        )
    return resolve(values)


def study_plan_document(root: Path) -> dict[str, object]:
    """Canonical plan binding all 25 roles, recipes, anchors, contrasts, and code digest."""
    return {
        "schema": 1,
        "protocol_name": "seedra_robustness_7model_raw_only_v1",
        "code_digest": code_digest(root),
        "anchors": {
            "split_version": ANCHORS["split_version"],
            "split_fingerprint": ANCHORS["split_fingerprint"],
            "holdout_fingerprint": ANCHORS["holdout_fingerprint"],
            "native_index_sha256": ANCHORS["native_index_sha256"],
            "encoder": ANCHORS["encoder"],
            "encoder_weights": ANCHORS["encoder_weights"],
            "S0": {k: v for k, v in ANCHORS["S0"].items()},
            "S1": {k: v for k, v in ANCHORS["S1"].items()},
        },
        "temporal_arms": [a.to_dict() for a in TEMPORAL_ARMS],
        "original_new_arms": [a.to_dict() for a in ORIGINAL_NEW_ARMS],
        "final_roles": [
            {
                "role": r,
                "source": "reused_anchor" if r in ("S0", "S1") else "fresh_original_fit",
                "arm_id": r if r in ("S0", "S1") else f"orig_{r}",
                "analysis_policy": "raw_only",
                "checkpoint": "best",
            }
            for r in FINAL_ROLE_ORDER
        ],
        "training_recipe": {
            "size": 512,
            "seed": 42,
            "precision": "bf16",
            "batch": 4,
            "accumulation": 8,
            "workers": 8,
            "epochs": 30,
            "patience": 8,
            "lr": 5e-4,
            "backbone_lr": 5e-5,
            "weight_decay": 0.03,
            "clip": 1.0,
            "schedule": "cosine",
            "warmup": 0.075,
            "photometric_aug": {
                "prob": 0.8,
                "ev_range": [-0.25, 0.25],
                "wb_opposing_range": [-0.10, 0.10],
                "sat_range": [0.80, 1.20],
                "color_rel": "disabled",
            },
            "bg_swap": {
                "prob": 0.5,
                "dilation_px_at_512": 4,
                "modes": ["rect", "full"],
                "max_retries": 8,
                "consistency_js_weight": 0.5,
            },
            "gradcam": {
                "variant": "signed_magnitude_abs",
                "weight": 0.10,
                "eps": 1e-6,
                "dilation_px_at_512": 4,
                "m_arms_sdpa": "MATH",
            },
            "r_selection_window": [13, 30],
        },
        "contrasts": {
            "temporal": [f"{r}-{l}" for r, l in TEMPORAL_CONTRASTS],
            "final_primary": [f"{r}-{l}" for r, l in FINAL_PRIMARY_CONTRASTS],
            "final_secondary": [f"{r}-{l}" for r, l in FINAL_SECONDARY_CONTRASTS],
        },
        "new_fit_count": len(TEMPORAL_ARMS) + len(ORIGINAL_NEW_ARMS),
        "final_model_count": len(FINAL_ROLE_ORDER),
    }


def study_plan_hash(root: Path) -> str:
    return fingerprint(study_plan_document(root))


def inspect_confirmatory_state(
    root: Path, expected_run_ids: set[str] | None = None
) -> dict[str, object]:
    """Read-only metadata inspection of outputs/confirmatory/ via repository API."""
    base = confined(root, "outputs/confirmatory")
    allow_path = confined(base, "allowlist.json")
    ledger_path = confined(base, "access.jsonl")
    if not allow_path.exists() and not ledger_path.exists():
        return {"status": "fresh", "plans": 0, "events": 0, "reason": "no confirmatory records"}
    try:
        with holdout.protocol_lock(root):
            plans, events = holdout.protocol_state(root)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return {
            "status": "conflict_or_consumed",
            "plans": None,
            "events": None,
            "reason": f"invalid/legacy confirmatory state: {exc}",
        }
    plan_ids = {p["run_id"] for p in plans}
    event_ids = {e["run_id"] for e in events}
    if expected_run_ids is None:
        if events:
            return {
                "status": "conflict_or_consumed",
                "plans": len(plans),
                "events": len(events),
                "plan_ids": sorted(plan_ids),
                "event_ids": sorted(event_ids),
                "reason": "confirmatory family already accessed (closed)",
            }
        return {
            "status": "conflict_or_consumed" if plans else "fresh",
            "plans": len(plans),
            "events": len(events),
            "plan_ids": sorted(plan_ids),
            "event_ids": sorted(event_ids),
            "reason": "existing allowlist present" if plans else "empty confirmatory records",
        }
    if not plan_ids.issubset(expected_run_ids) or not event_ids.issubset(expected_run_ids):
        return {
            "status": "conflict_or_consumed",
            "plans": len(plans),
            "events": len(events),
            "plan_ids": sorted(plan_ids),
            "event_ids": sorted(event_ids),
            "reason": "existing confirmatory records belong to a different model family",
        }
    if any(p.get("analysis_policy") != "raw_only" or p.get("checkpoint") != "best" for p in plans):
        return {
            "status": "conflict_or_consumed",
            "plans": len(plans),
            "events": len(events),
            "reason": "existing allowlist has non-raw_only or non-best policy",
        }
    if len(events) == len(expected_run_ids) and event_ids == expected_run_ids:
        return {
            "status": "matching_complete",
            "plans": len(plans),
            "events": len(events),
            "plan_ids": sorted(plan_ids),
            "event_ids": sorted(event_ids),
            "reason": "all 7 expected roles already accessed",
        }
    return {
        "status": "matching_partial",
        "plans": len(plans),
        "events": len(events),
        "plan_ids": sorted(plan_ids),
        "event_ids": sorted(event_ids),
        "reason": "partial matching allowlist/events",
    }


def measure_checkpoint_bytes(root: Path) -> dict[str, int]:
    sizes = {}
    for role in ("S0", "S1"):
        spec = ANCHORS[role]
        ckpt_dir = confined(root, f"models/convnext_dino/{spec['run_id']}")
        best = ckpt_dir / "best.pt"
        last = ckpt_dir / "last.pt"
        sizes[role] = {
            "best_bytes": best.stat().st_size if best.is_file() else 0,
            "last_bytes": last.stat().st_size if last.is_file() else 0,
        }
    return sizes


def preflight(
    root: Path,
    *,
    require_gpu: bool = True,
    min_free_gib: float = 50.0,
    expected_final_ids: set[str] | None = None,
) -> dict[str, object]:
    """Verify environment, weights, split, cache, anchor checkpoints, disk, and confirmatory state."""
    root = Path(root).resolve()
    errors: list[str] = []

    cuda_ok = torch.cuda.is_available()
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    if require_gpu and (not cuda_ok or not bf16_ok):
        errors.append("CUDA BF16 GPU unavailable")

    cfg = load(root)
    _, mapping, _, split_fp = read_split(root, cfg)
    if split_fp != ANCHORS["split_fingerprint"]:
        errors.append(f"split fingerprint mismatch: {split_fp}")
    holdout_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    holdout_fp = fingerprint(holdout_ids)
    if holdout_fp != ANCHORS["holdout_fingerprint"]:
        errors.append(f"holdout fingerprint mismatch: {holdout_fp}")

    index = load_index(root, cfg)
    index_fp = fingerprint(index)
    if index_fp != ANCHORS["native_index_sha256"]:
        errors.append(f"native cache index mismatch: {index_fp}")

    tag = ENCODERS["convnext_dino"].weights
    pin = PINS["convnext_dino"]
    wdir = confined(root, f"outputs/pretrained/{tag}")
    wpath = confined(wdir, "model.safetensors")
    wprov = confined(wdir, "provenance.json")
    if not wpath.is_file() or not wprov.is_file():
        errors.append(f"missing pinned weights for convnext_dino at {wdir}")
    else:
        prov = json.loads(wprov.read_text())
        if prov.get("sha256") != pin.sha256 or file_hash(wpath) != pin.sha256:
            errors.append("convnext_dino weights SHA-256 mismatch")

    anchor_checks = {}
    for role in ("S0", "S1"):
        spec = ANCHORS[role]
        rid = spec["run_id"]
        try:
            run_dir, meta, run_cfg = runs.get(root, rid)
            state_data = json.loads((run_dir / "state.json").read_text())
            best_path = runs.verified_checkpoint(root, meta, "best")
            best_sha = file_hash(best_path)
            val_preds = confined(root, f"{spec['val_dir']}/predictions.json")
            preds_sha = file_hash(val_preds)
            ok = (
                state_data.get("status") == "completed"
                and best_sha == spec["best_sha256"]
                and preds_sha == spec["val_predictions_sha256"]
            )
            if not ok:
                errors.append(f"anchor {role} ({rid}) status or digest mismatch")
            anchor_checks[role] = {
                "ok": ok,
                "run_id": rid,
                "best_sha256": best_sha,
                "val_predictions_sha256": preds_sha,
                "variant": run_cfg.model.variant,
            }
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            errors.append(f"anchor {role} ({rid}) failed check: {exc}")
            anchor_checks[role] = {"ok": False, "error": str(exc)}

    ckpt_sizes = measure_checkpoint_bytes(root)
    per_run_bytes = max(
        (v["best_bytes"] + v["last_bytes"] for v in ckpt_sizes.values()),
        default=int(1.4 * 2**30),
    )
    # 23 new fits + 4 adapter full state checkpoints (~1.05 GiB each) + headroom for atomic writes & reports.
    estimated_peak_gib = (per_run_bytes * 23 + int(1.05 * 2**30) * 6 + 6 * 2**30) / 2**30
    free_gib = shutil.disk_usage(root).free / 2**30
    if free_gib < min_free_gib or free_gib < estimated_peak_gib:
        errors.append(
            f"insufficient disk space: free={free_gib:.1f} GiB, required~={estimated_peak_gib:.1f} GiB"
        )

    conf_state = inspect_confirmatory_state(root, expected_final_ids)
    plan_doc = study_plan_document(root)

    return {
        "ok": not errors,
        "errors": errors,
        "cuda": cuda_ok,
        "bf16": bf16_ok,
        "gpu": gpu_name,
        "free_gib": round(free_gib, 2),
        "estimated_peak_gib": round(estimated_peak_gib, 2),
        "measured_checkpoint_bytes": ckpt_sizes,
        "split_fingerprint": split_fp,
        "holdout_fingerprint": holdout_fp,
        "native_index_sha256": index_fp,
        "anchors": anchor_checks,
        "confirmatory": conf_state,
        "code_digest": plan_doc["code_digest"],
        "study_plan_hash": fingerprint(plan_doc),
        "temporal_arm_count": len(TEMPORAL_ARMS),
        "original_new_arm_count": len(ORIGINAL_NEW_ARMS),
        "total_new_fits": len(TEMPORAL_ARMS) + len(ORIGINAL_NEW_ARMS),
        "final_model_count": len(FINAL_ROLE_ORDER),
    }


def write_plan_receipt(root: Path) -> tuple[Path, str]:
    """Persist immutable study plan document before any new fit begins."""
    doc = study_plan_document(root)
    digest = fingerprint(doc)
    out = confined(root, "outputs/robustness/study_plan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        existing = json.loads(out.read_text())
        if fingerprint(existing) != digest:
            raise ValueError(
                "existing study_plan.json differs from current code/recipes; "
                "refusing to overwrite a committed plan"
            )
    else:
        runs.put_json(out, doc)
        runs.put_json(
            confined(root, "outputs/robustness/study_plan.sha256.json"), {"sha256": digest}
        )
    return out, digest


def canonical_json(obj: object) -> str:
    return canonical(obj)
