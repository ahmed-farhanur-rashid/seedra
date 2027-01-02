#!/usr/bin/env python3
"""Opt-in 224 px SEEDRA study: DINOv3 ConvNeXt-Tiny vs original IN12K->IN1K ConvNeXt-Tiny.

Runs exactly three new end-to-end SEEDRA fits (seeds 42, 43, 44) initialized from pinned
timm/convnext_tiny.dinov3_lvd1689m under isolated roots:
  - models/ablations/dinov3_tiny_224/seed_{42,43,44}/seedra_dinov3_tiny/
  - results/ablations/dinov3_tiny_224/seed_{42,43,44}/seedra_dinov3_tiny/

Reuses the three original 224 px SEEDRA fits read-only (seeds 42, 43, 44; never retrained),
never accesses internal test images/results, supports automatic
epoch-boundary resume, skips matching completed fits, rejects stale/conflicting checkpoints,
and automatically generates REPORT.md, summary.csv, learning_curves.csv, anonymous paired
validation predictions, and verified outputs/reviews/seedra-224-dinov3-tiny-review.zip.

Usage:
    python scripts/studies/seedra_dinov3_tiny.py --dry-run    # Read-only plan, policy & reference check
    python scripts/studies/seedra_dinov3_tiny.py --preflight  # Encoder parity + scratch grad/restore check
    python scripts/studies/seedra_dinov3_tiny.py              # Launch or resume all 3 fits + report/ZIP
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from safetensors.torch import load_file as load_safetensors
from sklearn.metrics import f1_score, precision_recall_fscore_support

from seedra.data.augment import make_rgb_loader
from seedra.data.split_burst import (
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.revised_seedra import (
    READOUT_REVISION,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    mask_supervision_loss,
    optimizer_for_rgb_model,
)
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary
from seedra.training import runs
from seedra.training.campaign import (
    DEFAULT_ACCUM,
    DEFAULT_BATCH,
    DEFAULT_EFFECTIVE_BATCH,
    VIEW_CAM_BASE,
    TrainingPolicy,
    _git_provenance,
    _model_identity,
    _scrub,
    campaign2_reference_bases,
    check_encoder_weights,
    code_digest,
    compute_joint_class_weights,
    evaluate_model_val,
    make_cosine_lr_scheduler,
    preflight,
    train_model,
    verify_review_zip,
)
from seedra.training.engine import initialize

STUDY_CAMPAIGN_ID = "seedra_224_dinov3_tiny_v1"
MODEL_KEY = "seedra_dinov3_tiny"
ENCODER_KEY = "convnext_tiny_dinov3"
ORIG_MODEL_KEY = "seedra"
ORIG_ENCODER_KEY = "convnext_tiny"
SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_MODELS_REL = "models/ablations/dinov3_tiny_224"
DEFAULT_RESULTS_REL = "results/ablations/dinov3_tiny_224"
DEFAULT_ZIP_REL = "outputs/reviews/seedra-224-dinov3-tiny-review.zip"

# Development decision thresholds (unrounded comparisons)
DEV_GAIN_MIN_ACC = 0.02  # >= +2.00 percentage points mean joint accuracy
ASPIRATIONAL_ACC = 0.92  # reported separately
EXPECTED_REF_MEAN_ACC_4DP = "88.1110"
EXPECTED_REF_MEAN_F1_6DP = "0.857420"
EXPECTED_REF_MEAN_FGR_2DP = "7.60"


@dataclass(frozen=True)
class ReferenceSpec:
    seed: int
    run_id: str
    best_epoch: int
    val_correct: int
    bad_called_good: int


LOCKED_REFERENCES: tuple[ReferenceSpec, ...] = (
    ReferenceSpec(42, "seedra-bce5033e898d", 6, 673, 22),
    ReferenceSpec(43, "seedra-f1788758dc3f", 16, 663, 13),
    ReferenceSpec(44, "seedra-273974f68854", 12, 665, 22),
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _study_policy(seed: int) -> TrainingPolicy:
    """Exact Campaign-2 training policy (4x8=32, 50 ep, pat 12, class_weights=True, 30-ep CAM)."""
    return TrainingPolicy(
        seed=int(seed), batch_override=DEFAULT_BATCH, accum_override=DEFAULT_ACCUM
    )


def _locate_reference_run(root: Path, ref: ReferenceSpec) -> tuple[Path, Path]:
    """Locate original SEEDRA reference (models_dir, results_dir) by run_id even if moved."""
    c2_m, c2_r = campaign2_reference_bases(root)
    candidates: list[tuple[Path, Path]] = []
    if ref.seed == 42:
        candidates.append((c2_m / ORIG_MODEL_KEY, c2_r / ORIG_MODEL_KEY))
    else:
        candidates.append(
            (
                confined(
                    root, f"models/ablations/verification_224/seed_{ref.seed}/{ORIG_MODEL_KEY}"
                ),
                confined(
                    root, f"results/ablations/verification_224/seed_{ref.seed}/{ORIG_MODEL_KEY}"
                ),
            )
        )
    for mdir, rdir in candidates:
        mp = rdir / "metadata.json"
        if mp.is_file() and json.loads(mp.read_text(encoding="utf-8")).get("id") == ref.run_id:
            return mdir, rdir

    for mp in sorted((root / "results").rglob("metadata.json")):
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("id") == ref.run_id:
            rdir = mp.parent
            rel = rdir.relative_to(root / "results")
            mdir = root / "models" / rel
            if (mdir / "checkpoints/best.pt").is_file():
                return mdir, rdir
    raise RuntimeError(f"cannot locate original SEEDRA reference {ref.run_id} (seed {ref.seed})")


def _load_strict_val_records(
    vm_path: Path, expected_val_ids: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, object]]:
    """Load full-precision validation records strictly 1:1 by sample_id."""
    vm = json.loads(vm_path.read_text(encoding="utf-8"))
    if vm.get("split_fingerprint") != SPLIT_FINGERPRINT:
        raise RuntimeError(f"{vm_path}: split_fingerprint mismatch")
    if vm.get("vocabulary") != vocabulary():
        raise RuntimeError(f"{vm_path}: vocabulary mismatch")
    probs: dict[str, np.ndarray] = {}
    truth: dict[str, int] = {}
    for rec in vm.get("records", []):
        sid = str(rec["sample_id"])
        if sid in probs:
            raise RuntimeError(f"{vm_path}: duplicate sample_id {sid}")
        p = np.asarray(rec["probability"], dtype=np.float64)
        if p.shape != (8,) or not np.isfinite(p).all() or (p < 0.0).any():
            raise RuntimeError(f"{vm_path}: invalid probability for {sid}")
        if abs(float(p.sum()) - 1.0) > 1e-3:
            raise RuntimeError(f"{vm_path}: probability does not sum to 1 for {sid}")
        probs[sid] = p
        truth[sid] = int(rec["truth"])
    if set(probs) != expected_val_ids:
        raise RuntimeError(
            f"{vm_path}: validation ID set mismatch "
            f"(missing={len(expected_val_ids - set(probs))}, extra={len(set(probs) - expected_val_ids)})"
        )
    return probs, truth, vm


def _score_val_probs(
    probs_by_id: dict[str, np.ndarray],
    truth_by_id: dict[str, int],
    val_ids: list[str],
) -> dict[str, object]:
    """Compute exact full-precision validation metrics from probabilities."""
    y = np.asarray([truth_by_id[s] for s in val_ids], dtype=int)
    p = np.asarray([int(np.argmax(probs_by_id[s])) for s in val_ids], dtype=int)
    n = len(val_ids)
    labels = list(range(8))
    vocab_joint = vocabulary()["joint"]

    correct = int(np.sum(p == y))
    acc = float(correct / n)
    macro_f1 = float(f1_score(y, p, labels=labels, average="macro", zero_division=0))

    yt, pt = (y & 1), (p & 1)
    true_bad = int(np.sum(yt == 1))
    true_good = int(np.sum(yt == 0))
    bad_as_good = int(np.sum((yt == 1) & (pt == 0)))
    good_as_bad = int(np.sum((yt == 0) & (pt == 1)))

    pr, rc, f1s, sup = precision_recall_fscore_support(
        y, p, labels=labels, average=None, zero_division=0
    )
    per_class = {
        str(c): {
            "name": vocab_joint[c],
            "support": int(sup[c]),
            "precision": float(pr[c]),
            "recall": float(rc[c]),
            "f1": float(f1s[c]),
        }
        for c in labels
    }
    return {
        "samples": n,
        "correct": correct,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "bad_called_good": bad_as_good,
        "true_bad_total": true_bad,
        "bad_called_good_rate": float(bad_as_good / max(1, true_bad)),
        "good_called_bad": good_as_bad,
        "true_good_total": true_good,
        "good_called_bad_rate": float(good_as_bad / max(1, true_good)),
        "per_class": per_class,
        "preds": {s: int(p[i]) for i, s in enumerate(val_ids)},
    }


def verify_original_references(
    root: Path, val_ids: list[str]
) -> tuple[
    dict[int, dict[str, object]],
    dict[int, dict[str, np.ndarray]],
    dict[str, int],
    dict[str, object],
]:
    """Verify all 3 original SEEDRA references read-only and reproduce exact reference means."""
    val_id_set = set(val_ids)
    refs_info: dict[int, dict[str, object]] = {}
    ref_probs: dict[int, dict[str, np.ndarray]] = {}
    truth_ref: dict[str, int] | None = None
    scores_by_seed: dict[int, dict[str, object]] = {}

    for ref in LOCKED_REFERENCES:
        mdir, rdir = _locate_reference_run(root, ref)
        best_pt = mdir / "checkpoints/best.pt"
        for req in (
            rdir / "metadata.json",
            rdir / "state.json",
            rdir / "artifacts.json",
            rdir / "val_metrics.json",
            best_pt,
        ):
            if not req.is_file():
                raise RuntimeError(f"reference {ref.run_id}: missing {req}")

        meta = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
        st = json.loads((rdir / "state.json").read_text(encoding="utf-8"))
        arts = json.loads((rdir / "artifacts.json").read_text(encoding="utf-8"))
        best_sha = file_hash(best_pt)

        if st.get("status") != "completed":
            raise RuntimeError(f"reference {ref.run_id}: not completed")
        if int(st.get("best_epoch", -1)) != ref.best_epoch:
            raise RuntimeError(
                f"reference {ref.run_id}: best_epoch {st.get('best_epoch')} != {ref.best_epoch}"
            )
        if arts.get("best") != best_sha:
            raise RuntimeError(f"reference {ref.run_id}: artifacts best_sha256 mismatch")

        pm, tr, vm = _load_strict_val_records(rdir / "val_metrics.json", val_id_set)
        if vm.get("best_sha256") != best_sha:
            raise RuntimeError(f"reference {ref.run_id}: val_metrics best_sha256 mismatch")
        if truth_ref is None:
            truth_ref = tr
        elif tr != truth_ref:
            raise RuntimeError(f"reference {ref.run_id}: validation truth mismatch across seeds")

        sc = _score_val_probs(pm, tr, val_ids)
        if sc["correct"] != ref.val_correct or sc["bad_called_good"] != ref.bad_called_good:
            raise RuntimeError(
                f"reference {ref.run_id}: got {sc['correct']}/757 FG={sc['bad_called_good']}/250, "
                f"expected {ref.val_correct}/757 FG={ref.bad_called_good}/250"
            )

        ident = meta["identity"]
        refs_info[ref.seed] = {
            "seed": ref.seed,
            "run_id": ref.run_id,
            "best_epoch": ref.best_epoch,
            "best_sha256": best_sha,
            "val_correct": sc["correct"],
            "val_accuracy": sc["accuracy"],
            "val_macro_f1": sc["macro_f1"],
            "bad_called_good": sc["bad_called_good"],
            "bad_called_good_rate": sc["bad_called_good_rate"],
            "good_called_bad": sc["good_called_bad"],
            "good_called_bad_rate": sc["good_called_bad_rate"],
            "training_policy": ident.get("training_policy"),
            "config_training": ident.get("config", {}).get("training"),
            "results_dir": str(rdir.relative_to(root)),
            "models_dir": str(mdir.relative_to(root)),
            "results_dir_abs": str(rdir),
        }
        ref_probs[ref.seed] = pm
        scores_by_seed[ref.seed] = sc

    assert truth_ref is not None
    mean_acc = float(np.mean([scores_by_seed[s]["accuracy"] for s in SEEDS]))
    mean_f1 = float(np.mean([scores_by_seed[s]["macro_f1"] for s in SEEDS]))
    mean_fgr = float(np.mean([scores_by_seed[s]["bad_called_good_rate"] for s in SEEDS]))
    if (
        f"{mean_acc * 100.0:.4f}" != EXPECTED_REF_MEAN_ACC_4DP
        or f"{mean_f1:.6f}" != EXPECTED_REF_MEAN_F1_6DP
        or f"{mean_fgr * 100.0:.2f}" != EXPECTED_REF_MEAN_FGR_2DP
    ):
        raise RuntimeError(
            f"reference means mismatch: acc={mean_acc * 100:.4f}% f1={mean_f1:.6f} fgr={mean_fgr * 100:.2f}%"
        )

    summary = {
        "mean_accuracy": mean_acc,
        "sd_accuracy": float(np.std([scores_by_seed[s]["accuracy"] for s in SEEDS], ddof=1)),
        "mean_macro_f1": mean_f1,
        "sd_macro_f1": float(np.std([scores_by_seed[s]["macro_f1"] for s in SEEDS], ddof=1)),
        "mean_bad_called_good_rate": mean_fgr,
        "sd_bad_called_good_rate": float(
            np.std([scores_by_seed[s]["bad_called_good_rate"] for s in SEEDS], ddof=1)
        ),
        "mean_good_called_bad_rate": float(
            np.mean([scores_by_seed[s]["good_called_bad_rate"] for s in SEEDS])
        ),
        "sd_good_called_bad_rate": float(
            np.std([scores_by_seed[s]["good_called_bad_rate"] for s in SEEDS], ddof=1)
        ),
    }
    return refs_info, ref_probs, truth_ref, summary


def build_policy_diff(root: Path, refs_info: dict[int, dict[str, object]]) -> dict[str, object]:
    """Compare effective training policy and model spec against all 3 original SEEDRA references."""
    orig_spec = get_model_spec(ORIG_MODEL_KEY)
    new_spec = get_model_spec(MODEL_KEY, include_controls=True)
    orig_enc = ALL_ENCODERS[orig_spec.encoder_key]
    new_enc = ALL_ENCODERS[new_spec.encoder_key]
    orig_pin = PINS[orig_spec.encoder_key]
    new_pin = PINS[new_spec.encoder_key]

    new_pol_42 = _study_policy(42).to_dict()
    orig_pol_42 = refs_info[42]["training_policy"]
    orig_pol_43 = refs_info[43]["training_policy"]
    orig_cfg_42 = refs_info[42]["config_training"]
    new_cfg_42 = build_model_config(
        root,
        new_spec,
        batch=DEFAULT_BATCH,
        accumulation=DEFAULT_ACCUM,
        seed=42,
        device="cpu",
        precision="fp32",
        pretrained=True,
    ).training.model_dump()

    # Compare effective policy fields (normalizing batch_override=None -> DEFAULT_BATCH, accum_override=None -> DEFAULT_ACCUM)
    def _norm_eff(tp: dict[str, object]) -> dict[str, object]:
        d = dict(tp)
        d["effective_microbatch"] = d.pop("batch_override") or DEFAULT_BATCH
        d["effective_accum"] = d.pop("accum_override") or DEFAULT_ACCUM
        d.pop("seed", None)
        return d

    eff_diffs = {}
    eff_new = _norm_eff(new_pol_42)
    for sd in SEEDS:
        eff_orig = _norm_eff(refs_info[sd]["training_policy"])
        diffs = {
            k: {"original": eff_orig.get(k), "new": eff_new.get(k)}
            for k in sorted(set(eff_orig) | set(eff_new))
            if eff_orig.get(k) != eff_new.get(k)
        }
        if diffs:
            eff_diffs[f"seed_{sd}"] = diffs

    return {
        "effective_training_policy_identical_across_all_3_seeds": len(eff_diffs) == 0,
        "effective_training_policy_diffs": eff_diffs,
        "class_weights_audit": {
            "original_s42_training_policy_class_weights": bool(orig_pol_42["class_weights"]),
            "original_s43_training_policy_class_weights": bool(orig_pol_43["class_weights"]),
            "new_training_policy_class_weights": bool(new_pol_42["class_weights"]),
            "original_generic_config_training_class_weights": bool(orig_cfg_42["class_weights"]),
            "new_generic_config_training_class_weights": bool(new_cfg_42["class_weights"]),
            "note": (
                "Active joint inverse-sqrt class weights in train_model() are controlled by "
                "training_policy.class_weights (True in both original and new runs), while "
                "generic Config.training.class_weights remains False in both."
            ),
        },
        "intended_change": {
            "encoder_key": {"original": orig_spec.encoder_key, "new": new_spec.encoder_key},
            "timm_weights": {"original": orig_enc.weights, "new": new_enc.weights},
            "pretraining": {"original": orig_spec.pretraining, "new": new_spec.pretraining},
            "weights_revision": {"original": orig_pin.revision, "new": new_pin.revision},
            "weights_sha256": {"original": orig_pin.sha256, "new": new_pin.sha256},
            "normalization_identical": (
                orig_enc.mean == new_enc.mean
                and orig_enc.std == new_enc.std
                and orig_enc.interpolation == new_enc.interpolation
            ),
            "readout_revision_identical": READOUT_REVISION,
            "view_cam_base": dict(VIEW_CAM_BASE),
            "effective_batch": DEFAULT_EFFECTIVE_BATCH,
        },
    }


def verify_encoder_and_readout_parity(root: Path) -> dict[str, object]:
    """Verify DINOv3 Tiny weights, official timm forward match, architecture parity, and readout init parity."""
    orig_spec = get_model_spec(ORIG_MODEL_KEY)
    new_spec = get_model_spec(MODEL_KEY, include_controls=True)
    new_enc = ALL_ENCODERS[new_spec.encoder_key]
    w_dir = confined(root, "outputs/pretrained/" + new_enc.weights)
    st_path = w_dir / "model.safetensors"
    prov_path = w_dir / "provenance.json"
    if not st_path.is_file() or not prov_path.is_file():
        raise FileNotFoundError(f"missing pinned encoder weights in {w_dir}")

    provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    raw_sd = load_safetensors(str(st_path))

    cfg_orig = build_model_config(
        root, orig_spec, seed=42, device="cpu", precision="fp32", pretrained=True
    )
    cfg_new = build_model_config(
        root, new_spec, seed=42, device="cpu", precision="fp32", pretrained=True
    )

    initialize(cfg_orig)
    m_orig = RgbModel(cfg_orig, orig_spec, allow_weights=True, root=root).eval()

    initialize(cfg_new)
    m_new = RgbModel(cfg_new, new_spec, allow_weights=True, root=root).eval()

    official = timm.create_model(
        new_enc.weights,
        pretrained=True,
        num_classes=0,
        pretrained_cfg_overlay={"file": str(st_path), "hf_hub_id": None, "url": None},
    ).eval()

    enc_sd = m_new.encoder.state_dict()
    missing = sorted(set(enc_sd) - set(raw_sd))
    unexpected = sorted(set(raw_sd) - set(enc_sd))
    if missing or unexpected:
        raise RuntimeError(f"safetensors key mismatch: missing={missing}, unexpected={unexpected}")
    max_w_diff = max(float((enc_sd[k] - raw_sd[k]).abs().max().item()) for k in enc_sd)

    # Check whether pretrained tag alters forward behavior beyond weights (using identical weights)
    m_arch_probe = timm.create_model(new_enc.weights, pretrained=False, num_classes=0).eval()
    m_arch_probe.load_state_dict(m_orig.encoder.state_dict(), strict=True)

    torch.manual_seed(20270101)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        f_new, st_new = m_new.encoder.forward_intermediates(x)
        p_new = m_new.encoder.forward_head(f_new, pre_logits=True)
        f_off, st_off = official.forward_intermediates(x)
        p_off = official.forward_head(f_off, pre_logits=True)
        y_off = official(x)

        f_prb, st_prb = m_arch_probe.forward_intermediates(x)
        p_prb = m_arch_probe.forward_head(f_prb, pre_logits=True)
        f_org, st_org = m_orig.encoder.forward_intermediates(x)
        p_org = m_orig.encoder.forward_head(f_org, pre_logits=True)

    stage_shapes = [list(s.shape) for s in st_new]
    if stage_shapes != [[2, 96, 56, 56], [2, 192, 28, 28], [2, 384, 14, 14], [2, 768, 7, 7]]:
        raise RuntimeError(f"unexpected stage shapes: {stage_shapes}")
    if tuple(p_new.shape) != (2, 768):
        raise RuntimeError(f"unexpected pooled shape: {tuple(p_new.shape)}")

    off_stage_diffs = [float((a - b).abs().max().item()) for a, b in zip(st_new, st_off)]
    off_final_diff = float((f_new - f_off).abs().max().item())
    off_pool_diff = float((p_new - p_off).abs().max().item())
    off_fwd_diff = float((y_off - p_off).abs().max().item())
    tag_fwd_diffs = [float((a - b).abs().max().item()) for a, b in zip(st_prb, st_org)] + [
        float((f_prb - f_org).abs().max().item()),
        float((p_prb - p_org).abs().max().item()),
    ]

    if (
        max(
            [
                max_w_diff,
                *off_stage_diffs,
                off_final_diff,
                off_pool_diff,
                off_fwd_diff,
                *tag_fwd_diffs,
            ]
        )
        > 0.0
    ):
        raise RuntimeError("non-zero encoder parity or forward behavior discrepancy detected")

    # Verify parameter counts & bit-for-bit readout initialization parity vs original SEEDRA
    n_orig = sum(p.numel() for p in m_orig.parameters())
    n_new = sum(p.numel() for p in m_new.parameters())
    if n_orig != n_new:
        raise RuntimeError(f"parameter count mismatch: orig={n_orig} new={n_new}")

    max_readout_init_diff = 0.0
    min_enc_diff = float("inf")
    for (n1, p1), (n2, p2) in zip(m_orig.named_parameters(), m_new.named_parameters()):
        assert n1 == n2 and p1.shape == p2.shape
        d = float((p1.detach() - p2.detach()).abs().max().item())
        if n1.startswith("encoder."):
            min_enc_diff = min(min_enc_diff, d)
        else:
            max_readout_init_diff = max(max_readout_init_diff, d)

    if min_enc_diff <= 0.0:
        raise RuntimeError("encoder weights do not differ from convnext_tiny.in12k_ft_in1k")
    if max_readout_init_diff != 0.0:
        raise RuntimeError(f"non-encoder readout init diverged: max_diff={max_readout_init_diff}")

    # Verify spatial registration (feature_info strides/channels match 100%)
    fi_new = list(m_new.encoder.feature_info)
    fi_orig = list(m_orig.encoder.feature_info)
    assert fi_new == fi_orig

    # Verify training batch sample order & tensor parity across encoders at seed 42, epoch 0
    rows, mapping, _, _, index, _, _, _ = load_split_burst(root)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    cfg_orig_w0 = build_model_config(
        root, orig_spec, seed=42, workers=0, device="cpu", precision="fp32", pretrained=True
    )
    cfg_new_w0 = build_model_config(
        root, new_spec, seed=42, workers=0, device="cpu", precision="fp32", pretrained=True
    )
    pol42 = _study_policy(42)
    b_orig = next(
        iter(
            make_rgb_loader(
                root,
                cfg_orig_w0,
                train_rows,
                "train",
                policy=pol42.augment,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
        )
    )
    b_new = next(
        iter(
            make_rgb_loader(
                root,
                cfg_new_w0,
                train_rows,
                "train",
                policy=pol42.augment,
                epoch_index=0,
                index=index,
                allowed_ids=train_ids,
            )
        )
    )
    assert b_orig["sample_id"] == b_new["sample_id"]
    assert float((b_orig["image"] - b_new["image"]).abs().max().item()) == 0.0

    return {
        "provenance": provenance,
        "safetensors_tensor_count": len(raw_sd),
        "safetensors_max_weight_diff": max_w_diff,
        "stage_shapes": stage_shapes,
        "pooled_shape": list(p_new.shape),
        "feature_info": fi_new,
        "official_timm_max_diffs": {
            "stages": off_stage_diffs,
            "final": off_final_diff,
            "pooled": off_pool_diff,
            "forward_vs_forward_head": off_fwd_diff,
        },
        "tag_changes_forward_beyond_weights": False,
        "pretrained_cfg_note": (
            "timm pretrained_cfg differs only in unused metadata crop_pct (1.0 vs 0.95) and "
            "license (dinov3-license vs apache-2.0); input_size (3,224,224), interpolation "
            "(bicubic), mean, std, pooling (avg + LayerNorm2d), and all 4 stage shapes/strides "
            "are bit-for-bit identical; SEEDRA uses its own 224 px letterbox preprocessing."
        ),
        "total_params": n_new,
        "trainable_params": sum(p.numel() for p in m_new.parameters() if p.requires_grad),
        "min_encoder_param_diff_vs_in12k": round(min_enc_diff, 6),
        "readout_init_max_diff_vs_original_seedra": max_readout_init_diff,
        "train_batch_sample_order_and_tensor_parity_ok": True,
    }


def run_scratch_gradient_and_restore_check(root: Path, *, use_cuda: bool) -> dict[str, object]:
    """Run one scratch forward/backward/step/restore check (encoder, heads, mask, CAM) in a temp dir."""
    spec = get_model_spec(MODEL_KEY, include_controls=True)
    device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
    precision = "bf16" if (device == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
    cfg = build_model_config(
        root,
        spec,
        batch=4,
        accumulation=8,
        seed=42,
        workers=0,
        device=device,
        precision=precision,
        pretrained=True,
    )
    rows, mapping, _, _, index, _, _, _ = load_split_burst(root)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    pol = _study_policy(42)
    joint_w = compute_joint_class_weights(train_rows, cfg.model.attributes).to(device)

    loader = make_rgb_loader(
        root,
        cfg,
        train_rows,
        "train",
        policy=pol.augment,
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    # Grab first batch containing at least one cropped sample so CAM is active
    batch = None
    for b in loader:
        if any(v == "cropped" for v in b["actual_view"]):
            batch = b
            break
    assert batch is not None

    initialize(cfg)
    model = RgbModel(cfg, spec, allow_weights=True, root=root).to(device).train()
    opt = optimizer_for_rgb_model(model, cfg)
    sched, _, _ = make_cosine_lr_scheduler(opt, cfg, steps_per_epoch=111)

    x = batch["image"].to(device)
    c = batch["content"].to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=(precision == "bf16")):
        out, aux = model(x, c, return_aux=True, use_math_sdpa=True)

    # Classification + mask + CAM losses matching train_model()
    cls_terms = [
        torch.nn.functional.cross_entropy(
            out[a].float(),
            batch["attributes"][a].to(device=device, dtype=torch.long),
            reduction="none",
        )
        for a in cfg.model.attributes
    ]
    per_s_cls = torch.stack(cls_terms, dim=1).mean(dim=1)
    w_s = joint_w[batch["joint"].to(device=device, dtype=torch.long)]
    cls_loss = (per_s_cls * w_s).mean()

    mask_loss, mask_stats = mask_supervision_loss(
        aux["mask_logits"], batch["support"], c, batch["mask_valid"]
    )
    cam_w = torch.tensor(
        [VIEW_CAM_BASE.get(str(v), 0.0) for v in batch["actual_view"]],
        device=device,
        dtype=torch.float32,
    )
    cam_per, _cam_elig, cam_tel = gradcam_bg_penalty_per_sample(
        out,
        aux["feats"],
        batch["attributes"],
        c,
        batch["support"],
        batch["mask_valid"],
        cfg.model.attributes,
        cam_layout=aux["cam_layout"],
        active_mask=(cam_w > 0.0),
        create_graph=True,
        use_math_sdpa=True,
    )
    cam_loss = (cam_per * cam_w).mean()
    total_loss = cls_loss + 0.1 * mask_loss + cam_loss
    assert torch.isfinite(total_loss).item()

    opt.zero_grad(set_to_none=True)
    total_loss.backward()

    def _grad_norm(mod: torch.nn.Module, pred) -> float:
        norms = [
            float(p.grad.detach().float().norm().item())
            for n, p in mod.named_parameters()
            if pred(n) and p.grad is not None
        ]
        if not norms:
            return 0.0
        return float(np.sqrt(sum(v * v for v in norms)))

    gn_encoder = _grad_norm(model, lambda n: n.startswith("encoder."))
    gn_quality = _grad_norm(model, lambda n: "quality" in n)
    gn_mask = _grad_norm(model, lambda n: "mask" in n)
    gn_gates = _grad_norm(model, lambda n: "gate" in n)
    assert gn_encoder > 0.0 and gn_quality > 0.0 and gn_mask > 0.0 and gn_gates > 0.0
    assert all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )

    opt.step()
    sched.step()

    # Scratch checkpoint save/restore round-trip (preserving exact model/optimizer/scheduler state)
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "scratch.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
            },
            ck_p,
        )
        ck = torch.load(ck_p, map_location="cpu", weights_only=True)
        model2 = RgbModel(cfg, spec, allow_weights=False, restore=True, root=root).to(device).eval()
        model2.load_state_dict(ck["model"], strict=True)
        model.eval()
        with (
            torch.inference_mode(),
            torch.autocast(device, dtype=torch.bfloat16, enabled=(precision == "bf16")),
        ):
            o1 = model(x, c)
            o2 = model2(x, c)
        restore_diff = max(
            float((o1[a].float() - o2[a].float()).abs().max().item()) for a in cfg.model.attributes
        )
    assert restore_diff == 0.0

    del model, model2, opt, sched
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "device": device,
        "precision": precision,
        "cls_loss": round(float(cls_loss.item()), 6),
        "mask_loss": round(float(mask_loss.item()), 6),
        "mask_eligible": int(mask_stats["eligible"]),
        "cam_loss": round(float(cam_loss.item()), 6),
        "cam_eligible": int(cam_tel["eligible"]),
        "total_loss": round(float(total_loss.item()), 6),
        "grad_norms": {
            "encoder": round(gn_encoder, 6),
            "quality_branch": round(gn_quality, 6),
            "mask_head": round(gn_mask, 6),
            "gates": round(gn_gates, 6),
        },
        "checkpoint_restore_max_logit_diff": restore_diff,
    }


def _check_new_slot_status(
    root: Path,
    seed: int,
    *,
    models_root: Path,
    results_root: Path,
    manifest_sha: str,
    split_fp: str,
    index_fp: str,
) -> dict[str, object]:
    """Check status & stale-checkpoint guard for one seed slot (42/43/44)."""
    spec = get_model_spec(MODEL_KEY, include_controls=True)
    pol = _study_policy(seed)
    cfg = build_model_config(
        root,
        spec,
        batch=DEFAULT_BATCH,
        accumulation=DEFAULT_ACCUM,
        epochs=pol.epochs,
        patience=pol.patience,
        size=pol.size,
        view="cropped",
        seed=seed,
        workers=pol.workers,
        lr=pol.head_lr,
        backbone_lr=pol.backbone_lr,
        pretrained=True,
    )
    ident = _model_identity(
        root, cfg, spec, pol, manifest_sha, split_fp, index_fp, campaign_id=STUDY_CAMPAIGN_ID
    )
    res_dir = results_root / f"seed_{seed}" / MODEL_KEY
    ckpt_dir = models_root / f"seed_{seed}" / MODEL_KEY / "checkpoints"
    meta_p = res_dir / "metadata.json"
    st_p = res_dir / "state.json"
    best_pt = ckpt_dir / "best.pt"
    last_pt = ckpt_dir / "last.pt"

    if not meta_p.is_file():
        if best_pt.is_file() or last_pt.is_file():
            return {
                "seed": seed,
                "status": "corrupt",
                "guard_ok": False,
                "guard_error": "orphaned checkpoint without metadata.json",
                "results_dir": _rel(res_dir, root),
            }
        return {
            "seed": seed,
            "status": "pending",
            "guard_ok": True,
            "guard_error": None,
            "results_dir": _rel(res_dir, root),
        }

    saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if saved_meta.get("identity") != ident:
        return {
            "seed": seed,
            "status": "stale_mismatch",
            "guard_ok": False,
            "guard_error": "existing metadata identity does not match current frozen study spec",
            "run_id": saved_meta.get("id"),
            "results_dir": _rel(res_dir, root),
        }
    st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {"status": "created"}
    status = str(st.get("status", "created"))
    if status == "completed":
        arts = json.loads((res_dir / "artifacts.json").read_text(encoding="utf-8"))
        if not best_pt.is_file() or file_hash(best_pt) != arts.get("best"):
            return {
                "seed": seed,
                "status": "corrupt",
                "guard_ok": False,
                "guard_error": "completed best.pt SHA-256 mismatch",
                "run_id": saved_meta.get("id"),
                "results_dir": _rel(res_dir, root),
            }
    return {
        "seed": seed,
        "status": status,
        "best_epoch": st.get("best_epoch"),
        "epoch": st.get("epoch"),
        "run_id": saved_meta.get("id"),
        "guard_ok": True,
        "guard_error": None,
        "results_dir": _rel(res_dir, root),
    }


def _collect_learning_curves_csv(
    refs_info: dict[int, dict[str, object]], results_root: Path
) -> str:
    """Concatenate per-epoch training/validation curves for all 3 original and 3 DINOv3-Tiny fits."""
    rows_out: list[dict[str, object]] = []
    fieldnames: list[str] | None = None
    for arm, seed, rdir in [
        *[(ORIG_MODEL_KEY, s, Path(str(refs_info[s]["results_dir_abs"]))) for s in SEEDS],
        *[(MODEL_KEY, s, results_root / f"seed_{s}" / MODEL_KEY) for s in SEEDS],
    ]:
        ecsv = rdir / "epoch_log.csv"
        if not ecsv.is_file():
            continue
        with ecsv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if fieldnames is None and reader.fieldnames:
                fieldnames = ["arm", "seed", *reader.fieldnames]
            for r in reader:
                rows_out.append({"arm": arm, "seed": seed, **r})
    buf = io.StringIO()
    if fieldnames:
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    return buf.getvalue()


def build_final_report_and_zip(
    root: Path,
    *,
    refs_info: dict[int, dict[str, object]],
    ref_probs: dict[int, dict[str, np.ndarray]],
    new_probs: dict[int, dict[str, np.ndarray]],
    new_info: dict[int, dict[str, object]],
    val_truth: dict[str, int],
    groups: dict[str, str],
    val_ids: list[str],
    all_raw_ids: set[str],
    test_ids: set[str],
    policy_diff: dict[str, object],
    encoder_audit: dict[str, object],
    spec_doc: dict[str, object],
    results_root: Path,
    out_zip: Path,
) -> dict[str, object]:
    """Generate REPORT.md, summary CSV/JSON, LOGO sensitivity, anonymous predictions, and verified ZIP."""
    val_groups = sorted({groups[s] for s in val_ids})
    salt = fingerprint([STUDY_CAMPAIGN_ID, fingerprint(spec_doc)])[:16]
    ordered_vg = sorted(
        val_groups,
        key=lambda g: (
            Counter(val_truth[s] for s in val_ids if groups[s] == g).most_common(1)[0][0],
            -sum(1 for s in val_ids if groups[s] == g),
            fingerprint([salt, "vgroup", g]),
        ),
    )
    anon_vg_of = {g: f"vg_{i:02d}" for i, g in enumerate(ordered_vg, 1)}
    anon_vg_by_id = {s: anon_vg_of[groups[s]] for s in val_ids}
    anon_id_by_sid = {s: fingerprint([salt, "val_sample", s])[:16] for s in val_ids}

    ref_sc = {s: _score_val_probs(ref_probs[s], val_truth, val_ids) for s in SEEDS}
    new_sc = {s: _score_val_probs(new_probs[s], val_truth, val_ids) for s in SEEDS}

    def _agg(sc_map: dict[int, dict[str, object]]) -> dict[str, object]:
        accs = [sc_map[s]["accuracy"] for s in SEEDS]
        f1s = [sc_map[s]["macro_f1"] for s in SEEDS]
        fgrs = [sc_map[s]["bad_called_good_rate"] for s in SEEDS]
        fbrs = [sc_map[s]["good_called_bad_rate"] for s in SEEDS]
        fgs = [sc_map[s]["bad_called_good"] for s in SEEDS]
        fbs = [sc_map[s]["good_called_bad"] for s in SEEDS]
        rec_by_cls = {
            str(c): {
                "mean": float(np.mean([sc_map[s]["per_class"][str(c)]["recall"] for s in SEEDS])),
                "sd": float(
                    np.std([sc_map[s]["per_class"][str(c)]["recall"] for s in SEEDS], ddof=1)
                ),
            }
            for c in range(8)
        }
        return {
            "mean_accuracy": float(np.mean(accs)),
            "sd_accuracy": float(np.std(accs, ddof=1)),
            "mean_macro_f1": float(np.mean(f1s)),
            "sd_macro_f1": float(np.std(f1s, ddof=1)),
            "mean_bad_called_good": float(np.mean(fgs)),
            "sd_bad_called_good": float(np.std(fgs, ddof=1)),
            "mean_bad_called_good_rate": float(np.mean(fgrs)),
            "sd_bad_called_good_rate": float(np.std(fgrs, ddof=1)),
            "mean_good_called_bad": float(np.mean(fbs)),
            "sd_good_called_bad": float(np.std(fbs, ddof=1)),
            "mean_good_called_bad_rate": float(np.mean(fbrs)),
            "sd_good_called_bad_rate": float(np.std(fbrs, ddof=1)),
            "per_class_recall": rec_by_cls,
        }

    ref_agg = _agg(ref_sc)
    new_agg = _agg(new_sc)

    # Unrounded decision criteria evaluation
    d_mean_acc = new_agg["mean_accuracy"] - ref_agg["mean_accuracy"]
    d_mean_f1 = new_agg["mean_macro_f1"] - ref_agg["mean_macro_f1"]
    d_mean_fgr = new_agg["mean_bad_called_good_rate"] - ref_agg["mean_bad_called_good_rate"]
    crit_acc = bool(d_mean_acc >= DEV_GAIN_MIN_ACC)
    crit_f1 = bool(d_mean_f1 >= 0.0)
    crit_fgr = bool(d_mean_fgr <= 0.0)
    decision = {
        "criterion_acc_ge_plus_2pp": crit_acc,
        "criterion_macro_f1_no_decrease": crit_f1,
        "criterion_bad_called_good_no_increase": crit_fgr,
        "all_three_passed": bool(crit_acc and crit_f1 and crit_fgr),
        "delta_mean_accuracy": d_mean_acc,
        "delta_mean_macro_f1": d_mean_f1,
        "delta_mean_bad_called_good_rate": d_mean_fgr,
        "reaches_92pct_mean_accuracy": bool(new_agg["mean_accuracy"] >= ASPIRATIONAL_ACC),
        "gap_to_92pct_mean_accuracy": float(ASPIRATIONAL_ACC - new_agg["mean_accuracy"]),
    }

    # Matched per-seed & pooled corrected vs lost predictions by capture group
    by_vg: dict[str, list[str]] = defaultdict(list)
    for sid in val_ids:
        by_vg[anon_vg_by_id[sid]].append(sid)

    per_seed_transitions: dict[str, dict[str, object]] = {}
    group_rows: list[dict[str, object]] = []
    for sd in SEEDS:
        pr = ref_sc[sd]["preds"]
        pn = new_sc[sd]["preds"]
        corr = sum(1 for s in val_ids if pr[s] != val_truth[s] and pn[s] == val_truth[s])
        lost = sum(1 for s in val_ids if pr[s] == val_truth[s] and pn[s] != val_truth[s])
        per_seed_transitions[f"seed_{sd}"] = {
            "corrected": corr,
            "lost": lost,
            "net": corr - lost,
            "delta_accuracy": new_sc[sd]["accuracy"] - ref_sc[sd]["accuracy"],
            "delta_macro_f1": new_sc[sd]["macro_f1"] - ref_sc[sd]["macro_f1"],
            "delta_bad_called_good": new_sc[sd]["bad_called_good"] - ref_sc[sd]["bad_called_good"],
            "delta_bad_called_good_rate": (
                new_sc[sd]["bad_called_good_rate"] - ref_sc[sd]["bad_called_good_rate"]
            ),
        }

    for vg in sorted(by_vg):
        sids = by_vg[vg]
        cls = Counter(val_truth[s] for s in sids).most_common(1)[0][0]
        g_corr = 0
        g_lost = 0
        seed_nets = {}
        for sd in SEEDS:
            pr = ref_sc[sd]["preds"]
            pn = new_sc[sd]["preds"]
            c_sd = sum(1 for s in sids if pr[s] != val_truth[s] and pn[s] == val_truth[s])
            l_sd = sum(1 for s in sids if pr[s] == val_truth[s] and pn[s] != val_truth[s])
            g_corr += c_sd
            g_lost += l_sd
            seed_nets[f"s{sd}_net"] = c_sd - l_sd
        group_rows.append(
            {
                "anon_group": vg,
                "true_class": cls,
                "n": len(sids),
                "pooled_3seed_corrected": g_corr,
                "pooled_3seed_lost": g_lost,
                "pooled_3seed_net": g_corr - g_lost,
                **seed_nets,
            }
        )

    # Leave-one-validation-group-out (LOGO) sensitivity check across all 32 validation groups
    logo_rows: list[dict[str, object]] = []
    acc_sign = 1 if d_mean_acc > 0 else (-1 if d_mean_acc < 0 else 0)
    f1_sign = 1 if d_mean_f1 > 0 else (-1 if d_mean_f1 < 0 else 0)
    for vg in sorted(by_vg):
        rem_ids = [s for s in val_ids if anon_vg_by_id[s] != vg]
        r_a, r_f, r_fg = [], [], []
        n_a, n_f, n_fg = [], [], []
        for sd in SEEDS:
            sr = _score_val_probs(ref_probs[sd], val_truth, rem_ids)
            sn = _score_val_probs(new_probs[sd], val_truth, rem_ids)
            r_a.append(sr["accuracy"])
            r_f.append(sr["macro_f1"])
            r_fg.append(sr["bad_called_good_rate"])
            n_a.append(sn["accuracy"])
            n_f.append(sn["macro_f1"])
            n_fg.append(sn["bad_called_good_rate"])
        da = float(np.mean(n_a) - np.mean(r_a))
        df = float(np.mean(n_f) - np.mean(r_f))
        dfg = float(np.mean(n_fg) - np.mean(r_fg))
        acc_rev = (acc_sign > 0 and da <= 0.0) or (acc_sign < 0 and da >= 0.0)
        f1_rev = (f1_sign > 0 and df <= 0.0) or (f1_sign < 0 and df >= 0.0)
        crit_pass_logo = bool((da >= DEV_GAIN_MIN_ACC) and (df >= 0.0) and (dfg <= 0.0))
        logo_rows.append(
            {
                "omitted_group": vg,
                "omitted_class": Counter(val_truth[s] for s in by_vg[vg]).most_common(1)[0][0],
                "omitted_n": len(by_vg[vg]),
                "delta_mean_accuracy": da,
                "delta_mean_macro_f1": df,
                "delta_mean_bad_called_good_rate": dfg,
                "acc_sign_reversal": acc_rev,
                "f1_sign_reversal": f1_rev,
                "criterion_flip": crit_pass_logo != decision["all_three_passed"],
            }
        )

    logo_summary = {
        "groups_checked": len(logo_rows),
        "min_delta_mean_accuracy": min(r["delta_mean_accuracy"] for r in logo_rows),
        "max_delta_mean_accuracy": max(r["delta_mean_accuracy"] for r in logo_rows),
        "min_delta_mean_macro_f1": min(r["delta_mean_macro_f1"] for r in logo_rows),
        "max_delta_mean_macro_f1": max(r["delta_mean_macro_f1"] for r in logo_rows),
        "acc_sign_reversals": [r["omitted_group"] for r in logo_rows if r["acc_sign_reversal"]],
        "f1_sign_reversals": [r["omitted_group"] for r in logo_rows if r["f1_sign_reversal"]],
        "criterion_flips": [r["omitted_group"] for r in logo_rows if r["criterion_flip"]],
        "per_group": logo_rows,
    }

    # Summary CSV
    sum_buf = io.StringIO()
    sum_fields = [
        "arm",
        "seed",
        "run_id",
        "best_epoch",
        "val_correct",
        "val_samples",
        "val_accuracy",
        "val_macro_f1",
        "bad_called_good",
        "true_bad_total",
        "bad_called_good_rate",
        "good_called_bad",
        "true_good_total",
        "good_called_bad_rate",
    ]
    sw = csv.DictWriter(sum_buf, fieldnames=sum_fields)
    sw.writeheader()
    for arm_name, sc_map, info_map in (
        ("seedra_orig_in12k", ref_sc, refs_info),
        ("seedra_dinov3_tiny", new_sc, new_info),
    ):
        for sd in SEEDS:
            s = sc_map[sd]
            inf = info_map[sd]
            sw.writerow(
                {
                    "arm": arm_name,
                    "seed": sd,
                    "run_id": inf["run_id"],
                    "best_epoch": inf["best_epoch"],
                    "val_correct": s["correct"],
                    "val_samples": s["samples"],
                    "val_accuracy": s["accuracy"],
                    "val_macro_f1": s["macro_f1"],
                    "bad_called_good": s["bad_called_good"],
                    "true_bad_total": s["true_bad_total"],
                    "bad_called_good_rate": s["bad_called_good_rate"],
                    "good_called_bad": s["good_called_bad"],
                    "true_good_total": s["true_good_total"],
                    "good_called_bad_rate": s["good_called_bad_rate"],
                }
            )
    for arm_name, agg in (("seedra_orig_in12k", ref_agg), ("seedra_dinov3_tiny", new_agg)):
        sw.writerow(
            {
                "arm": arm_name,
                "seed": "mean",
                "run_id": "",
                "best_epoch": "",
                "val_correct": "",
                "val_samples": TARGET_VAL,
                "val_accuracy": agg["mean_accuracy"],
                "val_macro_f1": agg["mean_macro_f1"],
                "bad_called_good": agg["mean_bad_called_good"],
                "true_bad_total": 250,
                "bad_called_good_rate": agg["mean_bad_called_good_rate"],
                "good_called_bad": agg["mean_good_called_bad"],
                "true_good_total": 507,
                "good_called_bad_rate": agg["mean_good_called_bad_rate"],
            }
        )
        sw.writerow(
            {
                "arm": arm_name,
                "seed": "sd",
                "run_id": "",
                "best_epoch": "",
                "val_correct": "",
                "val_samples": TARGET_VAL,
                "val_accuracy": agg["sd_accuracy"],
                "val_macro_f1": agg["sd_macro_f1"],
                "bad_called_good": agg["sd_bad_called_good"],
                "true_bad_total": 250,
                "bad_called_good_rate": agg["sd_bad_called_good_rate"],
                "good_called_bad": agg["sd_good_called_bad"],
                "true_good_total": 507,
                "good_called_bad_rate": agg["sd_good_called_bad_rate"],
            }
        )
    with runs.atomic(results_root / "summary.csv") as tmp:
        tmp.write_text(sum_buf.getvalue(), encoding="utf-8")

    # Paired full-precision validation predictions CSV (local with sample_id + anonymized for ZIP)
    def _paired_pred_csv(include_raw_ids: bool) -> str:
        fields = [
            *(["sample_id"] if include_raw_ids else []),
            "anon_id",
            "anon_group",
            "truth",
        ]
        for arm_tag in ("orig", "dinov3"):
            for sd in SEEDS:
                fields.append(f"pred_{arm_tag}_s{sd}")
                fields.extend(f"prob_{arm_tag}_s{sd}_{c}" for c in range(8))
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for sid in val_ids:
            row: dict[str, object] = {
                "anon_id": anon_id_by_sid[sid],
                "anon_group": anon_vg_by_id[sid],
                "truth": int(val_truth[sid]),
            }
            if include_raw_ids:
                row["sample_id"] = sid
            for arm_tag, pmap in (("orig", ref_probs), ("dinov3", new_probs)):
                for sd in SEEDS:
                    pv = pmap[sd][sid]
                    row[f"pred_{arm_tag}_s{sd}"] = int(np.argmax(pv))
                    for c in range(8):
                        row[f"prob_{arm_tag}_s{sd}_{c}"] = repr(float(pv[c]))
            w.writerow(row)
        return buf.getvalue()

    with runs.atomic(results_root / "paired_val_predictions.csv") as tmp:
        tmp.write_text(_paired_pred_csv(include_raw_ids=True), encoding="utf-8")

    curves_csv = _collect_learning_curves_csv(refs_info, results_root)
    with runs.atomic(results_root / "learning_curves.csv") as tmp:
        tmp.write_text(curves_csv, encoding="utf-8")

    summary_doc = {
        "schema": 1,
        "study": STUDY_CAMPAIGN_ID,
        "generated_utc": _utc(),
        "disclosure": (
            "Exploratory development-validation study (n=757 across 32 burst groups) following "
            "prior internal testing. External evaluation remains sealed for a later frozen decision. "
            "Subgroup and capture-group diagnostics were never used for checkpoint selection."
        ),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "references": {
            f"seed_{s}": {k: v for k, v in refs_info[s].items() if not k.endswith("_abs")}
            for s in SEEDS
        },
        "dinov3_runs": {f"seed_{s}": new_info[s] for s in SEEDS},
        "per_seed": {
            f"seed_{s}": {
                "orig": {k: v for k, v in ref_sc[s].items() if k != "preds"},
                "dinov3": {k: v for k, v in new_sc[s].items() if k != "preds"},
                "delta_dinov3_minus_orig": per_seed_transitions[f"seed_{s}"],
            }
            for s in SEEDS
        },
        "aggregate_3seed": {
            "orig_in12k": ref_agg,
            "dinov3_tiny": new_agg,
        },
        "development_decision": decision,
        "group_transitions": group_rows,
        "logo_sensitivity": logo_summary,
        "policy_diff": policy_diff,
        "encoder_audit": encoder_audit,
    }
    runs.put_json(results_root / "summary.json", summary_doc)

    # Concise REPORT.md
    lines = [
        "# SEEDRA — DINOv3 ConvNeXt-Tiny Initialization Study (224 px Development Validation)",
        "",
        f"> **Exploratory Development Study:** Single controlled initialization change from `convnext_tiny.in12k_ft_in1k` to `convnext_tiny.dinov3_lvd1689m` (pin `{PINS[ENCODER_KEY].revision}`, SHA-256 `{PINS[ENCODER_KEY].sha256}`, license `{encoder_audit['provenance']['license']}`) under identical Campaign-2 training policy (`{SPLIT_VERSION}`, `3,535` train / `757` val). This is an exploratory development study following prior internal testing; internal test was NOT accessed. Subgroup/group diagnostics were never used for checkpoint selection.",
        "",
        "## 1. Per-Seed & Three-Seed Validation Summary (`n = 757`, true bad = `250`, true good = `507`)",
        "| Arm | Seed | Best Ep | Val Correct / 757 (Acc) | Macro-F1 | Bad→Good / 250 | Good→Bad / 507 | ΔAcc vs Orig | Corr / Lost (Net) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sd in SEEDS:
        r = ref_sc[sd]
        n = new_sc[sd]
        tr = per_seed_transitions[f"seed_{sd}"]
        lines.append(
            f"| Orig SEEDRA (`in12k_ft_in1k`) | {sd} | {refs_info[sd]['best_epoch']} | "
            f"{r['correct']}/757 ({r['accuracy'] * 100:.2f}%) | {r['macro_f1']:.6f} | "
            f"{r['bad_called_good']}/250 ({r['bad_called_good_rate'] * 100:.2f}%) | "
            f"{r['good_called_bad']}/507 ({r['good_called_bad_rate'] * 100:.2f}%) | — | — |"
        )
        lines.append(
            f"| **DINOv3-Tiny SEEDRA** (`dinov3_lvd1689m`) | {sd} | {new_info[sd]['best_epoch']} | "
            f"**{n['correct']}/757 ({n['accuracy'] * 100:.2f}%)** | **{n['macro_f1']:.6f}** | "
            f"{n['bad_called_good']}/250 ({n['bad_called_good_rate'] * 100:.2f}%) | "
            f"{n['good_called_bad']}/507 ({n['good_called_bad_rate'] * 100:.2f}%) | "
            f"`{tr['delta_accuracy'] * 100:+.2f} pp` | +{tr['corrected']} / −{tr['lost']} ({tr['net']:+d}) |"
        )
    lines.extend(
        [
            f"| **Orig SEEDRA Mean ± SD** | 42–44 | — | **{ref_agg['mean_accuracy'] * 100:.4f}% ± {ref_agg['sd_accuracy'] * 100:.2f}%** | **{ref_agg['mean_macro_f1']:.6f} ± {ref_agg['sd_macro_f1']:.4f}** | **{ref_agg['mean_bad_called_good_rate'] * 100:.2f}% ± {ref_agg['sd_bad_called_good_rate'] * 100:.2f}%** | {ref_agg['mean_good_called_bad_rate'] * 100:.2f}% ± {ref_agg['sd_good_called_bad_rate'] * 100:.2f}% | — | — |",
            f"| **DINOv3-Tiny Mean ± SD** | 42–44 | — | **{new_agg['mean_accuracy'] * 100:.4f}% ± {new_agg['sd_accuracy'] * 100:.2f}%** | **{new_agg['mean_macro_f1']:.6f} ± {new_agg['sd_macro_f1']:.4f}** | **{new_agg['mean_bad_called_good_rate'] * 100:.2f}% ± {new_agg['sd_bad_called_good_rate'] * 100:.2f}%** | {new_agg['mean_good_called_bad_rate'] * 100:.2f}% ± {new_agg['sd_good_called_bad_rate'] * 100:.2f}% | **`{d_mean_acc * 100:+.4f} pp`** | — |",
            "",
            "## 2. Locked Development Decision Criteria (Unrounded) & Progress Toward 92%",
            f"- **Criterion 1 (Mean Acc Δ ≥ +2.00 pp):** **`{'PASS' if crit_acc else 'FAIL'}`** (`{d_mean_acc * 100:+.4f} pp`: `{new_agg['mean_accuracy'] * 100:.4f}%` vs `{ref_agg['mean_accuracy'] * 100:.4f}%`).",
            f"- **Criterion 2 (No decrease in Mean Macro-F1):** **`{'PASS' if crit_f1 else 'FAIL'}`** (`{d_mean_f1:+.6f}`: `{new_agg['mean_macro_f1']:.6f}` vs `{ref_agg['mean_macro_f1']:.6f}`).",
            f"- **Criterion 3 (No increase in Mean Defective→Good Rate):** **`{'PASS' if crit_fgr else 'FAIL'}`** (`{d_mean_fgr * 100:+.4f} pp`: `{new_agg['mean_bad_called_good_rate'] * 100:.2f}%` vs `{ref_agg['mean_bad_called_good_rate'] * 100:.2f}%`).",
            f"- **Overall Development Gate:** **`{'PASS' if decision['all_three_passed'] else 'FAIL'}`**.",
            f"- **Progress toward 92% mean accuracy (reported separately):** `{'REACHED' if decision['reaches_92pct_mean_accuracy'] else 'NOT REACHED'}` (`{new_agg['mean_accuracy'] * 100:.4f}%`, gap `{decision['gap_to_92pct_mean_accuracy'] * 100:+.4f} pp` to 92.00%).",
            "",
            "## 3. Mean Per-Class Recall (%, 3-Seed Mean ± SD)",
            "| Class | Support | Orig SEEDRA Recall | DINOv3-Tiny SEEDRA Recall | Δ Recall |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    vocab_joint = vocabulary()["joint"]
    for c in range(8):
        sup = ref_sc[42]["per_class"][str(c)]["support"]
        ro = ref_agg["per_class_recall"][str(c)]
        rn = new_agg["per_class_recall"][str(c)]
        lines.append(
            f"| `c{c}` {vocab_joint[c]} | {sup} | {ro['mean'] * 100:.2f}% ± {ro['sd'] * 100:.2f}% | "
            f"{rn['mean'] * 100:.2f}% ± {rn['sd'] * 100:.2f}% | `{(rn['mean'] - ro['mean']) * 100:+.2f} pp` |"
        )

    lines.extend(
        [
            "",
            "## 4. Capture-Group Net Changes & Leave-One-Group-Out (LOGO) Sensitivity (`32` Val Groups)",
            f"- **LOGO ΔMean Acc range:** `[{logo_summary['min_delta_mean_accuracy'] * 100:+.4f}, {logo_summary['max_delta_mean_accuracy'] * 100:+.4f}] pp` | **Acc sign reversals:** `{logo_summary['acc_sign_reversals'] or 'none'}`",
            f"- **LOGO ΔMean Macro-F1 range:** `[{logo_summary['min_delta_mean_macro_f1']:+.6f}, {logo_summary['max_delta_mean_macro_f1']:+.6f}]` | **Macro-F1 sign reversals:** `{logo_summary['f1_sign_reversals'] or 'none'}`",
            f"- **LOGO development-criterion flips:** `{logo_summary['criterion_flips'] or 'none'}`",
            "",
            "| Anon Group | Class | n | 3-Seed Corr / Lost (Net) | s42 / s43 / s44 Net |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for g in sorted(group_rows, key=lambda x: -abs(int(x["pooled_3seed_net"]))):
        if g["pooled_3seed_corrected"] == 0 and g["pooled_3seed_lost"] == 0:
            continue
        lines.append(
            f"| `{g['anon_group']}` | c{g['true_class']} | {g['n']} | "
            f"+{g['pooled_3seed_corrected']} / −{g['pooled_3seed_lost']} ({g['pooled_3seed_net']:+d}) | "
            f"{g['s42_net']:+d} / {g['s43_net']:+d} / {g['s44_net']:+d} |"
        )

    lines.extend(
        [
            "",
            "## 5. Reproduction",
            "```bash",
            "python scripts/studies/seedra_dinov3_tiny.py --dry-run",
            "python scripts/studies/seedra_dinov3_tiny.py",
            "```",
        ]
    )
    report_text = _scrub("\n".join(lines) + "\n", root)
    with runs.atomic(results_root / "REPORT.md") as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Package sanitized review ZIP
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    git_info, git_diff = _git_provenance(root)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": sum_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "learning_curves.csv": curves_csv.encode("utf-8"),
        "experiment_spec.json": _scrub(canonical(spec_doc), root).encode("utf-8"),
        "predictions/paired_val_predictions_anon.csv": _paired_pred_csv(
            include_raw_ids=False
        ).encode("utf-8"),
        "code/seedra_dinov3_tiny.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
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

    # Strict sanitization verification: zero test IDs anywhere, zero raw IDs or raw group IDs in outputs
    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"review ZIP verification failed: {zchk['errors']}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        for name in zf.namelist():
            if name.startswith(("code/", "provenance/")):
                continue
            txt = zf.read(name).decode("utf-8", errors="replace")
            for raw_id in all_raw_ids:
                if raw_id in txt:
                    raise RuntimeError(f"raw sample_id {raw_id} leaked in ZIP entry {name}")
            for raw_g in val_groups:
                if raw_g in txt:
                    raise RuntimeError(f"raw group ID {raw_g} leaked in ZIP entry {name}")

    return {
        "report": _rel(results_root / "REPORT.md", root),
        "summary_csv": _rel(results_root / "summary.csv", root),
        "summary_json": _rel(results_root / "summary.json", root),
        "review_zip": _rel(out_zip, root),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
        "development_decision": decision,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/seedra_dinov3_tiny.py",
        description="Opt-in 3-seed (42, 43, 44) 224 px SEEDRA study with timm/convnext_tiny.dinov3_lvd1689m.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only verification of plan, 3 references, policy diff, encoder pin, and slot guards",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run dry-run checks plus official timm parity and scratch gradient/restore verification",
    )
    parser.add_argument(
        "--cpu-preflight",
        action="store_true",
        help="Force CPU mode during --preflight (useful if GPU is busy with another job)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild report and review ZIP from completed fits without launching training",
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

    # 1. Verify frozen v4 split & native cache (development train/val ONLY; never load test images!)
    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(root)
    if split_fp != SPLIT_FINGERPRINT:
        raise RuntimeError(f"split fingerprint mismatch: {split_fp} != {SPLIT_FINGERPRINT}")
    index_fp = fingerprint(index)
    if index_fp != NATIVE_INDEX_SHA256:
        raise RuntimeError(f"native index SHA-256 mismatch: {index_fp} != {NATIVE_INDEX_SHA256}")
    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    test_ids = {s for s, p in mapping.items() if p == "test"}
    if len(train_ids) != TARGET_TRAIN or len(val_ids) != TARGET_VAL:
        raise RuntimeError(f"unexpected train/val counts: {len(train_ids)}/{len(val_ids)}")
    all_raw_ids = set(train_ids) | set(val_ids) | test_ids

    # 2. Verify pinned DINOv3 Tiny weights, 3 original SEEDRA references, policy diff, and slot guards
    wchk = check_encoder_weights(root, ENCODER_KEY, verify_hash=True)
    refs_info, ref_probs, val_truth, ref_summary = verify_original_references(root, val_ids)
    policy_diff = build_policy_diff(root, refs_info)
    slots = {
        sd: _check_new_slot_status(
            root,
            sd,
            models_root=models_root,
            results_root=results_root,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index_fp=index_fp,
        )
        for sd in SEEDS
    }
    guard_errors = [
        f"seed {sd}: {st['guard_error']}" for sd, st in slots.items() if not st["guard_ok"]
    ]

    spec_doc = {
        "schema": 1,
        "study": STUDY_CAMPAIGN_ID,
        "model_key": MODEL_KEY,
        "encoder_key": ENCODER_KEY,
        "timm_weights": ALL_ENCODERS[ENCODER_KEY].weights,
        "weights_revision": PINS[ENCODER_KEY].revision,
        "weights_sha256": PINS[ENCODER_KEY].sha256,
        "seeds": list(SEEDS),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "native_index_sha256": index_fp,
        "train_samples": TARGET_TRAIN,
        "val_samples": TARGET_VAL,
        "test_accessed": False,
        "reference_retrains": 0,
        "new_fits_planned": len(SEEDS),
        "code_digest": code_digest(root),
        "policy_diff": policy_diff,
        "reference_runs": {
            f"seed_{s}": {
                "run_id": refs_info[s]["run_id"],
                "best_epoch": refs_info[s]["best_epoch"],
                "best_sha256": refs_info[s]["best_sha256"],
                "val_correct": refs_info[s]["val_correct"],
                "bad_called_good": refs_info[s]["bad_called_good"],
            }
            for s in SEEDS
        },
        "reference_means_verified": ref_summary,
        "development_criteria": {
            "min_mean_accuracy_gain": DEV_GAIN_MIN_ACC,
            "min_mean_macro_f1_gain": 0.0,
            "max_mean_bad_called_good_rate_gain": 0.0,
            "aspirational_accuracy_reported_separately": ASPIRATIONAL_ACC,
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

    if args.dry_run or args.preflight:
        enc_audit = verify_encoder_and_readout_parity(root)
        scratch = (
            run_scratch_gradient_and_restore_check(root, use_cuda=not args.cpu_preflight)
            if args.preflight
            else None
        )
        print(
            json.dumps(
                {
                    "mode": "preflight" if args.preflight else "dry_run",
                    "writes": False,
                    "ready": bool(
                        wchk["available"]
                        and not guard_errors
                        and policy_diff["effective_training_policy_identical_across_all_3_seeds"]
                    ),
                    "launch_command": "python scripts/studies/seedra_dinov3_tiny.py",
                    "new_runs_planned": len(SEEDS),
                    "reference_retrains": 0,
                    "test_evaluations": 0,
                    "guard_errors": guard_errors,
                    "encoder_weights": wchk,
                    "slots": slots,
                    "reference_means": ref_summary,
                    "policy_diff": policy_diff,
                    "encoder_and_readout_parity": enc_audit,
                    **({"scratch_gradient_and_restore": scratch} if scratch is not None else {}),
                },
                indent=2,
            )
        )
        return 0

    if guard_errors:
        raise SystemExit("error: slot guard failed: " + "; ".join(guard_errors))
    if not wchk["available"] and not args.report_only:
        raise SystemExit(f"error: missing pinned weights: {wchk['fetch_command']}")

    spec = get_model_spec(MODEL_KEY, include_controls=True)
    enc_audit = verify_encoder_and_readout_parity(root)

    if not args.report_only:
        pf = preflight(root, selected_specs=[spec], require_gpu=True, verify_weight_hashes=True)
        if not pf["ok"]:
            raise SystemExit(f"error: CUDA preflight failed: {pf['errors']}")

    results_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(results_root / ".dinov3_tiny.lock"), timeout=0):
        runs.put_json(
            results_root / "experiment_spec.json", {**spec_doc, "encoder_audit": enc_audit}
        )

        bp_locked = {
            "batch": DEFAULT_BATCH,
            "accumulation": DEFAULT_ACCUM,
            "effective_batch": DEFAULT_EFFECTIVE_BATCH,
            "locked_campaign2_policy": True,
        }
        if not args.report_only:
            for idx, sd in enumerate(SEEDS, 1):
                m_base = models_root / f"seed_{sd}"
                r_base = results_root / f"seed_{sd}"
                r_base.mkdir(parents=True, exist_ok=True)
                runs.put_json(
                    r_base / "batch_policy.json",
                    {
                        "schema": 1,
                        "effective_batch": DEFAULT_EFFECTIVE_BATCH,
                        "models": {MODEL_KEY: bp_locked},
                    },
                )
                tr_res = train_model(
                    root,
                    spec,
                    policy=_study_policy(sd),
                    rows=rows,
                    mapping=mapping,
                    manifest_sha=manifest_sha,
                    split_fp=split_fp,
                    index=index,
                    batch_entry=bp_locked,
                    queue_index=idx,
                    queue_total=len(SEEDS),
                    allow_weights=True,
                    models_base=m_base,
                    results_base=r_base,
                    campaign_id=STUDY_CAMPAIGN_ID,
                )
                vm_p = r_base / MODEL_KEY / "val_metrics.json"
                best_p = m_base / MODEL_KEY / "checkpoints/best.pt"
                skip_eval = (
                    tr_res.get("status") == "already completed"
                    and vm_p.is_file()
                    and best_p.is_file()
                    and json.loads(vm_p.read_text(encoding="utf-8")).get("best_sha256")
                    == file_hash(best_p)
                )
                if not skip_eval:
                    evaluate_model_val(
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
                        refresh_hf=True,
                    )

        # Verify all 3 completed fits & load full-precision validation records
        new_probs: dict[int, dict[str, np.ndarray]] = {}
        new_info: dict[int, dict[str, object]] = {}
        val_id_set = set(val_ids)
        for sd in SEEDS:
            rdir = results_root / f"seed_{sd}" / MODEL_KEY
            mdir = models_root / f"seed_{sd}" / MODEL_KEY
            st_check = _check_new_slot_status(
                root,
                sd,
                models_root=models_root,
                results_root=results_root,
                manifest_sha=manifest_sha,
                split_fp=split_fp,
                index_fp=index_fp,
            )
            if not st_check["guard_ok"] or st_check["status"] != "completed":
                raise SystemExit(f"error: seed {sd} not completed cleanly: {st_check}")
            meta = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
            st = json.loads((rdir / "state.json").read_text(encoding="utf-8"))
            pm, tr, _vm = _load_strict_val_records(rdir / "val_metrics.json", val_id_set)
            if tr != val_truth:
                raise SystemExit(f"error: validation truth mismatch at seed {sd}")
            new_probs[sd] = pm
            new_info[sd] = {
                "seed": sd,
                "run_id": meta["id"],
                "best_epoch": int(st["best_epoch"]),
                "best_sha256": file_hash(mdir / "checkpoints/best.pt"),
                "results_dir": str(rdir.relative_to(root)),
                "models_dir": str(mdir.relative_to(root)),
            }

        pkg = build_final_report_and_zip(
            root,
            refs_info=refs_info,
            ref_probs=ref_probs,
            new_probs=new_probs,
            new_info=new_info,
            val_truth=val_truth,
            groups=groups,
            val_ids=val_ids,
            all_raw_ids=all_raw_ids,
            test_ids=test_ids,
            policy_diff=policy_diff,
            encoder_audit=enc_audit,
            spec_doc=spec_doc,
            results_root=results_root,
            out_zip=out_zip,
        )

    print(json.dumps({"status": "completed", **pkg}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
