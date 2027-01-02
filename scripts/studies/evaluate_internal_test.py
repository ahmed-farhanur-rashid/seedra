#!/usr/bin/env python3
"""Authorized single internal test evaluation (classification_v4_burst_70_15_15, n=758) for A, B, C.

Evaluates exactly three frozen 224 px systems using 9 verified completed checkpoints:
  - A (Reference): Equal float64 mean of 3 original SEEDRA (seeds 42, 43, 44) -> joint argmax.
  - B (Primary vs A): On A's predicted licensed Usta (class 2 or 3) only, replace quality using the
    equal float64 mean of 3 lower-LR MaxViTs (1.25e-5, seeds 42-44); bad iff sum(1,3,5,7) > 0.5.
  - C (Exploratory vs A): Identical gate; 2-of-3 majority bad vote of 3 original MaxViTs (2.5e-5).

Preserves RgbDataset's train/val-only guard and leaves outputs/confirmatory/ (v2 ledger/allowlist)
completely untouched. Runs full validation replay, self-tests,
and live 9-checkpoint validation inference parity checks before reading any test image.

Usage:
    python scripts/studies/evaluate_internal_test.py --verify-only   # Val checks + parity only
    python scripts/studies/evaluate_internal_test.py                 # Verify & run authorized test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import time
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
import torch
from filelock import FileLock
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize

from seedra.config import Config
from seedra.data.augment import deterministic_letterbox_rgb, read_native_view_and_fg
from seedra.data.datasets import worker_seed
from seedra.data.offline import record_dir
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
from seedra.models.pins import ALL_ENCODERS
from seedra.models.revised_seedra import RgbModel, get_model_spec
from seedra.schema import ATTRS, canonical, confined, file_hash, fingerprint, joint_id, vocabulary
from seedra.training import runs
from seedra.training.campaign import (
    _git_provenance,
    _scrub,
    campaign2_reference_bases,
    code_digest,
    verify_review_zip,
)
from seedra.training.engine import initialize

# Reuse locked routing functions directly from scripts/studies/maxvit_lr_stability.py
_MLS_SPEC = importlib.util.spec_from_file_location(
    "maxvit_lr_stability", Path(__file__).resolve().parent / "maxvit_lr_stability.py"
)
assert _MLS_SPEC is not None and _MLS_SPEC.loader is not None
_MLS = importlib.util.module_from_spec(_MLS_SPEC)
_MLS_SPEC.loader.exec_module(_MLS)

average_probs_by_id = _MLS.average_probs_by_id
argmax_preds_by_id = _MLS.argmax_preds_by_id
apply_fixed_routing = _MLS.apply_fixed_routing
apply_majority_vote_routing = _MLS.apply_majority_vote_routing
bad_prob_from_vec = _MLS.bad_prob_from_vec

EVAL_STUDY_ID = "seedra_224_internal_test_abc_v4_1"
DEFAULT_RESULTS_REL = "results/ablations/internal_test_224"
DEFAULT_ZIP_REL = "outputs/reviews/seedra-224-internal-test-review.zip"
EXPECTED_TEST_GROUPS = 27
EXPECTED_TEST_ID_FP = "9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc"
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42
TARGET_92_MIN_CORRECT = 698  # ceil(0.92 * 758) = 698 (92.08%)


# Locked Appendix checkpoint identities
@dataclass(frozen=True)
class CheckpointSlot:
    family: str  # "A_seedra", "B_maxvit_lowlr", "C_maxvit_orig"
    model_key: str
    seed: int
    run_id: str
    best_epoch: int
    best_sha256: str


LOCKED_CHECKPOINTS: tuple[CheckpointSlot, ...] = (
    CheckpointSlot(
        "A_seedra",
        "seedra",
        42,
        "seedra-bce5033e898d",
        6,
        "ac93f28331d475f25800c75b67a22c3fe84341d0f106214e14086073a3cb527a",
    ),
    CheckpointSlot(
        "A_seedra",
        "seedra",
        43,
        "seedra-f1788758dc3f",
        16,
        "5176087ea9735fb249d014cdde1e7c632532126e020080782b897240c61c7a94",
    ),
    CheckpointSlot(
        "A_seedra",
        "seedra",
        44,
        "seedra-273974f68854",
        12,
        "8c3dce925c4a99fd01a7a5e857441eb1a5efb536b38ccdfad61b4ceaae10074b",
    ),
    CheckpointSlot(
        "B_maxvit_lowlr",
        "maxvit_tiny_tf_224",
        42,
        "maxvit_tiny_tf_224-1e73dd1e3242",
        5,
        "98e2f9826049c15b63ddf86dcc96a058479f20be7949e8848c3655e148aca843",
    ),
    CheckpointSlot(
        "B_maxvit_lowlr",
        "maxvit_tiny_tf_224",
        43,
        "maxvit_tiny_tf_224-6d96cffcb247",
        5,
        "cc708f8dd9279fe19a02e3c4198fdd32704586cf595102d5406b33fbcfe14ce6",
    ),
    CheckpointSlot(
        "B_maxvit_lowlr",
        "maxvit_tiny_tf_224",
        44,
        "maxvit_tiny_tf_224-2a4f2380a7ed",
        3,
        "01615aaa5dba13aa9108e7fcb575edd86b0567d9b31ce1582cc6908eb686b5f6",
    ),
    CheckpointSlot(
        "C_maxvit_orig",
        "maxvit_tiny_tf_224",
        42,
        "maxvit_tiny_tf_224-a99bd88517ec",
        5,
        "5f05b6c2c53aec56d4d9674185830d48acd3a1a621b7a2296bcd64f4328dd7ed",
    ),
    CheckpointSlot(
        "C_maxvit_orig",
        "maxvit_tiny_tf_224",
        43,
        "maxvit_tiny_tf_224-f7347d68e297",
        2,
        "d4acd72fe97ec43157815fc989361502a19ccfb51805db0f808e8ef5c15b8e55",
    ),
    CheckpointSlot(
        "C_maxvit_orig",
        "maxvit_tiny_tf_224",
        44,
        "maxvit_tiny_tf_224-779907ed321f",
        11,
        "9ca3fd8895086e91c6388590d831d1cdb092973ea6c3b60a6018319691dde100",
    ),
)

# Locked Section 2 validation targets
EXPECTED_VAL_ABC: dict[str, dict[str, object]] = {
    "A": {"correct": 677, "f1_disp": "0.8782122613", "fg": 18, "fb": 54},
    "B": {"correct": 702, "f1_disp": "0.9120910713", "fg": 27, "fb": 20},
    "C": {"correct": 705, "f1_disp": "0.9150851281", "fg": 20, "fb": 24},
}
EXPECTED_VAL_ROUTED = 233
EXPECTED_VAL_UNROUTED = 524


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _slot_label(slot: CheckpointSlot) -> str:
    return f"{slot.family}_s{slot.seed}"


def _resolve_checkpoint_dirs(root: Path, slot: CheckpointSlot) -> tuple[Path, Path]:
    """Locate (hf_model_dir, results_dir) for each locked checkpoint, resolving moved main/ paths."""
    c2_m, c2_r = campaign2_reference_bases(root)
    if slot.family == "A_seedra":
        if slot.seed == 42:
            return c2_m / "seedra", c2_r / "seedra"
        return (
            confined(root, f"models/ablations/verification_224/seed_{slot.seed}/seedra"),
            confined(root, f"results/ablations/verification_224/seed_{slot.seed}/seedra"),
        )
    if slot.family == "B_maxvit_lowlr":
        return (
            confined(
                root,
                f"models/ablations/maxvit_lr_stability_224/seed_{slot.seed}/maxvit_tiny_tf_224",
            ),
            confined(
                root,
                f"results/ablations/maxvit_lr_stability_224/seed_{slot.seed}/maxvit_tiny_tf_224",
            ),
        )
    if slot.family == "C_maxvit_orig":
        if slot.seed == 42:
            return c2_m / "maxvit_tiny_tf_224", c2_r / "maxvit_tiny_tf_224"
        return (
            confined(
                root, f"models/ablations/maxvit_replication_224/seed_{slot.seed}/maxvit_tiny_tf_224"
            ),
            confined(
                root,
                f"results/ablations/maxvit_replication_224/seed_{slot.seed}/maxvit_tiny_tf_224",
            ),
        )
    raise ValueError(f"unknown family: {slot.family!r}")


def verify_all_nine_checkpoints(
    root: Path, *, expected_val_ids: set[str]
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, np.ndarray]], dict[str, int]]:
    """Strictly verify all 9 Appendix checkpoints and load their saved validation probabilities."""
    verified: dict[str, dict[str, object]] = {}
    val_probs: dict[str, dict[str, np.ndarray]] = {}
    truth_ref: dict[str, int] | None = None
    expected_vocab = vocabulary()

    for slot in LOCKED_CHECKPOINTS:
        lbl = _slot_label(slot)
        mdir, rdir = _resolve_checkpoint_dirs(root, slot)
        best_pt = mdir / "checkpoints/best.pt"
        for req in (
            rdir / "metadata.json",
            rdir / "state.json",
            rdir / "artifacts.json",
            rdir / "val_metrics.json",
            best_pt,
        ):
            if not req.is_file():
                raise RuntimeError(f"{lbl}: missing required artifact {req}")

        meta = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
        st = json.loads((rdir / "state.json").read_text(encoding="utf-8"))
        arts = json.loads((rdir / "artifacts.json").read_text(encoding="utf-8"))
        vm = json.loads((rdir / "val_metrics.json").read_text(encoding="utf-8"))
        ident = meta.get("identity", {})
        tr_cfg = ident.get("config", {}).get("training", {})
        dt_cfg = ident.get("config", {}).get("data", {})

        if st.get("status") != "completed":
            raise RuntimeError(f"{lbl}: state not completed ({st.get('status')!r})")
        if meta.get("id") != slot.run_id:
            raise RuntimeError(f"{lbl}: run_id {meta.get('id')!r} != {slot.run_id!r}")
        if meta.get("key") != slot.model_key:
            raise RuntimeError(f"{lbl}: model_key {meta.get('key')!r} != {slot.model_key!r}")
        if int(tr_cfg.get("seed", -1)) != slot.seed:
            raise RuntimeError(f"{lbl}: seed {tr_cfg.get('seed')} != {slot.seed}")
        if int(st.get("best_epoch", -1)) != slot.best_epoch:
            raise RuntimeError(f"{lbl}: best_epoch {st.get('best_epoch')} != {slot.best_epoch}")
        if dt_cfg.get("size") != 224 or dt_cfg.get("cache_version") != "native_union_v1":
            raise RuntimeError(
                f"{lbl}: unexpected size/cache {dt_cfg.get('size')}/{dt_cfg.get('cache_version')}"
            )
        if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
            raise RuntimeError(f"{lbl}: split_fingerprint mismatch")
        if ident.get("native_cache") != NATIVE_INDEX_SHA256:
            raise RuntimeError(f"{lbl}: native_cache mismatch")

        actual_sha = file_hash(best_pt)
        if actual_sha != slot.best_sha256:
            raise RuntimeError(f"{lbl}: best.pt SHA-256 {actual_sha} != {slot.best_sha256}")
        if arts.get("best") != slot.best_sha256 or vm.get("best_sha256") != slot.best_sha256:
            raise RuntimeError(f"{lbl}: artifacts/val_metrics best_sha256 mismatch")
        if vm.get("split_fingerprint") != SPLIT_FINGERPRINT:
            raise RuntimeError(f"{lbl}: val_metrics split_fingerprint mismatch")
        if vm.get("vocabulary") != expected_vocab:
            raise RuntimeError(f"{lbl}: val_metrics vocabulary mismatch")

        pm, tr = _load_strict_prob_map(
            vm.get("records", []), expected_val_ids, source=f"{lbl}/val_metrics.json"
        )
        if truth_ref is None:
            truth_ref = tr
        elif tr != truth_ref:
            raise RuntimeError(f"{lbl}: validation truth labels disagree with earlier checkpoints")

        val_probs[lbl] = pm
        verified[lbl] = {
            "family": slot.family,
            "model_key": slot.model_key,
            "seed": slot.seed,
            "run_id": slot.run_id,
            "best_epoch": slot.best_epoch,
            "best_sha256": actual_sha,
            "backbone_lr": float(tr_cfg["backbone_lr"]),
            "head_lr": float(tr_cfg["lr"]),
            "batch": int(tr_cfg["batch"]),
            "precision": str(tr_cfg["precision"]),
            "results_dir": str(rdir.relative_to(root)),
            "models_dir": str(mdir.relative_to(root)),
            "best_pt_abs": str(best_pt),
            "metadata_abs": str(rdir / "metadata.json"),
            "val_metrics_abs": str(rdir / "val_metrics.json"),
        }

    assert truth_ref is not None
    return verified, val_probs, truth_ref


def _load_strict_prob_map(
    records: list[dict[str, object]], expected_ids: set[str], *, source: str
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Strict 1:1 sample_id loader rejecting omissions, duplicates, non-finite or malformed vectors."""
    probs: dict[str, np.ndarray] = {}
    truth: dict[str, int] = {}
    for rec in records:
        if "sample_id" not in rec or "probability" not in rec or "truth" not in rec:
            raise ValueError(f"malformed record in {source}")
        sid = str(rec["sample_id"])
        if sid in probs:
            raise ValueError(f"duplicate sample_id {sid} in {source}")
        raw_p = rec["probability"]
        if not isinstance(raw_p, list) or len(raw_p) != 8:
            raise ValueError(f"malformed probability vector for {sid} in {source}")
        p = np.asarray(raw_p, dtype=np.float64)
        if p.shape != (8,) or not np.isfinite(p).all() or (p < 0.0).any():
            raise ValueError(f"non-finite or negative probability for {sid} in {source}")
        if not abs(float(p.sum()) - 1.0) <= 1e-3:
            raise ValueError(f"probability vector does not sum to 1 for {sid} in {source}")
        probs[sid] = p
        truth[sid] = int(rec["truth"])
    if set(probs) != expected_ids:
        raise ValueError(
            f"sample_id mismatch in {source}: missing={len(expected_ids - set(probs))}, "
            f"extra={len(set(probs) - expected_ids)}"
        )
    return probs, truth


def form_systems_abc(
    probs_by_slot: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, object]]:
    """Form A, B, and C strictly from probabilities keyed by sample_id (ZERO truth/metadata access)."""
    p_a = average_probs_by_id([probs_by_slot[f"A_seedra_s{s}"] for s in (42, 43, 44)])
    p_b_spec = average_probs_by_id([probs_by_slot[f"B_maxvit_lowlr_s{s}"] for s in (42, 43, 44)])
    p_c_specs = [probs_by_slot[f"C_maxvit_orig_s{s}"] for s in (42, 43, 44)]

    pred_a = argmax_preds_by_id(p_a)
    pred_b, gate_b = apply_fixed_routing(p_a, p_b_spec)
    pred_c, gate_c = apply_majority_vote_routing(p_a, p_c_specs)

    # Assert strict gate, crop/license, and non-routed invariants before touching any ground truth!
    assert gate_b == gate_c, "B and C gates must be identical"
    for sid in sorted(pred_a):
        a_c = pred_a[sid]
        if gate_b[sid]:
            assert a_c in (2, 3), f"routed non-licensed-Usta sample {sid}: A={a_c}"
            assert pred_b[sid] in (2, 3) and pred_c[sid] in (2, 3)
            # Crop & license bits (bits 2 and 1, i.e. c >> 1) must match A identically!
            assert (pred_b[sid] >> 1) == (a_c >> 1) and (pred_c[sid] >> 1) == (a_c >> 1)
        else:
            assert pred_b[sid] == a_c and pred_c[sid] == a_c, f"non-routed sample modified: {sid}"

    return {
        "A": {"preds": pred_a, "routed": dict.fromkeys(pred_a, False), "base_probs": p_a},
        "B": {"preds": pred_b, "routed": gate_b, "spec_probs": p_b_spec},
        "C": {"preds": pred_c, "routed": gate_c},
    }


def score_system(
    preds_by_id: dict[str, int],
    truth_by_id: dict[str, int],
    ids: list[str],
    *,
    routed_by_id: dict[str, bool],
    base_preds_by_id: dict[str, int] | None = None,
) -> dict[str, object]:
    """Compute complete metrics (joint, per-attr, both quality error directions, per-class, 8x8 CM)."""
    y = np.asarray([truth_by_id[s] for s in ids], dtype=int)
    p = np.asarray([preds_by_id[s] for s in ids], dtype=int)
    n = len(ids)
    labels = list(range(8))
    vocab_joint = vocabulary()["joint"]

    correct = int(np.sum(p == y))
    acc = float(correct / n)
    macro_f1 = float(f1_score(y, p, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y, p))

    # Per-attribute accuracies (bits: license=bit2, crop=bit1, quality=bit0)
    attr_acc: dict[str, dict[str, object]] = {}
    for bit, attr in enumerate(reversed(ATTRS)):
        ya = (y >> bit) & 1
        pa = (p >> bit) & 1
        ac = int(np.sum(ya == pa))
        attr_acc[attr] = {"correct": ac, "total": n, "accuracy": float(ac / n)}

    # Quality errors counted EVEN IF crop or license is also wrong (actual denominators!)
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
    cm = confusion_matrix(y, p, labels=labels).tolist()
    routed_n = int(sum(1 for s in ids if routed_by_id[s]))
    changed_n = (
        int(sum(1 for s in ids if preds_by_id[s] != base_preds_by_id[s]))
        if base_preds_by_id is not None
        else 0
    )

    return {
        "samples": n,
        "correct": correct,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "attributes": attr_acc,
        "bad_called_good": bad_as_good,
        "true_bad_total": true_bad,
        "bad_called_good_rate": float(bad_as_good / max(1, true_bad)),
        "good_called_bad": good_as_bad,
        "true_good_total": true_good,
        "good_called_bad_rate": float(good_as_bad / max(1, true_good)),
        "routed_count": routed_n,
        "routed_fraction": float(routed_n / n),
        "changed_vs_A_count": changed_n,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def paired_contrast_with_bootstrap(
    base_preds: dict[str, int],
    new_preds: dict[str, int],
    routed_by_id: dict[str, bool],
    truth_by_id: dict[str, int],
    anon_group_by_id: dict[str, str],
    ids: list[str],
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Paired B-A / C-A transitions, per-group net changes, and 10k class-stratified whole-group bootstrap."""
    y = np.asarray([truth_by_id[s] for s in ids], dtype=int)
    pb = np.asarray([base_preds[s] for s in ids], dtype=int)
    pn = np.asarray([new_preds[s] for s in ids], dtype=int)

    corrected = int(np.sum((pb != y) & (pn == y)))
    lost = int(np.sum((pb == y) & (pn != y)))
    routed_n = int(sum(1 for s in ids if routed_by_id[s]))
    changed_n = int(np.sum(pb != pn))

    # Group structures (each test burst group has a single true class; verify!)
    by_grp: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(ids):
        by_grp[anon_group_by_id[sid]].append(i)

    grp_list = sorted(by_grp.keys())
    grp_class: dict[str, int] = {}
    groups_by_class: dict[int, list[str]] = defaultdict(list)
    per_group_rows: list[dict[str, object]] = []
    wins = losses = ties = 0

    for gid in grp_list:
        idxs = by_grp[gid]
        cls_set = {int(y[i]) for i in idxs}
        dominant_cls = Counter(int(y[i]) for i in idxs).most_common(1)[0][0]
        grp_class[gid] = dominant_cls
        groups_by_class[dominant_cls].append(gid)
        bc = int(np.sum(pb[idxs] == y[idxs]))
        nc = int(np.sum(pn[idxs] == y[idxs]))
        delta = nc - bc
        if delta > 0:
            wins += 1
        elif delta < 0:
            losses += 1
        else:
            ties += 1
        per_group_rows.append(
            {
                "anon_group": gid,
                "true_class": dominant_cls,
                "pure_class": len(cls_set) == 1,
                "n": len(idxs),
                "routed": int(sum(1 for i in idxs if routed_by_id[ids[i]])),
                "changed": int(np.sum(pb[idxs] != pn[idxs])),
                "base_correct": bc,
                "new_correct": nc,
                "delta_correct": delta,
            }
        )

    groups_per_class = {str(c): len(groups_by_class.get(c, [])) for c in range(8)}
    single_group_classes = [c for c in range(8) if len(groups_by_class.get(c, [])) == 1]

    # Precompute per-group sufficient statistics for fast exact 10,000-draw bootstrap (retaining multiplicity!)
    g_n = {g: len(idxs) for g, idxs in by_grp.items()}
    g_cm_b = {
        g: np.bincount(y[idxs] * 8 + pb[idxs], minlength=64).reshape(8, 8)
        for g, idxs in by_grp.items()
    }
    g_cm_n = {
        g: np.bincount(y[idxs] * 8 + pn[idxs], minlength=64).reshape(8, 8)
        for g, idxs in by_grp.items()
    }
    g_true_bad = {g: int(np.sum((y[idxs] & 1) == 1)) for g, idxs in by_grp.items()}
    g_fg_b = {
        g: int(np.sum(((y[idxs] & 1) == 1) & ((pb[idxs] & 1) == 0))) for g, idxs in by_grp.items()
    }
    g_fg_n = {
        g: int(np.sum(((y[idxs] & 1) == 1) & ((pn[idxs] & 1) == 0))) for g, idxs in by_grp.items()
    }

    def _macro_f1_from_cm(cm_arr: np.ndarray) -> float:
        tp = np.diag(cm_arr).astype(np.float64)
        fp = cm_arr.sum(axis=0).astype(np.float64) - tp
        fn = cm_arr.sum(axis=1).astype(np.float64) - tp
        denom = 2.0 * tp + fp + fn
        f1 = np.divide(2.0 * tp, denom, out=np.zeros(8, dtype=np.float64), where=denom > 0)
        return float(f1.mean())

    rng = np.random.default_rng(seed)
    d_acc = np.empty(reps, dtype=np.float64)
    d_f1 = np.empty(reps, dtype=np.float64)
    d_fgr = np.empty(reps, dtype=np.float64)

    class_glists = {c: sorted(groups_by_class[c]) for c in range(8) if groups_by_class.get(c)}
    for r_i in range(reps):
        cm_b = np.zeros((8, 8), dtype=np.int64)
        cm_n = np.zeros((8, 8), dtype=np.int64)
        tot_n = 0
        tot_bad = 0
        fg_b = 0
        fg_n = 0
        for glist in class_glists.values():
            k = len(glist)
            draw_idxs = rng.integers(0, k, size=k)
            for di in draw_idxs:
                g = glist[int(di)]
                cm_b += g_cm_b[g]
                cm_n += g_cm_n[g]
                tot_n += g_n[g]
                tot_bad += g_true_bad[g]
                fg_b += g_fg_b[g]
                fg_n += g_fg_n[g]
        acc_b = float(np.trace(cm_b) / tot_n)
        acc_n = float(np.trace(cm_n) / tot_n)
        d_acc[r_i] = acc_n - acc_b
        d_f1[r_i] = _macro_f1_from_cm(cm_n) - _macro_f1_from_cm(cm_b)
        d_fgr[r_i] = (fg_n / tot_bad) - (fg_b / tot_bad)

    # Observed point deltas
    obs_acc_d = float(np.mean(pn == y) - np.mean(pb == y))
    obs_f1_d = float(
        f1_score(y, pn, labels=list(range(8)), average="macro", zero_division=0)
        - f1_score(y, pb, labels=list(range(8)), average="macro", zero_division=0)
    )
    tb = int(np.sum((y & 1) == 1))
    obs_fgr_d = float(
        (
            int(np.sum(((y & 1) == 1) & ((pn & 1) == 0)))
            - int(np.sum(((y & 1) == 1) & ((pb & 1) == 0)))
        )
        / max(1, tb)
    )

    changed_groups = [r for r in per_group_rows if r["delta_correct"] != 0]
    pos_groups = [r for r in changed_groups if r["delta_correct"] > 0]
    max_pos_share = (
        float(
            max(r["delta_correct"] for r in pos_groups)
            / max(1, sum(r["delta_correct"] for r in pos_groups))
        )
        if pos_groups
        else 0.0
    )

    return {
        "routed_count": routed_n,
        "changed_count": changed_n,
        "corrected": corrected,
        "lost": lost,
        "net_correct": corrected - lost,
        "groups_total": len(grp_list),
        "group_wins": wins,
        "group_losses": losses,
        "group_ties": ties,
        "groups_per_class": groups_per_class,
        "single_group_classes": single_group_classes,
        "positive_gain_single_group_share": round(max_pos_share, 4),
        "changed_groups": changed_groups,
        "all_groups": per_group_rows,
        "bootstrap": {
            "method": "paired_class_stratified_whole_group_with_replacement_retain_multiplicity",
            "reps": reps,
            "seed": seed,
            "accuracy_delta_observed": obs_acc_d,
            "accuracy_delta_ci95": [
                float(np.percentile(d_acc, 2.5)),
                float(np.percentile(d_acc, 97.5)),
            ],
            "macro_f1_delta_observed": obs_f1_d,
            "macro_f1_delta_ci95": [
                float(np.percentile(d_f1, 2.5)),
                float(np.percentile(d_f1, 97.5)),
            ],
            "bad_called_good_rate_delta_observed": obs_fgr_d,
            "bad_called_good_rate_delta_ci95": [
                float(np.percentile(d_fgr, 2.5)),
                float(np.percentile(d_fgr, 97.5)),
            ],
        },
    }


# ---------------------------------------------------------------------------
# Dedicated v4 deterministic eval loader (keeps RgbDataset train/val-only guard intact!)
# ---------------------------------------------------------------------------


class _DeterministicEvalDataset(Dataset):
    """Deterministic 224 px cropped-RGB evaluator (with exact original fallback on invalid masks)."""

    def __init__(
        self,
        root: Path,
        cfg: Config,
        rows: list[dict[str, object]],
        index: dict[str, object],
        *,
        expected_ids: frozenset[str],
        partition_label: str,
    ) -> None:
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.rows = sorted(rows, key=lambda r: str(r["sample_id"]))
        row_ids = [str(r["sample_id"]) for r in self.rows]
        if len(row_ids) != len(set(row_ids)):
            raise ValueError(f"duplicate sample_id in {partition_label} rows")
        if frozenset(row_ids) != expected_ids:
            raise ValueError(f"{partition_label} row IDs do not match locked expected_ids")
        self.index = index
        self.spec = ALL_ENCODERS[cfg.model.name]
        self.partition_label = partition_label

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, object]:
        row = self.rows[i]
        sid = str(row["sample_id"])
        attrs = self.cfg.model.attributes
        rec_path = record_dir(self.root, self.cfg.data.cache_version) / f"{sid}.json"
        rec_meta = json.loads(rec_path.read_text(encoding="utf-8"))
        mask_valid = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
        if mask_valid:
            actual_view = "cropped"
            native_key = "cropped"
            view_fallback = False
        else:
            actual_view = "original"
            native_key = "uncropped"
            view_fallback = True

        img, _fg_u8, rec = read_native_view_and_fg(
            self.root, self.cfg.data.cache_version, row, self.index, native_key
        )
        rgb_u8, content_np = deterministic_letterbox_rgb(
            img, self.cfg.data.size, self.spec.interpolation
        )
        x = normalize(
            torch.from_numpy(np.array(rgb_u8, copy=True)).permute(2, 0, 1).float() / 255.0,
            self.spec.mean,
            self.spec.std,
        )
        return {
            "image": x,
            "content": torch.from_numpy(content_np).unsqueeze(0),
            "sample_id": sid,
            "joint": joint_id([row[a] for a in attrs], attrs),
            "actual_view": actual_view,
            "view_fallback": bool(view_fallback),
            "fallback": str(rec["reason"]),
        }


def infer_checkpoint_deterministic(
    root: Path,
    slot: CheckpointSlot,
    slot_meta: dict[str, object],
    rows: list[dict[str, object]],
    index: dict[str, object],
    *,
    expected_ids: frozenset[str],
    partition_label: str,
) -> dict[str, object]:
    """Run exact evaluate_model_val-equivalent inference for one frozen checkpoint."""
    meta = json.loads(Path(str(slot_meta["metadata_abs"])).read_text(encoding="utf-8"))
    cfg = Config.model_validate(meta["identity"]["config"])
    model_spec = get_model_spec(slot.model_key)
    best_pt = Path(str(slot_meta["best_pt_abs"]))

    initialize(cfg)
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    if "epoch" in ck and int(ck["epoch"]) != slot.best_epoch:
        raise RuntimeError(
            f"{_slot_label(slot)}: checkpoint epoch {ck['epoch']} != expected {slot.best_epoch}"
        )
    model = (
        RgbModel(cfg, model_spec, allow_weights=False, restore=True).to(cfg.training.device).eval()
    )
    model.load_state_dict(ck["model"], strict=True)

    ds = _DeterministicEvalDataset(
        root, cfg, rows, index, expected_ids=expected_ids, partition_label=partition_label
    )
    workers = int(cfg.training.workers)
    loader = DataLoader(
        ds,
        batch_size=int(cfg.training.batch),
        shuffle=False,
        num_workers=workers,
        multiprocessing_context="spawn" if workers > 0 else None,
        persistent_workers=False,
        pin_memory=(cfg.training.device == "cuda"),
        worker_init_fn=worker_seed,
    )

    records: list[dict[str, object]] = []
    fallback_count = 0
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
                    out, _ = model(x, c, return_aux=True)
                else:
                    out = model(x, c)
            probs = probabilities(out, cfg.model.attributes)
            for i in range(len(x)):
                vf = bool(b["view_fallback"][i])
                if vf:
                    fallback_count += 1
                records.append(
                    {
                        "sample_id": str(b["sample_id"][i]),
                        "truth": int(b["joint"][i]),
                        "prediction": int(probs["prediction"][i]),
                        "probability": probs["joint"][i].tolist(),
                        "heads": {a: v[i].tolist() for a, v in probs["heads"].items()},
                        "actual_view": str(b["actual_view"][i]),
                        "view_fallback": vf,
                        "fallback": str(b["fallback"][i]),
                    }
                )
    elapsed = round(time.perf_counter() - started, 3)
    del model, ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "schema": 1,
        "study": EVAL_STUDY_ID,
        "partition": partition_label,
        "slot": _slot_label(slot),
        "family": slot.family,
        "model_key": slot.model_key,
        "seed": slot.seed,
        "run_id": slot.run_id,
        "best_epoch": slot.best_epoch,
        "best_sha256": slot.best_sha256,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "vocabulary": vocabulary(),
        "samples": len(records),
        "fallback_count": fallback_count,
        "seconds": elapsed,
        "records": records,
    }


def run_pretest_self_tests(
    root: Path,
    val_probs: dict[str, dict[str, np.ndarray]],
    val_truth: dict[str, int],
    val_ids: list[str],
    val_rows: list[dict[str, object]],
    index: dict[str, object],
) -> dict[str, object]:
    """Run all Section 2 validation replay, routing, edge-case, and fallback self-tests."""
    # 1. Saved validation replay of A, B, C
    sys_val = form_systems_abc(val_probs)
    val_scores = {
        k: score_system(
            sys_val[k]["preds"],
            val_truth,
            val_ids,
            routed_by_id=sys_val[k]["routed"],
            base_preds_by_id=sys_val["A"]["preds"] if k != "A" else None,
        )
        for k in ("A", "B", "C")
    }
    for k, exp in EXPECTED_VAL_ABC.items():
        got = val_scores[k]
        if (
            got["correct"] != exp["correct"]
            or f"{got['macro_f1']:.10f}" != exp["f1_disp"]
            or got["bad_called_good"] != exp["fg"]
            or got["good_called_bad"] != exp["fb"]
        ):
            raise RuntimeError(
                f"validation replay mismatch for {k}: got ({got['correct']}, {got['macro_f1']:.10f}, "
                f"FG={got['bad_called_good']}, FB={got['good_called_bad']}) != {exp}"
            )
    assert val_scores["B"]["routed_count"] == EXPECTED_VAL_ROUTED
    assert val_scores["C"]["routed_count"] == EXPECTED_VAL_ROUTED
    assert (TARGET_VAL - val_scores["B"]["routed_count"]) == EXPECTED_VAL_UNROUTED

    # 2. Shuffled ID joins (5 random permutations across all 9 checkpoints)
    rng = random.Random(20270101_99)
    for _ in range(5):
        shuf_slots: dict[str, dict[str, np.ndarray]] = {}
        for lbl, pm in val_probs.items():
            ks = list(val_ids)
            rng.shuffle(ks)
            shuf_slots[lbl] = {k: pm[k] for k in ks}
        shuf_sys = form_systems_abc(shuf_slots)
        for k in ("A", "B", "C"):
            assert shuf_sys[k]["preds"] == sys_val[k]["preds"]

    # 3. 0.5 tie rule & 2-of-3 majority voting boundary tests
    def _oh(c: int) -> np.ndarray:
        v = np.zeros(8, dtype=np.float64)
        v[c] = 1.0
        return v

    p_half = np.array([0.125] * 8, dtype=np.float64)  # sum(bad)=0.5 exactly -> good (2)
    p_hi = np.array(
        [0.0, 0.15, 0.40, 0.15, 0.0, 0.15, 0.0, 0.15], dtype=np.float64
    )  # sum(bad)=0.6 -> bad (3)
    p_lo = np.array(
        [0.2, 0.05, 0.3, 0.05, 0.2, 0.05, 0.1, 0.05], dtype=np.float64
    )  # sum(bad)=0.2 -> good (2)
    syn_a = {"tie": _oh(2), "hi": _oh(2), "v1": _oh(3), "v2": _oh(2), "non": _oh(5)}
    pb_syn, _ = apply_fixed_routing(
        syn_a, {"tie": p_half, "hi": p_hi, "v1": p_lo, "v2": p_hi, "non": p_hi}
    )
    assert pb_syn["tie"] == 2 and pb_syn["hi"] == 3 and pb_syn["non"] == 5
    pc_syn, _ = apply_majority_vote_routing(
        syn_a,
        [
            {"tie": p_half, "hi": p_hi, "v1": p_hi, "v2": p_hi, "non": p_hi},
            {"tie": p_half, "hi": p_hi, "v1": p_half, "v2": p_hi, "non": p_hi},
            {"tie": p_hi, "hi": p_lo, "v1": p_lo, "v2": p_half, "non": p_hi},
        ],
    )
    # tie: 1 bad vote -> 2; hi: 2 bad votes -> 3; v1: 1 bad vote -> 2; v2: 2 bad votes -> 3; non: untouched (5)
    assert pc_syn == {"tie": 2, "hi": 3, "v1": 2, "v2": 3, "non": 5}

    # 4. Reject invalid/missing/duplicate/non-finite/malformed probability records
    rejected = {}
    for case_name, bad_recs in (
        ("omission", [{"sample_id": val_ids[0], "truth": 0, "probability": [0.125] * 8}]),
        (
            "duplicate",
            [
                {"sample_id": val_ids[0], "truth": 0, "probability": [0.125] * 8},
                {"sample_id": val_ids[0], "truth": 0, "probability": [0.125] * 8},
            ],
        ),
        (
            "nonfinite",
            [{"sample_id": val_ids[0], "truth": 0, "probability": [float("nan")] + [0.0] * 7}],
        ),
        ("malformed", [{"sample_id": val_ids[0], "truth": 0, "probability": [0.5, 0.5]}]),
    ):
        ok_rej = False
        try:
            _load_strict_prob_map(bad_recs, {val_ids[0], val_ids[1]}, source=case_name)
        except ValueError:
            ok_rej = True
        assert ok_rej, f"failed to reject {case_name}"
        rejected[case_name] = True

    # 5. Fallback handling test (verify real uncropped fallback path produces valid 224x224 RGB tensor)
    r0 = val_rows[0]
    img_fb, _, _ = read_native_view_and_fg(root, "native_union_v1", r0, index, "uncropped")
    rgb_fb, cnt_fb = deterministic_letterbox_rgb(img_fb, 224, "bicubic")
    assert (
        rgb_fb.shape == (224, 224, 3) and cnt_fb.shape == (224, 224) and float(cnt_fb.max()) == 1.0
    )

    return {
        "val_replay": {
            k: {
                "correct": val_scores[k]["correct"],
                "macro_f1": val_scores[k]["macro_f1"],
                "bad_called_good": val_scores[k]["bad_called_good"],
                "good_called_bad": val_scores[k]["good_called_bad"],
                "routed_count": val_scores[k]["routed_count"],
            }
            for k in ("A", "B", "C")
        },
        "shuffle_invariance_ok": True,
        "tie_0p5_and_majority_2of3_ok": True,
        "invalid_record_rejections": rejected,
        "fallback_path_verified": True,
    }


def verify_live_val_inference_parity(
    root: Path,
    verified_slots: dict[str, dict[str, object]],
    saved_val_probs: dict[str, dict[str, np.ndarray]],
    val_truth: dict[str, int],
    val_rows: list[dict[str, object]],
    val_ids: list[str],
    index: dict[str, object],
) -> dict[str, object]:
    """Run our exact dedicated evaluator across all 9 checkpoints on validation and verify parity."""
    val_id_fset = frozenset(val_ids)
    live_val_probs: dict[str, dict[str, np.ndarray]] = {}
    per_ckpt: dict[str, dict[str, object]] = {}

    for slot in LOCKED_CHECKPOINTS:
        lbl = _slot_label(slot)
        out = infer_checkpoint_deterministic(
            root,
            slot,
            verified_slots[lbl],
            val_rows,
            index,
            expected_ids=val_id_fset,
            partition_label="val_parity",
        )
        pm, tr = _load_strict_prob_map(out["records"], set(val_ids), source=f"{lbl}/val_parity")
        if tr != val_truth:
            raise RuntimeError(f"val_parity truth mismatch for {lbl}")
        saved_pm = saved_val_probs[lbl]
        pred_mm = sum(1 for s in val_ids if int(np.argmax(pm[s])) != int(np.argmax(saved_pm[s])))
        max_diff = max(float(np.abs(pm[s] - saved_pm[s]).max()) for s in val_ids)
        if pred_mm != 0 or max_diff > 1e-3:
            raise RuntimeError(
                f"val_parity mismatch for {lbl}: pred_mismatches={pred_mm}, max_prob_diff={max_diff}"
            )
        live_val_probs[lbl] = pm
        per_ckpt[lbl] = {
            "pred_mismatches": pred_mm,
            "max_prob_abs_diff": round(max_diff, 8),
            "fallback_count": out["fallback_count"],
            "seconds": out["seconds"],
        }

    # Verify A, B, C from live validation inference match saved validation replay identically!
    sys_live = form_systems_abc(live_val_probs)
    for k, exp in EXPECTED_VAL_ABC.items():
        sc = score_system(
            sys_live[k]["preds"],
            val_truth,
            val_ids,
            routed_by_id=sys_live[k]["routed"],
        )
        if (
            sc["correct"] != exp["correct"]
            or f"{sc['macro_f1']:.10f}" != exp["f1_disp"]
            or sc["bad_called_good"] != exp["fg"]
            or sc["good_called_bad"] != exp["fb"]
        ):
            raise RuntimeError(f"live val parity system {k} mismatch: {sc}")

    return {"all_9_parity_ok": True, "per_checkpoint": per_ckpt}


def _scan_prior_v4_evaluations(root: Path, results_root: Path) -> list[str]:
    """Record any prior v4 internal test evaluations found under results/ or outputs/."""
    found: list[str] = []
    for base in (root / "results", root / "outputs"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*v4_evaluation_log.jsonl")):
            if p.resolve().parent != results_root.resolve():
                found.append(str(p.relative_to(root)))
    return found


def _append_v4_log(log_path: Path, event: dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(canonical({"utc": _utc(), **event}) + "\n")


def _build_report_and_zip(
    root: Path,
    *,
    results_root: Path,
    out_zip: Path,
    frozen_spec: dict[str, object],
    spec_sha256: str,
    verified_slots: dict[str, dict[str, object]],
    pretest_audit: dict[str, object],
    val_parity: dict[str, object],
    test_probs_by_slot: dict[str, dict[str, np.ndarray]],
    test_records_by_slot: dict[str, dict[str, object]],
    test_truth: dict[str, int],
    test_groups: dict[str, str],
    test_ids: list[str],
    test_id_set: set[str],
    all_raw_ids: set[str],
    split_audit: dict[str, object],
    prior_v4_evals: list[str],
    v4_log_path: Path,
) -> dict[str, object]:
    """Score frozen A, B, C on v4 internal test, write REPORT.md/summary, and package verified ZIP."""
    # Deterministic arbitrary group IDs (tg_01..tg_27) so review ZIP never exposes raw group names!
    salt = fingerprint([EVAL_STUDY_ID, spec_sha256])[:16]
    unique_test_groups = sorted(
        {test_groups[s] for s in test_ids},
        key=lambda g: (
            Counter(test_truth[s] for s in test_ids if test_groups[s] == g).most_common(1)[0][0],
            -sum(1 for s in test_ids if test_groups[s] == g),
            fingerprint([salt, "group", g]),
        ),
    )
    assert len(unique_test_groups) == EXPECTED_TEST_GROUPS
    anon_group_of = {g: f"tg_{i:02d}" for i, g in enumerate(unique_test_groups, 1)}
    anon_group_by_id = {s: anon_group_of[test_groups[s]] for s in test_ids}
    anon_id_by_sid = {s: fingerprint([salt, "sample", s])[:16] for s in test_ids}

    # Form A, B, C strictly from saved test probabilities (decisions frozen before ground-truth scoring!)
    sys_test = form_systems_abc(test_probs_by_slot)
    scores = {
        k: score_system(
            sys_test[k]["preds"],
            test_truth,
            test_ids,
            routed_by_id=sys_test[k]["routed"],
            base_preds_by_id=sys_test["A"]["preds"] if k != "A" else None,
        )
        for k in ("A", "B", "C")
    }

    # Explicit 92% (>=698/758) & defective-called-good trade-off checks
    decisions = {
        "reaches_92pct_ge_698": {
            k: {
                "passed": bool(scores[k]["correct"] >= TARGET_92_MIN_CORRECT),
                "correct": int(scores[k]["correct"]),
                "required": TARGET_92_MIN_CORRECT,
                "accuracy_pct": round(float(scores[k]["accuracy"]) * 100.0, 4),
            }
            for k in ("A", "B", "C")
        },
        "routed_calls_more_defective_good_than_A": {
            k: {
                "more_defective_called_good": bool(
                    scores[k]["bad_called_good"] > scores["A"]["bad_called_good"]
                ),
                "system_bad_called_good": int(scores[k]["bad_called_good"]),
                "A_bad_called_good": int(scores["A"]["bad_called_good"]),
                "delta_count": int(scores[k]["bad_called_good"])
                - int(scores["A"]["bad_called_good"]),
                "delta_rate": float(scores[k]["bad_called_good_rate"])
                - float(scores["A"]["bad_called_good_rate"]),
            }
            for k in ("B", "C")
        },
    }

    contrasts = {
        "B_minus_A": paired_contrast_with_bootstrap(
            sys_test["A"]["preds"],
            sys_test["B"]["preds"],
            sys_test["B"]["routed"],
            test_truth,
            anon_group_by_id,
            test_ids,
            reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED,
        ),
        "C_minus_A": paired_contrast_with_bootstrap(
            sys_test["A"]["preds"],
            sys_test["C"]["preds"],
            sys_test["C"]["routed"],
            test_truth,
            anon_group_by_id,
            test_ids,
            reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED,
        ),
    }

    fallback_counts = {
        lbl: int(test_records_by_slot[lbl]["fallback_count"]) for lbl in test_records_by_slot
    }
    assert len(set(fallback_counts.values())) == 1, (
        f"inconsistent fallback counts: {fallback_counts}"
    )
    test_fallbacks = next(iter(fallback_counts.values()))

    # Save local full-precision per-image system table (with local sample_id) + anonymized version for ZIP
    def _abc_csv(include_raw_ids: bool) -> str:
        fields = [
            *(["sample_id"] if include_raw_ids else []),
            "anon_id",
            "anon_group",
            "truth",
            "pred_A",
            "pred_B",
            "pred_C",
            "routed_flag",
            "changed_B_vs_A",
            "changed_C_vs_A",
            *[f"prob_A_{c}" for c in range(8)],
            *[f"prob_B_spec_{c}" for c in range(8)],
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for sid in test_ids:
            pa = sys_test["A"]["base_probs"][sid]
            pb_s = sys_test["B"]["spec_probs"][sid]
            row: dict[str, object] = {
                "anon_id": anon_id_by_sid[sid],
                "anon_group": anon_group_by_id[sid],
                "truth": int(test_truth[sid]),
                "pred_A": int(sys_test["A"]["preds"][sid]),
                "pred_B": int(sys_test["B"]["preds"][sid]),
                "pred_C": int(sys_test["C"]["preds"][sid]),
                "routed_flag": int(sys_test["B"]["routed"][sid]),
                "changed_B_vs_A": int(sys_test["B"]["preds"][sid] != sys_test["A"]["preds"][sid]),
                "changed_C_vs_A": int(sys_test["C"]["preds"][sid] != sys_test["A"]["preds"][sid]),
            }
            if include_raw_ids:
                row["sample_id"] = sid
            for c in range(8):
                row[f"prob_A_{c}"] = repr(float(pa[c]))
                row[f"prob_B_spec_{c}"] = repr(float(pb_s[c]))
            w.writerow(row)
        return buf.getvalue()

    def _ckpt_anon_probs_csv(recs: list[dict[str, object]]) -> str:
        fields = [
            "anon_id",
            "anon_group",
            "truth",
            "prediction",
            "correct",
            "view_fallback",
            *[f"prob_{c}" for c in range(8)],
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for r in sorted(recs, key=lambda x: str(x["sample_id"])):
            sid = str(r["sample_id"])
            row: dict[str, object] = {
                "anon_id": anon_id_by_sid[sid],
                "anon_group": anon_group_by_id[sid],
                "truth": int(r["truth"]),
                "prediction": int(r["prediction"]),
                "correct": int(int(r["truth"]) == int(r["prediction"])),
                "view_fallback": int(bool(r["view_fallback"])),
            }
            for c in range(8):
                row[f"prob_{c}"] = repr(float(r["probability"][c]))
            w.writerow(row)
        return buf.getvalue()

    with runs.atomic(results_root / "predictions/system_ABC_test_predictions.csv") as tmp:
        tmp.write_text(_abc_csv(include_raw_ids=True), encoding="utf-8")

    # Compact summary CSV for A, B, C
    sum_csv_buf = io.StringIO()
    sum_fields = [
        "system",
        "role",
        "correct",
        "samples",
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "license_acc",
        "crop_acc",
        "quality_acc",
        "bad_called_good",
        "true_bad_total",
        "bad_called_good_rate",
        "good_called_bad",
        "true_good_total",
        "good_called_bad_rate",
        "routed_count",
        "changed_vs_A_count",
        "reaches_92pct_ge_698",
    ]
    sw = csv.DictWriter(sum_csv_buf, fieldnames=sum_fields)
    sw.writeheader()
    roles = {
        "A": "reference_3_seedra",
        "B": "primary_routed_maxvit_1.25e-5_mean",
        "C": "exploratory_routed_maxvit_2.5e-5_majority",
    }
    for k in ("A", "B", "C"):
        sc = scores[k]
        sw.writerow(
            {
                "system": k,
                "role": roles[k],
                "correct": sc["correct"],
                "samples": sc["samples"],
                "accuracy": sc["accuracy"],
                "macro_f1": sc["macro_f1"],
                "balanced_accuracy": sc["balanced_accuracy"],
                "license_acc": sc["attributes"]["license_status"]["accuracy"],
                "crop_acc": sc["attributes"]["crop_type"]["accuracy"],
                "quality_acc": sc["attributes"]["quality"]["accuracy"],
                "bad_called_good": sc["bad_called_good"],
                "true_bad_total": sc["true_bad_total"],
                "bad_called_good_rate": sc["bad_called_good_rate"],
                "good_called_bad": sc["good_called_bad"],
                "true_good_total": sc["true_good_total"],
                "good_called_bad_rate": sc["good_called_bad_rate"],
                "routed_count": sc["routed_count"],
                "changed_vs_A_count": sc["changed_vs_A_count"],
                "reaches_92pct_ge_698": int(decisions["reaches_92pct_ge_698"][k]["passed"]),
            }
        )
    with runs.atomic(results_root / "summary.csv") as tmp:
        tmp.write_text(sum_csv_buf.getvalue(), encoding="utf-8")

    summary_doc = {
        "schema": 1,
        "study": EVAL_STUDY_ID,
        "generated_utc": _utc(),
        "frozen_spec_sha256": spec_sha256,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "test_id_fingerprint": HOLDOUT_SHA256,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "internal_benchmark_disclosure": (
            "Internal grouped benchmark (classification_v4_burst_70_15_15, n=758 across 27 whole "
            "burst groups). Split audit records 61 historical preprocessing references in test; "
            "earlier 512 px models used a different historical v2 test partition."
        ),
        "development_decision_preserved": (
            "Development reference remains original SEEDRA (A); B is the primary pre-registered "
            "comparison against A; C is exploratory only. No winner selected or retuned on test."
        ),
        "prior_v4_evaluations_found": prior_v4_evals,
        "test_fallback_count": test_fallbacks,
        "split_audit_limitations": {
            "annotated_partitions": split_audit.get("annotated_partitions"),
            "annotated_total": split_audit.get("annotated_total"),
            "partition_groups_per_class": split_audit.get("partition_groups_per_class"),
            "single_group_classes": split_audit.get("single_group_classes"),
        },
        "pretest_validation_audit": pretest_audit,
        "live_validation_parity": val_parity,
        "systems": scores,
        "decisions": decisions,
        "paired_contrasts": contrasts,
        "checkpoints": {
            lbl: {k: v for k, v in info.items() if not k.endswith("_abs")}
            for lbl, info in verified_slots.items()
        },
    }
    runs.put_json(results_root / "summary.json", summary_doc)

    # Render concise REPORT.md
    vocab_joint = vocabulary()["joint"]
    gpc = contrasts["B_minus_A"]["groups_per_class"]
    ba = contrasts["B_minus_A"]
    ca = contrasts["C_minus_A"]
    ba_b = ba["bootstrap"]
    ca_b = ca["bootstrap"]

    def _sys_row(k: str, label: str) -> str:
        s = scores[k]
        return (
            f"| **{k}** · {label} | {s['correct']}/758 ({s['accuracy'] * 100:.2f}%) | "
            f"{s['macro_f1']:.6f} | "
            f"{s['attributes']['license_status']['accuracy'] * 100:.2f}% / "
            f"{s['attributes']['crop_type']['accuracy'] * 100:.2f}% / "
            f"{s['attributes']['quality']['accuracy'] * 100:.2f}% | "
            f"{s['bad_called_good']}/{s['true_bad_total']} ({s['bad_called_good_rate'] * 100:.2f}%) | "
            f"{s['good_called_bad']}/{s['true_good_total']} ({s['good_called_bad_rate'] * 100:.2f}%) | "
            f"{s['routed_count']} ({s['changed_vs_A_count']} chg) | "
            f"{'YES' if decisions['reaches_92pct_ge_698'][k]['passed'] else 'NO'} |"
        )

    def _cm_md(k: str) -> list[str]:
        cm = scores[k]["confusion_matrix"]
        out_l = [
            f"#### Confusion Matrix — System {k} (`rows = truth 0..7, cols = pred 0..7`)",
            "| True \\ Pred | " + " | ".join(f"c{c}" for c in range(8)) + " | Support | Recall |",
            "|---|" + "---:|" * 10,
        ]
        for c in range(8):
            pc = scores[k]["per_class"][str(c)]
            out_l.append(
                f"| `c{c}` {vocab_joint[c]} | "
                + " | ".join(str(cm[c][j]) for j in range(8))
                + f" | {pc['support']} | {pc['recall'] * 100:.2f}% |"
            )
        return out_l

    def _chg_str(con: dict[str, object]) -> str:
        if not con["changed_groups"]:
            return "none"
        return ", ".join(
            f"`{g['anon_group']}` (c{g['true_class']}, n={g['n']}): {g['base_correct']}→{g['new_correct']} ({g['delta_correct']:+d})"
            for g in con["changed_groups"]
        )

    lines = [
        "# SEEDRA — Internal Grouped Test Evaluation of Three Frozen 224 px Systems (A, B, C)",
        "",
        f"> **Benchmark & Audit Disclosure:** Internal grouped benchmark (`{SPLIT_VERSION}`, `n = 758` across `27` whole burst groups; test ID fingerprint `{HOLDOUT_SHA256}`). Split audit records **`{split_audit.get('annotated_partitions', {}).get('test', 61)}` historical preprocessing references in test** (`annotated_partitions={split_audit.get('annotated_partitions')}`); earlier 512 px models used a different historical v2 test partition. Historical v2 ledger (`outputs/confirmatory/`) untouched. Prior v4 test evaluations found: `{prior_v4_evals or 'none'}`. Localization fallbacks on test: `{test_fallbacks}/758` (kept in denominator).",
        "> **Protocol Preservation:** Original SEEDRA (`A`) remains the development reference; `B` is the pre-registered primary comparison against `A`; `C` is exploratory only. No winner selected, calibrated, or retuned on test.",
        "",
        "## 1. Test Performance Summary (`n = 758`)",
        "| System | Correct / 758 (Acc) | Macro-F1 | Lic / Crop / Qual Acc | Bad→Good | Good→Bad | Routed (Changed) | ≥92% (≥698)? |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        _sys_row("A", "3-SEEDRA reference"),
        _sys_row("B", "Primary: 3-SEEDRA + 3 lower-LR MaxViT mean"),
        _sys_row("C", "Exploratory: 3-SEEDRA + 3 orig-LR MaxViT majority"),
        "",
        "### Separate 92% Threshold & Defective-Acceptance Trade-Off Checks",
        f"- **System A (Reference):** ≥92% (`≥698/758`): **`{'YES' if decisions['reaches_92pct_ge_698']['A']['passed'] else 'NO'}`** (`{scores['A']['correct']}/758`, `{scores['A']['accuracy'] * 100:.2f}%`).",
        f"- **System B (Primary):** ≥92% (`≥698/758`): **`{'YES' if decisions['reaches_92pct_ge_698']['B']['passed'] else 'NO'}`** (`{scores['B']['correct']}/758`, `{scores['B']['accuracy'] * 100:.2f}%`); calls more defective seeds good than A: **`{'YES' if decisions['routed_calls_more_defective_good_than_A']['B']['more_defective_called_good'] else 'NO'}`** (`{scores['B']['bad_called_good']}` vs `{scores['A']['bad_called_good']}`, Δ `{decisions['routed_calls_more_defective_good_than_A']['B']['delta_count']:+d}`, rate Δ `{decisions['routed_calls_more_defective_good_than_A']['B']['delta_rate'] * 100:+.2f} pp`).",
        f"- **System C (Exploratory):** ≥92% (`≥698/758`): **`{'YES' if decisions['reaches_92pct_ge_698']['C']['passed'] else 'NO'}`** (`{scores['C']['correct']}/758`, `{scores['C']['accuracy'] * 100:.2f}%`); calls more defective seeds good than A: **`{'YES' if decisions['routed_calls_more_defective_good_than_A']['C']['more_defective_called_good'] else 'NO'}`** (`{scores['C']['bad_called_good']}` vs `{scores['A']['bad_called_good']}`, Δ `{decisions['routed_calls_more_defective_good_than_A']['C']['delta_count']:+d}`, rate Δ `{decisions['routed_calls_more_defective_good_than_A']['C']['delta_rate'] * 100:+.2f} pp`).",
        "",
        "## 2. Paired Contrasts (`B − A` Primary, `C − A` Exploratory) & 10,000-Draw Group Bootstrap",
        "- **Test burst groups per true joint class (`27` total):** "
        + ", ".join(f"`c{c}`={gpc[str(c)]}" for c in range(8))
        + f". **Single-group class(es): `{ba['single_group_classes']}`** (class 7 has only 1 test group — resampling within class 7 has zero within-class variance, limiting bootstrap precision).",
        "",
        "| Contrast | Routed | Changed | Corrected / Lost (Net) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T | Top-Group Share of Gains |",
        "|---|---:|---:|---:|---|---|---|---|---:|",
        (
            f"| **B − A** (Primary) | {ba['routed_count']} | {ba['changed_count']} | "
            f"+{ba['corrected']} / −{ba['lost']} ({ba['net_correct']:+d}) | "
            f"`{ba_b['accuracy_delta_observed'] * 100:+.2f} pp` (`[{ba_b['accuracy_delta_ci95'][0] * 100:+.2f}, {ba_b['accuracy_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{ba_b['macro_f1_delta_observed'] * 100:+.2f} pp` (`[{ba_b['macro_f1_delta_ci95'][0] * 100:+.2f}, {ba_b['macro_f1_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{ba_b['bad_called_good_rate_delta_observed'] * 100:+.2f} pp` (`[{ba_b['bad_called_good_rate_delta_ci95'][0] * 100:+.2f}, {ba_b['bad_called_good_rate_delta_ci95'][1] * 100:+.2f}]`) | "
            f"{ba['group_wins']}/{ba['group_losses']}/{ba['group_ties']} | {ba['positive_gain_single_group_share'] * 100:.1f}% |"
        ),
        (
            f"| **C − A** (Exploratory) | {ca['routed_count']} | {ca['changed_count']} | "
            f"+{ca['corrected']} / −{ca['lost']} ({ca['net_correct']:+d}) | "
            f"`{ca_b['accuracy_delta_observed'] * 100:+.2f} pp` (`[{ca_b['accuracy_delta_ci95'][0] * 100:+.2f}, {ca_b['accuracy_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{ca_b['macro_f1_delta_observed'] * 100:+.2f} pp` (`[{ca_b['macro_f1_delta_ci95'][0] * 100:+.2f}, {ca_b['macro_f1_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{ca_b['bad_called_good_rate_delta_observed'] * 100:+.2f} pp` (`[{ca_b['bad_called_good_rate_delta_ci95'][0] * 100:+.2f}, {ca_b['bad_called_good_rate_delta_ci95'][1] * 100:+.2f}]`) | "
            f"{ca['group_wins']}/{ca['group_losses']}/{ca['group_ties']} | {ca['positive_gain_single_group_share'] * 100:.1f}% |"
        ),
        "",
        f"- **Changed test burst groups (`B − A`):** {_chg_str(ba)}",
        f"- **Changed test burst groups (`C − A`):** {_chg_str(ca)}",
        "",
        "## 3. Per-Class Support, Recall & Confusion Matrices",
        *_cm_md("A"),
        "",
        *_cm_md("B"),
        "",
        *_cm_md("C"),
        "",
        "## 4. Pre-Test Verification Audit",
        "- All 9 Appendix checkpoints verified (run ID, seed, best epoch, `best.pt` SHA-256, split & cache digests, vocabulary).",
        "- Saved validation replay reproduced A=`677` (`0.8782122613`), B=`702` (`0.9120910713`), C=`705` (`0.9150851281`), `233` routed / `524` untouched.",
        "- Live 9-checkpoint validation inference parity check passed (`0/757` prediction mismatches across all 9 models).",
        f"- Frozen specification SHA-256: `{spec_sha256}`",
        "",
        "## 5. Reproduction",
        "```bash",
        "python scripts/studies/evaluate_internal_test.py --verify-only",
        "python scripts/studies/evaluate_internal_test.py",
        "```",
    ]
    report_text = _scrub("\n".join(lines) + "\n", root)
    with runs.atomic(results_root / "REPORT.md") as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Package compact sanitized review ZIP (ZERO photos, weights, raw paths, raw sample IDs, or raw group IDs!)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    git_info, git_diff = _git_provenance(root)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": sum_csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "frozen_spec.json": _scrub(
            canonical({"spec_sha256": spec_sha256, "spec": frozen_spec}), root
        ).encode("utf-8"),
        "v4_evaluation_log.jsonl": _scrub(v4_log_path.read_text(encoding="utf-8"), root).encode(
            "utf-8"
        ),
        "predictions/system_ABC_anon.csv": _abc_csv(include_raw_ids=False).encode("utf-8"),
        "code/evaluate_internal_test.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "code/maxvit_lr_stability.py": _scrub(
            (Path(__file__).resolve().parent / "maxvit_lr_stability.py").read_text(
                encoding="utf-8"
            ),
            root,
        ).encode("utf-8"),
        "provenance/git_status.json": _scrub(canonical(git_info), root).encode("utf-8"),
        "provenance/git_diff.patch": _scrub(git_diff, root).encode("utf-8"),
    }
    for slot in LOCKED_CHECKPOINTS:
        lbl = _slot_label(slot)
        entries[f"predictions/checkpoints/{lbl}_anon_probs.csv"] = _ckpt_anon_probs_csv(
            test_records_by_slot[lbl]["records"]
        ).encode("utf-8")

    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "study": EVAL_STUDY_ID, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    # Strict sanitization check: ZERO test IDs anywhere (including provenance), and ZERO raw IDs
    # (train/val/test) or real burst group names in any report/summary/spec/log/prediction file.
    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_id_set)
    if not zchk["ok"]:
        raise RuntimeError(f"internal test review ZIP sanitization failed: {zchk['errors']}")
    with zipfile.ZipFile(out_zip, "r") as zf:
        for name in zf.namelist():
            if name.startswith(("code/", "provenance/")):
                continue
            txt = zf.read(name).decode("utf-8", errors="replace")
            for raw_id in all_raw_ids:
                if raw_id in txt:
                    raise RuntimeError(f"raw sample_id {raw_id} leaked in ZIP entry {name}")
            for raw_g in unique_test_groups:
                if raw_g in txt:
                    raise RuntimeError(f"raw test group ID {raw_g} leaked in ZIP entry {name}")

    return {
        "report": str((results_root / "REPORT.md").relative_to(root)),
        "summary_json": str((results_root / "summary.json").relative_to(root)),
        "summary_csv": str((results_root / "summary.csv").relative_to(root)),
        "review_zip": str(out_zip.relative_to(root)),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
        "summary": summary_doc,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/evaluate_internal_test.py",
        description="Authorized single v4 internal test evaluation (n=758) for frozen systems A, B, C.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run all pre-test checkpoint, split, validation replay, self-test, and live val parity checks only",
    )
    parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--zip-path", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    results_root = (
        args.results_dir.resolve()
        if args.results_dir is not None
        else confined(root, DEFAULT_RESULTS_REL)
    )
    out_zip = (
        args.zip_path.resolve() if args.zip_path is not None else confined(root, DEFAULT_ZIP_REL)
    )

    # 1. Verify frozen v4 split, test ID fingerprint, counts, and group disjointness
    rows, mapping, groups, _dev_waves, index, _manifest_sha, split_fp, split_audit = (
        load_split_burst(root)
    )
    if split_fp != SPLIT_FINGERPRINT:
        raise RuntimeError(f"split fingerprint mismatch: {split_fp} != {SPLIT_FINGERPRINT}")
    index_fp = fingerprint(index)
    if index_fp != NATIVE_INDEX_SHA256:
        raise RuntimeError(f"native index SHA-256 mismatch: {index_fp} != {NATIVE_INDEX_SHA256}")

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    test_ids = sorted(s for s, p in mapping.items() if p == "test")
    if (len(train_ids), len(val_ids), len(test_ids)) != (TARGET_TRAIN, TARGET_VAL, TARGET_TEST):
        raise RuntimeError(
            f"unexpected split counts: {(len(train_ids), len(val_ids), len(test_ids))}"
        )
    test_id_fp = fingerprint(test_ids)
    if test_id_fp != EXPECTED_TEST_ID_FP or test_id_fp != HOLDOUT_SHA256:
        raise RuntimeError(f"test ID fingerprint mismatch: {test_id_fp} != {EXPECTED_TEST_ID_FP}")
    tr_g = {groups[s] for s in train_ids}
    va_g = {groups[s] for s in val_ids}
    te_g = {groups[s] for s in test_ids}
    if len(te_g) != EXPECTED_TEST_GROUPS or (tr_g & va_g) or (tr_g & te_g) or (va_g & te_g):
        raise RuntimeError("partition or group disjointness check failed")

    val_id_set = set(val_ids)
    test_id_set = set(test_ids)
    all_raw_ids = set(train_ids) | val_id_set | test_id_set
    val_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in val_id_set), key=lambda r: str(r["sample_id"])
    )
    test_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in test_id_set), key=lambda r: str(r["sample_id"])
    )

    # 2. Verify all 9 Appendix checkpoints + saved validation replay + self-tests + live val parity
    verified_slots, saved_val_probs, val_truth = verify_all_nine_checkpoints(
        root, expected_val_ids=val_id_set
    )
    pretest_audit = run_pretest_self_tests(
        root, saved_val_probs, val_truth, val_ids, val_rows, index
    )
    val_parity = verify_live_val_inference_parity(
        root, verified_slots, saved_val_probs, val_truth, val_rows, val_ids, index
    )

    if args.verify_only:
        print(
            json.dumps(
                {
                    "mode": "verify_only",
                    "test_accessed": False,
                    "split_fingerprint": split_fp,
                    "test_id_fingerprint": test_id_fp,
                    "test_groups": len(te_g),
                    "checkpoints_verified": len(verified_slots),
                    "pretest_audit": pretest_audit,
                    "live_val_parity": val_parity,
                },
                indent=2,
            )
        )
        return 0

    # 3. Lock output directory, freeze specification, log authorization, and run 9-checkpoint test inference
    results_root.mkdir(parents=True, exist_ok=True)
    pred_dir = results_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    v4_log_path = results_root / "v4_evaluation_log.jsonl"
    prior_v4_evals = _scan_prior_v4_evaluations(root, results_root)

    git_info, git_diff = _git_provenance(root)
    frozen_spec = {
        "schema": 1,
        "study": EVAL_STUDY_ID,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "test_id_fingerprint": test_id_fp,
        "native_index_sha256": index_fp,
        "split_counts": {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": TARGET_TEST},
        "test_groups_count": EXPECTED_TEST_GROUPS,
        "code_revision": git_info.get("revision"),
        "code_digest": code_digest(root),
        "script_sha256": file_hash(Path(__file__).resolve()),
        "git_diff_sha256": hashlib.sha256(git_diff.encode("utf-8")).hexdigest(),
        "preprocessing": {
            "resolution": 224,
            "view": "cropped_rgb_local_bg_with_original_fallback",
            "interpolation": "bicubic",
            "letterbox_neutral_fill": 128,
            "batch_size": 4,
            "precision": "bf16",
            "mode": "eval_inference_mode_no_tta_no_calibration",
        },
        "systems": {
            "A": "equal float64 mean of 3 original SEEDRA (s42-44) -> joint argmax",
            "B": "primary vs A: on A in {2,3}, equal float64 mean of 3 lower-LR MaxViTs (1.25e-5, s42-44), bad iff sum(1,3,5,7) > 0.5",
            "C": "exploratory vs A: on A in {2,3}, 2-of-3 majority bad vote of 3 orig-LR MaxViTs (2.5e-5, s42-44), vote bad iff sum(1,3,5,7) > 0.5",
        },
        "bootstrap": {
            "reps": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "within_true_joint_class": True,
        },
        "checkpoints": [
            {
                "slot": _slot_label(slot),
                "family": slot.family,
                "model_key": slot.model_key,
                "seed": slot.seed,
                "run_id": slot.run_id,
                "best_epoch": slot.best_epoch,
                "best_sha256": slot.best_sha256,
            }
            for slot in LOCKED_CHECKPOINTS
        ],
    }
    spec_sha256 = fingerprint(frozen_spec)
    spec_file = results_root / "frozen_spec.json"

    with FileLock(str(results_root / ".internal_test.lock"), timeout=0):
        if spec_file.is_file():
            existing_spec = json.loads(spec_file.read_text(encoding="utf-8"))
            if existing_spec.get("spec_sha256") != spec_sha256:
                raise RuntimeError(
                    f"frozen specification mismatch in {spec_file}: "
                    f"existing={existing_spec.get('spec_sha256')} != current={spec_sha256}"
                )
        else:
            runs.put_json(spec_file, {"spec_sha256": spec_sha256, "spec": frozen_spec})
            _append_v4_log(
                v4_log_path,
                {
                    "event": "authorized_v4_internal_test_started",
                    "spec_sha256": spec_sha256,
                    "test_id_fingerprint": test_id_fp,
                    "prior_v4_evaluations_found": prior_v4_evals,
                },
            )

        test_probs_by_slot: dict[str, dict[str, np.ndarray]] = {}
        test_records_by_slot: dict[str, dict[str, object]] = {}
        test_truth_ref: dict[str, int] | None = None
        test_id_fset = frozenset(test_ids)

        all_reused = True
        # Read each of the 9 models once across the exact 758 test IDs (NO intermediate test scores printed!)
        for slot in LOCKED_CHECKPOINTS:
            lbl = _slot_label(slot)
            pred_path = pred_dir / f"{lbl}_test_preds.json"
            if pred_path.is_file():
                rec_doc = json.loads(pred_path.read_text(encoding="utf-8"))
                if (
                    rec_doc.get("best_sha256") != slot.best_sha256
                    or rec_doc.get("run_id") != slot.run_id
                    or rec_doc.get("split_fingerprint") != SPLIT_FINGERPRINT
                    or rec_doc.get("samples") != TARGET_TEST
                ):
                    raise RuntimeError(f"cached test predictions mismatch for {lbl} in {pred_path}")
                reused = True
            else:
                all_reused = False
                rec_doc = infer_checkpoint_deterministic(
                    root,
                    slot,
                    verified_slots[lbl],
                    test_rows,
                    index,
                    expected_ids=test_id_fset,
                    partition_label="v4_internal_test",
                )
                runs.put_json(pred_path, rec_doc)
                reused = False
                _append_v4_log(
                    v4_log_path,
                    {
                        "event": "checkpoint_test_inference_complete",
                        "slot": lbl,
                        "run_id": slot.run_id,
                        "best_sha256": slot.best_sha256,
                        "samples": rec_doc["samples"],
                        "fallback_count": rec_doc["fallback_count"],
                        "seconds": rec_doc["seconds"],
                    },
                )

            pm, tr = _load_strict_prob_map(
                rec_doc["records"], test_id_set, source=f"{lbl}/test_preds"
            )
            if test_truth_ref is None:
                test_truth_ref = tr
            elif tr != test_truth_ref:
                raise RuntimeError(f"test truth mismatch across checkpoints at {lbl}")
            test_probs_by_slot[lbl] = pm
            test_records_by_slot[lbl] = rec_doc
            print(
                f"[{lbl}] test predictions {'reused' if reused else 'computed'} "
                f"(n={rec_doc['samples']}, fallbacks={rec_doc['fallback_count']})",
                file=sys.stderr,
            )

        assert test_truth_ref is not None
        sum_file = results_root / "summary.json"
        rep_file = results_root / "REPORT.md"
        sum_csv_file = results_root / "summary.csv"
        if (
            all_reused
            and sum_file.is_file()
            and rep_file.is_file()
            and sum_csv_file.is_file()
            and out_zip.is_file()
            and json.loads(sum_file.read_text(encoding="utf-8")).get("frozen_spec_sha256")
            == spec_sha256
        ):
            zchk = verify_review_zip(out_zip, forbidden_test_ids=test_id_set)
            if not zchk["ok"]:
                raise RuntimeError(f"existing review ZIP failed verification: {zchk['errors']}")
            pkg = {
                "report": str(rep_file.relative_to(root)),
                "summary_json": str(sum_file.relative_to(root)),
                "summary_csv": str(sum_csv_file.relative_to(root)),
                "review_zip": str(out_zip.relative_to(root)),
                "review_zip_sha256": zchk["zip_sha256"],
                "review_zip_bytes": zchk["zip_bytes"],
                "file_count": zchk["file_count"],
                "reused_complete_outputs": True,
            }
        else:
            _append_v4_log(
                v4_log_path,
                {"event": "all_9_checkpoints_complete_scoring_started", "spec_sha256": spec_sha256},
            )
            pkg = _build_report_and_zip(
                root,
                results_root=results_root,
                out_zip=out_zip,
                frozen_spec=frozen_spec,
                spec_sha256=spec_sha256,
                verified_slots=verified_slots,
                pretest_audit=pretest_audit,
                val_parity=val_parity,
                test_probs_by_slot=test_probs_by_slot,
                test_records_by_slot=test_records_by_slot,
                test_truth=test_truth_ref,
                test_groups={s: groups[s] for s in test_ids},
                test_ids=test_ids,
                test_id_set=test_id_set,
                all_raw_ids=all_raw_ids,
                split_audit=split_audit,
                prior_v4_evals=prior_v4_evals,
                v4_log_path=v4_log_path,
            )
            _append_v4_log(
                v4_log_path,
                {
                    "event": "v4_internal_test_completed",
                    "spec_sha256": spec_sha256,
                    "review_zip_sha256": pkg["review_zip_sha256"],
                },
            )

    print(
        json.dumps(
            {
                "status": "completed",
                "frozen_spec_sha256": spec_sha256,
                "report": pkg["report"],
                "summary_json": pkg["summary_json"],
                "summary_csv": pkg["summary_csv"],
                "review_zip": pkg["review_zip"],
                "review_zip_sha256": pkg["review_zip_sha256"],
                "review_zip_bytes": pkg["review_zip_bytes"],
                "file_count": pkg["file_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
