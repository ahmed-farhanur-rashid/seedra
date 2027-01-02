#!/usr/bin/env python3
"""Authorized single-seed (seed 42) eight-model internal test comparison on v4 (n=758).

Reuses the two already-evaluated seed-42 checkpoints from results/internal_test_224/
(SEEDRA and MaxViT-Tiny) and evaluates the six remaining original Campaign-2 seed-42
baselines once each on the identical 758 grouped v4 internal test images.

Keeps RgbDataset's train/val-only guard, outputs/confirmatory/ (v2 ledger/allowlist),
results/internal_test_224/, and Ujjal's external collection completely untouched.

Usage:
    python scripts/studies/evaluate_internal_baselines.py --verify-only  # Pre-test checks + 6-model val parity
    python scripts/studies/evaluate_internal_baselines.py                # Verify & run 6 baselines + report/ZIP
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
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
from filelock import FileLock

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
from seedra.models.pins import ALL_ENCODERS
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary
from seedra.training import runs
from seedra.training.campaign import (
    _git_provenance,
    _scrub,
    campaign2_reference_bases,
    code_digest,
    verify_review_zip,
)

# Reuse locked evaluation, scoring, and bootstrap helpers from evaluate_internal_test.py
_EIT_SPEC = importlib.util.spec_from_file_location(
    "evaluate_internal_test", Path(__file__).resolve().parent / "evaluate_internal_test.py"
)
assert _EIT_SPEC is not None and _EIT_SPEC.loader is not None
_EIT = importlib.util.module_from_spec(_EIT_SPEC)
sys.modules[_EIT_SPEC.name] = _EIT
_EIT_SPEC.loader.exec_module(_EIT)

CheckpointSlot = _EIT.CheckpointSlot
_load_strict_prob_map = _EIT._load_strict_prob_map
infer_checkpoint_deterministic = _EIT.infer_checkpoint_deterministic
score_system = _EIT.score_system
paired_contrast_with_bootstrap = _EIT.paired_contrast_with_bootstrap
_scan_prior_v4_evaluations = _EIT._scan_prior_v4_evaluations
_append_v4_log = _EIT._append_v4_log
_utc = _EIT._utc

STUDY_ID = "seedra_224_internal_baselines_8models_s42_v4_1"
EXPECTED_CAMPAIGN = "seedra_224_burst_70_15_15_v2"
DEFAULT_RESULTS_REL = "results/internal_baselines_224"
DEFAULT_ZIP_REL = "outputs/reviews/seedra-224-internal-baselines-review.zip"
PRIOR_TEST_DIR_REL = "results/internal_test_224"
PRIOR_TEST_ZIP_REL = "outputs/reviews/seedra-224-internal-test-review.zip"
PRIOR_TEST_ZIP_SHA256 = "3729a0617cbd291709381bc76a394c3bfd6d84ed20b797e8959bd53ff349d6f9"
PRIOR_EVAL_STUDY_ID = "seedra_224_internal_test_abc_v4_1"
PRIOR_SPEC_SHA256 = "0530b7483d02973c15a877dffbefd17f2abb5370fdfd6e69640217278df0148f"
EXPECTED_TEST_GROUPS = 27
EXPECTED_TEST_ID_FP = "9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc"
EXPECTED_TEST_FALLBACKS = 3
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class ModelEntry:
    model_key: str
    display_name: str
    action: str  # "reuse" or "evaluate"
    run_id: str
    best_epoch: int
    expected_val_correct: int
    best_sha256: str
    reuse_pred_filename: str | None = None
    reuse_zip_csv: str | None = None
    expected_reuse_test_correct: int | None = None
    expected_reuse_test_f1_4dp: str | None = None


LOCKED_MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        "seedra",
        "SEEDRA (ConvNeXt-Tiny)",
        "reuse",
        "seedra-bce5033e898d",
        6,
        673,
        "ac93f28331d475f25800c75b67a22c3fe84341d0f106214e14086073a3cb527a",
        reuse_pred_filename="A_seedra_s42_test_preds.json",
        reuse_zip_csv="predictions/checkpoints/A_seedra_s42_anon_probs.csv",
        expected_reuse_test_correct=650,
        expected_reuse_test_f1_4dp="0.7653",
    ),
    ModelEntry(
        "convnext_tiny",
        "ConvNeXt-Tiny",
        "evaluate",
        "convnext_tiny-efd9d107a3c5",
        28,
        657,
        "7f70711f974cec8b8a2e074dc06d3f5a7c0a1870ef0fc6dd4f383c691bc7d723",
    ),
    ModelEntry(
        "densenet201",
        "DenseNet-201",
        "evaluate",
        "densenet201-80d8edfff3c3",
        7,
        644,
        "6a2757cd39f267d7059f87f7968c743fdd62a86077d5c1e9c92eb792145ef83a",
    ),
    ModelEntry(
        "resnet50",
        "ResNet-50",
        "evaluate",
        "resnet50-3f1999ebb12d",
        17,
        609,
        "a46317b53866b5ec4f15b78f743a56c7f2b23ec1939d05c37d6e550dad016cfc",
    ),
    ModelEntry(
        "tf_efficientnetv2_s",
        "EfficientNetV2-S",
        "evaluate",
        "tf_efficientnetv2_s-fcc6468b46e4",
        42,
        623,
        "1725c5482526e9a64c1105d07dd2098884866aa1dd77ad6dcc816538938a7cef",
    ),
    ModelEntry(
        "deit_small_patch16_224",
        "DeiT-Small",
        "evaluate",
        "deit_small_patch16_224-2845b9b1ebbd",
        6,
        633,
        "5c5918f883a38f2bd30b824784cbf5dbd55a0ffb1e3da248ac60af45c8c28e3a",
    ),
    ModelEntry(
        "swin_tiny_patch4_window7_224",
        "Swin-Tiny",
        "evaluate",
        "swin_tiny_patch4_window7_224-f8479796ec01",
        30,
        643,
        "d13c838e920b0359cf5e49bd1d768055c0b1c1217c8a358ba995247b537f97c6",
    ),
    ModelEntry(
        "maxvit_tiny_tf_224",
        "MaxViT-Tiny",
        "reuse",
        "maxvit_tiny_tf_224-a99bd88517ec",
        5,
        650,
        "5f05b6c2c53aec56d4d9674185830d48acd3a1a621b7a2296bcd64f4328dd7ed",
        reuse_pred_filename="C_maxvit_orig_s42_test_preds.json",
        reuse_zip_csv="predictions/checkpoints/C_maxvit_orig_s42_anon_probs.csv",
        expected_reuse_test_correct=649,
        expected_reuse_test_f1_4dp="0.7545",
    ),
)


def _locate_run_dirs(root: Path, entry: ModelEntry) -> tuple[Path, Path]:
    """Locate (models_dir, results_dir) by campaign metadata after reorganization."""
    c2_m, c2_r = campaign2_reference_bases(root)
    cand_m, cand_r = c2_m / entry.model_key, c2_r / entry.model_key
    if (cand_r / "metadata.json").is_file():
        meta = json.loads((cand_r / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("id") == entry.run_id:
            return cand_m, cand_r
    # Fallback scan by metadata.json run_id across results/
    for mp in sorted((root / "results").rglob("metadata.json")):
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("id") == entry.run_id:
            rdir = mp.parent
            rel = rdir.relative_to(root / "results")
            mdir = root / "models" / rel
            if (mdir / "checkpoints/best.pt").is_file():
                return mdir, rdir
    raise RuntimeError(
        f"cannot locate completed run {entry.run_id} ({entry.model_key}) by metadata"
    )


def _build_consistent_anon_maps(
    test_ids: list[str],
    test_groups: dict[str, str],
    test_truth: dict[str, int],
    *,
    salt_study: str = PRIOR_EVAL_STUDY_ID,
    salt_spec_sha: str = PRIOR_SPEC_SHA256,
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Build deterministic anonymized ID and group mappings identical to internal_test_224."""
    salt = fingerprint([salt_study, salt_spec_sha])[:16]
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
    assert len(set(anon_id_by_sid.values())) == len(test_ids), "anon_id bijection violated"
    return anon_id_by_sid, anon_group_by_id, unique_test_groups


def verify_all_eight_models(
    root: Path, *, expected_val_ids: set[str]
) -> tuple[
    dict[str, dict[str, object]],
    dict[str, dict[str, np.ndarray]],
    dict[str, int],
    dict[str, object],
]:
    """Verify all 8 seed-42 checkpoints, policies, hashes (pre-load), and stored val records."""
    verified: dict[str, dict[str, object]] = {}
    val_probs: dict[str, dict[str, np.ndarray]] = {}
    truth_ref: dict[str, int] | None = None
    expected_vocab = vocabulary()
    ref_policy: dict[str, object] | None = None
    policy_differences: list[dict[str, object]] = []

    for entry in LOCKED_MODELS:
        mdir, rdir = _locate_run_dirs(root, entry)
        best_pt = mdir / "checkpoints/best.pt"
        for req in (
            rdir / "metadata.json",
            rdir / "state.json",
            rdir / "artifacts.json",
            rdir / "val_metrics.json",
            best_pt,
        ):
            if not req.is_file():
                raise RuntimeError(f"{entry.model_key}: missing artifact {req}")

        meta = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
        st = json.loads((rdir / "state.json").read_text(encoding="utf-8"))
        arts = json.loads((rdir / "artifacts.json").read_text(encoding="utf-8"))
        vm = json.loads((rdir / "val_metrics.json").read_text(encoding="utf-8"))
        ident = meta.get("identity", {})
        tr_cfg = ident.get("config", {}).get("training", {})
        dt_cfg = ident.get("config", {}).get("data", {})
        md_cfg = ident.get("config", {}).get("model", {})
        tpol = ident.get("training_policy", {})
        enc = ALL_ENCODERS[str(md_cfg["name"])]

        if st.get("status") != "completed":
            raise RuntimeError(f"{entry.model_key}: run not completed ({st.get('status')!r})")
        if meta.get("id") != entry.run_id:
            raise RuntimeError(f"{entry.model_key}: run_id {meta.get('id')!r} != {entry.run_id!r}")
        if meta.get("key") != entry.model_key:
            raise RuntimeError(f"{entry.model_key}: key mismatch {meta.get('key')!r}")
        if ident.get("campaign") != EXPECTED_CAMPAIGN:
            raise RuntimeError(
                f"{entry.model_key}: campaign {ident.get('campaign')!r} != {EXPECTED_CAMPAIGN!r}"
            )
        if int(tr_cfg.get("seed", -1)) != 42:
            raise RuntimeError(f"{entry.model_key}: seed {tr_cfg.get('seed')} != 42")
        if int(st.get("best_epoch", -1)) != entry.best_epoch:
            raise RuntimeError(
                f"{entry.model_key}: best_epoch {st.get('best_epoch')} != {entry.best_epoch}"
            )
        if dt_cfg.get("size") != 224 or dt_cfg.get("cache_version") != "native_union_v1":
            raise RuntimeError(f"{entry.model_key}: unexpected resolution/cache")
        if ident.get("split_fingerprint") != SPLIT_FINGERPRINT:
            raise RuntimeError(f"{entry.model_key}: split_fingerprint mismatch")
        if ident.get("native_cache") != NATIVE_INDEX_SHA256:
            raise RuntimeError(f"{entry.model_key}: native_cache mismatch")

        # Hash checkpoint on disk BEFORE loading any weights
        actual_sha = file_hash(best_pt)
        if actual_sha != entry.best_sha256:
            raise RuntimeError(f"{entry.model_key}: best.pt SHA-256 mismatch")
        if arts.get("best") != entry.best_sha256 or vm.get("best_sha256") != entry.best_sha256:
            raise RuntimeError(f"{entry.model_key}: artifacts/val_metrics best_sha256 mismatch")
        if (
            vm.get("split_fingerprint") != SPLIT_FINGERPRINT
            or vm.get("vocabulary") != expected_vocab
        ):
            raise RuntimeError(f"{entry.model_key}: val_metrics split/vocabulary mismatch")

        pm, tr = _load_strict_prob_map(
            vm.get("records", []), expected_val_ids, source=f"{entry.model_key}/val_metrics.json"
        )
        if truth_ref is None:
            truth_ref = tr
        elif tr != truth_ref:
            raise RuntimeError(f"{entry.model_key}: validation truth mismatch across models")
        val_correct = sum(1 for sid in expected_val_ids if int(np.argmax(pm[sid])) == tr[sid])
        if val_correct != entry.expected_val_correct:
            raise RuntimeError(
                f"{entry.model_key}: stored val correct {val_correct} != expected {entry.expected_val_correct}"
            )

        if ref_policy is None:
            ref_policy = tpol
        elif tpol != ref_policy:
            policy_differences.append({"model": entry.model_key, "training_policy": tpol})

        model_info = ident.get("model", {})
        verified[entry.model_key] = {
            "model_key": entry.model_key,
            "display_name": entry.display_name,
            "action": entry.action,
            "run_id": entry.run_id,
            "campaign": EXPECTED_CAMPAIGN,
            "seed": 42,
            "best_epoch": entry.best_epoch,
            "best_sha256": actual_sha,
            "val_correct": val_correct,
            "val_total": TARGET_VAL,
            "val_accuracy": float(val_correct / TARGET_VAL),
            "encoder_name": str(md_cfg["name"]),
            "head_type": str(model_info.get("head_type", "unknown")),
            "mask_loss": bool(model_info.get("mask_loss", False)),
            "interpolation": str(enc.interpolation),
            "mean": list(enc.mean),
            "std": list(enc.std),
            "batch": int(tr_cfg["batch"]),
            "accumulation": int(tr_cfg["accumulation"]),
            "precision": str(tr_cfg["precision"]),
            "backbone_lr": float(tr_cfg["backbone_lr"]),
            "head_lr": float(tr_cfg["lr"]),
            "weight_decay": float(tr_cfg["weight_decay"]),
            "results_dir": str(rdir.relative_to(root)),
            "models_dir": str(mdir.relative_to(root)),
            "best_pt_abs": str(best_pt),
            "metadata_abs": str(rdir / "metadata.json"),
        }
        val_probs[entry.model_key] = pm

    assert truth_ref is not None
    policy_audit = {
        "shared_training_policy_identical_across_8": len(policy_differences) == 0,
        "shared_training_policy": ref_policy,
        "training_policy_differences": policy_differences,
        "architectural_and_preprocessing_notes": [
            "SEEDRA uses head_type=revised_seedra with auxiliary foreground mask supervision (mask_loss=True, coef=0.1); all seven baselines use head_type=linear and mask_loss=False.",
            "EfficientNetV2-S (tf_efficientnetv2_s) uses pretrained normalization mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]; all other seven models use ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].",
            "All eight models share bicubic 224x224 aspect-preserving letterboxing (neutral fill 128), cropped RGB with original-RGB fallback on invalid masks, batch=4, BF16, eval + inference_mode.",
        ],
    }
    return verified, val_probs, truth_ref, policy_audit


def _run_strict_record_self_tests(val_ids: list[str]) -> dict[str, bool]:
    """Verify duplicate, omission, non-finite, malformed, and invalid-ID rejection."""
    rejected: dict[str, bool] = {}
    for name, bad_recs in (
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
        (
            "invalid_id",
            [
                {"sample_id": val_ids[0], "truth": 0, "probability": [0.125] * 8},
                {"sample_id": "invalid_unknown_id", "truth": 0, "probability": [0.125] * 8},
            ],
        ),
    ):
        ok = False
        try:
            _load_strict_prob_map(bad_recs, {val_ids[0], val_ids[1]}, source=name)
        except ValueError:
            ok = True
        assert ok, f"failed to reject {name}"
        rejected[name] = True
    return rejected


def verify_six_baselines_val_parity(
    root: Path,
    verified: dict[str, dict[str, object]],
    saved_val_probs: dict[str, dict[str, np.ndarray]],
    val_truth: dict[str, int],
    val_rows: list[dict[str, object]],
    val_ids: list[str],
    index: dict[str, object],
) -> dict[str, object]:
    """Run live validation inference for the 6 remaining models and match saved val predictions 1:1."""
    val_id_fset = frozenset(val_ids)
    per_model: dict[str, dict[str, object]] = {}
    for entry in LOCKED_MODELS:
        if entry.action != "evaluate":
            continue
        slot = CheckpointSlot(
            "baseline_s42",
            entry.model_key,
            42,
            entry.run_id,
            entry.best_epoch,
            entry.best_sha256,
        )
        out = infer_checkpoint_deterministic(
            root,
            slot,
            verified[entry.model_key],
            val_rows,
            index,
            expected_ids=val_id_fset,
            partition_label="val_parity",
        )
        pm, tr = _load_strict_prob_map(
            out["records"], set(val_ids), source=f"{entry.model_key}/val_parity"
        )
        if tr != val_truth:
            raise RuntimeError(f"val_parity truth mismatch for {entry.model_key}")
        saved_pm = saved_val_probs[entry.model_key]
        pred_mm = sum(1 for s in val_ids if int(np.argmax(pm[s])) != int(np.argmax(saved_pm[s])))
        max_diff = max(float(np.abs(pm[s] - saved_pm[s]).max()) for s in val_ids)
        if pred_mm != 0 or max_diff > 1e-3:
            raise RuntimeError(
                f"val_parity mismatch for {entry.model_key}: pred_mismatches={pred_mm}, "
                f"max_prob_diff={max_diff}"
            )
        per_model[entry.model_key] = {
            "pred_mismatches": pred_mm,
            "max_prob_abs_diff": round(max_diff, 8),
            "fallback_count": int(out["fallback_count"]),
            "seconds": float(out["seconds"]),
        }
        print(
            f"[val_parity:{entry.model_key}] 0/{len(val_ids)} mismatches, "
            f"max_diff={max_diff:.2e} ({out['seconds']:.1f}s)",
            file=sys.stderr,
        )
    return {"all_6_parity_ok": True, "per_model": per_model}


def load_reused_test_prediction(
    root: Path,
    entry: ModelEntry,
    *,
    test_ids: list[str],
    test_truth: dict[str, int],
    test_groups: dict[str, str],
) -> tuple[dict[str, object], str]:
    """Load already-evaluated SEEDRA / MaxViT s42 test predictions strictly by identity (never re-infer)."""
    test_id_set = set(test_ids)
    # 1. Primary path: local results/internal_test_224/predictions/
    candidates: list[Path] = []
    if entry.reuse_pred_filename:
        direct = confined(root, f"{PRIOR_TEST_DIR_REL}/predictions/{entry.reuse_pred_filename}")
        if direct.is_file():
            candidates.append(direct)
    # 2. Secondary path: locate moved JSON by identity under results/
    if not candidates:
        for jp in sorted((root / "results").rglob("*test_preds.json")):
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if doc.get("run_id") == entry.run_id and doc.get("best_sha256") == entry.best_sha256:
                candidates.append(jp)
                break

    if candidates:
        src_path = candidates[0]
        doc = json.loads(src_path.read_text(encoding="utf-8"))
        if (
            doc.get("run_id") != entry.run_id
            or doc.get("best_sha256") != entry.best_sha256
            or doc.get("split_fingerprint") != SPLIT_FINGERPRINT
            or int(doc.get("samples", -1)) != TARGET_TEST
        ):
            raise RuntimeError(f"reused test prediction metadata mismatch in {src_path}")
        pm, tr = _load_strict_prob_map(doc["records"], test_id_set, source=str(src_path))
        if tr != test_truth:
            raise RuntimeError(f"reused test truth mismatch in {src_path}")
        source_desc = str(src_path.relative_to(root))
    else:
        # 3. Fallback: recover individual CSV from verified original internal review ZIP
        zip_path = confined(root, PRIOR_TEST_ZIP_REL)
        if not zip_path.is_file() or file_hash(zip_path) != PRIOR_TEST_ZIP_SHA256:
            raise RuntimeError(f"cannot recover {entry.model_key}: missing/invalid {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            fspec = json.loads(zf.read("frozen_spec.json").decode("utf-8"))
            anon_id_by_sid, anon_group_by_id, _ = _build_consistent_anon_maps(
                test_ids,
                test_groups,
                test_truth,
                salt_study=str(fspec["spec"]["study"]),
                salt_spec_sha=str(fspec["spec_sha256"]),
            )
            sid_by_anon = {aid: sid for sid, aid in anon_id_by_sid.items()}
            assert len(sid_by_anon) == len(test_ids)
            assert entry.reuse_zip_csv is not None
            rows_csv = list(
                csv.DictReader(io.StringIO(zf.read(entry.reuse_zip_csv).decode("utf-8")))
            )
        recs = []
        fb_count = 0
        for r in rows_csv:
            aid = r["anon_id"]
            if aid not in sid_by_anon:
                raise RuntimeError(f"unknown anon_id {aid} in {entry.reuse_zip_csv}")
            sid = sid_by_anon[aid]
            if r["anon_group"] != anon_group_by_id[sid] or int(r["truth"]) != test_truth[sid]:
                raise RuntimeError(f"group/truth mismatch recovering {sid} from ZIP")
            probs_v = [float(r[f"prob_{c}"]) for c in range(8)]
            vf = bool(int(r["view_fallback"]))
            fb_count += int(vf)
            recs.append(
                {
                    "sample_id": sid,
                    "truth": int(r["truth"]),
                    "prediction": int(r["prediction"]),
                    "probability": probs_v,
                    "actual_view": "original" if vf else "cropped",
                    "view_fallback": vf,
                    "fallback": "recovered_from_zip" if vf else "",
                }
            )
        pm, tr = _load_strict_prob_map(
            recs, test_id_set, source=f"{PRIOR_TEST_ZIP_REL}:{entry.reuse_zip_csv}"
        )
        assert tr == test_truth
        doc = {
            "schema": 1,
            "study": STUDY_ID,
            "partition": "v4_internal_test",
            "slot": f"{entry.model_key}_s42",
            "model_key": entry.model_key,
            "seed": 42,
            "run_id": entry.run_id,
            "best_epoch": entry.best_epoch,
            "best_sha256": entry.best_sha256,
            "split_version": SPLIT_VERSION,
            "split_fingerprint": SPLIT_FINGERPRINT,
            "vocabulary": vocabulary(),
            "samples": len(recs),
            "fallback_count": fb_count,
            "records": recs,
        }
        source_desc = f"{PRIOR_TEST_ZIP_REL}:{entry.reuse_zip_csv}"

    # Verify expected single-model checks (SEEDRA 650/758 F1 0.7653; MaxViT 649/758 F1 0.7545)
    preds = {sid: int(np.argmax(pm[sid])) for sid in test_ids}
    sc = score_system(preds, test_truth, test_ids, routed_by_id=dict.fromkeys(test_ids, False))
    if (
        entry.expected_reuse_test_correct is not None
        and sc["correct"] != entry.expected_reuse_test_correct
    ):
        raise RuntimeError(
            f"reused {entry.model_key} correct={sc['correct']} != expected {entry.expected_reuse_test_correct}"
        )
    if (
        entry.expected_reuse_test_f1_4dp is not None
        and f"{sc['macro_f1']:.4f}" != entry.expected_reuse_test_f1_4dp
    ):
        raise RuntimeError(
            f"reused {entry.model_key} macro_f1={sc['macro_f1']:.6f} != expected {entry.expected_reuse_test_f1_4dp}"
        )
    if int(doc["fallback_count"]) != EXPECTED_TEST_FALLBACKS:
        raise RuntimeError(
            f"reused {entry.model_key} fallback_count={doc['fallback_count']} != {EXPECTED_TEST_FALLBACKS}"
        )
    return doc, source_desc


def _competition_ranks(values_by_key: dict[str, float]) -> dict[str, dict[str, object]]:
    """Standard competition ranking (1 = best) with explicit tie counts."""
    ordered = sorted(values_by_key.values(), reverse=True)
    out: dict[str, dict[str, object]] = {}
    for k, v in values_by_key.items():
        better = sum(1 for x in ordered if x > v + 1e-12)
        tied = sum(1 for x in ordered if abs(x - v) <= 1e-12)
        rank = better + 1
        out[k] = {
            "rank": rank,
            "tied_count": tied,
            "is_tied": tied > 1,
            "label": f"{rank}/{len(values_by_key)}" + (f" (tied ×{tied})" if tied > 1 else ""),
        }
    return out


def _defective_kumra_metrics(
    preds_by_id: dict[str, int], truth_by_id: dict[str, int], ids: list[str]
) -> dict[str, object]:
    """Count how many of the 75 defective Kumra seeds (c1 n=30, c5 n=45) are accepted as good."""
    c1_ids = [s for s in ids if truth_by_id[s] == 1]
    c5_ids = [s for s in ids if truth_by_id[s] == 5]
    dk_ids = c1_ids + c5_ids
    assert len(c1_ids) == 30 and len(c5_ids) == 45 and len(dk_ids) == 75
    acc_good_c1 = sum(1 for s in c1_ids if (preds_by_id[s] & 1) == 0)
    acc_good_c5 = sum(1 for s in c5_ids if (preds_by_id[s] & 1) == 0)
    acc_good_tot = acc_good_c1 + acc_good_c5
    return {
        "defective_kumra_total": len(dk_ids),
        "accepted_as_good": acc_good_tot,
        "accepted_as_good_rate": float(acc_good_tot / len(dk_ids)),
        "c1_licensed_kumra_bad_total": len(c1_ids),
        "c1_accepted_as_good": acc_good_c1,
        "c5_unlicensed_kumra_bad_total": len(c5_ids),
        "c5_accepted_as_good": acc_good_c5,
    }


def _build_report_and_zip(
    root: Path,
    *,
    results_root: Path,
    out_zip: Path,
    frozen_spec: dict[str, object],
    spec_sha256: str,
    verified: dict[str, dict[str, object]],
    policy_audit: dict[str, object],
    record_self_tests: dict[str, bool],
    val_parity: dict[str, object],
    test_docs: dict[str, dict[str, object]],
    test_probs: dict[str, dict[str, np.ndarray]],
    reuse_sources: dict[str, str],
    test_truth: dict[str, int],
    test_groups: dict[str, str],
    test_ids: list[str],
    test_id_set: set[str],
    all_raw_ids: set[str],
    split_audit: dict[str, object],
    prior_v4_evals: list[str],
    v4_log_path: Path,
) -> dict[str, object]:
    """Score all 8 single-seed models, compute SEEDRA-minus-baseline bootstraps, write REPORT & ZIP."""
    anon_id_by_sid, anon_group_by_id, unique_test_groups = _build_consistent_anon_maps(
        test_ids, test_groups, test_truth
    )
    ordered_keys = [e.model_key for e in LOCKED_MODELS]
    preds_by_model = {
        k: {sid: int(np.argmax(test_probs[k][sid])) for sid in test_ids} for k in ordered_keys
    }
    unrouted = dict.fromkeys(test_ids, False)

    scores: dict[str, dict[str, object]] = {}
    for entry in LOCKED_MODELS:
        k = entry.model_key
        sc = score_system(preds_by_model[k], test_truth, test_ids, routed_by_id=unrouted)
        sc["val_correct"] = verified[k]["val_correct"]
        sc["val_total"] = verified[k]["val_total"]
        sc["val_accuracy"] = verified[k]["val_accuracy"]
        sc["defective_kumra"] = _defective_kumra_metrics(preds_by_model[k], test_truth, test_ids)
        sc["action"] = entry.action
        sc["source"] = reuse_sources.get(k, f"evaluated:{k}")
        scores[k] = sc

    acc_ranks = _competition_ranks({k: float(scores[k]["accuracy"]) for k in ordered_keys})
    f1_ranks = _competition_ranks({k: float(scores[k]["macro_f1"]) for k in ordered_keys})

    # Cross-architecture defective miss consensus (all 269 true bad + 75 defective Kumra)
    true_bad_ids = [s for s in test_ids if (test_truth[s] & 1) == 1]
    def_kumra_ids = [s for s in test_ids if test_truth[s] in (1, 5)]
    miss_counts_bad = {
        s: sum(1 for k in ordered_keys if (preds_by_model[k][s] & 1) == 0) for s in true_bad_ids
    }
    miss_counts_kumra = {s: miss_counts_bad[s] for s in def_kumra_ids}
    defect_consensus = {
        "true_bad_total": len(true_bad_ids),
        "missed_by_all_8_models": sum(1 for c in miss_counts_bad.values() if c == 8),
        "missed_by_ge_6_models": sum(1 for c in miss_counts_bad.values() if c >= 6),
        "missed_by_ge_4_models": sum(1 for c in miss_counts_bad.values() if c >= 4),
        "missed_by_at_least_1_model": sum(1 for c in miss_counts_bad.values() if c >= 1),
        "mean_bad_called_good_across_8": round(
            float(np.mean([scores[k]["bad_called_good"] for k in ordered_keys])), 2
        ),
        "min_bad_called_good_across_8": int(
            min(scores[k]["bad_called_good"] for k in ordered_keys)
        ),
        "max_bad_called_good_across_8": int(
            max(scores[k]["bad_called_good"] for k in ordered_keys)
        ),
        "defective_kumra_total": len(def_kumra_ids),
        "defective_kumra_missed_by_all_8": sum(1 for c in miss_counts_kumra.values() if c == 8),
        "defective_kumra_missed_by_ge_6": sum(1 for c in miss_counts_kumra.values() if c >= 6),
        "defective_kumra_missed_by_ge_4": sum(1 for c in miss_counts_kumra.values() if c >= 4),
        "defective_kumra_mean_accepted_good": round(
            float(
                np.mean([scores[k]["defective_kumra"]["accepted_as_good"] for k in ordered_keys])
            ),
            2,
        ),
        "defective_kumra_min_accepted_good": int(
            min(scores[k]["defective_kumra"]["accepted_as_good"] for k in ordered_keys)
        ),
        "defective_kumra_max_accepted_good": int(
            max(scores[k]["defective_kumra"]["accepted_as_good"] for k in ordered_keys)
        ),
    }

    # Paired SEEDRA minus baseline contrasts (10,000 common whole-group draws within true joint class, seed 42)
    paired_contrasts: dict[str, dict[str, object]] = {}
    for entry in LOCKED_MODELS[1:]:
        k = entry.model_key
        # base_preds = baseline, new_preds = seedra => delta = SEEDRA - baseline!
        paired_contrasts[f"seedra_minus_{k}"] = paired_contrast_with_bootstrap(
            preds_by_model[k],
            preds_by_model["seedra"],
            unrouted,
            test_truth,
            anon_group_by_id,
            test_ids,
            reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED,
        )

    # Read-only reference to prior 3-seed ensembles (NO new computations!)
    prior_ensembles_context: dict[str, object] | None = None
    prior_sum_path = confined(root, f"{PRIOR_TEST_DIR_REL}/summary.json")
    if prior_sum_path.is_file():
        ps = json.loads(prior_sum_path.read_text(encoding="utf-8"))
        prior_ensembles_context = {
            "source_summary": f"{PRIOR_TEST_DIR_REL}/summary.json",
            "source_spec_sha256": ps.get("frozen_spec_sha256"),
            "systems": {
                sk: {
                    "correct": ps["systems"][sk]["correct"],
                    "samples": ps["systems"][sk]["samples"],
                    "accuracy": ps["systems"][sk]["accuracy"],
                    "macro_f1": ps["systems"][sk]["macro_f1"],
                    "bad_called_good": ps["systems"][sk]["bad_called_good"],
                    "good_called_bad": ps["systems"][sk]["good_called_bad"],
                }
                for sk in ("A", "B", "C")
            },
        }

    # Write combined 8-model prediction CSVs (local with sample_id + anonymized for ZIP)
    def _eight_csv(include_raw_ids: bool) -> str:
        fields = [
            *(["sample_id"] if include_raw_ids else []),
            "anon_id",
            "anon_group",
            "truth",
            *[f"pred_{k}" for k in ordered_keys],
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for sid in test_ids:
            row: dict[str, object] = {
                "anon_id": anon_id_by_sid[sid],
                "anon_group": anon_group_by_id[sid],
                "truth": int(test_truth[sid]),
            }
            if include_raw_ids:
                row["sample_id"] = sid
            for k in ordered_keys:
                row[f"pred_{k}"] = int(preds_by_model[k][sid])
            w.writerow(row)
        return buf.getvalue()

    def _model_anon_probs_csv(recs: list[dict[str, object]]) -> str:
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

    with runs.atomic(results_root / "predictions/eight_model_test_predictions.csv") as tmp:
        tmp.write_text(_eight_csv(include_raw_ids=True), encoding="utf-8")

    # Summary CSV (exact 8 rows in original order)
    sum_csv_buf = io.StringIO()
    sum_fields = [
        "order",
        "model_key",
        "display_name",
        "action",
        "run_id",
        "best_epoch",
        "val_correct",
        "val_accuracy",
        "test_correct",
        "test_samples",
        "test_accuracy",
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
        "defective_kumra_accepted_good",
        "defective_kumra_total",
        "acc_rank",
        "macro_f1_rank",
    ]
    sw = csv.DictWriter(sum_csv_buf, fieldnames=sum_fields)
    sw.writeheader()
    for idx, entry in enumerate(LOCKED_MODELS, 1):
        k = entry.model_key
        s = scores[k]
        dk = s["defective_kumra"]
        sw.writerow(
            {
                "order": idx,
                "model_key": k,
                "display_name": entry.display_name,
                "action": entry.action,
                "run_id": entry.run_id,
                "best_epoch": entry.best_epoch,
                "val_correct": s["val_correct"],
                "val_accuracy": s["val_accuracy"],
                "test_correct": s["correct"],
                "test_samples": s["samples"],
                "test_accuracy": s["accuracy"],
                "macro_f1": s["macro_f1"],
                "balanced_accuracy": s["balanced_accuracy"],
                "license_acc": s["attributes"]["license_status"]["accuracy"],
                "crop_acc": s["attributes"]["crop_type"]["accuracy"],
                "quality_acc": s["attributes"]["quality"]["accuracy"],
                "bad_called_good": s["bad_called_good"],
                "true_bad_total": s["true_bad_total"],
                "bad_called_good_rate": s["bad_called_good_rate"],
                "good_called_bad": s["good_called_bad"],
                "true_good_total": s["true_good_total"],
                "good_called_bad_rate": s["good_called_bad_rate"],
                "defective_kumra_accepted_good": dk["accepted_as_good"],
                "defective_kumra_total": dk["defective_kumra_total"],
                "acc_rank": acc_ranks[k]["rank"],
                "macro_f1_rank": f1_ranks[k]["rank"],
            }
        )
    with runs.atomic(results_root / "summary.csv") as tmp:
        tmp.write_text(sum_csv_buf.getvalue(), encoding="utf-8")

    runs.put_json(results_root / "paired_contrasts.json", paired_contrasts)

    summary_doc = {
        "schema": 1,
        "study": STUDY_ID,
        "generated_utc": _utc(),
        "frozen_spec_sha256": spec_sha256,
        "campaign": EXPECTED_CAMPAIGN,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "test_id_fingerprint": HOLDOUT_SHA256,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "benchmark_disclosure": (
            "Single-seed (seed 42) internal grouped benchmark on classification_v4_burst_70_15_15 "
            "(n=758, 27 whole burst groups, 3 localization fallbacks kept in denominator). "
            "Follows inspection of the prior v4 internal test evaluation (results/internal_test_224/). "
            "Split audit records 61 historical preprocessing references in test; external "
            "performance remains unknown and Ujjal's external collection remains sealed."
        ),
        "reused_runs_count": sum(1 for e in LOCKED_MODELS if e.action == "reuse"),
        "newly_evaluated_runs_count": sum(1 for e in LOCKED_MODELS if e.action == "evaluate"),
        "reuse_sources": reuse_sources,
        "prior_v4_evaluations_found": prior_v4_evals,
        "test_fallback_count": EXPECTED_TEST_FALLBACKS,
        "policy_audit": policy_audit,
        "record_self_tests": record_self_tests,
        "live_validation_parity_6_baselines": val_parity,
        "split_audit_limitations": {
            "annotated_partitions": split_audit.get("annotated_partitions"),
            "annotated_total": split_audit.get("annotated_total"),
            "partition_groups_per_class": split_audit.get("partition_groups_per_class"),
            "single_group_classes": split_audit.get("single_group_classes"),
        },
        "seedra_ranks": {
            "accuracy": acc_ranks["seedra"],
            "macro_f1": f1_ranks["seedra"],
        },
        "all_ranks": {"accuracy": acc_ranks, "macro_f1": f1_ranks},
        "models": scores,
        "defect_consensus": defect_consensus,
        "paired_seedra_minus_baseline": paired_contrasts,
        "prior_ensembles_context_no_new_computations": prior_ensembles_context,
        "checkpoints": {
            k: {fk: fv for fk, fv in info.items() if not fk.endswith("_abs")}
            for k, info in verified.items()
        },
    }
    runs.put_json(results_root / "summary.json", summary_doc)

    # Render concise REPORT.md
    vocab_joint = vocabulary()["joint"]
    gpc = paired_contrasts["seedra_minus_convnext_tiny"]["groups_per_class"]
    cn_c = paired_contrasts["seedra_minus_convnext_tiny"]
    cn_b = cn_c["bootstrap"]

    lines = [
        "# SEEDRA — Eight-Model Single-Seed Internal Grouped Test Comparison (v4, n = 758)",
        "",
        f"> **Single-Seed Internal Grouped Benchmark Disclosure:** Seed 42 only (`{EXPECTED_CAMPAIGN}`), evaluated on `{SPLIT_VERSION}` (`n = 758` across `27` whole burst groups; test ID fingerprint `{HOLDOUT_SHA256}`; `3/758` original-RGB localization fallbacks retained in denominator). This comparison follows inspection of the prior v4 internal test evaluation (`{PRIOR_TEST_DIR_REL}/`). Split audit records **`{split_audit.get('annotated_partitions', {}).get('test', 61)}` historical preprocessing references in test**. External generalization remains unknown; Ujjal's external collection remains sealed. Historical v2 ledger (`outputs/confirmatory/`) untouched.",
        "",
        "## 1. Eight-Model Single-Seed Comparison Table (Original Order, `n = 758`)",
        "| # | Model | Source | Val Acc (`n=757`) | Test Correct / 758 | Test Acc | Macro-F1 | Balanced Acc | Lic / Crop / Qual Acc |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, entry in enumerate(LOCKED_MODELS, 1):
        k = entry.model_key
        s = scores[k]
        src_lbl = "Reused" if entry.action == "reuse" else "Evaluated"
        lines.append(
            f"| {idx} | **{entry.display_name}** (`{k}`) | {src_lbl} | "
            f"{s['val_correct']}/757 ({s['val_accuracy'] * 100:.2f}%) | "
            f"**{s['correct']}/758** | **{s['accuracy'] * 100:.2f}%** | **{s['macro_f1']:.4f}** | "
            f"{s['balanced_accuracy'] * 100:.2f}% | "
            f"{s['attributes']['license_status']['accuracy'] * 100:.2f}% / "
            f"{s['attributes']['crop_type']['accuracy'] * 100:.2f}% / "
            f"{s['attributes']['quality']['accuracy'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            f"- **SEEDRA Rank on Test Accuracy:** `{acc_ranks['seedra']['label']}` (`{scores['seedra']['correct']}/758`, `{scores['seedra']['accuracy'] * 100:.2f}%`).",
            f"- **SEEDRA Rank on Test Macro-F1:** `{f1_ranks['seedra']['label']}` (`{scores['seedra']['macro_f1']:.6f}`).",
            "- **Protocol note:** No checkpoint selection or tuning was performed using test scores; ranks alone do not establish statistical superiority.",
            "",
            "## 2. Quality Error Analysis & Defective Kumra Acceptance (`n = 75`)",
            "| Model | Bad → Good / 269 | Good → Bad / 489 | Defective Kumra Accepted Good / 75 (`c1 /30`, `c5 /45`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for entry in LOCKED_MODELS:
        k = entry.model_key
        s = scores[k]
        dk = s["defective_kumra"]
        lines.append(
            f"| {entry.display_name} | {s['bad_called_good']}/269 ({s['bad_called_good_rate'] * 100:.2f}%) | "
            f"{s['good_called_bad']}/489 ({s['good_called_bad_rate'] * 100:.2f}%) | "
            f"**{dk['accepted_as_good']}/75** ({dk['accepted_as_good_rate'] * 100:.2f}%) "
            f"(`c1`: {dk['c1_accepted_as_good']}/30, `c5`: {dk['c5_accepted_as_good']}/45) |"
        )
    lines.extend(
        [
            "",
            f"- **Cross-architecture defect misses:** Across all 8 models, mean defective-called-good is `{defect_consensus['mean_bad_called_good_across_8']}/269` (range `{defect_consensus['min_bad_called_good_across_8']}–{defect_consensus['max_bad_called_good_across_8']}`); **`{defect_consensus['missed_by_all_8_models']}/269`** defective seeds were accepted as good by **all 8 architectures** (`{defect_consensus['missed_by_ge_6_models']}/269` by ≥ 6 models, `{defect_consensus['missed_by_ge_4_models']}/269` by ≥ 4 models).",
            f"- **Defective Kumra specifically (`75` total = `30` c1 + `45` c5):** Mean accepted as good is **`{defect_consensus['defective_kumra_mean_accepted_good']}/75`** (range `{defect_consensus['defective_kumra_min_accepted_good']}–{defect_consensus['defective_kumra_max_accepted_good']}`); **`{defect_consensus['defective_kumra_missed_by_all_8']}/75`** were accepted as good by **all 8 models** (`{defect_consensus['defective_kumra_missed_by_ge_6']}/75` by ≥ 6 models, `{defect_consensus['defective_kumra_missed_by_ge_4']}/75` by ≥ 4 models). Defective Kumra misses are therefore pervasive across all tested architectures rather than isolated to SEEDRA.",
            "",
            "## 3. Paired SEEDRA Minus Baseline Comparisons (10,000 Common Whole-Group Draws, Seed 42)",
            "- **Test burst groups per true joint class (`27` total):** "
            + ", ".join(f"`c{c}`={gpc[str(c)]}" for c in range(8))
            + ". **Single-group flag:** Class 7 (`unlicensed/usta/bad`, `n=65`) has only **1 test burst group (`tg_27`)**, yielding zero within-class bootstrap variance; treat all intervals below as **descriptive**.",
            f"- **Same-backbone highlight (`SEEDRA − ConvNeXt-Tiny`):** Net `{cn_c['net_correct']:+d}` images (`+{cn_c['corrected']}` / `−{cn_c['lost']}`), ΔAcc `{cn_b['accuracy_delta_observed'] * 100:+.2f} pp` (`[{cn_b['accuracy_delta_ci95'][0] * 100:+.2f}, {cn_b['accuracy_delta_ci95'][1] * 100:+.2f}]`), ΔMacro-F1 `{cn_b['macro_f1_delta_observed'] * 100:+.2f} pp` (`[{cn_b['macro_f1_delta_ci95'][0] * 100:+.2f}, {cn_b['macro_f1_delta_ci95'][1] * 100:+.2f}]`), ΔBad→Good rate `{cn_b['bad_called_good_rate_delta_observed'] * 100:+.2f} pp` (`[{cn_b['bad_called_good_rate_delta_ci95'][0] * 100:+.2f}, {cn_b['bad_called_good_rate_delta_ci95'][1] * 100:+.2f}]`), Group W/L/T `{cn_c['group_wins']}/{cn_c['group_losses']}/{cn_c['group_ties']}`.",
            "",
            "| Contrast (`SEEDRA − Baseline`) | Corrected / Lost (Net) | ΔAcc (95% CI) | ΔMacro-F1 (95% CI) | ΔBad→Good Rate (95% CI) | Group W/L/T |",
            "|---|---:|---|---|---|---:|",
        ]
    )
    for entry in LOCKED_MODELS[1:]:
        k = entry.model_key
        c = paired_contrasts[f"seedra_minus_{k}"]
        b = c["bootstrap"]
        lines.append(
            f"| SEEDRA − {entry.display_name} | +{c['corrected']} / −{c['lost']} ({c['net_correct']:+d}) | "
            f"`{b['accuracy_delta_observed'] * 100:+.2f} pp` (`[{b['accuracy_delta_ci95'][0] * 100:+.2f}, {b['accuracy_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{b['macro_f1_delta_observed'] * 100:+.2f} pp` (`[{b['macro_f1_delta_ci95'][0] * 100:+.2f}, {b['macro_f1_delta_ci95'][1] * 100:+.2f}]`) | "
            f"`{b['bad_called_good_rate_delta_observed'] * 100:+.2f} pp` (`[{b['bad_called_good_rate_delta_ci95'][0] * 100:+.2f}, {b['bad_called_good_rate_delta_ci95'][1] * 100:+.2f}]`) | "
            f"{c['group_wins']}/{c['group_losses']}/{c['group_ties']} |"
        )

    lines.extend(["", "## 4. Per-Class Recall (%) & Confusion Matrices"])
    lines.append(
        "| Model | "
        + " | ".join(
            f"c{c} (n={scores['seedra']['per_class'][str(c)]['support']})" for c in range(8)
        )
        + " |"
    )
    lines.append("|---|" + "---:|" * 8)
    for entry in LOCKED_MODELS:
        s = scores[entry.model_key]
        lines.append(
            f"| {entry.display_name} | "
            + " | ".join(f"{s['per_class'][str(c)]['recall'] * 100:.1f}%" for c in range(8))
            + " |"
        )
    for entry in LOCKED_MODELS:
        k = entry.model_key
        cm = scores[k]["confusion_matrix"]
        lines.extend(
            [
                "",
                f"#### Confusion Matrix — {entry.display_name} (`{k}`)",
                "| True \\ Pred | "
                + " | ".join(f"c{c}" for c in range(8))
                + " | Support | Recall |",
                "|---|" + "---:|" * 10,
            ]
        )
        for c in range(8):
            pc = scores[k]["per_class"][str(c)]
            lines.append(
                f"| `c{c}` {vocab_joint[c]} | "
                + " | ".join(str(cm[c][j]) for j in range(8))
                + f" | {pc['support']} | {pc['recall'] * 100:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 5. Context — Previously Reported 3-Seed Ensembles (No New Computations)",
            f"- Source: `{PRIOR_TEST_DIR_REL}/summary.json` (kept strictly outside the single-seed 8-model table above):",
        ]
    )
    if prior_ensembles_context:
        for sk, desc in (
            ("A", "3-SEEDRA reference ensemble (seeds 42–44)"),
            ("B", "Primary routed 3-SEEDRA + 3 lower-LR MaxViT mean"),
            ("C", "Exploratory routed 3-SEEDRA + 3 orig-LR MaxViT majority"),
        ):
            ps = prior_ensembles_context["systems"][sk]
            lines.append(
                f"  - **{sk}** ({desc}): `{ps['correct']}/758` (`{ps['accuracy'] * 100:.2f}%`), Macro-F1 `{ps['macro_f1']:.6f}`, Bad→Good `{ps['bad_called_good']}/269`, Good→Bad `{ps['good_called_bad']}/489`."
            )

    max_val_diff = max(v["max_prob_abs_diff"] for v in val_parity["per_model"].values())
    tot_val_mm = sum(v["pred_mismatches"] for v in val_parity["per_model"].values())
    lines.extend(
        [
            "",
            "## 6. Verification & Preprocessing Notes",
            f"- Reused runs (`2`): `seedra` (`{reuse_sources['seedra']}`), `maxvit_tiny_tf_224` (`{reuse_sources['maxvit_tiny_tf_224']}`). Newly evaluated runs (`6`): `convnext_tiny`, `densenet201`, `resnet50`, `tf_efficientnetv2_s`, `deit_small_patch16_224`, `swin_tiny_patch4_window7_224`.",
            f"- Live validation parity across all 6 newly evaluated models: `{tot_val_mm}/757` prediction mismatches (`max_prob_abs_diff = {max_val_diff:.2e}`).",
            *[f"- {note}" for note in policy_audit["architectural_and_preprocessing_notes"]],
            f"- Frozen specification SHA-256: `{spec_sha256}`",
            "",
            "## 7. Reproduction",
            "```bash",
            "python scripts/studies/evaluate_internal_baselines.py --verify-only",
            "python scripts/studies/evaluate_internal_baselines.py",
            "```",
        ]
    )
    report_text = _scrub("\n".join(lines) + "\n", root)
    with runs.atomic(results_root / "REPORT.md") as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    # Package verified sanitized review ZIP
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    git_info, git_diff = _git_provenance(root)
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.csv": sum_csv_buf.getvalue().encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "paired_contrasts.json": _scrub(canonical(paired_contrasts), root).encode("utf-8"),
        "frozen_spec.json": _scrub(
            canonical({"spec_sha256": spec_sha256, "spec": frozen_spec}), root
        ).encode("utf-8"),
        "v4_baselines_evaluation_log.jsonl": _scrub(
            v4_log_path.read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "predictions/eight_model_anon.csv": _eight_csv(include_raw_ids=False).encode("utf-8"),
        "code/evaluate_internal_baselines.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
        "code/evaluate_internal_test.py": _scrub(
            (Path(__file__).resolve().parent / "evaluate_internal_test.py").read_text(
                encoding="utf-8"
            ),
            root,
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
    for entry in LOCKED_MODELS:
        k = entry.model_key
        entries[f"predictions/models/{k}_anon_probs.csv"] = _model_anon_probs_csv(
            test_docs[k]["records"]
        ).encode("utf-8")

    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = hashlib.sha256(entries[name]).hexdigest()
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "study": STUDY_ID, "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(out_zip) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    # Strict sanitization verification: ZERO test IDs anywhere, ZERO raw IDs or real group names in outputs
    zchk = verify_review_zip(out_zip, forbidden_test_ids=test_id_set)
    if not zchk["ok"]:
        raise RuntimeError(f"review ZIP sanitization failed: {zchk['errors']}")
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
                    raise RuntimeError(f"raw group ID {raw_g} leaked in ZIP entry {name}")

    return {
        "report": str((results_root / "REPORT.md").relative_to(root)),
        "summary_json": str((results_root / "summary.json").relative_to(root)),
        "summary_csv": str((results_root / "summary.csv").relative_to(root)),
        "paired_contrasts_json": str((results_root / "paired_contrasts.json").relative_to(root)),
        "review_zip": str(out_zip.relative_to(root)),
        "review_zip_sha256": zchk["zip_sha256"],
        "review_zip_bytes": zchk["zip_bytes"],
        "file_count": zchk["file_count"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/evaluate_internal_baselines.py",
        description="Finish eight-model single-seed (seed 42) v4 internal test comparison (n=758).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify split, 8 checkpoints, 2 reused test files, record self-tests, and 6-model live val parity only",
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

    # 2. Verify all 8 models, policies, pre-load SHA-256 hashes, and record self-tests
    verified, saved_val_probs, val_truth, policy_audit = verify_all_eight_models(
        root, expected_val_ids=val_id_set
    )
    record_self_tests = _run_strict_record_self_tests(val_ids)

    if args.verify_only:
        val_parity = verify_six_baselines_val_parity(
            root, verified, saved_val_probs, val_truth, val_rows, val_ids, index
        )
        print(
            json.dumps(
                {
                    "mode": "verify_only",
                    "new_test_inference_executed": False,
                    "split_fingerprint": split_fp,
                    "test_id_fingerprint": test_id_fp,
                    "models_verified": len(verified),
                    "policy_audit": policy_audit,
                    "record_self_tests": record_self_tests,
                    "live_val_parity_6_baselines": val_parity,
                },
                indent=2,
            )
        )
        return 0

    # 3. Lock directory, freeze spec, reuse 2 predictions, evaluate 6 remaining models once each
    results_root.mkdir(parents=True, exist_ok=True)
    pred_dir = results_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    v4_log_path = results_root / "v4_baselines_evaluation_log.jsonl"
    prior_v4_evals = _scan_prior_v4_evaluations(root, results_root)

    git_info, git_diff = _git_provenance(root)
    frozen_spec = {
        "schema": 1,
        "study": STUDY_ID,
        "campaign": EXPECTED_CAMPAIGN,
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "test_id_fingerprint": test_id_fp,
        "native_index_sha256": index_fp,
        "split_counts": {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": TARGET_TEST},
        "test_groups_count": EXPECTED_TEST_GROUPS,
        "follows_prior_v4_evaluation": True,
        "prior_v4_evaluations_found": prior_v4_evals,
        "code_revision": git_info.get("revision"),
        "code_digest": code_digest(root),
        "script_sha256": file_hash(Path(__file__).resolve()),
        "shared_evaluator_sha256": file_hash(
            Path(__file__).resolve().parent / "evaluate_internal_test.py"
        ),
        "git_diff_sha256": hashlib.sha256(git_diff.encode("utf-8")).hexdigest(),
        "preprocessing_common": {
            "resolution": 224,
            "view": "cropped_rgb_local_bg_with_original_fallback",
            "interpolation": "bicubic",
            "letterbox_neutral_fill": 128,
            "batch_size": 4,
            "precision": "bf16",
            "mode": "eval_inference_mode_no_tta_no_calibration",
        },
        "bootstrap": {
            "method": "paired_class_stratified_whole_group_with_replacement_retain_multiplicity",
            "reps": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "contrasts": [f"seedra_minus_{e.model_key}" for e in LOCKED_MODELS[1:]],
        },
        "models": [
            {
                "model_key": e.model_key,
                "display_name": e.display_name,
                "action": e.action,
                "run_id": e.run_id,
                "seed": 42,
                "best_epoch": e.best_epoch,
                "best_sha256": e.best_sha256,
                "expected_val_correct": e.expected_val_correct,
                "mean": verified[e.model_key]["mean"],
                "std": verified[e.model_key]["std"],
                "interpolation": verified[e.model_key]["interpolation"],
                "head_type": verified[e.model_key]["head_type"],
                "mask_loss": verified[e.model_key]["mask_loss"],
            }
            for e in LOCKED_MODELS
        ],
    }
    spec_sha256 = fingerprint(frozen_spec)
    spec_file = results_root / "frozen_spec.json"

    # Build authoritative test truth from frozen v4 rows (checked against all 8 prediction files!)
    from seedra.schema import ATTRS, joint_id

    authoritative_test_truth = {
        str(r["sample_id"]): joint_id([r[a] for a in ATTRS], ATTRS) for r in test_rows
    }
    test_groups_map = {s: groups[s] for s in test_ids}
    test_id_fset = frozenset(test_ids)

    with FileLock(str(results_root / ".internal_baselines.lock"), timeout=0):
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
                    "event": "authorized_v4_internal_baselines_started",
                    "spec_sha256": spec_sha256,
                    "test_id_fingerprint": test_id_fp,
                    "follows_prior_v4_evaluation": True,
                    "prior_v4_evaluations_found": prior_v4_evals,
                },
            )

        test_docs: dict[str, dict[str, object]] = {}
        test_probs: dict[str, dict[str, np.ndarray]] = {}
        reuse_sources: dict[str, str] = {}
        all_reused_locally = True

        # Check if any of the 6 newly evaluated models still needs test inference;
        # run live 6-model validation parity strictly BEFORE any new test inference!
        needs_new_test = any(
            not (pred_dir / f"{e.model_key}_test_preds.json").is_file()
            for e in LOCKED_MODELS
            if e.action == "evaluate"
        )
        sum_file = results_root / "summary.json"
        rep_file = results_root / "REPORT.md"
        sum_csv_file = results_root / "summary.csv"
        pc_file = results_root / "paired_contrasts.json"
        outputs_ready = (
            not needs_new_test
            and sum_file.is_file()
            and rep_file.is_file()
            and sum_csv_file.is_file()
            and pc_file.is_file()
            and out_zip.is_file()
            and json.loads(sum_file.read_text(encoding="utf-8")).get("frozen_spec_sha256")
            == spec_sha256
        )
        val_parity: dict[str, object] | None = None
        if needs_new_test or not outputs_ready:
            val_parity = verify_six_baselines_val_parity(
                root, verified, saved_val_probs, val_truth, val_rows, val_ids, index
            )
            _append_v4_log(
                v4_log_path,
                {
                    "event": "six_baselines_live_val_parity_passed",
                    "spec_sha256": spec_sha256,
                    "val_parity": val_parity,
                },
            )

        for entry in LOCKED_MODELS:
            k = entry.model_key
            local_pred_path = pred_dir / f"{k}_test_preds.json"

            if entry.action == "reuse":
                doc, src_desc = load_reused_test_prediction(
                    root,
                    entry,
                    test_ids=test_ids,
                    test_truth=authoritative_test_truth,
                    test_groups=test_groups_map,
                )
                reuse_sources[k] = src_desc
                if not local_pred_path.is_file():
                    runs.put_json(local_pred_path, doc)
                    _append_v4_log(
                        v4_log_path,
                        {
                            "event": "checkpoint_test_prediction_reused",
                            "model_key": k,
                            "run_id": entry.run_id,
                            "best_sha256": entry.best_sha256,
                            "source": src_desc,
                            "samples": doc["samples"],
                            "fallback_count": doc["fallback_count"],
                        },
                    )
                status_tag = f"reused from {src_desc}"
            else:
                if local_pred_path.is_file():
                    doc = json.loads(local_pred_path.read_text(encoding="utf-8"))
                    if (
                        doc.get("best_sha256") != entry.best_sha256
                        or doc.get("run_id") != entry.run_id
                        or doc.get("split_fingerprint") != SPLIT_FINGERPRINT
                        or int(doc.get("samples", -1)) != TARGET_TEST
                    ):
                        raise RuntimeError(
                            f"conflicting cached predictions for {k} in {local_pred_path}"
                        )
                    status_tag = "reused cached"
                else:
                    all_reused_locally = False
                    slot = CheckpointSlot(
                        "baseline_s42",
                        k,
                        42,
                        entry.run_id,
                        entry.best_epoch,
                        entry.best_sha256,
                    )
                    doc = infer_checkpoint_deterministic(
                        root,
                        slot,
                        verified[k],
                        test_rows,
                        index,
                        expected_ids=test_id_fset,
                        partition_label="v4_internal_test",
                    )
                    if int(doc["fallback_count"]) != EXPECTED_TEST_FALLBACKS:
                        raise RuntimeError(
                            f"{k}: fallback_count={doc['fallback_count']} != {EXPECTED_TEST_FALLBACKS}"
                        )
                    runs.put_json(local_pred_path, doc)
                    _append_v4_log(
                        v4_log_path,
                        {
                            "event": "checkpoint_test_inference_complete",
                            "model_key": k,
                            "run_id": entry.run_id,
                            "best_sha256": entry.best_sha256,
                            "samples": doc["samples"],
                            "fallback_count": doc["fallback_count"],
                            "seconds": doc["seconds"],
                        },
                    )
                    status_tag = f"evaluated ({doc['seconds']:.1f}s)"

            pm, tr = _load_strict_prob_map(doc["records"], test_id_set, source=f"{k}/test_preds")
            if tr != authoritative_test_truth:
                raise RuntimeError(f"test truth mismatch across models at {k}")
            test_docs[k] = doc
            test_probs[k] = pm
            print(
                f"[{k}] {status_tag} (n={doc['samples']}, fallbacks={doc['fallback_count']})",
                file=sys.stderr,
            )

        if outputs_ready and all_reused_locally:
            zchk = verify_review_zip(out_zip, forbidden_test_ids=test_id_set)
            if not zchk["ok"]:
                raise RuntimeError(f"existing review ZIP failed verification: {zchk['errors']}")
            pkg = {
                "report": str(rep_file.relative_to(root)),
                "summary_json": str(sum_file.relative_to(root)),
                "summary_csv": str(sum_csv_file.relative_to(root)),
                "paired_contrasts_json": str(pc_file.relative_to(root)),
                "review_zip": str(out_zip.relative_to(root)),
                "review_zip_sha256": zchk["zip_sha256"],
                "review_zip_bytes": zchk["zip_bytes"],
                "file_count": zchk["file_count"],
                "reused_complete_outputs": True,
            }
        else:
            assert val_parity is not None
            _append_v4_log(
                v4_log_path,
                {
                    "event": "all_8_models_verified_scoring_started",
                    "spec_sha256": spec_sha256,
                },
            )
            pkg = _build_report_and_zip(
                root,
                results_root=results_root,
                out_zip=out_zip,
                frozen_spec=frozen_spec,
                spec_sha256=spec_sha256,
                verified=verified,
                policy_audit=policy_audit,
                record_self_tests=record_self_tests,
                val_parity=val_parity,
                test_docs=test_docs,
                test_probs=test_probs,
                reuse_sources=reuse_sources,
                test_truth=authoritative_test_truth,
                test_groups=test_groups_map,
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
                    "event": "v4_internal_baselines_completed",
                    "spec_sha256": spec_sha256,
                    "review_zip_sha256": pkg["review_zip_sha256"],
                },
            )

    print(
        json.dumps(
            {
                "status": "completed",
                "frozen_spec_sha256": spec_sha256,
                **pkg,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
