"""Focused verification tests for the opt-in 224 px SEEDRA DINOv3 ConvNeXt-Tiny study."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from seedra.data.split_burst import SPLIT_FINGERPRINT, load_split_burst
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.registry import ENCODERS
from seedra.models.revised_seedra import (
    CONTROL_MODEL_SPECS,
    MODEL_KEYS,
    get_model_spec,
)
from seedra.schema import fingerprint
from seedra.training.campaign import check_encoder_weights

ROOT = Path(__file__).resolve().parents[1]

_MOD_SPEC = importlib.util.spec_from_file_location(
    "seedra_dinov3_tiny", ROOT / "scripts/studies/seedra_dinov3_tiny.py"
)
assert _MOD_SPEC is not None and _MOD_SPEC.loader is not None
_STUDY = importlib.util.module_from_spec(_MOD_SPEC)
sys.modules[_MOD_SPEC.name] = _STUDY
_MOD_SPEC.loader.exec_module(_STUDY)


def test_opt_in_encoder_and_spec_isolation() -> None:
    """New Tiny DINOv3 key stays strictly opt-in; Base convnext_dino and defaults stay intact."""
    assert "convnext_tiny_dinov3" not in ENCODERS
    assert "convnext_tiny_dinov3" in ALL_ENCODERS
    assert ENCODERS["convnext_dino"].weights == "convnext_base.dinov3_lvd1689m"
    assert ALL_ENCODERS["convnext_tiny_dinov3"].weights == "convnext_tiny.dinov3_lvd1689m"
    assert ALL_ENCODERS["convnext_tiny_dinov3"].features == 768
    assert PINS["convnext_tiny_dinov3"].revision == "39c7bb32f83c11bbb13cb23058f8852a4dac88ed"
    assert (
        PINS["convnext_tiny_dinov3"].sha256
        == "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f"
    )

    assert "seedra_dinov3_tiny" not in MODEL_KEYS
    assert [s.key for s in CONTROL_MODEL_SPECS] == ["convnext_tiny_mask"]
    with pytest.raises(ValueError):
        get_model_spec("seedra_dinov3_tiny")
    spec = get_model_spec("seedra_dinov3_tiny", include_controls=True)
    assert spec.encoder_key == "convnext_tiny_dinov3"
    assert spec.head_type == "revised_seedra"
    assert spec.include_p is True
    assert spec.mask_loss is True

    wchk = check_encoder_weights(ROOT, "convnext_tiny_dinov3", verify_hash=True)
    assert wchk["available"] is True


def test_references_policy_diff_and_encoder_parity() -> None:
    """Verify original 3 SEEDRA refs, unrounded means, policy parity, and official timm match."""
    _, mapping, _, _, _, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    val_ids = sorted(s for s, p in mapping.items() if p == "val")

    refs_info, _, _, ref_summary = _STUDY.verify_original_references(ROOT, val_ids)
    assert f"{ref_summary['mean_accuracy'] * 100.0:.4f}" == "88.1110"
    assert f"{ref_summary['mean_macro_f1']:.6f}" == "0.857420"
    assert f"{ref_summary['mean_bad_called_good_rate'] * 100.0:.2f}" == "7.60"

    pdiff = _STUDY.build_policy_diff(ROOT, refs_info)
    assert pdiff["effective_training_policy_identical_across_all_3_seeds"] is True
    assert pdiff["class_weights_audit"]["new_training_policy_class_weights"] is True
    assert pdiff["intended_change"]["normalization_identical"] is True

    enc_audit = _STUDY.verify_encoder_and_readout_parity(ROOT)
    assert enc_audit["safetensors_max_weight_diff"] == 0.0
    assert enc_audit["tag_changes_forward_beyond_weights"] is False
    assert enc_audit["readout_init_max_diff_vs_original_seedra"] == 0.0
    assert enc_audit["train_batch_sample_order_and_tensor_parity_ok"] is True


def test_stale_checkpoint_guard_and_reporting_zip(tmp_path: Path) -> None:
    """Verify stale/orphaned checkpoint rejection and end-to-end report + sanitized ZIP builder."""
    _, mapping, groups, _, index, manifest_sha, split_fp, _ = load_split_burst(ROOT)
    index_fp = fingerprint(index)
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    test_ids = {s for s, p in mapping.items() if p == "test"}
    all_raw_ids = set(mapping.keys())

    m_root = tmp_path / "models"
    r_root = tmp_path / "results"

    # Pending clean slot passes guard
    st_clean = _STUDY._check_new_slot_status(
        ROOT,
        42,
        models_root=m_root,
        results_root=r_root,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index_fp=index_fp,
    )
    assert st_clean["guard_ok"] is True and st_clean["status"] == "pending"

    # Stale metadata identity must be rejected
    stale_dir = r_root / "seed_42/seedra_dinov3_tiny"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "metadata.json").write_text(
        json.dumps({"id": "stale-run", "identity": {"stale": True}}), encoding="utf-8"
    )
    st_stale = _STUDY._check_new_slot_status(
        ROOT,
        42,
        models_root=m_root,
        results_root=r_root,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index_fp=index_fp,
    )
    assert st_stale["guard_ok"] is False and st_stale["status"] == "stale_mismatch"

    # Orphaned checkpoint without metadata must be rejected
    orphan_ckpt = m_root / "seed_43/seedra_dinov3_tiny/checkpoints/best.pt"
    orphan_ckpt.parent.mkdir(parents=True, exist_ok=True)
    orphan_ckpt.write_bytes(b"orphan")
    st_orphan = _STUDY._check_new_slot_status(
        ROOT,
        43,
        models_root=m_root,
        results_root=r_root,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index_fp=index_fp,
    )
    assert st_orphan["guard_ok"] is False and st_orphan["status"] == "corrupt"

    # Report + LOGO + ZIP sanitization verification using synthetic improved predictions
    refs_info, ref_probs, val_truth, _ = _STUDY.verify_original_references(ROOT, val_ids)
    pdiff = _STUDY.build_policy_diff(ROOT, refs_info)
    enc_audit = {
        "provenance": {"license": "dinov3-license"},
        "tag_changes_forward_beyond_weights": False,
    }
    # Synthesize a deterministic +3.0 pp improvement by fixing 25 errors in one group
    syn_probs = {sd: {sid: p.copy() for sid, p in ref_probs[sd].items()} for sd in (42, 43, 44)}
    wrong_ids = [s for s in val_ids if int(np.argmax(ref_probs[42][s])) != val_truth[s]][:25]
    for sd in (42, 43, 44):
        for s in wrong_ids:
            v = np.full(8, 1e-4, dtype=np.float64)
            v[val_truth[s]] = 1.0 - 7e-4
            syn_probs[sd][s] = v
    syn_info = {
        sd: {
            "seed": sd,
            "run_id": f"seedra_dinov3_tiny-syn{sd}",
            "best_epoch": 10,
            "best_sha256": "0" * 64,
            "results_dir": f"results/syn/seed_{sd}",
            "models_dir": f"models/syn/seed_{sd}",
        }
        for sd in (42, 43, 44)
    }

    rep_root = tmp_path / "rep"
    rep_root.mkdir()
    out_zip = tmp_path / "review.zip"
    pkg = _STUDY.build_final_report_and_zip(
        ROOT,
        refs_info=refs_info,
        ref_probs=ref_probs,
        new_probs=syn_probs,
        new_info=syn_info,
        val_truth=val_truth,
        groups=groups,
        val_ids=val_ids,
        all_raw_ids=all_raw_ids,
        test_ids=test_ids,
        policy_diff=pdiff,
        encoder_audit=enc_audit,
        spec_doc={"study": "syn_test"},
        results_root=rep_root,
        out_zip=out_zip,
    )
    assert out_zip.is_file()
    assert pkg["development_decision"]["criterion_acc_ge_plus_2pp"] is True
    assert pkg["development_decision"]["all_three_passed"] is True
    sum_doc = json.loads((rep_root / "summary.json").read_text(encoding="utf-8"))
    assert sum_doc["logo_sensitivity"]["groups_checked"] == 32
    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert "REPORT.md" in names
        assert "summary.csv" in names
        assert "learning_curves.csv" in names
        assert "predictions/paired_val_predictions_anon.csv" in names
        assert "MANIFEST.sha256" in names
