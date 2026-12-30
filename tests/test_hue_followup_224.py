"""Regression tests for BG-swap unified inference fix and 224 px foreground Lab hue follow-up."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pytest
import torch

from seedra.data.augment import (
    AugmentPolicy,
    apply_colour_transforms,
    apply_rgb_transforms,
    linear_to_srgb,
    rotate_fg_lab_linear_in_gamut,
    srgb_to_linear,
)
from seedra.data.native import NEUTRAL
from seedra.data.split_burst import load_split_burst
from seedra.models.revised_seedra import build_model_config, get_model_spec
from seedra.schema import ATTRS, joint_id
from seedra.training.campaign import (
    TrainingPolicy,
    preflight,
    run_bg_swap_diagnostic,
    train_model,
    verify_review_zip,
)
from seedra.training.hue_followup import (
    HUE_CAMPAIGN_ID,
    HUE_FIT_SLOTS,
    HUE_FOLLOWUP_DEG,
    _hue_roots,
    build_hue_followup_report_and_zip,
    hue_augment_policy,
    validate_hue_policy,
    verify_reference_slot,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_REAL_DATA = (ROOT / "data/splits/classification_v4_burst_70_15_15/split.json").is_file()
HAS_6_REFS = (ROOT / "results/seedra/val_metrics.json").is_file() and (
    ROOT / "results/verification_224/seed_44/convnext_tiny/val_metrics.json"
).is_file()


def _run_cli(*args, expected: int = 0):
    res = subprocess.run(
        [sys.executable, str(ROOT / "src/train.py"), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == expected, res.stderr
    return res


def test_in_gamut_fg_lab_hue_preserves_background_padding_and_invalid_masks():
    """Verify Lab hue rotation stays strictly inside fg_mask, preserves neutral fill, and skips invalid masks."""
    # Construct synthetic image with neutral padding, gray background, and vivid red foreground
    rgb = np.full((64, 64, 3), NEUTRAL, dtype=np.uint8)
    content = np.zeros((64, 64), dtype=np.float32)
    content[8:56, 8:56] = 1.0
    rgb[8:56, 8:56] = np.array([95, 100, 105], dtype=np.uint8)  # background
    support = np.zeros((64, 64), dtype=np.float32)
    support[20:44, 20:44] = 1.0
    rgb[20:44, 20:44] = np.array([235, 70, 55], dtype=np.uint8)  # red foreground

    # 1. Direct helper: 0 deg identity, non-zero deg leaves background/padding bit-exact
    lin = srgb_to_linear(rgb.astype(np.float32) / 255.0)
    fg = support > 0.5
    lin_rot, comp = rotate_fg_lab_linear_in_gamut(lin, fg, 60.92)
    assert 0.0 <= comp <= 1.0
    assert np.array_equal(lin_rot[~fg], lin[~fg])
    assert float(lin_rot.min()) >= 0.0 and float(lin_rot.max()) <= 1.0
    out_u8 = np.rint(linear_to_srgb(lin_rot) * 255.0).astype(np.uint8)
    assert np.array_equal(out_u8[~fg], rgb[~fg])
    assert not np.array_equal(out_u8[fg], rgb[fg])

    # 2. Through apply_colour_transforms with ONLY colour_jitter forced ON:
    #    padding stays exact NEUTRAL=128; invalid mask skips foreground hue cleanly!
    pol_hue = hue_augment_policy()
    assert pol_hue.fg_hue_lab_deg == pytest.approx(HUE_FOLLOWUP_DEG)
    assert "fg_hue_lab_deg" not in AugmentPolicy().to_dict()
    assert pol_hue.to_dict()["fg_hue_lab_deg"] == pytest.approx(HUE_FOLLOWUP_DEG)

    gates_cj_only = {
        "brightness": False,
        "contrast": False,
        "soft_shadow": False,
        "colour_jitter": True,
        "partial_fg_color_norm": False,
        "grayscale": False,
    }
    out_valid, meta_v = apply_colour_transforms(
        rgb,
        support,
        content,
        actual_view="cropped",
        mask_valid=True,
        seed=42,
        epoch=1,
        sample_id="sample_a",
        policy=pol_hue,
        force_gates=gates_cj_only,
    )
    assert np.all(out_valid[content <= 0.0] == NEUTRAL)
    assert abs(float(meta_v["params"]["jitter_hue_deg"])) <= HUE_FOLLOWUP_DEG

    # Invalid mask: hue rotation skipped cleanly (no jitter_fg_hue_gamut_compressed_frac recorded)
    out_invalid, meta_inv = apply_colour_transforms(
        rgb,
        support,
        content,
        actual_view="cropped",
        mask_valid=False,
        seed=42,
        epoch=1,
        sample_id="sample_a",
        policy=pol_hue,
        force_gates=gates_cj_only,
    )
    assert np.all(out_invalid[content <= 0.0] == NEUTRAL)
    assert "jitter_fg_hue_gamut_compressed_frac" not in meta_inv["params"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_bg_swap_unified_inference_path_and_same_seed_hue_parity(tmp_path):
    """Regression test: fixed run_bg_swap_diagnostic uses unified inference_mode batch & separate CAM."""
    rows, mapping, groups, _, index, manifest_sha, split_fp, _ = load_split_burst(ROOT)

    def _strat(part: str, per_cls: int) -> list[dict[str, object]]:
        by_c: dict[int, list[dict[str, object]]] = {c: [] for c in range(8)}
        for r in sorted(rows, key=lambda x: str(x["sample_id"])):
            if mapping.get(r["sample_id"]) != part:
                continue
            cid = joint_id([r[a] for a in ATTRS], ATTRS)
            if len(by_c[cid]) < per_cls:
                by_c[cid].append(r)
        return [r for c in range(8) for r in by_c[c]]

    tr_rows = _strat("train", 2)
    va_rows = _strat("val", 1)
    sub_rows = tr_rows + va_rows
    sub_map = {
        **{str(r["sample_id"]): "train" for r in tr_rows},
        **{str(r["sample_id"]): "val" for r in va_rows},
    }

    # Verify identical pre-norm hue augmentation draws between SEEDRA and ConvNeXt-Tiny on same seed
    spec_s = get_model_spec("seedra")
    spec_b = get_model_spec("convnext_tiny")
    cfg_s = build_model_config(
        ROOT, spec_s, seed=43, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    cfg_b = build_model_config(
        ROOT, spec_b, seed=43, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    it_s = apply_rgb_transforms(
        ROOT,
        cfg_s,
        sub_rows[0],
        index,
        policy=hue_augment_policy(),
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
    )
    it_b = apply_rgb_transforms(
        ROOT,
        cfg_b,
        sub_rows[0],
        index,
        policy=hue_augment_policy(),
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
    )
    assert torch.equal(it_s["image"], it_b["image"])

    # Train 1-batch scratch convnext_tiny and verify schema=4 unified behavioral inference path
    m_base = tmp_path / "models"
    r_base = tmp_path / "results"
    cfg_1 = build_model_config(
        ROOT,
        spec_b,
        batch=4,
        accumulation=1,
        epochs=1,
        patience=1,
        seed=42,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    pol_1 = TrainingPolicy(epochs=1, patience=1, workers=0, augment=hue_augment_policy())
    train_model(
        ROOT,
        spec_b,
        policy=pol_1,
        cfg=cfg_1,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        max_batches=1,
        models_base=m_base,
        results_base=r_base,
        progress_factory=None,
        campaign_id=HUE_CAMPAIGN_ID,
    )
    bg = run_bg_swap_diagnostic(
        ROOT,
        [spec_b],
        rows=sub_rows,
        mapping=sub_map,
        groups=groups,
        index=index,
        split_fp=split_fp,
        models_base=m_base,
        results_base=r_base,
    )
    entry = bg["models"][spec_b.key]
    assert entry["schema"] == 4
    assert entry["behavioral_inference_path"] == "unified_batched_inference_mode_separate_cam"
    assert entry["cam_attribution"]["mean_signed_bg_mass_frac"] >= 0.0


@pytest.mark.skipif(not (HAS_REAL_DATA and HAS_6_REFS), reason="6 reference runs required")
def test_hue_224_guards_6_refs_dry_run_and_report_zip(tmp_path):
    """Verify --hue-224 CLI guards, 6-reference read-only checks, dry-run, and report/ZIP generation."""
    validate_hue_policy(TrainingPolicy())
    with pytest.raises(ValueError, match="size must be 224"):
        validate_hue_policy(TrainingPolicy(size=384))
    with pytest.raises(ValueError, match="do not pass --seed"):
        validate_hue_policy(TrainingPolicy(seed=43))
    with pytest.raises(ValueError, match="isolated hue_followup_224"):
        _hue_roots(ROOT, results_base=ROOT / "results/verification_224")
    with pytest.raises(ValueError, match="protected review ZIP"):
        _hue_roots(ROOT, zip_path=ROOT / "no-upload/seedra-224-verification-review.zip")

    assert "--hue-224" in _run_cli("--help").stdout
    assert "cannot combine" in _run_cli("--verify-224", "--hue-224", "--dry-run", expected=2).stderr
    assert (
        "do not combine with --model"
        in _run_cli("--hue-224", "--model", "seedra", "--dry-run", expected=2).stderr
    )
    assert (
        "locked hue-224 recipe violation"
        in _run_cli("--hue-224", "--no-grayscale", "--dry-run", expected=2).stderr
    )

    # Verify all 6 unchanged references read-only
    for sd in (42, 43, 44):
        for arm in ("seedra", "convnext_tiny"):
            rchk = verify_reference_slot(ROOT, arm, sd, verify_ckpt_hash=True)
            assert rchk["ok"] is True, rchk["errors"]

    dry = json.loads(_run_cli("--root", ROOT, "--hue-224", "--dry-run").stdout)
    assert dry["writes"] is False
    assert dry["ready"] is True
    assert dry["reused_references_count"] == 6
    assert dry["new_fits_count"] == 6
    assert dry["launch_command"] == "python src/train.py --hue-224"
    assert dry["resume_command"] == "python src/train.py --hue-224"
    assert dry["hue_policy"]["fg_hue_lab_deg"] == pytest.approx(HUE_FOLLOWUP_DEG)
    assert [(f["arm_key"], f["seed"]) for f in dry["new_fits_execution_order"]] == [
        (s.arm_key, s.seed) for s in HUE_FIT_SLOTS
    ]

    # Verify report & sanitized ZIP generation from reference val_metrics
    _, mapping, groups, dev_waves, _, _, _, _ = load_split_burst(ROOT)
    test_ids = {s for s, p in mapping.items() if p == "test"}
    pf = preflight(
        ROOT,
        selected_specs=[get_model_spec("seedra")],
        require_gpu=False,
        verify_weight_hashes=False,
    )
    evals, provs = {}, {}
    for sd in (42, 43, 44):
        for arm in ("seedra", "convnext_tiny"):
            rinfo = verify_reference_slot(ROOT, arm, sd, verify_ckpt_hash=False)
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals[(f"{arm}_ref", sd)] = vm
            provs[(f"{arm}_ref", sd)] = rinfo
    h_res = tmp_path / "results/hue_followup_224"
    z_out = tmp_path / "hue_review.zip"
    pkg = build_hue_followup_report_and_zip(
        ROOT,
        evals_by_tag=evals,
        prov_by_tag=provs,
        preflight_info=pf,
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        h_results_root=h_res,
        out_zip=z_out,
    )
    assert verify_review_zip(z_out, forbidden_test_ids=test_ids)["ok"] is True
    rep = (h_res / "REPORT.md").read_text()
    assert rep.index("Macro-F1") < rep.index("Accuracy")
    assert "Leave-One-Group-Out (LOGO)" in rep
    assert pkg["file_count"] > 5


def test_no_test_access_in_hue_followup_module():
    forbidden = {"allow_checkpoint", "record_access", "approved", "evaluate_test"}
    tree = ast.parse((ROOT / "src/training/hue_followup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden
