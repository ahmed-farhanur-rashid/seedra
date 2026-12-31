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
    _lin_rgb_to_lab,
    apply_colour_transforms,
    apply_rgb_transforms,
    build_fg_chroma_donor_bank,
    compute_joint_class_weights,
    linear_to_srgb,
    make_rgb_loader,
    rotate_fg_lab_linear_in_gamut,
    scale_dilation_px,
    select_fg_chroma_donor,
    srgb_to_linear,
    transfer_fg_lab_chroma_in_gamut,
)
from seedra.data.native import NEUTRAL
from seedra.data.split_burst import load_split_burst
from seedra.models.revised_seedra import (
    RgbModel,
    build_model_config,
    get_model_spec,
    optimizer_for_rgb_model,
)
from seedra.schema import ATTRS, joint_id
from seedra.training.campaign import (
    TrainingPolicy,
    _run_epoch,
    preflight,
    run_bg_swap_diagnostic,
    train_model,
    verify_review_zip,
)
from seedra.training.hue_followup import (
    HUE_CAMPAIGN_ID,
    HUE_FIT_SLOTS,
    HUE_FOLLOWUP_DEG,
    QUALITY_224_CAMPAIGN_ID,
    QUALITY_224_SPEC,
    RESOLUTION_384_CAMPAIGN_ID,
    RESOLUTION_384_SPEC,
    _hue_roots,
    _study_roots,
    build_hue_followup_report_and_zip,
    build_paired_study_report_and_zip,
    hue_augment_policy,
    validate_hue_policy,
    validate_paired_study_policy,
    verify_reference_slot,
)
from seedra.training.verification import coupled_interaction_group_bootstrap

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
    with pytest.raises(ValueError, match="not another campaign's paths"):
        _hue_roots(ROOT, results_base=ROOT / "results/verification_224")
    with pytest.raises(ValueError, match="protected ZIP"):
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

    dry = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--hue-224",
            "--dry-run",
            "--models-dir",
            tmp_path / "m_hue",
            "--results-dir",
            tmp_path / "r_hue",
        ).stdout
    )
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


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_resolution_384_shapes_params_dilation_and_cross_res_parity():
    """Verify exact 384x384 spatial grids, identical param counts vs 224, dilation=3, and view/gate parity."""
    assert RESOLUTION_384_SPEC.fg_hue_lab_deg is None
    assert RESOLUTION_384_SPEC.augment_policy().to_dict() == AugmentPolicy().to_dict()
    assert scale_dilation_px(384, 4) == 3
    assert scale_dilation_px(224, 4) == 2

    spec_s = get_model_spec("seedra")
    spec_b = get_model_spec("convnext_tiny")
    for spec, exp_params in ((spec_s, 28_923_603), (spec_b, 27_824_742)):
        cfg224 = build_model_config(
            ROOT, spec, size=224, pretrained=False, device="cpu", precision="fp32", workers=0
        )
        cfg384 = build_model_config(
            ROOT, spec, size=384, pretrained=False, device="cpu", precision="fp32", workers=0
        )
        m224 = RgbModel(cfg224, spec, allow_weights=False, restore=False)
        m384 = RgbModel(cfg384, spec, allow_weights=False, restore=False)
        assert sum(p.numel() for p in m224.parameters()) == exp_params
        assert sum(p.numel() for p in m384.parameters()) == exp_params
        if spec.key == "seedra":
            x = torch.randn(1, 3, 384, 384)
            c = torch.ones(1, 1, 384, 384)
            with torch.no_grad():
                _, stgs = m384.encoder.forward_intermediates(x)
                _, aux = m384(x, c, return_aux=True)
            assert [tuple(s.shape) for s in stgs] == [
                (1, 96, 96, 96),
                (1, 192, 48, 48),
                (1, 384, 24, 24),
                (1, 768, 12, 12),
            ]
            assert tuple(aux["mask_logits"].shape) == (1, 1, 96, 96)

    # Cross-resolution representation & augmentation draw parity on identical (seed, epoch, sample_id)
    rows, mapping, _, _, index, _, _, _ = load_split_burst(ROOT)
    tr_row = next(r for r in rows if mapping.get(r["sample_id"]) == "train")
    pol = RESOLUTION_384_SPEC.augment_policy()
    c224 = build_model_config(
        ROOT, spec_s, size=224, seed=42, pretrained=False, device="cpu", precision="fp32", workers=0
    )
    c384 = build_model_config(
        ROOT, spec_s, size=384, seed=42, pretrained=False, device="cpu", precision="fp32", workers=0
    )
    it224 = apply_rgb_transforms(ROOT, c224, tr_row, index, policy=pol, epoch=3, return_rgb_u8=True)
    it384 = apply_rgb_transforms(ROOT, c384, tr_row, index, policy=pol, epoch=3, return_rgb_u8=True)
    assert it224["requested_view"] == it384["requested_view"]
    assert it224["actual_view"] == it384["actual_view"]
    assert it224["protected_intact"] == it384["protected_intact"]
    assert torch.equal(it224["gate_sampled"], it384["gate_sampled"])
    assert it384["rgb_u8"].shape == (384, 384, 3)
    pad = it384["content"].numpy()[0] <= 0.0
    if pad.any():
        assert np.all(it384["rgb_u8"][pad] == NEUTRAL)
        assert float(it384["support"].numpy()[0][pad].max()) == 0.0


@pytest.mark.skipif(not (HAS_REAL_DATA and HAS_6_REFS), reason="6 reference runs required")
def test_resolution_study_cli_guards_interaction_and_zip(tmp_path):
    """Verify --resolution-study CLI guards, dry-run, interaction bootstrap, grayscale figures, and ZIP."""
    validate_paired_study_policy(TrainingPolicy(size=384), RESOLUTION_384_SPEC)
    with pytest.raises(ValueError, match="size must be 384"):
        validate_paired_study_policy(TrainingPolicy(size=224), RESOLUTION_384_SPEC)
    with pytest.raises(ValueError, match="not another campaign's paths"):
        _study_roots(ROOT, RESOLUTION_384_SPEC, results_base=ROOT / "results/hue_followup_224")
    with pytest.raises(ValueError, match="protected ZIP"):
        _study_roots(
            ROOT,
            RESOLUTION_384_SPEC,
            zip_path=ROOT / "no-upload/seedra-224-hue-followup-review.zip",
        )

    assert "--resolution-study" in _run_cli("--help").stdout
    assert (
        "cannot combine"
        in _run_cli("--resolution-study", "--hue-224", "--dry-run", expected=2).stderr
    )
    assert (
        "do not combine with --model"
        in _run_cli("--resolution-study", "--model", "seedra", "--dry-run", expected=2).stderr
    )
    assert (
        "size must be 384"
        in _run_cli("--resolution-study", "--size", "224", "--dry-run", expected=2).stderr
    )
    assert (
        "recipe violation"
        in _run_cli("--resolution-study", "--no-grayscale", "--dry-run", expected=2).stderr
    )

    dry = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--resolution-study",
            "--dry-run",
            "--models-dir",
            tmp_path / "m_384",
            "--results-dir",
            tmp_path / "r_384",
        ).stdout
    )
    assert dry["writes"] is False
    assert dry["ready"] is True
    assert dry["campaign"] == RESOLUTION_384_CAMPAIGN_ID
    assert dry["fg_hue_lab_deg"] is None
    assert dry["cam_dilation_px"] == 3
    assert dry["recipe"]["size"] == 384
    assert dry["reused_references_count"] == 6
    assert all("hue_followup" not in r["results_dir"] for r in dry["reused_references"])
    assert dry["new_fits_count"] == 6
    assert dry["launch_command"] == "python src/train.py --resolution-study"
    assert dry["resume_command"] == "python src/train.py --resolution-study"
    assert [(f["arm_key"], f["seed"], f["size"]) for f in dry["new_fits_execution_order"]] == [
        ("seedra", 42, 384),
        ("convnext_tiny", 42, 384),
        ("seedra", 43, 384),
        ("convnext_tiny", 43, 384),
        ("seedra", 44, 384),
        ("convnext_tiny", 44, 384),
    ]

    # Verify interaction bootstrap + resolution report + grayscale figures + sanitized ZIP
    rows, mapping, groups, dev_waves, _, _, _, _ = load_split_burst(ROOT)
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    test_ids = {s for s, p in mapping.items() if p == "test"}
    y_val = np.asarray([int(row_by_id[s]["joint"]) for s in val_ids], dtype=int)
    g_val = [groups[s] for s in val_ids]

    pf = preflight(
        ROOT,
        selected_specs=[get_model_spec("seedra")],
        require_gpu=False,
        verify_weight_hashes=False,
    )
    evals, provs = {}, {}
    arm_arrays: dict[str, dict[int, dict[str, np.ndarray]]] = {"seedra": {}, "convnext_tiny": {}}
    oh = np.eye(8, dtype=np.float64)[y_val]
    ix = np.arange(len(y_val))
    for sd in (42, 43, 44):
        for arm in ("seedra", "convnext_tiny"):
            rinfo = verify_reference_slot(ROOT, arm, sd, verify_ckpt_hash=False)
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            # Populate both ref and synthetic study slot to test full 12-run interaction & figures
            evals[(f"{arm}_ref", sd)] = vm
            provs[(f"{arm}_ref", sd)] = rinfo
            evals[(f"{arm}_study", sd)] = vm
            provs[(f"{arm}_study", sd)] = rinfo
            recs = sorted(vm["records"], key=lambda x: str(x["sample_id"]))
            p_a = np.asarray([int(r["prediction"]) for r in recs], dtype=int)
            pr_a = np.asarray([r["probability"] for r in recs], dtype=np.float64)
            arm_arrays[arm][sd] = {
                "preds": p_a,
                "nll": -np.log(np.clip(pr_a[ix, y_val], 1e-15, 1.0)),
                "brier": np.sum((oh - pr_a) ** 2, axis=1),
            }

    iboot = coupled_interaction_group_bootstrap(
        y_val,
        g_val,
        arm_arrays["seedra"],
        arm_arrays["seedra"],
        arm_arrays["convnext_tiny"],
        arm_arrays["convnext_tiny"],
        reps=500,
        bootstrap_seed=42,
    )
    assert iboot["macro_f1_delta_mean"] == pytest.approx(0.0)
    assert iboot["macro_f1_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]

    r_res = tmp_path / "results/resolution_384"
    z_out = tmp_path / "res_384_review.zip"
    pkg = build_paired_study_report_and_zip(
        ROOT,
        RESOLUTION_384_SPEC,
        evals_by_tag=evals,
        prov_by_tag=provs,
        preflight_info=pf,
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=r_res,
        out_zip=z_out,
    )
    assert verify_review_zip(z_out, forbidden_test_ids=test_ids)["ok"] is True
    assert len(pkg["figures"]) == 3
    rep = (r_res / "REPORT.md").read_text()
    assert "Interaction `(S384−S224) − (C384−C224)`" in rep
    assert "Red Good Licensed Usta" in rep
    assert "bg16_c1_n051" in rep
    assert "bg11_c4_n104" in rep
    assert "Fixed / Regressed / Persist" in rep


def test_fg_chroma_transfer_math_luminance_gamut_and_bitwise_preservation():
    """Verify exact Lab mean chroma shift, L* preservation, gamut handling, and bitwise BG/pad preservation."""
    rgb = np.full((64, 64, 3), NEUTRAL, dtype=np.uint8)
    rgb[8:56, 8:56] = np.array([92, 108, 118], dtype=np.uint8)  # local background
    fg = np.zeros((64, 64), dtype=bool)
    fg[20:44, 20:44] = True
    # Textured yellow-ish foreground with local chromatic & luminance variation
    yy, xx = np.mgrid[0:24, 0:24]
    patch = np.stack(
        [
            np.clip(175 + (xx - 12), 0, 255),
            np.clip(155 + (yy - 12), 0, 255),
            np.clip(85 + ((xx + yy) % 9) * 2, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    rgb[20:44, 20:44] = patch

    l_src, a_src, b_src = _lin_rgb_to_lab(srgb_to_linear(rgb[fg].astype(np.float32) / 255.0))
    mu_a_src, mu_b_src = float(a_src.mean()), float(b_src.mean())

    # 1. Exact identity when donor mean equals source mean
    out_id, meta_id = transfer_fg_lab_chroma_in_gamut(rgb, fg, mu_a_src, mu_b_src)
    assert np.array_equal(out_id, rgb)
    assert meta_id["gamut_compressed_frac"] == 0.0

    # 2. In-gamut shift: mean (a*, b*) moves to donor, L* and local chroma deltas preserved, BG/pad bitwise intact
    target_a, target_b = 12.0, 20.0
    out_in, meta_in = transfer_fg_lab_chroma_in_gamut(rgb, fg, target_a, target_b)
    assert np.array_equal(out_in[~fg], rgb[~fg])
    assert not np.array_equal(out_in[fg], rgb[fg])
    l_new, a_new, b_new = _lin_rgb_to_lab(srgb_to_linear(out_in[fg].astype(np.float32) / 255.0))
    assert abs(float(a_new.mean()) - target_a) < 0.6
    assert abs(float(b_new.mean()) - target_b) < 0.6
    assert float(np.abs(l_new - l_src).max()) < 0.8
    # Local chromatic deviations preserved
    assert float(np.abs((a_new - a_new.mean()) - (a_src - mu_a_src)).mean()) < 0.4
    assert float(np.abs((b_new - b_new.mean()) - (b_src - mu_b_src)).mean()) < 0.4
    assert meta_in["gamut_compressed_frac"] == 0.0

    # 3. Extreme out-of-gamut shift: radial chroma compression engages while L* & BG/pad stay preserved
    out_oog, meta_oog = transfer_fg_lab_chroma_in_gamut(rgb, fg, 95.0, 95.0)
    assert meta_oog["gamut_compressed_frac"] > 0.5
    assert np.array_equal(out_oog[~fg], rgb[~fg])
    l_oog, _, _ = _lin_rgb_to_lab(srgb_to_linear(out_oog[fg].astype(np.float32) / 255.0))
    assert float(np.abs(l_oog - l_src).mean()) < 0.5


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_fg_chroma_donor_bank_isolation_determinism_and_quality_balance():
    """Verify strict train-only donor isolation, self-exclusion, determinism, and 50/50 quality draw."""
    rows, mapping, _, _, _, _, _, _ = load_split_burst(ROOT)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_rows = [r for r in rows if mapping.get(r["sample_id"]) == "val"]
    test_rows = [r for r in rows if mapping.get(r["sample_id"]) == "test"]
    non_train_ids = {s for s, p in mapping.items() if p != "train"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )

    bank = build_fg_chroma_donor_bank(
        ROOT,
        "native_union_v1",
        train_rows,
        allowed_train_ids=train_ids,
        forbidden_ids=non_train_ids,
    )
    assert bank["partition"] == "train"
    assert not (set(bank["donor_ids"]) & non_train_ids)
    assert set(bank["donor_ids"]).issubset(train_ids)
    assert len(bank["pool_counts"]) == 4

    # Val or test leak must raise ValueError
    with pytest.raises(ValueError, match="non-training|forbids"):
        build_fg_chroma_donor_bank(
            ROOT,
            "native_union_v1",
            train_rows[:5] + val_rows[:1],
            allowed_train_ids=train_ids,
            forbidden_ids=non_train_ids,
        )
    with pytest.raises(ValueError, match="non-training|forbids"):
        build_fg_chroma_donor_bank(
            ROOT,
            "native_union_v1",
            train_rows[:5] + test_rows[:1],
            allowed_train_ids=train_ids,
            forbidden_ids=non_train_ids,
        )

    # Determinism, stratum match, self-exclusion, and ~50/50 donor quality independent of source quality
    good_draws_by_src = {"good": [], "bad": []}
    for r in train_rows[:600]:
        sid = str(r["sample_id"])
        d1 = select_fg_chroma_donor(
            bank,
            sample_id=sid,
            license_status=str(r["license_status"]),
            crop_type=str(r["crop_type"]),
            seed=42,
            epoch=1,
        )
        d2 = select_fg_chroma_donor(
            bank,
            sample_id=sid,
            license_status=str(r["license_status"]),
            crop_type=str(r["crop_type"]),
            seed=42,
            epoch=1,
        )
        assert d1 == d2 and d1 is not None
        assert d1["sample_id"] != sid
        assert d1["sample_id"] in train_ids
        assert d1["license_status"] == r["license_status"]
        assert d1["crop_type"] == r["crop_type"]
        good_draws_by_src[str(r["quality"])].append(1 if d1["quality"] == "good" else 0)

    for src_q, vals in good_draws_by_src.items():
        frac = float(np.mean(vals))
        assert 0.40 <= frac <= 0.60, f"donor good frac for src {src_q} out of range: {frac}"

    # Different seed or epoch changes selection across samples
    diff_seed = sum(
        select_fg_chroma_donor(
            bank,
            sample_id=str(r["sample_id"]),
            license_status=str(r["license_status"]),
            crop_type=str(r["crop_type"]),
            seed=42,
            epoch=1,
        )["sample_id"]
        != select_fg_chroma_donor(
            bank,
            sample_id=str(r["sample_id"]),
            license_status=str(r["license_status"]),
            crop_type=str(r["crop_type"]),
            seed=43,
            epoch=1,
        )["sample_id"]
        for r in train_rows[:50]
    )
    assert diff_seed > 40


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_quality_cf_bypass_loss_weighting_and_quality_only_gradients():
    """Verify bypass rules, disabled equivalence, exact 0.5/0.5 quality loss, accum, and grad isolation."""
    rows, mapping, _, _, index, _, _, _ = load_split_burst(ROOT)
    train_ids = {s for s, p in mapping.items() if p == "train"}
    non_train_ids = {s for s, p in mapping.items() if p != "train"}
    train_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in train_ids), key=lambda r: str(r["sample_id"])
    )
    bank = build_fg_chroma_donor_bank(
        ROOT,
        "native_union_v1",
        train_rows,
        allowed_train_ids=train_ids,
        forbidden_ids=non_train_ids,
    )

    spec_s, spec_b = get_model_spec("seedra"), get_model_spec("convnext_tiny")
    cfg_s = build_model_config(
        ROOT,
        spec_s,
        batch=4,
        accumulation=2,
        seed=42,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    cfg_b = build_model_config(
        ROOT,
        spec_b,
        batch=4,
        accumulation=2,
        seed=42,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    pol_off = AugmentPolicy(quality_cf_chroma=False)
    pol_on = AugmentPolicy(quality_cf_chroma=True)
    assert "quality_cf_chroma" not in pol_off.to_dict()
    assert pol_on.to_dict()["quality_cf_chroma"] is True

    # 1. Protected intact & grayscale bypass; disabled vs enabled produces bit-identical original image
    sample = train_rows[0]
    it_off = apply_rgb_transforms(
        ROOT,
        cfg_s,
        sample,
        index,
        policy=pol_off,
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
        force_gates={"grayscale": False},
        return_rgb_u8=True,
    )
    it_on = apply_rgb_transforms(
        ROOT,
        cfg_s,
        sample,
        index,
        policy=pol_on,
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
        force_gates={"grayscale": False},
        return_rgb_u8=True,
        fg_chroma_donor_bank=bank,
    )
    assert torch.equal(it_off["image"], it_on["image"])
    assert it_on["cf_valid"] is True and it_on["cf_reason"] == "applied"
    fg_m = (it_on["support"].numpy()[0] > 0.5) & (it_on["content"].numpy()[0] > 0.5)
    assert np.array_equal(it_on["cf_rgb_u8"][~fg_m], it_on["rgb_u8"][~fg_m])

    # Same-seed arm parity between SEEDRA and ConvNeXt-Tiny
    it_b = apply_rgb_transforms(
        ROOT,
        cfg_b,
        sample,
        index,
        policy=pol_on,
        epoch=1,
        force_branch="eligible",
        force_view="cropped",
        force_gates={"grayscale": False},
        fg_chroma_donor_bank=bank,
    )
    assert torch.equal(it_on["image"], it_b["image"])
    assert torch.equal(it_on["cf_image"], it_b["cf_image"])
    assert it_on["cf_donor_id"] == it_b["cf_donor_id"]

    # Protected bypass
    it_prot = apply_rgb_transforms(
        ROOT,
        cfg_s,
        sample,
        index,
        policy=pol_on,
        epoch=1,
        force_branch="intact",
        fg_chroma_donor_bank=bank,
    )
    assert it_prot["cf_valid"] is False and it_prot["cf_reason"] == "protected_intact"

    # Grayscale bypass
    it_gray = apply_rgb_transforms(
        ROOT,
        cfg_s,
        sample,
        index,
        policy=pol_on,
        epoch=1,
        force_branch="eligible",
        force_gates={"grayscale": True},
        fg_chroma_donor_bank=bank,
    )
    assert it_gray["cf_valid"] is False and it_gray["cf_reason"] == "grayscale"

    # 2. Exact mathematical loss weighting (0.5 orig + 0.5 cf quality, single joint weight,
    #    mask & CAM on original only, gradient accumulation unchanged) + quality-only grad isolation!
    sub_tr = []
    by_c = {c: [] for c in range(8)}
    for r in train_rows:
        cid = joint_id([r[a] for a in ATTRS], ATTRS)
        if len(by_c[cid]) < 2:
            by_c[cid].append(r)
    sub_tr = [r for c in range(8) for r in by_c[c]]
    w_joint = compute_joint_class_weights(sub_tr, ATTRS)

    loader = make_rgb_loader(
        ROOT,
        cfg_s,
        sub_tr,
        "train",
        policy=pol_on,
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
        fg_chroma_donor_bank=bank,
    )
    batches = [b for _, b in zip(range(2), loader, strict=False)]
    # Ensure at least one eligible paired sample in batches
    assert any(bool(b["cf_valid"].any()) for b in batches)

    for spec_m, cfg_m in ((spec_s, cfg_s), (spec_b, cfg_b)):
        torch.manual_seed(123)
        model = RgbModel(cfg_m, spec_m, allow_weights=False, restore=False)
        model.eval()
        # Independent exact loss check on batch 0 (eval mode disables dropout for exact float comparison)
        b0 = batches[0]
        with torch.no_grad():
            out0 = model(b0["image"], b0["content"], return_aux=False)
            ce_lic = torch.nn.functional.cross_entropy(
                out0["license_status"].float(), b0["attributes"]["license_status"], reduction="none"
            )
            ce_crp = torch.nn.functional.cross_entropy(
                out0["crop_type"].float(), b0["attributes"]["crop_type"], reduction="none"
            )
            ce_q0 = torch.nn.functional.cross_entropy(
                out0["quality"].float(), b0["attributes"]["quality"], reduction="none"
            )
            cf_idx = torch.nonzero(b0["cf_valid"].bool(), as_tuple=False).squeeze(1)
            q_mix = ce_q0.clone()
            if cf_idx.numel() > 0:
                cf_o = model(b0["cf_image"][cf_idx], b0["content"][cf_idx], return_aux=False)
                ce_qcf = torch.nn.functional.cross_entropy(
                    cf_o["quality"].float(),
                    b0["attributes"]["quality"][cf_idx],
                    reduction="none",
                )
                q_mix[cf_idx] = 0.5 * ce_q0[cf_idx] + 0.5 * ce_qcf
            exp_cls = float(((ce_lic + ce_crp + q_mix) / 3.0 * w_joint[b0["joint"]]).mean().item())

        # Verify counterfactual-only quality loss never leaks gradients to license/crop heads
        if cf_idx.numel() > 0:
            model.train()
            model.zero_grad(set_to_none=True)
            cf_o2 = model(b0["cf_image"][cf_idx], b0["content"][cf_idx], return_aux=False)
            cf_loss_only = torch.nn.functional.cross_entropy(
                cf_o2["quality"].float(), b0["attributes"]["quality"][cf_idx]
            )
            cf_loss_only.backward()
            if spec_m.key == "seedra":
                ro = model.readout
                assert ro.base_heads["quality"].weight.grad.abs().max().item() > 0
                assert ro.heads["quality"][0].weight.grad.abs().max().item() > 0
                assert ro.residual_gate_logits["quality"].grad.abs().max().item() > 0
                assert ro.photo_gate[0].weight.grad.abs().max().item() > 0
                for other_a in ("license_status", "crop_type"):
                    assert ro.base_heads[other_a].weight.grad is None
                    assert ro.heads[other_a][0].weight.grad is None
                    assert ro.residual_gate_logits[other_a].grad is None
            else:
                assert model.heads["quality"].weight.grad.abs().max().item() > 0
                assert model.heads["license_status"].weight.grad is None
                assert model.heads["crop_type"].weight.grad is None
            assert all(
                torch.isfinite(p.grad).all().item()
                for p in model.parameters()
                if p.grad is not None
            )

        # Verify _run_epoch loss match (on b0 with zero-step opt & dropout disabled) + accum=2 => 1 step!
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        opt_zero = torch.optim.SGD(model.parameters(), lr=0.0)
        pol_t = TrainingPolicy(
            augment=pol_on, cosine_cam=False, mask_loss=False, epochs=1, workers=0
        )
        st0 = _run_epoch(
            model,
            [b0],
            cfg_m,
            spec_m,
            pol_t,
            epoch=1,
            schedule_epochs=30,
            joint_weights=w_joint,
            optimizer=opt_zero,
            progress=None,
        )
        assert st0["cls_loss"] == pytest.approx(exp_cls, rel=1e-4, abs=1e-5)

        opt_real = optimizer_for_rgb_model(model, cfg_m)
        pol_full = TrainingPolicy(augment=pol_on, epochs=1, workers=0)
        st2 = _run_epoch(
            model,
            batches,
            cfg_m,
            spec_m,
            pol_full,
            epoch=1,
            schedule_epochs=30,
            joint_weights=w_joint,
            optimizer=opt_real,
            progress=None,
        )
        assert st2["samples"] == 8
        assert st2["optimizer_steps"] == 1  # batch=4, accum=2 over 2 batches -> exactly 1 step!
        assert st2["quality_cf_telemetry"]["enabled"] is True
        assert st2["quality_cf_telemetry"]["eligible_applied"] > 0


@pytest.mark.skipif(not (HAS_REAL_DATA and HAS_6_REFS), reason="6 reference runs required")
def test_quality_study_cli_guards_dry_run_status_report_and_zip(tmp_path):
    """Verify --quality-study CLI guards, dry-run, status, report telemetry, figures, and ZIP."""
    validate_paired_study_policy(TrainingPolicy(size=224), QUALITY_224_SPEC)
    with pytest.raises(ValueError, match="size must be 224"):
        validate_paired_study_policy(TrainingPolicy(size=384), QUALITY_224_SPEC)
    with pytest.raises(ValueError, match="not another campaign's paths"):
        _study_roots(ROOT, QUALITY_224_SPEC, results_base=ROOT / "results/resolution_384")
    with pytest.raises(ValueError, match="protected ZIP"):
        _study_roots(
            ROOT,
            QUALITY_224_SPEC,
            zip_path=ROOT / "no-upload/seedra-384-resolution-review.zip",
        )

    assert "--quality-study" in _run_cli("--help").stdout
    assert (
        "cannot combine"
        in _run_cli("--quality-study", "--resolution-study", "--dry-run", expected=2).stderr
    )
    assert (
        "do not combine with --model"
        in _run_cli("--quality-study", "--model", "seedra", "--dry-run", expected=2).stderr
    )
    assert (
        "size must be 224"
        in _run_cli("--quality-study", "--size", "384", "--dry-run", expected=2).stderr
    )
    assert (
        "recipe violation"
        in _run_cli("--quality-study", "--no-grayscale", "--dry-run", expected=2).stderr
    )

    dry = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--quality-study",
            "--dry-run",
            "--models-dir",
            tmp_path / "m_q",
            "--results-dir",
            tmp_path / "r_q",
        ).stdout
    )
    assert dry["writes"] is False
    assert dry["ready"] is True
    assert dry["campaign"] == QUALITY_224_CAMPAIGN_ID
    assert dry["fg_hue_lab_deg"] is None
    assert dry["quality_cf_chroma"] is True
    assert dry["cam_dilation_px"] == 2
    assert dry["recipe"]["size"] == 224
    assert dry["reused_references_count"] == 6
    assert all("hue_followup" not in r["results_dir"] for r in dry["reused_references"])
    assert dry["new_fits_count"] == 6
    assert dry["donor_bank_summary"]["partition"] == "train"
    assert dry["donor_bank_summary"]["val_test_overlap"] == 0
    assert dry["launch_command"] == "python src/train.py --quality-study"
    assert dry["resume_command"] == "python src/train.py --quality-study"

    st_out = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--quality-study",
            "--status",
            "--models-dir",
            tmp_path / "m_q",
            "--results-dir",
            tmp_path / "r_q",
        ).stdout
    )
    assert st_out["campaign"] == QUALITY_224_CAMPAIGN_ID
    assert st_out["references_count"] == 6 and st_out["references_ok"] is True
    assert st_out["fit_count"] == 6 and st_out["fits_completed"] == 0

    # Report, grayscale quality_*.png figures, methodological disclosure, and sanitized ZIP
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
            evals[(f"{arm}_quality", sd)] = vm
            provs[(f"{arm}_quality", sd)] = rinfo

    q_res = tmp_path / "results/quality_224"
    z_out = tmp_path / "quality_review.zip"
    pkg = build_paired_study_report_and_zip(
        ROOT,
        QUALITY_224_SPEC,
        evals_by_tag=evals,
        prov_by_tag=provs,
        preflight_info=pf,
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=q_res,
        out_zip=z_out,
    )
    assert verify_review_zip(z_out, forbidden_test_ids=test_ids)["ok"] is True
    assert pkg["figures"] == [
        "quality_macro_f1_acc.png",
        "quality_paired_deltas_ci.png",
        "quality_failure_strata.png",
    ]
    rep = (q_res / "REPORT.md").read_text()
    assert "Methodological Disclosure" in rep
    assert "Interaction `(S_CF−S_Orig) − (C_CF−C_Orig)`" in rep
    assert "Red Good Licensed Usta" in rep


def test_no_test_access_in_hue_followup_module():
    forbidden = {"allow_checkpoint", "record_access", "approved", "evaluate_test"}
    tree = ast.parse((ROOT / "src/training/hue_followup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden
