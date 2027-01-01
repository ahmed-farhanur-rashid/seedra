"""Automated verification tests for the opt-in 3-seed matched 224 px verification queue."""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pytest
import torch
from filelock import FileLock, Timeout

from seedra.data.augment import AugmentPolicy, make_rgb_loader
from seedra.data.split_burst import (
    PARENT_VERSION,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.revised_seedra import (
    CONTROL_MODEL_SPECS,
    MODEL_KEYS,
    MODEL_SPECS,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
    save_hf_model,
)
from seedra.schema import ATTRS, fingerprint
from seedra.training.campaign import (
    DEFAULT_BACKBONE_LR,
    DEFAULT_HEAD_LR,
    TrainingPolicy,
    campaign2_reference_bases,
    preflight,
    split_provenance_record,
    verify_review_zip,
)
from seedra.training.engine import initialize
from seedra.training.verification import (
    EXPECTED_CAMPAIGN2_CODE_DIGEST,
    FIT_SLOTS,
    REUSE_SLOTS,
    VERIFICATION_CAMPAIGN_ID,
    VERIFICATION_SLOTS,
    _check_fit_slot_status,
    _verification_roots,
    build_verification_report_and_zip,
    compute_equal_group_weighted_metrics,
    compute_group_breakdown_and_logo,
    coupled_multiseed_group_bootstrap,
    validate_verification_policy,
    verify_reused_campaign2_slot,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_REAL_DATA = (ROOT / "data/splits/classification_v4_burst_70_15_15/split.json").is_file()
_C2_MODELS, _C2_RESULTS = campaign2_reference_bases(ROOT)
HAS_CAMPAIGN2 = (_C2_RESULTS / "seedra/val_metrics.json").is_file() and (
    _C2_RESULTS / "convnext_tiny/val_metrics.json"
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


def test_verification_matrix_order_and_ordinary_menu_unchanged():
    """Ordinary 8-model menu stays intact; verification schedules 2 reused + 7 ordered fits."""
    assert len(MODEL_SPECS) == 8
    assert "convnext_tiny_mask" not in MODEL_KEYS
    assert [s.key for s in CONTROL_MODEL_SPECS] == ["convnext_tiny_mask"]
    with pytest.raises(ValueError, match="unknown model key"):
        get_model_spec("convnext_tiny_mask")
    ctrl = get_model_spec("convnext_tiny_mask", include_controls=True)
    assert ctrl.head_type == "linear_mask"
    assert ctrl.mask_loss is True and ctrl.include_p is False

    assert [(s.arm_key, s.seed) for s in REUSE_SLOTS] == [
        ("seedra", 42),
        ("convnext_tiny", 42),
    ]
    # Exact order: 4 full/baseline fits FIRST, 3 mask controls AFTER
    assert [(s.arm_key, s.seed) for s in FIT_SLOTS] == [
        ("seedra", 43),
        ("convnext_tiny", 43),
        ("seedra", 44),
        ("convnext_tiny", 44),
        ("convnext_tiny_mask", 42),
        ("convnext_tiny_mask", 43),
        ("convnext_tiny_mask", 44),
    ]
    assert len(VERIFICATION_SLOTS) == 9


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_legacy_split_version_field_and_actual_loader_memberships():
    """Actual train/val loaders must serve exact frozen v4 IDs even with legacy cache parent v2."""
    rows, mapping, _, _, index, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    train_ids = {s for s, p in mapping.items() if p == "train"}
    val_ids = {s for s, p in mapping.items() if p == "val"}
    test_ids = {s for s, p in mapping.items() if p == "test"}
    assert (len(train_ids), len(val_ids), len(test_ids)) == (TARGET_TRAIN, TARGET_VAL, TARGET_TEST)

    spec = get_model_spec("convnext_tiny_mask", include_controls=True)
    cfg = build_model_config(
        ROOT, spec, pretrained=False, device="cpu", precision="fp32", workers=0
    )
    # Legacy cache ownership parent field stays classification_v2 for offline.load_index
    assert cfg.data.split_version == PARENT_VERSION == "classification_v2"
    prov = split_provenance_record(cfg, split_fp)
    assert prov["active_training_split_version"] == SPLIT_VERSION
    assert prov["active_training_split_fingerprint"] == SPLIT_FINGERPRINT
    assert prov["native_cache_parent_split_version"] == "classification_v2"

    tr_rows = [r for r in rows if str(r["sample_id"]) in train_ids]
    va_rows = [r for r in rows if str(r["sample_id"]) in val_ids]
    tr_loader = make_rgb_loader(
        ROOT,
        cfg,
        tr_rows,
        "train",
        policy=AugmentPolicy(),
        epoch_index=0,
        index=index,
        allowed_ids=train_ids,
    )
    va_loader = make_rgb_loader(
        ROOT,
        cfg,
        va_rows,
        "val",
        policy=AugmentPolicy(mixed_views=False),
        epoch_index=0,
        index=index,
        allowed_ids=val_ids,
    )
    actual_tr_ids = {str(r["sample_id"]) for r in tr_loader.dataset.rows}
    actual_va_ids = {str(r["sample_id"]) for r in va_loader.dataset.rows}
    assert actual_tr_ids == train_ids
    assert actual_va_ids == val_ids
    assert actual_tr_ids.isdisjoint(test_ids)
    assert actual_va_ids.isdisjoint(test_ids)


def test_mask_control_init_parity_gradient_isolation_cam_and_export(tmp_path):
    """Verify convnext_tiny_mask parity with baseline, strict mask gradient isolation, CAM, and HF reload."""
    spec_b = get_model_spec("convnext_tiny")
    spec_m = get_model_spec("convnext_tiny_mask", include_controls=True)
    cfg_b = build_model_config(
        ROOT, spec_b, pretrained=False, device="cpu", precision="fp32", workers=0, seed=43
    )
    cfg_m = build_model_config(
        ROOT, spec_m, pretrained=False, device="cpu", precision="fp32", workers=0, seed=43
    )

    initialize(cfg_b)
    m_base = RgbModel(cfg_b, spec_b, allow_weights=False, restore=False)
    initialize(cfg_m)
    m_ctrl = RgbModel(cfg_m, spec_m, allow_weights=False, restore=False)

    # 1. Bit-exact encoder AND direct linear head weight parity on identical seed
    for p1, p2 in zip(m_base.encoder.parameters(), m_ctrl.encoder.parameters(), strict=True):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(m_base.heads.parameters(), m_ctrl.heads.parameters(), strict=True):
        assert torch.equal(p1, p2)

    # 2. Bit-exact forward logits at initialization (mask_head does NOT feed classifier)
    torch.manual_seed(99)
    x = torch.randn(2, 3, 224, 224)
    content = torch.ones(2, 1, 224, 224)
    support = torch.zeros(2, 1, 224, 224)
    support[:, :, 56:168, 56:168] = 1.0
    mvalid = torch.tensor([True, True])
    targets = {a: torch.tensor([0, 1]) for a in ATTRS}

    m_base.eval()
    m_ctrl.eval()
    with torch.no_grad():
        out_b = m_base(x, content)
        out_m, aux_m = m_ctrl(x, content, return_aux=True)
    for a in ATTRS:
        assert torch.allclose(out_b[a], out_m[a], atol=1e-6)
    assert aux_m["mask_logits"].shape == (2, 1, 56, 56)

    # 3. Mask-loss-only backward: nonzero grads on mask_head + encoder stages 0..2,
    #    EXACT zero/None grads on encoder stage 3 and classifier heads!
    m_ctrl.train()
    m_ctrl.zero_grad(set_to_none=True)
    _, aux_tr = m_ctrl(x, content, return_aux=True)
    mloss, mstats = mask_supervision_loss(aux_tr["mask_logits"], support, content, mvalid)
    assert mstats["eligible"] == 2
    (0.1 * mloss).backward()

    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0
        for p in m_ctrl.mask_head.parameters()
    )
    assert any(
        any(f"stages.{i}." in n for i in (0, 1, 2))
        and p.grad is not None
        and p.grad.abs().max().item() > 0
        for n, p in m_ctrl.encoder.named_parameters()
    )
    assert all(
        p.grad is None or p.grad.abs().max().item() == 0.0
        for n, p in m_ctrl.encoder.named_parameters()
        if "stages.3." in n
    )
    assert all(
        p.grad is None or p.grad.abs().max().item() == 0.0 for p in m_ctrl.heads.parameters()
    )

    # 4. CAM-only finite nonzero gradients
    m_ctrl.zero_grad(set_to_none=True)
    out_c, aux_c = m_ctrl(x, content, return_aux=True)
    cam_per, elig, tel = gradcam_bg_penalty_per_sample(
        out_c,
        aux_c["feats"],
        targets,
        content,
        support,
        mvalid,
        ATTRS,
        cam_layout=aux_c["cam_layout"],
    )
    assert int(elig.sum().item()) == 2 and tel["grid_hw"] == [7, 7]
    cam_per.sum().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0
        for p in m_ctrl.parameters()
    )

    # 5. Optimizer LR & weight decay group verification
    opt = optimizer_for_rgb_model(m_ctrl, cfg_m)
    id_to_lr = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    id_to_wd = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    for n, p in m_ctrl.named_parameters():
        expected_lr = DEFAULT_BACKBONE_LR if n.startswith("encoder.") else DEFAULT_HEAD_LR
        expected_wd = 0.0 if (p.ndim <= 1 or n.endswith(".bias") or ".grn." in n) else 0.03
        assert id_to_lr[id(p)] == pytest.approx(expected_lr)
        assert id_to_wd[id(p)] == pytest.approx(expected_wd)

    # 6. HF bundle export + standalone RGB reload (zero cache/masks required)
    hf_dir = tmp_path / "models/seed_43/convnext_tiny_mask"
    save_hf_model(
        m_ctrl,
        spec_m,
        cfg_m,
        hf_dir,
        best_epoch=1,
        split_version=SPLIT_VERSION,
        split_fingerprint=SPLIT_FINGERPRINT,
    )
    hf_cfg = json.loads((hf_dir / "config.json").read_text())
    assert hf_cfg["training_seed"] == 43
    assert hf_cfg["head_type"] == "linear_mask"
    assert hf_cfg["split_provenance"]["active_training_split_version"] == SPLIT_VERSION
    assert "training seed `43`" in (hf_dir / "README.md").read_text()

    pred = load_rgb_predictor(hf_dir, device="cpu")
    rgb_img = np.full((180, 210, 3), 120, dtype=np.uint8)
    out_pred = pred(rgb_img)
    assert out_pred["model_key"] == "convnext_tiny_mask"
    assert abs(sum(out_pred["joint_probabilities"]) - 1.0) < 1e-5
    assert out_pred["mask_coverage"] is not None
    assert "residual_gates" not in out_pred and "photo_gates" not in out_pred


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_cross_seed_isolation_and_verification_guards(tmp_path):
    """Verify cross-seed data divergence, locked recipe guards, stale-slot guards, and lock guards."""
    # Policy guards
    validate_verification_policy(TrainingPolicy())
    with pytest.raises(ValueError, match="size must be 224"):
        validate_verification_policy(TrainingPolicy(size=384))
    with pytest.raises(ValueError, match="epochs must be 50"):
        validate_verification_policy(TrainingPolicy(epochs=30))
    with pytest.raises(ValueError, match="do not override --seed"):
        validate_verification_policy(TrainingPolicy(seed=43))
    with pytest.raises(ValueError, match="augmentation policy"):
        validate_verification_policy(TrainingPolicy(augment=AugmentPolicy(grayscale=False)))

    # Destination isolation guard (never allow overwriting Campaign 2 paths)
    with pytest.raises(ValueError, match="isolated verification_224"):
        _verification_roots(ROOT, models_base=ROOT / "models")
    with pytest.raises(ValueError, match="isolated verification_224"):
        _verification_roots(ROOT, results_base=ROOT / "results")
    with pytest.raises(ValueError, match="seedra-224-review.zip"):
        _verification_roots(ROOT, zip_path=ROOT / "no-upload/seedra-224-review.zip")

    # Cross-seed order/augmentation divergence + matched-arm same-seed identity
    rows, mapping, _, _, index, manifest_sha, split_fp, _ = load_split_burst(ROOT)
    tr_ids = {s for s, p in mapping.items() if p == "train"}
    tr_rows = sorted(
        (r for r in rows if str(r["sample_id"]) in tr_ids), key=lambda r: str(r["sample_id"])
    )
    spec_b = get_model_spec("convnext_tiny")
    spec_m = get_model_spec("convnext_tiny_mask", include_controls=True)
    cfg_b43 = build_model_config(
        ROOT, spec_b, seed=43, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    cfg_m43 = build_model_config(
        ROOT, spec_m, seed=43, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    cfg_b44 = build_model_config(
        ROOT, spec_b, seed=44, workers=0, device="cpu", precision="fp32", pretrained=False
    )

    b43_a = next(
        iter(
            make_rgb_loader(
                ROOT,
                cfg_b43,
                tr_rows,
                "train",
                policy=AugmentPolicy(),
                epoch_index=0,
                index=index,
                allowed_ids=tr_ids,
            )
        )
    )
    b43_b = next(
        iter(
            make_rgb_loader(
                ROOT,
                cfg_m43,
                tr_rows,
                "train",
                policy=AugmentPolicy(),
                epoch_index=0,
                index=index,
                allowed_ids=tr_ids,
            )
        )
    )
    b44 = next(
        iter(
            make_rgb_loader(
                ROOT,
                cfg_b44,
                tr_rows,
                "train",
                policy=AugmentPolicy(),
                epoch_index=0,
                index=index,
                allowed_ids=tr_ids,
            )
        )
    )
    assert b43_a["sample_id"] == b43_b["sample_id"]
    assert torch.equal(b43_a["image"], b43_b["image"])
    assert b43_a["sample_id"] != b44["sample_id"]

    # Stale orphan file & mismatched-seed metadata guards in _check_fit_slot_status
    v_models = tmp_path / "models/verification_224"
    v_results = tmp_path / "results/verification_224"
    slot = FIT_SLOTS[0]  # seedra@s43
    orphan_dir = v_results / f"seed_{slot.seed}" / slot.arm_key
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "stale.txt").write_text("leftover")
    st_orphan = _check_fit_slot_status(
        ROOT,
        slot,
        TrainingPolicy(),
        v_models_root=v_models,
        v_results_root=v_results,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index_fp=fingerprint(index),
    )
    assert not st_orphan["guard_ok"] and "stale orphan" in str(st_orphan["guard_error"])

    # Mismatched seed in metadata.json
    (orphan_dir / "stale.txt").unlink()
    (orphan_dir / "metadata.json").write_text(
        json.dumps(
            {
                "identity": {
                    "campaign": VERIFICATION_CAMPAIGN_ID,
                    "config": {"training": {"seed": 42}},
                }
            }
        )
    )
    st_badseed = _check_fit_slot_status(
        ROOT,
        slot,
        TrainingPolicy(),
        v_models_root=v_models,
        v_results_root=v_results,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index_fp=fingerprint(index),
    )
    assert not st_badseed["guard_ok"] and "mismatched seed" in str(st_badseed["guard_error"])

    # Active verification lock guard (non-blocking timeout=0)
    lock_p = v_results / ".verification.lock"
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_p), timeout=0), pytest.raises(Timeout):
        FileLock(str(lock_p), timeout=0).acquire()


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_coupled_bootstrap_logo_equal_group_and_zip_sanitization(tmp_path):
    """Verify coupled 10k multi-seed group bootstrap, equal-group check, LOGO, and ZIP."""
    rows, mapping, groups, dev_waves, _, _, _split_fp, _ = load_split_burst(ROOT)
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    test_ids = {s for s, p in mapping.items() if p == "test"}
    y_val = np.asarray([int(row_by_id[s]["joint"]) for s in val_ids], dtype=int)
    g_val = [groups[s] for s in val_ids]
    w_val = [dev_waves[s] for s in val_ids]

    # 1. Equal-group-weighted check on imbalanced synthetic groups (100 vs 2 images)
    syn_y = np.array([0] * 100 + [1] * 2, dtype=int)
    syn_p = np.array([0] * 100 + [0] * 2, dtype=int)  # 100% on large group, 0% on small group
    syn_g = ["g_big"] * 100 + ["g_small"] * 2
    eq_syn = compute_equal_group_weighted_metrics(syn_y, syn_p, syn_g)
    assert eq_syn["equal_group_accuracy"] == pytest.approx(0.5)  # NOT 100/102!

    # 2. Coupled 10,000-draw bootstrap with identical arms -> exact 0 deltas & CIs
    rng = np.random.default_rng(123)
    left_sd = {}
    right_sd = {}
    for s in (42, 43, 44):
        p_l = y_val.copy()
        flips = rng.choice(len(y_val), size=60, replace=False)
        p_l[flips] = (p_l[flips] + 1) % 8
        nll_v = rng.uniform(0.05, 1.2, size=len(y_val))
        br_v = rng.uniform(0.01, 0.5, size=len(y_val))
        left_sd[s] = {"preds": p_l, "nll": nll_v, "brier": br_v}
        right_sd[s] = {"preds": p_l.copy(), "nll": nll_v.copy(), "brier": br_v.copy()}

    boot_id = coupled_multiseed_group_bootstrap(
        y_val, g_val, left_sd, right_sd, reps=10_000, bootstrap_seed=42
    )
    assert boot_id["replicates"] == 10_000
    assert boot_id["resampling_groups"] == 32
    assert boot_id["absent_class_replicates"] == 0
    assert boot_id["macro_f1_delta_mean"] == pytest.approx(0.0)
    assert boot_id["macro_f1_delta_seed_sd"] == pytest.approx(0.0)
    assert boot_id["macro_f1_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert "p_value" not in boot_id and "doubled" not in boot_id
    assert "conditional on the sampled whole validation" in str(boot_id["scope_note"])

    # 3. LOGO sensitivity across all 32 groups keeps all 8 classes in every subset
    preds_by_arm_seed = {
        "convnext_tiny": {s: left_sd[s]["preds"] for s in (42, 43, 44)},
        "convnext_tiny_mask": {s: left_sd[s]["preds"] for s in (42, 43, 44)},
        "seedra": {s: y_val.copy() for s in (42, 43, 44)},
    }
    gl = compute_group_breakdown_and_logo(y_val, g_val, w_val, preds_by_arm_seed)
    assert len(gl["per_group"]) == 32
    logo_sb = gl["logo_sensitivity"]["seedra_minus_convnext_tiny"]
    assert logo_sb["groups_tested"] == 32
    assert all(e["remaining_classes"] == 8 for e in logo_sb["all_groups"])
    assert (
        logo_sb["macro_f1_delta_min"]
        <= logo_sb["macro_f1_delta_median"]
        <= logo_sb["macro_f1_delta_max"]
    )

    # 4. Report + compact verification ZIP check (full-precision probs, zero weights/test IDs)
    if HAS_CAMPAIGN2:
        vm_s = json.loads((_C2_RESULTS / "seedra/val_metrics.json").read_text())
        vm_b = json.loads((_C2_RESULTS / "convnext_tiny/val_metrics.json").read_text())
        pf = preflight(
            ROOT,
            selected_specs=[get_model_spec("seedra")],
            require_gpu=False,
            verify_weight_hashes=False,
        )
        evals_map = {("seedra", 42): vm_s, ("convnext_tiny", 42): vm_b}
        prov_map = {
            ("seedra", 42): {
                "mode": "reuse",
                "run_id": "seedra-test",
                "epochs_completed": 18,
                "train_seconds": 1298.9,
                "code_digest": EXPECTED_CAMPAIGN2_CODE_DIGEST,
                "results_dir_abs": str(_C2_RESULTS / "seedra"),
            },
            ("convnext_tiny", 42): {
                "mode": "reuse",
                "run_id": "convnext_tiny-test",
                "epochs_completed": 40,
                "train_seconds": 2192.3,
                "code_digest": EXPECTED_CAMPAIGN2_CODE_DIGEST,
                "results_dir_abs": str(_C2_RESULTS / "convnext_tiny"),
            },
        }
        v_res = tmp_path / "results/verification_224"
        out_zip = tmp_path / "verify_review.zip"
        pkg = build_verification_report_and_zip(
            ROOT,
            evals_by_slot=evals_map,
            slot_provenance=prov_map,
            bg_by_slot={},
            photo_by_slot={},
            preflight_info=pf,
            groups=groups,
            dev_waves=dev_waves,
            test_ids=test_ids,
            v_results_root=v_res,
            out_zip=out_zip,
        )
        assert verify_review_zip(out_zip, forbidden_test_ids=test_ids)["ok"] is True
        rep_txt = (v_res / "REPORT.md").read_text()
        # Macro-F1 must appear before Accuracy in table header!
        assert rep_txt.index("Macro-F1") < rep_txt.index("Accuracy")
        assert "10,000-Draw Coupled Whole-Group Bootstrap" in rep_txt
        assert "Leave-One-Group-Out (LOGO)" in rep_txt
        with zipfile.ZipFile(out_zip) as zf:
            csv_txt = zf.read("probabilities/seed_42/seedra_val_probs.csv").decode("utf-8")
            prob_rows = list(csv.DictReader(io.StringIO(csv_txt)))
            assert len(prob_rows) == TARGET_VAL
            # Verify full float64 precision (not rounded to 6 decimals)
            assert any(len(r["prob_0"]) > 10 for r in prob_rows)
            assert pkg["file_count"] > 5


@pytest.mark.skipif(not (HAS_REAL_DATA and HAS_CAMPAIGN2), reason="Campaign 2 outputs required")
def test_cli_verify_224_guards_reuse_check_and_dry_run(tmp_path):
    """Verify --verify-224 CLI dry-run, status, Campaign 2 reuse check, and guard rejections."""
    help_out = _run_cli("--help").stdout
    assert "--verify-224" in help_out

    # Reject combining --verify-224 with --model subset
    bad_model = _run_cli("--verify-224", "--model", "seedra", "--dry-run", expected=2)
    assert "do not combine with --model" in bad_model.stderr

    # Reject modifying locked recipe under --verify-224
    bad_aug = _run_cli("--verify-224", "--no-grayscale", "--dry-run", expected=2)
    assert "locked verification recipe violation" in bad_aug.stderr

    # Campaign 2 read-only verification passes cleanly
    for arm in ("seedra", "convnext_tiny"):
        rchk = verify_reused_campaign2_slot(ROOT, arm, verify_ckpt_hash=True)
        assert rchk["ok"] is True, rchk["errors"]
        assert rchk["code_digest"] == EXPECTED_CAMPAIGN2_CODE_DIGEST

    # Dry-run in isolated destination identifies 2 reused + 7 new fits in exact order with zero writes
    dry = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--verify-224",
            "--dry-run",
            "--models-dir",
            tmp_path / "m_verify",
            "--results-dir",
            tmp_path / "r_verify",
        ).stdout
    )
    assert dry["writes"] is False
    assert dry["ready"] is True
    assert dry["reused_slots_count"] == 2
    assert dry["new_fits_count"] == 7
    assert dry["launch_command"] == "python src/train.py --verify-224"
    assert dry["resume_command"] == "python src/train.py --verify-224"
    assert [(f["arm_key"], f["seed"]) for f in dry["new_fits_execution_order"]] == [
        ("seedra", 43),
        ("convnext_tiny", 43),
        ("seedra", 44),
        ("convnext_tiny", 44),
        ("convnext_tiny_mask", 42),
        ("convnext_tiny_mask", 43),
        ("convnext_tiny_mask", 44),
    ]
    assert dry["runtime_estimate"]["estimated_total_hours_central"] > 0

    # Status exits cleanly
    st = json.loads(
        _run_cli(
            "--root",
            ROOT,
            "--verify-224",
            "--status",
            "--models-dir",
            tmp_path / "m_verify",
            "--results-dir",
            tmp_path / "r_verify",
        ).stdout
    )
    assert st["reused_ok"] is True and st["fit_count"] == 7


def test_no_test_access_in_verification_module():
    """AST guard ensuring verification.py never touches confirmatory test APIs."""
    forbidden_names = {"allow_checkpoint", "record_access", "approved", "evaluate_test"}
    tree = ast.parse((ROOT / "src/training/verification.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden_names
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_names
