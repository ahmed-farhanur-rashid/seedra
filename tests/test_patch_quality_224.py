"""Verification tests for the opt-in 224x224 patch-scoring SEEDRA quality readout experiment.

Verifies without launching substantive training or modifying defaults/historical outputs:
  1. Spatial centering and FP32 normalized weighted LSE (tau=1) pooling on constant scores,
     non-uniform weights, masked-out extremes, empty support fallback, and completely empty grids.
  2. Shared initialization parity, unchanged default 8-model & verification control menus,
     eval-mode fixed-weight parity of license & crop, exact [-margin/2, +margin/2] quality
     logits, and exact independence from bypassed paths when stage maps are held fixed.
  3. Live quality gradients to stage 4 and all 4 stage projections, non-collapsed quality-specific
     Grad-CAM map mass and finite 2nd-order CAM backward, disabled-path telemetry, cross-arch
     resume rejection, epoch-boundary recovery, and standalone HF + .pt RGB export/reload.
  4. `python src/train.py --patch-quality --dry-run` (3 new fits + 9 verified references), CLI
     guards, and unrounded practical-target assessment in the 12-run report + review ZIP.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from seedra.data.augment import AugmentPolicy, make_rgb_loader, read_native_view_and_fg
from seedra.data.split_burst import (
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    load_split_burst,
)
from seedra.models.revised_seedra import (
    CONTROL_MODEL_SPECS,
    DISABLED_PATCH_QUALITY_PATHS,
    LOCAL_QUALITY_READOUT_REVISION,
    MODEL_KEYS,
    MODEL_SPECS,
    PATCH_QUALITY_READOUT_REVISION,
    READOUT_REVISION,
    RgbModel,
    build_model_config,
    center_map_by_support,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    optimizer_for_rgb_model,
    readout_revision_for,
    weighted_lse_pool,
)
from seedra.schema import ATTRS, fingerprint
from seedra.train import main as train_main
from seedra.training.campaign import (
    TrainingPolicy,
    _model_identity,
    train_model,
)
from seedra.training.engine import initialize
from seedra.training.hue_followup import (
    PATCH_QUALITY_224_CAMPAIGN_ID,
    PATCH_QUALITY_224_SPEC,
    build_paired_study_report_and_zip,
    verify_local_quality_reference_slot,
    verify_reference_slot,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def split_bundle():
    return load_split_burst(ROOT)


def test_patch_quality_pooling_and_centering_edge_cases():
    # 1. Spatial centering cancels uniform per-channel offsets, handles content fallback & empty grid
    torch.manual_seed(11)
    x = torch.randn(3, 8, 14, 14)
    offset = torch.randn(3, 8, 1, 1) * 7.5
    w_sup = torch.zeros(3, 1, 14, 14)
    w_sup[0, :, 3:10, 4:11] = 0.8
    # Row 1: empty support -> falls back to valid content
    # Row 2: empty support AND empty content -> finite exact zero
    w_cnt = torch.zeros(3, 1, 14, 14)
    w_cnt[0, :, :, :] = 1.0
    w_cnt[1, :, 2:12, 2:12] = 1.0
    c_base, v_base = center_map_by_support(x, w_sup, w_cnt)
    c_shift, v_shift = center_map_by_support(x + offset, w_sup, w_cnt)
    assert v_base.tolist() == [True, True, False]
    assert v_shift.tolist() == [True, True, False]
    assert float((c_base - c_shift).abs().max().item()) < 1e-5
    assert float(c_base[2].abs().max().item()) == 0.0

    # 2. Normalized weighted LSE (tau=1): constant scores -> exact constant margin
    s_const = torch.full((2, 1, 28, 28), -1.375)
    ws = torch.zeros(2, 1, 28, 28)
    ws[0, :, 5:19, 6:22] = 0.65
    ws[1, :, 10:15, 10:15] = 0.2
    wc = torch.ones(2, 1, 28, 28)
    m_c, v_c = weighted_lse_pool(s_const, ws, wc)
    assert v_c.tolist() == [True, True]
    assert float((m_c - (-1.375)).abs().max().item()) < 1e-5

    # 3. Exact agreement with explicit formula on non-uniform scores and weights
    s_rand = torch.randn(1, 1, 4, 4, dtype=torch.float32)
    w_rand = torch.tensor([[[[0.0, 0.2, 0.8, 0.0], [0.5, 0.0, 1.0, 0.3], [0.0] * 4, [0.0] * 4]]])
    m_r, v_r = weighted_lse_pool(s_rand, w_rand, torch.ones_like(w_rand))
    pos = w_rand.flatten() > 0
    s_pos = s_rand.flatten()[pos]
    w_pos = w_rand.flatten()[pos]
    expected = float(torch.logsumexp(s_pos + w_pos.log(), dim=0) - math.log(float(w_pos.sum())))
    assert v_r.tolist() == [True]
    assert abs(float(m_r[0].item()) - expected) < 1e-5

    # 4. Masked-out extreme scores (+1e6, -1e6) have zero influence and finite 1st & 2nd-order grads
    s_ext = torch.full((2, 1, 28, 28), 2.125)
    s_ext[0, :, 0, 0] = 1e6
    s_ext[0, :, 0, 1] = -1e6
    s_ext.requires_grad_(True)
    m_e, v_e = weighted_lse_pool(s_ext, ws, wc)
    assert v_e.tolist() == [True, True]
    assert float((m_e - 2.125).abs().max().item()) < 1e-5
    g1 = torch.autograd.grad(m_e.sum(), s_ext, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.square().sum(), s_ext)[0]
    assert bool(torch.isfinite(g1).all()) and bool(torch.isfinite(g2).all())
    assert float(g1[0, 0, 0, 0].abs().item()) == 0.0
    assert float(g1[0, 0, 0, 1].abs().item()) == 0.0

    # 5. Empty support falls back to content; empty support + empty content returns finite 0.0
    s_fb = torch.randn(2, 1, 28, 28, requires_grad=True)
    ws_empty = torch.zeros(2, 1, 28, 28)
    wc_mixed = torch.zeros(2, 1, 28, 28)
    wc_mixed[0, :, 4:24, 4:24] = 1.0
    m_fb, v_fb = weighted_lse_pool(s_fb, ws_empty, wc_mixed)
    assert v_fb.tolist() == [True, False]
    assert float(m_fb[1].item()) == 0.0
    g1_fb = torch.autograd.grad(m_fb.sum(), s_fb, create_graph=True)[0]
    g2_fb = torch.autograd.grad(g1_fb.square().sum(), s_fb)[0]
    assert bool(torch.isfinite(g1_fb).all()) and bool(torch.isfinite(g2_fb).all())
    assert float(g1_fb[1].abs().max().item()) == 0.0


def test_patch_quality_architecture_init_parity_bypass_and_frozen_params(split_bundle):
    _, _, _, _, index, manifest_sha, split_fp, _ = split_bundle
    assert len(MODEL_SPECS) == 8
    assert "seedra_patch_quality" not in MODEL_KEYS
    assert [s.key for s in CONTROL_MODEL_SPECS] == ["convnext_tiny_mask"]

    spec_orig = get_model_spec("seedra")
    spec_lq = get_model_spec("seedra_local_quality", include_controls=True)
    spec_pq = get_model_spec("seedra_patch_quality", include_controls=True)
    assert "patch_quality" not in spec_orig.to_dict()
    assert "patch_quality" not in spec_lq.to_dict()
    assert spec_pq.to_dict()["patch_quality"] is True
    assert readout_revision_for(spec_orig) == READOUT_REVISION
    assert readout_revision_for(spec_lq) == LOCAL_QUALITY_READOUT_REVISION
    assert readout_revision_for(spec_pq) == PATCH_QUALITY_READOUT_REVISION

    pol = TrainingPolicy(workers=0)
    cfg_orig = build_model_config(
        ROOT, spec_orig, seed=42, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    cfg_pq = build_model_config(
        ROOT, spec_pq, seed=42, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    idx_fp = fingerprint(index)
    id_orig = _model_identity(ROOT, cfg_orig, spec_orig, pol, manifest_sha, split_fp, idx_fp)
    id_pq = _model_identity(
        ROOT,
        cfg_pq,
        spec_pq,
        pol,
        manifest_sha,
        split_fp,
        idx_fp,
        campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
    )
    assert id_orig != id_pq
    assert id_pq["readout_revision"] == PATCH_QUALITY_READOUT_REVISION

    # Shared initialization RNG ordering matches original SEEDRA bit-for-bit
    initialize(cfg_orig)
    m_orig = RgbModel(cfg_orig, spec_orig, allow_weights=False, restore=False)
    initialize(cfg_pq)
    m_pq = RgbModel(cfg_pq, spec_pq, allow_weights=False, restore=False)
    for k, v in m_orig.state_dict().items():
        assert torch.equal(v, m_pq.state_dict()[k]), f"shared init mismatch at {k}"

    # Optimizer excludes frozen bypassed quality params and includes patch_quality_head
    ro = m_pq.readout
    assert ro is not None and ro.patch_quality_head is not None
    assert not ro.base_heads["quality"].weight.requires_grad
    assert not ro.residual_gate_logits["quality"].requires_grad
    assert not ro.heads["quality"][0].weight.requires_grad
    opt = optimizer_for_rgb_model(m_pq, cfg_pq)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(ro.base_heads["quality"].weight) not in opt_ids
    assert id(ro.residual_gate_logits["quality"]) not in opt_ids
    assert id(ro.heads["quality"][0].weight) not in opt_ids
    assert id(ro.patch_quality_head[0].weight) in opt_ids
    assert id(ro.patch_quality_head[2].weight) in opt_ids

    # Eval-mode fixed-weight parity of unaffected license/crop heads & symmetric quality logits
    m_orig.eval()
    m_pq.eval()
    torch.manual_seed(17)
    x = torch.randn(3, 3, 224, 224)
    c = torch.ones(3, 1, 224, 224)
    c[2] = 0.0  # row 2 completely empty content
    with torch.no_grad():
        out_o, _ = m_orig(x, c, return_aux=True)
        out_p, aux_p = m_pq(x, c, return_aux=True)
        assert float((out_p["license_status"] - out_o["license_status"]).abs().max()) < 1e-5
        assert float((out_p["crop_type"] - out_o["crop_type"]).abs().max()) < 1e-5
        assert tuple(aux_p["patch_scores"].shape) == (3, 1, 28, 28)
        assert aux_p["patch_valid"].tolist() == [True, True, False]
        assert float(aux_p["patch_margin"][2].item()) == 0.0
        # Exact symmetric [-margin/2, +margin/2] quality logits
        ql = out_p["quality"]
        assert float((ql[:, 0] + ql[:, 1]).abs().max().item()) < 1e-6
        assert float(((ql[:, 1] - ql[:, 0]) - aux_p["patch_margin"]).abs().max().item()) < 1e-6
        assert float(ql[2].abs().max().item()) == 0.0
        assert aux_p["residual_gates"]["quality"] is None
        assert aux_p["active_photo_gates"]["quality"] is False
        assert aux_p["disabled_quality_paths"] == list(DISABLED_PATCH_QUALITY_PATHS)
        assert ro.effective_residual_gates()["quality"] is None

        # Quality is strictly independent of bypassed inputs/modules when stage maps are fixed
        final, stages = m_pq.encoder.forward_intermediates(x[:2])
        native = m_pq.encoder.forward_head(final, pre_logits=True)
        rgb = m_pq.unnormalize_rgb(x[:2])
        q_ref, _ = ro(stages, native, rgb, c[:2])
        ro.base_heads["quality"].weight.add_(9.0)
        ro.residual_gate_logits["quality"].add_(5.0)
        ro.heads["quality"][0].weight.add_(-4.0)
        q_pert, _ = ro(stages, native + 30.0 * torch.randn_like(native), 1.0 - rgb, c[:2])
        assert float((q_ref["quality"] - q_pert["quality"]).abs().max().item()) == 0.0

    # Mixed batch (valid support + empty support + empty content) -> NaN-free forward & backward
    m_pq.train()
    m_pq.zero_grad(set_to_none=True)
    sup_m = torch.zeros(3, 1, 56, 56)
    sup_m[0, :, 12:44, 12:44] = 1.0
    out_m, _ = m_pq(x, c, return_aux=True, use_math_sdpa=True, override_support_s0=sup_m)
    assert all(torch.isfinite(out_m[a]).all().item() for a in ATTRS)
    loss_m = sum(F.cross_entropy(out_m[a].float(), torch.tensor([0, 1, 0])) for a in ATTRS) / 3.0
    loss_m.backward()
    assert all(torch.isfinite(p.grad).all().item() for p in m_pq.parameters() if p.grad is not None)


def test_patch_quality_gradients_cam_recovery_and_export_reload(tmp_path, split_bundle):
    rows, mapping, _, _, index, manifest_sha, split_fp, _ = split_bundle
    spec_pq = get_model_spec("seedra_patch_quality", include_controls=True)
    spec_lq = get_model_spec("seedra_local_quality", include_controls=True)

    sub_tr, seen_c = [], set()
    for r in rows:
        sid = str(r["sample_id"])
        if mapping.get(sid) == "train" and int(r["joint"]) not in seen_c:
            sub_tr.append(r)
            seen_c.add(int(r["joint"]))
    sub_va = [r for r in rows if mapping.get(str(r["sample_id"])) == "val"][:4]
    sub_map = {
        **{str(r["sample_id"]): "train" for r in sub_tr},
        **{str(r["sample_id"]): "val" for r in sub_va},
    }
    sub_rows = sub_tr + sub_va

    pol = TrainingPolicy(epochs=2, patience=2, workers=0)
    cfg = build_model_config(
        ROOT,
        spec_pq,
        epochs=2,
        patience=2,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )

    # Quality CE gradients + quality-specific Grad-CAM map mass & 2nd-order backward on real crops
    initialize(cfg)
    model = RgbModel(cfg, spec_pq, allow_weights=False, restore=False)
    batch = next(
        iter(
            make_rgb_loader(
                ROOT,
                cfg,
                sub_tr,
                "train",
                policy=AugmentPolicy(mixed_views=False),
                epoch_index=0,
                index=index,
                allowed_ids={str(r["sample_id"]) for r in sub_tr},
            )
        )
    )
    out, aux = model(batch["image"], batch["content"], return_aux=True, use_math_sdpa=True)
    aux["feats"].retain_grad()
    F.cross_entropy(out["quality"].float(), batch["attributes"]["quality"]).backward()
    assert float(aux["feats"].grad.norm().item()) > 0.0
    for si in range(4):
        assert float(model.readout.proj[str(si)].weight.grad.norm().item()) > 0.0
    assert float(model.readout.patch_quality_head[0].weight.grad.norm().item()) > 0.0
    assert float(model.readout.patch_quality_head[2].weight.grad.norm().item()) > 0.0
    assert model.readout.base_heads["quality"].weight.grad is None
    assert model.readout.residual_gate_logits["quality"].grad is None
    assert model.readout.heads["quality"][0].weight.grad is None

    model.zero_grad(set_to_none=True)
    out2, aux2 = model(batch["image"], batch["content"], return_aux=True, use_math_sdpa=True)
    cam_p, elig, tel = gradcam_bg_penalty_per_sample(
        out2,
        aux2["feats"],
        batch["attributes"],
        batch["content"],
        batch["support"],
        batch["mask_valid"],
        ("quality",),
        cam_layout=aux2["cam_layout"],
        create_graph=True,
        use_math_sdpa=True,
    )
    assert int(elig.sum().item()) > 0
    assert tel["per_head"]["quality"]["content_mass"] > 1e-4
    assert tel["per_head"]["quality"]["tiny_mass"] == 0
    (0.025 * cam_p.mean()).backward()
    assert all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    assert float(model.readout.proj["3"].weight.grad.norm().item()) > 0.0

    # Train 1 epoch, check disabled telemetry, cross-arch resume block, recovery, and export/reload
    m_base = tmp_path / "models/seed_42"
    r_base = tmp_path / "results/seed_42"
    r1 = train_model(
        ROOT,
        spec_pq,
        policy=pol,
        cfg=cfg,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        stop_after=1,
        max_batches=2,
        models_base=m_base,
        results_base=r_base,
        progress_factory=None,
        campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
    )
    assert r1["status"] == "interrupted" and r1["epoch"] == 1
    hist = json.loads((r_base / spec_pq.key / "history.json").read_text())
    assert hist[0]["train"]["seedra_gates"]["residual_gates"]["quality"] is None
    assert hist[0]["train"]["seedra_gates"]["photo_gate_mean"]["quality"] is None
    assert hist[0]["train"]["seedra_gates"]["disabled_quality_paths"] == list(
        DISABLED_PATCH_QUALITY_PATHS
    )
    with (r_base / spec_pq.key / "epoch_log.csv").open("r", newline="", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    assert ep_rows[0]["gate_quality"] == "" and ep_rows[0]["val_photo_gate_quality"] == ""

    # Local-quality checkpoint copied into patch-quality slot dir cannot resume!
    m_cross = tmp_path / "models_cross/seed_42"
    r_cross = tmp_path / "results_cross/seed_42"
    cfg_lq = build_model_config(
        ROOT,
        spec_lq,
        epochs=2,
        patience=2,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    train_model(
        ROOT,
        spec_lq,
        policy=pol,
        cfg=cfg_lq,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        stop_after=1,
        max_batches=2,
        models_base=m_cross,
        results_base=r_cross,
        progress_factory=None,
        campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
    )
    shutil.copytree(r_cross / spec_lq.key, r_cross / spec_pq.key)
    shutil.copytree(m_cross / spec_lq.key, m_cross / spec_pq.key)
    with pytest.raises(ValueError, match="incompatible resume"):
        train_model(
            ROOT,
            spec_pq,
            policy=pol,
            cfg=cfg,
            rows=sub_rows,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            allow_weights=False,
            max_batches=2,
            models_base=m_cross,
            results_base=r_cross,
            progress_factory=None,
            require_resume=True,
            campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
        )

    # Valid resume completes epoch 2 cleanly
    r2 = train_model(
        ROOT,
        spec_pq,
        policy=pol,
        cfg=cfg,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        max_batches=2,
        models_base=m_base,
        results_base=r_base,
        progress_factory=None,
        require_resume=True,
        campaign_id=PATCH_QUALITY_224_CAMPAIGN_ID,
    )
    assert r2["status"] == "completed" and r2["epochs_completed"] == 2

    # Standalone HuggingFace + .pt RGB export/reload parity
    hf_dir = m_base / spec_pq.key
    hf_cfg = json.loads((hf_dir / "config.json").read_text())
    assert hf_cfg["readout_revision"] == PATCH_QUALITY_READOUT_REVISION
    assert hf_cfg["patch_quality"] is True
    assert hf_cfg["residual_gates"]["quality"] is None

    pred_hf = load_rgb_predictor(hf_dir, device="cpu")
    pred_pt = load_rgb_predictor(hf_dir / "checkpoints/best.pt", device="cpu")
    img_v, _, _ = read_native_view_and_fg(ROOT, "native_union_v1", sub_va[0], index, "cropped")
    o_hf = pred_hf(img_v)
    o_pt = pred_pt(img_v)
    assert o_hf["prediction"] == o_pt["prediction"]
    assert (
        max(
            abs(a - b)
            for a, b in zip(o_hf["joint_probabilities"], o_pt["joint_probabilities"], strict=True)
        )
        < 1e-6
    )
    assert o_hf["residual_gates"]["quality"] is None
    assert o_hf["photo_gates"]["quality"] is None
    assert o_hf["readout_revision"] == PATCH_QUALITY_READOUT_REVISION


def test_patch_quality_cli_dry_run_nine_refs_guards_and_unrounded_report(
    tmp_path, split_bundle, capsys
):
    _, mapping, groups, dev_waves, _, _, split_fp, _ = split_bundle
    val_ids = {s for s, p in mapping.items() if p == "val"}
    test_ids = {s for s, p in mapping.items() if p == "test"}

    m_dir = tmp_path / "m_pq"
    r_dir = tmp_path / "r_pq"
    rc = train_main(
        [
            "--root",
            str(ROOT),
            "--patch-quality",
            "--models-dir",
            str(m_dir),
            "--results-dir",
            str(r_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["campaign"] == PATCH_QUALITY_224_CAMPAIGN_ID
    assert doc["writes"] is False
    assert doc["ready"] is True
    assert doc["launch_command"] == "python src/train.py --patch-quality"
    assert doc["split_version"] == SPLIT_VERSION
    assert doc["split_fingerprint"] == SPLIT_FINGERPRINT
    assert doc["native_index_sha256"] == NATIVE_INDEX_SHA256
    assert doc["readout_revision"] == PATCH_QUALITY_READOUT_REVISION
    assert doc["reused_references_count"] == 9
    assert all(r["ok"] for r in doc["reused_references"])
    assert sum(1 for r in doc["reused_references"] if r["arm_key"] == "seedra") == 3
    assert sum(1 for r in doc["reused_references"] if r["arm_key"] == "convnext_tiny") == 3
    assert sum(1 for r in doc["reused_references"] if r["arm_key"] == "seedra_local_quality") == 3
    assert doc["new_fits_count"] == 3
    assert [f["seed"] for f in doc["new_fits_execution_order"]] == [42, 43, 44]
    assert all(f["arm_key"] == "seedra_patch_quality" for f in doc["new_fits_execution_order"])
    assert doc["expected_review_zip"] == "no-upload/seedra-224-patch-quality-review.zip"
    assert not m_dir.exists() and not r_dir.exists()

    for bad_argv in (
        ["--root", str(ROOT), "--patch-quality", "--local-quality", "--dry-run"],
        ["--root", str(ROOT), "--patch-quality", "--quality-study", "--dry-run"],
        ["--root", str(ROOT), "--patch-quality", "--model", "seedra", "--dry-run"],
        ["--root", str(ROOT), "--patch-quality", "--epochs", "30", "--dry-run"],
        [
            "--root",
            str(ROOT),
            "--patch-quality",
            "--extra-train-manifest",
            str(tmp_path / "x.csv"),
            "--dry-run",
        ],
    ):
        assert train_main(bad_argv) == 2
    capsys.readouterr()

    # Build 12-run report (9 real read-only refs + 3 patch-quality slots) and verify unrounded rules
    study = PATCH_QUALITY_224_SPEC
    evals_by_tag = {}
    prov_by_tag = {}
    for sd in (42, 43, 44):
        for arm in ("seedra", "convnext_tiny"):
            rinfo = verify_reference_slot(
                ROOT, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=False
            )
            assert rinfo["ok"]
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(study.arm_tag_ref(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_ref(arm), sd)] = rinfo
        linfo = verify_local_quality_reference_slot(
            ROOT, sd, expected_val_ids=val_ids, verify_ckpt_hash=False
        )
        assert linfo["ok"]
        vm_l = json.loads((Path(linfo["results_dir_abs"]) / "val_metrics.json").read_text())
        evals_by_tag[(study.arm_tag_ref("seedra_local_quality"), sd)] = vm_l
        prov_by_tag[(study.arm_tag_ref("seedra_local_quality"), sd)] = linfo
        evals_by_tag[(study.arm_tag_study("seedra_patch_quality"), sd)] = vm_l
        prov_by_tag[(study.arm_tag_study("seedra_patch_quality"), sd)] = linfo

    out_dir = tmp_path / "rep_12"
    out_zip = tmp_path / "rep_12.zip"
    pkg = build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_by_tag,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=out_dir,
        out_zip=out_zip,
    )
    assert out_zip.is_file() and pkg["file_count"] > 0
    sdoc = json.loads((out_dir / "summary.json").read_text())
    assert len(sdoc["runs"]) == 12
    assert sdoc["practical_target_assessment"]["target_met"] is False
    rep_md = (out_dir / "REPORT.md").read_text()
    assert "reuses the 9 unchanged reference runs read-only" in rep_md
    assert "`vs SEEDRA Orig` @ s42" in rep_md
    assert "`vs Local-Quality` @ s42" in rep_md
    assert "`vs ConvNeXt Orig` @ s42" in rep_md

    # Verify strict unrounded threshold (+1.999 pp -> NOT MET; +2.50 pp with F1>=0 and FG<=0 -> MET)
    evals_edge = dict(evals_by_tag)
    for sd in (42, 43, 44):
        vm_e = copy.deepcopy(evals_by_tag[(study.arm_tag_ref("seedra"), sd)])
        vm_e["metrics"]["joint"]["accuracy"] = float(vm_e["metrics"]["joint"]["accuracy"]) + 0.01999
        vm_e["metrics"]["joint"]["macro_f1_all"] = (
            float(vm_e["metrics"]["joint"]["macro_f1_all"]) + 0.01
        )
        evals_edge[(study.arm_tag_study("seedra_patch_quality"), sd)] = vm_e
    build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_edge,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=tmp_path / "rep_edge",
        out_zip=tmp_path / "rep_edge.zip",
    )
    assert (
        json.loads((tmp_path / "rep_edge/summary.json").read_text())["practical_target_assessment"][
            "target_met"
        ]
        is False
    )

    evals_met = dict(evals_by_tag)
    for sd in (42, 43, 44):
        vm_m = copy.deepcopy(evals_by_tag[(study.arm_tag_ref("seedra"), sd)])
        vm_m["metrics"]["joint"]["accuracy"] = float(vm_m["metrics"]["joint"]["accuracy"]) + 0.025
        vm_m["metrics"]["joint"]["macro_f1_all"] = (
            float(vm_m["metrics"]["joint"]["macro_f1_all"]) + 0.01
        )
        evals_met[(study.arm_tag_study("seedra_patch_quality"), sd)] = vm_m
    build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_met,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=tmp_path / "rep_met",
        out_zip=tmp_path / "rep_met.zip",
    )
    assert (
        json.loads((tmp_path / "rep_met/summary.json").read_text())["practical_target_assessment"][
            "target_met"
        ]
        is True
    )
