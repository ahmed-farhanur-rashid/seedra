"""Verification tests for the opt-in 224x224 local-quality SEEDRA readout experiment.

Verifies without launching substantive training or modifying defaults/historical outputs:
  1. Shared initialization parity, unchanged default 8-model menu & identity, eval-mode
     numerical invariance of license_status and crop_type, and exact quality independence
     from bypassed paths when stage maps are held fixed.
  2. Live quality gradients to both the 8-token local/regional pathway and live stage-4
     feature map via FP32 soft_moments std half, plus safe NaN-free empty predicted support
     and mixed valid/empty batches in forward and backward.
  3. Non-collapsed quality-specific Grad-CAM map mass and finite 2nd-order CAM backward.
  4. Inactive telemetry marking (no misleading quality residual/photometric gate values),
     incompatible-resume blocking (including cross-architecture), epoch-boundary recovery,
     and standalone HuggingFace + .pt RGB export/reload parity.
  5. `python src/train.py --local-quality --dry-run`, CLI mutual-exclusion guards, and
     unrounded practical-target assessment in `REPORT.md` + `summary.json` + review ZIP.
"""

from __future__ import annotations

import copy
import csv
import json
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
    DISABLED_LOCAL_QUALITY_PATHS,
    LOCAL_QUALITY_READOUT_REVISION,
    MODEL_KEYS,
    MODEL_SPECS,
    READOUT_REVISION,
    RgbModel,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    optimizer_for_rgb_model,
    readout_revision_for,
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
    LOCAL_QUALITY_224_CAMPAIGN_ID,
    LOCAL_QUALITY_224_SPEC,
    build_paired_study_report_and_zip,
    verify_reference_slot,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def split_bundle():
    return load_split_burst(ROOT)


def test_local_quality_architecture_invariance_bypass_and_empty_support(split_bundle):
    _, _, _, _, index, manifest_sha, split_fp, _ = split_bundle
    # Default 8-model menu & spec serialization remain completely unchanged
    assert len(MODEL_SPECS) == 8
    assert "seedra_local_quality" not in MODEL_KEYS
    spec_orig = get_model_spec("seedra")
    spec_lq = get_model_spec("seedra_local_quality", include_controls=True)
    assert "local_quality" not in spec_orig.to_dict()
    assert spec_lq.to_dict()["local_quality"] is True
    assert readout_revision_for(spec_orig) == READOUT_REVISION
    assert readout_revision_for(spec_lq) == LOCAL_QUALITY_READOUT_REVISION

    pol = TrainingPolicy(workers=0)
    cfg_orig = build_model_config(
        ROOT, spec_orig, seed=42, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    cfg_lq = build_model_config(
        ROOT, spec_lq, seed=42, workers=0, device="cpu", precision="fp32", pretrained=False
    )
    idx_fp = fingerprint(index)
    id_orig = _model_identity(ROOT, cfg_orig, spec_orig, pol, manifest_sha, split_fp, idx_fp)
    id_lq = _model_identity(
        ROOT,
        cfg_lq,
        spec_lq,
        pol,
        manifest_sha,
        split_fp,
        idx_fp,
        campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
    )
    assert id_orig != id_lq
    assert id_orig["readout_revision"] == READOUT_REVISION
    assert id_lq["readout_revision"] == LOCAL_QUALITY_READOUT_REVISION

    # Shared initialization RNG ordering matches original SEEDRA bit-for-bit
    initialize(cfg_orig)
    m_orig = RgbModel(cfg_orig, spec_orig, allow_weights=False, restore=False)
    initialize(cfg_lq)
    m_lq = RgbModel(cfg_lq, spec_lq, allow_weights=False, restore=False)
    for k, v in m_orig.state_dict().items():
        assert torch.equal(v, m_lq.state_dict()[k]), f"init mismatch at {k}"

    # Optimizer excludes frozen bypassed quality base_head and residual_gate_logit
    ro = m_lq.readout
    assert ro is not None
    assert not ro.base_heads["quality"].weight.requires_grad
    assert not ro.base_heads["quality"].bias.requires_grad
    assert not ro.residual_gate_logits["quality"].requires_grad
    opt = optimizer_for_rgb_model(m_lq, cfg_lq)
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(ro.base_heads["quality"].weight) not in opt_param_ids
    assert id(ro.residual_gate_logits["quality"]) not in opt_param_ids
    assert id(ro.heads["quality"][0].weight) in opt_param_ids
    assert id(ro.proj["3"].weight) in opt_param_ids

    # Eval-mode parity for license_status & crop_type + exact quality bypass independence
    m_orig.eval()
    m_lq.eval()
    torch.manual_seed(7)
    x = torch.randn(2, 3, 224, 224)
    c = torch.ones(2, 1, 224, 224)
    with torch.no_grad():
        out_o, _ = m_orig(x, c, return_aux=True)
        out_l, aux_l = m_lq(x, c, return_aux=True)
        assert float((out_l["license_status"] - out_o["license_status"]).abs().max()) < 1e-5
        assert float((out_l["crop_type"] - out_o["crop_type"]).abs().max()) < 1e-5
        assert aux_l["residual_gates"]["quality"] is None
        assert aux_l["base_logits"]["quality"] is None
        assert aux_l["correction_logits"]["quality"] is None
        assert aux_l["active_photo_gates"]["quality"] is False
        assert aux_l["disabled_quality_paths"] == list(DISABLED_LOCAL_QUALITY_PATHS)
        assert ro.effective_residual_gates()["quality"] is None

        # Hold stage maps fixed; perturb native, rgb_01, bypassed base_heads["quality"] & gate!
        final, stages = m_lq.encoder.forward_intermediates(x)
        native = m_lq.encoder.forward_head(final, pre_logits=True)
        rgb = m_lq.unnormalize_rgb(x)
        q_ref, _ = ro(stages, native, rgb, c)
        ro.base_heads["quality"].weight.add_(10.0)
        ro.base_heads["quality"].bias.add_(-7.0)
        ro.residual_gate_logits["quality"].add_(5.0)
        q_pert, _ = ro(stages, native + 50.0 * torch.randn_like(native), 1.0 - rgb, c)
        assert float((q_ref["quality"] - q_pert["quality"]).abs().max()) == 0.0

        # Changing ONLY stages[3] or ONLY stages[0] DOES affect quality logits
        s_s3 = [t.clone() for t in stages]
        s_s3[3] = s_s3[3] + 2.0 * torch.randn_like(s_s3[3])
        q_s3, _ = ro(s_s3, native, rgb, c)
        assert float((q_ref["quality"] - q_s3["quality"]).abs().max()) > 1e-4

        s_s0 = [t.clone() for t in stages]
        s_s0[0] = s_s0[0] + 2.0 * torch.randn_like(s_s0[0])
        q_s0, _ = ro(s_s0, native, rgb, c)
        assert float((q_ref["quality"] - q_s0["quality"]).abs().max()) > 1e-4

    # Mixed batch (row 0 valid foreground, row 1 empty predicted support) -> NaN-free fwd & bwd!
    m_lq.train()
    m_lq.zero_grad(set_to_none=True)
    sup_mixed = torch.zeros(2, 1, 56, 56)
    sup_mixed[0, :, 16:40, 16:40] = 1.0
    out_m, aux_m = m_lq(x, c, return_aux=True, use_math_sdpa=True, override_support_s0=sup_mixed)
    assert aux_m["local_has_valid"].tolist() == [True, False]
    assert all(torch.isfinite(out_m[a]).all().item() for a in ATTRS)
    loss_m = sum(F.cross_entropy(out_m[a].float(), torch.tensor([0, 1])) for a in ATTRS) / 3.0
    loss_m.backward()
    assert all(torch.isfinite(p.grad).all().item() for p in m_lq.parameters() if p.grad is not None)


def test_local_quality_gradients_cam_recovery_and_export_reload(tmp_path, split_bundle):
    rows, mapping, _, _, index, manifest_sha, split_fp, _ = split_bundle
    spec_lq = get_model_spec("seedra_local_quality", include_controls=True)
    spec_orig = get_model_spec("seedra")

    # Small balanced sub-split (8 train, 4 val) for fast CPU end-to-end training & export check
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
        spec_lq,
        epochs=2,
        patience=2,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )

    # Check live quality CE gradients + quality Grad-CAM map mass + 2nd-order backward on real native crops
    initialize(cfg)
    model = RgbModel(cfg, spec_lq, allow_weights=False, restore=False)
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
    q_loss = F.cross_entropy(out["quality"].float(), batch["attributes"]["quality"])
    q_loss.backward()
    assert float(aux["feats"].grad.norm().item()) > 0.0
    assert float(model.readout.proj["0"].weight.grad.norm().item()) > 0.0
    assert float(model.readout.proj["3"].weight.grad.norm().item()) > 0.0
    assert float(model.readout.heads["quality"][0].weight.grad.norm().item()) > 0.0
    assert model.readout.base_heads["quality"].weight.grad is None
    assert model.readout.residual_gate_logits["quality"].grad is None
    assert model.readout.photo_gate[0].weight.grad is None

    # Quality-specific Grad-CAM + 2nd-order backward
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

    # Train 1 epoch, verify telemetry, incompatible resume rejection, resume to epoch 2, export/reload
    m_base = tmp_path / "models/seed_42"
    r_base = tmp_path / "results/seed_42"
    r1 = train_model(
        ROOT,
        spec_lq,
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
        campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
    )
    assert r1["status"] == "interrupted" and r1["epoch"] == 1

    hist = json.loads((r_base / spec_lq.key / "history.json").read_text())
    assert hist[0]["train"]["seedra_gates"]["residual_gates"]["quality"] is None
    assert hist[0]["train"]["seedra_gates"]["photo_gate_mean"]["quality"] is None
    assert hist[0]["train"]["seedra_gates"]["disabled_quality_paths"] == list(
        DISABLED_LOCAL_QUALITY_PATHS
    )
    with (r_base / spec_lq.key / "epoch_log.csv").open("r", newline="", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    assert ep_rows[0]["gate_quality"] == ""
    assert ep_rows[0]["val_photo_gate_quality"] == ""

    # Cross-architecture resume rejection: copy an original SEEDRA metadata into a local-quality dir
    m_cross = tmp_path / "models_cross/seed_42"
    r_cross = tmp_path / "results_cross/seed_42"
    cfg_orig = build_model_config(
        ROOT,
        spec_orig,
        epochs=2,
        patience=2,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    train_model(
        ROOT,
        spec_orig,
        policy=pol,
        cfg=cfg_orig,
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
        campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
    )
    shutil.copytree(r_cross / spec_orig.key, r_cross / spec_lq.key)
    shutil.copytree(m_cross / spec_orig.key, m_cross / spec_lq.key)
    with pytest.raises(ValueError, match="incompatible resume"):
        train_model(
            ROOT,
            spec_lq,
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
            campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
        )

    # Valid resume to epoch 2
    r2 = train_model(
        ROOT,
        spec_lq,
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
        campaign_id=LOCAL_QUALITY_224_CAMPAIGN_ID,
    )
    assert r2["status"] == "completed" and r2["epochs_completed"] == 2

    # Standalone HuggingFace RGB export + .pt reload parity
    hf_dir = m_base / spec_lq.key
    hf_cfg = json.loads((hf_dir / "config.json").read_text())
    assert hf_cfg["readout_revision"] == LOCAL_QUALITY_READOUT_REVISION
    assert hf_cfg["local_quality"] is True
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
    assert o_hf["readout_revision"] == LOCAL_QUALITY_READOUT_REVISION


def test_local_quality_cli_dry_run_guards_and_unrounded_practical_target(
    tmp_path, split_bundle, capsys
):
    _, mapping, groups, dev_waves, _, _, split_fp, _ = split_bundle
    val_ids = {s for s, p in mapping.items() if p == "val"}
    test_ids = {s for s, p in mapping.items() if p == "test"}

    m_dir = tmp_path / "m_lq"
    r_dir = tmp_path / "r_lq"
    rc = train_main(
        [
            "--root",
            str(ROOT),
            "--local-quality",
            "--models-dir",
            str(m_dir),
            "--results-dir",
            str(r_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["campaign"] == LOCAL_QUALITY_224_CAMPAIGN_ID
    assert doc["writes"] is False
    assert doc["ready"] is True
    assert doc["launch_command"] == "python src/train.py --local-quality"
    assert doc["split_version"] == SPLIT_VERSION
    assert doc["split_fingerprint"] == SPLIT_FINGERPRINT
    assert doc["native_index_sha256"] == NATIVE_INDEX_SHA256
    assert doc["readout_revision"] == LOCAL_QUALITY_READOUT_REVISION
    assert doc["reused_references_count"] == 6
    assert doc["new_fits_count"] == 3
    assert [f["seed"] for f in doc["new_fits_execution_order"]] == [42, 43, 44]
    assert all(f["arm_key"] == "seedra_local_quality" for f in doc["new_fits_execution_order"])
    assert doc["expected_review_zip"] == "no-upload/seedra-224-local-quality-review.zip"
    assert not m_dir.exists() and not r_dir.exists()

    # Conflicting flags rejected
    for bad_argv in (
        ["--root", str(ROOT), "--local-quality", "--quality-study", "--dry-run"],
        ["--root", str(ROOT), "--local-quality", "--model", "seedra", "--dry-run"],
        ["--root", str(ROOT), "--local-quality", "--epochs", "30", "--dry-run"],
        ["--root", str(ROOT), "--local-quality", "--no-class-weights", "--dry-run"],
        [
            "--root",
            str(ROOT),
            "--local-quality",
            "--extra-train-manifest",
            str(tmp_path / "x.csv"),
            "--dry-run",
        ],
    ):
        assert train_main(bad_argv) == 2
    capsys.readouterr()

    # Build real read-only report + review ZIP checking unrounded practical target logic
    study = LOCAL_QUALITY_224_SPEC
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

    # Case A: identical to original SEEDRA -> target_met must be False
    for sd in (42, 43, 44):
        evals_by_tag[(study.arm_tag_study("seedra_local_quality"), sd)] = evals_by_tag[
            (study.arm_tag_ref("seedra"), sd)
        ]
        prov_by_tag[(study.arm_tag_study("seedra_local_quality"), sd)] = prov_by_tag[
            (study.arm_tag_ref("seedra"), sd)
        ]

    out_dir_a = tmp_path / "rep_a"
    out_zip_a = tmp_path / "rep_a.zip"
    pkg_a = build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_by_tag,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=out_dir_a,
        out_zip=out_zip_a,
    )
    assert out_zip_a.is_file() and pkg_a["file_count"] > 0
    sum_a = json.loads((out_dir_a / "summary.json").read_text())
    pt_a = sum_a["practical_target_assessment"]
    assert pt_a["target_met"] is False
    assert pt_a["unrounded_evaluation"] is True
    assert pt_a["no_test_claims"] is True
    rep_md_a = (out_dir_a / "REPORT.md").read_text()
    assert "Practical Target Assessment (Unrounded Metrics): **NOT MET**" in rep_md_a
    assert "`vs SEEDRA Orig` @ s42" in rep_md_a
    assert "`vs ConvNeXt Orig` @ s42" in rep_md_a
    assert "`bg11` (/104)" in rep_md_a
    assert len(sum_a["runs"]) == 9

    # Case B: synthetic +16/757 (+2.11 pp) improvement with higher F1 and lower FG -> MET!
    evals_b = dict(evals_by_tag)
    for sd in (42, 43, 44):
        vm_imp = copy.deepcopy(evals_by_tag[(study.arm_tag_ref("seedra"), sd)])
        vm_imp["metrics"]["joint"]["accuracy"] = (
            float(vm_imp["metrics"]["joint"]["accuracy"]) + 0.025
        )
        vm_imp["metrics"]["joint"]["macro_f1_all"] = (
            float(vm_imp["metrics"]["joint"]["macro_f1_all"]) + 0.015
        )
        vm_imp["quality_errors"]["false_good_bad_as_good"] = max(
            0, int(vm_imp["quality_errors"]["false_good_bad_as_good"]) - 1
        )
        evals_b[(study.arm_tag_study("seedra_local_quality"), sd)] = vm_imp

    out_dir_b = tmp_path / "rep_b"
    out_zip_b = tmp_path / "rep_b.zip"
    build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_b,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=out_dir_b,
        out_zip=out_zip_b,
    )
    sum_b = json.loads((out_dir_b / "summary.json").read_text())
    assert sum_b["practical_target_assessment"]["target_met"] is True

    # Case C: unrounded +1.999% (rounds to 2.00% at 2dp, but strictly < 0.02) -> NOT MET!
    evals_c = dict(evals_by_tag)
    for sd in (42, 43, 44):
        vm_edge = copy.deepcopy(evals_by_tag[(study.arm_tag_ref("seedra"), sd)])
        vm_edge["metrics"]["joint"]["accuracy"] = (
            float(vm_edge["metrics"]["joint"]["accuracy"]) + 0.01999
        )
        vm_edge["metrics"]["joint"]["macro_f1_all"] = (
            float(vm_edge["metrics"]["joint"]["macro_f1_all"]) + 0.01
        )
        evals_c[(study.arm_tag_study("seedra_local_quality"), sd)] = vm_edge
    out_dir_c = tmp_path / "rep_c"
    build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_c,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=out_dir_c,
        out_zip=tmp_path / "rep_c.zip",
    )
    sum_c = json.loads((out_dir_c / "summary.json").read_text())
    assert sum_c["practical_target_assessment"]["target_met"] is False
    assert (
        sum_c["practical_target_assessment"]["criteria"]["accuracy_gain_ge_2pp"]["passed"] is False
    )
