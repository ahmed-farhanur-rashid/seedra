"""Focused tests for the unified 8-model 224x224 SEEDRA + matched-baselines campaign."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pytest
import torch

from seedra.data.augment import (
    TRANSFORM_ORDER,
    AugmentPolicy,
    RgbDataset,
    apply_rgb_transforms,
    build_tiled_bg_only_image,
    compute_joint_class_weights,
    deterministic_letterbox_rgb,
    read_native_view_and_fg,
    scale_dilation_px,
)
from seedra.data.offline import record_dir
from seedra.data.split70 import (
    EXPECTED_ANNOTATED as V3_EXPECTED_ANNOTATED,
)
from seedra.data.split70 import (
    EXPECTED_NEAR_PAIRS as V3_EXPECTED_NEAR_PAIRS,
)
from seedra.data.split70 import (
    HOLDOUT_SHA256 as V3_HOLDOUT_SHA256,
)
from seedra.data.split70 import (
    NATIVE_INDEX_SHA256,
    PARENT_FINGERPRINT,
    TARGET_ELIGIBLE,
    TARGET_QUARANTINED,
    load_split70,
    split70_dir,
)
from seedra.data.split70 import (
    SPLIT_VERSION as V3_SPLIT_VERSION,
)
from seedra.data.split70 import (
    TARGET_ADD_VAL as V3_TARGET_ADD_VAL,
)
from seedra.data.split70 import (
    TARGET_TEST as V3_TARGET_TEST,
)
from seedra.data.split70 import (
    TARGET_TRAIN as V3_TARGET_TRAIN,
)
from seedra.data.split70 import (
    TARGET_VAL as V3_TARGET_VAL,
)
from seedra.data.split_burst import (
    EXPECTED_ANNOTATED,
    EXPECTED_NEAR_PAIRS,
    HOLDOUT_SHA256,
    MIN_PER_CLASS_PARTITION,
    PREVIOUS_V4_ARCHIVE,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_GROUPS,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    generate_split_burst,
    load_split_burst,
    split_burst_dir,
)
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS
from seedra.models.revised_seedra import (
    MODEL_KEYS,
    MODEL_SPECS,
    READOUT_REVISION,
    RESIDUAL_GATE_INIT,
    RgbModel,
    _to_spatial_cam_pair,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
)
from seedra.schema import ATTRS, file_hash, fingerprint, joint_id, vocabulary
from seedra.training.campaign import (
    CAMPAIGN_ID,
    DEFAULT_BACKBONE_LR,
    DEFAULT_CAM_EPOCHS,
    DEFAULT_EPOCHS,
    DEFAULT_HEAD_LR,
    DEFAULT_PATIENCE,
    DEFAULT_SIZE,
    VAL_METRICS_SCHEMA,
    VIEW_CAM_BASE,
    TrainingPolicy,
    _group_bootstrap,
    build_report_and_zip,
    compute_bad_usta_recall,
    compute_quality_errors,
    cosine_cam_decay,
    evaluate_model_val,
    make_cosine_lr_scheduler,
    preflight,
    run_bg_swap_diagnostic,
    run_photometric_diagnostic,
    run_queue,
    train_model,
    verify_review_zip,
    view_cam_lambda,
)
from seedra.training.dashboard import TrainingDashboard
from seedra.training.plots import JOINT_SHORT_LABELS, joint_class_labels

ROOT = Path(__file__).resolve().parents[1]
HAS_REAL_DATA = (ROOT / "data/splits/classification_v4_burst_70_15_15/split.json").is_file()
HAS_V3_DATA = (ROOT / "data/splits/classification_v3_70_15_15/split.json").is_file()


def _stratified_subset(
    rows: list[dict[str, object]], mapping: dict[str, str], part: str, per_cls: int
) -> list[dict[str, object]]:
    by_c: dict[int, list[dict[str, object]]] = {c: [] for c in range(8)}
    for r in sorted(rows, key=lambda x: str(x["sample_id"])):
        if mapping.get(r["sample_id"]) != part:
            continue
        cid = joint_id([r[a] for a in ATTRS], ATTRS)
        if len(by_c[cid]) < per_cls:
            by_c[cid].append(r)
    return [r for c in range(8) for r in by_c[c]]


def test_final_8model_lineup_order_and_7_encoders():
    """Verify exact 8-model ordering, 7 distinct encoders, and 224px support across all models."""
    expected = (
        "seedra",
        "convnext_tiny",
        "densenet201",
        "resnet50",
        "tf_efficientnetv2_s",
        "deit_small_patch16_224",
        "swin_tiny_patch4_window7_224",
        "maxvit_tiny_tf_224",
    )
    assert MODEL_KEYS == expected
    assert len(MODEL_SPECS) == 8
    distinct_encoders = {m.encoder_key for m in MODEL_SPECS}
    assert len(distinct_encoders) == 7
    assert get_model_spec("seedra").encoder_key == "convnext_tiny"
    assert get_model_spec("convnext_tiny").encoder_key == "convnext_tiny"
    assert CAMPAIGN_ID == "seedra_224_burst_70_15_15_v2"
    assert DEFAULT_SIZE == 224
    assert DEFAULT_EPOCHS == 50
    assert DEFAULT_PATIENCE == 12
    assert DEFAULT_CAM_EPOCHS == 30
    assert DEFAULT_BACKBONE_LR == pytest.approx(2.5e-5)
    assert DEFAULT_HEAD_LR == pytest.approx(5e-4)
    assert scale_dilation_px(224, 4) == 2
    for spec in MODEL_SPECS:
        assert 224 in ALL_ENCODERS[spec.encoder_key].sizes
        cfg = build_model_config(ROOT, spec, pretrained=False, device="cpu", precision="fp32")
        assert cfg.training.epochs == 50
        assert cfg.training.patience == 12
        assert cfg.training.backbone_lr == pytest.approx(2.5e-5)
        assert cfg.training.lr == pytest.approx(5e-4)
        assert cfg.training.weight_decay == pytest.approx(0.03)
        assert cfg.training.warmup == pytest.approx(0.075)
        assert cfg.training.batch == 4 and cfg.training.accumulation == 8


@pytest.mark.skipif(not HAS_V3_DATA, reason="historical v3 split not present")
def test_historical_split70_remains_intact():
    _, mapping, _, dev_waves, index, _, split_fp, audit = load_split70(ROOT)
    assert audit["samples"] == {
        "train": V3_TARGET_TRAIN,
        "val": V3_TARGET_VAL,
        "test": V3_TARGET_TEST,
    }
    assert audit["eligible_total"] == TARGET_ELIGIBLE
    assert audit["quarantined_excluded"] == TARGET_QUARANTINED
    assert audit["cross_partition_groups"] == 0
    assert audit["eligible_near_pairs"] == V3_EXPECTED_NEAR_PAIRS
    assert audit["annotated_total"] == V3_EXPECTED_ANNOTATED
    assert audit["annotated_partitions"] == {"train": 240, "val": 24}
    assert audit["moved_count"] == V3_TARGET_ADD_VAL
    assert fingerprint(index) == NATIVE_INDEX_SHA256

    sdoc = json.loads((split70_dir(ROOT) / "split.json").read_text())
    assert sdoc["version"] == V3_SPLIT_VERSION
    assert sdoc["parent_fingerprint"] == PARENT_FINGERPRINT
    assert sdoc["holdout_sha256"] == V3_HOLDOUT_SHA256
    assert sdoc["fingerprint"] == split_fp

    # Parent classification_v2 must remain completely intact and unchanged.
    pdoc = json.loads((ROOT / "data/splits/classification_v2/split.json").read_text())
    assert pdoc["fingerprint"] == PARENT_FINGERPRINT
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    assert fingerprint(test_ids) == V3_HOLDOUT_SHA256
    assert not (set(dev_waves) & set(test_ids))


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped 70/15/15 split not present")
def test_split_burst_v4_integrity_leakage_and_routing_guard():
    rows, mapping, groups, dev_waves, index, _, split_fp, audit = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    assert audit["samples"] == {"train": 3535, "val": 757, "test": 758}
    assert audit["samples"] == {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": TARGET_TEST}
    assert audit["eligible_total"] == TARGET_ELIGIBLE
    assert audit["quarantined_excluded"] == TARGET_QUARANTINED
    assert audit["total_burst_supergroups"] == TARGET_GROUPS
    assert audit["cross_partition_groups"] == 0
    assert audit["cross_partition_byte_dups"] == 0
    assert audit["cross_partition_pixel_dups"] == 0
    assert audit["cross_partition_dct_phash_d0"] == 0
    assert audit["cross_partition_dct_phash_le4"]["same_class_same_day"] == 0
    assert audit["adjacent_same_class_frame_edges_crossing"]["same_calendar_day"] == 0
    assert audit["adjacent_same_class_frame_edges_crossing"]["all_days"] == 1
    assert audit["val_leakage_audit"]["same_day_train_adj1_frames"] == 0
    assert audit["val_leakage_audit"]["all_day_train_adj1_frames"] == 1
    assert audit["test_leakage_audit"]["same_day_train_adj1_frames"] == 0
    assert audit["test_leakage_audit"]["all_day_train_adj1_frames"] == 0
    assert audit["single_group_classes"]["val"] == []
    assert audit["distinct_groups"]["val"] == 32
    assert audit["eligible_near_pairs"] == EXPECTED_NEAR_PAIRS
    assert audit["annotated_total"] == EXPECTED_ANNOTATED
    assert fingerprint(index) == NATIVE_INDEX_SHA256

    # Every class has >= 15 images in every partition and >= 50% in train.
    by_p = audit["partition_counts_by_class"]
    for c in range(8):
        tot_c = by_p["train"][c] + by_p["val"][c] + by_p["test"][c]
        assert by_p["train"][c] >= max(MIN_PER_CLASS_PARTITION, math.ceil(0.5 * tot_c))
        assert by_p["val"][c] >= MIN_PER_CLASS_PARTITION
        assert by_p["test"][c] >= MIN_PER_CLASS_PARTITION

    # Archived prior v4 split remains preserved intact.
    arch_p = ROOT / PREVIOUS_V4_ARCHIVE["archived_path"] / "split.json"
    assert arch_p.is_file()
    assert json.loads(arch_p.read_text())["fingerprint"] == PREVIOUS_V4_ARCHIVE["fingerprint"]

    sdoc = json.loads((split_burst_dir(ROOT) / "split.json").read_text())
    assert sdoc["version"] == SPLIT_VERSION
    assert sdoc["parent_fingerprint"] == PARENT_FINGERPRINT
    assert sdoc["holdout_sha256"] == HOLDOUT_SHA256
    assert sdoc["fingerprint"] == split_fp

    # Deterministic MILP allocation check across two independent calls.
    gen1 = generate_split_burst(ROOT)
    gen2 = generate_split_burst(ROOT)
    assert gen1 == gen2 and gen1["fingerprint"] == SPLIT_FINGERPRINT

    # Test IDs never appear in dev_waves and differ from legacy v2/v3 holdout.
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    assert fingerprint(test_ids) == HOLDOUT_SHA256
    assert HOLDOUT_SHA256 != V3_HOLDOUT_SHA256
    assert not (set(dev_waves) & set(test_ids))

    # Routing guard: val/test rows MUST NOT route into training dataset.
    train_ids = {sid for sid, p in mapping.items() if p == "train"}
    val_ids = sorted(sid for sid, p in mapping.items() if p == "val")
    assert not (set(val_ids) & train_ids)
    assert len({groups[sid] for sid in val_ids}) == 32
    row_by_id = {str(r["sample_id"]): r for r in rows}
    leaked_row = [row_by_id[val_ids[0]]]
    cfg = build_model_config(
        ROOT, get_model_spec("seedra"), pretrained=False, device="cpu", precision="fp32"
    )
    with pytest.raises(ValueError, match="partition routing violation"):
        RgbDataset(ROOT, cfg, leaked_row, "train", index=index, allowed_ids=train_ids)

    # Recomputed class weights on the 3,535 training rows have exact unit sample mean.
    train_rows = [row_by_id[sid] for sid in sorted(train_ids)]
    w = compute_joint_class_weights(train_rows, ATTRS)
    counts = torch.bincount(
        torch.tensor([joint_id([r[a] for a in ATTRS], ATTRS) for r in train_rows]), minlength=8
    ).float()
    assert float((counts * w).sum() / counts.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped 70/15/15 split not present")
def test_split_burst_pin_enforcement_rejects_tampered_train_val(tmp_path, monkeypatch):
    """Negative regression test: tampered train/val assignment with unchanged test IDs, unchanged
    counts, and a recomputed locally-valid fingerprint MUST be rejected by load_split_burst."""
    import seedra.data.split_burst as sb_mod

    orig_doc = json.loads((split_burst_dir(ROOT) / "split.json").read_text())
    tampered = json.loads(json.dumps(orig_doc))
    tampered.pop("fingerprint")
    mapping = tampered["mapping"]
    groups = tampered["groups"]

    # Find two 1-image groups (one in train, one in val) and swap them to keep counts, test IDs,
    # and group indivisibility completely unchanged!
    g_members: dict[str, list[str]] = {}
    for sid, gid in groups.items():
        g_members.setdefault(gid, []).append(sid)
    tr_single = next(
        sids[0] for sids in g_members.values() if len(sids) == 1 and mapping[sids[0]] == "train"
    )
    va_single = next(
        sids[0] for sids in g_members.values() if len(sids) == 1 and mapping[sids[0]] == "val"
    )
    mapping[tr_single], mapping[va_single] = "val", "train"
    tampered["fingerprint"] = fingerprint(tampered)
    assert tampered["fingerprint"] != SPLIT_FINGERPRINT
    assert tampered["holdout_sha256"] == HOLDOUT_SHA256

    fake_dir = tmp_path / SPLIT_VERSION
    fake_dir.mkdir()
    (fake_dir / "split.json").write_text(json.dumps(tampered))
    monkeypatch.setattr(sb_mod, "split_burst_dir", lambda _root: fake_dir)

    with pytest.raises(ValueError, match="pinned SPLIT_FINGERPRINT mismatch"):
        load_split_burst(ROOT)


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped 70/15/15 split not present")
def test_class_stratified_whole_group_bootstrap_properties():
    """Verify class-stratified whole-group bootstrap on live 32 val groups & single-group cohort:
    perfect predictions -> [1, 1], paired identical -> [0, 0], preserved class support, warnings."""
    rows, mapping, groups, _, _, _, _, _ = load_split_burst(ROOT)
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_ids = sorted(sid for sid, p in mapping.items() if p == "val")
    y_val = np.array([int(row_by_id[s]["joint"]) for s in val_ids], dtype=int)
    g_val = [groups[s] for s in val_ids]

    # 1. Perfect predictions must yield exact 1.0 macro-F1 with [1.0, 1.0] CI and 0 absent classes.
    perf = _group_bootstrap(y_val, y_val.copy(), g_val, reps=500, seed=42)
    assert perf["method"] == "class_stratified_whole_group_bootstrap"
    assert perf["resampling_groups"] == 32
    assert perf["single_group_classes"] == []
    assert perf["absent_class_replicates"] == 0
    assert perf["accuracy"] == pytest.approx(1.0)
    assert perf["macro_f1"] == pytest.approx(1.0)
    assert perf["accuracy_ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert perf["macro_f1_ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert "conditional on the sampled whole capture-burst groups" in str(
        perf["conditional_scope_note"]
    )

    # 2. Paired identical imperfect predictions must yield exact 0.0 deltas and [0.0, 0.0] CIs.
    rng = np.random.default_rng(7)
    imperfect = y_val.copy()
    flip_idx = rng.choice(len(imperfect), size=80, replace=False)
    imperfect[flip_idx] = (imperfect[flip_idx] + 1) % 8
    nll_v = rng.uniform(0.05, 1.5, size=len(y_val))
    br_v = rng.uniform(0.01, 0.8, size=len(y_val))
    paired_id = _group_bootstrap(
        y_val,
        imperfect,
        g_val,
        preds_right=imperfect.copy(),
        nll_pair=(nll_v, nll_v.copy()),
        brier_pair=(br_v, br_v.copy()),
        reps=500,
        seed=42,
    )
    assert paired_id["absent_class_replicates"] == 0
    assert paired_id["accuracy_delta"] == pytest.approx(0.0)
    assert paired_id["macro_f1_delta"] == pytest.approx(0.0)
    assert paired_id["accuracy_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert paired_id["macro_f1_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert paired_id["nll_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert paired_id["brier_ci95"] == [pytest.approx(0.0), pytest.approx(0.0)]

    # 3. Synthetic cohort with a 1-group class (class 1) still preserves support & emits warning.
    syn_y = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=int)
    syn_g = ["g0a", "g0a", "g0b", "g0b", "g1_only", "g1_only", "g2a", "g2a", "g2b", "g2b"]
    syn_perf = _group_bootstrap(syn_y, syn_y.copy(), syn_g, reps=400, seed=42)
    assert syn_perf["absent_class_replicates"] == 0
    assert syn_perf["macro_f1"] == pytest.approx(1.0)
    assert syn_perf["macro_f1_ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert syn_perf["single_group_classes"] == [1]
    assert "cannot estimate between-group variation" in str(syn_perf["single_group_warning"])


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_crop_first_sampler_all_8_models_four_branches_toggles_and_live_fallbacks(
    tmp_path, monkeypatch
):
    """Verify identical crop-first pre-norm draws across all 8 models, all 4 branches
    (protected/eligible x cropped/segmented), individual toggles, and invalid-localization fallback."""
    rows, mapping, _, _, index, _, _, _ = load_split_burst(ROOT)
    train_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "train"),
        key=lambda r: str(r["sample_id"]),
    )
    val_rows = sorted(
        (r for r in rows if mapping.get(r["sample_id"]) == "val"),
        key=lambda r: str(r["sample_id"]),
    )
    sample_rows = _stratified_subset(rows, mapping, "train", 1)[:4]
    pol = AugmentPolicy()

    # 1. All 8 models receive pixel-for-pixel identical pre-normalization 224px RGB draws.
    ref_draws = {}
    for spec in MODEL_SPECS:
        cfg = build_model_config(ROOT, spec, pretrained=False, device="cpu", precision="fp32")
        for ep in (1, 2):
            for row in sample_rows:
                sid = str(row["sample_id"])
                out = apply_rgb_transforms(
                    ROOT, cfg, row, index, policy=pol, epoch=ep, return_rgb_u8=True
                )
                assert out["rgb_u8"].shape == (224, 224, 3)
                assert out["requested_view"] in ("cropped", "segmented")
                key = (ep, sid)
                if key not in ref_draws:
                    ref_draws[key] = out
                else:
                    ref = ref_draws[key]
                    assert np.array_equal(out["rgb_u8"], ref["rgb_u8"]), f"pixel diff on {spec.key}"
                    assert out["actual_view"] == ref["actual_view"]
                    assert out["protected_intact"] == ref["protected_intact"]
                    assert torch.equal(out["gate_sampled"], ref["gate_sampled"])
                    assert torch.equal(out["gate_effective"], ref["gate_effective"])
                    assert out["tx_params"] == ref["tx_params"]

    # Encoder normalization check: tf_efficientnetv2_s uses 0.5/0.5; others use ImageNet.
    assert ALL_ENCODERS["tf_efficientnetv2_s"].mean == (0.5, 0.5, 0.5)
    assert ALL_ENCODERS["convnext_tiny"].mean == (0.485, 0.456, 0.406)
    assert ALL_ENCODERS["densenet201"].mean == (0.485, 0.456, 0.406)

    # 2. Natural emergence of all 4 representation/protection branches & intact-pixel fidelity.
    cfg_s = build_model_config(
        ROOT, get_model_spec("seedra"), pretrained=False, device="cpu", precision="fp32"
    )
    branches_seen: set[str] = set()
    for row in train_rows[:40]:
        out = apply_rgb_transforms(ROOT, cfg_s, row, index, policy=pol, epoch=1, return_rgb_u8=True)
        prefix = "protected" if out["protected_intact"] else "eligible"
        branches_seen.add(f"{prefix}_{out['actual_view']}")
        if out["protected_intact"]:
            assert not bool(out["gate_effective"].any())
            assert out["actual_view"] in ("cropped", "segmented")
            raw_im, _, _ = read_native_view_and_fg(
                ROOT, "native_union_v1", row, index, str(out["actual_view"])
            )
            det_u8, _ = deterministic_letterbox_rgb(raw_im, 224, "bicubic")
            assert np.array_equal(out["rgb_u8"], det_u8)
    assert branches_seen >= {
        "protected_cropped",
        "eligible_cropped",
        "protected_segmented",
        "eligible_segmented",
    }

    # 3. Every individual augmentation toggle cleanly disables ONLY its gate.
    row0 = sample_rows[0]
    for idx_g, gname in enumerate(TRANSFORM_ORDER):
        off_pol = AugmentPolicy(**{gname: False})
        forced = dict.fromkeys(TRANSFORM_ORDER, True)
        res = apply_rgb_transforms(
            ROOT,
            cfg_s,
            row0,
            index,
            policy=off_pol,
            epoch=1,
            force_branch="eligible",
            force_view="cropped",
            force_gates=forced,
        )
        assert bool(res["gate_sampled"][idx_g]) is False
        assert bool(res["gate_effective"][idx_g]) is False
        for j_g in range(len(TRANSFORM_ORDER)):
            if j_g != idx_g:
                assert bool(res["gate_sampled"][j_g]) is True

    # Disabling mixed_views stays on cropped RGB (never routine uncropped).
    res_nomix = apply_rgb_transforms(
        ROOT,
        cfg_s,
        row0,
        index,
        policy=AugmentPolicy(mixed_views=False),
        epoch=1,
        force_branch="eligible",
    )
    assert res_nomix["requested_view"] == "cropped"
    assert res_nomix["actual_view"] == "cropped"

    # 4. Verify dev fallback counts under v4 (all 3 fallback frames belong to one intact burst)
    #    AND exercise the full invalid-localization fallback code path on a dev sample without
    #    ever reading a test image.
    rdir = record_dir(ROOT, "native_union_v1")
    train_fb_rows = [
        r for r in train_rows if json.loads((rdir / f"{r['sample_id']}.json").read_text())["reason"]
    ]
    val_fb_rows = [
        r for r in val_rows if json.loads((rdir / f"{r['sample_id']}.json").read_text())["reason"]
    ]
    assert len(train_fb_rows) == 0
    assert len(val_fb_rows) == 0

    import seedra.data.augment as aug_mod

    sim_rdir = tmp_path / "records"
    sim_rdir.mkdir()
    ok_sid = str(val_rows[0]["sample_id"])
    sim_fb_sid = str(val_rows[1]["sample_id"])
    (sim_rdir / f"{ok_sid}.json").write_text((rdir / f"{ok_sid}.json").read_text())
    fb_meta = json.loads((rdir / f"{sim_fb_sid}.json").read_text())
    fb_meta["reason"] = "simulated_invalid_localization"
    fb_meta["color_valid"] = [False, False]
    (sim_rdir / f"{sim_fb_sid}.json").write_text(json.dumps(fb_meta))
    sim_index = {**index, "records": {**index["records"], sim_fb_sid: fingerprint(fb_meta)}}
    monkeypatch.setattr(aug_mod, "record_dir", lambda _root, _ver: sim_rdir)

    fb_item = apply_rgb_transforms(
        ROOT, cfg_s, val_rows[1], sim_index, policy=pol, epoch=1, force_view="cropped"
    )
    assert fb_item["requested_view"] == "cropped"
    assert fb_item["actual_view"] == "original"
    assert fb_item["view_fallback"] is True
    assert fb_item["mask_valid"] is False
    assert float(fb_item["support"].sum().item()) == 0.0

    val_ds = RgbDataset(ROOT, cfg_s, [val_rows[0], val_rows[1]], "val", index=sim_index)
    assert val_ds[0]["actual_view"] == "cropped" and val_ds[0]["view_fallback"] is False
    assert val_ds[1]["requested_view"] == "cropped"
    assert val_ds[1]["actual_view"] == "original"
    assert val_ds[1]["view_fallback"] is True
    assert val_ds[1]["eval_mask_valid"] is False
    assert float(val_ds[1]["eval_support"].sum().item()) == 0.0


def test_cam_cls_and_aux_loss_finite_nonzero_grads_all_8_models():
    """Verify live, finite, nonzero CAM-only AND classification/aux gradients across ALL 8 224px models."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prec = "bf16" if device == "cuda" else "fp32"

    g = torch.Generator().manual_seed(123)
    x = torch.randn(2, 3, 224, 224, generator=g, device="cpu").to(device)
    content = torch.ones(2, 1, 224, 224, device=device)
    support = torch.zeros(2, 1, 224, 224, device=device)
    support[:, :, 44:180, 44:180] = 1.0
    mask_valid = torch.tensor([True, True], device=device)
    targets = {a: torch.tensor([0, 1], device=device) for a in ATTRS}

    expected_layouts = {
        "seedra": ("NCHW", [7, 7]),
        "convnext_tiny": ("NCHW", [7, 7]),
        "densenet201": ("NCHW", [7, 7]),
        "resnet50": ("NCHW", [7, 7]),
        "tf_efficientnetv2_s": ("NCHW", [7, 7]),
        "deit_small_patch16_224": ("BNC", [14, 14]),
        "swin_tiny_patch4_window7_224": ("NHWC", [7, 7]),
        "maxvit_tiny_tf_224": ("NCHW", [7, 7]),
    }

    for spec in MODEL_SPECS:
        cfg = build_model_config(
            ROOT,
            spec,
            pretrained=False,
            device=device,
            precision=prec,
            size=224,
        )
        model = RgbModel(cfg, spec, allow_weights=False, restore=False).to(device).train()
        exp_fmt, exp_grid = expected_layouts[spec.key]
        assert model.cam_layout["format"] == exp_fmt
        if spec.key == "deit_small_patch16_224":
            assert model.cam_layout["tap"] == "penultimate_block"
            assert model.cam_layout["num_prefix_tokens"] == 1
            assert model.cam_layout["grid_size"] == (14, 14)

        # 1. CAM-only backward check
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(prec == "bf16")):
            out, aux = model(
                x, content, return_aux=True, use_math_sdpa=spec.needs_math_sdpa_for_cam
            )
        cam_per, elig, tel = gradcam_bg_penalty_per_sample(
            out,
            aux["feats"],
            targets,
            content,
            support,
            mask_valid,
            ATTRS,
            cam_layout=aux["cam_layout"],
            create_graph=True,
            use_math_sdpa=spec.needs_math_sdpa_for_cam,
        )
        assert int(elig.sum().item()) == 2
        assert float(cam_per.mean().item()) > 0.0
        assert tel["grid_hw"] == exp_grid
        assert tel["dilation_px"] == 2

        model.zero_grad(set_to_none=True)
        cam_per.sum().backward()
        nz_cam = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and p.grad.abs().max().item() > 0
        ]
        assert len(nz_cam) > 0, f"no nonzero CAM grads for {spec.key}"
        assert all(
            torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
        ), f"nonfinite CAM grads for {spec.key}"

        # 2. Classification (+ SEEDRA auxiliary mask loss) backward check
        model.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(prec == "bf16")):
            out2, aux2 = model(x, content, return_aux=True)
        cls_loss = sum(
            torch.nn.functional.cross_entropy(out2[a].float(), targets[a]) for a in ATTRS
        ) / len(ATTRS)
        tot_loss = cls_loss
        if spec.mask_loss:
            m_loss, m_stats = mask_supervision_loss(
                aux2["mask_logits"], support, content, mask_valid
            )
            assert m_stats["eligible"] == 2
            tot_loss = tot_loss + 0.1 * m_loss
        tot_loss.backward()
        nz_cls = sum(
            1 for p in model.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
        )
        assert nz_cls > 0
        assert all(
            torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
        )

        del model, out, aux, out2, aux2, cam_per
        if device == "cuda":
            torch.cuda.empty_cache()

    # Degenerate all-zero ViT patch gradient must still raise RuntimeError.
    with pytest.raises(RuntimeError, match="identically zero"):
        _to_spatial_cam_pair(
            torch.randn(1, 1 + 196, 8),
            torch.zeros(1, 1 + 196, 8),
            {"format": "BNC", "num_prefix_tokens": 1, "grid_size": (14, 14)},
        )


def test_seedra_gated_residual_adaptive_photometry_and_param_groups(monkeypatch):
    """Verify SEEDRA Improvements A & B: tensor dims, independent gates, dual-pathway grads,
    exact zero invalid-token masking, post-LN gate suppression, joint probs, params, and AdamW groups."""
    import seedra.models.revised_seedra as rs_mod

    spec_s = get_model_spec("seedra")
    cfg_s = build_model_config(ROOT, spec_s, pretrained=False, device="cpu", precision="fp32")
    model = RgbModel(cfg_s, spec_s, allow_weights=False, restore=False).train()
    ro = model.readout
    assert ro is not None

    # 1. Exact parameter count and lightweight overhead (+29,260 over Campaign 1's 28,894,343).
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params == trainable_params == 28_923_603
    assert total_params - 28_894_343 == 29_260

    # 2. Independent attribute residual gates initialized inside [0.1, 0.2] (~0.15).
    init_gates = ro.effective_residual_gates()
    assert list(init_gates.keys()) == list(ATTRS)
    for a in ATTRS:
        assert 0.10 <= init_gates[a] <= 0.20
        assert init_gates[a] == pytest.approx(RESIDUAL_GATE_INIT, abs=1e-6)
    assert len({id(ro.residual_gate_logits[a]) for a in ATTRS}) == 3

    # 3. Optimizer parameter-group membership across SEEDRA and all 7 baselines.
    opt_s = optimizer_for_rgb_model(model, cfg_s)
    param_to_group: dict[int, dict[str, object]] = {}
    for g in opt_s.param_groups:
        for p in g["params"]:
            param_to_group[id(p)] = g
    for name, p in model.named_parameters():
        grp = param_to_group[id(p)]
        if name.startswith("encoder."):
            assert grp["lr"] == pytest.approx(2.5e-5), name
        else:
            assert grp["lr"] == pytest.approx(5e-4), name
        if p.ndim <= 1 or name.endswith(".bias") or ".grn." in name:
            assert grp["weight_decay"] == 0.0, name
        else:
            assert grp["weight_decay"] == pytest.approx(0.03), name
    # Specifically verify newly added SEEDRA classifiers & gates belong to head group (5e-4).
    for a in ATTRS:
        assert param_to_group[id(ro.base_heads[a].weight)]["lr"] == pytest.approx(5e-4)
        assert param_to_group[id(ro.base_heads[a].weight)]["weight_decay"] == pytest.approx(0.03)
        assert param_to_group[id(ro.base_heads[a].bias)]["lr"] == pytest.approx(5e-4)
        assert param_to_group[id(ro.base_heads[a].bias)]["weight_decay"] == 0.0
        assert param_to_group[id(ro.residual_gate_logits[a])]["lr"] == pytest.approx(5e-4)
        assert param_to_group[id(ro.residual_gate_logits[a])]["weight_decay"] == 0.0
    assert param_to_group[id(ro.photo_gate[0].weight)]["lr"] == pytest.approx(5e-4)
    assert param_to_group[id(ro.photo_gate[2].weight)]["lr"] == pytest.approx(5e-4)

    for bspec in MODEL_SPECS[1:]:
        bcfg = build_model_config(ROOT, bspec, pretrained=False, device="cpu", precision="fp32")
        bm = RgbModel(bcfg, bspec, allow_weights=False, restore=False)
        bopt = optimizer_for_rgb_model(bm, bcfg)
        bmap = {id(p): g for g in bopt.param_groups for p in g["params"]}
        for name, p in bm.named_parameters():
            exp_lr = 2.5e-5 if name.startswith("encoder.") else 5e-4
            assert bmap[id(p)]["lr"] == pytest.approx(exp_lr), f"{bspec.key}:{name}"
        del bm, bopt

    # 4. Forward tensor dimensions, exact residual formula, normalized joint probs, dual-pathway grads.
    gen = torch.Generator().manual_seed(99)
    x = torch.randn(2, 3, 224, 224, generator=gen)
    content = torch.ones(2, 1, 224, 224)
    support_s0 = torch.ones(2, 1, 56, 56)
    targets = {a: torch.tensor([0, 1]) for a in ATTRS}

    logits, aux = model(x, content, return_aux=True, override_support_s0=support_s0)
    assert aux["token_valid"].shape == (2, 10)
    assert aux["photo_valid"].shape == (2,) and bool(aux["photo_valid"].all())
    assert aux["photo_gates"].shape == (2, 3)
    assert (aux["photo_gates"] > 0.0).all() and (aux["photo_gates"] < 1.0).all()
    for a in ATTRS:
        assert aux["base_logits"][a].shape == (2, 2)
        assert aux["correction_logits"][a].shape == (2, 2)
        assert logits[a].shape == (2, 2)
        expected_l = (
            aux["base_logits"][a].float()
            + aux["residual_gates"][a] * aux["correction_logits"][a].float()
        )
        assert torch.allclose(logits[a], expected_l, atol=1e-6)

    pr = probabilities(logits, ATTRS)
    assert pr["joint"].shape == (2, 8)
    assert torch.allclose(pr["joint"].sum(dim=-1), torch.ones(2), atol=1e-6)
    assert bool((pr["joint"] >= 0.0).all() and torch.isfinite(pr["joint"]).all())

    loss = sum(torch.nn.functional.cross_entropy(logits[a], targets[a]) for a in ATTRS) / 3.0
    model.zero_grad(set_to_none=True)
    loss.backward()
    for a in ATTRS:
        assert ro.base_heads[a].weight.grad.abs().max().item() > 0.0
        assert ro.heads[a][0].weight.grad.abs().max().item() > 0.0
        assert ro.residual_gate_logits[a].grad.abs().max().item() > 0.0
    assert ro.photo_gate[0].weight.grad.abs().max().item() > 0.0
    assert ro.photo_gate[2].weight.grad.abs().max().item() > 0.0
    assert ro.color_abs[0].weight.grad.abs().max().item() > 0.0
    assert ro.attn.in_proj_weight.grad.abs().max().item() > 0.0
    assert all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )

    # 5. Invalid photometric token contributes EXACT ZERO (bit-identical under arbitrary garbage!).
    model.eval()
    garbage_val = [1000.0]

    def _fake_rgb_stats(rgb_01, support_w, *, eps_mass=1e-4):
        stats = torch.full((rgb_01.shape[0], 8), garbage_val[0], device=rgb_01.device)
        stats[1] = 0.25  # sample 1 stays valid and fixed
        valid = torch.tensor([False, True], device=rgb_01.device)
        return stats, valid

    monkeypatch.setattr(rs_mod, "rgb_to_lab_hsv_stats", _fake_rgb_stats)
    with torch.no_grad():
        l_g1, a_g1 = model(x, content, return_aux=True, override_support_s0=support_s0)
        garbage_val[0] = -500.0
        l_g2, a_g2 = model(x, content, return_aux=True, override_support_s0=support_s0)
    assert bool(a_g1["photo_valid"][0]) is False and bool(a_g1["photo_valid"][1]) is True
    assert torch.equal(a_g1["photo_gates"][0], torch.zeros(3))
    assert torch.equal(a_g2["photo_gates"][0], torch.zeros(3))
    for a in ATTRS:
        assert torch.equal(l_g1[a][0], l_g2[a][0]), f"invalid photo leaked into {a} logits"
        assert torch.equal(a_g1["correction_logits"][a][0], a_g2["correction_logits"][a][0])

    # 6. Photometric gate suppression actually changes evidence contribution (no LayerNorm cancellation)
    #    and operates independently per attribute!
    monkeypatch.undo()
    with torch.no_grad():
        orig_bias = ro.photo_gate[2].bias.clone()
        ro.photo_gate[2].bias.fill_(-30.0)
        l_off, a_off = model(x, content, return_aux=True, override_support_s0=support_s0)
        ro.photo_gate[2].bias.fill_(30.0)
        l_on, a_on = model(x, content, return_aux=True, override_support_s0=support_s0)
        ro.photo_gate[2].bias.copy_(torch.tensor([30.0, 30.0, -30.0]))
        l_qoff, _a_qoff = model(x, content, return_aux=True, override_support_s0=support_s0)
        ro.photo_gate[2].bias.copy_(orig_bias)

    assert float(a_off["photo_gates"].max().item()) < 1e-6
    assert float(a_on["photo_gates"].min().item()) > 1.0 - 1e-6
    for a in ATTRS:
        diff = float((a_on["correction_logits"][a] - a_off["correction_logits"][a]).abs().max())
        assert diff > 1e-3, f"photometric gate suppression had no effect on {a}"
    # Suppressing only `quality` leaves `license_status` and `crop_type` bit-identical while changing `quality`.
    assert torch.equal(l_qoff["license_status"], l_on["license_status"])
    assert torch.equal(l_qoff["crop_type"], l_on["crop_type"])
    assert torch.allclose(l_qoff["quality"], l_off["quality"], atol=1e-6)
    assert float((l_qoff["quality"] - l_on["quality"]).abs().max().item()) > 1e-4


def test_weight_pin_guard_and_cosine_cam_schedule():
    spec = get_model_spec("densenet201")
    cfg = build_model_config(ROOT, spec, pretrained=True, device="cpu", precision="fp32")
    bad_dump = cfg.model_dump()
    bad_dump["model"]["weights_sha256"] = "0" * 64
    bad_cfg = cfg.model_validate(bad_dump)
    with pytest.raises(ValueError, match="pin mismatch"):
        RgbModel(bad_cfg, spec, allow_weights=True, restore=False, root=ROOT)

    wrong_cfg = build_model_config(
        ROOT, get_model_spec("resnet50"), pretrained=False, device="cpu", precision="fp32"
    )
    with pytest.raises(ValueError, match="spec encoder"):
        RgbModel(wrong_cfg, spec, allow_weights=False, restore=False)

    assert DEFAULT_EPOCHS == 50
    assert DEFAULT_PATIENCE == 12
    assert DEFAULT_CAM_EPOCHS == 30
    assert DEFAULT_BACKBONE_LR == pytest.approx(2.5e-5)
    assert DEFAULT_HEAD_LR == pytest.approx(5e-4)
    assert VIEW_CAM_BASE == {"original": 0.05, "cropped": 0.025, "segmented": 0.0}

    mid_decay = 0.5 * (1.0 + math.cos(math.pi * (15 - 1) / (30 - 1)))
    assert cosine_cam_decay(1, 30) == pytest.approx(1.0)
    assert cosine_cam_decay(15, 30) == pytest.approx(mid_decay, rel=1e-12)
    # Exact 0.0 at epoch 30 and MUST remain exact 0.0 through epoch 50 (no cosine rebound!).
    for ep in (30, 31, 35, 40, 50):
        assert cosine_cam_decay(ep, 30) == 0.0
        assert view_cam_lambda(ep, "original", 30) == 0.0
        assert view_cam_lambda(ep, "cropped", 30) == 0.0
        assert view_cam_lambda(ep, "segmented", 30) == 0.0
    assert view_cam_lambda(1, "original", 30) == pytest.approx(0.05)
    assert view_cam_lambda(1, "cropped", 30) == pytest.approx(0.025)
    assert view_cam_lambda(1, "segmented", 30) == pytest.approx(0.0)


def test_live_5550_step_lr_scheduler_trace_and_resume():
    """Verify exact live 5,550-step (50 epochs x 111 steps/ep, warm=416) LR trace and ep-25 resume."""
    spec = get_model_spec("convnext_tiny")
    cfg = build_model_config(
        ROOT,
        spec,
        size=224,
        view="cropped",
        epochs=50,
        patience=12,
        pretrained=False,
        device="cpu",
        precision="fp32",
    )
    assert cfg.training.backbone_lr == pytest.approx(2.5e-5)
    assert cfg.training.lr == pytest.approx(5e-4)

    def _build():
        p_bb = torch.nn.Parameter(torch.zeros(1))
        p_hd = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([{"params": [p_bb], "lr": 2.5e-5}, {"params": [p_hd], "lr": 5e-4}])
        sched, total_steps, warm = make_cosine_lr_scheduler(opt, cfg, steps_per_epoch=111)
        assert total_steps == 5550
        assert warm == 416
        return opt, sched

    opt, sched = _build()
    full_trace: dict[int, tuple[int, float, int, float]] = {}
    saved_ep25 = None
    for ep in range(1, 51):
        s0, f0 = sched.last_epoch, opt.param_groups[0]["lr"] / 2.5e-5
        for _ in range(111):
            opt.step()
            sched.step()
        s1, f1 = sched.last_epoch, opt.param_groups[0]["lr"] / 2.5e-5
        full_trace[ep] = (s0, f0, s1, f1)
        if ep == 25:
            saved_ep25 = (opt.state_dict(), sched.state_dict())

    assert full_trace[1][0] == 0 and full_trace[1][1] == pytest.approx(1 / 416, abs=1e-12)
    assert full_trace[1][2] == 111 and full_trace[1][3] == pytest.approx(112 / 416, abs=1e-12)
    assert full_trace[30][2] == 3330 and full_trace[30][3] > 0.35  # LR still active past CAM ep 30!
    assert full_trace[50][2] == 5550 and full_trace[50][3] == pytest.approx(0.0, abs=1e-12)

    opt_r, sched_r = _build()
    opt_r.load_state_dict(saved_ep25[0])
    sched_r.load_state_dict(saved_ep25[1])
    for ep in range(26, 51):
        s0, f0 = sched_r.last_epoch, opt_r.param_groups[0]["lr"] / 2.5e-5
        for _ in range(111):
            opt_r.step()
            sched_r.step()
        s1, f1 = sched_r.last_epoch, opt_r.param_groups[0]["lr"] / 2.5e-5
        assert (s0, s1) == (full_trace[ep][0], full_trace[ep][2])
        assert f0 == pytest.approx(full_trace[ep][1], abs=1e-15)
        assert f1 == pytest.approx(full_trace[ep][3], abs=1e-15)


@pytest.mark.skipif(not HAS_REAL_DATA, reason="burst-grouped v4 split not present")
def test_patience12_resume_skip_eval_non_overwrite_hf_export_and_sanitized_zip(
    tmp_path, monkeypatch
):
    """End-to-end 224px Campaign 2 verification: patience=12 across resume, skip completed,
    Campaign 1 / 512px / doubled-CAM incompatibility rejection, gate telemetry, HF export,
    byte-identical evaluate_only, reliability diagram, bad Usta recall, Seed-Shaped Occl. +
    Tiled BG-Only, dashboard render, and clean ZIP."""
    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(ROOT)
    sub_train = _stratified_subset(rows, mapping, "train", 3)
    sub_val = _stratified_subset(rows, mapping, "val", 1)
    sub_rows = sub_train + sub_val
    sub_map = {
        **{str(r["sample_id"]): "train" for r in sub_train},
        **{str(r["sample_id"]): "val" for r in sub_val},
    }
    test_ids = {sid for sid, p in mapping.items() if p == "test"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prec = "bf16" if device == "cuda" else "fp32"
    m_base = tmp_path / "models"
    r_base = tmp_path / "results"
    pol = TrainingPolicy(epochs=25, patience=12, size=224, workers=0, seed=42)

    import seedra.training.campaign as camp

    real_run_epoch = camp._run_epoch

    def _plateau_run_epoch(model, batches, cfg, model_spec, policy, *, epoch, **kwargs):
        if kwargs.get("phase_label") == "train":
            if epoch <= 2 or epoch == 7:
                return real_run_epoch(
                    model, batches, cfg, model_spec, policy, epoch=epoch, **kwargs
                )
            return {
                "loss": 0.5,
                "cls_loss": 0.4,
                "mask_loss": 0.05,
                "cam_loss": 0.05,
                "nll": 1.2,
                "accuracy": 0.75,
                "macro_f1": 0.70,
                "attributes_from_joint": {},
                "samples": 4,
                "batches": 1,
                "optimizer_steps": 1,
                "seconds": 0.05,
                "samples_per_second": 80.0,
                "peak_cuda_bytes": None,
                "fallback_count": 0,
                "view_fallback_count": 0,
                "mask_metrics": {
                    "eligible": 0,
                    "mean_iou": None,
                    "mean_coverage": None,
                    "by_view": {},
                },
                "cam_telemetry": {
                    "active": True,
                    "decay": 0.5,
                    "eligible": 4,
                    "excluded": 0,
                    "tiny_mass_count": 0,
                    "signed_bg_frac": 0.1,
                    "pos_bg_frac": 0.05,
                    "content_mass": 1.0,
                    "bg_mass": 0.1,
                },
                "seedra_gates": {
                    "residual_gates": {
                        "license_status": 0.16,
                        "crop_type": 0.15,
                        "quality": 0.18,
                    },
                    "photo_valid_count": 4,
                    "photo_invalid_count": 0,
                    "photo_gate_mean": {
                        "license_status": 0.55,
                        "crop_type": 0.52,
                        "quality": 0.48,
                    },
                    "photo_gate_std": {
                        "license_status": 0.05,
                        "crop_type": 0.04,
                        "quality": 0.06,
                    },
                },
            }
        f1_val = 0.25 if epoch == 1 else 0.50
        return {
            "loss": 0.6,
            "cls_loss": 0.6,
            "mask_loss": 0.0,
            "cam_loss": 0.0,
            "nll": 1.8,
            "accuracy": f1_val,
            "macro_f1": f1_val,
            "attributes_from_joint": {},
            "samples": 8,
            "batches": 1,
            "optimizer_steps": 0,
            "seconds": 0.1,
            "samples_per_second": 80.0,
            "peak_cuda_bytes": None,
            "fallback_count": 0,
            "view_fallback_count": 0,
            "mask_metrics": {"eligible": 0, "mean_iou": None, "mean_coverage": None, "by_view": {}},
            "cam_telemetry": {
                "active": False,
                "decay": 0.0,
                "eligible": 0,
                "excluded": 0,
                "tiny_mass_count": 0,
                "signed_bg_frac": 0.0,
                "pos_bg_frac": 0.0,
                "content_mass": 0.0,
                "bg_mass": 0.0,
            },
            "seedra_gates": {
                "residual_gates": {
                    "license_status": 0.16,
                    "crop_type": 0.15,
                    "quality": 0.18,
                },
                "photo_valid_count": 8,
                "photo_invalid_count": 0,
                "photo_gate_mean": {
                    "license_status": 0.54,
                    "crop_type": 0.51,
                    "quality": 0.47,
                },
                "photo_gate_std": {
                    "license_status": 0.04,
                    "crop_type": 0.03,
                    "quality": 0.05,
                },
            },
        }

    spec_s = get_model_spec("seedra")
    cfg_s = build_model_config(
        ROOT,
        spec_s,
        batch=4,
        accumulation=1,
        epochs=25,
        patience=12,
        size=224,
        seed=42,
        workers=0,
        device=device,
        precision=prec,
        pretrained=False,
    )
    # Verify Rich TrainingDashboard renders cleanly at 224px without errors.
    dash = TrainingDashboard(cfg_s, "seedra-test", root=ROOT, model_spec=spec_s, console=None)
    dash.set_components(0.4, 0.05, 0.02, 0.47)
    assert dash.render(width=100) is not None
    dash.close()

    monkeypatch.setattr(camp, "_run_epoch", _plateau_run_epoch)

    r_pause = train_model(
        ROOT,
        spec_s,
        policy=pol,
        cfg=cfg_s,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        stop_after=6,
        max_batches=1,
        models_base=m_base,
        results_base=r_base,
        progress_factory=None,
    )
    assert (
        r_pause["status"] == "interrupted" and r_pause["epoch"] == 6 and r_pause["best_epoch"] == 2
    )

    # Campaign 1, historical 512px, or doubled-CAM metadata MUST be refused on resume!
    meta_p = r_base / "seedra/metadata.json"
    orig_meta_text = meta_p.read_text()
    for mutated in (
        {"size": 512},
        {"view_cam_base": {"original": 0.10, "cropped": 0.05, "segmented": 0.0}},
        {"campaign": "seedra_224_burst_70_15_15_v1"},
        {"backbone_lr": 5e-5},
        {"readout_revision": None},
    ):
        d_m = json.loads(orig_meta_text)
        if "size" in mutated:
            d_m["identity"]["config"]["data"]["size"] = 512
        elif "view_cam_base" in mutated:
            d_m["identity"]["view_cam_base"] = mutated["view_cam_base"]
        elif "campaign" in mutated:
            d_m["identity"]["campaign"] = mutated["campaign"]
        elif "backbone_lr" in mutated:
            d_m["identity"]["config"]["training"]["backbone_lr"] = mutated["backbone_lr"]
        else:
            d_m["identity"]["readout_revision"] = None
        meta_p.write_text(json.dumps(d_m))
        with pytest.raises(ValueError, match="incompatible resume"):
            train_model(
                ROOT,
                spec_s,
                policy=pol,
                cfg=cfg_s,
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
                require_resume=True,
            )
    meta_p.write_text(orig_meta_text)

    # Resume -> exact patience=12 stop at epoch 14 (best=2 + 12).
    r_done = train_model(
        ROOT,
        spec_s,
        policy=pol,
        cfg=cfg_s,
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
        require_resume=True,
    )
    assert r_done["status"] == "completed" and r_done["epochs_completed"] == 14
    assert r_done["stopped_by_patience"] is True

    # Completed run skips cleanly.
    r_skip = train_model(
        ROOT,
        spec_s,
        policy=pol,
        cfg=cfg_s,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        models_base=m_base,
        results_base=r_base,
        progress_factory=None,
    )
    assert r_skip["status"] == "already completed"

    # Train 1-epoch matched ConvNeXt-Tiny baseline.
    monkeypatch.setattr(camp, "_run_epoch", real_run_epoch)
    spec_b = get_model_spec("convnext_tiny")
    pol_b = TrainingPolicy(epochs=1, patience=12, size=224, workers=0, seed=42)
    cfg_b = build_model_config(
        ROOT,
        spec_b,
        batch=4,
        accumulation=1,
        epochs=1,
        patience=12,
        size=224,
        seed=42,
        workers=0,
        device=device,
        precision=prec,
        pretrained=False,
    )
    r_b = train_model(
        ROOT,
        spec_b,
        policy=pol_b,
        cfg=cfg_b,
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
    )
    assert r_b["status"] == "completed"

    # Standalone HF RGB predictor with repo reads blocked.
    hf_dir = m_base / "seedra"
    assert (hf_dir / "model.safetensors").is_file()
    assert (hf_dir / "config.json").is_file()
    assert (hf_dir / "README.md").is_file()
    sample_img, _, _ = read_native_view_and_fg(
        ROOT, "native_union_v1", sub_val[0], index, "cropped"
    )
    pred = load_rgb_predictor(hf_dir, device="cpu")
    orig_open = Path.open

    def _forbid_repo_reads(self, *args, **kwargs):
        s = str(self)
        if "data/" in s or "outputs/" in s:
            raise AssertionError(f"standalone RGB predictor attempted forbidden read: {s}")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _forbid_repo_reads)
    p_out = pred(sample_img)
    monkeypatch.setattr(Path, "open", orig_open)
    assert p_out["model_key"] == "seedra"
    assert abs(sum(p_out["joint_probabilities"]) - 1.0) < 1e-5
    assert p_out["mask_coverage"] is not None
    assert set(p_out["residual_gates"]) == set(ATTRS)
    assert set(p_out["photo_gates"]) == set(ATTRS)
    hf_cfg = json.loads((hf_dir / "config.json").read_text())
    assert hf_cfg["schema"] == 2 and hf_cfg["readout_revision"] == READOUT_REVISION

    # Seed training settings sentinels & snapshot hashes before evaluation.
    (r_base / "study_settings.json").write_text('{"sentinel": "keep-settings"}\n')
    (r_base / "split_audit.json").write_text('{"sentinel": "keep-split"}\n')
    (r_base / "batch_policy.json").write_text('{"schema": 1, "models": {}}\n')
    protected = [
        r_base / "study_settings.json",
        r_base / "split_audit.json",
        r_base / "batch_policy.json",
    ]
    for sp in (spec_s, spec_b):
        protected.extend(
            [
                r_base / sp.key / "metadata.json",
                r_base / sp.key / "config.yaml",
                r_base / sp.key / "history.json",
                r_base / sp.key / "state.json",
                r_base / sp.key / "artifacts.json",
                m_base / sp.key / "checkpoints/best.pt",
                m_base / sp.key / "model.safetensors",
                m_base / sp.key / "config.json",
                m_base / sp.key / "README.md",
            ]
        )
    before_hashes = {p: file_hash(p) for p in protected}

    evals = {
        k: evaluate_model_val(
            ROOT,
            get_model_spec(k),
            rows=sub_rows,
            mapping=sub_map,
            groups=groups,
            dev_waves=dev_waves,
            index=index,
            split_fp=split_fp,
            models_base=m_base,
            results_base=r_base,
            refresh_hf=False,
        )
        for k in ("seedra", "convnext_tiny")
    }
    assert (r_base / "seedra/reliability_diagram.png").is_file()
    assert (r_base / "seedra/confusion_matrix.png").is_file()
    assert (r_base / "seedra/val_predictions.csv").is_file()
    ep_rows = list(csv.DictReader((r_base / "seedra/epoch_log.csv").open()))
    assert len(ep_rows) == 14 and "val_nll" in ep_rows[0]
    assert ep_rows[0]["gate_license"] != "" and ep_rows[0]["val_photo_gate_quality"] != ""
    ep_rows_b = list(csv.DictReader((r_base / "convnext_tiny/epoch_log.csv").open()))
    assert ep_rows_b[0]["gate_license"] == "" and ep_rows_b[0]["val_photo_gate_quality"] == ""
    assert evals["seedra"]["seedra_gate_summary"] is not None
    assert set(evals["seedra"]["seedra_gate_summary"]["residual_gates"]) == set(ATTRS)
    assert len(evals["seedra"]["seedra_gate_summary"]["photo_gates_by_class"]) == 8
    assert evals["convnext_tiny"]["seedra_gate_summary"] is None

    bg_diag = run_bg_swap_diagnostic(
        ROOT,
        [spec_s, spec_b],
        rows=sub_rows,
        mapping=sub_map,
        groups=groups,
        index=index,
        split_fp=split_fp,
        models_base=m_base,
        results_base=r_base,
    )
    photo_diag = run_photometric_diagnostic(
        ROOT,
        [spec_s, spec_b],
        rows=sub_rows,
        mapping=sub_map,
        index=index,
        split_fp=split_fp,
        models_base=m_base,
        results_base=r_base,
    )
    pf_stub = preflight(
        ROOT, selected_specs=[spec_s, spec_b], require_gpu=False, verify_weight_hashes=False
    )
    zip_out = tmp_path / "review.zip"
    pkg = build_report_and_zip(
        ROOT,
        evals_by_key=evals,
        bg_diag=bg_diag,
        photo_diag=photo_diag,
        preflight_info=pf_stub,
        policy=pol,
        batch_policy_map={
            "seedra": {"batch": 4, "accumulation": 8, "bn_layer_count": 0},
            "convnext_tiny": {"batch": 4, "accumulation": 8, "bn_layer_count": 0},
        },
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        results_base=r_base,
        zip_path=zip_out,
    )
    run_queue(
        ROOT,
        model_keys=("all",),
        policy=pol,
        evaluate_only=True,
        models_base=m_base,
        results_base=r_base,
        zip_path=zip_out,
    )
    for p, old_sha in before_hashes.items():
        assert file_hash(p) == old_sha, f"evaluate_only mutated training artifact: {p}"

    assert bg_diag["models"]["seedra"]["dilation_px"] == 2
    assert "seed_shaped_occlusion_accuracy" in bg_diag["models"]["seedra"]["behavioral"]
    assert "tiled_bg_only_accuracy" in bg_diag["models"]["seedra"]["behavioral"]
    assert photo_diag["models"]["seedra"]["eval_view"] == "cropped"

    report_txt = (r_base / "REPORT.md").read_text()
    assert "DEVELOPMENT VALIDATION ONLY" in report_txt
    assert CAMPAIGN_ID in report_txt
    assert "SEEDRA Gate Telemetry" in report_txt
    assert "seedra_minus_convnext_tiny" in report_txt
    assert "Holm–Bonferroni" in report_txt
    assert "Seed-Shaped Occl." in report_txt
    assert "Tiled BG-Only" in report_txt
    assert verify_review_zip(zip_out, forbidden_test_ids=test_ids)["ok"] is True
    assert pkg["file_count"] > 5

    # Verify tiled_bg_only helper runs cleanly at 224px.
    rgb_u8, cnt_np = deterministic_letterbox_rgb(sample_img, 224, "bicubic")
    tiled_u8, tmeta = build_tiled_bg_only_image(
        rgb_u8, cnt_np, np.zeros((224, 224), dtype=np.float32), dilation_px=2
    )
    assert tmeta["dilation_px"] == 2 and tiled_u8.shape == (224, 224, 3)

    # Verify stale schema=3 pooled-bootstrap val_metrics.json regenerates cleanly to schema=4.
    val_p = r_base / "seedra/val_metrics.json"
    orig_doc = json.loads(val_p.read_text())
    assert orig_doc["schema"] == VAL_METRICS_SCHEMA
    assert orig_doc["group_interval"]["method"] == "class_stratified_whole_group_bootstrap"
    stale_doc = dict(orig_doc, schema=3)
    stale_doc["group_interval"] = {
        k: v for k, v in orig_doc["group_interval"].items() if k != "method"
    }
    val_p.write_text(json.dumps(stale_doc))
    regen = evaluate_model_val(
        ROOT,
        spec_s,
        rows=sub_rows,
        mapping=sub_map,
        groups=groups,
        dev_waves=dev_waves,
        index=index,
        split_fp=split_fp,
        models_base=m_base,
        results_base=r_base,
        refresh_hf=False,
    )
    assert (r_base / "seedra/val_metrics.schema3.bak.json").is_file()
    assert regen["schema"] == VAL_METRICS_SCHEMA
    assert regen["group_interval"]["method"] == "class_stratified_whole_group_bootstrap"
    assert regen["quality_errors"] == orig_doc["quality_errors"]


def test_quality_error_direction_bad_usta_and_schema_plot_labels():
    q_err = compute_quality_errors([0, 2, 5, 7], [1, 3, 4, 7])
    assert q_err["quality_vocab"] == ["good", "bad"]
    assert q_err["false_bad_good_as_bad"] == 2
    assert q_err["false_good_bad_as_good"] == 1
    assert q_err["total_quality_errors"] == 3
    assert q_err["quality_accuracy"] == pytest.approx(0.25)

    bu = compute_bad_usta_recall([0, 3, 3, 7], [0, 3, 7, 6])
    assert bu["support"] == 3
    assert bu["joint_correct"] == 1 and bu["joint_recall"] == pytest.approx(1 / 3)
    assert bu["category_correct"] == 2 and bu["category_recall"] == pytest.approx(2 / 3)

    expected_joint = vocabulary()["joint"]
    labels = joint_class_labels()
    assert labels == JOINT_SHORT_LABELS and len(labels) == 8
    token_map = {
        "licensed": "Lic",
        "unlicensed": "Unlic",
        "kumra": "Kumra",
        "usta": "Usta",
        "good": "Good",
        "bad": "Bad",
    }
    for idx, (label, combo) in enumerate(zip(labels, expected_joint, strict=True)):
        assert label == f"{idx}: " + "·".join(token_map[v] for v in combo)


def test_no_test_access_in_training_modules():
    forbidden_names = {"allow_checkpoint", "record_access", "approved", "evaluate_test"}
    for rel in (
        "src/train.py",
        "src/data/split70.py",
        "src/data/split_burst.py",
        "src/data/augment.py",
        "src/models/revised_seedra.py",
        "src/training/dashboard.py",
        "src/training/plots.py",
        "src/training/campaign.py",
    ):
        tree = ast.parse((ROOT / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name not in forbidden_names, (
                        f"{rel} imports forbidden {alias.name}"
                    )
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"{rel} references forbidden {node.id}"
