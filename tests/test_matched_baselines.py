"""Focused tests for the unified 8-model SEEDRA + matched-baselines pipeline and 70/15/15 split."""

from __future__ import annotations

import ast
import csv
import json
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
    compute_joint_class_weights,
    read_native_view_and_fg,
)
from seedra.data.split70 import (
    EXPECTED_ANNOTATED,
    EXPECTED_NEAR_PAIRS,
    HOLDOUT_SHA256,
    NATIVE_INDEX_SHA256,
    PARENT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_ADD_VAL,
    TARGET_ELIGIBLE,
    TARGET_QUARANTINED,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split70,
    split70_dir,
)
from seedra.models.registry import ENCODERS
from seedra.models.revised_seedra import (
    MODEL_SPECS,
    RgbModel,
    _to_spatial_cam_pair,
    build_model_config,
    get_model_spec,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
)
from seedra.schema import ATTRS, fingerprint, joint_id, vocabulary
from seedra.training.campaign import (
    VAL_METRICS_SCHEMA,
    TrainingPolicy,
    build_report_and_zip,
    compute_quality_errors,
    cosine_cam_decay,
    evaluate_model_val,
    preflight,
    run_bg_swap_diagnostic,
    run_photometric_diagnostic,
    train_model,
    verify_review_zip,
    view_cam_lambda,
)
from seedra.training.plots import JOINT_SHORT_LABELS, joint_class_labels

ROOT = Path(__file__).resolve().parents[1]
HAS_REAL_DATA = (ROOT / "data/splits/classification_v3_70_15_15/split.json").is_file()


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


@pytest.mark.skipif(not HAS_REAL_DATA, reason="derived 70/15/15 split not present")
def test_split70_integrity_and_moved_id_routing_guard():
    rows, mapping, _, dev_waves, index, _, split_fp, audit = load_split70(ROOT)
    assert audit["samples"] == {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": TARGET_TEST}
    assert audit["eligible_total"] == TARGET_ELIGIBLE
    assert audit["quarantined_excluded"] == TARGET_QUARANTINED
    assert audit["cross_partition_groups"] == 0
    assert audit["eligible_near_pairs"] == EXPECTED_NEAR_PAIRS
    assert audit["annotated_total"] == EXPECTED_ANNOTATED
    assert audit["annotated_partitions"] == {"train": 240, "val": 24}
    assert audit["moved_count"] == TARGET_ADD_VAL
    assert fingerprint(index) == NATIVE_INDEX_SHA256

    sdoc = json.loads((split70_dir(ROOT) / "split.json").read_text())
    assert sdoc["version"] == SPLIT_VERSION
    assert sdoc["parent_fingerprint"] == PARENT_FINGERPRINT
    assert sdoc["holdout_sha256"] == HOLDOUT_SHA256
    assert sdoc["fingerprint"] == split_fp

    # Parent classification_v2 must remain completely intact and unchanged.
    pdoc = json.loads((ROOT / "data/splits/classification_v2/split.json").read_text())
    assert pdoc["fingerprint"] == PARENT_FINGERPRINT
    parent_mapping = pdoc["mapping"]
    moved_ids = set(sdoc["moved_train_to_val_ids"])
    assert len(moved_ids) == TARGET_ADD_VAL
    assert all(parent_mapping[sid] == "train" and mapping[sid] == "val" for sid in moved_ids)

    # Test IDs & groups strictly preserved, never in dev_waves.
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    assert fingerprint(test_ids) == HOLDOUT_SHA256
    assert not (set(dev_waves) & set(test_ids))

    # Routing guard: parent training membership MUST NOT route any of the 252 moved IDs into train.
    train_ids = {sid for sid, p in mapping.items() if p == "train"}
    assert not (moved_ids & train_ids)
    row_by_id = {str(r["sample_id"]): r for r in rows}
    leaked_row = [row_by_id[next(iter(moved_ids))]]
    cfg = build_model_config(
        ROOT, get_model_spec("seedra"), pretrained=False, device="cpu", precision="fp32"
    )
    with pytest.raises(ValueError, match="partition routing violation"):
        RgbDataset(ROOT, cfg, leaked_row, "train", index=index, allowed_ids=train_ids)

    # Recomputed class weights on the 3,535 new training rows have exact unit sample mean.
    train_rows = [row_by_id[sid] for sid in sorted(train_ids)]
    w = compute_joint_class_weights(train_rows, ATTRS)
    counts = torch.bincount(
        torch.tensor([joint_id([r[a] for a in ATTRS], ATTRS) for r in train_rows]), minlength=8
    ).float()
    assert float((counts * w).sum() / counts.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.skipif(not HAS_REAL_DATA, reason="derived 70/15/15 split not present")
def test_identical_pre_norm_draws_across_all_8_models_and_toggles():
    rows, mapping, _, _, index, _, _, _ = load_split70(ROOT)
    sample_rows = _stratified_subset(rows, mapping, "train", 1)[:4]
    pol = AugmentPolicy()

    # Check ALL 8 models receive exact pixel-for-pixel identical pre-normalization RGB pixels,
    # views, branches, gates, and parameters across epochs.
    ref_draws = {}
    for spec in MODEL_SPECS:
        cfg = build_model_config(ROOT, spec, pretrained=False, device="cpu", precision="fp32")
        for ep in (1, 2):
            for row in sample_rows:
                sid = str(row["sample_id"])
                out = apply_rgb_transforms(
                    ROOT, cfg, row, index, policy=pol, epoch=ep, return_rgb_u8=True
                )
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

    # Documented encoder-specific normalization difference: maxvit_base & tf_efficientnetv2_s use 0.5/0.5.
    assert ENCODERS["maxvit_base"].mean == (0.5, 0.5, 0.5)
    assert ENCODERS["tf_efficientnetv2_s"].mean == (0.5, 0.5, 0.5)
    assert ENCODERS["convnext_dino"].mean == (0.485, 0.456, 0.406)

    # Every individual augmentation toggle cleanly disables ONLY its gate.
    cfg_s = build_model_config(
        ROOT, get_model_spec("seedra"), pretrained=False, device="cpu", precision="fp32"
    )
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
            force_view="original",
            force_gates=forced,
        )
        assert bool(res["gate_sampled"][idx_g]) is False
        assert bool(res["gate_effective"][idx_g]) is False
        # Other gates remain unaffected and ON.
        for j_g, other in enumerate(TRANSFORM_ORDER):
            if j_g != idx_g:
                assert bool(res["gate_sampled"][j_g]) is True

    # Disabling mixed_views forces actual_view == "original" even on eligible branch.
    res_nomix = apply_rgb_transforms(
        ROOT,
        cfg_s,
        row0,
        index,
        policy=AugmentPolicy(mixed_views=False),
        epoch=1,
        force_branch="eligible",
        force_view="segmented",
    )
    assert res_nomix["actual_view"] == "original"


def test_cam_only_finite_nonzero_grads_all_8_models():
    """Verify live, finite, nonzero CAM-only gradients to trainable params on ALL 8 architectures."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prec = "bf16" if device == "cuda" else "fp32"

    # Build a single deterministic nondegenerate 512x512 fixture with clear foreground & background.
    g = torch.Generator().manual_seed(123)
    x = torch.randn(2, 3, 512, 512, generator=g, device="cpu").to(device)
    content = torch.ones(2, 1, 512, 512, device=device)
    support = torch.zeros(2, 1, 512, 512, device=device)
    support[:, :, 160:352, 160:352] = 1.0
    mask_valid = torch.tensor([True, True], device=device)
    targets = {a: torch.tensor([0, 1], device=device) for a in ATTRS}

    expected_layouts = {
        "seedra": "NCHW",
        "convnext_dino": "NCHW",
        "convnext_v2": "NCHW",
        "dinov3_vit_base": "BNC",
        "maxvit_base": "NCHW",
        "resnet50": "NCHW",
        "tf_efficientnetv2_s": "NCHW",
        "swinv2_tiny": "NHWC",
    }

    for spec in MODEL_SPECS:
        cfg = build_model_config(
            ROOT,
            spec,
            pretrained=False,
            device=device,
            precision=prec,
            size=512,
        )
        model = RgbModel(cfg, spec, allow_weights=False, restore=False).to(device).train()
        assert model.cam_layout["format"] == expected_layouts[spec.key]
        if spec.key == "dinov3_vit_base":
            assert model.cam_layout["num_prefix_tokens"] == 5
            assert model.cam_layout["grid_size"] == (32, 32)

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
        assert tel["grid_hw"] == ([32, 32] if spec.key == "dinov3_vit_base" else [16, 16])

        model.zero_grad(set_to_none=True)
        cam_per.sum().backward()
        nz_params = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and p.grad.abs().max().item() > 0
        ]
        assert len(nz_params) > 0, f"no nonzero CAM grads for {spec.key}"
        assert all(
            torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
        ), f"nonfinite CAM grads for {spec.key}"
        del model, out, aux, cam_per
        if device == "cuda":
            torch.cuda.empty_cache()

    # Explicitly verify degenerate all-zero ViT patch gradient is rejected (never silently accepted).
    with pytest.raises(RuntimeError, match="identically zero"):
        _to_spatial_cam_pair(
            torch.randn(1, 5 + 16, 8),
            torch.zeros(1, 5 + 16, 8),
            {"format": "BNC", "num_prefix_tokens": 5, "grid_size": (4, 4)},
        )


def test_weight_pin_guard_and_cosine_cam_schedule():
    spec = get_model_spec("convnext_v2")
    cfg = build_model_config(ROOT, spec, pretrained=True, device="cpu", precision="fp32")
    # Tampering with weights_sha256 MUST fail before loading any file.
    bad_dump = cfg.model_dump()
    bad_dump["model"]["weights_sha256"] = "0" * 64
    bad_cfg = cfg.model_validate(bad_dump)
    with pytest.raises(ValueError, match="pin mismatch"):
        RgbModel(bad_cfg, spec, allow_weights=True, restore=False, root=ROOT)

    # Encoder mismatch refused.
    wrong_cfg = build_model_config(
        ROOT, get_model_spec("resnet50"), pretrained=False, device="cpu", precision="fp32"
    )
    with pytest.raises(ValueError, match="spec encoder"):
        RgbModel(wrong_cfg, spec, allow_weights=False, restore=False)

    # Cosine CAM decay schedule: 1.0 at ep 1 -> 0.0 at ep 30 (default); view coefficients exact (0.10 / 0.05 / 0.0).
    assert cosine_cam_decay(1, 30) == pytest.approx(1.0)
    assert cosine_cam_decay(30, 30) == pytest.approx(0.0, abs=1e-12)
    assert view_cam_lambda(1, "original", 30) == pytest.approx(0.10)
    assert view_cam_lambda(1, "cropped", 30) == pytest.approx(0.05)
    assert view_cam_lambda(1, "segmented", 30) == pytest.approx(0.0)


@pytest.mark.skipif(not HAS_REAL_DATA, reason="derived 70/15/15 split not present")
def test_patience8_resume_skip_hf_export_and_sanitized_zip(tmp_path, monkeypatch):
    """End-to-end test: patience=8 across resume, skip completed, mismatch refusal, HF bundle,
    standalone RGB predictor with external reads blocked, diagnostics, REPORT.md, and clean ZIP."""
    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split70(ROOT)
    sub_train = _stratified_subset(rows, mapping, "train", 1)  # 8 real train images
    sub_val = _stratified_subset(rows, mapping, "val", 1)  # 8 real val images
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
    pol = TrainingPolicy(epochs=20, patience=8, size=224, workers=0, seed=42)

    # 1. Verify EXACT patience=8 stopping across an interrupt & resume boundary!
    #    Use a lightweight fake _run_epoch that returns improving F1 on ep 1 & 2, then flat for 8 epochs
    #    -> MUST stop right after ep 10 (2 + 8 = 10) even after interrupting at ep 6 and resuming!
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
            }
        f1_val = (
            0.25 if epoch == 1 else 0.50
        )  # Best at ep 2, then 8 non-improving epochs (ep 3..10)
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
        }

    spec_s = get_model_spec("seedra")
    cfg_s = build_model_config(
        ROOT,
        spec_s,
        batch=4,
        accumulation=1,
        epochs=20,
        patience=8,
        size=224,
        seed=42,
        workers=0,
        device=device,
        precision=prec,
        pretrained=False,
    )
    monkeypatch.setattr(camp, "_run_epoch", _plateau_run_epoch)

    # Interrupt at epoch 6 (best was epoch 2 -> 4 non-improving epochs so far).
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

    # Mismatch refusal: changing an augmentation policy flag on an existing run MUST raise ValueError!
    pol_mismatch = TrainingPolicy(
        augment=AugmentPolicy(grayscale=False), epochs=20, patience=8, size=224, workers=0, seed=42
    )
    with pytest.raises(ValueError, match="incompatible resume"):
        train_model(
            ROOT,
            spec_s,
            policy=pol_mismatch,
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
        )

    # Resume -> MUST stop at EXACT epoch 10 (2 + 8 consecutive non-improving epochs)!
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
    assert r_done["status"] == "completed"
    assert r_done["best_epoch"] == 2
    assert r_done["epochs_completed"] == 10
    assert r_done["stopped_by_patience"] is True

    # Repeating a completed fit skips cleanly without overwriting.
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

    # Restore real _run_epoch and train a 1-epoch matched baseline (convnext_dino) for paired comparison.
    monkeypatch.setattr(camp, "_run_epoch", real_run_epoch)
    spec_b = get_model_spec("convnext_dino")
    pol_b = TrainingPolicy(epochs=1, patience=8, size=224, workers=0, seed=42)
    cfg_b = build_model_config(
        ROOT,
        spec_b,
        batch=4,
        accumulation=1,
        epochs=1,
        patience=8,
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

    # Verify HuggingFace-ready model directory structure & standalone RGB predictor with disk blocked!
    hf_dir = m_base / "seedra"
    assert (hf_dir / "model.safetensors").is_file()
    assert (hf_dir / "config.json").is_file()
    assert (hf_dir / "README.md").is_file()
    assert (hf_dir / "checkpoints/best.pt").is_file()
    assert (hf_dir / "checkpoints/last.pt").is_file()

    # Load predictor, then block ALL Path.open calls to prove zero external cache/SAM/CSV reads!
    sample_img, _, _ = read_native_view_and_fg(
        ROOT, "native_union_v1", sub_val[0], index, "uncropped"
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

    # Verify per-model results layout (epoch_log.csv, config.yaml, plots, val_metrics, diagnostics).
    ep_rows = list(csv.DictReader((r_base / "seedra/epoch_log.csv").open()))
    assert len(ep_rows) == 10
    assert "val_nll" in ep_rows[0]
    assert (r_base / "seedra/config.yaml").is_file()
    assert (r_base / "seedra/training_curve.png").is_file()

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
        )
        for k in ("seedra", "convnext_dino")
    }
    assert (r_base / "seedra/val_metrics.json").is_file()
    assert (r_base / "seedra/val_predictions.csv").is_file()
    assert (r_base / "seedra/confusion_matrix.png").is_file()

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
    assert (r_base / "seedra/bg_swap_diagnostic.json").is_file()
    assert (r_base / "seedra/photometric_diagnostic.json").is_file()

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
            "convnext_dino": {"batch": 4, "accumulation": 8, "bn_layer_count": 0},
        },
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        results_base=r_base,
        zip_path=zip_out,
    )
    assert (r_base / "REPORT.md").is_file()
    assert (r_base / "summary.csv").is_file()
    assert (r_base / "summary.json").is_file()
    report_txt = (r_base / "REPORT.md").read_text()
    assert "DEVELOPMENT VALIDATION ONLY" in report_txt
    assert "prior seven-model evaluation used this 758-image test holdout" in report_txt
    assert "performs no new test inference" in report_txt
    assert "seedra_minus_convnext_dino" in report_txt
    assert "Primary Contrast (`seedra` − `convnext_dino`)" in report_txt
    assert verify_review_zip(zip_out, forbidden_test_ids=test_ids)["ok"] is True
    assert pkg["file_count"] > 5

    # Verify stale schema=2 cached val_metrics.json is backed up & regenerated from saved records
    # without altering joint accuracy / macro-F1 or refitting!
    val_p = r_base / "seedra/val_metrics.json"
    cm_p = r_base / "seedra/confusion_matrix.png"
    orig_doc = json.loads(val_p.read_text())
    assert orig_doc["schema"] == VAL_METRICS_SCHEMA
    stale_doc = dict(orig_doc, schema=2)
    stale_doc.pop("vocabulary", None)
    stale_doc["quality_errors"] = {
        "total_quality_errors": orig_doc["quality_errors"]["total_quality_errors"],
        "false_good_bad_as_good": 999,
        "false_bad_good_as_bad": 888,
        "quality_accuracy": orig_doc["quality_errors"]["quality_accuracy"],
        "errors_by_true_joint_class": orig_doc["quality_errors"]["errors_by_true_joint_class"],
    }
    val_p.write_text(json.dumps(stale_doc))
    cm_p.write_bytes(b"stale-png")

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
    )
    assert (r_base / "seedra/val_metrics.schema2.bak.json").is_file()
    assert (r_base / "seedra/confusion_matrix.schema2.bak.png").read_bytes() == b"stale-png"
    assert regen["schema"] == VAL_METRICS_SCHEMA
    assert regen["quality_errors"] == orig_doc["quality_errors"]
    assert regen["metrics"]["joint"]["accuracy"] == orig_doc["metrics"]["joint"]["accuracy"]
    assert regen["metrics"]["joint"]["macro_f1_all"] == orig_doc["metrics"]["joint"]["macro_f1_all"]
    assert cm_p.read_bytes() != b"stale-png"


def test_quality_error_direction_and_schema_plot_labels():
    """Regression check for canonical schema.py quality error direction and confusion-matrix labels."""
    # True joint IDs [0, 2, 5, 7] -> quality [good, good, bad, bad]
    # Pred joint IDs [1, 3, 4, 7] -> quality [bad,  bad,  good, bad]
    # Expect: 2 good->bad, 1 bad->good, 3 total, 25% quality accuracy.
    q_err = compute_quality_errors([0, 2, 5, 7], [1, 3, 4, 7])
    assert q_err["quality_vocab"] == ["good", "bad"]
    assert q_err["false_bad_good_as_bad"] == 2
    assert q_err["false_good_bad_as_good"] == 1
    assert q_err["total_quality_errors"] == 3
    assert q_err["quality_accuracy"] == pytest.approx(0.25)

    # Verify all 8 confusion-matrix labels match canonical schema.vocabulary() in joint ID order.
    expected_joint = vocabulary()["joint"]
    assert len(expected_joint) == 8
    assert expected_joint[0] == ["licensed", "kumra", "good"]
    assert expected_joint[7] == ["unlicensed", "usta", "bad"]
    labels = joint_class_labels()
    assert labels == JOINT_SHORT_LABELS
    assert len(labels) == 8
    token_map = {
        "licensed": "Lic",
        "unlicensed": "Unlic",
        "kumra": "Kumra",
        "usta": "Usta",
        "good": "Good",
        "bad": "Bad",
    }
    for idx, (label, combo) in enumerate(zip(labels, expected_joint, strict=True)):
        expected_label = f"{idx}: " + "·".join(token_map[v] for v in combo)
        assert label == expected_label


def test_no_test_access_in_training_modules():
    """AST guard: none of the new training modules import confirmatory test access functions."""
    forbidden_names = {"allow_checkpoint", "record_access", "approved", "evaluate_test"}
    for rel in (
        "src/train.py",
        "src/data/split70.py",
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
