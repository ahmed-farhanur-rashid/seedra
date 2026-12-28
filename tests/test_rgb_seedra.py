"""Comprehensive unit, alignment, CAM, resume, RGB-inference, and sanitization tests for RGB-SEEDRA."""

from __future__ import annotations

import ast
import csv
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _rgb_seedra.campaign import (
    CAMPAIGN_ROWS,
    RgbCampaignDashboard,
    build_report_and_zip,
    build_row_config,
    cosine_cam_decay,
    evaluate_row_val,
    get_row,
    train_row,
    verify_campaign_zip,
    view_cam_lambda,
)
from _rgb_seedra.model import (
    RgbSeedraClassifier,
    RgbSeedraPredictor,
    gradcam_bg_penalty_per_sample,
    load_rgb_predictor,
    mask_supervision_loss,
    optimizer_for_rgb_model,
    rgb_to_lab_hsv_stats,
)
from _rgb_seedra.sampler import (
    TRANSFORM_ORDER,
    apply_colour_transforms,
    apply_rgb_transforms,
    audit_dev_waves,
    compute_joint_class_weights,
    make_rgb_loader,
    project_aligned_planes,
)

from seedra.config import Config, load
from seedra.data.manifest import audit
from seedra.data.native import NEUTRAL, make_views, moments
from seedra.data.offline import base_dir, load_index, payload, record_dir
from seedra.data.splits import make_split, read_split
from seedra.models.classifier import probabilities
from seedra.schema import ATTRS, file_hash, fingerprint, vocabulary


def _make_native_fixture(
    root: Path,
    *,
    per_class: int = 3,
    size: int = 64,
    include_disconnected: bool = True,
    include_invalid_train_mask: bool = True,
):
    """Create a self-contained synthetic project with verified native cache and optional failures."""
    from conftest import write_study

    raw = root / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows_csv = []
    rng_img = np.random.default_rng(7)
    for cls_id, (lic, crop, qual) in enumerate(vocabulary()["joint"]):
        for k in range(per_class):
            rel = f"{lic}/{crop}/{qual}/{k}.png"
            p = raw / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            arr = rng_img.integers(20, 120, size=(64, 80, 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            draw = ImageDraw.Draw(img)
            fg_col = (180 + (cls_id % 4) * 15, 110 + (cls_id // 2) * 20, 70 + k * 10)
            draw.ellipse((14, 14, 38, 48), fill=fg_col)
            if include_disconnected:
                draw.ellipse((46, 22, 66, 44), fill=fg_col)
            img.save(p)
            rows_csv.append(
                {
                    "relative_path": rel,
                    "license_type": lic,
                    "crop_type": crop,
                    "quality": qual,
                }
            )
    with (root / "data/dataset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relative_path", "license_type", "crop_type", "quality"])
        w.writeheader()
        w.writerows(rows_csv)

    write_study(
        root,
        data={
            "size": size,
            "view": "uncropped",
            "cache_version": "synthetic_rgb_v1",
            "split_version": "dev_rgb_v1",
            "background_descriptors": False,
            "flip_h": 0.0,
            "flip_v": 0.0,
            "rotation": 0.0,
        },
        model={
            "name": "convnext_tiny",
            "pretrained": False,
            "variant": "A6",
            "mode": "multi_task",
            "width": 16,
            "dropout": 0.1,
        },
        split={"kind": "stratified", "val": 0.25, "test": 0.15, "seed": 42},
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 4,
            "accumulation": 2,
            "epochs": 2,
            "patience": 2,
            "workers": 0,
            "lr": 5e-4,
            "backbone_lr": 5e-5,
            "schedule": "cosine",
            "warmup": 0.1,
            "seed": 42,
        },
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    rows, mapping, man_sha, split_sha = read_split(root, cfg)
    split_doc = json.loads((root / "data/splits/dev_rgb_v1/split.json").read_text())
    groups = split_doc.get("groups", {s: s for s in mapping})

    # Build verified native PNG records (including 1 invalid train mask when requested).
    ver = cfg.data.cache_version
    rdir = record_dir(root, ver)
    rdir.mkdir(parents=True, exist_ok=True)
    bdir = base_dir(root)
    proto = {
        "schema": 1,
        "version": ver,
        "manifest": man_sha,
        "split": split_sha,
        "method": "synthetic",
        "selection_identity": "syn",
        "candidate": None,
        "inference_device": "cpu",
        "recipe": "syn",
        "cohort": "syn",
        "tune": "syn",
        "verification": "syn",
        "implementation": "syn",
        "neutral": NEUTRAL,
        "crop_margin": 0.1,
    }
    proto_sha = fingerprint(proto)
    (rdir / "protocol.json").write_text(json.dumps(proto))

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    invalid_sid = train_ids[0] if include_invalid_train_mask else None
    digests = {}
    for r in rows:
        sid = r["sample_id"]
        if sid not in mapping:
            continue
        with Image.open(root / "data/raw" / r["relative_path"]) as im:
            img = im.convert("RGB")
        if sid == invalid_sid:
            images, details = make_views(
                img, None, np.zeros((img.height, img.width), bool), "no_valid_localization"
            )
        else:
            fg = np.zeros((img.height, img.width), bool)
            fg[14:49, 14:39] = True
            if include_disconnected:
                fg[22:45, 46:67] = True
            bg = ~fg
            images, details = make_views(img, fg, bg, "")
        files = {}
        for k, im_k in images.items():
            dst = payload(bdir, ver, sid, k)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im_k.save(dst, format="PNG")
            files[k] = file_hash(dst)
        rec = dict(
            details,
            id=sid,
            raw_sha256=r["sha256"],
            partition=mapping[sid],
            protocol=proto_sha,
            color_profile="sRGB",
            method_route="synthetic",
            files=files,
        )
        (rdir / f"{sid}.json").write_text(json.dumps(rec, sort_keys=True))
        digests[sid] = fingerprint(rec)
    index = {"protocol": proto_sha, "records": digests, "split": split_sha, "manifest": man_sha}
    (rdir / "index.json").write_text(json.dumps(index, sort_keys=True))
    return cfg, rows, mapping, groups, man_sha, split_sha, invalid_sid


def test_six_row_table_config_and_trainable_groups():
    assert [r.row for r in CAMPAIGN_ROWS] == [1, 2, 3, 4, 5, 6]
    assert not get_row(1).mixed_views and not get_row(1).class_weights
    assert get_row(2).mixed_views and get_row(2).class_weights and not get_row(2).cosine_cam
    assert get_row(3).cosine_cam and not get_row(3).mask_loss
    assert get_row(4).mask_loss and get_row(4).include_p and not get_row(4).cosine_cam
    assert get_row(5).mask_loss and not get_row(5).include_p and not get_row(5).cosine_cam
    assert get_row(6).mask_loss and get_row(6).include_p and get_row(6).cosine_cam

    # Verify single canonical configs/study.yaml inheritance & optimizer parameter groups.
    for num in (1, 4, 5, 6):
        rs = get_row(num)
        cfg = build_row_config(
            ROOT,
            rs,
            overrides=(
                "model.name=convnext_tiny",
                "model.pretrained=false",
                "data.size=64",
                "training.device=cpu",
                "training.precision=fp32",
            ),
        )
        assert cfg.training.epochs == 50 and cfg.training.patience == 16
        assert cfg.data.view == "uncropped" and not cfg.data.background_descriptors
        model = RgbSeedraClassifier(
            cfg, kind=rs.model_kind, include_p=rs.include_p, allow_weights=False
        )
        opt = optimizer_for_rgb_model(model, cfg)
        seen_ids = set()
        lrs = set()
        for g in opt.param_groups:
            lrs.add(g["lr"])
            for p in g["params"]:
                assert id(p) not in seen_ids
                seen_ids.add(id(p))
        all_req = {id(p) for p in model.parameters() if p.requires_grad}
        assert seen_ids == all_req
        lrs = list(lrs)
        assert pytest.approx(cfg.training.backbone_lr) in lrs
        assert pytest.approx(cfg.training.lr) in lrs

    # Inverse-sqrt joint-class weights normalize to exact unit mean across training samples.
    synth_rows = []
    counts_expected = [10, 40, 10, 20, 5, 15, 25, 35]
    for cid, cnt in enumerate(counts_expected):
        lic, crop, qual = vocabulary()["joint"][cid]
        for _ in range(cnt):
            synth_rows.append({"license_status": lic, "crop_type": crop, "quality": qual})
    w = compute_joint_class_weights(synth_rows, ATTRS)
    assert w.shape == (8,)
    c_t = torch.tensor(counts_expected, dtype=torch.float32)
    assert torch.isclose((c_t * w).sum() / c_t.sum(), torch.tensor(1.0), atol=1e-6)
    assert w[4] > w[1]  # rarest class gets larger weight than most common


def test_torch_p_colour_matches_native_moments():
    # Test simple flat colours AND textured multi-colour patches with binary masks.
    rng = np.random.default_rng(123)
    h, w = 48, 48
    cases = [
        np.full((h, w, 3), [220, 40, 30], dtype=np.uint8),  # strong red/orange
        np.full((h, w, 3), [40, 190, 55], dtype=np.uint8),  # green
        np.full((h, w, 3), [35, 70, 210], dtype=np.uint8),  # blue
        np.full((h, w, 3), [240, 240, 240], dtype=np.uint8),  # bright gray/white
        rng.integers(20, 240, size=(h, w, 3), dtype=np.uint8),  # varied texture
    ]
    fg = np.zeros((h, w), dtype=bool)
    fg[10:36, 12:38] = True
    bg = ~fg

    for idx, rgb_u8 in enumerate(cases):
        ref = moments(rgb_u8, fg, bg)
        rgb_t = torch.from_numpy(rgb_u8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        sup_t = torch.from_numpy(fg.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        stats, valid = rgb_to_lab_hsv_stats(rgb_t, sup_t)
        assert bool(valid[0]) is True
        ref_vec = torch.tensor(ref["color_abs"], dtype=torch.float32)
        # Exact analytical CIE D65 Lab matches OpenCV's internal LUT within ~1e-3; S matches <1e-5.
        assert torch.allclose(stats[0, :4], ref_vec[:4], atol=1.5e-3), f"case {idx} mean mismatch"
        assert torch.allclose(stats[0, 3], ref_vec[3], atol=1e-5), f"case {idx} HSV-S mismatch"
        assert torch.allclose(stats[0, 4:], ref_vec[4:], atol=1.5e-3), f"case {idx} std mismatch"

    # Empty mask -> valid=False, zero stats, finite zero gradient.
    sup_zero = torch.zeros((1, 1, h, w), requires_grad=True)
    rgb_t = torch.rand((1, 3, h, w))
    stats_z, valid_z = rgb_to_lab_hsv_stats(rgb_t, sup_zero)
    assert bool(valid_z[0]) is False
    assert torch.equal(stats_z, torch.zeros_like(stats_z))
    stats_z.sum().backward()
    assert sup_zero.grad is not None and torch.isfinite(sup_zero.grad).all()


def test_architecture_padding_target_independence_and_empty_support_grads():
    cfg = Config.model_validate(
        {
            "data": {"size": 64, "view": "uncropped"},
            "model": {
                "name": "convnext_tiny",
                "pretrained": False,
                "variant": "A6",
                "mode": "multi_task",
                "width": 16,
                "dropout": 0.0,
            },
        }
    )
    model_p = RgbSeedraClassifier(cfg, kind="revised_seedra", include_p=True).eval()
    model_nop = RgbSeedraClassifier(cfg, kind="revised_seedra", include_p=False).eval()
    assert len(model_p.readout.ids) == 11 and "absolute" in model_p.readout.ids
    assert "relative" not in model_p.readout.ids
    assert len(model_nop.readout.ids) == 10 and "absolute" not in model_nop.readout.ids

    # Single encoder pass check via stem hook.
    calls = []
    h = model_p.encoder.stem.register_forward_hook(lambda *_: calls.append(1))
    x = torch.randn(2, 3, 64, 64)
    content = torch.zeros(2, 1, 64, 64)
    content[:, :, 8:56, 4:60] = 1.0  # letterbox padding around border
    with torch.no_grad():
        out1, aux1 = model_p(x, content, return_aux=True)
        out2, _ = model_p(x, content, return_aux=True)
    h.remove()
    assert calls == [1, 1]
    for a in ATTRS:
        assert torch.equal(out1[a], out2[a])

    # Padding exclusion: zero positive mask weight on padding!
    pad_s0 = aux1["content_s0"] <= 1e-4
    assert pad_s0.any()
    assert torch.all(aux1["mask_probs"][pad_s0] == 0.0)

    # Probabilities normalize to 1.0 in existing schema.
    probs = probabilities(out1, ATTRS)
    assert probs["joint"].shape == (2, 8)
    assert torch.allclose(
        probs["joint"].sum(1), torch.ones(2, dtype=probs["joint"].dtype), atol=1e-6
    )

    # Empty predicted support: finite logits & finite gradients everywhere (zero NaNs!).
    model_p.train()
    empty_sup = torch.zeros_like(aux1["mask_probs"], requires_grad=True)
    out_e, aux_e = model_p(x, content, return_aux=True, override_support_s0=empty_sup)
    loss_e = (
        sum(v.square().mean() for v in out_e.values()) + 0.01 * aux_e["mask_logits"].square().mean()
    )
    assert torch.isfinite(loss_e)
    loss_e.backward()
    assert empty_sup.grad is not None and torch.isfinite(empty_sup.grad).all()
    for name, p in model_p.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), (
            f"nonfinite/missing grad: {name}"
        )


def test_sampler_all_views_all_gates_disconnected_and_neutral_fill(tmp_path):
    cfg, rows, mapping, _, _, _, invalid_sid = _make_native_fixture(
        tmp_path, per_class=3, size=64, include_disconnected=True, include_invalid_train_mask=True
    )
    index = load_index(tmp_path, cfg)
    train_rows = [r for r in rows if mapping.get(r["sample_id"]) == "train"]
    valid_row = next(r for r in train_rows if r["sample_id"] != invalid_sid)
    invalid_row = next(r for r in train_rows if r["sample_id"] == invalid_sid)

    # 1. Force every view + rotation (-180..+180) and verify alignment on disconnected components.
    for view in ("original", "cropped", "segmented"):
        it = apply_rgb_transforms(
            tmp_path,
            cfg,
            valid_row,
            index,
            mixed_views=True,
            epoch=1,
            force_branch="eligible",
            force_view=view,
            force_gates={g: (g == "rotation") for g in TRANSFORM_ORDER},
        )
        assert it["actual_view"] == view and not it["protected_intact"]
        assert torch.all(it["support"] <= it["content"] + 1e-5)
        assert it["support"].sum().item() > 20.0  # specimen preserved without clipping

    # 2. Verify disconnected components survive rotation & crop projection cleanly.
    img = Image.new("RGB", (80, 64), (40, 40, 40))
    fg = np.zeros((64, 80), dtype=np.uint8)
    fg[12:30, 10:26] = 1
    fg[34:54, 52:70] = 1
    for deg in (-179.0, -90.0, 47.5, 133.0, 180.0):
        _, sup_r, cnt_r = project_aligned_planes(img, fg, 64, "bicubic", angle_deg=deg)
        assert np.all(sup_r <= cnt_r + 1e-5)
        # Two disconnected islands remain two separate components after rotation!
        import cv2

        n_comp, _ = cv2.connectedComponents((sup_r > 0.3).astype(np.uint8))
        assert n_comp - 1 == 2, f"expected 2 disconnected components at {deg} deg, got {n_comp - 1}"

    # 3. Force every single colour gate individually + all together; verify neutral fill & grayscale!
    rgb_patch = np.full((64, 64, 3), NEUTRAL, dtype=np.uint8)
    sup = np.zeros((64, 64), dtype=np.float32)
    cnt = np.zeros((64, 64), dtype=np.float32)
    cnt[8:56, 8:56] = 1.0
    sup[18:46, 18:46] = 1.0
    rgb_patch[8:56, 8:56] = [90, 130, 170]
    rgb_patch[18:46, 18:46] = [210, 140, 60]

    for gate in TRANSFORM_ORDER[1:]:
        out_u8, info = apply_colour_transforms(
            rgb_patch,
            sup,
            cnt,
            actual_view="segmented",
            mask_valid=True,
            seed=42,
            epoch=1,
            sample_id="s1",
            force_gates={g: (g == gate) for g in TRANSFORM_ORDER[1:]},
        )
        assert info["sampled"][gate] is True and info["effective"][gate] is True
        # Neutral segmented background & padding stay strictly 128!
        assert np.all(out_u8[sup == 0.0] == NEUTRAL)
        if gate == "grayscale":
            assert np.array_equal(out_u8[..., 0], out_u8[..., 1])
            assert np.array_equal(out_u8[..., 0], out_u8[..., 2])

    # Partial fg norm skips cleanly when mask_valid is False.
    _, info_skip = apply_colour_transforms(
        rgb_patch,
        np.zeros_like(sup),
        cnt,
        actual_view="original",
        mask_valid=False,
        seed=42,
        epoch=1,
        sample_id="s1",
        force_gates={g: (g == "partial_fg_color_norm") for g in TRANSFORM_ORDER[1:]},
    )
    assert info_skip["sampled"]["partial_fg_color_norm"] is True
    assert info_skip["effective"]["partial_fg_color_norm"] is False

    # 4. Invalid mask falls back to original RGB, logs fallback, and zeros supervision support.
    inv_item = apply_rgb_transforms(
        tmp_path,
        cfg,
        invalid_row,
        index,
        mixed_views=True,
        epoch=1,
        force_branch="eligible",
        force_view="segmented",
    )
    assert inv_item["actual_view"] == "original"
    assert inv_item["view_fallback"] is True
    assert inv_item["fallback"] == "no_valid_localization"
    assert inv_item["mask_valid"] is False
    assert inv_item["support"].sum().item() == 0.0

    # 5. Deterministic keyed RNG matches identically across independent calls (and across rows).
    a = apply_rgb_transforms(tmp_path, cfg, valid_row, index, mixed_views=True, epoch=3)
    b = apply_rgb_transforms(tmp_path, cfg, valid_row, index, mixed_views=True, epoch=3)
    assert a["actual_view"] == b["actual_view"] and torch.equal(a["image"], b["image"])
    assert torch.equal(a["support"], b["support"]) and torch.equal(a["content"], b["content"])


def test_cosine_cam_schedule_mixed_views_and_nonzero_param_grads():
    assert cosine_cam_decay(1, 50) == pytest.approx(1.0)
    assert cosine_cam_decay(50, 50) == pytest.approx(0.0, abs=1e-12)
    assert view_cam_lambda(1, "original", 50) == pytest.approx(0.05)
    assert view_cam_lambda(1, "cropped", 50) == pytest.approx(0.025)
    assert view_cam_lambda(1, "segmented", 50) == pytest.approx(0.0)
    assert view_cam_lambda(50, "original", 50) == pytest.approx(0.0, abs=1e-12)

    # Test CAM-only finite nonzero parameter gradients on BOTH Row 3 (A0) and Row 6 (Revised SEEDRA).
    cfg = Config.model_validate(
        {
            "data": {"size": 224, "view": "uncropped"},
            "model": {
                "name": "convnext_dino",
                "pretrained": False,
                "variant": "A6",
                "mode": "multi_task",
                "width": 32,
                "dropout": 0.0,
            },
        }
    )
    x = torch.randn(3, 3, 224, 224)
    content = torch.ones(3, 1, 224, 224)
    support = torch.zeros(3, 1, 224, 224)
    support[:, :, 70:154, 70:154] = 1.0
    targets = {a: torch.tensor([0, 1, 0]) for a in ATTRS}
    # Sample 0: original (0.05), Sample 1: cropped (0.025), Sample 2: segmented (0.0 -> excluded!)
    lam = torch.tensor(
        [
            view_cam_lambda(1, "original", 50),
            view_cam_lambda(1, "cropped", 50),
            view_cam_lambda(1, "segmented", 50),
        ]
    )

    for kind in ("a0", "revised_seedra"):
        model = RgbSeedraClassifier(cfg, kind=kind, include_p=(kind == "revised_seedra"))
        use_math = kind == "revised_seedra"
        out, aux = model(x, content, return_aux=True, use_math_sdpa=use_math)
        cam_per, elig, tel = gradcam_bg_penalty_per_sample(
            out,
            aux["feats"],
            targets,
            content,
            support,
            torch.tensor([True, True, True]),
            ATTRS,
            active_mask=(lam > 0),
            dilation_px=2,
            create_graph=True,
            use_math_sdpa=use_math,
        )
        assert elig.tolist() == [True, True, False]
        assert cam_per[2].item() == 0.0 and tel["eligible"] == 2
        # Average across all 3 samples without dividing out coefficients!
        cam_obj = (lam * cam_per).mean()
        assert torch.isfinite(cam_obj) and cam_obj.item() > 0.0
        cam_obj.backward()
        stem_g = model.encoder.stem[0].weight.grad
        assert stem_g is not None and torch.isfinite(stem_g).all() and stem_g.norm().item() > 0.0

    # Mask supervision returns finite zero when no masks qualify.
    m_logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    m_loss_zero, m_stats = mask_supervision_loss(
        m_logits, torch.ones(2, 1, 64, 64), torch.ones(2, 1, 64, 64), torch.tensor([False, False])
    )
    assert m_stats["eligible"] == 0 and m_loss_zero.item() == 0.0 and torch.isfinite(m_loss_zero)
    m_loss_zero.backward()
    assert m_logits.grad is not None and torch.all(m_logits.grad == 0.0)


def test_all_six_rows_train_resume_mismatch_val_rgb_and_standalone_predictor(tmp_path, monkeypatch):
    cfg, rows, mapping, _, man_sha, split_sha, _ = _make_native_fixture(
        tmp_path, per_class=3, size=64, include_disconnected=True, include_invalid_train_mask=True
    )
    index = load_index(tmp_path, cfg)

    # 1. All 6 rows train cleanly on synthetic fixture (1 epoch each for rows 1-5; 2 epochs + resume on row 6).
    evals = {}
    wave_audit = audit_dev_waves(tmp_path, rows, mapping)
    for rs in CAMPAIGN_ROWS[:5]:
        rcfg = Config.model_validate(
            {**cfg.model_dump(), "training": {**cfg.training.model_dump(), "epochs": 1}}
        )
        res = train_row(
            tmp_path,
            rs,
            cfg=rcfg,
            rows=rows,
            mapping=mapping,
            manifest_hash=man_sha,
            split_hash=split_sha,
            index=index,
            allow_weights=False,
            progress_factory=None,
        )
        assert res["status"] == "completed" and res["best_epoch"] == 1
        # Completed row is skipped cleanly on repeat call.
        again = train_row(
            tmp_path,
            rs,
            cfg=rcfg,
            rows=rows,
            mapping=mapping,
            manifest_hash=man_sha,
            split_hash=split_sha,
            index=index,
            allow_weights=False,
            progress_factory=None,
        )
        assert again["status"] == "already completed"
        evals[rs.row] = evaluate_row_val(tmp_path, rs, dev_wave_of=wave_audit["dev_wave_of"])

    # 2. Row 6 interrupt/resume parity (stop after ep 1, resume to ep 2) vs fresh 2-epoch reference!
    rs6 = get_row(6)
    rcfg6 = Config.model_validate(
        {**cfg.model_dump(), "training": {**cfg.training.model_dump(), "epochs": 2}}
    )
    out_ref = tmp_path / "ref_out"
    ckpt_ref = tmp_path / "ref_ckpt"

    res_p1 = train_row(
        tmp_path,
        rs6,
        cfg=rcfg6,
        rows=rows,
        mapping=mapping,
        manifest_hash=man_sha,
        split_hash=split_sha,
        index=index,
        allow_weights=False,
        stop_after=1,
        progress_factory=None,
    )
    assert res_p1["status"] == "interrupted" and res_p1["epoch"] == 1

    # Refuse silent restart on config mismatch!
    bad_cfg = Config.model_validate(
        {**rcfg6.model_dump(), "training": {**rcfg6.training.model_dump(), "lr": 0.002}}
    )
    with pytest.raises(ValueError, match="incompatible resume"):
        train_row(
            tmp_path,
            rs6,
            cfg=bad_cfg,
            rows=rows,
            mapping=mapping,
            manifest_hash=man_sha,
            split_hash=split_sha,
            index=index,
            allow_weights=False,
            progress_factory=None,
        )

    res_p2 = train_row(
        tmp_path,
        rs6,
        cfg=rcfg6,
        rows=rows,
        mapping=mapping,
        manifest_hash=man_sha,
        split_hash=split_sha,
        index=index,
        allow_weights=False,
        progress_factory=None,
        require_resume=True,
    )
    assert res_p2["status"] == "completed"

    res_ref = train_row(
        tmp_path,
        rs6,
        cfg=rcfg6,
        rows=rows,
        mapping=mapping,
        manifest_hash=man_sha,
        split_hash=split_sha,
        index=index,
        allow_weights=False,
        output_base=out_ref,
        ckpt_base=ckpt_ref,
        progress_factory=None,
    )
    assert res_ref["status"] == "completed" and res_p2["best_epoch"] == res_ref["best_epoch"]

    w_resumed = torch.load(res_p2["best_checkpoint"], map_location="cpu", weights_only=True)[
        "model"
    ]
    w_ref = torch.load(res_ref["best_checkpoint"], map_location="cpu", weights_only=True)["model"]
    for k in w_resumed:
        assert torch.allclose(w_resumed[k], w_ref[k], atol=1e-6), f"resume weight mismatch on {k}"

    # Verify paired sampler history counts matched identically between resumed and reference runs.
    h_res = json.loads((tmp_path / "outputs/rgb_seedra/row_6/history.json").read_text())
    h_ref = json.loads((out_ref / "row_6/history.json").read_text())
    assert h_res[1]["train"]["sampler_audit"] == h_ref[1]["train"]["sampler_audit"]

    evals[6] = evaluate_row_val(tmp_path, rs6, dev_wave_of=wave_audit["dev_wave_of"])

    # 3. Validation uses full original RGB for every row (never feeds cached support to classifier).
    val_rows = [r for r in rows if mapping.get(r["sample_id"]) == "val"]
    v_loader = make_rgb_loader(tmp_path, rcfg6, val_rows, "val", mixed_views=False, index=index)
    vb = next(iter(v_loader))
    assert all(v == "original" for v in vb["actual_view"])
    assert "support" not in vb  # cached support is NOT exposed under training support key!

    # 4. Standalone RGB-only predictor with ALL external mask/cache/descriptor/CSV reads FORBIDDEN!
    sample_img = Image.new("RGB", (90, 60), (120, 100, 80))
    ImageDraw.Draw(sample_img).ellipse((20, 12, 68, 48), fill=(210, 150, 70))
    eager_model = RgbSeedraClassifier(rcfg6, kind="revised_seedra", include_p=True).eval()
    eager_model.load_state_dict(w_resumed, strict=True)
    eager_pred = RgbSeedraPredictor(eager_model, rcfg6, device="cpu")(sample_img)

    def _forbid(*args, **kwargs):
        raise AssertionError("standalone RGB inference attempted forbidden external read!")

    import seedra.data.native as nat_mod
    import seedra.data.offline as off_mod
    import seedra.data.splits as spl_mod

    monkeypatch.setattr(off_mod, "read_sample", _forbid)
    monkeypatch.setattr(off_mod, "load_index", _forbid)
    monkeypatch.setattr(spl_mod, "read_split", _forbid)
    monkeypatch.setattr(nat_mod, "moments", _forbid)

    reloaded_predictor = load_rgb_predictor(res_p2["best_checkpoint"], device="cpu")
    reloaded_pred = reloaded_predictor(sample_img)
    assert reloaded_pred["prediction"] == eager_pred["prediction"]
    assert np.allclose(
        reloaded_pred["joint_probabilities"], eager_pred["joint_probabilities"], atol=1e-6
    )
    assert abs(sum(reloaded_pred["joint_probabilities"]) - 1.0) < 1e-6
    assert reloaded_pred["mask_coverage"] is not None

    # 5. Report & review ZIP generation + strict sanitization check (undo monkeypatches first).
    monkeypatch.undo()
    pkg = build_report_and_zip(
        tmp_path,
        evals_by_row=evals,
        wave_audit=wave_audit,
        bg_diag=None,
        preflight_info={"ok": True},
        zip_path=tmp_path / "no-upload/seedra-rgb-campaign-review.zip",
    )
    test_ids = {s for s, p in mapping.items() if p == "test"}
    zchk = verify_campaign_zip(tmp_path / pkg["review_zip"], forbidden_test_ids=test_ids)
    assert zchk["ok"], zchk["errors"]
    with zipfile.ZipFile(tmp_path / pkg["review_zip"]) as zf:
        names = set(zf.namelist())
        assert "REPORT.md" in names and "MANIFEST.sha256" in names
        assert "evidence/pairwise_contrasts.json" in names
        assert not any(n.endswith(".pt") or "allowlist.json" in n for n in names)


def test_dashboard_tty_plain_and_no_test_evaluator_path(tmp_path, monkeypatch):
    cfg = Config.model_validate(
        {
            "data": {"size": 64, "view": "uncropped"},
            "model": {
                "name": "convnext_tiny",
                "pretrained": False,
                "variant": "A6",
                "mode": "multi_task",
            },
            "training": {"device": "cpu", "precision": "fp32", "epochs": 50, "patience": 16},
        }
    )
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=110)
    dash = RgbCampaignDashboard(
        cfg,
        "rgb-row6-test",
        root=tmp_path,
        row_spec=get_row(6),
        epochs_done=0,
        console=console,
    )
    dash.epoch_start(1)
    dash.set_components(0.42, 0.05, 0.01, 0.48)
    dash.batch("train", 1, 2, 4, 1.92, 3, 1)
    dash.phase("val")
    dash.batch("val", 1, 1, 4, 1.2, 4, 1)
    # Preserves last-known train & val values during checkpoint phase.
    dash.phase("checkpoint")
    assert dash._train_loss is not None and dash._val_loss is not None
    assert dash._comp_cls == pytest.approx(0.42)
    dash.epoch_end(
        [
            {
                "epoch": 1,
                "train": {
                    "loss": 0.48,
                    "accuracy": 0.75,
                    "cls_loss": 0.42,
                    "mask_loss": 0.05,
                    "cam_loss": 0.01,
                },
                "val": {"loss": 0.30, "accuracy": 1.0, "macro_f1": 0.99},
                "seconds": 1.5,
            }
        ],
        1,
    )
    assert dash.render(width=90) is not None
    dash.close()
    assert dash.closed

    # Redirected / non-TTY mode logs plain lines safely.
    monkeypatch.setenv("SEEDRA_PROGRESS", "0")
    plain_dash = RgbCampaignDashboard(cfg, "rgb-row1-plain", root=tmp_path, row_spec=get_row(1))
    assert not plain_dash.enabled
    plain_dash.log_plain("plain line ok")
    plain_dash.close()

    # AST audit: zero imports of test evaluators or holdout access in scripts/_rgb_seedra/.
    forbidden_modules = (
        "seedra.evaluation.report",
        "seedra.evaluation.suite",
        "seedra.data.holdout",
        "_robustness.final_family",
    )
    for py_file in sorted((SCRIPTS / "_rgb_seedra").glob("*.py")):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(fm) for fm in forbidden_modules), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(fm) for fm in forbidden_modules), py_file

    # Standard profiler import safety check from scripts/.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import cProfile, profile; assert profile.Profile and cProfile.Profile",
        ],
        cwd=SCRIPTS,
        check=True,
    )


def test_sampler_branch_rates_and_launcher_cli_guards():
    from _rgb_seedra.sampler import keyed_rng

    counts = {"intact": 0, "orig": 0, "crop": 0, "seg": 0}
    n = 2000
    for i in range(n):
        sid = f"sample_{i:04d}"
        if keyed_rng(42, 1, sid, "branch").random() < 0.50:
            counts["intact"] += 1
        else:
            u = keyed_rng(42, 1, sid, "view").random()
            if u < 0.25:
                counts["orig"] += 1
            elif u < 0.50:
                counts["crop"] += 1
            else:
                counts["seg"] += 1
    assert abs(counts["intact"] / n - 0.50) < 0.03
    assert abs(counts["orig"] / n - 0.125) < 0.025
    assert abs(counts["crop"] / n - 0.125) < 0.025
    assert abs(counts["seg"] / n - 0.25) < 0.03

    # Bash syntax check on launcher.
    subprocess.run(["bash", "-n", str(SCRIPTS / "train_seedra.sh")], check=True)
    # Invalid flag combinations rejected cleanly.
    res = subprocess.run(
        [sys.executable, str(SCRIPTS / "train.py"), "--rgb-campaign", "--dry-run", "--smoke"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    res2 = subprocess.run(
        [sys.executable, str(SCRIPTS / "train.py"), "--only", "6", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 2
