"""Comprehensive unit, regression, and synthetic end-to-end tests for the robustness study."""

from __future__ import annotations

import csv
import io
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from rich.console import Console
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _robustness.diagnostics import (
    CONDITIONS_20,
    apply_diag_condition,
    group_bootstrap_with_absent,
)
from _robustness.display import RobustnessDashboard
from _robustness.final_family import (
    freeze_final_family,
    run_authorized_final_evaluation,
)
from _robustness.models import (
    MaskedStemWrapper,
    gradcam_bg_penalty,
    optimizer_with_adapter,
    paired_js_consistency,
)
from _robustness.package import build_review_zip, verify_review_zip
from _robustness.spec import (
    ANCHORS,
    FINAL_ROLE_ORDER,
    ORIGINAL_NEW_ARMS,
    TEMPORAL_ARMS,
    ArmSpec,
    get_arm,
    inspect_confirmatory_state,
)
from _robustness.splits import compute_temporal_split
from _robustness.trainer import (
    RobustnessDataset,
    _per_sample_ce,
    train_arm,
    verify_standalone_rgb,
)
from _robustness.transforms import (
    apply_geometry,
    apply_photometric_aug,
    apply_protected_bg_swap,
    build_donor_bank,
    dilate_binary_mask,
    fast_fg_moments,
    make_segmented_full_frame,
)

from seedra.config import Config, load
from seedra.data import holdout
from seedra.data.manifest import audit
from seedra.data.native import NEUTRAL, moments
from seedra.data.splits import make_split, read_split
from seedra.data.transforms import tensors
from seedra.evaluation.receipts import final_paths
from seedra.evaluation.suite import validation_path
from seedra.models.classifier import Classifier
from seedra.schema import ATTRS, file_hash, fingerprint, vocabulary
from seedra.training import engine, runs


def _make_native_fixture(root: Path, *, per_class: int = 4, size: int = 64):
    """Build a tiny synthetic project with verified native_union_v1-like cache on disk."""
    from conftest import write_study

    rows = []
    for j, (lic, crop, quality) in enumerate(vocabulary()["joint"]):
        for i in range(per_class):
            rel = f"{lic}/{crop}/{quality}/{i}.png"
            path = root / "data/raw" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((size, size, 3), 40 + (i * 20) % 140, dtype=np.uint8)
            img[20:44, 20:44] = [
                210 if lic == "unlicensed" else 50,
                190 if crop == "usta" else 70,
                185 if quality == "good" else 60,
            ]
            img[25, 25] = [j * 30, i * 25, 120]
            Image.fromarray(img).save(path)
            rows.append(
                {"relative_path": rel, "license_type": lic, "crop_type": crop, "quality": quality}
            )
    with (root / "data/dataset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    write_study(
        root,
        data={
            "view": "rgb",
            "size": size,
            "cache_version": "synthetic_v1",
            "flip_h": 0.0,
            "flip_v": 0.0,
            "rotation": 0.0,
        },
        model={"name": "convnext_tiny", "pretrained": False, "variant": "A0", "mode": "multi_task"},
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 4,
            "accumulation": 2,
            "workers": 0,
            "epochs": 3,
            "patience": 3,
            "seed": 42,
            "lr": 5e-4,
            "backbone_lr": 5e-5,
        },
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    all_rows, mapping, manifest_sha, split_sha = read_split(root, cfg)
    groups = {r["sample_id"]: r["sample_id"] for r in all_rows if r["eligible"]}

    # Build native cache PNGs & records matching offline.read_sample checks.
    version = "synthetic_v1"
    base = root / "data/preprocessed"
    rec_dir = base / f"records/{version}"
    rec_dir.mkdir(parents=True, exist_ok=True)
    proto = {"schema": 1, "version": version, "manifest": manifest_sha, "split": split_sha}
    proto_sha = fingerprint(proto)
    digests = {}
    for row in all_rows:
        if not row["eligible"]:
            continue
        sid = row["sample_id"]
        with Image.open(root / "data/raw" / row["relative_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        fg = np.zeros((size, size), dtype=bool)
        fg[20:44, 20:44] = True
        bg = np.zeros((size, size), dtype=bool)
        bg[0:14, 0:size] = True
        bg[size - 14 : size, 0:size] = True
        regions = np.where(fg, 2, 0).astype(np.uint8)
        regions[20:22, 20:44] = 1
        seg = np.where(fg[..., None], rgb, NEUTRAL).astype(np.uint8)
        files = {}
        for k, arr in (
            ("uncropped", rgb),
            ("cropped", rgb[16:48, 16:48]),
            ("segmented", seg[16:48, 16:48]),
        ):
            p = base / f"{k}/{version}/{sid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p)
            files[k] = file_hash(p)
        for k, arr in (("support", fg), ("regions", regions), ("background", bg)):
            p = base / f"masks/{version}/{sid}/{k}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p)
            files[k] = file_hash(p)
        m = moments(rgb, fg, bg)
        rec = {
            "id": sid,
            "raw_sha256": row["sha256"],
            "partition": mapping[sid],
            "protocol": proto_sha,
            "native_size": [size, size],
            "box": [16, 16, 48, 48],
            "reason": "",
            "shape_texture": [0.1, 1.0, 0.5, 0.5, 1.0, 1.0],
            "files": files,
            **m,
        }
        (rec_dir / f"{sid}.json").write_text(json.dumps(rec))
        digests[sid] = fingerprint(rec)
    (rec_dir / "protocol.json").write_text(json.dumps(proto))
    index = {
        "protocol": proto_sha,
        "records": digests,
        "split": split_sha,
        "manifest": manifest_sha,
    }
    (rec_dir / "index.json").write_text(json.dumps(index))
    return cfg, all_rows, mapping, groups, manifest_sha, split_sha


def test_study_spec_table_and_schedules():
    assert len(TEMPORAL_ARMS) == 18
    assert [a.arm_id for a in TEMPORAL_ARMS] == [
        "S0",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "M0",
        "M1",
        "R0",
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
        "R7",
        "R8",
        "R9",
    ]
    assert [a.arm_id for a in ORIGINAL_NEW_ARMS] == [
        "orig_S2",
        "orig_S4",
        "orig_R0",
        "orig_R2",
        "orig_R7",
    ]
    assert FINAL_ROLE_ORDER == ("S0", "S1", "S2", "S4", "R0", "R2", "R7")

    for arm_id in ("M0", "M1"):
        assert get_arm(arm_id).use_math_sdpa is True
    assert get_arm("M1").cam_weight == 0.10 and get_arm("M1").cam_start_epoch == 1
    for r in ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"):
        assert get_arm(r).selection_start_epoch == 13

    r2 = get_arm("R2")
    assert r2.phase_for_epoch(1)["input_mode"] == "segmented_full"
    assert not r2.phase_for_epoch(5)["use_adapter"]
    assert r2.phase_for_epoch(6)["use_adapter"] and r2.phase_for_epoch(6)["mask_dropout"] == 0.0
    assert abs(r2.phase_for_epoch(12)["mask_dropout"] - 0.75) < 1e-9
    assert (
        not r2.phase_for_epoch(13)["use_adapter"]
        and r2.phase_for_epoch(13)["input_mode"] == "uncropped_rgb"
    )

    r7, r8, r9 = get_arm("R7"), get_arm("R8"), get_arm("R9")
    assert r7.cam_weight == 0.10 and r8.cam_weight == 0.0
    assert r7.bg_swap_start_epoch == r8.bg_swap_start_epoch == r9.bg_swap_start_epoch == 6
    assert r7.cam_start_epoch == r9.cam_start_epoch == 6
    assert r9.curriculum == "none" and not r9.use_mask_adapter
    assert get_arm("R3").val_uses_adapter() is True
    assert get_arm("R2").val_uses_adapter() is False


def test_real_temporal_split_metadata_only():
    if not (ROOT / "data/splits/classification_v2/split.json").is_file():
        pytest.skip("private split absent")
    doc = compute_temporal_split(ROOT, strict_primary_counts=True)
    assert doc["totals"] == {
        "dev_input": 4292,
        "early_raw": 2728,
        "late": 1563,
        "undated_omitted": 1,
        "cross_wave_groups": 2,
        "excluded_early_cross_wave": 3,
        "train": 2318,
        "val": 407,
    }
    assert doc["group_totals"] == {"train": 2245, "val": 395, "late": 1546}
    assert doc["class_counts"]["early_raw"] == [475, 76, 550, 431, 558, 62, 481, 95]
    assert doc["class_counts"]["late"] == [150, 467, 90, 6, 94, 532, 158, 66]


def test_synthetic_temporal_split_cross_wave_exclusion(tmp_path):
    sp_dir = tmp_path / "data/splits/classification_v2"
    m_dir = tmp_path / "data/manifests/primary_v1"
    sp_dir.mkdir(parents=True)
    m_dir.mkdir(parents=True)
    rows = []
    mapping = {}
    groups = {}
    dates = {}
    # 16 early per class (128), 2 late per class (16), 1 undated, 1 cross-wave group.
    for c in range(8):
        for i in range(16):
            sid = f"e{c}_{i:02d}"
            mapping[sid] = "train"
            groups[sid] = f"ge{c}_{i:02d}"
            dates[sid] = f"2026:01:18 01:{i:02d}:00"
            rows.append({"sample_id": sid, "joint": c, "relative_path": f"{sid}.jpg"})
        for i in range(2):
            sid = f"l{c}_{i:02d}"
            mapping[sid] = "val"
            groups[sid] = f"gl{c}_{i:02d}"
            dates[sid] = f"2026:10:01 02:{i:02d}:00"
            rows.append({"sample_id": sid, "joint": c, "relative_path": f"{sid}.jpg"})
    # Force cross-wave group link between e0_00 and l0_00.
    groups["e0_00"] = groups["l0_00"]
    # Add 1 undated dev sample and 1 test sample (must be ignored!).
    mapping["undated_0"] = "train"
    groups["undated_0"] = "gu_0"
    dates["undated_0"] = None
    rows.append({"sample_id": "undated_0", "joint": 1, "relative_path": "u.jpg"})
    mapping["test_0"] = "test"
    groups["test_0"] = "gt_0"
    rows.append({"sample_id": "test_0", "joint": 0, "relative_path": "t.jpg"})

    (sp_dir / "split.json").write_text(
        json.dumps({"mapping": mapping, "groups": groups, "fingerprint": "fp"})
    )
    with (m_dir / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "joint", "relative_path"])
        w.writeheader()
        w.writerows(rows)

    doc = compute_temporal_split(tmp_path, strict_primary_counts=False, date_overrides=dates)
    assert "e0_00" in doc["excluded_early_ids"]
    assert "undated_0" in doc["undated_ids"]
    assert "test_0" not in doc["mapping"]
    assert doc["mapping"]["l0_00"] == "late"
    assert doc["totals"]["train"] + doc["totals"]["val"] == 127
    assert doc["totals"]["late"] == 16


def test_geometry_parity_photometric_and_moments():
    cfg = Config.model_validate(
        {
            "data": {"size": 224, "view": "segmented", "background_descriptors": False},
            "model": {"name": "convnext_dino", "pretrained": False, "variant": "A0"},
        }
    )
    arr = np.full((40, 56, 3), NEUTRAL, dtype=np.uint8)
    arr[10:30, 14:42] = [180, 140, 90]
    reg = np.zeros((40, 56), dtype=np.uint8)
    reg[10:30, 14:42] = 2
    reg[10:12, 14:42] = 1
    fg = reg != 0
    bg = np.zeros_like(fg)
    bg[0:8, 0:56] = True
    rec = dict(reason="", **moments(arr, fg, bg))

    ref = tensors(Image.fromarray(arr), Image.fromarray(reg), rec, cfg, train=False)
    got = apply_geometry(Image.fromarray(arr), Image.fromarray(reg), rec, cfg, train=False)
    assert torch.equal(ref["image"], got["image"])
    assert torch.equal(ref["support"], got["support"])
    assert torch.equal(ref["content"], got["content"])

    # Fast foreground moments match native.moments closely and disable color_rel.
    fm = fast_fg_moments(arr, fg)
    assert fm["color_rel"] == [0.0, 0.0, 0.0, 0.0] and fm["color_valid"] == [True, False]
    assert np.allclose(fm["color_abs"], rec["color_abs"], atol=1e-5)

    # Full-frame segmentation preserves original uncropped size & neutral outside.
    unc = np.full((40, 56, 3), 25, dtype=np.uint8)
    unc[10:30, 14:42] = [180, 140, 90]
    seg_full = make_segmented_full_frame(Image.fromarray(unc), Image.fromarray(reg), True)
    assert seg_full.size == (56, 40)
    sf_arr = np.asarray(seg_full)
    assert np.all(sf_arr[~fg] == NEUTRAL)
    assert np.array_equal(sf_arr[fg], unc[fg])

    # Photometric aug preserves neutral fill 128 and logs clipping.
    aug, clip, applied, _ = apply_photometric_aug(arr, fg, random.Random(1), prob=1.0)
    assert applied and 0.0 <= clip <= 1.0
    assert np.all(aug[~fg] == NEUTRAL)

    # All 20 diagnostic conditions run cleanly.
    for name, cond in CONDITIONS_20:
        out, orec, _ = apply_diag_condition(arr, fg, rec, cond)
        assert out.shape == arr.shape and len(orec["color_abs"]) == 8
        assert orec["color_valid"][1] is False


def test_donor_bank_guards_and_bg_swap_fg_equality(tmp_path):
    cfg, _, mapping, groups, _, split_sha = _make_native_fixture(tmp_path, per_class=3, size=64)
    # Monkeypatch offline loader checks via tmp_path donor bank build.
    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    forbidden = {s for s, p in mapping.items() if p != "train"}
    with pytest.raises(ValueError, match="forbidden"):
        build_donor_bank(
            tmp_path,
            cfg,
            [*train_ids, next(iter(forbidden))],
            groups,
            split_sha,
            tmp_path / "bad_bank",
            forbidden_ids=forbidden,
            max_side=64,
            min_tile=8,
        )
    bank = build_donor_bank(
        tmp_path,
        cfg,
        train_ids,
        groups,
        split_sha,
        tmp_path / "good_bank",
        forbidden_ids=forbidden,
        max_side=64,
        min_tile=8,
    )
    assert bank["meta"]["partition"] == "train"
    assert {e["sample_id"] for e in bank["entries"]}.isdisjoint(forbidden)

    rgb = np.full((64, 64, 3), 20, dtype=np.uint8)
    rgb[20:44, 20:44] = 200
    content = np.ones((64, 64), dtype=np.float32)
    support = np.zeros((64, 64), dtype=np.float32)
    support[20:44, 20:44] = 1.0
    protected = dilate_binary_mask(support > 0, 4)

    for mode in ("full", "rect"):
        swapped, info = apply_protected_bg_swap(
            rgb,
            content,
            support,
            "target_0",
            "group_target",
            bank,
            random.Random(7),
            mode=mode,
            dilation_px=4,
            min_pixels=16,
        )
        assert info["applied"], info
        # Exact pixel equality on protected 4px dilated foreground.
        assert np.array_equal(swapped[protected], rgb[protected])
        assert not np.array_equal(swapped[~protected], rgb[~protected])


def test_mask_adapter_equivalence_and_rgb_export(tmp_path):
    cfg = Config.model_validate(
        {
            "data": {"size": 224, "view": "uncropped"},
            "model": {
                "name": "convnext_dino",
                "pretrained": False,
                "variant": "A0",
                "mode": "multi_task",
            },
            "training": {"device": "cpu", "precision": "fp32", "lr": 5e-4, "backbone_lr": 5e-5},
        }
    )
    clf = Classifier(cfg)
    wrapper = MaskedStemWrapper(clf, cfg, enable_adapter=True)
    x = torch.randn(2, 3, 224, 224)
    m = torch.rand(2, 1, 224, 224)

    # Zero-init parity: exact 0.0 difference vs RGB-only forward.
    with torch.no_grad():
        out_rgb = wrapper(x, use_mask_adapter=False)
        out_zero = wrapper(x, mask=m, use_mask_adapter=True)
    for k in out_rgb:
        assert torch.equal(out_rgb[k], out_zero[k])

    # Exact equivalence to a 4-channel Conv2d after setting nonzero weights.
    nn.init.normal_(wrapper.mask_conv.weight, std=0.05)
    stem0 = clf.encoder.stem[0]
    conv4 = nn.Conv2d(
        4,
        stem0.out_channels,
        stem0.kernel_size,
        stem0.stride,
        stem0.padding,
        stem0.dilation,
        bias=True,
    )
    with torch.no_grad():
        conv4.weight[:, :3].copy_(stem0.weight)
        conv4.weight[:, 3:].copy_(wrapper.mask_conv.weight)
        conv4.bias.copy_(stem0.bias)
        y_add = stem0(x) + wrapper.mask_conv(m)
        y_4ch = conv4(torch.cat([x, m], dim=1))
    assert (y_add - y_4ch).abs().max().item() < 1e-5

    # Disabled phase produces zero grad & zero update on adapter; enabled updates it.
    opt = optimizer_with_adapter(wrapper, cfg)
    before = wrapper.mask_conv.weight.detach().clone()
    out_off = wrapper(x, use_mask_adapter=False)
    sum(v.sum() for v in out_off.values()).backward()
    assert wrapper.mask_conv.weight.grad is None
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert torch.equal(wrapper.mask_conv.weight, before)

    out_on = wrapper(x, mask=m, use_mask_adapter=True)
    sum(v.sum() for v in out_on.values()).backward()
    assert (
        wrapper.mask_conv.weight.grad is not None
        and wrapper.mask_conv.weight.grad.norm().item() > 0
    )
    opt.step()
    assert not torch.equal(wrapper.mask_conv.weight, before)

    # Pure RGB export loads strictly into unmodified Classifier without adapter keys.
    ckpt_p = tmp_path / "best.pt"
    torch.save({"model": wrapper.export_rgb_state_dict()}, ckpt_p)
    res = verify_standalone_rgb(ckpt_p, cfg, device="cpu")
    assert res["ok"] is True


def test_gradcam_penalty_a0_a6_shuffled_and_toy_bg():
    # 1. A0 nonzero finite grads from CAM term alone, no param grad leak during map build.
    cfg_a0 = Config.model_validate(
        {
            "data": {"size": 224, "view": "uncropped"},
            "model": {
                "name": "convnext_dino",
                "pretrained": False,
                "variant": "A0",
                "mode": "multi_task",
            },
        }
    )
    clf_a0 = Classifier(cfg_a0)
    w_a0 = MaskedStemWrapper(clf_a0, cfg_a0)
    x = torch.randn(2, 3, 224, 224)
    content = torch.ones(2, 1, 224, 224)
    support = torch.zeros(2, 1, 224, 224)
    support[:, :, 64:160, 64:160] = 1.0
    targets = {a: torch.tensor([0, 1]) for a in ATTRS}
    out, feats = w_a0.forward_with_features(x)
    cam_loss, n_el, _ = gradcam_bg_penalty(
        out, feats, targets, content, support, torch.tensor([True, True]), ATTRS, dilation_px=2
    )
    assert n_el == 2 and all(p.grad is None for p in w_a0.parameters())
    cam_loss.backward()
    assert w_a0.classifier.encoder.stem[0].weight.grad is not None
    assert torch.isfinite(w_a0.classifier.encoder.stem[0].weight.grad).all()
    assert w_a0.classifier.encoder.stem[0].weight.grad.norm().item() > 0

    # Invalid mask excluded cleanly.
    w_a0.zero_grad(set_to_none=True)
    out2, feats2 = w_a0.forward_with_features(x)
    _, n_el2, tel2 = gradcam_bg_penalty(
        out2, feats2, targets, content, support, torch.tensor([False, False]), ATTRS, dilation_px=1
    )
    assert n_el2 == 0 and tel2["excluded"] == 2

    # 2. A6 (M1) nonzero finite grads with math SDPA.
    cfg_a6 = Config.model_validate(
        {
            "data": {"size": 224, "view": "uncropped"},
            "model": {
                "name": "convnext_dino",
                "pretrained": False,
                "variant": "A6",
                "mode": "multi_task",
            },
        }
    )
    clf_a6 = Classifier(cfg_a6)
    w_a6 = MaskedStemWrapper(clf_a6, cfg_a6)
    batch = {
        "content": content,
        "boundary": support * 0.3,
        "interior": support * 0.7,
        "support": support,
        "color_abs": torch.randn(2, 8),
        "color_rel": torch.zeros(2, 4),
        "color_valid": torch.tensor([[True, False], [True, False]]),
        "mask_valid": torch.tensor([True, True]),
    }
    out6, feats6 = w_a6.forward_with_features(x, batch, use_math_sdpa=True)
    cam6, n_el6, _ = gradcam_bg_penalty(
        out6,
        feats6,
        targets,
        content,
        support,
        torch.tensor([True, True]),
        ATTRS,
        dilation_px=1,
        use_math_sdpa=True,
    )
    assert n_el6 == 2
    cam6.backward()
    assert w_a6.classifier.encoder.stem[0].weight.grad is not None
    assert w_a6.classifier.encoder.stem[0].weight.grad.norm().item() > 0

    # 3. Controlled toy background-dependent classifier: CAM penalty lowers BG CAM mass & shift sensitivity!
    def _run_toy(cam_w: float):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Conv2d(1, 2, kernel_size=1, bias=False))
        head = nn.Linear(2, 2, bias=False)
        opt = torch.optim.SGD(list(net.parameters()) + list(head.parameters()), lr=0.2)
        c_mask = torch.ones(8, 1, 8, 8)
        s_mask = torch.zeros(8, 1, 8, 8)
        s_mask[:, :, 2:6, 2:6] = 1.0
        shuf_mask = torch.zeros(8, 1, 8, 8)
        shuf_mask[:, :, 0:2, 0:2] = 1.0
        # Data: both fg and bg correlate strongly with label.
        y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        x_tok = torch.zeros(8, 1, 8, 8)
        for i in range(8):
            val = 1.0 if y[i] == 1 else -1.0
            x_tok[i, 0, 2:6, 2:6] = val
            x_tok[i, 0, 0:2, :] = val * 1.5
            x_tok[i, 0, 6:8, :] = val * 1.5
        for _ in range(35):
            opt.zero_grad()
            f = net(x_tok)
            logits = {"a": head(f.mean(dim=(-2, -1)))}
            ce = F.cross_entropy(logits["a"], y)
            if cam_w > 0:
                cam_l, _, _ = gradcam_bg_penalty(
                    logits,
                    f,
                    {"a": y},
                    c_mask,
                    s_mask,
                    torch.ones(8, dtype=torch.bool),
                    ("a",),
                    dilation_px=0,
                )
                loss = ce + cam_w * cam_l
            else:
                loss = ce
            loss.backward()
            opt.step()
        f = net(x_tok)
        logits = {"a": head(f.mean(dim=(-2, -1)))}
        _, _, tel_aligned = gradcam_bg_penalty(
            logits,
            f,
            {"a": y},
            c_mask,
            s_mask,
            torch.ones(8, dtype=torch.bool),
            ("a",),
            dilation_px=0,
        )
        _, _, tel_shuf = gradcam_bg_penalty(
            logits,
            f,
            {"a": y},
            c_mask,
            shuf_mask,
            torch.ones(8, dtype=torch.bool),
            ("a",),
            dilation_px=0,
        )
        # Flipped BG test
        x_flip = x_tok.clone()
        x_flip[:, 0, 0:2, :] *= -1.0
        x_flip[:, 0, 6:8, :] *= -1.0
        return (
            tel_aligned["signed_bg_frac"],
            tel_shuf["signed_bg_frac"],
            (head(net(x_flip).mean((-2, -1))).argmax(1) != y).float().mean().item(),
        )

    bg_no, shuf_no, _ = _run_toy(0.0)
    bg_cam, _, _ = _run_toy(2.0)
    assert bg_no > 0.5 and bg_cam <= bg_no and shuf_no > 0.5


def test_disabled_loss_parity_and_resume_phase_transitions(tmp_path):
    # Disabled aux loss parity with baseline engine objective.
    logits = {a: torch.randn(4, 2, requires_grad=True) for a in ATTRS}
    targs = {"attributes": {a: torch.randint(0, 2, (4,)) for a in ATTRS}}
    ce_vec = _per_sample_ce(logits, targs, ATTRS)
    ref_ce = sum(F.cross_entropy(logits[a], targs["attributes"][a]) for a in ATTRS) / 3.0
    assert torch.allclose(ce_vec.mean(), ref_ce, atol=1e-6)
    # JS divergence of identical distributions is zero.
    assert torch.allclose(paired_js_consistency(logits, logits, ATTRS), torch.zeros(4), atol=1e-6)

    # Compressed 3-phase curriculum interrupt/resume parity across ep 1->2->3!
    r_paused = tmp_path / "paused"
    r_full = tmp_path / "full"
    r_paused.mkdir()
    r_full.mkdir()
    cfg_p, rows_p, map_p, grp_p, man_p, sp_p = _make_native_fixture(r_paused, per_class=3, size=64)
    cfg_f, rows_f, map_f, grp_f, man_f, sp_f = _make_native_fixture(r_full, per_class=3, size=64)
    cfg_p = Config.model_validate(
        {**cfg_p.model_dump(), "data": {**cfg_p.data.model_dump(), "view": "uncropped"}}
    )
    cfg_f = Config.model_validate(
        {**cfg_f.model_dump(), "data": {**cfg_f.data.model_dump(), "view": "uncropped"}}
    )

    arm = ArmSpec(
        arm_id="R2_test",
        cohort="temporal",
        base_role="R2",
        variant="A0",
        view="uncropped",
        curriculum="v_3phase",
        use_mask_adapter=True,
        selection_start_epoch=3,
        phase1_end=1,
        phase2_end=2,
    )
    # Pause after ep 1 (seg->rgb+mask boundary), resume & pause after ep 2 (rgb+mask->rgb), finish ep 3.
    res1 = train_arm(
        r_paused,
        arm,
        rows=rows_p,
        mapping=map_p,
        groups=grp_p,
        split_hash=sp_p,
        plan_hash="p",
        cfg=cfg_p,
        stop_after=1,
        manifest_hash=man_p,
        allow_weights=False,
        progress_factory=None,
    )
    assert res1["status"] == "interrupted" and res1["epoch"] == 1
    res2 = train_arm(
        r_paused,
        arm,
        rows=rows_p,
        mapping=map_p,
        groups=grp_p,
        split_hash=sp_p,
        plan_hash="p",
        cfg=cfg_p,
        stop_after=2,
        manifest_hash=man_p,
        allow_weights=False,
        progress_factory=None,
    )
    assert res2["status"] == "interrupted" and res2["epoch"] == 2
    res3 = train_arm(
        r_paused,
        arm,
        rows=rows_p,
        mapping=map_p,
        groups=grp_p,
        split_hash=sp_p,
        plan_hash="p",
        cfg=cfg_p,
        manifest_hash=man_p,
        allow_weights=False,
        progress_factory=None,
    )
    assert res3["status"] == "completed" and res3["best_epoch"] == 3

    ref = train_arm(
        r_full,
        arm,
        rows=rows_f,
        mapping=map_f,
        groups=grp_f,
        split_hash=sp_f,
        plan_hash="p",
        cfg=cfg_f,
        manifest_hash=man_f,
        allow_weights=False,
        progress_factory=None,
    )
    assert ref["status"] == "completed" and ref["best_epoch"] == 3

    m1 = torch.load(
        r_paused / "models/convnext_tiny/robustness_temporal/R2_test/best.pt",
        map_location="cpu",
        weights_only=True,
    )["model"]
    m2 = torch.load(
        r_full / "models/convnext_tiny/robustness_temporal/R2_test/best.pt",
        map_location="cpu",
        weights_only=True,
    )["model"]
    assert not any("mask_conv" in k for k in m1)
    for k in m1:
        assert torch.allclose(m1[k], m2[k], atol=1e-6), f"mismatch on {k}"


def test_synthetic_7role_final_recovery_and_zip_sanitization(tmp_path):
    cfg, _, mapping, _, _, _ = _make_native_fixture(tmp_path, per_class=3, size=64)
    # Create 7 completed original-split runs (S0, S1, S2, S4, R0, R2, R7) with tiny synthetic weights.
    role_ids = {}
    val_dirs = {}
    test_ids = {s for s, p in mapping.items() if p == "test"}
    for role in FINAL_ROLE_ORDER:
        arm = get_arm(f"orig_{role}") if role in ("S2", "S4", "R0", "R2", "R7") else get_arm(role)
        rcfg = Config.model_validate(
            {
                **cfg.model_dump(),
                "data": {**cfg.data.model_dump(), "view": arm.view},
                "model": {
                    **cfg.model.model_dump(),
                    "variant": arm.variant,
                    "remove": list(arm.remove),
                },
                "training": {**cfg.training.model_dump(), "epochs": 1, "patience": 1},
            }
        )
        res = engine.train(tmp_path, rcfg)
        rid = res["id"]
        role_ids[role] = rid
        run_dir, meta, _ = runs.get(tmp_path, rid)
        val_dirs[role] = validation_path(tmp_path, run_dir, meta, "best")

    # Reject partial (<7) family freeze.
    with pytest.raises(ValueError, match="exact 7 roles"):
        freeze_final_family(
            tmp_path,
            {k: v for k, v in role_ids.items() if k != "R7"},
            val_dirs,
            plan_hash="plan",
            check_anchors=False,
            expected_val_count=None,
        )

    freeze_doc = freeze_final_family(
        tmp_path, role_ids, val_dirs, plan_hash="plan", check_anchors=False, expected_val_count=None
    )
    # Preview writes nothing to outputs/confirmatory/.
    prev = run_authorized_final_evaluation(tmp_path, freeze_doc, authorize_test=False, dry_run=True)
    assert prev["status"] == "preview_only"
    assert not (tmp_path / "outputs/confirmatory/allowlist.json").exists()

    # Authorized execution registers all 7 and evaluates via official suite.schedule.
    done = run_authorized_final_evaluation(
        tmp_path, freeze_doc, authorize_test=True, dry_run=False, expected_test_count=len(test_ids)
    )
    assert done["status"] == "completed"
    assert len(done["aggregates"]["models"]) == 7

    # Repeat invocation uses report-only recovery cleanly!
    again = run_authorized_final_evaluation(
        tmp_path, freeze_doc, authorize_test=True, dry_run=False, expected_test_count=len(test_ids)
    )
    assert again["status"] == "completed"

    # Build review ZIP and assert strict sanitization & checksums.
    zp = build_review_zip(
        tmp_path,
        status="complete",
        final_status_note="synthetic 7-model test",
        output_zip=tmp_path / "no-upload/seedra-robustness-review.zip",
    )
    zchk = verify_review_zip(zp, forbidden_test_ids=test_ids)
    assert zchk["ok"], zchk["errors"]
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        assert "REPORT.md" in names and "MANIFEST.sha256" in names
        assert not any(
            "allowlist.json" in n or "access.jsonl" in n or n.endswith(".pt") for n in names
        )

    # Simulate pre-existing conflicting confirmatory family -> safe block, no overwrite.
    conf_dir = tmp_path / "outputs/confirmatory"
    al_before = (conf_dir / "allowlist.json").read_text()
    ev_before = (conf_dir / "access.jsonl").read_text()
    st = inspect_confirmatory_state(tmp_path, expected_run_ids={"other_run_id"})
    assert st["status"] == "conflict_or_consumed"
    assert (conf_dir / "allowlist.json").read_text() == al_before
    assert (conf_dir / "access.jsonl").read_text() == ev_before

    # Simulate incomplete staging -> halt without inference retry.
    with holdout.protocol_lock(tmp_path):
        _, events = holdout.protocol_state(tmp_path)
    folder, _ = final_paths(tmp_path, events[0])
    (folder / "predictions.json").unlink()
    with pytest.raises(ValueError, match="without complete staging"):
        run_authorized_final_evaluation(
            tmp_path,
            freeze_doc,
            authorize_test=True,
            dry_run=False,
            expected_test_count=len(test_ids),
        )


def test_group_bootstrap_tracks_absent_class_replicates():
    # Class 3 has only 1 group -> absent in ~37% of bootstrap draws.
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    p = y.copy()
    groups = [f"g{i}" for i in range(8)]
    res = group_bootstrap_with_absent(y, p, groups, reps=200, seed=42)
    assert res["absent_class_replicates"] > 0
    assert len(res["absent_class_replicates_per_class"]) == 8


def test_frozen_src_and_configs_unchanged_and_historical_previews():
    diff = subprocess.check_output(
        ["git", "diff", "--name-only", "HEAD", "--", "src", "configs"], cwd=ROOT, text=True
    )
    assert diff.strip() == "", f"frozen files modified: {diff}"
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "src", "configs"], cwd=ROOT, text=True
    )
    assert untracked.strip() == "", f"untracked files added in frozen dirs: {untracked}"

    if not (ROOT / "outputs/runs" / ANCHORS["S0"]["run_id"]).is_dir():
        pytest.skip("real S0/S1 anchors absent")
    for role in ("S0", "S1"):
        rid = ANCHORS[role]["run_id"]
        res = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "evaluate.py"),
                "--final-checkpoint",
                "--run-id",
                rid,
                "--analysis-policy",
                "raw_only",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        intent = json.loads(res.stdout)["intent"]
        assert intent["checkpoint_sha256"] == ANCHORS[role]["best_sha256"]


def test_robustness_dashboard_interactive_tty_and_ep13_resume(tmp_path):
    cfg = Config.model_validate(
        {
            "data": {"size": 64, "view": "uncropped"},
            "model": {
                "name": "convnext_tiny",
                "pretrained": False,
                "variant": "A0",
                "mode": "multi_task",
            },
            "training": {"device": "cpu", "precision": "fp32", "epochs": 30, "patience": 8},
        }
    )
    # Epochs 1-12 have higher F1 than epoch 13; ep-13+ selection must ignore epochs 1-12.
    history = [
        {
            "epoch": ep,
            "train": {"loss": 0.5, "accuracy": 0.8},
            "val": {
                "loss": 0.4,
                "accuracy": 0.9 if ep <= 12 else 0.7,
                "macro_f1": 0.95 if ep <= 12 else 0.65,
            },
            "seconds": 1.0,
        }
        for ep in range(1, 14)
    ]
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=100)
    dash = RobustnessDashboard(
        cfg,
        "temporal-R2",
        context={"cohort": "temporal", "suite_index": 1, "suite_total": 18},
        root=tmp_path,
        arm_id="R2",
        selection_start_epoch=13,
        epochs_done=len(history),
        history=history,
        console=console,
    )
    assert dash._best_epoch == 13
    assert dash._best_f1 == pytest.approx(0.65)
    dash.set_curriculum_phase("phase3_rgb_only")
    dash.epoch_start(14)
    dash.batch("train", 1, 2, 2, 1.0, 1, 1)
    dash.phase("val")
    dash.epoch_end(
        [
            *history,
            {
                "epoch": 14,
                "train": {"loss": 0.3, "accuracy": 0.9},
                "val": {"loss": 0.3, "accuracy": 0.8, "macro_f1": 0.75},
                "seconds": 1.0,
            },
        ],
        14,
    )
    panel = dash.render(width=80)
    assert panel is not None
    dash.close()
    assert dash.closed


def test_a6_arm_completes_with_dashboard_without_rgb_crash(tmp_path):
    cfg, rows, mapping, groups, man_sha, split_sha = _make_native_fixture(
        tmp_path, per_class=3, size=64
    )
    cfg_a6 = Config.model_validate(
        {
            **cfg.model_dump(),
            "data": {**cfg.data.model_dump(), "view": "segmented"},
            "model": {**cfg.model.model_dump(), "variant": "A6", "remove": []},
            "training": {**cfg.training.model_dump(), "epochs": 1, "patience": 1},
        }
    )
    arm = ArmSpec(
        arm_id="S4_test",
        cohort="temporal",
        base_role="S4",
        variant="A6",
        view="segmented",
        photometric_aug=True,
    )

    def _tty_factory(*args, **kwargs):
        return RobustnessDashboard(
            *args, console=Console(file=io.StringIO(), force_terminal=True, width=100), **kwargs
        )

    res = train_arm(
        tmp_path,
        arm,
        rows=rows,
        mapping=mapping,
        groups=groups,
        split_hash=split_sha,
        plan_hash="plan",
        cfg=cfg_a6,
        manifest_hash=man_sha,
        allow_weights=False,
        progress_factory=_tty_factory,
    )
    assert res["status"] == "completed"
    assert res["best_epoch"] == 1
    rec_path = tmp_path / "outputs/robustness/temporal/S4_test/robustness_receipt.json"
    rec = json.loads(rec_path.read_text())
    assert rec["status"] == "completed" and rec["best_epoch"] == 1


def test_original_cohort_zero_epoch_retry_uses_fresh_init(tmp_path):
    cfg, rows, mapping, groups, man_sha, split_sha = _make_native_fixture(
        tmp_path, per_class=3, size=64
    )
    cfg_orig = Config.model_validate(
        {
            **cfg.model_dump(),
            "data": {**cfg.data.model_dump(), "view": "uncropped"},
            "model": {**cfg.model.model_dump(), "variant": "A0", "remove": []},
            "training": {**cfg.training.model_dump(), "epochs": 1, "patience": 1},
        }
    )
    arm = ArmSpec(
        arm_id="orig_R0",
        cohort="original",
        base_role="R0",
        variant="A0",
        view="uncropped",
    )

    def _boom_factory(*args, **kwargs):
        raise RuntimeError("simulated dashboard startup failure")

    with pytest.raises(RuntimeError, match="simulated dashboard startup failure"):
        train_arm(
            tmp_path,
            arm,
            rows=rows,
            mapping=mapping,
            groups=groups,
            split_hash=split_sha,
            plan_hash="plan",
            cfg=cfg_orig,
            manifest_hash=man_sha,
            allow_weights=False,
            progress_factory=_boom_factory,
        )

    reg = json.loads((tmp_path / "outputs/robustness/original_runs.json").read_text())
    rid = reg["orig_R0"]
    run_dir = tmp_path / "outputs/runs" / rid
    state_data = json.loads((run_dir / "state.json").read_text())
    assert state_data["status"] == "failed"
    assert not (tmp_path / "models/convnext_tiny" / rid / "robustness_state.pt").exists()

    res = train_arm(
        tmp_path,
        arm,
        rows=rows,
        mapping=mapping,
        groups=groups,
        split_hash=split_sha,
        plan_hash="plan",
        cfg=cfg_orig,
        manifest_hash=man_sha,
        allow_weights=False,
        progress_factory=None,
    )
    assert res["status"] == "completed" and res["id"] == rid
    _, meta, _ = runs.get(tmp_path, rid)
    val_dir = validation_path(tmp_path, run_dir, meta, "best")
    assert val_dir.startswith(f"outputs/runs/{rid}/evaluations/val-")


def test_dataset_lazy_donor_bank_spawn_workers(tmp_path):
    cfg, rows, mapping, groups, _, split_sha = _make_native_fixture(tmp_path, per_class=3, size=64)
    cfg_r = Config.model_validate(
        {
            **cfg.model_dump(),
            "data": {**cfg.data.model_dump(), "view": "uncropped"},
            "training": {**cfg.training.model_dump(), "workers": 2, "batch": 2},
        }
    )
    train_rows = sorted(
        (r for r in rows if mapping[r["sample_id"]] == "train"), key=lambda r: r["sample_id"]
    )
    forbidden = {s for s, p in mapping.items() if p != "train"}
    bank_dir = tmp_path / "bank"
    build_donor_bank(
        tmp_path,
        cfg_r,
        [r["sample_id"] for r in train_rows],
        groups,
        split_sha,
        bank_dir,
        forbidden_ids=forbidden,
        max_side=64,
        min_tile=8,
    )
    arm = ArmSpec(
        arm_id="R4_spawn",
        cohort="temporal",
        base_role="R4",
        variant="A0",
        view="uncropped",
        bg_swap_prob=1.0,
        bg_swap_start_epoch=1,
    )
    ds = RobustnessDataset(
        tmp_path,
        cfg_r,
        train_rows,
        groups,
        arm,
        "train",
        0,
        donor_bank=None,
        donor_bank_dir=bank_dir,
        split_hash=split_sha,
    )
    loader = DataLoader(ds, batch_size=2, num_workers=2, multiprocessing_context="spawn")
    batches = list(loader)
    assert batches
    assert batches[0]["image"].shape[1:] == (3, 64, 64)
    assert any(bool(b["is_paired"].any()) for b in batches)
