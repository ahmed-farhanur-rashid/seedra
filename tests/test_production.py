"""Post-verification authorization and offline integration, using private-data-free fixtures."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import pytest
import yaml
from PIL import Image

from seedra.config import load
from seedra.crop import localization
from seedra.data import native, offline, production
from seedra.data.manifest import audit
from seedra.data.splits import make_split, read_split
from seedra.schema import file_hash, fingerprint, publish_json
from seedra.segmentation import candidates, methods, routing

ROOT = Path(__file__).resolve().parents[1]


def test_authorization_scope_and_live_sources(tmp_path):
    record = production.approval(ROOT)
    assert record["retrospective_pass"] is False
    bound = record["bindings"]
    seg = bound["segmentation"]
    assert bound["crop_validation"]["decision"] == seg["decision"] == "FAIL"
    assert seg["candidate"]["name"] == "fragment_individual"
    assert seg["implementation"] == candidates.implementation()
    assert seg["configuration"] == file_hash(ROOT / "configs/segmentation.yaml")
    assert seg["small"]["files"] == methods.SAM_FILES
    assert seg["large"] == candidates.pins()
    policy = bound["preprocessing"]
    assert policy["localization"] == localization.implementation()
    assert policy["native"] == file_hash(Path(native.__file__))
    assert policy["writer"] == file_hash(Path(offline.__file__))
    assert policy["crop_margin"] == 0.10
    cfg = load(ROOT, experiment="configs/experiments/native.yaml")
    with pytest.raises(ValueError, match="specific"):
        production.protocol(ROOT, cfg, "wrong", bound["dataset"]["split"], "demo")
    with pytest.raises(ValueError, match="receipts"):
        production.protocol(
            ROOT,
            cfg,
            bound["dataset"]["manifest"],
            bound["dataset"]["split"],
            "demo",
            published={"cached_predictions": {}},
        )
    seg["decision"] = "PASS"
    publish_json(tmp_path / "configs/production/research_v2.json", record)
    with pytest.raises(ValueError, match="authorization"):
        production.approval(tmp_path)


def test_all_native_configurations():
    for spec, count in (("staged", 38), ("available", 23)):
        plan = yaml.safe_load((ROOT / f"configs/experiments/{spec}.yaml").read_text())
        resolved = [
            load(
                ROOT,
                entry["model_preset"],
                entry["config"],
                [*entry["overrides"], f"training.seed={seed}"],
            )
            for entry in plan["entries"]
            for seed in entry.get("seeds", plan["seeds"])
        ]
        assert len(resolved) == count
        assert all(
            cfg.data.cache_version == production.CACHE and cfg.data.view in native.VIEWS
            for cfg in resolved
        )
        assert {cfg.data.size for cfg in resolved} == {384, 512}


def test_approved_builder_interrupt_resume_and_verify(project, monkeypatch):
    root, cfg = project
    cfg.data.cache_version = production.CACHE
    cfg.data.view = "segmented"
    audit(root, cfg)
    make_split(root, cfg)
    rows, mapping, manifest, split = read_split(root, cfg)
    # Substitute the private evidence and assignment with an isolated 40-image fixture.
    cfg.split.kind = "frozen"
    monkeypatch.setattr(offline, "read_split", lambda *_: (rows, mapping, manifest, split))
    record = production.approval(ROOT)
    bound = record["bindings"]
    bound["dataset"].update(manifest=manifest, split=split)
    bound["segmentation"]["predictions"] = fingerprint({})
    monkeypatch.setattr(production, "APPROVAL", fingerprint(record))
    publish_json(root / "configs/production/research_v2.json", record)
    publish_json(root / offline.BASE / "selection.json", {})
    monkeypatch.setattr(production, "prediction_receipts", lambda *_: {})
    monkeypatch.setattr(production, "bindings", lambda *_: bound)
    monkeypatch.setattr(production, "check_archives", lambda *_: None)
    folder = offline.record_dir(root, production.CACHE)
    with pytest.raises(ValueError, match="authorization"):
        offline.freeze(root, cfg, device="cuda")
    with pytest.raises(ValueError, match="cuda"):
        offline.freeze(root, cfg, authorization=production.VERSION)
    args = {"authorization": production.VERSION, "device": "cuda"}
    preview = offline.freeze(root, cfg, dry=True, **args)
    assert not folder.exists()
    frozen = offline.freeze(root, cfg, **args)
    assert preview["protocol_sha256"] == frozen["protocol_sha256"]
    assert frozen["box_decision"] == frozen["verification_decision"] == "FAIL"
    assert frozen == offline.freeze(root, cfg, **args)
    with monkeypatch.context() as patch:
        patch.setattr(production, "bindings", lambda *_: dict(bound, changed=True))
        with pytest.raises(ValueError, match="differs from research"):
            offline.process(root, cfg, "build", device="cuda")
    with pytest.raises(ValueError, match="device"):
        offline.process(root, cfg, "build", device="cpu")

    proposal = np.zeros((32, 48), bool)
    proposal[8:24, 9:38] = True
    mask = proposal.copy()
    mask[:, 24:] = False

    def anchor(raw, view):
        return proposal if raw.getpixel((10, 10))[1] else None

    monkeypatch.setattr(routing, "localize", anchor)
    monkeypatch.setattr(routing, "companion", lambda *_: None)

    class Small:
        def image(self, image):
            pass

        def segment(self, p):
            return mask

    monkeypatch.setattr(
        candidates,
        "model_for",
        lambda *_: routing.Cascade(Small, lambda: pytest.fail("unexpected Large")),
    )
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise InterruptedError

        patch.setattr(offline, "publish_json", interrupt)
        with pytest.raises(InterruptedError):
            offline.process(root, cfg, "build", device="cuda")
    orphan = next((root / "data/preprocessed/cropped").rglob("*.png"))
    inode = orphan.stat().st_ino
    assert not (folder / "index.json").exists()
    assert (
        offline.process(root, cfg, "build", device="cuda", sample_per_class=1)["training_sample"]
        == 8
    )
    built = offline.process(root, cfg, "build", workers=2, device="cuda")
    assert (built["images"], built["fallbacks"]) == (40, 8)
    assert orphan.stat().st_ino == inode
    with pytest.raises(ValueError, match="verification"):
        offline.load_index(root, cfg)
    assert offline.process(root, cfg, "verify", workers=2) == built
    index = offline.load_index(root, cfg)
    assert index["records"].keys() == mapping.keys()
    for row in rows:
        img, regions, details = offline.read_sample(root, cfg, row, index)
        assert details["partition"] == mapping[row["sample_id"]]
        if row["relative_path"].endswith("/0.png"):
            assert details["crop_fallback"] == "no_valid_localization"
            assert img.size == (48, 32) and np.all(np.asarray(img) == 128)
            assert not np.any(regions) and details["color_valid"] == [False, False]
        else:
            assert details["box"] == [6, 5, 41, 27] and not details["crop_fallback"]
            assert img.size == regions.size == (35, 22)
            assert np.array_equal(np.asarray(regions) > 0, mask[5:27, 6:41])
            assert (np.asarray(img)[:, 18:] == 128).all()
    protocol = folder / "protocol.json"
    protocol.write_text(json.dumps(dict(json.loads(protocol.read_text()), crop_margin=0.11)))
    with pytest.raises(ValueError, match="published research"):
        offline.process(root, cfg, "verify")


def test_cached_replay_coordinates_and_descriptor_verification(tmp_path, monkeypatch):
    rng = np.random.default_rng(325)
    image = Image.fromarray(rng.integers(0, 256, (615, 1127, 3), dtype=np.uint8))
    view = offline.comparison_image(image)
    proposal = np.zeros((view.height, view.width), bool)
    proposal[42:274, 126:427] = True
    mask = proposal.copy()
    mask[:, 272:] = False
    mask[120:248, 480:521] = True
    bg = offline.background_region(np.asarray(view), mask)
    for name, plane in (("mask", mask), ("bg", bg)):
        Image.fromarray(plane).save(tmp_path / f"{name}.png")
    info = {"route": "small_refined+small", "device": "cuda", "pixels": int(mask.sum())}
    monkeypatch.setattr(candidates, "checked", lambda *_: (tmp_path, info))
    monkeypatch.setattr(routing, "localize", lambda *_: proposal)
    p = {
        "recipe": "fake",
        "cohort": "fixture",
        "cached_predictions": {"id": fingerprint(info)},
        "inference_device": "cuda",
    }
    args = (tmp_path, p, {"sample_id": "id", "sha256": "fixture"})
    tail = (image, image, None, None, Lock())
    with pytest.raises(ValueError, match="confirmatory"):
        offline.research_views(*args, "test", *tail)
    images, record, route = offline.research_views(*args, "val", *tail)
    assert route == info["route"]
    assert record["box"] == list(
        native.padded_box(native.resize_mask(proposal | mask, (615, 1127)))
    )
    planes = [np.asarray(images[k]) for k in ("support", "background", "regions")]
    offline.verify_research_views(image, image, *planes, record)
    with pytest.raises(ValueError, match="descriptors"):
        offline.verify_research_views(image, image, *planes, dict(record, color_abs=[0.0] * 8))
    changed = planes[-1].copy()
    changed[changed == 2] = 1
    with pytest.raises(ValueError, match="regions"):
        offline.verify_research_views(image, image, *planes[:2], changed, record)
    info["route"] = "changed"
    with pytest.raises(ValueError, match="receipt"):
        offline.research_views(*args, "val", *tail)


def test_synthetic_profile_schedule(monkeypatch):
    from torch import nn

    from seedra.config import Config
    from seedra.models import profile
    from seedra.training import engine

    cfg = Config.model_validate({"data": {"size": 64}, "training": {"accumulation": 3, "batch": 2}})
    calls = []

    def stub(model, batches, cfg, weights, optimizer):
        calls.append(len(batches))
        assert batches[0]["image"].shape == (2, 3, 64, 64)
        return {
            "optimizer_steps": len(batches) // 3,
            "samples": len(batches) * 2,
            "peak_cuda_bytes": None,
        }

    monkeypatch.setattr(profile, "Classifier", lambda *args, **kwargs: nn.Linear(2, 2))
    monkeypatch.setattr(engine, "epoch_pass", stub)
    result = profile.training_profile(cfg)
    assert calls == [3, 6] and result["measured_updates"] == 2
    assert result["peak_allocated_bytes"] is None and result["samples_per_second"] > 0
