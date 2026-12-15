"""Synthetic crop geometry, blinded records and fail-closed protocol tests."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from seedra.crop import localization, regression, reviewer, study
from seedra.data import native
from seedra.schema import fingerprint


def test_native_union_preserves_support_and_descriptors(tmp_path):
    rgb = np.random.default_rng(2).integers(0, 256, (153, 247, 3), dtype=np.uint8)
    im = Image.fromarray(rgb)
    primary = np.zeros((51, 82), bool)
    primary[15:30, 21:50] = True
    mask = np.zeros_like(primary)
    mask[15:30, 18:25] = True
    mask[18:27, 29:32] = True
    bg = np.zeros_like(primary)
    bg[:8, :10] = True
    originals = [p.copy() for p in (primary, mask, bg)]
    before, details = native.make_views(im, mask, bg, "")
    after, record = localization.make_views(im, primary, mask, bg, "")
    expected = native.padded_box(native.resize_mask(primary | mask, rgb.shape[:2]))
    assert record["box"] == list(expected) and record["box"] != details["box"]
    for k, v in details.items():
        if k != "box":
            assert record[k] == v
    for k in ("uncropped", "support", "regions", "background"):
        np.testing.assert_array_equal(before[k], after[k])
    x, y, r, b = expected
    assert after["cropped"].size == after["segmented"].size == (r - x, b - y)
    fg = np.array(after["support"])
    for key in ("cropped", "segmented"):
        path = tmp_path / (key + ".png")
        after[key].save(path)
        with Image.open(path) as img:
            expected_pixels = rgb if key == "cropped" else np.where(fg[..., None], rgb, 128)
            np.testing.assert_array_equal(img, expected_pixels[y:b, x:r])
    for orig, plane in zip(originals, (primary, mask, bg), strict=True):
        np.testing.assert_array_equal(orig, plane)


def test_crop_policy_and_fallback():
    proposal = np.zeros((60, 100), bool)
    proposal[1:19, 1:32] = True
    mask = np.zeros_like(proposal)
    mask[8:15, 24:42] = True
    assert localization.locate(proposal, mask, mask.shape).box == (0, 0, 47, 24)
    for p, m in [(None, None), (None, mask), (np.zeros_like(mask), mask), (proposal, None)]:
        crop = localization.locate(p, m, (100, 120))
        assert crop.box == (0, 0, 120, 100) and crop.fallback
    with pytest.raises(ValueError):
        localization.locate(proposal, mask[:30], mask.shape)
    im = Image.new("RGB", (100, 60), "red")
    planes, record = localization.make_views(im, None, None, np.zeros_like(mask), "missing")
    assert record["box"] == [0, 0, 100, 60] and record["crop_fallback"]
    assert np.all(np.asarray(planes["segmented"]) == 128)
    assert np.array_equal(planes["cropped"], im)
    result = regression.compare(proposal, mask, proposal | mask, (120, 200))
    assert result["old"]["containment"] < 1 and result["union"]["containment"] == 1


def test_infer_preserves_frozen_route(monkeypatch):
    p = np.zeros((48, 60), bool)
    p[5:35, 10:48] = True
    mask = p.copy()
    mask[:, 32:] = False
    view = Image.new("RGB", (60, 48))
    monkeypatch.setattr(localization.routing, "localize", lambda raw, v: p)
    monkeypatch.setattr(localization.routing, "companion", lambda rgb, primary: None)
    small = SimpleNamespace(image=lambda image: None, segment=lambda primary: mask)
    net = localization.routing.Cascade(lambda: small, lambda: pytest.fail("unexpected rescue"))
    variant = SimpleNamespace(name="fragment_individual", model="cascade", prompt="individual")
    primary, result, route = localization.infer(view, view, variant, net)
    assert primary is p and result is mask and route == "small_refined"


def synthetic():
    index = {"split": "demo", "fingerprint": "demo", "cases": [{"id": "old", "group": "old-group"}]}

    def entry(i, g, part="val"):
        return {
            "group": g,
            "partition": part,
            "joint": i % 8,
            "sha256": "test",
            "width": "150",
            "height": "100",
        }

    pool = {f"r{i}": entry(i, str(i)) for i in range(64)}
    pool.update(
        {
            "dup": entry(0, "0"),
            "neighbor": entry(0, "old-group"),
            "train": entry(0, "train", "train"),
            "holdout": entry(0, "never", "test"),
            "4d8166ebfoo": entry(0, "known"),
            "related": entry(0, "known"),
        }
    )
    return index, pool


def test_sampling_and_approval(monkeypatch, tmp_path):
    index, pool = synthetic()
    queue = study.assignment(pool, index)
    assert queue == study.assignment(dict(reversed(pool.items())), index)
    assert len({c["group"] for c in queue}) == len(queue) == 64
    assert Counter(c["joint"] for c in queue) == dict.fromkeys(range(8), 8)
    assert {c["group"] for c in queue} == set(map(str, range(64)))
    monkeypatch.setattr(study, "historical", lambda root: (None, index, {}))
    plan = {"version": "demo"}
    monkeypatch.setattr(study, "proposal", lambda *args: plan)
    monkeypatch.setattr(
        study, "development", lambda _: pytest.fail("pool accessed without approval")
    )
    assert study.prepare(tmp_path)["cohort_locked"] is False
    with pytest.raises(ValueError):
        study.prepare(tmp_path, "bad")
    with pytest.raises(ValueError):
        study.score(tmp_path)
    assert not study.directory(tmp_path).exists()
    monkeypatch.setattr(study, "development", lambda root: (pool, "demo"))
    study.prepare(tmp_path, fingerprint(plan))
    assert study.load(tmp_path)[1]["cases"] == queue
    plan["version"] = "changed"
    with pytest.raises(ValueError):
        study.load(tmp_path)


def test_strict_edges():
    crop = localization.Crop((10, 10, 90, 90))
    assert study.evaluate_box(crop, [10, 10, 90, 90], [100, 100])["contained"]
    for box in ([9, 10, 90, 90], [10, 10, 91, 90], [10, 9, 90, 90], [10, 10, 90, 91]):
        assert not study.evaluate_box(crop, box, [100, 100])["contained"]
    for bad in ([0, 0, 0, 2], [-1, 0, 2, 5], [1, 0, 180, 10], [True, 2, 4, 5], [0, 1, 3.2, 5]):
        with pytest.raises(ValueError):
            study.evaluate_box(crop, bad, [100, 100])


def test_blind_seal_and_separate_decision(tmp_path, monkeypatch):
    index, pool = synthetic()
    manifest = {"cases": study.assignment(pool, index), "protocol_sha256": "synthetic"}
    plan = {
        "historical_verification": "FAIL",
        "segmentation_quality_gates": {"iou": True},
        "criteria": {"required_entire_boxes": 64, "allowed_localization_fallbacks": 0},
    }
    monkeypatch.setattr(study, "load", lambda root: (tmp_path, manifest, pool, plan))
    monkeypatch.setattr(study.candidates, "model_for", lambda *a: pytest.fail("early model"))
    with pytest.raises(ValueError, match="64"):
        study.score(tmp_path)
    assert not (tmp_path / "sealed.json").exists()
    payload = {"verified": True, "reviewer": "synthetic", "parent": None, "box": [25, 30, 75, 70]}
    for c in manifest["cases"]:
        reviewer.save(tmp_path, manifest, c, payload)
    with pytest.raises(ValueError, match="stale"):
        reviewer.save(tmp_path, manifest, c, payload)
    parent = fingerprint(reviewer.history(tmp_path, manifest, c))
    reviewer.save(tmp_path, manifest, c, dict(payload, parent=parent))
    monkeypatch.setattr(study, "photo", lambda *a: (Image.new("RGB", (150, 100)), None))
    variant = SimpleNamespace(name=study.METHOD)
    monkeypatch.setattr(study.candidates, "plan", lambda _: SimpleNamespace(candidates=[variant]))
    monkeypatch.setattr(study.candidates, "model_for", lambda *a: None)
    mask = np.zeros((100, 150), bool)
    mask[30:70, 25:75] = True
    monkeypatch.setattr(localization, "infer", lambda *a: (mask, mask, "test"))
    result = study.score(tmp_path)
    assert study.score(tmp_path) == result
    assert result["independent_crop_validation"] == "PASS"
    assert result["historical_verification"] == "FAIL" and result["production_authorized"] is False
    with pytest.raises(ValueError, match="sealed"):
        reviewer.save(tmp_path, manifest, c, payload)
    rows = study.read(tmp_path / "score/results.json")["cases"]
    rows[0]["fallback"] = "missing"
    assert study.assessment(rows, plan)["independent_crop_validation"] == "FAIL"
    rows[0].update(fallback="", contained=False)
    assert study.assessment(rows, plan)["independent_crop_validation"] == "FAIL"
    (tmp_path / "score/results.json").write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        study.score(tmp_path)
