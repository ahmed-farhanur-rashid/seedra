import json

import numpy as np
import pytest
from PIL import Image

from seedra.segmentation import benchmark
from seedra.segmentation.benchmark import export_views, read_mask, save_mask, scores
from seedra.segmentation.methods import background_region
from seedra.segmentation.review import confirm, rasterize, reference


def test_binary_correction_order_and_preview():
    size = (21, 11)
    base = np.zeros((11, 21), bool)
    base[1:9, 4:12] = True
    original = base.copy()
    polygon = [[0.4, 0.3], [0.8, 0.3], [0.8, 0.7], [0.4, 0.7]]
    patch = np.zeros_like(base)
    patch[3:8, 8:17] = True
    add = {"mode": "include", "points": polygon}
    erase = {"mode": "exclude", "points": polygon}
    for regions, expected in (
        ([add], original | patch),
        ([erase], original & ~patch),
        ([erase, add], original | patch),
        ([add, erase], original & ~patch),
        ([erase, erase], original & ~patch),
    ):
        for preview in (True, False):
            actual = rasterize(regions, size, base, preview=preview)
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(base, original)
    assert not rasterize([add, erase], size, preview=True).any()
    with pytest.raises(ValueError, match="specimen and background"):
        rasterize([add, erase], size)


def test_scores_and_background():
    mask = np.zeros((128, 192), bool)
    mask[33:77, 64:96] = True
    rgb = np.full((*mask.shape, 3), 60, np.uint8)
    rgb[mask] = (230, 130, 70)
    bg = background_region(rgb, mask)
    assert bg.any() and not (bg & mask).any() and bg.sum() % 256 == 0
    perfect = scores(mask, mask, bg)
    assert all(perfect[k] == 1 for k in ("iou", "dice", "recall", "boundary_f1"))
    assert perfect["contaminated_tiles"] == 0
    other = np.zeros_like(mask)
    other[16:32, 16:32] = True
    wrong = scores(other, mask, mask | bg)
    assert wrong["catastrophic"] and wrong["iou"] == 0 and wrong["bg_contaminated"] == mask.sum()
    missing = scores(np.zeros_like(mask), mask, np.zeros_like(mask))
    assert missing["fallback"] and missing["recall"] == missing["boundary_f1"] == 0


def test_original_crop_and_failure(tmp_path):
    rng = np.random.default_rng(12)
    rgb = rng.integers(0, 256, (95, 149, 3), dtype="uint8")
    original = Image.fromarray(rgb)
    mask = np.zeros((48, 75), bool)
    mask[12:35, 20:45] = True
    bg = np.zeros_like(mask)
    for idx, chosen in enumerate((mask, None)):
        dest = tmp_path / str(idx)
        dest.mkdir()
        x, y, right, bottom = export_views(dest, original, chosen, bg)
        assert np.array_equal(np.asarray(Image.open(dest / "crop.png")), rgb[y:bottom, x:right])
        assert Image.open(dest / "isolated.png").size == (512, 512)
        if chosen is None:
            assert (x, y, right, bottom) == (0, 0, 149, 95)
            assert not read_mask(dest / "mask.png").any()
            assert (np.asarray(Image.open(dest / "isolated.png")) == 128).all()


@pytest.mark.parametrize("extended", [False, True])
def test_review_and_locked_comparison(tmp_path, monkeypatch, extended):
    from seedra.segmentation import candidates

    cases = [
        {"id": "case" + str(i), "role": role, "raw_sha256": "sha" + str(i), "joint": 0}
        for i, role in enumerate(("tune", "verify"))
    ]
    pool = {c["id"]: {"sha256": c["raw_sha256"], "width": 80, "height": 64} for c in cases}
    index = {"cases": cases, "fingerprint": "fixture"}
    monkeypatch.setattr(benchmark, "cohort", lambda root: (pool, index, root))
    monkeypatch.setattr(benchmark, "recipe", lambda: "version")
    if extended:
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/segmentation.yaml").write_text(
            "candidates: [{name: synthetic_grid, model: large, prompt: point_grid}]"
        )
        monkeypatch.setattr(candidates, "cohort", benchmark.cohort)
        monkeypatch.setattr(candidates, "oriented", lambda root, row: Image.new("RGB", (80, 64)))
        monkeypatch.setattr(candidates, "model_for", lambda *args: None)
        monkeypatch.setattr(candidates, "calculate", lambda *args: (None, "no_admissible_specimen"))
        candidates.generate(tmp_path, "tune", "cpu")
        with pytest.raises(ValueError, match="lock the tuning selection"):
            candidates.generate(tmp_path, "verify", "cpu")
    for c in cases:
        sid = c["id"]
        work = tmp_path / "predictions/version" / sid
        work.mkdir(parents=True)
        mask = np.zeros((64, 80), bool)
        mask[15:51, 17:55] = True
        methods = {}
        for m in benchmark.METHODS:
            p = work / (m + ".png")
            b = work / (m + "-bg.png")
            save_mask(p, mask)
            bg = np.zeros_like(mask)
            if c["role"] == "tune":
                bg[:16, 64:] = True
            save_mask(b, bg)
            methods[m] = {"mask_sha": benchmark.file_hash(p), "bg_sha": benchmark.file_hash(b)}
        (work / "meta.json").write_text(
            json.dumps(
                {
                    "id": sid,
                    "cohort": "fixture",
                    "sha": pool[sid]["sha256"],
                    "recipe": "version",
                    "methods": methods,
                    "size": [80, 64],
                }
            )
        )
        dest = tmp_path / "references" / sid
        payload = {
            "candidate": "lab",
            "id": sid,
            "cohort": "fixture",
            "regions": [],
            "reviewer": "synthetic-test",
            "verified": False,
        }
        with pytest.raises(ValueError, match="explicit human"):
            confirm(dest, c, "fixture", (80, 64), payload, p)
        payload.update(
            verified=True,
            regions=[{"points": [[0.4, 0.4], [0.45, 0.4], [0.45, 0.5]], "mode": "exclude"}],
        )
        confirm(dest, c, "fixture", (80, 64), payload, p)
        r, _ = reference(dest, c, "fixture", (80, 64))
        assert 0 < r.sum() < mask.sum()
    with pytest.raises(ValueError, match="lock"):
        benchmark.evaluate(tmp_path, "verify")
    selected = benchmark.select(tmp_path)
    assert benchmark.evaluate(tmp_path, "tune")["summary"][selected["method"]]["eligible"]
    if extended:
        candidates.generate(tmp_path, "verify", "cpu")
    report = benchmark.evaluate(tmp_path, "verify")
    if extended:
        assert report["summary"]["synthetic_grid"]["routes"] == {"no_admissible_specimen": 1}
        assert report["summary"]["synthetic_grid"]["catastrophic_rate"] == 1
    assert selected["method"] == report["selected_on_tune"] and not report["verified"]
    assert not report["summary"][selected["method"]]["gates"]["background"]
    assert json.loads(next((tmp_path / "scores").glob("verify-*.json")).read_text()) == report
    monkeypatch.setattr(benchmark, "oriented", lambda root, row: Image.new("RGB", (80, 64)))
    result = benchmark.failure_report(tmp_path, "verify")
    import pathlib

    examples = pathlib.Path(result["directory"])
    expected = 5 * len(report["summary"])
    assert len(json.loads((examples / "examples.json").read_text())) == expected
    assert len(list(examples.glob("*.jpg"))) == expected
    if extended:
        (tmp_path / "configs/segmentation.yaml").write_text("candidates: []")
        with pytest.raises(ValueError, match="after tuning lock"):
            benchmark.evaluate(tmp_path, "verify")
    (dest / "base.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="starting mask"):
        reference(dest, c, "fixture", (80, 64))


def test_refinement_fallback(monkeypatch):
    from seedra.segmentation import candidates

    mask = np.zeros((80, 80), bool)
    mask[23:55, 24:49] = True
    monkeypatch.setattr(
        candidates, "predict", lambda *a: {"lab": (mask, ""), "sobel": (None, "missing")}
    )

    class Reject:
        def image(self, view):
            pass

        def segment(self, proposal):
            return None

    cfg = candidates.Candidate(
        name="trial", model="small", prompt="localization", fallback="validated_proposal"
    )
    chosen, route = candidates.calculate(None, None, cfg, Reject())
    assert np.array_equal(mask, chosen) and route == "validated_classical_fallback"
    chosen, route = candidates.calculate(
        None, None, cfg.model_copy(update={"fallback": "abstain"}), Reject()
    )
    assert chosen is None and route == "refinement_rejected"
