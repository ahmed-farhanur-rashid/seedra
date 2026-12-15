"""Synthetic routing, geometry and policy checks. No benchmark data required."""

import numpy as np
import pytest
from PIL import Image

from seedra.data import native
from seedra.segmentation import benchmark, candidates, routing
from seedra.segmentation.methods import resize_mask


def pair():
    left = np.zeros((120, 200), bool)
    left[34:84, 40:85] = True
    right = np.zeros_like(left)
    right[36:80, 97:138] = True
    return left, right


class Net:
    def __init__(self, mask):
        self.mask = mask
        self.prompts = []
        self.images = 0

    def image(self, view):
        self.images += 1

    def segment(self, proposal):
        self.prompts.append(proposal)
        return self.mask

    def masks(self, input_boxes):
        self.prompts.append(input_boxes)
        if self.mask is not None:
            yield self.mask, 0.9


@pytest.mark.parametrize(
    "small_ok,large_ok,route",
    [
        (True, True, "small_refined"),
        (False, True, "large_refined"),
        (False, False, "validated_classical_fallback"),
    ],
)
def test_rescue_and_equivalent_cache(small_ok, large_ok, route):
    a, b = pair()
    small = Net(a if small_ok else b)
    large = Net(a if large_ok else None)
    nets = routing.Cascade(lambda: small, lambda: large)
    actual, used = routing.Frame(None, a, nets).run("localization")
    assert used == route and np.array_equal(a, actual)
    assert small.prompts[0] is a
    assert large.images == int(not small_ok)
    if not small_ok:
        assert large.prompts[0] is a
    cached = {"small": a if small_ok else None, "large": a if large_ok else None}
    mask, path = routing.Frame(None, a, None, cached).run("localization")
    assert path == used and np.array_equal(mask, actual)
    assert routing.Frame(None, None, None).run("individual") == (None, "no_valid_localization")


def test_proximity_color_and_frame_rejection():
    a, b = pair()

    def detect(other, color=(210, 160, 80)):
        rgb = np.full((*a.shape, 3), 72, np.uint8)
        rgb[a] = (212, 161, 81)
        rgb[other] = color
        return routing.companion(rgb, a)

    detected = detect(b)
    assert detected is not None and routing.overlap(detected, b)[0] > 0.95
    assert detect(b, (10, 135, 245)) is None
    assert detect(np.roll(b, 55, axis=1)) is None
    assert detect(np.roll(b, 62, axis=1)) is None
    assert detect(np.zeros_like(b)) is None


def test_two_prompts_require_islands_and_do_not_bridge():
    a, b = pair()
    bridge = a | b
    bridge[56, 80:110] = True
    small, large = Net(bridge), Net(a | b)
    frame = routing.Frame(None, a, routing.Cascade(lambda: small, lambda: large), {"small": a})
    frame.secondary = b
    union, path = frame.run("joint")
    assert path == "joint_large" and np.array_equal(union, a | b)
    assert small.prompts == large.prompts
    assert small.prompts[0][0][0][0] < 40 and small.prompts[0][0][0][2] > 138
    large.mask = None
    union, path = frame.run("joint")
    assert path == "joint_classical_fallback" and np.array_equal(union, a | b)
    small.mask = a
    large.mask = b
    union, path = frame.run("individual")
    assert path == "small_refined+large" and np.array_equal(union, a | b)
    assert not union[:, 85:97].any()
    assert small.images == large.images == 1
    large.mask = a
    union, path = frame.run("individual")
    assert path == "small_refined+classical" and np.array_equal(union, a | b)
    assert not routing.separate(a, np.roll(b, -12, axis=1))


def test_component_support_color_shape_and_native_crop():
    a, b = pair()
    b[46:80] = False
    mask = a | b
    rgb = np.full((*mask.shape, 3), 45, np.uint8)
    rgb[a] = [180, 120, 40]
    rgb[b] = [50, 90, 215]
    image = Image.fromarray(rgb).resize((509, 341), Image.Resampling.NEAREST)
    bg = np.zeros_like(a)
    bg[:16, :16] = True
    images, record = native.make_views(image, mask, bg, "")
    aa, bb = [resize_mask(v, (341, 509)) for v in (a, b)]
    fg = aa | bb
    assert np.array_equal(images["support"], fg)
    regions = np.asarray(images["regions"])
    for v in (aa, bb):
        assert set(np.unique(regions[v])) == {1, 2}
    assert not regions[~fg].any()
    x, y, r, h = record["box"]
    assert fg[y:h, x:r].sum() == fg.sum()
    assert np.array_equal(images["cropped"], np.asarray(image)[y:h, x:r])
    assert np.all(np.asarray(images["segmented"])[~fg[y:h, x:r]] == 128)
    assert np.allclose(
        record["color_abs"],
        native.moments(np.asarray(image), fg, np.asarray(images["background"]))["color_abs"],
    )
    assert not np.allclose(
        record["color_abs"], native.moments(np.asarray(image), aa, np.zeros_like(aa))["color_abs"]
    )
    _, area, perimeter = native.component_geometry(fg)
    expected = [native.component_geometry(v) for v in (aa, bb)]
    assert area == sum(o[1] for o in expected) and perimeter == sum(o[2] for o in expected)
    assert record["shape_texture"][3] == pytest.approx(4 * np.pi * area / perimeter**2)
    metrics = benchmark.crop_metrics(mask, fg)
    assert metrics["crop_containment"] == 1 and metrics["crop_box"] == record["box"]
    assert benchmark.crop_metrics(a, fg)["crop_containment"] < 0.95
    assert benchmark.crop_metrics(np.zeros_like(mask), fg)["crop_containment"] == 1
    holed = a.copy()
    holed[50:60, 50:60] = False
    bands, area, perimeter = native.component_geometry(holed)
    assert not bands[50:60, 50:60].any()
    assert area < native.component_geometry(a)[1] and perimeter > native.component_geometry(a)[2]


def test_all_eight_floors_and_ranking():
    cfg = candidates.Criteria()
    results = {
        "iou": 0.90,
        "dice": 0.94,
        "recall": 0.95,
        "boundary_f1": 0.8,
        "catastrophic_rate": 0.05,
        "images_with_contamination": 0,
        "images_with_bg": 108,
        "n": 120,
        "min_crop_containment": 0.95,
    }
    assert all(benchmark.acceptance(results, cfg).values())
    for key, fail in {
        "iou": 0.899,
        "dice": 0.939,
        "recall": 0.949,
        "boundary_f1": 0.799,
        "catastrophic_rate": 0.051,
        "images_with_contamination": 1,
        "images_with_bg": 107,
        "min_crop_containment": 0.949,
    }.items():
        assert sum(benchmark.acceptance(dict(results, **{key: fail}), cfg).values()) == 7
    example = dict(
        results, eligible=True, damaged_recall=0.99, severe_loss=1, catastrophic=1, crop_failures=0
    )
    assert benchmark.rank(example, "a") < benchmark.rank(
        dict(example, eligible=False, catastrophic=0), "b"
    )
    assert benchmark.rank(example, "a") < benchmark.rank(
        dict(example, severe_loss=4, catastrophic=0), "b"
    )
    assert benchmark.rank(example, "a") < benchmark.rank(dict(example, damaged_recall=0.86), "b")


def test_no_eligible_candidate_cannot_be_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(
        benchmark,
        "evaluate",
        lambda *args: {"ranking": ["x"], "summary": {"x": {"eligible": False}}},
    )
    monkeypatch.setattr(benchmark, "cohort", lambda root: ({}, {}, root))
    with pytest.raises(ValueError, match="no tuning candidate"):
        benchmark.select(tmp_path)
    assert not (tmp_path / "selection.json").exists()
