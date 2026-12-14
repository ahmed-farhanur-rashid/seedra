"""Conservative crop coordinates, isolated from the locked segmentation implementation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import native
from ..schema import file_hash
from ..segmentation import routing
from ..segmentation.methods import resize_mask

VERSION = "proposal_union_v1"


def implementation():
    return file_hash(Path(__file__))


@dataclass(frozen=True)
class Crop:
    box: tuple[int, int, int, int]
    fallback: str = ""


def locate(proposal, mask, shape):
    """Use the already validated primary anchor and final mask on their common grid."""
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError("invalid output dimensions")
    for plane in (proposal, mask):
        if plane is not None and (plane.ndim != 2 or plane.dtype != np.bool_):
            raise ValueError("expected a binary localization plane")
    if proposal is None or not proposal.any():
        return Crop((0, 0, width, height), "no_valid_localization")
    if mask is None or not mask.any():
        return Crop((0, 0, width, height), "no_segmentation")
    if proposal.shape != mask.shape:
        raise ValueError("localization and segmentation grids differ")
    support = proposal | mask
    if support.shape != shape:
        support = resize_mask(support, shape)
    return Crop(native.padded_box(support))


def infer(raw, view, variant, net):
    """Expose both inputs of the frozen fragment_individual path for future box validation."""
    if (variant.name, variant.model, variant.prompt) != (
        "fragment_individual",
        "cascade",
        "individual",
    ):
        raise ValueError("unexpected segmentation variant")
    primary = routing.localize(raw, view)
    mask, route = routing.Frame(view, primary, net).run(variant.prompt)
    return primary, mask, route


def make_views(image, proposal, mask, background, reason):
    """Produce native in-memory planes for the new version, without publishing a cache."""
    crop = locate(proposal, mask, (image.height, image.width))
    images, details = native.make_views(image, mask, background, reason)
    if list(crop.box) != details["box"]:
        # Only replace the two RGB rectangles. Full-frame masks, regions and all
        # descriptors continue to be defined solely by the original segmentation.
        rectangle = images["uncropped"].crop(crop.box)
        keep = images["support"].crop(crop.box)
        neutral = Image.new("RGB", rectangle.size, (native.NEUTRAL,) * 3)
        images["cropped"] = rectangle
        images["segmented"] = Image.composite(rectangle, neutral, keep)
    details.update(box=list(crop.box), crop_strategy=VERSION, crop_fallback=crop.fallback)
    return images, details
