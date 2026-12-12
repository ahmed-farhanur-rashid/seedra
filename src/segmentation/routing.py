"""Small-first refinement, with optional detection of a nearby second fragment."""

from functools import cached_property

import cv2
import numpy as np

from .methods import appearance, bbox, components, predict


def localize(raw, view):
    proposals = predict(raw, view, ["lab", "sobel"])
    for key in ("lab", "sobel"):
        mask, _ = proposals[key]
        if mask is not None:
            valid = components(mask)
            if valid is not None:
                return valid
    return None


def companion(rgb, primary):
    """Require a unique, compact, nearby, similarly colored foreground island."""
    # Use the classical contrast model before component selection. No closing
    # across gaps or contour filling in this second-component search.
    contrast = np.clip(appearance(rgb) * 14, 0, 255).astype("uint8")
    smooth = cv2.GaussianBlur(contrast, (5, 5), 0)
    level, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(
        (smooth > max(24, 0.85 * level)).astype("uint8")
    )
    area = int(primary.sum())
    excluded = set(np.unique(labels[primary]))
    moments = cv2.moments(primary.astype("uint8"), binaryImage=True)
    center = np.array([moments["m10"], moments["m01"]]) / area
    allowed = []
    for k in range(1, n):
        size = int(stats[k, cv2.CC_STAT_AREA])
        if k in excluded or not 0.20 * area <= size <= 3 * area:
            continue
        if np.linalg.norm(centers[k] - center) > 1.1 * (np.sqrt(size) + np.sqrt(area)):
            continue
        allowed.append(k)
    if not allowed:
        return None
    lab = cv2.cvtColor(rgb.astype("float32") / 255, cv2.COLOR_RGB2LAB)
    color = np.median(lab[primary], axis=0)
    distance = cv2.distanceTransform((~primary).astype("uint8"), cv2.DIST_L2, 5)
    result = None
    for k in allowed:
        part = labels == k
        if components(part) is None:
            continue
        # Gap in units of the smaller fragment's equivalent square side.
        gap = distance[part].min()
        if gap < 2 or gap > 0.45 * np.sqrt(min(area, part.sum())):
            continue
        if np.linalg.norm(np.median(lab[part], axis=0) - color) > 20:
            continue
        if result is not None:
            return None  # ambiguous group
        result = part
    return result


def overlap(mask, proposal):
    intersection = int((mask & proposal).sum())
    return intersection / int((mask | proposal).sum()), intersection / int(proposal.sum())


def separate(first, second):
    """Disallow overlap and even diagonal contact between disconnected proposals."""
    return not (cv2.dilate(first.astype("uint8"), np.ones((3, 3), np.uint8)) & second).any()


def matches(mask, proposal):
    if mask is None or components(mask) is None:
        return False
    iou, coverage = overlap(mask, proposal)
    return iou >= 0.5 and coverage >= 0.65


def joint(net, proposals):
    """Match distinct SAM islands to both anchors before scoring their union."""
    target = np.logical_or.reduce(proposals)
    h, w = target.shape
    x, y, u, v = bbox(target)
    pad = max(4, round(0.12 * max(u - x, v - y)))
    box = [max(0, x - pad), max(0, y - pad), min(w, u + pad), min(h, v + pad)]
    best, best_score = None, -np.inf
    for mask, score in net.masks(input_boxes=[[box]]):
        n, labels = cv2.connectedComponents(mask.astype("uint8"))
        if n < 3:
            continue
        indices = [1 + np.bincount(labels[p], minlength=n)[1:].argmax() for p in proposals]
        if len(set(indices)) != len(proposals):
            continue
        parts = [labels == k for k in indices]
        if not all(matches(m, p) for m, p in zip(parts, proposals, strict=True)):
            continue
        union = np.logical_or.reduce(parts)
        if union.sum() < 0.8 * mask.sum():
            continue
        score += 0.5 * overlap(union, target)[0]
        if score > best_score:
            best, best_score = union, score
    return best


class Cascade:
    """Lazy model ownership for both production inference and the benchmark."""

    def __init__(self, small, large):
        self.factories = {"small": small, "large": large}
        self.models = {}

    def model(self, name):
        if name not in self.models:
            self.models[name] = self.factories[name]()
        return self.models[name]


class Frame:
    """Only image features and approved prediction caches enter a frame."""

    def __init__(self, view, primary, cascade, cached=None):
        self.view = view
        self.primary = primary
        self.cascade = cascade
        self.cached = cached or {}
        self.ready = set()

    def network(self, name):
        net = self.cascade.model(name)
        if name not in self.ready:
            net.image(self.view)
            self.ready.add(name)
        return net

    @cached_property
    def secondary(self):
        return companion(np.asarray(self.view), self.primary)

    @cached_property
    def control(self):
        for name in ("small", "large"):
            if name in self.cached:
                mask = self.cached[name]
            else:
                mask = self.network(name).segment(self.primary)
            if mask is not None and overlap(mask, self.primary)[0] >= 0.25:
                return mask, name + "_refined"
        return self.primary, "validated_classical_fallback"

    def run(self, prompt):
        if self.primary is None:
            return None, "no_valid_localization"
        if prompt == "localization" or self.secondary is None:
            return self.control
        other = self.secondary
        if prompt == "joint":
            for name in ("small", "large"):
                mask = joint(self.network(name), [self.primary, other])
                if mask is not None:
                    return mask, "joint_" + name
            return self.primary | other, "joint_classical_fallback"

        first, route = self.control
        # An expanded primary can cover a gap or part of the second proposal.
        if not matches(first, self.primary) or not separate(first, other):
            first, route = self.primary, "primary_classical"
        if prompt == "individual":
            for name in ("small", "large"):
                part = self.network(name).segment(other)
                if matches(part, other) and separate(first, part):
                    return first | part, route + "+" + name
        elif prompt != "retain":
            raise ValueError("unsupported component strategy")
        return first | other, route + "+classical"
