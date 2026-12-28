"""Deterministic transforms, foreground photometric augmentation, and protected background replacement."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import normalize, pil_to_tensor

from seedra.data.native import NEUTRAL
from seedra.models.registry import ENCODERS
from seedra.schema import confined, file_hash, fingerprint
from seedra.training import runs


def keyed_rng(seed: int, *parts: object) -> random.Random:
    """Deterministic RNG stream independent of worker count, arm ordering, and global state."""
    return random.Random(int(fingerprint([int(seed), *parts])[:16], 16))


def srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    c = u8.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    enc = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.rint(enc * 255.0).astype(np.uint8)


def apply_photometric_aug(
    seg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    rng: random.Random,
    *,
    prob: float = 0.8,
    ev_range: tuple[float, float] = (-0.25, 0.25),
    wb_range: tuple[float, float] = (-0.10, 0.10),
    sat_range: tuple[float, float] = (0.80, 1.20),
    preserve_fill: int | None = NEUTRAL,
) -> tuple[np.ndarray, float, bool, dict[str, float] | None]:
    """Foreground-only linear-light exposure, opposing R/B WB, and saturation augmentation."""
    if not fg_mask.any() or rng.random() >= prob:
        return seg_rgb, 0.0, False, None
    ev = rng.uniform(*ev_range)
    u = rng.uniform(*wb_range)
    sat = rng.uniform(*sat_range)
    gains = np.array([2.0**ev * (1.0 + u), 2.0**ev, 2.0**ev * (1.0 - u)], dtype=np.float64)

    out = np.full_like(seg_rgb, preserve_fill) if preserve_fill is not None else seg_rgb.copy()
    lin = srgb_to_linear(seg_rgb[fg_mask])
    shifted = lin * gains[None, :]
    lum = (shifted @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64))[:, None]
    shifted = lum + sat * (shifted - lum)
    clipped = float(np.mean((shifted < 0.0) | (shifted > 1.0)))
    out[fg_mask] = linear_to_srgb(shifted)
    return out, clipped, True, {"ev": ev, "wb_u": u, "sat": sat}


def fast_fg_moments(rgb: np.ndarray, fg: np.ndarray) -> dict[str, object]:
    """Fast exact Lab/S foreground moments matching seedra.data.native.moments, with color_rel disabled."""
    fg_px = rgb[fg]
    if not len(fg_px):
        return {
            "color_abs": [0.0] * 8,
            "color_rel": [0.0] * 4,
            "color_valid": [False, False],
        }
    pixels = (fg_px.astype(np.float32) / 255.0).reshape(-1, 1, 3)
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)[:, 0, :] / np.array(
        [100.0, 128.0, 128.0], dtype=np.float32
    )
    sat = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[:, 0, 1:2]
    vals = np.concatenate([lab, sat], axis=1).astype(np.float64)
    mean = vals.mean(axis=0)
    std = np.sqrt(np.maximum(0.0, (vals * vals).mean(axis=0) - mean * mean))
    return {
        "color_abs": np.r_[mean, std].tolist(),
        "color_rel": [0.0, 0.0, 0.0, 0.0],
        "color_valid": [True, False],
    }


def make_segmented_full_frame(
    uncropped: Image.Image, regions: Image.Image, mask_valid: bool
) -> Image.Image:
    """Keep full-frame geometry and replace non-support pixels with NEUTRAL=128."""
    if not mask_valid:
        return uncropped.copy()
    rgb = np.asarray(uncropped)
    fg = np.asarray(regions) != 0
    if fg.shape != rgb.shape[:2]:
        raise ValueError("uncropped image and region map geometry mismatch")
    if not fg.any():
        return uncropped.copy()
    out = np.full_like(rgb, NEUTRAL)
    out[fg] = rgb[fg]
    return Image.fromarray(out)


def sample_geometry_params(cfg, train: bool, rng: random.Random | None) -> dict[str, object]:
    data = cfg.data
    if not train or rng is None:
        return {
            "horizontal": False,
            "vertical": False,
            "angle": 0.0,
            "shrink": 1.0,
            "dx": 0.0,
            "dy": 0.0,
        }
    return {
        "horizontal": rng.random() < data.flip_h,
        "vertical": rng.random() < data.flip_v,
        "angle": rng.uniform(-data.rotation, data.rotation) if data.rotation else 0.0,
        "shrink": rng.uniform(1.0 - data.scale, 1.0) if data.scale else 1.0,
        "dx": rng.uniform(-1.0, 1.0) * data.translation * data.size if data.translation else 0.0,
        "dy": rng.uniform(-1.0, 1.0) * data.translation * data.size if data.translation else 0.0,
    }


def project_plane(
    plane: Image.Image,
    cfg,
    geom: dict[str, object],
    *,
    rgb: bool,
    fill: int | tuple[int, int, int] | None = None,
) -> Image.Image:
    """Exact replica of seedra.data.transforms.tensors projection with explicit geometry parameters."""
    size = cfg.data.size
    w, h = plane.size
    angle = float(geom["angle"])
    shrink = float(geom["shrink"])
    dx = float(geom["dx"])
    dy = float(geom["dy"])
    horizontal = bool(geom["horizontal"])
    vertical = bool(geom["vertical"])
    sine, cosine = abs(math.sin(math.radians(angle))), abs(math.cos(math.radians(angle)))
    limit = size - 4 if angle else size
    ratio = shrink * limit / max(w * cosine + h * sine, w * sine + h * cosine)
    dims = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    if fill is None:
        fill_val = (NEUTRAL,) * 3 if rgb else 0
    else:
        fill_val = (fill,) * 3 if (rgb and isinstance(fill, int)) else fill
    out = plane.resize(
        dims,
        Image.Resampling[ENCODERS[cfg.model.name].interpolation.upper()]
        if rgb
        else Image.Resampling.BOX,
    )
    if horizontal:
        out = ImageOps.mirror(out)
    if vertical:
        out = ImageOps.flip(out)
    if angle:
        out = out.rotate(
            angle,
            Image.Resampling.BICUBIC if rgb else Image.Resampling.BILINEAR,
            expand=True,
            fillcolor=fill_val,
        )
    padx, pady = size - out.width, size - out.height
    if min(padx, pady) < 0:
        raise ValueError("augmentation canvas would clip the source")
    left = round(min(padx, max(0, padx / 2 + dx)))
    top = round(min(pady, max(0, pady / 2 + dy)))
    canvas = Image.new(plane.mode, (size, size), fill_val)
    canvas.paste(out, (left, top))
    return canvas


def apply_geometry(
    image: Image.Image,
    regions: Image.Image,
    record: dict[str, object],
    cfg,
    *,
    train: bool = False,
    rng: random.Random | None = None,
    geom: dict[str, object] | None = None,
    force_disable_rel: bool = False,
) -> dict[str, object]:
    """Apply exact seedra.data.transforms.tensors math using an explicit deterministic RNG."""
    if regions.size != image.size:
        raise ValueError("misaligned region map")
    g = geom if geom is not None else sample_geometry_params(cfg, train, rng)
    rgb_canvas = project_plane(image, cfg, g, rgb=True)
    rgb = pil_to_tensor(rgb_canvas).float() / 255.0
    labels = np.asarray(regions)
    boundary = (
        pil_to_tensor(
            project_plane(Image.fromarray((labels == 1).astype("uint8") * 255), cfg, g, rgb=False)
        ).float()
        / 255.0
    )
    interior = (
        pil_to_tensor(
            project_plane(Image.fromarray((labels == 2).astype("uint8") * 255), cfg, g, rgb=False)
        ).float()
        / 255.0
    )
    content = (
        pil_to_tensor(project_plane(Image.new("L", image.size, 255), cfg, g, rgb=False)).float()
        / 255.0
    )
    interior = torch.minimum(interior, (content - boundary).clamp_min(0))
    boundary = torch.minimum(boundary, content)
    spec = ENCODERS[cfg.model.name]
    mask_valid = bool(record["color_valid"][0])
    rel = bool(
        (not force_disable_rel) and cfg.data.background_descriptors and record["color_valid"][1]
    )
    return {
        "image": normalize(rgb, spec.mean, spec.std),
        "rgb_u8": np.asarray(rgb_canvas),
        "content": content,
        "boundary": boundary,
        "interior": interior,
        "support": boundary + interior,
        "color_abs": torch.tensor(record["color_abs"], dtype=torch.float32),
        "color_rel": torch.tensor(record["color_rel"] if rel else [0.0] * 4, dtype=torch.float32),
        "color_valid": torch.tensor([mask_valid, rel], dtype=torch.bool),
        "mask_valid": mask_valid,
        "fallback": str(record["reason"]),
        "geom": g,
    }


def scale_dilation_px(size: int, base_at_512: int = 4) -> int:
    if base_at_512 <= 0:
        return 0
    return max(1, round(base_at_512 * size / 512))


def dilate_binary_mask(mask_hw: np.ndarray, radius_px: int) -> np.ndarray:
    binary = mask_hw.astype(np.uint8)
    if radius_px <= 0 or not binary.any():
        return binary.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
    return cv2.dilate(binary, kernel) > 0


def _largest_true_rect(mask_hw: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (y0, x0, y1, x1) of the largest axis-aligned rectangle strictly inside mask_hw."""
    h, w = mask_hw.shape
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best_rect: tuple[int, int, int, int] | None = None
    for y in range(h):
        heights = np.where(mask_hw[y], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] > cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best_area:
                    best_area = area
                    best_rect = (y - sh + 1, sx, y + 1, x)
                start = sx
            if cur > 0 and (not stack or stack[-1][1] < cur):
                stack.append((start, cur))
    return best_rect


def _resize_fit(img_arr: np.ndarray, max_side: int, *, is_mask: bool) -> np.ndarray:
    h, w = img_arr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img_arr, (nw, nh), interpolation=interp)


def _donor_bank_paths(cache_dir: Path) -> tuple[Path, Path, Path]:
    return cache_dir / "tiles.npz", cache_dir / "metadata.json", cache_dir / "receipt.sha256.json"


def build_donor_bank(
    root: Path,
    cfg,
    train_ids: list[str],
    groups: dict[str, str],
    split_hash: str,
    cache_dir: Path,
    *,
    forbidden_ids: set[str] | None = None,
    min_tile: int = 16,
    max_side: int = 512,
) -> dict[str, object]:
    """Build or reload a verified training-only seed-free background donor tile bank."""
    root = Path(root).resolve()
    cache_dir = Path(cache_dir).resolve()
    npz_path, meta_path, sha_path = _donor_bank_paths(cache_dir)

    train_set = set(train_ids)
    if forbidden_ids and (train_set & forbidden_ids):
        overlap = sorted(train_set & forbidden_ids)[:5]
        raise ValueError(f"forbidden IDs passed into donor bank: {overlap}")

    if npz_path.is_file() and meta_path.is_file() and sha_path.is_file():
        return load_donor_bank(
            cache_dir, expected_split_hash=split_hash, forbidden_ids=forbidden_ids
        )

    version = cfg.data.cache_version
    rec_dir = confined(root, f"data/preprocessed/records/{version}")
    tiles: dict[str, np.ndarray] = {}
    entries: list[dict[str, object]] = []
    skipped_invalid = 0
    skipped_small = 0
    dilation = scale_dilation_px(max_side, 4)

    for sid in sorted(train_ids):
        rec_path = confined(rec_dir, f"{sid}.json")
        record = json.loads(rec_path.read_text())
        if not record["color_valid"][0] or record["reason"]:
            skipped_invalid += 1
            continue
        unc_path = confined(root, f"data/preprocessed/uncropped/{version}/{sid}.png")
        sup_path = confined(root, f"data/preprocessed/masks/{version}/{sid}/support.png")
        bg_path = confined(root, f"data/preprocessed/masks/{version}/{sid}/background.png")
        with Image.open(unc_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(sup_path) as im:
            fg = np.asarray(im) > 0
        with Image.open(bg_path) as im:
            bg = np.asarray(im) > 0
        if (fg & bg).any():
            raise ValueError(f"donor {sid} has overlapping foreground and background masks")
        if not bg.any():
            skipped_small += 1
            continue
        # Conservative downscale: keep only pixels whose full area is background and outside dilated fg.
        fg_s = _resize_fit(fg.astype(np.uint8), max_side, is_mask=True) > 0
        bg_s = _resize_fit(bg.astype(np.uint8), max_side, is_mask=True) > 0
        # Also shrink bg_s by 1px to guard against boundary interpolation from native resolution.
        bg_eroded = cv2.erode(bg_s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        safe_bg = bg_eroded & (~dilate_binary_mask(fg_s, dilation))
        rect = _largest_true_rect(safe_bg)
        if rect is None:
            skipped_small += 1
            continue
        y0, x0, y1, x1 = rect
        if (y1 - y0) < min_tile or (x1 - x0) < min_tile:
            skipped_small += 1
            continue
        rgb_s = _resize_fit(rgb, max_side, is_mask=False)
        tile = rgb_s[y0:y1, x0:x1].copy()
        if tile.shape[0] < min_tile or tile.shape[1] < min_tile:
            skipped_small += 1
            continue
        key = f"d{len(entries):05d}"
        tiles[key] = tile
        entries.append(
            {
                "key": key,
                "sample_id": sid,
                "group": groups[sid],
                "tile_hw": [int(tile.shape[0]), int(tile.shape[1])],
                "safe_rect": [int(y0), int(x0), int(y1), int(x1)],
            }
        )

    if len(entries) < 2 or len({e["group"] for e in entries}) < 2:
        raise ValueError(f"donor bank needs >=2 distinct training groups, got {len(entries)} tiles")

    cache_dir.mkdir(parents=True, exist_ok=True)
    with runs.atomic(npz_path) as tmp, tmp.open("wb") as f:
        np.savez_compressed(f, **tiles)
    meta = {
        "schema": 1,
        "partition": "train",
        "split_hash": split_hash,
        "cache_version": version,
        "dilation_px": dilation,
        "min_tile": min_tile,
        "max_side": max_side,
        "donor_count": len(entries),
        "donor_group_count": len({e["group"] for e in entries}),
        "skipped_invalid_mask": skipped_invalid,
        "skipped_no_safe_tile": skipped_small,
        "entries": entries,
    }
    runs.put_json(meta_path, meta)
    runs.put_json(
        sha_path,
        {
            "tiles_sha256": file_hash(npz_path),
            "metadata_sha256": file_hash(meta_path),
            "split_hash": split_hash,
        },
    )
    return {"meta": meta, "tiles": tiles, "entries": entries}


def load_donor_bank(
    cache_dir: Path,
    *,
    expected_split_hash: str | None = None,
    forbidden_ids: set[str] | None = None,
) -> dict[str, object]:
    cache_dir = Path(cache_dir).resolve()
    npz_path, meta_path, sha_path = _donor_bank_paths(cache_dir)
    receipt = json.loads(sha_path.read_text())
    if (
        file_hash(npz_path) != receipt["tiles_sha256"]
        or file_hash(meta_path) != receipt["metadata_sha256"]
    ):
        raise ValueError("donor bank digest mismatch")
    meta = json.loads(meta_path.read_text())
    if meta.get("partition") != "train":
        raise ValueError("donor bank is not strictly training-only")
    if expected_split_hash is not None and meta.get("split_hash") != expected_split_hash:
        raise ValueError("donor bank split_hash mismatch")
    if forbidden_ids:
        donor_ids = {e["sample_id"] for e in meta["entries"]}
        if donor_ids & forbidden_ids:
            raise ValueError("donor bank contains forbidden non-training IDs")
    with np.load(npz_path) as data:
        tiles = {k: data[k] for k in data.files}
    return {"meta": meta, "tiles": tiles, "entries": meta["entries"]}


def _render_tiled_donor(
    tile: np.ndarray,
    out_hw: tuple[int, int],
    *,
    flip_h: bool,
    flip_v: bool,
    rot90: int,
    off_y: int,
    off_x: int,
) -> np.ndarray:
    t = tile
    if flip_h:
        t = t[:, ::-1]
    if flip_v:
        t = t[::-1, :]
    if rot90:
        t = np.rot90(t, k=rot90 % 4)
    th, tw = t.shape[:2]
    oh, ow = out_hw
    reps_y = max(2, math.ceil(oh / th) + 2)
    reps_x = max(2, math.ceil(ow / tw) + 2)
    # Mirror-tile so seams between repeated patches stay smooth.
    pair_y = np.concatenate([t, t[::-1, :]], axis=0)
    quad = np.concatenate([pair_y, pair_y[:, ::-1, :]], axis=1)
    qy, qx = quad.shape[:2]
    tiled = np.tile(quad, (math.ceil(reps_y / 2), math.ceil(reps_x / 2), 1))
    sy = off_y % qy
    sx = off_x % qx
    return tiled[sy : sy + oh, sx : sx + ow].copy()


def apply_protected_bg_swap(
    rgb_hwc: np.ndarray,
    content_hw: np.ndarray,
    support_hw: np.ndarray,
    sample_id: str,
    group_id: str,
    donor_bank: dict[str, object],
    rng: random.Random,
    *,
    mode: str | None = None,
    dilation_px: int | None = None,
    max_retries: int = 8,
    min_diff: float = 2.0 / 255.0,
    min_pixels: int = 256,
    fixed_swap: dict[str, object] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Mask-aware CutMix-style background replacement preserving dilated foreground identically."""
    h, w = rgb_hwc.shape[:2]
    dil = scale_dilation_px(max(h, w), 4) if dilation_px is None else dilation_px
    fg = support_hw > 0.0
    if not fg.any():
        return rgb_hwc.copy(), {"applied": False, "reason": "invalid_mask", "edited_frac": 0.0}
    protected = dilate_binary_mask(fg, dil)
    content = content_hw > 0.99
    editable = content & (~protected)
    min_req = min(min_pixels, max(16, int(0.05 * content.sum())))
    if editable.sum() < min_req:
        return rgb_hwc.copy(), {
            "applied": False,
            "reason": "insufficient_editable_bg",
            "edited_frac": 0.0,
        }

    entries = donor_bank["entries"]
    tiles = donor_bank["tiles"]
    chosen_mode = (
        str(fixed_swap["mode"])
        if fixed_swap is not None and "mode" in fixed_swap
        else (mode if mode is not None else ("rect" if rng.random() < 0.5 else "full"))
    )

    if fixed_swap is not None:
        donor_entry = next(e for e in entries if e["sample_id"] == fixed_swap["donor_id"])
        if donor_entry["group"] == group_id:
            raise ValueError("fixed behavioral donor belongs to same similarity group as target")
        candidates = [(donor_entry, fixed_swap)]
    else:
        eligible_donors = [e for e in entries if e["group"] != group_id]
        if not eligible_donors:
            return rgb_hwc.copy(), {
                "applied": False,
                "reason": "no_other_group_donor",
                "edited_frac": 0.0,
            }
        candidates = []
        for _ in range(max_retries):
            d = rng.choice(eligible_donors)
            candidates.append(
                (
                    d,
                    {
                        "flip_h": rng.random() < 0.5,
                        "flip_v": rng.random() < 0.5,
                        "rot90": rng.randrange(4),
                        "off_y": rng.randrange(512),
                        "off_x": rng.randrange(512),
                    },
                )
            )

    ys, xs = np.nonzero(content)
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    ch, cw = max(1, cy1 - cy0), max(1, cx1 - cx0)

    for retry_idx, (donor_entry, params) in enumerate(candidates, 1):
        if chosen_mode == "rect":
            area_frac = rng.uniform(0.15, 0.60) if fixed_swap is None else 0.50
            aspect = rng.uniform(0.5, 2.0) if fixed_swap is None else 1.0
            rh = max(8, min(ch, round(math.sqrt(area_frac * ch * cw * aspect))))
            rw = max(8, min(cw, round(area_frac * ch * cw / max(1, rh))))
            ry0 = cy0 + (
                rng.randrange(max(1, ch - rh + 1)) if fixed_swap is None else (ch - rh) // 2
            )
            rx0 = cx0 + (
                rng.randrange(max(1, cw - rw + 1)) if fixed_swap is None else (cw - rw) // 2
            )
            patch_mask = np.zeros((h, w), dtype=bool)
            patch_mask[ry0 : ry0 + rh, rx0 : rx0 + rw] = True
            edit_mask = editable & patch_mask
        else:
            edit_mask = editable

        thresh = min_req if fixed_swap is not None else max(min_req, int(0.02 * editable.sum()))
        if edit_mask.sum() < thresh:
            continue

        bg_canvas = _render_tiled_donor(
            tiles[donor_entry["key"]],
            (h, w),
            flip_h=bool(params["flip_h"]),
            flip_v=bool(params["flip_v"]),
            rot90=int(params["rot90"]),
            off_y=int(params["off_y"]),
            off_x=int(params["off_x"]),
        )
        diff = (
            np.abs(
                bg_canvas[edit_mask].astype(np.float32) - rgb_hwc[edit_mask].astype(np.float32)
            ).mean()
            / 255.0
        )
        if fixed_swap is None and diff < min_diff:
            continue

        # 2px inward feather strictly inside edit_mask; alpha == 0.0 everywhere on protected.
        dist = cv2.distanceTransform(edit_mask.astype(np.uint8), cv2.DIST_L2, 3)
        alpha = np.where(edit_mask, np.clip(dist / 2.0, 0.0, 1.0), 0.0).astype(np.float32)
        alpha[protected] = 0.0
        out = rgb_hwc.copy()
        blended = (
            rgb_hwc.astype(np.float32) * (1.0 - alpha[..., None])
            + bg_canvas.astype(np.float32) * alpha[..., None]
        )
        out = np.where(
            alpha[..., None] > 0.0, np.rint(np.clip(blended, 0, 255)).astype(np.uint8), out
        )
        # Hard guarantee: pixel equality on protected region.
        out[protected] = rgb_hwc[protected]
        return out, {
            "applied": True,
            "reason": "",
            "donor_id": donor_entry["sample_id"],
            "donor_group": donor_entry["group"],
            "mode": chosen_mode,
            "edited_frac": float(edit_mask.sum() / max(1, content.sum())),
            "editable_frac": float(editable.sum() / max(1, content.sum())),
            "mean_abs_diff": float(diff),
            "retries": retry_idx,
            "dilation_px": dil,
        }

    return rgb_hwc.copy(), {
        "applied": False,
        "reason": "negligible_or_small_after_retries",
        "edited_frac": 0.0,
        "retries": len(candidates),
    }


def build_behavioral_swap_bank(
    out_path: Path,
    split_hash: str,
    target_ids: list[str],
    target_groups: dict[str, str],
    donor_bank: dict[str, object],
    *,
    n_swaps: int = 3,
    seed: int = 42,
) -> dict[str, object]:
    """Precompute deterministic shared 3-swap bank across all arms for behavioral checks."""
    out_path = Path(out_path).resolve()
    sha_path = out_path.with_suffix(".sha256.json")
    if out_path.is_file() and sha_path.is_file():
        rec = json.loads(sha_path.read_text())
        if file_hash(out_path) != rec["sha256"]:
            raise ValueError("behavioral swap bank digest mismatch")
        doc = json.loads(out_path.read_text())
        if doc["split_hash"] != split_hash:
            raise ValueError("behavioral swap bank split_hash mismatch")
        return doc

    entries = donor_bank["entries"]
    swaps: dict[str, list[dict[str, object]]] = {}
    for sid in sorted(target_ids):
        gid = target_groups[sid]
        eligible = [e for e in entries if e["group"] != gid]
        rng = keyed_rng(seed, "behavioral_swap", split_hash, sid)
        chosen: list[dict[str, object]] = []
        pool = list(eligible)
        rng.shuffle(pool)
        # Prefer distinct donor groups across the 3 swaps.
        used_groups: set[str] = set()
        for e in pool:
            if e["group"] in used_groups and len(eligible) >= n_swaps:
                continue
            used_groups.add(e["group"])
            chosen.append(
                {
                    "donor_id": e["sample_id"],
                    "donor_group": e["group"],
                    "mode": "full",
                    "flip_h": rng.random() < 0.5,
                    "flip_v": rng.random() < 0.5,
                    "rot90": rng.randrange(4),
                    "off_y": rng.randrange(512),
                    "off_x": rng.randrange(512),
                }
            )
            if len(chosen) == n_swaps:
                break
        if len(chosen) < n_swaps:
            for e in pool:
                if len(chosen) == n_swaps:
                    break
                if all(c["donor_id"] != e["sample_id"] for c in chosen):
                    chosen.append(
                        {
                            "donor_id": e["sample_id"],
                            "donor_group": e["group"],
                            "mode": "full",
                            "flip_h": rng.random() < 0.5,
                            "flip_v": rng.random() < 0.5,
                            "rot90": rng.randrange(4),
                            "off_y": rng.randrange(512),
                            "off_x": rng.randrange(512),
                        }
                    )
        swaps[sid] = chosen

    doc = {
        "schema": 1,
        "split_hash": split_hash,
        "donor_bank_partition": donor_bank["meta"]["partition"],
        "n_swaps": n_swaps,
        "seed": seed,
        "target_count": len(target_ids),
        "swaps": swaps,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runs.put_json(out_path, doc)
    runs.put_json(sha_path, {"sha256": file_hash(out_path), "split_hash": split_hash})
    return doc
