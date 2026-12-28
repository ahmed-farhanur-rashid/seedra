"""Deterministic keyed mixed-view training sampler, fixed-order augmentations, and dev wave audit."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize

from seedra.config import Config
from seedra.data.datasets import worker_seed
from seedra.data.native import NEUTRAL
from seedra.data.offline import base_dir, load_index, payload, record_dir
from seedra.models.registry import ENCODERS
from seedra.schema import ATTRS, VOCAB, confined, joint_id

register_heif_opener()

EARLY_MONTHS = frozenset({"2026-01", "2026-04"})
LATE_MONTHS = frozenset({"2026-09", "2026-10"})

# Recorded exact transform order and fixed starting magnitudes (logged before first run).
TRANSFORM_ORDER: tuple[str, ...] = (
    "rotation",
    "brightness",
    "contrast",
    "soft_shadow",
    "colour_jitter",
    "partial_fg_color_norm",
    "grayscale",
)

TRANSFORM_SPEC: dict[str, object] = {
    "protected_intact_prob": 0.50,
    "eligible_conditional_views": {"original": 0.25, "cropped": 0.25, "segmented": 0.50},
    "effective_unconditional_rates": {
        "protected_intact": 0.50,
        "eligible_original": 0.125,
        "eligible_cropped": 0.125,
        "eligible_segmented": 0.25,
    },
    "order": list(TRANSFORM_ORDER),
    "gates_on_eligible_branch": {
        "rotation": {"prob": 0.50, "degrees": [-180.0, 180.0], "preserve_full_specimen": True},
        "brightness": {"prob": 0.25, "ev_linear": [-0.25, 0.25]},
        "contrast": {"prob": 0.10, "factor_about_content_mean": [0.8, 1.2]},
        "soft_shadow": {
            "prob": 0.10,
            "max_attenuation": [0.10, 0.35],
            "profile": "smooth_cosine_directional_gradient",
        },
        "colour_jitter": {
            "prob": 0.50,
            "saturation": [0.8, 1.2],
            "hue_degrees": [-5.0, 5.0],
            "opposing_rb_gain": [-0.10, 0.10],
            "no_duplicate_brightness_contrast": True,
        },
        "partial_fg_color_norm": {
            "prob": 0.50,
            "blend_toward_equal_means": 0.25,
            "gain_clip": [0.8, 1.25],
            "skip_on_invalid_support": True,
        },
        "grayscale": {
            "prob": 0.30,
            "luminance": "rec709_linear_replicated",
            "position": "last_colour_op",
        },
    },
    "neutral_fill": NEUTRAL,
}


def keyed_rng(seed: int, epoch: int, sample_id: str, op: str) -> random.Random:
    """Independent deterministic RNG keyed strictly by (seed, epoch, sample_id, op)."""
    token = f"seedra-rgb|{seed}|{epoch}|{sample_id}|{op}".encode()
    digest = hashlib.sha256(token).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def srgb_to_linear(arr_01: np.ndarray) -> np.ndarray:
    a = np.clip(arr_01.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def linear_to_srgb(arr_lin: np.ndarray) -> np.ndarray:
    a = np.clip(arr_lin.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)


def deterministic_letterbox_rgb(
    image: Image.Image,
    size: int,
    interpolation: str = "bicubic",
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic aspect-preserving resize + neutral letterbox pad for RGB-only deployment/val.

    Returns (rgb_u8 [H, W, 3], content_f32 [H, W]) where content_f32 is derived strictly from
    image dimensions (W, H) without touching any cached masks or annotations.
    """
    w, h = image.size
    ratio = size / max(w, h)
    dims = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    resample = Image.Resampling[interpolation.upper()]
    resized = image.convert("RGB").resize(dims, resample)
    padx, pady = size - resized.width, size - resized.height
    left, top = round(padx / 2), round(pady / 2)
    canvas = Image.new("RGB", (size, size), (NEUTRAL, NEUTRAL, NEUTRAL))
    canvas.paste(resized, (left, top))

    content = np.zeros((size, size), dtype=np.float32)
    content[top : top + resized.height, left : left + resized.width] = 1.0
    return np.asarray(canvas, dtype=np.uint8), content


def project_aligned_planes(
    image: Image.Image,
    fg_u8: np.ndarray,
    size: int,
    interpolation: str,
    *,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single aspect-preserving spatial transform for RGB, foreground mask, and valid-content mask.

    For nonzero rotation angles, shrinks cleanly so the entire rotated bounding box fits within
    (size - 4) without clipping any specimen or disconnected component.
    """
    w, h = image.size
    if fg_u8.shape != (h, w):
        raise ValueError(f"misaligned fg mask {fg_u8.shape} vs image {(h, w)}")
    rad = math.radians(angle_deg)
    sine, cosine = abs(math.sin(rad)), abs(math.cos(rad))
    limit = size - 4 if angle_deg != 0.0 else size
    ratio = limit / max(w * cosine + h * sine, w * sine + h * cosine)
    dims = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    rgb_resample = Image.Resampling[interpolation.upper()]

    def _proj(plane: Image.Image, *, is_rgb: bool) -> np.ndarray:
        fill = (NEUTRAL, NEUTRAL, NEUTRAL) if is_rgb else 0
        out = plane.resize(dims, rgb_resample if is_rgb else Image.Resampling.BOX)
        if angle_deg != 0.0:
            out = out.rotate(
                angle_deg,
                Image.Resampling.BICUBIC if is_rgb else Image.Resampling.BILINEAR,
                expand=True,
                fillcolor=fill,
            )
        padx, pady = size - out.width, size - out.height
        if min(padx, pady) < 0:
            raise ValueError("spatial transform canvas would clip specimen")
        left, top = round(padx / 2), round(pady / 2)
        canvas = Image.new(plane.mode, (size, size), fill)
        canvas.paste(out, (left, top))
        return np.asarray(canvas)

    rgb_out = _proj(image.convert("RGB"), is_rgb=True).astype(np.uint8)
    sup_plane = Image.fromarray((fg_u8 > 0).astype(np.uint8) * 255, mode="L")
    cnt_plane = Image.new("L", (w, h), 255)
    sup_out = _proj(sup_plane, is_rgb=False).astype(np.float32) / 255.0
    cnt_out = _proj(cnt_plane, is_rgb=False).astype(np.float32) / 255.0
    sup_out = np.minimum(sup_out, cnt_out)
    return rgb_out, sup_out, cnt_out


def _read_native_view_and_fg(
    root: Path,
    cache_version: str,
    row: dict[str, object],
    index: dict[str, object],
    view_key: str,
) -> tuple[Image.Image, np.ndarray, dict[str, object]]:
    """Read one verified native view PNG and aligned binary foreground from native_union_v1."""
    sid = str(row["sample_id"])
    rdir = record_dir(root, cache_version)
    record = json.loads((rdir / f"{sid}.json").read_text())
    from seedra.schema import fingerprint

    if record["raw_sha256"] != row["sha256"] or fingerprint(record) != index["records"].get(sid):
        raise ValueError(f"native sample identity mismatch: {sid}")

    bdir = base_dir(root)

    def _read_png(key: str) -> Image.Image:
        blob = payload(bdir, cache_version, sid, key).read_bytes()
        if hashlib.sha256(blob).hexdigest() != record["files"][key]:
            raise ValueError(f"native PNG digest differs: {sid}/{key}")
        with Image.open(io.BytesIO(blob)) as src:
            return src.copy()

    img = _read_png(view_key)
    regions = _read_png("regions")
    if view_key != "uncropped":
        regions = regions.crop(record["box"])
    if img.size != regions.size:
        raise ValueError(f"image and region geometry differ: {sid}")
    fg_u8 = (np.asarray(regions) != 0).astype(np.uint8)
    return img, fg_u8, record


def apply_colour_transforms(
    rgb_u8: np.ndarray,
    support_f32: np.ndarray,
    content_f32: np.ndarray,
    *,
    actual_view: str,
    mask_valid: bool,
    seed: int,
    epoch: int,
    sample_id: str,
    force_gates: dict[str, bool] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply the 6 fixed-order colour gates on the eligible branch, preserving neutral fill."""
    forced = force_gates or {}
    h, w = rgb_u8.shape[:2]
    is_seg = actual_view == "segmented"
    # On segmented view, only foreground pixels are real image pixels (outside is neutral 128).
    # On original/cropped views, all content pixels are real image pixels (outside is padding 128).
    active_alpha = support_f32 if is_seg else content_f32
    real_mask = active_alpha > 0.5
    fg_mask = (support_f32 > 0.5) & (content_f32 > 0.5)

    def _gate(name: str, prob: float) -> tuple[bool, random.Random]:
        rng = keyed_rng(seed, epoch, sample_id, name)
        u = rng.random()
        on = bool(forced[name]) if name in forced else (u < prob)
        return on, rng

    lin = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)
    clipped_any = np.zeros((h, w), dtype=bool)
    sampled: dict[str, bool] = {}
    effective: dict[str, bool] = {}
    any_colour = False

    # 1. Brightness (25%): uniform +-0.25 EV in linear light.
    on, rng = _gate("brightness", 0.25)
    sampled["brightness"] = on
    effective["brightness"] = on and bool(real_mask.any())
    if effective["brightness"]:
        ev = rng.uniform(-0.25, 0.25)
        lin = lin * float(2.0**ev)
        any_colour = True

    # 2. Contrast (10%): uniform 0.8-1.2 about real content mean in linear light.
    on, rng = _gate("contrast", 0.10)
    sampled["contrast"] = on
    effective["contrast"] = on and bool(real_mask.any())
    if effective["contrast"]:
        factor = rng.uniform(0.8, 1.2)
        mu = lin[real_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
        lin = mu + factor * (lin - mu)
        any_colour = True

    # 3. Soft shadow (10%): smooth random directional gradient with 10-35% max attenuation.
    on, rng = _gate("soft_shadow", 0.10)
    sampled["soft_shadow"] = on
    effective["soft_shadow"] = on and bool(real_mask.any())
    if effective["soft_shadow"]:
        theta = rng.uniform(0.0, 2.0 * math.pi)
        atten = rng.uniform(0.10, 0.35)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = xx * math.cos(theta) + yy * math.sin(theta)
        p_vals = proj[real_mask]
        p_min, p_max = float(p_vals.min()), float(p_vals.max())
        t = np.clip((proj - p_min) / max(1e-6, p_max - p_min), 0.0, 1.0)
        ramp = 0.5 * (1.0 - np.cos(math.pi * t))
        shadow = (1.0 - atten * ramp).astype(np.float32)
        lin = lin * shadow[..., None]
        any_colour = True

    # 4. Colour jitter (50%): saturation 0.8-1.2, opposing R/B gains +-10%, mild hue +-5 deg.
    on, rng = _gate("colour_jitter", 0.50)
    sampled["colour_jitter"] = on
    effective["colour_jitter"] = on and bool(real_mask.any())
    if effective["colour_jitter"]:
        sat = rng.uniform(0.8, 1.2)
        rb_delta = rng.uniform(-0.10, 0.10)
        hue_deg = rng.uniform(-5.0, 5.0)
        lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
        lin = lum + sat * (lin - lum)
        gains = np.array([1.0 + rb_delta, 1.0, 1.0 - rb_delta], dtype=np.float32)
        lin = lin * gains
        if abs(hue_deg) > 1e-6:
            clipped_any |= ((lin < 0.0) | (lin > 1.0)).any(axis=-1)
            # Pure HSV hue shift in sRGB holding S and V strictly unchanged (no brightness/contrast).
            srgb_tmp = linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32)
            hsv = cv2.cvtColor(srgb_tmp, cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + hue_deg) % 360.0
            srgb_rot = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            lin = srgb_to_linear(srgb_rot)
        any_colour = True

    # 5. Partial foreground colour normalization (50%): 25% toward equal linear fg means, clip [0.8, 1.25].
    on, _ = _gate("partial_fg_color_norm", 0.50)
    sampled["partial_fg_color_norm"] = on
    can_norm = bool(mask_valid and fg_mask.any() and real_mask.any())
    effective["partial_fg_color_norm"] = bool(on and can_norm)
    if effective["partial_fg_color_norm"]:
        fg_lin = np.clip(lin[fg_mask], 0.0, None)
        ch_means = fg_lin.mean(axis=0, dtype=np.float64)
        mean_all = float(ch_means.mean())
        if mean_all > 1e-6:
            target_means = 0.75 * ch_means + 0.25 * mean_all
            gains = np.clip(target_means / np.maximum(ch_means, 1e-6), 0.8, 1.25).astype(np.float32)
            lin = lin * gains
            any_colour = True
        else:
            effective["partial_fg_color_norm"] = False

    # 6. Grayscale (30%): Rec.709 luminance replicated over RGB as LAST colour operation.
    on, _ = _gate("grayscale", 0.30)
    sampled["grayscale"] = on
    effective["grayscale"] = on and bool(real_mask.any())
    if effective["grayscale"]:
        lin_clipped = np.clip(lin, 0.0, 1.0)
        lum = (
            0.2126 * lin_clipped[..., 0]
            + 0.7152 * lin_clipped[..., 1]
            + 0.0722 * lin_clipped[..., 2]
        )
        lin = np.repeat(lum[..., None], 3, axis=-1)
        any_colour = True

    if not any_colour:
        return rgb_u8.copy(), {
            "sampled": sampled,
            "effective": effective,
            "clip_frac": 0.0,
            "any_colour": False,
        }

    if real_mask.any():
        clipped_any |= ((lin < 0.0) | (lin > 1.0)).any(axis=-1)
        clip_frac = float(clipped_any[real_mask].mean())
    else:
        clip_frac = 0.0

    aug_srgb = linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0
    alpha = np.clip(active_alpha, 0.0, 1.0)[..., None]
    blended = aug_srgb * alpha + float(NEUTRAL) * (1.0 - alpha)
    out_u8 = np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)
    # Exact guarantee: neutral 128 wherever active_alpha == 0.
    zero_mask = active_alpha <= 0.0
    out_u8[zero_mask] = NEUTRAL
    if effective["grayscale"]:
        # Enforce exact channel equality after uint8 rounding.
        out_u8[..., 1] = out_u8[..., 0]
        out_u8[..., 2] = out_u8[..., 0]
    return out_u8, {
        "sampled": sampled,
        "effective": effective,
        "clip_frac": clip_frac,
        "any_colour": True,
    }


def apply_rgb_transforms(
    root: Path,
    cfg: Config,
    row: dict[str, object],
    index: dict[str, object],
    *,
    mixed_views: bool,
    epoch: int,
    force_branch: str | None = None,
    force_view: str | None = None,
    force_gates: dict[str, bool] | None = None,
) -> dict[str, object]:
    """Execute exact training sampling for one sample without writing augmented data to disk."""
    sid = str(row["sample_id"])
    seed = int(cfg.training.seed)
    size = int(cfg.data.size)
    spec = ENCODERS[cfg.model.name]
    cache_ver = cfg.data.cache_version

    # Inspect metadata record first to know mask validity and fallback status without reading unused PNGs.
    rec_path = record_dir(root, cache_ver) / f"{sid}.json"
    rec_meta = json.loads(rec_path.read_text())
    mask_valid = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
    fallback_reason = str(rec_meta["reason"])

    if not mixed_views:
        protected_intact = True
        requested_view = "original"
        actual_view = "original"
        view_fallback = False
    else:
        br_rng = keyed_rng(seed, epoch, sid, "branch")
        br_u = br_rng.random()
        if force_branch is not None:
            protected_intact = force_branch == "intact"
        else:
            protected_intact = br_u < 0.50

        if protected_intact:
            requested_view = "original"
            actual_view = "original"
            view_fallback = False
        else:
            vw_rng = keyed_rng(seed, epoch, sid, "view")
            vw_u = vw_rng.random()
            if force_view is not None:
                requested_view = force_view
            elif vw_u < 0.25:
                requested_view = "original"
            elif vw_u < 0.50:
                requested_view = "cropped"
            else:
                requested_view = "segmented"

            if not mask_valid and requested_view != "original":
                actual_view = "original"
                view_fallback = True
            else:
                actual_view = requested_view
                view_fallback = False

    view_to_native = {"original": "uncropped", "cropped": "cropped", "segmented": "segmented"}
    native_key = view_to_native[actual_view]
    img, fg_u8, _ = _read_native_view_and_fg(root, cache_ver, row, index, native_key)

    sampled = dict.fromkeys(TRANSFORM_ORDER, False)
    effective = dict.fromkeys(TRANSFORM_ORDER, False)
    clip_frac = 0.0
    rot_angle = 0.0

    if protected_intact:
        rgb_u8, support_f32, content_f32 = project_aligned_planes(
            img, fg_u8, size, spec.interpolation, angle_deg=0.0
        )
    else:
        forced = force_gates or {}
        rot_rng = keyed_rng(seed, epoch, sid, "rotation")
        rot_u = rot_rng.random()
        rot_on = bool(forced["rotation"]) if "rotation" in forced else (rot_u < 0.50)
        sampled["rotation"] = rot_on
        effective["rotation"] = rot_on
        if rot_on:
            rot_angle = rot_rng.uniform(-180.0, 180.0)
        rgb_u8, support_f32, content_f32 = project_aligned_planes(
            img, fg_u8, size, spec.interpolation, angle_deg=rot_angle
        )
        rgb_u8, col_info = apply_colour_transforms(
            rgb_u8,
            support_f32,
            content_f32,
            actual_view=actual_view,
            mask_valid=mask_valid,
            seed=seed,
            epoch=epoch,
            sample_id=sid,
            force_gates=force_gates,
        )
        for k, v in col_info["sampled"].items():
            sampled[k] = bool(v)
        for k, v in col_info["effective"].items():
            effective[k] = bool(v)
        clip_frac = float(col_info["clip_frac"])

    x = normalize(
        torch.from_numpy(np.array(rgb_u8, copy=True)).permute(2, 0, 1).float() / 255.0,
        spec.mean,
        spec.std,
    )
    support_t = (
        torch.from_numpy(support_f32).unsqueeze(0)
        if mask_valid
        else torch.zeros((1, size, size), dtype=torch.float32)
    )
    content_t = torch.from_numpy(content_f32).unsqueeze(0)
    gate_sampled_t = torch.tensor([sampled[k] for k in TRANSFORM_ORDER], dtype=torch.bool)
    gate_effective_t = torch.tensor([effective[k] for k in TRANSFORM_ORDER], dtype=torch.bool)

    return {
        "image": x,
        "content": content_t,
        "support": support_t,
        "mask_valid": bool(mask_valid),
        "actual_view": actual_view,
        "requested_view": requested_view,
        "protected_intact": bool(protected_intact),
        "view_fallback": bool(view_fallback),
        "fallback": fallback_reason,
        "clip_frac": float(clip_frac),
        "rotation_deg": float(rot_angle),
        "gate_sampled": gate_sampled_t,
        "gate_effective": gate_effective_t,
        "no_transform_applied": bool((not protected_intact) and (not any(effective.values()))),
    }


class RgbCampaignDataset(Dataset):
    """Dataset for the 6-row RGB-only campaign (strictly train/val only; test forbidden)."""

    def __init__(
        self,
        root: Path,
        cfg: Config,
        rows: list[dict[str, object]],
        partition: str,
        *,
        mixed_views: bool = True,
        epoch: int = 1,
        index: dict[str, object] | None = None,
    ):
        if partition not in ("train", "val"):
            raise ValueError(f"RGB campaign dataset permits only train/val, got {partition!r}")
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.rows = list(rows)
        self.partition = partition
        self.train = partition == "train"
        self.mixed_views = bool(mixed_views)
        self.epoch = int(epoch)
        self.index = index if index is not None else load_index(self.root, cfg)
        self.spec = ENCODERS[cfg.model.name]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, object]:
        row = self.rows[i]
        sid = str(row["sample_id"])
        attrs = self.cfg.model.attributes

        if self.train:
            item = apply_rgb_transforms(
                self.root,
                self.cfg,
                row,
                self.index,
                mixed_views=self.mixed_views,
                epoch=self.epoch,
            )
            item.update(
                sample_id=sid,
                path=str(row["relative_path"]),
                joint=joint_id([row[a] for a in attrs], attrs),
                attributes={a: VOCAB[a].index(row[a]) for a in attrs},
            )
            return item

        # Validation ALWAYS uses full original uncropped RGB with deterministic resize & norm.
        # Content mask is derived strictly from image geometry; cached support is placed ONLY
        # under eval_support/eval_mask_valid for post-hoc mask agreement telemetry (never fed to model).
        img, fg_u8, rec = _read_native_view_and_fg(
            self.root, self.cfg.data.cache_version, row, self.index, "uncropped"
        )
        rgb_u8, content_np = deterministic_letterbox_rgb(
            img, self.cfg.data.size, self.spec.interpolation
        )
        _, eval_sup_np, _ = project_aligned_planes(
            img, fg_u8, self.cfg.data.size, self.spec.interpolation, angle_deg=0.0
        )
        mask_valid = bool(rec["color_valid"][0]) and not bool(rec["reason"])
        x = normalize(
            torch.from_numpy(np.array(rgb_u8, copy=True)).permute(2, 0, 1).float() / 255.0,
            self.spec.mean,
            self.spec.std,
        )
        return {
            "image": x,
            "content": torch.from_numpy(content_np).unsqueeze(0),
            "eval_support": torch.from_numpy(eval_sup_np).unsqueeze(0)
            if mask_valid
            else torch.zeros((1, self.cfg.data.size, self.cfg.data.size), dtype=torch.float32),
            "eval_mask_valid": bool(mask_valid),
            "actual_view": "original",
            "protected_intact": True,
            "fallback": str(rec["reason"]),
            "sample_id": sid,
            "path": str(row["relative_path"]),
            "joint": joint_id([row[a] for a in attrs], attrs),
            "attributes": {a: VOCAB[a].index(row[a]) for a in attrs},
        }


def make_rgb_loader(
    root: Path,
    cfg: Config,
    rows: list[dict[str, object]],
    partition: str,
    *,
    mixed_views: bool = True,
    epoch_index: int = 0,
    index: dict[str, object] | None = None,
) -> DataLoader:
    """Build deterministic seeded DataLoader without duplicate persistent idle worker pools."""
    train = partition == "train"
    ordered_rows = sorted(rows, key=lambda r: str(r["sample_id"]))
    ds = RgbCampaignDataset(
        root,
        cfg,
        ordered_rows,
        partition,
        mixed_views=mixed_views,
        epoch=epoch_index + 1,
        index=index,
    )
    gen = torch.Generator().manual_seed(int(cfg.training.seed) + int(epoch_index))
    workers = int(cfg.training.workers)
    return DataLoader(
        ds,
        batch_size=int(cfg.training.batch),
        shuffle=train,
        num_workers=workers,
        multiprocessing_context="spawn" if workers > 0 else None,
        persistent_workers=False,
        pin_memory=(cfg.training.device == "cuda"),
        worker_init_fn=worker_seed,
        generator=gen,
    )


def compute_joint_class_weights(
    train_rows: list[dict[str, object]], attrs: list[str] | tuple[str, ...] = ATTRS
) -> torch.Tensor:
    """Inverse square-root joint-class weights normalized to exact unit mean across training samples."""
    n_classes = 2 ** len(attrs)
    labels = [joint_id([r[a] for a in attrs], attrs) for r in train_rows]
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=n_classes).double()
    if (counts <= 0).any():
        raise ValueError(f"missing joint class in training rows: {counts.tolist()}")
    raw = counts.rsqrt()
    mean_over_samples = (counts * raw).sum() / counts.sum()
    weights = (raw / mean_over_samples).float()
    return weights


def _read_exif_wave(path: Path) -> str:
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            dt = exif.get_ifd(0x8769).get(36867)
    except (OSError, ValueError, KeyError, AttributeError):
        return "unknown"
    if not dt:
        return "unknown"
    month = str(dt)[:7].replace(":", "-")
    if month in EARLY_MONTHS:
        return "early"
    if month in LATE_MONTHS:
        return "late"
    return f"other_{month}"


def audit_dev_waves(
    root: Path,
    rows: list[dict[str, object]],
    mapping: dict[str, str],
    *,
    raw_dir: str = "data/raw",
    attrs: list[str] | tuple[str, ...] = ATTRS,
) -> dict[str, object]:
    """Audit train & val counts by wave x joint class (strictly dev only; never touches test)."""
    root = Path(root).resolve()
    raw_base = confined(root, raw_dir)
    n_classes = 2 ** len(attrs)
    dev_wave_of: dict[str, str] = {}
    counts: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}}
    totals: dict[str, dict[str, int]] = {"train": Counter(), "val": Counter()}

    for row in sorted(rows, key=lambda r: str(r["sample_id"])):
        sid = str(row["sample_id"])
        part = mapping.get(sid)
        if part not in ("train", "val"):
            continue
        cls_id = joint_id([row[a] for a in attrs], attrs)
        img_path = confined(raw_base, str(row["relative_path"]))
        wave = _read_exif_wave(img_path)
        dev_wave_of[sid] = wave
        counts[part].setdefault(wave, [0] * n_classes)[cls_id] += 1
        totals[part][wave] += 1

    return {
        "schema": 1,
        "scope": "development_train_val_only",
        "test_inspected": False,
        "wave_totals": {p: dict(sorted(c.items())) for p, c in totals.items()},
        "wave_by_joint_class": {
            p: {w: counts[p][w] for w in sorted(counts[p])} for p in ("train", "val")
        },
        "dev_wave_of": dev_wave_of,
    }
