"""Permanent toggleable train-time augmentations, mixed-view sampler, donor bank, and diagnostics."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize

from seedra.config import Config
from seedra.data.datasets import worker_seed
from seedra.data.native import NEUTRAL
from seedra.data.offline import base_dir, load_index, payload, record_dir
from seedra.models.pins import ALL_ENCODERS
from seedra.schema import ATTRS, VOCAB, confined, file_hash, fingerprint, joint_id
from seedra.training import runs

register_heif_opener()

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
    "policy": "crop_first_view_then_independent_protection",
    "view_draw_first": {"cropped": 0.50, "segmented": 0.50, "original": 0.0},
    "independent_protected_prob": 0.50,
    "expected_unconditional_rates": {
        "protected_cropped": 0.25,
        "eligible_cropped": 0.25,
        "protected_segmented": 0.25,
        "eligible_segmented": 0.25,
    },
    "invalid_localization_fallback": "original",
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

# Paired full-RGB photometric stress conditions (reported separately from clean validation).
PHOTOMETRIC_CONDITIONS: tuple[tuple[str, dict[str, object]], ...] = (
    ("identity", {"kind": "identity"}),
    ("ev_m035", {"kind": "gain", "rgb": [2.0**-0.35] * 3}),
    ("ev_p035", {"kind": "gain", "rgb": [2.0**0.35] * 3}),
    ("ev_m070", {"kind": "gain", "rgb": [2.0**-0.70] * 3}),
    ("ev_p070", {"kind": "gain", "rgb": [2.0**0.70] * 3}),
    ("wb_warm10", {"kind": "gain", "rgb": [1.10, 1.00, 0.90]}),
    ("wb_cool10", {"kind": "gain", "rgb": [0.90, 1.00, 1.10]}),
    ("wb_warm20", {"kind": "gain", "rgb": [1.20, 1.00, 0.80]}),
    ("wb_cool20", {"kind": "gain", "rgb": [0.80, 1.00, 1.20]}),
    ("ev_m035_wb_cool15", {"kind": "gain", "rgb": [2.0**-0.35 * g for g in (0.85, 1.00, 1.15)]}),
    ("ev_p035_wb_warm15", {"kind": "gain", "rgb": [2.0**0.35 * g for g in (1.15, 1.00, 0.85)]}),
    ("sat_070", {"kind": "saturation", "factor": 0.70}),
    ("grayscale", {"kind": "saturation", "factor": 0.0}),
    ("equalized_fg_means", {"kind": "equalized_fg_means"}),
    ("blur_1modelpx", {"kind": "blur_1modelpx"}),
    ("jpeg_q75", {"kind": "jpeg_q75"}),
)


# Frozen safeguards for training-only colour-balanced counterfactual donor sampling (Section 4.1).
COLOR_CLUSTER_SEED = 20261215
COLOR_CLUSTER_MIN_CHROMA = 10.0
COLOR_CLUSTER_MIN_STRATUM_SUPPORT = 10
COLOR_CLUSTER_MIN_POOL_SUPPORT = 10
COLOR_CLUSTER_MIN_HUE_SEP_DEG = 20.0
VALID_DONOR_SAMPLING_MODES: tuple[str, ...] = ("uniform", "color_balanced")

COLOR_CLUSTER_SPEC: dict[str, object] = {
    "algorithm": "deterministic_kmeans_k2_circular_hue_cos_sin",
    "clustering_seed": COLOR_CLUSTER_SEED,
    "n_clusters": 2,
    "n_init": 20,
    "min_chroma_lab": COLOR_CLUSTER_MIN_CHROMA,
    "min_stratum_cluster_support": COLOR_CLUSTER_MIN_STRATUM_SUPPORT,
    "min_pool_cluster_support": COLOR_CLUSTER_MIN_POOL_SUPPORT,
    "min_hue_separation_deg": COLOR_CLUSTER_MIN_HUE_SEP_DEG,
    "neutral_handling": "proportional_to_original_pool_frequency",
    "rare_cluster_handling": "retained_at_original_pool_frequency_without_oversampling",
    "fallback_policy": "uniform_within_quality_pool",
    "canonical_ordering": "ascending_circular_mean_hue_deg_0_360",
}


@dataclass(frozen=True)
class AugmentPolicy:
    """Permanent train-time augmentation policy (all ON by default, toggleable OFF via CLI)."""

    mixed_views: bool = True
    rotation: bool = True
    brightness: bool = True
    contrast: bool = True
    soft_shadow: bool = True
    colour_jitter: bool = True
    partial_fg_color_norm: bool = True
    grayscale: bool = True
    fg_hue_lab_deg: float | None = None
    quality_cf_chroma: bool = False
    quality_cf_donor_sampling: str = "uniform"

    def __post_init__(self) -> None:
        if self.quality_cf_donor_sampling not in VALID_DONOR_SAMPLING_MODES:
            raise ValueError(
                f"invalid quality_cf_donor_sampling={self.quality_cf_donor_sampling!r}; "
                f"expected one of {VALID_DONOR_SAMPLING_MODES}"
            )

    def gate_enabled(self, name: str) -> bool:
        return bool(getattr(self, name))

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = asdict(self)
        if d.get("fg_hue_lab_deg") is None:
            d.pop("fg_hue_lab_deg", None)
        if not d.get("quality_cf_chroma"):
            d.pop("quality_cf_chroma", None)
            d.pop("quality_cf_donor_sampling", None)
        elif d.get("quality_cf_donor_sampling") == "uniform":
            d.pop("quality_cf_donor_sampling", None)
        return d

    def any_colour_or_geom_enabled(self) -> bool:
        return any(self.gate_enabled(k) for k in TRANSFORM_ORDER)


def keyed_rng(seed: int, epoch: int, sample_id: str, op: str) -> random.Random:
    """Independent deterministic RNG keyed strictly by (seed, epoch, sample_id, op)."""
    token = f"seedra-rgb|{seed}|{epoch}|{sample_id}|{op}".encode()
    digest = hashlib.sha256(token).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _diag_rng(seed: int, *parts: object) -> random.Random:
    return random.Random(int(fingerprint([int(seed), *parts])[:16], 16))


def srgb_to_linear(arr_01: np.ndarray) -> np.ndarray:
    a = np.clip(arr_01.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def linear_to_srgb(arr_lin: np.ndarray) -> np.ndarray:
    a = np.clip(arr_lin.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)


_LAB_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_LAB_M_XYZ2RGB = np.linalg.inv(_LAB_M_RGB2XYZ)
_LAB_WP = _LAB_M_RGB2XYZ @ np.ones(3, dtype=np.float64)
_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def _lin_rgb_to_lab(lin_n3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert linear sRGB pixels `[N, 3]` in `[0, 1]` to exact D65 CIE Lab `(L*, a*, b*)`."""
    fg_lin = np.clip(lin_n3.astype(np.float64, copy=False), 0.0, 1.0)
    xyz_n = (fg_lin @ _LAB_M_RGB2XYZ.T) / _LAB_WP
    f_xyz = np.where(xyz_n > _LAB_EPS, np.cbrt(xyz_n), (_LAB_KAPPA * xyz_n + 16.0) / 116.0)
    l_s = 116.0 * f_xyz[:, 1] - 16.0
    a_s = 500.0 * (f_xyz[:, 0] - f_xyz[:, 1])
    b_s = 200.0 * (f_xyz[:, 1] - f_xyz[:, 2])
    return l_s, a_s, b_s


def _lab_to_lin_rgb(l_s: np.ndarray, a_s: np.ndarray, b_s: np.ndarray) -> np.ndarray:
    fy = (l_s + 16.0) / 116.0
    fx = fy + a_s / 500.0
    fz = fy - b_s / 200.0
    xr = np.where(fx**3 > _LAB_EPS, fx**3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = np.where(l_s > _LAB_KAPPA * _LAB_EPS, ((l_s + 16.0) / 116.0) ** 3, l_s / _LAB_KAPPA)
    zr = np.where(fz**3 > _LAB_EPS, fz**3, (116.0 * fz - 16.0) / _LAB_KAPPA)
    return (np.stack([xr, yr, zr], axis=-1) * _LAB_WP) @ _LAB_M_XYZ2RGB.T


def _lab_to_in_gamut_lin_rgb(
    l_s: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    *,
    bisect_steps: int = 12,
) -> tuple[np.ndarray, float]:
    """Map target `(L*, a*, b*)` to in-gamut linear sRGB preserving L* via radial chroma bisection."""
    lin_out = _lab_to_lin_rgb(l_s, a_t, b_t)
    oog = np.any((lin_out < -1e-6) | (lin_out > 1.0 + 1e-6), axis=-1)
    if oog.any():
        idx = np.nonzero(oog)[0]
        l_sub, a_sub, b_sub = l_s[idx], a_t[idx], b_t[idx]
        lo = np.zeros(len(idx), dtype=np.float64)
        hi = np.ones(len(idx), dtype=np.float64)
        for _ in range(bisect_steps):
            mid = 0.5 * (lo + hi)
            cand = _lab_to_lin_rgb(l_sub, mid * a_sub, mid * b_sub)
            in_g = np.all((cand >= 0.0) & (cand <= 1.0), axis=-1)
            lo = np.where(in_g, mid, lo)
            hi = np.where(in_g, hi, mid)
        lin_out[idx] = _lab_to_lin_rgb(l_sub, lo * a_sub, lo * b_sub)
    return np.clip(lin_out, 0.0, 1.0), float(oog.mean())


def rotate_fg_lab_linear_in_gamut(
    lin_hw3: np.ndarray,
    fg_mask_hw: np.ndarray,
    angle_deg: float,
    *,
    bisect_steps: int = 12,
) -> tuple[np.ndarray, float]:
    """Rotate foreground CIE Lab chroma at fixed L* in linear RGB with exact radial gamut mapping.

    Leaves every pixel outside `fg_mask_hw` (background and letterbox padding) bit-for-bit untouched.
    Returns `(updated_linear_rgb_f32, gamut_compressed_fg_fraction)`.
    """
    if abs(angle_deg) <= 1e-6 or not bool(fg_mask_hw.any()):
        return lin_hw3, 0.0

    l_s, a_s, b_s = _lin_rgb_to_lab(lin_hw3[fg_mask_hw])
    rad = math.radians(angle_deg)
    c_r, s_r = math.cos(rad), math.sin(rad)
    a_rot = c_r * a_s - s_r * b_s
    b_rot = s_r * a_s + c_r * b_s
    lin_rot, oog_frac = _lab_to_in_gamut_lin_rgb(l_s, a_rot, b_rot, bisect_steps=bisect_steps)

    out = lin_hw3.copy()
    out[fg_mask_hw] = lin_rot.astype(np.float32)
    return out, oog_frac


def transfer_fg_lab_chroma_in_gamut(
    rgb_u8: np.ndarray,
    fg_mask_hw: np.ndarray,
    donor_mean_a: float,
    donor_mean_b: float,
    *,
    bisect_steps: int = 12,
) -> tuple[np.ndarray, dict[str, float]]:
    """Shift foreground CIE Lab chroma mean `(a*, b*)` to donor mean while preserving L* & local deltas.

    For each foreground pixel:
        a_new = a_source - mean_a_source + mean_a_donor
        b_new = b_source - mean_b_source + mean_b_donor
    Luminance L* is preserved exactly; out-of-gamut pixels undergo radial chroma compression.
    Every pixel outside `fg_mask_hw` (background and letterbox padding) is copied bit-for-bit.
    """
    if not bool(fg_mask_hw.any()):
        return rgb_u8.copy(), {
            "gamut_compressed_frac": 0.0,
            "src_mean_a": 0.0,
            "src_mean_b": 0.0,
            "delta_a": 0.0,
            "delta_b": 0.0,
        }

    fg_lin = srgb_to_linear(rgb_u8[fg_mask_hw].astype(np.float32) / 255.0)
    l_s, a_s, b_s = _lin_rgb_to_lab(fg_lin)
    src_mean_a = float(a_s.mean())
    src_mean_b = float(b_s.mean())
    delta_a = float(donor_mean_a) - src_mean_a
    delta_b = float(donor_mean_b) - src_mean_b
    if abs(delta_a) <= 1e-9 and abs(delta_b) <= 1e-9:
        return rgb_u8.copy(), {
            "gamut_compressed_frac": 0.0,
            "src_mean_a": src_mean_a,
            "src_mean_b": src_mean_b,
            "delta_a": 0.0,
            "delta_b": 0.0,
        }

    a_new = a_s + delta_a
    b_new = b_s + delta_b
    lin_new, oog_frac = _lab_to_in_gamut_lin_rgb(l_s, a_new, b_new, bisect_steps=bisect_steps)

    out = rgb_u8.copy()
    out[fg_mask_hw] = np.rint(linear_to_srgb(lin_new.astype(np.float32)) * 255.0).astype(np.uint8)
    return out, {
        "gamut_compressed_frac": oog_frac,
        "src_mean_a": src_mean_a,
        "src_mean_b": src_mean_b,
        "delta_a": delta_a,
        "delta_b": delta_b,
    }


def _circular_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    d = abs(float(a_deg) - float(b_deg)) % 360.0
    return min(d, 360.0 - d)


def _fit_stratum_hue_clusters(
    donors: list[dict[str, object]],
    *,
    clustering_seed: int = COLOR_CLUSTER_SEED,
    min_chroma: float = COLOR_CLUSTER_MIN_CHROMA,
    min_stratum_support: int = COLOR_CLUSTER_MIN_STRATUM_SUPPORT,
    min_pool_support: int = COLOR_CLUSTER_MIN_POOL_SUPPORT,
    min_hue_sep_deg: float = COLOR_CLUSTER_MIN_HUE_SEP_DEG,
) -> dict[str, object]:
    """Fit deterministic 2-cluster circular hue K-means strictly on one training stratum.

    Low-chroma donors (`C* < min_chroma`) are excluded from hue fitting and retained in a separate
    neutral pool. Applies support and circular angular-separation safeguards, falling back cleanly
    to uniform sampling when distinct supported colour groups cannot be established.
    """
    chromatic = [d for d in donors if float(d["chroma"]) >= min_chroma]
    neutral = [d for d in donors if float(d["chroma"]) < min_chroma]

    for d in neutral:
        d["color_cluster"] = "neutral"

    fallback_reason: str | None = None
    cluster_centers: dict[str, dict[str, float | int]] = {}
    sep_deg = 0.0

    if len(chromatic) < 2 * min_stratum_support:
        fallback_reason = "insufficient_chromatic_stratum_support"
        for d in chromatic:
            d["color_cluster"] = "uniform"
    else:
        emb = np.array(
            [
                [
                    math.cos(math.radians(float(d["hue_deg"]))),
                    math.sin(math.radians(float(d["hue_deg"]))),
                ]
                for d in chromatic
            ],
            dtype=np.float64,
        )
        km = KMeans(n_clusters=2, n_init=20, random_state=int(clustering_seed)).fit(emb)
        raw_labels = km.labels_
        raw_groups: list[tuple[float, list[dict[str, object]]]] = []
        for k in (0, 1):
            sub = [chromatic[i] for i in range(len(chromatic)) if int(raw_labels[i]) == k]
            if not sub:
                continue
            c_cos = float(np.mean([math.cos(math.radians(float(x["hue_deg"]))) for x in sub]))
            c_sin = float(np.mean([math.sin(math.radians(float(x["hue_deg"]))) for x in sub]))
            hue_c = math.degrees(math.atan2(c_sin, c_cos)) % 360.0
            raw_groups.append((hue_c, sub))
        raw_groups.sort(key=lambda t: t[0])

        if len(raw_groups) < 2:
            fallback_reason = "degenerate_single_cluster"
            for d in chromatic:
                d["color_cluster"] = "uniform"
        else:
            sep_deg = _circular_angle_diff_deg(raw_groups[0][0], raw_groups[1][0])
            min_sz = min(len(raw_groups[0][1]), len(raw_groups[1][1]))
            for ci, (hue_c, sub) in enumerate(raw_groups):
                cluster_centers[f"cluster_{ci}"] = {
                    "hue_deg": round(hue_c, 2),
                    "mean_a": round(float(np.mean([float(x["mean_a"]) for x in sub])), 3),
                    "mean_b": round(float(np.mean([float(x["mean_b"]) for x in sub])), 3),
                    "mean_chroma": round(float(np.mean([float(x["chroma"]) for x in sub])), 3),
                    "total_count": len(sub),
                    "good_count": sum(1 for x in sub if x["quality"] == "good"),
                    "bad_count": sum(1 for x in sub if x["quality"] == "bad"),
                }
            if min_sz < min_stratum_support:
                fallback_reason = f"min_stratum_cluster_size_{min_sz}_lt_{min_stratum_support}"
                for d in chromatic:
                    d["color_cluster"] = "uniform"
            elif sep_deg < min_hue_sep_deg:
                fallback_reason = f"hue_separation_{sep_deg:.2f}deg_lt_{min_hue_sep_deg:.1f}deg"
                for d in chromatic:
                    d["color_cluster"] = "uniform"
            else:
                for ci, (_, sub) in enumerate(raw_groups):
                    cname = f"cluster_{ci}"
                    for d in sub:
                        d["color_cluster"] = cname

    stratum_balanced = fallback_reason is None
    quality_pools: dict[str, dict[str, object]] = {}
    for q in ("good", "bad"):
        q_donors = [d for d in donors if d["quality"] == q]
        n_q = len(q_donors)
        counts_q = Counter(str(d["color_cluster"]) for d in q_donors)
        if not stratum_balanced:
            q_mode = "uniform_fallback"
            q_reason = fallback_reason
            supported = []
            exp_probs = {"uniform_fallback": 1.0 if n_q > 0 else 0.0}
        else:
            supported = [
                c for c in ("cluster_0", "cluster_1") if counts_q.get(c, 0) >= min_pool_support
            ]
            if len(supported) < 2:
                q_mode = "uniform_fallback"
                q_reason = "fewer_than_two_supported_clusters_in_quality_pool"
                exp_probs = {
                    k: round(v / max(1, n_q), 6) for k, v in sorted(counts_q.items()) if v > 0
                }
            else:
                q_mode = "color_balanced"
                q_reason = None
                n_neut = counts_q.get("neutral", 0)
                n_rare = sum(
                    counts_q.get(c, 0) for c in ("cluster_0", "cluster_1") if c not in supported
                )
                p_prop = (n_neut + n_rare) / max(1, n_q)
                p_bal = (1.0 - p_prop) / len(supported)
                exp_probs = {c: round(p_bal, 6) for c in supported}
                if n_neut:
                    exp_probs["neutral"] = round(n_neut / n_q, 6)
                if n_rare:
                    exp_probs["rare_cluster"] = round(n_rare / n_q, 6)
        quality_pools[q] = {
            "total_donors": n_q,
            "bucket_counts": dict(sorted(counts_q.items())),
            "supported_clusters": supported,
            "effective_mode": q_mode,
            "fallback_reason": q_reason,
            "expected_bucket_probs": exp_probs,
        }

    return {
        "stratum_balanced": stratum_balanced,
        "fallback_reason": fallback_reason,
        "total_donors": len(donors),
        "chromatic_donors": len(chromatic),
        "neutral_donors": len(neutral),
        "hue_separation_deg": round(sep_deg, 2),
        "cluster_centers": cluster_centers,
        "quality_pools": quality_pools,
    }


def build_fg_chroma_donor_bank(
    root: Path,
    cache_version: str,
    train_rows: list[dict[str, object]],
    *,
    allowed_train_ids: set[str] | None = None,
    forbidden_ids: set[str] | None = None,
    clustering_seed: int = COLOR_CLUSTER_SEED,
    min_chroma: float = COLOR_CLUSTER_MIN_CHROMA,
    min_stratum_support: int = COLOR_CLUSTER_MIN_STRATUM_SUPPORT,
    min_pool_support: int = COLOR_CLUSTER_MIN_POOL_SUPPORT,
    min_hue_sep_deg: float = COLOR_CLUSTER_MIN_HUE_SEP_DEG,
) -> dict[str, object]:
    """Build strictly training-only foreground Lab chroma donor pools from native_union_v1 metadata.

    Pools are indexed by `(license_status, crop_type)` -> `quality` (`good`/`bad`) so counterfactual
    donors match crop type & license status while allowing 50/50 quality-independent donor sampling.
    Also fits deterministic training-only circular hue clusters per stratum for colour-balanced
    donor sampling with documented support, neutral, and separation safeguards.
    """
    root = Path(root).resolve()
    ordered = sorted(train_rows, key=lambda r: str(r["sample_id"]))
    row_ids = {str(r["sample_id"]) for r in ordered}
    if allowed_train_ids is not None:
        outside = sorted(row_ids - allowed_train_ids)
        if outside:
            raise ValueError(
                f"training-only chroma donor bank received non-training IDs (first: {outside[:3]})"
            )
    if forbidden_ids:
        leak = sorted(row_ids & forbidden_ids)
        if leak:
            raise ValueError(
                f"training-only chroma donor bank forbids val/test IDs (first: {leak[:3]})"
            )

    rdir = record_dir(root, cache_version)
    pools: dict[tuple[str, str], dict[str, list[dict[str, object]]]] = {}
    donor_ids: set[str] = set()
    skipped_invalid = 0
    for row in ordered:
        sid = str(row["sample_id"])
        rec = json.loads((rdir / f"{sid}.json").read_text())
        if not bool(rec["color_valid"][0]) or bool(rec["reason"]):
            skipped_invalid += 1
            continue
        mean_a = float(rec["color_abs"][1]) * 128.0
        mean_b = float(rec["color_abs"][2]) * 128.0
        if not (math.isfinite(mean_a) and math.isfinite(mean_b)):
            skipped_invalid += 1
            continue
        lic = str(row["license_status"])
        crop = str(row["crop_type"])
        qual = str(row["quality"])
        bucket = pools.setdefault((lic, crop), {"good": [], "bad": []})
        if qual not in bucket:
            raise ValueError(f"unexpected donor quality {qual!r} for {sid}")
        chroma = math.hypot(mean_a, mean_b)
        hue_deg = math.degrees(math.atan2(mean_b, mean_a)) % 360.0
        bucket[qual].append(
            {
                "sample_id": sid,
                "license_status": lic,
                "crop_type": crop,
                "quality": qual,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "chroma": chroma,
                "hue_deg": hue_deg,
                "is_neutral": bool(chroma < min_chroma),
                "color_cluster": "uniform",
            }
        )
        donor_ids.add(sid)

    color_clustering: dict[str, dict[str, object]] = {}
    for (lic, crop), qmap in sorted(pools.items()):
        all_stratum = qmap["good"] + qmap["bad"]
        color_clustering[f"{lic}_{crop}"] = _fit_stratum_hue_clusters(
            all_stratum,
            clustering_seed=clustering_seed,
            min_chroma=min_chroma,
            min_stratum_support=min_stratum_support,
            min_pool_support=min_pool_support,
            min_hue_sep_deg=min_hue_sep_deg,
        )

    pool_counts = {
        f"{lic}_{crop}": {"good": len(qmap["good"]), "bad": len(qmap["bad"])}
        for (lic, crop), qmap in sorted(pools.items())
    }
    return {
        "schema": 2,
        "partition": "train",
        "cache_version": cache_version,
        "donor_count": len(donor_ids),
        "skipped_invalid_mask": skipped_invalid,
        "donor_ids": frozenset(donor_ids),
        "pool_counts": pool_counts,
        "clustering_spec": {
            **COLOR_CLUSTER_SPEC,
            "clustering_seed": int(clustering_seed),
            "min_chroma_lab": float(min_chroma),
            "min_stratum_cluster_support": int(min_stratum_support),
            "min_pool_cluster_support": int(min_pool_support),
            "min_hue_separation_deg": float(min_hue_sep_deg),
        },
        "color_clustering": color_clustering,
        "pools": pools,
    }


def select_fg_chroma_donor(
    donor_bank: dict[str, object],
    *,
    sample_id: str,
    license_status: str,
    crop_type: str,
    seed: int,
    epoch: int,
    mode: str = "uniform",
) -> dict[str, object] | None:
    """Deterministically select a training-only donor matching (license_status, crop_type).

    Selects donor quality 50/50 (`good`/`bad`) independently of source quality when both pools
    have valid candidates after excluding `sample_id` itself.
    When `mode == "color_balanced"`, balances supported chromatic clusters within the chosen
    quality pool while retaining neutral and rare/unsupported donors at their original pool
    frequency; falls back cleanly to uniform selection whenever <2 supported clusters exist.
    """
    if mode not in VALID_DONOR_SAMPLING_MODES:
        raise ValueError(f"invalid donor sampling mode: {mode!r}")
    if donor_bank.get("partition") != "train":
        raise ValueError("chroma donor bank must be strictly training-only")
    strata = donor_bank["pools"].get((str(license_status), str(crop_type)))
    if not strata:
        return None
    good_pool = [d for d in strata["good"] if d["sample_id"] != sample_id]
    bad_pool = [d for d in strata["bad"] if d["sample_id"] != sample_id]
    if not good_pool and not bad_pool:
        return None

    q_rng = keyed_rng(seed, epoch, sample_id, "cf_chroma_donor_quality")
    d_rng = keyed_rng(seed, epoch, sample_id, "cf_chroma_donor_pick")
    if good_pool and bad_pool:
        chosen_pool = good_pool if q_rng.random() < 0.50 else bad_pool
    else:
        chosen_pool = good_pool if good_pool else bad_pool

    if mode == "uniform":
        donor = chosen_pool[d_rng.randrange(len(chosen_pool))]
        if donor["sample_id"] == sample_id:
            raise AssertionError("donor selection failed to exclude source sample")
        return {**donor, "sampling_mode": "uniform", "donor_bucket": "uniform"}

    stratum_key = f"{license_status}_{crop_type}"
    cl_info = (donor_bank.get("color_clustering") or {}).get(stratum_key) or {}
    min_pool_sup = int(
        (donor_bank.get("clustering_spec") or {}).get(
            "min_pool_cluster_support", COLOR_CLUSTER_MIN_POOL_SUPPORT
        )
    )
    if not cl_info.get("stratum_balanced"):
        donor = chosen_pool[d_rng.randrange(len(chosen_pool))]
        if donor["sample_id"] == sample_id:
            raise AssertionError("donor selection failed to exclude source sample")
        return {**donor, "sampling_mode": "uniform_fallback", "donor_bucket": "uniform_fallback"}

    neutral_pool = [d for d in chosen_pool if d.get("color_cluster") == "neutral"]
    c0_pool = [d for d in chosen_pool if d.get("color_cluster") == "cluster_0"]
    c1_pool = [d for d in chosen_pool if d.get("color_cluster") == "cluster_1"]
    chrom_buckets = {"cluster_0": c0_pool, "cluster_1": c1_pool}
    supported = [k for k in ("cluster_0", "cluster_1") if len(chrom_buckets[k]) >= min_pool_sup]
    if len(supported) < 2:
        donor = chosen_pool[d_rng.randrange(len(chosen_pool))]
        if donor["sample_id"] == sample_id:
            raise AssertionError("donor selection failed to exclude source sample")
        return {**donor, "sampling_mode": "uniform_fallback", "donor_bucket": "uniform_fallback"}

    rare_pool = [d for k, plist in chrom_buckets.items() if k not in supported for d in plist]
    prop_pool = neutral_pool + rare_pool
    n_total = len(chosen_pool)
    p_prop = len(prop_pool) / float(n_total)
    p_bal = 1.0 - p_prop
    c_rng = keyed_rng(seed, epoch, sample_id, "cf_chroma_donor_cluster")
    u = c_rng.random()

    if prop_pool and u < p_prop:
        donor = prop_pool[d_rng.randrange(len(prop_pool))]
        bucket_tag = "neutral" if donor.get("color_cluster") == "neutral" else "rare_cluster"
    else:
        pos = (u - p_prop) / max(1e-12, p_bal)
        idx_c = min(len(supported) - 1, int(pos * len(supported)))
        bucket_tag = supported[idx_c]
        sub_pool = chrom_buckets[bucket_tag]
        donor = sub_pool[d_rng.randrange(len(sub_pool))]

    if donor["sample_id"] == sample_id:
        raise AssertionError("donor selection failed to exclude source sample")
    return {**donor, "sampling_mode": "color_balanced", "donor_bucket": bucket_tag}


def deterministic_letterbox_rgb(
    image: Image.Image,
    size: int,
    interpolation: str = "bicubic",
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic aspect-preserving resize + neutral letterbox pad for RGB-only val/inference."""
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
    """Single aspect-preserving spatial transform for RGB, foreground mask, and valid-content mask."""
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


def _resolve_sample_cache(
    root: Path, cache_version: str, index: dict[str, object], sid: str
) -> tuple[Path, Path, str, str | None]:
    """Resolve (base_dir, record_dir, cache_version, expected_digest) for one sample ID."""
    extra = (index.get("_extra_sources") or {}).get(sid)
    if extra is not None:
        c_base = Path(str(extra["base_dir"]))
        c_ver = str(extra["cache_version"])
        return c_base, c_base / "records" / c_ver, c_ver, str(extra["record_digest"])
    return (
        base_dir(root),
        record_dir(root, cache_version),
        cache_version,
        index["records"].get(sid),
    )


def read_native_view_and_fg(
    root: Path,
    cache_version: str,
    row: dict[str, object],
    index: dict[str, object],
    view_key: str,
) -> tuple[Image.Image, np.ndarray, dict[str, object]]:
    """Read one verified native view PNG and aligned binary foreground by ID."""
    sid = str(row["sample_id"])
    bdir, rdir, eff_ver, expected_digest = _resolve_sample_cache(root, cache_version, index, sid)
    record = json.loads((rdir / f"{sid}.json").read_text())
    if record["raw_sha256"] != row["sha256"] or fingerprint(record) != expected_digest:
        raise ValueError(f"native sample identity mismatch: {sid}")

    def _read_png(key: str) -> Image.Image:
        blob = payload(bdir, eff_ver, sid, key).read_bytes()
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
    policy: AugmentPolicy | None = None,
    force_gates: dict[str, bool] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply the 6 fixed-order colour gates on the eligible branch, preserving neutral fill."""
    pol = policy if policy is not None else AugmentPolicy()
    forced = force_gates or {}
    h, w = rgb_u8.shape[:2]
    is_seg = actual_view == "segmented"
    active_alpha = support_f32 if is_seg else content_f32
    real_mask = active_alpha > 0.5
    fg_mask = (support_f32 > 0.5) & (content_f32 > 0.5)

    def _gate(name: str, prob: float) -> tuple[bool, random.Random]:
        rng = keyed_rng(seed, epoch, sample_id, name)
        u = rng.random()
        if not pol.gate_enabled(name):
            return False, rng
        on = bool(forced[name]) if name in forced else (u < prob)
        return on, rng

    lin = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)
    clipped_any = np.zeros((h, w), dtype=bool)
    sampled: dict[str, bool] = {}
    effective: dict[str, bool] = {}
    params: dict[str, object] = {}
    any_colour = False

    # 1. Brightness (25%): uniform +-0.25 EV in linear light.
    on, rng = _gate("brightness", 0.25)
    sampled["brightness"] = on
    effective["brightness"] = on and bool(real_mask.any())
    if effective["brightness"]:
        ev = rng.uniform(-0.25, 0.25)
        params["brightness_ev"] = ev
        lin = lin * float(2.0**ev)
        any_colour = True

    # 2. Contrast (10%): uniform 0.8-1.2 about real content mean in linear light.
    on, rng = _gate("contrast", 0.10)
    sampled["contrast"] = on
    effective["contrast"] = on and bool(real_mask.any())
    if effective["contrast"]:
        factor = rng.uniform(0.8, 1.2)
        params["contrast_factor"] = factor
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
        params["shadow_theta"] = theta
        params["shadow_atten"] = atten
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = xx * math.cos(theta) + yy * math.sin(theta)
        p_vals = proj[real_mask]
        p_min, p_max = float(p_vals.min()), float(p_vals.max())
        t = np.clip((proj - p_min) / max(1e-6, p_max - p_min), 0.0, 1.0)
        ramp = 0.5 * (1.0 - np.cos(math.pi * t))
        shadow = (1.0 - atten * ramp).astype(np.float32)
        lin = lin * shadow[..., None]
        any_colour = True

    # 4. Colour jitter (50%): saturation 0.8-1.2, opposing R/B gains +-10%, hue component.
    on, rng = _gate("colour_jitter", 0.50)
    sampled["colour_jitter"] = on
    effective["colour_jitter"] = on and bool(real_mask.any())
    if effective["colour_jitter"]:
        sat = rng.uniform(0.8, 1.2)
        rb_delta = rng.uniform(-0.10, 0.10)
        hue_limit = float(pol.fg_hue_lab_deg) if pol.fg_hue_lab_deg is not None else 5.0
        hue_deg = rng.uniform(-hue_limit, hue_limit)
        params["jitter_sat"] = sat
        params["jitter_rb"] = rb_delta
        params["jitter_hue_deg"] = hue_deg
        lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
        lin = lum + sat * (lin - lum)
        gains = np.array([1.0 + rb_delta, 1.0, 1.0 - rb_delta], dtype=np.float32)
        lin = lin * gains
        if pol.fg_hue_lab_deg is not None:
            # Label-independent in-gamut foreground-only Lab hue rotation (skip invalid masks).
            if abs(hue_deg) > 1e-6 and mask_valid and fg_mask.any():
                clipped_any |= ((lin < 0.0) | (lin > 1.0)).any(axis=-1)
                lin, comp_frac = rotate_fg_lab_linear_in_gamut(lin, fg_mask, hue_deg)
                params["jitter_fg_hue_gamut_compressed_frac"] = comp_frac
        elif abs(hue_deg) > 1e-6:
            clipped_any |= ((lin < 0.0) | (lin > 1.0)).any(axis=-1)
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
            "params": params,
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
    out_u8[active_alpha <= 0.0] = NEUTRAL
    if effective["grayscale"]:
        out_u8[..., 1] = out_u8[..., 0]
        out_u8[..., 2] = out_u8[..., 0]
    return out_u8, {
        "sampled": sampled,
        "effective": effective,
        "params": params,
        "clip_frac": clip_frac,
        "any_colour": True,
    }


def apply_rgb_transforms(
    root: Path,
    cfg: Config,
    row: dict[str, object],
    index: dict[str, object],
    *,
    policy: AugmentPolicy | None = None,
    epoch: int = 1,
    force_branch: str | None = None,
    force_view: str | None = None,
    force_gates: dict[str, bool] | None = None,
    return_rgb_u8: bool = False,
    fg_chroma_donor_bank: dict[str, object] | None = None,
) -> dict[str, object]:
    """Execute exact training sampling for one sample without writing augmented data to disk."""
    pol = policy if policy is not None else AugmentPolicy()
    sid = str(row["sample_id"])
    seed = int(cfg.training.seed)
    size = int(cfg.data.size)
    spec = ALL_ENCODERS[cfg.model.name]
    cache_ver = cfg.data.cache_version

    _, rdir, _, _ = _resolve_sample_cache(root, cache_ver, index, sid)
    rec_path = rdir / f"{sid}.json"
    rec_meta = json.loads(rec_path.read_text())
    mask_valid = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
    fallback_reason = str(rec_meta["reason"])

    # Step A: select representation first (50% cropped / 50% segmented when mixed_views=True,
    # 100% cropped when mixed_views=False; 0% routine uncropped).
    if pol.mixed_views:
        vw_rng = keyed_rng(seed, epoch, sid, "view_first")
        vw_u = vw_rng.random()
        if force_view is not None:
            requested_view = force_view
        else:
            requested_view = "cropped" if vw_u < 0.50 else "segmented"
    else:
        requested_view = force_view if force_view is not None else "cropped"

    # Step B: independently protect 50% of draws within the selected view (never forces back to original).
    if not pol.any_colour_or_geom_enabled() and force_branch is None:
        protected_intact = True
    else:
        prot_rng = keyed_rng(seed, epoch, sid, "protected_gate")
        prot_u = prot_rng.random()
        protected_intact = (
            (force_branch == "intact") if force_branch is not None else (prot_u < 0.50)
        )

    # Invalid localization falls back to cached full RGB ("original") with mask_valid=False.
    if not mask_valid and requested_view != "original":
        actual_view = "original"
        view_fallback = True
    else:
        actual_view = requested_view
        view_fallback = False

    view_to_native = {"original": "uncropped", "cropped": "cropped", "segmented": "segmented"}
    img, fg_u8, _ = read_native_view_and_fg(
        root, cache_ver, row, index, view_to_native[actual_view]
    )

    sampled = dict.fromkeys(TRANSFORM_ORDER, False)
    effective = dict.fromkeys(TRANSFORM_ORDER, False)
    clip_frac = 0.0
    rot_angle = 0.0
    tx_params: dict[str, object] = {}

    if protected_intact:
        rgb_u8, support_f32, content_f32 = project_aligned_planes(
            img, fg_u8, size, spec.interpolation, angle_deg=0.0
        )
    else:
        forced = force_gates or {}
        rot_rng = keyed_rng(seed, epoch, sid, "rotation")
        rot_u = rot_rng.random()
        if not pol.rotation:
            rot_on = False
        else:
            rot_on = bool(forced["rotation"]) if "rotation" in forced else (rot_u < 0.50)
        sampled["rotation"] = rot_on
        effective["rotation"] = rot_on
        if rot_on:
            rot_angle = rot_rng.uniform(-180.0, 180.0)
            tx_params["rotation_deg"] = rot_angle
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
            policy=pol,
            force_gates=force_gates,
        )
        for k, v in col_info["sampled"].items():
            sampled[k] = bool(v)
        for k, v in col_info["effective"].items():
            effective[k] = bool(v)
        tx_params.update(col_info["params"])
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

    result: dict[str, object] = {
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

    if pol.quality_cf_chroma:
        fg_mask = (support_f32 > 0.5) & (content_f32 > 0.5)
        cf_valid = False
        cf_reason = "no_donor"
        cf_donor_id = ""
        cf_donor_quality = ""
        cf_donor_same_quality = False
        cf_donor_sampling_mode = ""
        cf_donor_bucket = ""
        cf_gamut_frac = 0.0
        cf_delta_a = 0.0
        cf_delta_b = 0.0
        cf_rgb_u8: np.ndarray | None = None
        cf_x = torch.zeros_like(x)

        if protected_intact:
            cf_reason = "protected_intact"
        elif (not mask_valid) or (not bool(fg_mask.any())):
            cf_reason = "invalid_mask"
        elif effective["grayscale"]:
            cf_reason = "grayscale"
        elif fg_chroma_donor_bank is not None:
            donor = select_fg_chroma_donor(
                fg_chroma_donor_bank,
                sample_id=sid,
                license_status=str(row["license_status"]),
                crop_type=str(row["crop_type"]),
                seed=seed,
                epoch=epoch,
                mode=pol.quality_cf_donor_sampling,
            )
            if donor is not None:
                cf_rgb_u8, cf_meta = transfer_fg_lab_chroma_in_gamut(
                    rgb_u8, fg_mask, float(donor["mean_a"]), float(donor["mean_b"])
                )
                cf_x = normalize(
                    torch.from_numpy(np.array(cf_rgb_u8, copy=True)).permute(2, 0, 1).float()
                    / 255.0,
                    spec.mean,
                    spec.std,
                )
                cf_valid = True
                cf_reason = "applied"
                cf_donor_id = str(donor["sample_id"])
                cf_donor_quality = str(donor["quality"])
                cf_donor_same_quality = cf_donor_quality == str(row["quality"])
                cf_donor_sampling_mode = str(donor.get("sampling_mode", "uniform"))
                cf_donor_bucket = str(donor.get("donor_bucket", "uniform"))
                cf_gamut_frac = float(cf_meta["gamut_compressed_frac"])
                cf_delta_a = float(cf_meta["delta_a"])
                cf_delta_b = float(cf_meta["delta_b"])

        result.update(
            cf_image=cf_x,
            cf_valid=bool(cf_valid),
            cf_reason=cf_reason,
            cf_donor_id=cf_donor_id,
            cf_donor_quality=cf_donor_quality,
            cf_donor_same_quality=bool(cf_donor_same_quality),
            cf_donor_sampling_mode=cf_donor_sampling_mode,
            cf_donor_bucket=cf_donor_bucket,
            cf_stratum=f"{row['license_status']}_{row['crop_type']}",
            cf_gamut_compressed_frac=float(cf_gamut_frac),
            cf_delta_a=float(cf_delta_a),
            cf_delta_b=float(cf_delta_b),
        )
        if return_rgb_u8:
            result["cf_rgb_u8"] = cf_rgb_u8

    if return_rgb_u8:
        result["rgb_u8"] = rgb_u8
        result["tx_params"] = tx_params
    return result


class RgbDataset(Dataset):
    """Unified RGB-only dataset for SEEDRA + matched baselines (strictly train/val; test forbidden)."""

    def __init__(
        self,
        root: Path,
        cfg: Config,
        rows: list[dict[str, object]],
        partition: str,
        *,
        policy: AugmentPolicy | None = None,
        epoch: int = 1,
        index: dict[str, object] | None = None,
        allowed_ids: set[str] | None = None,
        fg_chroma_donor_bank: dict[str, object] | None = None,
    ):
        if partition not in ("train", "val"):
            raise ValueError(f"RgbDataset permits only train/val, got {partition!r}")
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.rows = list(rows)
        if allowed_ids is not None:
            bad = [str(r["sample_id"]) for r in self.rows if str(r["sample_id"]) not in allowed_ids]
            if bad:
                raise ValueError(
                    f"partition routing violation: {len(bad)} IDs not permitted in {partition} "
                    f"(first: {bad[:3]})"
                )
        self.partition = partition
        self.train = partition == "train"
        self.policy = policy if policy is not None else AugmentPolicy()
        self.epoch = int(epoch)
        self.index = index if index is not None else load_index(self.root, cfg)
        self.spec = ALL_ENCODERS[cfg.model.name]
        if self.train and self.policy.quality_cf_chroma:
            if fg_chroma_donor_bank is not None:
                if fg_chroma_donor_bank.get("partition") != "train":
                    raise ValueError("fg_chroma_donor_bank must be strictly training-only")
                if allowed_ids is not None:
                    leak = set(fg_chroma_donor_bank["donor_ids"]) - allowed_ids
                    if leak:
                        raise ValueError("fg_chroma_donor_bank contains non-training IDs")
                self.fg_chroma_donor_bank = fg_chroma_donor_bank
            else:
                self.fg_chroma_donor_bank = build_fg_chroma_donor_bank(
                    self.root,
                    cfg.data.cache_version,
                    self.rows,
                    allowed_train_ids=allowed_ids,
                )
        else:
            self.fg_chroma_donor_bank = None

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
                policy=self.policy,
                epoch=self.epoch,
                fg_chroma_donor_bank=self.fg_chroma_donor_bank,
            )
            item.update(
                sample_id=sid,
                path=str(row["relative_path"]),
                joint=joint_id([row[a] for a in attrs], attrs),
                attributes={a: VOCAB[a].index(row[a]) for a in attrs},
            )
            return item

        # Deterministic validation on cached cropped RGB (local background retained).
        # Invalid localization falls back cleanly to cached full RGB ("original") in the denominator.
        rec_path = record_dir(self.root, self.cfg.data.cache_version) / f"{sid}.json"
        rec_meta = json.loads(rec_path.read_text())
        mask_valid = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
        requested_view = "cropped"
        if mask_valid:
            actual_view = "cropped"
            native_key = "cropped"
            view_fallback = False
        else:
            actual_view = "original"
            native_key = "uncropped"
            view_fallback = True

        img, fg_u8, rec = read_native_view_and_fg(
            self.root, self.cfg.data.cache_version, row, self.index, native_key
        )
        rgb_u8, content_np = deterministic_letterbox_rgb(
            img, self.cfg.data.size, self.spec.interpolation
        )
        _, eval_sup_np, _ = project_aligned_planes(
            img, fg_u8, self.cfg.data.size, self.spec.interpolation, angle_deg=0.0
        )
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
            "requested_view": requested_view,
            "actual_view": actual_view,
            "view_fallback": bool(view_fallback),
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
    policy: AugmentPolicy | None = None,
    epoch_index: int = 0,
    index: dict[str, object] | None = None,
    allowed_ids: set[str] | None = None,
    fg_chroma_donor_bank: dict[str, object] | None = None,
) -> DataLoader:
    """Build deterministic seeded DataLoader bound strictly by sample ID to the active partition."""
    train = partition == "train"
    ordered_rows = sorted(rows, key=lambda r: str(r["sample_id"]))
    ds = RgbDataset(
        root,
        cfg,
        ordered_rows,
        partition,
        policy=policy,
        epoch=epoch_index + 1,
        index=index,
        allowed_ids=allowed_ids,
        fg_chroma_donor_bank=fg_chroma_donor_bank,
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
    """Inverse square-root joint-class weights normalized to exact unit mean across training rows."""
    n_classes = 2 ** len(attrs)
    labels = [joint_id([r[a] for a in attrs], attrs) for r in train_rows]
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=n_classes).double()
    if (counts <= 0).any():
        raise ValueError(f"missing joint class in training rows: {counts.tolist()}")
    raw = counts.rsqrt()
    mean_over_samples = (counts * raw).sum() / counts.sum()
    return (raw / mean_over_samples).float()


# ---------------------------------------------------------------------------
# Training-only background donor bank, protected BG swap, and photometric diagnostics
# ---------------------------------------------------------------------------


def scale_dilation_px(size: int, base_at_512: int = 4) -> int:
    return 0 if base_at_512 <= 0 else max(1, round(base_at_512 * size / 512))


def dilate_binary_mask(mask_hw: np.ndarray, radius_px: int) -> np.ndarray:
    binary = mask_hw.astype(np.uint8)
    if radius_px <= 0 or not binary.any():
        return binary.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
    return cv2.dilate(binary, kernel) > 0


def _largest_true_rect(mask_hw: np.ndarray) -> tuple[int, int, int, int] | None:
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
    cfg: Config,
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
        raise ValueError(f"forbidden non-training IDs passed into donor bank: {overlap}")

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
        fg_s = _resize_fit(fg.astype(np.uint8), max_side, is_mask=True) > 0
        bg_s = _resize_fit(bg.astype(np.uint8), max_side, is_mask=True) > 0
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
    pair_y = np.concatenate([t, t[::-1, :]], axis=0)
    quad = np.concatenate([pair_y, pair_y[:, ::-1, :]], axis=1)
    qy, qx = quad.shape[:2]
    tiled = np.tile(quad, (math.ceil(reps_y / 2), math.ceil(reps_x / 2), 1))
    sy = off_y % qy
    sx = off_x % qx
    return tiled[sy : sy + oh, sx : sx + ow].copy()


def build_tiled_bg_only_image(
    rgb_hwc: np.ndarray,
    content_hw: np.ndarray,
    support_hw: np.ndarray,
    *,
    dilation_px: int | None = None,
    min_tile: int = 8,
    fallback_donor_tile: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Shape-independent background-only control using seed-free background tiles.

    Extracts the largest seed-free rectangle outside the dilated foreground mask within the image's
    own content region (falling back to a training-only donor tile if none meets min_tile) and tiles
    it across the entire content rectangle, removing any seed-shaped occlusion silhouette.
    """
    h, w = rgb_hwc.shape[:2]
    dil = scale_dilation_px(max(h, w), 4) if dilation_px is None else int(dilation_px)
    content = content_hw > 0.5
    fg = support_hw > 0.0
    protected = dilate_binary_mask(fg, dil) if fg.any() else np.zeros((h, w), dtype=bool)
    safe_bg = content & (~protected)
    rect = _largest_true_rect(safe_bg)
    source = "own_seed_free_tile"
    tile: np.ndarray | None = None
    tile_hw = [0, 0]
    if rect is not None:
        y0, x0, y1, x1 = rect
        if (y1 - y0) >= min_tile and (x1 - x0) >= min_tile:
            tile = rgb_hwc[y0:y1, x0:x1].copy()
            tile_hw = [int(y1 - y0), int(x1 - x0)]
    if tile is None and fallback_donor_tile is not None:
        tile = fallback_donor_tile
        tile_hw = [int(tile.shape[0]), int(tile.shape[1])]
        source = "donor_seed_free_tile"
    if tile is None:
        out = np.full_like(rgb_hwc, NEUTRAL)
        return out, {"source": "neutral_fallback", "tile_hw": [0, 0], "dilation_px": dil}

    tiled = _render_tiled_donor(tile, (h, w), flip_h=False, flip_v=False, rot90=0, off_y=0, off_x=0)
    out = np.full_like(rgb_hwc, NEUTRAL)
    out[content] = tiled[content]
    return out, {"source": source, "tile_hw": tile_hw, "dilation_px": dil}


def apply_protected_bg_swap(
    rgb_hwc: np.ndarray,
    content_hw: np.ndarray,
    support_hw: np.ndarray,
    sample_id: str,
    group_id: str,
    donor_bank: dict[str, object],
    rng: random.Random | None,
    *,
    dilation_px: int | None = None,
    fixed_swap: dict[str, object] | None = None,
    min_pixels: int = 256,
) -> tuple[np.ndarray, dict[str, object]]:
    """Mask-aware background replacement preserving dilated foreground pixels identically."""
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
    if fixed_swap is not None:
        donor_entry = next(e for e in entries if e["sample_id"] == fixed_swap["donor_id"])
        if donor_entry["group"] == group_id:
            raise ValueError("fixed behavioral donor belongs to same similarity group as target")
        params = fixed_swap
    else:
        assert rng is not None
        eligible = [e for e in entries if e["group"] != group_id]
        if not eligible:
            return rgb_hwc.copy(), {"applied": False, "reason": "no_donor", "edited_frac": 0.0}
        donor_entry = rng.choice(eligible)
        params = {
            "flip_h": rng.random() < 0.5,
            "flip_v": rng.random() < 0.5,
            "rot90": rng.randrange(4),
            "off_y": rng.randrange(512),
            "off_x": rng.randrange(512),
        }

    bg_canvas = _render_tiled_donor(
        tiles[donor_entry["key"]],
        (h, w),
        flip_h=bool(params["flip_h"]),
        flip_v=bool(params["flip_v"]),
        rot90=int(params["rot90"]),
        off_y=int(params["off_y"]),
        off_x=int(params["off_x"]),
    )
    dist = cv2.distanceTransform(editable.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.where(editable, np.clip(dist / 2.0, 0.0, 1.0), 0.0).astype(np.float32)
    alpha[protected] = 0.0
    blended = (
        rgb_hwc.astype(np.float32) * (1.0 - alpha[..., None])
        + bg_canvas.astype(np.float32) * alpha[..., None]
    )
    out = np.where(
        alpha[..., None] > 0.0, np.rint(np.clip(blended, 0, 255)).astype(np.uint8), rgb_hwc.copy()
    )
    out[protected] = rgb_hwc[protected]
    return out, {
        "applied": True,
        "donor_id": donor_entry["sample_id"],
        "donor_group": donor_entry["group"],
        "edited_frac": float(editable.sum() / max(1, content.sum())),
        "dilation_px": dil,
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
    """Precompute deterministic shared 3-swap bank across all 8 models for paired BG diagnostics."""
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
        rng = _diag_rng(seed, "behavioral_swap_v3", split_hash, sid)
        chosen: list[dict[str, object]] = []
        pool = list(eligible)
        rng.shuffle(pool)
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


def apply_full_rgb_photometric(
    rgb_u8: np.ndarray,
    content_f32: np.ndarray,
    support_f32: np.ndarray,
    cond: dict[str, object],
) -> tuple[np.ndarray, float]:
    """Apply one paired photometric stress condition to a full-frame RGB validation image.

    Preserves neutral letterbox padding (128) strictly outside content_f32.
    """
    kind = str(cond["kind"])
    if kind == "identity":
        return rgb_u8.copy(), 0.0

    content_mask = content_f32 > 0.5
    if not content_mask.any():
        return rgb_u8.copy(), 0.0

    if kind == "jpeg_q75":
        buf = io.BytesIO()
        Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=75)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = np.asarray(decoded.convert("RGB")).copy()
        out[~content_mask] = NEUTRAL
        return out, 0.0

    if kind == "blur_1modelpx":
        sigma = 1.0
        ksize = 7
        cm_f = content_mask.astype(np.float32)
        num = cv2.GaussianBlur(rgb_u8.astype(np.float32) * cm_f[..., None], (ksize, ksize), sigma)
        den = cv2.GaussianBlur(cm_f, (ksize, ksize), sigma)[..., None]
        blurred = np.where(den > 1e-6, num / np.maximum(den, 1e-6), float(NEUTRAL))
        out = np.full_like(rgb_u8, NEUTRAL)
        out[content_mask] = np.rint(np.clip(blurred[content_mask], 0, 255)).astype(np.uint8)
        return out, 0.0

    lin = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)
    if kind == "gain":
        gains = np.asarray(cond["rgb"], dtype=np.float32)[None, None, :]
        shifted = lin * gains
    elif kind == "saturation":
        f = float(cond["factor"])
        lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
        shifted = lum + f * (lin - lum)
    elif kind == "equalized_fg_means":
        fg_mask = (support_f32 > 0.5) & content_mask
        ref_mask = fg_mask if fg_mask.any() else content_mask
        ref_lin = lin[ref_mask]
        lum_mean = float(
            (0.2126 * ref_lin[:, 0] + 0.7152 * ref_lin[:, 1] + 0.0722 * ref_lin[:, 2]).mean()
        )
        ch_means = np.maximum(ref_lin.mean(axis=0), 1e-6)
        gains = (lum_mean / ch_means).astype(np.float32)[None, None, :]
        shifted = lin * gains
    else:
        raise ValueError(f"unknown photometric condition kind: {kind!r}")

    clipped = float(np.mean(((shifted < 0.0) | (shifted > 1.0))[content_mask]))
    srgb = np.rint(linear_to_srgb(np.clip(shifted, 0.0, 1.0)) * 255.0).astype(np.uint8)
    out = np.full_like(rgb_u8, NEUTRAL)
    out[content_mask] = srgb[content_mask]
    if kind == "saturation" and float(cond["factor"]) == 0.0:
        out[..., 1] = out[..., 0]
        out[..., 2] = out[..., 0]
    return out, clipped


def audit_fg_chroma_donor_exposure(
    root: Path,
    cfg: Config,
    train_rows: list[dict[str, object]],
    index: dict[str, object],
    *,
    allowed_train_ids: set[str],
    forbidden_ids: set[str],
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 3,
    transfer_sample_cap_per_stratum: int = 40,
) -> dict[str, object]:
    """Simulate original uniform vs colour-balanced donor samplers on training split (Section 4.3).

    Uses ONLY valid training records, deterministic augmentation gates across all training seeds,
    and real 224x224 native-cache image transfers to audit both donor selection exposure and
    actual post-transfer foreground colour distributions after radial gamut mapping.
    """
    root = Path(root).resolve()
    ordered_train = sorted(train_rows, key=lambda r: str(r["sample_id"]))
    bank = build_fg_chroma_donor_bank(
        root,
        cfg.data.cache_version,
        ordered_train,
        allowed_train_ids=allowed_train_ids,
        forbidden_ids=forbidden_ids,
    )
    donor_lookup = {
        str(d["sample_id"]): d
        for qmap in bank["pools"].values()
        for plist in qmap.values()
        for d in plist
    }

    def _simulate_mode(mode: str) -> dict[str, object]:
        by_stratum: dict[str, dict[str, object]] = {}
        donor_draws_total: Counter[str] = Counter()
        donor_draws_by_stratum: dict[str, Counter[str]] = {}
        n_total_obs = 0
        n_eligible_obs = 0

        for sd in seeds:
            for ep in range(1, epochs + 1):
                for r in ordered_train:
                    n_total_obs += 1
                    sid = str(r["sample_id"])
                    if sid not in donor_lookup:
                        continue
                    # Exact deterministic gates from apply_rgb_transforms
                    if keyed_rng(sd, ep, sid, "protected_gate").random() < 0.50:
                        continue
                    if keyed_rng(sd, ep, sid, "grayscale").random() < 0.30:
                        continue
                    n_eligible_obs += 1
                    lic, crop = str(r["license_status"]), str(r["crop_type"])
                    skey = f"{lic}_{crop}"
                    src = donor_lookup[sid]
                    donor = select_fg_chroma_donor(
                        bank,
                        sample_id=sid,
                        license_status=lic,
                        crop_type=crop,
                        seed=sd,
                        epoch=ep,
                        mode=mode,
                    )
                    if donor is None:
                        continue
                    st = by_stratum.setdefault(
                        skey,
                        {
                            "eligible_draws": 0,
                            "fallback_draws": 0,
                            "balanced_draws": 0,
                            "bucket_counts": Counter(),
                            "donor_cluster_counts": Counter(),
                            "donor_quality_counts": Counter(),
                            "donor_a_gt_20": 0,
                            "delta_ab_ge_5": 0,
                            "delta_ab_ge_10": 0,
                            "delta_ab_sum": 0.0,
                            "donor_a_sum": 0.0,
                            "donor_b_sum": 0.0,
                        },
                    )
                    st["eligible_draws"] += 1
                    if donor["sampling_mode"] == "color_balanced":
                        st["balanced_draws"] += 1
                    else:
                        st["fallback_draws"] += 1
                    st["bucket_counts"][str(donor["donor_bucket"])] += 1
                    st["donor_cluster_counts"][str(donor["color_cluster"])] += 1
                    st["donor_quality_counts"][str(donor["quality"])] += 1
                    da = float(donor["mean_a"]) - float(src["mean_a"])
                    db = float(donor["mean_b"]) - float(src["mean_b"])
                    dab = math.hypot(da, db)
                    st["delta_ab_sum"] += dab
                    if dab >= 5.0:
                        st["delta_ab_ge_5"] += 1
                    if dab >= 10.0:
                        st["delta_ab_ge_10"] += 1
                    if float(donor["mean_a"]) > 20.0:
                        st["donor_a_gt_20"] += 1
                    st["donor_a_sum"] += float(donor["mean_a"])
                    st["donor_b_sum"] += float(donor["mean_b"])
                    did = str(donor["sample_id"])
                    donor_draws_total[did] += 1
                    donor_draws_by_stratum.setdefault(skey, Counter())[did] += 1

        strata_summary: dict[str, dict[str, object]] = {}
        n_se = len(seeds) * epochs
        for skey, st in sorted(by_stratum.items()):
            ne = max(1, int(st["eligible_draws"]))
            d_cnts = donor_draws_by_stratum[skey]
            vals = np.array(list(d_cnts.values()), dtype=np.float64)
            p_vec = vals / vals.sum()
            eff_shannon = float(math.exp(-float(np.sum(p_vec * np.log(np.maximum(p_vec, 1e-15))))))
            eff_simpson = float(1.0 / float(np.sum(p_vec**2)))
            pool_n = sum(bank["pool_counts"][skey].values())
            mean_per_ep = vals / float(n_se)
            strata_summary[skey] = {
                "eligible_draws_total": int(st["eligible_draws"]),
                "eligible_draws_per_epoch": round(st["eligible_draws"] / float(n_se), 2),
                "balanced_rate": round(st["balanced_draws"] / float(ne), 6),
                "fallback_rate": round(st["fallback_draws"] / float(ne), 6),
                "bucket_rates": {
                    k: round(v / float(ne), 6) for k, v in sorted(st["bucket_counts"].items())
                },
                "donor_cluster_rates": {
                    k: round(v / float(ne), 6)
                    for k, v in sorted(st["donor_cluster_counts"].items())
                },
                "donor_quality_rates": {
                    k: round(v / float(ne), 6)
                    for k, v in sorted(st["donor_quality_counts"].items())
                },
                "diag_donor_a_gt_20_rate": round(st["donor_a_gt_20"] / float(ne), 6),
                "meaningful_transfer_ge5_rate": round(st["delta_ab_ge_5"] / float(ne), 6),
                "meaningful_transfer_ge10_rate": round(st["delta_ab_ge_10"] / float(ne), 6),
                "mean_lab_shift_ab": round(st["delta_ab_sum"] / float(ne), 3),
                "mean_donor_a": round(st["donor_a_sum"] / float(ne), 3),
                "mean_donor_b": round(st["donor_b_sum"] / float(ne), 3),
                "unique_donors_used": len(d_cnts),
                "pool_donors_available": int(pool_n),
                "effective_donors_shannon": round(eff_shannon, 2),
                "effective_donors_simpson": round(eff_simpson, 2),
                "donor_reuse_per_epoch_mean": round(float(mean_per_ep.mean()), 3),
                "donor_reuse_per_epoch_max": round(float(mean_per_ep.max()), 3),
            }

        all_vals = np.array(list(donor_draws_total.values()), dtype=np.float64)
        all_p = all_vals / np.maximum(1.0, all_vals.sum())
        return {
            "mode": mode,
            "seeds": list(seeds),
            "epochs_per_seed": epochs,
            "total_observations_simulated": n_total_obs,
            "eligible_observations_simulated": n_eligible_obs,
            "overall_eligible_rate": round(n_eligible_obs / max(1, n_total_obs), 6),
            "unique_donors_used_total": len(donor_draws_total),
            "effective_donors_shannon_total": round(
                float(math.exp(-float(np.sum(all_p * np.log(np.maximum(all_p, 1e-15)))))), 2
            ),
            "donor_reuse_per_epoch_max_global": round(float(all_vals.max() / float(n_se)), 3),
            "by_stratum": strata_summary,
        }

    sim_uniform = _simulate_mode("uniform")
    sim_balanced = _simulate_mode("color_balanced")

    # Real post-transfer foreground colour distribution after radial gamut mapping (native 224 px).
    post_transfer: dict[str, dict[str, object]] = {"uniform": {}, "color_balanced": {}}
    by_strat_rows: dict[str, list[dict[str, object]]] = {}
    for r in ordered_train:
        if str(r["sample_id"]) in donor_lookup:
            skey = f"{r['license_status']}_{r['crop_type']}"
            by_strat_rows.setdefault(skey, []).append(r)

    for mode in VALID_DONOR_SAMPLING_MODES:
        if transfer_sample_cap_per_stratum <= 0:
            break
        pol_m = AugmentPolicy(quality_cf_chroma=True, quality_cf_donor_sampling=mode)
        for skey, srows in sorted(by_strat_rows.items()):
            # Evenly stride across the stratum so both good and bad sources are represented.
            stride = max(1, len(srows) // max(1, transfer_sample_cap_per_stratum))
            subset = srows[::stride][:transfer_sample_cap_per_stratum]
            src_a, dst_a, dst_b, dst_c, dst_h = [], [], [], [], []
            l_drifts, oog_fracs, shift_real = [], [], []
            c0_d_a, c0_p_a, c0_p_h, c0_oog = [], [], [], []
            gt15_n = 0
            gt20_n = 0
            for r in subset:
                it = apply_rgb_transforms(
                    root,
                    cfg,
                    r,
                    index,
                    policy=pol_m,
                    epoch=1,
                    force_branch="eligible",
                    force_gates={"grayscale": False},
                    return_rgb_u8=True,
                    fg_chroma_donor_bank=bank,
                )
                if not it["cf_valid"] or it.get("cf_rgb_u8") is None:
                    continue
                fg_m = (it["support"].numpy()[0] > 0.5) & (it["content"].numpy()[0] > 0.5)
                if not fg_m.any():
                    continue
                ls0, as0, bs0 = _lin_rgb_to_lab(
                    srgb_to_linear(it["rgb_u8"][fg_m].astype(np.float32) / 255.0)
                )
                ls1, as1, bs1 = _lin_rgb_to_lab(
                    srgb_to_linear(it["cf_rgb_u8"][fg_m].astype(np.float32) / 255.0)
                )
                ma0, mb0 = float(as0.mean()), float(bs0.mean())
                ma1, mb1 = float(as1.mean()), float(bs1.mean())
                h1 = math.degrees(math.atan2(mb1, ma1)) % 360.0
                src_a.append(ma0)
                dst_a.append(ma1)
                dst_b.append(mb1)
                dst_c.append(math.hypot(ma1, mb1))
                dst_h.append(h1)
                l_drifts.append(float(np.abs(ls1 - ls0).mean()))
                oog_fracs.append(float(it["cf_gamut_compressed_frac"]))
                shift_real.append(math.hypot(ma1 - ma0, mb1 - mb0))
                if ma1 > 15.0:
                    gt15_n += 1
                if ma1 > 20.0:
                    gt20_n += 1
                d_info = donor_lookup.get(str(it["cf_donor_id"]))
                if d_info and d_info.get("color_cluster") == "cluster_0":
                    c0_d_a.append(float(d_info["mean_a"]))
                    c0_p_a.append(ma1)
                    c0_p_h.append(h1)
                    c0_oog.append(float(it["cf_gamut_compressed_frac"]))
            n_t = max(1, len(dst_a))
            post_transfer[mode][skey] = {
                "samples_evaluated": len(dst_a),
                "mean_post_a": round(float(np.mean(dst_a)), 3) if dst_a else None,
                "post_a_q75": round(float(np.quantile(dst_a, 0.75)), 3) if dst_a else None,
                "post_a_q90": round(float(np.quantile(dst_a, 0.90)), 3) if dst_a else None,
                "mean_post_b": round(float(np.mean(dst_b)), 3) if dst_b else None,
                "mean_post_chroma": round(float(np.mean(dst_c)), 3) if dst_c else None,
                "mean_post_hue_deg": round(float(np.mean(dst_h)), 2) if dst_h else None,
                "post_a_gt_15_count": gt15_n,
                "post_a_gt_15_rate": round(gt15_n / float(n_t), 6) if dst_a else 0.0,
                "post_a_gt_20_count": gt20_n,
                "post_a_gt_20_rate": round(gt20_n / float(n_t), 6) if dst_a else 0.0,
                "mean_actual_lab_shift_ab": round(float(np.mean(shift_real)), 3)
                if shift_real
                else 0.0,
                "meaningful_post_shift_ge5_rate": round(
                    float(np.mean([s >= 5.0 for s in shift_real])), 6
                )
                if shift_real
                else 0.0,
                "mean_luminance_abs_drift": round(float(np.mean(l_drifts)), 4) if l_drifts else 0.0,
                "mean_gamut_compressed_fg_frac": round(float(np.mean(oog_fracs)), 6)
                if oog_fracs
                else 0.0,
                "cluster0_post_transfer": (
                    {
                        "n": len(c0_p_a),
                        "donor_mean_a": round(float(np.mean(c0_d_a)), 3),
                        "post_mean_a": round(float(np.mean(c0_p_a)), 3),
                        "post_mean_hue_deg": round(float(np.mean(c0_p_h)), 2),
                        "mean_gamut_compressed_fg_frac": round(float(np.mean(c0_oog)), 6),
                    }
                    if c0_p_a
                    else None
                ),
            }

    # Explicit exposure-gain check on bimodal licensed_usta minority cluster (diagnostic check)
    lu_u = sim_uniform["by_stratum"].get("licensed_usta", {})
    lu_b = sim_balanced["by_stratum"].get("licensed_usta", {})
    c0_u = float((lu_u.get("donor_cluster_rates") or {}).get("cluster_0", 0.0))
    c0_b = float((lu_b.get("donor_cluster_rates") or {}).get("cluster_0", 0.0))
    r20_u = float(lu_u.get("diag_donor_a_gt_20_rate", 0.0))
    r20_b = float(lu_b.get("diag_donor_a_gt_20_rate", 0.0))

    return {
        "schema": 1,
        "partition": "train",
        "donor_count": bank["donor_count"],
        "skipped_invalid_mask": bank["skipped_invalid_mask"],
        "val_test_overlap": 0,
        "clustering_spec": bank["clustering_spec"],
        "color_clustering": bank["color_clustering"],
        "simulated_uniform": sim_uniform,
        "simulated_color_balanced": sim_balanced,
        "post_transfer_gamut_mapped": post_transfer,
        "exposure_gain_check": {
            "licensed_usta_cluster0_uniform_rate": c0_u,
            "licensed_usta_cluster0_balanced_rate": c0_b,
            "licensed_usta_cluster0_ratio": round(c0_b / max(1e-9, c0_u), 3),
            "licensed_usta_diag_a_gt_20_uniform_rate": r20_u,
            "licensed_usta_diag_a_gt_20_balanced_rate": r20_b,
            "licensed_usta_diag_a_gt_20_ratio": round(r20_b / max(1e-9, r20_u), 3),
            "meaningful_minority_exposure_increase": bool(
                c0_b > c0_u * 1.25 and r20_b > r20_u * 1.25
            ),
        },
    }


__all__ = [
    "COLOR_CLUSTER_MIN_CHROMA",
    "COLOR_CLUSTER_MIN_HUE_SEP_DEG",
    "COLOR_CLUSTER_MIN_POOL_SUPPORT",
    "COLOR_CLUSTER_MIN_STRATUM_SUPPORT",
    "COLOR_CLUSTER_SEED",
    "COLOR_CLUSTER_SPEC",
    "PHOTOMETRIC_CONDITIONS",
    "TRANSFORM_ORDER",
    "TRANSFORM_SPEC",
    "VALID_DONOR_SAMPLING_MODES",
    "AugmentPolicy",
    "RgbDataset",
    "apply_colour_transforms",
    "apply_full_rgb_photometric",
    "apply_protected_bg_swap",
    "apply_rgb_transforms",
    "audit_fg_chroma_donor_exposure",
    "build_behavioral_swap_bank",
    "build_donor_bank",
    "build_fg_chroma_donor_bank",
    "build_tiled_bg_only_image",
    "compute_joint_class_weights",
    "deterministic_letterbox_rgb",
    "dilate_binary_mask",
    "keyed_rng",
    "linear_to_srgb",
    "load_donor_bank",
    "make_rgb_loader",
    "project_aligned_planes",
    "read_native_view_and_fg",
    "rotate_fg_lab_linear_in_gamut",
    "scale_dilation_px",
    "select_fg_chroma_donor",
    "srgb_to_linear",
    "transfer_fg_lab_chroma_in_gamut",
]
