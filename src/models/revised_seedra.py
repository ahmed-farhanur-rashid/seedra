"""Unified 8-model RGB-only SEEDRA + matched-baselines architecture, CAM penalty, and HF export."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import nn
from torch.nn import functional as F

from seedra.config import Config, load, resolve
from seedra.models.classifier import Classifier, probabilities
from seedra.models.pins import ALL_ENCODERS, PINS
from seedra.models.registry import ENCODERS
from seedra.schema import VOCAB, confined, file_hash, vocabulary
from seedra.training import runs

REGION_DERIVATION_NOTE = (
    "Predicted soft support at stage-1 grid (56x56 at 224px) is eroded with a zero-padded "
    "3x3 min-pool to obtain differentiable interior; boundary = clamp_min(support - interior, 0). "
    "Unlike historical offline per-component 0.25*radius distance-transform bands, this has fixed "
    "1-cell boundary width at the stage-1 grid and requires no external masks at inference."
)

READOUT_REVISION = "gated_residual_adaptive_photometry_v2"
SUPERVISED_EVIDENCE_READOUT_REVISION = "supervised_convex_evidence_v3"
LOCAL_QUALITY_READOUT_REVISION = "local_quality_variation_v1"
PATCH_QUALITY_READOUT_REVISION = "patch_quality_lse_v1"
PATCH_QUALITY_HIDDEN = 64
SUPERVISED_GATE_INIT = 0.35
SUPERVISED_GATE_INIT_LOGIT = math.log(SUPERVISED_GATE_INIT / (1.0 - SUPERVISED_GATE_INIT))
SUPERVISED_BASE_DROP_PROB = 0.25
LOCAL_QUALITY_TOKEN_NAMES: tuple[str, ...] = (
    "d1+",
    "d1-",
    "d2+",
    "d2-",
    "m2b",
    "m2i",
    "m3b",
    "m3i",
)
DISABLED_LOCAL_QUALITY_PATHS: tuple[str, ...] = (
    "direct_native_quality_head",
    "global_vector_concat",
    "photometric_addition",
    "residual_gate",
)
DISABLED_PATCH_QUALITY_PATHS: tuple[str, ...] = (
    "direct_native_quality_head",
    "global_vector_concat",
    "quality_token_attention",
    "quality_mlp_head",
    "photometric_addition",
    "residual_gate",
)
RESIDUAL_GATE_INIT = 0.15
RESIDUAL_GATE_INIT_LOGIT = math.log(RESIDUAL_GATE_INIT / (1.0 - RESIDUAL_GATE_INIT))
PHOTO_GATE_HIDDEN = 64


@dataclass(frozen=True)
class ModelSpec:
    order: int
    key: str
    display_name: str
    encoder_key: str
    head_type: Literal["revised_seedra", "linear", "linear_mask"]
    include_p: bool
    mask_loss: bool
    needs_math_sdpa_for_cam: bool
    pretraining: str
    dropout_note: str
    cam_layer_note: str
    local_quality: bool = False
    patch_quality: bool = False
    supervised_evidence: bool = False

    def to_dict(self) -> dict[str, object]:
        spec = ALL_ENCODERS[self.encoder_key]
        pin = PINS[self.encoder_key]
        d: dict[str, object] = {
            **asdict(self),
            "timm_weights": spec.weights,
            "feature_dim": spec.features,
            "interpolation": spec.interpolation,
            "mean": list(spec.mean),
            "std": list(spec.std),
            "weights_revision": pin.revision,
            "weights_sha256": pin.sha256,
        }
        if not self.local_quality:
            d.pop("local_quality", None)
        if not self.patch_quality:
            d.pop("patch_quality", None)
        if not self.supervised_evidence:
            d.pop("supervised_evidence", None)
        return d


def readout_revision_for(model_spec: ModelSpec) -> str | None:
    """Return canonical readout revision string for SEEDRA specs, or None for linear baselines."""
    if model_spec.head_type != "revised_seedra":
        return None
    if model_spec.patch_quality:
        return PATCH_QUALITY_READOUT_REVISION
    if model_spec.local_quality:
        return LOCAL_QUALITY_READOUT_REVISION
    if model_spec.supervised_evidence:
        return SUPERVISED_EVIDENCE_READOUT_REVISION
    return READOUT_REVISION


def disabled_quality_paths_for(model_spec: ModelSpec) -> tuple[str, ...]:
    if model_spec.patch_quality:
        return DISABLED_PATCH_QUALITY_PATHS
    if model_spec.local_quality:
        return DISABLED_LOCAL_QUALITY_PATHS
    return ()


# Authoritative 8-model 224x224 training lineup (7 distinct pinned encoders; SEEDRA first).
MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        order=1,
        key="seedra",
        display_name="Full revised SEEDRA",
        encoder_key="convnext_tiny",
        head_type="revised_seedra",
        include_p=True,
        mask_loss=True,
        needs_math_sdpa_for_cam=True,
        pretraining="Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k)",
        dropout_note="Readout MLP head dropout=0.1; backbone stochastic depth default",
        cam_layer_note=(
            "Encoder stage-4 NCHW (7x7x768 at 224px); stage-4 CAM covers the direct native "
            "residual pathway and deep context token, while earlier stages 1-3 deviation/regional "
            "streams and adaptively gated FP32 colour stream P bypass stage-4"
        ),
    ),
    ModelSpec(
        order=2,
        key="convnext_tiny",
        display_name="ConvNeXt-Tiny",
        encoder_key="convnext_tiny",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note="Final spatial feature map forward_features NCHW (7x7x768 at 224px)",
    ),
    ModelSpec(
        order=3,
        key="densenet201",
        display_name="DenseNet-201",
        encoder_key="densenet201",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-1K (torchvision weights via timm densenet201.tv_in1k)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note="Final dense block feature map forward_features NCHW (7x7x1920 at 224px)",
    ),
    ModelSpec(
        order=4,
        key="resnet50",
        display_name="ResNet-50",
        encoder_key="resnet50",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-1K (timm A1 recipe)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note="Final residual stage layer4 NCHW feature map forward_features (7x7x2048 at 224px)",
    ),
    ModelSpec(
        order=5,
        key="tf_efficientnetv2_s",
        display_name="EfficientNetV2-S",
        encoder_key="tf_efficientnetv2_s",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-21K -> ImageNet-1K (TF weights)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note="Final conv_head NCHW feature map forward_features (7x7x1280 at 224px)",
    ),
    ModelSpec(
        order=6,
        key="deit_small_patch16_224",
        display_name="DeiT-Small",
        encoder_key="deit_small_patch16_224",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=True,
        pretraining="Supervised ImageNet-1K (Meta DeiT-Small patch16 224px)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note=(
            "Penultimate transformer block output blocks[-2] BNC (197x384 at 224px; 1 CLS + 14x14 "
            "patches) feeding final block blocks[-1] (math SDPA) so CLS-token pooling retains live "
            "differentiable gradients to all 14x14 spatial patch tokens"
        ),
    ),
    ModelSpec(
        order=7,
        key="swin_tiny_patch4_window7_224",
        display_name="Swin-Tiny",
        encoder_key="swin_tiny_patch4_window7_224",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-1K (Swin Transformer V1 Tiny window7 224px)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note=(
            "Final stage NHWC feature map forward_features (7x7x768 at 224px); differentiated wrt "
            "live NHWC tensor first, then activation & gradient permuted together to NCHW (768x7x7)"
        ),
    ),
    ModelSpec(
        order=8,
        key="maxvit_tiny_tf_224",
        display_name="MaxViT-Tiny",
        encoder_key="maxvit_tiny_tf_224",
        head_type="linear",
        include_p=False,
        mask_loss=False,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-1K (TF MaxViT-Tiny 224px)",
        dropout_note="Baseline head dropout=0.0",
        cam_layer_note="Final stage NCHW feature map forward_features (7x7x512 at 224px)",
    ),
)

MODELS_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in MODEL_SPECS}
MODEL_KEYS: tuple[str, ...] = tuple(m.key for m in MODEL_SPECS)

# Opt-in verification control arms kept strictly outside the ordinary 8-model menu/ordering.
CONTROL_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        order=9,
        key="convnext_tiny_mask",
        display_name="ConvNeXt-Tiny + Aux Mask",
        encoder_key="convnext_tiny",
        head_type="linear_mask",
        include_p=False,
        mask_loss=True,
        needs_math_sdpa_for_cam=False,
        pretraining="Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k)",
        dropout_note="Baseline head dropout=0.0; auxiliary FPN mask head (0.1 loss) excluded from classifier logits",
        cam_layer_note=(
            "Encoder stage-4 NCHW (7x7x768 at 224px); identical to convnext_tiny baseline; "
            "auxiliary FPN mask head taps stages 1-3 for training supervision only and never "
            "enters classification logits"
        ),
    ),
)
# Opt-in experimental readout specs kept outside both the ordinary 8-model menu and verification controls.
EXPERIMENTAL_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        order=10,
        key="seedra_local_quality",
        display_name="SEEDRA (Local Quality)",
        encoder_key="convnext_tiny",
        head_type="revised_seedra",
        include_p=True,
        mask_loss=True,
        needs_math_sdpa_for_cam=True,
        pretraining="Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k)",
        dropout_note=(
            "Readout MLP head dropout=0.1; quality logits driven exclusively by 8 local/regional "
            "tokens + FP32 stage-4 foreground std (no native quality head, global concat, "
            "photometric addition, or quality residual gate)"
        ),
        cam_layer_note=(
            "Encoder stage-4 NCHW (7x7x768 at 224px); license and crop retain direct native "
            "residual + deep context, while quality reaches stage-4 exclusively via FP32 "
            "weighted within-foreground std of projected stage-4 maps"
        ),
        local_quality=True,
    ),
    ModelSpec(
        order=11,
        key="seedra_patch_quality",
        display_name="SEEDRA (Patch Quality)",
        encoder_key="convnext_tiny",
        head_type="revised_seedra",
        include_p=True,
        mask_loss=True,
        needs_math_sdpa_for_cam=True,
        pretraining="Supervised ImageNet-12K -> ImageNet-1K (timm convnext_tiny.in12k_ft_in1k)",
        dropout_note=(
            "Readout MLP head dropout=0.1 for license/crop; quality logits scored per 28x28 "
            "location over foreground-centered 4-stage maps (1x1 Conv 4d->64->GELU->1) and "
            "aggregated by FP32 normalized weighted LSE (tau=1), emitting [-margin/2, +margin/2]"
        ),
        cam_layer_note=(
            "Encoder stage-4 NCHW (7x7x768 at 224px); license and crop retain direct native "
            "residual + deep context, while quality reaches stage-4 exclusively through "
            "foreground-centered stage-4 maps upsampled nearest-neighbour to 28x28"
        ),
        patch_quality=True,
    ),
    ModelSpec(
        order=12,
        key="seedra_dinov3_tiny",
        display_name="SEEDRA (DINOv3 ConvNeXt-Tiny)",
        encoder_key="convnext_tiny_dinov3",
        head_type="revised_seedra",
        include_p=True,
        mask_loss=True,
        needs_math_sdpa_for_cam=True,
        pretraining="Self-supervised DINOv3 LVD-1689M (timm convnext_tiny.dinov3_lvd1689m)",
        dropout_note="Readout MLP head dropout=0.1; backbone stochastic depth default",
        cam_layer_note=(
            "Encoder stage-4 NCHW (7x7x768 at 224px); stage-4 CAM covers the direct native "
            "residual pathway and deep context token, while earlier stages 1-3 deviation/regional "
            "streams and adaptively gated FP32 colour stream P bypass stage-4"
        ),
    ),
    ModelSpec(
        order=13,
        key="seedra_swin_v3",
        display_name="SEEDRA-v3 (Swin-Tiny)",
        encoder_key="swin_tiny_patch4_window7_224",
        head_type="revised_seedra",
        include_p=True,
        mask_loss=True,
        needs_math_sdpa_for_cam=True,
        pretraining="Supervised ImageNet-1K (Swin Transformer V1 Tiny window7 224px)",
        dropout_note=(
            "Readout MLP dropout=0.1; supervised convex evidence fusion (gate init=0.35, "
            "train-only stochastic base-branch drop=0.25, aux evidence supervision)"
        ),
        cam_layer_note=(
            "Post-norm final Swin stage NHWC (7x7x768 at 224px) feeding both native pooled "
            "pathway and SEEDRA deep stage-4 stream; activation & gradient permuted together to NCHW"
        ),
        supervised_evidence=True,
    ),
)
CONTROL_MODELS_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in CONTROL_MODEL_SPECS}
EXPERIMENTAL_MODELS_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in EXPERIMENTAL_MODEL_SPECS}
ALL_MODELS_BY_KEY: dict[str, ModelSpec] = {
    **MODELS_BY_KEY,
    **CONTROL_MODELS_BY_KEY,
    **EXPERIMENTAL_MODELS_BY_KEY,
}


def get_model_spec(key: str, *, include_controls: bool = False) -> ModelSpec:
    table = ALL_MODELS_BY_KEY if include_controls else MODELS_BY_KEY
    if key not in table:
        valid = ", ".join(table.keys())
        raise ValueError(f"unknown model key {key!r}; valid keys: {valid}")
    return table[key]


def build_model_config(
    root: Path,
    model_spec: ModelSpec,
    *,
    batch: int = 4,
    accumulation: int = 8,
    epochs: int = 50,
    patience: int = 12,
    size: int = 224,
    view: str = "cropped",
    seed: int = 42,
    workers: int = 8,
    device: str = "cuda",
    precision: str = "bf16",
    lr: float = 5e-4,
    backbone_lr: float = 2.5e-5,
    pretrained: bool = True,
    overrides: tuple[str, ...] = (),
) -> Config:
    """Resolve one validated Config from configs/study.yaml for a specific model."""
    pin = PINS[model_spec.encoder_key]
    base = load(root, overrides=overrides)
    values = base.model_dump()
    values["data"].update(
        view=str(view),
        size=int(size),
        background_descriptors=False,
        flip_h=0.0,
        flip_v=0.0,
        rotation=0.0,
        translation=0.0,
        scale=0.0,
    )
    values["model"].update(
        name=model_spec.encoder_key,
        pretrained=bool(pretrained),
        mode="multi_task",
        variant="A6" if model_spec.head_type == "revised_seedra" else "A0",
        remove=[] if model_spec.include_p or model_spec.head_type != "revised_seedra" else ["P"],
        weights_revision=pin.revision if pretrained else None,
        weights_sha256=pin.sha256 if pretrained else None,
    )
    values["training"].update(
        seed=int(seed),
        device=str(device),
        precision=str(precision),
        deterministic=True,
        workers=int(workers),
        batch=int(batch),
        accumulation=int(accumulation),
        epochs=int(epochs),
        patience=int(patience),
        lr=float(lr),
        backbone_lr=float(backbone_lr),
        weight_decay=0.03,
        clip=1.0,
        schedule="cosine",
        warmup=0.075,
        class_weights=False,
        balanced_sampler=False,
        label_smoothing=0.0,
        calibration_fraction=0.0,
    )
    return resolve(values)


def _area_pool(plane: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Exact deterministic area downsampling via avg_pool2d on integer-divisible grids."""
    src_h, src_w = plane.shape[-2], plane.shape[-1]
    dst_h, dst_w = int(target_hw[0]), int(target_hw[1])
    x = plane.float()
    if (src_h, src_w) == (dst_h, dst_w):
        return x
    if src_h >= dst_h and src_w >= dst_w and src_h % dst_h == 0 and src_w % dst_w == 0:
        return F.avg_pool2d(
            x, kernel_size=(src_h // dst_h, src_w // dst_w), stride=(src_h // dst_h, src_w // dst_w)
        )
    return F.interpolate(x, size=(dst_h, dst_w), mode="area")


def soft_moments(
    x: torch.Tensor, w: torch.Tensor, eps_mass: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 weighted spatial mean and std safe for empty/tiny soft support."""
    x_f, w_f = x.float(), w.float().clamp_min(0.0)
    mass = w_f.sum(dim=(-2, -1))
    valid = mass[:, 0] > eps_mass
    denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
    mean = (x_f * w_f).sum(dim=(-2, -1)) / denom
    var = ((x_f - mean[..., None, None]).square() * w_f).sum(dim=(-2, -1)) / denom
    std = (var.clamp_min(0.0) + 1e-6).sqrt()
    out = torch.cat([mean, std], dim=1)
    out = torch.where(valid[:, None], out, torch.zeros_like(out))
    return out, valid


def center_map_by_support(
    x: torch.Tensor,
    w_sup: torch.Tensor,
    w_cnt: torch.Tensor,
    *,
    eps_mass: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract FP32 per-channel spatial mean weighted by soft support (falling back to content).

    Handles completely empty grids (`mass <= eps_mass`) safely with finite zero outputs and grads.
    """
    with torch.autocast(x.device.type, enabled=False):
        x_f = x.float()
        ws = w_sup.float().clamp_min(0.0)
        wc = w_cnt.float().clamp_min(0.0)
        has_sup = ws.sum(dim=(-2, -1)) > eps_mass
        w = torch.where(has_sup[..., None, None], ws, wc)
        mass = w.sum(dim=(-2, -1))
        valid = mass[:, 0] > eps_mass
        denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
        mean = (x_f * w).sum(dim=(-2, -1)) / denom
        centered = x_f - mean[..., None, None]
        centered = torch.where(valid[:, None, None, None], centered, torch.zeros_like(centered))
        return centered, valid


def weighted_lse_pool(
    scores: torch.Tensor,
    w_sup: torch.Tensor,
    w_cnt: torch.Tensor,
    *,
    eps_mass: float = 1e-4,
    eps_weight: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 normalized weighted log-sum-exp with fixed inverse temperature 1.

    For positive weights w > 0:
        margin = logsumexp(s + log(w)) - log(sum(w))
    Excludes zero weights cleanly even with extreme masked-out scores, falls back to pooled
    valid content if support is empty, and returns finite 0.0 when no valid content exists.
    """
    with torch.autocast(scores.device.type, enabled=False):
        s_f = scores.float().flatten(1)
        ws = w_sup.float().clamp_min(0.0).flatten(1)
        wc = w_cnt.float().clamp_min(0.0).flatten(1)
        has_sup = ws.sum(dim=-1) > eps_mass
        w = torch.where(has_sup[:, None], ws, wc)
        pos = w > eps_weight
        w_pos = torch.where(pos, w, torch.zeros_like(w))
        mass = w_pos.sum(dim=-1)
        valid = mass > eps_mass

        fallback_pos = torch.zeros_like(pos)
        fallback_pos[:, 0] = True
        safe_pos = torch.where(valid[:, None], pos, fallback_pos)
        safe_w = torch.where(
            valid[:, None],
            torch.where(pos, w_pos, torch.ones_like(w_pos)),
            torch.ones_like(w_pos),
        )
        safe_s = torch.where(pos & valid[:, None], s_f, torch.zeros_like(s_f))
        log_terms = torch.where(
            safe_pos,
            safe_s + safe_w.log(),
            torch.full_like(safe_s, float("-inf")),
        )
        log_mass = torch.where(valid, mass, torch.ones_like(mass)).log()
        raw_margin = torch.logsumexp(log_terms, dim=-1) - log_mass
        margin = torch.where(valid, raw_margin, torch.zeros_like(raw_margin))
        return margin, valid


def soft_local_deviation(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    global_reference: bool = False,
    eps_mass: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed center-excluded 5x5 weighted local deviation safe for soft support."""
    x_f, w_f = x.float(), w.float().clamp_min(0.0)
    if global_reference:
        mass = w_f.sum(dim=(-2, -1), keepdim=True)
        total = (x_f * w_f).sum(dim=(-2, -1), keepdim=True)
    else:

        def _neighbors(v: torch.Tensor) -> torch.Tensor:
            return F.avg_pool2d(v, 5, stride=1, padding=2, divisor_override=1) - v

        mass = _neighbors(w_f)
        total = _neighbors(x_f * w_f)
    valid_nbr = mass > eps_mass
    denom = torch.where(valid_nbr, mass, torch.ones_like(mass))
    residual = x_f - total / denom
    weight_out = torch.where(valid_nbr, w_f, torch.zeros_like(w_f))
    return residual, weight_out


def soft_tail_mean(
    x: torch.Tensor,
    w: torch.Tensor,
    tau: float,
    *,
    mean_only: bool = False,
    eps_mass: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-proof FP32 normalized LogSumExp pooling over soft weights."""
    x_f = x.float().flatten(2)
    w_f = w.float().clamp_min(0.0).flatten(2)
    mass = w_f.sum(dim=-1)
    valid = mass[:, 0] > eps_mass
    if mean_only:
        denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
        result = (x_f * w_f).sum(dim=-1) / denom
    else:
        safe = torch.where(valid[:, None, None], w_f, torch.ones_like(w_f))
        pos = safe > 1e-12
        safe_pos = torch.where(pos, safe, torch.ones_like(safe))
        weighted = torch.where(pos, tau * x_f + safe_pos.log(), torch.full_like(x_f, -1e9))
        log_mass = safe.sum(dim=-1).clamp_min(eps_mass).log()
        result = (weighted.logsumexp(dim=-1) - log_mass) / tau
    result = torch.where(valid[:, None], result, torch.zeros_like(result))
    return result, valid


def rgb_to_lab_hsv_stats(
    rgb_01: torch.Tensor,
    support_w: torch.Tensor,
    *,
    eps_mass: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """8 absolute foreground colour statistics in FP32 Torch matching native.moments order."""
    with torch.autocast(rgb_01.device.type, enabled=False):
        with torch.no_grad():
            rgb = rgb_01.detach().float().clamp(0.0, 1.0)
            lin = torch.where(
                rgb <= 0.04045,
                rgb / 12.92,
                ((rgb + 0.055) / 1.055).clamp_min(1e-8).pow(2.4),
            )
            r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
            x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
            y = 0.212671 * r + 0.715160 * g + 0.072169 * b
            z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754
            delta3 = 0.008856

            def _lab_f(t: torch.Tensor) -> torch.Tensor:
                return torch.where(
                    t > delta3, t.clamp_min(1e-8).pow(1.0 / 3.0), 7.787 * t + 16.0 / 116.0
                )

            fx, fy, fz = _lab_f(x), _lab_f(y), _lab_f(z)
            l_star = torch.where(
                y > delta3, 116.0 * y.clamp_min(1e-8).pow(1.0 / 3.0) - 16.0, 903.3 * y
            )
            a_star = 500.0 * (fx - fy)
            b_star = 200.0 * (fy - fz)

            cmax = rgb.amax(dim=1)
            cmin = rgb.amin(dim=1)
            sat = torch.where(
                cmax > 1e-6, (cmax - cmin) / cmax.clamp_min(1e-6), torch.zeros_like(cmax)
            )
            channels = torch.stack([l_star / 100.0, a_star / 128.0, b_star / 128.0, sat], dim=1)

        w_f = support_w.float().clamp_min(0.0)
        mass = w_f.sum(dim=(-2, -1))
        valid = mass[:, 0] > eps_mass
        denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
        mean = (channels * w_f).sum(dim=(-2, -1)) / denom
        var = ((channels - mean[:, :, None, None]).square() * w_f).sum(dim=(-2, -1)) / denom
        std = (var.clamp_min(0.0) + 1e-6).sqrt()
        stats = torch.cat([mean, std], dim=1)
        stats = torch.where(valid[:, None], stats, torch.zeros_like(stats))
        return stats, valid


class ForegroundMaskHead(nn.Module):
    """Lightweight FPN mask head over encoder stages 1-3 (0-indexed stages[0..2])."""

    def __init__(self, stage_channels: list[int] | tuple[int, ...], mid_channels: int = 32):
        super().__init__()
        if len(stage_channels) < 3:
            raise ValueError("ForegroundMaskHead requires at least 3 encoder stages")
        self.lateral = nn.ModuleList(
            [nn.Conv2d(int(stage_channels[i]), mid_channels, kernel_size=1) for i in range(3)]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 3, mid_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
        )

    def forward(
        self, stages: list[torch.Tensor], content_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_hw = stages[0].shape[-2:]
        aligned = []
        for idx, lat in enumerate(self.lateral):
            feat = lat(stages[idx])
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
            aligned.append(feat)
        mask_logits = self.fuse(torch.cat(aligned, dim=1))
        with torch.autocast(mask_logits.device.type, enabled=False):
            c_s0 = _area_pool(content_mask, target_hw).clamp(0.0, 1.0)
            valid_c = (c_s0 > 1e-4).float()
            mask_probs = torch.sigmoid(mask_logits.float()) * c_s0 * valid_c
        return mask_logits, mask_probs, c_s0


class RevisedSeedraReadout(nn.Module):
    """RGB-only SEEDRA readout with gated residual classification and adaptive photometric gating."""

    def __init__(
        self,
        model_cfg,
        stage_channels: list[int] | tuple[int, ...],
        native_dim: int,
        *,
        include_p: bool = True,
        local_quality: bool = False,
        patch_quality: bool = False,
        supervised_evidence: bool = False,
    ):
        super().__init__()
        if local_quality and patch_quality:
            raise ValueError("cannot enable both local_quality and patch_quality simultaneously")
        if supervised_evidence and (local_quality or patch_quality):
            raise ValueError("supervised_evidence requires full 3-attribute readout")
        self.config = model_cfg
        self.attrs = list(model_cfg.attributes)
        self.include_p = bool(include_p)
        self.local_quality = bool(local_quality)
        self.patch_quality = bool(patch_quality)
        self.supervised_evidence = bool(supervised_evidence)
        self.native_dim = int(native_dim)
        d = int(model_cfg.width)
        self.tau = float(model_cfg.tau)

        self.mask_head = ForegroundMaskHead(stage_channels, mid_channels=32)
        self.global_proj = nn.Sequential(nn.Linear(native_dim, d), nn.LayerNorm(d))
        self.proj = nn.ModuleDict(
            {str(i): nn.Conv2d(int(stage_channels[i]), d, kernel_size=1) for i in range(4)}
        )
        self.norm = nn.ModuleDict({str(i): nn.LayerNorm(d) for i in range(4)})
        self.regional = nn.ModuleDict({str(i): nn.Linear(2 * d, d) for i in (1, 2)})
        self.deep = nn.Linear(2 * d, d)
        self.color_abs = nn.Sequential(nn.Linear(8, d), nn.LayerNorm(d)) if self.include_p else None
        # Sample-dependent attribute-specific photometric reliability gate applied post-out_norm
        # so LayerNorm cannot undo suppression and invalid tokens contribute identically zero.
        self.photo_gate = (
            nn.Sequential(
                nn.Linear(2 * d, PHOTO_GATE_HIDDEN),
                nn.GELU(),
                nn.Linear(PHOTO_GATE_HIDDEN, len(self.attrs)),
            )
            if self.include_p
            else None
        )

        # Cross-attention covers the 10 spatial, regional, and global context tokens;
        # photometric evidence is fused after out_norm with exact zero masking when invalid.
        self.ids = ["d1+", "d1-", "d2+", "d2-", "m2b", "m2i", "m3b", "m3i", "native", "deep"]
        self.token_id = nn.Parameter(torch.randn(len(self.ids), d) * 0.02)
        self.queries = nn.Parameter(torch.randn(len(self.attrs), d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out_norm = nn.LayerNorm(d)

        # Direct native backbone binary classifiers + learnable attribute-specific gates.
        # Parameter creation order stays identical to original SEEDRA so shared RNG init matches.
        gate_init_logit = (
            SUPERVISED_GATE_INIT_LOGIT if self.supervised_evidence else RESIDUAL_GATE_INIT_LOGIT
        )
        self.base_heads = nn.ModuleDict({a: nn.Linear(native_dim, 2) for a in self.attrs})
        self.residual_gate_logits = nn.ParameterDict(
            {a: nn.Parameter(torch.full((), gate_init_logit)) for a in self.attrs}
        )
        self.heads = nn.ModuleDict(
            {
                a: nn.Sequential(
                    nn.Linear(2 * d, d),
                    nn.GELU(),
                    nn.Dropout(float(model_cfg.dropout)),
                    nn.Linear(d, 2),
                )
                for a in self.attrs
            }
        )

        # Resolve attribute and token indices strictly by name for opt-in quality modes.
        self._quality_attr_idx: int | None = None
        self._other_attr_indices: list[int] = list(range(len(self.attrs)))
        self._local_token_indices: list[int] = [
            self.ids.index(name) for name in LOCAL_QUALITY_TOKEN_NAMES
        ]
        self.patch_quality_head: nn.Sequential | None = None
        if self.local_quality or self.patch_quality:
            if "quality" not in self.attrs:
                raise ValueError("custom quality readout mode requires 'quality' in attributes")
            self._quality_attr_idx = self.attrs.index("quality")
            self._other_attr_indices = [i for i, a in enumerate(self.attrs) if a != "quality"]
            for p in self.base_heads["quality"].parameters():
                p.requires_grad_(False)
            self.residual_gate_logits["quality"].requires_grad_(False)
        if self.patch_quality:
            for p in self.heads["quality"].parameters():
                p.requires_grad_(False)
            # Construct patch scorer AFTER all shared modules so shared RNG init matches SEEDRA.
            self.patch_quality_head = nn.Sequential(
                nn.Conv2d(4 * d, PATCH_QUALITY_HIDDEN, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(PATCH_QUALITY_HIDDEN, 1, kernel_size=1),
            )

    def disabled_quality_paths(self) -> tuple[str, ...]:
        if self.patch_quality:
            return DISABLED_PATCH_QUALITY_PATHS
        if self.local_quality:
            return DISABLED_LOCAL_QUALITY_PATHS
        return ()

    def inactive_gate_attrs(self) -> frozenset[str]:
        return frozenset({"quality"}) if (self.local_quality or self.patch_quality) else frozenset()

    def effective_residual_gates(self) -> dict[str, float | None]:
        inactive = self.inactive_gate_attrs()
        with torch.no_grad():
            return {
                a: (
                    None
                    if a in inactive
                    else float(
                        torch.sigmoid(self.residual_gate_logits[a].float()).detach().cpu().item()
                    )
                )
                for a in self.attrs
            }

    @staticmethod
    def derive_soft_regions(support_s0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padded = F.pad(support_s0.float(), (1, 1, 1, 1), mode="constant", value=0.0)
        interior = -F.max_pool2d(-padded, kernel_size=3, stride=1, padding=0)
        boundary = (support_s0.float() - interior).clamp_min(0.0)
        return boundary, interior

    def forward(
        self,
        stages: list[torch.Tensor],
        native: torch.Tensor,
        rgb_01: torch.Tensor,
        content_mask: torch.Tensor,
        *,
        use_math_sdpa: bool = False,
        override_support_s0: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        mask_logits, mask_probs, content_s0 = self.mask_head(stages, content_mask)
        support_s0 = mask_probs if override_support_s0 is None else override_support_s0.float()
        support_s0 = support_s0.clamp(0.0, 1.0) * (content_s0 > 1e-4).float() * content_s0
        boundary_s0, interior_s0 = self.derive_soft_regions(support_s0)

        g = self.global_proj(native)
        g_f = g.float()
        always = torch.ones(len(g), dtype=torch.bool, device=g.device)
        maps = {
            i: self.norm[str(i)](self.proj[str(i)](stages[i]).permute(0, 2, 3, 1)).permute(
                0, 3, 1, 2
            )
            for i in range(4)
        }

        def _pool(plane: torch.Tensor, stage_idx: int) -> torch.Tensor:
            return _area_pool(plane, maps[stage_idx].shape[-2:]).clamp_min(0.0)

        evidence: list[torch.Tensor] = []
        flags: list[torch.Tensor] = []

        def _add(val: torch.Tensor, valid: torch.Tensor) -> None:
            evidence.append(val.float())
            flags.append(valid)

        with torch.autocast(g.device.type, enabled=False):
            for stage_idx in (0, 1):
                w = _pool(support_s0, stage_idx)
                residual, valid_w = soft_local_deviation(
                    maps[stage_idx], w, global_reference=(self.config.reference == "global")
                )
                for sign in (1.0, -1.0):
                    val = residual.abs() if self.config.tail == "magnitude" else sign * residual
                    _add(
                        *soft_tail_mean(
                            val, valid_w, self.tau, mean_only=(self.config.tail == "mean")
                        )
                    )

            for stage_idx in (1, 2):
                for plane in (boundary_s0, interior_s0):
                    w = _pool(plane if self.config.regions == "bands" else support_s0, stage_idx)
                    stats, valid = soft_moments(maps[stage_idx], w)
                    _add(self.regional[str(stage_idx)](stats.to(dtype=g.dtype)), valid)

            _add(g, always)
            w_sup3 = _pool(support_s0, 3)
            w_cnt3 = _pool(content_s0, 3)
            has_sup3 = w_sup3.sum(dim=(-2, -1)) > 1e-4
            w_deep = torch.where(has_sup3[..., None, None], w_sup3, w_cnt3)
            deep_stats, deep_valid = soft_moments(maps[3], w_deep)
            _add(self.deep(deep_stats.to(dtype=g.dtype)), deep_valid)

            values = torch.stack(evidence, dim=1)
            valid_mask = torch.stack(flags, dim=1)
            tokens = torch.where(
                valid_mask[..., None], values + self.token_id.float(), torch.zeros_like(values)
            )
            q = self.queries.expand(len(g), -1, -1).float()
            sdpa_ctx = (
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                if use_math_sdpa
                else contextlib.nullcontext()
            )
            local_valid: torch.Tensor | None = None
            has_local: torch.Tensor | None = None
            z_q_local: torch.Tensor | None = None
            deep_std: torch.Tensor | None = None
            patch_scores: torch.Tensor | None = None
            patch_margin: torch.Tensor | None = None
            patch_valid: torch.Tensor | None = None
            custom_quality = self.local_quality or self.patch_quality

            if not custom_quality:
                with sdpa_ctx:
                    read, _ = self.attn(
                        q, tokens, tokens, key_padding_mask=~valid_mask, need_weights=False
                    )
                z_spatial = self.out_norm(q + read)
            elif self.local_quality:
                # Non-quality tasks retain the exact 10-token cross-attention + out_norm.
                q_other = q[:, self._other_attr_indices, :]
                # Quality attends strictly to the 8 local/regional tokens with safe empty-row masking.
                assert self._quality_attr_idx is not None
                q_qual = q[:, [self._quality_attr_idx], :]
                local_tokens = tokens[:, self._local_token_indices, :]
                local_valid = valid_mask[:, self._local_token_indices]
                has_local = local_valid.any(dim=1)
                fallback_valid = torch.zeros_like(local_valid)
                fallback_valid[:, 0] = True
                safe_local_valid = torch.where(has_local[:, None], local_valid, fallback_valid)
                with sdpa_ctx:
                    read_other, _ = self.attn(
                        q_other, tokens, tokens, key_padding_mask=~valid_mask, need_weights=False
                    )
                    read_q_raw, _ = self.attn(
                        q_qual,
                        local_tokens,
                        local_tokens,
                        key_padding_mask=~safe_local_valid,
                        need_weights=False,
                    )
                z_other_spatial = self.out_norm(q_other + read_other)
                read_q = torch.where(
                    has_local[:, None, None], read_q_raw, torch.zeros_like(read_q_raw)
                )
                z_q_normed = self.out_norm(q_qual + read_q).squeeze(1)
                z_q_local = torch.where(
                    has_local[:, None], z_q_normed, torch.zeros_like(z_q_normed)
                )
                # Standard-deviation half (width d) of FP32 soft_moments(maps[3], w_deep).
                deep_std = deep_stats[:, g_f.shape[-1] :]
                z_spatial = None
            else:
                # Patch-quality mode: non-quality tasks retain exact 10-token cross-attention.
                q_other = q[:, self._other_attr_indices, :]
                with sdpa_ctx:
                    read_other, _ = self.attn(
                        q_other, tokens, tokens, key_padding_mask=~valid_mask, need_weights=False
                    )
                z_other_spatial = self.out_norm(q_other + read_other)

                # Center each projected, layer-normalized map at its native grid in FP32.
                centered_maps: dict[int, torch.Tensor] = {}
                for stage_idx in range(4):
                    w_s = _pool(support_s0, stage_idx)
                    w_c = _pool(content_s0, stage_idx)
                    c_map, _ = center_map_by_support(maps[stage_idx], w_s, w_c)
                    centered_maps[stage_idx] = c_map

                # Align all 4 centered maps at stage-1 grid (28x28 at 224px).
                target_hw = centered_maps[1].shape[-2:]
                aligned_maps = (
                    _area_pool(centered_maps[0], target_hw),
                    centered_maps[1],
                    F.interpolate(centered_maps[2], size=target_hw, mode="nearest"),
                    F.interpolate(centered_maps[3], size=target_hw, mode="nearest"),
                )
                patch_in = torch.cat(aligned_maps, dim=1)
                assert self.patch_quality_head is not None
                patch_scores = self.patch_quality_head(patch_in.to(dtype=g.dtype)).float()
                w_sup_28 = _pool(support_s0, 1)
                w_cnt_28 = _pool(content_s0, 1)
                patch_margin, patch_valid = weighted_lse_pool(patch_scores, w_sup_28, w_cnt_28)
                z_spatial = None

            if self.include_p and self.color_abs is not None and self.photo_gate is not None:
                c_full = content_mask.float().clamp(0.0, 1.0)
                w_full = (
                    F.interpolate(
                        support_s0, size=rgb_01.shape[-2:], mode="bilinear", align_corners=False
                    ).clamp(0.0, 1.0)
                    * c_full
                    * (c_full > 1e-4).float()
                )
                color_stats, color_valid = rgb_to_lab_hsv_stats(rgb_01, w_full)
                color_stats_safe = torch.where(
                    color_valid[:, None], color_stats, torch.zeros_like(color_stats)
                )
                color_tok = self.color_abs(color_stats_safe.to(dtype=g.dtype)).float()
                color_tok = torch.where(
                    color_valid[:, None], color_tok, torch.zeros_like(color_tok)
                )
                gate_in = torch.cat((g_f, color_tok), dim=-1)
                raw_rel = torch.sigmoid(self.photo_gate(gate_in.to(dtype=g.dtype)).float())
                photo_rel = torch.where(color_valid[:, None], raw_rel, torch.zeros_like(raw_rel))
                if custom_quality:
                    assert self._quality_attr_idx is not None
                    active_mask = torch.ones(
                        (1, len(self.attrs)), dtype=torch.float32, device=g.device
                    )
                    active_mask[0, self._quality_attr_idx] = 0.0
                    photo_rel = photo_rel * active_mask
                    z_other_attr = z_other_spatial + photo_rel[
                        :, self._other_attr_indices
                    ].unsqueeze(-1) * color_tok.unsqueeze(1)
                else:
                    assert z_spatial is not None
                    z_attr = z_spatial + photo_rel.unsqueeze(-1) * color_tok.unsqueeze(1)
            else:
                color_valid = torch.zeros(len(g), dtype=torch.bool, device=g.device)
                photo_rel = torch.zeros(
                    (len(g), len(self.attrs)), dtype=torch.float32, device=g.device
                )
                if custom_quality:
                    z_other_attr = z_other_spatial
                else:
                    assert z_spatial is not None
                    z_attr = z_spatial

        base_logits: dict[str, torch.Tensor | None] = {}
        correction_logits: dict[str, torch.Tensor | None] = {}
        residual_gates: dict[str, torch.Tensor | None] = {}
        logits: dict[str, torch.Tensor] = {}
        if not custom_quality:
            if self.supervised_evidence and self.training and SUPERVISED_BASE_DROP_PROB > 0.0:
                drop_base = (
                    torch.rand((len(g), 1), device=g.device) < SUPERVISED_BASE_DROP_PROB
                ).float()
            else:
                drop_base = None
            for i, a in enumerate(self.attrs):
                base_a = self.base_heads[a](native)
                corr_a = self.heads[a](torch.cat((g_f, z_attr[:, i]), dim=-1).to(dtype=g.dtype))
                gate_a = torch.sigmoid(self.residual_gate_logits[a].float())
                base_logits[a] = base_a
                correction_logits[a] = corr_a
                residual_gates[a] = gate_a
                if self.supervised_evidence:
                    fused = (1.0 - gate_a) * base_a.float() + gate_a * corr_a.float()
                    logits[a] = (
                        torch.where(drop_base > 0.5, corr_a.float(), fused)
                        if drop_base is not None
                        else fused
                    )
                else:
                    logits[a] = base_a.float() + gate_a * corr_a.float()
        else:
            other_pos = {attr_i: pos for pos, attr_i in enumerate(self._other_attr_indices)}
            for i, a in enumerate(self.attrs):
                if a == "quality":
                    if self.local_quality:
                        assert deep_std is not None and z_q_local is not None
                        qual_in = torch.cat((deep_std, z_q_local), dim=-1).to(dtype=g.dtype)
                        logits[a] = self.heads[a](qual_in).float()
                    else:
                        assert patch_margin is not None
                        # VOCAB['quality'] = ('good', 'bad') -> [-margin/2, +margin/2]
                        logits[a] = torch.stack((-0.5 * patch_margin, 0.5 * patch_margin), dim=-1)
                    base_logits[a] = None
                    correction_logits[a] = None
                    residual_gates[a] = None
                else:
                    pos = other_pos[i]
                    base_a = self.base_heads[a](native)
                    corr_a = self.heads[a](
                        torch.cat((g_f, z_other_attr[:, pos]), dim=-1).to(dtype=g.dtype)
                    )
                    gate_a = torch.sigmoid(self.residual_gate_logits[a].float())
                    base_logits[a] = base_a
                    correction_logits[a] = corr_a
                    residual_gates[a] = gate_a
                    logits[a] = base_a.float() + gate_a * corr_a.float()

        aux: dict[str, object] = {
            "feats": stages[3],
            "mask_logits": mask_logits,
            "mask_probs": mask_probs,
            "content_s0": content_s0,
            "token_valid": valid_mask,
            "photo_valid": color_valid,
            "photo_gates": photo_rel,
            "residual_gates": residual_gates,
            "base_logits": base_logits,
            "correction_logits": correction_logits,
        }
        if self.local_quality:
            aux.update(
                quality_path="local_tokens_plus_deep_std",
                local_token_valid=local_valid,
                local_has_valid=has_local,
                active_residual_gates={a: (a != "quality") for a in self.attrs},
                active_photo_gates={a: (a != "quality") for a in self.attrs},
                disabled_quality_paths=list(DISABLED_LOCAL_QUALITY_PATHS),
            )
        elif self.patch_quality:
            aux.update(
                quality_path="patch_centered_4stage_lse_tau1",
                patch_scores=patch_scores,
                patch_margin=patch_margin,
                patch_valid=patch_valid,
                active_residual_gates={a: (a != "quality") for a in self.attrs},
                active_photo_gates={a: (a != "quality") for a in self.attrs},
                disabled_quality_paths=list(DISABLED_PATCH_QUALITY_PATHS),
            )
        return logits, aux


def count_bn_layers(module: nn.Module) -> int:
    return sum(
        1
        for m in module.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    )


class RgbModel(nn.Module):
    """Unified RGB-only model supporting Full Revised SEEDRA and all 7 matched linear baselines."""

    def __init__(
        self,
        cfg: Config,
        model_spec: ModelSpec,
        *,
        allow_weights: bool = False,
        restore: bool = False,
        root: Path | None = None,
    ):
        super().__init__()
        if cfg.model.name != model_spec.encoder_key:
            raise ValueError(
                f"model config encoder {cfg.model.name!r} != spec encoder {model_spec.encoder_key!r}"
            )
        if cfg.model.pretrained and not restore:
            pin = PINS[model_spec.encoder_key]
            if cfg.model.weights_revision != pin.revision or cfg.model.weights_sha256 != pin.sha256:
                raise ValueError(
                    f"encoder {model_spec.encoder_key} pin mismatch; refusing to load mismatched weights"
                )
        self.cfg = cfg
        self.model_spec = model_spec
        self.head_type = model_spec.head_type
        self.include_p = bool(model_spec.include_p) if self.head_type == "revised_seedra" else False

        spec = ALL_ENCODERS[model_spec.encoder_key]
        if model_spec.encoder_key in ENCODERS:
            # Construct locked Classifier(variant="A0") for registry encoders to guarantee exact
            # offline pinned weight checks and timm img_size handling.
            a0_dump = cfg.model_dump()
            a0_dump["model"]["variant"] = "A0"
            a0_dump["model"]["remove"] = []
            a0_dump["model"]["mode"] = "multi_task"
            a0_cfg = Config.model_validate(a0_dump)
            base = Classifier(a0_cfg, allow_weights=allow_weights, restore=restore, root=root)
            self.encoder = base.encoder
            self.dropout = base.dropout
            base_heads = base.heads
        else:
            # Verified extension encoder (e.g. densenet201.tv_in1k) loaded with identical offline
            # pin & SHA-256 verification without altering SHA-256-locked registry.py/classifier.py.
            pretrained = cfg.model.pretrained and not restore
            if pretrained and not allow_weights:
                raise ValueError("pretrained initialization requires explicit weight authorization")
            kwargs: dict[str, object] = {}
            if spec.weights.startswith(("swin", "deit", "vit_", "maxvit")):
                kwargs["img_size"] = cfg.data.size
            if pretrained:
                directory = confined(root, "outputs/pretrained/" + spec.weights)
                wpath = confined(directory, "model.safetensors")
                provenance = json.loads(confined(directory, "provenance.json").read_text())
                if (
                    provenance["revision"] != cfg.model.weights_revision
                    or provenance["sha256"] != cfg.model.weights_sha256
                    or provenance["tag"] != spec.weights
                    or file_hash(wpath) != cfg.model.weights_sha256
                ):
                    raise ValueError("pretrained artifact identity mismatch")
                kwargs["pretrained_cfg_overlay"] = {
                    "file": str(wpath),
                    "hf_hub_id": None,
                    "url": None,
                }
            self.encoder = timm.create_model(
                spec.weights, pretrained=pretrained, num_classes=0, **kwargs
            )
            if (
                getattr(self.encoder, "head_hidden_size", self.encoder.num_features)
                != spec.features
            ):
                raise ValueError("encoder feature width differs from registry")
            self.dropout = nn.Dropout(cfg.model.baseline_dropout)
            base_heads = nn.ModuleDict(
                {a: nn.Linear(spec.features, 2) for a in cfg.model.attributes}
            )

        self.register_buffer(
            "rgb_mean",
            torch.tensor(spec.mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor(spec.std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Inspect architecture-specific CAM feature layout directly on the instantiated encoder.
        self.cam_layout = self._detect_cam_layout()
        self.bn_layer_count = count_bn_layers(self.encoder)

        if self.head_type == "linear":
            self.heads = base_heads
            self.readout = None
            self.mask_head = None
        elif self.head_type == "linear_mask":
            # Construct mask_head AFTER base_heads so encoder & direct linear heads match
            # convnext_tiny initialization bit-for-bit on the same training seed.
            self.heads = base_heads
            self.readout = None
            stage_chs = [f["num_chs"] for f in self.encoder.feature_info]
            self.mask_head = ForegroundMaskHead(stage_chs, mid_channels=32)
        else:
            self.heads = None
            self.mask_head = None
            stage_chs = [f["num_chs"] for f in self.encoder.feature_info]
            self.readout = RevisedSeedraReadout(
                cfg.model,
                stage_chs,
                spec.features,
                include_p=self.include_p,
                local_quality=bool(model_spec.local_quality),
                patch_quality=bool(model_spec.patch_quality),
                supervised_evidence=bool(model_spec.supervised_evidence),
            )

    def _detect_cam_layout(self) -> dict[str, object]:
        if self.head_type in ("revised_seedra", "linear_mask"):
            out_fmt = str(getattr(self.encoder, "output_fmt", "NCHW"))
            return {
                "format": "NHWC" if out_fmt == "NHWC" else "NCHW",
                "num_prefix_tokens": 0,
                "grid_size": None,
                "tap": "stage4",
            }
        if hasattr(self.encoder, "patch_embed") and hasattr(self.encoder, "num_prefix_tokens"):
            grid = getattr(self.encoder.patch_embed, "grid_size", None)
            if grid is not None:
                # Token-pooled ViTs (e.g. DeiT-Small with global_pool='token') discard final-block
                # patch tokens in forward_head; tap penultimate block output (blocks[-2]) so final
                # self-attention block blocks[-1] connects CLS logits to all spatial patch tokens.
                tap = (
                    "penultimate_block"
                    if (
                        getattr(self.encoder, "global_pool", None) == "token"
                        and hasattr(self.encoder, "blocks")
                        and len(self.encoder.blocks) >= 2
                    )
                    else "final_tokens"
                )
                return {
                    "format": "BNC",
                    "num_prefix_tokens": int(self.encoder.num_prefix_tokens),
                    "grid_size": (int(grid[0]), int(grid[1])),
                    "tap": tap,
                }
        out_fmt = str(getattr(self.encoder, "output_fmt", "NCHW"))
        if out_fmt == "NHWC":
            return {"format": "NHWC", "num_prefix_tokens": 0, "grid_size": None, "tap": "final"}
        return {"format": "NCHW", "num_prefix_tokens": 0, "grid_size": None, "tap": "final"}

    def unnormalize_rgb(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return (x.float() * self.rgb_std + self.rgb_mean).clamp(0.0, 1.0)

    def _forward_vit_penultimate_tap(
        self, x: torch.Tensor, *, use_math_sdpa: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact timm VisionTransformer forward_features exposing blocks[-2] output for live CAM."""
        enc = self.encoder
        t = enc.patch_embed(x)
        t = enc._pos_embed(t)
        t = enc.patch_drop(t)
        t = enc.norm_pre(t)
        for blk in enc.blocks[:-1]:
            t = blk(t)
        cam_feats = t
        sdpa_ctx = (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            if use_math_sdpa
            else contextlib.nullcontext()
        )
        with sdpa_ctx:
            final_feats = enc.norm(enc.blocks[-1](cam_feats))
        return final_feats, cam_feats

    def forward(
        self,
        x: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
        use_math_sdpa: bool = False,
        override_support_s0: torch.Tensor | None = None,
    ):
        """Pure RGB forward pass. Never reads cached masks, crop boxes, or external descriptors."""
        if content_mask is None:
            content_mask = torch.ones(
                (x.shape[0], 1, x.shape[2], x.shape[3]),
                device=x.device,
                dtype=torch.float32,
            )
        else:
            content_mask = content_mask.to(device=x.device, dtype=torch.float32)

        if self.head_type == "linear":
            if return_aux and self.cam_layout.get("tap") == "penultimate_block":
                feats, cam_feats = self._forward_vit_penultimate_tap(x, use_math_sdpa=use_math_sdpa)
            else:
                feats = self.encoder.forward_features(x)
                cam_feats = feats
            pooled = self.encoder.forward_head(feats, pre_logits=True)
            pooled = self.dropout(pooled)
            logits = {name: head(pooled) for name, head in self.heads.items()}
            if return_aux:
                return logits, {
                    "feats": cam_feats,
                    "cam_layout": self.cam_layout,
                    "mask_logits": None,
                    "mask_probs": None,
                }
            return logits

        if self.head_type == "linear_mask":
            final, stages = self.encoder.forward_intermediates(x)
            pooled = self.encoder.forward_head(final, pre_logits=True)
            pooled = self.dropout(pooled)
            logits = {name: head(pooled) for name, head in self.heads.items()}
            if return_aux:
                mask_logits, mask_probs, content_s0 = self.mask_head(stages, content_mask)
                return logits, {
                    "feats": final,
                    "cam_layout": self.cam_layout,
                    "mask_logits": mask_logits,
                    "mask_probs": mask_probs,
                    "content_s0": content_s0,
                }
            return logits

        enc_sdpa_ctx = (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            if (use_math_sdpa and self.cam_layout.get("format") == "NHWC")
            else contextlib.nullcontext()
        )
        with enc_sdpa_ctx:
            final, stages = self.encoder.forward_intermediates(x)
            native = self.encoder.forward_head(final, pre_logits=True)
        if self.cam_layout.get("format") == "NHWC":
            # Swin returns post-norm NHWC final (B,H,W,C) feeding native; align stages[3] to
            # final so both native and deep SEEDRA branches share the exact live CAM tensor.
            stages = [*stages[:3], final.permute(0, 3, 1, 2)]
        rgb_01 = self.unnormalize_rgb(x)
        logits, aux = self.readout(
            stages,
            native,
            rgb_01,
            content_mask,
            use_math_sdpa=use_math_sdpa,
            override_support_s0=override_support_s0,
        )
        if self.cam_layout.get("format") == "NHWC":
            aux["feats"] = final
        aux["cam_layout"] = self.cam_layout
        if return_aux:
            return logits, aux
        return logits


def optimizer_for_rgb_model(model: RgbModel, cfg: Config) -> torch.optim.AdamW:
    """AdamW matching study recipe: backbone_lr for encoder.*, head lr for readout/heads/gates."""
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = (
            (cfg.training.backbone_lr or cfg.training.lr)
            if name.startswith("encoder.")
            else cfg.training.lr
        )
        decay = (
            0.0
            if param.ndim <= 1 or name.endswith(".bias") or ".grn." in name
            else cfg.training.weight_decay
        )
        groups.setdefault((float(lr), float(decay)), []).append(param)
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]
    )


def _scale_dilation_px(size: int, ref_px: int = 4) -> int:
    return max(1, round(ref_px * size / 512.0))


def _dilate_tensor_mask(mask_b1hw: torch.Tensor, radius_px: int) -> torch.Tensor:
    if radius_px <= 0:
        return (mask_b1hw > 0.5).float()
    k = 2 * radius_px + 1
    coords = torch.arange(-radius_px, radius_px + 1, device=mask_b1hw.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    disk = ((yy * yy + xx * xx) <= (radius_px * radius_px + 1e-6)).float().view(1, 1, k, k)
    dilated = F.conv2d((mask_b1hw > 0.5).float(), disk, padding=radius_px)
    return (dilated > 0.0).float()


def _to_spatial_cam_pair(
    feats: torch.Tensor,
    grad: torch.Tensor,
    cam_layout: dict[str, object] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform live feature tensor and its gradient together into (B, C, H, W) spatial maps.

    - NCHW: returned directly as FP32.
    - NHWC (Swin V2): both activation and gradient permuted (0, 3, 1, 2) together.
    - BNC (DINOv3 ViT): model-specific prefix tokens (CLS + registers) stripped from both
      activation and gradient before reshaping to verified patch grid (B, C, H_p, W_p).
    """
    layout = cam_layout or {"format": "NCHW", "num_prefix_tokens": 0, "grid_size": None}
    fmt = str(layout.get("format", "NCHW"))
    if fmt == "NCHW":
        if feats.ndim != 4:
            raise ValueError(f"expected 4D NCHW feature tensor, got shape {tuple(feats.shape)}")
        return feats.float(), grad.float()
    if fmt == "NHWC":
        if feats.ndim != 4:
            raise ValueError(f"expected 4D NHWC feature tensor, got shape {tuple(feats.shape)}")
        return feats.permute(0, 3, 1, 2).float(), grad.permute(0, 3, 1, 2).float()
    if fmt == "BNC":
        if feats.ndim != 3:
            raise ValueError(f"expected 3D BNC token sequence, got shape {tuple(feats.shape)}")
        n_pre = int(layout.get("num_prefix_tokens", 0))
        grid = layout.get("grid_size")
        if grid is None:
            raise ValueError("BNC layout requires verified patch grid_size")
        gh, gw = int(grid[0]), int(grid[1])
        bsz, n_tok, chs = feats.shape
        if n_tok != n_pre + gh * gw:
            raise ValueError(
                f"token count mismatch: got {n_tok}, expected prefix({n_pre}) + grid({gh}x{gw})"
            )
        f_patch = feats[:, n_pre:, :].float()
        g_patch = grad[:, n_pre:, :].float()
        if float(g_patch.detach().abs().max().item()) == 0.0:
            raise RuntimeError(
                "ViT CAM patch gradients are identically zero — refusing silent degenerate CAM"
            )
        f_sp = f_patch.transpose(1, 2).reshape(bsz, chs, gh, gw)
        g_sp = g_patch.transpose(1, 2).reshape(bsz, chs, gh, gw)
        return f_sp, g_sp
    raise ValueError(f"unsupported CAM feature layout: {fmt!r}")


def _cam_grid_hw(feats: torch.Tensor, cam_layout: dict[str, object] | None) -> tuple[int, int]:
    layout = cam_layout or {"format": "NCHW"}
    fmt = str(layout.get("format", "NCHW"))
    if fmt == "NCHW":
        return int(feats.shape[-2]), int(feats.shape[-1])
    if fmt == "NHWC":
        return int(feats.shape[1]), int(feats.shape[2])
    if fmt == "BNC":
        grid = layout["grid_size"]
        return int(grid[0]), int(grid[1])
    raise ValueError(f"unsupported CAM feature layout: {fmt!r}")


def gradcam_bg_penalty_per_sample(
    logits: dict[str, torch.Tensor],
    feats: torch.Tensor,
    targets: dict[str, torch.Tensor],
    content_in: torch.Tensor,
    support_in: torch.Tensor,
    mask_valid: torch.Tensor,
    attrs: list[str] | tuple[str, ...],
    *,
    cam_layout: dict[str, object] | None = None,
    active_mask: torch.Tensor | None = None,
    dilation_px: int | None = None,
    eps: float = 1e-6,
    create_graph: bool = True,
    use_math_sdpa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Differentiable signed-magnitude Grad-CAM BG penalty across CNN, ViT, MaxViT, and Swin V2.

    Always differentiates wrt the actual live feature tensor `feats` FIRST before removing
    prefix tokens or permuting channel dimensions. Never uses predicted masks as targets.
    """
    device = feats.device
    bsz = feats.shape[0]
    content = content_in.to(device=device, dtype=torch.float32)
    support = support_in.to(device=device, dtype=torch.float32)
    valid = mask_valid.to(device=device, dtype=torch.bool)
    in_size = max(content.shape[-2], content.shape[-1])
    dil = _scale_dilation_px(in_size, 4) if dilation_px is None else int(dilation_px)

    fg_dil = _dilate_tensor_mask(support, dil)
    bg_in = (content * (1.0 - fg_dil)).clamp(0.0, 1.0)

    grid_hw = _cam_grid_hw(feats, cam_layout)
    w_content = _area_pool(content, grid_hw).squeeze(1)
    w_bg = torch.minimum(_area_pool(bg_in, grid_hw).squeeze(1), w_content)
    area_content = w_content.sum(dim=(-2, -1))
    area_bg = w_bg.sum(dim=(-2, -1))
    area_fg = (w_content - w_bg).clamp_min(0.0).sum(dim=(-2, -1))
    eligible = valid & (area_content > 1e-4) & (area_bg > 1e-4) & (area_fg > 1e-4)
    if active_mask is not None:
        eligible = eligible & active_mask.to(device=device, dtype=torch.bool)
    eligible_count = int(eligible.sum().item())

    if eligible_count == 0:
        zeros = feats.float().sum() * 0.0 + torch.zeros(bsz, device=device, dtype=torch.float32)
        telemetry = {
            "eligible": 0,
            "excluded": bsz,
            "signed_bg_frac": 0.0,
            "pos_bg_frac": 0.0,
            "content_mass": 0.0,
            "bg_mass": 0.0,
            "bg_area_frac": 0.0,
            "fg_area_frac": 0.0,
            "tiny_mass_count": 0,
            "dilation_px": dil,
            "grid_hw": list(grid_hw),
            "per_head": {
                a: {
                    "signed_bg_frac": 0.0,
                    "pos_bg_frac": 0.0,
                    "content_mass": 0.0,
                    "bg_mass": 0.0,
                    "tiny_mass": 0,
                }
                for a in attrs
            },
        }
        return zeros, eligible, telemetry

    ctx = (
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        if use_math_sdpa
        else contextlib.nullcontext()
    )
    per_head_signed: list[torch.Tensor] = []
    per_head_pos: list[torch.Tensor] = []
    per_head_ct_mass: list[torch.Tensor] = []
    per_head_bg_mass: list[torch.Tensor] = []
    per_head_stats: dict[str, dict[str, float]] = {}
    tiny_mass_count = 0

    with ctx:
        for attr in attrs:
            z = logits[attr].float()
            y = targets[attr].to(device=device, dtype=torch.long)
            margin = z.gather(1, y[:, None]).squeeze(1) - z.gather(1, (1 - y)[:, None]).squeeze(1)
            raw_grad = torch.autograd.grad(
                margin.sum(),
                feats,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=False,
            )[0]
            feats_sp, grad_sp = _to_spatial_cam_pair(feats, raw_grad, cam_layout)
            alpha = grad_sp.mean(dim=(-2, -1), keepdim=True)
            signed_map = (alpha * feats_sp).sum(dim=1)
            abs_map = signed_map.abs()
            pos_map = signed_map.clamp_min(0.0)

            bg_mass_abs = (w_bg * abs_map).sum(dim=(-2, -1))
            ct_mass_abs = (w_content * abs_map).sum(dim=(-2, -1))
            ratio_abs = bg_mass_abs / (ct_mass_abs + eps)

            bg_mass_pos = (w_bg * pos_map).sum(dim=(-2, -1))
            ct_mass_pos = (w_content * pos_map).sum(dim=(-2, -1))
            ratio_pos = bg_mass_pos / (ct_mass_pos + eps)

            per_head_signed.append(ratio_abs)
            per_head_pos.append(ratio_pos)
            per_head_ct_mass.append(ct_mass_abs)
            per_head_bg_mass.append(bg_mass_abs)

            tiny = int(((ct_mass_abs < 1e-4) & eligible).sum().item())
            tiny_mass_count += tiny
            per_head_stats[attr] = {
                "signed_bg_frac": float(ratio_abs[eligible].mean().detach().item()),
                "pos_bg_frac": float(ratio_pos[eligible].mean().detach().item()),
                "content_mass": float(ct_mass_abs[eligible].mean().detach().item()),
                "bg_mass": float(bg_mass_abs[eligible].mean().detach().item()),
                "tiny_mass": tiny,
            }

    per_sample = torch.stack(per_head_signed, dim=1).mean(dim=1)
    per_sample = torch.where(eligible, per_sample, torch.zeros_like(per_sample))
    telemetry = {
        "eligible": eligible_count,
        "excluded": bsz - eligible_count,
        "signed_bg_frac": float(per_sample[eligible].mean().detach().item()),
        "pos_bg_frac": float(torch.stack(per_head_pos, dim=1)[eligible].mean().detach().item()),
        "content_mass": float(
            torch.stack(per_head_ct_mass, dim=1)[eligible].mean().detach().item()
        ),
        "bg_mass": float(torch.stack(per_head_bg_mass, dim=1)[eligible].mean().detach().item()),
        "bg_area_frac": float((area_bg[eligible] / area_content[eligible]).mean().item()),
        "fg_area_frac": float((area_fg[eligible] / area_content[eligible]).mean().item()),
        "tiny_mass_count": tiny_mass_count,
        "dilation_px": dil,
        "grid_hw": list(grid_hw),
        "per_head": per_head_stats,
    }
    return per_sample, eligible, telemetry


def mask_supervision_loss(
    mask_logits: torch.Tensor,
    target_support: torch.Tensor,
    content_mask: torch.Tensor,
    mask_valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Equally weighted BCE-with-logits + soft Dice restricted to valid content and valid masks."""
    device = mask_logits.device
    with torch.autocast(device.type, enabled=False):
        logits_f = mask_logits.float()
        hw = logits_f.shape[-2:]
        t_area = _area_pool(target_support.to(device=device, dtype=torch.float32), hw).clamp(
            0.0, 1.0
        )
        c_area = _area_pool(content_mask.to(device=device, dtype=torch.float32), hw).clamp(0.0, 1.0)
        c_mass = c_area.sum(dim=(-2, -1)).squeeze(1)
        valid = mask_valid.to(device=device, dtype=torch.bool) & (c_mass > 1e-4)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            zero = logits_f.sum() * 0.0
            return zero, {"eligible": 0, "bce": 0.0, "dice": 0.0, "iou": 0.0, "coverage": 0.0}

        bce_map = F.binary_cross_entropy_with_logits(logits_f, t_area, reduction="none")
        bce_per = (bce_map * c_area).sum(dim=(-2, -1)).squeeze(1) / c_mass.clamp_min(1e-6)

        probs = torch.sigmoid(logits_f) * c_area
        t_masked = t_area * c_area
        inter = (probs * t_masked).sum(dim=(-2, -1)).squeeze(1)
        denom = (probs + t_masked).sum(dim=(-2, -1)).squeeze(1)
        dice_per = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
        loss = (0.5 * (bce_per[valid] + dice_per[valid])).mean()

        with torch.no_grad():
            pred_bin = (torch.sigmoid(logits_f) >= 0.5) & (c_area > 0.5)
            targ_bin = (t_area >= 0.5) & (c_area > 0.5)
            i_bin = (pred_bin & targ_bin).sum(dim=(-2, -1)).squeeze(1).float()
            u_bin = (pred_bin | targ_bin).sum(dim=(-2, -1)).squeeze(1).float()
            iou = (i_bin[valid] / u_bin[valid].clamp_min(1.0)).mean().item()
            cov = (
                (pred_bin.sum(dim=(-2, -1)).squeeze(1).float() / c_mass.clamp_min(1.0))[valid]
                .mean()
                .item()
            )
            stats = {
                "eligible": n_valid,
                "bce": float(bce_per[valid].mean().item()),
                "dice": float(dice_per[valid].mean().item()),
                "iou": float(iou),
                "coverage": float(cov),
            }
        return loss, stats


# ---------------------------------------------------------------------------
# HuggingFace-ready model bundle export & standalone RGB-only predictor
# ---------------------------------------------------------------------------


def save_hf_model(
    model: RgbModel,
    model_spec: ModelSpec,
    cfg: Config,
    model_dir: Path,
    *,
    best_epoch: int,
    split_version: str,
    split_fingerprint: str,
    augment_policy: dict[str, object] | None = None,
    val_summary: dict[str, object] | None = None,
) -> dict[str, str]:
    """Export clean HuggingFace-uploadable model bundle into models/<model_key>/.

    Writes:
      - model.safetensors (contiguous CPU weights)
      - config.json (self-contained model + preprocessing + vocabulary config)
      - README.md (HuggingFace YAML-frontmatter model card)
    """
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    enc_spec = ALL_ENCODERS[model_spec.encoder_key]
    pin = PINS[model_spec.encoder_key]
    weights_path = model_dir / "model.safetensors"
    config_path = model_dir / "config.json"
    readme_path = model_dir / "README.md"

    # Safetensors requires contiguous CPU tensors (clone breaks shared storage safely).
    state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    with runs.atomic(weights_path) as tmp:
        save_safetensors(state, str(tmp))
    weights_sha = file_hash(weights_path)

    input_contract = (
        "pre_cropped_rgb_with_upstream_localization"
        if cfg.data.view == "cropped"
        else "full_frame_rgb"
    )
    hf_config: dict[str, object] = {
        "schema": 2,
        "architectures": ["RgbModel"],
        "model_type": "seedra_rgb_classifier",
        "model_key": model_spec.key,
        "display_name": model_spec.display_name,
        "head_type": model_spec.head_type,
        "readout_revision": readout_revision_for(model_spec),
        "include_p": model_spec.include_p,
        **(
            {
                "local_quality": True,
                "disabled_quality_paths": list(DISABLED_LOCAL_QUALITY_PATHS),
            }
            if model_spec.local_quality
            else (
                {
                    "patch_quality": True,
                    "disabled_quality_paths": list(DISABLED_PATCH_QUALITY_PATHS),
                }
                if model_spec.patch_quality
                else {}
            )
        ),
        "residual_gates": (
            model.readout.effective_residual_gates() if model.readout is not None else None
        ),
        "backbone": model_spec.encoder_key,
        "timm_weights": enc_spec.weights,
        "feature_dim": enc_spec.features,
        "image_size": int(cfg.data.size),
        "input_view": str(cfg.data.view),
        "input_contract": input_contract,
        "interpolation": enc_spec.interpolation,
        "mean": list(enc_spec.mean),
        "std": list(enc_spec.std),
        "attributes": list(cfg.model.attributes),
        "vocab": {a: list(VOCAB[a]) for a in cfg.model.attributes},
        "joint_vocabulary": vocabulary(),
        "num_joint_classes": 2 ** len(cfg.model.attributes),
        "width": int(cfg.model.width),
        "tau": float(cfg.model.tau),
        "dropout": float(cfg.model.dropout),
        "baseline_dropout": float(cfg.model.baseline_dropout),
        "bn_layer_count": int(model.bn_layer_count),
        "cam_layout": model.cam_layout,
        "best_epoch": int(best_epoch),
        "training_seed": int(cfg.training.seed),
        "split_version": split_version,
        "split_fingerprint": split_fingerprint,
        "split_provenance": {
            "active_training_split_version": split_version,
            "active_training_split_fingerprint": split_fingerprint,
            "native_cache_parent_split_version": str(cfg.data.split_version),
            "note": (
                "config.data.split_version retains the frozen parent protocol required by "
                "native_union_v1 cache ownership (src/data/offline.py:load_index); actual "
                "train/val partitions come strictly from load_split_burst."
            ),
        },
        "pretrained_revision": pin.revision,
        "pretrained_sha256": pin.sha256,
        "model_safetensors_sha256": weights_sha,
        "seedra_config": cfg.model_dump(),
        "augment_policy": augment_policy or {},
        "dev_validation_summary": val_summary or {},
    }
    runs.put_json(config_path, hf_config)

    val_lines = ""
    if val_summary:
        val_lines = (
            f"- **Dev Validation Joint Accuracy:** `{val_summary.get('accuracy', 'pending')}` "
            f"(`{val_summary.get('correct', '—')}/{val_summary.get('samples', 757)}`)\n"
            f"- **Dev Validation Macro-F1:** `{val_summary.get('macro_f1_all', 'pending')}`\n"
            f"- **Dev Validation NLL:** `{val_summary.get('nll', 'pending')}`\n"
        )
    vocab_desc = ", ".join(f"`{a}` ({'/'.join(VOCAB[a])})" for a in cfg.model.attributes)
    joint_list = vocabulary(cfg.model.attributes)["joint"]
    first_cls = " ".join(joint_list[0])
    last_cls = " ".join(joint_list[-1])
    contract_note = (
        "Accepts a pre-cropped RGB specimen image (local background retained); full-frame photographs "
        "require an upstream localization/cropping step before inference."
        if cfg.data.view == "cropped"
        else "Requires only an ordinary colour photograph — zero SAM, cache, or external mask dependency at inference:"
    )
    card = f"""---
library_name: timm
tags:
- image-classification
- agriculture
- seedra
- rgb-only
---

# SEEDRA — {model_spec.display_name} (`{model_spec.key}`)

RGB-only multi-attribute seed image classifier ({vocab_desc} -> {len(joint_list)} joint classes: `0 = {first_cls}` through `{len(joint_list) - 1} = {last_cls}`) trained under the SEEDRA 70/15/15 (`{split_version}`) shared recipe at `{cfg.data.size}x{cfg.data.size}` (`view={cfg.data.view}`).

## Model Details
- **Model Key:** `{model_spec.key}`
- **Backbone:** `{model_spec.encoder_key}` (`{enc_spec.weights}`)
- **Head:** `{model_spec.head_type}` (explicit colour stream P: `{model_spec.include_p}`, mask loss: `{model_spec.mask_loss}`)
- **Pretraining:** {model_spec.pretraining}
- **Input Contract:** `{input_contract}`
- **Normalization:** `mean={list(enc_spec.mean)}`, `std={list(enc_spec.std)}`, `interpolation={enc_spec.interpolation}`
- **Selected Checkpoint:** epoch `{best_epoch}` (development validation macro-F1 -> accuracy -> earliest epoch)
{val_lines}
## Standalone RGB Inference
{contract_note}

```python
from pathlib import Path
from PIL import Image
from seedra.models.revised_seedra import load_rgb_predictor

predictor = load_rgb_predictor(Path("models/{model_spec.key}"), device="cuda")
result = predictor(Image.open("seed.jpg"))
print(result["prediction"], result["derived_attributes"], result["binary_probabilities"])
```

> **Note:** Metrics reported in `config.json` are **development validation** metrics (`n={val_summary.get("samples", 757) if val_summary else 757}`, training seed `{cfg.training.seed}`). Training resume checkpoints live separately in `checkpoints/` and do not need to be uploaded to Hugging Face.
"""
    with runs.atomic(readme_path) as tmp:
        tmp.write_text(card, encoding="utf-8")

    return {
        "model_safetensors": str(weights_path),
        "model_safetensors_sha256": weights_sha,
        "config_json": str(config_path),
        "readme_md": str(readme_path),
    }


class RgbPredictor:
    """Standalone RGB-only callable accepting an ordinary colour photograph.

    Requires zero access to cache, SAM, external descriptors, dataset CSV, or training labels.
    """

    def __init__(self, model: RgbModel, cfg: Config, *, device: str | None = None):
        self.cfg = cfg
        self.model_spec = model.model_spec
        self.device = device or cfg.training.device
        self.model = model.to(self.device).eval()
        self.spec = ALL_ENCODERS[self.model_spec.encoder_key]

    def __call__(self, image: Image.Image | np.ndarray) -> dict[str, object]:
        from torchvision.transforms.functional import normalize

        from seedra.data.augment import deterministic_letterbox_rgb

        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        else:
            pil_img = image.convert("RGB")

        rgb_u8, content_np = deterministic_letterbox_rgb(
            pil_img, self.cfg.data.size, self.spec.interpolation
        )
        x = (
            normalize(
                torch.from_numpy(np.array(rgb_u8, copy=True)).permute(2, 0, 1).float() / 255.0,
                self.spec.mean,
                self.spec.std,
            )
            .unsqueeze(0)
            .to(self.device)
        )
        c = torch.from_numpy(content_np).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            with torch.autocast(
                self.device,
                dtype=torch.bfloat16,
                enabled=(self.device == "cuda" and self.cfg.training.precision == "bf16"),
            ):
                logits, aux = self.model(x, c, return_aux=True)
            probs = probabilities(logits, self.cfg.model.attributes)

        mask_cov = None
        if aux.get("mask_probs") is not None:
            c_s0 = aux["content_s0"]
            mask_cov = float(
                (aux["mask_probs"].sum() / c_s0.sum().clamp_min(1e-6)).detach().cpu().item()
            )

        result: dict[str, object] = {
            "model_key": self.model_spec.key,
            "prediction": int(probs["prediction"][0]),
            "derived_attributes": {a: int(v[0]) for a, v in probs["derived"].items()},
            "binary_probabilities": {a: float(v[0]) for a, v in probs["marginal"].items()},
            "heads": {a: v[0].tolist() for a, v in probs["heads"].items()},
            "joint_probabilities": probs["joint"][0].tolist(),
            "logits": {a: v[0].float().tolist() for a, v in logits.items()},
            "mask_coverage": mask_cov,
        }
        if aux.get("residual_gates") is not None:
            result["residual_gates"] = {
                a: (float(v.detach().cpu().item()) if v is not None else None)
                for a, v in aux["residual_gates"].items()
            }
        if aux.get("photo_gates") is not None:
            pg = aux["photo_gates"][0].detach().cpu().tolist()
            active_pg = aux.get("active_photo_gates") or {}
            result["photo_gates"] = {
                a: (None if active_pg.get(a) is False else float(pg[i]))
                for i, a in enumerate(self.cfg.model.attributes)
            }
            result["photo_valid"] = bool(aux["photo_valid"][0].detach().cpu().item())
        if self.model_spec.local_quality or self.model_spec.patch_quality:
            result["readout_revision"] = readout_revision_for(self.model_spec)
            result["disabled_quality_paths"] = list(disabled_quality_paths_for(self.model_spec))
        return result


def load_rgb_predictor(
    path: Path | str,
    *,
    device: str | None = None,
) -> RgbPredictor:
    """Reload either a HuggingFace model directory (`models/<key>/`) or a `.pt` checkpoint."""
    target = Path(path).resolve()
    if target.is_dir():
        cfg_path = target / "config.json"
        weights_path = target / "model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            raise ValueError(f"incomplete HuggingFace model directory: {target}")
        hf_cfg = json.loads(cfg_path.read_text())
        cfg = Config.model_validate(hf_cfg["seedra_config"], strict=True)
        model_spec = get_model_spec(str(hf_cfg["model_key"]), include_controls=True)
        dev = device or cfg.training.device
        model = RgbModel(cfg, model_spec, allow_weights=False, restore=True)
        state = load_safetensors(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        return RgbPredictor(model, cfg, device=dev)

    ckpt = torch.load(target, map_location="cpu", weights_only=True)
    if ckpt.get("schema") != 1 or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"invalid SEEDRA checkpoint: {target}")
    cfg = Config.model_validate(ckpt["config"], strict=True)
    model_spec = get_model_spec(str(ckpt["model_key"]), include_controls=True)
    dev = device or cfg.training.device
    model = RgbModel(cfg, model_spec, allow_weights=False, restore=True)
    model.load_state_dict(ckpt["model"], strict=True)
    return RgbPredictor(model, cfg, device=dev)


__all__ = [
    "ALL_MODELS_BY_KEY",
    "CONTROL_MODELS_BY_KEY",
    "CONTROL_MODEL_SPECS",
    "DISABLED_LOCAL_QUALITY_PATHS",
    "DISABLED_PATCH_QUALITY_PATHS",
    "EXPERIMENTAL_MODELS_BY_KEY",
    "EXPERIMENTAL_MODEL_SPECS",
    "LOCAL_QUALITY_READOUT_REVISION",
    "LOCAL_QUALITY_TOKEN_NAMES",
    "MODELS_BY_KEY",
    "MODEL_KEYS",
    "MODEL_SPECS",
    "PATCH_QUALITY_HIDDEN",
    "PATCH_QUALITY_READOUT_REVISION",
    "PHOTO_GATE_HIDDEN",
    "READOUT_REVISION",
    "REGION_DERIVATION_NOTE",
    "RESIDUAL_GATE_INIT",
    "RESIDUAL_GATE_INIT_LOGIT",
    "ForegroundMaskHead",
    "ModelSpec",
    "RevisedSeedraReadout",
    "RgbModel",
    "RgbPredictor",
    "build_model_config",
    "center_map_by_support",
    "count_bn_layers",
    "disabled_quality_paths_for",
    "get_model_spec",
    "gradcam_bg_penalty_per_sample",
    "load_rgb_predictor",
    "mask_supervision_loss",
    "optimizer_for_rgb_model",
    "readout_revision_for",
    "rgb_to_lab_hsv_stats",
    "save_hf_model",
    "soft_local_deviation",
    "soft_moments",
    "soft_tail_mean",
    "weighted_lse_pool",
]
