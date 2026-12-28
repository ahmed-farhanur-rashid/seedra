"""Revised RGB-only SEEDRA architecture, differentiable FP32 colour P, CAM penalty, and RGB predictor."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from seedra.config import Config
from seedra.models.classifier import Classifier, probabilities
from seedra.models.registry import ENCODERS

# Explicit documentation of region-derivation differences vs historical native.py:
# Historical A6 used hard per-component distance-transform bands (distance <= 0.25 * max_radius)
# precomputed offline at native resolution. Revised SEEDRA computes differentiable soft erosion
# via a zero-padded 3x3 minimum pool directly on the predicted 128x128 foreground support map
# (boundary = support - interior), keeping every region strictly inside valid image content.
REGION_DERIVATION_NOTE = (
    "Predicted soft support at stage-1 grid (128x128 at 512px) is eroded with a zero-padded "
    "3x3 min-pool to obtain differentiable interior; boundary = clamp_min(support - interior, 0). "
    "Unlike historical offline per-component 0.25*radius distance-transform bands, this has fixed "
    "1-cell boundary width at the stage-1 grid and requires no external masks at inference."
)


def _area_pool(plane: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Exact area downsampling using deterministic avg_pool2d on integer-divisible grids."""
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
    mass = w_f.sum(dim=(-2, -1))  # (B, 1)
    valid = mass[:, 0] > eps_mass
    denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
    mean = (x_f * w_f).sum(dim=(-2, -1)) / denom
    var = ((x_f - mean[..., None, None]).square() * w_f).sum(dim=(-2, -1)) / denom
    std = (var.clamp_min(0.0) + 1e-6).sqrt()
    out = torch.cat([mean, std], dim=1)
    out = torch.where(valid[:, None], out, torch.zeros_like(out))
    return out, valid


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
    x_f = x.float().flatten(2)  # (B, C, N)
    w_f = w.float().clamp_min(0.0).flatten(2)  # (B, 1, N)
    mass = w_f.sum(dim=-1)  # (B, 1)
    valid = mass[:, 0] > eps_mass  # (B,)
    if mean_only:
        denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
        result = (x_f * w_f).sum(dim=-1) / denom
    else:
        # On invalid rows substitute uniform 1.0 weights so logsumexp and its backward stay finite.
        safe = torch.where(valid[:, None, None], w_f, torch.ones_like(w_f))
        pos = safe > 1e-12
        safe_pos = torch.where(pos, safe, torch.ones_like(safe))
        weighted = torch.where(
            pos,
            tau * x_f + safe_pos.log(),
            torch.full_like(x_f, -1e9),
        )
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
    """Compute 8 absolute foreground colour statistics in FP32 Torch matching native.moments order.

    Channel order: [mean(L/100), mean(a/128), mean(b/128), mean(S),
                    std(L/100),  std(a/128),  std(b/128),  std(S)].
    Uses OpenCV D65 sRGB -> CIE Lab constants and HSV saturation S.
    """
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
                    t > delta3,
                    t.clamp_min(1e-8).pow(1.0 / 3.0),
                    7.787 * t + 16.0 / 116.0,
                )

            fx, fy, fz = _lab_f(x), _lab_f(y), _lab_f(z)
            l_star = torch.where(
                y > delta3,
                116.0 * y.clamp_min(1e-8).pow(1.0 / 3.0) - 16.0,
                903.3 * y,
            )
            a_star = 500.0 * (fx - fy)
            b_star = 200.0 * (fy - fz)

            cmax = rgb.amax(dim=1)
            cmin = rgb.amin(dim=1)
            sat = torch.where(
                cmax > 1e-6,
                (cmax - cmin) / cmax.clamp_min(1e-6),
                torch.zeros_like(cmax),
            )
            channels = torch.stack(
                [l_star / 100.0, a_star / 128.0, b_star / 128.0, sat], dim=1
            )  # (B, 4, H, W)

        w_f = support_w.float().clamp_min(0.0)
        mass = w_f.sum(dim=(-2, -1))  # (B, 1)
        valid = mass[:, 0] > eps_mass
        denom = torch.where(valid[:, None], mass, torch.ones_like(mass))
        mean = (channels * w_f).sum(dim=(-2, -1)) / denom  # (B, 4)
        var = ((channels - mean[:, :, None, None]).square() * w_f).sum(dim=(-2, -1)) / denom
        std = (var.clamp_min(0.0) + 1e-6).sqrt()
        stats = torch.cat([mean, std], dim=1)  # (B, 8)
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
        self,
        stages: list[torch.Tensor],
        content_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mask_logits, mask_probs, content_at_stage0) all at stage-1 spatial resolution."""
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
    """RGB-only SEEDRA readout driven strictly by internal predicted foreground support."""

    def __init__(
        self,
        model_cfg,
        stage_channels: list[int] | tuple[int, ...],
        native_dim: int,
        *,
        include_p: bool = True,
    ):
        super().__init__()
        self.config = model_cfg
        self.attrs = list(model_cfg.attributes)
        self.include_p = bool(include_p)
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
        if self.include_p:
            self.color_abs = nn.Sequential(nn.Linear(8, d), nn.LayerNorm(d))
        else:
            self.color_abs = None

        self.ids = [
            "d1+",
            "d1-",
            "d2+",
            "d2-",
            "m2b",
            "m2i",
            "m3b",
            "m3i",
            "native",
            "deep",
        ]
        if self.include_p:
            self.ids.append("absolute")
        self.token_id = nn.Parameter(torch.randn(len(self.ids), d) * 0.02)
        self.queries = nn.Parameter(torch.randn(len(self.attrs), d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out_norm = nn.LayerNorm(d)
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

    @staticmethod
    def derive_soft_regions(
        support_s0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable soft erosion (zero-padded 3x3 min-pool) into (boundary, interior)."""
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
        # Enforce strict zero on letterbox padding even for unit-test overrides.
        support_s0 = support_s0.clamp(0.0, 1.0) * (content_s0 > 1e-4).float() * content_s0
        boundary_s0, interior_s0 = self.derive_soft_regions(support_s0)

        g = self.global_proj(native)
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
            # D: signed center-excluded 5x5 local deviations at stages 1-2 (0-indexed 0, 1).
            for stage_idx in (0, 1):
                w = _pool(support_s0, stage_idx)
                residual, valid_w = soft_local_deviation(
                    maps[stage_idx], w, global_reference=(self.config.reference == "global")
                )
                for sign in (1.0, -1.0):
                    val = residual.abs() if self.config.tail == "magnitude" else sign * residual
                    _add(
                        *soft_tail_mean(
                            val,
                            valid_w,
                            self.tau,
                            mean_only=(self.config.tail == "mean"),
                        )
                    )

            # M: regional weighted means and stds at stages 2-3 (0-indexed 1, 2).
            for stage_idx in (1, 2):
                for plane in (boundary_s0, interior_s0):
                    w = _pool(plane if self.config.regions == "bands" else support_s0, stage_idx)
                    stats, valid = soft_moments(maps[stage_idx], w)
                    _add(self.regional[str(stage_idx)](stats.to(dtype=g.dtype)), valid)

            # Global bypass + deep stage-4 pooled evidence with global/content fallback.
            _add(g, always)
            w_sup3 = _pool(support_s0, 3)
            w_cnt3 = _pool(content_s0, 3)
            has_sup3 = w_sup3.sum(dim=(-2, -1)) > 1e-4  # (B, 1)
            w_deep = torch.where(has_sup3[..., None, None], w_sup3, w_cnt3)
            deep_stats, deep_valid = soft_moments(maps[3], w_deep)
            _add(self.deep(deep_stats.to(dtype=g.dtype)), deep_valid)

            # P: FP32 absolute foreground colour statistics from post-augmentation RGB.
            if self.include_p and self.color_abs is not None:
                c_full = content_mask.float().clamp(0.0, 1.0)
                w_full = (
                    F.interpolate(
                        support_s0, size=rgb_01.shape[-2:], mode="bilinear", align_corners=False
                    ).clamp(0.0, 1.0)
                    * c_full
                    * (c_full > 1e-4).float()
                )
                color_stats, color_valid = rgb_to_lab_hsv_stats(rgb_01, w_full)
                color_tok = self.color_abs(color_stats.to(dtype=g.dtype))
                color_tok = torch.where(
                    color_valid[:, None], color_tok, torch.zeros_like(color_tok)
                )
                _add(color_tok, color_valid)

            values = torch.stack(evidence, dim=1)  # (B, T, d)
            valid_mask = torch.stack(flags, dim=1)  # (B, T)
            tokens = torch.where(
                valid_mask[..., None], values + self.token_id.float(), torch.zeros_like(values)
            )
            q = self.queries.expand(len(g), -1, -1).float()
            sdpa_ctx = (
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                if use_math_sdpa
                else contextlib.nullcontext()
            )
            with sdpa_ctx:
                read, _ = self.attn(
                    q, tokens, tokens, key_padding_mask=~valid_mask, need_weights=False
                )
            z = self.out_norm(q + read)

        g_f = g.float()
        logits = {
            a: self.heads[a](torch.cat((g_f, z[:, i]), dim=-1).to(dtype=g.dtype))
            for i, a in enumerate(self.attrs)
        }
        aux = {
            "feats": stages[3],
            "mask_logits": mask_logits,
            "mask_probs": mask_probs,
            "content_s0": content_s0,
            "token_valid": valid_mask,
        }
        return logits, aux


class RgbSeedraClassifier(nn.Module):
    """Unified RGB-only classifier supporting both plain A0 and Revised SEEDRA (with/without P)."""

    def __init__(
        self,
        cfg: Config,
        *,
        kind: str = "revised_seedra",
        include_p: bool = True,
        allow_weights: bool = False,
        restore: bool = False,
        root: Path | None = None,
    ):
        super().__init__()
        if kind not in ("a0", "revised_seedra"):
            raise ValueError(f"unknown RGB model kind: {kind!r}")
        self.cfg = cfg
        self.kind = kind
        self.include_p = bool(include_p) if kind == "revised_seedra" else False

        # Always construct the unmodified A0 Classifier to reuse exact pinned DINOv3 weight
        # verification & loading logic (and exact A0 linear heads when kind == "a0").
        a0_dump = cfg.model_dump()
        a0_dump["model"]["variant"] = "A0"
        a0_dump["model"]["remove"] = []
        a0_dump["model"]["mode"] = "multi_task"
        a0_cfg = Config.model_validate(a0_dump)
        base = Classifier(a0_cfg, allow_weights=allow_weights, restore=restore, root=root)
        self.encoder = base.encoder
        self.dropout = base.dropout

        spec = ENCODERS[cfg.model.name]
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

        if kind == "a0":
            self.heads = base.heads
            self.readout = None
        else:
            self.heads = None
            stage_chs = [f["num_chs"] for f in self.encoder.feature_info]
            self.readout = RevisedSeedraReadout(
                cfg.model, stage_chs, spec.features, include_p=include_p
            )

    def unnormalize_rgb(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return (x.float() * self.rgb_std + self.rgb_mean).clamp(0.0, 1.0)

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

        if self.kind == "a0":
            feats = self.encoder.forward_features(x)
            pooled = self.encoder.forward_head(feats, pre_logits=True)
            pooled = self.dropout(pooled)
            logits = {name: head(pooled) for name, head in self.heads.items()}
            if return_aux:
                return logits, {"feats": feats, "mask_logits": None, "mask_probs": None}
            return logits

        final, stages = self.encoder.forward_intermediates(x)
        native = self.encoder.forward_head(final, pre_logits=True)
        rgb_01 = self.unnormalize_rgb(x)
        logits, aux = self.readout(
            stages,
            native,
            rgb_01,
            content_mask,
            use_math_sdpa=use_math_sdpa,
            override_support_s0=override_support_s0,
        )
        if return_aux:
            return logits, aux
        return logits


def optimizer_for_rgb_model(model: RgbSeedraClassifier, cfg: Config) -> torch.optim.AdamW:
    """AdamW matching study recipe: backbone 5e-5, readout + mask head 5e-4, wd 0.03."""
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


def gradcam_bg_penalty_per_sample(
    logits: dict[str, torch.Tensor],
    feats: torch.Tensor,
    targets: dict[str, torch.Tensor],
    content_in: torch.Tensor,
    support_in: torch.Tensor,
    mask_valid: torch.Tensor,
    attrs: list[str] | tuple[str, ...],
    *,
    active_mask: torch.Tensor | None = None,
    dilation_px: int | None = None,
    eps: float = 1e-6,
    create_graph: bool = True,
    use_math_sdpa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Differentiable signed-magnitude Grad-CAM BG penalty returning per-example ratios [B].

    Uses true-minus-opposite margins for all 3 binary heads on the final spatial feature map.
    Penalizes bg_abs_mass / (content_abs_mass + eps) outside dilated cached foreground.
    Never uses predicted masks as CAM targets.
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

    grid_hw = feats.shape[-2:]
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
    feats_f = feats.float()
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
            grad = torch.autograd.grad(
                margin.sum(),
                feats,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=False,
            )[0]
            alpha = grad.float().mean(dim=(-2, -1), keepdim=True)
            signed_map = (alpha * feats_f).sum(dim=1)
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

    per_sample = torch.stack(per_head_signed, dim=1).mean(dim=1)  # (B,)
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
        "per_head": per_head_stats,
    }
    return per_sample, eligible, telemetry


def mask_supervision_loss(
    mask_logits: torch.Tensor,
    target_support: torch.Tensor,
    content_mask: torch.Tensor,
    mask_valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Equally weighted BCE-with-logits + soft Dice restricted to valid content and valid masks.

    Uses soft area targets at mask prediction resolution (128x128 at 512px).
    Returns finite zero tensor when no samples qualify.
    """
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


class RgbSeedraPredictor:
    """Standalone RGB-only callable accepting an ordinary colour photograph.

    Requires zero access to cache, SAM, external descriptors, dataset CSV, or training labels.
    """

    def __init__(
        self,
        model: RgbSeedraClassifier,
        cfg: Config,
        *,
        device: str | None = None,
    ):
        self.cfg = cfg
        self.device = device or cfg.training.device
        self.model = model.to(self.device).eval()
        self.spec = ENCODERS[cfg.model.name]

    def __call__(self, image: Image.Image | np.ndarray) -> dict[str, object]:
        from torchvision.transforms.functional import normalize

        from .sampler import deterministic_letterbox_rgb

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

        return {
            "prediction": int(probs["prediction"][0]),
            "derived_attributes": {a: int(v[0]) for a, v in probs["derived"].items()},
            "binary_probabilities": {a: float(v[0]) for a, v in probs["marginal"].items()},
            "heads": {a: v[0].tolist() for a, v in probs["heads"].items()},
            "joint_probabilities": probs["joint"][0].tolist(),
            "logits": {a: v[0].float().tolist() for a, v in logits.items()},
            "mask_coverage": mask_cov,
        }


def load_rgb_predictor(
    checkpoint_path: Path | str,
    *,
    device: str | None = None,
) -> RgbSeedraPredictor:
    """Reload a saved RGB-SEEDRA checkpoint into a standalone RGB-only predictor."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if ckpt.get("schema") != 1 or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"invalid RGB-SEEDRA checkpoint: {checkpoint_path}")
    cfg = Config.model_validate(ckpt["config"], strict=True)
    kind = str(ckpt["model_kind"])
    include_p = bool(ckpt.get("include_p", True))
    dev = device or cfg.training.device
    model = RgbSeedraClassifier(
        cfg, kind=kind, include_p=include_p, allow_weights=False, restore=True
    )
    model.load_state_dict(ckpt["model"], strict=True)
    return RgbSeedraPredictor(model, cfg, device=dev)
