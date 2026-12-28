"""Training-only 4th-channel stem adapter, differentiable Grad-CAM penalty, and JS consistency."""

from __future__ import annotations

import contextlib

import torch
from torch import nn
from torch.nn import functional as F

from seedra.models.classifier import Classifier

from .transforms import scale_dilation_px


class MaskedStemWrapper(nn.Module):
    """Wraps an unmodified Classifier(cfg) with an optional zero-init additive 1-ch stem adapter."""

    def __init__(self, classifier: Classifier, cfg, *, enable_adapter: bool = False):
        super().__init__()
        self.classifier = classifier
        self.cfg = cfg
        self.mask_conv: nn.Conv2d | None = None
        if enable_adapter:
            if cfg.model.variant != "A0":
                raise ValueError("4th-channel stem adapter is only defined for A0 models")
            stem0 = classifier.encoder.stem[0]
            if not isinstance(stem0, nn.Conv2d):
                raise ValueError(f"expected Conv2d stem[0], got {type(stem0)}")
            self.mask_conv = nn.Conv2d(
                1,
                stem0.out_channels,
                kernel_size=stem0.kernel_size,
                stride=stem0.stride,
                padding=stem0.padding,
                dilation=stem0.dilation,
                bias=False,
            )
            nn.init.zeros_(self.mask_conv.weight)

    def forward_with_features(
        self,
        x: torch.Tensor,
        batch: dict[str, object] | None = None,
        *,
        mask: torch.Tensor | None = None,
        use_mask_adapter: bool = False,
        use_math_sdpa: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        enc = self.classifier.encoder
        if self.classifier.evidence is not None:
            ctx = (
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                if use_math_sdpa
                else contextlib.nullcontext()
            )
            with ctx:
                final, stages = enc.forward_intermediates(x)
                pooled = enc.forward_head(final, pre_logits=True)
                out = self.classifier.evidence(stages, pooled, batch)
            return out, stages[3]

        if use_mask_adapter:
            if self.mask_conv is None or mask is None:
                raise ValueError(
                    "mask adapter requested without initialized adapter or mask tensor"
                )
            h = enc.stem[0](x) + self.mask_conv(mask.to(dtype=x.dtype, device=x.device))
            h = enc.stem[1](h)
            h = enc.stages(h)
            feats = enc.norm_pre(h)
        else:
            feats = enc.forward_features(x)
        pooled = enc.forward_head(feats, pre_logits=True)
        pooled = self.classifier.dropout(pooled)
        out = {name: head(pooled) for name, head in self.classifier.heads.items()}
        return out, feats

    def forward(
        self,
        x: torch.Tensor,
        batch: dict[str, object] | None = None,
        *,
        mask: torch.Tensor | None = None,
        use_mask_adapter: bool = False,
        use_math_sdpa: bool = False,
    ) -> dict[str, torch.Tensor]:
        out, _ = self.forward_with_features(
            x, batch, mask=mask, use_mask_adapter=use_mask_adapter, use_math_sdpa=use_math_sdpa
        )
        return out

    def export_rgb_state_dict(self) -> dict[str, torch.Tensor]:
        """Return pure RGB Classifier state dict with zero adapter keys."""
        return self.classifier.state_dict()


def optimizer_with_adapter(wrapper: MaskedStemWrapper, cfg) -> torch.optim.AdamW:
    """Build AdamW matching seedra.training.engine.optimizer_for, including adapter from epoch 1."""
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in wrapper.classifier.named_parameters():
        if param.requires_grad:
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
            groups.setdefault((lr, decay), []).append(param)
    if wrapper.mask_conv is not None and wrapper.mask_conv.weight.requires_grad:
        adapter_lr = cfg.training.backbone_lr or cfg.training.lr
        groups.setdefault((adapter_lr, cfg.training.weight_decay), []).append(
            wrapper.mask_conv.weight
        )
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]
    )


def _dilate_tensor_mask(mask_b1hw: torch.Tensor, radius_px: int) -> torch.Tensor:
    """Exact elliptical-approximation dilation on GPU/CPU binary float tensor (B, 1, H, W)."""
    if radius_px <= 0:
        return (mask_b1hw > 0.5).float()
    k = 2 * radius_px + 1
    # Separable max_pool2d or elliptical kernel via conv2d? Use exact elliptical disk conv2d!
    coords = torch.arange(-radius_px, radius_px + 1, device=mask_b1hw.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    disk = ((yy * yy + xx * xx) <= (radius_px * radius_px + 1e-6)).float().view(1, 1, k, k)
    dilated = F.conv2d((mask_b1hw > 0.5).float(), disk, padding=radius_px)
    return (dilated > 0.0).float()


def gradcam_bg_penalty(
    logits: dict[str, torch.Tensor],
    feats: torch.Tensor,
    targets: dict[str, torch.Tensor],
    content_in: torch.Tensor,
    support_in: torch.Tensor,
    mask_valid: torch.Tensor,
    attrs: list[str] | tuple[str, ...],
    *,
    dilation_px: int | None = None,
    eps: float = 1e-6,
    create_graph: bool = True,
    use_math_sdpa: bool = False,
) -> tuple[torch.Tensor, int, dict[str, object]]:
    """Differentiable signed-magnitude Grad-CAM background penalty with full collapse telemetry.

    Uses true-class minus opposite-class margin per binary head, area-resamples content and
    dilated-foreground-excluded background onto the final spatial feature grid, and computes
    bg_abs_mass / (content_abs_mass + eps). Also reports conventional positive Grad-CAM separately.
    """
    device = feats.device
    content = content_in.to(device=device, dtype=torch.float32)
    support = support_in.to(device=device, dtype=torch.float32)
    valid = mask_valid.to(device=device, dtype=torch.bool)
    in_size = max(content.shape[-2], content.shape[-1])
    dil = scale_dilation_px(in_size, 4) if dilation_px is None else dilation_px

    fg_dil = _dilate_tensor_mask(support, dil)
    bg_in = (content * (1.0 - fg_dil)).clamp(0.0, 1.0)

    grid_hw = feats.shape[-2:]
    w_content = F.interpolate(content, size=grid_hw, mode="area").squeeze(1)  # (B, Hf, Wf)
    w_bg = torch.minimum(F.interpolate(bg_in, size=grid_hw, mode="area").squeeze(1), w_content)
    area_content = w_content.sum(dim=(-2, -1))
    area_bg = w_bg.sum(dim=(-2, -1))
    area_fg = (w_content - w_bg).clamp_min(0.0).sum(dim=(-2, -1))
    eligible = valid & (area_content > 1e-4) & (area_bg > 1e-4) & (area_fg > 1e-4)
    eligible_count = int(eligible.sum().item())

    ctx = (
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        if use_math_sdpa
        else contextlib.nullcontext()
    )

    per_head_signed_ratios: list[torch.Tensor] = []
    per_head_pos_ratios: list[torch.Tensor] = []
    per_head_content_mass: list[torch.Tensor] = []
    per_head_bg_mass: list[torch.Tensor] = []
    per_head_stats: dict[str, dict[str, float]] = {}

    feats_f = feats.float()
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

            per_head_signed_ratios.append(ratio_abs)
            per_head_pos_ratios.append(ratio_pos)
            per_head_content_mass.append(ct_mass_abs)
            per_head_bg_mass.append(bg_mass_abs)

            if eligible_count > 0:
                em = eligible
                tiny = int(((ct_mass_abs < 1e-4) & em).sum().item())
                tiny_mass_count += tiny
                per_head_stats[attr] = {
                    "signed_bg_frac": float(ratio_abs[em].mean().detach().item()),
                    "pos_bg_frac": float(ratio_pos[em].mean().detach().item()),
                    "content_mass": float(ct_mass_abs[em].mean().detach().item()),
                    "bg_mass": float(bg_mass_abs[em].mean().detach().item()),
                    "tiny_mass": tiny,
                }
            else:
                per_head_stats[attr] = {
                    "signed_bg_frac": 0.0,
                    "pos_bg_frac": 0.0,
                    "content_mass": 0.0,
                    "bg_mass": 0.0,
                    "tiny_mass": 0,
                }

    stacked_abs = torch.stack(per_head_signed_ratios, dim=1)  # (B, H)
    per_sample = stacked_abs.mean(dim=1)
    if eligible_count > 0:
        loss = per_sample[eligible].mean()
        bg_area_frac = float((area_bg[eligible] / area_content[eligible]).mean().item())
        fg_area_frac = float((area_fg[eligible] / area_content[eligible]).mean().item())
        mean_content_area = float(area_content[eligible].mean().item())
        mean_content_mass = float(
            torch.stack(per_head_content_mass, dim=1)[eligible].mean().detach().item()
        )
        mean_bg_mass = float(torch.stack(per_head_bg_mass, dim=1)[eligible].mean().detach().item())
        mean_pos_ratio = float(
            torch.stack(per_head_pos_ratios, dim=1)[eligible].mean().detach().item()
        )
    else:
        # Zero tensor without breaking graph if caller sums with task loss.
        loss = feats_f.sum() * 0.0
        bg_area_frac = 0.0
        fg_area_frac = 0.0
        mean_content_area = 0.0
        mean_content_mass = 0.0
        mean_bg_mass = 0.0
        mean_pos_ratio = 0.0

    telemetry = {
        "eligible": eligible_count,
        "excluded": int(len(valid) - eligible_count),
        "signed_bg_frac": float(loss.detach().item()) if eligible_count > 0 else 0.0,
        "pos_bg_frac": mean_pos_ratio,
        "content_mass": mean_content_mass,
        "bg_mass": mean_bg_mass,
        "content_area": mean_content_area,
        "bg_area_frac": bg_area_frac,
        "fg_area_frac": fg_area_frac,
        "tiny_mass_count": tiny_mass_count,
        "dilation_px": dil,
        "per_head": per_head_stats,
    }
    return loss, eligible_count, telemetry


def paired_js_consistency(
    logits_orig: dict[str, torch.Tensor],
    logits_edit: dict[str, torch.Tensor],
    attrs: list[str] | tuple[str, ...],
    eps: float = 1e-7,
) -> torch.Tensor:
    """Mean FP32 binary Jensen-Shannon divergence between original and edited predictions."""
    terms = []
    for attr in attrs:
        log_p = F.log_softmax(logits_orig[attr].float(), dim=-1)
        log_q = F.log_softmax(logits_edit[attr].float(), dim=-1)
        p = log_p.exp()
        q = log_q.exp()
        m = (0.5 * (p + q)).clamp_min(eps)
        log_m = m.log()
        kl_pm = (p * (log_p - log_m)).sum(dim=-1)
        kl_qm = (q * (log_q - log_m)).sum(dim=-1)
        js = 0.5 * (kl_pm + kl_qm)
        terms.append(js)
    return torch.stack(terms, dim=1).mean(dim=1)  # (B,)
