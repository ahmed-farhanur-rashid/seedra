"""Synthetic inference compute and parameter profile at a configured input resolution."""

import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from ..training.engine import initialize
from .classifier import Classifier


def synthetic_profile(cfg):
    initialize(cfg)
    device = cfg.training.device
    model = Classifier(cfg, restore=True).to(device).eval().requires_grad_(False)
    size = cfg.data.size
    x = torch.zeros(1, 3, size, size, device=device)
    fg = torch.ones(1, 1, size, size, device=device)
    batch = {
        "content": fg,
        "support": fg,
        "boundary": fg * 0.25,
        "interior": fg * 0.75,
        "mask_valid": torch.ones(1, dtype=torch.bool, device=device),
        "color_abs": torch.zeros(1, 8, device=device),
        "color_rel": torch.zeros(1, 4, device=device),
        "color_valid": torch.tensor([[True, cfg.data.background_descriptors]], device=device),
    }
    with (
        torch.inference_mode(),
        torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"),
    ):
        with FlopCounterMode(display=False) as counter:
            output = model(x, batch)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(3):
            model(x, batch)
        if device == "cuda":
            torch.cuda.synchronize()
    return {
        "model": cfg.model.name,
        "variant": cfg.model.variant,
        "resolution": size,
        "parameters": sum(v.numel() for v in model.parameters()),
        "counted_forward_flops": counter.get_total_flops(),
        "convention": "PyTorch registered operators, multiply-add counted as two",
        "batch_one_ms": 1000 * (time.perf_counter() - started) / 3,
        "outputs": {k: list(v.shape) for k, v in output.items()},
        "device": device,
    }
