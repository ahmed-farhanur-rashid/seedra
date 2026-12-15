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


def training_profile(cfg):
    """Measure the configured training step without files, checkpoints or real examples."""
    from ..training.engine import epoch_pass, optimizer_for

    initialize(cfg)
    t = cfg.training
    n, size = t.batch, cfg.data.size
    model = Classifier(cfg, restore=True).to(t.device)
    optimizer = optimizer_for(model, cfg)
    targets = torch.arange(n) % (2 ** len(cfg.model.attributes))
    support = torch.zeros(n, 1, size, size)
    support[:, :, size // 8 : 7 * size // 8, size // 8 : 7 * size // 8] = 1
    interior = torch.zeros_like(support)
    interior[:, :, size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 1
    batch = {
        "image": torch.randn(n, 3, size, size),
        "content": torch.ones_like(support),
        "support": support,
        "boundary": support - interior,
        "interior": interior,
        "mask_valid": torch.ones(n, dtype=torch.bool),
        "color_abs": torch.zeros(n, 8),
        "color_rel": torch.zeros(n, 4),
        "color_valid": torch.tensor([[True, cfg.data.background_descriptors]] * n),
        "joint": targets,
        "attributes": {
            a: (targets >> bit) & 1 for bit, a in enumerate(reversed(cfg.model.attributes))
        },
        "sample_id": [str(i) for i in range(n)],
        "fallback": [""] * n,
    }
    # One warmup update allocates AdamW state. Exclude warmup from throughput.
    warm = epoch_pass(model, [batch] * t.accumulation, cfg, None, optimizer)
    if t.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    stats = epoch_pass(model, [batch] * (2 * t.accumulation), cfg, None, optimizer)
    if t.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "profile": "synthetic training step, random initialization, excludes dataset I/O",
        "model": cfg.model.name,
        "variant": cfg.model.variant,
        "resolution": size,
        "precision": t.precision,
        "device": t.device,
        "batch": n,
        "accumulation": t.accumulation,
        "measured_updates": stats["optimizer_steps"],
        "samples_per_second": stats["samples"] / elapsed,
        "peak_allocated_bytes": max(warm["peak_cuda_bytes"], stats["peak_cuda_bytes"])
        if t.device == "cuda"
        else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if t.device == "cuda" else None,
    }
