#!/usr/bin/env python3
"""Read-only 384px resolution/detail analysis, 8-model 384px compatibility probe, montages, and grayscale figures.

Strictly read-only with respect to tracked repository, models/, results/, data/.
Uses validation images ONLY (zero test images or external images).
Writes exclusively under outputs/audits/post_training/.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import matplotlib
import numpy as np
import timm
import torch
from PIL import Image
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = ROOT / "outputs/audits/post_training"
DATA_DIR = AUDIT_DIR / "data"
FIG_DIR = AUDIT_DIR / "figures"
MONTAGE_DIR = AUDIT_DIR / "montages"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MONTAGE_DIR.mkdir(parents=True, exist_ok=True)

from seedra.data.augment import (
    deterministic_letterbox_rgb,
    project_aligned_planes,
    read_native_view_and_fg,
    scale_dilation_px,
)
from seedra.data.split_burst import load_split_burst
from seedra.models.pins import ALL_ENCODERS
from seedra.models.revised_seedra import (
    MODEL_KEYS,
    MODEL_SPECS,
    RgbModel,
    build_model_config,
    gradcam_bg_penalty_per_sample,
)
from seedra.schema import ATTRS


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _fg_detail_metrics(
    rgb_native: np.ndarray, fg_native: np.ndarray, target_size: int
) -> dict[str, float]:
    """Quantify spatial resolution, sharpness, and high-frequency detail retention at target_size."""
    h, w = rgb_native.shape[:2]
    fg_bin = fg_native > 0
    scale = target_size / float(max(h, w))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    # Downsample identically to letterbox (PIL bicubic), then reconstruct back to native to measure lost detail
    pil_nat = Image.fromarray(rgb_native)
    small = np.asarray(pil_nat.resize((new_w, new_h), Image.Resampling.BICUBIC), dtype=np.uint8)
    recon = np.asarray(
        Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC), dtype=np.uint8
    )

    fg_small = cv2.resize(fg_bin.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_AREA) > 0
    ys_s, xs_s = np.where(fg_small)
    eff_bw = int(xs_s.max() - xs_s.min() + 1) if len(xs_s) else 0
    eff_bh = int(ys_s.max() - ys_s.min() + 1) if len(ys_s) else 0

    g_nat = cv2.cvtColor(rgb_native, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_rec = cv2.cvtColor(recon, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_sml = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Laplacian sharpness (native vs small grid vs reconstructed)
    lap_nat = cv2.Laplacian(g_nat, cv2.CV_32F, ksize=3)
    lap_rec = cv2.Laplacian(g_rec, cv2.CV_32F, ksize=3)
    lap_sml = cv2.Laplacian(g_sml, cv2.CV_32F, ksize=3)

    # High-pass fine-defect residual (local 7x7 Gaussian deviation inside FG)
    blur_nat = cv2.GaussianBlur(g_nat, (7, 7), 0)
    blur_rec = cv2.GaussianBlur(g_rec, (7, 7), 0)
    hp_nat = g_nat - blur_nat
    hp_rec = g_rec - blur_rec

    # Boundary band (5px native erosion diff)
    kernel = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(fg_bin.astype(np.uint8), kernel, iterations=1) > 0
    bnd = fg_bin & (~eroded)

    # Gradient magnitude inside FG and boundary
    gx_n = cv2.Sobel(g_nat, cv2.CV_32F, 1, 0, ksize=3)
    gy_n = cv2.Sobel(g_nat, cv2.CV_32F, 0, 1, ksize=3)
    gm_n = np.hypot(gx_n, gy_n)

    gx_r = cv2.Sobel(g_rec, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(g_rec, cv2.CV_32F, 0, 1, ksize=3)
    gm_r = np.hypot(gx_r, gy_r)

    if fg_bin.any():
        mse_fg = float(
            np.mean((rgb_native[fg_bin].astype(np.float32) - recon[fg_bin].astype(np.float32)) ** 2)
        )
        psnr_fg = float(10.0 * np.log10((255.0**2) / max(mse_fg, 1e-6)))
        hp_err_fg = float(np.mean(np.abs(hp_nat[fg_bin] - hp_rec[fg_bin])))
        hp_energy_nat = float(np.mean(np.abs(hp_nat[fg_bin])))
        hp_energy_rec = float(np.mean(np.abs(hp_rec[fg_bin])))
        hp_retention = hp_energy_rec / max(hp_energy_nat, 1e-6)
        grad_retention_fg = float(gm_r[fg_bin].mean() / max(gm_n[fg_bin].mean(), 1e-6))
        lap_var_nat = float(lap_nat[fg_bin].var())
        lap_var_rec = float(lap_rec[fg_bin].var())
        lap_var_sml = float(lap_sml[fg_small].var()) if fg_small.any() else 0.0
        defect_q95_nat = float(np.quantile(np.abs(hp_nat[fg_bin]), 0.95))
        defect_q95_rec = float(np.quantile(np.abs(hp_rec[fg_bin]), 0.95))
        defect_q95_ret = defect_q95_rec / max(defect_q95_nat, 1e-6)
    else:
        psnr_fg = hp_err_fg = hp_retention = grad_retention_fg = 0.0
        lap_var_nat = lap_var_rec = lap_var_sml = defect_q95_nat = defect_q95_rec = (
            defect_q95_ret
        ) = 0.0

    grad_retention_bnd = (
        float(gm_r[bnd].mean() / max(gm_n[bnd].mean(), 1e-6)) if bnd.any() else grad_retention_fg
    )

    return {
        "downscale_ratio": round(max(h, w) / float(target_size), 4),
        "eff_fg_pixels": int(fg_small.sum()),
        "eff_bbox_w": eff_bw,
        "eff_bbox_h": eff_bh,
        "eff_bbox_min_side": min(eff_bw, eff_bh),
        "psnr_fg_db": round(psnr_fg, 3),
        "hp_l1_loss_fg": round(hp_err_fg, 4),
        "hp_energy_retention": round(hp_retention, 4),
        "grad_retention_fg": round(grad_retention_fg, 4),
        "grad_retention_bnd": round(grad_retention_bnd, 4),
        "lap_var_native": round(lap_var_nat, 2),
        "lap_var_recon": round(lap_var_rec, 2),
        "lap_var_grid": round(lap_var_sml, 2),
        "defect_q95_native": round(defect_q95_nat, 3),
        "defect_q95_retention": round(defect_q95_ret, 4),
    }


def _audit_resolution_val(
    rows: list[dict[str, object]],
    index: dict[str, object],
    val_inv: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    row_by_id = {str(r["sample_id"]): r for r in rows}
    per_sample = []
    for rec in val_inv:
        sid = rec["sample_id"]
        img_c, fg_c, _ = read_native_view_and_fg(
            ROOT, "native_union_v1", row_by_id[sid], index, "cropped"
        )
        rgb_np = np.asarray(img_c, dtype=np.uint8)
        m224 = _fg_detail_metrics(rgb_np, fg_c, 224)
        m384 = _fg_detail_metrics(rgb_np, fg_c, 384)
        per_sample.append(
            {
                "sample_id": sid,
                "truth": rec["truth"],
                "wave": rec["wave"],
                "seedra_correct": rec["seedra_correct"],
                "n_models_wrong": rec["n_models_wrong"],
                "crop_max_side": max(rec["crop_width"], rec["crop_height"]),
                "fg_pixels_native": rec["fg_pixels_native"],
                "fg_bbox_min_native": min(rec["fg_bbox_w_native"], rec["fg_bbox_h_native"]),
                "fg_bbox_max_native": max(rec["fg_bbox_w_native"], rec["fg_bbox_h_native"]),
                "m224": m224,
                "m384": m384,
            }
        )

    def _compare_groups(sub_rows: list[dict[str, object]], label: str) -> dict[str, object]:
        ok = [r for r in sub_rows if r["seedra_correct"]]
        err = [r for r in sub_rows if not r["seedra_correct"]]
        metrics_to_check = [
            ("fg_pixels_native", lambda r: r["fg_pixels_native"]),
            ("crop_max_side", lambda r: r["crop_max_side"]),
            ("downscale_224", lambda r: r["m224"]["downscale_ratio"]),
            ("downscale_384", lambda r: r["m384"]["downscale_ratio"]),
            ("eff_fg_pixels_224", lambda r: r["m224"]["eff_fg_pixels"]),
            ("eff_fg_pixels_384", lambda r: r["m384"]["eff_fg_pixels"]),
            ("eff_bbox_min_224", lambda r: r["m224"]["eff_bbox_min_side"]),
            ("eff_bbox_min_384", lambda r: r["m384"]["eff_bbox_min_side"]),
            ("lap_var_native", lambda r: r["m224"]["lap_var_native"]),
            ("psnr_fg_224", lambda r: r["m224"]["psnr_fg_db"]),
            ("psnr_fg_384", lambda r: r["m384"]["psnr_fg_db"]),
            ("hp_retention_224", lambda r: r["m224"]["hp_energy_retention"]),
            ("hp_retention_384", lambda r: r["m384"]["hp_energy_retention"]),
            ("grad_retention_fg_224", lambda r: r["m224"]["grad_retention_fg"]),
            ("grad_retention_fg_384", lambda r: r["m384"]["grad_retention_fg"]),
            ("grad_retention_bnd_224", lambda r: r["m224"]["grad_retention_bnd"]),
            ("grad_retention_bnd_384", lambda r: r["m384"]["grad_retention_bnd"]),
            ("defect_q95_native", lambda r: r["m224"]["defect_q95_native"]),
            ("defect_q95_ret_224", lambda r: r["m224"]["defect_q95_retention"]),
            ("defect_q95_ret_384", lambda r: r["m384"]["defect_q95_retention"]),
        ]
        comp = {}
        for mname, fn in metrics_to_check:
            v_all = [float(fn(r)) for r in sub_rows]
            v_ok = [float(fn(r)) for r in ok]
            v_err = [float(fn(r)) for r in err]
            pval = (
                float(mannwhitneyu(v_ok, v_err, alternative="two-sided").pvalue)
                if (len(v_ok) >= 2 and len(v_err) >= 2)
                else None
            )
            comp[mname] = {
                "all_median": round(float(np.median(v_all)), 4) if v_all else None,
                "all_mean": round(float(np.mean(v_all)), 4) if v_all else None,
                "correct_median": round(float(np.median(v_ok)), 4) if v_ok else None,
                "error_median": round(float(np.median(v_err)), 4) if v_err else None,
                "correct_mean": round(float(np.mean(v_ok)), 4) if v_ok else None,
                "error_mean": round(float(np.mean(v_err)), 4) if v_err else None,
                "mann_whitney_p": round(pval, 6) if pval is not None else None,
            }
        return {
            "slice": label,
            "n": len(sub_rows),
            "n_correct": len(ok),
            "n_error": len(err),
            "metrics": comp,
        }

    summary = {
        "overall": _compare_groups(per_sample, "all_val_757"),
        "c2_licensed_usta_good": _compare_groups([r for r in per_sample if r["truth"] == 2], "c2"),
        "c4_unlicensed_kumra_good": _compare_groups(
            [r for r in per_sample if r["truth"] == 4], "c4"
        ),
        "c5_unlicensed_kumra_bad": _compare_groups(
            [r for r in per_sample if r["truth"] == 5], "c5"
        ),
        "early_wave": _compare_groups(
            [r for r in per_sample if r["wave"] == "early"], "early_wave"
        ),
        "late_wave": _compare_groups([r for r in per_sample if r["wave"] == "late"], "late_wave"),
        "all_8_wrong_vs_rest": {
            "n_all8_wrong": sum(1 for r in per_sample if r["n_models_wrong"] == 8),
            "median_fg_px_224_all8_wrong": round(
                float(
                    np.median(
                        [r["m224"]["eff_fg_pixels"] for r in per_sample if r["n_models_wrong"] == 8]
                    )
                ),
                1,
            ),
            "median_fg_px_224_rest": round(
                float(
                    np.median(
                        [r["m224"]["eff_fg_pixels"] for r in per_sample if r["n_models_wrong"] < 8]
                    )
                ),
                1,
            ),
            "median_hp_ret_224_all8_wrong": round(
                float(
                    np.median(
                        [
                            r["m224"]["hp_energy_retention"]
                            for r in per_sample
                            if r["n_models_wrong"] == 8
                        ]
                    )
                ),
                4,
            ),
            "median_hp_ret_224_rest": round(
                float(
                    np.median(
                        [
                            r["m224"]["hp_energy_retention"]
                            for r in per_sample
                            if r["n_models_wrong"] < 8
                        ]
                    )
                ),
                4,
            ),
        },
    }
    return summary, per_sample


def _probe_384_compatibility() -> dict[str, object]:
    """Live synthetic GPU probe of all 8 architectures at 384x384 (pinned weights, ZERO training)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prec = "bf16" if dev == "cuda" else "fp32"
    gpu_total_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if dev == "cuda"
        else None
    )

    # Scan src/ for any hardcoded 224 references
    hardcoded_224 = []
    for pyf in sorted((ROOT / "src").rglob("*.py")):
        rel = str(pyf.relative_to(ROOT))
        for lineno, line in enumerate(pyf.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\b224\b", line):
                hardcoded_224.append({"file": rel, "line": lineno, "text": line.strip()[:120]})

    results = {}
    for spec in MODEL_SPECS:
        enc_spec = ALL_ENCODERS[spec.encoder_key]
        entry: dict[str, object] = {
            "order": spec.order,
            "key": spec.key,
            "encoder_key": spec.encoder_key,
            "timm_weights": enc_spec.weights,
            "in_registry_sizes_384": 384 in enc_spec.sizes,
            "dilation_px_384": scale_dilation_px(384, 4),
            "direct_384_ok": False,
            "error": None,
            "special_handling_notes": [],
        }

        # First measure 224 baseline throughput & VRAM at batch=4 (2 warmup + 3 timed)
        try:
            cfg224 = build_model_config(
                ROOT, spec, batch=4, size=224, device=dev, precision=prec, pretrained=True
            )
            m224 = (
                RgbModel(cfg224, spec, allow_weights=True, restore=False, root=ROOT).to(dev).train()
            )
            x224 = torch.randn(4, 3, 224, 224, device=dev)
            c224 = torch.ones(4, 1, 224, 224, device=dev)
            sup224 = torch.zeros(4, 1, 224, 224, device=dev)
            sup224[:, :, 40:184, 40:184] = 1.0
            mv = torch.ones(4, dtype=torch.bool, device=dev)
            tgt = {a: torch.tensor([0, 1, 0, 1], device=dev) for a in ATTRS}

            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for it_i in range(3):
                m224.zero_grad(set_to_none=True)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    o2, a2 = m224(
                        x224, c224, return_aux=True, use_math_sdpa=spec.needs_math_sdpa_for_cam
                    )
                cam2, _, _ = gradcam_bg_penalty_per_sample(
                    o2,
                    a2["feats"],
                    tgt,
                    c224,
                    sup224,
                    mv,
                    ATTRS,
                    cam_layout=a2["cam_layout"],
                    create_graph=True,
                    use_math_sdpa=spec.needs_math_sdpa_for_cam,
                )
                l2 = (
                    sum(torch.nn.functional.cross_entropy(o2[a].float(), tgt[a]) for a in ATTRS)
                    / 3.0
                    + 0.025 * cam2.mean()
                )
                l2.backward()
                if it_i == 0 and dev == "cuda":
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
            if dev == "cuda":
                torch.cuda.synchronize()
            ms_224 = (time.perf_counter() - t0) * 1000.0 / 2.0
            vram_224 = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
            entry["vram_224_b4_gib"] = round(vram_224, 2)
            entry["ms_per_microbatch_224_b4"] = round(ms_224, 1)
            del m224, x224, c224, sup224, o2, a2, cam2, l2
            if dev == "cuda":
                torch.cuda.empty_cache()
        except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
            entry["ms_per_microbatch_224_b4"] = None
            entry["vram_224_b4_gib"] = None
            entry["special_handling_notes"].append(f"224 probe error: {exc}")

        # Now probe 384x384 directly through existing RgbModel(size=384) with pinned weights!
        try:
            cfg384 = build_model_config(
                ROOT, spec, batch=4, size=384, device=dev, precision=prec, pretrained=True
            )
            m384 = (
                RgbModel(cfg384, spec, allow_weights=True, restore=False, root=ROOT).to(dev).train()
            )
            x384 = torch.randn(4, 3, 384, 384, device=dev)
            c384 = torch.ones(4, 1, 384, 384, device=dev)
            sup384 = torch.zeros(4, 1, 384, 384, device=dev)
            sup384[:, :, 64:320, 64:320] = 1.0
            mv = torch.ones(4, dtype=torch.bool, device=dev)
            tgt = {a: torch.tensor([0, 1, 0, 1], device=dev) for a in ATTRS}

            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            cam_grid = None
            mask_hw = None
            stage_shapes = None
            for it_i in range(3):
                m384.zero_grad(set_to_none=True)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    o3, a3 = m384(
                        x384, c384, return_aux=True, use_math_sdpa=spec.needs_math_sdpa_for_cam
                    )
                cam3, _elig3, tel3 = gradcam_bg_penalty_per_sample(
                    o3,
                    a3["feats"],
                    tgt,
                    c384,
                    sup384,
                    mv,
                    ATTRS,
                    cam_layout=a3["cam_layout"],
                    create_graph=True,
                    use_math_sdpa=spec.needs_math_sdpa_for_cam,
                )
                l3 = (
                    sum(torch.nn.functional.cross_entropy(o3[a].float(), tgt[a]) for a in ATTRS)
                    / 3.0
                    + 0.025 * cam3.mean()
                )
                l3.backward()
                cam_grid = tel3["grid_hw"]
                if a3.get("mask_logits") is not None:
                    mask_hw = list(a3["mask_logits"].shape[-2:])
                if it_i == 0 and dev == "cuda":
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
            if dev == "cuda":
                torch.cuda.synchronize()
            ms_384 = (time.perf_counter() - t0) * 1000.0 / 2.0
            vram_384 = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0

            # Also check CAM-only nonzero finite gradients at 384!
            m384.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                oc, ac = m384(
                    x384[:2], c384[:2], return_aux=True, use_math_sdpa=spec.needs_math_sdpa_for_cam
                )
            if spec.head_type == "revised_seedra":
                with torch.no_grad():
                    _, stgs = m384.encoder.forward_intermediates(x384[:1])
                    stage_shapes = [list(s.shape[1:]) for s in stgs]
            cam_c, _elig_c, _ = gradcam_bg_penalty_per_sample(
                oc,
                ac["feats"],
                {a: tgt[a][:2] for a in ATTRS},
                c384[:2],
                sup384[:2],
                mv[:2],
                ATTRS,
                cam_layout=ac["cam_layout"],
                create_graph=True,
                use_math_sdpa=spec.needs_math_sdpa_for_cam,
            )
            cam_c.sum().backward()
            nz_c = sum(
                1 for p in m384.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
            )
            fin_c = all(
                torch.isfinite(p.grad).all().item() for p in m384.parameters() if p.grad is not None
            )

            entry.update(
                {
                    "direct_384_ok": True,
                    "cam_layout_384": m384.cam_layout,
                    "cam_grid_384": cam_grid,
                    "mask_hw_384": mask_hw,
                    "stage_shapes_384": stage_shapes,
                    "cam_only_nz_params_384": nz_c,
                    "cam_only_finite_384": fin_c,
                    "vram_384_b4_gib": round(vram_384, 2),
                    "vram_headroom_384_gib": round(gpu_total_gib - vram_384, 2)
                    if gpu_total_gib
                    else None,
                    "ms_per_microbatch_384_b4": round(ms_384, 1),
                    "slowdown_factor_384_vs_224": (
                        round(ms_384 / entry["ms_per_microbatch_224_b4"], 2)
                        if entry.get("ms_per_microbatch_224_b4")
                        else None
                    ),
                }
            )
            # Check architectural caveats even when forward succeeds (e.g. pos-embed interpolation, window padding)
            if spec.key == "deit_small_patch16_224":
                entry["special_handling_notes"].append(
                    "Interpolates 14x14 pretrained learned pos_embed to 24x24 (576 patches) at init; works cleanly with existing pin."
                )
            elif spec.key == "swin_tiny_patch4_window7_224":
                entry["special_handling_notes"].append(
                    "Window size 7 does not divide 384/4=96, 48, 24, or 12; timm pads windows dynamically and retains 7x7 relative position bias tables."
                )
            elif spec.key == "maxvit_tiny_tf_224":
                entry["special_handling_notes"].append(
                    "MaxViT-Tiny TF 224 uses 7x7 block/grid partitions; verify whether 384 triggers partition mismatch or padding."
                )
            del m384, x384, c384, sup384, o3, a3, cam3, l3, oc, ac, cam_c
            if dev == "cuda":
                torch.cuda.empty_cache()
        except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
            entry["direct_384_ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
            # Check if timm has a native 384 variant for this architecture!
            if spec.key == "maxvit_tiny_tf_224":
                cands = [m for m in timm.list_models("*maxvit_tiny*") if "384" in m]
                entry["special_handling_notes"].append(
                    f"Direct 384 fails with pinned 224 checkpoint ({type(exc).__name__}: {exc}). "
                    f"Timm 384 variants available: {cands}; would require either new 384 pin (maxvit_tiny_tf_384.in1k) or resolution-compatible img_size=384 model."
                )
            elif spec.key == "swin_tiny_patch4_window7_224":
                cands = [
                    m for m in timm.list_models("*swin*tiny*") if "384" in m or "window12" in m
                ]
                entry["special_handling_notes"].append(
                    f"Direct 384 failed ({type(exc).__name__}: {exc}). Timm candidates: {cands}."
                )
            if dev == "cuda":
                torch.cuda.empty_cache()
        results[spec.key] = entry

    return {
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "gpu_total_vram_gib": gpu_total_gib,
        "timm_version": timm.__version__,
        "hardcoded_224_in_src": hardcoded_224,
        "models": results,
    }


def _make_montage(
    title: str,
    sample_specs: list[tuple[dict[str, object], str]],
    row_by_id: dict[str, dict[str, object]],
    index: dict[str, object],
    out_path: Path,
) -> None:
    """Build crisp 4-column RGB comparison montage: Native Crop | 224x224 Input | 384x384 Input | SAM Mask Overlay."""
    n = len(sample_specs)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.15 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = [
        "Native Crop (RGB)",
        "Actual 224×224 Input (Nearest View)",
        "Proposed 384×384 Input (Nearest View)",
        "Cached Foreground Support Overlay",
    ]
    for c_i, ct in enumerate(col_titles):
        axes[0, c_i].set_title(ct, fontsize=10, fontweight="bold", pad=8)

    for r_i, (rec, subtitle) in enumerate(sample_specs):
        sid = rec["sample_id"]
        img_c, fg_c, _ = read_native_view_and_fg(
            ROOT, "native_union_v1", row_by_id[sid], index, "cropped"
        )
        rgb_nat = np.asarray(img_c, dtype=np.uint8)
        rgb_224, _ = deterministic_letterbox_rgb(img_c, 224, "bicubic")
        rgb_384, _ = deterministic_letterbox_rgb(img_c, 384, "bicubic")
        _, sup_384, _ = project_aligned_planes(img_c, fg_c, 384, "bicubic", angle_deg=0.0)

        # Build clean boundary + translucent tint overlay on 384 view
        overlay = rgb_384.copy().astype(np.float32)
        fg_b = sup_384 > 0.5
        overlay[~fg_b] = overlay[~fg_b] * 0.45 + 128.0 * 0.55
        contours, _ = cv2.findContours(
            fg_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
        cv2.drawContours(overlay_u8, contours, -1, (0, 255, 80), 2)

        panels = [rgb_nat, rgb_224, rgb_384, overlay_u8]
        interps = ["bilinear", "nearest", "nearest", "bilinear"]
        for c_i in range(4):
            ax = axes[r_i, c_i]
            ax.imshow(panels[c_i], interpolation=interps[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#444444")
                sp.set_linewidth(0.8)
        axes[r_i, 0].set_ylabel(
            subtitle, fontsize=8.2, rotation=0, labelpad=6, ha="right", va="center"
        )

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.14, 0.0, 1.0, 0.985])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _generate_grayscale_figures(
    sec1: dict[str, object],
    sec2: dict[str, object],
    sec3: dict[str, object],
    sec4: dict[str, object],
    sec5: dict[str, object],
    sec6: dict[str, object],
    res_summary: dict[str, object],
    res_samples: list[dict[str, object]],
    val_inv: list[dict[str, object]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    short_names = {
        "seedra": "SEEDRA",
        "convnext_tiny": "ConvNeXt-T",
        "maxvit_tiny_tf_224": "MaxViT-T",
        "densenet201": "DenseNet-201",
        "swin_tiny_patch4_window7_224": "Swin-T",
        "deit_small_patch16_224": "DeiT-S",
        "tf_efficientnetv2_s": "EffNetV2-S",
        "resnet50": "ResNet-50",
    }
    ordered = sorted(MODEL_KEYS, key=lambda k: -sec3["models"][k]["accuracy"])

    # --- FIG 1: Leaderboard & 10k Paired Whole-Group Bootstrap Deltas ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    y_pos = np.arange(len(ordered))
    accs = [sec3["models"][k]["accuracy"] * 100 for k in ordered]
    f1s = [sec3["models"][k]["macro_f1"] * 100 for k in ordered]
    h = 0.36
    bars1 = ax1.barh(y_pos - h / 2, accs, height=h, color="#222222", label="Joint Accuracy (%)")
    ax1.barh(
        y_pos + h / 2,
        f1s,
        height=h,
        color="#999999",
        edgecolor="#222222",
        hatch="///",
        label="Macro-F1 (%)",
    )
    ax1.axvline(90.0, color="#000000", linestyle=":", linewidth=1.2, label="90% Target")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_names[k] for k in ordered])
    ax1.invert_yaxis()
    ax1.set_xlim(70, 94)
    ax1.set_xlabel("Validation Score (%)  [n=757, 32 burst groups]")
    ax1.set_title("A. Validation Leaderboard (Campaign 2)")
    for b, val in zip(bars1, accs, strict=True):
        ax1.text(
            val + 0.3, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.5
        )
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Paired Acc Delta (SEEDRA - Baseline) with 10k Stratified CI
    bkeys = [k for k in ordered if k != "seedra"]
    yp2 = np.arange(len(bkeys))
    deltas = [sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["obs_acc_delta"] * 100 for k in bkeys]
    lo = [
        sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["class_stratified_whole_group"]["acc_ci95"][0]
        * 100
        for k in bkeys
    ]
    hi = [
        sec4[f"seedra_minus_{k}"]["bootstrap_10k"]["class_stratified_whole_group"]["acc_ci95"][1]
        * 100
        for k in bkeys
    ]
    xerr = [np.array(deltas) - np.array(lo), np.array(hi) - np.array(deltas)]
    ax2.axvline(0.0, color="#000000", linestyle="-", linewidth=1.0)
    ax2.errorbar(
        deltas,
        yp2,
        xerr=xerr,
        fmt="o",
        color="#111111",
        ecolor="#555555",
        elinewidth=1.4,
        capsize=3.5,
        markersize=5.5,
    )
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([f"vs {short_names[k]}" for k in bkeys])
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired Accuracy Δ = SEEDRA − Baseline (pp, 95% 10k Stratified Group CI)")
    ax2.set_title("B. Paired Group-Bootstrap Advantage")
    for idx_b, (d_v, hi_v) in enumerate(zip(deltas, hi, strict=True)):
        ax2.text(hi_v + 0.4, idx_b, f"+{d_v:.2f} pp", va="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig1_leaderboard_and_paired_ci.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # --- FIG 2: Training Dynamics (4-panel grayscale) ---
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=200)
    styles = {
        "seedra": ("#000000", "-", "o", 2.0),
        "convnext_tiny": ("#555555", "--", "s", 1.5),
        "maxvit_tiny_tf_224": ("#888888", ":", "^", 1.5),
        "densenet201": ("#333333", "-.", "d", 1.3),
    }
    for mk, (col, ls, mkr, lw) in styles.items():
        eps = [e["epoch"] for e in sec5[mk]["epochs"]]
        vf1 = [e["val_f1"] for e in sec5[mk]["epochs"]]
        vnll = [e["val_nll"] for e in sec5[mk]["epochs"]]
        gap = [e["acc_gap"] * 100 for e in sec5[mk]["epochs"]]
        bep = sec5[mk]["best_epoch"]
        axs[0, 0].plot(
            eps,
            vf1,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{short_names[mk]} (best ep {bep})",
        )
        axs[0, 0].scatter([bep], [vf1[bep - 1]], color=col, marker=mkr, s=42, zorder=5)
        axs[0, 1].plot(eps, vnll, color=col, linestyle=ls, linewidth=lw, label=short_names[mk])
        axs[0, 1].scatter([bep], [vnll[bep - 1]], color=col, marker=mkr, s=42, zorder=5)
        axs[1, 0].plot(eps, gap, color=col, linestyle=ls, linewidth=lw, label=short_names[mk])

    axs[0, 0].set_title("A. Validation Macro-F1 Trajectory")
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Val Macro-F1")
    axs[0, 0].legend(fontsize=7.5)

    axs[0, 1].set_title("B. Validation NLL Trajectory (Overfitting Onset)")
    axs[0, 1].set_xlabel("Epoch")
    axs[0, 1].set_ylabel("Val NLL")
    axs[0, 1].legend(fontsize=7.5)

    axs[1, 0].set_title("C. Generalization Gap (Train Acc − Val Acc)")
    axs[1, 0].set_xlabel("Epoch")
    axs[1, 0].set_ylabel("Accuracy Gap (pp)")
    axs[1, 0].legend(fontsize=7.5)

    # Panel D: SEEDRA Loss Component Ratios & Gates
    s_eps = [e["epoch"] for e in sec5["seedra"]["epochs"]]
    s_cls = [e["train_cls_loss"] for e in sec5["seedra"]["epochs"]]
    s_msk = [e["train_mask_loss"] for e in sec5["seedra"]["epochs"]]
    s_cam = [e["train_cam_loss"] for e in sec5["seedra"]["epochs"]]
    axs[1, 1].semilogy(
        s_eps, s_cls, color="#000000", linestyle="-", linewidth=1.8, label="Train Cls Loss"
    )
    axs[1, 1].semilogy(
        s_eps, s_msk, color="#555555", linestyle="--", linewidth=1.8, label="0.1 × Mask Loss"
    )
    axs[1, 1].semilogy(
        s_eps, s_cam, color="#999999", linestyle=":", linewidth=1.8, label="CAM Loss"
    )
    axs[1, 1].axvline(6, color="#000000", linestyle="-.", linewidth=1.0, label="Best Ep 6")
    axs[1, 1].set_title("D. SEEDRA Training Loss Components (Log Scale)")
    axs[1, 1].set_xlabel("Epoch")
    axs[1, 1].set_ylabel("Mean Loss Contribution (log)")
    axs[1, 1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig2_training_dynamics.png", dpi=200, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    # --- FIG 3: Calibration, Reliability, Risk-Coverage & Wave NLL ---
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    # A. Reliability diagram (top 4 models)
    axs[0].plot([0, 1], [0, 1], color="#aaaaaa", linestyle="--", linewidth=1.0, label="Perfect")
    for mk, (col, ls, mkr, lw) in styles.items():
        bins = [b for b in sec3["models"][mk]["calibration"]["bins"] if b["count"] > 0]
        confs = [b["confidence"] for b in bins]
        baccs = [b["accuracy"] for b in bins]
        ece = sec3["models"][mk]["calibration"]["ece"]
        axs[0].plot(
            confs,
            baccs,
            color=col,
            linestyle=ls,
            marker=mkr,
            markersize=4,
            linewidth=lw,
            label=f"{short_names[mk]} (ECE={ece:.3f})",
        )
    axs[0].set_title("A. Reliability Diagram (10-Bin)")
    axs[0].set_xlabel("Mean Confidence")
    axs[0].set_ylabel("Observed Accuracy")
    axs[0].legend(fontsize=7.2, loc="upper left")

    # B. Risk-Coverage (selective accuracy)
    cov_keys = ["50pct", "70pct", "80pct", "85pct", "90pct", "95pct", "100pct"]
    cov_x = [50, 70, 80, 85, 90, 95, 100]
    for mk, (col, ls, mkr, lw) in styles.items():
        risks = [sec3["models"][mk]["risk_coverage"][ck]["risk"] * 100 for ck in cov_keys]
        aurc = sec3["models"][mk]["calibration"]["aurc"]
        axs[1].plot(
            cov_x,
            risks,
            color=col,
            linestyle=ls,
            marker=mkr,
            markersize=4,
            linewidth=lw,
            label=f"{short_names[mk]} (AURC={aurc:.4f})",
        )
    axs[1].set_title("B. Selective Risk vs. Coverage")
    axs[1].set_xlabel("Coverage (%)")
    axs[1].set_ylabel("Error Rate / Risk (%)")
    axs[1].legend(fontsize=7.2, loc="upper left")

    # C. NLL Decomposition: Early vs Late Wave
    xp = np.arange(len(ordered))
    early_nll = [sec3["models"][k]["early_wave"]["calibration"]["nll"] for k in ordered]
    late_nll = [sec3["models"][k]["late_wave"]["calibration"]["nll"] for k in ordered]
    w = 0.38
    axs[2].bar(xp - w / 2, early_nll, width=w, color="#333333", label="Early Wave (n=536)")
    axs[2].bar(
        xp + w / 2,
        late_nll,
        width=w,
        color="#bbbbbb",
        edgecolor="#222222",
        hatch="///",
        label="Late Wave (n=221)",
    )
    axs[2].set_xticks(xp)
    axs[2].set_xticklabels([short_names[k] for k in ordered], rotation=35, ha="right", fontsize=7.5)
    axs[2].set_ylabel("NLL (nats)")
    axs[2].set_title("C. NLL by Acquisition Wave")
    axs[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig3_calibration_and_risk_coverage.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # --- FIG 4: Acquisition Shift & Robustness (BG-Swap + Photometry) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=200)
    early_acc = [sec3["models"][k]["early_wave"]["accuracy"] * 100 for k in ordered]
    late_acc = [sec3["models"][k]["late_wave"]["accuracy"] * 100 for k in ordered]
    ax1.bar(xp - w / 2, early_acc, width=w, color="#222222", label="Early Wave (n=536)")
    ax1.bar(
        xp + w / 2,
        late_acc,
        width=w,
        color="#aaaaaa",
        edgecolor="#222222",
        hatch="///",
        label="Late Wave (n=221)",
    )
    ax1.set_xticks(xp)
    ax1.set_xticklabels([short_names[k] for k in ordered], rotation=35, ha="right", fontsize=7.8)
    ax1.set_ylim(45, 100)
    ax1.set_ylabel("Joint Accuracy (%)")
    ax1.set_title("A. Early vs. Late Acquisition Wave Accuracy")
    ax1.legend(fontsize=8)

    # Panel B: Stress accuracies (Clean, 3-Swap, EV+0.70, Grayscale)
    clean_a = [
        sec6["photometric_diagnostics"][k]["conditions"]["identity"]["accuracy"] * 100
        for k in ordered
    ]
    swap_a = [
        sec6["bg_swap_diagnostics"][k]["behavioral"]["swap_mean_accuracy"] * 100 for k in ordered
    ]
    ev_a = [
        sec6["photometric_diagnostics"][k]["conditions"]["ev_p070"]["accuracy"] * 100
        for k in ordered
    ]
    gray_a = [
        sec6["photometric_diagnostics"][k]["conditions"]["grayscale"]["accuracy"] * 100
        for k in ordered
    ]
    ax2.plot(xp, clean_a, color="#000000", marker="o", linewidth=1.8, label="Clean Cropped")
    ax2.plot(
        xp, swap_a, color="#444444", linestyle="--", marker="s", linewidth=1.5, label="3-BG Swap"
    )
    ax2.plot(xp, ev_a, color="#777777", linestyle="-.", marker="^", linewidth=1.5, label="EV +0.70")
    ax2.plot(
        xp,
        gray_a,
        color="#000000",
        linestyle=":",
        marker="x",
        markersize=7,
        linewidth=1.8,
        label="Grayscale",
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels([short_names[k] for k in ordered], rotation=35, ha="right", fontsize=7.8)
    ax2.set_ylim(55, 93)
    ax2.set_ylabel("Perturbed Joint Accuracy (%)")
    ax2.set_title("B. Background & Photometric Stress Robustness")
    ax2.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig4_acquisition_and_robustness.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # --- FIG 5: SEEDRA Mechanistic Dissection (Pathways, Photo Gates, Mask Confidence) ---
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    by_c = sec2["pathway_ablation_on_val_best_ep6"]["by_class"]
    xc = np.arange(8)
    rec_base = [100.0 * r["base_correct"] / r["support"] for r in by_c]
    rec_np = [100.0 * r["nophoto_correct"] / r["support"] for r in by_c]
    rec_full = [100.0 * r["final_correct"] / r["support"] for r in by_c]
    w3 = 0.27
    axs[0].bar(xc - w3, rec_base, width=w3, color="#cccccc", edgecolor="#222222", label="Base Only")
    axs[0].bar(xc, rec_np, width=w3, color="#777777", edgecolor="#222222", label="Final (Photo=0)")
    axs[0].bar(xc + w3, rec_full, width=w3, color="#111111", label="Final Full")
    axs[0].set_xticks(xc)
    axs[0].set_xticklabels([f"c{c}" for c in range(8)])
    axs[0].set_ylim(0, 108)
    axs[0].set_ylabel("Recall (%)")
    axs[0].set_title("A. SEEDRA Pathway Ablation (best.pt)")
    axs[0].legend(fontsize=7.2, loc="lower right")

    # Panel B: Photometric Reliability Gate by Class & Attribute
    from seedra.training.campaign import campaign2_reference_bases

    _, c2_results = campaign2_reference_bases(ROOT)
    vm_s = json.loads((c2_results / "seedra/val_metrics.json").read_text())
    pg_c = vm_s["seedra_gate_summary"]["photo_gates_by_class"]
    g_lic = [pg_c[f"c{c}"]["mean"]["license_status"] for c in range(8)]
    g_crp = [pg_c[f"c{c}"]["mean"]["crop_type"] for c in range(8)]
    g_qua = [pg_c[f"c{c}"]["mean"]["quality"] for c in range(8)]
    axs[1].plot(
        xc, g_lic, color="#111111", marker="o", linestyle="-", linewidth=1.6, label="license_status"
    )
    axs[1].plot(
        xc,
        g_crp,
        color="#666666",
        marker="^",
        linestyle="--",
        linewidth=1.6,
        label="crop_type (saturated)",
    )
    axs[1].plot(
        xc, g_qua, color="#333333", marker="s", linestyle="-.", linewidth=1.6, label="quality"
    )
    axs[1].set_xticks(xc)
    axs[1].set_xticklabels([f"c{c}" for c in range(8)])
    axs[1].set_ylim(0, 1.05)
    axs[1].set_ylabel("Mean Photometric Reliability Gate r_a")
    axs[1].set_title("B. Learned Photo Gate by Class")
    axs[1].legend(fontsize=7.2, loc="lower left")

    # Panel C: Mask IoU vs SEEDRA Correctness
    iou_ok = [r["mask_iou"] for r in val_inv if r["seedra_correct"]]
    iou_err = [r["mask_iou"] for r in val_inv if not r["seedra_correct"]]
    bp = axs[2].boxplot(
        [iou_ok, iou_err],
        tick_labels=[f"Correct\n(n={len(iou_ok)})", f"Error\n(n={len(iou_err)})"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, fc in zip(bp["boxes"], ["#cccccc", "#666666"], strict=True):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#111111")
    for med in bp["medians"]:
        med.set_color("#000000")
        med.set_linewidth(1.8)
    axs[2].set_ylim(0.82, 1.005)
    axs[2].set_ylabel("Predicted vs. SAM Mask IoU")
    axs[2].set_title("C. Mask IoU: Correct vs. Errors")
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig5_seedra_mechanistic_gates.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # --- FIG 6: Resolution 224 vs 384 Forensics ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), dpi=200)
    hp224_ok = [r["m224"]["hp_energy_retention"] for r in res_samples if r["seedra_correct"]]
    hp224_err = [r["m224"]["hp_energy_retention"] for r in res_samples if not r["seedra_correct"]]
    hp384_ok = [r["m384"]["hp_energy_retention"] for r in res_samples if r["seedra_correct"]]
    hp384_err = [r["m384"]["hp_energy_retention"] for r in res_samples if not r["seedra_correct"]]
    bp1 = ax1.boxplot(
        [hp224_ok, hp224_err, hp384_ok, hp384_err],
        tick_labels=["224\nCorrect", "224\nError", "384\nCorrect", "384\nError"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, fc in zip(bp1["boxes"], ["#dddddd", "#777777", "#bbbbbb", "#333333"], strict=True):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#111111")
    for med in bp1["medians"]:
        med.set_color("#000000")
        med.set_linewidth(1.8)
    ax1.set_ylabel("High-Pass Surface Texture Retention (Ratio vs Native)")
    ax1.set_title("A. Surface Detail Retention at 224 vs. 384")

    fg224_ok = [r["m224"]["eff_fg_pixels"] for r in res_samples if r["seedra_correct"]]
    fg224_err = [r["m224"]["eff_fg_pixels"] for r in res_samples if not r["seedra_correct"]]
    fg384_ok = [r["m384"]["eff_fg_pixels"] for r in res_samples if r["seedra_correct"]]
    fg384_err = [r["m384"]["eff_fg_pixels"] for r in res_samples if not r["seedra_correct"]]
    bp2 = ax2.boxplot(
        [fg224_ok, fg224_err, fg384_ok, fg384_err],
        tick_labels=["224\nCorrect", "224\nError", "384\nCorrect", "384\nError"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, fc in zip(bp2["boxes"], ["#dddddd", "#777777", "#bbbbbb", "#333333"], strict=True):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#111111")
    for med in bp2["medians"]:
        med.set_color("#000000")
        med.set_linewidth(1.8)
    ax2.set_ylabel("Effective Foreground Pixels")
    ax2.set_title("B. Effective Seed Pixel Area at 224 vs. 384")
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "fig6_resolution_224_vs_384_analysis.png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> int:
    rows, mapping, _, _, index, _, _, _ = load_split_burst(ROOT)
    val_ids = {s for s, p in mapping.items() if p == "val"}
    row_by_id = {str(r["sample_id"]): r for r in rows if str(r["sample_id"]) in val_ids}

    sec1 = json.loads((DATA_DIR / "section1_reconstruction.json").read_text())
    sec2 = json.loads((DATA_DIR / "section2_seedra_mechanistic.json").read_text())
    sec3 = json.loads((DATA_DIR / "section3_classification_metrics.json").read_text())
    sec4 = json.loads((DATA_DIR / "section4_paired_comparisons_10k.json").read_text())
    sec5 = json.loads((DATA_DIR / "section5_training_dynamics.json").read_text())
    sec6 = json.loads((DATA_DIR / "section6_acquisition_robustness.json").read_text())
    val_inv = json.loads((DATA_DIR / "validation_inventory_all_757.json").read_text())

    print(
        "1/4 Measuring 224 vs 384 surface detail retention on 757 validation crops...", flush=True
    )
    res_summary, res_samples = _audit_resolution_val(rows, index, val_inv)
    _write_json(DATA_DIR / "section7_resolution_detail_audit.json", res_summary)

    print(
        "2/4 Probing 384x384 compatibility, CAM grids, VRAM, and speed across all 8 models...",
        flush=True,
    )
    compat_384 = _probe_384_compatibility()
    _write_json(DATA_DIR / "section7_384_compatibility.json", compat_384)

    print("3/4 Rendering validation-only colour comparison montages...", flush=True)
    # Montage 1: Representative SEEDRA errors (2 all-8-wrong late c2, 2 SEEDRA-wrong c5 bad->good, 1 c4 late, 1 c1)
    m1_picks = []
    for cond, cap in [
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 2 and r["n_models_wrong"] == 8, 2),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 5 and r["n_models_wrong"] >= 6, 2),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 4, 1),
        (lambda r: (not r["seedra_correct"]) and r["truth"] == 1, 1),
    ]:
        cands = sorted([r for r in val_inv if cond(r)], key=lambda r: -r["seedra_p_pred"])
        for r in cands[:cap]:
            m1_picks.append(
                (
                    r,
                    (
                        f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} ({r['truth_label']})\n"
                        f"SEEDRA=c{r['seedra_pred']} (p={r['seedra_p_pred']:.2f})\n"
                        f"wave={r['wave']} | wrong={r['n_models_wrong']}/8\n"
                        f"crop={r['crop_width']}×{r['crop_height']} | IoU={r['mask_iou']:.2f}"
                    ),
                )
            )
    _make_montage(
        "Validation Resolution Comparison — Representative SEEDRA Classification Errors (Native vs. 224 vs. 384)",
        m1_picks,
        row_by_id,
        index,
        MONTAGE_DIR / "montage_seedra_errors.png",
    )

    # Montage 2: SEEDRA correct vs ConvNeXt-Tiny incorrect (c4, c2, c5)
    m2_picks = []
    for cls_id, cap in [(4, 2), (2, 2), (5, 2)]:
        cands = sorted(
            [
                r
                for r in val_inv
                if r["seedra_correct"]
                and r["pred_convnext_tiny"] != r["truth"]
                and r["truth"] == cls_id
            ],
            key=lambda r: -r["seedra_p_true"],
        )
        for r in cands[:cap]:
            m2_picks.append(
                (
                    r,
                    (
                        f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} ({r['truth_label']})\n"
                        f"SEEDRA=c{r['seedra_pred']} ✓ (p={r['seedra_p_true']:.2f})\n"
                        f"ConvNeXt-T=c{r['pred_convnext_tiny']} ✗\n"
                        f"wave={r['wave']} | crop={r['crop_width']}×{r['crop_height']}"
                    ),
                )
            )
    _make_montage(
        "Validation Resolution Comparison — SEEDRA Wins Over Matched ConvNeXt-Tiny (c4, c2, c5)",
        m2_picks,
        row_by_id,
        index,
        MONTAGE_DIR / "montage_seedra_wins_vs_convnext.png",
    )

    # Montage 3: MaxViT-Tiny correct on late c2 where SEEDRA failed
    m3_cands = sorted(
        [
            r
            for r in val_inv
            if (not r["seedra_correct"])
            and r["pred_maxvit_tiny_tf_224"] == r["truth"]
            and r["truth"] == 2
            and r["wave"] == "late"
        ],
        key=lambda r: -r["seedra_p_pred"],
    )[:4]
    m3_picks = [
        (
            r,
            (
                f"id={r['sample_id'][:8]}\ntrue=c{r['truth']} (lic/usta/good)\n"
                f"SEEDRA=c{r['seedra_pred']} ✗ (p={r['seedra_p_pred']:.2f})\n"
                f"MaxViT-T=c{r['pred_maxvit_tiny_tf_224']} ✓\n"
                f"wave={r['wave']} | crop={r['crop_width']}×{r['crop_height']}"
            ),
        )
        for r in m3_cands
    ]
    _make_montage(
        "Validation Resolution Comparison — Late-Wave c2 Cases Where MaxViT-Tiny Beat SEEDRA",
        m3_picks,
        row_by_id,
        index,
        MONTAGE_DIR / "montage_maxvit_wins_late_c2.png",
    )

    print("4/4 Generating grayscale publication figures...", flush=True)
    _generate_grayscale_figures(
        sec1, sec2, sec3, sec4, sec5, sec6, res_summary, res_samples, val_inv
    )

    print("=== RESOLUTION AUDIT & 384 COMPATIBILITY SUMMARY ===")
    print(
        "Overall 224 vs 384 detail retention:",
        json.dumps(res_summary["overall"]["metrics"], indent=2),
    )
    print("384 compatibility across 8 models:")
    for mk in MODEL_KEYS:
        m = compat_384["models"][mk]
        print(
            f"  {mk:30s} ok={m['direct_384_ok']} grid={m.get('cam_grid_384')} "
            f"vram={m.get('vram_384_b4_gib')}G (vs {m.get('vram_224_b4_gib')}G) "
            f"slowdown={m.get('slowdown_factor_384_vs_224')}x err={m.get('error')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
