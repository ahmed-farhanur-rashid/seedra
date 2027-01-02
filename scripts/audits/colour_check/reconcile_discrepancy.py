#!/usr/bin/env python3
"""Section 2: Reconcile per-image prediction & probability discrepancies across all 9 frozen runs.

Strictly read-only with respect to models/, results/, data/.
Writes artifacts strictly under outputs/audits/colour_check/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torchvision.transforms.functional import normalize

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs/audits/colour_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from seedra.config import Config
from seedra.data.augment import (
    PHOTOMETRIC_CONDITIONS,
    AugmentPolicy,
    apply_full_rgb_photometric,
    apply_protected_bg_swap,
    build_behavioral_swap_bank,
    build_donor_bank,
    build_tiled_bg_only_image,
    deterministic_letterbox_rgb,
    dilate_binary_mask,
    make_rgb_loader,
    project_aligned_planes,
    read_native_view_and_fg,
    scale_dilation_px,
)
from seedra.data.native import NEUTRAL
from seedra.data.offline import record_dir
from seedra.data.split_burst import SPLIT_FINGERPRINT, load_split_burst
from seedra.models.classifier import probabilities
from seedra.models.pins import ALL_ENCODERS
from seedra.models.revised_seedra import RgbModel, get_model_spec
from seedra.schema import ATTRS, joint_id
from seedra.training.campaign import DIAGNOSTIC_SEED
from seedra.training.engine import initialize
from seedra.training.verification import VERIFICATION_SLOTS, _slot_bases


def _top2_margin(prob: np.ndarray) -> float:
    s = np.sort(prob)
    return float(s[-1] - s[-2])


def _load_model_for_slot(slot):
    vm_root = ROOT / "models/ablations/verification_224"
    vr_root = ROOT / "results/ablations/verification_224"
    mb, rb = _slot_bases(ROOT, slot, v_models_root=vm_root, v_results_root=vr_root)
    res_dir = rb / slot.arm_key
    best_pt = mb / slot.arm_key / "checkpoints/best.pt"
    spec = get_model_spec(slot.arm_key, include_controls=True)
    meta = json.loads((res_dir / "metadata.json").read_text())
    cfg_d = dict(meta["identity"]["config"])
    cfg_d["training"] = {**cfg_d["training"], "workers": 0, "device": "cuda"}
    cfg = Config.model_validate(cfg_d)
    initialize(cfg)
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    model = RgbModel(cfg, spec, allow_weights=False, restore=True).to("cuda").eval()
    model.load_state_dict(ck["model"], strict=True)
    return model, cfg, spec, res_dir


def main() -> int:
    rows, mapping, groups, _dev_waves, index, _, split_fp, _ = load_split_burst(ROOT)
    assert split_fp == SPLIT_FINGERPRINT
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    forbidden = {s for s, p in mapping.items() if p != "train"}
    row_by_id = {str(r["sample_id"]): r for r in rows}
    val_rows = [row_by_id[s] for s in val_ids]

    # Pre-verify preprocessing tensor equality between make_rgb_loader and diagnostic path!
    spec0 = get_model_spec("convnext_tiny")
    enc0 = ALL_ENCODERS[spec0.encoder_key]
    from seedra.training.campaign import campaign2_reference_bases

    _, c2_results = campaign2_reference_bases(ROOT)
    cfg0 = Config.model_validate(
        json.loads((c2_results / "convnext_tiny/metadata.json").read_text())["identity"]["config"]
    )
    cfg0_d = cfg0.model_dump()
    cfg0_d["training"]["workers"] = 0
    cfg0 = Config.model_validate(cfg0_d)

    # Load existing shared donor bank & swap bank read-only (exact Campaign 2 / Verification bank!)
    size_tag = f"{split_fp[:16]}_{cfg0.data.size}"
    donor_dir = ROOT / f"outputs/matched_baselines/donor_banks/{size_tag}"
    donor_bank = build_donor_bank(
        ROOT, cfg0, train_ids, groups, split_fp, donor_dir, forbidden_ids=forbidden, max_side=224
    )
    swap_path = donor_dir.parent / f"behavioral_swaps_{size_tag}.json"
    swap_bank = build_behavioral_swap_bank(
        swap_path, split_fp, val_ids, groups, donor_bank, n_swaps=3, seed=DIAGNOSTIC_SEED
    )
    swaps_by_sid = swap_bank["swaps"]
    dil = scale_dilation_px(224, 4)

    # Compare tensors from make_rgb_loader vs diagnostic path across all 757 validation images!
    loader0 = make_rgb_loader(
        ROOT,
        cfg0,
        val_rows,
        "val",
        policy=AugmentPolicy(mixed_views=False),
        epoch_index=0,
        index=index,
        allowed_ids=set(val_ids),
    )
    loader_x: dict[str, torch.Tensor] = {}
    loader_c: dict[str, torch.Tensor] = {}
    loader_batches: list[tuple[list[str], torch.Tensor, torch.Tensor]] = []
    for b in loader0:
        sids_b = [str(s) for s in b["sample_id"]]
        loader_batches.append((sids_b, b["image"], b["content"]))
        for i, sid in enumerate(sids_b):
            loader_x[sid] = b["image"][i]
            loader_c[sid] = b["content"][i]

    def _to_x_cpu(arr_u8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.array(arr_u8, copy=True)).permute(2, 0, 1).float() / 255.0
        return normalize(t, enc0.mean, enc0.std)

    # Precompute diagnostic views once (all 9 runs use identical convnext_tiny ImageNet bicubic norm!)
    max_img_diff = 0.0
    max_cnt_diff = 0.0
    diag_items: list[dict[str, object]] = []
    rec_root = record_dir(ROOT, cfg0.data.cache_version)

    for row in val_rows:
        sid = str(row["sample_id"])
        gid = str(groups[sid])
        y_true = joint_id([row[a] for a in ATTRS], ATTRS)
        rec_meta = json.loads((rec_root / f"{sid}.json").read_text())
        has_valid_loc = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
        native_key = "cropped" if has_valid_loc else "uncropped"
        img, fg_u8, _rec = read_native_view_and_fg(
            ROOT, cfg0.data.cache_version, row, index, native_key
        )
        rgb_u8, content_np = deterministic_letterbox_rgb(img, 224, enc0.interpolation)
        _, support_np, _ = project_aligned_planes(
            img, fg_u8, 224, enc0.interpolation, angle_deg=0.0
        )
        x_diag = _to_x_cpu(rgb_u8)
        c_diag = torch.from_numpy(content_np).unsqueeze(0)
        max_img_diff = max(max_img_diff, float((x_diag - loader_x[sid]).abs().max().item()))
        max_cnt_diff = max(max_cnt_diff, float((c_diag - loader_c[sid]).abs().max().item()))

        # First 4 photometric conditions (exact chunk 0 of run_photometric_diagnostic)
        ph_chunk0 = []
        for _, cdict in PHOTOMETRIC_CONDITIONS[:4]:
            pert_u8, _ = apply_full_rgb_photometric(rgb_u8, content_np, support_np, cdict)
            ph_chunk0.append(_to_x_cpu(pert_u8))

        # Exact BG-swap views [neu, bgo, tiled, sw0, sw1, sw2]
        fg_bin = support_np > 0.0
        prot = dilate_binary_mask(fg_bin, dil)
        neu_u8 = np.full_like(rgb_u8, NEUTRAL)
        neu_u8[fg_bin] = rgb_u8[fg_bin]
        bgo_u8 = rgb_u8.copy()
        bgo_u8[prot] = NEUTRAL
        first_sw = swaps_by_sid[sid][0]
        first_donor = next(
            e for e in donor_bank["entries"] if e["sample_id"] == first_sw["donor_id"]
        )
        tiled_u8, _ = build_tiled_bg_only_image(
            rgb_u8,
            content_np,
            support_np,
            dilation_px=dil,
            fallback_donor_tile=donor_bank["tiles"][first_donor["key"]],
        )
        sw_views = [
            apply_protected_bg_swap(
                rgb_u8,
                content_np,
                support_np,
                sid,
                gid,
                donor_bank,
                rng=None,
                dilation_px=dil,
                fixed_swap=sw,
            )[0]
            for sw in swaps_by_sid[sid][:3]
        ]
        bg_views_x = torch.stack(
            [_to_x_cpu(v) for v in [neu_u8, bgo_u8, tiled_u8, *sw_views]], dim=0
        )
        diag_items.append(
            {
                "sample_id": sid,
                "truth": y_true,
                "x_clean": x_diag,
                "c_clean": c_diag,
                "ph_chunk0": torch.stack(ph_chunk0, dim=0),
                "bg_views_x": bg_views_x,
            }
        )

    per_run_results: dict[str, object] = {}
    all_mismatch_records: list[dict[str, object]] = []

    for slot in VERIFICATION_SLOTS:
        model, _cfg, spec, res_dir = _load_model_for_slot(slot)
        assert not model.training
        vm = json.loads((res_dir / "val_metrics.json").read_text())
        saved_bg = json.loads((res_dir / "bg_swap_diagnostic.json").read_text())
        saved_ph = json.loads((res_dir / "photometric_diagnostic.json").read_text())

        val_pred = {str(r["sample_id"]): int(r["prediction"]) for r in vm["records"]}
        val_prob = {
            str(r["sample_id"]): np.asarray(r["probability"], dtype=np.float64)
            for r in vm["records"]
        }

        # Run 4 paths across all 757 images:
        # (A) Photometric identity (chunk of 4: [id, ev_m035, ev_p035, ev_m070], inference_mode, bf16)
        # (B) Old BG-swap clean (batch=1, grad_enabled, return_aux=True, use_math_sdpa=spec.needs_math_sdpa_for_cam, bf16)
        # (C) Fixed BG-swap unified behavioral batch (batch=7: [clean, neu, bgo, tiled, sw0, sw1, sw2], inference_mode, bf16)
        # (D) Official val batch=4 FP32 reference (to see true FP32 margin on any mismatch!)
        ph_id_pred: dict[str, int] = {}
        ph_id_prob: dict[str, np.ndarray] = {}
        old_bg_pred: dict[str, int] = {}
        old_bg_prob: dict[str, np.ndarray] = {}
        fix_bg_pred: dict[str, int] = {}
        fix_bg_prob: dict[str, np.ndarray] = {}
        fp32_pred: dict[str, int] = {}
        fp32_prob: dict[str, np.ndarray] = {}

        # Also compare exact swap flip rates: old clean (B) vs old perturbed (batch=6) vs fixed unified (batch=7)!
        old_swap_flips: list[float] = []
        old_neu_flips = 0
        old_bgo_flips = 0
        old_tiled_flips = 0
        fix_swap_flips: list[float] = []
        fix_neu_flips = 0
        fix_bgo_flips = 0
        fix_tiled_flips = 0
        fix_swap_accs: list[float] = []
        old_swap_accs: list[float] = []

        use_math = spec.needs_math_sdpa_for_cam

        for it in diag_items:
            sid = str(it["sample_id"])
            y_t = int(it["truth"])
            x1 = it["x_clean"].unsqueeze(0).to("cuda")
            c1 = it["c_clean"].unsqueeze(0).to("cuda")

            # (A) Photometric identity path
            with torch.inference_mode():
                x_ph = it["ph_chunk0"].to("cuda")
                c_ph = c1.expand(4, -1, -1, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_ph = model(x_ph, c_ph)
                pr_ph = probabilities(out_ph, ATTRS)
                ph_id_pred[sid] = int(pr_ph["prediction"][0])
                ph_id_prob[sid] = pr_ph["joint"][0].detach().cpu().numpy().astype(np.float64)

            # (B) Old BG-swap clean path (single-image grad-enabled CAM forward) + old batch=6 perturbed
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_old, _aux = model(x1, c1, return_aux=True, use_math_sdpa=use_math)
            pr_old = probabilities(out_old, ATTRS)
            p_old = int(pr_old["prediction"][0])
            old_bg_pred[sid] = p_old
            old_bg_prob[sid] = pr_old["joint"][0].detach().cpu().numpy().astype(np.float64)
            del out_old, _aux

            with torch.inference_mode():
                x_v6 = it["bg_views_x"].to("cuda")
                c_v6 = c1.expand(6, -1, -1, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_v6 = model(x_v6, c_v6)
                pv6 = probabilities(out_v6, ATTRS)["prediction"].detach().cpu().tolist()
            old_neu_flips += int(pv6[0] != p_old)
            old_bgo_flips += int(pv6[1] != p_old)
            old_tiled_flips += int(pv6[2] != p_old)
            old_swap_flips.append(float(np.mean([pv6[3 + k] != p_old for k in range(3)])))
            old_swap_accs.append(float(np.mean([pv6[3 + k] == y_t for k in range(3)])))

            # (C) Fixed BG-swap unified path: [clean, neu, bgo, tiled, sw0, sw1, sw2] in ONE inference_mode batch=7!
            with torch.inference_mode():
                x_v7 = torch.cat([x1, x_v6], dim=0)
                c_v7 = c1.expand(7, -1, -1, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_v7 = model(x_v7, c_v7)
                pr_v7 = probabilities(out_v7, ATTRS)
            pv7 = pr_v7["prediction"].detach().cpu().tolist()
            p_fix = int(pv7[0])
            fix_bg_pred[sid] = p_fix
            fix_bg_prob[sid] = pr_v7["joint"][0].detach().cpu().numpy().astype(np.float64)
            fix_neu_flips += int(pv7[1] != p_fix)
            fix_bgo_flips += int(pv7[2] != p_fix)
            fix_tiled_flips += int(pv7[3] != p_fix)
            fix_swap_flips.append(float(np.mean([pv7[4 + k] != p_fix for k in range(3)])))
            fix_swap_accs.append(float(np.mean([pv7[4 + k] == y_t for k in range(3)])))

        # (D) FP32 reference across official val loader batches
        with torch.inference_mode():
            for sids_b, xb, cb in loader_batches:
                out_f32 = model(xb.to("cuda"), cb.to("cuda"))
                pr_f32 = probabilities(out_f32, ATTRS)
                for i, sid in enumerate(sids_b):
                    fp32_pred[sid] = int(pr_f32["prediction"][i])
                    fp32_prob[sid] = pr_f32["joint"][i].detach().cpu().numpy().astype(np.float64)

        # Find ALL per-image mismatches across val, photo_id, old_bg, fix_bg, fp32
        def _compare(name_a, pa, qa, name_b, pb, qb):
            mm = [s for s in val_ids if pa[s] != pb[s]]
            max_pd = max(float(np.max(np.abs(qa[s] - qb[s]))) for s in val_ids)
            return {"mismatches": len(mm), "sample_ids": mm, "max_abs_prob_diff": round(max_pd, 8)}

        cmp_val_ph = _compare("val", val_pred, val_prob, "photo_id", ph_id_pred, ph_id_prob)
        cmp_val_old = _compare("val", val_pred, val_prob, "old_bg_clean", old_bg_pred, old_bg_prob)
        cmp_val_fix = _compare("val", val_pred, val_prob, "fix_bg_clean", fix_bg_pred, fix_bg_prob)
        cmp_val_f32 = _compare("val", val_pred, val_prob, "fp32_val", fp32_pred, fp32_prob)
        cmp_old_fix = _compare(
            "old_bg_clean", old_bg_pred, old_bg_prob, "fix_bg_clean", fix_bg_pred, fix_bg_prob
        )

        # One-factor-at-a-time isolation on every sample where ANY BF16 path differed from official val!
        suspect_sids = sorted(
            set(cmp_val_ph["sample_ids"])
            | set(cmp_val_old["sample_ids"])
            | set(cmp_val_fix["sample_ids"])
        )
        factor_traces = []
        for sid in suspect_sids:
            it = next(d for d in diag_items if d["sample_id"] == sid)
            x1 = it["x_clean"].unsqueeze(0).to("cuda")
            c1 = it["c_clean"].unsqueeze(0).to("cuda")
            # Locate official loader batch containing sid
            b_idx, pos = next(
                (bi, sids_b.index(sid))
                for bi, (sids_b, _, _) in enumerate(loader_batches)
                if sid in sids_b
            )
            _, xb_off, cb_off = loader_batches[b_idx]
            xb_off = xb_off.to("cuda")
            cb_off = cb_off.to("cuda")

            def _eval_one(
                x_t,
                c_t,
                *,
                idx_out: int,
                grad_on: bool,
                math_sdpa: bool,
                bf16: bool,
                ret_aux: bool,
                _model=model,
                _truth=int(it["truth"]),
            ):
                ctx_g = torch.enable_grad() if grad_on else torch.inference_mode()
                with ctx_g, torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    res = _model(x_t, c_t, return_aux=ret_aux, use_math_sdpa=math_sdpa)
                    out = res[0] if ret_aux else res
                pr = probabilities(out, ATTRS)
                p = int(pr["prediction"][idx_out])
                prob = pr["joint"][idx_out].detach().cpu().numpy().astype(np.float64)
                return {
                    "pred": p,
                    "top2_margin": round(_top2_margin(prob), 6),
                    "p_truth": round(float(prob[_truth]), 6),
                    "p_pred": round(float(prob[p]), 6),
                }

            x_v7 = torch.cat([x1, it["bg_views_x"].to("cuda")], dim=0)
            c_v7 = c1.expand(7, -1, -1, -1)

            trace = {
                "run": slot.label(),
                "sample_id": sid,
                "group": groups[sid],
                "truth": int(it["truth"]),
                "official_val_saved": {
                    "pred": val_pred[sid],
                    "top2_margin": round(_top2_margin(val_prob[sid]), 6),
                    "p_truth": round(float(val_prob[sid][int(it["truth"])]), 6),
                },
                "factors": {
                    "1_batch4_inf_nomath_bf16_official": _eval_one(
                        xb_off,
                        cb_off,
                        idx_out=pos,
                        grad_on=False,
                        math_sdpa=False,
                        bf16=True,
                        ret_aux=False,
                    ),
                    "2_batch1_inf_nomath_bf16": _eval_one(
                        x1, c1, idx_out=0, grad_on=False, math_sdpa=False, bf16=True, ret_aux=False
                    ),
                    "3_batch1_grad_nomath_bf16_aux": _eval_one(
                        x1, c1, idx_out=0, grad_on=True, math_sdpa=False, bf16=True, ret_aux=True
                    ),
                    "4_batch1_grad_mathsdpa_bf16_aux": _eval_one(
                        x1, c1, idx_out=0, grad_on=True, math_sdpa=True, bf16=True, ret_aux=True
                    ),
                    "5_batch7_inf_nomath_bf16_unified": _eval_one(
                        x_v7,
                        c_v7,
                        idx_out=0,
                        grad_on=False,
                        math_sdpa=False,
                        bf16=True,
                        ret_aux=False,
                    ),
                    "6_batch1_inf_nomath_fp32": _eval_one(
                        x1, c1, idx_out=0, grad_on=False, math_sdpa=False, bf16=False, ret_aux=False
                    ),
                    "7_batch4_inf_nomath_fp32": _eval_one(
                        xb_off,
                        cb_off,
                        idx_out=pos,
                        grad_on=False,
                        math_sdpa=False,
                        bf16=False,
                        ret_aux=False,
                    ),
                    "8_batch1_grad_mathsdpa_fp32_aux": _eval_one(
                        x1, c1, idx_out=0, grad_on=True, math_sdpa=True, bf16=False, ret_aux=True
                    ),
                },
            }
            factor_traces.append(trace)
            all_mismatch_records.append(trace)

        per_run_results[slot.label()] = {
            "val_correct": int(vm["correct"]),
            "saved_photo_id_correct": int(saved_ph["conditions"]["identity"]["correct"]),
            "reproduced_photo_id_correct": sum(
                int(ph_id_pred[s] == row_by_id[s]["joint"]) for s in val_ids
            ),
            "saved_bg_clean_acc": round(float(saved_bg["behavioral"]["clean_accuracy"]), 6),
            "reproduced_old_bg_clean_correct": sum(
                int(old_bg_pred[s] == row_by_id[s]["joint"]) for s in val_ids
            ),
            "fixed_unified_bg_clean_correct": sum(
                int(fix_bg_pred[s] == row_by_id[s]["joint"]) for s in val_ids
            ),
            "fp32_val_correct": sum(int(fp32_pred[s] == row_by_id[s]["joint"]) for s in val_ids),
            "comparisons": {
                "val_vs_photo_id": cmp_val_ph,
                "val_vs_old_bg_clean": cmp_val_old,
                "val_vs_fix_bg_clean": cmp_val_fix,
                "val_vs_fp32": cmp_val_f32,
                "old_bg_vs_fix_bg": cmp_old_fix,
            },
            "swap_metrics_comparison": {
                "saved_swap_flip_rate": round(
                    float(saved_bg["behavioral"]["swap_mean_flip_rate"]), 6
                ),
                "reproduced_old_swap_flip_rate": round(float(np.mean(old_swap_flips)), 6),
                "fixed_unified_swap_flip_rate": round(float(np.mean(fix_swap_flips)), 6),
                "delta_swap_flip_rate_fix_minus_saved": round(
                    float(np.mean(fix_swap_flips) - saved_bg["behavioral"]["swap_mean_flip_rate"]),
                    6,
                ),
                "saved_swap_acc": round(float(saved_bg["behavioral"]["swap_mean_accuracy"]), 6),
                "fixed_unified_swap_acc": round(float(np.mean(fix_swap_accs)), 6),
                "saved_neu_flip_rate": round(
                    float(saved_bg["behavioral"]["neutral_fill_flip_rate"]), 6
                ),
                "fixed_neu_flip_rate": round(float(fix_neu_flips / 757.0), 6),
                "saved_bgo_flip_rate": round(float(saved_bg["behavioral"]["bg_only_flip_rate"]), 6),
                "fixed_bgo_flip_rate": round(float(fix_bgo_flips / 757.0), 6),
                "saved_tiled_flip_rate": round(
                    float(saved_bg["behavioral"]["tiled_bg_only_flip_rate"]), 6
                ),
                "fixed_tiled_flip_rate": round(float(fix_tiled_flips / 757.0), 6),
            },
            "factor_traces": factor_traces,
        }
        del model
        torch.cuda.empty_cache()

    out = {
        "split_fingerprint": split_fp,
        "preprocessing_max_abs_image_tensor_diff": max_img_diff,
        "preprocessing_max_abs_content_mask_diff": max_cnt_diff,
        "runs": per_run_results,
        "all_bf16_path_mismatches": all_mismatch_records,
    }
    (OUT_DIR / "discrepancy_reconciliation.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Preprocessing diff: img={max_img_diff} content={max_cnt_diff}")
    for rk, rv in per_run_results.items():
        c = rv["comparisons"]
        sm = rv["swap_metrics_comparison"]
        print(
            f"{rk:24s} val={rv['val_correct']} ph_mm={c['val_vs_photo_id']['mismatches']} "
            f"old_bg_mm={c['val_vs_old_bg_clean']['mismatches']} "
            f"fix_bg_mm={c['val_vs_fix_bg_clean']['mismatches']} "
            f"fp32_mm={c['val_vs_fp32']['mismatches']} "
            f"| swap_flip: saved={sm['saved_swap_flip_rate']:.4f} -> fix={sm['fixed_unified_swap_flip_rate']:.4f} "
            f"(d={sm['delta_swap_flip_rate_fix_minus_saved']:+.4f})"
        )
    print("\n--- ONE-FACTOR TRACES ---")
    for tr in all_mismatch_records:
        print(json.dumps(tr, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
