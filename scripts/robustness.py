"""CLI entrypoint for the SEEDRA robustness study & fixed 7-model final evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from _robustness.diagnostics import (
    ensure_original_validations,
    evaluate_behavioral,
    evaluate_temporal_models,
    run_coherent_colour_checks,
    run_diagnostics_20cond,
)
from _robustness.final_family import freeze_final_family, run_authorized_final_evaluation
from _robustness.models import (
    MaskedStemWrapper,
    gradcam_bg_penalty,
    optimizer_with_adapter,
    paired_js_consistency,
)
from _robustness.package import build_review_zip, verify_review_zip
from _robustness.spec import (
    ANCHORS,
    FINAL_ROLE_ORDER,
    ORIGINAL_NEW_ARMS,
    TEMPORAL_ARMS,
    build_config,
    get_arm,
    preflight,
    write_plan_receipt,
)
from _robustness.splits import build_temporal_split
from _robustness.trainer import _load_registry, append_event, train_arm
from filelock import FileLock

from seedra.data.splits import read_split
from seedra.models.classifier import Classifier
from seedra.schema import canonical, confined


def _gpu_smoke(root: Path) -> dict[str, object]:
    """Run bounded training-only warmup + measured optimizer step per new op on GPU."""
    import os
    import random

    import numpy as np
    import torch
    from _robustness.transforms import apply_photometric_aug, fast_fg_moments
    from torch.nn import functional as F

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable for GPU smoke")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    results: dict[str, object] = {}
    cases = [
        ("A0_rgb", "R0", False, False, False, False, False),
        ("A0_mask_adapter", "R2", True, False, False, False, False),
        ("A0_bgswap_js", "R5", False, True, True, False, False),
        ("A0_gradcam", "R6", False, False, False, True, False),
        ("A0_R7_combined", "R7", True, True, True, True, False),
        ("A6_S4_photo_aug", "S4", False, False, False, False, True),
        ("A6_M0_math_sdpa", "M0", False, False, False, False, False),
        ("A6_M1_math_sdpa_cam", "M1", False, False, False, True, False),
    ]
    bsz = 4
    size = 512
    with tempfile.TemporaryDirectory(prefix="seedra_gpu_smoke_") as _:
        for name, arm_id, use_ad, use_swap, use_js, use_cam, use_photo in cases:
            arm = get_arm(arm_id)
            cfg = build_config(root, arm, overrides=("model.pretrained=false",))
            torch.cuda.empty_cache()

            clf = Classifier(cfg, allow_weights=False, restore=False, root=root).to("cuda")
            wrapper = MaskedStemWrapper(clf, cfg, enable_adapter=arm.use_mask_adapter).to("cuda")
            opt = optimizer_with_adapter(wrapper, cfg)

            x = torch.randn(bsz, 3, size, size, device="cuda")
            x_edit = torch.randn(bsz, 3, size, size, device="cuda")
            content = torch.ones(bsz, 1, size, size, device="cuda")
            support = torch.zeros(bsz, 1, size, size, device="cuda")
            support[:, :, 160:340, 160:340] = 1.0
            mask_in = support if use_ad else None
            targets = {a: torch.randint(0, 2, (bsz,), device="cuda") for a in cfg.model.attributes}
            color_abs = torch.randn(bsz, 8, device="cuda")
            photo_ok = False
            if use_photo:
                syn_u8 = np.full((size, size, 3), 128, dtype=np.uint8)
                syn_u8[160:340, 160:340] = [180, 150, 110]
                fg_bool = np.zeros((size, size), dtype=bool)
                fg_bool[160:340, 160:340] = True
                aug_u8, _, applied, _ = apply_photometric_aug(
                    syn_u8, fg_bool, random.Random(42), prob=1.0
                )
                mom = fast_fg_moments(aug_u8, fg_bool)
                assert applied and mom["color_valid"] == [True, False]
                color_abs = torch.tensor(mom["color_abs"], dtype=torch.float32, device="cuda")[
                    None
                ].expand(bsz, -1)
                photo_ok = True
            batch = {
                "content": content,
                "boundary": support * 0.3,
                "interior": support * 0.7,
                "support": support,
                "color_abs": color_abs,
                "color_rel": torch.zeros(bsz, 4, device="cuda"),
                "color_valid": torch.tensor([[True, False]] * bsz, device="cuda"),
                "mask_valid": torch.tensor([True] * bsz, device="cuda"),
            }
            use_math = arm.use_math_sdpa

            loss = None
            elapsed = 0.0
            peak_gib = 0.0
            # Pass 0: warmup; pass 1: measured steady-state step.
            for pass_idx in range(2):
                if pass_idx == 1:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.monotonic()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out, feats = wrapper.forward_with_features(
                        x, batch, mask=mask_in, use_mask_adapter=use_ad, use_math_sdpa=use_math
                    )
                    ce = (
                        sum(
                            F.cross_entropy(out[a].float(), targets[a])
                            for a in cfg.model.attributes
                        )
                        / 3.0
                    )
                    loss = ce
                    if use_swap:
                        out_e, _ = wrapper.forward_with_features(
                            x_edit,
                            batch,
                            mask=mask_in,
                            use_mask_adapter=use_ad,
                            use_math_sdpa=use_math,
                        )
                        ce_e = (
                            sum(
                                F.cross_entropy(out_e[a].float(), targets[a])
                                for a in cfg.model.attributes
                            )
                            / 3.0
                        )
                        loss = 0.5 * (ce + ce_e)
                        if use_js:
                            loss = (
                                loss
                                + 0.5
                                * paired_js_consistency(out, out_e, cfg.model.attributes).mean()
                            )
                if use_cam:
                    cam_loss, n_el, _ = gradcam_bg_penalty(
                        out,
                        feats,
                        targets,
                        content,
                        support,
                        torch.tensor([True] * bsz, device="cuda"),
                        cfg.model.attributes,
                        dilation_px=4,
                        create_graph=True,
                        use_math_sdpa=use_math,
                    )
                    assert n_el == bsz
                    loss = loss + 0.10 * cam_loss
                loss.backward()
                params_with_grad = [p for p in wrapper.parameters() if p.grad is not None]
                assert params_with_grad and all(
                    torch.isfinite(p.grad).all() for p in params_with_grad
                )
                if use_ad:
                    assert wrapper.mask_conv.weight.grad is not None
                    assert wrapper.mask_conv.weight.grad.norm().item() > 0.0
                torch.nn.utils.clip_grad_norm_(params_with_grad, 1.0, error_if_nonfinite=True)
                opt.step()
                if pass_idx == 1:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    peak_gib = torch.cuda.max_memory_allocated() / 2**30
            entry = {
                "ok": True,
                "loss": round(float(loss.detach().item()), 4),
                "step_seconds": round(elapsed, 3),
                "img_per_sec": round(bsz / max(1e-6, elapsed), 2),
                "peak_vram_gib": round(peak_gib, 2),
                "adapter_updated": bool(use_ad and wrapper.mask_conv.weight.abs().sum().item() > 0),
                "grad_finite": True,
            }
            if use_photo:
                entry["photo_aug_ok"] = photo_ok
            results[name] = entry
            del wrapper, clf, opt
            torch.cuda.empty_cache()
    return {"status": "ok", "device": torch.cuda.get_device_name(0), "cases": results}


def _print_preview(root: Path, *, authorize_test: bool, dev_only: bool) -> dict[str, object]:
    pf = preflight(root, require_gpu=False)
    print(
        "NOTICE: Final authorization (--authorize-test) freezes the exact 7-model raw_only "
        "family (S0, S1, S2, S4, R0, R2, R7) and CLOSES this protocol to additional models.",
        file=sys.stderr,
    )
    out = {
        "mode": "authorize_test_preview"
        if authorize_test
        else ("dev_only_preview" if dev_only else "preview"),
        "writes": False,
        "preflight": pf,
        "temporal_arms": [a.arm_id for a in TEMPORAL_ARMS],
        "original_new_arms": [a.arm_id for a in ORIGINAL_NEW_ARMS],
        "final_roles": list(FINAL_ROLE_ORDER),
        "review_zip": "no-upload/seedra-robustness-review.zip",
    }
    print(json.dumps(out, indent=2))
    return out


def _execute(root: Path, *, authorize_test: bool, dev_only: bool) -> int:
    if authorize_test:
        print(
            "AUTHORIZED: Executing SEEDRA robustness study and closing the 7-model "
            "raw_only final protocol (S0, S1, S2, S4, R0, R2, R7).",
            file=sys.stderr,
        )
    lock_path = confined(root, "outputs/robustness/.study.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=0):
        t_start = time.monotonic()
        pf = preflight(root, require_gpu=True)
        if not pf["ok"]:
            raise RuntimeError(f"preflight failed: {pf['errors']}")
        _, plan_hash = write_plan_receipt(root)
        append_event(
            root,
            {
                "event": "session_start",
                "authorize_test": authorize_test,
                "dev_only": dev_only,
                "plan_hash": plan_hash,
            },
        )

        # 1. Frozen-model 20-condition diagnostic on S0 & S1.
        print("[1/6] Running 20-condition diagnostic on S0 and S1...", file=sys.stderr, flush=True)
        run_diagnostics_20cond(root)

        # 2. Temporal development stress test split (frozen once).
        print("[2/6] Building/verifying temporal development split...", file=sys.stderr, flush=True)
        t_split = build_temporal_split(root, write=True, strict_primary_counts=True)
        cfg0 = build_config(root, TEMPORAL_ARMS[0])
        all_rows, orig_mapping, orig_manifest_hash, orig_split_fp = read_split(root, cfg0)
        orig_split_doc = json.loads(
            confined(root, "data/splits/classification_v2/split.json").read_text()
        )
        orig_groups = orig_split_doc["groups"]
        test_ids = {s for s, p in orig_mapping.items() if p == "test"}

        # 3. Train all 18 temporal arms sequentially (resumable!).
        print("[3/6] Training/resuming 18 temporal arms...", file=sys.stderr, flush=True)
        for idx, arm in enumerate(TEMPORAL_ARMS, 1):
            train_arm(
                root,
                arm,
                rows=all_rows,
                mapping=t_split["mapping"],
                groups=t_split["groups"],
                split_hash=str(t_split["fingerprint"]),
                plan_hash=plan_hash,
                suite_context={"suite_index": idx, "suite_total": len(TEMPORAL_ARMS)},
                manifest_hash=orig_manifest_hash,
            )
        evaluate_temporal_models(root, t_split)

        # 4. Train 5 predetermined fresh original-split fits (S2, S4, R0, R2, R7).
        print("[4/6] Training/resuming 5 fresh original-split fits...", file=sys.stderr, flush=True)
        for idx, arm in enumerate(ORIGINAL_NEW_ARMS, 1):
            train_arm(
                root,
                arm,
                rows=all_rows,
                mapping=orig_mapping,
                groups=orig_groups,
                split_hash=orig_split_fp,
                plan_hash=plan_hash,
                suite_context={"suite_index": idx, "suite_total": len(ORIGINAL_NEW_ARMS)},
                manifest_hash=orig_manifest_hash,
            )

        reg = _load_registry(root)
        run_ids_by_role = {
            "S0": str(ANCHORS["S0"]["run_id"]),
            "S1": str(ANCHORS["S1"]["run_id"]),
            "S2": reg["orig_S2"],
            "S4": reg["orig_S4"],
            "R0": reg["orig_R0"],
            "R2": reg["orig_R2"],
            "R7": reg["orig_R7"],
        }
        val_dirs = ensure_original_validations(root, run_ids_by_role)
        run_coherent_colour_checks(root, run_ids_by_role)

        # 5. Behavioral background-dependence checks (late wave + original val; NEVER test!).
        print(
            "[5/6] Running shared 3-swap behavioral & Grad-CAM checks...",
            file=sys.stderr,
            flush=True,
        )
        evaluate_behavioral(root, t_split, run_ids_by_role)

        # 6. Freeze 7-model final family + authorized test eval (if requested).
        freeze_doc = freeze_final_family(
            root, run_ids_by_role, val_dirs, plan_hash=plan_hash, check_anchors=True
        )
        final_status = "dev_only"
        final_note = "Development-only run; final 7-model test evaluation was NOT authorized."
        final_res = None
        if authorize_test and not dev_only:
            print(
                "[6/6] Running authorized 7-model official final evaluation...",
                file=sys.stderr,
                flush=True,
            )
            final_res = run_authorized_final_evaluation(
                root, freeze_doc, authorize_test=True, dry_run=False
            )
            final_status = str(final_res["status"])
            if final_status == "completed":
                final_note = "Completed official raw_only evaluation of all 7 frozen roles (n=758)."
            else:
                final_note = f"Blocked: {final_res.get('reason', final_status)}"
        else:
            print(
                "[6/6] Final test skipped (dev-only / unauthorized).", file=sys.stderr, flush=True
            )

        compute_info = {
            "total_session_seconds": round(time.monotonic() - t_start, 2),
            "free_gib_end": round(shutil.disk_usage(root).free / 2**30, 2),
            "gpu": pf["gpu"],
            "measured_checkpoint_bytes": pf["measured_checkpoint_bytes"],
        }
        import subprocess

        test_log = ""
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "tests/test_robustness.py",
                    "-k",
                    "study_spec or real_temporal_split or frozen_src",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            test_log = (proc.stdout + "\n" + proc.stderr).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            test_log = f"verification log unavailable: {exc}"

        zip_path = build_review_zip(
            root,
            status="complete" if final_status == "completed" else f"incomplete_{final_status}",
            final_status_note=final_note,
            test_log_text=test_log,
            compute_info=compute_info,
        )
        zcheck = verify_review_zip(zip_path, forbidden_test_ids=test_ids)
        if not zcheck["ok"]:
            raise RuntimeError(f"review ZIP sanitization failed: {zcheck['errors']}")

        summary: dict[str, object] = {
            "status": final_status,
            "final_note": final_note,
            "review_zip": str(zip_path.relative_to(root)),
            "review_zip_sha256": zcheck["zip_sha256"],
        }
        if final_res and final_res.get("status") == "completed":
            agg = final_res["aggregates"]
            summary["final_test_accuracies"] = {
                role: {
                    "accuracy": round(agg["models"][role]["joint"]["accuracy"], 4),
                    "macro_f1": round(agg["models"][role]["joint"]["macro_f1_all"], 4),
                }
                for role in FINAL_ROLE_ORDER
            }
        print(canonical(summary))
        return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument(
        "--authorize-test", action="store_true", help="Authorize exact 7-model final test"
    )
    parser.add_argument(
        "--dev-only", action="store_true", help="Run all development work without test access"
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without writes or training")
    parser.add_argument(
        "--smoke-gpu", action="store_true", help="Run 1-step GPU smoke check per new op"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.authorize_test and args.dev_only:
        raise SystemExit("cannot combine --authorize-test and --dev-only")
    if args.smoke_gpu:
        print(json.dumps(_gpu_smoke(root), indent=2))
        return 0
    if args.dry_run or (not args.authorize_test and not args.dev_only):
        _print_preview(root, authorize_test=args.authorize_test, dev_only=args.dev_only)
        return 0
    return _execute(root, authorize_test=args.authorize_test, dev_only=args.dev_only)


if __name__ == "__main__":
    raise SystemExit(main())
