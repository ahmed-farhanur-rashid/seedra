#!/usr/bin/env python3
"""Unified SEEDRA + 7 matched-baselines training CLI.

Usage:
    python src/train.py                           # Train all 8 models starting with SEEDRA
    python src/train.py --model seedra            # Train full revised SEEDRA alone
    python src/train.py --model seedra resnet50   # Train a chosen subset in order
    python src/train.py --dry-run                 # Preview split, weights, batch policy, paths
    python src/train.py --smoke                   # Isolated GPU scratch smoke (no writes)
    python src/train.py --status                  # Inspect progress & weight availability

Permanent train-time augmentations are ON by default and individually toggleable OFF via
`--no-mixed-views`, `--no-rotation`, `--no-brightness`, `--no-contrast`, `--no-soft-shadow`,
`--no-colour-jitter`, `--no-fg-color-norm`, `--no-grayscale`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Configure deterministic offline runtime environment BEFORE importing Torch.
_DEFAULT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(_DEFAULT_ROOT / "outputs/.mplconfig"))


def _build_parser() -> argparse.ArgumentParser:
    from seedra.models.revised_seedra import MODEL_KEYS
    from seedra.training.campaign import (
        DEFAULT_EPOCHS,
        DEFAULT_PATIENCE,
        DEFAULT_SEED,
        DEFAULT_SIZE,
        DEFAULT_WORKERS,
    )

    choices = ("all", *MODEL_KEYS)
    epilog = (
        "Examples:\n"
        "  python src/train.py                                   Train all 8 models (SEEDRA first)\n"
        "  python src/train.py --model seedra                    Train SEEDRA alone\n"
        "  python src/train.py --model convnext_tiny             Train ConvNeXt-Tiny baseline alone\n"
        "  python src/train.py --model seedra densenet201        Train a chosen subset in order\n"
        "  python src/train.py --dry-run                         Preview queue, pins & paths\n"
        "  python src/train.py --smoke                           Run isolated GPU smoke test\n"
        "  python src/train.py --status                          Inspect training & weight status\n"
        "  python src/train.py --verify-224                      Launch/resume 3-seed matched verification\n"
        "  python src/train.py --verify-224 --dry-run            Preview verification matrix & estimates\n"
        "  python src/train.py --hue-224                         Launch/resume 6-fit foreground hue follow-up\n"
        "  python src/train.py --hue-224 --dry-run               Preview 6-fit hue follow-up & estimates\n"
        "  python src/train.py --resolution-study                Launch/resume 6-fit 384x384 resolution study\n"
        "  python src/train.py --resolution-study --dry-run      Preview 384x384 study & estimates\n"
        "  python src/train.py --quality-study                   Launch/resume 6-fit 224x224 quality-CF study\n"
        "  python src/train.py --quality-study --dry-run         Preview 224x224 quality-CF study & estimates\n"
        "  python src/train.py --balanced-quality                Launch/resume 6-fit colour-balanced quality-CF study\n"
        "  python src/train.py --balanced-quality --dry-run      Preview 18-run colour-balanced study & estimates\n"
        "  python src/train.py --local-quality                   Launch/resume 3-fit local-quality SEEDRA study\n"
        "  python src/train.py --local-quality --dry-run         Preview 3-fit local-quality study & 6 references\n"
        "  python src/train.py --patch-quality                   Launch/resume 3-fit patch-quality SEEDRA study\n"
        "  python src/train.py --patch-quality --dry-run         Preview 3-fit patch-quality study & 9 references\n"
        "  python src/train.py --extra-train-manifest CSV --dry-run  Validate extra training CSV & preview weights\n"
    )
    parser = argparse.ArgumentParser(
        prog="src/train.py",
        description="Unified 224x224 trainer for Revised SEEDRA and seven matched RGB baselines (burst-grouped 70/15/15).",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        nargs="+",
        choices=choices,
        default=["all"],
        metavar="MODEL",
        help=(
            "Model(s) to train in order (default: all 8 starting with seedra). "
            f"Choices: {', '.join(choices)}."
        ),
    )

    aug = parser.add_argument_group(
        "Train-time augmentations (permanent defaults ON; disable individually)"
    )
    aug.add_argument(
        "--no-mixed-views",
        action="store_true",
        help="Disable 50%% cropped / 50%% segmented mixed-view sampling (stays on cropped RGB)",
    )
    aug.add_argument("--no-rotation", action="store_true", help="Disable 50%% +/-180 deg rotation")
    aug.add_argument(
        "--no-brightness", action="store_true", help="Disable 25%% +/-0.25 EV linear brightness"
    )
    aug.add_argument("--no-contrast", action="store_true", help="Disable 10%% 0.8-1.2 contrast")
    aug.add_argument(
        "--no-soft-shadow", action="store_true", help="Disable 10%% directional cosine soft shadow"
    )
    aug.add_argument(
        "--no-colour-jitter",
        action="store_true",
        help="Disable 50%% saturation / opposing R-B / hue colour jitter",
    )
    aug.add_argument(
        "--no-fg-color-norm",
        action="store_true",
        help="Disable 50%% partial foreground colour normalization",
    )
    aug.add_argument(
        "--no-grayscale", action="store_true", help="Disable 30%% Rec.709 linear grayscale"
    )

    recipe = parser.add_argument_group("Loss & supervision switches (defaults ON)")
    recipe.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable inverse-square-root joint-class weighting",
    )
    recipe.add_argument(
        "--no-cam",
        action="store_true",
        help="Disable cosine-decayed signed-magnitude Grad-CAM background penalty",
    )
    recipe.add_argument(
        "--no-mask-loss",
        action="store_true",
        help="Disable 0.1 auxiliary foreground mask supervision on SEEDRA",
    )

    run = parser.add_argument_group("Execution & hyperparameters")
    run.add_argument(
        "--verify-224",
        action="store_true",
        help=(
            "Opt-in 3-seed matched verification queue at 224 px (reuses immutable Campaign 2 "
            "seed-42 seedra & convnext_tiny; runs 7 isolated fits in models/ablations/verification_224/ "
            "and results/ablations/verification_224/)"
        ),
    )
    run.add_argument(
        "--hue-224",
        action="store_true",
        help=(
            "Opt-in 6-fit 224 px foreground Lab hue follow-up (reuses 6 unchanged seedra & "
            "convnext_tiny references; runs 6 isolated +-60.92 deg hue fits in "
            "models/ablations/hue_followup_224/ and results/ablations/hue_followup_224/)"
        ),
    )
    run.add_argument(
        "--resolution-study",
        action="store_true",
        help=(
            "Opt-in 6-fit 384x384 matched resolution study (reuses 6 unchanged original 224 px "
            "seedra & convnext_tiny references; runs 6 isolated 384x384 fits with original "
            "augmentation in models/ablations/resolution_384/ and results/ablations/resolution_384/)"
        ),
    )
    run.add_argument(
        "--quality-study",
        action="store_true",
        help=(
            "Opt-in 6-fit 224x224 paired counterfactual foreground chroma transfer study "
            "(quality-only counterfactual supervision; reuses 6 unchanged original 224 px "
            "seedra & convnext_tiny references; writes isolated outputs under "
            "models/ablations/quality_224/ and results/ablations/quality_224/)"
        ),
    )
    run.add_argument(
        "--balanced-quality",
        action="store_true",
        help=(
            "Opt-in 6-fit 224x224 colour-balanced counterfactual quality supervision study "
            "(reuses 12 unchanged references: 6 original 224 + 6 uniform quality-CF 224; "
            "writes isolated outputs under models/ablations/balanced_quality_224/ and "
            "results/ablations/balanced_quality_224/)"
        ),
    )
    run.add_argument(
        "--local-quality",
        action="store_true",
        help=(
            "Opt-in 3-fit 224x224 local-quality SEEDRA readout study (seeds 42-44; reuses 6 "
            "unchanged original 224 SEEDRA & ConvNeXt-Tiny references; writes isolated outputs "
            "under models/ablations/local_quality_224/ and results/ablations/local_quality_224/)"
        ),
    )
    run.add_argument(
        "--patch-quality",
        action="store_true",
        help=(
            "Opt-in 3-fit 224x224 patch-scoring SEEDRA quality readout study (seeds 42-44; "
            "reuses 9 unchanged original SEEDRA, local SEEDRA & ConvNeXt-Tiny references; "
            "writes isolated outputs under models/ablations/patch_quality_224/ and results/ablations/patch_quality_224/)"
        ),
    )
    run.add_argument(
        "--dry-run", action="store_true", help="Preview plan & weights without writing"
    )
    run.add_argument(
        "--smoke", action="store_true", help="Run isolated GPU scratch smoke (no writes)"
    )
    run.add_argument("--status", action="store_true", help="Print status of all 8 models and exit")
    run.add_argument(
        "--resume",
        action="store_true",
        help="Resume the latest existing main/<date-time> run (or --run-tag) at epoch boundary",
    )
    run.add_argument(
        "--run-tag",
        type=str,
        default=None,
        metavar="DATE_TIME",
        help=(
            "Optional timestamped main run folder under results/main/<date-time>/ and "
            "models/main/<date-time>/ (default: fresh UTC timestamp on new runs to prevent "
            "overwriting; latest existing folder for --status, --resume, and --evaluate-only)"
        ),
    )
    run.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip training and regenerate val metrics, diagnostics, plots, REPORT.md, and ZIP",
    )
    run.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS, help=f"Max epochs (default {DEFAULT_EPOCHS})"
    )
    run.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Early-stop patience (default {DEFAULT_PATIENCE})",
    )
    run.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override microbatch size (default: auto safe batch policy preserving effective batch 32)",
    )
    run.add_argument(
        "--accum",
        type=int,
        default=None,
        help="Override gradient accumulation steps (default: auto safe batch policy)",
    )
    run.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"DataLoader workers (default {DEFAULT_WORKERS})",
    )
    run.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default {DEFAULT_SEED})"
    )
    run.add_argument(
        "--size",
        type=int,
        default=None,
        help=f"Input resolution (default {DEFAULT_SIZE}, or 384 with --resolution-study)",
    )
    run.add_argument("--root", type=Path, default=_DEFAULT_ROOT, help="Project root directory")
    run.add_argument(
        "--models-dir", type=Path, default=None, help="Override models output directory"
    )
    run.add_argument(
        "--results-dir", type=Path, default=None, help="Override results output directory"
    )

    extra = parser.add_argument_group(
        "Optional additional training manifest (training-only expansion; defaults unchanged)"
    )
    extra.add_argument(
        "--extra-train-manifest",
        type=Path,
        default=None,
        metavar="CSV",
        help=(
            "Optional CSV of additional training-only specimens (filename, specimen_id, lot_id, "
            "session_id, quality, defect_reason, reviewer). Runs 6-fit 224x224 SEEDRA & "
            "ConvNeXt-Tiny comparison (seeds 42-44) vs the 6 unchanged original 224 references."
        ),
    )
    extra.add_argument(
        "--extra-images-root",
        type=Path,
        default=None,
        metavar="DIR",
        help="Optional root directory for relative image paths in --extra-train-manifest (default: CSV parent)",
    )
    extra.add_argument(
        "--extra-cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Optional isolated cache directory for new photos (default: data/preprocessed/extra/<tag>)",
    )
    extra.add_argument(
        "--prepare-extra-cache",
        action="store_true",
        help=(
            "With --extra-train-manifest: run frozen native_union_v1 preprocessing for new photos "
            "only into the isolated cache and report lot/session/grade/redness without training"
        ),
    )
    return parser


def _policy_from_args(args: argparse.Namespace, *, default_size: int | None = None):
    from seedra.data.augment import AugmentPolicy
    from seedra.training.campaign import DEFAULT_SIZE, TrainingPolicy

    aug = AugmentPolicy(
        mixed_views=not args.no_mixed_views,
        rotation=not args.no_rotation,
        brightness=not args.no_brightness,
        contrast=not args.no_contrast,
        soft_shadow=not args.no_soft_shadow,
        colour_jitter=not args.no_colour_jitter,
        partial_fg_color_norm=not args.no_fg_color_norm,
        grayscale=not args.no_grayscale,
    )
    eff_size = (
        int(args.size)
        if args.size is not None
        else (int(default_size) if default_size is not None else DEFAULT_SIZE)
    )
    return TrainingPolicy(
        augment=aug,
        class_weights=not args.no_class_weights,
        cosine_cam=not args.no_cam,
        mask_loss=not args.no_mask_loss,
        epochs=int(args.epochs),
        patience=int(args.patience),
        size=eff_size,
        seed=int(args.seed),
        workers=int(args.workers),
        batch_override=args.batch_size,
        accum_override=args.accum,
    )


def _print_status(
    root: Path, results_base: Path | None = None, *, run_tag: str | None = None
) -> dict[str, object]:
    from seedra.models.revised_seedra import MODEL_SPECS
    from seedra.training.campaign import (
        CAMPAIGN_ID,
        inspect_all_encoder_weights,
        load_batch_policy,
        resolve_main_bases,
    )

    root = root.resolve()
    _, r_root, resolved_tag = resolve_main_bases(
        root, run_tag=run_tag, prefer_latest=True, results_base=results_base
    )
    weights = inspect_all_encoder_weights(root, specs=MODEL_SPECS, verify_hash=False)
    bp = load_batch_policy(root, results_base=r_root).get("models", {})

    rows = []
    for spec in MODEL_SPECS:
        res_dir = r_root / spec.key
        st = (
            json.loads((res_dir / "state.json").read_text())
            if (res_dir / "state.json").is_file()
            else {"status": "not_started"}
        )
        vm = (
            json.loads((res_dir / "val_metrics.json").read_text())
            if (res_dir / "val_metrics.json").is_file()
            else None
        )
        rows.append(
            {
                "order": spec.order,
                "key": spec.key,
                "display_name": spec.display_name,
                "encoder_key": spec.encoder_key,
                "weights_available": weights[spec.encoder_key]["available"],
                "fetch_command": None
                if weights[spec.encoder_key]["available"]
                else weights[spec.encoder_key]["fetch_command"],
                "batch_policy": bp.get(spec.key),
                "status": st.get("status", "not_started"),
                "best_epoch": st.get("best_epoch"),
                "val_correct": f"{vm['correct']}/{vm['samples']}" if vm else None,
                "val_acc": round(float(vm["metrics"]["joint"]["accuracy"]), 4) if vm else None,
                "val_macro_f1": round(float(vm["metrics"]["joint"]["macro_f1_all"]), 4)
                if vm
                else None,
            }
        )
    return {
        "campaign": CAMPAIGN_ID,
        "run_tag": resolved_tag,
        "results_dir": str(r_root.relative_to(root))
        if r_root.is_relative_to(root)
        else str(r_root),
        "models": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()

    opt_in_modes = sum(
        bool(x)
        for x in (
            args.verify_224,
            args.hue_224,
            args.resolution_study,
            args.quality_study,
            args.balanced_quality,
            args.local_quality,
            args.patch_quality,
            args.extra_train_manifest is not None,
        )
    )
    if opt_in_modes > 1:
        print(
            "error: cannot combine --verify-224, --hue-224, --resolution-study, "
            "--quality-study, --balanced-quality, --local-quality, --patch-quality, "
            "and --extra-train-manifest",
            file=sys.stderr,
        )
        return 2

    if args.extra_train_manifest is None and (
        args.extra_images_root is not None
        or args.extra_cache_dir is not None
        or args.prepare_extra_cache
    ):
        print(
            "error: --extra-images-root, --extra-cache-dir, and --prepare-extra-cache require "
            "--extra-train-manifest",
            file=sys.stderr,
        )
        return 2

    if args.extra_train_manifest is not None:
        if args.model != ["all"]:
            print(
                "error: --extra-train-manifest executes the locked 6-fit 224x224 comparison "
                "(SEEDRA & ConvNeXt-Tiny, seeds 42-44); do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import run_extra_train_workflow

        policy = _policy_from_args(args)
        try:
            result = run_extra_train_workflow(
                root,
                args.extra_train_manifest,
                policy=policy,
                images_root=args.extra_images_root,
                cache_dir=args.extra_cache_dir,
                prepare_only=args.prepare_extra_cache,
                dry_run=args.dry_run,
                status_only=args.status,
                smoke=args.smoke,
                resume_only=args.resume,
                evaluate_only=args.evaluate_only,
                models_base=args.models_dir,
                results_base=args.results_dir,
            )
        except KeyboardInterrupt:
            print("Extra-train study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.patch_quality:
        if args.model != ["all"]:
            print(
                "error: --patch-quality executes the locked 3-fit patch-quality SEEDRA queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import (
            PATCH_QUALITY_224_SPEC,
            paired_study_status,
            run_paired_study_queue,
        )

        policy = _policy_from_args(args, default_size=PATCH_QUALITY_224_SPEC.size)
        try:
            if args.status:
                result = paired_study_status(
                    root,
                    PATCH_QUALITY_224_SPEC,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_paired_study_queue(
                    root,
                    PATCH_QUALITY_224_SPEC,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Patch-quality study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.local_quality:
        if args.model != ["all"]:
            print(
                "error: --local-quality executes the locked 3-fit local-quality SEEDRA queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import (
            LOCAL_QUALITY_224_SPEC,
            paired_study_status,
            run_paired_study_queue,
        )

        policy = _policy_from_args(args, default_size=LOCAL_QUALITY_224_SPEC.size)
        try:
            if args.status:
                result = paired_study_status(
                    root,
                    LOCAL_QUALITY_224_SPEC,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_paired_study_queue(
                    root,
                    LOCAL_QUALITY_224_SPEC,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Local-quality study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.balanced_quality:
        if args.model != ["all"]:
            print(
                "error: --balanced-quality executes the locked 6-fit colour-balanced quality-CF "
                "queue; do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import (
            BALANCED_QUALITY_224_SPEC,
            paired_study_status,
            run_paired_study_queue,
        )

        policy = _policy_from_args(args, default_size=BALANCED_QUALITY_224_SPEC.size)
        try:
            if args.status:
                result = paired_study_status(
                    root,
                    BALANCED_QUALITY_224_SPEC,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_paired_study_queue(
                    root,
                    BALANCED_QUALITY_224_SPEC,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Balanced quality study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.quality_study:
        if args.model != ["all"]:
            print(
                "error: --quality-study executes the locked 6-fit 224x224 quality-CF queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import (
            QUALITY_224_SPEC,
            paired_study_status,
            run_paired_study_queue,
        )

        policy = _policy_from_args(args, default_size=QUALITY_224_SPEC.size)
        try:
            if args.status:
                result = paired_study_status(
                    root,
                    QUALITY_224_SPEC,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_paired_study_queue(
                    root,
                    QUALITY_224_SPEC,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Quality study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.resolution_study:
        if args.model != ["all"]:
            print(
                "error: --resolution-study executes the locked 6-fit 384x384 study queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import (
            RESOLUTION_384_SPEC,
            paired_study_status,
            run_paired_study_queue,
        )

        policy = _policy_from_args(args, default_size=RESOLUTION_384_SPEC.size)
        try:
            if args.status:
                result = paired_study_status(
                    root,
                    RESOLUTION_384_SPEC,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_paired_study_queue(
                    root,
                    RESOLUTION_384_SPEC,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Resolution study interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.hue_224:
        if args.model != ["all"]:
            print(
                "error: --hue-224 executes the locked 6-fit hue follow-up queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.hue_followup import hue_followup_status, run_hue_followup_queue

        policy = _policy_from_args(args)
        try:
            if args.status:
                result = hue_followup_status(
                    root,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_hue_followup_queue(
                    root,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Hue follow-up interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.verify_224:
        if args.model != ["all"]:
            print(
                "error: --verify-224 executes the locked 3-arm verification queue; "
                "do not combine with --model",
                file=sys.stderr,
            )
            return 2
        from seedra.training.verification import run_verification_queue, verification_status

        policy = _policy_from_args(args)
        try:
            if args.status:
                result = verification_status(
                    root,
                    policy=policy,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
            else:
                result = run_verification_queue(
                    root,
                    policy=policy,
                    dry_run=args.dry_run,
                    smoke=args.smoke,
                    resume_only=args.resume,
                    evaluate_only=args.evaluate_only,
                    models_base=args.models_dir,
                    results_base=args.results_dir,
                )
        except KeyboardInterrupt:
            print("Verification interrupted cleanly at epoch boundary.", file=sys.stderr)
            return 130
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0

    if args.status:
        print(json.dumps(_print_status(root, args.results_dir, run_tag=args.run_tag), indent=2))
        return 0

    from seedra.training.campaign import run_queue

    policy = _policy_from_args(args)
    try:
        result = run_queue(
            root,
            model_keys=args.model,
            policy=policy,
            dry_run=args.dry_run,
            smoke=args.smoke,
            resume_only=args.resume,
            evaluate_only=args.evaluate_only,
            models_base=args.models_dir,
            results_base=args.results_dir,
            run_tag=args.run_tag,
        )
    except KeyboardInterrupt:
        print("Training interrupted cleanly at epoch boundary.", file=sys.stderr)
        return 130
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
