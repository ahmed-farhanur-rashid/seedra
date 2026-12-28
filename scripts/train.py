"""Train, resume, preview, or check status for SEEDRA models and suites.

Examples:
  python scripts/train.py
  python scripts/train.py --model A6 --view cropped
  python scripts/train.py --model maxvit_base --view segmented
  python scripts/train.py --stage proposed
  python scripts/train.py --all
  python scripts/train.py --status
  python scripts/train.py --resume RUN_ID
  python scripts/train.py --all --dry-run
"""

import argparse
import fcntl
import os
import time
from pathlib import Path

from _dashboard import use_dashboard
from filelock import FileLock

from seedra.arguments import project, run
from seedra.config import load
from seedra.models.registry import ENCODERS
from seedra.schema import confined, fingerprint, vocabulary

VARIANTS = frozenset({"A0", "A1", "A2", "A3", "A4", "A5", "A6"})


def _is_lock_active(lock_path: Path) -> bool:
    """Non-destructive read-only probe of a run writer lock."""
    if not lock_path.is_file():
        return False
    fd = os.open(lock_path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _status_entries(root):
    from seedra.training import runs
    from seedra.training.matrix import status

    entries = []
    for entry in status(root):
        run_dir, _, cfg = runs.get(root, entry["id"])
        active = entry["status"] == "running" and _is_lock_active(run_dir / ".writer.lock")
        variant = cfg.model.variant
        if cfg.model.remove:
            variant = f"{variant}-{'-'.join(cfg.model.remove)}"
        entries.append(
            {
                **entry,
                "variant": variant,
                "saved_epoch": entry["epochs"],
                "active": active,
                "resumable": False if active else entry["resumable"],
            }
        )
    return entries


def _ensure_local_weights(root, cfg):
    if not cfg.model.pretrained:
        return
    tag = ENCODERS[cfg.model.name].weights
    directory = confined(root, "outputs/pretrained/" + tag)
    if (
        not (directory / "model.safetensors").is_file()
        or not (directory / "provenance.json").is_file()
    ):
        raise ValueError(
            f"missing local weights for {cfg.model.name} ({tag}); "
            f"run: python scripts/fetch_encoder.py --model {cfg.model.name}"
        )


def _context_for_config(root, cfg_dump):
    from seedra.training.matrix import experiments

    try:
        base = load(root)
        spec = experiments(root)
        for label, stage, cfg in spec.rows(base, "staged"):
            if cfg.model_dump() == cfg_dump:
                return {"stage": stage, "label": label}
    except (OSError, ValueError):
        pass
    return None


def _select_scheduled(root, args):
    from seedra.training.matrix import experiments

    menu = args.menu or "staged"
    base = load(root)
    spec = experiments(root)
    rows = spec.rows(base, menu)

    if args.model is not None:
        if args.model in VARIANTS:
            rows = [r for r in rows if r[2].model.variant == args.model and not r[2].model.remove]
        elif args.model in ENCODERS:
            rows = [r for r in rows if r[2].model.name == args.model and not r[2].model.remove]
        else:
            raise ValueError(f"unknown model or variant {args.model!r}")
    if args.view is not None:
        rows = [r for r in rows if r[2].data.view == args.view]
    if args.stage is not None:
        rows = [r for r in rows if r[1] == args.stage]
    if args.label:
        wanted = set(args.label)
        rows = [r for r in rows if r[0] in wanted]
        missing = wanted - {r[0] for r in rows}
        if missing:
            raise ValueError(f"no matching suite entries for labels: {', '.join(sorted(missing))}")
    if not rows:
        raise ValueError("no matching suite entries for requested filters")
    if (args.model is not None or args.view is not None) and len(rows) > 1:
        labels = ", ".join(r[0] for r in rows)
        raise ValueError(f"ambiguous selection ({len(rows)} matches): {labels}")
    return spec, menu, rows


def _preview_rows(root, spec, rows, exclude_completed=False):
    from seedra.training.engine import train

    completed = (
        {r["fingerprint"] for r in _status_entries(root) if r["status"] == "completed"}
        if exclude_completed
        else set()
    )
    planned = []
    skipped = 0
    for label, stage, cfg in rows:
        preview = train(root, cfg, dry=True)
        if preview["fingerprint"] in completed:
            skipped += 1
            continue
        planned.append(
            dict(
                preview,
                label=label,
                stage=stage,
                seed=cfg.training.seed,
                model=cfg.model.name,
                variant=cfg.model.variant,
                view=cfg.data.view,
                batch=cfg.training.batch,
                resolution=cfg.data.size,
                conditional=stage == "confirmation",
                configuration=cfg.model_dump(),
            )
        )
    return {
        "max_seconds": spec.max_seconds,
        "full_training_runs": len(planned),
        "optimization_trials": 0,
        "skipped_completed": skipped,
        "runs": planned,
    }


def _check_single_existing(root, cfg, preview):
    fp = preview["fingerprint"]
    matches = [r for r in _status_entries(root) if r["fingerprint"] == fp]
    active = next((r for r in reversed(matches) if r["active"]), None)
    if active:
        raise ValueError(
            f"matching run {active['id']} is already active (saved epoch {active['saved_epoch']})"
        )
    completed = next((r for r in matches if r["status"] == "completed"), None)
    if completed:
        return {
            "id": completed["id"],
            "status": "already completed",
            "checkpoint": f"models/{cfg.model.name}/{completed['id']}/best.pt",
        }
    resumable = next((r for r in reversed(matches) if r["resumable"]), None)
    if resumable:
        raise ValueError(
            f"matching run {resumable['id']} is {resumable['status']} "
            f"(saved epoch {resumable['saved_epoch']}); resume with: "
            f"python scripts/train.py --resume {resumable['id']}"
        )
    return None


def _run_suite(root, spec, jobs, stop_after=None):
    from seedra.training.engine import train

    if stop_after is not None and len(jobs) > 1:
        raise ValueError("--stop-after applies only to a single run")
    lockdir = confined(root, "outputs/suites")
    lockdir.mkdir(parents=True, exist_ok=True)
    results = []
    with FileLock(
        str(lockdir / (fingerprint(spec.model_dump(exclude_unset=True)) + ".lock")), timeout=0
    ):
        existing = _status_entries(root)
        by_fp = {}
        for entry in existing:
            by_fp.setdefault(entry["fingerprint"], []).append(entry)
        deadline = time.monotonic() + spec.max_seconds
        previews = [(label, stage, cfg, train(root, cfg, dry=True)) for label, stage, cfg in jobs]
        for label, _, _, preview in previews:
            active = next(
                (r for r in reversed(by_fp.get(preview["fingerprint"], [])) if r["active"]), None
            )
            if active:
                raise ValueError(
                    f"matching run {active['id']} for {label} is already active "
                    f"(saved epoch {active['saved_epoch']})"
                )
        total = len(previews)
        for index, (label, stage, cfg, preview) in enumerate(previews, 1):
            matches = by_fp.get(preview["fingerprint"], [])
            done = next((r for r in matches if r["status"] == "completed"), None)
            if done:
                results.append(
                    {
                        "id": done["id"],
                        "label": label,
                        "status": "already completed",
                    }
                )
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("matrix time cap reached")
            resumable = next((r for r in reversed(matches) if r["resumable"]), None)
            ctx = {"stage": stage, "label": label, "suite_index": index, "suite_total": total}
            if resumable:
                with use_dashboard():
                    out = train(
                        root,
                        cfg,
                        resume=resumable["id"],
                        deadline=deadline,
                        stop_after=stop_after,
                        context=ctx,
                    )
            else:
                _ensure_local_weights(root, cfg)
                with use_dashboard():
                    out = train(
                        root,
                        cfg,
                        allow_weights=cfg.model.pretrained,
                        deadline=deadline,
                        stop_after=stop_after,
                        context=ctx,
                    )
            results.append(dict(out, label=label))
    return results


def fit(args):
    from seedra.training import runs
    from seedra.training.engine import resume_run, train

    if args.rgb_campaign:
        if any(
            (
                args.status,
                args.run_id,
                args.show_config,
                args.set,
                args.all,
                args.stage,
                args.label,
                args.model,
                args.view,
                args.menu,
                args.stop_after,
            )
        ):
            raise ValueError("--rgb-campaign accepts only --only, --dry-run, --smoke, --resume")
        from _rgb_seedra.campaign import run_campaign

        return run_campaign(
            args.root,
            only=args.only,
            dry_run=args.dry_run,
            smoke=args.smoke,
            resume_arg=args.resume,
        )
    if args.only is not None or args.smoke:
        raise ValueError("--only and --smoke require --rgb-campaign")

    if args.status:
        if (
            args.all
            or args.stage
            or args.label
            or args.model
            or args.view
            or args.menu
            or args.resume
            or args.run_id
            or args.show_config
            or args.set
            or args.stop_after
        ):
            raise ValueError("--status cannot be combined with other selection flags")
        return _status_entries(args.root)

    if args.run_id:
        if (
            not args.show_config
            or args.set
            or args.resume
            or args.all
            or args.stage
            or args.label
            or args.model
            or args.view
            or args.menu
        ):
            raise ValueError("use --run-id only with --show-config and no overrides")
        _, meta, cfg = runs.get(args.root, args.run_id)
        return {
            "id": meta["id"],
            "configuration": cfg.model_dump(),
            "run_fingerprint": meta["fingerprint"],
        }

    if args.resume:
        if args.resume == "auto":
            raise ValueError("--resume requires RUN_ID outside --rgb-campaign")
        if (
            args.set
            or args.show_config
            or args.stop_after
            or args.all
            or args.stage
            or args.label
            or args.model
            or args.view
            or args.menu
        ):
            raise ValueError("--resume uses the saved configuration and checkpoint")
        run_dir, meta, cfg = runs.get(args.root, args.resume)
        if _is_lock_active(run_dir / ".writer.lock"):
            raise ValueError(f"run {args.resume} is currently active")
        if args.dry_run:
            return resume_run(args.root, args.resume, dry=True)
        ctx = _context_for_config(args.root, meta["identity"]["config"])
        with use_dashboard():
            return train(args.root, cfg, resume=args.resume, context=ctx)

    scheduled_mode = any(
        (
            args.all,
            args.stage is not None,
            bool(args.label),
            args.model is not None,
            args.view is not None,
            args.menu is not None,
        )
    )
    if args.all and any(
        (
            args.stage is not None,
            bool(args.label),
            args.model is not None,
            args.view is not None,
            args.stop_after is not None,
        )
    ):
        raise ValueError(
            "--all cannot be combined with --stage, --label, --model, --view, or --stop-after"
        )
    if scheduled_mode and args.set:
        raise ValueError("--set cannot be used with scheduled selection flags")
    if scheduled_mode and args.show_config:
        raise ValueError("--show-config cannot be combined with scheduled selection flags")

    if scheduled_mode:
        spec, _, rows = _select_scheduled(args.root, args)
        if args.dry_run:
            return _preview_rows(args.root, spec, rows, exclude_completed=args.exclude_completed)
        for _, stage, _ in rows:
            if stage == "confirmation" and args.stage != "confirmation":
                raise ValueError("conditional repeats require explicit --stage confirmation")
        if len(rows) == 1:
            label, stage, cfg = rows[0]
            preview = train(args.root, cfg, dry=True)
            done = _check_single_existing(args.root, cfg, preview)
            if done is not None:
                return done
            _ensure_local_weights(args.root, cfg)
            with use_dashboard():
                return train(
                    args.root,
                    cfg,
                    allow_weights=cfg.model.pretrained,
                    stop_after=args.stop_after,
                    context={"stage": stage, "label": label},
                )
        return _run_suite(args.root, spec, rows, stop_after=args.stop_after)

    cfg = load(args.root, overrides=args.set)
    if args.show_config:
        values = cfg.model_dump()
        return {
            "configuration": values,
            "fingerprint": fingerprint(values),
            "labels": vocabulary(cfg.model.attributes),
            "root": str(args.root),
        }
    preview = train(args.root, cfg, dry=True)
    if args.dry_run:
        return preview
    done = _check_single_existing(args.root, cfg, preview)
    if done is not None:
        return done
    _ensure_local_weights(args.root, cfg)
    ctx = _context_for_config(args.root, cfg.model_dump())
    with use_dashboard():
        return train(
            args.root,
            cfg,
            allow_weights=cfg.model.pretrained,
            stop_after=args.stop_after,
            context=ctx,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    project(parser)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Override study setting (single run only)",
    )
    parser.add_argument("--model", help="Scheduled variant (A0–A6) or encoder name")
    parser.add_argument(
        "--view", choices=("uncropped", "cropped", "segmented"), help="Scheduled input view"
    )
    parser.add_argument("--stage", help="Run all rows in a named stage")
    parser.add_argument("--label", action="append", default=[], help="Exact scheduled row label")
    parser.add_argument("--all", action="store_true", help="Run all 39 scheduled configurations")
    parser.add_argument(
        "--menu",
        choices=("staged", "available"),
        default=None,
        help="Schedule menu (default: staged)",
    )
    parser.add_argument(
        "--exclude-completed", action="store_true", help="Omit completed rows from dry-run preview"
    )
    parser.add_argument(
        "--status", action="store_true", help="List runs, saved epoch, status, and resumability"
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="RUN_ID",
        help="Resume one run (or campaign rows)",
    )
    parser.add_argument(
        "--rgb-campaign", action="store_true", help="Run the 6-row RGB-only SEEDRA study"
    )
    parser.add_argument("--only", type=int, choices=range(1, 7), help="Single RGB campaign row 1-6")
    parser.add_argument(
        "--smoke", action="store_true", help="Scratch smoke test for --rgb-campaign"
    )
    parser.add_argument(
        "--show-config", action="store_true", help="Validate settings without opening the dataset"
    )
    parser.add_argument("--run-id", help="Inspect saved settings with --show-config")
    parser.add_argument("--stop-after", type=int, help="Pause after a committed epoch")
    parser.add_argument("--dry-run", action="store_true", help="Preview without running")
    return run(parser, fit, argv)


if __name__ == "__main__":
    raise SystemExit(main())
