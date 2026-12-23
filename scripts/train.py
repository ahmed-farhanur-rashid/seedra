"""Train one model or inspect its fully resolved configuration."""

from seedra.arguments import configuration, configured, preview, run
from seedra.schema import fingerprint, vocabulary


def fit(args):
    if args.run_id:
        if not args.show_config or args.set or args.resume:
            raise ValueError("use --run-id only with --show-config and no overrides")
        from seedra.training.runs import get

        _, meta, cfg = get(args.root, args.run_id)
        return {
            "id": meta["id"],
            "configuration": cfg.model_dump(),
            "run_fingerprint": meta["fingerprint"],
        }
    if args.resume:
        if args.set or args.show_config or args.stop_after or args.allow_weights:
            raise ValueError("resume uses the saved configuration and checkpoint")
        from seedra.training.engine import resume_run

        return resume_run(args.root, args.resume, args.dry_run)
    cfg = configuration(args)
    if args.show_config:
        values = cfg.model_dump()
        return {
            "configuration": values,
            "fingerprint": fingerprint(values),
            "labels": vocabulary(cfg.model.attributes),
            "root": str(args.root),
        }

    from seedra.training.engine import train

    return train(
        args.root,
        cfg,
        dry=args.dry_run,
        allow_weights=args.allow_weights,
        stop_after=args.stop_after,
    )


def main(argv=None):
    parser = configured(__doc__)
    preview(parser)
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Validate settings only, without opening the dataset",
    )
    parser.add_argument("--run-id", help="Inspect saved settings with --show-config")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--allow-weights", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Pause after a committed epoch")
    return run(parser, fit, argv)


if __name__ == "__main__":
    raise SystemExit(main())
