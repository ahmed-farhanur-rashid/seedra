"""Train one model or inspect its fully resolved configuration."""

from seedra.arguments import configuration, configured, preview, run
from seedra.schema import fingerprint, vocabulary


def fit(args):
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
        resume=args.resume,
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
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--allow-weights", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Pause after a committed epoch")
    return run(parser, fit, argv)


if __name__ == "__main__":
    raise SystemExit(main())
