"""Freeze a native preprocessing protocol or build its recoverable PNG cache."""

import argparse

from seedra.arguments import configuration, preview, run, workers
from seedra.config import options


def preprocess(args):
    from seedra.data.offline import freeze, process

    cfg = configuration(args)
    if args.operation == "freeze":
        return freeze(args.root, cfg, args.dry_run, args.device, args.authorization)
    return process(
        args.root, cfg, "build", args.workers, args.device, args.dry_run, args.sample_per_class
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for operation in ("freeze", "build"):
        sub = commands.add_parser(operation)
        options(sub)
        preview(sub)
        workers(sub)
        if operation == "freeze":
            sub.add_argument("--authorization", choices=("research_v2",))
        else:
            sub.add_argument(
                "--sample-per-class",
                type=int,
                help="Training-only storage sample, without publishing a complete index",
            )
    return run(parser, preprocess, argv)


if __name__ == "__main__":
    raise SystemExit(main())
