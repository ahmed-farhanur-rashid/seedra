"""Check hashes, pixel fidelity and support alignment for the complete native cache."""

from seedra.arguments import configuration, configured, preview, run, workers


def verify(args):
    from seedra.data.offline import process

    return process(
        args.root, configuration(args), "verify", args.workers, args.device, args.dry_run
    )


def main(argv=None):
    parser = configured(__doc__)
    workers(parser)
    preview(parser)
    return run(parser, verify, argv)


if __name__ == "__main__":
    raise SystemExit(main())
