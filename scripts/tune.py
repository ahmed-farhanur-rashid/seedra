"""Preview a bounded development search or execute an approved study."""

from seedra.arguments import approval, configuration, configured, run


def tune(args):
    from seedra.training.search import study

    return study(
        args.root,
        configuration(args),
        args.spec,
        not args.execute_approved_spec,
        args.allow_weights,
    )


def main(argv=None):
    parser = configured(__doc__)
    parser.add_argument("--spec", default="configs/experiments/search.yaml")
    parser.add_argument("--allow-weights", action="store_true")
    approval(parser)
    return run(parser, tune, argv)


if __name__ == "__main__":
    raise SystemExit(main())
