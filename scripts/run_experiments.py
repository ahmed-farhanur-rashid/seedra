"""Preview or execute a sequential experiment matrix, or list run status."""

import argparse

from seedra.arguments import approval, project, run


def experiments(args):
    from seedra.training.matrix import matrix, status

    if args.status:
        if args.execute_approved_spec:
            raise ValueError("status cannot execute a matrix")
        return status(args.root)
    return matrix(
        args.root,
        args.spec,
        args.execute_approved_spec,
        args.allow_weights,
        args.stage,
        args.label,
        args.exclude_completed,
        args.set,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    project(parser)
    parser.add_argument("--status", action="store_true", help="List local runs and recovery state")
    parser.add_argument("--spec", default="configs/experiments/staged.yaml")
    parser.add_argument("--allow-weights", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--exclude-completed", action="store_true")
    parser.add_argument("--stage", help="Only run the named suite stage")
    approval(parser)
    return run(parser, experiments, argv)


if __name__ == "__main__":
    raise SystemExit(main())
