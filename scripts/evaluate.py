"""Evaluate a checkpoint, predict one development image or schedule approved reports."""

import argparse

from seedra.arguments import approval, project, run


def evaluate(args):
    if args.spec and (args.partition != "val" or args.checkpoint != "best"):
        raise ValueError("a schedule specifies its own operations and checkpoint")
    if args.spec:
        from seedra.evaluation.suite import schedule

        return schedule(
            args.root, args.spec, args.run_id, args.execute_approved_spec, args.authorize_test
        )

    if len(args.run_id) != 1 or args.execute_approved_spec:
        raise ValueError("provide one --run-id, or use --spec for a scheduled report")
    if args.image and (
        args.dry_run or args.authorize_test or args.partition != "val" or args.checkpoint != "best"
    ):
        raise ValueError(
            "single-image prediction uses the best checkpoint and development images only"
        )
    if args.final_checkpoint and args.dry_run and args.authorize_test:
        raise ValueError("a preview cannot register test access")
    rid = args.run_id[0]
    if args.final_checkpoint:
        from seedra.data.holdout import allow_checkpoint

        return allow_checkpoint(args.root, rid, args.checkpoint, args.authorize_test)

    from seedra.evaluation import report

    if args.image:
        return report.predict(args.root, rid, args.image)
    if args.dry_run:
        return report.preview_evaluation(
            args.root, rid, args.partition, args.authorize_test, args.checkpoint
        )
    return report.evaluate(args.root, rid, args.partition, args.authorize_test, args.checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    project(parser)
    parser.add_argument(
        "--run-id", action="append", default=[], help="Repeat only for a scheduled report"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--spec", help="Postprocessing YAML, previewed by default")
    action.add_argument(
        "--final-checkpoint",
        action="store_true",
        help="Preview final checkpoint intent, or register with --authorize-test",
    )
    action.add_argument("--image", help="Predict a single development image")
    parser.add_argument("--partition", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--authorize-test", action="store_true")
    approval(parser)
    return run(parser, evaluate, argv)


if __name__ == "__main__":
    raise SystemExit(main())
