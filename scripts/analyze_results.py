"""Summarize development runs, inspect errors and compare cached predictions."""

import argparse

from seedra.arguments import approval, configuration, project, run
from seedra.config import options


def analyze(args):
    root = args.root
    if args.operation == "stage-results":
        from seedra.evaluation.stages import collect

        return collect(root, args.menu, args.stage, args.label, args.execute_approved_spec)
    if args.operation == "curves":
        from seedra.evaluation.curves import curves

        return curves(root, args.run_id)
    if args.operation == "calibrate":
        from seedra.evaluation.temperature import calibration_job

        return calibration_job(
            root, args.validation, args.apply_to, authorize_test=args.authorize_test
        )
    if args.operation == "compare":
        from seedra.evaluation.report import compare

        return compare(root, args.left, args.right, args.vary)
    if args.operation == "controls":
        from seedra.evaluation.controls import controls

        return controls(root, configuration(args))
    from seedra.evaluation.diagnostics import classical, inspect_errors

    if args.operation == "classical":
        return classical(root, configuration(args), args.kind)
    return inspect_errors(root, args.run_id, args.limit, args.cam)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    stages = commands.add_parser(
        "stage-results", help="Collect raw validation reports for exact matrix identities"
    )
    project(stages)
    stages.add_argument("--menu", choices=("staged", "available"), default="staged")
    stages.add_argument("--stage", action="append", default=[])
    stages.add_argument("--label", action="append", default=[])
    approval(stages)
    for name in ("curves", "errors"):
        task = commands.add_parser(name)
        project(task)
        task.add_argument("--run-id", required=True)
        if name == "errors":
            task.add_argument("--limit", type=int, default=8)
            task.add_argument("--cam", action="store_true")
    cal = commands.add_parser(
        "calibrate", help="Fit on development validation logits or apply an existing fit"
    )
    project(cal)
    cal.add_argument("--validation", required=True)
    cal.add_argument("--apply-to")
    cal.add_argument("--authorize-test", action="store_true")
    compare = commands.add_parser("compare", help="Paired development comparisons by seed")
    project(compare)
    compare.add_argument("--left", nargs="+", required=True)
    compare.add_argument("--right", nargs="+", required=True)
    compare.add_argument(
        "--vary", action="append", choices=("view", "size", "background_descriptors"), default=[]
    )
    options(commands.add_parser("controls"))
    baseline = commands.add_parser("classical")
    options(baseline)
    baseline.add_argument("--kind", choices=("color", "morphology_texture"), required=True)
    return run(parser, analyze, argv)


if __name__ == "__main__":
    raise SystemExit(main())
