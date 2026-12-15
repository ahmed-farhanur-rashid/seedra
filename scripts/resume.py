"""Verify or resume a run from its own recorded configuration and latest checkpoint."""

import argparse

from seedra.arguments import preview, project, run


def resume(args):
    from seedra.training.engine import resume_run

    return resume_run(args.root, args.run_id, args.dry_run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    project(parser)
    parser.add_argument("--run-id", required=True)
    preview(parser)
    return run(parser, resume, argv)


if __name__ == "__main__":
    raise SystemExit(main())
