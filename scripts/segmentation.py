"""Manage the development-only segmentation benchmark and blinded review."""

import argparse

from seedra.arguments import project, run
from seedra.segmentation.workflow import benchmark_task


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    segment = parser.add_subparsers(dest="operation", required=True)
    for name in (
        "prepare",
        "fetch-sam",
        "fetch-large",
        "candidates",
        "optimize",
        "preview",
        "predict",
        "annotate",
        "status",
        "score",
        "select",
        "failures",
    ):
        item = segment.add_parser(name)
        project(item)
        item.add_argument("--dry-run", action="store_true")
        if name in ("predict", "candidates"):
            item.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "annotate":
            item.add_argument("--port", type=int, default=8765)
            item.add_argument("--verification", action="store_true")
        if name in ("score", "failures", "candidates"):
            item.add_argument("--role", choices=("tune", "verify"), required=True)
    return run(parser, benchmark_task, argv)


if __name__ == "__main__":
    raise SystemExit(main())
