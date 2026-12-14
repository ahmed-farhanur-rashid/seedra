"""Separate entry point because the historical segmentation CLI is receipt-bound."""

import argparse
import json
from pathlib import Path

from . import regression, reviewer, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for command in ("regression", "propose", "select", "review", "score"):
        p = commands.add_parser(command)
        p.add_argument("--root", type=Path, default=Path.cwd())
        if command == "select":
            p.add_argument(
                "--approve-protocol", required=True, help="Full digest of the approved proposal"
            )
        if command == "review":
            p.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.operation == "review":
        return reviewer.serve(root, args.port)
    if args.operation == "regression":
        result = regression.run(root)
    elif args.operation == "score":
        result = study.score(root)
    else:
        result = study.prepare(root, getattr(args, "approve_protocol", None))
    print(json.dumps(result, indent=2))
