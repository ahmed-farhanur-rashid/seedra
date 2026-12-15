"""Common argument groups and JSON output for the standalone research scripts."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from .config import load, options


def project(parser):
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root (default: .)")


def configured(description):
    parser = argparse.ArgumentParser(description=description)
    options(parser)
    return parser


def configuration(args):
    return load(args.root, args.model_preset, args.config, args.set)


def preview(parser):
    parser.add_argument("--dry-run", action="store_true", help="Preview without execution")


def approval(parser):
    mode = parser.add_mutually_exclusive_group()
    preview(mode)
    mode.add_argument(
        "--execute-approved-spec",
        action="store_true",
        help="Execute the reviewed plan (default: preview)",
    )


def workers(parser):
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def run(parser, action, argv=None):
    args = parser.parse_args(argv)
    try:
        args.root = args.root.resolve(strict=True)
        result = action(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (TypeError, ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2
    return 0
