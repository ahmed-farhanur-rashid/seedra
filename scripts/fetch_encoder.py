"""Fetch a single public encoder at an explicit revision and verify its LFS digest."""

import argparse
from pathlib import Path

from seedra.models.registry import ENCODERS
from seedra.models.weights import fetch
from seedra.schema import canonical

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=list(ENCODERS))
    parser.add_argument("--revision", help="Optional assertion against the configured revision")
    args = parser.parse_args()
    print(canonical(fetch(args.root.resolve(), args.model, args.revision)))
