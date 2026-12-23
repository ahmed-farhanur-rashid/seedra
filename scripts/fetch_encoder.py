"""Fetch a single public encoder at an explicit revision and verify its LFS digest."""

import argparse
from pathlib import Path

from seedra.config import load
from seedra.models.pins import PINS
from seedra.models.registry import ENCODERS
from seedra.models.weights import fetch
from seedra.schema import canonical

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("."), type=Path)
    parser.add_argument("--model", choices=list(ENCODERS))
    parser.add_argument("--revision", help="Optional assertion against the configured revision")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    name = args.model or load(root).model.name
    if args.revision and args.revision != PINS[name].revision:
        parser.error("requested checkpoint differs from the encoder pin")
    if args.dry_run:
        print(canonical(dict(model=name, tag=ENCODERS[name].weights, **PINS[name]._asdict())))
    else:
        print(canonical(fetch(root, name, args.revision)))
