"""RGB-only-inference Revised SEEDRA study (isolated outside locked src/ and configs/)."""

from __future__ import annotations

from pathlib import Path

from seedra.schema import file_hash, fingerprint


def code_digest(root: Path | None = None) -> str:
    """Canonical SHA-256 fingerprint of all RGB-SEEDRA study modules and entry points."""
    base = Path(__file__).resolve().parent if root is None else Path(root) / "scripts/_rgb_seedra"
    scripts_dir = base.parent
    files: dict[str, str] = {}
    for path in sorted(base.glob("*.py")):
        files[f"scripts/_rgb_seedra/{path.name}"] = file_hash(path)
    for name in ("train.py", "train_seedra.sh"):
        cand = scripts_dir / name
        if cand.is_file():
            files[f"scripts/{name}"] = file_hash(cand)
    return fingerprint(files)
