"""SEEDRA robustness study orchestration (lives outside frozen src/ and configs/)."""

from pathlib import Path

from seedra.schema import file_hash, fingerprint


def code_digest(root: Path | None = None) -> str:
    """Compute canonical SHA-256 fingerprint of all robustness launcher and helper files."""
    base = Path(__file__).resolve().parent if root is None else Path(root) / "scripts/_robustness"
    scripts_dir = base.parent
    files: dict[str, str] = {}
    for p in sorted(base.glob("*.py")):
        if p.name == "display.py":
            continue
        files[f"scripts/_robustness/{p.name}"] = file_hash(p)
    for name in ("robustness.py", "robustness.sh"):
        cand = scripts_dir / name
        if cand.is_file():
            files[f"scripts/{name}"] = file_hash(cand)
    return fingerprint(files)
