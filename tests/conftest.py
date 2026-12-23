import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from seedra.config import Config
from seedra.schema import vocabulary


def write_study(root, **sections):
    cfg = Config.model_validate(sections)
    values = cfg.model_dump(exclude={"model": {"weights_sha256", "weights_revision"}})
    (root / "configs").mkdir(exist_ok=True)
    (root / "configs/study.yaml").write_text(yaml.safe_dump(values))


def fixture_plan(root, cfg, repeats=()):
    row = {
        "encoder": cfg.model.name,
        "variant": cfg.model.variant,
        "view": cfg.data.view,
        "size": cfg.data.size,
    }
    source = Path(__file__).resolve().parents[1] / "configs/experiments.yaml"
    plan = yaml.safe_load(source.read_text())
    plan.update(
        staged={"main": {"fixture": row}},
        available={},
        max_runs=1 + len(repeats),
        max_seconds=60,
        confirmation={"labels": ["fixture"] if repeats else [], "seeds": list(repeats) or [43]},
    )
    path = root / "configs/experiments.yaml"
    path.write_text(yaml.safe_dump(plan))
    return path


def fixture_project(root, per_class=5):
    write_study(root)
    rows = []
    for j, (lic, crop, quality) in enumerate(vocabulary()["joint"]):
        for i in range(per_class):
            rel = f"{lic}/{crop}/{quality}/{i}.png"
            path = root / "data/raw" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.full((32, 48, 3), 25, dtype=np.uint8)
            pixels[6:27, 8:38] = [(220 if v == "unlicensed" else 50) for v in (lic,)] + [
                200 if crop == "usta" else 75,
                195 if quality == "good" else 55,
            ]
            pixels[10, 10] = [j, i, 125]
            Image.fromarray(pixels).save(path)
            rows.append(
                {"relative_path": rel, "license_type": lic, "crop_type": crop, "quality": quality}
            )
    with (root / "data/dataset.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return Config()


@pytest.fixture
def project(tmp_path):
    return tmp_path, fixture_project(tmp_path)


@pytest.fixture
def run_script():
    scripts = Path(__file__).resolve().parents[1] / "scripts"

    def invoke(name, *args, expected=0):
        result = subprocess.run(
            [sys.executable, scripts / f"{name}.py", *args],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == expected, result.stderr
        return result

    return invoke
