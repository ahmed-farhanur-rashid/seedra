import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from seedra.config import Config
from seedra.schema import vocabulary


def fixture_project(root, per_class=5):
    (root / "configs").mkdir()
    (root / "configs/default.yaml").write_text("{}")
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
