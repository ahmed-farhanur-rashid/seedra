"""Create a new, small synthetic project and exercise the Python scripts end to end."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from seedra.config import Config
from seedra.schema import vocabulary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="New directory, must not exist")
    args = p.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    fixture = Config.model_validate({"data": {"size": 64}, "model": {"name": "mobilenetv2_100"}})
    study = fixture.model_dump(exclude={"model": {"weights_sha256", "weights_revision"}})
    (root / "configs/study.yaml").write_text(json.dumps(study))
    rows = []
    for label_id, (lic, crop, quality) in enumerate(vocabulary()["joint"]):
        for index in range(5):
            rel = f"{lic}/{crop}/{quality}/{index}.png"
            path = root / "data/raw" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (48, 32), (28, 28, 28))
            draw = ImageDraw.Draw(img)
            draw.ellipse(
                (8, 5, 40, 26),
                fill=(
                    50 + 110 * (lic == "licensed"),
                    60 + 130 * (crop == "usta"),
                    65 + 110 * (quality == "good"),
                ),
            )
            img.putpixel((10, 10), (label_id, index, 0))
            img.save(path)
            rows.append(
                {"relative_path": rel, "license_type": lic, "crop_type": crop, "quality": quality}
            )
    with (root / "data/dataset.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    def script(name, *args):
        path = Path(__file__).with_name(name + ".py")
        return json.loads(
            subprocess.check_output([sys.executable, path, *args, "--root", root], text=True)
        )

    script("audit_dataset")
    script("audit_dataset", "split")
    run = script("train")
    result = script("evaluate", "--run-id", run["id"])
    print(json.dumps({"root": str(root), "run": run, "validation": result}, indent=2))


if __name__ == "__main__":
    main()
