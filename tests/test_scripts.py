"""Direct execution, installed package data, clean scripts/ hygiene, and src/train.py CLI checks."""

import csv
import json
import subprocess
import sys
import zipfile
from importlib.metadata import distribution
from pathlib import Path

import pytest

import seedra
from seedra.data import manifest
from seedra.models.revised_seedra import MODEL_KEYS
from seedra.segmentation.candidates import pins

ROOT = Path(__file__).resolve().parents[1]


def _run_src_train(*args, expected=0):
    result = subprocess.run(
        [sys.executable, str(ROOT / "src/train.py"), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == expected, result.stderr
    return result


def test_installed_package_and_records():
    assert Path(seedra.__file__).resolve() == ROOT / "src/__init__.py"
    assert not distribution("seedra").entry_points
    assert pins()["revision"]
    folder = ROOT / "data/manifests/primary_v1"
    if not folder.is_dir():
        pytest.skip("private inventory unavailable")
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["sample_id_scheme"] == manifest.SAMPLE_ID_SCHEME
    with (folder / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5190
    for row in rows:
        observed = manifest.inspect_row(ROOT, row["relative_path"], {}, False)
        assert observed["sample_id"] == row["sample_id"]


@pytest.mark.parametrize(
    "name",
    [
        "audit_dataset",
        "fetch_encoder",
        "preprocess",
        "verify_dataset",
        "profile",
        "analyze_results",
        "evaluate",
        "tune",
        "segmentation",
        "crop_validation",
    ],
)
def test_standalone_help(name, run_script, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert name + ".py" in run_script(name, "--help").stdout


def test_scripts_directory_sanitized():
    scripts = ROOT / "scripts"
    for removed in (
        "train.py",
        "_dashboard.py",
        "_rgb_seedra",
        "_robustness",
        "train_seedra.sh",
        "robustness.py",
        "robustness.sh",
        "gpu_smoke.py",
        "seedra_smoke.py",
        "synthetic_smoke.py",
        "verify_mask_patch.py",
        "resume.py",
        "run_experiments.py",
    ):
        assert not (scripts / removed).exists(), f"stale script should be removed: {removed}"
    assert (ROOT / "src/train.py").is_file()
    assert (ROOT / "src/training/dashboard.py").is_file()


def test_schedule_requires_approval_and_preserves_default_reporting(run_script):
    for name, operations in [
        ("postprocess", ["curves", "validation"]),
        ("temperature", ["validation", "fit", "assessment"]),
        ("final", ["test"]),
        ("temperature_final", ["test", "calibrated_test"]),
    ]:
        result = run_script(
            "evaluate",
            "--root",
            ROOT,
            "--report",
            name,
            "--run-id",
            "preview",
        )
        assert json.loads(result.stdout)["planned"][0]["operations"] == operations
    invalid = run_script(
        "evaluate",
        "--final-checkpoint",
        "--dry-run",
        "--authorize-test",
        "--run-id",
        "preview",
        expected=2,
    )
    assert "cannot register" in invalid.stderr


def test_profile_preview(run_script):
    result = run_script("profile", "--root", ROOT, "--training", "--dry-run")
    response = json.loads(result.stdout)
    assert response["training"] and not response["writes"]
    assert response["configuration"]["model"]["variant"] == "A6"


def test_standard_profiler_import_from_scripts():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import cProfile, profile; assert profile.Profile and cProfile.Profile and profile._Utils",
        ],
        check=True,
        cwd=ROOT / "scripts",
    )


def test_source_snapshot_includes_identity_record(tmp_path):
    from seedra.config import Config
    from seedra.training import runs

    cfg = Config()
    identity = runs.identity(cfg, "manifest", "split")
    run, _ = runs.create(tmp_path, cfg, identity)
    with zipfile.ZipFile(run / "source.zip") as snapshot:
        assert (
            snapshot.read("data/records/sample_id_scheme_v1.txt")
            == manifest.SCHEME_RECORD.read_bytes()
        )
        assert json.loads(snapshot.read("segmentation/sam_large.json")) == pins()


def test_pins_and_fetch_encoder_dry_run(run_script):
    from seedra.models.pins import PINS

    result = json.loads(run_script("fetch_encoder", "--root", ROOT, "--dry-run").stdout)
    assert result["model"] == "convnext_dino" and result["sha256"] == PINS["convnext_dino"].sha256
    run_script(
        "fetch_encoder", "--model", "resnet18", "--revision", "wrong", "--dry-run", expected=2
    )


def test_src_train_cli_help_status_and_dry_run():
    help_text = _run_src_train("--help").stdout
    assert "src/train.py" in help_text
    assert "--pilot-224" not in help_text
    for flag in (
        "--model",
        "--no-mixed-views",
        "--no-rotation",
        "--no-brightness",
        "--no-contrast",
        "--no-soft-shadow",
        "--no-colour-jitter",
        "--no-fg-color-norm",
        "--no-grayscale",
        "--no-class-weights",
        "--no-cam",
        "--no-mask-loss",
        "--dry-run",
        "--smoke",
        "--resume",
    ):
        assert flag in help_text

    # Module invocation (`python -m seedra.train`) works identically.
    mod_res = subprocess.run(
        [sys.executable, "-m", "seedra.train", "--status", "--root", str(ROOT)],
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    status_doc = json.loads(mod_res.stdout)
    assert [m["key"] for m in status_doc["models"]] == list(MODEL_KEYS)

    if (ROOT / "data/splits/classification_v4_burst_70_15_15/split.json").is_file():
        all_plan = json.loads(_run_src_train("--root", ROOT, "--dry-run").stdout)
        assert all_plan["writes"] is False
        assert all_plan["campaign"] == "seedra_224_burst_70_15_15_v2"
        assert all_plan["split_version"] == "classification_v4_burst_70_15_15"
        assert all_plan["split_counts"] == {"train": 3535, "val": 757, "test": 758}
        assert all_plan["expected_report"].startswith("results/main/")
        assert all_plan["run_tag"] != "2026-12-29_18-55-01"
        assert all_plan["schedule"]["lr_backbone"] == pytest.approx(2.5e-5)
        assert all_plan["schedule"]["lr_head"] == pytest.approx(5e-4)
        assert all_plan["schedule"]["lr_horizon_epochs"] == 50
        assert all_plan["schedule"]["cam_horizon_epochs"] == 30
        assert [m["key"] for m in all_plan["models"]] == list(MODEL_KEYS)
        assert all(
            m["size"] == 224
            and m["epochs"] == 50
            and m["patience"] == 12
            and m["cam_horizon_epochs"] == 30
            and m["lr_backbone"] == pytest.approx(2.5e-5)
            and m["results_dir"].startswith("results/main/")
            and m["hf_model_dir"].startswith("models/main/")
            for m in all_plan["models"]
        )

        one_plan = json.loads(
            _run_src_train(
                "--root", ROOT, "--model", "seedra", "--no-grayscale", "--no-rotation", "--dry-run"
            ).stdout
        )
        assert [m["key"] for m in one_plan["models"]] == ["seedra"]
        assert one_plan["training_policy"]["augment"]["grayscale"] is False
        assert one_plan["training_policy"]["augment"]["rotation"] is False
        assert one_plan["training_policy"]["augment"]["brightness"] is True


def test_main_run_timestamped_non_overwrite(tmp_path):
    from seedra.training.campaign import resolve_main_bases

    m1, r1, t1 = resolve_main_bases(tmp_path, prefer_latest=False)
    assert t1 is not None and r1 == tmp_path / "results/main" / t1
    assert m1 == tmp_path / "models/main" / t1
    # Simulate an existing run occupying t1 -> fresh run gets a non-colliding tag!
    r1.mkdir(parents=True)
    m2, r2, t2 = resolve_main_bases(tmp_path, prefer_latest=False)
    assert t2 != t1 and r2 != r1 and m2 != m1
    # prefer_latest=True (--status / --resume / --evaluate-only) selects the existing folder
    _, r_lat, t_lat = resolve_main_bases(tmp_path, prefer_latest=True)
    assert t_lat == t1 and r_lat == r1
