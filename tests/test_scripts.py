"""Direct execution, installed package data and non-executing safety checks."""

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
from seedra.segmentation.candidates import pins

ROOT = Path(__file__).resolve().parents[1]


def test_installed_package_and_records():
    assert Path(seedra.__file__).resolve() == ROOT / "src/__init__.py"
    assert not distribution("seedra").entry_points
    assert pins()["revision"]
    folder = ROOT / "data/manifests/primary_v1"
    if not folder.is_dir():
        pytest.skip("private inventory unavailable")
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["sample_id_scheme"] == manifest.SAMPLE_ID_SCHEME
    # Recompute UUIDs without opening any photographs.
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
        "train",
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


def test_old_training_wrappers_removed():
    scripts = ROOT / "scripts"
    assert not (scripts / "resume.py").exists()
    assert not (scripts / "run_experiments.py").exists()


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


def test_profile_preview_and_recovery_guards(run_script, tmp_path):
    result = run_script(
        "profile",
        "--root",
        ROOT,
        "--training",
        "--dry-run",
    )
    response = json.loads(result.stdout)
    assert response["training"] and not response["writes"]
    assert response["configuration"]["model"]["variant"] == "A6"
    assert json.loads(run_script("train", "--root", tmp_path, "--status").stdout) == []
    run_script("train", "--root", tmp_path, "--resume", "missing", "--dry-run", expected=2)
    assert not (tmp_path / "outputs").exists()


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


def test_pins_and_scheduled_override_denial(run_script):
    from seedra.models.pins import PINS

    result = json.loads(run_script("fetch_encoder", "--root", ROOT, "--dry-run").stdout)
    assert result["model"] == "convnext_dino" and result["sha256"] == PINS["convnext_dino"].sha256
    run_script(
        "fetch_encoder", "--model", "resnet18", "--revision", "wrong", "--dry-run", expected=2
    )
    run_script("train", "--all", "--set", "training.lr=0.001", "--dry-run", expected=2)


def test_train_cli_selection_and_help(run_script):
    help_text = run_script("train", "--help").stdout
    assert "Examples:" in help_text
    assert "--model A6 --view cropped" in help_text
    assert "--all" in help_text
    assert "--resume RUN_ID" in help_text
    assert len(help_text.splitlines()) < 45

    if (ROOT / "data/splits/classification_v2/split.csv").exists():
        all_plan = json.loads(run_script("train", "--root", ROOT, "--all", "--dry-run").stdout)
        runs = all_plan["runs"]
        assert all_plan["full_training_runs"] == 39
        assert len({r["fingerprint"] for r in runs}) == 39
        from collections import Counter

        assert Counter(r["view"] for r in runs) == {"uncropped": 13, "cropped": 13, "segmented": 13}
        assert all(r["resolution"] == 512 and r["seed"] == 42 for r in runs)
        assert not any(r["conditional"] for r in runs)

        a6_crop = json.loads(
            run_script(
                "train", "--root", ROOT, "--model", "A6", "--view", "cropped", "--dry-run"
            ).stdout
        )
        assert a6_crop["full_training_runs"] == 1
        assert a6_crop["runs"][0]["label"] == "convnext_dino-A6-cropped-512"
        assert a6_crop["runs"][0]["configuration"]["model"]["remove"] == []

        maxvit = json.loads(
            run_script(
                "train",
                "--root",
                ROOT,
                "--model",
                "maxvit_base",
                "--view",
                "segmented",
                "--dry-run",
            ).stdout
        )
        assert maxvit["full_training_runs"] == 1
        assert maxvit["runs"][0]["label"] == "maxvit_base-A0-segmented-512"

        proposed = json.loads(
            run_script("train", "--root", ROOT, "--stage", "proposed", "--dry-run").stdout
        )
        assert proposed["full_training_runs"] == 3

        removal = json.loads(
            run_script(
                "train",
                "--root",
                ROOT,
                "--label",
                "convnext_dino-A6-segmented-512-minus-d",
                "--dry-run",
            ).stdout
        )
        assert removal["full_training_runs"] == 1
        assert removal["runs"][0]["configuration"]["model"]["remove"] == ["D"]

    for bad_args in (
        ("--model", "A6"),
        ("--model", "A0", "--view", "segmented"),
        ("--model", "convnext_dino", "--view", "segmented"),
        ("--view", "cropped"),
        ("--all", "--stage", "proposed"),
    ):
        err = run_script("train", "--root", ROOT, *bad_args, "--dry-run", expected=2).stderr
        assert err.strip()


def test_train_cli_missing_weights_message(project, run_script):
    from conftest import write_study

    from seedra.models.pins import PINS

    root, _ = project
    pin = PINS["convnext_v2"]
    write_study(
        root,
        data={"size": 224},
        model={
            "name": "convnext_v2",
            "pretrained": True,
            "variant": "A0",
            "weights_revision": pin.revision,
            "weights_sha256": pin.sha256,
        },
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 4,
            "accumulation": 2,
            "epochs": 1,
            "backbone_lr": 5e-5,
        },
    )
    from seedra.config import load
    from seedra.data.manifest import audit
    from seedra.data.splits import make_split

    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    result = run_script("train", "--root", root, expected=2)
    assert "python scripts/fetch_encoder.py --model convnext_v2" in result.stderr
    assert not (root / "outputs/pretrained").exists()


def test_train_cli_no_duplicate_resume_parity_and_suite(project, run_script):
    import torch
    import yaml
    from conftest import write_study
    from filelock import FileLock

    from seedra.config import load
    from seedra.data.manifest import audit
    from seedra.data.splits import make_split
    from seedra.models.classifier import Classifier
    from seedra.training import runs as run_store

    root, _ = project
    write_study(
        root,
        data={"size": 64, "flip_h": 0.0, "flip_v": 0.0, "rotation": 0.0},
        model={"name": "mobilenetv2_100", "mode": "multi_task"},
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 8,
            "accumulation": 1,
            "workers": 0,
            "epochs": 2,
            "patience": 2,
        },
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)

    # Single run with stop-after=1 -> re-launching refuses duplicate and prints --resume cmd.
    paused = json.loads(run_script("train", "--root", root, "--stop-after", "1").stdout)
    assert paused["status"] == "interrupted"
    dup = run_script("train", "--root", root, expected=2)
    assert f"python scripts/train.py --resume {paused['id']}" in dup.stderr

    # Status reports saved_epoch, variant, resumable=True, active=False.
    st = json.loads(run_script("train", "--root", root, "--status").stdout)
    assert len(st) == 1
    assert st[0]["saved_epoch"] == 1 and st[0]["resumable"] and not st[0]["active"]
    assert st[0]["variant"] == "A0"

    # Active lock refuses both single re-launch and --resume.
    run_dir, meta, _ = run_store.get(root, paused["id"])
    run_store.state(run_dir, "running")
    with FileLock(str(run_dir / ".writer.lock"), timeout=0):
        st_active = json.loads(run_script("train", "--root", root, "--status").stdout)
        assert st_active[0]["active"] and not st_active[0]["resumable"]
        run_script("train", "--root", root, expected=2)
        run_script("train", "--root", root, "--resume", paused["id"], expected=2)
    run_store.state(run_dir, "interrupted", reason="test")

    # Resume completes and matches uninterrupted checkpoint weights identically.
    resumed = json.loads(run_script("train", "--root", root, "--resume", paused["id"]).stdout)
    assert resumed["status"] == "completed" and resumed["id"] == paused["id"]

    # Repeating completed single run returns already completed with no new run directory.
    again = json.loads(run_script("train", "--root", root).stdout)
    assert again["status"] == "already completed" and again["id"] == paused["id"]
    assert len(list((root / "outputs/runs").iterdir())) == 1

    # Compare resumed vs fresh uninterrupted run in a separate root.
    from conftest import fixture_project

    ref_root = root.parent / "ref_uninterrupted"
    ref_root.mkdir()
    fixture_project(ref_root)
    write_study(
        ref_root,
        data={"size": 64, "flip_h": 0.0, "flip_v": 0.0, "rotation": 0.0},
        model={"name": "mobilenetv2_100", "mode": "multi_task"},
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 8,
            "accumulation": 1,
            "workers": 0,
            "epochs": 2,
            "patience": 2,
        },
    )
    ref_cfg = load(ref_root)
    audit(ref_root, ref_cfg)
    make_split(ref_root, ref_cfg)
    ref_done = json.loads(run_script("train", "--root", ref_root).stdout)
    _, ref_meta, _ = run_store.get(ref_root, ref_done["id"])
    m_res = Classifier(cfg).eval()
    m_ref = Classifier(ref_cfg).eval()
    run_store.load_checkpoint(root, meta, "last", m_res)
    run_store.load_checkpoint(ref_root, ref_meta, "last", m_ref)
    x = torch.randn(2, 3, 64, 64)
    assert torch.equal(m_res(x)["license_status"], m_ref(x)["license_status"])

    # Suite repeat skips completed row and resumes interrupted second row.
    base_plan = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
    plan = {
        "max_seconds": 60,
        "max_runs": 2,
        "available_max_runs": 1,
        "staged": {
            "main": {
                "row_one": {
                    "encoder": "mobilenetv2_100",
                    "variant": "A0",
                    "view": "rgb",
                    "size": 64,
                },
                "row_two": {"encoder": "resnet18", "variant": "A0", "view": "rgb", "size": 64},
            }
        },
        "available": {},
        "search": base_plan["search"],
    }
    (root / "configs/experiments.yaml").write_text(yaml.safe_dump(plan))
    p2 = json.loads(
        run_script("train", "--root", root, "--label", "row_two", "--stop-after", "1").stdout
    )
    assert p2["status"] == "interrupted"
    suite_out = json.loads(run_script("train", "--root", root, "--stage", "main").stdout)
    assert [r["status"] for r in suite_out] == ["already completed", "completed"]
    assert [r["id"] for r in suite_out] == [paused["id"], p2["id"]]
