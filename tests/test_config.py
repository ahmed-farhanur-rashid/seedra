import json
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import write_study

from seedra.config import load
from seedra.schema import fingerprint, joint_id, vocabulary

ROOT = Path(__file__).resolve().parents[1]


def test_study(tmp_path, monkeypatch, run_script):
    write_study(tmp_path, training={"batch": 8, "epochs": 3})
    monkeypatch.chdir("/")
    cfg = load(tmp_path, overrides=["training.batch=10"])
    assert (cfg.training.batch, cfg.training.epochs) == (10, 3)
    run_script("train", "--show-config", "--root", tmp_path, "--dry-run")
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    for i, labels in enumerate(vocabulary()["joint"]):
        assert joint_id(labels) == i


def test_only_one_recipe(tmp_path):
    from seedra.models.pins import PINS
    from seedra.models.registry import ENCODERS
    from seedra.training.matrix import experiments

    assert PINS.keys() == ENCODERS.keys()
    assert load(ROOT, overrides=["model.pretrained=false"]).model.weights_revision is None
    with pytest.raises(ValueError, match="duplicate"):
        load(ROOT, overrides=["training.lr=0.1", "training.lr=0.2"])
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs/study.yaml"
    recipe = (ROOT / "configs/study.yaml").read_text()
    for bad in [
        recipe.replace("  lr: 0.0005\n", ""),
        recipe + "  lr: 0.0003\n",
        recipe + "  unknown: 7\n",
        recipe + "model: {}\n",
        "{}",
    ]:
        path.write_text(bad)
        with pytest.raises(ValueError):
            load(tmp_path)
    plan = (ROOT / "configs/experiments.yaml").read_text()
    for bad in [
        plan + "max_runs: 40\n",
        plan.replace("variant: A0", "lr: 0.0003, variant: A0", 1),
        plan.replace("max_runs: 39", "max_runs: 38"),
        plan + "confirmation: {labels: [convnext_dino-A6-segmented-512], seeds: [42]}\n",
        plan + "confirmation: {labels: [missing], seeds: [43]}\n",
        plan + "confirmation: {labels: [convnext_dino-A6-segmented-512]}\n",
    ]:
        (tmp_path / "configs/experiments.yaml").write_text(bad)
        with pytest.raises(ValueError):
            experiments(tmp_path).rows(load(ROOT), "staged")


def test_recipe_edit_and_saved_id(tmp_path, monkeypatch, run_script):
    from seedra.data import offline
    from seedra.evaluation.stages import collect
    from seedra.training import matrix, runs

    folder = tmp_path / "configs"
    folder.mkdir()
    for name in ("study.yaml", "experiments.yaml"):
        shutil.copyfile(ROOT / "configs" / name, folder / name)
    path = folder / "study.yaml"
    old = load(tmp_path)

    def preview(cfg):
        return runs.identity(cfg, "fixture", "split", tmp_path, True)

    monkeypatch.setattr(
        matrix, "train", lambda root, cfg, dry: {"fingerprint": fingerprint(preview(cfg))}
    )
    # Construct a metadata-only completed run. No CUDA access, weights or fit.
    identity = preview(old)
    monkeypatch.setattr(runs, "git_info", dict)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "fixture")
    from seedra.models.registry import ENCODERS

    folder_for_pin = tmp_path / "outputs/pretrained" / ENCODERS[old.model.name].weights
    folder_for_pin.mkdir(parents=True)
    (folder_for_pin / "provenance.json").write_text("{}")
    run, _ = runs.create(tmp_path, old, identity)
    runs.state(run, "completed")
    label = ["convnext_dino-A6-segmented-512"]

    def matched():
        return collect(tmp_path, "staged", ["proposed"], label)["planned"][0]["completed"]

    assert matched() == [run.name]
    source = offline.implementation()
    recipe = yaml.safe_load(path.read_text())
    recipe["training"]["lr"] = 0.0003
    path.write_text(yaml.safe_dump(recipe))
    cfg = load(tmp_path)
    assert cfg.training.lr == 0.0003 and cfg.training.backbone_lr == old.training.backbone_lr
    assert preview(cfg) != identity and matched() == []
    first = matrix.matrix(tmp_path, stage="baseline")["runs"]
    assert len(first) == 3 and all(
        row["configuration"]["training"]["lr"] == 0.0003 for row in first
    )
    direct = json.loads(run_script("train", "--root", tmp_path, "--show-config").stdout)
    assert direct["configuration"] == cfg.model_dump()
    dry_all = matrix.matrix(tmp_path)
    assert dry_all["full_training_runs"] == 39
    assert not any(r["conditional"] for r in dry_all["runs"])
    assert not (tmp_path / "outputs/suites").exists()
    assert offline.implementation() == source and cfg.data == old.data and cfg.split == old.split
    saved = json.loads(
        run_script("train", "--root", tmp_path, "--show-config", "--run-id", run.name).stdout
    )
    assert (
        saved["configuration"] == old.model_dump()
        and saved["configuration"]["training"]["lr"] == 0.0005
    )
    assert {p.name for p in folder.iterdir()} == {"study.yaml", "experiments.yaml"}


@pytest.mark.parametrize(
    "override",
    [
        "training.device=mps",
        "model.weights_revision=test",
        "data.cache_version=other",
        "model.remove=[M]",
        "model.pretrained=true",
        "training.lr=-1",
        "train.lr=1",
        "training.extra=true",
        "model.mode=invalid",
        'training.batch="8"',
        "split.val=0.9",
        "model.attributes=[quality,quality]",
    ],
)
def test_invalid(tmp_path, override):
    write_study(tmp_path)
    with pytest.raises(ValueError):
        load(tmp_path, overrides=[override])
