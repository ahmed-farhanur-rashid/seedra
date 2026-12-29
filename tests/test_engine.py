import json

import pytest
import torch

from seedra.config import load
from seedra.data.manifest import audit
from seedra.data.splits import make_split
from seedra.models.classifier import Classifier, class_weights
from seedra.training import runs
from seedra.training.engine import train
from seedra.training.matrix import matrix


def setup_run(root):
    from conftest import write_study

    write_study(
        root,
        data={"size": 64, "flip_h": 0.0, "flip_v": 0.0, "rotation": 0.0},
        model={"name": "mobilenetv2_100"},
        training={
            "epochs": 3,
            "batch": 8,
            "workers": 2,
            "class_weights": True,
            "schedule": "cosine",
        },
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    return cfg


def test_epoch_resume(project, monkeypatch):
    root, _ = project
    cfg = setup_run(root)
    from seedra.data.datasets import Samples

    original = Samples.__getitem__
    from seedra.data.splits import read_split

    rows, mapping, _, _ = read_split(root, cfg)

    def no_test(self, i):
        assert mapping[self.rows[i]["sample_id"]] != "test"
        return original(self, i)

    monkeypatch.setattr(Samples, "__getitem__", no_test)
    first = train(root, cfg, stop_after=1)
    assert first["status"] == "interrupted"
    changes = cfg.model_copy(deep=True)
    changes.training.lr = 0.02
    with pytest.raises(ValueError, match="incompatible"):
        train(root, changes, resume=first["id"])
    for change in ["model.mode=multi_task", "data.version=absent", "data.split_version=absent"]:
        with pytest.raises((ValueError, FileNotFoundError)):
            train(root, load(root, overrides=[change]), resume=first["id"])
    resumed = train(root, cfg, resume=first["id"])
    reference = train(root, cfg)
    assert resumed["id"] != reference["id"]
    models = []
    for rid in [resumed["id"], reference["id"]]:
        run, meta, _ = runs.get(root, rid)
        model = Classifier(cfg).eval()
        last = runs.load_checkpoint(root, meta, "last", model)
        models.append(model)
        hist = last["history"]
        assert hist[-1]["train"]["loss"] < hist[0]["train"]["loss"]
        assert json.loads((run / "state.json").read_text())["status"] == "completed"
    x = torch.randn(2, 3, 64, 64)
    assert torch.equal(models[0](x)["joint"], models[1](x)["joint"])
    run, meta, _ = runs.get(root, reference["id"])
    with pytest.raises(ValueError, match="immutable"):
        train(root, cfg, resume=reference["id"])
    best = Classifier(cfg).eval()
    runs.load_checkpoint(root, meta, "best", best)
    again = Classifier(cfg).eval()
    runs.load_checkpoint(root, meta, "best", again)
    assert torch.equal(best(x)["joint"], again(x)["joint"])
    weights = class_weights(
        [r for r in rows if mapping[r["sample_id"]] == "train"], cfg.model.attributes
    )
    assert torch.equal(weights["joint"], torch.ones(8))


def test_matrix_script(project):
    root, _ = project
    cfg = setup_run(root)
    preview = train(root, cfg, dry=True)
    assert preview["fingerprint"] and not (root / "outputs").exists()
    from conftest import fixture_plan

    fixture_plan(root, cfg, [43])
    assert len(matrix(root)["runs"]) == 2
    assert not (root / "outputs").exists()
    fixture_plan(root, cfg, [cfg.training.seed])
    with pytest.raises(ValueError, match="duplicate"):
        matrix(root)


def test_tiny_batch_overfit():
    from seedra.config import Config
    from seedra.training.engine import epoch_pass, initialize

    cfg = Config.model_validate({"data": {"size": 64}})
    initialize(cfg)
    model = Classifier(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    b = {
        "image": torch.randn(8, 3, 64, 64),
        "joint": torch.arange(8),
        "sample_id": list(map(str, range(8))),
        "fallback": [""] * 8,
    }
    history = [epoch_pass(model, [b], cfg, None, optimizer) for _ in range(8)]
    assert history[-1]["accuracy"] == 1.0
    assert history[-1]["loss"] < 0.25 * history[0]["loss"]


def test_failed_run_and_corrupt_resume(project):
    root, _ = project
    cfg = setup_run(root)
    interrupted = train(root, cfg, stop_after=1)
    run, meta, _ = runs.get(root, interrupted["id"])
    with (root / meta["checkpoints"]["last"]).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        train(root, cfg, resume=interrupted["id"])
    assert json.loads((run / "state.json").read_text())["status"] == "failed"
    events = json.loads((run / "events.json").read_text())
    assert [e["status"] for e in events] == [
        "created",
        "running",
        "interrupted",
        "running",
        "failed",
    ]
