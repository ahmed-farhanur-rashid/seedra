import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from seedra.config import Config
from seedra.data import manifest
from seedra.data.splits import make_split, read_split, validation_roles
from seedra.evaluation.metrics import calibration
from seedra.evaluation.temperature import apply, temperatures
from seedra.schema import ATTRS, canonical
from seedra.training import search


def test_verified_location_receipt(project):
    root, cfg = project
    manifest.audit(root, cfg)
    original = (manifest.manifest_dir(root, cfg) / "manifest.csv").read_bytes()
    (root / cfg.data.raw).rename(root / "photos")
    cfg.data.raw = "photos"
    with pytest.raises(ValueError, match="raw root changed"):
        manifest.read_manifest(root, cfg)
    manifest.migration(root, cfg)
    rows, _ = manifest.read_manifest(root, cfg)
    assert (
        len(rows) == 40
        and (manifest.manifest_dir(root, cfg) / "manifest.csv").read_bytes() == original
    )
    (root / "photos" / rows[0]["relative_path"]).write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="source digest"):
        manifest.migration(root, cfg)


def test_temperature_and_tied_risk():
    records = [
        {
            "partition": "val",
            "truth": y,
            "sample_id": str(y),
            "target_attributes": {a: (y >> (2 - j)) & 1 for j, a in enumerate(ATTRS)},
            "logits": {a: [1.0, 2.0 + y % 3] for a in ATTRS},
        }
        for y in range(8)
    ]
    ts = temperatures(records, ATTRS)
    out = apply(records, ts, ATTRS)
    assert set(ts) == set(ATTRS) and np.isclose(sum(out[0]["probability"]), 1)
    assert np.isclose(out[0]["probability"][7], np.prod([out[0]["heads"][a][1] for a in ATTRS]))
    report = calibration([0, 1], [[0.5, 0.5], [0.5, 0.5]])
    assert report["risk_coverage"] == [[1, 0.5]] and report["aurc"] == 0.5


def test_selection_group_separation(project):
    root, cfg = project
    manifest.audit(root, cfg)
    make_split(root, cfg)
    _, mapping, _, _ = read_split(root, cfg)
    from seedra.data.splits import split_dir

    path = split_dir(root, cfg) / "split.json"
    split = json.loads(path.read_text())
    members = [i for i, p in mapping.items() if p == "val"]
    split["groups"] = dict(zip(members, members))
    split["groups"][members[0]] = members[1]
    path.write_text(canonical(split))
    cfg.training.calibration_fraction = 0.30
    roles = validation_roles(root, cfg, mapping)
    assert set(roles) == set(members) and roles[members[0]] == roles[members[1]]
    assert set(roles.values()) == {"selection", "calibration", "assessment"}


def test_sqlite_wrapper_with_mock_trainer(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = Config.model_validate({"training": {"device": "cuda"}})
    spec = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/experiments/search.yaml").read_text()
    )
    spec.update(trials=2, epochs=2)
    (tmp_path / "search.yaml").write_text(yaml.safe_dump(spec))
    calls = []

    def stub(root, cfg, dry=False, **opts):
        if dry:
            return {"fingerprint": "mock"}
        rid = str(len(calls))
        calls.append(cfg)
        opts["on_epoch"](1, 0.5, rid)
        p = root / "outputs/runs" / rid
        p.mkdir(parents=True)
        (p / "history.json").write_text('[{"val":{"macro_f1":0.5}}]')
        return {"status": "completed", "id": rid}

    monkeypatch.setattr(search, "train", stub)
    assert search.study(tmp_path, cfg, "search.yaml", True)["optimization_trials"] == 2
    result = search.study(tmp_path, cfg, "search.yaml", False)
    search.study(tmp_path, cfg, "search.yaml", False)
    assert len(calls) == 2 and [c.training.seed for c in calls] == [42, 43]
    best = Config.model_validate(
        yaml.safe_load((tmp_path / result["full_training_config"]).read_text())
    )
    assert best.training.epochs == cfg.training.epochs and best.model.baseline_dropout > 0


def test_end_to_end_cached_calibration(tmp_path):
    from conftest import fixture_project

    from seedra.evaluation.suite import schedule
    from seedra.evaluation.temperature import calibration_job
    from seedra.training.engine import train

    root = tmp_path
    cfg = fixture_project(root, per_class=26)
    cfg.data.size = 64
    cfg.training.calibration_fraction = 0.3
    cfg.model.mode = "multi_task"
    manifest.audit(root, cfg)
    make_split(root, cfg)
    rid = train(root, cfg)["id"]
    spec = root / "post.yaml"
    spec.write_text("operations: [curves, validation, fit, assessment]")
    results = schedule(root, "post.yaml", [rid], True)
    assert len(results) == 4
    path = results[-1]["result"]["output"]
    for kind in ("raw", "calibrated"):
        record = json.loads((Path(path) / kind / "probabilities.json").read_text())
        assert len(record) == results[-1]["result"]["samples"]
        assert all(len(r["probability"]) == 8 and len(r["heads"]) == 3 for r in record)
    val = results[1]["result"]
    assert calibration_job(root, val, val)["status"] == "verified existing"
    from seedra.data.holdout import allow_checkpoint

    spec.write_text("operations: [test, calibrated_test]")
    assert not allow_checkpoint(root, rid, "best")["authorized"]
    allow_checkpoint(root, rid, "best", authorize=True, policy="raw_and_calibrated", validation=val)
    with pytest.raises(ValueError, match="explicit operator"):
        schedule(root, "post.yaml", [rid], True)
    final = schedule(root, "post.yaml", [rid], True, authorize_test=True)
    again = schedule(root, "post.yaml", [rid], True, authorize_test=True)
    assert final[0] == again[0] and again[1]["result"]["status"] == "verified existing"
    assert len((root / "outputs/confirmatory/access.jsonl").read_text().splitlines()) == 1
    fitted = root / val / "temperature/fit.json"
    fit = json.loads(fitted.read_text())
    fit["temperatures"][ATTRS[0]] = 1e6
    fitted.write_text(canonical(fit))
    with pytest.raises(ValueError, match="temperature provenance mismatch"):
        calibration_job(root, val, val)
