import json

import numpy as np
import pytest

from seedra.config import Config
from seedra.data.images import decode
from seedra.data.manifest import audit
from seedra.data.splits import make_split, read_split
from seedra.evaluation.diagnostics import classical, features
from seedra.evaluation.metrics import binary, classification, summarize
from seedra.evaluation.report import compare, coverage


def test_hand_calculations():
    m = classification([0, 0, 1], [0, 1, 1], 4)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["macro_f1_all"] == pytest.approx(1 / 3)
    assert m["macro_f1_present"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == 0.75
    assert binary([1], [0], [0.4])["auroc"] is None
    cfg = Config.model_validate({"model": {"attributes": ["crop_type", "quality"]}})
    row = {
        "truth": 2,
        "prediction": 0,
        "probability": [0.34, 0.05, 0.32, 0.29],
        "marginal": {"crop_type": 0.61, "quality": 0.34},
    }
    r = summarize([row], cfg)["attributes"]["crop_type"]
    assert r["from_joint"]["accuracy"] == 0 and r["marginal_argmax"]["accuracy"] == 1
    with pytest.raises(ValueError):
        coverage(["a", "b"], [{"sample_id": "a"}, {"sample_id": "a"}])


@pytest.mark.parametrize("kind", ["color", "morphology_texture"])
def test_classical_train_only(project, kind):
    root, cfg = project
    audit(root, cfg)
    make_split(root, cfg)
    report = json.loads((root / classical(root, cfg, kind) / "control.json").read_text())
    rows, m, _, _ = read_split(root, cfg)
    expected = []
    for r in rows:
        if m[r["sample_id"]] == "train":
            img, _ = decode(root / "data/raw" / r["relative_path"])
            expected.append(features(img, kind)[0])
    assert np.allclose(report["scaler_mean"], np.mean(expected, axis=0))
    assert {m[i] for i in report["val_ids"]} == {"val"}


def test_scripts_to_report(project, run_script):
    root, _ = project
    (root / "configs/default.yaml").write_text("data: {size: 64}\nmodel: {name: resnet18}\n")
    common = ["--root", str(root)]

    def script(name, *args):
        return json.loads(run_script(name, *args, *common).stdout)

    script("audit_dataset")
    script("audit_dataset", "split")
    rid = script("train")["id"]
    e = script("evaluate", "--run-id", rid)["evaluation"]
    run_script("evaluate", "--run-id", rid, "--partition", "test", *common, expected=2)
    assert all(
        (root / e / name).is_file()
        for name in (
            "metrics.json",
            "metrics.csv",
            "predictions.csv",
            "predictions.json",
            "report.md",
            "confusion.svg",
            "confusion.png",
            "confusion.pdf",
            "reliability.svg",
        )
    )
    other = script("evaluate", "--run-id", rid)["evaluation"]
    assert e != other and compare(root, [e], [other])["mean_delta"] == 0.0
    rows, mapping, _, _ = read_split(root, Config.model_validate({"data": {"size": 64}}))

    def fixture_image(partition):
        return str(
            root
            / "data/raw"
            / next(r["relative_path"] for r in rows if mapping.get(r["sample_id"]) == partition)
        )

    run_script("evaluate", "--image", fixture_image("test"), "--run-id", rid, *common, expected=2)
    run_script(
        "evaluate", "--run-id", rid, "--partition", "test", "--authorize-test", *common, expected=2
    )
    pred = script("evaluate", "--image", fixture_image("val"), "--run-id", rid)
    assert len(pred["probability"]) == 8
    assert script("analyze_results", "errors", "--run-id", rid, "--limit", "2", "--cam")
    (root / "configs/default.yaml").write_text("data: {size: 64, view: grayscale}")
    r2 = script("train")["id"]
    diff = script("evaluate", "--run-id", r2)["evaluation"]
    with pytest.raises(ValueError, match="incomparable"):
        compare(root, [e], [diff])
    assert compare(root, [e], [diff], vary=["view"])["allowed_preprocessing_differences"] == [
        "view"
    ]


def test_checkpoint_holdout_ledger(tmp_path):
    from seedra.data.datasets import Samples, loader
    from seedra.data.holdout import record_access
    from seedra.schema import canonical

    with pytest.raises(ValueError, match="approved checkpoint"):
        loader(tmp_path, Config(), [], {}, "test")
    with pytest.raises(ValueError, match="logged checkpoint"):
        Samples(tmp_path, Config(), [], "test")
    args = ("run", "checkpoint", "split", "holdout")
    with pytest.raises(ValueError, match="no approved"):
        record_access(tmp_path, *args)
    base = tmp_path / "outputs/confirmatory"
    base.mkdir(parents=True)
    fields = ("run_id", "checkpoint_sha256", "split", "holdout")
    entry = dict(zip(fields, args), intent="final_evaluation")
    (base / "allowlist.json").write_text(canonical([entry]))
    with pytest.raises(ValueError, match="no approved"):
        record_access(tmp_path, args[0], "other", *args[2:])
    record_access(tmp_path, *args)
    with pytest.raises(ValueError, match="already consumed"):
        record_access(tmp_path, *args)
    event = json.loads((base / "access.jsonl").read_text())
    assert event.pop("at") and event == entry


def test_prediction_compatibility(tmp_path):
    import shutil
    from pathlib import Path

    from seedra.evaluation.report import comparison_key
    from seedra.training.runs import prediction_abi

    cfg = Config()
    source = tmp_path / "src"
    shutil.copytree(Path(__file__).resolve().parents[1] / "src", source)
    abi = prediction_abi(source, cfg)
    (source / "models/other.py").write_text("class Unrelated: pass")
    active = source / "models/classifier.py"
    original = active.read_text()
    active.write_text(original + "\n# An unrelated comment.\n")
    assert prediction_abi(source, cfg) == abi
    active.write_text(original.replace("features = self.encoder(x)", "features = -self.encoder(x)"))
    assert prediction_abi(source, cfg) != abi

    def identity(model, seed):
        c = Config.model_validate({"model": {"name": model}, "training": {"seed": seed}})
        return {"config": c.model_dump(), "split": "fixed", "manifest": "verified", "labels": ["a"]}

    assert comparison_key(identity("resnet18", 42)) == comparison_key(
        identity("mobilenetv2_100", 1)
    )
