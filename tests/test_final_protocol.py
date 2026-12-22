"""Paper protocol regression tests. No holdout images or pretrained files required."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import torch
import yaml

from seedra.config import load
from seedra.data import classification, holdout, production
from seedra.data.manifest import audit
from seedra.data.splits import make_split, read_split, validation_roles
from seedra.evaluation.stages import collect
from seedra.evaluation.temperature import temperatures
from seedra.models.classifier import objective, probabilities
from seedra.models.seedra import EvidenceReadout
from seedra.schema import ATTRS, file_hash

ROOT = Path(__file__).resolve().parents[1]


def test_group_selection_and_quota_rounding():
    labels = {str(i): i % 2 for i in range(20)}
    groups = {i: i for i in labels}
    groups.update({"1": "0", "5": "3", "7": "3"})
    target = classification.quotas(Counter(labels.values()), 9)
    assert target == {0: 5, 1: 4}
    selected = classification.select(labels, labels, groups, target, "unit")
    assert selected == classification.select(list(reversed(labels)), labels, groups, target, "unit")
    assert Counter(labels[i] for i in selected) == target
    assert not {groups[i] for i in selected}.intersection(
        groups[i] for i in labels.keys() - selected
    )
    with pytest.raises(ValueError, match="singleton"):
        classification.select(labels, labels, dict.fromkeys(labels, "same"), target, "unit")


@pytest.mark.skipif(
    not (ROOT / "data/splits/classification_v2").exists(), reason="private manifests absent"
)
def test_real_split_metadata_only():
    cfg = load(ROOT, experiment="configs/experiments/native.yaml")
    rows, m, manifest, digest = read_split(ROOT, cfg)
    bound = production.approval(ROOT)["bindings"]["dataset"]
    assert (digest, manifest) == (bound["split"], bound["manifest"])
    result = classification.freeze(ROOT, cfg, dry=True)
    assert result["published"] and not result["writes"]
    assert result["samples"] == {"train": 3787, "val": 505, "test": 758}
    assert result["audit"]["groups"] == {"train": 3698, "val": 488, "test": 484}
    assert result["audit"]["protected_ids"] == 264
    assert set(validation_roles(ROOT, cfg, m).values()) == {"selection"}
    old = json.loads((ROOT / "data/splits/development_frozen_v1/split.json").read_text())
    assert {i for i in m if m[i] == "test"} < {i for i, p in old["mapping"].items() if p == "test"}
    links = defaultdict(set)
    for row in rows:
        i = row["sample_id"]
        if i in m:
            for key in ("sha256", "pixel_sha256"):
                links[key, row[key]].add(m[i])
    assert all(len(parts) == 1 for parts in links.values())
    for pair in holdout.table(ROOT / "data/manifests/primary_v1/near_pairs.csv"):
        i, j = pair["first"], pair["second"]
        if i in m and j in m:
            assert m[i] == m[j]


def test_seedra_freeze_and_joint_math():
    lock = json.loads((ROOT / "configs/production/seedra_v2.json").read_text())
    for path, digest in lock["source_sha256"].items():
        assert file_hash(ROOT / path) == digest
    cfg = load(ROOT, "configs/models/seedra.yaml", "configs/experiments/native.yaml")
    from seedra.training.runs import prediction_abi

    original = ROOT / "configs/production/seedra_v1.json"
    assert (
        file_hash(original)
        == lock["previous_lock_sha256"]
        == "fd163d249c2cc8af8e588e0f186efa381d6e0168324e55b070b7896e018f846f"
    )
    assert prediction_abi(ROOT / "src", cfg) == lock["prediction_abi"]
    assert cfg.model.model_dump() == lock["model"] == json.loads(original.read_text())["model"]
    net = EvidenceReadout(cfg.model, lock["stage_channels"], 1024)
    assert net.ids == lock["tokens"] and net.attn.num_heads == 4 and net.attn.head_dim == 48
    assert net.queries.shape == (3, 192)
    assert [h[-1].out_features for h in net.heads.values()] == lock["outputs"]
    assert all(h[0].in_features == 384 and h[2].p == 0.1 for h in net.heads.values())
    logits = {a: torch.randn(8, 2) for a in ATTRS}
    labels = {a: torch.arange(8) >> (2 - i) & 1 for i, a in enumerate(ATTRS)}
    loss = objective(logits, {"attributes": labels}, cfg.model)
    assert torch.allclose(
        loss,
        torch.stack(
            [torch.nn.functional.cross_entropy(logits[a], labels[a]) for a in ATTRS]
        ).mean(),
    )
    out = probabilities(logits, ATTRS)
    joint = torch.stack(
        [
            torch.stack(
                [logits[a].softmax(1)[:, j] for a, j in zip(ATTRS, bits, strict=True)]
            ).prod(0)
            for bits in itertools.product(range(2), repeat=3)
        ],
        1,
    )
    assert torch.allclose(joint, out["joint"]) and torch.allclose(joint.sum(1), torch.ones(8))
    assert torch.equal(
        out["prediction"], sum(logits[a].argmax(1) << (2 - i) for i, a in enumerate(ATTRS))
    )


def test_default_no_reservation_or_temperature_fit():
    arm = load(ROOT, experiment="configs/experiments/native.yaml")
    assert arm.training.train_fraction == 1 and arm.training.calibration_fraction == 0
    assert arm == load(ROOT, experiment="configs/experiments/reserved.yaml")
    for name in ("postprocess", "final"):
        ops = yaml.safe_load((ROOT / f"configs/experiments/{name}.yaml").read_text())["operations"]
        assert set(ops) <= {"validation", "curves", "test"}
    with pytest.raises(ValueError, match="validation"):
        temperatures([{"partition": "test"}], ATTRS)


def test_stage_reporting_and_optional_validation_reuse(project):
    from seedra.evaluation.suite import schedule
    from seedra.training.engine import train

    root, _ = project
    (root / "configs/default.yaml").write_text(
        "data: {size: 64}\nmodel: {name: mobilenetv2_100, mode: multi_task}"
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    (root / "suite.yaml").write_text(
        "entries: [{label: fixture}]\nseeds: [42]\nmax_runs: 1\nmax_seconds: 60"
    )
    with pytest.raises(ValueError, match="completed"):
        collect(root, "suite.yaml", [], [], True)
    rid = train(root, cfg)["id"]
    result = collect(root, "suite.yaml", [], [], True)
    assert collect(root, "suite.yaml", [], [], True) == result
    path = root / result["evaluations"][rid]
    assert not (path / "temperature").exists()
    summary = json.loads((Path(result["output"]) / "summary.json").read_text())
    assert summary["runs"][0]["samples"] == 8 and summary["arms"][0]["accuracy_sd"] is None
    (root / "optional.yaml").write_text("operations: [fit, assessment]")
    records = schedule(root, "optional.yaml", [rid], True)
    assert records[0]["result"]["identity"]["validation_reused_for_selection"]
    assert records[1]["result"]["samples"] == 8
    provenance = Path(records[1]["result"]["output"]) / "provenance.json"
    assert json.loads(provenance.read_text())["assessment"] == "in_sample_reused_validation"


def test_staged_budget_and_available_menu(monkeypatch):
    from seedra.models.registry import ENCODERS
    from seedra.schema import fingerprint
    from seedra.training import matrix

    def preview(root, cfg, dry):
        assert dry and cfg.data.split_version == classification.VERSION
        assert cfg.training.calibration_fraction == 0 and cfg.training.train_fraction == 1
        assert cfg.model.mode == "multi_task"
        return {"fingerprint": fingerprint(cfg.model_dump())}

    monkeypatch.setattr(matrix, "train", preview)
    jobs = matrix.matrix(ROOT, "configs/experiments/staged.yaml")["runs"]
    choices = matrix.matrix(ROOT, "configs/experiments/available.yaml")["runs"]
    assert Counter(r["stage"] for r in jobs) == {
        "representation": 6,
        "backbones": 10,
        "evidence": 14,
        "confirmation": 8,
    }
    assert {(r["view"], r["resolution"]) for r in jobs[:6]} == set(
        itertools.product(("uncropped", "cropped", "segmented"), (384, 512))
    )
    assert all(r["variant"] == "A0" and r["model"] == "convnext_dino" for r in jobs[:6])
    assert [r["label"] for r in jobs if r["configuration"]["data"]["background_descriptors"]] == [
        "convnext_dino-A6-cropped-384-true"
    ]
    base = {r["label"]: r["configuration"] for r in jobs[:30] if r["seed"] == 42}
    assert len(base) == 30
    for r in jobs[30:]:
        assert r["seed"] in (43, 44)
        config = r["configuration"]
        config["training"]["seed"] = 42
        assert base[r["label"]] == config
    assert len(choices) == 23 and {r["model"] for r in choices} == set(ENCODERS)
    assert len({r["fingerprint"] for r in jobs + choices}) == 50
