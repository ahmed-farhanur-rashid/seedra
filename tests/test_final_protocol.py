"""Paper protocol regression tests. No holdout images or pretrained files required."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import torch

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
    cfg = load(ROOT)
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
    cfg = load(ROOT)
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
    from seedra.evaluation.suite import REPORTS

    arm = load(ROOT)
    assert arm.training.train_fraction == 1 and arm.training.calibration_fraction == 0
    assert arm.training.device == "cuda"
    for name in ("postprocess", "final"):
        ops = REPORTS[name]
        assert set(ops) <= {"validation", "curves", "test"}
    with pytest.raises(ValueError, match="validation"):
        temperatures([{"partition": "test"}], ATTRS)


def test_stage_reporting_and_optional_validation_reuse(project):
    from conftest import fixture_plan, write_study

    from seedra.evaluation.suite import schedule
    from seedra.training.engine import train

    root, _ = project

    write_study(root, data={"size": 64}, model={"name": "mobilenetv2_100", "mode": "multi_task"})
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)
    fixture_plan(root, cfg)
    with pytest.raises(ValueError, match="completed"):
        collect(root, "staged", [], [], True)
    rid = train(root, cfg)["id"]
    result = collect(root, "staged", [], [], True)
    assert collect(root, "staged", [], [], True) == result
    path = root / result["evaluations"][rid]
    assert not (path / "temperature").exists()
    summary = json.loads((Path(result["output"]) / "summary.json").read_text())
    assert summary["runs"][0]["samples"] == 8 and summary["arms"][0]["accuracy_sd"] is None
    assert summary["runs"][0]["joint_accuracy_goal_0_90"] == (
        summary["runs"][0]["accuracy"] >= 0.90
    )
    assert "single training seed" in summary["seed_policy"]
    records = schedule(root, "temperature", [rid], True)[1:]
    assert records[0]["result"]["identity"]["validation_reused_for_selection"]
    assert records[1]["result"]["samples"] == 8
    provenance = Path(records[1]["result"]["output"]) / "provenance.json"
    assert json.loads(provenance.read_text())["assessment"] == "in_sample_reused_validation"


EXPECTED_SCHEDULE = [
    ("baseline", "convnext_dino-A0-uncropped-512"),
    ("baseline", "convnext_dino-A0-cropped-512"),
    ("baseline", "convnext_dino-A0-segmented-512"),
    ("backbones", "convnext_v2-A0-uncropped-512"),
    ("backbones", "convnext_v2-A0-cropped-512"),
    ("backbones", "convnext_v2-A0-segmented-512"),
    ("backbones", "dinov3_vit_base-A0-uncropped-512"),
    ("backbones", "dinov3_vit_base-A0-cropped-512"),
    ("backbones", "dinov3_vit_base-A0-segmented-512"),
    ("backbones", "maxvit_base-A0-uncropped-512"),
    ("backbones", "maxvit_base-A0-cropped-512"),
    ("backbones", "maxvit_base-A0-segmented-512"),
    ("evidence", "convnext_dino-A1-uncropped-512"),
    ("evidence", "convnext_dino-A1-cropped-512"),
    ("evidence", "convnext_dino-A1-segmented-512"),
    ("evidence", "convnext_dino-A2-uncropped-512"),
    ("evidence", "convnext_dino-A2-cropped-512"),
    ("evidence", "convnext_dino-A2-segmented-512"),
    ("evidence", "convnext_dino-A3-uncropped-512"),
    ("evidence", "convnext_dino-A3-cropped-512"),
    ("evidence", "convnext_dino-A3-segmented-512"),
    ("evidence", "convnext_dino-A4-uncropped-512"),
    ("evidence", "convnext_dino-A4-cropped-512"),
    ("evidence", "convnext_dino-A4-segmented-512"),
    ("evidence", "convnext_dino-A5-uncropped-512"),
    ("evidence", "convnext_dino-A5-cropped-512"),
    ("evidence", "convnext_dino-A5-segmented-512"),
    ("proposed", "convnext_dino-A6-uncropped-512"),
    ("proposed", "convnext_dino-A6-cropped-512"),
    ("proposed", "convnext_dino-A6-segmented-512"),
    ("removals", "convnext_dino-A6-uncropped-512-minus-d"),
    ("removals", "convnext_dino-A6-cropped-512-minus-d"),
    ("removals", "convnext_dino-A6-segmented-512-minus-d"),
    ("removals", "convnext_dino-A6-uncropped-512-minus-m"),
    ("removals", "convnext_dino-A6-cropped-512-minus-m"),
    ("removals", "convnext_dino-A6-segmented-512-minus-m"),
    ("removals", "convnext_dino-A6-uncropped-512-minus-p"),
    ("removals", "convnext_dino-A6-cropped-512-minus-p"),
    ("removals", "convnext_dino-A6-segmented-512-minus-p"),
]


def test_staged_budget_and_available_menu(monkeypatch, tmp_path):
    import shutil

    from seedra.models.registry import ENCODERS
    from seedra.schema import fingerprint
    from seedra.training import matrix

    def preview(root, cfg, dry):
        assert dry and cfg.data.split_version == classification.VERSION
        assert cfg.training.calibration_fraction == 0 and cfg.training.train_fraction == 1
        assert cfg.model.mode == "multi_task"
        return {"fingerprint": fingerprint(cfg.model_dump())}

    monkeypatch.setattr(matrix, "train", preview)
    jobs = matrix.matrix(ROOT, "staged")["runs"]
    choices = matrix.matrix(ROOT, "available")["runs"]
    assert [(r["stage"], r["label"]) for r in jobs] == EXPECTED_SCHEDULE
    assert Counter(r["stage"] for r in jobs) == {
        "baseline": 3,
        "backbones": 9,
        "evidence": 15,
        "proposed": 3,
        "removals": 9,
    }
    assert Counter(r["view"] for r in jobs) == {"uncropped": 13, "cropped": 13, "segmented": 13}
    assert Counter(r["model"] for r in jobs) == {
        "convnext_dino": 30,
        "convnext_v2": 3,
        "dinov3_vit_base": 3,
        "maxvit_base": 3,
    }
    assert Counter(r["variant"] for r in jobs) == {
        "A0": 12,
        "A1": 3,
        "A2": 3,
        "A3": 3,
        "A4": 3,
        "A5": 3,
        "A6": 12,
    }
    a6_intact = [
        r for r in jobs if r["variant"] == "A6" and not r["configuration"]["model"]["remove"]
    ]
    a6_removed = [r for r in jobs if r["configuration"]["model"]["remove"]]
    assert len(a6_intact) == 3 and {r["stage"] for r in a6_intact} == {"proposed"}
    assert len(a6_removed) == 9 and all(r["variant"] == "A6" for r in a6_removed)
    assert Counter(tuple(r["configuration"]["model"]["remove"]) for r in a6_removed) == {
        ("D",): 3,
        ("M",): 3,
        ("P",): 3,
    }
    assert all(r["resolution"] == 512 and r["seed"] == 42 for r in jobs)
    for job in jobs:
        training = job["configuration"]["training"]
        assert (training["workers"], training["batch"], training["accumulation"]) == (8, 4, 8)
    assert not any(r["configuration"]["data"]["background_descriptors"] for r in jobs)
    assert not any(r["conditional"] for r in jobs)
    staged_fps = {r["fingerprint"] for r in jobs}
    assert len(staged_fps) == 39

    spec = matrix.experiments(ROOT)
    staged_labels = {label for _, label in EXPECTED_SCHEDULE}
    explicit_fps = set()
    for group in spec.available.values():
        for entry in group.values():
            if isinstance(entry, str):
                assert entry in staged_labels
            else:
                explicit_fps.add(fingerprint(entry.apply(load(ROOT), 42).model_dump()))
    assert not any(r["conditional"] for r in choices)
    assert len(choices) == 23 and {r["model"] for r in choices} == set(ENCODERS)
    assert explicit_fps.isdisjoint(staged_fps)
    assert len({r["fingerprint"] for r in jobs + choices}) == 51
    swin = next(r for r in choices if r["model"] == "swinv2_base")
    assert swin["resolution"] == 384 and swin["fingerprint"] not in staged_fps

    (tmp_path / "configs").mkdir()
    for name in ("study.yaml", "experiments.yaml"):
        shutil.copyfile(ROOT / "configs" / name, tmp_path / "configs" / name)
    assert len(matrix.matrix(tmp_path, stage="proposed")["runs"]) == 3
    single = matrix.matrix(tmp_path, stage="proposed", labels=["convnext_dino-A6-segmented-512"])[
        "runs"
    ]
    assert len(single) == 1 and single[0]["label"] == "convnext_dino-A6-segmented-512"
    with pytest.raises(ValueError, match="no matching"):
        matrix.matrix(tmp_path, stage="proposed", labels=["does-not-exist"])
    assert not (tmp_path / "outputs/suites").exists()
    assert not (tmp_path / "outputs/runs").exists()


@pytest.mark.skipif(
    not (ROOT / "data/splits/classification_v2/split.csv").exists(),
    reason="private manifests absent",
)
def test_production_loader_counts():
    import math

    from seedra.data.datasets import loader

    cfg = load(ROOT, overrides=["training.workers=0"])
    rows, mapping, _, _ = read_split(ROOT, cfg)
    roles = validation_roles(ROOT, cfg, mapping)
    train_rows = [r for r in rows if mapping.get(r["sample_id"]) == "train"]
    selection = [r for r in rows if roles.get(r["sample_id"]) == "selection"]
    assert len(train_rows) == 3787
    train_loader = loader(ROOT, cfg, rows, mapping, "train")
    assert (cfg.training.batch, cfg.training.accumulation) == (4, 8)
    assert len(train_loader) == 947
    assert math.ceil(len(train_loader) / cfg.training.accumulation) == 119
    assert len(selection) == 505
    val_loader = loader(ROOT, cfg, selection, mapping, "val")
    assert len(val_loader) == 127


def test_partial_accumulation_and_selection_tie(project, monkeypatch):
    from conftest import write_study

    from seedra.training import engine

    root, _ = project
    write_study(
        root,
        data={"size": 64},
        model={"name": "mobilenetv2_100", "mode": "multi_task"},
        training={"batch": 2, "accumulation": 4, "epochs": 3, "patience": 3},
    )
    cfg = load(root)
    model = engine.Classifier(cfg, restore=True).to("cpu")
    opt = engine.optimizer_for(model, cfg)
    batches = []
    for _ in range(6):
        targets = torch.tensor([0, 7])
        batches.append(
            {
                "image": torch.randn(2, 3, 64, 64),
                "joint": targets,
                "attributes": {
                    a: (targets >> bit) & 1 for bit, a in enumerate(reversed(cfg.model.attributes))
                },
                "sample_id": ["a", "b"],
                "fallback": ["", ""],
            }
        )
    stats = engine.epoch_pass(model, batches, cfg, None, opt)
    assert stats["batches"] == 6 and stats["optimizer_steps"] == 2

    audit(root, cfg)
    make_split(root, cfg)
    real_val = {
        "attributes_from_joint": {},
        "loss": 0.5,
        "accuracy": 0.75,
        "macro_f1": 0.70,
        "samples": 8,
        "peak_cuda_bytes": None,
        "optimizer_steps": 0,
        "batches": 1,
        "samples_per_second": 1.0,
        "fallbacks": {},
    }
    monkeypatch.setattr(engine, "epoch_pass", lambda *a, **k: dict(real_val))
    result = engine.train(root, cfg)
    assert result["status"] == "completed" and result["best_epoch"] == 1
