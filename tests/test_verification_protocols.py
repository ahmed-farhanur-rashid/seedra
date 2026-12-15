"""Synthetic fixtures only. Never inspect or write real verification references."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from seedra.schema import fingerprint, publish_json
from seedra.segmentation import protocols, review


@pytest.fixture
def index():
    cases = [{"id": f"v{i}", "role": "verify", "joint": i % 8} for i in range(120)]
    return {"fingerprint": "test", "cases": [*cases, {"id": "t", "role": "tune", "joint": 0}]}


def test_stratified_assignment(index):
    layout = protocols.assignment(index, {})
    queues = layout["queues"]
    assert protocols.assignment(dict(index, cases=index["cases"][::-1]), {}) == layout
    labels = {c["id"]: c["joint"] for c in index["cases"]}
    for group, n in (("independent", 2), ("assisted", 13)):
        assert Counter(labels[i] for i in queues[group]) == dict.fromkeys(range(8), n)
    assert set(queues["independent"]).isdisjoint(queues["assisted"])
    assert "t" not in queues["assisted"] + queues["independent"]
    index["cases"][0]["id"] = "v1"
    with pytest.raises(ValueError):
        protocols.assignment(index, {})


def test_locked_queue(tmp_path, monkeypatch, index):
    common = {
        "plan": {"criteria": {}},
        "recipe": "r",
        "cohort": "test",
        "candidate_implementation": "c",
        "evaluation_implementation": "e",
    }
    monkeypatch.setattr(
        protocols.candidates,
        "plan",
        lambda root: SimpleNamespace(model_dump=lambda: common["plan"]),
    )
    monkeypatch.setattr(protocols.candidates, "implementation", lambda: "c")
    monkeypatch.setattr(protocols.benchmark, "recipe", lambda: "r")
    monkeypatch.setattr(protocols.benchmark, "evaluation_id", lambda: "e")
    report = dict(**common, ranking=["m"], role="tune", summary={"m": {"eligible": True}})
    digest = fingerprint(report)
    publish_json(tmp_path / "scores" / f"tune-{digest[:16]}.json", report)
    with pytest.raises(FileNotFoundError):
        review.review_cases(tmp_path, index, tmp_path, verification=True)
    selection = dict(**common, method="m", tune_sha256=digest)
    publish_json(tmp_path / "selection.json", selection)
    draft = tmp_path / "drafts/v0.json"
    publish_json(draft, {})
    with pytest.raises(ValueError, match="after verification"):
        review.review_cases(tmp_path, index, tmp_path)
    draft.unlink()
    cases, identity = review.review_cases(tmp_path, index, tmp_path)
    assert len(cases) == 120 and "t" not in cases
    assert identity == fingerprint(protocols.assignment(index, selection))
    assert all(c["protocol_sha256"] == identity for c in cases.values())
    path = tmp_path / protocols.MANIFEST
    changed = json.loads(path.read_text())
    changed["queues"]["independent"].reverse()
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="assignment"):
        review.review_cases(tmp_path, index, tmp_path)
    monkeypatch.setattr(protocols.candidates, "implementation", lambda: "changed")
    with pytest.raises(ValueError, match="implementation"):
        review.review_cases(tmp_path, index, tmp_path)


def test_independent_draft():
    case = {"protocol": "independent", "protocol_sha256": "lock"}
    clean = {"state": {"slot": "", "rejected": []}, "protocol_sha256": "lock"}
    review.validate_draft(clean, case)
    for bad in [
        dict(clean, protocol_sha256="another"),
        dict(clean, state={"slot": "B"}),
        dict(clean, history=[json.dumps({"slot": "A"})]),
        dict(clean, state={"slot": "", "rejected": ["A"]}),
    ]:
        with pytest.raises(ValueError):
            review.validate_draft(bad, case)


def test_separate_protocol_statistics(tmp_path, index):
    protocol = protocols.assignment(index, {})
    with pytest.raises(ValueError, match="incomplete"):
        protocols.require_complete(tmp_path, protocol)
    rows = []
    for g, ids in protocol["queues"].items():
        for sid in ids:
            rows.append(
                {
                    "id": sid,
                    "method": "m",
                    "iou": float(g == "independent"),
                    "dice": 1,
                    "precision": 1,
                    "recall": 1,
                    "boundary_f1": 1,
                    "catastrophic": False,
                    "crop_containment": 1,
                    "bg_tiles": 1,
                    "bg_contaminated": 0,
                }
            )
            publish_json(
                tmp_path / "references" / sid / "review.json",
                {
                    "id": sid,
                    "verified": True,
                    "protocol": g,
                    "protocol_sha256": fingerprint(protocol),
                    "parent": None,
                    "candidate": None,
                },
            )
    protocols.require_complete(tmp_path, protocol)
    sid = protocol["queues"]["independent"][0]
    record = tmp_path / "references" / sid / "review.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), candidate="machine")))
    with pytest.raises(ValueError, match="mismatch"):
        protocols.require_complete(tmp_path, protocol)
    report = {
        "role": "verify",
        "cohort": "test",
        "references": {r["id"]: "digest" for r in rows},
        "cases": rows,
        "summary": {"m": {}},
    }
    stats = protocols.breakdown(report, protocol)
    assert stats["independent"]["m"]["n"] == 16 and stats["independent"]["m"]["iou"] == 1
    assert stats["assisted"]["m"]["n"] == 104 and stats["assisted"]["m"]["iou"] == 0
    rows.pop()
    with pytest.raises(ValueError, match="one result"):
        protocols.breakdown(report, protocol)
    report["references"].popitem()
    with pytest.raises(ValueError, match="complete"):
        protocols.breakdown(report, protocol)
