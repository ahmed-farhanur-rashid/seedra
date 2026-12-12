"""Prospective verification assignment, independent of predictions and outcomes."""

import json
from collections import Counter

from ..schema import fingerprint, publish_json
from . import benchmark, candidates

SEED = 20261213
MANIFEST = "annotation-protocol.json"
INDEPENDENT = "independent"
ASSISTED = "assisted"


def assignment(index, selection):
    """Select two per class by a fixed, domain-separated hash. Hide class order."""
    cases = [c for c in index["cases"] if c["role"] == "verify"]
    if len({c["id"] for c in cases}) != 120 or Counter(c["joint"] for c in cases) != {
        k: 15 for k in range(8)
    }:
        raise ValueError("expected 120 distinct verification cases, 15 per class")

    def key(domain, sid):
        return fingerprint([domain, SEED, index["fingerprint"], sid])

    manual = set()
    for label in range(8):
        group = [c["id"] for c in cases if c["joint"] == label]
        manual.update(sorted(group, key=lambda sid: key("trace", sid))[:2])
    order = sorted((c["id"] for c in cases), key=lambda sid: key("order", sid))
    return {
        "schema": 1,
        "seed": SEED,
        "cohort": index["fingerprint"],
        "selection_sha256": fingerprint(selection),
        "queues": {
            INDEPENDENT: [i for i in order if i in manual],
            ASSISTED: [i for i in order if i not in manual],
        },
    }


def locked_protocol(root, index, base, *, prepare=False):
    """Bind the immutable queue to the exact approved tuning report and live code."""
    selection = json.loads((base / "selection.json").read_text())
    digest = selection["tune_sha256"]
    report = json.loads((base / "scores" / f"tune-{digest[:16]}.json").read_text())
    expected = {
        "plan": candidates.plan(root).model_dump(),
        "cohort": index["fingerprint"],
        "recipe": benchmark.recipe(),
        "candidate_implementation": candidates.implementation(),
        "evaluation_implementation": benchmark.evaluation_id(),
    }
    if (
        fingerprint(report) != digest
        or report["role"] != "tune"
        or selection["method"] != report["ranking"][0]
        or not report["summary"][selection["method"]]["eligible"]
        or any(selection[k] != v or report[k] != v for k, v in expected.items())
    ):
        raise ValueError("selection, tuning evidence or implementation changed")
    protocol = assignment(index, selection)
    path = base / MANIFEST
    if prepare and not path.exists():
        for ids in protocol["queues"].values():
            for sid in ids:
                if (base / "references" / sid / "review.json").exists() or (
                    base / "drafts" / (sid + ".json")
                ).exists():
                    raise ValueError("cannot assign protocols after verification review started")
        publish_json(path, protocol)
    if json.loads(path.read_text()) != protocol:
        raise ValueError("verification protocol differs from its deterministic assignment")
    return protocol


def progress(base, protocol):
    return {
        name: {
            "required": len(ids),
            "reviewed": sum((base / "references" / sid / "review.json").is_file() for sid in ids),
        }
        for name, ids in protocol["queues"].items()
    }


def require_complete(base, protocol):
    """Check protocol provenance on every revision before producing group statistics."""
    digest = fingerprint(protocol)
    for name, ids in protocol["queues"].items():
        for sid in ids:
            directory = base / "references" / sid
            parent = None
            for folder in [directory, *sorted((directory / "revisions").glob("[0-9]" * 8))]:
                path = folder / "review.json"
                if not path.is_file():
                    raise ValueError("verification references are incomplete")
                record = json.loads(path.read_text())
                if (
                    record.get("id") != sid
                    or record.get("verified") is not True
                    or record.get("protocol") != name
                    or record.get("protocol_sha256") != digest
                    or record.get("parent") != parent
                    or (
                        name == INDEPENDENT
                        and record.get("candidate")
                        not in ((None, "reviewed_reference") if parent else (None,))
                    )
                ):
                    raise ValueError("verification reference protocol mismatch")
                parent = fingerprint(record)


def breakdown(report, protocol):
    """Describe all methods by assigned protocol only after full independent scoring."""
    ids = {i for group in protocol["queues"].values() for i in group}
    if (
        report["role"] != "verify"
        or report["cohort"] != protocol["cohort"]
        or set(report["references"]) != ids
        or len(ids) != 120
    ):
        raise ValueError("requires a complete verification report for the locked cohort")
    rows = {(r["id"], r["method"]): r for r in report["cases"]}
    if len(rows) != len(report["cases"]) or set(rows) != {
        (sid, method) for sid in ids for method in report["summary"]
    }:
        raise ValueError("expected exactly one result per verification case and method")
    result = {}
    for name, group in protocol["queues"].items():
        result[name] = {}
        for m in report["summary"]:
            data = [rows[i, m] for i in group]
            result[name][m] = {
                "n": len(data),
                **{
                    k: sum(r[k] for r in data) / len(data)
                    for k in (
                        "iou",
                        "dice",
                        "precision",
                        "recall",
                        "boundary_f1",
                        "crop_containment",
                    )
                },
                "catastrophic": sum(r["catastrophic"] for r in data),
                "catastrophic_rate": sum(r["catastrophic"] for r in data) / len(data),
                "min_crop_containment": min(r["crop_containment"] for r in data),
                "images_with_bg": sum(r["bg_tiles"] > 0 for r in data),
                "images_with_contamination": sum(r["bg_contaminated"] > 0 for r in data),
            }
    return result
