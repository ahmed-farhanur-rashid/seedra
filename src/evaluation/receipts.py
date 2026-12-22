"""Metadata-first evaluation checks shared by reporting, selection and calibration."""

import json

import numpy as np

from ..data.splits import read_split, validation_roles
from ..schema import VOCAB, confined, file_hash, fingerprint, joint_id
from ..training import runs


def verified_run(root, rid):
    run, meta, cfg = runs.get(root, rid)
    if json.loads(confined(run, "state.json").read_text())["status"] != "completed":
        raise ValueError("completed run required")
    rows, mapping, manifest, split = read_split(root, cfg)
    current = runs.identity(cfg, manifest, split, root)

    def compatible(identity):
        return {k: v for k, v in identity.items() if k not in {"implementation", "versions"}}

    if compatible(current) != compatible(meta["identity"]):
        raise ValueError("evaluation identity mismatch")
    return run, meta, cfg, rows, mapping


def binding(meta, role, digest, part, directory):
    ident = meta["identity"]
    return {
        "run_id": meta["id"],
        "seed": ident["config"]["training"]["seed"],
        "run_fingerprint": meta["fingerprint"],
        "checkpoint": role,
        "checkpoint_sha256": digest,
        "split": ident["split"],
        "partition": part,
        "labels": ident["labels"],
        "evaluation": directory,
        "prediction_contract": ident["prediction_contract"],
    }


def coverage(expected, records):
    actual = [r["sample_id"] for r in records]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("prediction coverage mismatch")


def check_records(root, context, part, records):
    _, meta, cfg, rows, mapping = context
    coverage([sid for sid, p in mapping.items() if p == part], records)
    roles = validation_roles(root, cfg, mapping) if part == "val" else {}
    audited = {r["sample_id"]: r for r in rows}
    attrs = cfg.model.attributes
    for r in records:
        sid = r["sample_id"]
        row = audited[sid]
        if (
            r.get("partition") != part
            or r.get("run_id") != meta["id"]
            or r.get("truth") != joint_id([row[a] for a in attrs], attrs)
            or r.get("target_attributes") != {a: VOCAB[a].index(row[a]) for a in attrs}
            or r.get("analysis_role") != roles.get(sid, part)
        ):
            raise ValueError("prediction labels, role or run mismatch")


def cached(root, directory, *, role=None):
    """Development only. Reject test metadata and non-validation paths before payload I/O."""
    d = confined(root, directory)
    info = json.loads(confined(d, "evaluation.json").read_text())
    if info.get("partition") != "val" or not d.name.startswith("val-"):
        raise ValueError("validation evaluation required")
    checkpoint = info.get("checkpoint")
    if checkpoint not in ("best", "last") or (role and role != checkpoint):
        raise ValueError("wrong evaluation checkpoint role")
    if not info.get("run_id"):
        raise ValueError("missing run provenance")
    context = verified_run(root, info["run_id"])
    run, meta, cfg, _, _ = context
    digest = file_hash(runs.verified_checkpoint(root, meta, checkpoint))
    expected = binding(meta, checkpoint, digest, "val", d.relative_to(root).as_posix())
    if d.parent != run / "evaluations" or any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("evaluation checkpoint or provenance mismatch")
    path = confined(d, "predictions.json")
    if file_hash(path) != info.get("predictions_sha256"):
        raise ValueError("prediction artifact digest mismatch")
    records = json.loads(path.read_text())
    check_records(root, context, "val", records)
    return d, info, cfg, records


def fit_inputs(root, validation):
    d, info, cfg, records = cached(root, validation)
    reuse = cfg.training.calibration_fraction == 0
    fit = records if reuse else [r for r in records if r["analysis_role"] == "calibration"]
    identity = {
        "schema": 2,
        "run": info["run_id"],
        "checkpoint": info["checkpoint_sha256"],
        "role": info["checkpoint"],
        "split": info["split"],
        "validation": info["evaluation"],
        "evaluation_sha256": file_hash(d / "evaluation.json"),
        "validation_digest": info["predictions_sha256"],
        "fit_partition": "val",
        "validation_reused_for_selection": reuse,
        "n": len(fit),
        "fit_ids": fingerprint(sorted(r["sample_id"] for r in fit)),
    }
    return confined(d, "temperature"), cfg, fit, identity


def verified_fit(directory, cfg, identity):
    path = confined(directory, "fit.json")
    receipt = confined(directory, "fit.sha256.json")
    if not path.is_file() or not receipt.is_file():
        raise ValueError("complete validation calibration before confirmatory access")
    digest = file_hash(path)
    fit = json.loads(path.read_text())
    keys = set(cfg.model.attributes) if cfg.model.mode != "joint" else set()
    if cfg.model.mode != "multi_task":
        keys.add("joint")
    temps = fit.get("temperatures", {})
    if (
        json.loads(receipt.read_text()) != {"sha256": digest}
        or fit.get("identity") != identity
        or temps.keys() != keys
        or any(not np.isfinite(t) or t <= 0 for t in temps.values())
    ):
        raise ValueError("temperature provenance mismatch")
    return fit, {
        "validation": identity["validation"],
        "fit_sha256": digest,
        "receipt_sha256": file_hash(receipt),
        "identity": identity,
    }


def final_paths(root, event):
    run = runs.run_path(root, event["run_id"])
    key = fingerprint(event)
    return confined(run, f"staging/{key}"), confined(run, f"evaluations/test-{key[:16]}")


def stage_predictions(root, event, context, records, evidence):
    """Publish one immutable, complete raw payload before any optional reporting."""
    from ..data.manifest import bundle
    from ..schema import publish_json

    folder, dest = final_paths(root, event)
    check_records(root, context, "test", records)
    expected = sorted(i for i, p in context[4].items() if p == "test")
    if fingerprint(expected) != event["holdout"]:
        raise ValueError("test membership changed")
    evidence.update(
        access=event,
        expected_ids=expected,
        count=len(expected),
        evaluation=dest.relative_to(root).as_posix(),
        predictions_sha256=fingerprint(records),
    )
    with bundle(folder) as stage:
        publish_json(stage / "predictions.json", records)
        publish_json(stage / "receipt.json", evidence)
        publish_json(stage / "receipt.sha256.json", {"sha256": fingerprint(evidence)})
    return dest


def final_payload(root, rid, role, *, authorize_test=False, target=None, fit=None):
    """Only reader of staged or published test results. Never calls the model or loader."""
    from ..data.holdout import approved

    if not authorize_test:
        raise ValueError("test reporting requires explicit authorization")
    plan, event = approved(root, rid, role, calibrated=fit is not None)
    if event is None or (fit is not None and plan["fit"] != fit):
        raise ValueError("missing recorded access or wrong validation fit")
    folder, dest = final_paths(root, event)
    if target is not None and confined(root, target) != dest:
        raise ValueError("test report does not match recorded access")
    context = verified_run(root, rid)
    _, meta, cfg, _, mapping = context
    expected = binding(
        meta, role, event["checkpoint_sha256"], "test", dest.relative_to(root).as_posix()
    )
    ids = sorted(i for i, p in mapping.items() if p == "test")
    expected.update(access=event, expected_ids=ids, count=len(ids))
    if not all(
        confined(folder, p).is_file()
        for p in ("receipt.json", "receipt.sha256.json", "predictions.json")
    ):
        raise ValueError(
            "access consumed without complete staging, stop for review, no inference retry"
        )
    receipt = json.loads((folder / "receipt.json").read_text())
    if json.loads((folder / "receipt.sha256.json").read_text()) != {
        "sha256": file_hash(folder / "receipt.json")
    } or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("invalid staged receipt or access")
    path = folder / "predictions.json"
    if file_hash(path) != receipt.get("predictions_sha256"):
        raise ValueError("invalid staged predictions digest")
    if dest.exists() or target is not None:
        info = json.loads(confined(dest, "evaluation.json").read_text())
        if (
            any(info.get(k) != v for k, v in receipt.items())
            or file_hash(confined(dest, "predictions.json")) != receipt["predictions_sha256"]
            or file_hash(confined(dest, "metrics.json")) != info.get("metrics_sha256")
        ):
            raise ValueError("published test report differs from staged predictions")
    records = json.loads(path.read_text())
    check_records(root, context, "test", records)
    return dest, receipt, cfg, records
