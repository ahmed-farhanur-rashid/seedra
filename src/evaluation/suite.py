"""Manually scheduled postprocessing of completed runs and their cached logits."""

import json
from typing import Literal

from filelock import FileLock
from pydantic import Field

from ..config import Options
from ..data.holdout import approved
from ..schema import file_hash
from ..training import runs
from .curves import curves
from .receipts import cached
from .report import evaluate, recover_test
from .temperature import calibration_job


class Schedule(Options):
    checkpoint: Literal["best", "last"] = "best"
    run_ids: list[str] = Field(default_factory=list)
    operations: list[
        Literal["curves", "validation", "fit", "assessment", "test", "calibrated_test"]
    ]


REPORTS = {
    "postprocess": ["curves", "validation"],
    "temperature": ["validation", "fit", "assessment"],
    "final": ["test"],
    "temperature_final": ["test", "calibrated_test"],
}


def schedule(root, report, ids, execute=False, authorize_test=False):
    if report not in REPORTS:
        raise ValueError("unknown report")
    spec = Schedule(operations=REPORTS[report])
    return run_schedule(root, spec, ids, execute, authorize_test)


def run_schedule(root, spec, ids, execute, authorize_test):
    ids = list(dict.fromkeys([*spec.run_ids, *ids]))
    if not ids:
        raise ValueError("supply one or more completed run IDs")
    jobs = [
        {"run_id": rid, "checkpoint": spec.checkpoint, "operations": spec.operations} for rid in ids
    ]
    if not execute:
        return {"full_training_runs": 0, "optimization_trials": 0, "planned": jobs}
    if {"test", "calibrated_test"}.intersection(spec.operations) and not authorize_test:
        raise ValueError("test stage requires explicit operator authorization")
    final = bool({"test", "calibrated_test"}.intersection(spec.operations))
    scaled = "calibrated_test" in spec.operations
    if final and set(spec.operations) - {"test", "calibrated_test"}:
        raise ValueError("complete development operations separately before final evaluation")
    if final:
        # Reject an invalid schedule before consuming even the first member.
        for rid in ids:
            approved(root, rid, spec.checkpoint, calibrated=scaled)
    results = []
    for rid in ids:
        run, meta, _ = runs.get(root, rid)
        if json.loads((run / "state.json").read_text())["status"] != "completed":
            raise ValueError("completed run required")
        with FileLock(str(run / ".analysis.lock"), timeout=0):
            if final:
                plan, event = approved(root, rid, spec.checkpoint, calibrated=scaled)
                if event:
                    result = recover_test(root, rid, spec.checkpoint, authorize_test=authorize_test)
                else:
                    result = evaluate(root, rid, "test", authorize_test, spec.checkpoint)
                path = result["evaluation"]
            elif set(spec.operations) - {"curves"}:
                path = validation_path(root, run, meta, spec.checkpoint)
            for op in spec.operations:
                if op == "curves":
                    value = curves(root, rid)
                elif op in ("validation", "test"):
                    value = path
                elif op == "calibrated_test":
                    value = calibration_job(
                        root, plan["fit"]["validation"], path, authorize_test=authorize_test
                    )
                else:
                    value = calibration_job(root, path, path if op == "assessment" else None)
                results.append({"id": rid, "operation": op, "result": value})
    return results


def validation_path(root, run, meta, role):
    digest = file_hash(runs.verified_checkpoint(root, meta, role))
    matches = []
    for receipt in (run / "evaluations").glob("val-*/evaluation.json"):
        info = json.loads(receipt.read_text())
        if info.get("checkpoint") == role and info.get("checkpoint_sha256") == digest:
            matches.append(receipt.parent.relative_to(root).as_posix())
    if len(matches) > 1:
        raise ValueError("ambiguous validation evaluations, use explicit validation path")
    if matches:
        cached(root, matches[0], role=role)
        return matches[0]
    return evaluate(root, meta["id"], "val", checkpoint=role)["evaluation"]
