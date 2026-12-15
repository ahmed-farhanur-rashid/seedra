"""Manually scheduled postprocessing of completed runs and their cached logits."""

import json
from typing import Literal

import yaml
from filelock import FileLock
from pydantic import Field

from ..config import Options
from ..schema import confined, file_hash
from ..training import runs
from .curves import curves
from .report import evaluate
from .temperature import cached, calibration_job


class Schedule(Options):
    checkpoint: Literal["best", "last"] = "best"
    run_ids: list[str] = Field(default_factory=list)
    operations: list[
        Literal["curves", "validation", "fit", "assessment", "test", "calibrated_test"]
    ]


def schedule(root, spec_path, ids, execute=False, authorize_test=False):
    spec = Schedule.model_validate(yaml.safe_load(confined(root, spec_path).read_text()))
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
    results = []
    for rid in ids:
        run, meta, _ = runs.get(root, rid)
        if json.loads((run / "state.json").read_text())["status"] != "completed":
            raise ValueError("completed run required")
        if "fit" in spec.operations and {"test", "calibrated_test"}.intersection(spec.operations):
            raise ValueError(
                "complete optional validation fitting separately before final evaluation"
            )
        digest = file_hash(runs.verified_checkpoint(root, meta, spec.checkpoint))
        with FileLock(str(run / ".analysis.lock"), timeout=0):

            def evaluation(part, rid=rid, run=run, digest=digest):
                receipts = sorted((run / "evaluations").glob(part + "-*/evaluation.json"))
                if part == "val":
                    receipts.sort(
                        key=lambda p: not (p.parent / "temperature/fit.sha256.json").is_file()
                    )
                for receipt in receipts:
                    info = json.loads(receipt.read_text())
                    if (
                        info["checkpoint_sha256"] == digest
                        and info["checkpoint"] == spec.checkpoint
                        and info["partition"] == part
                    ):
                        path = receipt.parent.relative_to(root).as_posix()
                        cached(root, path)
                        return path
                if part == "val" and "calibrated_test" in spec.operations:
                    raise ValueError(
                        "complete validation and calibration before confirmatory access"
                    )
                return evaluate(root, rid, part, authorize_test, spec.checkpoint)["evaluation"]

            if "calibrated_test" in spec.operations:
                calibration_job(root, evaluation("val"), require_existing=True)
            for op in spec.operations:
                if op == "curves":
                    value = curves(root, rid)
                elif op in ("validation", "test"):
                    value = evaluation("val" if op == "validation" else "test")
                else:
                    val = evaluation("val")
                    if op == "fit":
                        value = calibration_job(root, val)
                    else:
                        target = evaluation("test") if op == "calibrated_test" else val
                        value = calibration_job(root, val, target)
                results.append({"id": rid, "operation": op, "result": value})
    return results
