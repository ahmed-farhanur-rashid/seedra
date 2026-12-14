"""Read the archived segmentation decision without ever calling select or evaluate."""

import json

from ..schema import confined, file_hash, fingerprint
from ..segmentation import benchmark, candidates, protocols
from ..segmentation.cohort import BASE
from . import localization

SELECTION = "5c4a1630657a9cbf3ccc4a82a13f1a34b165a6b4288c64cd9ea7b653641ed464"
LOCK = "ce364d566e8cd9e0b5d092f1cbb7a0a434f9caae56df400e3585f0fc2d466d13"
ASSIGNMENT = "c656efce59ac6b9c6a74d3cda68f166da4065d5106d66a7b3cb1d2d6b67042f7"
METHOD = "fragment_individual"


def read(path):
    return json.loads(path.read_text())


def require(valid, what):
    if not valid:
        raise ValueError(f"crop study integrity check failed: {what}")


def historical(root):
    base = confined(root, BASE)
    index = read(base / "cohort/index.json")
    require(
        fingerprint({k: v for k, v in index.items() if k != "fingerprint"}) == index["fingerprint"],
        "benchmark cohort",
    )
    selection = read(base / "selection.json")
    lock = read(base / "verification-lock.json")
    require(
        file_hash(base / "selection.json") == SELECTION == lock["selection_sha256"]
        and file_hash(base / "verification-lock.json") == LOCK
        and selection["method"] == METHOD,
        "historical locks",
    )
    protocol = protocols.locked_protocol(root, index, base)
    require(fingerprint(protocol) == ASSIGNMENT, "original assignment")
    scores = {}
    for role, digest in (("tune", selection["tune_sha256"]), ("verify", lock["report_sha256"])):
        report = read(base / "scores" / f"{role}-{digest[:16]}.json")
        require(
            fingerprint(report) == digest
            and report["role"] == role
            and report["cohort"] == index["fingerprint"],
            role,
        )
        scores[role] = report
    original = scores["verify"]
    summary = original["summary"][METHOD]
    require(
        original["selected_on_tune"] == METHOD
        and original["verified"] is False
        and summary["gates"] == benchmark.acceptance(summary, candidates.plan(root).criteria)
        and not summary["gates"]["crop"],
        "historical decision",
    )
    return base, index, scores


def evidence(scores):
    summary = scores["verify"]["summary"][METHOD]
    return {
        "selection_sha256": SELECTION,
        "verification_lock_sha256": LOCK,
        "historical_verification": "FAIL",
        "original_gates": summary["gates"],
        "segmentation_quality_gates": {k: v for k, v in summary["gates"].items() if k != "crop"},
        "method": METHOD,
        "crop_strategy": localization.VERSION,
        "crop_implementation": localization.implementation(),
        "production_authorized": False,
    }
