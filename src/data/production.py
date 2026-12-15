"""Narrow, post-verification permission for the primary classification study."""

from pathlib import Path

from ..crop import evidence, localization, reviewer, study
from ..schema import confined, file_hash, fingerprint
from ..segmentation import benchmark, candidates, methods, protocols, review
from ..segmentation.cohort import BASE
from . import native
from .manifest import manifest_dir
from .splits import split_dir

VERSION = "research_v1"
CACHE = "native_union_v1"
APPROVAL = "bf9ef697c81a6af7541c6f916d40ce4a98fc5bb032f333555e7935a889b5be24"


def approval(root):
    record = evidence.read(confined(root, f"configs/production/{VERSION}.json"))
    if fingerprint(record) != APPROVAL:
        raise ValueError("unrecognized methodological authorization")
    return record


def box_evidence(root):
    folder, cohort, _, plan = study.load(root)
    report = evidence.read(folder / "score/results.json")
    lock = evidence.read(folder / "score/results-lock.json")
    sealed = evidence.read(folder / "sealed.json")
    refs = {c["id"]: fingerprint(reviewer.history(folder, cohort, c)) for c in cohort["cases"]}
    if (
        lock != {"sha256": file_hash(folder / "score/results.json")}
        or report["seal"] != sealed
        or sealed != {"cohort": fingerprint(cohort), "references": refs}
        or report["plan"] != plan
        or report["decision"] != study.assessment(report["cases"], plan)
        or report["decision"]["independent_crop_validation"] != "FAIL"
    ):
        raise ValueError("independent box evidence differs")
    return {
        "study": study.PROTOCOL,
        "decision": "FAIL",
        "criteria": plan["criteria"],
        "gates": report["decision"]["crop_gates"],
        "plan": fingerprint(plan),
        "cohort": fingerprint(cohort),
        "seal": fingerprint(sealed),
        "results": lock["sha256"],
        "lock": file_hash(folder / "score/results-lock.json"),
    }


def prediction_receipts(root, selection):
    """Validate the reviewed cohort and pin only its automatic prediction receipts."""
    base, index, scores = evidence.historical(root)
    protocols.require_complete(base, evidence.read(base / protocols.MANIFEST))
    variant = next(c for c in candidates.plan(root).candidates if c.name == evidence.METHOD)
    receipts = {}
    for case in index["cases"]:
        sid = case["id"]
        recipe, cohort = selection["recipe"], index["fingerprint"]
        original = benchmark.checked_prediction(
            base / "predictions" / recipe / sid, case["raw_sha256"]
        )
        _, revision = review.reference(base / "references" / sid, case, cohort, original["size"])
        _, info = candidates.checked(base, recipe, variant, case, cohort)
        if (
            original["id"] != sid
            or original["cohort"] != cohort
            or revision != scores[case["role"]]["references"][sid]
            or info["source_meta"] != fingerprint(original)
            or info["device"] != "cuda"
        ):
            raise ValueError(f"historical prediction or reference mismatch: {sid}")
        receipts[sid] = fingerprint(info)
    return receipts


def bindings(root, cfg, manifest, split, receipts):
    base = confined(root, BASE)
    selection = evidence.read(base / "selection.json")
    lock = evidence.read(base / "verification-lock.json")
    methods.check_weights(confined(root, "outputs/pretrained/sam2.1-hiera-small"))
    candidates.verify_large(confined(root, "outputs/pretrained/sam2.1-hiera-large"))
    return {
        "dataset": {
            "raw": cfg.data.raw,
            "catalog": file_hash(confined(root, cfg.data.catalog)),
            "metadata": file_hash(manifest_dir(root, cfg) / "metadata.json"),
            "manifest": manifest,
            "split": split,
            "partition_file": file_hash(split_dir(root, cfg) / "split.json"),
        },
        "segmentation": {
            "decision": "FAIL",
            "selection": fingerprint(selection),
            "lock": fingerprint(lock),
            "verification": lock["report_sha256"],
            "tuning": selection["tune_sha256"],
            "cohort": selection["cohort"],
            "assignment": evidence.ASSIGNMENT,
            "predictions": fingerprint(receipts),
            "recipe": benchmark.recipe(),
            "implementation": candidates.implementation(),
            "configuration": file_hash(confined(root, "configs/segmentation.yaml")),
            "candidate": next(
                c.model_dump()
                for c in candidates.plan(root).candidates
                if c.name == evidence.METHOD
            ),
            "small": {"revision": methods.REVISION, "files": methods.SAM_FILES},
            "large": candidates.pins(),
        },
        "crop_validation": box_evidence(root),
        "preprocessing": {
            "version": cfg.data.cache_version,
            "crop_strategy": localization.VERSION,
            "localization": localization.implementation(),
            "native": file_hash(Path(native.__file__)),
            "writer": file_hash(Path(__file__).with_name("offline.py")),
            "crop_margin": 0.10,
            "neutral": native.NEUTRAL,
            "inference_device": "cuda",
            "views": list(native.VIEWS),
        },
    }


def check_archives(root, bound):
    """Check the locked results on cache open without loading SAM or rescanning all masks."""
    evidence.historical(root)
    folder = study.directory(root)
    crop = bound["crop_validation"]
    if (
        file_hash(folder / "score/results.json") != crop["results"]
        or file_hash(folder / "score/results-lock.json") != crop["lock"]
        or file_hash(folder / "sealed.json") != crop["seal"]
        or file_hash(folder / "cohort.json") != crop["cohort"]
        or file_hash(confined(root, "configs/segmentation.yaml"))
        != bound["segmentation"]["configuration"]
        or candidates.pins() != bound["segmentation"]["large"]
    ):
        raise ValueError("archived evidence differs from authorization")


def protocol(root, cfg, manifest, split, implementation, *, published=None):
    """Recheck source evidence for each offline operation. Readers use the sealed receipts."""
    record = approval(root)
    bound = record["bindings"]
    if (
        cfg.split.kind != "frozen"
        or cfg.data.cache_version != CACHE
        or manifest != bound["dataset"]["manifest"]
        or split != bound["dataset"]["split"]
    ):
        raise ValueError("authorization is specific to the approved cache and frozen dataset")
    if published is None:
        receipts = prediction_receipts(root, evidence.read(confined(root, BASE) / "selection.json"))
        if fingerprint(bindings(root, cfg, manifest, split, receipts)) != fingerprint(bound):
            raise ValueError("live evidence or implementation differs from research authorization")
    else:
        receipts = published["cached_predictions"]
        if fingerprint(receipts) != bound["segmentation"]["predictions"]:
            raise ValueError("published prediction receipts differ from authorization")
        check_archives(root, bound)
    seg = bound["segmentation"]
    return {
        "schema": 2,
        "authorization": VERSION,
        "authorization_sha256": APPROVAL,
        "manifest": manifest,
        "split": split,
        "implementation": implementation,
        "method": seg["candidate"]["name"],
        "candidate": seg["candidate"],
        "recipe": seg["recipe"],
        "cohort": seg["cohort"],
        "cached_predictions": receipts,
        "selection_identity": seg["selection"],
        "tune": seg["tuning"],
        "verification": seg["verification"],
        "verification_decision": seg["decision"],
        "box_validation": bound["crop_validation"]["results"],
        "box_decision": bound["crop_validation"]["decision"],
        **bound["preprocessing"],
    }
