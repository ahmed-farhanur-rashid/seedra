"""Proposed prospective box-only validation. No production gate consumes these artifacts."""

from collections import Counter, defaultdict

import numpy as np
from filelock import FileLock

from ..data.manifest import bundle
from ..data.native import decode_native
from ..schema import confined, file_hash, fingerprint, publish_json
from ..segmentation import candidates
from ..segmentation.cohort import KNOWN, comparison_image, development
from . import localization
from .evidence import METHOD, evidence, historical, read, require

SEED = 20261214
PER_CLASS = 8
PROTOCOL = "independent_box_v1"


def directory(root):
    return confined(root, f"outputs/reports/{localization.VERSION}/{PROTOCOL}")


def proposal(root, index, scores):
    return {
        **evidence(scores),
        "protocol": PROTOCOL,
        "split": index["split"],
        "excluded_cohort": index["fingerprint"],
        "sampling": {
            "joint_classes": 8,
            "per_class": PER_CLASS,
            "partition": "val",
            "seed": SEED,
            "exclude_known": list(KNOWN),
            "group_disjoint": True,
        },
        "annotation": "One blind, tight, native half-open box around all visible specimen pieces",
        "inference": "CUDA after all 64 human boxes are sealed",
        "criteria": {"required_entire_boxes": 64, "allowed_localization_fallbacks": 0},
        "area": "descriptive fraction of native image",
        "sources": {
            path: file_hash(root / path)
            for path in [
                "src/crop/study.py",
                "src/crop/evidence.py",
                "src/crop/reviewer.py",
                "tools/crop_review.html",
                "src/segmentation/cohort.py",
                "configs/segmentation.yaml",
            ]
        },
    }


def assignment(pool, index):
    """Hash-order groups first, then pick a representative. Never rank by crop quality."""
    exclude = {c["group"] for c in index["cases"]}
    exclude.update(row["group"] for sid, row in pool.items() if sid.startswith(KNOWN))
    old = {c["id"] for c in index["cases"]}
    groups = defaultdict(list)
    for sid, row in pool.items():
        if row["partition"] == "val" and row["group"] not in exclude and sid not in old:
            groups[row["group"]].append(sid)

    def order(domain, key):
        return fingerprint([PROTOCOL, SEED, index["split"], domain, key])

    selected = []
    counts = Counter()
    for group in sorted(groups, key=lambda g: order("group", g)):
        sid = min(groups[group], key=lambda i: order("representative", i))
        row = pool[sid]
        label = row["joint"]
        if counts[label] < PER_CLASS:
            selected.append(
                {
                    "id": sid,
                    "group": group,
                    "joint": label,
                    "raw_sha256": row["sha256"],
                    "size": [int(row["width"]), int(row["height"])],
                }
            )
            counts[label] += 1
    require(counts == dict.fromkeys(range(8), PER_CLASS), "insufficient disjoint validation groups")
    return sorted(selected, key=lambda c: order("queue", c["id"]))


def prepare(root, approval=None):
    # No access to the fresh sampling pool before the exact prospective plan is approved.
    _, index, scores = historical(root)
    plan = proposal(root, index, scores)
    token = fingerprint(plan)
    folder = directory(root)
    if approval is None:
        return {
            "proposal": plan,
            "approval_digest": token,
            "cohort_locked": (folder / "cohort.json").is_file(),
        }
    require(approval == token, "explicit approval of exact box protocol required")
    publish_json(folder / "approval.json", {"approved_digest": approval, "plan": plan})
    pool, split = development(root)
    require(split == index["split"], "development split")
    cases = assignment(pool, index)
    manifest = {"protocol_sha256": token, "cases": cases}
    publish_json(folder / "cohort.json", manifest)
    return {"cases": len(cases), "cohort_sha256": fingerprint(manifest)}


def load(root):
    folder = directory(root)
    if not (folder / "cohort.json").is_file():
        raise ValueError("no approved crop cohort")
    _, index, scores = historical(root)
    plan = proposal(root, index, scores)
    token = fingerprint(plan)
    require(
        read(folder / "approval.json") == {"approved_digest": token, "plan": plan},
        "approved proposal",
    )
    pool, split = development(root)
    require(split == index["split"], "split identity")
    manifest = read(folder / "cohort.json")
    require(
        manifest == {"protocol_sha256": token, "cases": assignment(pool, index)},
        "frozen crop cohort",
    )
    return folder, manifest, {c["id"]: pool[c["id"]] for c in manifest["cases"]}, plan


def photo(root, row):
    path = confined(confined(root, row["raw_root"]), row["relative_path"])
    require(file_hash(path) == row["sha256"], "raw image")
    raw, image, _ = decode_native(path)
    require(
        raw.size == image.size == (int(row["width"]), int(row["height"])), "oriented native size"
    )
    return raw, image


def validate_box(box, size):
    require(
        isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box),
        "integer rectangle",
    )
    x, y, r, b = box
    require(0 <= x < r <= size[0] and 0 <= y < b <= size[1], "native rectangle bounds")


def evaluate_box(crop, box, size):
    validate_box(box, size)
    validate_box(list(crop.box), size)
    x, y, r, b = crop.box
    return {
        "box": list(crop.box),
        "human_box": box,
        "contained": x <= box[0] and y <= box[1] and r >= box[2] and b >= box[3],
        "area": (r - x) * (b - y) / (size[0] * size[1]),
        "fallback": crop.fallback,
    }


def summary(rows):
    areas = [r["area"] for r in rows]
    return {
        "n": len(rows),
        "contained": sum(r["contained"] for r in rows),
        "containment_rate": float(np.mean([r["contained"] for r in rows])),
        "fallbacks": sum(bool(r["fallback"]) for r in rows),
        "fallback_rate": float(np.mean([bool(r["fallback"]) for r in rows])),
        "mean_area": float(np.mean(areas)),
        "median_area": float(np.median(areas)),
        "p95_area": float(np.quantile(areas, 0.95)),
        "max_area": max(areas),
    }


def assessment(rows, plan):
    require(
        len({r["id"] for r in rows}) == 64
        and len(rows) == 64
        and Counter(r["joint"] for r in rows) == dict.fromkeys(range(8), PER_CLASS),
        "complete fresh results",
    )
    overall = summary(rows)
    gates = {
        "entire_boxes": overall["contained"] == plan["criteria"]["required_entire_boxes"],
        "fallbacks": overall["fallbacks"] <= plan["criteria"]["allowed_localization_fallbacks"],
    }
    return {
        "historical_verification": plan["historical_verification"],
        "segmentation_quality_gates": plan["segmentation_quality_gates"],
        "crop_gates": gates,
        "independent_crop_validation": "PASS" if all(gates.values()) else "FAIL",
        "production_authorized": False,
        "overall": overall,
        "per_class": {str(k): summary([r for r in rows if r["joint"] == k]) for k in range(8)},
    }


def score(root):
    from .reviewer import seal

    folder, manifest, pool, plan = load(root)
    with FileLock(str(folder / "score.lock"), timeout=0):
        records, receipt = seal(folder, manifest)
        path = folder / "score" / "results.json"
        if path.exists():
            saved = read(path)
            require(
                saved["seal"] == receipt
                and file_hash(path) == read(path.with_name("results-lock.json"))["sha256"],
                "sealed score",
            )
            return saved["decision"]
        variant = next(v for v in candidates.plan(root).candidates if v.name == METHOD)
        net = candidates.model_for(root, "cuda", variant)
        rows = []
        for c in manifest["cases"]:
            sid = c["id"]
            raw, _ = photo(root, pool[sid])
            primary, mask, route = localization.infer(raw, comparison_image(raw), variant, net)
            crop = localization.locate(primary, mask, (raw.height, raw.width))
            rows.append(
                {
                    "id": sid,
                    "joint": c["joint"],
                    "route": route,
                    **evaluate_box(crop, records[sid]["box"], c["size"]),
                }
            )
        decision = assessment(rows, plan)
        report = {"seal": receipt, "plan": plan, "decision": decision, "cases": rows}
        with bundle(path.parent) as stage:
            publish_json(stage / "results.json", report)
            publish_json(stage / "results-lock.json", {"sha256": fingerprint(report)})
        return decision
