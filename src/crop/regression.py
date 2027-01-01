"""Retrospective geometry only on the original 200 cases. No production artifacts."""

import csv
import io
import sys
from pathlib import Path

import cv2
import numpy as np

from ..data.native import padded_box
from ..schema import canonical, confined, file_hash, fingerprint, publish, publish_json
from ..segmentation import benchmark, candidates, methods, review, routing
from ..segmentation.cohort import comparison_image, oriented
from . import localization
from .evidence import METHOD, evidence, historical, require


def measure(ref, box):
    x, y, r, b = box
    h, w = ref.shape
    return {
        "containment": int(ref[y:b, x:r].sum()) / int(ref.sum()),
        "area": (r - x) * (b - y) / (w * h),
    }


def compare(proposal, mask, ref, shape):
    truth = methods.resize_mask(ref, shape)
    old = padded_box(methods.resize_mask(mask, shape))
    new = localization.locate(proposal, mask, shape)
    require(
        new.box[0] <= old[0]
        and new.box[1] <= old[1]
        and new.box[2] >= old[2]
        and new.box[3] >= old[3],
        "crop shrank",
    )
    return {
        "shape": list(shape),
        "old": dict(box=list(old), **measure(truth, old)),
        "union": dict(box=list(new.box), fallback=new.fallback, **measure(truth, new.box)),
    }


def summarize(rows):
    out = {"n": len(rows), "fallbacks": sum(bool(r["native"]["union"]["fallback"]) for r in rows)}
    for grid in ("comparison", "native"):
        out[grid] = {}
        for policy in ("old", "union"):
            items = [r[grid][policy] for r in rows]
            worst = min(items, key=lambda r: r["containment"])
            out[grid][policy] = {
                "minimum": worst["containment"],
                "mean_containment": float(np.mean([r["containment"] for r in items])),
                "full_containment": sum(r["containment"] == 1 for r in items),
                "below_095": sum(r["containment"] < 0.95 for r in items),
                "mean_area": float(np.mean([r["area"] for r in items])),
                "max_area": max(r["area"] for r in items),
            }
        out[grid]["boxes_changed"] = sum(
            r[grid]["old"]["box"] != r[grid]["union"]["box"] for r in rows
        )
    return out


def inspect_case(root, base, case, source, report, variant, row):
    sid = case["id"]
    cohort = report["cohort"]
    version = report["recipe"]
    orig = base / "predictions" / version / sid
    meta = benchmark.checked_prediction(orig, case["raw_sha256"])
    require(meta["id"] == sid and meta["cohort"] == cohort, "original prediction")
    directory, info = candidates.checked(base, version, variant, case, cohort)
    require(
        info["source_meta"] == fingerprint(meta) and info["route"] == row["route"], "cascade source"
    )
    raw = oriented(root, source)
    view = comparison_image(raw)
    require(list(view.size) == meta["size"], "image dimensions")
    primary = None
    source_name = "none"
    for name in ("lab", "sobel"):
        primary = methods.components(benchmark.read_mask(orig / (name + ".png")))
        if primary is not None:
            source_name = name
            break
    require(np.array_equal(primary, routing.localize(raw, view)), "cached and live localization")
    mask = benchmark.read_mask(directory / "mask.png")
    bg = benchmark.read_mask(directory / "bg.png")
    mask.flags.writeable = bg.flags.writeable = False
    ref, revision = review.reference(base / "references" / sid, case, cohort, view.size)
    require(revision == report["references"][sid], "human reference")
    comparison = compare(primary, mask, ref, ref.shape)
    native = compare(primary, mask, ref, (raw.height, raw.width))
    require(
        native["old"]["box"] == row["crop_box"]
        and native["old"]["containment"] == row["crop_containment"],
        "archived crop",
    )
    require(
        np.array_equal(bg, methods.background_region(np.asarray(view), mask)), "background tiles"
    )
    metrics = benchmark.scores(mask, ref, bg)
    require(
        all(row[k] == value for k, value in metrics.items()), "all archived segmentation metrics"
    )
    require(
        np.array_equal(mask, benchmark.read_mask(directory / "mask.png")), "foreground integrity"
    )
    return {
        "id": sid,
        "role": case["role"],
        "joint": case["joint"],
        "route": row["route"],
        "primary": source_name,
        "reference": revision,
        "files": info["files"],
        "metrics": metrics,
        "comparison": comparison,
        "native": native,
    }


def run(root):
    base, index, scores = historical(root)
    variant = next(c for c in candidates.plan(root).candidates if c.name == METHOD)
    cases = {c["id"]: c for c in index["cases"]}
    require(
        len(cases) == 200 and len({c["group"] for c in cases.values()}) == 200,
        "benchmark cardinality",
    )
    # Development-only source inventory. Do not enumerate classification photographs.
    with (root / "results/audits/initial_dataset_audit/features.csv").open(newline="") as f:
        sources = {
            r["sample_id"]: {
                "relative_path": r["relative_path"],
                "raw_root": "data/raw",
                "sha256": cases[r["sample_id"]]["raw_sha256"],
            }
            for r in csv.DictReader(f)
            if r["sample_id"] in cases
        }
    cv2.setNumThreads(1)
    results = []
    summary = {}
    for role, count in (("tune", 80), ("verify", 120)):
        report = scores[role]
        before = len(results)
        for row in report["cases"]:
            if row["method"] != METHOD:
                continue
            sid = row["id"]
            require(cases[sid]["role"] == role, "role")
            results.append(inspect_case(root, base, cases[sid], sources[sid], report, variant, row))
            if len(results) % 20 == 0:
                print(f"Retrospective check {len(results)}/200", file=sys.stderr, flush=True)
        require(len(results) - before == count, "sample size")
        summary[role] = summarize(results[before:])
    require({r["id"] for r in results} == set(cases), "case coverage")
    manifest = {
        **evidence(scores),
        "purpose": "retrospective_regression",
        "independent_crop_validation": "pending_approval",
        "analysis": file_hash(Path(__file__)),
        "source_reports": {k: fingerprint(v) for k, v in scores.items()},
        "case_digest": fingerprint(results),
        "unchanged_masks_metrics_and_backgrounds": len(results),
        "summary": summary,
    }
    dest = confined(
        root, f"outputs/reports/{localization.VERSION}/regression-{fingerprint(manifest)[:16]}"
    )
    publish_json(dest / "cases.json", results)
    rows = [
        {
            "id": r["id"],
            "role": r["role"],
            "joint": r["joint"],
            "primary": r["primary"],
            "fallback": r["native"]["union"]["fallback"],
            **{
                f"{grid}_{p}_{k}": canonical(r[grid][p][k])
                for grid in ("native", "comparison")
                for p in ("old", "union")
                for k in ("box", "containment", "area")
            },
        }
        for r in results
    ]
    path = dest / "cases.csv"
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    publish(path, lambda stream: stream.write(out.getvalue().encode()))
    publish_json(dest / "summary.json", manifest)
    return {"directory": str(dest), "summary": summary}
