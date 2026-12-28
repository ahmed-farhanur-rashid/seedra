"""Frozen EXIF-based temporal development stress-test split (train + val only)."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from pillow_heif import register_heif_opener

from seedra.data.splits import allocate
from seedra.schema import confined, file_hash, fingerprint
from seedra.training import runs

register_heif_opener()

EXPECTED_EARLY_TOTAL = 2728
EXPECTED_EARLY_COUNTS = [475, 76, 550, 431, 558, 62, 481, 95]
EXPECTED_LATE_TOTAL = 1563
EXPECTED_LATE_COUNTS = [150, 467, 90, 6, 94, 532, 158, 66]
EXPECTED_UNDATED_TOTAL = 1
EXPECTED_BLOCKS = 12
EXPECTED_CONTIGUOUS_RUNS = 24
EARLY_MONTHS = frozenset({"2026-01", "2026-04"})
LATE_MONTHS = frozenset({"2026-09", "2026-10"})
TEMPORAL_SEED = 42
TEMPORAL_VAL_FRACTION = 0.15


def _extract_exif_date_time(path: Path) -> str | None:
    with Image.open(path) as im:
        exif = im.getexif()
        dt = exif.get_ifd(0x8769).get(36867)
    return str(dt) if dt else None


def _summarize_blocks(date_times_by_sid: dict[str, str | None], label_of: dict[str, int]):
    by_date: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sid, dt in date_times_by_sid.items():
        if dt is not None:
            d = dt[:10].replace(":", "-")
            by_date[d].append((dt, label_of[sid]))
    blocks = []
    for d in sorted(by_date):
        items = sorted(by_date[d])
        runs_list = []
        for dt, c in items:
            if not runs_list or runs_list[-1]["class"] != c:
                runs_list.append({"class": c, "n": 1, "start": dt[11:16], "end": dt[11:16]})
            else:
                runs_list[-1]["n"] += 1
                runs_list[-1]["end"] = dt[11:16]
        blocks.append(
            {
                "date": d,
                "n": len(items),
                "unique_classes": len({c for _, c in items}),
                "contiguous_blocks": len(runs_list),
                "runs": runs_list,
            }
        )
    return blocks


def compute_temporal_split(
    root: Path,
    *,
    strict_primary_counts: bool = True,
    date_overrides: dict[str, str | None] | None = None,
    split_version: str = "classification_v2",
    raw_dir: str = "data/raw",
    manifest_csv: str = "data/manifests/primary_v1/manifest.csv",
) -> dict[str, object]:
    """Reproduce wave split strictly from original train+val IDs using EXIF DateTimeOriginal."""
    root = Path(root).resolve()
    split_path = confined(root, f"data/splits/{split_version}/split.json")
    split_data = json.loads(split_path.read_text())
    orig_mapping: dict[str, str] = split_data["mapping"]
    orig_groups: dict[str, str] = split_data["groups"]

    # Strictly keep ONLY train + val IDs; never inspect test IDs or files.
    dev_ids = sorted(sid for sid, p in orig_mapping.items() if p in ("train", "val"))
    dev_set = set(dev_ids)

    manifest_rows: dict[str, dict[str, object]] = {}
    with confined(root, manifest_csv).open(newline="") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"]
            if sid in dev_set:
                manifest_rows[sid] = {
                    **row,
                    "joint": int(row["joint"]),
                }
    if set(manifest_rows) != dev_set:
        raise ValueError("manifest missing dev sample IDs")

    label_of = {sid: int(manifest_rows[sid]["joint"]) for sid in dev_ids}
    dt_of: dict[str, str | None] = {}
    wave_of: dict[str, str] = {}
    for sid in dev_ids:
        if date_overrides is not None:
            dt = date_overrides.get(sid)
        else:
            img_path = confined(root, f"{raw_dir}/{manifest_rows[sid]['relative_path']}")
            dt = _extract_exif_date_time(img_path)
        dt_of[sid] = dt
        if dt is None:
            wave_of[sid] = "undated"
        else:
            month = dt[:7].replace(":", "-")
            if month in EARLY_MONTHS:
                wave_of[sid] = "early"
            elif month in LATE_MONTHS:
                wave_of[sid] = "late"
            else:
                raise ValueError(f"unexpected EXIF capture month {month} for dev sample {sid}")

    blocks = _summarize_blocks(dt_of, label_of)
    early_ids = [s for s in dev_ids if wave_of[s] == "early"]
    late_ids = [s for s in dev_ids if wave_of[s] == "late"]
    undated_ids = [s for s in dev_ids if wave_of[s] == "undated"]

    early_counts = [Counter(label_of[s] for s in early_ids)[c] for c in range(8)]
    late_counts = [Counter(label_of[s] for s in late_ids)[c] for c in range(8)]

    if strict_primary_counts:
        if len(dev_ids) != 4292:
            raise ValueError(f"expected 4292 dev samples, got {len(dev_ids)}")
        if len(early_ids) != EXPECTED_EARLY_TOTAL or early_counts != EXPECTED_EARLY_COUNTS:
            raise ValueError(f"early wave mismatch: n={len(early_ids)}, counts={early_counts}")
        if len(late_ids) != EXPECTED_LATE_TOTAL or late_counts != EXPECTED_LATE_COUNTS:
            raise ValueError(f"late wave mismatch: n={len(late_ids)}, counts={late_counts}")
        if len(undated_ids) != EXPECTED_UNDATED_TOTAL:
            raise ValueError(f"expected {EXPECTED_UNDATED_TOTAL} undated, got {len(undated_ids)}")
        if len(blocks) != EXPECTED_BLOCKS:
            raise ValueError(f"expected {EXPECTED_BLOCKS} dates, got {len(blocks)}")
        if sum(b["contiguous_blocks"] for b in blocks) != EXPECTED_CONTIGUOUS_RUNS:
            raise ValueError("unexpected contiguous block count")

    early_groups = {orig_groups[s] for s in early_ids}
    late_groups = {orig_groups[s] for s in late_ids}
    cross_groups = sorted(early_groups & late_groups)
    cross_group_set = set(cross_groups)
    excluded_early = sorted(s for s in early_ids if orig_groups[s] in cross_group_set)
    kept_early = [s for s in early_ids if orig_groups[s] not in cross_group_set]

    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for sid in kept_early:
        by_group[orig_groups[sid]].append(manifest_rows[sid])
    inner_groups = [by_group[g] for g in sorted(by_group)]
    inner_map = allocate(
        inner_groups,
        ("train", "val"),
        (1.0 - TEMPORAL_VAL_FRACTION, TEMPORAL_VAL_FRACTION),
        TEMPORAL_SEED,
    )

    mapping: dict[str, str] = {}
    for sid in sorted(inner_map):
        mapping[sid] = inner_map[sid]
    for sid in sorted(late_ids):
        mapping[sid] = "late"

    train_ids = sorted(s for s, p in mapping.items() if p == "train")
    val_ids = sorted(s for s, p in mapping.items() if p == "val")
    late_ids_sorted = sorted(late_ids)

    # Disjointness and exact reconciliation checks.
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(late_ids_sorted)
    assert set(val_ids).isdisjoint(late_ids_sorted)
    assert set(excluded_early).isdisjoint(mapping)
    assert set(undated_ids).isdisjoint(mapping)

    g_train = {orig_groups[s] for s in train_ids}
    g_val = {orig_groups[s] for s in val_ids}
    g_late = {orig_groups[s] for s in late_ids_sorted}
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_late)
    assert g_val.isdisjoint(g_late)

    for part_name, ids in (("train", train_ids), ("val", val_ids), ("late", late_ids_sorted)):
        present = {label_of[s] for s in ids}
        if present != set(range(8)):
            raise ValueError(
                f"temporal partition {part_name} missing classes: {set(range(8)) - present}"
            )

    if len(train_ids) + len(val_ids) + len(excluded_early) + len(late_ids_sorted) + len(
        undated_ids
    ) != len(dev_ids):
        raise ValueError("temporal split reconciliation failed")

    counts = {
        part_name: [Counter(label_of[s] for s in ids)[c] for c in range(8)]
        for part_name, ids in (("train", train_ids), ("val", val_ids), ("late", late_ids_sorted))
    }
    doc = {
        "schema": 1,
        "kind": "temporal_development_stress_test",
        "source_split_version": split_version,
        "source_split_fingerprint": split_data.get("fingerprint"),
        "seed": TEMPORAL_SEED,
        "val_fraction": TEMPORAL_VAL_FRACTION,
        "early_months": sorted(EARLY_MONTHS),
        "late_months": sorted(LATE_MONTHS),
        "totals": {
            "dev_input": len(dev_ids),
            "early_raw": len(early_ids),
            "late": len(late_ids_sorted),
            "undated_omitted": len(undated_ids),
            "cross_wave_groups": len(cross_groups),
            "excluded_early_cross_wave": len(excluded_early),
            "train": len(train_ids),
            "val": len(val_ids),
        },
        "group_totals": {
            "train": len(g_train),
            "val": len(g_val),
            "late": len(g_late),
        },
        "class_counts": {
            "early_raw": early_counts,
            "late": late_counts,
            **counts,
        },
        "blocks": blocks,
        "excluded_early_ids": excluded_early,
        "undated_ids": undated_ids,
        "cross_wave_groups": cross_groups,
        "groups": {s: orig_groups[s] for s in mapping},
        "mapping": dict(sorted(mapping.items())),
    }
    doc["fingerprint"] = fingerprint(doc)
    return doc


def temporal_split_paths(root: Path) -> tuple[Path, Path]:
    base = confined(root, "outputs/robustness")
    return confined(base, "temporal_split.json"), confined(base, "temporal_split.sha256.json")


def build_temporal_split(
    root: Path,
    *,
    write: bool = True,
    strict_primary_counts: bool = True,
    date_overrides: dict[str, str | None] | None = None,
    split_version: str = "classification_v2",
    raw_dir: str = "data/raw",
    manifest_csv: str = "data/manifests/primary_v1/manifest.csv",
) -> dict[str, object]:
    """Load existing verified frozen temporal split, or compute and freeze it once."""
    root = Path(root).resolve()
    data_path, sha_path = temporal_split_paths(root)
    if data_path.exists():
        return load_temporal_split(root)
    doc = compute_temporal_split(
        root,
        strict_primary_counts=strict_primary_counts,
        date_overrides=date_overrides,
        split_version=split_version,
        raw_dir=raw_dir,
        manifest_csv=manifest_csv,
    )
    if write:
        data_path.parent.mkdir(parents=True, exist_ok=True)
        runs.put_json(data_path, doc)
        runs.put_json(sha_path, {"sha256": file_hash(data_path), "fingerprint": doc["fingerprint"]})
    return doc


def load_temporal_split(root: Path) -> dict[str, object]:
    root = Path(root).resolve()
    data_path, sha_path = temporal_split_paths(root)
    if not data_path.is_file() or not sha_path.is_file():
        raise ValueError("temporal split receipt missing")
    sha_rec = json.loads(sha_path.read_text())
    if file_hash(data_path) != sha_rec.get("sha256"):
        raise ValueError("temporal split digest mismatch")
    doc = json.loads(data_path.read_text())
    fp = doc.pop("fingerprint")
    if fingerprint(doc) != fp or fp != sha_rec.get("fingerprint"):
        raise ValueError("temporal split fingerprint mismatch")
    doc["fingerprint"] = fp
    return doc
