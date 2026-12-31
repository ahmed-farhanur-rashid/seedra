"""Optional additional training-only manifest validation, provenance audit, and isolated cache.

Reuses the frozen `native_union_v1` preprocessing method for new photos ONLY without modifying
SHA-256-locked `src/data/offline.py`, `src/data/native.py`, `src/data/production.py`,
`data/preprocessed/records/native_union_v1/`, `data/dataset.csv`, or `classification_v4_burst_70_15_15`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import uuid
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import PngImagePlugin

from seedra.crop import localization
from seedra.data import native, offline
from seedra.data.augment import compute_joint_class_weights
from seedra.data.images import decode
from seedra.schema import (
    ATTRS,
    VOCAB,
    confined,
    file_hash,
    fingerprint,
    joint_id,
    publish,
    publish_json,
)
from seedra.segmentation import candidates
from seedra.segmentation.cohort import comparison_image
from seedra.segmentation.methods import background_region

EXTRA_CACHE_VERSION = "extra_v1"
EXTRA_MANIFEST_SCHEMA = 1
FROZEN_SOURCE_PROTOCOL = "native_union_v1"
RED_A_STAR_DIAGNOSTIC_THRESHOLD = 20.0

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "filename": ("filename", "relative_path", "file", "image", "image_path"),
    "specimen_id": ("specimen_id", "sample_id", "id"),
    "lot_id": ("lot_id", "packet_id", "packet_or_lot_id", "packet_lot_id"),
    "session_id": ("session_id", "session"),
    "quality": ("quality", "grade"),
    "defect_reason": (
        "defect_reason",
        "visible_defect",
        "visible_defect_or_reason",
        "reason",
        "grade_reason",
    ),
    "reviewer": ("reviewer",),
    "license_status": ("license_status", "license_type"),
    "crop_type": ("crop_type", "crop"),
    "flagged": ("flagged", "uncertain", "is_uncertain", "flag", "needs_review"),
    "partition": ("partition", "split"),
}

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "filename",
    "specimen_id",
    "lot_id",
    "session_id",
    "quality",
    "defect_reason",
    "reviewer",
)

_FALSY_FLAGS: frozenset[str] = frozenset({"", "0", "false", "no", "n", "ok", "clear", "none"})
_QUALITY_MAP: dict[str, str] = {"good": "good", "bad": "bad", "defective": "bad"}


def _norm_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:32] or "extra"


def _resolve_columns(fieldnames: list[str] | None) -> dict[str, str]:
    if not fieldnames:
        raise ValueError("additional training manifest CSV has no header")
    norm_to_raw: dict[str, str] = {}
    for raw_name in fieldnames:
        norm = _norm_header(raw_name)
        if norm in norm_to_raw:
            raise ValueError(f"duplicate CSV column after normalization: {raw_name!r}")
        norm_to_raw[norm] = raw_name

    resolved: dict[str, str] = {}
    for canonical_name, aliases in _COLUMN_ALIASES.items():
        matches = [norm_to_raw[a] for a in aliases if a in norm_to_raw]
        if len(matches) > 1:
            raise ValueError(f"ambiguous CSV columns for {canonical_name}: {matches}")
        if matches:
            resolved[canonical_name] = matches[0]

    missing = [col for col in _REQUIRED_COLUMNS if col not in resolved]
    if missing:
        raise ValueError(
            f"additional training manifest missing required columns: {missing} "
            f"(found headers: {list(fieldnames)})"
        )
    return resolved


def _extra_sample_id(specimen_id: str) -> str:
    return f"extra_{uuid.uuid5(uuid.NAMESPACE_URL, f'seedra:extra_train:v1:{specimen_id}').hex}"


def _pixel_digest_and_meta(path: Path) -> tuple[str, int, int, str]:
    img, fmt = decode(path)
    digest = hashlib.sha256(f"RGB:{img.size}:".encode())
    digest.update(img.tobytes())
    return digest.hexdigest(), int(img.width), int(img.height), str(fmt)


def _is_under(path: Path, ancestor: Path) -> bool:
    try:
        path.resolve().relative_to(ancestor.resolve())
        return True
    except ValueError:
        return False


def _assert_isolated_cache_dir(root: Path, cache_dir: Path) -> Path:
    root = Path(root).resolve()
    cdir = Path(cache_dir).resolve()
    pre = (root / "data/preprocessed").resolve()
    forbidden = [
        pre,
        pre / "records" / FROZEN_SOURCE_PROTOCOL,
        pre / "uncropped" / FROZEN_SOURCE_PROTOCOL,
        pre / "cropped" / FROZEN_SOURCE_PROTOCOL,
        pre / "segmented" / FROZEN_SOURCE_PROTOCOL,
        pre / "masks" / FROZEN_SOURCE_PROTOCOL,
    ]
    for target in forbidden:
        if cdir == target or (target != pre and _is_under(cdir, target)):
            raise ValueError(
                f"additional training cache directory must stay separate from {FROZEN_SOURCE_PROTOCOL}: {cdir}"
            )
    return cdir


def default_extra_cache_dir(root: Path, tag: str) -> Path:
    return _assert_isolated_cache_dir(root, Path(root).resolve() / "data/preprocessed/extra" / tag)


def validate_extra_train_manifest(
    root: Path,
    manifest_csv: Path,
    *,
    existing_rows: list[dict[str, object]],
    existing_mapping: dict[str, str],
    images_root: Path | None = None,
) -> dict[str, object]:
    """Validate an optional additional training-only CSV against existing IDs and hash records.

    Checks strictly against existing metadata (`existing_rows` + `existing_mapping`), covering
    all existing partitions (`train`, `val`, `test`, and `quarantined`) WITHOUT reading any
    existing dataset image or test pixel.
    """
    root = Path(root).resolve()
    csv_path = Path(manifest_csv).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"additional training manifest not found: {csv_path}")

    img_root = Path(images_root).resolve() if images_root is not None else csv_path.parent.resolve()
    if not img_root.is_dir():
        raise FileNotFoundError(f"additional images root directory not found: {img_root}")

    raw_dir = (root / "data/raw").resolve()
    pre_dir = (root / "data/preprocessed").resolve()

    # Build read-only metadata indices across ALL existing partitions (train, val, test, quarantined).
    existing_sample_ids: dict[str, str] = {}
    existing_specimen_ids: dict[str, tuple[str, str]] = {}
    existing_sha256: dict[str, tuple[str, str]] = {}
    existing_pixel_sha256: dict[str, tuple[str, str]] = {}
    for er in existing_rows:
        esid = str(er["sample_id"])
        part = str(existing_mapping.get(esid, "quarantined"))
        existing_sample_ids[esid] = part
        esp = str(er.get("specimen_id") or "").strip()
        if esp:
            existing_specimen_ids[esp] = (esid, part)
        esha = str(er.get("sha256") or "").strip().lower()
        if esha:
            existing_sha256[esha] = (esid, part)
        epix = str(er.get("pixel_sha256") or "").strip().lower()
        if epix:
            existing_pixel_sha256[epix] = (esid, part)
    for esid, part in existing_mapping.items():
        existing_sample_ids.setdefault(str(esid), str(part))

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        col = _resolve_columns(list(reader.fieldnames) if reader.fieldnames else None)
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"additional training manifest has 0 rows: {csv_path}")

    errors: list[str] = []
    parsed: list[dict[str, object]] = []
    seen_specimen: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_specimen_ci: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_sha: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_pix: dict[str, list[dict[str, object]]] = defaultdict(list)

    for line_no, raw_row in enumerate(raw_rows, start=2):
        if None in raw_row or any(raw_row.get(v) is None for v in col.values()):
            errors.append(f"row {line_no}: malformed CSV row with missing/extra columns")
            continue

        rel = str(raw_row[col["filename"]]).strip()
        specimen_id = str(raw_row[col["specimen_id"]]).strip()
        lot_id = str(raw_row[col["lot_id"]]).strip()
        session_id = str(raw_row[col["session_id"]]).strip()
        raw_qual = str(raw_row[col["quality"]]).strip().lower()
        defect_reason = str(raw_row[col["defect_reason"]]).strip()
        reviewer = str(raw_row[col["reviewer"]]).strip()

        lic = (
            str(raw_row[col["license_status"]]).strip().lower()
            if "license_status" in col
            else "licensed"
        )
        crop = str(raw_row[col["crop_type"]]).strip().lower() if "crop_type" in col else "usta"
        flagged_val = str(raw_row[col["flagged"]]).strip().lower() if "flagged" in col else ""
        part_val = str(raw_row[col["partition"]]).strip().lower() if "partition" in col else ""

        row_errs: list[str] = []
        if not rel:
            row_errs.append("empty filename")
        if not specimen_id:
            row_errs.append("empty specimen_id")
        if not lot_id:
            row_errs.append("empty lot_id")
        if not session_id:
            row_errs.append("empty session_id")
        if not reviewer:
            row_errs.append("empty reviewer")

        if part_val and part_val != "train":
            row_errs.append(
                f"invalid partition {part_val!r}: additional manifest rows may enter training only"
            )
        if flagged_val not in _FALSY_FLAGS:
            row_errs.append(
                f"unresolved flagged/uncertain case ({raw_row[col['flagged']]!r}); resolve before inclusion"
            )

        qual = _QUALITY_MAP.get(raw_qual)
        if qual is None:
            row_errs.append(f"invalid quality {raw_row[col['quality']]!r} (expected good/bad)")
        if lic not in VOCAB["license_status"]:
            row_errs.append(f"invalid license_status {lic!r}")
        if crop not in VOCAB["crop_type"]:
            row_errs.append(f"invalid crop_type {crop!r}")

        img_path: Path | None = None
        if rel:
            try:
                candidate = confined(img_root, rel)
            except ValueError as exc:
                row_errs.append(f"unsafe path {rel!r}: {exc}")
                candidate = None
            if candidate is not None:
                if not candidate.is_file():
                    row_errs.append(f"missing image file: {rel}")
                elif _is_under(candidate, raw_dir) or _is_under(candidate, pre_dir):
                    row_errs.append(
                        f"image path points inside existing dataset/cache root (forbidden): {rel}"
                    )
                else:
                    img_path = candidate

        if specimen_id:
            if specimen_id in existing_sample_ids:
                row_errs.append(
                    f"specimen_id {specimen_id!r} overlaps existing sample_id "
                    f"(partition={existing_sample_ids[specimen_id]})"
                )
            if specimen_id in existing_specimen_ids:
                esid, epart = existing_specimen_ids[specimen_id]
                row_errs.append(
                    f"specimen_id {specimen_id!r} overlaps existing specimen_id "
                    f"(existing_id={esid}, partition={epart})"
                )

        if row_errs:
            errors.append(f"row {line_no} (specimen={specimen_id or '?'}): " + "; ".join(row_errs))
            continue

        assert img_path is not None and qual is not None
        sid = _extra_sample_id(specimen_id)
        if sid in existing_sample_ids:
            errors.append(
                f"row {line_no}: derived sample_id {sid} collided with existing partition "
                f"{existing_sample_ids[sid]}"
            )
            continue

        raw_sha = file_hash(img_path).lower()
        try:
            pixel_sha, width, height, fmt = _pixel_digest_and_meta(img_path)
        except (ValueError, OSError, RuntimeError, SyntaxError) as exc:
            errors.append(
                f"row {line_no} (specimen={specimen_id}): image decode failed ({type(exc).__name__}: {exc})"
            )
            continue

        if raw_sha in existing_sha256:
            esid, epart = existing_sha256[raw_sha]
            errors.append(
                f"row {line_no} (specimen={specimen_id}): raw sha256 overlaps existing "
                f"partition={epart} (existing_id={esid})"
            )
            continue
        if pixel_sha in existing_pixel_sha256:
            esid, epart = existing_pixel_sha256[pixel_sha]
            errors.append(
                f"row {line_no} (specimen={specimen_id}): pixel_sha256 overlaps existing "
                f"partition={epart} (existing_id={esid})"
            )
            continue

        labels = (lic, crop, qual)
        rec = {
            "line_no": line_no,
            "sample_id": sid,
            "specimen_id": specimen_id,
            "relative_path": img_path.relative_to(img_root).as_posix(),
            "source_path": str(img_path),
            "license_status": lic,
            "crop_type": crop,
            "quality": qual,
            "joint": int(joint_id(labels, ATTRS)),
            "lot_id": lot_id,
            "session_id": session_id,
            "defect_reason": defect_reason,
            "reviewer": reviewer,
            "partition": "train",
            "source": "extra_train",
            "eligible": True,
            "sha256": raw_sha,
            "pixel_sha256": pixel_sha,
            "bytes": int(img_path.stat().st_size),
            "width": width,
            "height": height,
            "format": fmt,
        }
        parsed.append(rec)
        seen_specimen[specimen_id].append(rec)
        seen_specimen_ci[specimen_id.casefold()].append(rec)
        seen_sha[raw_sha].append(rec)
        seen_pix[pixel_sha].append(rec)

    # Reject duplicates and label conflicts within the additional manifest.
    for sp_key, members in sorted(seen_specimen_ci.items()):
        if len(members) > 1:
            joints = {m["joint"] for m in members}
            tag = (
                "conflicting_label_duplicate_specimen_id"
                if len(joints) > 1
                else "duplicate_specimen_id"
            )
            rows_s = ", ".join(
                f"row {m['line_no']}({m['specimen_id']}:{m['quality']})" for m in members
            )
            errors.append(f"{tag} ({sp_key}): {rows_s}")

    for field, bucket in (("sha256", seen_sha), ("pixel_sha256", seen_pix)):
        for digest, members in sorted(bucket.items()):
            if len(members) > 1:
                joints = {m["joint"] for m in members}
                tag = (
                    f"conflicting_label_duplicate_{field}"
                    if len(joints) > 1
                    else f"duplicate_{field}_in_extra_manifest"
                )
                rows_s = ", ".join(
                    f"row {m['line_no']}({m['specimen_id']}:{m['quality']})" for m in members
                )
                errors.append(f"{tag} ({digest[:12]}): {rows_s}")

    if errors:
        preview = "\n  - ".join(errors[:25])
        more = f"\n  ... (+{len(errors) - 25} more errors)" if len(errors) > 25 else ""
        raise ValueError(
            f"additional training manifest validation failed ({len(errors)} error(s)):\n  - {preview}{more}"
        )

    ordered = sorted(parsed, key=lambda r: str(r["sample_id"]))
    manifest_csv_sha = file_hash(csv_path)
    inventory_records = [
        {
            "sample_id": r["sample_id"],
            "specimen_id": r["specimen_id"],
            "license_status": r["license_status"],
            "crop_type": r["crop_type"],
            "quality": r["quality"],
            "lot_id": r["lot_id"],
            "session_id": r["session_id"],
            "sha256": r["sha256"],
            "pixel_sha256": r["pixel_sha256"],
        }
        for r in ordered
    ]
    inventory_sha = fingerprint(inventory_records)
    sample_ids_sha = fingerprint([str(r["sample_id"]) for r in ordered])
    tag = f"{_slugify(csv_path.stem)}_{inventory_sha[:12]}"

    return {
        "schema": EXTRA_MANIFEST_SCHEMA,
        "tag": tag,
        "manifest_csv": str(csv_path),
        "images_root": str(img_root),
        "manifest_csv_sha256": manifest_csv_sha,
        "inventory_sha256": inventory_sha,
        "sample_ids_sha256": sample_ids_sha,
        "sample_count": len(ordered),
        "rows": ordered,
        "checks": {
            "duplicate_specimen_ids": 0,
            "conflicting_labels": 0,
            "flagged_uncertain": 0,
            "existing_partition_overlaps": 0,
            "existing_partitions_checked_from_metadata_only": True,
            "test_pixels_accessed": False,
            "all_rows_partition_train_only": True,
        },
    }


def _read_frozen_protocol(root: Path) -> tuple[dict[str, object], str]:
    proto_path = offline.record_dir(root, FROZEN_SOURCE_PROTOCOL) / "protocol.json"
    if not proto_path.is_file():
        raise FileNotFoundError(f"frozen preprocessing protocol not found: {proto_path}")
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    if proto.get("version") != FROZEN_SOURCE_PROTOCOL or proto.get("candidate") is None:
        raise ValueError(f"unexpected frozen protocol at {proto_path}")
    return proto, fingerprint(proto)


def preprocess_extra_train_manifest(
    root: Path,
    validated: dict[str, object],
    *,
    cache_dir: Path | None = None,
    device: str = "cuda",
    dry_run: bool = False,
    preprocess_fn=None,
) -> dict[str, object]:
    """Run the frozen `native_union_v1` preprocessing method for NEW extra-train photos ONLY.

    Writes strictly into an isolated cache directory (never touching `native_union_v1`).
    Skips photos whose existing isolated cache records already pass SHA-256 verification.
    """
    root = Path(root).resolve()
    proto, protocol_sha = _read_frozen_protocol(root)
    cdir = (
        _assert_isolated_cache_dir(root, cache_dir)
        if cache_dir is not None
        else default_extra_cache_dir(root, str(validated["tag"]))
    )
    records_dir = cdir / "records" / EXTRA_CACHE_VERSION
    rows: list[dict[str, object]] = list(validated["rows"])

    already_valid: dict[str, str] = {}
    needs_work: list[dict[str, object]] = []
    for row in rows:
        sid = str(row["sample_id"])
        meta_path = records_dir / f"{sid}.json"
        if meta_path.is_file():
            try:
                rec = json.loads(meta_path.read_text(encoding="utf-8"))
                digest = offline.check_record(
                    cdir, EXTRA_CACHE_VERSION, row, rec, protocol_sha, "train", deep=True
                )
                already_valid[sid] = digest
                continue
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
        needs_work.append(row)

    idx_path = records_dir / "index.json"
    if dry_run:
        existing_idx_sha = None
        cache_ready = False
        if not needs_work and idx_path.is_file():
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
            if (
                idx_doc.get("protocol_sha256") == protocol_sha
                and idx_doc.get("records") == already_valid
            ):
                existing_idx_sha = fingerprint(idx_doc)
                cache_ready = True
        return {
            "dry_run": True,
            "cache_dir": str(cdir),
            "cache_version": EXTRA_CACHE_VERSION,
            "source_protocol": FROZEN_SOURCE_PROTOCOL,
            "protocol_sha256": protocol_sha,
            "total_samples": len(rows),
            "cached_valid_count": len(already_valid),
            "needs_preprocessing_count": len(needs_work),
            "cache_ready": cache_ready,
            "cache_index_sha256": existing_idx_sha,
        }

    records_dir.mkdir(parents=True, exist_ok=True)
    net = None
    variant = None
    if needs_work and preprocess_fn is None:
        if device != proto["inference_device"]:
            raise ValueError(
                f"frozen {FROZEN_SOURCE_PROTOCOL} preprocessing requires device={proto['inference_device']!r}, got {device!r}"
            )
        cv2.setNumThreads(1)
        variant = candidates.Candidate.model_validate(proto["candidate"])
        net = candidates.model_for(root, device, variant)

    srgb_tag = PngImagePlugin.PngInfo()
    srgb_tag.add(b"sRGB", bytes([0]))
    record_digests: dict[str, str] = dict(already_valid)
    fallback_count = 0

    for row in needs_work:
        sid = str(row["sample_id"])
        src_path = Path(str(row["source_path"]))
        if file_hash(src_path).lower() != str(row["sha256"]).lower():
            raise ValueError(f"source photo changed during preprocessing: {row['specimen_id']}")

        if preprocess_fn is not None:
            images, details, profile, route = preprocess_fn(src_path, row)
        else:
            raw, image, profile = native.decode_native(src_path)
            view = comparison_image(raw)
            proposal, mask, route = localization.infer(raw, view, variant, net)
            bg = background_region(np.asarray(view), mask)
            if bg.shape != (view.height, view.width):
                raise ValueError(f"prediction grid differs from comparison image: {sid}")
            images, details = localization.make_views(
                image, proposal, mask, bg, route if mask is None else ""
            )

        files: dict[str, str] = {}
        for key, img in images.items():
            dst = offline.payload(cdir, EXTRA_CACHE_VERSION, sid, key)
            publish(
                dst,
                partial(
                    img.save,
                    format="PNG",
                    compress_level=4,
                    pnginfo=srgb_tag if key in native.VIEWS else None,
                ),
            )
            files[key] = file_hash(dst)

        record = dict(
            details,
            id=sid,
            specimen_id=row["specimen_id"],
            raw_sha256=row["sha256"],
            partition="train",
            protocol=protocol_sha,
            color_profile=profile,
            method_route=route,
            files=files,
        )
        publish_json(records_dir / f"{sid}.json", record)
        record_digests[sid] = offline.check_record(
            cdir, EXTRA_CACHE_VERSION, row, record, protocol_sha, "train", deep=True
        )

    for row in rows:
        sid = str(row["sample_id"])
        rec = json.loads((records_dir / f"{sid}.json").read_text(encoding="utf-8"))
        if bool(rec.get("reason")):
            fallback_count += 1

    index_doc = {
        "schema": EXTRA_MANIFEST_SCHEMA,
        "cache_version": EXTRA_CACHE_VERSION,
        "source_protocol": FROZEN_SOURCE_PROTOCOL,
        "protocol_sha256": protocol_sha,
        "manifest_csv_sha256": validated["manifest_csv_sha256"],
        "inventory_sha256": validated["inventory_sha256"],
        "partition": "train",
        "sample_count": len(rows),
        "fallback_count": fallback_count,
        "records": {sid: record_digests[sid] for sid in sorted(record_digests)},
    }
    publish_json(idx_path, index_doc)
    return load_extra_train_cache(root, validated, cache_dir=cdir)


def load_extra_train_cache(
    root: Path,
    validated: dict[str, object],
    *,
    cache_dir: Path | None = None,
    deep: bool = True,
) -> dict[str, object]:
    """Load and verify an isolated extra-training preprocessed cache against the validated manifest."""
    root = Path(root).resolve()
    _, protocol_sha = _read_frozen_protocol(root)
    cdir = (
        _assert_isolated_cache_dir(root, cache_dir)
        if cache_dir is not None
        else default_extra_cache_dir(root, str(validated["tag"]))
    )
    records_dir = cdir / "records" / EXTRA_CACHE_VERSION
    idx_path = records_dir / "index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"extra-train cache index not found: {idx_path}")

    index_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    if (
        index_doc.get("schema") != EXTRA_MANIFEST_SCHEMA
        or index_doc.get("cache_version") != EXTRA_CACHE_VERSION
        or index_doc.get("source_protocol") != FROZEN_SOURCE_PROTOCOL
        or index_doc.get("protocol_sha256") != protocol_sha
        or index_doc.get("inventory_sha256") != validated["inventory_sha256"]
        or index_doc.get("partition") != "train"
    ):
        raise ValueError(f"extra-train cache provenance mismatch in {cdir}")

    rows: list[dict[str, object]] = list(validated["rows"])
    expected_sids = {str(r["sample_id"]) for r in rows}
    if set(index_doc.get("records", {})) != expected_sids:
        raise ValueError(f"extra-train cache sample IDs differ from manifest in {cdir}")

    for row in rows:
        sid = str(row["sample_id"])
        rec = json.loads((records_dir / f"{sid}.json").read_text(encoding="utf-8"))
        digest = offline.check_record(
            cdir, EXTRA_CACHE_VERSION, row, rec, protocol_sha, "train", deep=deep
        )
        if digest != index_doc["records"][sid]:
            raise ValueError(f"extra-train cache record digest mismatch: {sid}")

    return {
        "cache_dir": str(cdir),
        "cache_version": EXTRA_CACHE_VERSION,
        "source_protocol": FROZEN_SOURCE_PROTOCOL,
        "protocol_sha256": protocol_sha,
        "cache_index_sha256": fingerprint(index_doc),
        "records": dict(index_doc["records"]),
        "fallback_count": int(index_doc.get("fallback_count", 0)),
        "sample_count": len(rows),
    }


def attach_extra_index(
    base_index: dict[str, object], extra_cache: dict[str, object]
) -> dict[str, object]:
    """Return a shallow copy of `base_index` routing ONLY extra training IDs to their separate cache.

    Never mutates `base_index` or its original `records` dictionary.
    """
    extra_sources = {
        str(sid): {
            "base_dir": str(extra_cache["cache_dir"]),
            "cache_version": str(extra_cache["cache_version"]),
            "record_digest": str(digest),
        }
        for sid, digest in extra_cache["records"].items()
    }
    overlap = set(base_index.get("records", {})) & set(extra_sources)
    if overlap:
        raise ValueError(
            f"extra cache IDs collided with native_union_v1 records: {sorted(overlap)[:3]}"
        )
    merged = dict(base_index)
    merged["_extra_sources"] = extra_sources
    return merged


def summarize_extra_train_inventory(
    validated: dict[str, object],
    extra_cache: dict[str, object] | None = None,
) -> dict[str, object]:
    """Report unique extra specimens by lot, session, grade, and diagnostic foreground redness."""
    rows: list[dict[str, object]] = list(validated["rows"])
    by_grade = Counter(str(r["quality"]) for r in rows)
    by_joint = Counter(int(r["joint"]) for r in rows)
    reviewers = Counter(str(r["reviewer"]) for r in rows)
    bad_missing_reason = sum(
        1 for r in rows if r["quality"] == "bad" and not str(r.get("defect_reason") or "").strip()
    )

    lot_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    sess_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    lot_sess_rows: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        lot_rows[str(r["lot_id"])].append(r)
        sess_rows[str(r["session_id"])].append(r)
        lot_sess_rows[(str(r["lot_id"]), str(r["session_id"]))].append(r)

    by_lot = {}
    for lot_id, grp in sorted(lot_rows.items()):
        gc = Counter(str(r["quality"]) for r in grp)
        by_lot[lot_id] = {
            "total": len(grp),
            "good": int(gc.get("good", 0)),
            "bad": int(gc.get("bad", 0)),
            "single_grade_lot": bool(len(gc) < 2),
            "sessions": sorted({str(r["session_id"]) for r in grp}),
        }

    by_session = {}
    for sess_id, grp in sorted(sess_rows.items()):
        gc = Counter(str(r["quality"]) for r in grp)
        by_session[sess_id] = {
            "total": len(grp),
            "good": int(gc.get("good", 0)),
            "bad": int(gc.get("bad", 0)),
            "single_grade_session": bool(len(gc) < 2),
            "lots": sorted({str(r["lot_id"]) for r in grp}),
        }

    by_lot_session = [
        {
            "lot_id": lid,
            "session_id": sid,
            "total": len(grp),
            "good": sum(1 for r in grp if r["quality"] == "good"),
            "bad": sum(1 for r in grp if r["quality"] == "bad"),
        }
        for (lid, sid), grp in sorted(lot_sess_rows.items())
    ]

    redness_diag: dict[str, object] | None = None
    if extra_cache is not None:
        rdir = Path(str(extra_cache["cache_dir"])) / "records" / str(extra_cache["cache_version"])
        enriched: list[tuple[dict[str, object], bool, float | None, float | None]] = []
        for r in rows:
            sid = str(r["sample_id"])
            rec = json.loads((rdir / f"{sid}.json").read_text(encoding="utf-8"))
            valid = bool(rec["color_valid"][0]) and not bool(rec["reason"])
            if valid:
                a_val = float(rec["color_abs"][1]) * 128.0
                b_val = float(rec["color_abs"][2]) * 128.0
            else:
                a_val = b_val = None
            enriched.append((r, valid, a_val, b_val))

        def _red_stats(
            items: list[tuple[dict[str, object], bool, float | None, float | None]],
        ) -> dict[str, object]:
            vals = [a for _, v, a, _ in items if v and a is not None and math.isfinite(a)]
            red_n = sum(1 for a in vals if a > RED_A_STAR_DIAGNOSTIC_THRESHOLD)
            return {
                "total": len(items),
                "valid_mask": len(vals),
                "fallback_count": len(items) - len(vals),
                "red_a_gt_20": red_n,
                "non_red_a_le_20": len(vals) - red_n,
                "red_frac": round(red_n / len(vals), 4) if vals else None,
                "mean_a_star": round(float(np.mean(vals)), 3) if vals else None,
                "median_a_star": round(float(np.median(vals)), 3) if vals else None,
                "min_a_star": round(float(np.min(vals)), 3) if vals else None,
                "max_a_star": round(float(np.max(vals)), 3) if vals else None,
            }

        redness_diag = {
            "diagnostic_only": True,
            "note": (
                "Foreground Lab a* > 20 is reported strictly as a post-preprocessing diagnostic; "
                "it is never used for grading, filtering, sampling, or checkpoint selection."
            ),
            "threshold_a_star": RED_A_STAR_DIAGNOSTIC_THRESHOLD,
            "overall": _red_stats(enriched),
            "by_grade": {
                g: _red_stats([x for x in enriched if x[0]["quality"] == g])
                for g in ("good", "bad")
                if any(x[0]["quality"] == g for x in enriched)
            },
            "by_lot": {
                lid: _red_stats([x for x in enriched if x[0]["lot_id"] == lid])
                for lid in sorted(lot_rows)
            },
            "by_session": {
                sid: _red_stats([x for x in enriched if x[0]["session_id"] == sid])
                for sid in sorted(sess_rows)
            },
        }

    return {
        "schema": EXTRA_MANIFEST_SCHEMA,
        "tag": validated["tag"],
        "manifest_csv_sha256": validated["manifest_csv_sha256"],
        "inventory_sha256": validated["inventory_sha256"],
        "unique_specimens": len(rows),
        "by_grade": {"good": int(by_grade.get("good", 0)), "bad": int(by_grade.get("bad", 0))},
        "by_joint_class": {str(c): int(by_joint.get(c, 0)) for c in range(8) if by_joint.get(c)},
        "lot_count": len(by_lot),
        "single_grade_lot_count": sum(1 for v in by_lot.values() if v["single_grade_lot"]),
        "by_lot": by_lot,
        "session_count": len(by_session),
        "by_session": by_session,
        "by_lot_and_session": by_lot_session,
        "reviewers": dict(sorted(reviewers.items())),
        "bad_missing_defect_reason_count": bad_missing_reason,
        "provenance_checks": dict(validated["checks"]),
        "foreground_redness_diagnostic": redness_diag,
    }


def compute_expanded_training_summary(
    base_train_rows: list[dict[str, object]],
    extra_rows: list[dict[str, object]],
    *,
    batch_size: int = 4,
    accumulation: int = 8,
    max_epochs: int = 50,
) -> dict[str, object]:
    """Compare original vs expanded training counts, recalculated class weights, and optimizer steps."""
    expanded_rows = list(base_train_rows) + list(extra_rows)
    base_w = compute_joint_class_weights(base_train_rows, ATTRS).tolist()
    exp_w = compute_joint_class_weights(expanded_rows, ATTRS).tolist()
    base_cnt = Counter(joint_id([r[a] for a in ATTRS], ATTRS) for r in base_train_rows)
    exp_cnt = Counter(joint_id([r[a] for a in ATTRS], ATTRS) for r in expanded_rows)

    class_names = {}
    for lic in VOCAB["license_status"]:
        for crop in VOCAB["crop_type"]:
            for qual in VOCAB["quality"]:
                cid = joint_id((lic, crop, qual), ATTRS)
                class_names[cid] = f"{lic}_{crop}_{qual}"

    per_class = []
    for cid in range(8):
        per_class.append(
            {
                "class_id": cid,
                "class_name": class_names[cid],
                "original_count": int(base_cnt.get(cid, 0)),
                "added_count": int(exp_cnt.get(cid, 0) - base_cnt.get(cid, 0)),
                "expanded_count": int(exp_cnt.get(cid, 0)),
                "original_weight": round(float(base_w[cid]), 6),
                "recalculated_weight": round(float(exp_w[cid]), 6),
                "weight_delta": round(float(exp_w[cid] - base_w[cid]), 6),
            }
        )

    orig_batches = math.ceil(len(base_train_rows) / batch_size)
    exp_batches = math.ceil(len(expanded_rows) / batch_size)
    orig_steps = math.ceil(orig_batches / accumulation)
    exp_steps = math.ceil(exp_batches / accumulation)

    return {
        "original_train_count": len(base_train_rows),
        "extra_train_count": len(extra_rows),
        "expanded_train_count": len(expanded_rows),
        "weighting_rule": "inverse_square_root_unit_mean_over_training_pool",
        "original_joint_class_weights": [round(float(w), 6) for w in base_w],
        "recalculated_joint_class_weights": [round(float(w), 6) for w in exp_w],
        "per_class": per_class,
        "optimizer_schedule_impact": {
            "batch_size": int(batch_size),
            "accumulation": int(accumulation),
            "effective_batch": int(batch_size * accumulation),
            "original_batches_per_epoch": orig_batches,
            "expanded_batches_per_epoch": exp_batches,
            "original_optimizer_steps_per_epoch": orig_steps,
            "expanded_optimizer_steps_per_epoch": exp_steps,
            "delta_optimizer_steps_per_epoch": exp_steps - orig_steps,
            "original_50ep_max_optimizer_steps": orig_steps * max_epochs,
            "expanded_50ep_max_optimizer_steps": exp_steps * max_epochs,
        },
    }


def build_extra_train_bundle(
    validated: dict[str, object],
    extra_cache: dict[str, object],
    base_train_rows: list[dict[str, object]],
) -> dict[str, object]:
    """Assemble the canonical extra-train payload passed into `train_model` and `_model_identity`."""
    exp_summary = compute_expanded_training_summary(base_train_rows, validated["rows"])
    identity = {
        "schema": EXTRA_MANIFEST_SCHEMA,
        "tag": str(validated["tag"]),
        "manifest_csv_sha256": str(validated["manifest_csv_sha256"]),
        "inventory_sha256": str(validated["inventory_sha256"]),
        "sample_ids_sha256": str(validated["sample_ids_sha256"]),
        "cache_index_sha256": str(extra_cache["cache_index_sha256"]),
        "cache_version": str(extra_cache["cache_version"]),
        "source_protocol": str(extra_cache["source_protocol"]),
        "protocol_sha256": str(extra_cache["protocol_sha256"]),
        "extra_sample_count": int(validated["sample_count"]),
        "expanded_train_count": int(exp_summary["expanded_train_count"]),
        "recalculated_joint_class_weights": exp_summary["recalculated_joint_class_weights"],
    }
    return {
        "validated": validated,
        "cache": extra_cache,
        "rows": list(validated["rows"]),
        "expanded_summary": exp_summary,
        "inventory_summary": summarize_extra_train_inventory(validated, extra_cache),
        "identity": identity,
    }


__all__ = [
    "EXTRA_CACHE_VERSION",
    "EXTRA_MANIFEST_SCHEMA",
    "FROZEN_SOURCE_PROTOCOL",
    "RED_A_STAR_DIAGNOSTIC_THRESHOLD",
    "attach_extra_index",
    "build_extra_train_bundle",
    "compute_expanded_training_summary",
    "default_extra_cache_dir",
    "load_extra_train_cache",
    "preprocess_extra_train_manifest",
    "summarize_extra_train_inventory",
    "validate_extra_train_manifest",
]
