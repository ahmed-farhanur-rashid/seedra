#!/usr/bin/env python3
"""Blinded two-pass human quality review (224 px -> native crop) for SEEDRA validation.

Working artifacts (lossless review PNGs, private answer key, reviewer responses, and local
archive) are stored under gitignored `outputs/blinded_quality_review/`; final anonymized
results (`REPORT.md`, `summary.json`, `*_anon.csv`) are written to `results/blinded_quality_review/`.
Reads ONLY the 383 development-validation specimens (225 licensed Usta + 158 unlicensed Kumra)
from frozen split `classification_v4_burst_70_15_15` and verified `native_union_v1` cache.
Works directly from a clean repository clone without `no-upload/`.
Never modifies checkpoints, labels, caches, historical results, internal test, or external photos.
No training, segmentation, threshold tuning, or model inference.

Usage:
    python scripts/studies/blinded_quality_review.py                # Prepare if needed & launch UI
    python scripts/studies/blinded_quality_review.py --prepare-only # Prepare & verify PNGs only
    python scripts/studies/blinded_quality_review.py --status       # Show review progress
    python scripts/studies/blinded_quality_review.py --report       # Build report after both locks
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.server
import io
import json
import math
import os
import random
import socket
import sys
import threading
import webbrowser
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_REVIEW_DIR = _DEFAULT_ROOT / "outputs/blinded_quality_review"
_DEFAULT_RESULTS_DIR = _DEFAULT_ROOT / "results/blinded_quality_review"
_SRC_DIR = str(_DEFAULT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from seedra.data.augment import deterministic_letterbox_rgb, read_native_view_and_fg
from seedra.data.offline import record_dir
from seedra.data.split_burst import (
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    _read_exif_day_and_wave,
    load_split_burst,
)
from seedra.schema import canonical, fingerprint
from seedra.training import runs
from seedra.training.campaign import _scrub, verify_review_zip

EXPECTED_COHORT_COUNTS = {
    "total": 383,
    "licensed_usta_total": 225,
    "licensed_usta_good": 97,
    "licensed_usta_bad": 128,
    "licensed_usta_red_good": 48,
    "licensed_usta_red_bad": 81,
    "unlicensed_kumra_total": 158,
    "unlicensed_kumra_good": 116,
    "unlicensed_kumra_bad": 42,
    "unlicensed_kumra_bad_2026_01_24": 26,
    "unlicensed_kumra_bad_2026_10_01": 16,
}

# Fixed independent shuffle seeds (derived independently for Pass 1 and Pass 2)
PASS1_SHUFFLE_SEED = 20270101_01
PASS2_SHUFFLE_SEED = 20270101_02
VAL_SIZE = 224
VAL_INTERPOLATION = "bicubic"  # Exact match to SEEDRA (ConvNeXt-Tiny) & MaxViT-Tiny

VALID_RATINGS = ("good", "defective", "uncertain")
VALID_REASONS = (
    "no_visible_defect",
    "visible_break",
    "spot",
    "other_cue",
    "insufficient_detail",
)
REASON_LABELS = {
    "no_visible_defect": "Intact / no visible defect",
    "visible_break": "Visible break / crack / split",
    "spot": "Spot / discoloration / mold",
    "other_cue": "Other cue (shriveled, deformed, hole, etc.)",
    "insufficient_detail": "Insufficient detail / blurry / too small",
}


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_clean_lossless_png(rgb_u8: np.ndarray, dest: Path) -> str:
    """Save RGB uint8 array as lossless PNG stripped of ALL EXIF/ICC/text metadata."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 RGB array, got {rgb_u8.shape} {rgb_u8.dtype}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    clean_img = Image.fromarray(np.ascontiguousarray(rgb_u8), mode="RGB")
    buf = io.BytesIO()
    clean_img.save(buf, format="PNG", pnginfo=PngInfo(), compress_level=3)
    blob = buf.getvalue()
    with runs.atomic(dest) as tmp:
        tmp.write_bytes(blob)
    return _sha256_bytes(blob)


def _verify_clean_png(path: Path, *, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Verify saved PNG is RGB, has zero identifying metadata, and matches expected dimensions."""
    with Image.open(path) as im:
        if im.format != "PNG":
            raise ValueError(f"{path.name}: expected PNG, got {im.format!r}")
        if im.mode != "RGB":
            raise ValueError(f"{path.name}: expected RGB mode, got {im.mode!r}")
        if expected_size is not None and im.size != expected_size:
            raise ValueError(f"{path.name}: size {im.size} != expected {expected_size}")
        if len(im.getexif()) != 0:
            raise ValueError(f"{path.name}: non-empty EXIF detected")
        bad_info = {
            k: v for k, v in im.info.items() if k not in ("dpi",) and v not in (None, "", b"")
        }
        if bad_info:
            raise ValueError(f"{path.name}: unexpected PNG metadata keys: {sorted(bad_info)}")
        return np.asarray(im, dtype=np.uint8)


def _paths(review_dir: Path) -> dict[str, Path]:
    return {
        "dir": review_dir,
        "key_dir": review_dir / ".key",
        "key_file": review_dir / ".key/answer_key.json",
        "public_dir": review_dir / "public",
        "manifest": review_dir / "public/manifest.json",
        "pass1_dir": review_dir / "public/pass1_224",
        "pass2_dir": review_dir / "public/pass2_native",
        "resp_dir": review_dir / "responses",
        "session": review_dir / "responses/session.json",
        "pass1_resp": review_dir / "responses/pass1_responses.json",
        "pass2_resp": review_dir / "responses/pass2_responses.json",
        "report_dir": review_dir / "report",
        "report_md": review_dir / "report/REPORT.md",
        "summary_json": review_dir / "report/summary.json",
        "paired_csv": review_dir / "report/paired_review_table.csv",
        "adj_csv": review_dir / "report/adjudication_queue.csv",
        "report_zip": review_dir / "report/blinded_review_report.zip",
    }


def verify_and_prepare(
    root: Path, review_dir: Path, *, force_rebuild: bool = False
) -> dict[str, object]:
    """Verify the 383-image cohort and prepare lossless, metadata-stripped Pass 1 & Pass 2 PNGs."""
    root = root.resolve()
    review_dir = review_dir.resolve()
    p = _paths(review_dir)

    rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, _ = load_split_burst(root)
    if split_fp != SPLIT_FINGERPRINT:
        raise RuntimeError(f"split fingerprint mismatch: {split_fp} != {SPLIT_FINGERPRINT}")
    index_fp = fingerprint(index)
    if index_fp != NATIVE_INDEX_SHA256:
        raise RuntimeError(f"native cache index mismatch: {index_fp} != {NATIVE_INDEX_SHA256}")

    val_rows = sorted(
        (r for r in rows if mapping.get(str(r["sample_id"])) == "val"),
        key=lambda r: str(r["sample_id"]),
    )
    if len(val_rows) != 757:
        raise RuntimeError(f"expected 757 validation rows, got {len(val_rows)}")

    lic_usta = [
        r for r in val_rows if r["license_status"] == "licensed" and r["crop_type"] == "usta"
    ]
    unlic_kumra = [
        r for r in val_rows if r["license_status"] == "unlicensed" and r["crop_type"] == "kumra"
    ]
    cohort = sorted(lic_usta + unlic_kumra, key=lambda r: str(r["sample_id"]))
    cohort_ids = [str(r["sample_id"]) for r in cohort]
    if len(set(cohort_ids)) != len(cohort_ids):
        raise RuntimeError("duplicate sample_id detected in cohort")

    # Fast path if already prepared and verified intact (and never touch existing reviewer responses!)
    if not force_rebuild and p["key_file"].is_file() and p["manifest"].is_file():
        existing_key = json.loads(p["key_file"].read_text(encoding="utf-8"))
        existing_man = json.loads(p["manifest"].read_text(encoding="utf-8"))
        if (
            existing_key.get("split_fingerprint") == split_fp
            and existing_key.get("native_index_sha256") == index_fp
            and existing_key.get("cohort_size") == EXPECTED_COHORT_COUNTS["total"]
            and existing_man.get("cohort_size") == EXPECTED_COHORT_COUNTS["total"]
        ):
            # Verify all 383x2 PNG files exist on disk
            all_present = all(
                (p["pass1_dir"] / f"{e['p1_token']}.png").is_file()
                and (p["pass2_dir"] / f"{e['p2_token']}.png").is_file()
                for e in existing_key["cases"]
            )
            if all_present:
                return {
                    "status": "already_prepared",
                    "cohort_counts": existing_key["cohort_counts"],
                    "fallbacks": existing_key["fallback_count"],
                    "pass1_bytes": existing_key["pass1_total_bytes"],
                    "pass2_bytes": existing_key["pass2_total_bytes"],
                    "alignment_verified": existing_key["alignment_verified"],
                    "metadata_stripped_verified": existing_key["metadata_stripped_verified"],
                }

    # Refuse to overwrite if reviewer responses already exist!
    if p["pass1_resp"].is_file() or p["pass2_resp"].is_file():
        raise RuntimeError(
            "refusing to rebuild randomized pass tokens while reviewer responses exist; "
            "back up or move responses/ first"
        )

    # Independent randomized token orders for Pass 1 (224 px) and Pass 2 (native crop)
    order_p1 = list(cohort_ids)
    random.Random(PASS1_SHUFFLE_SEED).shuffle(order_p1)
    order_p2 = list(cohort_ids)
    random.Random(PASS2_SHUFFLE_SEED).shuffle(order_p2)
    if order_p1 == order_p2:
        raise RuntimeError("pass1 and pass2 shuffles unexpectedly identical")

    p1_token_by_sid = {sid: f"p1_{idx:03d}" for idx, sid in enumerate(order_p1, 1)}
    p2_token_by_sid = {sid: f"p2_{idx:03d}" for idx, sid in enumerate(order_p2, 1)}

    rdir = record_dir(root, "native_union_v1")
    counts = Counter()
    fallback_count = 0
    p1_total_bytes = 0
    p2_total_bytes = 0
    cases_key: list[dict[str, object]] = []
    salt = fingerprint(["seedra_blinded_quality_review_v1", split_fp, index_fp])[:16]

    for r in cohort:
        sid = str(r["sample_id"])
        lic = str(r["license_status"])
        crop = str(r["crop_type"])
        qual = str(r["quality"])
        rec_meta = json.loads((rdir / f"{sid}.json").read_text(encoding="utf-8"))
        mask_valid = bool(rec_meta["color_valid"][0]) and not bool(rec_meta["reason"])
        is_red = bool(mask_valid and (float(rec_meta["color_abs"][1]) * 128.0) > 20.0)
        lab_a = round(float(rec_meta["color_abs"][1]) * 128.0, 4) if mask_valid else None
        lab_b = round(float(rec_meta["color_abs"][2]) * 128.0, 4) if mask_valid else None

        # Exact deterministic validation view + fallback logic from src/data/augment.py:RgbDataset
        if mask_valid:
            actual_view = "cropped"
            native_key = "cropped"
            view_fallback = False
        else:
            actual_view = "original"
            native_key = "uncropped"
            view_fallback = True
            fallback_count += 1

        # Capture day from raw EXIF (strictly dev validation only)
        day_exif, _ = _read_exif_day_and_wave(root / "data/raw" / str(r["relative_path"]))

        img, _fg_u8, rec = read_native_view_and_fg(root, "native_union_v1", r, index, native_key)
        rgb_224, _ = deterministic_letterbox_rgb(img, VAL_SIZE, VAL_INTERPOLATION)
        rgb_native = np.asarray(img.convert("RGB"), dtype=np.uint8)

        tok1 = p1_token_by_sid[sid]
        tok2 = p2_token_by_sid[sid]
        out1 = p["pass1_dir"] / f"{tok1}.png"
        out2 = p["pass2_dir"] / f"{tok2}.png"
        sha1 = _save_clean_lossless_png(rgb_224, out1)
        sha2 = _save_clean_lossless_png(rgb_native, out2)

        # Strict round-trip verification: metadata stripped + exact pixel alignment!
        reloaded_224 = _verify_clean_png(out1, expected_size=(VAL_SIZE, VAL_SIZE))
        reloaded_nat = _verify_clean_png(out2, expected_size=img.size)
        reprojected_224, _ = deterministic_letterbox_rgb(
            Image.fromarray(reloaded_nat, mode="RGB"), VAL_SIZE, VAL_INTERPOLATION
        )
        if not np.array_equal(reloaded_224, reprojected_224):
            raise RuntimeError(f"alignment verification failed between Pass 1 and Pass 2 for {sid}")

        p1_total_bytes += out1.stat().st_size
        p2_total_bytes += out2.stat().st_size

        counts["total"] += 1
        if lic == "licensed" and crop == "usta":
            counts["licensed_usta_total"] += 1
            counts[f"licensed_usta_{qual}"] += 1
            if is_red:
                counts[f"licensed_usta_red_{qual}"] += 1
        elif lic == "unlicensed" and crop == "kumra":
            counts["unlicensed_kumra_total"] += 1
            counts[f"unlicensed_kumra_{qual}"] += 1
            if qual == "bad":
                counts[f"unlicensed_kumra_bad_{day_exif.replace('-', '_')}"] += 1

        cases_key.append(
            {
                "sample_id": sid,
                "anon_id": fingerprint([salt, sid])[:16],
                "p1_token": tok1,
                "p2_token": tok2,
                "p1_order": order_p1.index(sid) + 1,
                "p2_order": order_p2.index(sid) + 1,
                "license_status": lic,
                "crop_type": crop,
                "recorded_quality": "good" if qual == "good" else "defective",
                "joint": int(r["joint"]),
                "group": str(groups[sid]),
                "wave": str(dev_waves.get(sid, "unknown")),
                "capture_day": day_exif,
                "red_a_gt_20": is_red,
                "fg_a_star": lab_a,
                "fg_b_star": lab_b,
                "actual_view": actual_view,
                "view_fallback": view_fallback,
                "fallback_reason": str(rec["reason"]),
                "native_size": [int(img.size[0]), int(img.size[1])],
                "p1_sha256": sha1,
                "p2_sha256": sha2,
            }
        )

    for k, expected_v in EXPECTED_COHORT_COUNTS.items():
        if int(counts[k]) != expected_v:
            raise RuntimeError(f"cohort count mismatch for {k}: got {counts[k]} != {expected_v}")

    # Write private answer key outside public/ (strict 0o700 dir, 0o600 file)
    p["key_dir"].mkdir(parents=True, exist_ok=True)
    os.chmod(p["key_dir"], 0o700)
    key_doc = {
        "schema": 1,
        "study": "seedra_blinded_quality_review_224_vs_native",
        "generated_utc": _utc(),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": split_fp,
        "manifest_sha256": manifest_sha,
        "native_index_sha256": index_fp,
        "anon_salt": salt,
        "val_size": VAL_SIZE,
        "val_interpolation": VAL_INTERPOLATION,
        "pass1_shuffle_seed": PASS1_SHUFFLE_SEED,
        "pass2_shuffle_seed": PASS2_SHUFFLE_SEED,
        "cohort_size": int(counts["total"]),
        "cohort_counts": {k: int(counts[k]) for k in EXPECTED_COHORT_COUNTS},
        "fallback_count": fallback_count,
        "pass1_total_bytes": p1_total_bytes,
        "pass2_total_bytes": p2_total_bytes,
        "alignment_verified": True,
        "metadata_stripped_verified": True,
        "cases": cases_key,
    }
    runs.put_json(p["key_file"], key_doc)
    os.chmod(p["key_file"], 0o600)

    # Write strictly blind public manifest (ZERO labels, IDs, dates, groups, filenames!)
    public_manifest = {
        "schema": 1,
        "cohort_size": int(counts["total"]),
        "val_size": VAL_SIZE,
        "pass1_cases": [f"p1_{i:03d}" for i in range(1, int(counts["total"]) + 1)],
        "pass2_cases": [f"p2_{i:03d}" for i in range(1, int(counts["total"]) + 1)],
        "prepared_utc": _utc(),
        "alignment_verified": True,
        "metadata_stripped_verified": True,
    }
    runs.put_json(p["manifest"], public_manifest)

    # Initialize empty session state if missing
    p["resp_dir"].mkdir(parents=True, exist_ok=True)
    if not p["session"].is_file():
        runs.put_json(
            p["session"],
            {
                "schema": 1,
                "created_utc": _utc(),
                "pass1": {
                    "started": False,
                    "started_utc": None,
                    "reviewer_id": None,
                    "seen_model_errors": None,
                    "locked": False,
                    "locked_utc": None,
                    "responses_sha256": None,
                },
                "pass2": {
                    "started": False,
                    "started_utc": None,
                    "reviewer_id": None,
                    "same_reviewer_as_pass1": None,
                    "seen_model_errors": None,
                    "locked": False,
                    "locked_utc": None,
                    "responses_sha256": None,
                },
                "report_generated_utc": None,
            },
        )
    if not p["pass1_resp"].is_file():
        runs.put_json(p["pass1_resp"], {})
    if not p["pass2_resp"].is_file():
        runs.put_json(p["pass2_resp"], {})

    return {
        "status": "prepared",
        "cohort_counts": {k: int(counts[k]) for k in EXPECTED_COHORT_COUNTS},
        "fallbacks": fallback_count,
        "pass1_bytes": p1_total_bytes,
        "pass2_bytes": p2_total_bytes,
        "alignment_verified": True,
        "metadata_stripped_verified": True,
    }


def _exact_mcnemar_two_sided(b: int, c: int) -> float | None:
    """Exact two-sided binomial sign test p-value for discordant paired counts (b, c)."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * prob)


def _score_subset(records: list[dict[str, object]], pass_key: str) -> dict[str, object]:
    """Score one subset for pass1 or pass2 keeping uncertain cases visible in ALL denominators."""
    n = len(records)
    agree = 0
    uncertain = 0
    disagree = 0
    rec_def = 0
    rec_good = 0
    def_to_good = 0
    def_to_unc = 0
    def_to_def = 0
    good_to_def = 0
    good_to_unc = 0
    good_to_good = 0
    reasons: Counter[str] = Counter()

    for rec in records:
        truth = str(rec["recorded_quality"])
        ans = rec[pass_key]
        rating = str(ans["rating"])
        reasons[str(ans["reason"])] += 1
        if truth == "defective":
            rec_def += 1
            if rating == "defective":
                agree += 1
                def_to_def += 1
            elif rating == "good":
                disagree += 1
                def_to_good += 1
            else:
                uncertain += 1
                def_to_unc += 1
        else:
            rec_good += 1
            if rating == "good":
                agree += 1
                good_to_good += 1
            elif rating == "defective":
                disagree += 1
                good_to_def += 1
            else:
                uncertain += 1
                good_to_unc += 1

    definite = n - uncertain
    return {
        "n": n,
        "agree": agree,
        "agree_rate": (agree / n) if n else 0.0,
        "uncertain": uncertain,
        "uncertain_rate": (uncertain / n) if n else 0.0,
        "disagree": disagree,
        "disagree_rate": (disagree / n) if n else 0.0,
        "definite": definite,
        "agree_given_definite": (agree / definite) if definite else None,
        "recorded_defective": rec_def,
        "defective_called_defective": def_to_def,
        "defective_called_good": def_to_good,
        "defective_called_good_rate": (def_to_good / rec_def) if rec_def else None,
        "defective_called_uncertain": def_to_unc,
        "recorded_good": rec_good,
        "good_called_good": good_to_good,
        "good_called_defective": good_to_def,
        "good_called_defective_rate": (good_to_def / rec_good) if rec_good else None,
        "good_called_uncertain": good_to_unc,
        "reasons": dict(sorted(reasons.items())),
    }


def _paired_transitions(records: list[dict[str, object]]) -> dict[str, object]:
    """Full 3x3 Pass 1 -> Pass 2 transition matrix and paired resolution shifts (full denominator)."""
    n = len(records)
    mat_3x3 = {r1: {r2: 0 for r2 in VALID_RATINGS} for r1 in VALID_RATINGS}
    outcomes: Counter[str] = Counter()
    changed_rating = 0
    gained_agree = 0
    lost_agree = 0

    for rec in records:
        truth = str(rec["recorded_quality"])
        r1 = str(rec["pass1"]["rating"])
        r2 = str(rec["pass2"]["rating"])
        mat_3x3[r1][r2] += 1
        if r1 != r2:
            changed_rating += 1
        s1 = "agree" if r1 == truth else ("uncertain" if r1 == "uncertain" else "disagree")
        s2 = "agree" if r2 == truth else ("uncertain" if r2 == "uncertain" else "disagree")
        outcomes[f"{s1}_to_{s2}"] += 1
        if s1 != "agree" and s2 == "agree":
            gained_agree += 1
        elif s1 == "agree" and s2 != "agree":
            lost_agree += 1

    return {
        "n": n,
        "matrix_3x3": mat_3x3,
        "changed_rating": changed_rating,
        "changed_rating_rate": (changed_rating / n) if n else 0.0,
        "outcome_shifts": {
            f"{a}_to_{b}": int(outcomes[f"{a}_to_{b}"])
            for a in ("agree", "disagree", "uncertain")
            for b in ("agree", "disagree", "uncertain")
        },
        "gained_agreement_at_native": gained_agree,
        "lost_agreement_at_native": lost_agree,
        "net_agreement_change": gained_agree - lost_agree,
        "net_agreement_change_pp": ((gained_agree - lost_agree) / n * 100.0) if n else 0.0,
        "mcnemar_exact_p": _exact_mcnemar_two_sided(gained_agree, lost_agree),
    }


def generate_report(
    root: Path, review_dir: Path, results_dir: Path | None = None
) -> dict[str, object]:
    """Join completed locked Pass 1 & Pass 2 responses with private key and build final report."""
    root = root.resolve()
    review_dir = review_dir.resolve()
    pub_dir = (
        results_dir.resolve()
        if results_dir is not None
        else (root / "results/blinded_quality_review")
    )
    p = _paths(review_dir)

    if not p["key_file"].is_file() or not p["session"].is_file():
        raise RuntimeError("review package is not prepared")
    session = json.loads(p["session"].read_text(encoding="utf-8"))
    if not (session["pass1"]["locked"] and session["pass2"]["locked"]):
        raise RuntimeError("both Pass 1 and Pass 2 must be completed and locked before reporting")

    key_doc = json.loads(p["key_file"].read_text(encoding="utf-8"))
    resp1 = json.loads(p["pass1_resp"].read_text(encoding="utf-8"))
    resp2 = json.loads(p["pass2_resp"].read_text(encoding="utf-8"))

    # Verify locked response digests match what was locked
    sha1_now = _sha256_bytes(canonical(resp1).encode("utf-8"))
    sha2_now = _sha256_bytes(canonical(resp2).encode("utf-8"))
    if session["pass1"]["responses_sha256"] and sha1_now != session["pass1"]["responses_sha256"]:
        raise RuntimeError("Pass 1 responses digest changed after lock")
    if session["pass2"]["responses_sha256"] and sha2_now != session["pass2"]["responses_sha256"]:
        raise RuntimeError("Pass 2 responses digest changed after lock")

    cases = key_doc["cases"]
    n_total = len(cases)
    if len(resp1) != n_total or len(resp2) != n_total:
        raise RuntimeError(
            f"incomplete responses: pass1={len(resp1)}/{n_total}, pass2={len(resp2)}/{n_total}"
        )

    paired: list[dict[str, object]] = []
    for c in cases:
        t1, t2 = str(c["p1_token"]), str(c["p2_token"])
        a1, a2 = resp1[t1], resp2[t2]
        truth = str(c["recorded_quality"])
        r1, r2 = str(a1["rating"]), str(a2["rating"])
        s1 = "agree" if r1 == truth else ("uncertain" if r1 == "uncertain" else "disagree")
        s2 = "agree" if r2 == truth else ("uncertain" if r2 == "uncertain" else "disagree")
        flagged = bool(s2 != "agree" or s1 != "agree")
        paired.append(
            {
                **c,
                "pass1": a1,
                "pass2": a2,
                "p1_status": s1,
                "p2_status": s2,
                "shift": f"{s1}_to_{s2}",
                "flagged_for_adjudication": flagged,
            }
        )

    # Inter-pass elapsed time for recall disclosure
    gap_minutes: float | None = None
    if session["pass1"]["locked_utc"] and session["pass2"]["started_utc"]:
        t_lock = datetime.fromisoformat(session["pass1"]["locked_utc"])
        t_start = datetime.fromisoformat(session["pass2"]["started_utc"])
        gap_minutes = round((t_start - t_lock).total_seconds() / 60.0, 1)

    # Define all required subsets (keeping uncertain visible in all denominators)
    subset_defs: list[tuple[str, str, list[dict[str, object]]]] = [
        ("all_383", "All validation review cases", paired),
        (
            "licensed_usta_all",
            "Licensed Usta (all)",
            [x for x in paired if x["license_status"] == "licensed" and x["crop_type"] == "usta"],
        ),
        (
            "licensed_usta_good",
            "Licensed Usta — recorded good",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "good"
            ],
        ),
        (
            "licensed_usta_defective",
            "Licensed Usta — recorded defective",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "defective"
            ],
        ),
        (
            "licensed_usta_red_good",
            "Licensed Usta — red (a*>20) recorded good",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "good"
                and x["red_a_gt_20"]
            ],
        ),
        (
            "licensed_usta_nonred_good",
            "Licensed Usta — non-red recorded good",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "good"
                and not x["red_a_gt_20"]
            ],
        ),
        (
            "licensed_usta_red_defective",
            "Licensed Usta — red (a*>20) recorded defective",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "defective"
                and x["red_a_gt_20"]
            ],
        ),
        (
            "licensed_usta_nonred_defective",
            "Licensed Usta — non-red recorded defective",
            [
                x
                for x in paired
                if x["license_status"] == "licensed"
                and x["crop_type"] == "usta"
                and x["recorded_quality"] == "defective"
                and not x["red_a_gt_20"]
            ],
        ),
        (
            "unlicensed_kumra_all",
            "Unlicensed Kumra (all)",
            [
                x
                for x in paired
                if x["license_status"] == "unlicensed" and x["crop_type"] == "kumra"
            ],
        ),
        (
            "unlicensed_kumra_good",
            "Unlicensed Kumra — recorded good",
            [
                x
                for x in paired
                if x["license_status"] == "unlicensed"
                and x["crop_type"] == "kumra"
                and x["recorded_quality"] == "good"
            ],
        ),
        (
            "unlicensed_kumra_defective",
            "Unlicensed Kumra — recorded defective (all)",
            [
                x
                for x in paired
                if x["license_status"] == "unlicensed"
                and x["crop_type"] == "kumra"
                and x["recorded_quality"] == "defective"
            ],
        ),
        (
            "unlicensed_kumra_defective_2026_01_24",
            "Unlicensed Kumra — defective 2026-01-24",
            [
                x
                for x in paired
                if x["license_status"] == "unlicensed"
                and x["crop_type"] == "kumra"
                and x["recorded_quality"] == "defective"
                and x["capture_day"] == "2026-01-24"
            ],
        ),
        (
            "unlicensed_kumra_defective_2026_10_01",
            "Unlicensed Kumra — defective 2026-10-01",
            [
                x
                for x in paired
                if x["license_status"] == "unlicensed"
                and x["crop_type"] == "kumra"
                and x["recorded_quality"] == "defective"
                and x["capture_day"] == "2026-10-01"
            ],
        ),
    ]

    subsets_summary: dict[str, dict[str, object]] = {}
    for skey, sname, srows in subset_defs:
        subsets_summary[skey] = {
            "label": sname,
            "pass1_224": _score_subset(srows, "pass1"),
            "pass2_native": _score_subset(srows, "pass2"),
            "paired": _paired_transitions(srows),
        }

    # Adjudication queue summary
    adj_rows = [x for x in paired if x["flagged_for_adjudication"]]
    adj_priority = {
        "disagree_to_disagree": 1,
        "uncertain_to_disagree": 2,
        "agree_to_disagree": 3,
        "uncertain_to_uncertain": 4,
        "disagree_to_uncertain": 5,
        "agree_to_uncertain": 6,
        "disagree_to_agree": 7,
        "uncertain_to_agree": 8,
    }
    adj_rows.sort(
        key=lambda x: (adj_priority.get(str(x["shift"]), 99), str(x["group"]), str(x["anon_id"]))
    )

    p["report_dir"].mkdir(parents=True, exist_ok=True)

    # Write local paired CSV (with local sample_id) and anonymized CSVs for review ZIP
    paired_fields_local = [
        "sample_id",
        "anon_id",
        "p1_token",
        "p2_token",
        "license_status",
        "crop_type",
        "recorded_quality",
        "group",
        "wave",
        "capture_day",
        "red_a_gt_20",
        "view_fallback",
        "p1_rating",
        "p1_reason",
        "p1_note",
        "p2_rating",
        "p2_reason",
        "p2_note",
        "p1_status",
        "p2_status",
        "shift",
        "flagged_for_adjudication",
    ]
    paired_fields_anon = [f for f in paired_fields_local if f != "sample_id"]

    def _row_to_csv_dict(x: dict[str, object], *, include_sid: bool) -> dict[str, object]:
        d = {
            "anon_id": x["anon_id"],
            "p1_token": x["p1_token"],
            "p2_token": x["p2_token"],
            "license_status": x["license_status"],
            "crop_type": x["crop_type"],
            "recorded_quality": x["recorded_quality"],
            "group": x["group"],
            "wave": x["wave"],
            "capture_day": x["capture_day"],
            "red_a_gt_20": int(bool(x["red_a_gt_20"])),
            "view_fallback": int(bool(x["view_fallback"])),
            "p1_rating": x["pass1"]["rating"],
            "p1_reason": x["pass1"]["reason"],
            "p1_note": x["pass1"].get("note", ""),
            "p2_rating": x["pass2"]["rating"],
            "p2_reason": x["pass2"]["reason"],
            "p2_note": x["pass2"].get("note", ""),
            "p1_status": x["p1_status"],
            "p2_status": x["p2_status"],
            "shift": x["shift"],
            "flagged_for_adjudication": int(bool(x["flagged_for_adjudication"])),
        }
        if include_sid:
            d["sample_id"] = x["sample_id"]
        return d

    def _csv_text(rows_in: list[dict[str, object]], fields: list[str], *, include_sid: bool) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for x in rows_in:
            w.writerow(_row_to_csv_dict(x, include_sid=include_sid))
        return buf.getvalue()

    with runs.atomic(p["paired_csv"]) as tmp:
        tmp.write_text(_csv_text(paired, paired_fields_local, include_sid=True), encoding="utf-8")
    with runs.atomic(p["adj_csv"]) as tmp:
        tmp.write_text(_csv_text(adj_rows, paired_fields_local, include_sid=True), encoding="utf-8")

    # Summary JSON (sanitized: uses anon counts/stats only, zero raw paths or sample_ids)
    summary_doc = {
        "schema": 1,
        "study": "seedra_blinded_quality_review_224_vs_native",
        "generated_utc": _utc(),
        "split_version": SPLIT_VERSION,
        "split_fingerprint": SPLIT_FINGERPRINT,
        "native_index_sha256": NATIVE_INDEX_SHA256,
        "original_labels_modified": False,
        "coverage": {
            "cohort_total": n_total,
            "pass1_rated": len(resp1),
            "pass2_rated": len(resp2),
            "paired_complete": len(paired),
            "fallbacks_in_cohort": int(key_doc["fallback_count"]),
        },
        "reviewer_and_recall": {
            "pass1_reviewer_id": session["pass1"]["reviewer_id"],
            "pass1_seen_model_errors": session["pass1"]["seen_model_errors"],
            "pass1_started_utc": session["pass1"]["started_utc"],
            "pass1_locked_utc": session["pass1"]["locked_utc"],
            "pass1_responses_sha256": sha1_now,
            "pass2_reviewer_id": session["pass2"]["reviewer_id"],
            "same_reviewer_both_passes": session["pass2"]["same_reviewer_as_pass1"],
            "pass2_seen_model_errors": session["pass2"]["seen_model_errors"],
            "pass2_started_utc": session["pass2"]["started_utc"],
            "pass2_locked_utc": session["pass2"]["locked_utc"],
            "pass2_responses_sha256": sha2_now,
            "inter_pass_gap_minutes": gap_minutes,
            "recall_note": (
                "Same reviewer completed both passes; independent shuffling and hidden Pass 1 "
                "responses limit direct matching, but same-specimen recall remains possible, "
                "especially for short inter-pass intervals."
                if session["pass2"]["same_reviewer_as_pass1"]
                else "Different reviewers completed Pass 1 and Pass 2; cross-pass recall is avoided "
                "but inter-rater differences may contribute to paired shifts."
            ),
        },
        "subsets": subsets_summary,
        "adjudication_counts": {
            "total_flagged": len(adj_rows),
            "by_shift": dict(sorted(Counter(str(x["shift"]) for x in adj_rows).items())),
        },
    }
    runs.put_json(p["summary_json"], summary_doc)

    # Render Markdown report
    def _pct(val: float | None) -> str:
        return "—" if val is None else f"{val * 100.0:.2f}%"

    def _subset_row(skey: str, phase: str) -> str:
        s = subsets_summary[skey]
        m = s[phase]
        fg = (
            f"{m['defective_called_good']}/{m['recorded_defective']} ({_pct(m['defective_called_good_rate'])})"
            if m["recorded_defective"]
            else "—"
        )
        fb = (
            f"{m['good_called_defective']}/{m['recorded_good']} ({_pct(m['good_called_defective_rate'])})"
            if m["recorded_good"]
            else "—"
        )
        return (
            f"| {s['label']} | {m['n']} | {m['agree']}/{m['n']} ({_pct(m['agree_rate'])}) | "
            f"{m['uncertain']}/{m['n']} ({_pct(m['uncertain_rate'])}) | "
            f"{m['disagree']}/{m['n']} ({_pct(m['disagree_rate'])}) | "
            f"{_pct(m['agree_given_definite'])} | {fg} | {fb} |"
        )

    def _paired_row(skey: str) -> str:
        s = subsets_summary[skey]
        pr = s["paired"]
        sh = pr["outcome_shifts"]
        pv = "—" if pr["mcnemar_exact_p"] is None else f"{pr['mcnemar_exact_p']:.4f}"
        return (
            f"| {s['label']} | {pr['n']} | {sh['agree_to_agree']} | "
            f"{sh['uncertain_to_agree']} | {sh['disagree_to_agree']} | "
            f"{sh['agree_to_disagree'] + sh['agree_to_uncertain']} | "
            f"{sh['disagree_to_disagree']} | {sh['uncertain_to_uncertain']} | "
            f"{pr['net_agreement_change']:+d} ({pr['net_agreement_change_pp']:+.2f} pp) | {pv} |"
        )

    all_p1 = subsets_summary["all_383"]["pass1_224"]
    all_p2 = subsets_summary["all_383"]["pass2_native"]
    all_pr = subsets_summary["all_383"]["paired"]
    m3 = all_pr["matrix_3x3"]
    rev_meta = summary_doc["reviewer_and_recall"]

    lines = [
        "# SEEDRA — Blinded Two-Pass Human Quality Review Report (224 px vs Native Crop)",
        "",
        "> **Scope & Integrity:** Development validation only (`classification_v4_burst_70_15_15`, `119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f`). All `383` specimens (`225` licensed Usta + `158` unlicensed Kumra) were reviewed blindly at `224×224` (Pass 1, zoom disabled) before Pass 1 was locked and independently shuffled native crops were reviewed (Pass 2, zoom enabled). **Original dataset labels were NOT modified.** Uncertain cases remain explicitly visible in **all** denominators.",
        "",
        "## 1. Coverage, Reviewer Provenance & Recall Disclosure",
        f"- **Coverage:** Pass 1 `{len(resp1)}/{n_total}` (locked `{rev_meta['pass1_locked_utc']}`), Pass 2 `{len(resp2)}/{n_total}` (locked `{rev_meta['pass2_locked_utc']}`), Paired `{len(paired)}/{n_total}`.",
        f"- **Localization fallbacks in cohort:** `{key_doc['fallback_count']}/{n_total}` (exact deterministic validation view reused).",
        f"- **Pass 1 Reviewer:** `{rev_meta['pass1_reviewer_id']}` · Seen prior model errors: `{rev_meta['pass1_seen_model_errors']}`",
        f"- **Pass 2 Reviewer:** `{rev_meta['pass2_reviewer_id']}` · Same reviewer as Pass 1: `{rev_meta['same_reviewer_both_passes']}` · Seen prior model errors: `{rev_meta['pass2_seen_model_errors']}`",
        f"- **Inter-pass gap:** `{gap_minutes}` minutes — {rev_meta['recall_note']}",
        f"- **Locked digests:** Pass 1 `{sha1_now[:16]}…`, Pass 2 `{sha2_now[:16]}…`",
        "",
        "## 2. Pass 1 (224×224 Deterministic Validation View) — Agreement & Error Directions",
        "| Subset | N | Exact Agree / N | Uncertain / N | Disagree / N | Agree \\| Definite | Rec. Bad → Good | Rec. Good → Bad |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[_subset_row(sk, "pass1_224") for sk, _, _ in subset_defs],
        "",
        "## 3. Pass 2 (Native Crop, Zoom Enabled) — Agreement & Error Directions",
        "| Subset | N | Exact Agree / N | Uncertain / N | Disagree / N | Agree \\| Definite | Rec. Bad → Good | Rec. Good → Bad |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[_subset_row(sk, "pass2_native") for sk, _, _ in subset_defs],
        "",
        "## 4. Paired Changes by Resolution (Pass 1 224 px → Pass 2 Native)",
        "### Overall 3×3 Rating Transition Matrix (`n = 383`)",
        "| Pass 1 (224 px) \\ Pass 2 (Native) | Good | Defective | Uncertain | Pass 1 Total |",
        "|---|---:|---:|---:|---:|",
        f"| **Good** | {m3['good']['good']} | {m3['good']['defective']} | {m3['good']['uncertain']} | {sum(m3['good'].values())} |",
        f"| **Defective** | {m3['defective']['good']} | {m3['defective']['defective']} | {m3['defective']['uncertain']} | {sum(m3['defective'].values())} |",
        f"| **Uncertain** | {m3['uncertain']['good']} | {m3['uncertain']['defective']} | {m3['uncertain']['uncertain']} | {sum(m3['uncertain'].values())} |",
        f"| **Pass 2 Total** | {sum(m3[r]['good'] for r in VALID_RATINGS)} | {sum(m3[r]['defective'] for r in VALID_RATINGS)} | {sum(m3[r]['uncertain'] for r in VALID_RATINGS)} | {n_total} |",
        "",
        "### Paired Outcome Shifts by Subset (Full Denominators)",
        "| Subset | N | Agree→Agree | Unc→Agree | Dis→Agree | Agree→Other | Dis→Dis | Unc→Unc | Net Δ Agree | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[_paired_row(sk) for sk, _, _ in subset_defs],
        "",
        "## 5. Recorded Reason Codes (All 383 Cases)",
        "| Reason Code | Description | Pass 1 (224 px) | Pass 2 (Native) |",
        "|---|---|---:|---:|",
        *[
            f"| `{rc}` | {REASON_LABELS[rc]} | {all_p1['reasons'].get(rc, 0)} | {all_p2['reasons'].get(rc, 0)} |"
            for rc in VALID_REASONS
        ],
        "",
        "## 6. Independent Adjudication Queue (Original Labels Untouched)",
        f"- **Total flagged cases** (disagreed or uncertain in either pass): **`{len(adj_rows)}/{n_total}`** — exported to `adjudication_queue.csv`.",
        f"- **Consistent disagreement at both resolutions (`disagree_to_disagree`):** `{all_pr['outcome_shifts']['disagree_to_disagree']}`",
        f"- **Persistent uncertainty at both resolutions (`uncertain_to_uncertain`):** `{all_pr['outcome_shifts']['uncertain_to_uncertain']}`",
        f"- **Disagreement at native after 224 px uncertainty/agreement:** `{all_pr['outcome_shifts']['uncertain_to_disagree'] + all_pr['outcome_shifts']['agree_to_disagree']}`",
        f"- **Resolved to agreement only at native (`uncertain_to_agree` + `disagree_to_agree`):** `{all_pr['gained_agreement_at_native']}` (vs `{all_pr['lost_agreement_at_native']}` lost)",
        "",
        "## 7. Next-Step Interpretive Guide (Per Study Protocol)",
        (
            "- **Resolution gain (`224 px → native`):** "
            f"overall agreement `{_pct(all_p1['agree_rate'])}` → `{_pct(all_p2['agree_rate'])}` "
            f"(`{all_pr['net_agreement_change']:+d}` cases, `{all_pr['net_agreement_change_pp']:+.2f} pp`), "
            f"uncertain `{all_p1['uncertain']}` → `{all_p2['uncertain']}`."
        ),
        "- If defects are clearly revealed only at native resolution → prioritize high-resolution detail for quality.",
        "- If grading cues are already clear at 224 px → prioritize collection diversity and independent assessment of the grading rule.",
        "- If substantial disagreement or uncertainty persists at both resolutions → review the grading rubric with the collector before changing the model.",
    ]
    report_text = _scrub("\n".join(lines) + "\n", root)
    paired_anon_csv = _csv_text(paired, paired_fields_anon, include_sid=False)
    adj_anon_csv = _csv_text(adj_rows, paired_fields_anon, include_sid=False)

    # Write local report copies (under gitignored outputs/) AND clean anonymized results (under results/)
    with runs.atomic(p["report_md"]) as tmp:
        tmp.write_text(report_text, encoding="utf-8")

    pub_dir.mkdir(parents=True, exist_ok=True)
    with runs.atomic(pub_dir / "REPORT.md") as tmp:
        tmp.write_text(report_text, encoding="utf-8")
    runs.put_json(pub_dir / "summary.json", summary_doc)
    with runs.atomic(pub_dir / "paired_review_table_anon.csv") as tmp:
        tmp.write_text(paired_anon_csv, encoding="utf-8")
    with runs.atomic(pub_dir / "adjudication_queue_anon.csv") as tmp:
        tmp.write_text(adj_anon_csv, encoding="utf-8")

    # Package compact sanitized review ZIP (NO images, NO raw filenames, NO sample_ids, NO test IDs!)
    _, mapping, _, _, _, _, _, _ = load_split_burst(root)
    test_ids = {str(s) for s, part in mapping.items() if part == "test"}
    entries: dict[str, bytes] = {
        "REPORT.md": report_text.encode("utf-8"),
        "summary.json": _scrub(canonical(summary_doc), root).encode("utf-8"),
        "paired_review_table_anon.csv": paired_anon_csv.encode("utf-8"),
        "adjudication_queue_anon.csv": adj_anon_csv.encode("utf-8"),
        "code/blinded_quality_review.py": _scrub(
            Path(__file__).resolve().read_text(encoding="utf-8"), root
        ).encode("utf-8"),
    }
    manifest_lines = []
    manifest_map = {}
    for name in sorted(entries):
        d = _sha256_bytes(entries[name])
        manifest_map[name] = d
        manifest_lines.append(f"{d}  {name}")
    entries["MANIFEST.sha256"] = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    entries["manifest.json"] = canonical(
        {"schema": 1, "study": "seedra_blinded_quality_review_224_vs_native", "files": manifest_map}
    ).encode("utf-8")

    with (
        runs.atomic(p["report_zip"]) as tmp,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf,
    ):
        for name in sorted(entries):
            zf.writestr(name, entries[name])

    zchk = verify_review_zip(p["report_zip"], forbidden_test_ids=test_ids)
    if not zchk["ok"]:
        raise RuntimeError(f"blinded review ZIP sanitization failed: {zchk['errors']}")

    session["report_generated_utc"] = _utc()
    runs.put_json(p["session"], session)
    return {
        "results_dir": str(pub_dir),
        "report_md": str(pub_dir / "REPORT.md"),
        "summary_json": str(pub_dir / "summary.json"),
        "paired_anon_csv": str(pub_dir / "paired_review_table_anon.csv"),
        "adjudication_anon_csv": str(pub_dir / "adjudication_queue_anon.csv"),
        "local_paired_csv": str(p["paired_csv"]),
        "local_adjudication_csv": str(p["adj_csv"]),
        "report_zip": str(p["report_zip"]),
        "report_zip_sha256": zchk["zip_sha256"],
        "report_zip_bytes": zchk["zip_bytes"],
    }


# ---------------------------------------------------------------------------
# Strictly Blinded Local Web Interface (NEVER loads .key/answer_key.json!)
# ---------------------------------------------------------------------------

_HTML_APP = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SEEDRA Blinded Quality Review</title>
<style>
  :root {
    --bg: #1e2024;
    --panel: #272a30;
    --border: #3a3f47;
    --text: #eceff4;
    --muted: #aab2bf;
    --neutral-stage: #808080;
    --good: #2e8b57;
    --bad: #c0392b;
    --unc: #b9770e;
    --accent: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .badge {
    font-size: 12px; font-weight: 700; letter-spacing: .04em; padding: 4px 10px;
    border-radius: 999px; background: #333842; color: #dbeafe; border: 1px solid #4b5563;
  }
  .badge.p1 { background: #1e3a5f; border-color: #3b82f6; }
  .badge.p2 { background: #14532d; border-color: #22c55e; }
  .progress-wrap { display: flex; align-items: center; gap: 12px; font-size: 14px; }
  .bar { width: 200px; height: 10px; background: #141619; border-radius: 5px; overflow: hidden; border: 1px solid var(--border); }
  .bar > div { height: 100%; background: var(--accent); transition: width .15s; }
  main { flex: 1; display: grid; grid-template-columns: 1fr 370px; min-height: 0; }
  .stage {
    position: relative; background: var(--neutral-stage); display: flex; align-items: center;
    justify-content: center; overflow: hidden; user-select: none;
  }
  .stage.p2-zoomable { cursor: grab; }
  .stage.p2-zoomable.dragging { cursor: grabbing; }
  #img-p1 {
    width: 224px; height: 224px; image-rendering: auto; display: block;
    box-shadow: 0 0 0 1px rgba(0,0,0,0.35), 0 8px 28px rgba(0,0,0,0.35);
    pointer-events: none;
  }
  #img-p2 {
    max-width: none; max-height: none; display: block; transform-origin: center center;
    box-shadow: 0 8px 28px rgba(0,0,0,0.35); pointer-events: none;
  }
  .stage-hud {
    position: absolute; top: 12px; left: 12px; right: 12px; display: flex;
    justify-content: space-between; align-items: center; pointer-events: none;
  }
  .hud-pill {
    pointer-events: auto; background: rgba(24,26,30,0.85); color: #f3f4f6;
    padding: 6px 12px; border-radius: 8px; font-size: 13px; border: 1px solid rgba(255,255,255,0.14);
    display: flex; align-items: center; gap: 6px;
  }
  .zoom-btn {
    background: #374151; color: #f9fafb; border: 1px solid #4b5563; border-radius: 6px;
    padding: 4px 8px; font-size: 12px; cursor: pointer;
  }
  .zoom-btn:hover { background: #4b5563; }
  .zoom-btn.active { background: var(--accent); border-color: #60a5fa; }
  aside {
    background: var(--panel); border-left: 1px solid var(--border); padding: 16px;
    display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }
  .card {
    background: #202328; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .card h3 { margin: 0 0 8px; font-size: 13px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
  .rate-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .rate-btn {
    padding: 12px 8px; border-radius: 8px; border: 2px solid var(--border); background: #2a2e35;
    color: var(--text); font-weight: 700; font-size: 14px; cursor: pointer; text-align: center;
  }
  .rate-btn small { display: block; font-weight: 400; font-size: 11px; color: var(--muted); margin-top: 2px; }
  .rate-btn.sel-good { background: var(--good); border-color: #52be80; color: #fff; }
  .rate-btn.sel-defective { background: var(--bad); border-color: #ec7063; color: #fff; }
  .rate-btn.sel-uncertain { background: var(--unc); border-color: #f5b041; color: #fff; }
  .reason-list { display: flex; flex-direction: column; gap: 6px; }
  .reason-btn {
    text-align: left; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border);
    background: #2a2e35; color: var(--text); cursor: pointer; font-size: 13px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .reason-btn.selected { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  .reason-btn:disabled { opacity: 0.35; cursor: not-allowed; }
  textarea, input[type="text"] {
    width: 100%; background: #181a1e; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px; font-family: inherit; font-size: 13px;
  }
  .nav-row { display: grid; grid-template-columns: 1fr 1.6fr 1fr; gap: 8px; }
  .btn {
    padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: #333842; color: var(--text); font-weight: 600; cursor: pointer; font-size: 13px;
  }
  .btn:hover:not(:disabled) { background: #414855; }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn.primary { background: var(--accent); border-color: #60a5fa; color: #fff; }
  .btn.primary:hover:not(:disabled) { background: #2563eb; }
  .btn.lock { background: #15803d; border-color: #4ade80; color: #fff; width: 100%; padding: 12px; }
  .toast { font-size: 12px; min-height: 18px; color: #86efac; }
  .toast.err { color: #fca5a5; }
  .modal-wrap {
    flex: 1; display: flex; align-items: center; justify-content: center; padding: 24px;
  }
  .modal {
    max-width: 560px; width: 100%; background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 24px; display: flex; flex-direction: column; gap: 14px;
  }
  .modal h2 { margin: 0; font-size: 20px; }
  .modal p, .modal li { color: #d1d5db; font-size: 14px; line-height: 1.5; margin: 0; }
  .field { display: flex; flex-direction: column; gap: 6px; font-size: 13px; }
  .radio-row { display: flex; gap: 16px; }
  .hidden { display: none !important; }
  .kbd {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
    background: #141619; border: 1px solid #4b5563; border-radius: 4px; padding: 1px 5px;
  }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:12px;">
    <strong>SEEDRA Blinded Quality Review</strong>
    <span id="phase-badge" class="badge">Loading…</span>
  </div>
  <div class="progress-wrap">
    <span id="progress-text">0 / 383</span>
    <div class="bar"><div id="progress-fill" style="width:0%"></div></div>
    <button id="jump-unrated" class="btn" style="padding:5px 10px;font-size:12px;">Next Unrated</button>
  </div>
</header>

<div id="setup-view" class="modal-wrap hidden">
  <div class="modal">
    <h2 id="setup-title">Start Blinded Review</h2>
    <p id="setup-desc"></p>
    <div class="card">
      <h3>Grading Rubric Reminder</h3>
      <ul style="padding-left:18px;display:flex;flex-direction:column;gap:4px;">
        <li>Apply the project's existing seed quality grading rubric consistently.</li>
        <li>Choose <strong>Good</strong>, <strong>Defective</strong>, or <strong>Uncertain</strong>, plus a primary reason.</li>
        <li>Use <strong>Uncertain</strong> whenever detail is insufficient or the cue is genuinely ambiguous — do not guess.</li>
        <li>All filenames, labels, dates, groups, predictions, and prior answers are hidden.</li>
      </ul>
    </div>
    <div class="field">
      <label for="rev-id"><strong>Reviewer initials / code</strong> (recorded for provenance)</label>
      <input id="rev-id" type="text" placeholder="e.g., UJ or R1" autocomplete="off" />
    </div>
    <div id="same-rev-field" class="field hidden">
      <strong>Did the SAME reviewer complete Pass 1?</strong>
      <div class="radio-row">
        <label><input type="radio" name="same_rev" value="yes" /> Yes, same reviewer</label>
        <label><input type="radio" name="same_rev" value="no" /> No, different reviewer</label>
      </div>
    </div>
    <div class="field">
      <strong>Have you previously seen SEEDRA's model error plots or error lists for these seeds?</strong>
      <div class="radio-row">
        <label><input type="radio" name="seen_err" value="no" /> No (preferred)</label>
        <label><input type="radio" name="seen_err" value="yes" /> Yes</label>
      </div>
    </div>
    <div id="setup-err" class="toast err"></div>
    <button id="setup-start" class="btn primary">Begin Pass</button>
  </div>
</div>

<div id="done-view" class="modal-wrap hidden">
  <div class="modal">
    <h2>Both Blinded Passes Locked &amp; Report Generated</h2>
    <p>All 383 specimens have been graded at both 224×224 and native crop resolution. Original dataset labels remain untouched.</p>
    <div class="card" id="done-summary" style="font-family:monospace;font-size:12px;white-space:pre-wrap;"></div>
    <p style="color:var(--muted);font-size:13px;">You can safely close this tab and press Ctrl+C in the terminal.</p>
  </div>
</div>

<main id="review-view" class="hidden">
  <section id="stage" class="stage">
    <div class="stage-hud">
      <div class="hud-pill">
        <strong id="case-label">Case —</strong>
        <span id="case-idx" style="color:var(--muted)"></span>
      </div>
      <div id="zoom-bar" class="hud-pill hidden">
        <span id="zoom-readout">Fit</span>
        <button class="zoom-btn" data-zoom="fit">Fit (0)</button>
        <button class="zoom-btn" data-zoom="1">100%</button>
        <button class="zoom-btn" data-zoom="2">200%</button>
        <button class="zoom-btn" data-zoom="3">300%</button>
        <button class="zoom-btn" data-zoom="4">400%</button>
      </div>
      <div id="nozoom-pill" class="hud-pill hidden">
        224×224 native pixels · Zoom disabled in Pass 1
      </div>
    </div>
    <img id="img-p1" class="hidden" alt="Blinded seed 224px" draggable="false" />
    <img id="img-p2" class="hidden" alt="Blinded seed native crop" draggable="false" />
  </section>

  <aside>
    <div class="card">
      <h3>1. Quality Judgment</h3>
      <div class="rate-grid">
        <button class="rate-btn" data-rate="good">Good<small><span class="kbd">1</span></small></button>
        <button class="rate-btn" data-rate="defective">Defective<small><span class="kbd">2</span></small></button>
        <button class="rate-btn" data-rate="uncertain">Uncertain<small><span class="kbd">3</span></small></button>
      </div>
    </div>

    <div class="card">
      <h3>2. Primary Reason</h3>
      <div class="reason-list" id="reason-list">
        <button class="reason-btn" data-reason="no_visible_defect"><span>Intact / no visible defect</span><span class="kbd">n</span></button>
        <button class="reason-btn" data-reason="visible_break"><span>Visible break / crack / split</span><span class="kbd">b</span></button>
        <button class="reason-btn" data-reason="spot"><span>Spot / discoloration / mold</span><span class="kbd">s</span></button>
        <button class="reason-btn" data-reason="other_cue"><span>Other cue (deformed, hole, etc.)</span><span class="kbd">o</span></button>
        <button class="reason-btn" data-reason="insufficient_detail"><span>Insufficient detail / blurry</span><span class="kbd">i</span></button>
      </div>
    </div>

    <div class="card">
      <h3>3. Optional Short Note</h3>
      <textarea id="note-box" rows="2" placeholder="Optional grading cue or ambiguity note…"></textarea>
    </div>

    <div class="nav-row">
      <button id="btn-prev" class="btn">← Prev</button>
      <button id="btn-save" class="btn primary">Save &amp; Next (Enter)</button>
      <button id="btn-next" class="btn">Next →</button>
    </div>
    <div id="toast" class="toast"></div>

    <div id="lock-card" class="card hidden">
      <h3 id="lock-title">Pass Complete</h3>
      <p id="lock-desc" style="font-size:13px;color:#d1d5db;margin:0 0 10px;"></p>
      <button id="btn-lock" class="btn lock">Lock Pass</button>
    </div>

    <div style="font-size:11px;color:var(--muted);line-height:1.5;margin-top:auto;">
      Shortcuts: <span class="kbd">1</span> Good · <span class="kbd">2</span> Defective · <span class="kbd">3</span> Uncertain ·
      <span class="kbd">b</span>/<span class="kbd">s</span>/<span class="kbd">o</span>/<span class="kbd">i</span>/<span class="kbd">n</span> Reason ·
      <span class="kbd">Enter</span> Save &amp; Next · <span class="kbd">←</span>/<span class="kbd">→</span> Navigate
      <span id="p2-keys" class="hidden"> · <span class="kbd">+</span>/<span class="kbd">-</span>/<span class="kbd">0</span> Zoom &amp; Drag Pan</span>
    </div>
  </aside>
</main>

<script>
let STATE = null;
let idx = 0;
let curRating = null;
let curReason = null;

// Pass 2 pan & zoom state (NEVER used in Pass 1)
let zoomMode = 'fit';
let scale = 1.0;
let panX = 0, panY = 0;
let dragging = false, dragSX = 0, dragSY = 0;

async function api(url, body=null) {
  const opts = body ? { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'Request failed');
  return data;
}

function setToast(msg, isErr=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = isErr ? 'toast err' : 'toast';
}

function fitScaleP2() {
  const st = document.getElementById('stage');
  const img = document.getElementById('img-p2');
  const nw = img.naturalWidth || 1, nh = img.naturalHeight || 1;
  const sw = Math.max(100, st.clientWidth - 48), sh = Math.max(100, st.clientHeight - 88);
  return Math.min(sw / nw, sh / nh, 1.0);
}

function applyP2Transform() {
  const img = document.getElementById('img-p2');
  if (zoomMode === 'fit') {
    scale = fitScaleP2();
    panX = 0; panY = 0;
  }
  img.style.transform = `translate(${panX}px, ${panY}px) scale(${scale})`;
  document.getElementById('zoom-readout').textContent =
    zoomMode === 'fit' ? `Fit (${Math.round(scale*100)}%)` : `${Math.round(scale*100)}%`;
  document.querySelectorAll('.zoom-btn').forEach(b => {
    const z = b.dataset.zoom;
    b.classList.toggle('active', (z === 'fit' && zoomMode === 'fit') || (zoomMode === 'manual' && Math.abs(scale - Number(z)) < 0.05));
  });
}

function setZoomP2(modeOrFactor) {
  if (STATE.active_pass !== 'pass2') return;
  if (modeOrFactor === 'fit') {
    zoomMode = 'fit';
  } else {
    zoomMode = 'manual';
    scale = Math.max(0.15, Math.min(8.0, Number(modeOrFactor)));
  }
  applyP2Transform();
}

function refreshButtons() {
  document.querySelectorAll('.rate-btn').forEach(b => {
    const r = b.dataset.rate;
    b.className = 'rate-btn' + (curRating === r ? ` sel-${r}` : '');
  });
  document.querySelectorAll('.reason-btn').forEach(b => {
    const rs = b.dataset.reason;
    const disabled = (curRating === 'defective' || curRating === 'uncertain') && rs === 'no_visible_defect';
    b.disabled = disabled;
    if (disabled && curReason === rs) curReason = null;
    b.classList.toggle('selected', curReason === rs);
  });
}

function selectRating(r) {
  curRating = r;
  if (r === 'good' && (!curReason || curReason === 'insufficient_detail')) {
    curReason = 'no_visible_defect';
  } else if (r === 'defective' && curReason === 'no_visible_defect') {
    curReason = null;
  } else if (r === 'uncertain' && (!curReason || curReason === 'no_visible_defect')) {
    curReason = 'insufficient_detail';
  }
  refreshButtons();
}

function loadCase(newIdx) {
  const cases = STATE.cases;
  idx = Math.max(0, Math.min(cases.length - 1, newIdx));
  const tok = cases[idx];
  const saved = STATE.responses[tok] || null;
  document.getElementById('case-label').textContent = `Token ${tok}`;
  document.getElementById('case-idx').textContent = `(${idx + 1} of ${cases.length})${saved ? ' · Saved' : ' · Unrated'}`;

  curRating = saved ? saved.rating : null;
  curReason = saved ? saved.reason : null;
  document.getElementById('note-box').value = saved ? (saved.note || '') : '';
  refreshButtons();
  setToast('');

  const img1 = document.getElementById('img-p1');
  const img2 = document.getElementById('img-p2');
  const stage = document.getElementById('stage');
  if (STATE.active_pass === 'pass1') {
    img1.classList.remove('hidden');
    img2.classList.add('hidden');
    stage.classList.remove('p2-zoomable');
    img1.src = `/img/pass1/${tok}.png`;
  } else {
    img1.classList.add('hidden');
    img2.classList.remove('hidden');
    stage.classList.add('p2-zoomable');
    zoomMode = 'fit'; panX = 0; panY = 0;
    img2.onload = () => applyP2Transform();
    img2.src = `/img/pass2/${tok}.png`;
  }
  updateProgress();
}

function updateProgress() {
  const total = STATE.cases.length;
  const done = Object.keys(STATE.responses).length;
  document.getElementById('progress-text').textContent = `${done} / ${total}`;
  document.getElementById('progress-fill').style.width = `${(done / Math.max(1, total)) * 100}%`;
  const lockCard = document.getElementById('lock-card');
  if (done === total) {
    lockCard.classList.remove('hidden');
    if (STATE.active_pass === 'pass1') {
      document.getElementById('lock-title').textContent = 'Pass 1 Complete (383 / 383)';
      document.getElementById('lock-desc').textContent = 'Locking Pass 1 permanently seals all 224×224 ratings and unlocks the independently shuffled Native Crop Pass 2.';
      document.getElementById('btn-lock').textContent = 'Lock Pass 1 & Unlock Pass 2';
    } else {
      document.getElementById('lock-title').textContent = 'Pass 2 Complete (383 / 383)';
      document.getElementById('lock-desc').textContent = 'Locking Pass 2 permanently seals all native ratings and automatically generates the consolidated comparison report.';
      document.getElementById('btn-lock').textContent = 'Lock Pass 2 & Generate Report';
    }
  } else {
    lockCard.classList.add('hidden');
  }
}

function findNextUnrated(afterIdx) {
  const cases = STATE.cases;
  for (let i = afterIdx + 1; i < cases.length; i++) if (!STATE.responses[cases[i]]) return i;
  for (let i = 0; i <= afterIdx; i++) if (!STATE.responses[cases[i]]) return i;
  return Math.min(cases.length - 1, afterIdx + 1);
}

async function saveCurrent(advance=true) {
  if (!curRating) { setToast('Select Good, Defective, or Uncertain first.', true); return; }
  if (!curReason) { setToast('Select a primary reason before saving.', true); return; }
  const tok = STATE.cases[idx];
  const note = document.getElementById('note-box').value.trim();
  try {
    const res = await api('/api/rate', {
      pass: STATE.active_pass, token: tok, rating: curRating, reason: curReason, note
    });
    STATE.responses[tok] = res.saved;
    setToast(`Saved ${tok}: ${curRating} (${curReason})`);
    updateProgress();
    if (advance) {
      const nxt = findNextUnrated(idx);
      if (nxt !== idx) loadCase(nxt);
      else if (idx + 1 < STATE.cases.length) loadCase(idx + 1);
    }
  } catch (e) {
    setToast(e.message, true);
  }
}

async function refreshState() {
  STATE = await api('/api/state');
  const badge = document.getElementById('phase-badge');
  const setupV = document.getElementById('setup-view');
  const revV = document.getElementById('review-view');
  const doneV = document.getElementById('done-view');

  setupV.classList.add('hidden');
  revV.classList.add('hidden');
  doneV.classList.add('hidden');

  if (STATE.active_pass === 'done') {
    badge.textContent = 'COMPLETED';
    badge.className = 'badge p2';
    document.getElementById('progress-text').textContent = `${STATE.cohort_size} / ${STATE.cohort_size}`;
    document.getElementById('progress-fill').style.width = '100%';
    document.getElementById('jump-unrated').classList.add('hidden');
    doneV.classList.remove('hidden');
    document.getElementById('done-summary').textContent = JSON.stringify(STATE.report_info || {}, null, 2);
    return;
  }

  const isP1 = STATE.active_pass === 'pass1';
  badge.textContent = isP1 ? 'PASS 1 · 224×224 (NO ZOOM)' : 'PASS 2 · NATIVE CROP (ZOOM ENABLED)';
  badge.className = 'badge ' + (isP1 ? 'p1' : 'p2');

  if (!STATE.pass_started) {
    setupV.classList.remove('hidden');
    document.getElementById('setup-title').textContent = isP1
      ? 'Start Pass 1 — 224×224 Model Validation View'
      : 'Start Pass 2 — Native Resolution Crop (Zoom Enabled)';
    document.getElementById('setup-desc').textContent = isP1
      ? 'You will review 383 randomized seed images at the exact 224×224 resolution seen by SEEDRA. Zoom is disabled in Pass 1. Progress saves after every image.'
      : 'Pass 1 is locked. You will now review the same 383 seeds at native crop resolution in a completely independent random order. Pass 1 answers are hidden. Zoom and pan are enabled.';
    document.getElementById('same-rev-field').classList.toggle('hidden', isP1);
    document.getElementById('setup-err').textContent = '';
    document.getElementById('rev-id').value = '';
    return;
  }

  revV.classList.remove('hidden');
  document.getElementById('zoom-bar').classList.toggle('hidden', isP1);
  document.getElementById('nozoom-pill').classList.toggle('hidden', !isP1);
  document.getElementById('p2-keys').classList.toggle('hidden', isP1);
  const firstUnrated = STATE.cases.findIndex(t => !STATE.responses[t]);
  loadCase(firstUnrated >= 0 ? firstUnrated : 0);
}

// Event bindings
document.querySelectorAll('.rate-btn').forEach(b => b.addEventListener('click', () => selectRating(b.dataset.rate)));
document.querySelectorAll('.reason-btn').forEach(b => b.addEventListener('click', () => { curReason = b.dataset.reason; refreshButtons(); }));
document.querySelectorAll('.zoom-btn').forEach(b => b.addEventListener('click', () => setZoomP2(b.dataset.zoom)));
document.getElementById('btn-prev').addEventListener('click', () => loadCase(idx - 1));
document.getElementById('btn-next').addEventListener('click', () => loadCase(idx + 1));
document.getElementById('btn-save').addEventListener('click', () => saveCurrent(true));
document.getElementById('jump-unrated').addEventListener('click', () => { if (STATE && STATE.cases) loadCase(findNextUnrated(idx)); });

document.getElementById('setup-start').addEventListener('click', async () => {
  const errEl = document.getElementById('setup-err');
  const revId = document.getElementById('rev-id').value.trim();
  const seenEl = document.querySelector('input[name="seen_err"]:checked');
  const sameEl = document.querySelector('input[name="same_rev"]:checked');
  if (!revId) { errEl.textContent = 'Please enter reviewer initials or code.'; return; }
  if (!seenEl) { errEl.textContent = 'Please answer whether you have seen prior model errors.'; return; }
  if (STATE.active_pass === 'pass2' && !sameEl) { errEl.textContent = 'Please confirm whether the same reviewer completed Pass 1.'; return; }
  try {
    await api('/api/start_pass', {
      pass: STATE.active_pass,
      reviewer_id: revId,
      seen_model_errors: seenEl.value === 'yes',
      same_reviewer_as_pass1: sameEl ? (sameEl.value === 'yes') : null,
    });
    await refreshState();
  } catch (e) {
    errEl.textContent = e.message;
  }
});

document.getElementById('btn-lock').addEventListener('click', async () => {
  const msg = STATE.active_pass === 'pass1'
    ? 'Lock Pass 1 permanently? You will NOT be able to edit Pass 1 ratings after locking, and Pass 2 will unlock.'
    : 'Lock Pass 2 permanently and generate the final blinded review report?';
  if (!confirm(msg)) return;
  try {
    await api('/api/lock_pass', { pass: STATE.active_pass });
    await refreshState();
  } catch (e) {
    setToast(e.message, true);
  }
});

// Mouse wheel zoom & drag pan strictly for Pass 2
const stageEl = document.getElementById('stage');
stageEl.addEventListener('wheel', e => {
  if (!STATE || STATE.active_pass !== 'pass2') return;
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  setZoomP2(scale * factor);
}, { passive: false });
stageEl.addEventListener('mousedown', e => {
  if (!STATE || STATE.active_pass !== 'pass2') return;
  dragging = true; dragSX = e.clientX - panX; dragSY = e.clientY - panY;
  stageEl.classList.add('dragging');
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  panX = e.clientX - dragSX; panY = e.clientY - dragSY;
  if (zoomMode === 'fit') zoomMode = 'manual';
  applyP2Transform();
});
window.addEventListener('mouseup', () => { dragging = false; stageEl.classList.remove('dragging'); });
window.addEventListener('resize', () => { if (STATE && STATE.active_pass === 'pass2' && zoomMode === 'fit') applyP2Transform(); });

// Keyboard shortcuts (ignored while typing inside input/textarea)
window.addEventListener('keydown', e => {
  if (!STATE || !STATE.pass_started || STATE.active_pass === 'done') return;
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA') {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); saveCurrent(true); }
    return;
  }
  const k = e.key.toLowerCase();
  if (k === '1') selectRating('good');
  else if (k === '2') selectRating('defective');
  else if (k === '3') selectRating('uncertain');
  else if (k === 'n' && curRating === 'good') { curReason = 'no_visible_defect'; refreshButtons(); }
  else if (k === 'b') { curReason = 'visible_break'; refreshButtons(); }
  else if (k === 's') { curReason = 'spot'; refreshButtons(); }
  else if (k === 'o') { curReason = 'other_cue'; refreshButtons(); }
  else if (k === 'i') { curReason = 'insufficient_detail'; refreshButtons(); }
  else if (e.key === 'Enter') { e.preventDefault(); saveCurrent(true); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); loadCase(idx - 1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); loadCase(idx + 1); }
  else if (STATE.active_pass === 'pass2' && (k === '+' || k === '=')) setZoomP2(scale * 1.25);
  else if (STATE.active_pass === 'pass2' && k === '-') setZoomP2(scale / 1.25);
  else if (STATE.active_pass === 'pass2' && k === '0') setZoomP2('fit');
});

refreshState();
</script>
</body>
</html>
"""


class _ReviewStateStore:
    """Thread-safe blinded state manager (NEVER loads .key/answer_key.json during review)."""

    def __init__(self, root: Path, review_dir: Path, results_dir: Path | None = None) -> None:
        self.root = root.resolve()
        self.review_dir = review_dir.resolve()
        self.results_dir = (
            results_dir.resolve()
            if results_dir is not None
            else (self.root / "results/blinded_quality_review")
        )
        self.p = _paths(self.review_dir)
        self.manifest = json.loads(self.p["manifest"].read_text(encoding="utf-8"))
        self._lock = threading.Lock()
        self._last_report_info: dict[str, object] | None = None

    def _read_session(self) -> dict[str, object]:
        return json.loads(self.p["session"].read_text(encoding="utf-8"))

    def _read_resp(self, pass_name: str) -> dict[str, dict[str, object]]:
        fp = self.p["pass1_resp"] if pass_name == "pass1" else self.p["pass2_resp"]
        return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else {}

    def get_public_state(self) -> dict[str, object]:
        with self._lock:
            sess = self._read_session()
            if not sess["pass1"]["locked"]:
                return {
                    "active_pass": "pass1",
                    "cohort_size": self.manifest["cohort_size"],
                    "pass_started": bool(sess["pass1"]["started"]),
                    "cases": self.manifest["pass1_cases"],
                    "responses": self._read_resp("pass1"),
                }
            if not sess["pass2"]["locked"]:
                # STRICT BLINDING: NEVER return Pass 1 responses during Pass 2!
                return {
                    "active_pass": "pass2",
                    "cohort_size": self.manifest["cohort_size"],
                    "pass_started": bool(sess["pass2"]["started"]),
                    "cases": self.manifest["pass2_cases"],
                    "responses": self._read_resp("pass2"),
                }
            return {
                "active_pass": "done",
                "cohort_size": self.manifest["cohort_size"],
                "pass_started": True,
                "report_info": self._last_report_info
                or {
                    "report_md": str(self.p["report_md"]),
                    "summary_json": str(self.p["summary_json"]),
                    "adjudication_csv": str(self.p["adj_csv"]),
                    "report_zip": str(self.p["report_zip"]),
                },
            }

    def start_pass(self, payload: dict[str, object]) -> dict[str, object]:
        with self._lock:
            sess = self._read_session()
            pname = str(payload.get("pass", ""))
            if pname == "pass1":
                if sess["pass1"]["locked"]:
                    raise PermissionError("Pass 1 is already locked")
            elif pname == "pass2":
                if not sess["pass1"]["locked"]:
                    raise PermissionError("Pass 1 must be locked before starting Pass 2")
                if sess["pass2"]["locked"]:
                    raise PermissionError("Pass 2 is already locked")
            else:
                raise ValueError("invalid pass")

            rev_id = str(payload.get("reviewer_id", "")).strip()
            if not rev_id:
                raise ValueError("reviewer_id is required")
            seen_err = payload.get("seen_model_errors")
            if not isinstance(seen_err, bool):
                raise TypeError("seen_model_errors must be boolean")

            slot = sess[pname]
            slot["started"] = True
            slot["started_utc"] = slot["started_utc"] or _utc()
            slot["reviewer_id"] = rev_id
            slot["seen_model_errors"] = seen_err
            if pname == "pass2":
                same_r = payload.get("same_reviewer_as_pass1")
                if not isinstance(same_r, bool):
                    raise TypeError("same_reviewer_as_pass1 must be boolean")
                slot["same_reviewer_as_pass1"] = same_r
            runs.put_json(self.p["session"], sess)
            return {"ok": True}

    def save_rating(self, payload: dict[str, object]) -> dict[str, object]:
        with self._lock:
            sess = self._read_session()
            pname = str(payload.get("pass", ""))
            if pname == "pass1":
                if sess["pass1"]["locked"]:
                    raise PermissionError("Pass 1 is locked")
                if not sess["pass1"]["started"]:
                    raise PermissionError("Pass 1 has not been started")
                valid_tokens = set(self.manifest["pass1_cases"])
                resp_path = self.p["pass1_resp"]
            elif pname == "pass2":
                if not sess["pass1"]["locked"]:
                    raise PermissionError("Pass 1 must be locked before rating Pass 2")
                if sess["pass2"]["locked"]:
                    raise PermissionError("Pass 2 is locked")
                if not sess["pass2"]["started"]:
                    raise PermissionError("Pass 2 has not been started")
                valid_tokens = set(self.manifest["pass2_cases"])
                resp_path = self.p["pass2_resp"]
            else:
                raise ValueError("invalid pass")

            token = str(payload.get("token", ""))
            rating = str(payload.get("rating", ""))
            reason = str(payload.get("reason", ""))
            note = str(payload.get("note", "")).strip()[:500]
            if token not in valid_tokens:
                raise ValueError(f"unknown token {token!r}")
            if rating not in VALID_RATINGS:
                raise ValueError(f"invalid rating {rating!r}")
            if reason not in VALID_REASONS:
                raise ValueError(f"invalid reason {reason!r}")
            if rating in ("defective", "uncertain") and reason == "no_visible_defect":
                raise ValueError("cannot use no_visible_defect for defective or uncertain rating")

            resp = self._read_resp(pname)
            rec = {"rating": rating, "reason": reason, "note": note, "updated_utc": _utc()}
            resp[token] = rec
            runs.put_json(resp_path, resp)
            return {"ok": True, "saved": rec, "completed": len(resp)}

    def lock_pass(self, payload: dict[str, object]) -> dict[str, object]:
        with self._lock:
            sess = self._read_session()
            pname = str(payload.get("pass", ""))
            if pname not in ("pass1", "pass2"):
                raise ValueError("invalid pass")
            if pname == "pass2" and not sess["pass1"]["locked"]:
                raise PermissionError("Pass 1 must be locked first")
            if sess[pname]["locked"]:
                return {"ok": True, "already_locked": True}

            expected_n = int(self.manifest["cohort_size"])
            resp = self._read_resp(pname)
            if len(resp) != expected_n:
                raise ValueError(f"cannot lock {pname}: rated {len(resp)}/{expected_n}")

            sess[pname]["locked"] = True
            sess[pname]["locked_utc"] = _utc()
            sess[pname]["responses_sha256"] = _sha256_bytes(canonical(resp).encode("utf-8"))
            runs.put_json(self.p["session"], sess)

            out: dict[str, object] = {"ok": True, "locked": pname}
            if pname == "pass2":
                self._last_report_info = generate_report(
                    self.root, self.review_dir, self.results_dir
                )
                out["report"] = self._last_report_info
            return out

    def read_image_bytes(self, pass_name: str, filename: str) -> bytes:
        with self._lock:
            sess = self._read_session()
            if pass_name == "pass1":
                if sess["pass1"]["locked"]:
                    raise PermissionError("Pass 1 images are closed after Pass 1 lock")
                valid_set = set(self.manifest["pass1_cases"])
                img_dir = self.p["pass1_dir"]
            elif pass_name == "pass2":
                if not sess["pass1"]["locked"]:
                    raise PermissionError("Pass 2 images forbidden until Pass 1 is locked")
                if sess["pass2"]["locked"]:
                    raise PermissionError("Pass 2 images are closed after Pass 2 lock")
                valid_set = set(self.manifest["pass2_cases"])
                img_dir = self.p["pass2_dir"]
            else:
                raise FileNotFoundError("unknown pass")

        if not filename.endswith(".png"):
            raise FileNotFoundError("invalid file")
        stem = filename[:-4]
        if stem not in valid_set:
            raise FileNotFoundError("unknown token")
        return (img_dir / f"{stem}.png").read_bytes()


def _make_handler(store: _ReviewStateStore) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return  # Keep terminal clean

        def _send_json(self, code: int, obj: object) -> None:
            blob = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self) -> None:
            parsed = urlparse(self.path).path
            try:
                if parsed in ("/", "/index.html"):
                    blob = _HTML_APP.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                if parsed == "/api/state":
                    self._send_json(200, store.get_public_state())
                    return
                parts = [x for x in parsed.split("/") if x]
                if len(parts) == 3 and parts[0] == "img" and parts[1] in ("pass1", "pass2"):
                    blob = store.read_image_bytes(parts[1], parts[2])
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                self._send_json(404, {"error": "not found"})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except FileNotFoundError:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if parsed == "/api/start_pass":
                    self._send_json(200, store.start_pass(body))
                elif parsed == "/api/rate":
                    self._send_json(200, store.save_rating(body))
                elif parsed == "/api/lock_pass":
                    self._send_json(200, store.lock_pass(body))
                else:
                    self._send_json(404, {"error": "not found"})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})

    return _Handler


def _pick_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


def _print_status(review_dir: Path) -> dict[str, object]:
    p = _paths(review_dir)
    if not p["session"].is_file() or not p["manifest"].is_file():
        return {"prepared": False}
    sess = json.loads(p["session"].read_text(encoding="utf-8"))
    man = json.loads(p["manifest"].read_text(encoding="utf-8"))
    r1 = (
        json.loads(p["pass1_resp"].read_text(encoding="utf-8")) if p["pass1_resp"].is_file() else {}
    )
    r2 = (
        json.loads(p["pass2_resp"].read_text(encoding="utf-8")) if p["pass2_resp"].is_file() else {}
    )
    return {
        "prepared": True,
        "cohort_size": man["cohort_size"],
        "pass1": {
            "rated": len(r1),
            "locked": sess["pass1"]["locked"],
            "reviewer_id": sess["pass1"]["reviewer_id"],
            "seen_model_errors": sess["pass1"]["seen_model_errors"],
        },
        "pass2": {
            "rated": len(r2),
            "locked": sess["pass2"]["locked"],
            "reviewer_id": sess["pass2"]["reviewer_id"],
            "same_reviewer_as_pass1": sess["pass2"]["same_reviewer_as_pass1"],
            "seen_model_errors": sess["pass2"]["seen_model_errors"],
        },
        "report_ready": p["report_md"].is_file(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/studies/blinded_quality_review.py",
        description="Blinded two-pass human quality review (224 px -> native crop) for SEEDRA.",
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare & verify review PNGs only"
    )
    parser.add_argument("--status", action="store_true", help="Print review progress (blind)")
    parser.add_argument("--report", action="store_true", help="Build report after both passes lock")
    parser.add_argument("--port", type=int, default=8765, help="Localhost port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    parser.add_argument("--review-dir", type=Path, default=_DEFAULT_REVIEW_DIR)
    parser.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    review_dir = args.review_dir.resolve()
    results_dir = args.results_dir.resolve()

    if args.status:
        print(json.dumps(_print_status(review_dir), indent=2))
        return 0

    prep = verify_and_prepare(root, review_dir)
    if args.prepare_only:
        print(json.dumps(prep, indent=2))
        return 0

    if args.report:
        rep = generate_report(root, review_dir, results_dir)
        print(json.dumps(rep, indent=2))
        return 0

    # If both passes are already locked, ensure report is built and print paths cleanly.
    p = _paths(review_dir)
    sess = json.loads(p["session"].read_text(encoding="utf-8"))
    if sess["pass1"]["locked"] and sess["pass2"]["locked"]:
        rep = generate_report(root, review_dir, results_dir)
        print("Both blinded passes are locked. Report is ready:")
        print(json.dumps(rep, indent=2))
        return 0

    store = _ReviewStateStore(root, review_dir, results_dir)
    port = _pick_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _make_handler(store))
    print(f"SEEDRA Blinded Quality Review running at {url}")
    print(f"Review directory: {review_dir}")
    print("Progress saves atomically after every case. Press Ctrl+C to pause anytime.")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPaused cleanly. Re-run the same command to resume where you left off.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
