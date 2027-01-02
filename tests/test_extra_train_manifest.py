"""Temporary-fixture verification tests for optional additional training manifests.

Verifies without touching production caches, splits, past checkpoints, results, or test pixels:
  1. Valid extra manifest enters training ONLY and recalculates inverse-sqrt class weights.
  2. Duplicate specimen IDs, conflicting labels, duplicate images, flagged/uncertain rows,
     and non-train partition values are rejected.
  3. Overlaps with existing train, val, test, and quarantined partitions are rejected using
     existing IDs and hash records ONLY (zero existing or test image reads).
  4. Frozen `native_union_v1`-method preprocessing writes strictly into an isolated cache
     and summarizes unique specimens by lot, session, grade, and diagnostic redness (a* > 20).
  5. With no additional manifest, default paths, policy, and `_model_identity` stay unchanged;
     adding or changing an extra training inventory changes run identity and blocks resuming
     an old run.
  6. `python src/train.py --extra-train-manifest <CSV> --dry-run` validates cleanly with zero
     writes and matches the original SEEDRA 224 reference recipe + 6 original 224 references.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from seedra.crop import localization
from seedra.data.augment import AugmentPolicy, read_native_view_and_fg
from seedra.data.extra_train import (
    EXTRA_CACHE_VERSION,
    FROZEN_SOURCE_PROTOCOL,
    attach_extra_index,
    build_extra_train_bundle,
    compute_expanded_training_summary,
    load_extra_train_cache,
    preprocess_extra_train_manifest,
    summarize_extra_train_inventory,
    validate_extra_train_manifest,
)
from seedra.data.split_burst import (
    NATIVE_INDEX_SHA256,
    SPLIT_FINGERPRINT,
    SPLIT_VERSION,
    TARGET_TRAIN,
    TARGET_VAL,
    load_split_burst,
)
from seedra.models.revised_seedra import build_model_config, get_model_spec
from seedra.schema import file_hash, fingerprint
from seedra.segmentation.cohort import comparison_image
from seedra.segmentation.methods import background_region
from seedra.train import main as train_main
from seedra.training.campaign import (
    CAMPAIGN_ID,
    TrainingPolicy,
    _model_identity,
    train_model,
)
from seedra.training.hue_followup import (
    _extract_run_compute,
    build_paired_study_report_and_zip,
    make_extra_train_study_spec,
    verify_reference_slot,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_seed_image(
    path: Path,
    *,
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (235, 235, 235),
    size: tuple[int, int] = (128, 128),
    seed: int = 0,
    compress_level: int = 6,
) -> Path:
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[...] = np.asarray(bg_rgb, dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    ell = ((xx - w / 2.0) / (w * 0.24)) ** 2 + ((yy - h / 2.0) / (h * 0.20)) ** 2 <= 1.0
    noise = rng.integers(-6, 7, size=(h, w, 3))
    fg = np.clip(np.asarray(fg_rgb, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    arr[ell] = fg[ell]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG", compress_level=compress_level)
    return path


def _fake_frozen_preprocess(src_path: Path, _row: dict[str, object]):
    """Fast CPU substitute for SAM inference that reuses exact `localization.make_views`."""
    with Image.open(src_path) as im:
        raw = im.convert("RGB")
        image = raw.copy()
    view = comparison_image(raw)
    w, h = view.size
    yy, xx = np.ogrid[:h, :w]
    mask = ((xx - w / 2.0) / (w * 0.24)) ** 2 + ((yy - h / 2.0) / (h * 0.20)) ** 2 <= 1.0
    bg = background_region(np.asarray(view), mask)
    images, details = localization.make_views(image, mask, mask, bg, "")
    return images, details, "sRGB", "fixture_mask"


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None):
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def _make_valid_fixture(tmp_path: Path) -> tuple[Path, Path]:
    img_dir = tmp_path / "extra_dev_fixture"
    specs = [
        (
            "red_good_01.png",
            "EXT-L1-001",
            "LOT_A",
            "SESS_1",
            "good",
            "",
            "ReviewerA",
            (195, 45, 40),
            1,
        ),
        (
            "red_good_02.png",
            "EXT-L1-002",
            "LOT_A",
            "SESS_1",
            "good",
            "",
            "ReviewerA",
            (188, 42, 38),
            2,
        ),
        (
            "red_bad_01.png",
            "EXT-L1-003",
            "LOT_A",
            "SESS_1",
            "bad",
            "cracked_coat",
            "ReviewerA",
            (190, 48, 42),
            3,
        ),
        (
            "red_good_03.png",
            "EXT-L2-001",
            "LOT_B",
            "SESS_2",
            "good",
            "",
            "ReviewerA",
            (192, 40, 36),
            4,
        ),
        (
            "yellow_bad_01.png",
            "EXT-L3-001",
            "LOT_C",
            "SESS_2",
            "bad",
            "shriveled",
            "V",
            (180, 170, 95),
            5,
        ),
    ]
    csv_rows = []
    for fn, sp_id, lot, sess, qual, reason, rev, rgb, seed in specs:
        _make_seed_image(img_dir / fn, fg_rgb=rgb, seed=seed)
        csv_rows.append(
            {
                "filename": fn,
                "specimen_id": sp_id,
                "packet_id": lot,
                "session_id": sess,
                "quality": qual,
                "visible_defect": reason,
                "reviewer": rev,
                "uncertain": "",
            }
        )
    csv_path = _write_csv(img_dir / "manifest.csv", csv_rows)
    return csv_path, img_dir


@pytest.fixture(scope="module")
def split_bundle():
    return load_split_burst(ROOT)


def test_valid_extra_manifest_enters_train_only_and_recalculates_weights(tmp_path, split_bundle):
    rows, mapping, *_ = split_bundle
    csv_path, img_dir = _make_valid_fixture(tmp_path)

    validated = validate_extra_train_manifest(
        ROOT, csv_path, existing_rows=rows, existing_mapping=mapping
    )
    assert validated["sample_count"] == 5
    assert all(r["partition"] == "train" for r in validated["rows"])
    assert all(
        r["license_status"] == "licensed" and r["crop_type"] == "usta" for r in validated["rows"]
    )
    assert validated["checks"]["test_pixels_accessed"] is False
    assert validated["checks"]["all_rows_partition_train_only"] is True

    # Recalculated inverse-sqrt unit-mean class weights over expanded training pool
    base_train = [r for r in rows if mapping.get(str(r["sample_id"])) == "train"]
    assert len(base_train) == TARGET_TRAIN
    exp = compute_expanded_training_summary(base_train, validated["rows"])
    assert exp["original_train_count"] == TARGET_TRAIN
    assert exp["extra_train_count"] == 5
    assert exp["expanded_train_count"] == TARGET_TRAIN + 5
    # Verify unit mean over expanded training pool
    counts = np.asarray([c["expanded_count"] for c in exp["per_class"]], dtype=np.float64)
    weights = np.asarray(exp["recalculated_joint_class_weights"], dtype=np.float64)
    assert math.isclose(float((counts * weights).sum() / counts.sum()), 1.0, abs_tol=1e-5)
    # Added classes (c2 licensed_usta_good: +3, c3 licensed_usta_bad: +2) decrease relative weight
    assert exp["per_class"][2]["added_count"] == 3
    assert exp["per_class"][3]["added_count"] == 2
    assert exp["per_class"][2]["weight_delta"] < 0.0
    assert exp["per_class"][3]["weight_delta"] < 0.0
    assert exp["optimizer_schedule_impact"]["original_optimizer_steps_per_epoch"] == math.ceil(
        math.ceil(TARGET_TRAIN / 4) / 8
    )
    assert exp["optimizer_schedule_impact"]["expanded_optimizer_steps_per_epoch"] == math.ceil(
        math.ceil((TARGET_TRAIN + 5) / 4) / 8
    )

    # Explicit non-train partition column is strictly rejected
    bad_rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bad_rows.append({**r, "partition": "val"})
    bad_csv = _write_csv(img_dir / "bad_partition.csv", bad_rows)
    with pytest.raises(ValueError, match="enter training only"):
        validate_extra_train_manifest(ROOT, bad_csv, existing_rows=rows, existing_mapping=mapping)


def test_rejects_duplicate_specimen_ids_conflicting_labels_and_flagged_rows(tmp_path, split_bundle):
    rows, mapping, *_ = split_bundle
    img_dir = tmp_path / "dup_fixture"
    _make_seed_image(img_dir / "a.png", fg_rgb=(190, 45, 40), seed=10)
    _make_seed_image(img_dir / "b.png", fg_rgb=(185, 50, 45), seed=11)
    # Exact same pixels as a.png, different PNG compression -> different sha256, SAME pixel_sha256!
    _make_seed_image(img_dir / "a_reencoded.png", fg_rgb=(190, 45, 40), seed=10, compress_level=1)
    assert file_hash(img_dir / "a.png") != file_hash(img_dir / "a_reencoded.png")

    def _row(fn: str, sp: str, qual: str, unc: str = "") -> dict[str, object]:
        return {
            "filename": fn,
            "specimen_id": sp,
            "lot_id": "LOT_1",
            "session_id": "S1",
            "quality": qual,
            "defect_reason": "crack" if qual == "bad" else "",
            "reviewer": "ReviewerA",
            "uncertain": unc,
        }

    # 1. Duplicate specimen_id (same label)
    p1 = _write_csv(
        img_dir / "dup_id.csv", [_row("a.png", "SP-1", "good"), _row("b.png", "sp-1", "good")]
    )
    with pytest.raises(ValueError, match="duplicate_specimen_id"):
        validate_extra_train_manifest(ROOT, p1, existing_rows=rows, existing_mapping=mapping)

    # 2. Conflicting label on same specimen_id
    p2 = _write_csv(
        img_dir / "conflict_id.csv", [_row("a.png", "SP-1", "good"), _row("b.png", "SP-1", "bad")]
    )
    with pytest.raises(ValueError, match="conflicting_label_duplicate_specimen_id"):
        validate_extra_train_manifest(ROOT, p2, existing_rows=rows, existing_mapping=mapping)

    # 3. Conflicting label on exact same raw sha256
    p3 = _write_csv(
        img_dir / "conflict_sha.csv", [_row("a.png", "SP-1", "good"), _row("a.png", "SP-2", "bad")]
    )
    with pytest.raises(ValueError, match="conflicting_label_duplicate_sha256"):
        validate_extra_train_manifest(ROOT, p3, existing_rows=rows, existing_mapping=mapping)

    # 4. Conflicting label on re-encoded identical pixel_sha256
    p4 = _write_csv(
        img_dir / "conflict_pix.csv",
        [_row("a.png", "SP-1", "good"), _row("a_reencoded.png", "SP-2", "bad")],
    )
    with pytest.raises(ValueError, match="conflicting_label_duplicate_pixel_sha256"):
        validate_extra_train_manifest(ROOT, p4, existing_rows=rows, existing_mapping=mapping)

    # 5. Flagged / uncertain case rejected
    p5 = _write_csv(img_dir / "flagged.csv", [_row("a.png", "SP-1", "good", unc="yes")])
    with pytest.raises(ValueError, match="unresolved flagged/uncertain"):
        validate_extra_train_manifest(ROOT, p5, existing_rows=rows, existing_mapping=mapping)


def test_rejects_overlap_with_existing_partitions_without_reading_test_pixels(
    tmp_path, split_bundle, monkeypatch
):
    rows, mapping, *_ = split_bundle
    img_dir = tmp_path / "overlap_fixture"
    photo = _make_seed_image(img_dir / "new.png", fg_rgb=(190, 40, 40), seed=99)
    photo_re = _make_seed_image(
        img_dir / "new_re.png", fg_rgb=(190, 40, 40), seed=99, compress_level=1
    )
    photo_sha = file_hash(photo)

    # Compute pixel_sha256 via a clean temporary validation call
    base_csv = _write_csv(
        img_dir / "base.csv",
        [
            {
                "filename": "new.png",
                "specimen_id": "CLEAN-01",
                "lot_id": "L1",
                "session_id": "S1",
                "quality": "good",
                "defect_reason": "",
                "reviewer": "ReviewerA",
            }
        ],
    )
    clean_val = validate_extra_train_manifest(
        ROOT, base_csv, existing_rows=rows, existing_mapping=mapping
    )
    photo_pix_sha = str(clean_val["rows"][0]["pixel_sha256"])

    # Guard: assert NO existing file under data/raw is EVER opened during overlap checks!
    raw_dir = (ROOT / "data/raw").resolve()
    orig_open = Path.open

    def _guarded_open(self: Path, *args, **kwargs):
        if self.resolve().is_relative_to(raw_dir):
            raise AssertionError(f"forbidden read of existing/test dataset file: {self}")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _guarded_open)

    # Pick one real ID from each existing partition: train, val, test, and quarantined!
    by_part = {}
    for r in rows:
        sid = str(r["sample_id"])
        part = mapping.get(sid, "quarantined")
        by_part.setdefault(part, r)
    assert {"train", "val", "test", "quarantined"} <= set(by_part)

    # 1. Existing sample_id overlap rejected for every partition (train, val, test, quarantined)
    for part in ("train", "val", "test", "quarantined"):
        colliding_id = str(by_part[part]["sample_id"])
        cpath = _write_csv(
            img_dir / f"id_overlap_{part}.csv",
            [
                {
                    "filename": "new.png",
                    "specimen_id": colliding_id,
                    "lot_id": "L1",
                    "session_id": "S1",
                    "quality": "good",
                    "defect_reason": "",
                    "reviewer": "ReviewerA",
                }
            ],
        )
        with pytest.raises(ValueError, match=f"partition={part}"):
            validate_extra_train_manifest(ROOT, cpath, existing_rows=rows, existing_mapping=mapping)

    # 2. Existing test raw sha256 overlap rejected via metadata only (no test file opened!)
    synth_rows_sha = [
        *rows,
        {
            "sample_id": "synthetic_test_sha_id",
            "specimen_id": "",
            "sha256": photo_sha,
            "pixel_sha256": "0" * 64,
        },
    ]
    synth_map = {**mapping, "synthetic_test_sha_id": "test"}
    with pytest.raises(ValueError, match="raw sha256 overlaps existing partition=test"):
        validate_extra_train_manifest(
            ROOT, base_csv, existing_rows=synth_rows_sha, existing_mapping=synth_map
        )

    # 3. Existing test pixel_sha256 overlap rejected even when re-encoded with different raw sha256!
    re_csv = _write_csv(
        img_dir / "re_overlap.csv",
        [
            {
                "filename": "new_re.png",
                "specimen_id": "CLEAN-RE-01",
                "lot_id": "L1",
                "session_id": "S1",
                "quality": "good",
                "defect_reason": "",
                "reviewer": "ReviewerA",
            }
        ],
    )
    assert file_hash(photo_re) != photo_sha
    synth_rows_pix = [
        *rows,
        {
            "sample_id": "synthetic_test_pix_id",
            "specimen_id": "",
            "sha256": "f" * 64,
            "pixel_sha256": photo_pix_sha,
        },
    ]
    synth_map_pix = {**mapping, "synthetic_test_pix_id": "test"}
    with pytest.raises(ValueError, match="pixel_sha256 overlaps existing partition=test"):
        validate_extra_train_manifest(
            ROOT, re_csv, existing_rows=synth_rows_pix, existing_mapping=synth_map_pix
        )


def test_isolated_frozen_cache_and_lot_session_grade_redness_audit(tmp_path, split_bundle):
    rows, mapping, _, _, base_index, *_ = split_bundle
    base_index_fp_before = fingerprint(base_index)
    csv_path, _ = _make_valid_fixture(tmp_path)
    validated = validate_extra_train_manifest(
        ROOT, csv_path, existing_rows=rows, existing_mapping=mapping
    )

    # Refuses writing inside native_union_v1
    with pytest.raises(ValueError, match="separate from native_union_v1"):
        preprocess_extra_train_manifest(
            ROOT,
            validated,
            cache_dir=ROOT / "data/preprocessed/records/native_union_v1",
            dry_run=True,
        )

    cache_dir = tmp_path / "isolated_extra_cache"
    dry_before = preprocess_extra_train_manifest(ROOT, validated, cache_dir=cache_dir, dry_run=True)
    assert dry_before["cache_ready"] is False
    assert dry_before["needs_preprocessing_count"] == 5
    assert not cache_dir.exists()

    extra_cache = preprocess_extra_train_manifest(
        ROOT,
        validated,
        cache_dir=cache_dir,
        dry_run=False,
        preprocess_fn=_fake_frozen_preprocess,
    )
    assert extra_cache["cache_version"] == EXTRA_CACHE_VERSION
    assert extra_cache["source_protocol"] == FROZEN_SOURCE_PROTOCOL
    assert extra_cache["sample_count"] == 5
    assert extra_cache["fallback_count"] == 0

    # Dry-run after build sees all 5 cached & valid without re-running preprocessing
    dry_after = preprocess_extra_train_manifest(ROOT, validated, cache_dir=cache_dir, dry_run=True)
    assert dry_after["cache_ready"] is True
    assert dry_after["cached_valid_count"] == 5
    assert dry_after["needs_preprocessing_count"] == 0

    # Reload verification passes deep SHA-256 check
    reloaded = load_extra_train_cache(ROOT, validated, cache_dir=cache_dir, deep=True)
    assert reloaded["cache_index_sha256"] == extra_cache["cache_index_sha256"]

    # Attach to base_index without mutating base_index; both extra and original IDs load cleanly
    merged_index = attach_extra_index(base_index, extra_cache)
    assert fingerprint(base_index) == base_index_fp_before
    assert "_extra_sources" not in base_index

    ex_row = validated["rows"][0]
    img_ex, fg_ex, rec_ex = read_native_view_and_fg(
        ROOT, FROZEN_SOURCE_PROTOCOL, ex_row, merged_index, "cropped"
    )
    assert img_ex.mode == "RGB" and fg_ex.shape == (img_ex.height, img_ex.width)
    assert rec_ex["partition"] == "train"
    # Verify original native_union_v1 sample also still reads through merged_index unchanged
    orig_tr_row = next(r for r in rows if mapping.get(str(r["sample_id"])) == "train")
    img_orig, fg_orig, _ = read_native_view_and_fg(
        ROOT, FROZEN_SOURCE_PROTOCOL, orig_tr_row, merged_index, "cropped"
    )
    assert img_orig.mode == "RGB" and fg_orig.shape == (img_orig.height, img_orig.width)

    # Lot, session, grade, and diagnostic foreground redness summary (4 red, 1 yellow)
    inv = summarize_extra_train_inventory(validated, extra_cache)
    assert inv["unique_specimens"] == 5
    assert inv["by_grade"] == {"good": 3, "bad": 2}
    assert inv["lot_count"] == 3
    assert inv["single_grade_lot_count"] == 2  # LOT_B (good only) and LOT_C (bad only)
    assert inv["session_count"] == 2
    red = inv["foreground_redness_diagnostic"]
    assert red["diagnostic_only"] is True
    assert red["overall"]["red_a_gt_20"] == 4
    assert red["overall"]["non_red_a_le_20"] == 1
    assert red["by_grade"]["good"]["red_a_gt_20"] == 3
    assert red["by_grade"]["bad"]["red_a_gt_20"] == 1


def test_zero_manifest_identity_invariance_and_changed_inventory_blocks_resume(
    tmp_path, split_bundle
):
    rows, mapping, _, _, index, manifest_sha, split_fp, _ = split_bundle
    spec = get_model_spec("convnext_tiny")
    pol = TrainingPolicy(epochs=2, patience=2, workers=0)
    cfg = build_model_config(
        ROOT,
        spec,
        epochs=2,
        patience=2,
        workers=0,
        device="cpu",
        precision="fp32",
        pretrained=False,
    )
    idx_fp = fingerprint(index)

    # 1. With no additional manifest, _model_identity has zero extra_train key and stays identical
    id_default = _model_identity(ROOT, cfg, spec, pol, manifest_sha, split_fp, idx_fp)
    id_none = _model_identity(
        ROOT, cfg, spec, pol, manifest_sha, split_fp, idx_fp, extra_train=None
    )
    assert id_default == id_none
    assert "extra_train" not in id_default
    assert id_default["split_version"] == SPLIT_VERSION
    assert id_default["split_fingerprint"] == SPLIT_FINGERPRINT
    assert id_default["native_cache"] == NATIVE_INDEX_SHA256
    assert id_default["training_policy"]["class_weights"] is True
    assert id_default["training_policy"]["augment"] == AugmentPolicy().to_dict()

    # Check alignment with original SEEDRA 224 reference metadata on disk
    from seedra.training.campaign import campaign2_reference_bases

    _, c2_results = campaign2_reference_bases(ROOT)
    ref_meta = json.loads((c2_results / "seedra/metadata.json").read_text())
    ref_id = ref_meta["identity"]
    assert ref_id["split_version"] == SPLIT_VERSION
    assert ref_id["split_fingerprint"] == SPLIT_FINGERPRINT
    assert ref_id["native_cache"] == NATIVE_INDEX_SHA256
    assert ref_id["training_policy"] == TrainingPolicy().to_dict()
    assert ref_id["training_policy"]["class_weights"] is True
    assert (
        ref_id["config"]["training"]["class_weights"] is False
    )  # nested default vs resolved policy

    # Build a tiny balanced sub-split (1 per class = 8 train, 4 val) so CPU train_model finishes in seconds
    sub_tr = []
    seen_c: set[int] = set()
    for r in rows:
        sid = str(r["sample_id"])
        if mapping.get(sid) == "train" and int(r["joint"]) not in seen_c:
            sub_tr.append(r)
            seen_c.add(int(r["joint"]))
    sub_va = [r for r in rows if mapping.get(str(r["sample_id"])) == "val"][:4]
    sub_map = {
        **{str(r["sample_id"]): "train" for r in sub_tr},
        **{str(r["sample_id"]): "val" for r in sub_va},
    }
    sub_rows = sub_tr + sub_va

    # Prepare two distinct extra-train bundles (v1: 5 samples, v2: 1 label flipped)
    csv_v1, img_dir = _make_valid_fixture(tmp_path / "v1")
    val_v1 = validate_extra_train_manifest(
        ROOT, csv_v1, existing_rows=rows, existing_mapping=mapping
    )
    cache_v1 = preprocess_extra_train_manifest(
        ROOT,
        val_v1,
        cache_dir=tmp_path / "cache_v1",
        preprocess_fn=_fake_frozen_preprocess,
    )
    bundle_v1 = build_extra_train_bundle(val_v1, cache_v1, sub_tr)

    # Create v2 with one label changed
    with csv_v1.open("r", newline="", encoding="utf-8") as f:
        v2_rows = list(csv.DictReader(f))
    v2_rows[0]["quality"] = "bad"
    v2_rows[0]["visible_defect"] = "spot"
    csv_v2 = _write_csv(img_dir / "manifest_v2.csv", v2_rows)
    val_v2 = validate_extra_train_manifest(
        ROOT, csv_v2, existing_rows=rows, existing_mapping=mapping
    )
    cache_v2 = preprocess_extra_train_manifest(
        ROOT,
        val_v2,
        cache_dir=tmp_path / "cache_v2",
        preprocess_fn=_fake_frozen_preprocess,
    )
    bundle_v2 = build_extra_train_bundle(val_v2, cache_v2, sub_tr)
    assert bundle_v1["identity"] != bundle_v2["identity"]

    # 2. Train 1 epoch WITHOUT extra_train, then verify adding extra_train CANNOT resume it!
    m_old = tmp_path / "models_old"
    r_old = tmp_path / "results_old"
    res_old = train_model(
        ROOT,
        spec,
        policy=pol,
        cfg=cfg,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        stop_after=1,
        max_batches=2,
        models_base=m_old,
        results_base=r_old,
        progress_factory=None,
        campaign_id=CAMPAIGN_ID,
    )
    assert res_old["status"] == "interrupted" and res_old["epoch"] == 1
    with pytest.raises(ValueError, match="incompatible resume"):
        train_model(
            ROOT,
            spec,
            policy=pol,
            cfg=cfg,
            rows=sub_rows,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            allow_weights=False,
            max_batches=2,
            models_base=m_old,
            results_base=r_old,
            progress_factory=None,
            require_resume=True,
            campaign_id=CAMPAIGN_ID,
            extra_train=bundle_v1,
        )

    # 3. Train 1 epoch WITH bundle_v1 -> verify train count expanded, val untouched, resume works
    #    for identical bundle_v1, and CHANGED bundle_v2 is rejected!
    m_ext = tmp_path / "models_ext"
    r_ext = tmp_path / "results_ext"
    res_e1 = train_model(
        ROOT,
        spec,
        policy=pol,
        cfg=cfg,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        stop_after=1,
        max_batches=None,
        models_base=m_ext,
        results_base=r_ext,
        progress_factory=None,
        campaign_id="test_extra_train",
        extra_train=bundle_v1,
    )
    assert res_e1["status"] == "interrupted" and res_e1["epoch"] == 1
    hist1 = json.loads((r_ext / spec.key / "history.json").read_text())
    assert hist1[0]["train"]["samples"] == len(sub_tr) + 5
    assert hist1[0]["val"]["samples"] == len(sub_va)
    assert hist1[0]["train"]["optimizer_steps"] == math.ceil(math.ceil((len(sub_tr) + 5) / 4) / 8)

    with pytest.raises(ValueError, match="incompatible resume"):
        train_model(
            ROOT,
            spec,
            policy=pol,
            cfg=cfg,
            rows=sub_rows,
            mapping=sub_map,
            manifest_sha=manifest_sha,
            split_fp=split_fp,
            index=index,
            allow_weights=False,
            models_base=m_ext,
            results_base=r_ext,
            progress_factory=None,
            require_resume=True,
            campaign_id="test_extra_train",
            extra_train=bundle_v2,
        )

    res_e2 = train_model(
        ROOT,
        spec,
        policy=pol,
        cfg=cfg,
        rows=sub_rows,
        mapping=sub_map,
        manifest_sha=manifest_sha,
        split_fp=split_fp,
        index=index,
        allow_weights=False,
        models_base=m_ext,
        results_base=r_ext,
        progress_factory=None,
        require_resume=True,
        campaign_id="test_extra_train",
        extra_train=bundle_v1,
    )
    assert res_e2["status"] == "completed" and res_e2["epochs_completed"] == 2
    comp = _extract_run_compute(r_ext / spec.key, "convnext_tiny", best_epoch=res_e2["best_epoch"])
    assert comp["steps_per_epoch"] == math.ceil(math.ceil((len(sub_tr) + 5) / 4) / 8)
    assert comp["total_optimizer_steps"] == 2 * comp["steps_per_epoch"]


def test_cli_extra_train_dry_run_and_guards(tmp_path, capsys):
    csv_path, _ = _make_valid_fixture(tmp_path)
    m_dir = tmp_path / "m_out"
    r_dir = tmp_path / "r_out"
    c_dir = tmp_path / "c_out"

    rc = train_main(
        [
            "--root",
            str(ROOT),
            "--extra-train-manifest",
            str(csv_path),
            "--extra-cache-dir",
            str(c_dir),
            "--models-dir",
            str(m_dir),
            "--results-dir",
            str(r_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["mode"] == "extra_train_224_dry_run"
    assert doc["writes"] is False
    assert doc["ready"] is True
    assert doc["split_version"] == SPLIT_VERSION
    assert doc["split_fingerprint"] == SPLIT_FINGERPRINT
    assert doc["native_index_sha256"] == NATIVE_INDEX_SHA256
    assert doc["validation_unchanged_count"] == TARGET_VAL
    assert doc["reused_references_count"] == 6
    assert doc["new_fits_count"] == 6
    assert doc["recipe"]["class_weights_enabled"] is True
    assert doc["recipe"]["fg_hue_lab_deg"] is None
    assert doc["recipe"]["quality_cf_chroma"] is False
    assert doc["expanded_training_summary"]["expanded_train_count"] == TARGET_TRAIN + 5
    assert len(doc["expanded_training_summary"]["recalculated_joint_class_weights"]) == 8
    assert not m_dir.exists() and not r_dir.exists() and not c_dir.exists()

    # CLI mutual-exclusion guards
    rc_bad1 = train_main(["--root", str(ROOT), "--prepare-extra-cache"])
    assert rc_bad1 == 2
    rc_bad2 = train_main(
        [
            "--root",
            str(ROOT),
            "--extra-train-manifest",
            str(csv_path),
            "--quality-study",
            "--dry-run",
        ]
    )
    assert rc_bad2 == 2
    rc_bad3 = train_main(
        [
            "--root",
            str(ROOT),
            "--extra-train-manifest",
            str(csv_path),
            "--model",
            "seedra",
            "--dry-run",
        ]
    )
    assert rc_bad3 == 2
    # Clear captured stderr
    capsys.readouterr()


def test_extra_train_report_and_zip_includes_optimizer_steps_and_weights(tmp_path, split_bundle):
    rows, mapping, groups, dev_waves, _, _, split_fp, _ = split_bundle
    val_ids = {s for s, p in mapping.items() if p == "val"}
    test_ids = {s for s, p in mapping.items() if p == "test"}
    base_train = [r for r in rows if mapping.get(str(r["sample_id"])) == "train"]

    csv_path, _ = _make_valid_fixture(tmp_path)
    validated = validate_extra_train_manifest(
        ROOT, csv_path, existing_rows=rows, existing_mapping=mapping
    )
    extra_cache = preprocess_extra_train_manifest(
        ROOT,
        validated,
        cache_dir=tmp_path / "cache",
        preprocess_fn=_fake_frozen_preprocess,
    )
    bundle = build_extra_train_bundle(validated, extra_cache, base_train)
    study = make_extra_train_study_spec(str(validated["tag"]))

    # Reuse the 6 immutable original 224 references strictly READ-ONLY to verify report + ZIP
    evals_by_tag = {}
    prov_by_tag = {}
    for sd in (42, 43, 44):
        for arm in ("seedra", "convnext_tiny"):
            rinfo = verify_reference_slot(
                ROOT, arm, sd, expected_val_ids=val_ids, verify_ckpt_hash=False
            )
            assert rinfo["ok"]
            vm = json.loads((Path(rinfo["results_dir_abs"]) / "val_metrics.json").read_text())
            evals_by_tag[(study.arm_tag_ref(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_ref(arm), sd)] = rinfo
            evals_by_tag[(study.arm_tag_study(arm), sd)] = vm
            prov_by_tag[(study.arm_tag_study(arm), sd)] = rinfo

    out_dir = tmp_path / "report_out"
    out_zip = tmp_path / "extra_review.zip"
    pkg = build_paired_study_report_and_zip(
        ROOT,
        study,
        evals_by_tag=evals_by_tag,
        prov_by_tag=prov_by_tag,
        preflight_info={"split_fingerprint": split_fp},
        groups=groups,
        dev_waves=dev_waves,
        test_ids=test_ids,
        s_results_root=out_dir,
        out_zip=out_zip,
        extra_train_report={
            "identity": bundle["identity"],
            "expanded_summary": bundle["expanded_summary"],
            "inventory_summary": bundle["inventory_summary"],
        },
    )
    assert out_zip.is_file() and pkg["file_count"] > 0
    report_md = (out_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "Per-Seed Changes vs Original 224 Reference" in report_md
    assert "Expanded Training Pool, Recalculated Class Weights & Diagnostic Redness" in report_md
    assert "Total Opt Steps (Orig → New)" in report_md
    summary_doc = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert (
        summary_doc["extra_train_report"]["expanded_summary"]["expanded_train_count"]
        == TARGET_TRAIN + 5
    )
    for r in summary_doc["runs"]:
        assert r["steps_per_epoch"] == 111
        assert r["total_optimizer_steps"] == r["epochs_completed"] * 111
