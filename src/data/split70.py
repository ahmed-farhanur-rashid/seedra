"""Derived 70/15/15 split (classification_v3_70_15_15) anchored to classification_v2 and native_union_v1.

Never accesses test images, test labels, or outputs/confirmatory/.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from pillow_heif import register_heif_opener

from seedra.config import Config, load
from seedra.data import classification as parent_cls
from seedra.data import holdout
from seedra.data.manifest import bundle, manifest_dir, write_csv
from seedra.data.offline import load_index
from seedra.data.splits import PARTS, read_split, split_dir, validate
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary

register_heif_opener()

SPLIT_VERSION = "classification_v3_70_15_15"
PARENT_VERSION = parent_cls.VERSION  # "classification_v2"
PARENT_FINGERPRINT = (
    parent_cls.IDENTITY
)  # 23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7
HOLDOUT_SHA256 = (
    parent_cls.HOLDOUT
)  # 91f2252fe1503a820ea0805625cd6f0e27b098dd614f0c159896dc276f7fbb90
NATIVE_INDEX_SHA256 = "acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743"
ALLOCATOR_SEED = 20261215

TARGET_TRAIN = 3535
TARGET_VAL = 757
TARGET_TEST = 758
TARGET_ELIGIBLE = 5050
TARGET_QUARANTINED = 140
TARGET_ADD_VAL = 252
EXPECTED_NEAR_PAIRS = 648
EXPECTED_ANNOTATED = 264

EARLY_MONTHS = frozenset({"2026-01", "2026-04"})
LATE_MONTHS = frozenset({"2026-09", "2026-10"})


def read_exif_wave(path: Path) -> str:
    """Read capture wave from verified EXIF DateTimeOriginal (dev images only)."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            dt = exif.get_ifd(0x8769).get(36867)
    except (OSError, ValueError, KeyError, AttributeError):
        return "unknown"
    if not dt:
        return "unknown"
    month = str(dt)[:7].replace(":", "-")
    if month in EARLY_MONTHS:
        return "early"
    if month in LATE_MONTHS:
        return "late"
    return f"other_{month}"


def _audit_dev_waves_from_rows(
    root: Path,
    rows: list[dict[str, object]],
    mapping: dict[str, str],
    *,
    raw_dir: str = "data/raw",
) -> dict[str, str]:
    """Read capture wave strictly for dev (train + val) photos; NEVER touches test."""
    raw_base = confined(root, raw_dir)
    waves: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: str(r["sample_id"])):
        sid = str(row["sample_id"])
        part = mapping.get(sid)
        if part not in ("train", "val"):
            continue
        img_path = confined(raw_base, str(row["relative_path"]))
        waves[sid] = read_exif_wave(img_path)
    return waves


def _constrained_cell_quotas(
    dev_counts: Counter[tuple[int, str]],
    cur_val_counts: Counter[tuple[int, str]],
    avail_pool_counts: Counter[tuple[int, str]],
    *,
    target_val_total: int = TARGET_VAL,
) -> Counter[tuple[int, str]]:
    """Globally optimal integer incremental quotas summing to (target_val_total - sum(cur_val)).

    Minimizes sum_k ((cur_k + add_k - ideal_k)^2 / max(ideal_k, 1e-9)) subject to:
      0 <= add_k <= avail_pool_counts[k], sum_k add_k == needed.
    Because each marginal increment delta_k(a) = (2*(cur_k + a - ideal_k) + 1) / ideal_k is
    strictly increasing in a, greedy marginal minimization attains the exact global optimum.
    """
    total_dev = sum(dev_counts.values())
    cur_total = sum(cur_val_counts.values())
    needed = target_val_total - cur_total
    if needed < 0:
        raise ValueError(f"current val ({cur_total}) already exceeds target ({target_val_total})")
    if sum(avail_pool_counts.values()) < needed:
        raise ValueError(
            f"insufficient eligible training pool ({sum(avail_pool_counts.values())}) "
            f"to add {needed} images"
        )

    ideal = {k: dev_counts[k] * target_val_total / float(total_dev) for k in dev_counts}
    add: Counter[tuple[int, str]] = Counter({k: 0 for k in dev_counts})

    for _ in range(needed):
        candidates = [k for k in sorted(dev_counts) if add[k] < avail_pool_counts[k]]
        if not candidates:
            raise ValueError("constrained cell quota allocation exhausted available pool")

        def _marginal(k: tuple[int, str]) -> tuple[float, float, int, str]:
            id_k = max(ideal[k], 1e-9)
            cur = cur_val_counts[k] + add[k]
            step_cost = (2.0 * (cur - ideal[k]) + 1.0) / id_k
            # Deterministic stable tie-break: lower cost, larger unmet fractional deficit, class, wave.
            return (round(step_cost, 12), -(ideal[k] - cur), k[0], k[1])

        best_k = min(candidates, key=_marginal)
        add[best_k] += 1

    if sum(add.values()) != needed:
        raise ValueError(f"quota sum mismatch: {sum(add.values())} != {needed}")
    return add


def _select_whole_groups(
    pool_ids: list[str],
    cells: dict[str, tuple[int, str]],
    groups: dict[str, str],
    target_add: Counter[tuple[int, str]],
    *,
    seed: int = ALLOCATOR_SEED,
    domain: str = "val_add_70_15_15",
) -> set[str]:
    """Deterministic whole-group selector matching target_add without splitting any group.

    1. Ranks multi-member groups (including cross-class / cross-wave groups) deterministically by
       (-size, SHA-256(version, seed, domain, group_id)) and includes groups that improve the
       proportional multi-member mix without exceeding any cell quota.
    2. Fills remaining cell quotas exactly using singletons in deterministic SHA-256 order.
    """
    units: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(pool_ids):
        units[groups[sid]].append(sid)

    def _rank(gid: str) -> str:
        return fingerprint([SPLIT_VERSION, int(seed), domain, gid])

    multi = sorted(
        (g for g in units if len(units[g]) > 1),
        key=lambda g: (-len(units[g]), _rank(g)),
    )
    single = sorted((g for g in units if len(units[g]) == 1), key=_rank)

    pool_totals = Counter(cells[i] for i in pool_ids)
    repeated_totals = Counter(cells[i] for g in multi for i in units[g])
    single_avail = Counter(cells[units[g][0]] for g in single)

    selected: set[str] = set()
    counts: Counter[tuple[int, str]] = Counter()

    for g in multi:
        delta = Counter(cells[i] for i in units[g])
        if any(counts[k] + d > target_add[k] for k, d in delta.items()):
            continue
        # Ensure taking this multi-member group still leaves exact singleton capacity for every cell.
        # (Since taking a multi-member group only reduces remaining demand, singleton feasibility is
        # preserved or improved whenever counts[k] + d <= target_add[k].)
        change = sum(
            (
                2 * (counts[k] * pool_totals[k] - target_add[k] * repeated_totals[k]) * d
                + d * d * pool_totals[k]
            )
            for k, d in delta.items()
        )
        if change < 0:
            selected.update(units[g])
            counts.update(delta)

    # Verify remaining deficit can be filled cleanly by singletons.
    for k, want in target_add.items():
        rem = want - counts[k]
        if rem > single_avail[k]:
            raise ValueError(
                f"infeasible exact whole-group quota for cell {k}: "
                f"remaining={rem}, available_singletons={single_avail[k]}"
            )

    for g in single:
        sid = units[g][0]
        cell = cells[sid]
        if counts[cell] < target_add[cell]:
            selected.add(sid)
            counts[cell] += 1

    if counts != target_add:
        raise ValueError(
            f"whole-group selection did not hit exact target quotas: {dict(counts)} != {dict(target_add)}"
        )
    return selected


def _wave_class_summary(
    rows_by_id: dict[str, dict[str, object]],
    mapping: dict[str, str],
    dev_waves: dict[str, str],
    groups: dict[str, str],
) -> dict[str, object]:
    """Compute development wave, class, joint class x wave, and distinct group counts (no test labels!)."""
    by_class: dict[str, list[int]] = {}
    distinct_groups: dict[str, int] = {}
    groups_per_class: dict[str, list[int]] = {}

    for part in PARTS:
        ids = [sid for sid, p in mapping.items() if p == part]
        distinct_groups[part] = len({groups[sid] for sid in ids})
        if part in ("train", "val"):
            by_class[part] = [
                sum(1 for sid in ids if int(rows_by_id[sid]["joint"]) == c) for c in range(8)
            ]
            groups_per_class[part] = [
                len({groups[sid] for sid in ids if int(rows_by_id[sid]["joint"]) == c})
                for c in range(8)
            ]
        else:
            # Never inspect test labels or images; record only total count & distinct group count.
            by_class[part] = []
            groups_per_class[part] = []

    wave_totals: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    wave_by_joint: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}}
    for part in ("train", "val"):
        w_cnt: Counter[str] = Counter()
        w_cls: dict[str, list[int]] = {}
        for sid, p in mapping.items():
            if p != part:
                continue
            w = dev_waves[sid]
            c = int(rows_by_id[sid]["joint"])
            w_cnt[w] += 1
            w_cls.setdefault(w, [0] * 8)[c] += 1
        wave_totals[part] = dict(sorted(w_cnt.items()))
        wave_by_joint[part] = {w: w_cls[w] for w in sorted(w_cls)}

    return {
        "samples": {p: sum(1 for v in mapping.values() if v == p) for p in PARTS},
        "distinct_groups": distinct_groups,
        "dev_counts_by_class": {"train": by_class["train"], "val": by_class["val"]},
        "dev_groups_per_class": {
            "train": groups_per_class["train"],
            "val": groups_per_class["val"],
        },
        "dev_wave_totals": wave_totals,
        "dev_wave_by_joint_class": wave_by_joint,
        "test_inspected": False,
    }


def generate_split70(root: Path, *, cfg: Config | None = None) -> dict[str, object]:
    """Deterministically derive classification_v3_70_15_15 from verified classification_v2."""
    from seedra.crop import study
    from seedra.crop.evidence import historical

    root = Path(root).resolve()
    parent_cfg = cfg if cfg is not None else load(root)
    if parent_cfg.data.split_version != PARENT_VERSION:
        dump = parent_cfg.model_dump()
        dump["data"]["split_version"] = PARENT_VERSION
        parent_cfg = Config.model_validate(dump)

    # 1. Verify parent classification_v2 via canonical loader.
    rows, parent_mapping, manifest_sha, parent_fp = read_split(root, parent_cfg)
    holdout.verify(
        parent_fp == PARENT_FINGERPRINT,
        f"parent split fingerprint {parent_fp} != {PARENT_FINGERPRINT}",
    )
    parent_doc = json.loads((split_dir(root, parent_cfg) / "split.json").read_text())
    groups: dict[str, str] = dict(parent_doc["groups"])
    holdout.verify(
        set(groups) == set(parent_mapping) and parent_doc.get("holdout_sha256") == HOLDOUT_SHA256,
        "parent groups or holdout digest mismatch",
    )

    # 2. Verify native_union_v1 via parent protocol & loader, check exact index SHA-256.
    index = load_index(root, parent_cfg)
    index_sha = fingerprint(index)
    holdout.verify(
        index_sha == NATIVE_INDEX_SHA256,
        f"native_union_v1 index SHA-256 {index_sha} != {NATIVE_INDEX_SHA256}",
    )
    index_records = index["records"]

    # 3. Verify eligible (5,050) vs quarantined (140) counts from manifest.
    rows_by_id = {str(r["sample_id"]): r for r in rows}
    eligible_ids = {str(r["sample_id"]) for r in rows if r["eligible"]}
    quarantined_ids = {str(r["sample_id"]) for r in rows if not r["eligible"]}
    holdout.verify(
        len(eligible_ids) == TARGET_ELIGIBLE and len(quarantined_ids) == TARGET_QUARANTINED,
        f"manifest counts mismatch: eligible={len(eligible_ids)}, quarantined={len(quarantined_ids)}",
    )
    holdout.verify(
        set(parent_mapping) == eligible_ids and not (quarantined_ids & set(parent_mapping)),
        "parent mapping eligible/quarantined mismatch",
    )
    holdout.verify(
        eligible_ids.issubset(set(index_records)),
        "native_union_v1 index does not cover all eligible sample IDs",
    )

    # 4. Identify the 264 annotated specimens and protect all annotated training groups.
    _, hist_idx, _ = historical(root)
    folder, boxes, _, _ = study.load(root)
    sealed = json.loads((folder / "sealed.json").read_text())
    holdout.verify(
        sealed["cohort"] == fingerprint(boxes)
        and set(sealed["references"]) == {c["id"] for c in boxes["cases"]},
        "crop box study references mismatch",
    )
    annotated = {c["id"] for c in hist_idx["cases"]} | set(sealed["references"])
    holdout.verify(len(annotated) == EXPECTED_ANNOTATED, f"annotated count {len(annotated)} != 264")
    parent_test_ids = {sid for sid, p in parent_mapping.items() if p == "test"}
    parent_val_ids = {sid for sid, p in parent_mapping.items() if p == "val"}
    parent_train_ids = {sid for sid, p in parent_mapping.items() if p == "train"}
    holdout.verify(
        len(parent_train_ids) == 3787
        and len(parent_val_ids) == 505
        and len(parent_test_ids) == TARGET_TEST,
        "unexpected parent 75/10/15 counts",
    )
    holdout.verify(
        not (annotated & parent_test_ids),
        "annotated specimen found in test partition",
    )
    protected_train_groups = {groups[sid] for sid in annotated if sid in parent_train_ids}

    # 5. Audit EXIF capture waves strictly on dev (train + val); NEVER touch test!
    dev_waves = _audit_dev_waves_from_rows(root, rows, parent_mapping, raw_dir=parent_cfg.data.raw)
    holdout.verify(
        set(dev_waves) == (parent_train_ids | parent_val_ids)
        and not (set(dev_waves) & parent_test_ids),
        "dev wave audit scope violation",
    )

    # 6. Compute constrained proportional joint_class x wave quotas and select 252 as whole groups.
    dev_cells = {
        sid: (int(rows_by_id[sid]["joint"]), dev_waves[sid])
        for sid in (parent_train_ids | parent_val_ids)
    }
    eligible_pool = sorted(
        sid for sid in parent_train_ids if groups[sid] not in protected_train_groups
    )
    dev_cell_counts = Counter(dev_cells.values())
    cur_val_cell_counts = Counter(dev_cells[sid] for sid in parent_val_ids)
    pool_cell_counts = Counter(dev_cells[sid] for sid in eligible_pool)

    add_quotas = _constrained_cell_quotas(
        dev_cell_counts,
        cur_val_cell_counts,
        pool_cell_counts,
        target_val_total=TARGET_VAL,
    )
    moved_ids = _select_whole_groups(
        eligible_pool,
        dev_cells,
        groups,
        add_quotas,
        seed=ALLOCATOR_SEED,
        domain="val_add_70_15_15",
    )
    holdout.verify(
        len(moved_ids) == TARGET_ADD_VAL, f"moved count {len(moved_ids)} != {TARGET_ADD_VAL}"
    )
    holdout.verify(moved_ids < parent_train_ids, "moved IDs must come strictly from parent train")
    holdout.verify(
        not ({groups[sid] for sid in moved_ids} & protected_train_groups),
        "annotated training group was moved out of training",
    )

    new_val_ids = parent_val_ids | moved_ids
    new_train_ids = parent_train_ids - moved_ids
    new_test_ids = set(parent_test_ids)
    new_mapping = {
        sid: ("test" if sid in new_test_ids else "val" if sid in new_val_ids else "train")
        for sid in sorted(eligible_ids)
    }

    # 7. Exhaustive integrity verification.
    holdout.verify(
        len(new_train_ids) == TARGET_TRAIN
        and len(new_val_ids) == TARGET_VAL
        and len(new_test_ids) == TARGET_TEST,
        f"target counts missed: {len(new_train_ids)}/{len(new_val_ids)}/{len(new_test_ids)}",
    )
    holdout.verify(
        not (new_train_ids & new_val_ids)
        and not (new_train_ids & new_test_ids)
        and not (new_val_ids & new_test_ids)
        and (new_train_ids | new_val_ids | new_test_ids) == eligible_ids,
        "partition disjointness or exact union violation",
    )
    holdout.verify(not (quarantined_ids & set(new_mapping)), "quarantined record leaked into split")
    holdout.verify(
        new_test_ids == parent_test_ids and fingerprint(sorted(new_test_ids)) == HOLDOUT_SHA256,
        "test membership changed",
    )
    holdout.verify(
        {groups[sid] for sid in new_test_ids} == {groups[sid] for sid in parent_test_ids},
        "test similarity groups changed",
    )
    holdout.verify(parent_val_ids < new_val_ids, "original 505 val photos were not preserved")

    # Standard schema validation + component integrity + 648 near-duplicate pairs.
    counts = validate(rows, new_mapping)
    group_parts: dict[str, set[str]] = defaultdict(set)
    for sid, p in new_mapping.items():
        group_parts[groups[sid]].add(p)
    holdout.verify(
        all(len(parts) == 1 for parts in group_parts.values()),
        "split cut a similarity group across partitions",
    )
    pairs_path = manifest_dir(root, parent_cfg) / "near_pairs.csv"
    near_pairs = [
        (p["first"], p["second"])
        for p in holdout.table(pairs_path)
        if p["first"] in eligible_ids and p["second"] in eligible_ids
    ]
    holdout.verify(
        len(near_pairs) == EXPECTED_NEAR_PAIRS
        and all(groups[a] == groups[b] and new_mapping[a] == new_mapping[b] for a, b in near_pairs),
        "eligible near-duplicate pairs violated",
    )
    ann_parts = Counter(new_mapping[sid] for sid in annotated)
    holdout.verify(
        ann_parts.get("test", 0) == 0 and sum(ann_parts.values()) == EXPECTED_ANNOTATED,
        f"annotated specimens outside dev: {dict(ann_parts)}",
    )
    # Verify moved IDs cannot route into training under new mapping.
    holdout.verify(
        all(new_mapping[sid] == "val" for sid in moved_ids) and not (moved_ids & new_train_ids),
        "moved ID routing guard failed",
    )

    summary = _wave_class_summary(rows_by_id, new_mapping, dev_waves, groups)
    moved_groups = {groups[sid] for sid in moved_ids}
    moved_multi = sum(1 for g in moved_groups if sum(1 for i in moved_ids if groups[i] == g) > 1)

    result: dict[str, object] = {
        "schema": 1,
        "version": SPLIT_VERSION,
        "algorithm": 4,
        "parent_version": PARENT_VERSION,
        "parent_fingerprint": PARENT_FINGERPRINT,
        "manifest": manifest_sha,
        "partition_sha256": holdout.PARTITION,
        "native_index_version": parent_cfg.data.cache_version,
        "native_index_sha256": index_sha,
        "holdout_sha256": HOLDOUT_SHA256,
        "allocator_seed": ALLOCATOR_SEED,
        "protocol": {
            "kind": "derived_70_15_15",
            "parent": PARENT_VERSION,
            "seed": ALLOCATOR_SEED,
            "train": TARGET_TRAIN,
            "val": TARGET_VAL,
            "test": TARGET_TEST,
            "preserve_parent_val": True,
            "preserve_parent_test": True,
            "keep_annotated_train_groups_in_train": True,
            "ignore_predictions": True,
        },
        "labels": vocabulary(),
        "counts": counts,
        "mapping": new_mapping,
        "groups": groups,
        "moved_train_to_val_ids": sorted(moved_ids),
        "dev_waves": dict(sorted(dev_waves.items())),
        "audit": {
            **summary,
            "quarantined_excluded": len(quarantined_ids),
            "eligible_total": len(eligible_ids),
            "near_pairs_sha256": file_hash(pairs_path),
            "eligible_near_pairs": len(near_pairs),
            "cross_partition_groups": 0,
            "annotated_total": len(annotated),
            "annotated_partitions": dict(sorted(ann_parts.items())),
            "moved_count": len(moved_ids),
            "moved_groups": len(moved_groups),
            "moved_multi_member_groups": moved_multi,
            "moved_cell_quotas": {
                f"c{c}_{w}": int(v) for (c, w), v in sorted(add_quotas.items()) if v > 0
            },
        },
    }
    result["fingerprint"] = fingerprint(result)
    return result


def split70_dir(root: Path) -> Path:
    return confined(Path(root).resolve(), f"data/splits/{SPLIT_VERSION}")


def publish_split70(root: Path, *, dry: bool = False) -> dict[str, object]:
    """Publish data/splits/classification_v3_70_15_15/ atomically (idempotent if already present)."""
    root = Path(root).resolve()
    result = generate_split70(root)
    folder = split70_dir(root)
    table = [
        {"sample_id": sid, "partition": part, "group": result["groups"][sid]}
        for sid, part in result["mapping"].items()
    ]
    existing = folder.is_dir() and (folder / "split.json").is_file()
    if existing:
        saved = json.loads((folder / "split.json").read_text())
        holdout.verify(
            saved.get("fingerprint") == result["fingerprint"]
            and saved == json.loads(canonical(result))
            and holdout.table(folder / "split.csv") == table,
            "existing classification_v3_70_15_15 differs from deterministic derivation",
        )
    elif not dry:
        with bundle(folder) as stage:
            (stage / "split.json").write_text(canonical(result))
            write_csv(stage / "split.csv", table)
            (stage / "split.sha256.json").write_text(
                canonical(
                    {
                        "version": SPLIT_VERSION,
                        "fingerprint": result["fingerprint"],
                        "parent_fingerprint": PARENT_FINGERPRINT,
                        "holdout_sha256": HOLDOUT_SHA256,
                        "native_index_sha256": NATIVE_INDEX_SHA256,
                        "split_json_sha256": file_hash(stage / "split.json"),
                        "split_csv_sha256": file_hash(stage / "split.csv"),
                    }
                )
            )
    return {
        "destination": str(folder),
        "published": folder.is_dir(),
        "wrote": (not existing) and (not dry),
        "version": SPLIT_VERSION,
        "fingerprint": result["fingerprint"],
        "parent_fingerprint": result["parent_fingerprint"],
        "holdout_sha256": result["holdout_sha256"],
        "native_index_sha256": result["native_index_sha256"],
        "audit": result["audit"],
    }


def load_split70(
    root: Path,
    *,
    cfg: Config | None = None,
    auto_publish: bool = False,
) -> tuple[
    list[dict[str, object]],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, object],
    str,
    str,
    dict[str, object],
]:
    """Load and verify classification_v3_70_15_15 + verified native_union_v1 index bound by ID.

    Returns:
        (rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, audit)
    """
    root = Path(root).resolve()
    parent_cfg = cfg if cfg is not None else load(root)
    if parent_cfg.data.split_version != PARENT_VERSION:
        dump = parent_cfg.model_dump()
        dump["data"]["split_version"] = PARENT_VERSION
        parent_cfg = Config.model_validate(dump)

    folder = split70_dir(root)
    if not (folder / "split.json").is_file():
        if auto_publish:
            publish_split70(root, dry=False)
        else:
            raise FileNotFoundError(
                f"derived split {SPLIT_VERSION} not found at {folder}; call publish_split70(root)"
            )

    # Always validate parent split and parent native_union_v1 index first!
    rows, parent_mapping, manifest_sha, parent_fp = read_split(root, parent_cfg)
    holdout.verify(parent_fp == PARENT_FINGERPRINT, "parent classification_v2 fingerprint mismatch")
    index = load_index(root, parent_cfg)
    index_sha = fingerprint(index)
    holdout.verify(index_sha == NATIVE_INDEX_SHA256, "native_union_v1 index SHA-256 mismatch")

    raw = json.loads((folder / "split.json").read_text())
    expected_fp = raw.pop("fingerprint")
    holdout.verify(fingerprint(raw) == expected_fp, "classification_v3_70_15_15 digest mismatch")
    holdout.verify(
        raw.get("version") == SPLIT_VERSION
        and raw.get("parent_fingerprint") == PARENT_FINGERPRINT
        and raw.get("manifest") == manifest_sha
        and raw.get("native_index_sha256") == NATIVE_INDEX_SHA256
        and raw.get("holdout_sha256") == HOLDOUT_SHA256,
        "classification_v3_70_15_15 provenance mismatch",
    )

    mapping: dict[str, str] = raw["mapping"]
    groups: dict[str, str] = raw["groups"]
    dev_waves: dict[str, str] = raw["dev_waves"]
    moved = set(raw["moved_train_to_val_ids"])

    # Verify exact totals, test preservation, group non-overlap, and moved-ID isolation from train.
    counts = Counter(mapping.values())
    holdout.verify(
        counts["train"] == TARGET_TRAIN
        and counts["val"] == TARGET_VAL
        and counts["test"] == TARGET_TEST,
        f"unexpected 70/15/15 counts: {dict(counts)}",
    )
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    parent_test_ids = sorted(sid for sid, p in parent_mapping.items() if p == "test")
    holdout.verify(
        test_ids == parent_test_ids and fingerprint(test_ids) == HOLDOUT_SHA256,
        "test IDs altered in derived split",
    )
    holdout.verify(
        len(moved) == TARGET_ADD_VAL
        and all(parent_mapping[sid] == "train" and mapping[sid] == "val" for sid in moved),
        "moved train->val routing integrity check failed",
    )
    holdout.verify(
        all(sid in index["records"] for sid in mapping),
        "derived split contains ID missing from verified native_union_v1 index",
    )
    # Never allow parent mapping partition to leak into dev iteration.
    validate(rows, mapping)
    return rows, mapping, groups, dev_waves, index, manifest_sha, expected_fp, raw["audit"]


def format_split_audit_report(info: dict[str, object]) -> str:
    """Human-readable summary of counts by class, wave, joint class x wave, and distinct groups."""
    audit = info["audit"]
    lines = [
        f"Split: {info['version']} (fingerprint={info['fingerprint']})",
        f"Parent: {PARENT_VERSION} (fingerprint={info['parent_fingerprint']})",
        f"Holdout SHA-256: {info['holdout_sha256']} (test untouched)",
        f"Native index SHA-256: {info['native_index_sha256']}",
        (
            f"Totals: train={audit['samples']['train']} val={audit['samples']['val']} "
            f"test={audit['samples']['test']} eligible={audit['eligible_total']} "
            f"quarantined_excluded={audit['quarantined_excluded']}"
        ),
        (
            f"Distinct groups: train={audit['distinct_groups']['train']} "
            f"val={audit['distinct_groups']['val']} test={audit['distinct_groups']['test']} "
            f"(cross_partition={audit['cross_partition_groups']}, near_pairs={audit['eligible_near_pairs']})"
        ),
        f"Annotated specimens (264): {audit['annotated_partitions']}",
        (
            f"Moved train->val: {audit['moved_count']} images across {audit['moved_groups']} groups "
            f"({audit['moved_multi_member_groups']} multi-member)"
        ),
        (
            f"Dev counts by joint class (0..7): train={audit['dev_counts_by_class']['train']} "
            f"val={audit['dev_counts_by_class']['val']}"
        ),
        (
            f"Dev distinct groups by class:     train={audit['dev_groups_per_class']['train']} "
            f"val={audit['dev_groups_per_class']['val']}"
        ),
        (
            f"Dev wave totals: train={audit['dev_wave_totals']['train']} "
            f"val={audit['dev_wave_totals']['val']}"
        ),
        f"Dev joint class x wave (train): {audit['dev_wave_by_joint_class']['train']}",
        f"Dev joint class x wave (val):   {audit['dev_wave_by_joint_class']['val']}",
    ]
    return "\n".join(lines)


__all__ = [
    "ALLOCATOR_SEED",
    "EARLY_MONTHS",
    "EXPECTED_ANNOTATED",
    "EXPECTED_NEAR_PAIRS",
    "HOLDOUT_SHA256",
    "LATE_MONTHS",
    "NATIVE_INDEX_SHA256",
    "PARENT_FINGERPRINT",
    "PARENT_VERSION",
    "SPLIT_VERSION",
    "TARGET_ADD_VAL",
    "TARGET_ELIGIBLE",
    "TARGET_QUARANTINED",
    "TARGET_TEST",
    "TARGET_TRAIN",
    "TARGET_VAL",
    "format_split_audit_report",
    "generate_split70",
    "load_split70",
    "publish_split70",
    "read_exif_wave",
    "split70_dir",
]
