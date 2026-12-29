"""Burst-grouped, leakage-controlled split (classification_v4_burst_grouped) bound to native_union_v1.

Eliminates within-burst consecutive-shutter-frame leakage (gap <= 1 on IMG_<n> within class and
EXIF calendar day) and same-class same-day near-duplicate leakage (distance <= 4 from
primary_v1/near_pairs.csv), while preserving historical classification_v2, classification_v3_70_15_15,
and outputs/confirmatory/ completely untouched.

Never reads test images for model evaluation, never touches test labels outside split construction,
and never accesses outputs/confirmatory/.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

from seedra.config import Config, load
from seedra.data import classification as parent_cls
from seedra.data import holdout
from seedra.data.manifest import bundle, manifest_dir, write_csv
from seedra.data.offline import load_index
from seedra.data.splits import PARTS, read_split, validate
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary

register_heif_opener()

SPLIT_VERSION = "classification_v4_burst_grouped"
PARENT_VERSION = parent_cls.VERSION  # "classification_v2"
PARENT_FINGERPRINT = (
    parent_cls.IDENTITY
)  # 23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7
NATIVE_INDEX_SHA256 = "acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743"
HOLDOUT_SHA256 = "050613630dbd0b1e5070fb883641a03e1f0b52d6280c8f6f4b1dbeb3ce7b12ba"
SPLIT_FINGERPRINT = "11bfdbacfafa6be5f70d9dde268c3a0d7d6b794f452377cb341208a6f57a6891"
ALLOCATOR_SEED = 20261229

MAX_FRAME_GAP = 1
SAME_DAY_NEAR_DUP_DISTANCE = 4
SA_RESTARTS = 32
SA_STEPS = 10000

TARGET_ELIGIBLE = 5050
TARGET_QUARANTINED = 140
TARGET_GROUPS = 76
TARGET_TRAIN = 3958
TARGET_VAL = 546
TARGET_TEST = 546
EXPECTED_NEAR_PAIRS = 648
EXPECTED_ANNOTATED = 264

EARLY_MONTHS = frozenset({"2026-01", "2026-04"})
LATE_MONTHS = frozenset({"2026-09", "2026-10"})
_IMG_RE = re.compile(r"IMG_(\d+)", re.IGNORECASE)


def _read_exif_day_and_wave(path: Path) -> tuple[str, str]:
    """Read EXIF DateTimeOriginal calendar day ('YYYY-MM-DD') and capture wave."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            dt = exif.get_ifd(0x8769).get(36867)
    except (OSError, ValueError, KeyError, AttributeError):
        return "unknown", "unknown"
    if not dt:
        return "unknown", "unknown"
    text = str(dt)
    day = text[:10].replace(":", "-")
    month = day[:7]
    if month in EARLY_MONTHS:
        wave = "early"
    elif month in LATE_MONTHS:
        wave = "late"
    else:
        wave = f"other_{month}"
    return day, wave


def _parse_frame_num(relative_path: str) -> int | None:
    match = _IMG_RE.search(Path(relative_path).stem)
    return int(match.group(1)) if match else None


def _build_burst_supergroups(
    rows: list[dict[str, object]],
    days: dict[str, str],
    frames: dict[str, int | None],
    near_pairs: list[tuple[str, str, int]],
) -> tuple[dict[str, str], list[list[dict[str, object]]]]:
    """Construct indivisible, class-pure capture-burst super-groups.

    Unions:
      1. Exact duplicates (sha256, pixel_sha256) and full-frame dHash distance == 0.
      2. Consecutive shutter bursts (|IMG_a - IMG_b| <= MAX_FRAME_GAP) within (joint_class, day).
      3. Same-class, same-day near-duplicate pairs (distance <= SAME_DAY_NEAR_DUP_DISTANCE).
    """
    eligible = sorted((r for r in rows if r["eligible"]), key=lambda r: str(r["sample_id"]))
    by_sid = {str(r["sample_id"]): r for r in eligible}
    parent = {sid: sid for sid in by_sid}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 1. Exact file/pixel hash duplicates.
    seen: dict[tuple[str, str], str] = {}
    for r in eligible:
        sid = str(r["sample_id"])
        for key in ("sha256", "pixel_sha256"):
            val = r.get(key)
            if val:
                other = seen.setdefault((key, str(val)), sid)
                union(sid, other)

    # 2. Consecutive IMG_<n> shutter bursts within (joint_class, exif_day).
    by_cd: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for r in eligible:
        sid = str(r["sample_id"])
        by_cd[(int(r["joint"]), days[sid])].append(r)
    for (_, _), group_rows in sorted(by_cd.items()):
        indexed = sorted(
            (r for r in group_rows if frames[str(r["sample_id"])] is not None),
            key=lambda r: (int(frames[str(r["sample_id"])]), str(r["sample_id"])),
        )
        for a, b in pairwise(indexed):
            sa, sb = str(a["sample_id"]), str(b["sample_id"])
            if int(frames[sb]) - int(frames[sa]) <= MAX_FRAME_GAP:
                union(sa, sb)

    # 3. Exact d==0 near-duplicates + same-class same-day near-duplicates (d <= 4).
    for a, b, dist in sorted(near_pairs):
        if a not in by_sid or b not in by_sid:
            continue
        if dist == 0 or (
            dist <= SAME_DAY_NEAR_DUP_DISTANCE
            and int(by_sid[a]["joint"]) == int(by_sid[b]["joint"])
            and days[a] == days[b]
        ):
            union(a, b)

    comps: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in eligible:
        comps[find(str(r["sample_id"]))].append(r)

    ordered_groups = sorted(
        comps.values(),
        key=lambda g: (-len(g), min(str(r["sample_id"]) for r in g)),
    )
    groups: dict[str, str] = {}
    for idx, members in enumerate(ordered_groups):
        cls_set = {int(r["joint"]) for r in members}
        holdout.verify(len(cls_set) == 1, f"burst super-group {idx} spans multiple classes")
        cid = next(iter(cls_set))
        gid = f"bg{idx:02d}_c{cid}_n{len(members):03d}"
        for r in members:
            groups[str(r["sample_id"])] = gid
    return groups, ordered_groups


def _allocate_burst_groups(
    ordered_groups: list[list[dict[str, object]]],
    waves: dict[str, str],
    *,
    seed: int = ALLOCATOR_SEED,
    restarts: int = SA_RESTARTS,
    steps: int = SA_STEPS,
) -> tuple[dict[str, str], float]:
    """Deterministic multi-start simulated annealing assigning whole burst super-groups."""
    n_g = len(ordered_groups)
    g_cls = np.array([int(g[0]["joint"]) for g in ordered_groups], dtype=np.int64)
    g_sz = np.array([len(g) for g in ordered_groups], dtype=np.float64)
    g_early = np.array(
        [sum(1 for r in g if waves[str(r["sample_id"])] == "early") for g in ordered_groups],
        dtype=np.float64,
    )
    g_late = np.array(
        [sum(1 for r in g if waves[str(r["sample_id"])] == "late") for g in ordered_groups],
        dtype=np.float64,
    )

    total_n = float(g_sz.sum())
    cls_tot = np.zeros(8, dtype=np.float64)
    cls_e_tot = np.zeros(8, dtype=np.float64)
    cls_l_tot = np.zeros(8, dtype=np.float64)
    for gi in range(n_g):
        c = g_cls[gi]
        cls_tot[c] += g_sz[gi]
        cls_e_tot[c] += g_early[gi]
        cls_l_tot[c] += g_late[gi]

    ratios = np.array([0.70, 0.15, 0.15], dtype=np.float64)
    tgt = np.outer(ratios, cls_tot)
    sz_tgt = ratios * total_n

    def eval_cost(ch: np.ndarray) -> float:
        cnt = np.zeros((3, 8), dtype=np.float64)
        e_tr = np.zeros(8, dtype=np.float64)
        l_tr = np.zeros(8, dtype=np.float64)
        for gi in range(n_g):
            s = int(ch[gi])
            c = int(g_cls[gi])
            cnt[s, c] += g_sz[gi]
            if s == 0:
                e_tr[c] += g_early[gi]
                l_tr[c] += g_late[gi]

        sc = 0.0
        for s in range(3):
            for c in range(8):
                goal = tgt[s, c]
                actual = cnt[s, c]
                if actual <= 0:
                    sc += 100.0
                else:
                    sc += abs(actual - goal) / goal
                    floor = 0.5 * goal
                    if actual < floor:
                        sc += 25.0 * (floor - actual) / floor

        # Smoothly encourage train to cover >= 25% of each capture wave when >= 50 images exist.
        for c in range(8):
            if cls_e_tot[c] >= 50.0:
                want = 0.25 * cls_e_tot[c]
                if e_tr[c] < want:
                    sc += 2.5 * (want - e_tr[c]) / want
            if cls_l_tot[c] >= 50.0:
                want = 0.25 * cls_l_tot[c]
                if l_tr[c] < want:
                    sc += 2.5 * (want - l_tr[c]) / want

        tot_s = cnt.sum(axis=1)
        for s in range(3):
            sc += 4.0 * abs(tot_s[s] - sz_tgt[s]) / sz_tgt[s]

        # Keep val and test symmetric in total size and late-wave share.
        va_sz, te_sz = max(tot_s[1], 1.0), max(tot_s[2], 1.0)
        sc += 3.0 * abs(tot_s[1] - tot_s[2]) / ((va_sz + te_sz) * 0.5)
        va_late = g_late[ch == 1].sum() / va_sz
        te_late = g_late[ch == 2].sum() / te_sz
        sc += 3.0 * abs(va_late - te_late)
        return float(sc)

    rng = np.random.default_rng(seed)
    best_ch: np.ndarray | None = None
    best_sc = float("inf")

    for _ in range(restarts):
        ch = np.zeros(n_g, dtype=np.int64)
        seen_c: set[int] = set()
        for gi in range(n_g):
            c = int(g_cls[gi])
            if c not in seen_c:
                ch[gi] = 0
                seen_c.add(c)
            else:
                ch[gi] = int(rng.integers(0, 3))
        cur = eval_cost(ch)
        temp = 2.0
        for _ in range(steps):
            temp *= 0.9994
            if rng.random() < 0.4:
                i, j = rng.choice(n_g, size=2, replace=False)
                if ch[i] == ch[j]:
                    continue
                ch[i], ch[j] = ch[j], ch[i]
                nc = eval_cost(ch)
                if nc <= cur or rng.random() < np.exp(-(nc - cur) / max(temp, 1e-4)):
                    cur = nc
                    if cur < best_sc:
                        best_sc, best_ch = cur, ch.copy()
                else:
                    ch[i], ch[j] = ch[j], ch[i]
            else:
                i = int(rng.integers(0, n_g))
                old = int(ch[i])
                nxt = (old + int(rng.integers(1, 3))) % 3
                ch[i] = nxt
                nc = eval_cost(ch)
                if nc <= cur or rng.random() < np.exp(-(nc - cur) / max(temp, 1e-4)):
                    cur = nc
                    if cur < best_sc:
                        best_sc, best_ch = cur, ch.copy()
                else:
                    ch[i] = old

    if best_ch is None:
        raise RuntimeError("burst-group allocation failed to find a valid assignment")

    mapping: dict[str, str] = {}
    for members, split_idx in zip(ordered_groups, best_ch, strict=True):
        part = PARTS[int(split_idx)]
        for r in members:
            mapping[str(r["sample_id"])] = part
    return dict(sorted(mapping.items())), best_sc


def _dev_wave_class_summary(
    rows_by_id: dict[str, dict[str, object]],
    mapping: dict[str, str],
    dev_waves: dict[str, str],
    groups: dict[str, str],
) -> dict[str, object]:
    """Compute development wave, class, joint class x wave, and distinct burst-group counts."""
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
        "test_labels_reported": False,
    }


def generate_split_burst(root: Path, *, cfg: Config | None = None) -> dict[str, object]:
    """Deterministically build classification_v4_burst_grouped anchored to primary_v1 & native_union_v1."""
    from seedra.crop import study
    from seedra.crop.evidence import historical

    root = Path(root).resolve()
    parent_cfg = cfg if cfg is not None else load(root)
    if parent_cfg.data.split_version != PARENT_VERSION:
        dump = parent_cfg.model_dump()
        dump["data"]["split_version"] = PARENT_VERSION
        parent_cfg = Config.model_validate(dump)

    # 1. Verify parent classification_v2 and primary_v1 manifest remain intact.
    rows, parent_mapping, manifest_sha, parent_fp = read_split(root, parent_cfg)
    holdout.verify(
        parent_fp == PARENT_FINGERPRINT,
        f"parent split fingerprint {parent_fp} != {PARENT_FINGERPRINT}",
    )

    # 2. Verify native_union_v1 index digest.
    index = load_index(root, parent_cfg)
    index_sha = fingerprint(index)
    holdout.verify(
        index_sha == NATIVE_INDEX_SHA256,
        f"native_union_v1 index SHA-256 {index_sha} != {NATIVE_INDEX_SHA256}",
    )

    # 3. Verify eligible (5,050) vs quarantined (140).
    rows_by_id = {str(r["sample_id"]): r for r in rows}
    eligible_ids = {str(r["sample_id"]) for r in rows if r["eligible"]}
    quarantined_ids = {str(r["sample_id"]) for r in rows if not r["eligible"]}
    holdout.verify(
        len(eligible_ids) == TARGET_ELIGIBLE and len(quarantined_ids) == TARGET_QUARANTINED,
        f"manifest counts mismatch: eligible={len(eligible_ids)}, quarantined={len(quarantined_ids)}",
    )
    holdout.verify(
        set(parent_mapping) == eligible_ids and eligible_ids.issubset(set(index["records"])),
        "eligible ID coverage mismatch against parent split or native_union_v1",
    )

    # 4. Read EXIF capture day/wave and IMG_<n> frame index for all eligible photos.
    raw_base = confined(root, parent_cfg.data.raw)
    days: dict[str, str] = {}
    waves: dict[str, str] = {}
    frames: dict[str, int | None] = {}
    for sid in sorted(eligible_ids):
        rel = str(rows_by_id[sid]["relative_path"])
        day, wave = _read_exif_day_and_wave(confined(raw_base, rel))
        days[sid] = day
        waves[sid] = wave
        frames[sid] = _parse_frame_num(rel)

    # 5. Load verified eligible near_pairs.csv (648 pairs).
    pairs_path = manifest_dir(root, parent_cfg) / "near_pairs.csv"
    near_pairs = [
        (str(p["first"]), str(p["second"]), int(p["distance"]))
        for p in holdout.table(pairs_path)
        if str(p["first"]) in eligible_ids and str(p["second"]) in eligible_ids
    ]
    holdout.verify(
        len(near_pairs) == EXPECTED_NEAR_PAIRS,
        f"eligible near_pairs count {len(near_pairs)} != {EXPECTED_NEAR_PAIRS}",
    )

    # 6. Build indivisible capture-burst super-groups and allocate deterministically.
    groups, ordered_groups = _build_burst_supergroups(rows, days, frames, near_pairs)
    holdout.verify(
        len(ordered_groups) == TARGET_GROUPS,
        f"burst super-group count {len(ordered_groups)} != {TARGET_GROUPS}",
    )
    mapping, alloc_cost = _allocate_burst_groups(ordered_groups, waves, seed=ALLOCATOR_SEED)

    # 7. Exhaustive leakage and integrity verification.
    part_counts = Counter(mapping.values())
    holdout.verify(
        part_counts["train"] == TARGET_TRAIN
        and part_counts["val"] == TARGET_VAL
        and part_counts["test"] == TARGET_TEST,
        f"unexpected burst split counts: {dict(part_counts)}",
    )
    counts = validate(rows, mapping)

    # Zero burst super-groups crossing partitions.
    group_parts: dict[str, set[str]] = defaultdict(set)
    for sid, part in mapping.items():
        group_parts[groups[sid]].add(part)
    holdout.verify(
        all(len(parts) == 1 for parts in group_parts.values()),
        "burst super-group cut across partitions",
    )

    # Zero exact/d=0 pairs and zero same-class same-day near_pairs (d<=4) crossing partitions.
    cross_exact = sum(1 for a, b, d in near_pairs if d == 0 and mapping[a] != mapping[b])
    cross_same_cls_same_day = sum(
        1
        for a, b, d in near_pairs
        if d <= SAME_DAY_NEAR_DUP_DISTANCE
        and int(rows_by_id[a]["joint"]) == int(rows_by_id[b]["joint"])
        and days[a] == days[b]
        and mapping[a] != mapping[b]
    )
    cross_same_cls_any_day = sum(
        1
        for a, b, _ in near_pairs
        if int(rows_by_id[a]["joint"]) == int(rows_by_id[b]["joint"]) and mapping[a] != mapping[b]
    )
    holdout.verify(cross_exact == 0, f"exact d=0 pair crossed partition: {cross_exact}")
    holdout.verify(
        cross_same_cls_same_day == 0,
        f"same-class same-day d<=4 pair crossed partition: {cross_same_cls_same_day}",
    )

    # Zero +/-1 consecutive shutter-click neighbors between train and val (and between train and test).
    tr_frames: dict[tuple[int, str], set[int]] = defaultdict(set)
    tr_days: dict[int, set[str]] = defaultdict(set)
    for sid, part in mapping.items():
        if part == "train":
            cid = int(rows_by_id[sid]["joint"])
            tr_days[cid].add(days[sid])
            if frames[sid] is not None:
                tr_frames[(cid, days[sid])].add(int(frames[sid]))

    def _adjacency_audit(part: str) -> dict[str, int | float]:
        adj1 = adj3 = diff_day = total = 0
        for sid, p in mapping.items():
            if p != part:
                continue
            total += 1
            cid = int(rows_by_id[sid]["joint"])
            if days[sid] not in tr_days[cid]:
                diff_day += 1
            elif frames[sid] is not None:
                fset = tr_frames[(cid, days[sid])]
                fnum = int(frames[sid])
                if any((fnum + off) in fset for off in (-1, 0, 1)):
                    adj1 += 1
                if any((fnum + off) in fset for off in range(-3, 4)):
                    adj3 += 1
        return {
            "samples": total,
            "train_adj1_frames": adj1,
            "train_adj3_frames": adj3,
            "different_calendar_day_from_train": diff_day,
            "different_calendar_day_frac": round(diff_day / max(1, total), 6),
        }

    val_leak_audit = _adjacency_audit("val")
    test_leak_audit = _adjacency_audit("test")
    holdout.verify(
        val_leak_audit["train_adj1_frames"] == 0 and test_leak_audit["train_adj1_frames"] == 0,
        f"consecutive shutter frame leaked across split: val={val_leak_audit}, test={test_leak_audit}",
    )

    # Record transparent provenance of the 264 historical preprocessing-audit annotations.
    _, hist_idx, _ = historical(root)
    folder_box, boxes, _, _ = study.load(root)
    sealed = json.loads((folder_box / "sealed.json").read_text())
    holdout.verify(
        sealed["cohort"] == fingerprint(boxes)
        and set(sealed["references"]) == {c["id"] for c in boxes["cases"]},
        "crop box study references mismatch",
    )
    annotated = {c["id"] for c in hist_idx["cases"]} | set(sealed["references"])
    holdout.verify(len(annotated) == EXPECTED_ANNOTATED, f"annotated count {len(annotated)} != 264")
    ann_parts = Counter(mapping[sid] for sid in annotated)

    dev_waves = {sid: waves[sid] for sid, p in sorted(mapping.items()) if p in ("train", "val")}
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    holdout_sha = fingerprint(test_ids)
    summary = _dev_wave_class_summary(rows_by_id, mapping, dev_waves, groups)

    result: dict[str, object] = {
        "schema": 2,
        "version": SPLIT_VERSION,
        "algorithm": 5,
        "parent_version": PARENT_VERSION,
        "parent_fingerprint": PARENT_FINGERPRINT,
        "manifest": manifest_sha,
        "partition_sha256": holdout.PARTITION,
        "native_index_version": parent_cfg.data.cache_version,
        "native_index_sha256": index_sha,
        "holdout_sha256": holdout_sha,
        "historical_v2_holdout_sha256": parent_cls.HOLDOUT,
        "allocator_seed": ALLOCATOR_SEED,
        "allocator_cost": round(float(alloc_cost), 6),
        "protocol": {
            "kind": "burst_grouped_3way",
            "max_frame_gap": MAX_FRAME_GAP,
            "same_day_near_dup_distance": SAME_DAY_NEAR_DUP_DISTANCE,
            "exact_dup_distance": 0,
            "sa_seed": ALLOCATOR_SEED,
            "sa_restarts": SA_RESTARTS,
            "sa_steps": SA_STEPS,
            "target_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "train": TARGET_TRAIN,
            "val": TARGET_VAL,
            "test": TARGET_TEST,
            "ignore_predictions": True,
        },
        "labels": vocabulary(),
        "counts": counts,
        "mapping": mapping,
        "groups": dict(sorted(groups.items())),
        "dev_waves": dev_waves,
        "audit": {
            **summary,
            "quarantined_excluded": len(quarantined_ids),
            "eligible_total": len(eligible_ids),
            "total_burst_supergroups": len(ordered_groups),
            "near_pairs_sha256": file_hash(pairs_path),
            "eligible_near_pairs": len(near_pairs),
            "cross_partition_groups": 0,
            "cross_partition_exact_dups": cross_exact,
            "cross_partition_same_class_same_day_near_pairs": cross_same_cls_same_day,
            "cross_partition_same_class_any_day_near_pairs": cross_same_cls_any_day,
            "val_leakage_audit": val_leak_audit,
            "test_leakage_audit": test_leak_audit,
            "annotated_total": len(annotated),
            "annotated_partitions": dict(sorted(ann_parts.items())),
            "annotated_note": (
                "The 264 historical preprocessing-audit annotations were stratified randomly over "
                "classification_v2 dev and span nearly every capture burst; classification training "
                "uses frozen automated native_union_v1 masks exclusively and never reads human masks."
            ),
        },
    }
    result["fingerprint"] = fingerprint(result)
    return result


def split_burst_dir(root: Path) -> Path:
    return confined(Path(root).resolve(), f"data/splits/{SPLIT_VERSION}")


def publish_split_burst(root: Path, *, dry: bool = False) -> dict[str, object]:
    """Publish data/splits/classification_v4_burst_grouped/ atomically (idempotent if present)."""
    root = Path(root).resolve()
    result = generate_split_burst(root)
    folder = split_burst_dir(root)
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
            f"existing {SPLIT_VERSION} differs from deterministic derivation",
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
                        "holdout_sha256": result["holdout_sha256"],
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


def load_split_burst(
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
    """Load and verify classification_v4_burst_grouped + verified native_union_v1 index.

    Returns:
        (rows, mapping, groups, dev_waves, index, manifest_sha, split_fp, audit)
    """
    root = Path(root).resolve()
    parent_cfg = cfg if cfg is not None else load(root)
    if parent_cfg.data.split_version != PARENT_VERSION:
        dump = parent_cfg.model_dump()
        dump["data"]["split_version"] = PARENT_VERSION
        parent_cfg = Config.model_validate(dump)

    folder = split_burst_dir(root)
    if not (folder / "split.json").is_file():
        if auto_publish:
            publish_split_burst(root, dry=False)
        else:
            raise FileNotFoundError(
                f"burst-grouped split {SPLIT_VERSION} not found at {folder}; call publish_split_burst(root)"
            )

    rows, _, manifest_sha, parent_fp = read_split(root, parent_cfg)
    holdout.verify(parent_fp == PARENT_FINGERPRINT, "parent classification_v2 fingerprint mismatch")
    index = load_index(root, parent_cfg)
    index_sha = fingerprint(index)
    holdout.verify(index_sha == NATIVE_INDEX_SHA256, "native_union_v1 index SHA-256 mismatch")

    raw = json.loads((folder / "split.json").read_text())
    expected_fp = raw.pop("fingerprint")
    holdout.verify(fingerprint(raw) == expected_fp, f"{SPLIT_VERSION} digest mismatch")
    holdout.verify(
        raw.get("version") == SPLIT_VERSION
        and raw.get("parent_fingerprint") == PARENT_FINGERPRINT
        and raw.get("manifest") == manifest_sha
        and raw.get("native_index_sha256") == NATIVE_INDEX_SHA256,
        f"{SPLIT_VERSION} provenance mismatch",
    )

    mapping: dict[str, str] = raw["mapping"]
    groups: dict[str, str] = raw["groups"]
    dev_waves: dict[str, str] = raw["dev_waves"]

    counts = Counter(mapping.values())
    holdout.verify(
        counts["train"] == TARGET_TRAIN
        and counts["val"] == TARGET_VAL
        and counts["test"] == TARGET_TEST,
        f"unexpected burst-grouped split counts: {dict(counts)}",
    )
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    holdout.verify(
        fingerprint(test_ids) == raw.get("holdout_sha256")
        and raw.get("holdout_sha256") == HOLDOUT_SHA256,
        f"{SPLIT_VERSION} test holdout SHA-256 mismatch",
    )
    holdout.verify(
        not (set(dev_waves) & set(test_ids)),
        f"{SPLIT_VERSION} dev_waves leaked test IDs",
    )
    holdout.verify(
        all(sid in index["records"] for sid in mapping),
        f"{SPLIT_VERSION} contains ID missing from verified native_union_v1 index",
    )
    # Zero burst super-groups crossing partitions.
    gparts: dict[str, set[str]] = defaultdict(set)
    for sid, part in mapping.items():
        gparts[groups[sid]].add(part)
    holdout.verify(
        len(gparts) == TARGET_GROUPS and all(len(ps) == 1 for ps in gparts.values()),
        f"{SPLIT_VERSION} burst super-group integrity violation",
    )
    validate(rows, mapping)
    return rows, mapping, groups, dev_waves, index, manifest_sha, expected_fp, raw["audit"]


def format_split_burst_report(info: dict[str, object]) -> str:
    """Human-readable audit summary for classification_v4_burst_grouped."""
    audit = info["audit"]
    vl = audit["val_leakage_audit"]
    tl = audit["test_leakage_audit"]
    lines = [
        f"Split: {info['version']} (fingerprint={info['fingerprint']})",
        f"Parent manifest/protocol: {PARENT_VERSION} (fingerprint={info['parent_fingerprint']})",
        f"New v4 holdout SHA-256: {info['holdout_sha256']} (test untouched during dev)",
        f"Native index SHA-256: {info['native_index_sha256']}",
        (
            f"Totals: train={audit['samples']['train']} val={audit['samples']['val']} "
            f"test={audit['samples']['test']} eligible={audit['eligible_total']} "
            f"quarantined_excluded={audit['quarantined_excluded']}"
        ),
        (
            f"Burst super-groups ({audit['total_burst_supergroups']} total): "
            f"train={audit['distinct_groups']['train']} val={audit['distinct_groups']['val']} "
            f"test={audit['distinct_groups']['test']} (cross_partition={audit['cross_partition_groups']})"
        ),
        (
            f"Leakage checks: exact_dups_cross={audit['cross_partition_exact_dups']}, "
            f"same_cls_same_day_d4_cross={audit['cross_partition_same_class_same_day_near_pairs']}, "
            f"val_adj1={vl['train_adj1_frames']}/{vl['samples']}, "
            f"val_diff_day={vl['different_calendar_day_from_train']}/{vl['samples']} "
            f"({vl['different_calendar_day_frac']:.1%}), "
            f"test_adj1={tl['train_adj1_frames']}/{tl['samples']}, "
            f"test_diff_day={tl['different_calendar_day_from_train']}/{tl['samples']} "
            f"({tl['different_calendar_day_frac']:.1%})"
        ),
        (
            f"Dev counts by joint class (0..7): train={audit['dev_counts_by_class']['train']} "
            f"val={audit['dev_counts_by_class']['val']}"
        ),
        (
            f"Dev burst groups by class:        train={audit['dev_groups_per_class']['train']} "
            f"val={audit['dev_groups_per_class']['val']}"
        ),
        (
            f"Dev wave totals: train={audit['dev_wave_totals']['train']} "
            f"val={audit['dev_wave_totals']['val']}"
        ),
    ]
    return "\n".join(lines)


__all__ = [
    "ALLOCATOR_SEED",
    "EARLY_MONTHS",
    "EXPECTED_ANNOTATED",
    "EXPECTED_NEAR_PAIRS",
    "HOLDOUT_SHA256",
    "LATE_MONTHS",
    "MAX_FRAME_GAP",
    "NATIVE_INDEX_SHA256",
    "PARENT_FINGERPRINT",
    "PARENT_VERSION",
    "SAME_DAY_NEAR_DUP_DISTANCE",
    "SPLIT_FINGERPRINT",
    "SPLIT_VERSION",
    "TARGET_ELIGIBLE",
    "TARGET_GROUPS",
    "TARGET_QUARANTINED",
    "TARGET_TEST",
    "TARGET_TRAIN",
    "TARGET_VAL",
    "format_split_burst_report",
    "generate_split_burst",
    "load_split_burst",
    "publish_split_burst",
    "split_burst_dir",
]
