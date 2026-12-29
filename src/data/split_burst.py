"""Burst-grouped 70/15/15 split (classification_v4_burst_70_15_15) bound to native_union_v1.

Keeps all 76 class-pure capture-burst super-groups indivisible:
  1. Exact byte/pixel duplicates (sha256, pixel_sha256) and 64-bit DCT perceptual hash d == 0.
  2. Consecutive IMG_<n> filename runs (gap <= 1) within (joint_class, EXIF calendar day).
  3. Same-class, same-day 64-bit DCT perceptual hash links (distance <= 4 in near_pairs.csv).

Uses deterministic constrained integer linear programming (SciPy HiGHS MILP) over metadata only
to hit the exact 70/15/15 target (3,535 train / 757 val / 758 internal test) while guaranteeing
>= 15 images per joint class in every partition and >= 50% of each class in training, and
optimizing class distribution, acquisition-wave coverage, and multi-group class representation.

Preserves historical classification_v2, classification_v3_70_15_15, archived prior v4
(classification_v4_burst_grouped, fingerprint 11bfdbac...), and outputs/confirmatory/ untouched.
Never reads test predictions or accesses outputs/confirmatory/.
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
from scipy.optimize import Bounds, LinearConstraint, milp

from seedra.config import Config, load
from seedra.data import classification as parent_cls
from seedra.data import holdout
from seedra.data.manifest import bundle, manifest_dir, write_csv
from seedra.data.offline import load_index
from seedra.data.splits import PARTS, read_split, validate
from seedra.schema import canonical, confined, file_hash, fingerprint, vocabulary

register_heif_opener()

SPLIT_VERSION = "classification_v4_burst_70_15_15"
PARENT_VERSION = parent_cls.VERSION  # "classification_v2"
PARENT_FINGERPRINT = (
    parent_cls.IDENTITY
)  # 23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7
NATIVE_INDEX_SHA256 = "acd7af5ac2efd2835e786a363bb8cc7b8b19e204c39f296ab047b96a15360743"

PREVIOUS_V4_ARCHIVE: dict[str, str] = {
    "version": "classification_v4_burst_grouped",
    "fingerprint": "11bfdbacfafa6be5f70d9dde268c3a0d7d6b794f452377cb341208a6f57a6891",
    "holdout_sha256": "050613630dbd0b1e5070fb883641a03e1f0b52d6280c8f6f4b1dbeb3ce7b12ba",
    "archived_path": "data/splits/archive/2026-12-29_classification_v4_burst_grouped_11bfdbac",
}

# Independently pinned full-document fingerprint & internal test holdout digest (verified separate
# from allocation during both publication and every load).
SPLIT_FINGERPRINT = "119b450c9954ee134bf4deac4e018d04b877adcd07e86789751c0545eb9e068f"
HOLDOUT_SHA256 = "9c243eaca1e40dae1581a3dc99a181e7dcb4e043be8c10065432211c8e68bfbc"

MAX_FRAME_GAP = 1
SAME_DAY_NEAR_DUP_DISTANCE = 4
MIN_PER_CLASS_PARTITION = 15
MIN_TRAIN_CLASS_FRACTION = 0.50

TARGET_ELIGIBLE = 5050
TARGET_QUARANTINED = 140
TARGET_GROUPS = 76
REQUESTED_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}
TARGET_TRAIN = 3535
TARGET_VAL = 757
TARGET_TEST = 758
EXPECTED_NEAR_PAIRS = 648
EXPECTED_ANNOTATED = 264

EARLY_MONTHS = frozenset({"2026-01", "2026-04"})
LATE_MONTHS = frozenset({"2026-09", "2026-10"})
_IMG_RE = re.compile(r"IMG_(\d+)", re.IGNORECASE)

MILP_WEIGHTS: dict[str, float] = {
    "class_ratio_l1": 1.0,
    "class_ratio_linf": 1.5,
    "single_group_val": 3.0,
    "single_group_test": 1.5,
    "train_wave_shortfall": 2.0,
    "val_test_class_symmetry": 0.5,
    "val_test_late_symmetry": 2.0,
    "lexicographic_tie_break": 1e-7,
}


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
      1. Exact byte/pixel duplicates (sha256, pixel_sha256) and 64-bit DCT perceptual hash d == 0.
      2. Consecutive IMG_<n> filename runs (|IMG_a - IMG_b| <= MAX_FRAME_GAP) within (joint, day).
      3. Same-class, same-day 64-bit DCT perceptual hash links (d <= SAME_DAY_NEAR_DUP_DISTANCE).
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

    # 1. Exact byte/pixel hash duplicates.
    seen: dict[tuple[str, str], str] = {}
    for r in eligible:
        sid = str(r["sample_id"])
        for key in ("sha256", "pixel_sha256"):
            val = r.get(key)
            if val:
                other = seen.setdefault((key, str(val)), sid)
                union(sid, other)

    # 2. Consecutive IMG_<n> runs within (joint_class, EXIF calendar day).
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

    # 3. Exact 64-bit DCT pHash d == 0 + same-class same-day DCT pHash d <= 4.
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


def _allocate_burst_groups_milp(
    ordered_groups: list[list[dict[str, object]]],
    waves: dict[str, str],
    *,
    target_totals: tuple[int, int, int] = (TARGET_TRAIN, TARGET_VAL, TARGET_TEST),
    min_per_cell: int = MIN_PER_CLASS_PARTITION,
    min_train_frac: float = MIN_TRAIN_CLASS_FRACTION,
) -> tuple[dict[str, str], float]:
    """Deterministic constrained MILP (SciPy HiGHS) assigning whole burst super-groups.

    Hard constraints:
      - Every group assigned to exactly one of (train, val, test).
      - Exact global totals == target_totals (3,535 / 757 / 758).
      - Every joint class has >= min_per_cell (15) images in every partition.
      - Every joint class has >= ceil(min_train_frac * N_c) (50%) images in train.

    Objective (metadata only; deterministic unique optimum via tiny lexicographic tie-breaker):
      - Minimize per-(split, class) relative deviation (L1 + Linf) from 70/15/15.
      - Penalize single-group classes in validation and internal test.
      - Encourage >= 25% of each capture wave in training when >= 50 images exist.
      - Balance val/test per-class counts and overall late-wave shares.
    """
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

    total_n = round(float(g_sz.sum()))
    if sum(target_totals) != total_n:
        raise ValueError(f"target_totals {target_totals} sum != {total_n}")

    cls_tot = np.array([float(g_sz[g_cls == c].sum()) for c in range(8)], dtype=np.float64)
    cls_e = np.array([float(g_early[g_cls == c].sum()) for c in range(8)], dtype=np.float64)
    cls_l = np.array([float(g_late[g_cls == c].sum()) for c in range(8)], dtype=np.float64)
    ratios = np.array(target_totals, dtype=np.float64) / float(total_n)
    tgt = np.outer(ratios, cls_tot)

    off_d = 3 * n_g
    off_dmax = off_d + 24
    off_u = off_dmax + 1  # 16 binary single-group indicators (8 classes x val/test)
    off_wtr = off_u + 16  # 16 train wave-coverage shortfalls
    off_vtd = off_wtr + 16  # 1 |val_late/N_val - test_late/N_test|
    off_vt_cls = off_vtd + 1  # 8 |N_{val,c} - N_{test,c}| / (0.15 * N_c)
    n_vars = off_vt_cls + 8

    c_obj = np.zeros(n_vars, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)

    integrality[: 3 * n_g] = 1
    ub[: 3 * n_g] = 1.0
    integrality[off_u : off_u + 16] = 1
    ub[off_u : off_u + 16] = 1.0

    # Unique deterministic lexicographic tie-breaker on binary group decisions.
    tie = MILP_WEIGHTS["lexicographic_tie_break"]
    for g in range(n_g):
        for s in range(3):
            c_obj[3 * g + s] = tie * (3 * g + s + 1)

    c_obj[off_d : off_d + 24] = MILP_WEIGHTS["class_ratio_l1"]
    c_obj[off_dmax] = MILP_WEIGHTS["class_ratio_linf"]
    for c in range(8):
        c_obj[off_u + 2 * c] = MILP_WEIGHTS["single_group_val"]
        c_obj[off_u + 2 * c + 1] = MILP_WEIGHTS["single_group_test"]
        c_obj[off_wtr + 2 * c] = MILP_WEIGHTS["train_wave_shortfall"]
        c_obj[off_wtr + 2 * c + 1] = MILP_WEIGHTS["train_wave_shortfall"]
        c_obj[off_vt_cls + c] = MILP_WEIGHTS["val_test_class_symmetry"]
    c_obj[off_vtd] = MILP_WEIGHTS["val_test_late_symmetry"]

    rows_a: list[np.ndarray] = []
    lb_a: list[float] = []
    ub_a: list[float] = []

    def add_con(coeffs: dict[int, float], lo: float, hi: float) -> None:
        row = np.zeros(n_vars, dtype=np.float64)
        for idx, val in coeffs.items():
            row[idx] = val
        rows_a.append(row)
        lb_a.append(lo)
        ub_a.append(hi)

    # 1. Whole-group assignment: sum_s x[g, s] == 1.
    for g in range(n_g):
        add_con({3 * g: 1.0, 3 * g + 1: 1.0, 3 * g + 2: 1.0}, 1.0, 1.0)

    # 2. Exact global totals.
    for s in range(3):
        add_con(
            {3 * g + s: g_sz[g] for g in range(n_g)},
            float(target_totals[s]),
            float(target_totals[s]),
        )

    # 3. Per-class coverage, ratio deviations, multi-group indicators, and wave balance.
    for c in range(8):
        c_gs = [g for g in range(n_g) if g_cls[g] == c]
        for s in range(3):
            lo = max(
                float(min_per_cell),
                float(np.ceil(min_train_frac * cls_tot[c])) if s == 0 else 0.0,
            )
            add_con({3 * g + s: g_sz[g] for g in c_gs}, lo, np.inf)

            d_idx = off_d + 8 * s + c
            inv_t = 1.0 / tgt[s, c]
            co1 = {3 * g + s: g_sz[g] * inv_t for g in c_gs}
            co1[d_idx] = -1.0
            add_con(co1, -np.inf, 1.0)
            co2 = {3 * g + s: -g_sz[g] * inv_t for g in c_gs}
            co2[d_idx] = -1.0
            add_con(co2, -np.inf, -1.0)
            add_con({d_idx: 1.0, off_dmax: -1.0}, -np.inf, 0.0)

        for si, s in enumerate((1, 2)):
            co = {3 * g + s: 1.0 for g in c_gs}
            co[off_u + 2 * c + si] = 1.0
            add_con(co, 2.0, np.inf)

        for wi, (g_w, tot_w) in enumerate(((g_early, cls_e[c]), (g_late, cls_l[c]))):
            if tot_w >= 50.0:
                want = 0.25 * tot_w
                co = {3 * g: g_w[g] / want for g in c_gs}
                co[off_wtr + 2 * c + wi] = 1.0
                add_con(co, 1.0, np.inf)

        inv_15 = 1.0 / (0.15 * cls_tot[c])
        co_p = {3 * g + 1: g_sz[g] * inv_15 for g in c_gs}
        co_p.update({3 * g + 2: -g_sz[g] * inv_15 for g in c_gs})
        co_p[off_vt_cls + c] = -1.0
        add_con(co_p, -np.inf, 0.0)
        co_m = {3 * g + 1: -g_sz[g] * inv_15 for g in c_gs}
        co_m.update({3 * g + 2: g_sz[g] * inv_15 for g in c_gs})
        co_m[off_vt_cls + c] = -1.0
        add_con(co_m, -np.inf, 0.0)

    inv_v, inv_t = 1.0 / float(target_totals[1]), 1.0 / float(target_totals[2])
    co_vp: dict[int, float] = {off_vtd: -1.0}
    co_vm: dict[int, float] = {off_vtd: -1.0}
    for g in range(n_g):
        if g_late[g] > 0:
            co_vp[3 * g + 1] = g_late[g] * inv_v
            co_vp[3 * g + 2] = -g_late[g] * inv_t
            co_vm[3 * g + 1] = -g_late[g] * inv_v
            co_vm[3 * g + 2] = g_late[g] * inv_t
    add_con(co_vp, -np.inf, 0.0)
    add_con(co_vm, -np.inf, 0.0)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows_a), lb_a, ub_a),
        options={"time_limit": 30.0, "mip_rel_gap": 0.0},
    )
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"constrained MILP allocation infeasible/failed: {res.message}")

    x = np.round(res.x[: 3 * n_g]).astype(np.int64).reshape(n_g, 3)
    if not np.all(x.sum(axis=1) == 1):
        raise RuntimeError("MILP returned non-integrally assigned group")

    mapping: dict[str, str] = {}
    for members, row_x in zip(ordered_groups, x, strict=True):
        part = PARTS[int(np.argmax(row_x))]
        for r in members:
            mapping[str(r["sample_id"])] = part
    return dict(sorted(mapping.items())), float(res.fun)


def _partition_structural_summary(
    rows_by_id: dict[str, dict[str, object]],
    mapping: dict[str, str],
    waves: dict[str, str],
    groups: dict[str, str],
) -> dict[str, object]:
    """Derive actual counts, ratios, class/group counts, wave coverage, and single-group classes."""
    total = len(mapping)
    samples = {p: sum(1 for v in mapping.values() if v == p) for p in PARTS}
    actual_ratios = {p: round(samples[p] / max(1, total), 6) for p in PARTS}
    distinct_groups: dict[str, int] = {}
    counts_by_class: dict[str, list[int]] = {}
    groups_per_class: dict[str, list[int]] = {}
    single_group_classes: dict[str, list[int]] = {}
    wave_totals: dict[str, dict[str, int]] = {}
    wave_by_joint: dict[str, dict[str, list[int]]] = {}
    missing_waves_by_class: dict[str, dict[str, list[str]]] = {}

    # Waves actually present in the full eligible dataset per class.
    present_waves_all: dict[int, set[str]] = defaultdict(set)
    for sid in mapping:
        w = waves[sid]
        if w in ("early", "late"):
            present_waves_all[int(rows_by_id[sid]["joint"])].add(w)

    for part in PARTS:
        ids = [sid for sid, p in mapping.items() if p == part]
        distinct_groups[part] = len({groups[sid] for sid in ids})
        counts_by_class[part] = [
            sum(1 for sid in ids if int(rows_by_id[sid]["joint"]) == c) for c in range(8)
        ]
        groups_per_class[part] = [
            len({groups[sid] for sid in ids if int(rows_by_id[sid]["joint"]) == c})
            for c in range(8)
        ]
        single_group_classes[part] = [c for c in range(8) if groups_per_class[part][c] == 1]

        w_cnt: Counter[str] = Counter()
        w_cls: dict[str, list[int]] = {}
        for sid in ids:
            w = waves[sid]
            c = int(rows_by_id[sid]["joint"])
            w_cnt[w] += 1
            w_cls.setdefault(w, [0] * 8)[c] += 1
        wave_totals[part] = dict(sorted(w_cnt.items()))
        wave_by_joint[part] = {w: w_cls[w] for w in sorted(w_cls)}

        miss_part: dict[str, list[str]] = {}
        for c in range(8):
            seen_w = {
                waves[sid]
                for sid in ids
                if int(rows_by_id[sid]["joint"]) == c and waves[sid] in ("early", "late")
            }
            missing = sorted(present_waves_all[c] - seen_w)
            if missing:
                miss_part[f"c{c}"] = missing
        missing_waves_by_class[part] = miss_part

    return {
        "samples": samples,
        "requested_ratios": dict(REQUESTED_RATIOS),
        "actual_ratios": actual_ratios,
        "distinct_groups": distinct_groups,
        "partition_counts_by_class": counts_by_class,
        "partition_groups_per_class": groups_per_class,
        "single_group_classes": single_group_classes,
        "partition_wave_totals": wave_totals,
        "partition_wave_by_joint_class": wave_by_joint,
        "missing_waves_by_partition": missing_waves_by_class,
        "dev_counts_by_class": {
            "train": counts_by_class["train"],
            "val": counts_by_class["val"],
        },
        "dev_groups_per_class": {
            "train": groups_per_class["train"],
            "val": groups_per_class["val"],
        },
        "dev_wave_totals": {
            "train": wave_totals["train"],
            "val": wave_totals["val"],
        },
        "dev_wave_by_joint_class": {
            "train": wave_by_joint["train"],
            "val": wave_by_joint["val"],
        },
    }


def _direct_crossing_audit(
    rows_by_id: dict[str, dict[str, object]],
    mapping: dict[str, str],
    days: dict[str, str],
    frames: dict[str, int | None],
    near_pairs: list[tuple[str, str, int]],
) -> dict[str, object]:
    """Directly audit byte/pixel duplicates, all 648 DCT pHash links, and frame adjacency."""
    # 1. Byte (sha256) and pixel (pixel_sha256) duplicate crossings.
    seen_sha: dict[str, str] = {}
    seen_px: dict[str, str] = {}
    byte_cross = 0
    pixel_cross = 0
    for sid in sorted(mapping):
        r = rows_by_id[sid]
        sha = str(r.get("sha256") or "")
        if sha:
            prev = seen_sha.get(sha)
            if prev is not None and mapping[prev] != mapping[sid]:
                byte_cross += 1
            seen_sha.setdefault(sha, sid)
        px = str(r.get("pixel_sha256") or "")
        if px:
            prev = seen_px.get(px)
            if prev is not None and mapping[prev] != mapping[sid]:
                pixel_cross += 1
            seen_px.setdefault(px, sid)

    # 2. All 648 64-bit DCT perceptual-hash links (distance <= 4) broken down by class and day.
    ph_d0_cross = 0
    ph_sc_sd_cross = 0
    ph_sc_cd_cross = 0
    ph_cc_sd_cross = 0
    ph_cc_cd_cross = 0
    for a, b, dist in near_pairs:
        if mapping[a] == mapping[b]:
            continue
        if dist == 0:
            ph_d0_cross += 1
        same_cls = int(rows_by_id[a]["joint"]) == int(rows_by_id[b]["joint"])
        same_day = days[a] == days[b]
        if same_cls and same_day:
            ph_sc_sd_cross += 1
        elif same_cls and not same_day:
            ph_sc_cd_cross += 1
        elif (not same_cls) and same_day:
            ph_cc_sd_cross += 1
        else:
            ph_cc_cd_cross += 1

    # 3. Adjacent same-class frame numbers (|IMG_a - IMG_b| <= 1) WITH and WITHOUT day filter.
    by_c: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for sid in sorted(mapping):
        if frames[sid] is not None:
            by_c[int(rows_by_id[sid]["joint"])].append((int(frames[sid]), sid))

    same_day_adj_edges: list[dict[str, object]] = []
    all_day_adj_edges: list[dict[str, object]] = []
    for cid, items in sorted(by_c.items()):
        items.sort()
        for (n1, s1), (n2, s2) in pairwise(items):
            if n2 - n1 <= MAX_FRAME_GAP and mapping[s1] != mapping[s2]:
                edge_rec = {
                    "joint": cid,
                    "first_frame": n1,
                    "second_frame": n2,
                    "first_partition": mapping[s1],
                    "second_partition": mapping[s2],
                    "first_day": days[s1],
                    "second_day": days[s2],
                    "same_calendar_day": days[s1] == days[s2],
                }
                all_day_adj_edges.append(edge_rec)
                if days[s1] == days[s2]:
                    same_day_adj_edges.append(edge_rec)

    # 4. Per-partition sample adjacency to training (same-day and all-day separately).
    tr_days: dict[int, set[str]] = defaultdict(set)
    tr_frames_sd: dict[tuple[int, str], set[int]] = defaultdict(set)
    tr_frames_all: dict[int, set[int]] = defaultdict(set)
    for sid, part in mapping.items():
        if part == "train":
            cid = int(rows_by_id[sid]["joint"])
            tr_days[cid].add(days[sid])
            if frames[sid] is not None:
                tr_frames_sd[(cid, days[sid])].add(int(frames[sid]))
                tr_frames_all[cid].add(int(frames[sid]))

    def _part_adj(part: str) -> dict[str, int | float]:
        sd_adj1 = sd_adj3 = all_adj1 = all_adj3 = diff_day = total = 0
        for sid, p in mapping.items():
            if p != part:
                continue
            total += 1
            cid = int(rows_by_id[sid]["joint"])
            if days[sid] not in tr_days[cid]:
                diff_day += 1
            if frames[sid] is not None:
                fnum = int(frames[sid])
                fs_sd = tr_frames_sd[(cid, days[sid])]
                fs_all = tr_frames_all[cid]
                if any((fnum + off) in fs_sd for off in (-1, 0, 1)):
                    sd_adj1 += 1
                if any((fnum + off) in fs_sd for off in range(-3, 4)):
                    sd_adj3 += 1
                if any((fnum + off) in fs_all for off in (-1, 0, 1)):
                    all_adj1 += 1
                if any((fnum + off) in fs_all for off in range(-3, 4)):
                    all_adj3 += 1
        return {
            "samples": total,
            "same_day_train_adj1_frames": sd_adj1,
            "same_day_train_adj3_frames": sd_adj3,
            "all_day_train_adj1_frames": all_adj1,
            "all_day_train_adj3_frames": all_adj3,
            "different_calendar_day_from_train": diff_day,
            "different_calendar_day_frac": round(diff_day / max(1, total), 6),
        }

    return {
        "cross_partition_byte_dups": byte_cross,
        "cross_partition_pixel_dups": pixel_cross,
        "cross_partition_dct_phash_d0": ph_d0_cross,
        "cross_partition_dct_phash_le4": {
            "total": ph_sc_sd_cross + ph_sc_cd_cross + ph_cc_sd_cross + ph_cc_cd_cross,
            "same_class_same_day": ph_sc_sd_cross,
            "same_class_cross_day": ph_sc_cd_cross,
            "cross_class_same_day": ph_cc_sd_cross,
            "cross_class_cross_day": ph_cc_cd_cross,
            "cross_class_total": ph_cc_sd_cross + ph_cc_cd_cross,
        },
        "adjacent_same_class_frame_edges_crossing": {
            "same_calendar_day": len(same_day_adj_edges),
            "all_days": len(all_day_adj_edges),
            "all_day_details": all_day_adj_edges,
            "calendar_day_boundary_note": (
                "Calendar-day grouping uses EXIF YYYY-MM-DD, so consecutive frames straddling "
                "midnight (notably licensed/usta/bad IMG_3041 on 2026-04-18 23:58 vs IMG_3042 on "
                "2026-04-19 00:00) sit in separate calendar-day groups and are reported explicitly."
            ),
        },
        "val_leakage_audit": _part_adj("val"),
        "test_leakage_audit": _part_adj("test"),
    }


def generate_split_burst(root: Path, *, cfg: Config | None = None) -> dict[str, object]:
    """Deterministically build classification_v4_burst_70_15_15 (allocation kept separate from pins)."""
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

    # 5. Load verified eligible 64-bit DCT perceptual-hash near_pairs.csv (648 pairs).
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

    # 6. Build indivisible capture-burst super-groups and solve exact 70/15/15 MILP.
    groups, ordered_groups = _build_burst_supergroups(rows, days, frames, near_pairs)
    holdout.verify(
        len(ordered_groups) == TARGET_GROUPS,
        f"burst super-group count {len(ordered_groups)} != {TARGET_GROUPS}",
    )
    mapping, alloc_obj = _allocate_burst_groups_milp(
        ordered_groups,
        waves,
        target_totals=(TARGET_TRAIN, TARGET_VAL, TARGET_TEST),
        min_per_cell=MIN_PER_CLASS_PARTITION,
        min_train_frac=MIN_TRAIN_CLASS_FRACTION,
    )

    # 7. Derive actual counts directly from the assignment and audit all invariants.
    actual_counts = Counter(mapping.values())
    holdout.verify(
        actual_counts["train"] == TARGET_TRAIN
        and actual_counts["val"] == TARGET_VAL
        and actual_counts["test"] == TARGET_TEST,
        f"actual counts {dict(actual_counts)} missed requested 70/15/15 target",
    )
    counts = validate(rows, mapping)

    group_parts: dict[str, set[str]] = defaultdict(set)
    for sid, part in mapping.items():
        group_parts[groups[sid]].add(part)
    holdout.verify(
        len(group_parts) == TARGET_GROUPS and all(len(ps) == 1 for ps in group_parts.values()),
        "burst super-group cut across partitions",
    )

    crossing = _direct_crossing_audit(rows_by_id, mapping, days, frames, near_pairs)
    holdout.verify(
        crossing["cross_partition_byte_dups"] == 0
        and crossing["cross_partition_pixel_dups"] == 0
        and crossing["cross_partition_dct_phash_d0"] == 0,
        f"exact duplicate crossed partition: {crossing}",
    )
    holdout.verify(
        crossing["cross_partition_dct_phash_le4"]["same_class_same_day"] == 0,
        f"same-class same-day DCT pHash<=4 crossed partition: {crossing}",
    )
    holdout.verify(
        crossing["adjacent_same_class_frame_edges_crossing"]["same_calendar_day"] == 0,
        f"same-day adjacent frame crossed partition: {crossing}",
    )

    # Record transparent overlap of the 264 historical preprocessing references by partition.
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
    summary = _partition_structural_summary(rows_by_id, mapping, waves, groups)

    result: dict[str, object] = {
        "schema": 3,
        "version": SPLIT_VERSION,
        "algorithm": 6,
        "parent_version": PARENT_VERSION,
        "parent_fingerprint": PARENT_FINGERPRINT,
        "previous_v4_archive": PREVIOUS_V4_ARCHIVE,
        "manifest": manifest_sha,
        "partition_sha256": holdout.PARTITION,
        "native_index_version": parent_cfg.data.cache_version,
        "native_index_sha256": index_sha,
        "holdout_sha256": holdout_sha,
        "historical_v2_holdout_sha256": parent_cls.HOLDOUT,
        "allocator": "scipy_highs_milp",
        "allocator_objective": round(float(alloc_obj), 8),
        "protocol": {
            "kind": "burst_grouped_milp_70_15_15",
            "max_frame_gap": MAX_FRAME_GAP,
            "same_day_near_dup_distance": SAME_DAY_NEAR_DUP_DISTANCE,
            "perceptual_hash": "64-bit DCT perceptual hash (cv2.dct 32x32 -> 8x8 median)",
            "exact_dup_distance": 0,
            "min_per_class_partition": MIN_PER_CLASS_PARTITION,
            "min_train_class_fraction": MIN_TRAIN_CLASS_FRACTION,
            "requested_ratios": dict(REQUESTED_RATIOS),
            "requested_counts": {
                "train": TARGET_TRAIN,
                "val": TARGET_VAL,
                "test": TARGET_TEST,
            },
            "actual_counts": dict(summary["samples"]),
            "actual_ratios": dict(summary["actual_ratios"]),
            "milp_weights": dict(MILP_WEIGHTS),
            "ignore_predictions": True,
        },
        "labels": vocabulary(),
        "counts": counts,
        "mapping": mapping,
        "groups": dict(sorted(groups.items())),
        "dev_waves": dev_waves,
        "audit": {
            **summary,
            **crossing,
            "quarantined_excluded": len(quarantined_ids),
            "eligible_total": len(eligible_ids),
            "total_burst_supergroups": len(ordered_groups),
            "near_pairs_sha256": file_hash(pairs_path),
            "eligible_near_pairs": len(near_pairs),
            "cross_partition_groups": 0,
            "annotated_total": len(annotated),
            "annotated_partitions": dict(sorted(ann_parts.items())),
            "annotated_note": (
                "Historical preprocessing-audit references (200 segmentation calibration + 64 crop "
                "validation boxes) overlap the internal test partition; this split is an internal "
                "grouped benchmark, NOT a session-independent or untouched confirmatory test. "
                "Classification training uses frozen automated native_union_v1 masks exclusively."
            ),
        },
    }
    result["fingerprint"] = fingerprint(result)
    return result


def verify_pinned_split_document(
    raw_without_fp: dict[str, object],
    stored_fp: str,
    *,
    expected_pin: str = SPLIT_FINGERPRINT,
    expected_holdout: str = HOLDOUT_SHA256,
) -> str:
    """Verify full computed fingerprint against BOTH stored digest and independent code pin.

    Kept strictly separate from allocation so any tampering with train/val/test membership—even
    with unchanged counts, unchanged test IDs, and a recomputed local digest—is rejected.
    """
    computed_fp = fingerprint(raw_without_fp)
    holdout.verify(
        computed_fp == stored_fp,
        f"{SPLIT_VERSION} local fingerprint mismatch: computed={computed_fp} != stored={stored_fp}",
    )
    holdout.verify(
        computed_fp == expected_pin and stored_fp == expected_pin,
        f"{SPLIT_VERSION} pinned SPLIT_FINGERPRINT mismatch: computed={computed_fp} != pin={expected_pin}",
    )
    mapping = raw_without_fp.get("mapping")
    holdout.verify(isinstance(mapping, dict), f"{SPLIT_VERSION} missing mapping")
    test_ids = sorted(sid for sid, p in mapping.items() if p == "test")
    computed_holdout = fingerprint(test_ids)
    holdout.verify(
        computed_holdout == raw_without_fp.get("holdout_sha256")
        and computed_holdout == expected_holdout,
        f"{SPLIT_VERSION} test holdout SHA-256 mismatch: computed={computed_holdout} != pin={expected_holdout}",
    )
    return computed_fp


def split_burst_dir(root: Path) -> Path:
    return confined(Path(root).resolve(), f"data/splits/{SPLIT_VERSION}")


def publish_split_burst(
    root: Path,
    *,
    dry: bool = False,
    enforce_pin: bool = True,
) -> dict[str, object]:
    """Publish data/splits/classification_v4_burst_70_15_15/ atomically (idempotent if present)."""
    root = Path(root).resolve()
    result = generate_split_burst(root)
    if enforce_pin:
        raw_check = {k: v for k, v in result.items() if k != "fingerprint"}
        verify_pinned_split_document(raw_check, str(result["fingerprint"]))

    folder = split_burst_dir(root)
    table = [
        {"sample_id": sid, "partition": part, "group": result["groups"][sid]}
        for sid, part in result["mapping"].items()
    ]
    existing = folder.is_dir() and (folder / "split.json").is_file()
    if existing:
        saved = json.loads((folder / "split.json").read_text())
        saved_fp = str(saved.get("fingerprint", ""))
        saved_no_fp = {k: v for k, v in saved.items() if k != "fingerprint"}
        if enforce_pin:
            verify_pinned_split_document(saved_no_fp, saved_fp)
        holdout.verify(
            saved_fp == result["fingerprint"]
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
                        "previous_v4_archive": PREVIOUS_V4_ARCHIVE,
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
    """Load and pin-verify classification_v4_burst_70_15_15 + verified native_union_v1 index.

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
                f"burst-grouped split {SPLIT_VERSION} not found at {folder}; "
                "call publish_split_burst(root)"
            )

    rows, _, manifest_sha, parent_fp = read_split(root, parent_cfg)
    holdout.verify(parent_fp == PARENT_FINGERPRINT, "parent classification_v2 fingerprint mismatch")
    index = load_index(root, parent_cfg)
    index_sha = fingerprint(index)
    holdout.verify(index_sha == NATIVE_INDEX_SHA256, "native_union_v1 index SHA-256 mismatch")

    raw = json.loads((folder / "split.json").read_text())
    stored_fp = str(raw.pop("fingerprint", ""))
    verified_fp = verify_pinned_split_document(raw, stored_fp)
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
    test_ids = {sid for sid, p in mapping.items() if p == "test"}
    holdout.verify(
        not (set(dev_waves) & test_ids),
        f"{SPLIT_VERSION} dev_waves leaked test IDs",
    )
    holdout.verify(
        all(sid in index["records"] for sid in mapping),
        f"{SPLIT_VERSION} contains ID missing from verified native_union_v1 index",
    )
    gparts: dict[str, set[str]] = defaultdict(set)
    for sid, part in mapping.items():
        gparts[groups[sid]].add(part)
    holdout.verify(
        len(gparts) == TARGET_GROUPS and all(len(ps) == 1 for ps in gparts.values()),
        f"{SPLIT_VERSION} burst super-group integrity violation",
    )
    validate(rows, mapping)
    return rows, mapping, groups, dev_waves, index, manifest_sha, verified_fp, raw["audit"]


def format_split_burst_report(info: dict[str, object]) -> str:
    """Human-readable audit summary for classification_v4_burst_70_15_15."""
    audit = info["audit"]
    vl = audit["val_leakage_audit"]
    tl = audit["test_leakage_audit"]
    ph = audit["cross_partition_dct_phash_le4"]
    adj = audit["adjacent_same_class_frame_edges_crossing"]
    req = audit["requested_ratios"]
    act = audit["actual_ratios"]
    lines = [
        f"Split: {info['version']} (pinned fingerprint={info['fingerprint']})",
        f"Parent manifest/protocol: {PARENT_VERSION} (fingerprint={info['parent_fingerprint']})",
        f"Prior v4 archive: {PREVIOUS_V4_ARCHIVE['version']} ({PREVIOUS_V4_ARCHIVE['fingerprint'][:12]}...) at {PREVIOUS_V4_ARCHIVE['archived_path']}",
        f"Internal test holdout SHA-256: {info['holdout_sha256']} (internal grouped split; not untouched/session-independent)",
        f"Native index SHA-256: {info['native_index_sha256']}",
        (
            f"Requested ratios: train={req['train']:.2%} val={req['val']:.2%} test={req['test']:.2%} | "
            f"Actual: train={audit['samples']['train']} ({act['train']:.2%}), "
            f"val={audit['samples']['val']} ({act['val']:.2%}), "
            f"test={audit['samples']['test']} ({act['test']:.2%}) "
            f"[eligible={audit['eligible_total']}, quarantined_excluded={audit['quarantined_excluded']}]"
        ),
        (
            f"Burst super-groups ({audit['total_burst_supergroups']} total): "
            f"train={audit['distinct_groups']['train']} val={audit['distinct_groups']['val']} "
            f"test={audit['distinct_groups']['test']} (cross_partition={audit['cross_partition_groups']})"
        ),
        (
            f"Direct crossing counts: byte_dups={audit['cross_partition_byte_dups']}, "
            f"pixel_dups={audit['cross_partition_pixel_dups']}, "
            f"dct_phash_d0={audit['cross_partition_dct_phash_d0']}, "
            f"dct_phash_le4={ph['total']} "
            f"(same_cls_same_day={ph['same_class_same_day']}, "
            f"same_cls_cross_day={ph['same_class_cross_day']}, "
            f"cross_cls={ph['cross_class_total']})"
        ),
        (
            f"Adjacent same-class frame edges (|dIMG|<=1) crossing: "
            f"same_day={adj['same_calendar_day']}, all_days={adj['all_days']}"
        ),
        (
            f"Val vs train adjacency: same_day_adj1={vl['same_day_train_adj1_frames']}/{vl['samples']}, "
            f"all_day_adj1={vl['all_day_train_adj1_frames']}/{vl['samples']}, "
            f"diff_calendar_day={vl['different_calendar_day_from_train']}/{vl['samples']} "
            f"({vl['different_calendar_day_frac']:.1%})"
        ),
        (
            f"Test vs train adjacency: same_day_adj1={tl['same_day_train_adj1_frames']}/{tl['samples']}, "
            f"all_day_adj1={tl['all_day_train_adj1_frames']}/{tl['samples']}, "
            f"diff_calendar_day={tl['different_calendar_day_from_train']}/{tl['samples']} "
            f"({tl['different_calendar_day_frac']:.1%})"
        ),
        f"Historical 264 preprocessing references by partition: {audit['annotated_partitions']}",
        f"Single-group classes: {audit['single_group_classes']}",
        f"Missing waves by partition: {audit['missing_waves_by_partition']}",
        (
            f"Counts by class (0..7): train={audit['partition_counts_by_class']['train']} "
            f"val={audit['partition_counts_by_class']['val']} "
            f"test={audit['partition_counts_by_class']['test']}"
        ),
        (
            f"Groups by class (0..7): train={audit['partition_groups_per_class']['train']} "
            f"val={audit['partition_groups_per_class']['val']} "
            f"test={audit['partition_groups_per_class']['test']}"
        ),
        f"Wave totals by partition: {audit['partition_wave_totals']}",
    ]
    return "\n".join(lines)


__all__ = [
    "EARLY_MONTHS",
    "EXPECTED_ANNOTATED",
    "EXPECTED_NEAR_PAIRS",
    "HOLDOUT_SHA256",
    "LATE_MONTHS",
    "MAX_FRAME_GAP",
    "MILP_WEIGHTS",
    "MIN_PER_CLASS_PARTITION",
    "MIN_TRAIN_CLASS_FRACTION",
    "NATIVE_INDEX_SHA256",
    "PARENT_FINGERPRINT",
    "PARENT_VERSION",
    "PREVIOUS_V4_ARCHIVE",
    "REQUESTED_RATIOS",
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
    "verify_pinned_split_document",
]
