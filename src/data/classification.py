"""Metadata-only, deterministic group migration from the original sealed cohort."""

import json
from collections import Counter, defaultdict

from ..config import load
from ..schema import canonical, confined, file_hash, fingerprint, vocabulary
from . import holdout
from .manifest import bundle, manifest_dir, write_csv
from .splits import PARTS, read_split, split_dir, validate

VERSION = "classification_v2"
SEED = 20261215
IDENTITY = "23fb2b5abf290909bec218485938e75151d1e3679cdccb092dcc653f52e267e7"
HOLDOUT = "91f2252fe1503a820ea0805625cd6f0e27b098dd614f0c159896dc276f7fbb90"
PARENT = "c2c9f8f7999f3386e4de81e03f8eb20eb8dc695618c459a708f96384b445e918"


def quotas(counts, n):
    """Hamilton apportionment with joint vocabulary order breaking exact ties."""
    total = sum(counts.values())
    result = Counter({j: count * n // total for j, count in counts.items()})
    order = sorted(counts, key=lambda j: (-(counts[j] * n % total), j))
    result.update(order[: n - sum(result.values())])
    return result


def select(pool, labels, groups, target, domain):
    """Approximate the multi-member class mix, then fill the exact quotas with singletons."""
    units = defaultdict(list)
    for sid in pool:
        units[groups[sid]].append(sid)

    def rank(g):
        return fingerprint([VERSION, SEED, domain, g])

    multi = sorted((g for g in units if len(units[g]) > 1), key=lambda g: (-len(units[g]), rank(g)))
    totals = Counter(labels[i] for i in pool)
    repeated = Counter(labels[i] for g in multi for i in units[g])
    selected = set()
    counts = Counter()
    for g in multi:
        delta = Counter(labels[i] for i in units[g])
        # Integer comparison of squared deviations from target[j]*repeated[j]/totals[j].
        change = sum(
            (2 * (counts[j] * totals[j] - target[j] * repeated[j]) * d + d * d * totals[j])
            for j, d in delta.items()
        )
        if change < 0 and all(counts[j] + d <= target[j] for j, d in delta.items()):
            selected.update(units[g])
            counts.update(delta)
    for g in sorted((g for g in units if len(units[g]) == 1), key=rank):
        sid = units[g][0]
        j = labels[sid]
        if counts[j] < target[j]:
            selected.add(sid)
            counts[j] += 1
    holdout.verify(counts == target, "insufficient singleton capacity for exact class quotas")
    return selected


def generate(root, cfg):
    from ..crop import study
    from ..crop.evidence import historical

    old = load(root, experiment="configs/experiments/development.yaml")
    rows, previous, manifest, parent = read_split(root, old)
    original = json.loads((split_dir(root, old) / "split.json").read_text())
    groups = original["groups"]
    holdout.verify(parent == PARENT and groups.keys() == previous.keys(), "historical split")
    holdout.verify(
        cfg.data.split_version == VERSION
        and cfg.split.model_dump() == dict(old.split.model_dump(), seed=SEED, val=0.10, test=0.15),
        "classification protocol",
    )
    _, index, _ = historical(root)
    folder, boxes, _, _ = study.load(root)
    sealed = json.loads((folder / "sealed.json").read_text())
    holdout.verify(
        sealed["cohort"] == fingerprint(boxes)
        and set(sealed["references"]) == {c["id"] for c in boxes["cases"]},
        "box references",
    )
    annotated = {c["id"] for c in index["cases"]} | set(sealed["references"])
    protected = {groups[i] for i in annotated}
    prior = {i for i, p in previous.items() if p == "test"}
    holdout.verify(
        len(annotated) == 264 and not protected.intersection(groups[i] for i in prior),
        "protected groups",
    )
    labels = {r["sample_id"]: r["joint"] for r in rows if r["eligible"]}
    totals = Counter(labels.values())
    test = select(prior, labels, groups, quotas(totals, 758), "test")
    val = select(labels.keys() - test, labels, groups, quotas(totals, 505), "val")
    mapping = {i: "test" if i in test else "val" if i in val else "train" for i in sorted(labels)}
    counts = validate(rows, mapping)
    holdout.verify(
        test < prior and not protected.intersection(groups[i] for i in test), "holdout ancestry"
    )
    group_parts = defaultdict(set)
    for i, p in mapping.items():
        group_parts[groups[i]].add(p)
    holdout.verify(all(len(parts) == 1 for parts in group_parts.values()), "split cuts a component")
    pairs = manifest_dir(root, cfg) / "near_pairs.csv"
    eligible = [
        (p["first"], p["second"])
        for p in holdout.table(pairs)
        if p["first"] in labels and p["second"] in labels
    ]
    holdout.verify(
        len(eligible) == 648
        and all(groups[a] == groups[b] and mapping[a] == mapping[b] for a, b in eligible),
        "eligible near pairs",
    )
    return {
        "algorithm": 3,
        "parent": parent,
        "manifest": manifest,
        "partition_sha256": holdout.PARTITION,
        "protocol": cfg.split.model_dump(),
        "labels": vocabulary(),
        "counts": counts,
        "mapping": mapping,
        "groups": groups,
        "holdout_sha256": fingerprint(sorted(test)),
        "audit": {
            "near_pairs_sha256": file_hash(pairs),
            "eligible_pairs": len(eligible),
            "cross_partition_groups": 0,
            "protected_ids": len(annotated),
            "protected_groups": len(protected),
            "annotation_ids_sha256": fingerprint(sorted(annotated)),
            "annotation_partitions": dict(Counter(mapping[i] for i in annotated)),
            "released": dict(Counter(mapping[i] for i in prior - test)),
            "groups": {p: len({groups[i] for i, v in mapping.items() if v == p}) for p in PARTS},
            "groups_per_class": {
                p: [
                    len({groups[i] for i, v in mapping.items() if v == p and labels[i] == j})
                    for j in range(8)
                ]
                for p in PARTS
            },
        },
    }


def freeze(root, cfg, dry=False):
    result = generate(root, cfg)
    result["fingerprint"] = fingerprint(result)
    holdout.verify(
        result["fingerprint"] == IDENTITY and result["holdout_sha256"] == HOLDOUT,
        "pinned migration",
    )
    folder = split_dir(root, cfg)
    table = [
        {"sample_id": i, "partition": p, "group": result["groups"][i]}
        for i, p in result["mapping"].items()
    ]
    existing = folder.exists()
    if existing:
        holdout.verify(
            file_hash(folder / "split.json") == fingerprint(result)
            and holdout.table(folder / "split.csv") == table,
            "published classification split",
        )
    elif not dry:
        ledger = confined(root, "outputs/confirmatory/access.jsonl")
        if ledger.exists() and ledger.read_text().strip():
            raise ValueError("confirmatory access predates migration, review ledger")
        with bundle(folder) as stage:
            (stage / "split.json").write_text(canonical(result))
            write_csv(stage / "split.csv", table)
    return {
        "destination": str(folder),
        "writes": not existing and not dry,
        "published": folder.exists(),
        "samples": dict(Counter(result["mapping"].values())),
        **{k: v for k, v in result.items() if k not in ("mapping", "groups", "labels")},
    }
