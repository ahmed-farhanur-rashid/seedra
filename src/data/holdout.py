"""Verification and local access policy for the private confirmatory cohort."""

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

from filelock import FileLock

from ..schema import canonical, confined, file_hash, fingerprint, vocabulary
from .manifest import bundle, manifest_dir, read_manifest, write_csv

SOURCE = "b3b3dec88f02a25a055b78cb5ceb63dbcc69f366cdba3ad05ffa51c2679550f4"
PARTITION = "e9f937fd2767c162636f69d2175190faafbbec5e62c760e6f2a90bf4743ddd01"
VERSION = "development_frozen_v1"
SEED = 20261211


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(condition, what):
    if not condition:
        raise ValueError(f"frozen protocol mismatch: {what}")


def reconcile(root, cfg, evidence):
    from .splits import allocate, validate

    rows, meta = read_manifest(root, cfg)
    verify(
        meta["source_sha256"] == SOURCE and file_hash(evidence / "partition.csv") == PARTITION,
        "source or partition",
    )
    index = {r["sample_id"]: r for r in rows}
    audited = table(evidence / "manifest_audit.csv")
    verify(len(audited) == len(rows) == len(index) == 5190, "inventory size")
    verify({r["sample_id"] for r in audited} == index.keys(), "inventory IDs")
    for prior in audited:
        row = index[prior["sample_id"]]
        for k in (
            "relative_path",
            "license_status",
            "crop_type",
            "quality",
            "joint",
            "sha256",
            "pixel_sha256",
            "phash",
            "width",
            "height",
            "format",
            "exif_orientation",
            "bytes",
            "reason",
            "eligible",
        ):
            verify(str(row[k]) == prior[k], k)

    def families(groups, reviewed):
        return sorted(
            (
                g["field"],
                g["hash"],
                g["conflict"],
                sorted(m["sample_id"] if reviewed else m for m in g["members"]),
            )
            for g in groups
        )

    verify(
        families(meta["duplicates"], False)
        == families(json.loads((evidence / "duplicates.json").read_text()), True),
        "duplicate families",
    )

    def pairs(path):
        return sorted((*sorted((r["first"], r["second"])), int(r["distance"])) for r in table(path))

    near = pairs(manifest_dir(root, cfg) / "near_pairs.csv")
    verify(len(near) == 720 and near == pairs(evidence / "near_pairs.csv"), "perceptual pairs")
    partition = table(evidence / "partition.csv")
    byid = {r["sample_id"]: r["partition"] for r in partition}
    verify(
        len(byid) == len(partition) == 5050
        and set(byid) == {i for i, r in index.items() if r["eligible"]},
        "eligible coverage",
    )
    for r in partition:
        verify(
            all(
                str(index[r["sample_id"]][k]) == r[k]
                for k in ("relative_path", "joint", "license_status", "crop_type", "quality")
            ),
            "partition labels",
        )
    dev = {i for i, p in byid.items() if p == "exploratory"}
    test = {i for i, p in byid.items() if p == "confirmatory_holdout"}
    feature_ids = [r["sample_id"] for r in table(evidence / "features.csv")]
    verify(
        len(dev) == len(feature_ids) == 3788 and set(feature_ids) == dev and len(test) == 1262,
        "exploratory feature coverage",
    )
    parent = {i: i for i in byid}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in near:
        if a in parent and b in parent:
            verify(byid[a] == byid[b], "near pair crosses supplied partition")
            parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in sorted(parent):
        groups[find(i)].append(index[i])
    summary = json.loads((evidence / "partition.json").read_text())
    verify(
        len(groups) == summary["components"]
        and max(map(len, groups.values())) == summary["largest_component"],
        "components",
    )
    inner = [g for g in groups.values() if g[0]["sample_id"] in dev]
    mapping = allocate(inner, ("train", "val"), (0.8, 0.2), SEED)
    mapping.update(dict.fromkeys(test, "test"))
    counts = validate(rows, mapping)
    verify(
        all(len({mapping[r["sample_id"]] for r in g}) == 1 for g in groups.values()),
        "split cuts component",
    )
    result = {
        "algorithm": 2,
        "manifest": meta["sha256"],
        "partition_sha256": PARTITION,
        "holdout_sha256": fingerprint(sorted(test)),
        "protocol": cfg.split.model_dump(),
        "labels": vocabulary(),
        "counts": counts,
        "mapping": mapping,
        "groups": {
            r["sample_id"]: min(g, key=lambda v: v["sample_id"])["sample_id"]
            for g in groups.values()
            for r in g
        },
    }
    result["fingerprint"] = fingerprint(result)
    return result


def freeze(root, cfg):
    verify(
        cfg.data.split_version == VERSION
        and cfg.split.kind == "frozen"
        and cfg.split.seed == SEED
        and cfg.split.val == 0.2
        and cfg.split.test == 0.25,
        "fixed development config",
    )
    result = reconcile(root, cfg, confined(root, "results/audits/initial_dataset_audit"))
    dest = confined(root, "data/splits/" + VERSION)
    if dest.exists():
        verify(
            json.loads((dest / "split.json").read_text()) == json.loads(canonical(result)),
            "reproduction",
        )
    else:
        with bundle(dest) as stage:
            (stage / "split.json").write_text(canonical(result))
            write_csv(
                stage / "split.csv",
                [
                    {"sample_id": i, "partition": p, "group": result["groups"][i]}
                    for i, p in sorted(result["mapping"].items())
                ],
            )
    return {
        "counts": dict(Counter(result["mapping"].values())),
        "groups": len(set(result["groups"].values())),
        **{k: result[k] for k in ("manifest", "fingerprint", "holdout_sha256", "partition_sha256")},
    }


@dataclass(frozen=True)
class TestAccess:
    holdout: str
    event: dict


ANALYSIS = {
    "primary": ["image_weighted_joint_accuracy", "image_weighted_joint_macro_f1_all"],
    "uncertainty": "95% percentile, 1000 whole similarity-group draws, paired for contrasts",
    "sensitivity": "exclude five largest similarity groups by size then ascending group ID",
    "seeds": "report separately, then mean and sample SD within arm",
}


def protocol_lock(root):
    return FileLock(confined(root, "outputs/confirmatory/protocol.lock"))


def protocol_state(root):
    """Call under protocol_lock. Legacy records remain readable, never confer authority."""
    base = confined(root, "outputs/confirmatory")
    path = confined(base, "allowlist.json")
    ledger = confined(base, "access.jsonl")
    plans = json.loads(path.read_text()) if path.exists() else []
    events = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    if any(p.get("schema") != 2 or p.get("analysis") != ANALYSIS for p in plans):
        raise ValueError("legacy or invalid plan lacks prospective authority")
    for event in events:
        if (
            event.get("family_sha256") != fingerprint(plans)
            or not event.get("at")
            or {k: v for k, v in event.items() if k not in ("family_sha256", "at")} not in plans
        ):
            raise ValueError("legacy or changed access ledger or checkpoint family")
    return plans, events


def _intent(root, rid, role, policy, validation):
    from ..evaluation.receipts import fit_inputs, verified_fit, verified_run
    from ..training import runs

    if role not in ("best", "last") or policy not in ("raw_only", "raw_and_calibrated"):
        raise ValueError("invalid checkpoint role or analysis policy")
    if bool(validation) != (policy == "raw_and_calibrated"):
        raise ValueError("specify an exact validation evaluation only for raw_and_calibrated")
    _, meta, cfg, _, mapping = verified_run(root, rid)
    digest = file_hash(runs.verified_checkpoint(root, meta, role))
    fit = None
    if validation:
        directory, fit_cfg, _, identity = fit_inputs(root, validation)
        if (identity["run"], identity["role"], identity["checkpoint"]) != (rid, role, digest):
            raise ValueError("validation fit from wrong checkpoint or role")
        _, fit = verified_fit(directory, fit_cfg, identity)
    return {
        "schema": 2,
        "intent": "final_evaluation",
        "run_id": rid,
        "seed": cfg.training.seed,
        "checkpoint": role,
        "checkpoint_sha256": digest,
        "split": meta["identity"]["split"],
        "holdout": fingerprint(sorted(i for i, p in mapping.items() if p == "test")),
        "analysis": ANALYSIS,
        "analysis_policy": policy,
        "fit": fit,
    }


def allow_checkpoint(root, rid, role, authorize=False, *, policy="raw_only", validation=None):
    """Register each selected role before the family's first access. Preview never writes."""
    from ..training import runs

    if not authorize:
        return {"authorized": False, "intent": _intent(root, rid, role, policy, validation)}
    with protocol_lock(root):
        plans, events = protocol_state(root)
        intent = _intent(root, rid, role, policy, validation)
        if intent not in plans:
            if events:
                raise ValueError("checkpoint family frozen after first access")
            if any(p["run_id"] == rid and p["checkpoint"] == role for p in plans):
                raise ValueError("conflicting analysis policy or fit for registered checkpoint")
            if any(
                (p["split"], p["holdout"]) != (intent["split"], intent["holdout"]) for p in plans
            ):
                raise ValueError("different final cohort")
            runs.put_json(confined(root, "outputs/confirmatory/allowlist.json"), [*plans, intent])
    return {"authorized": True, "intent": intent}


def _approved(root, rid, role, calibrated=False):
    plans, events = protocol_state(root)
    selected = [p for p in plans if p["run_id"] == rid and p["checkpoint"] == role]
    if len(selected) != 1:
        raise ValueError("no approved confirmatory access for this checkpoint")
    plan = selected[0]
    if calibrated and plan["analysis_policy"] != "raw_and_calibrated":
        raise ValueError("raw_only plan excludes calibrated test reporting")
    validation = plan["fit"]["validation"] if plan["fit"] else None
    if plan != _intent(root, rid, role, plan["analysis_policy"], validation):
        raise ValueError("registered checkpoint or validation fit changed")
    consumed = [e for e in events if e["run_id"] == rid and e["checkpoint"] == role]
    if len(consumed) > 1:
        raise ValueError("duplicate access events")
    return plan, consumed[0] if consumed else None, fingerprint(plans)


def approved(root, rid, role, *, calibrated=False):
    with protocol_lock(root):
        plan, event, _ = _approved(root, rid, role, calibrated)
        return plan, event


def record_access(root, rid, checkpoint, split, holdout, role="best"):
    with protocol_lock(root):
        plan, prior, family = _approved(root, rid, role)
        if (plan["checkpoint_sha256"], plan["split"], plan["holdout"]) != (
            checkpoint,
            split,
            holdout,
        ):
            raise ValueError("no approved access for these checkpoint or partition identities")
        if prior:
            raise ValueError("confirmatory access already consumed, use report-only recovery")
        event = dict(plan, family_sha256=family, at=datetime.now(UTC).isoformat())
        with confined(root, "outputs/confirmatory/access.jsonl").open("a") as stream:
            stream.write(canonical(event) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return TestAccess(holdout, event)
