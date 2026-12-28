"""Fixed 7-model final family freeze, plan-bound authorization, official test eval, and aggregate stats."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from seedra.data import holdout
from seedra.evaluation.metrics import calibration, classification
from seedra.evaluation.receipts import cached, final_payload, verified_run
from seedra.evaluation.suite import schedule
from seedra.models.classifier import Classifier
from seedra.schema import ATTRS, confined, file_hash, fingerprint
from seedra.training import runs

from .diagnostics import group_bootstrap_with_absent
from .spec import (
    ANCHORS,
    FINAL_PRIMARY_CONTRASTS,
    FINAL_ROLE_ORDER,
    FINAL_SECONDARY_CONTRASTS,
    inspect_confirmatory_state,
    study_plan_hash,
)
from .trainer import append_event, validate_robustness_receipt, verify_standalone_rgb


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def freeze_paths(root: Path) -> tuple[Path, Path]:
    base = confined(root, "outputs/robustness")
    return confined(base, "final_family_freeze.json"), confined(
        base, "final_family_freeze.sha256.json"
    )


def freeze_final_family(
    root: Path,
    run_ids_by_role: dict[str, str],
    val_dirs_by_role: dict[str, str],
    *,
    plan_hash: str | None = None,
    check_anchors: bool = True,
    expected_split_fp: str | None = None,
    expected_holdout_fp: str | None = None,
    expected_val_count: int | None = 505,
    expected_seed: int = 42,
) -> dict[str, object]:
    """Validate and immutably freeze all 7 final roles before any official registration."""
    root = Path(root).resolve()
    if set(run_ids_by_role) != set(FINAL_ROLE_ORDER):
        missing = sorted(set(FINAL_ROLE_ORDER) - set(run_ids_by_role))
        extra = sorted(set(run_ids_by_role) - set(FINAL_ROLE_ORDER))
        raise ValueError(
            f"final family must contain exact 7 roles {list(FINAL_ROLE_ORDER)}; "
            f"missing={missing}, extra={extra}"
        )
    ordered_ids = [run_ids_by_role[r] for r in FINAL_ROLE_ORDER]
    if len(set(ordered_ids)) != len(FINAL_ROLE_ORDER):
        raise ValueError("duplicate run ID across final roles")

    f_path, sha_path = freeze_paths(root)
    members = []
    seen_split = expected_split_fp or (str(ANCHORS["split_fingerprint"]) if check_anchors else None)
    seen_holdout = expected_holdout_fp or (
        str(ANCHORS["holdout_fingerprint"]) if check_anchors else None
    )
    p_hash = plan_hash or study_plan_hash(root)

    for role in FINAL_ROLE_ORDER:
        rid = run_ids_by_role[role]
        run_dir, meta, cfg, _, mapping = verified_run(root, rid)
        if cfg.training.seed != expected_seed:
            raise ValueError(f"role {role} ({rid}) seed {cfg.training.seed} != {expected_seed}")
        best_path = runs.verified_checkpoint(root, meta, "best")
        best_sha = file_hash(best_path)
        split_fp = meta["identity"]["split"]
        holdout_fp = fingerprint(sorted(i for i, p in mapping.items() if p == "test"))
        if seen_split is None:
            seen_split = split_fp
        if seen_holdout is None:
            seen_holdout = holdout_fp
        if split_fp != seen_split or holdout_fp != seen_holdout:
            raise ValueError(f"role {role} ({rid}) split/holdout mismatch")

        if check_anchors and role in ("S0", "S1"):
            anchor = ANCHORS[role]
            if rid != anchor["run_id"] or best_sha != anchor["best_sha256"]:
                raise ValueError(f"anchor mismatch for {role}: {rid}")
        elif check_anchors:
            validate_robustness_receipt(
                run_dir,
                expected_arm_id=f"orig_{role}",
                expected_split_hash=split_fp,
            )

        val_rel = val_dirs_by_role[role]
        _, val_info, _, val_records = cached(root, val_rel, role="best")
        if val_info["run_id"] != rid or val_info["checkpoint_sha256"] != best_sha:
            raise ValueError(f"validation receipt mismatch for {role} ({rid})")
        if expected_val_count is not None and len(val_records) != expected_val_count:
            raise ValueError(f"role {role} val count {len(val_records)} != {expected_val_count}")

        # Reload check on official inference graph.
        model = Classifier(cfg, restore=True).eval()
        runs.load_checkpoint(root, meta, "best", model)
        n_params = sum(p.numel() for p in model.parameters())
        rgb_check = None
        if role in ("R0", "R2", "R7"):
            rgb_check = verify_standalone_rgb(best_path, cfg, device="cpu")

        members.append(
            {
                "role": role,
                "run_id": rid,
                "source": "reused_anchor" if role in ("S0", "S1") else "fresh_original_fit",
                "checkpoint": "best",
                "checkpoint_sha256": best_sha,
                "analysis_policy": "raw_only",
                "seed": cfg.training.seed,
                "split": split_fp,
                "holdout": holdout_fp,
                "variant": cfg.model.variant,
                "view": cfg.data.view,
                "remove": list(cfg.model.remove),
                "validation_dir": val_rel,
                "validation_samples": len(val_records),
                "validation_predictions_sha256": val_info["predictions_sha256"],
                "parameters": n_params,
                "standalone_rgb_check": rgb_check,
            }
        )

    freeze_doc = {
        "schema": 1,
        "protocol_name": "seedra_robustness_7model_raw_only_v1",
        "study_plan_hash": p_hash,
        "split": seen_split,
        "holdout": seen_holdout,
        "analysis_policy": "raw_only",
        "checkpoint": "best",
        "roles": members,
    }
    freeze_fp = fingerprint(freeze_doc)
    freeze_doc["fingerprint"] = freeze_fp

    if f_path.exists():
        existing = json.loads(f_path.read_text())
        if existing.get("fingerprint") != freeze_fp:
            raise ValueError(
                "existing final_family_freeze.json differs from current checkpoints; "
                "refusing to overwrite a frozen final family"
            )
        return existing

    f_path.parent.mkdir(parents=True, exist_ok=True)
    runs.put_json(f_path, freeze_doc)
    runs.put_json(sha_path, {"sha256": file_hash(f_path), "fingerprint": freeze_fp})
    append_event(root, {"event": "final_family_frozen", "fingerprint": freeze_fp, "count": 7})
    return freeze_doc


def load_final_freeze(root: Path) -> dict[str, object]:
    f_path, sha_path = freeze_paths(root)
    if not f_path.is_file() or not sha_path.is_file():
        raise ValueError("final family freeze receipt missing")
    rec = json.loads(sha_path.read_text())
    if file_hash(f_path) != rec.get("sha256"):
        raise ValueError("final family freeze digest mismatch")
    doc = json.loads(f_path.read_text())
    fp = doc.pop("fingerprint")
    if fingerprint(doc) != fp or fp != rec.get("fingerprint"):
        raise ValueError("final family freeze fingerprint mismatch")
    doc["fingerprint"] = fp
    return doc


def _intent_path(root: Path) -> Path:
    return confined(root, "outputs/robustness/authorization_intent.json")


def _record_or_verify_auth_intent(root: Path, plan_hash: str, freeze_fp: str) -> dict[str, object]:
    """Persist time-stamped authorization intent bound to exact plan hash and freeze receipt."""
    path = _intent_path(root)
    expected_core = {
        "schema": 1,
        "flag": "--authorize-test",
        "study_plan_hash": plan_hash,
        "final_family_freeze_fingerprint": freeze_fp,
        "analysis_policy": "raw_only",
        "protocol_closed": True,
    }
    if path.is_file():
        existing = json.loads(path.read_text())
        for k, v in expected_core.items():
            if existing.get(k) != v:
                raise ValueError(
                    f"authorization_intent.json mismatch on {k}: "
                    f"stored={existing.get(k)!r} != current={v!r}"
                )
        return existing
    doc = {**expected_core, "authorized_at": _utc()}
    runs.put_json(path, doc)
    append_event(
        root,
        {"event": "authorization_intent_recorded", "plan_hash": plan_hash, "freeze": freeze_fp},
    )
    return doc


def _aggregate_final_results(
    root: Path,
    freeze_doc: dict[str, object],
    *,
    expected_test_count: int = 758,
) -> dict[str, object]:
    """Read verified staged/published final payloads via official API and compute aggregates ONLY."""
    members = freeze_doc["roles"]
    role_of_id = {m["run_id"]: m["role"] for m in members}
    ids_in_order = [m["run_id"] for m in members]

    # Verify ledger invariants strictly before aggregation.
    with holdout.protocol_lock(root):
        plans, events = holdout.protocol_state(root)
    if len(plans) != 7 or {p["run_id"] for p in plans} != set(ids_in_order):
        raise ValueError("allowlist does not match exact 7-model final family")
    if len(events) != 7 or {e["run_id"] for e in events} != set(ids_in_order):
        raise ValueError("access ledger does not have exactly one event per final model")
    family_hashes = {e["family_sha256"] for e in events}
    if len(family_hashes) != 1:
        raise ValueError("mixed family_sha256 values in access ledger")

    _, _, cfg0, _, _ = verified_run(root, ids_in_order[0])
    split_doc = json.loads(
        confined(root, f"data/splits/{cfg0.data.split_version}/split.json").read_text()
    )
    groups_map = split_doc.get("groups", {})

    per_model: dict[str, object] = {}
    preds_by_role: dict[str, np.ndarray] = {}
    probs_by_role: dict[str, np.ndarray] = {}
    truth_ref: np.ndarray | None = None
    id_ref: list[str] | None = None
    group_ref: list[str] | None = None

    for m in members:
        role = m["role"]
        rid = m["run_id"]
        dest, _, _, records = final_payload(root, rid, "best", authorize_test=True)
        if len(records) != expected_test_count:
            raise ValueError(
                f"role {role} has {len(records)} test predictions, expected {expected_test_count}"
            )
        sorted_recs = sorted(records, key=lambda r: r["sample_id"])
        rec_ids = [r["sample_id"] for r in sorted_recs]
        y = np.array([r["truth"] for r in sorted_recs], dtype=int)
        p = np.array([r["prediction"] for r in sorted_recs], dtype=int)
        prob = np.array([r["probability"] for r in sorted_recs], dtype=np.float64)
        g_list = [groups_map.get(s, s) for s in rec_ids]

        if id_ref is None:
            id_ref, truth_ref, group_ref = rec_ids, y, g_list
        elif rec_ids != id_ref or not np.array_equal(y, truth_ref):
            raise ValueError(f"test cohort alignment mismatch for {role}")

        preds_by_role[role] = p
        probs_by_role[role] = prob
        cls_m = classification(y.tolist(), p.tolist(), 8)
        cal_m = calibration(y, prob)
        boot = group_bootstrap_with_absent(y, p, g_list)
        attr_acc = {
            a: float(np.mean(((y >> shift) & 1) == ((p >> shift) & 1)))
            for a, shift in zip(ATTRS, (2, 1, 0))
        }
        g_counts = Counter(g_list)
        largest_5 = sorted(g_counts, key=lambda k: (-g_counts[k], k))[:5]
        keep_idx = np.array([g not in largest_5 for g in g_list], dtype=bool)
        sens_5 = (
            classification(y[keep_idx].tolist(), p[keep_idx].tolist(), 8)
            if keep_idx.any()
            else None
        )
        fb_count = sum(1 for r in sorted_recs if r.get("fallback"))

        eval_info = json.loads(confined(dest, "evaluation.json").read_text())
        per_model[role] = {
            "role": role,
            "run_id": rid,
            "source": m["source"],
            "variant": m["variant"],
            "view": m["view"],
            "remove": m["remove"],
            "parameters": m["parameters"],
            "checkpoint_sha256": m["checkpoint_sha256"],
            "evaluation_sha256": file_hash(confined(dest, "evaluation.json")),
            "metrics_sha256": eval_info.get("metrics_sha256"),
            "predictions_sha256": eval_info.get("predictions_sha256"),
            "samples": len(sorted_recs),
            "fallbacks": fb_count,
            "joint": cls_m,
            "calibration": cal_m,
            "group_interval": boot,
            "attribute_accuracy": attr_acc,
            "largest_five_group_sensitivity": {
                "excluded_group_sizes": [g_counts[g] for g in largest_5],
                "retained": int(keep_idx.sum()),
                "metrics": sens_5,
            },
            "profile": eval_info.get("profile"),
            "inference_seconds": eval_info.get("seconds"),
        }

    assert truth_ref is not None and group_ref is not None
    idx = np.arange(len(truth_ref))
    oh = np.eye(8)[truth_ref]

    def _contrast(right_role: str, left_role: str) -> dict[str, object]:
        pl, pr = preds_by_role[left_role], preds_by_role[right_role]
        probl, probr = probs_by_role[left_role], probs_by_role[right_role]
        nll_l = -np.log(np.clip(probl[idx, truth_ref], 1e-15, 1.0))
        nll_r = -np.log(np.clip(probr[idx, truth_ref], 1e-15, 1.0))
        br_l = np.sum((oh - probl) ** 2, axis=1)
        br_r = np.sum((oh - probr) ** 2, axis=1)
        return {
            "right": right_role,
            "left": left_role,
            "direction": f"{right_role} minus {left_role}",
            **group_bootstrap_with_absent(
                truth_ref,
                pl,
                group_ref,
                preds_right=pr,
                nll_pair=(nll_l, nll_r),
                brier_pair=(br_l, br_r),
            ),
        }

    primary_contrasts = {f"{r}-{l}": _contrast(r, l) for r, l in FINAL_PRIMARY_CONTRASTS}
    secondary_contrasts = {f"{r}-{l}": _contrast(r, l) for r, l in FINAL_SECONDARY_CONTRASTS}

    doc = {
        "schema": 1,
        "cohort": "official_final_test_758",
        "family_sha256": next(iter(family_hashes)),
        "final_family_freeze_fingerprint": freeze_doc["fingerprint"],
        "holdout_fingerprint": freeze_doc["holdout"],
        "split_fingerprint": freeze_doc["split"],
        "samples": len(truth_ref),
        "role_to_run_id": {v: k for k, v in role_of_id.items()},
        "models": per_model,
        "primary_contrasts": primary_contrasts,
        "secondary_contrasts": secondary_contrasts,
        "caveats": [
            "Single training seed (42) per model; intervals reflect whole-similarity-group resampling only, not training-seed or acquisition-session variability.",
            "The 758-image held-out test set evaluates generalization on the grouped split, not a new-camera, new-supplier, or future-session replication.",
            "Per-image final test records and original test IDs are kept strictly local and excluded from the review ZIP.",
        ],
    }
    out_path = confined(root, "outputs/robustness/final_test_aggregates.json")
    runs.put_json(out_path, doc)
    return doc


def run_authorized_final_evaluation(
    root: Path,
    freeze_doc: dict[str, object],
    *,
    authorize_test: bool = False,
    dry_run: bool = False,
    expected_test_count: int = 758,
) -> dict[str, object]:
    """Preview or execute authorized 7-model final registration and official evaluation."""
    root = Path(root).resolve()
    members = freeze_doc["roles"]
    ordered_ids = [m["run_id"] for m in members]
    expected_set = set(ordered_ids)

    conf = inspect_confirmatory_state(root, expected_run_ids=expected_set)
    if conf["status"] == "conflict_or_consumed":
        return {
            "status": "blocked_confirmatory_closed",
            "reason": conf["reason"],
            "confirmatory": conf,
        }

    # Preview intents for all 7 via official API (never writes).
    previews = [
        holdout.allow_checkpoint(root, rid, "best", authorize=False, policy="raw_only")
        for rid in ordered_ids
    ]
    if not authorize_test or dry_run:
        return {
            "status": "preview_only",
            "authorized": False,
            "notice": (
                "Passing --authorize-test registers all 7 roles with raw_only policy, "
                "consumes the single holdout access per checkpoint, and CLOSES this protocol to additional models."
            ),
            "confirmatory": conf,
            "intents": [p["intent"] for p in previews],
        }

    # Verify or persist time-stamped plan-bound authorization intent.
    _record_or_verify_auth_intent(
        root, str(freeze_doc["study_plan_hash"]), str(freeze_doc["fingerprint"])
    )

    # Register every role before any inference.
    with holdout.protocol_lock(root):
        existing_plans, existing_events = holdout.protocol_state(root)
    existing_ids = {p["run_id"] for p in existing_plans}
    for m, prev in zip(members, previews, strict=True):
        rid = m["run_id"]
        if prev["intent"]["checkpoint_sha256"] != m["checkpoint_sha256"]:
            raise ValueError(f"checkpoint digest drifted after freeze for {m['role']} ({rid})")
        if rid not in existing_ids:
            if existing_events:
                raise ValueError("cannot register new checkpoint after first test access")
            holdout.allow_checkpoint(root, rid, "best", authorize=True, policy="raw_only")

    # Verify the ENTIRE allowlist matches our exact 7 intents before first inference.
    with holdout.protocol_lock(root):
        plans, _ = holdout.protocol_state(root)
    expected_intents = [p["intent"] for p in previews]
    if len(plans) != 7 or sorted(fingerprint(p) for p in plans) != sorted(
        fingerprint(e) for e in expected_intents
    ):
        raise ValueError("registered allowlist does not match exact frozen 7-model intents")

    # Run official schedule (uses recover_test automatically for already-consumed staged events;
    # halts cleanly without retry if access was consumed without complete staging).
    schedule_out = schedule(root, "final", ordered_ids, execute=True, authorize_test=True)
    agg = _aggregate_final_results(root, freeze_doc, expected_test_count=expected_test_count)
    append_event(root, {"event": "final_evaluation_completed", "models": len(agg["models"])})
    return {"status": "completed", "schedule": schedule_out, "aggregates": agg}
