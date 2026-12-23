"""Collect completed development runs by exact matrix identity. Never dispatch training."""

import csv
import io
from collections import defaultdict
from statistics import mean, stdev

from ..schema import confined, fingerprint, publish, publish_json
from ..training.matrix import matrix, status
from .metrics import summarize
from .receipts import cached


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    results = []
    for samples in groups.values():
        seeds = sorted(r["seed"] for r in samples)
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate seed for one configuration")
        result = {
            k: samples[0][k] for k in ("arm", "model", "variant", "view", "resolution", "label")
        }
        result["seeds"] = ",".join(map(str, seeds))
        for key in ("accuracy", "macro_f1", "ece", "nll", "brier", "entropy", "aurc"):
            values = [r[key] for r in samples]
            result[key + "_mean"] = mean(values)
            result[key + "_sd"] = stdev(values) if len(values) > 1 else None
        results.append(result)
    return results


def collect(root, menu, stages, labels, execute=False):
    planned = matrix(root, menu, labels=labels)["runs"]
    jobs = [r for r in planned if not stages or r["stage"] in stages]
    if (
        not jobs
        or set(stages) - {r["stage"] for r in jobs}
        or set(labels) - {r["label"] for r in jobs}
    ):
        raise ValueError("unknown stage or row label")
    matches = defaultdict(list)
    for r in status(root):
        if r["status"] == "completed":
            matches[r["fingerprint"]].append(r["id"])
    plan = [
        {"label": r["label"], "seed": r["seed"], "completed": matches[r["fingerprint"]]}
        for r in jobs
    ]
    if not execute:
        return {"planned": plan, "partition": "val", "writes": False}
    if any(len(row["completed"]) != 1 for row in plan):
        raise ValueError("require one completed run per matrix row and seed, inspect dry run")
    # Hard-code the raw validation operations. Never consume a mutable postprocess spec here.
    from .suite import Schedule, run_schedule

    ids = [r["completed"][0] for r in plan]
    results = run_schedule(root, Schedule(operations=["curves", "validation"]), ids, True, False)
    paths = {r["id"]: r["result"] for r in results if r["operation"] == "validation"}
    rows = []
    for job, rid in zip(jobs, ids, strict=True):
        _, meta, cfg, data = cached(root, paths[rid], role="best")
        if meta["partition"] != "val" or cfg.model_dump() != job["configuration"]:
            raise ValueError("unexpected evaluation identity")
        selected = [r for r in data if r["analysis_role"] == "selection"]
        metrics = summarize(selected, cfg)
        joint = metrics["joint"]
        cal = joint["calibration"]
        arm = cfg.model_dump()
        del arm["training"]["seed"]
        rows.append(
            {
                **{
                    k: job[k]
                    for k in ("label", "stage", "model", "variant", "view", "resolution", "seed")
                },
                "arm": fingerprint(arm),
                "run_id": rid,
                "evaluation": paths[rid],
                "checkpoint": meta["checkpoint_sha256"],
                "split": meta["split"],
                "predictions": meta["predictions_sha256"],
                "samples": len(selected),
                "accuracy": joint["accuracy"],
                "joint_accuracy_goal_0_90": joint["accuracy"] >= 0.90,
                "macro_f1": joint["macro_f1_all"],
                "entropy": cal["mean_predictive_entropy"],
                **{k: cal[k] for k in ("ece", "nll", "brier", "aurc")},
                **{
                    k + "_accuracy": v["from_joint"]["accuracy"]
                    for k, v in metrics["attributes"].items()
                },
            }
        )
    path = confined(root, "outputs/reports/stages/" + fingerprint(rows)[:16])
    summaries = aggregate(rows)
    for name, values in (("runs", rows), ("arms", summaries)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
        publish(path / (name + ".csv"), lambda f, buf=buf: f.write(buf.getvalue().encode()))
    summary = {"runs": rows, "arms": summaries}
    if all(len(a["seeds"].split(",")) == 1 for a in summaries):
        summary["seed_policy"] = "single training seed per arm; no training-seed stability claim"
    publish_json(path / "summary.json", summary)
    return {"output": str(path), "evaluations": paths, "arms": len(summaries)}
