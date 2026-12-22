"""Checkpoint-driven inference and immutable report bundles."""

import json
import sys
import time
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.datasets import loader, tensor_image
from ..data.holdout import approved
from ..data.images import decode
from ..data.manifest import bundle, write_csv
from ..models.classifier import Classifier, probabilities
from ..schema import canonical, confined, file_hash, vocabulary
from ..training import runs
from ..training.engine import initialize
from .metrics import summarize
from .receipts import binding, cached, coverage, final_payload, stage_predictions, verified_run


def restore(root, rid, checkpoint="best"):
    run, meta, cfg, rows, m = verified_run(root, rid)
    initialize(cfg)
    model = Classifier(cfg, restore=True).to(cfg.training.device).eval()
    ck = runs.load_checkpoint(root, meta, checkpoint, model)
    return run, meta, cfg, rows, m, model, ck["epoch"]


def predict_batch(model, x, cfg, batch=None):
    with torch.autocast(
        cfg.training.device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
    ):
        out = (
            model(x.to(cfg.training.device), batch)
            if cfg.model.variant != "A0"
            else model(x.to(cfg.training.device))
        )
    probs = probabilities(out, cfg.model.attributes)
    result = []
    for i in range(len(x)):
        result.append(
            {
                "prediction": int(probs["prediction"][i]),
                "derived_attributes": {a: int(v[i]) for a, v in probs["derived"].items()},
                "head_predictions": {a: int(v[i].argmax()) for a, v in probs["heads"].items()},
                "probability": probs["joint"][i].tolist(),
                "marginal": {a: float(v[i]) for a, v in probs["marginal"].items()},
                "marginal_pairs": {a: v[i].tolist() for a, v in probs["marginal_pairs"].items()},
                "heads": {a: v[i].tolist() for a, v in probs["heads"].items()},
                "logits": {a: v[i].float().tolist() for a, v in out.items()},
            }
        )
    return result


def figures(dest, metrics, names):
    cm = np.array(metrics["joint"]["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.imshow(cm, cmap="Greys", vmin=0)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black"
        )
    ax.set(
        xticks=range(len(names)),
        yticks=range(len(names)),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted combination",
        ylabel="Recorded combination",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(dest / f"confusion.{ext}", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    bins = metrics["joint"]["calibration"]["bins"]
    ax.plot([0, 1], [0, 1], "--", color="0.6")
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "ko")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean maximum probability", ylabel="Observed accuracy")
    fig.savefig(dest / "reliability.svg")
    plt.close(fig)
    curve = np.asarray(metrics["joint"]["calibration"]["risk_coverage"])
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    ax.step(curve[:, 0], curve[:, 1], where="pre", color="black")
    ax.set(xlabel="Coverage", ylabel="Error rate", xlim=(0, 1), ylim=(0, 1))
    fig.savefig(dest / "risk-coverage.svg")
    plt.close(fig)

    def calibration_figures(values, suffix):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained")
        bins = values["bins"]
        axes[0].plot([0, 1], [0, 1], "--", color="0.6")
        axes[0].plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "ko")
        axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy")
        curve = np.asarray(values["risk_coverage"])
        axes[1].step(curve[:, 0], curve[:, 1], where="pre", color="black")
        axes[1].set(xlabel="Coverage", ylabel="Error rate", xlim=(0, 1), ylim=(0, 1))
        for ext in ("pdf", "svg"):
            fig.savefig(dest / f"calibration-{suffix}.{ext}")
        plt.close(fig)

    for attr, task in metrics["attributes"].items():
        calibration_figures(task["marginal_calibration"], attr + "-marginal")
        if "auxiliary" in task:
            calibration_figures(task["head_calibration"], attr + "-head")


def profile(model, x, cfg, batch=None):
    device = cfg.training.device
    x = x.to(device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    with (
        torch.inference_mode(),
        torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"),
    ):
        for _ in range(2):
            model(x, batch) if cfg.model.variant != "A0" else model(x)
        sync()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(5):
            model(x, batch) if cfg.model.variant != "A0" else model(x)
        sync()
    elapsed = time.perf_counter() - start
    return {
        "batch_latency_ms": elapsed * 200,
        "samples_per_second": 5 * len(x) / elapsed,
        "warmup": 2,
        "repeats": 5,
        "batch": len(x),
        "resolution": cfg.data.size,
        "dtype": cfg.training.precision,
        "device": device,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def evaluate(root, rid, partition="val", authorize_test=False, checkpoint="best"):
    if partition not in ("val", "test") or (partition == "test" and not authorize_test):
        raise ValueError("test evaluation requires explicit authorization")
    if partition == "test":
        _, event = approved(root, rid, checkpoint)
        if event:
            raise ValueError(
                "access already consumed, use --recover-test-report with complete staging only"
            )
    run, meta, cfg, rows, m, model, epoch = restore(root, rid, checkpoint)
    digest = file_hash(confined(root, meta["checkpoints"][checkpoint]))
    access = (rid, digest, meta["identity"]["split"], checkpoint) if partition == "test" else None
    dest = confined(run, f"evaluations/{partition}-{uuid.uuid4().hex[:12]}")
    records = []
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            batches = loader(root, cfg, rows, m, partition, checkpoint_access=access)
            for number, b in enumerate(batches, 1):
                if number == 1 or number % 25 == 0 or number == len(batches):
                    print(
                        f"evaluate {partition} batch {number}/{len(batches)}",
                        file=sys.stderr,
                        flush=True,
                    )
                if not records:
                    representative = b
                preds = predict_batch(model, b["image"], cfg, b)
                for i, r in enumerate(preds):
                    records.append(
                        dict(
                            r,
                            sample_id=b["sample_id"][i],
                            relative_path=b["path"][i],
                            truth=int(b["joint"][i]),
                            target_attributes={a: int(v[i]) for a, v in b["attributes"].items()},
                            fallback=b["fallback"][i],
                            run_id=rid,
                            partition=partition,
                        )
                    )
    except Exception as exc:
        if partition == "test":
            raise ValueError(
                f"test inference incomplete, check ledger and stop without retry: {exc}"
            ) from exc
        raise
    seconds = time.perf_counter() - started
    from ..data.splits import validation_roles

    roles = validation_roles(root, cfg, m) if partition == "val" else {}
    for row in records:
        row["analysis_role"] = roles.get(row["sample_id"], partition)
    evidence = binding(meta, checkpoint, digest, partition, dest.relative_to(root).as_posix())
    evidence.update(
        checkpoint_epoch=epoch,
        seconds=seconds,
        probability_type="factorized" if cfg.model.mode == "multi_task" else "joint_softmax",
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if access:
        try:
            dest = stage_predictions(
                root, batches.dataset.access.event, (run, meta, cfg, rows, m), records, evidence
            )
        except Exception as exc:
            raise ValueError(
                f"access consumed, staging failed, stop without inference retry: {exc}"
            ) from exc
    else:
        coverage([i for i, p in m.items() if p == partition], records)
    return _publish(root, dest, evidence, cfg, records, model, representative)


def recover_test(root, rid, role="best", *, authorize_test=False):
    dest, evidence, cfg, records = final_payload(root, rid, role, authorize_test=authorize_test)
    if dest.exists():
        return {
            "evaluation": evidence["evaluation"],
            "samples": len(records),
            "status": "verified existing",
        }
    return _publish(root, dest, evidence, cfg, records)


def _publish(root, dest, evidence, cfg, records, model=None, representative=None):
    partition, rid, epoch = evidence["partition"], evidence["run_id"], evidence["checkpoint_epoch"]
    scoring = [r for r in records if r["analysis_role"] in ("selection", "test")]
    metrics = summarize(scoring, cfg)
    from ..data.splits import split_dir
    from .metrics import group_interval

    groups = json.loads((split_dir(root, cfg) / "split.json").read_text()).get("groups", {})
    metrics["group_interval"] = group_interval(
        {r["sample_id"]: r for r in scoring},
        None,
        groups,
        2 ** len(cfg.model.attributes),
        cfg.training.seed,
    )
    labels = vocabulary(cfg.model.attributes)
    names = ["/".join(v) for v in labels["joint"]]
    strata = {}
    for r in scoring:
        strata.setdefault("mask_failed" if r["fallback"] else "mask_passed", []).append(r)
    if partition == "test":
        from collections import Counter

        from .metrics import classification

        counts = Counter(groups.get(r["sample_id"], r["sample_id"]) for r in scoring)
        largest = sorted(counts, key=lambda k: (-counts[k], k))[:5]
        retained = [r for r in scoring if groups.get(r["sample_id"], r["sample_id"]) not in largest]
        metrics["large_group_sensitivity"] = {
            "excluded_group_sizes": [counts[g] for g in largest],
            "retained": len(retained),
            "descriptive_only": classification(
                [r["truth"] for r in retained], [r["prediction"] for r in retained], len(names)
            )
            if retained
            else None,
        }
    metrics["mask_strata"] = {
        k: dict(samples=len(rs), **summarize(rs, cfg)) for k, rs in strata.items()
    }
    evidence["profile"] = (
        profile(model, representative["image"], cfg, representative)
        if model is not None
        else {"status": "omitted in report-only recovery"}
    )
    with bundle(dest) as stage:
        (stage / "metrics.json").write_text(canonical(metrics))
        (stage / "predictions.json").write_text(canonical(records))
        evidence["metrics_sha256"] = file_hash(stage / "metrics.json")
        digest = file_hash(stage / "predictions.json")
        if evidence.get("predictions_sha256", digest) != digest:
            raise ValueError("staged payload changed")
        evidence["predictions_sha256"] = digest
        (stage / "evaluation.json").write_text(canonical(evidence))
        write_csv(
            stage / "predictions.csv",
            [
                {k: canonical(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                for row in records
            ],
        )
        per_class = [dict(r, label=names[r["id"]]) for r in metrics["joint"]["per_class"]]
        write_csv(stage / "metrics.csv", per_class)
        lines = [
            f"# {partition.title()} evaluation",
            f"Run `{rid}`, selected epoch {epoch}.",
            f"Exact accuracy {metrics['joint']['accuracy']:.4f}, fixed-class macro-F1 {metrics['joint']['macro_f1_all']:.4f}.",
            "| Recorded combination | Support | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        lines.extend(
            f"| {r['label']} | {r['support']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
            for r in per_class
        )
        (stage / "report.md").write_text(
            "\n\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n"
        )
        figures(stage, metrics, names)
    return {"evaluation": dest.relative_to(root).as_posix(), "samples": len(records)}


def predict(root, rid, image):
    _, _, cfg, rows, m, model, _ = restore(root, rid)
    if file_hash(Path(image)) in {r["sha256"] for r in rows if m.get(r["sample_id"]) == "test"}:
        raise ValueError("confirmatory image blocked from prediction")
    batch = None
    from ..data.native import VIEWS

    if cfg.data.view in VIEWS:
        from torch.utils.data import default_collate

        from ..data.datasets import Samples

        digest = file_hash(Path(image))
        matches = [
            r for r in rows if r["sha256"] == digest and m.get(r["sample_id"]) in ("train", "val")
        ]
        if not matches:
            raise ValueError("offline prediction requires an audited cached development image")
        batch = default_collate([Samples(root, cfg, matches[:1], "val")[0]])
        x, reason = batch["image"][0], batch["fallback"][0]
    else:
        img, _ = decode(Path(image))
        x, reason = tensor_image(img, cfg)
    with torch.inference_mode():
        result = predict_batch(model, x[None], cfg, batch)[0]
    return dict(result, run_id=rid, fallback=reason, labels=vocabulary(cfg.model.attributes))


def comparison_key(ident, vary=()):
    cfg = ident["config"]
    return [
        ident.get("prediction_contract"),
        ident.get("native_cache"),
        ident["manifest"],
        ident["split"],
        ident["labels"],
        {k: v for k, v in cfg["data"].items() if k not in vary},
        cfg["split"],
        cfg["model"]["pretrained"],
        {k: v for k, v in cfg["training"].items() if k != "seed"},
    ]


def compare(root, left, right, vary=()):
    if not set(vary) <= {"view", "size", "background_descriptors"}:
        raise ValueError("unsupported paired comparison factor")

    def cohort(paths):
        entries = {}
        model = None
        data = None
        for path in paths:
            _, e, cfg, records = cached(root, path, role="best")
            _, meta, _ = runs.get(root, e["run_id"])
            seed = cfg.training.seed
            if seed in entries or (model and model != cfg.model.model_dump()):
                raise ValueError("duplicate seed or mixed model in comparison cohort")
            model = cfg.model.model_dump()
            if data is not None and data != cfg.data.model_dump():
                raise ValueError("mixed preprocessing within a comparison arm")
            data = cfg.data.model_dump()
            from ..data.splits import split_dir

            grouping = json.loads((split_dir(root, cfg) / "split.json").read_text()).get(
                "groups", {}
            )
            entries[seed] = (
                comparison_key(meta["identity"], vary),
                e["partition"],
                records,
                grouping,
                len(e["labels"]["joint"]),
                {
                    k: e[k]
                    for k in (
                        "seed",
                        "run_id",
                        "checkpoint",
                        "checkpoint_sha256",
                        "evaluation",
                        "predictions_sha256",
                    )
                },
            )
        return entries

    a, b = cohort(left), cohort(right)
    if not a or set(a) != set(b):
        raise ValueError("unmatched comparison seeds")
    deltas = []
    for seed in sorted(a):
        if a[seed][:2] != b[seed][:2] or a[seed][:2] != next(iter(a.values()))[:2]:
            raise ValueError("incomparable protocol or partition")
        aa = {
            r["sample_id"]: r
            for r in a[seed][2]
            if r.get("analysis_role", "selection") == "selection"
        }
        bb = {
            r["sample_id"]: r
            for r in b[seed][2]
            if r.get("analysis_role", "selection") == "selection"
        }
        if aa.keys() != bb.keys() or any(r["truth"] != bb[i]["truth"] for i, r in aa.items()):
            raise ValueError("unmatched paired samples")
        from .metrics import paired_interval

        def arm_scores(arm, n=a[seed][4]):
            from .metrics import classification

            scores = classification(
                [r["truth"] for r in arm.values()], [r["prediction"] for r in arm.values()], n
            )
            return {"accuracy": scores["accuracy"], "macro_f1": scores["macro_f1_all"]}

        class_rows = []
        for label in range(a[seed][4]):
            ids = [sid for sid, r in aa.items() if r["truth"] == label]

            def accuracy(arm, ids=ids):
                return (
                    float(np.mean([arm[sid]["truth"] == arm[sid]["prediction"] for sid in ids]))
                    if ids
                    else None
                )

            class_rows.append(
                {
                    "class": label,
                    "n": len(ids),
                    "left_accuracy": accuracy(aa),
                    "right_accuracy": accuracy(bb),
                }
            )
        attrs = next(iter(aa.values()))["target_attributes"]
        attribute_rows = {}
        for attr in attrs:
            attribute_rows[attr] = {
                name: float(
                    np.mean(
                        [
                            r["derived_attributes"][attr] == r["target_attributes"][attr]
                            for r in arm.values()
                        ]
                    )
                )
                for name, arm in (("left", aa), ("right", bb))
            }
        deltas.append(
            dict(
                seed=seed,
                samples=len(aa),
                provenance={"left": a[seed][5], "right": b[seed][5]},
                left=arm_scores(aa),
                right=arm_scores(bb),
                per_class=class_rows,
                per_attribute=attribute_rows,
                **paired_interval(aa, bb, a[seed][3], a[seed][4], seed),
            )
        )
    arms = {"left": {}, "right": {}}
    for side, stats in arms.items():
        for metric in ("accuracy", "macro_f1"):
            samples = [row[side][metric] for row in deltas]
            stats[metric] = {
                "mean": float(np.mean(samples)),
                "sd": float(np.std(samples, ddof=1)) if len(samples) > 1 else None,
            }
    values = [r["accuracy_delta"] for r in deltas]
    return {
        "direction": "right minus left",
        "arms": arms,
        "allowed_preprocessing_differences": list(vary),
        "macro_f1_mean_delta": float(np.mean([d["macro_f1_delta"] for d in deltas])),
        "macro_f1_across_seed_sd": float(np.std([d["macro_f1_delta"] for d in deltas], ddof=1))
        if len(deltas) > 1
        else None,
        "paired": deltas,
        "mean_delta": float(np.mean(values)),
        "across_seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def preview_evaluation(root, rid, partition, authorize_test, checkpoint):
    """Verify checkpoint availability without preparing a loader or consuming access."""
    run, meta, _ = runs.get(root, rid)
    if partition == "test" and not authorize_test:
        raise ValueError("test evaluation requires explicit authorization")
    if json.loads((run / "state.json").read_text())["status"] != "completed":
        raise ValueError("completed run required")
    runs.verified_checkpoint(root, meta, checkpoint)
    return {
        "partition": partition,
        "checkpoint": meta["checkpoints"][checkpoint],
        "writes": False,
    }
