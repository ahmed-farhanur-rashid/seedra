"""Checkpoint-bound calibration and evaluation from immutable cached logits."""

import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from ..data.manifest import bundle
from ..data.splits import read_split, validation_roles
from ..schema import canonical, confined, file_hash, fingerprint, joint_id, publish_json, vocabulary
from ..training import runs
from .metrics import summarize
from .report import coverage, figures


def cached(root, directory):
    d = confined(root, directory)
    meta = json.loads((d / "evaluation.json").read_text())
    run, runmeta, cfg = runs.get(root, meta["run_id"])
    if (
        d.parent != run / "evaluations"
        or meta["split"] != runmeta["identity"]["split"]
        or file_hash(d / "predictions.json") != meta["predictions_sha256"]
    ):
        raise ValueError("invalid cached evaluation provenance")
    if (
        file_hash(runs.verified_checkpoint(root, runmeta, meta["checkpoint"]))
        != meta["checkpoint_sha256"]
    ):
        raise ValueError("evaluation checkpoint mismatch")
    rows, m, _, split = read_split(root, cfg)
    if split != meta["split"] or meta["partition"] not in ("val", "test"):
        raise ValueError("unknown calibration cohort")
    audited = {r["sample_id"]: r for r in rows}
    data = json.loads((d / "predictions.json").read_text())
    part = meta["partition"]
    coverage([sid for sid, p in m.items() if p == part], data)
    roles = validation_roles(root, cfg, m) if part == "val" else {}
    for r in data:
        if (
            r["partition"] != part
            or r["run_id"] != meta["run_id"]
            or r["truth"]
            != joint_id(
                [audited[r["sample_id"]][a] for a in cfg.model.attributes], cfg.model.attributes
            )
            or r["analysis_role"] != roles.get(r["sample_id"], part)
        ):
            raise ValueError("calibration role or run mismatch")
    return d, meta, cfg, data


def temperatures(records, attrs):
    if not records or any(r.get("partition") != "val" for r in records):
        raise ValueError("temperature fitting requires validation predictions")
    keys = records[0]["logits"].keys()
    fitted = {}
    if keys != set(attrs) and keys != {*attrs, "joint"} and keys != {"joint"}:
        raise ValueError("cached logits differ from configured heads")
    for key in keys:
        logits = np.asarray([r["logits"][key] for r in records], float)
        target = np.array(
            [r["truth"] if key == "joint" else r["target_attributes"][key] for r in records]
        )
        if logits.ndim != 2 or not np.isfinite(logits).all():
            raise ValueError("invalid cached logits")
        if len(set(target)) < logits.shape[1]:
            raise ValueError(f"calibration fold lacks classes for {key}")

        def nll(log_t, logits=logits, target=target):
            z = logits / np.exp(log_t)
            return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), target])

        opt = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
        if not opt.success:
            raise ValueError("temperature optimization failed")
        fitted[key] = float(np.exp(opt.x))
    return fitted


def apply(records, temps, attrs):
    out = []
    for r in records:
        probs = {a: softmax(np.array(z) / temps[a]) for a, z in r["logits"].items()}
        if "joint" in probs:
            joint = probs["joint"]
        else:
            joint = np.ones(1)
            for a in attrs:
                joint = np.outer(joint, probs[a]).ravel()
        indices = np.arange(len(joint))
        marginal = {
            a: float(joint[((indices >> (len(attrs) - i - 1)) & 1) == 1].sum())
            for i, a in enumerate(attrs)
        }
        out.append(
            dict(
                r,
                probability=joint.tolist(),
                prediction=int(joint.argmax()),
                heads={a: probs[a].tolist() for a in attrs if a in probs},
                marginal=marginal,
            )
        )
    return out


def calibration_job(root, validation, target=None, *, require_existing=False):
    d, meta, cfg, records = cached(root, validation)
    if meta["partition"] != "val":
        raise ValueError("fit temperatures on development validation only")
    reuse = cfg.training.calibration_fraction == 0
    directory = d / "temperature"
    fit = records if reuse else [r for r in records if r["analysis_role"] == "calibration"]
    identity = {
        "validation_digest": meta["predictions_sha256"],
        "checkpoint": meta["checkpoint_sha256"],
        "run": meta["run_id"],
        "fit_ids": fingerprint(sorted(r["sample_id"] for r in fit)),
    }
    if reuse:
        identity.update(validation_reused_for_selection=True, fit_partition="val", n=len(fit))
    if require_existing and not (directory / "fit.sha256.json").is_file():
        raise ValueError("complete development calibration before confirmatory access")
    if target is None and not (directory / "fit.sha256.json").exists():
        result = {"identity": identity, "temperatures": temperatures(fit, cfg.model.attributes)}
        publish_json(directory / "fit.json", result)
        publish_json(directory / "fit.sha256.json", {"sha256": file_hash(directory / "fit.json")})
        return dict(result, artifact=str(directory / "fit.json"))
    fit_record = json.loads((directory / "fit.json").read_text())
    receipt = json.loads((directory / "fit.sha256.json").read_text())
    if (
        receipt.get("sha256") != file_hash(directory / "fit.json")
        or fit_record["identity"] != identity
    ):
        raise ValueError("temperature provenance mismatch")
    if target is None:
        return dict(fit_record, artifact=str(directory / "fit.json"))
    other, ev, _, rows = cached(root, target)
    if ev["run_id"] != meta["run_id"] or ev["checkpoint_sha256"] != meta["checkpoint_sha256"]:
        raise ValueError("use cached logits from the same checkpoint")
    held = rows if reuse else [r for r in rows if r["analysis_role"] in ("assessment", "test")]
    if not held:
        raise ValueError("no independent scoring records")
    calibrated = apply(held, fit_record["temperatures"], cfg.model.attributes)
    dest = other / ("calibrated-" + fingerprint(fit_record)[:16])
    names = ["/".join(v) for v in vocabulary(cfg.model.attributes)["joint"]]
    provenance = {"fit": fit_record, "target_sha": ev["predictions_sha256"]}
    if reuse:
        provenance["assessment"] = (
            "in_sample_reused_validation" if ev["partition"] == "val" else "confirmatory"
        )
    if dest.exists():
        if json.loads((dest / "provenance.json").read_text()) != provenance:
            raise ValueError("calibrated report identity mismatch")
        files = json.loads((dest / "artifacts.json").read_text())
        if not files or any(file_hash(confined(dest, k)) != digest for k, digest in files.items()):
            raise ValueError("calibrated report digest mismatch")
        return {"output": str(dest), "samples": len(held), "status": "verified existing"}
    with bundle(dest) as stage:
        for name, values in (("raw", held), ("calibrated", calibrated)):
            folder = stage / name
            folder.mkdir()
            metrics = summarize(values, cfg)
            from ..data.splits import split_dir
            from .metrics import group_interval

            groups = json.loads((split_dir(root, cfg) / "split.json").read_text()).get("groups", {})
            metrics["group_interval"] = group_interval(
                {r["sample_id"]: r for r in values}, None, groups, len(names), cfg.training.seed
            )
            (folder / "metrics.json").write_text(canonical(metrics))
            (folder / "probabilities.json").write_text(
                canonical(
                    [
                        {
                            **{
                                k: r[k]
                                for k in ("sample_id", "truth", "heads", "marginal", "probability")
                            },
                            "predictive_entropy": float(
                                -np.dot(
                                    r["probability"], np.log(np.clip(r["probability"], 1e-15, 1))
                                )
                            ),
                        }
                        for r in values
                    ]
                )
            )
            figures(folder, metrics, names)
        (stage / "provenance.json").write_text(canonical(provenance))
        files = {
            p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()
        }
        (stage / "artifacts.json").write_text(canonical(files))
    return {"output": str(dest), "samples": len(held)}
