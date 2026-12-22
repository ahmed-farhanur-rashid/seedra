"""Checkpoint-bound calibration and evaluation from immutable cached logits."""

import json

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from ..data.holdout import protocol_lock, protocol_state
from ..data.manifest import bundle
from ..models.classifier import binary_masses, checked_mass
from ..schema import canonical, confined, file_hash, fingerprint, publish_json, vocabulary
from .metrics import summarize
from .receipts import cached, final_payload, fit_inputs, verified_fit
from .report import figures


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
        if r["logits"].keys() != temps.keys() or any(
            not np.isfinite(t) or t <= 0 for t in temps.values()
        ):
            raise ValueError("invalid temperatures")
        if temps.keys() not in (set(attrs), {"joint"}, {*attrs, "joint"}) or any(
            np.shape(z) != ((2 ** len(attrs) if a == "joint" else 2),) or not np.isfinite(z).all()
            for a, z in r["logits"].items()
        ):
            raise ValueError("invalid cached logits")
        probs = {
            a: softmax(np.asarray(z, dtype=np.float64) / temps[a]) for a, z in r["logits"].items()
        }
        if "joint" in probs:
            joint = probs["joint"]
        else:
            joint = np.ones(1)
            for a in attrs:
                joint = np.outer(joint, probs[a]).ravel()
        pairs = binary_masses(torch.as_tensor(joint[None]), attrs)
        heads = {}
        for a in attrs:
            if a in probs:
                head = checked_mass(torch.as_tensor(probs[a][None]), 2)[0]
                heads[a] = (head / head.sum()).tolist()
        prediction = int(joint.argmax())
        out.append(
            dict(
                r,
                probability=joint.tolist(),
                prediction=prediction,
                derived_attributes={
                    a: (prediction >> i) & 1 for i, a in enumerate(reversed(attrs))
                },
                head_predictions={a: int(np.argmax(h)) for a, h in heads.items()},
                heads=heads,
                marginal={a: float(v[0, 1]) for a, v in pairs.items()},
                marginal_pairs={a: v[0].tolist() for a, v in pairs.items()},
            )
        )
    return out


def calibration_job(root, validation, target=None, *, require_existing=False, authorize_test=False):
    if target is not None:
        partition = json.loads(confined(confined(root, target), "evaluation.json").read_text()).get(
            "partition"
        )
        if partition not in ("val", "test") or (partition == "test" and not authorize_test):
            raise ValueError("invalid target or missing explicit test authorization")
    with protocol_lock(root):
        directory, cfg, fit, identity = fit_inputs(root, validation)
        plans, events = protocol_state(root)
        if target is None and not require_existing and not (directory / "fit.sha256.json").exists():
            if events:
                raise ValueError("new temperature fits forbidden after confirmatory access")
            result = {"identity": identity, "temperatures": temperatures(fit, cfg.model.attributes)}
            publish_json(directory / "fit.json", result)
            publish_json(
                directory / "fit.sha256.json", {"sha256": file_hash(directory / "fit.json")}
            )
        fit_record, bound = verified_fit(directory, cfg, identity)
        if events and not any(p["fit"] == bound for p in plans):
            raise ValueError("fit was not prospectively registered")
    if target is None:
        return dict(
            fit_record, artifact=str(directory / "fit.json"), fit_sha256=bound["fit_sha256"]
        )
    if partition == "test":
        other, ev, _, rows = final_payload(
            root,
            identity["run"],
            identity["role"],
            authorize_test=authorize_test,
            target=target,
            fit=bound,
        )
    else:
        other, ev, _, rows = cached(root, target, role=identity["role"])
    if ev["run_id"] != identity["run"] or ev["checkpoint_sha256"] != identity["checkpoint"]:
        raise ValueError("use cached logits from the same checkpoint")
    reuse = identity["validation_reused_for_selection"]
    held = rows if reuse else [r for r in rows if r["analysis_role"] in ("assessment", "test")]
    if not held:
        raise ValueError("no independent scoring records")
    calibrated = apply(held, fit_record["temperatures"], cfg.model.attributes)
    dest = other / ("calibrated-" + fingerprint(fit_record)[:16])
    names = ["/".join(v) for v in vocabulary(cfg.model.attributes)["joint"]]
    provenance = {
        "fit": fit_record,
        "binding": bound,
        "access": ev.get("access"),
        "target_sha": ev["predictions_sha256"],
    }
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
                                for k in (
                                    "sample_id",
                                    "truth",
                                    "heads",
                                    "marginal",
                                    "marginal_pairs",
                                    "probability",
                                )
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
