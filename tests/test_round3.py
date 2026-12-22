"""Round 3. Disposable CPU fixtures only, no selected models or real data."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from seedra.config import Config
from seedra.data import holdout
from seedra.data.manifest import audit
from seedra.data.splits import make_split, read_split
from seedra.evaluation import report, temperature
from seedra.evaluation.metrics import summarize
from seedra.evaluation.receipts import cached
from seedra.evaluation.suite import Schedule, run_schedule
from seedra.models.classifier import Classifier, probabilities
from seedra.schema import ATTRS, canonical, file_hash, fingerprint, publish_json
from seedra.segmentation.cohort import BASE
from seedra.segmentation.workflow import benchmark_task
from seedra.training import runs


def row(mode, gaps):
    cfg = Config.model_validate({"model": {"mode": mode}})
    logits = {a: torch.tensor([[0.0, d]]) for a, d in zip(ATTRS, gaps, strict=True)}
    if mode != "multi_task":
        # Equivalent independent distribution expressed as eight explicit logits.
        z = [sum(d for j, d in enumerate(gaps) if i & (4 >> j)) for i in range(8)]
        logits = {"joint": torch.tensor([z], dtype=torch.float32)}
        if mode == "joint_aux":
            logits.update({a: torch.tensor([[2.0, 0.0]]) for a in ATTRS})
    raw = report.predict_batch(lambda _: logits, torch.zeros(1, 1), cfg)[0]
    raw["truth"] = 0
    scaled = temperature.apply([raw], dict.fromkeys(logits, 1.0), ATTRS)[0]
    return cfg, raw, scaled


@pytest.mark.parametrize(
    "gaps",
    [(17, 0.125, 0.125), (18, 1, 2), (40, 0.125, 1.625), (85, 0.5, 0.5), (0, 0, 0), (-3, 2, -1)],
)
@pytest.mark.parametrize("mode", ["multi_task", "joint", "joint_aux"])
def test_two_sided_mass_and_floor(mode, gaps):
    cfg, raw, scaled = row(mode, gaps)
    for r in (raw, scaled):
        expected = sum(4 >> i for i, d in enumerate(gaps) if d > 0)
        assert r["prediction"] == expected
        scores = summarize([r], cfg)["attributes"]
        for i, (a, d) in enumerate(zip(ATTRS, gaps, strict=True)):
            p0 = 1 / (1 + math.exp(d))
            p1 = 1 / (1 + math.exp(-d))
            pair = r["marginal_pairs"][a]
            assert pair == pytest.approx([p0, p1], abs=0, rel=2e-6)
            assert 0 <= r["marginal"][a] <= 1 and r["marginal"][a] == pair[1]
            assert sum(pair) == pytest.approx(1, abs=2e-15)
            assert r["derived_attributes"][a] == int(d > 0)
            assert scores[a]["marginal_calibration"]["nll"] == pytest.approx(
                -math.log(max(p0, 1e-15)), abs=2e-6
            )
            if mode != "joint":
                head0 = 1 / (1 + math.exp(-2)) if mode == "joint_aux" else p0
                assert r["heads"][a][0] == pytest.approx(head0, abs=0, rel=2e-6)
                assert scores[a]["head_calibration"]["nll"] == pytest.approx(
                    -math.log(max(head0, 1e-15)), abs=2e-6
                )


@pytest.mark.parametrize(
    "bad",
    [
        [0.1] * 8,
        [1.0, -0.01] + [0.0] * 6,
        [math.nan] * 8,
        [math.inf] * 8,
        [0.25] * 4,
        [[0.125] * 8],
    ],
)
def test_malformed_joint_and_auxiliary_rejected(bad):
    cfg, r, _ = row("joint_aux", (1, 2, 3))
    with pytest.raises(ValueError):
        summarize([dict(r, probability=bad)], cfg)
    r["heads"][ATTRS[0]] = bad
    with pytest.raises(ValueError):
        summarize([r], cfg)
    with pytest.raises(ValueError):
        probabilities(
            {"joint": torch.zeros(1, 8), **{a: torch.full((1, 2), math.nan) for a in ATTRS}}, ATTRS
        )


@pytest.mark.parametrize("mode", ["multi_task", "joint", "joint_aux"])
def test_raw_and_scaled_head_figures(mode, tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    cfg, raw, scaled = row(mode, (0.375, -0.75, 2.5))
    for r in (raw, scaled):
        names = []
        monkeypatch.setattr(
            Figure, "savefig", lambda self, path, names=names, **kwargs: names.append(path.name)
        )
        report.figures(tmp_path, summarize([r], cfg), list("abcdefgh"))
        assert sum("-head." in n for n in names) == (6 if mode == "joint_aux" else 0)
        assert sum("-marginal." in n for n in names) == 6


@pytest.fixture
def scratch(project, monkeypatch):
    root, cfg = project
    cfg.data.size = 64
    cfg.model.name = "mobilenetv2_100"
    cfg.model.mode = "multi_task"
    audit(root, cfg)
    make_split(root, cfg)
    _, _, manifest, split = read_split(root, cfg)

    # Real checkpoint receipts with random weights. No fit or training loop.
    def create(seed=42):
        cfg.training.seed = seed
        run, meta = runs.create(root, cfg, runs.identity(cfg, manifest, split))
        net = Classifier(cfg)
        digests = {k: runs.save(root, meta, k, net, epoch=1) for k in ("best", "last")}
        runs.put_json(run / "artifacts.json", digests)
        runs.state(run, "completed", best_epoch=1)
        return run.name

    monkeypatch.setattr(report, "figures", lambda *_: None)
    monkeypatch.setattr(temperature, "figures", lambda *_: None)
    monkeypatch.setattr(report, "profile", lambda *_: {})
    rid = create()
    val = report.evaluate(root, rid)["evaluation"]
    return root, rid, val, create


def final(root, rid, scaled=False):
    spec = Schedule(operations=["test", "calibrated_test"] if scaled else ["test"])
    return run_schedule(root, spec, [rid], True, True)


def ledger(root):
    return (root / "outputs/confirmatory/access.jsonl").read_text().splitlines()


def forbidden(*args, **kwargs):
    pytest.fail("forbidden model, loader or fit call")


@pytest.mark.parametrize("operation", ["summarize", "profile", "figures"])
def test_durable_recovery_after_failure(scratch, operation, monkeypatch):
    root, rid, _, _ = scratch
    holdout.allow_checkpoint(root, rid, "best", True)
    with (
        patch.object(report, operation, side_effect=RuntimeError("injected")),
        pytest.raises(RuntimeError, match="injected"),
    ):
        final(root, rid)
    event = json.loads(ledger(root)[0])
    stage = runs.run_path(root, rid) / "staging" / fingerprint(event)
    assert (stage / "predictions.json").is_file() and len(ledger(root)) == 1
    for name in ("restore", "loader", "profile", "predict_batch"):
        monkeypatch.setattr(report, name, forbidden)
    monkeypatch.setattr(temperature, "temperatures", forbidden)
    with pytest.raises(ValueError, match="authorization"):
        report.recover_test(root, rid)
    result = report.recover_test(root, rid, authorize_test=True)
    assert result["samples"] == 8
    metrics = json.loads((root / result["evaluation"] / "metrics.json").read_text())
    assert metrics["large_group_sensitivity"]["retained"] == 3
    assert final(root, rid)[0]["result"] == result["evaluation"]
    assert report.recover_test(root, rid, authorize_test=True)["status"] == "verified existing"
    assert len(ledger(root)) == 1


@pytest.mark.parametrize("name", ["receipt.json", "predictions.json", "receipt.sha256.json"])
def test_stage_tamper(scratch, name):
    root, rid, _, _ = scratch
    holdout.allow_checkpoint(root, rid, "best", True)
    with patch.object(report, "profile", side_effect=RuntimeError), pytest.raises(RuntimeError):
        final(root, rid)
    stage = next((runs.run_path(root, rid) / "staging").iterdir())
    (stage / name).write_text("{}")
    with pytest.raises(ValueError, match="staged"):
        final(root, rid)
    assert len(ledger(root)) == 1


def test_incomplete_inference_stops(scratch, monkeypatch):
    root, rid, _, _ = scratch
    holdout.allow_checkpoint(root, rid, "best", True)
    with (
        patch.object(report, "predict_batch", side_effect=RuntimeError),
        pytest.raises(ValueError, match="incomplete"),
    ):
        final(root, rid)
    monkeypatch.setattr(report, "restore", forbidden)
    with pytest.raises(ValueError, match="without complete staging"):
        final(root, rid)
    with pytest.raises(ValueError, match="already consumed"):
        report.evaluate(root, rid, "test", True)
    assert len(ledger(root)) == 1


def test_exact_fit_multi_checkpoint_and_family_freeze(scratch, monkeypatch):
    root, rid, val, create = scratch
    other = create(43)
    unrelated = report.evaluate(root, rid)["evaluation"]
    temperature.calibration_job(root, unrelated)
    fit = temperature.calibration_job(root, val)
    intent = holdout.allow_checkpoint(
        root, rid, "best", True, policy="raw_and_calibrated", validation=val
    )["intent"]
    assert intent["fit"]["fit_sha256"] == fit["fit_sha256"]
    holdout.allow_checkpoint(root, other, "best", True)
    monkeypatch.setattr(temperature, "temperatures", forbidden)
    first = final(root, rid, True)
    target = first[0]["result"]
    with pytest.raises(ValueError, match="authorization"):
        temperature.calibration_job(root, val, target)
    with pytest.raises(ValueError, match="registered"):
        temperature.calibration_job(root, unrelated, target, authorize_test=True)
    with pytest.raises(ValueError, match="frozen"):
        holdout.allow_checkpoint(root, other, "last", True)
    final(root, other)
    monkeypatch.setattr(report, "restore", forbidden)
    assert temperature.calibration_job(root, val)["fit_sha256"] == fit["fit_sha256"]
    assert final(root, rid, True)[1]["result"]["status"] == "verified existing"
    assert len(ledger(root)) == 2


def test_raw_only_cli_and_pre_read_denials(scratch, run_script, monkeypatch):
    root, rid, val, _ = scratch
    args = ["--root", str(root), "--run-id", rid]
    run_script("evaluate", *args, "--final-checkpoint", "--authorize-test")
    path = final(root, rid)[0]["result"]
    (root / "temp.yaml").write_text("operations: [validation, fit, assessment]")
    (root / "late.yaml").write_text("operations: [test, calibrated_test]")
    for spec in ("temp.yaml", "late.yaml"):
        result = run_script(
            "evaluate",
            *args,
            "--spec",
            spec,
            "--execute-approved-spec",
            "--authorize-test",
            expected=2,
        )
        assert "forbidden" in result.stderr or "raw_only" in result.stderr
    result = run_script(
        "analyze_results",
        "calibrate",
        "--root",
        root,
        "--validation",
        val,
        "--apply-to",
        path,
        expected=2,
    )
    assert "authorization" in result.stderr
    run_script("evaluate", *args, "--recover-test-report", "--authorize-test")
    original = Path.open

    def spy(p, *args, **kwargs):
        if p.name == "predictions.json" and p.parent != root / val:
            pytest.fail("opened test payload")
        return original(p, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    with pytest.raises(ValueError, match="validation"):
        report.compare(root, [path], [val])
    with pytest.raises(ValueError, match="validation"):
        cached(root, path)
    with pytest.raises(ValueError, match="raw_only"):
        final(root, rid, True)
    with pytest.raises(ValueError, match="forbidden"):
        temperature.calibration_job(root, val)
    assert len(ledger(root)) == 1 and not (root / val / "temperature").exists()


def test_preexisting_fit_does_not_upgrade_raw_only(scratch):
    root, rid, val, _ = scratch
    temperature.calibration_job(root, val)
    holdout.allow_checkpoint(root, rid, "best", True)
    test = final(root, rid)[0]["result"]
    with pytest.raises(ValueError, match="registered"):
        temperature.calibration_job(root, val, test, authorize_test=True)
    with pytest.raises(ValueError, match="frozen"):
        holdout.allow_checkpoint(
            root, rid, "best", True, policy="raw_and_calibrated", validation=val
        )


def test_changed_fit_receipt_or_source_denied_before_access(scratch):
    root, rid, val, _ = scratch
    temperature.calibration_job(root, val)
    args = {"authorize": True, "policy": "raw_and_calibrated", "validation": val}
    with pytest.raises(ValueError, match="wrong checkpoint"):
        holdout.allow_checkpoint(root, rid, "last", **args)
    holdout.allow_checkpoint(root, rid, "best", **args)
    for name in (
        "predictions.json",
        "temperature/fit.sha256.json",
        "temperature/fit.json",
        "evaluation.json",
    ):
        path = root / val / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError):
            final(root, rid, True)
        path.write_bytes(original)
    assert not (root / "outputs/confirmatory/access.jsonl").exists()


def test_serialized_fit_and_two_access_attempts(scratch, monkeypatch):
    root, rid, val, _ = scratch
    plan = holdout.allow_checkpoint(root, rid, "best", True)["intent"]
    entered, release = Event(), Event()
    original = temperature.temperatures

    def paused(*args):
        entered.set()
        assert release.wait(15)
        return original(*args)

    monkeypatch.setattr(temperature, "temperatures", paused)

    def access():
        try:
            return holdout.record_access(
                root, rid, plan["checkpoint_sha256"], plan["split"], plan["holdout"]
            )
        except ValueError as exc:
            assert "already consumed" in str(exc)

    with ThreadPoolExecutor(3) as pool:
        fit = pool.submit(temperature.calibration_job, root, val)
        assert entered.wait(15)
        attempts = [pool.submit(access) for _ in range(2)]
        assert not any(f.done() for f in attempts)
        release.set()
        assert fit.result(timeout=15)["fit_sha256"]
        assert sum(f.result(timeout=15) is not None for f in attempts) == 1
    assert len(ledger(root)) == 1


def test_legacy_ledger_no_retroactive_authority(scratch):
    root, rid, val, _ = scratch
    path = root / "outputs/confirmatory/access.jsonl"
    path.parent.mkdir()
    path.write_text(canonical({"run_id": rid, "intent": "final_evaluation"}) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="legacy"):
        holdout.allow_checkpoint(root, rid, "best", True)
    with pytest.raises(ValueError, match="legacy"):
        temperature.calibration_job(root, val)
    assert path.read_bytes() == before


def test_comparison_receipts_and_tamper(scratch):
    root, rid, val, _ = scratch
    other = report.evaluate(root, rid)["evaluation"]
    result = report.compare(root, [val], [other])["paired"][0]
    assert result["accuracy_delta"] == 0
    assert result["provenance"]["left"]["run_id"] == rid
    assert result["provenance"]["right"]["evaluation"] == other
    last = report.evaluate(root, rid, checkpoint="last")["evaluation"]
    with pytest.raises(ValueError, match="role"):
        report.compare(root, [val], [last])
    receipt = root / val / "evaluation.json"
    info = json.loads(receipt.read_text())
    for k, v in [
        ("checkpoint_sha256", "0" * 64),
        ("labels", {}),
        ("seed", 43),
        ("split", "stale"),
        ("partition", "train"),
        ("run_id", None),
        ("evaluation", other),
    ]:
        receipt.write_text(canonical({**info, k: v}))
        with pytest.raises(ValueError):
            report.compare(root, [val], [other])
    receipt.write_text(canonical(info))
    payload = root / val / "predictions.json"
    records = json.loads(payload.read_text())
    records[0]["truth"] ^= 1
    payload.write_text(canonical(records))
    with pytest.raises(ValueError, match="digest"):
        report.compare(root, [val], [other])
    receipt.write_text(canonical(dict(info, predictions_sha256=file_hash(payload))))
    with pytest.raises(ValueError, match="labels"):
        report.compare(root, [val], [other])


@pytest.mark.parametrize("existing", [True, False])
def test_no_cohort_writes(tmp_path, existing):
    path = tmp_path / BASE / "cohort/index.json"
    if existing:
        cases = [{"id": str(i), "role": "tune" if i < 80 else "verify"} for i in range(200)]
        publish_json(path, {"cases": cases, "fingerprint": fingerprint({"cases": cases})})

    def snapshot():
        return {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}

    before = snapshot()
    for op, dry in (("status", False), ("status", True), ("candidates", True)):
        for role, count in (("tune", 80), ("verify", 120)):
            result = benchmark_task(
                SimpleNamespace(root=tmp_path, operation=op, role=role, dry_run=dry)
            )
            if existing:
                assert result.get("images", result.get("required", {}).get(role)) == count
            else:
                assert result["prepare_required"] and not result["writes"]
            assert before == snapshot()


def test_bounded_scratch_only(project, monkeypatch):
    from seedra.data.datasets import Samples
    from seedra.models.profile import development_loader, scratch_recovery

    root, cfg = project
    cfg.data.size = 64
    cfg.model.name = "mobilenetv2_100"
    audit(root, cfg)
    make_split(root, cfg)
    (root / "outputs").mkdir(exist_ok=True)
    original = Samples.__getitem__

    def development(self, index):
        assert self.partition in ("train", "val")
        return original(self, index)

    monkeypatch.setattr(Samples, "__getitem__", development)
    assert development_loader(root, cfg, 2)["batches"] == 2
    before = list((root / "outputs").iterdir())
    result = scratch_recovery(root, cfg, False)
    assert result["validation_replay"] == "identical" and result["optimizer_steps"] == 1
    assert result["checkpoint_bytes"] > 0 and result["finite_validation_nll"]
    assert list((root / "outputs").iterdir()) == before and not (root / "models").exists()


def test_independent_joint_heads_and_invalid_binary_masses():
    cfg, raw, _ = row("joint_aux", (0, 0, 0))
    # Deliberately dependent joint bits. Joint winner 000, marginal winners 011.
    raw["logits"]["joint"] = [math.log(v) for v in (31, 1, 1, 30, 1, 12, 12, 12)]
    scaled = temperature.apply([raw], dict.fromkeys(raw["logits"], 1.0), ATTRS)[0]
    assert scaled["prediction"] == 0
    for a, p in zip(ATTRS, [0.37, 0.55, 0.55], strict=True):
        assert scaled["marginal"][a] == pytest.approx(p)
        assert scaled["heads"][a][1] == pytest.approx(1 / (1 + math.exp(2)))
    for bad in ([math.nan, 0], [math.inf, 0], [-0.01, 1.01], [0.1, 0.1], [1.0]):
        raw["heads"][ATTRS[0]] = bad
        with pytest.raises(ValueError):
            summarize([raw], cfg)


def test_access_seals_all_members_and_fit_digest(scratch):
    root, rid, val, _ = scratch
    temperature.calibration_job(root, val)
    holdout.allow_checkpoint(root, rid, "best", True, policy="raw_and_calibrated", validation=val)
    holdout.allow_checkpoint(root, rid, "last", True)
    fit = root / val / "temperature/fit.json"
    original = fit.read_bytes()
    info = json.loads(original)
    info["temperatures"][ATTRS[0]] *= 2
    fit.write_text(canonical(info))
    receipt = fit.with_name("fit.sha256.json")
    receipt.write_text(canonical({"sha256": file_hash(fit)}))
    with pytest.raises(ValueError, match="changed"):
        final(root, rid, True)
    fit.write_bytes(original)
    receipt.write_text(canonical({"sha256": file_hash(fit)}))
    final(root, rid, True)
    path = root / "outputs/confirmatory/allowlist.json"
    plans = json.loads(path.read_text())
    path.write_text(canonical(plans[:1]))
    with pytest.raises(ValueError, match="family"):
        report.recover_test(root, rid, authorize_test=True)
    assert len(ledger(root)) == 1
