"""Tests for the optional rate-limited Rich progress monitor."""

import io
import json
from pathlib import Path

import pytest
from conftest import write_study
from rich.console import Console

from seedra.config import load
from seedra.data.manifest import audit
from seedra.data.splits import make_split
from seedra.training import engine
from seedra.training.progress import Progress


def _console():
    buf = io.StringIO()
    return buf, Console(file=buf, force_terminal=True, width=120)


def test_disabled_by_env_and_non_tty(monkeypatch, tmp_path):
    write_study(tmp_path, data={"size": 64}, model={"name": "mobilenetv2_100"})
    cfg = load(tmp_path)

    class NonTty:
        def isatty(self):
            return False

        def write(self, s):
            return len(s)

        def flush(self):
            pass

    monkeypatch.setattr("sys.stderr", NonTty())
    monkeypatch.setenv("SEEDRA_PROGRESS", "1")
    p = Progress(cfg, "000000000000-000000000000")
    assert not p.enabled
    p.close()
    assert p.closed

    class Tty(NonTty):
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stderr", Tty())
    monkeypatch.setenv("SEEDRA_PROGRESS", "0")
    p2 = Progress(cfg, "000000000000-000000000000")
    assert not p2.enabled
    p2.close()


def test_render_fields_and_rate_limit(monkeypatch, tmp_path):
    write_study(
        tmp_path, data={"size": 64}, model={"name": "mobilenetv2_100"}, training={"epochs": 8}
    )
    cfg = load(tmp_path)
    clock = [100.0]
    monkeypatch.setattr("seedra.training.progress.time.monotonic", lambda: clock[0])
    buf, console = _console()
    p = Progress(
        cfg,
        "abc123456789-0123456789ab",
        {"stage": "proposed", "row": "1/3", "label": "demo"},
        console=console,
        min_interval=0.5,
    )
    assert p.enabled
    updates = []
    real_update = p._live.update
    p._live.update = lambda *a, **k: (updates.append(clock[0]), real_update(*a, **k))

    p.epoch_start(1)
    assert len(updates) == 1
    clock[0] = 100.6
    p.batch("train", 1, 10, 8, 8.0, 6, 1)
    assert len(updates) == 2
    clock[0] = 100.8
    p.batch("train", 2, 10, 16, 14.0, 12, 1)
    assert len(updates) == 2  # rate-limited within 0.5 s
    clock[0] = 101.2
    p.batch("train", 3, 10, 24, 21.0, 18, 1)
    assert len(updates) == 3

    p.close()
    assert p.closed
    text = buf.getvalue()
    for token in (
        "proposed 1/3",
        "epoch 1/8",
        "phase train",
        "batch 3/10",
        "ETA",
        "patience",
        "VRAM",
        "lr enc",
    ):
        assert token in text, f"missing {token!r} in progress output"


def test_eta_to_cap_from_recent_durations(tmp_path):
    write_study(
        tmp_path, data={"size": 64}, model={"name": "mobilenetv2_100"}, training={"epochs": 8}
    )
    cfg = load(tmp_path)
    p = Progress(cfg, "abc123456789-0123456789ab")
    assert p.eta_to_cap()[0] is None
    p._epoch_durations = [10.0, 12.0, 14.0]
    p._epochs_done = 3
    eta, note = p.eta_to_cap()
    assert eta == pytest.approx(60.0)
    assert "cap" in note
    p.close()

    # Resume seeding falls back to history seconds labelled as approximate.
    hist = [
        {"epoch": 1, "seconds": 10.0, "val": {"macro_f1": 0.4, "accuracy": 0.5}},
        {"epoch": 2, "seconds": 20.0, "val": {"macro_f1": 0.5, "accuracy": 0.6}},
    ]
    p2 = Progress(cfg, "abc123456789-0123456789ab", epochs_done=2, history=hist)
    eta2, note2 = p2.eta_to_cap()
    assert eta2 == pytest.approx(90.0)
    assert "approx" in note2
    p2.close()


def test_fixture_training_interrupt_resume_and_failure(project, monkeypatch):
    root, _ = project
    write_study(
        root,
        data={"size": 64},
        model={"name": "mobilenetv2_100", "mode": "multi_task"},
        training={"batch": 4, "accumulation": 2, "epochs": 2, "patience": 2},
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)

    # Normal run with forced console completes cleanly and preserves history schema.
    buf, console = _console()
    res = engine.train(root, cfg, console=console)
    assert res["status"] == "completed"
    hist = json.loads((root / "outputs/runs" / res["id"] / "history.json").read_text())
    assert len(hist) == 2 and "seconds" in hist[0] and "val" in hist[0]
    assert "epoch 2/2" in buf.getvalue()

    # Interrupt inside epoch_pass after starting progress -> interrupted + closed, then resume.
    created = []
    real_progress = engine.Progress

    def spy_progress(*a, **k):
        inst = real_progress(*a, **k)
        created.append(inst)
        return inst

    real_epoch = engine.epoch_pass

    def boom_interrupt(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(engine, "Progress", spy_progress)
    monkeypatch.setattr(engine, "epoch_pass", boom_interrupt)
    _, console2 = _console()
    with pytest.raises(KeyboardInterrupt):
        engine.train(root, cfg, console=console2)
    assert created and created[-1].closed
    runs_dir = sorted(p for p in (root / "outputs/runs").iterdir() if p.name != res["id"])
    interrupted_id = runs_dir[-1].name
    state = json.loads((runs_dir[-1] / "state.json").read_text())
    assert state["status"] == "interrupted"

    # Resume requires a committed checkpoint; create a fresh stop-after run for resume test.
    monkeypatch.setattr(engine, "epoch_pass", real_epoch)
    paused = engine.train(root, cfg, stop_after=1, console=_console()[1])
    assert paused["status"] == "interrupted" and created[-1].closed
    resumed = engine.train(root, cfg, resume=paused["id"], console=_console()[1])
    assert resumed["status"] == "completed" and created[-1].closed

    # Generic exception -> failed + closed.
    def boom_error(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "epoch_pass", boom_error)
    with pytest.raises(RuntimeError, match="boom"):
        engine.train(root, cfg, console=_console()[1])
    assert created[-1].closed
    latest = max(
        (p for p in (root / "outputs/runs").iterdir()),
        key=lambda p: p.stat().st_mtime,
    )
    assert json.loads((latest / "state.json").read_text())["status"] == "failed"
    assert Path(latest / "state.json").exists() and interrupted_id != paused["id"]
