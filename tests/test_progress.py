"""Tests for the rebuilt graphical Rich Live dashboard in scripts/_dashboard.py."""

import io
import re
import sys
from pathlib import Path

import pytest
from conftest import write_study
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _dashboard import Dashboard, use_dashboard

from seedra.config import load
from seedra.data.manifest import audit
from seedra.data.splits import make_split
from seedra.training import engine

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def _render_text(dash, width):
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=False, width=width, color_system=None)
    c.print(dash.render(width=width))
    return buf.getvalue()


def _console(width=100):
    buf = io.StringIO()
    return buf, Console(file=buf, force_terminal=True, width=width)


def test_disabled_by_env_and_non_tty(monkeypatch, tmp_path):
    write_study(tmp_path, data={"size": 64}, model={"name": "mobilenetv2_100"})
    cfg = load(tmp_path)

    class Stream:
        def __init__(self, tty):
            self._tty = tty

        def isatty(self):
            return self._tty

        def write(self, s):
            return len(s)

        def flush(self):
            pass

    monkeypatch.setattr("sys.stderr", Stream(False))
    monkeypatch.setenv("SEEDRA_PROGRESS", "1")
    d1 = Dashboard(cfg, "000000000000-000000000000")
    assert not d1.enabled
    d1.close()
    assert d1.closed

    monkeypatch.setattr("sys.stderr", Stream(True))
    monkeypatch.setenv("SEEDRA_PROGRESS", "0")
    d2 = Dashboard(cfg, "000000000000-000000000000")
    assert not d2.enabled
    d2.close()


def test_bars_loading_preserved_metrics_and_widths(monkeypatch, tmp_path):
    write_study(
        tmp_path,
        data={"size": 512, "view": "segmented"},
        model={"name": "convnext_dino", "variant": "A6", "mode": "multi_task"},
        training={"epochs": 30, "patience": 8},
    )
    cfg = load(tmp_path)
    clock = [100.0]
    monkeypatch.setattr("_dashboard.time.monotonic", lambda: clock[0])
    d = Dashboard(
        cfg,
        "31ef98d00f25-45f43883c060",
        {"stage": "proposed", "suite_index": 1, "suite_total": 3},
        console=_console(100)[1],
        min_interval=0.5,
    )

    # Fresh epoch 1 loading_train: estimating, NO 0/0.
    d.epoch_start(1)
    t_load = _render_text(d, 100)
    assert "Loading training" in t_load
    assert "estimating" in t_load
    assert "0/0" not in t_load
    assert "load" not in t_load.lower().replace("loading", "")

    # Training batch updates bars, running metrics, and rate.
    clock[0] = 120.0
    d.batch("train", 120, 947, 480, 312.0, 410, 15)
    t_train = _render_text(d, 100)
    assert "120/947" in t_train
    assert "━" in t_train
    assert "Train (running)" in t_train
    assert "0/0" not in t_train
    assert "Target 90% acc" in t_train

    # Validation loading preserves train metrics and shows "Loading validation", NO 0/0.
    clock[0] = 180.0
    d.phase("val")
    t_vload = _render_text(d, 100)
    assert "Loading validation" in t_vload
    assert "0/0" not in t_vload
    assert "Train (ep 1)" in t_vload
    assert "0.6500" in t_vload

    # Validation running preserves completed train metrics.
    clock[0] = 190.0
    d.batch("val", 40, 127, 160, 48.0, 148, 0)
    t_val = _render_text(d, 100)
    assert "40/127" in t_val
    assert "Train (ep 1)" in t_val
    assert "0.6500" in t_val
    assert "Val (running)" in t_val
    assert "0.3000" in t_val

    # Saving preserves BOTH train and val final epoch metrics, NO 0/0.
    clock[0] = 200.0
    hist = [
        {
            "epoch": 1,
            "seconds": 100.0,
            "train": {"loss": 0.62, "accuracy": 0.86},
            "val": {"loss": 0.29, "accuracy": 0.93, "macro_f1": 0.915},
        }
    ]
    d.phase("checkpoint")
    t_save = _render_text(d, 100)
    assert "Saving checkpoint" in t_save
    assert "0/0" not in t_save
    assert "0.6500" in t_save
    assert "0.3000" in t_save

    d.epoch_end(hist, best_epoch=1)
    clock[0] = 205.0
    d.epoch_start(2)
    clock[0] = 225.0
    # 1 completed epoch took 100s (100->200), 29 remaining, 20s spent in ep 2 -> 2880s = 48m 00s.
    eta, note = d.eta_to_cap(now=clock[0])
    assert eta == pytest.approx(2880.0)
    assert note == "to cap"

    # Both 100-col and 80-col layouts fit within terminal width without clipping.
    for width in (100, 80):
        rendered = _render_text(d, width)
        assert rendered.strip()
        for line in rendered.splitlines():
            assert len(line) <= width, f"line exceeds {width} cols ({len(line)}): {line!r}"

    # Resize down then up.
    assert max(len(line) for line in _render_text(d, 80).splitlines()) <= 80
    assert max(len(line) for line in _render_text(d, 100).splitlines()) <= 100

    # No duplicate identity or scrolling log spam when enabled.
    full_100 = _render_text(d, 100)
    assert full_100.count("31ef98d00f25") == 1
    d.log("should be suppressed in live mode")
    d.close()
    assert d.closed


def test_resume_eta_and_live_context_binding(project, monkeypatch):
    root, _ = project
    write_study(
        root,
        data={"size": 64},
        model={"name": "mobilenetv2_100", "mode": "multi_task"},
        training={
            "device": "cpu",
            "precision": "fp32",
            "batch": 4,
            "accumulation": 2,
            "workers": 0,
            "epochs": 3,
            "patience": 3,
        },
    )
    cfg = load(root)
    audit(root, cfg)
    make_split(root, cfg)

    hist = [
        {
            "epoch": 1,
            "seconds": 10.0,
            "train": {"loss": 1.0, "accuracy": 0.4},
            "val": {"loss": 0.9, "accuracy": 0.5, "macro_f1": 0.45},
        }
    ]
    d = Dashboard(cfg, "abc123456789-000000000000", epochs_done=1, history=hist)
    eta, note = d.eta_to_cap()
    assert eta == pytest.approx(20.0)
    assert "pre-save" in note
    d.close()

    original = engine.Progress
    seen = []

    class SpyDashboard(Dashboard):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self)

    with use_dashboard(SpyDashboard):
        assert engine.Progress is SpyDashboard
        buf, console = _console(100)
        res = engine.train(root, cfg, stop_after=1, console=console)
        assert res["status"] == "interrupted" and seen[-1].closed
        # Resume under same bound dashboard.
        res2 = engine.train(root, cfg, resume=res["id"], console=_console(100)[1])
        assert res2["status"] == "completed" and seen[-1].closed
    assert engine.Progress is original
    assert "0/0" not in ANSI_RE.sub("", buf.getvalue())
