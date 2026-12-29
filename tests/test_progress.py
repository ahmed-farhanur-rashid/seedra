"""Tests for the graphical Rich Live dashboard in src/training/dashboard.py."""

import io
import re

import pytest
from conftest import write_study
from rich.console import Console

from seedra.config import load
from seedra.data.manifest import audit
from seedra.data.splits import make_split
from seedra.models.revised_seedra import get_model_spec
from seedra.training import engine
from seedra.training.dashboard import Dashboard, TrainingDashboard, use_dashboard

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def _render_text(dash, width):
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=False, width=width, color_system=None)
    c.print(dash.render(width=width))
    return buf.getvalue()


def _render_summary_text(dash, width=120):
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=False, width=width, color_system=None)
    c.print(dash.render_summary())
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
    monkeypatch.setattr("seedra.training.dashboard.time.monotonic", lambda: clock[0])
    d = Dashboard(
        cfg,
        "31ef98d00f25-45f43883c060",
        {"stage": "proposed", "suite_index": 1, "suite_total": 3},
        console=_console(100)[1],
        min_interval=0.5,
    )

    d.epoch_start(1)
    t_load = _render_text(d, 100)
    assert "Loading training" in t_load
    assert "estimating" in t_load
    assert "0/0" not in t_load
    assert "load" not in t_load.lower().replace("loading", "")

    clock[0] = 120.0
    d.batch("train", 120, 947, 480, 312.0, 410, 15)
    t_train = _render_text(d, 100)
    assert "120/947" in t_train
    assert "━" in t_train
    assert "Train (running)" in t_train
    assert "0/0" not in t_train
    assert "Target 90% acc" in t_train

    clock[0] = 180.0
    d.phase("val")
    t_vload = _render_text(d, 100)
    assert "Loading validation" in t_vload
    assert "0/0" not in t_vload
    assert "Train (ep 1)" in t_vload
    assert "0.6500" in t_vload

    clock[0] = 190.0
    d.batch("val", 40, 127, 160, 48.0, 148, 0)
    t_val = _render_text(d, 100)
    assert "40/127" in t_val
    assert "Train (ep 1)" in t_val
    assert "0.6500" in t_val
    assert "Val (running)" in t_val
    assert "0.3000" in t_val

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
    eta, note = d.eta_to_cap(now=clock[0])
    assert eta == pytest.approx(2880.0)
    assert note == "to cap"

    for width in (100, 80):
        rendered = _render_text(d, width)
        assert rendered.strip()
        for line in rendered.splitlines():
            assert len(line) <= width, f"line exceeds {width} cols ({len(line)}): {line!r}"

    full_100 = _render_text(d, 100)
    assert full_100.count("31ef98d00f25") == 1
    d.log("should be suppressed in live mode")
    d.close()
    assert d.closed


def test_training_dashboard_components_and_val_nll(tmp_path):
    write_study(
        tmp_path,
        data={"size": 512, "view": "uncropped"},
        model={"name": "convnext_dino", "variant": "A6", "mode": "multi_task"},
        training={"epochs": 50, "patience": 12, "batch": 4, "accumulation": 8},
    )
    cfg = load(tmp_path)
    dash = TrainingDashboard(
        cfg,
        "seedra-abc123",
        root=tmp_path,
        model_spec=get_model_spec("seedra"),
        queue_index=1,
        queue_total=8,
        console=_console(110)[1],
    )
    dash.epoch_start(1)
    dash.set_components(0.41, 0.03, 0.02, 0.46)
    dash.batch("train", 10, 100, 40, 18.4, 34, 2)
    dash.epoch_end(
        [
            {
                "epoch": 1,
                "seconds": 30.0,
                "train": {
                    "loss": 0.46,
                    "cls_loss": 0.41,
                    "mask_loss": 0.03,
                    "cam_loss": 0.02,
                    "accuracy": 0.85,
                },
                "val": {"loss": 0.25, "nll": 0.72, "accuracy": 0.91, "macro_f1": 0.90},
            }
        ],
        best_epoch=1,
    )
    rendered = _render_text(dash, 110)
    assert "[1/8] Full revised SEEDRA" in rendered
    assert "NLL 0.7200" in rendered
    assert "Patience 0/12" in rendered
    dash.close()


def test_dashboard_completion_summary_uses_best_epoch_nll_not_final_epoch(monkeypatch, tmp_path):
    """Regression test: completion summary must report best-epoch NLL, never final-epoch NLL."""
    write_study(
        tmp_path,
        data={"size": 224, "view": "cropped"},
        model={"name": "convnext_tiny", "variant": "A6", "mode": "multi_task"},
        training={"epochs": 50, "patience": 12, "batch": 4, "accumulation": 8},
    )
    cfg = load(tmp_path)
    clock = [1000.0]
    monkeypatch.setattr("seedra.training.dashboard.time.monotonic", lambda: clock[0])

    # Build a 14-epoch history where best epoch is 2 (NLL 0.5168) and final epoch 14 overfits
    # with dramatically worse NLL (2.4567).
    history = []
    for ep in range(1, 15):
        if ep == 2:
            val_acc, val_f1, val_nll = 0.8573, 0.8296, 0.5168
        elif ep == 1:
            val_acc, val_f1, val_nll = 0.8000, 0.7700, 0.7500
        else:
            val_acc = 0.8100
            val_f1 = 0.7800
            val_nll = 0.9000 + 0.129725 * (ep - 2)  # reaches 2.4567 at ep 14
        history.append(
            {
                "epoch": ep,
                "seconds": 30.0,
                "train": {
                    "loss": 0.30,
                    "cls_loss": 0.25,
                    "mask_loss": 0.03,
                    "cam_loss": 0.02,
                    "accuracy": 0.92,
                },
                "val": {"loss": val_nll, "nll": val_nll, "accuracy": val_acc, "macro_f1": val_f1},
            }
        )
    assert history[-1]["val"]["nll"] == pytest.approx(2.4567, abs=1e-4)

    dash = TrainingDashboard(
        cfg,
        "seedra-regtest",
        root=tmp_path,
        model_spec=get_model_spec("seedra"),
        queue_index=1,
        queue_total=8,
        console=_console(130)[1],
    )
    for ep in range(1, 15):
        clock[0] += 30.0
        dash.epoch_end(history[:ep], best_epoch=2 if ep >= 2 else 1)

    summary = _render_summary_text(dash, width=140)
    assert "Completed" in summary
    assert "ep 14/50" in summary
    assert "7m 00s" in summary
    assert "early-stopped (patience 12/12)" in summary
    assert "Best ep 2" in summary
    assert "val macro-F1 0.8296" in summary
    assert "val acc 85.7%" in summary
    assert "val NLL 0.5168" in summary
    assert "2.4567" not in summary
    dash.close()

    # Resumed dashboard constructed directly from history must also show best-epoch NLL (0.5168).
    resumed = TrainingDashboard(
        cfg,
        "seedra-regtest",
        root=tmp_path,
        model_spec=get_model_spec("seedra"),
        queue_index=1,
        queue_total=8,
        epochs_done=14,
        history=history,
        console=_console(130)[1],
    )
    res_summary = _render_summary_text(resumed, width=140)
    assert "Best ep 2" in res_summary
    assert "val NLL 0.5168" in res_summary
    assert "2.4567" not in res_summary
    assert "early-stopped (patience 12/12)" in res_summary
    resumed.close()

    # Base Dashboard summary must likewise report best-epoch NLL & max-epochs / paused reasons.
    base_paused = Dashboard(
        cfg,
        "convnext_tiny-test",
        epochs_done=5,
        history=history[:5],
        console=_console(130)[1],
    )
    paused_txt = _render_summary_text(base_paused, width=140)
    assert "Paused" in paused_txt
    assert "paused at epoch 5/50" in paused_txt
    assert "val NLL 0.5168" in paused_txt
    base_paused.close()

    write_study(
        tmp_path,
        data={"size": 224, "view": "cropped"},
        model={"name": "convnext_tiny", "variant": "A0", "mode": "multi_task"},
        training={"epochs": 3, "patience": 12, "batch": 4, "accumulation": 8},
    )
    cfg_cap = load(tmp_path)
    cap_dash = TrainingDashboard(
        cfg_cap,
        "convnext_tiny-cap",
        root=tmp_path,
        model_spec=get_model_spec("convnext_tiny"),
        epochs_done=3,
        history=history[:3],
        console=_console(130)[1],
    )
    cap_txt = _render_summary_text(cap_dash, width=140)
    assert "Completed" in cap_txt
    assert "max epochs reached (3/3)" in cap_txt
    assert "Best ep 2" in cap_txt
    assert "val NLL 0.5168" in cap_txt
    cap_dash.close()


def test_resume_eta_and_live_context_binding(project):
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
        res2 = engine.train(root, cfg, resume=res["id"], console=_console(100)[1])
        assert res2["status"] == "completed" and seen[-1].closed
    assert engine.Progress is original
    assert "0/0" not in ANSI_RE.sub("", buf.getvalue())
