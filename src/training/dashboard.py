"""Rich Live training dashboard and progress display for SEEDRA."""

from __future__ import annotations

import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def extract_lrs(optimizer, cfg) -> tuple[float | None, float | None]:
    backbone_target = cfg.training.backbone_lr
    head_target = cfg.training.lr
    enc_lr = None
    head_lr = None
    if optimizer is not None:
        for group in optimizer.param_groups:
            init = group.get("initial_lr", group.get("lr"))
            if backbone_target is not None and init == backbone_target:
                enc_lr = group["lr"]
            elif init == head_target:
                head_lr = group["lr"]
        if enc_lr is None and head_lr is None and optimizer.param_groups:
            head_lr = optimizer.param_groups[0]["lr"]
    return enc_lr, head_lr


def _fmt_lr(value: float | None) -> str:
    return f"{value:.2e}" if value is not None else "—"


def _fmt_metric(value: float | None, fmt: str = ".4f") -> str:
    return f"{value:{fmt}}" if value is not None else "—"


def _fmt_acc(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "—"


def _should_enable(console) -> bool:
    if console is not None:
        return True
    if os.environ.get("SEEDRA_PROGRESS", "1") == "0":
        return False
    return bool(sys.stderr.isatty())


def _variant_tag(cfg) -> str:
    variant = cfg.model.variant
    if cfg.model.remove:
        return f"{variant}-{'-'.join(cfg.model.remove)}"
    return variant


def _best_from_history(history) -> tuple[int, float | None, float | None, float | None]:
    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_f1 = None
    best_acc = None
    best_nll = None
    for entry in history:
        val = entry["val"]
        key = (val["macro_f1"], val["accuracy"])
        if key > best_key:
            best_key = key
            best_epoch = entry["epoch"]
            best_f1 = val["macro_f1"]
            best_acc = val["accuracy"]
            best_nll = val.get("nll")
    return best_epoch, best_f1, best_acc, best_nll


_PHASE_LABELS = {
    "init": ("Initializing", "dim"),
    "loading_train": ("Loading training", "yellow"),
    "train": ("Training", "cyan"),
    "loading_val": ("Loading validation", "yellow"),
    "val": ("Validating", "green"),
    "saving": ("Saving checkpoint", "magenta"),
}


class Dashboard:
    """Stable Rich Live dashboard with progress bars, ticking timers, and preserved metrics."""

    def __init__(
        self,
        cfg,
        run_id: str,
        context=None,
        *,
        epochs_done: int = 0,
        history=None,
        console=None,
        min_interval: float = 0.5,
    ):
        self.cfg = cfg
        self.run_id = run_id
        self.context = context or {}
        self.min_interval = min_interval
        self.closed = False
        self.enabled = False
        self._live = None
        self._console = None
        self._auto_refresh = False
        self._show_summary = console is None
        self._last_render = float("-inf")
        self._started_perf = False

        now = time.monotonic()
        self._session_start = now
        self._phase_start = now
        self._epoch_start = None
        self._epoch = epochs_done
        self._epochs_done = epochs_done
        self._phase = "init"
        self._batch_index = 0
        self._total_batches = 0
        self._samples = 0
        self._loss_sum = 0.0
        self._correct = 0
        self._steps = 0
        self._rate = None
        self._enc_lr = None
        self._head_lr = None
        self._peak_vram_bytes = None

        history = history or []
        self._epoch_durations: list[float] = []
        self._resume_durations = [
            float(h["seconds"]) for h in history[-5:] if "seconds" in h and h["seconds"] is not None
        ]
        self._total_history_seconds = sum(
            float(h["seconds"]) for h in history if h.get("seconds") is not None
        )
        self._best_epoch, self._best_f1, self._best_acc, self._best_nll = _best_from_history(
            history
        )
        if history:
            last = history[-1]
            self._prev_epoch = last["epoch"]
            self._prev_val_loss = last["val"]["loss"]
            self._prev_val_acc = last["val"]["accuracy"]
            self._last_val_f1 = last["val"]["macro_f1"]
            self._train_epoch = last["epoch"]
            self._train_loss = last["train"]["loss"]
            self._train_acc = last["train"]["accuracy"]
            self._val_epoch = last["epoch"]
            self._val_loss = last["val"]["loss"]
            self._val_acc = last["val"]["accuracy"]
        else:
            self._prev_epoch = None
            self._prev_val_loss = None
            self._prev_val_acc = None
            self._last_val_f1 = None
            self._train_epoch = None
            self._train_loss = None
            self._train_acc = None
            self._val_epoch = None
            self._val_loss = None
            self._val_acc = None
        self._train_running = False
        self._val_running = False

        if _should_enable(console):
            try:
                from rich.console import Console
                from rich.live import Live
            except ImportError:
                return
            self._console = console if console is not None else Console(stderr=True)
            interactive = bool(getattr(self._console, "is_interactive", False))
            self._auto_refresh = interactive
            self._show_summary = self._show_summary or interactive
            self._live = Live(
                get_renderable=self._build_renderable,
                console=self._console,
                auto_refresh=interactive,
                refresh_per_second=2,
                transient=interactive,
            )
            self._live.start()
            self.enabled = True

    def _sample_vram(self) -> None:
        if self.cfg.training.device == "cuda" and torch.cuda.is_available():
            current = torch.cuda.max_memory_allocated()
            if self._peak_vram_bytes is None or current > self._peak_vram_bytes:
                self._peak_vram_bytes = current

    def epoch_start(self, epoch: int) -> None:
        now = time.monotonic()
        self._epoch = epoch
        self._epoch_start = now
        self._phase_start = now
        self._phase = "loading_train"
        self._batch_index = 0
        self._total_batches = 0
        self._samples = 0
        self._loss_sum = 0.0
        self._correct = 0
        self._steps = 0
        self._rate = None
        self._train_running = False
        self._val_running = False
        self._render(force=True)

    def phase(self, name: str) -> None:
        now = time.monotonic()
        if name == "val":
            self._phase = "loading_val"
            self._train_running = False
            self._val_running = False
        elif name in ("checkpoint", "saving"):
            self._phase = "saving"
            self._train_running = False
            self._val_running = False
        elif name == "train":
            self._phase = "loading_train"
        else:
            self._phase = name
        self._phase_start = now
        self._batch_index = 0
        self._total_batches = 0
        self._samples = 0
        self._loss_sum = 0.0
        self._correct = 0
        self._rate = None
        self._sample_vram()
        self._render(force=True)

    def batch(
        self,
        phase: str,
        batch_index: int,
        total_batches: int,
        samples: int,
        loss_sum: float,
        correct: int,
        steps: int,
        optimizer=None,
    ) -> None:
        now = time.monotonic()
        if phase != self._phase:
            self._phase = phase
            self._phase_start = now
        self._batch_index = batch_index
        self._total_batches = total_batches
        self._samples = samples
        self._loss_sum = loss_sum
        self._correct = correct
        elapsed = now - self._phase_start
        self._rate = samples / elapsed if elapsed > 0 and samples else None
        if phase == "train":
            self._steps = steps
            self._train_running = True
            self._train_epoch = self._epoch
            self._train_loss = loss_sum / samples if samples else None
            self._train_acc = correct / samples if samples else None
        elif phase == "val":
            self._val_running = True
            self._val_epoch = self._epoch
            self._val_loss = loss_sum / samples if samples else None
            self._val_acc = correct / samples if samples else None
        if optimizer is not None:
            enc_lr, head_lr = extract_lrs(optimizer, self.cfg)
            self._enc_lr = enc_lr
            self._head_lr = head_lr
        self._sample_vram()
        self._render(force=batch_index == total_batches)

    def epoch_end(self, history, best_epoch: int) -> None:
        now = time.monotonic()
        if self._epoch_start is not None:
            self._epoch_durations.append(now - self._epoch_start)
            self._epoch_durations = self._epoch_durations[-5:]
            self._epoch_start = None
        self._epochs_done = len(history)
        self._best_epoch = best_epoch
        self._train_running = False
        self._val_running = False
        if history:
            self._total_history_seconds = sum(
                float(h["seconds"]) for h in history if h.get("seconds") is not None
            )
            last = history[-1]
            self._train_epoch = last["epoch"]
            self._train_loss = last["train"]["loss"]
            self._train_acc = last["train"]["accuracy"]
            self._val_epoch = last["epoch"]
            self._val_loss = last["val"]["loss"]
            self._val_acc = last["val"]["accuracy"]
            self._prev_epoch = last["epoch"]
            self._prev_val_loss = last["val"]["loss"]
            self._prev_val_acc = last["val"]["accuracy"]
            self._last_val_f1 = last["val"]["macro_f1"]
            best_entry = next((e for e in history if e.get("epoch") == best_epoch), None)
            if best_entry is None and 1 <= best_epoch <= len(history):
                best_entry = history[best_epoch - 1]
            if best_entry is not None:
                best_val = best_entry["val"]
                self._best_f1 = best_val["macro_f1"]
                self._best_acc = best_val["accuracy"]
                self._best_nll = best_val.get("nll")
        self._sample_vram()
        self._render(force=True)

    def eta_to_cap(self, now: float | None = None, phase_eta: float | None = None):
        if now is None:
            now = time.monotonic()
        remaining = max(0, self.cfg.training.epochs - self._epochs_done)
        if remaining == 0:
            return 0.0, "cap reached"
        if self._epoch_durations:
            mean_ep = sum(self._epoch_durations) / len(self._epoch_durations)
            note = "to cap"
        elif self._resume_durations:
            mean_ep = sum(self._resume_durations) / len(self._resume_durations)
            note = "to cap, pre-save est."
        else:
            return None, "estimating"
        curr_spent = max(0.0, now - self._epoch_start) if self._epoch_start is not None else 0.0
        raw = mean_ep * remaining - curr_spent
        if self._epoch_start is not None:
            floor = mean_ep * max(0, remaining - 1) + (phase_eta or 0.0)
            return max(floor, raw), note
        return max(0.0, raw), note

    def log(self, message: str) -> None:
        if self.enabled:
            return
        print(message, file=sys.stderr, flush=True)

    def _build_renderable(self, width: int | None = None):
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        cfg = self.cfg
        term_w = width or (self._console.size.width if self._console is not None else 100)
        compact = term_w < 94

        phase_label, phase_style = _PHASE_LABELS.get(self._phase, (self._phase, "white"))
        phase_elapsed = max(0.0, now - self._phase_start)
        session_elapsed = max(0.0, now - self._session_start)
        if (
            self._phase in ("train", "val")
            and self._batch_index > 0
            and self._total_batches >= self._batch_index
        ):
            phase_eta = (phase_elapsed / self._batch_index) * (
                self._total_batches - self._batch_index
            )
        else:
            phase_eta = None

        cap_eta, cap_note = self.eta_to_cap(now=now, phase_eta=phase_eta)
        cap = cfg.training.epochs
        short_id = self.run_id.split("-")[0][:12]
        suite_idx = self.context.get("suite_index")
        suite_total = self.context.get("suite_total")
        stage = self.context.get("stage")

        head = Table.grid(expand=True)
        head.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
        head.add_column(justify="right", no_wrap=True)
        title = (
            f"{cfg.model.name} {_variant_tag(cfg)} · {cfg.data.view} {cfg.data.size}px · {short_id}"
        )
        if suite_idx and suite_total and suite_total > 1:
            if stage and not compact:
                title += f"  [{suite_idx}/{suite_total} {stage}]"
            else:
                title += f" [{suite_idx}/{suite_total}]"
        head.add_row(Text(title, style="bold"), Text(phase_label, style=f"bold {phase_style}"))

        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(width=8 if compact else 10, no_wrap=True, style="bold")
        bars.add_column(ratio=1, no_wrap=True)
        bars.add_column(width=14, justify="right", no_wrap=True)

        ep_pct = (100.0 * self._epochs_done / cap) if cap else 0.0
        bars.add_row(
            "Epochs",
            ProgressBar(
                total=cap,
                completed=self._epochs_done,
                width=None,
                style="grey35",
                complete_style="cyan",
                finished_style="green",
            ),
            Text(f"{self._epochs_done}/{cap} ({ep_pct:.0f}%)", style="cyan"),
        )

        if self._phase in ("train", "val") and self._total_batches > 0:
            b_label = "Train" if self._phase == "train" else "Val"
            b_color = "cyan" if self._phase == "train" else "green"
            b_pct = 100.0 * self._batch_index / self._total_batches
            bars.add_row(
                b_label,
                ProgressBar(
                    total=self._total_batches,
                    completed=self._batch_index,
                    width=None,
                    style="grey35",
                    complete_style=b_color,
                    finished_style="green",
                ),
                Text(f"{self._batch_index}/{self._total_batches} ({b_pct:.0f}%)", style=b_color),
            )
        elif self._phase == "saving":
            bars.add_row(
                "Save",
                ProgressBar(
                    total=1,
                    completed=0,
                    pulse=True,
                    width=None,
                    style="grey35",
                    pulse_style="magenta",
                ),
                Text("saving", style="magenta"),
            )
        elif self._phase == "loading_val":
            bars.add_row(
                "Val",
                ProgressBar(
                    total=1,
                    completed=0,
                    pulse=True,
                    width=None,
                    style="grey35",
                    pulse_style="yellow",
                ),
                Text("loading", style="yellow"),
            )
        elif self._phase == "loading_train":
            bars.add_row(
                "Train",
                ProgressBar(
                    total=1,
                    completed=0,
                    pulse=True,
                    width=None,
                    style="grey35",
                    pulse_style="yellow",
                ),
                Text("loading", style="yellow"),
            )
        else:
            bars.add_row(
                "Phase",
                ProgressBar(
                    total=1, completed=0, pulse=True, width=None, style="grey35", pulse_style="cyan"
                ),
                Text("starting", style="dim"),
            )

        rem_str = "estimating" if cap_eta is None else f"{format_duration(cap_eta)} ({cap_note})"
        timing = Text()
        timing.append("Elapsed ", style="dim")
        timing.append(format_duration(session_elapsed), style="bold")
        timing.append("  ·  Phase ETA ", style="dim")
        timing.append(format_duration(phase_eta), style="bold")
        if compact:
            timing.append("  ·  Rem ", style="dim")
            timing.append(
                "estimating" if cap_eta is None else format_duration(cap_eta),
                style="bold",
            )
        else:
            timing.append("  ·  Est. remaining ", style="dim")
            timing.append(rem_str, style="bold")

        if self._train_running:
            tr_tag = "Train (running)"
            tr_loss, tr_acc = self._train_loss, self._train_acc
        elif self._train_epoch is not None:
            tr_tag = f"Train (ep {self._train_epoch})"
            tr_loss, tr_acc = self._train_loss, self._train_acc
        else:
            tr_tag = "Train"
            tr_loss, tr_acc = None, None

        if self._val_running:
            va_tag = "Val (running)"
            va_loss, va_acc = self._val_loss, self._val_acc
            va_f1 = None
        elif self._phase == "loading_val":
            if self._prev_epoch is not None:
                va_tag = f"Val (prev ep {self._prev_epoch})"
                va_loss, va_acc, va_f1 = self._prev_val_loss, self._prev_val_acc, self._last_val_f1
            else:
                va_tag = "Val (pending)"
                va_loss, va_acc, va_f1 = None, None, None
        elif self._val_epoch is not None:
            va_tag = f"Val (ep {self._val_epoch})"
            va_loss, va_acc, va_f1 = self._val_loss, self._val_acc, self._last_val_f1
        else:
            va_tag = "Val (pending)"
            va_loss, va_acc, va_f1 = None, None, None

        def _metric_text(tag, loss, acc, f1=None, show_target=False):
            t = Text()
            t.append(f"{tag} ", style="bold")
            t.append("loss ", style="dim")
            t.append(_fmt_metric(loss))
            t.append(" acc ", style="dim")
            acc_style = "bold green" if (show_target and acc is not None and acc >= 0.90) else ""
            t.append(_fmt_acc(acc), style=acc_style)
            if f1 is not None:
                t.append(" F1 ", style="dim")
                t.append(_fmt_metric(f1))
            return t

        patience_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch else 0
        best_line = Text()
        best_line.append("Best F1 ", style="dim")
        best_line.append(_fmt_metric(self._best_f1), style="bold green" if self._best_f1 else "")
        best_line.append(f" (ep {self._best_epoch or '—'})", style="dim")
        if not compact:
            best_line.append("  ·  Last F1 ", style="dim")
            best_line.append(_fmt_metric(self._last_val_f1))
        best_line.append("  ·  Patience ", style="dim")
        best_line.append(f"{patience_used}/{cfg.training.patience}", style="bold")
        best_line.append("  ·  Target 90% acc", style="dim")

        vram = (
            f"{self._peak_vram_bytes / (1024**3):.2f} GiB"
            if self._peak_vram_bytes is not None
            else "n/a"
        )
        rate_str = f"{self._rate:.1f}" if self._rate is not None else "—"
        sec = Text(style="dim")
        lr_part = (
            f"LR {_fmt_lr(self._enc_lr)}/{_fmt_lr(self._head_lr)}"
            if cfg.training.backbone_lr is not None
            else f"LR {_fmt_lr(self._head_lr)}"
        )
        if compact:
            sec.append(f"{rate_str} img/s · {self._steps} upd · {lr_part} · VRAM {vram}")
        else:
            sec.append(f"{rate_str} img/s  ·  {self._steps} updates  ·  {lr_part}  ·  VRAM {vram}")

        if compact:
            body = Group(
                head,
                bars,
                timing,
                _metric_text(tr_tag, tr_loss, tr_acc),
                _metric_text(va_tag, va_loss, va_acc, va_f1, show_target=True),
                best_line,
                sec,
            )
            return Panel(body, padding=(0, 1), border_style="bright_black", expand=True)

        metrics = Table.grid(expand=True, padding=(0, 1))
        metrics.add_column(justify="left", ratio=1, no_wrap=True)
        metrics.add_column(justify="right", no_wrap=True)
        metrics.add_row(
            _metric_text(tr_tag, tr_loss, tr_acc),
            _metric_text(va_tag, va_loss, va_acc, va_f1, show_target=True),
        )
        body = Group(head, bars, timing, metrics, best_line, sec)
        return Panel(body, padding=(0, 1), border_style="bright_black", expand=True)

    def render(self, width: int | None = None):
        """Return the current renderable without touching the Live context (for tests/previews)."""
        return self._build_renderable(width=width)

    def render_summary(self):
        """Return the completion summary renderable without touching the Live context."""
        return self._summary_renderable()

    def _completion_state(self) -> tuple[str, str, str]:
        cfg = self.cfg
        cap = cfg.training.epochs
        pat_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch > 0 else 0
        pat_hit = self._best_epoch > 0 and pat_used >= cfg.training.patience
        if pat_hit:
            status = "Completed"
            stop_reason = f"early-stopped (patience {pat_used}/{cfg.training.patience})"
        elif self._epochs_done >= cap:
            status = "Completed"
            stop_reason = f"max epochs reached ({cap}/{cap})"
        else:
            status = "Paused"
            stop_reason = f"paused at epoch {self._epochs_done}/{cap}"
        total_seconds = max(time.monotonic() - self._session_start, self._total_history_seconds)
        return status, stop_reason, format_duration(total_seconds)

    def _render(self, force: bool = False) -> None:
        if not self.enabled or self.closed or self._live is None:
            return
        if self._auto_refresh and not force:
            return
        now = time.monotonic()
        if not force and (now - self._last_render) < self.min_interval:
            return
        self._last_render = now
        self._live.update(self._build_renderable(), refresh=True)

    def _summary_renderable(self):
        from rich.panel import Panel
        from rich.text import Text

        cfg = self.cfg
        cap = cfg.training.epochs
        status, stop_reason, elapsed = self._completion_state()
        target_note = ""
        if self._best_acc is not None:
            target_note = " (≥90%)" if self._best_acc >= 0.90 else " (<90%)"
        ckpt = f"models/{cfg.model.name}/checkpoints/best.pt"
        nll_part = f" · val NLL {_fmt_metric(self._best_nll)}" if self._best_nll is not None else ""
        text = Text()
        text.append(status, style="bold green" if status == "Completed" else "bold yellow")
        text.append(
            f" · {cfg.model.name} {_variant_tag(cfg)} · {cfg.data.view} {cfg.data.size}px"
            f" · ep {self._epochs_done}/{cap} · {elapsed} · {stop_reason}\n"
        )
        text.append(
            f"Best ep {self._best_epoch} · val macro-F1 {_fmt_metric(self._best_f1)}"
            f" · val acc {_fmt_acc(self._best_acc)}{target_note}{nll_part} · {ckpt}"
        )
        return Panel(
            text,
            padding=(0, 1),
            border_style="green" if status == "Completed" else "yellow",
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        exc_type = sys.exc_info()[0]
        if self.enabled and self._live is not None:
            self._live.stop()
            if exc_type is KeyboardInterrupt:
                if self._epochs_done > 0:
                    self._console.print(
                        f"[yellow]Interrupted[/yellow] · saved epoch "
                        f"{self._epochs_done}/{self.cfg.training.epochs} · "
                        f"resume: python src/train.py --resume"
                    )
                else:
                    self._console.print("[yellow]Interrupted[/yellow] before first saved epoch")
            elif exc_type is None and self._epochs_done > 0 and self._show_summary:
                self._console.print(self._summary_renderable())


class TrainingDashboard(Dashboard):
    """Rich Live dashboard for the unified 8-model SEEDRA + matched-baselines trainer."""

    def __init__(
        self,
        cfg,
        run_id: str,
        context=None,
        *,
        root: Path | None = None,
        model_spec=None,
        queue_index: int = 1,
        queue_total: int = 8,
        epochs_done: int = 0,
        history=None,
        console=None,
        min_interval: float = 0.5,
    ):
        # Always initialize subclass attributes BEFORE super().__init__ (Live renders immediately).
        self._root = Path(root) if root is not None else Path(".")
        self._model_spec = model_spec
        self._queue_index = int(queue_index)
        self._queue_total = int(queue_total)
        self._comp_cls: float | None = None
        self._comp_mask: float | None = None
        self._comp_cam: float | None = None
        self._comp_total: float | None = None
        self._val_nll: float | None = None
        self._free_gib: float | None = None
        self._last_disk_check = 0.0
        if history:
            last_tr = history[-1].get("train", {})
            last_va = history[-1].get("val", {})
            self._comp_cls = last_tr.get("cls_loss")
            self._comp_mask = last_tr.get("mask_loss")
            self._comp_cam = last_tr.get("cam_loss")
            self._comp_total = last_tr.get("loss")
            self._val_nll = last_va.get("nll")
        super().__init__(
            cfg,
            run_id,
            context=context,
            epochs_done=epochs_done,
            history=history,
            console=console,
            min_interval=min_interval,
        )

    def set_components(
        self, cls_loss: float, mask_loss: float, cam_loss: float, total_loss: float
    ) -> None:
        self._comp_cls = cls_loss
        self._comp_mask = mask_loss
        self._comp_cam = cam_loss
        self._comp_total = total_loss

    def epoch_end(self, history, best_epoch: int) -> None:
        if history:
            self._val_nll = history[-1].get("val", {}).get("nll")
        super().epoch_end(history, best_epoch)

    def _free_disk_gib(self) -> float | None:
        now = time.monotonic()
        if self._free_gib is None or (now - self._last_disk_check) >= 15.0:
            self._last_disk_check = now
            try:
                self._free_gib = shutil.disk_usage(self._root).free / 2**30
            except OSError:
                self._free_gib = None
        return self._free_gib

    def _build_renderable(self, width: int | None = None):
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        cfg = self.cfg
        term_w = width or (self._console.size.width if self._console is not None else 100)
        compact = term_w < 96

        phase_label, phase_style = _PHASE_LABELS.get(self._phase, (self._phase, "cyan"))
        phase_elapsed = max(0.0, now - self._phase_start)
        session_elapsed = max(0.0, now - self._session_start)
        if (
            self._phase in ("train", "val")
            and self._batch_index > 0
            and self._total_batches >= self._batch_index
        ):
            phase_eta = (phase_elapsed / self._batch_index) * (
                self._total_batches - self._batch_index
            )
        else:
            phase_eta = None
        cap_eta, cap_note = self.eta_to_cap(now=now, phase_eta=phase_eta)
        cap = cfg.training.epochs

        if self._model_spec is not None:
            title = (
                f"[{self._queue_index}/{self._queue_total}] {self._model_spec.display_name} "
                f"({self._model_spec.key}) · s{cfg.training.seed} · {cfg.data.size}px"
            )
        else:
            title = (
                f"[{self._queue_index}/{self._queue_total}] {self.run_id} · "
                f"s{cfg.training.seed} · {cfg.data.size}px"
            )

        head = Table.grid(expand=True)
        head.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
        head.add_column(justify="right", no_wrap=True)
        head.add_row(Text(title, style="bold"), Text(phase_label, style=f"bold {phase_style}"))

        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(width=8 if compact else 10, no_wrap=True, style="bold")
        bars.add_column(ratio=1, no_wrap=True)
        bars.add_column(width=14, justify="right", no_wrap=True)
        bars.add_row(
            "Epochs",
            ProgressBar(
                total=cap,
                completed=self._epochs_done,
                width=None,
                style="grey35",
                complete_style="cyan",
                finished_style="green",
            ),
            Text(f"{self._epochs_done}/{cap}", style="cyan"),
        )
        if self._phase in ("train", "val") and self._total_batches > 0:
            bars.add_row(
                "Train" if self._phase == "train" else "Val",
                ProgressBar(
                    total=self._total_batches,
                    completed=self._batch_index,
                    width=None,
                    style="grey35",
                    complete_style="green" if self._phase == "val" else "cyan",
                ),
                Text(f"{self._batch_index}/{self._total_batches}"),
            )
        else:
            bars.add_row(
                "Phase",
                ProgressBar(
                    total=1,
                    completed=0,
                    pulse=True,
                    width=None,
                    style="grey35",
                    pulse_style="yellow",
                ),
                Text(phase_label, style=phase_style),
            )

        timing = Text()
        timing.append("Elapsed ", style="dim")
        timing.append(format_duration(session_elapsed), style="bold")
        timing.append("  ·  Phase ETA ", style="dim")
        timing.append(format_duration(phase_eta), style="bold")
        timing.append("  ·  Rem ", style="dim")
        timing.append(
            "estimating" if cap_eta is None else f"{format_duration(cap_eta)} ({cap_note})",
            style="bold",
        )
        rate_str = f"{self._rate:.1f} img/s" if self._rate is not None else "— img/s"
        timing.append(f"  ·  {rate_str}", style="dim")

        losses = Text()
        losses.append("Train ", style="bold")
        losses.append(
            f"tot {_fmt_metric(self._comp_total if self._comp_total is not None else self._train_loss)} "
            f"(cls {_fmt_metric(self._comp_cls)} mask {_fmt_metric(self._comp_mask)} cam {_fmt_metric(self._comp_cam)}) "
            f"acc {_fmt_acc(self._train_acc)}"
        )

        val_line = Text()
        val_line.append("Val   ", style="bold")
        val_line.append(
            f"loss {_fmt_metric(self._val_loss)} NLL {_fmt_metric(self._val_nll)} "
            f"acc {_fmt_acc(self._val_acc)} F1 {_fmt_metric(self._last_val_f1)}  |  "
            f"Best F1 {_fmt_metric(self._best_f1)} @ep{self._best_epoch or '—'}"
        )

        pat_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch else 0
        vram = (
            f"{self._peak_vram_bytes / (1024**3):.2f} GiB"
            if self._peak_vram_bytes is not None
            else "n/a"
        )
        free_d = self._free_disk_gib()
        free_str = f"{free_d:.1f} GiB" if free_d is not None else "n/a"
        res = Text(style="dim")
        res.append(
            f"Patience {pat_used}/{cfg.training.patience} · "
            f"Batch {cfg.training.batch}×{cfg.training.accumulation} · "
            f"LR {_fmt_lr(self._enc_lr)}/{_fmt_lr(self._head_lr)} · "
            f"VRAM {vram} · Free {free_str}"
        )
        return Panel(
            Group(head, bars, timing, losses, val_line, res),
            padding=(0, 1),
            border_style="bright_black",
            expand=True,
        )

    def _summary_renderable(self):
        from rich.panel import Panel
        from rich.text import Text

        cfg = self.cfg
        cap = cfg.training.epochs
        status, stop_reason, elapsed = self._completion_state()
        label = (
            f"[{self._queue_index}/{self._queue_total}] {self._model_spec.display_name} "
            f"({self._model_spec.key}, s{cfg.training.seed})"
            if self._model_spec is not None
            else f"{self.run_id} (s{cfg.training.seed})"
        )
        text = Text()
        text.append(status, style="bold green" if status == "Completed" else "bold yellow")
        text.append(f" · {label} · ep {self._epochs_done}/{cap} · {elapsed} · {stop_reason}\n")
        text.append(
            f"Best ep {self._best_epoch} · val macro-F1 {_fmt_metric(self._best_f1)} · "
            f"val acc {_fmt_acc(self._best_acc)} · val NLL {_fmt_metric(self._best_nll)}"
        )
        return Panel(
            text, padding=(0, 1), border_style="green" if status == "Completed" else "yellow"
        )

    def log_plain(self, message: str) -> None:
        if not self.enabled:
            print(message, file=sys.stderr, flush=True)


@contextmanager
def use_dashboard(dashboard_cls=Dashboard):
    """Temporarily bind engine.Progress without modifying locked src/training/engine.py."""
    from seedra.training import engine

    previous = engine.Progress
    engine.Progress = dashboard_cls
    try:
        yield
    finally:
        engine.Progress = previous


__all__ = [
    "Dashboard",
    "TrainingDashboard",
    "extract_lrs",
    "format_duration",
    "use_dashboard",
]
