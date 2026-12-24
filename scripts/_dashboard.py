"""Graphical Rich Live dashboard for training, keeping src/ untouched for run identity."""

import os
import sys
import time
from contextlib import contextmanager

import torch


def format_duration(seconds):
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


def extract_lrs(optimizer, cfg):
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


def _fmt_lr(value):
    return f"{value:.2e}" if value is not None else "—"


def _fmt_metric(value, fmt=".4f"):
    return f"{value:{fmt}}" if value is not None else "—"


def _fmt_acc(value):
    return f"{value * 100:.1f}%" if value is not None else "—"


def _should_enable(console):
    if console is not None:
        return True
    if os.environ.get("SEEDRA_PROGRESS", "1") == "0":
        return False
    return bool(sys.stderr.isatty())


def _variant_tag(cfg):
    variant = cfg.model.variant
    if cfg.model.remove:
        return f"{variant}-{'-'.join(cfg.model.remove)}"
    return variant


def _best_from_history(history):
    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_f1 = None
    best_acc = None
    for entry in history:
        val = entry["val"]
        key = (val["macro_f1"], val["accuracy"])
        if key > best_key:
            best_key = key
            best_epoch = entry["epoch"]
            best_f1 = val["macro_f1"]
            best_acc = val["accuracy"]
    return best_epoch, best_f1, best_acc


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
        run_id,
        context=None,
        *,
        epochs_done=0,
        history=None,
        console=None,
        min_interval=0.5,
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
        self._epoch_durations = []
        self._resume_durations = [
            float(h["seconds"]) for h in history[-5:] if "seconds" in h and h["seconds"] is not None
        ]
        self._best_epoch, self._best_f1, self._best_acc = _best_from_history(history)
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

    def _sample_vram(self):
        if self.cfg.training.device == "cuda" and torch.cuda.is_available():
            current = torch.cuda.max_memory_allocated()
            if self._peak_vram_bytes is None or current > self._peak_vram_bytes:
                self._peak_vram_bytes = current

    def epoch_start(self, epoch):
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

    def phase(self, name):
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
        phase,
        batch_index,
        total_batches,
        samples,
        loss_sum,
        correct,
        steps,
        optimizer=None,
    ):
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

    def epoch_end(self, history, best_epoch):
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
            if 1 <= best_epoch <= len(history):
                best_val = history[best_epoch - 1]["val"]
                self._best_f1 = best_val["macro_f1"]
                self._best_acc = best_val["accuracy"]
        self._sample_vram()
        self._render(force=True)

    def eta_to_cap(self, now=None, phase_eta=None):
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

    def log(self, message):
        if self.enabled:
            return
        print(message, file=sys.stderr, flush=True)

    def _build_renderable(self, width=None):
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

        # Header line: single identity, optional suite position, styled phase badge.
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
        left_hdr = Text(title, style="bold")
        right_hdr = Text(phase_label, style=f"bold {phase_style}")
        head.add_row(left_hdr, right_hdr)

        # Progress bars: epochs against cap + current phase batches, stretched edge-to-edge.
        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(width=8 if compact else 10, no_wrap=True, style="bold")
        bars.add_column(ratio=1, no_wrap=True)
        bars.add_column(width=14, justify="right", no_wrap=True)

        ep_pct = (100.0 * self._epochs_done / cap) if cap else 0.0
        ep_bar = ProgressBar(
            total=cap,
            completed=self._epochs_done,
            width=None,
            style="grey35",
            complete_style="cyan",
            finished_style="green",
        )
        ep_txt = f"{self._epochs_done}/{cap} ({ep_pct:.0f}%)"
        bars.add_row("Epochs", ep_bar, Text(ep_txt, style="cyan"))

        if self._phase in ("train", "val") and self._total_batches > 0:
            b_label = "Train" if self._phase == "train" else "Val"
            b_color = "cyan" if self._phase == "train" else "green"
            b_pct = 100.0 * self._batch_index / self._total_batches
            b_bar = ProgressBar(
                total=self._total_batches,
                completed=self._batch_index,
                width=None,
                style="grey35",
                complete_style=b_color,
                finished_style="green",
            )
            b_txt = f"{self._batch_index}/{self._total_batches} ({b_pct:.0f}%)"
            bars.add_row(b_label, b_bar, Text(b_txt, style=b_color))
        elif self._phase == "saving":
            s_bar = ProgressBar(
                total=1,
                completed=0,
                pulse=True,
                width=None,
                style="grey35",
                pulse_style="magenta",
            )
            bars.add_row("Save", s_bar, Text("saving", style="magenta"))
        elif self._phase == "loading_val":
            l_bar = ProgressBar(
                total=1,
                completed=0,
                pulse=True,
                width=None,
                style="grey35",
                pulse_style="yellow",
            )
            bars.add_row("Val", l_bar, Text("loading", style="yellow"))
        elif self._phase == "loading_train":
            l_bar = ProgressBar(
                total=1,
                completed=0,
                pulse=True,
                width=None,
                style="grey35",
                pulse_style="yellow",
            )
            bars.add_row("Train", l_bar, Text("loading", style="yellow"))
        else:
            i_bar = ProgressBar(
                total=1,
                completed=0,
                pulse=True,
                width=None,
                style="grey35",
                pulse_style="cyan",
            )
            bars.add_row("Phase", i_bar, Text("starting", style="dim"))

        # Timing row: elapsed, phase ETA, estimated remaining to cap.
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

        # Metrics: preserve training metrics during validation & saving, clearly mark running vs done.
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

        # Secondary line: throughput, updates, LRs, peak VRAM (no host load / filler).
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

    def render(self, width=None):
        """Return the current renderable without touching the Live context (for tests/previews)."""
        return self._build_renderable(width=width)

    def _render(self, force=False):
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
        elapsed = format_duration(time.monotonic() - self._session_start)
        cap = cfg.training.epochs
        patience_hit = self._best_epoch > 0 and (self._epochs_done - self._best_epoch) >= (
            cfg.training.patience
        )
        status = "Completed" if (self._epochs_done >= cap or patience_hit) else "Paused"
        target_note = ""
        if self._best_acc is not None:
            target_note = " (≥90%)" if self._best_acc >= 0.90 else " (<90%)"
        ckpt = f"models/{cfg.model.name}/{self.run_id}/best.pt"
        text = Text()
        text.append(f"{status}", style="bold green" if status == "Completed" else "bold yellow")
        text.append(
            f" · {cfg.model.name} {_variant_tag(cfg)} · {cfg.data.view} {cfg.data.size}px"
            f" · ep {self._epochs_done}/{cap} · {elapsed}\n"
        )
        text.append(
            f"Best ep {self._best_epoch} · val macro-F1 {_fmt_metric(self._best_f1)}"
            f" · val acc {_fmt_acc(self._best_acc)}{target_note} · {ckpt}"
        )
        return Panel(
            text,
            padding=(0, 1),
            border_style="green" if status == "Completed" else "yellow",
        )

    def close(self):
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
                        f"resume: python scripts/train.py --resume {self.run_id}"
                    )
                else:
                    self._console.print("[yellow]Interrupted[/yellow] before first saved epoch")
            elif exc_type is None and self._epochs_done > 0 and self._show_summary:
                self._console.print(self._summary_renderable())


@contextmanager
def use_dashboard(dashboard_cls=Dashboard):
    """Temporarily bind engine.Progress without modifying src/."""
    from seedra.training import engine

    previous = engine.Progress
    engine.Progress = dashboard_cls
    try:
        yield
    finally:
        engine.Progress = previous
