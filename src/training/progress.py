"""Optional rate-limited Rich progress display on interactive stderr."""

import os
import sys
import time

import torch


def format_duration(seconds):
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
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


def _should_enable(console):
    if console is not None:
        return True
    if os.environ.get("SEEDRA_PROGRESS", "1") == "0":
        return False
    return bool(sys.stderr.isatty())


class Progress:
    """Rate-limited Rich live view for stderr; no-op when disabled or redirected."""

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
        self._table_cls = None
        self._last_render = float("-inf")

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
        self._enc_lr = None
        self._head_lr = None

        history = history or []
        self._epoch_durations = []
        self._resume_durations = [
            float(h["seconds"]) for h in history[-3:] if "seconds" in h and h["seconds"] is not None
        ]
        self._last_val_f1 = history[-1]["val"]["macro_f1"] if history else None
        self._best_epoch = 0
        self._best_f1 = None
        if history:
            best_key = (-1.0, -1.0)
            for h in history:
                key = (h["val"]["macro_f1"], h["val"]["accuracy"])
                if key > best_key:
                    best_key = key
                    self._best_f1 = h["val"]["macro_f1"]
                    self._best_epoch = h["epoch"]

        if _should_enable(console):
            try:
                from rich.console import Console
                from rich.live import Live
                from rich.table import Table
            except ImportError:
                return
            self._table_cls = Table
            self._console = console if console is not None else Console(stderr=True)
            self._live = Live(
                console=self._console,
                auto_refresh=False,
                transient=False,
            )
            self._live.start()
            self.enabled = True

    def epoch_start(self, epoch):
        now = time.monotonic()
        self._epoch = epoch
        self._epoch_start = now
        self._phase_start = now
        self._phase = "train"
        self._batch_index = 0
        self._total_batches = 0
        self._samples = 0
        self._loss_sum = 0.0
        self._correct = 0
        self._steps = 0
        self._render(force=True)

    def phase(self, name):
        self._phase = name
        self._phase_start = time.monotonic()
        self._batch_index = 0
        self._total_batches = 0
        self._samples = 0
        self._loss_sum = 0.0
        self._correct = 0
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
        if phase == "train":
            self._steps = steps
        if optimizer is not None:
            self._enc_lr, self._head_lr = extract_lrs(optimizer, self.cfg)
        self._render(force=batch_index == total_batches)

    def epoch_end(self, history, best_epoch):
        now = time.monotonic()
        if self._epoch_start is not None:
            self._epoch_durations.append(now - self._epoch_start)
            self._epoch_durations = self._epoch_durations[-3:]
            self._epoch_start = None
        self._epochs_done = len(history)
        self._best_epoch = best_epoch
        if history:
            self._last_val_f1 = history[-1]["val"]["macro_f1"]
            if 1 <= best_epoch <= len(history):
                self._best_f1 = history[best_epoch - 1]["val"]["macro_f1"]
        self._render(force=True)

    def eta_to_cap(self):
        remaining = max(0, self.cfg.training.epochs - self._epochs_done)
        if remaining == 0:
            return 0.0, "cap reached"
        if self._epoch_durations:
            mean_sec = sum(self._epoch_durations) / len(self._epoch_durations)
            return mean_sec * remaining, "≤ cap (patience may stop earlier)"
        if self._resume_durations:
            mean_sec = sum(self._resume_durations) / len(self._resume_durations)
            return mean_sec * remaining, "approx, excl. checkpoint"
        return None, "≤ cap (patience may stop earlier)"

    def log(self, message):
        if self.enabled and self._live is not None and not self.closed:
            self._live.console.print(message, markup=False)
        else:
            print(message, file=sys.stderr, flush=True)

    def _build_renderable(self):
        now = time.monotonic()
        cfg = self.cfg
        phase_elapsed = max(0.0, now - self._phase_start)
        session_elapsed = max(0.0, now - self._session_start)
        if self._batch_index > 0 and self._total_batches >= self._batch_index:
            phase_eta = (phase_elapsed / self._batch_index) * (
                self._total_batches - self._batch_index
            )
            rate = self._samples / phase_elapsed if phase_elapsed > 0 else 0.0
        else:
            phase_eta = None
            rate = None
        cap_eta, cap_note = self.eta_to_cap()
        loss_avg = self._loss_sum / self._samples if self._samples else None
        acc_avg = self._correct / self._samples if self._samples else None
        patience_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch else 0

        if cfg.training.device == "cuda" and torch.cuda.is_available():
            peak_gib = f"{torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
        else:
            peak_gib = "n/a"
        try:
            host_load = f"{os.getloadavg()[0]:.2f}"
        except OSError:
            host_load = "n/a"

        stage = self.context.get("stage")
        row = self.context.get("row")
        label = self.context.get("label")
        header = f"{stage} {row}" if stage and row else (stage or "single run")
        if label:
            header = f"{header} · {label}"

        table = self._table_cls(show_header=False, box=None, padding=(0, 1))
        table.add_column("key", style="bold cyan", no_wrap=True)
        table.add_column("val")
        table.add_row("Run", f"{header}  [{self.run_id}]")
        table.add_row(
            "Config",
            f"{cfg.model.name} {cfg.model.variant} {cfg.data.view} {cfg.data.size}px",
        )
        table.add_row(
            "Progress",
            f"epoch {self._epoch}/{cfg.training.epochs} · phase {self._phase} · "
            f"batch {self._batch_index}/{self._total_batches} · steps {self._steps}",
        )
        table.add_row(
            "Timing",
            f"phase {format_duration(phase_elapsed)} (ETA {format_duration(phase_eta)}) · "
            f"session {format_duration(session_elapsed)}",
        )
        table.add_row(
            "ETA cap",
            f"{format_duration(cap_eta)} ({cap_note})",
        )
        table.add_row(
            "Metrics",
            f"rate {f'{rate:.1f}' if rate is not None else '—'} img/s · "
            f"loss {f'{loss_avg:.4f}' if loss_avg is not None else '—'} · "
            f"acc {f'{acc_avg:.4f}' if acc_avg is not None else '—'}",
        )
        last_f1 = f"{self._last_val_f1:.4f}" if self._last_val_f1 is not None else "—"
        best_f1 = f"{self._best_f1:.4f}" if self._best_f1 is not None else "—"
        table.add_row(
            "Validation",
            f"last macro-F1 {last_f1} · best {best_f1} @ep{self._best_epoch or '—'} · "
            f"patience {patience_used}/{cfg.training.patience}",
        )
        table.add_row(
            "Resources",
            f"lr enc {_fmt_lr(self._enc_lr)} head {_fmt_lr(self._head_lr)} · "
            f"peak VRAM {peak_gib} · load {host_load}",
        )
        return table

    def _render(self, force=False):
        if not self.enabled or self.closed or self._live is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_render) < self.min_interval:
            return
        self._last_render = now
        self._live.update(self._build_renderable(), refresh=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.enabled and self._live is not None:
            self._live.stop()
