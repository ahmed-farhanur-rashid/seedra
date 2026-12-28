"""Robustness study progress display extending scripts._dashboard.Dashboard."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from _dashboard import (
    Dashboard,
    _best_from_history,
    _fmt_acc,
    _fmt_lr,
    _fmt_metric,
    format_duration,
)


class RobustnessDashboard(Dashboard):
    """Live Rich dashboard showing arm, curriculum phase, ep-13+ window, VRAM, and free disk."""

    def __init__(
        self,
        cfg,
        run_id,
        context=None,
        *,
        root: Path | None = None,
        arm_id: str = "",
        selection_start_epoch: int = 1,
        epochs_done=0,
        history=None,
        console=None,
        min_interval=0.5,
    ):
        self._root = Path(root) if root is not None else Path(".")
        self._arm_id = arm_id
        self._selection_start_epoch = selection_start_epoch
        self._curriculum_phase = "init"
        self._free_gib: float | None = None
        self._last_disk_check = 0.0
        super().__init__(
            cfg,
            run_id,
            context=context,
            epochs_done=epochs_done,
            history=history,
            console=console,
            min_interval=min_interval,
        )
        if selection_start_epoch > 1 and history:
            eligible_hist = [h for h in history if h["epoch"] >= selection_start_epoch]
            self._best_epoch, self._best_f1, self._best_acc = _best_from_history(eligible_hist)
            if self.enabled:
                self._render(force=True)

    def set_curriculum_phase(self, label: str):
        self._curriculum_phase = label

    def _free_disk_gib(self) -> float | None:
        now = time.monotonic()
        if self._free_gib is None or (now - self._last_disk_check) >= 15.0:
            self._last_disk_check = now
            try:
                self._free_gib = shutil.disk_usage(self._root).free / 2**30
            except OSError:
                self._free_gib = None
        return self._free_gib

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
        cohort = self.context.get("cohort", "")
        idx = self.context.get("suite_index")
        tot = self.context.get("suite_total")
        title = f"{self._arm_id or cfg.model.variant} ({cohort}) · {cfg.model.variant} {cfg.data.view} {cfg.data.size}px"
        if idx and tot:
            title += f"  [{idx}/{tot}]"

        head = Table.grid(expand=True)
        head.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
        head.add_column(justify="right", no_wrap=True)
        head.add_row(
            Text(title, style="bold"),
            Text(f"{self._curriculum_phase} · {self._phase}", style="bold cyan"),
        )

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
                Text(self._phase),
            )

        timing = Text()
        timing.append("Elapsed ", style="dim")
        timing.append(format_duration(session_elapsed), style="bold")
        timing.append("  ·  Phase ETA ", style="dim")
        timing.append(format_duration(phase_eta), style="bold")
        timing.append("  ·  Est. remaining ", style="dim")
        timing.append(
            "estimating" if cap_eta is None else f"{format_duration(cap_eta)} ({cap_note})",
            style="bold",
        )

        metrics = Text()
        metrics.append("Train ", style="bold")
        metrics.append(f"loss {_fmt_metric(self._train_loss)} acc {_fmt_acc(self._train_acc)}")
        metrics.append("   |   Val ", style="bold")
        metrics.append(
            f"loss {_fmt_metric(self._val_loss)} acc {_fmt_acc(self._val_acc)} F1 {_fmt_metric(self._last_val_f1)}"
        )

        if self._epochs_done < self._selection_start_epoch:
            pat_str = f"0/{cfg.training.patience} (pre-ep{self._selection_start_epoch})"
        else:
            pat_used = max(0, self._epochs_done - self._best_epoch) if self._best_epoch else 0
            pat_str = f"{pat_used}/{cfg.training.patience}"
        vram = (
            f"{self._peak_vram_bytes / (1024**3):.2f} GiB"
            if self._peak_vram_bytes is not None
            else "n/a"
        )
        free_d = self._free_disk_gib()
        free_str = f"{free_d:.1f} GiB" if free_d is not None else "n/a"
        res = Text(style="dim")
        res.append(
            f"Best F1 {_fmt_metric(self._best_f1)} @ep{self._best_epoch or '—'} · "
            f"Patience {pat_str} · LR {_fmt_lr(self._enc_lr)}/{_fmt_lr(self._head_lr)} · "
            f"VRAM {vram} · Free {free_str}"
        )
        return Panel(
            Group(head, bars, timing, metrics, res),
            padding=(0, 1),
            border_style="bright_black",
            expand=True,
        )

    def _summary_renderable(self):
        from rich.panel import Panel
        from rich.text import Text

        cfg = self.cfg
        elapsed = format_duration(time.monotonic() - self._session_start)
        cap = cfg.training.epochs
        patience_hit = (
            self._best_epoch >= self._selection_start_epoch
            and (self._epochs_done - self._best_epoch) >= cfg.training.patience
        )
        status = "Completed" if (self._epochs_done >= cap or patience_hit) else "Paused"
        cohort = self.context.get("cohort", "")
        if cohort == "temporal":
            ckpt = f"models/{cfg.model.name}/robustness_temporal/{self._arm_id}/best.pt"
        else:
            ckpt = f"models/{cfg.model.name}/{self.run_id}/best.pt"
        text = Text()
        text.append(f"{status}", style="bold green" if status == "Completed" else "bold yellow")
        text.append(
            f" · {self._arm_id or cfg.model.variant} ({cohort}) · "
            f"{cfg.model.variant} {cfg.data.view} {cfg.data.size}px · "
            f"ep {self._epochs_done}/{cap} · {elapsed}\n"
        )
        text.append(
            f"Best ep {self._best_epoch} · val macro-F1 {_fmt_metric(self._best_f1)}"
            f" · val acc {_fmt_acc(self._best_acc)} · {ckpt}"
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
                        f"resume by re-running: bash scripts/robustness.sh --authorize-test"
                    )
                else:
                    self._console.print("[yellow]Interrupted[/yellow] before first saved epoch")
            elif exc_type is None and self._epochs_done > 0 and self._show_summary:
                self._console.print(self._summary_renderable())

    def log_plain(self, message: str):
        if not self.enabled:
            print(message, file=sys.stderr, flush=True)
