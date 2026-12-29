"""Headless matplotlib visualizations for training curves and confusion matrices."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

JOINT_SHORT_LABELS: tuple[str, ...] = (
    "U-C-B",
    "U-C-G",
    "U-M-B",
    "U-M-G",
    "L-C-B",
    "L-C-G",
    "L-M-B",
    "L-M-G",
)


def save_training_curve(
    history: list[dict[str, object]],
    out_path: Path,
    *,
    title: str,
    best_epoch: int | None = None,
) -> None:
    """Save a 2-panel training/validation loss, NLL, accuracy, and macro-F1 curve PNG."""
    if not history:
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [int(h["epoch"]) for h in history]
    tr_loss = [float(h["train"]["loss"]) for h in history]
    va_loss = [float(h["val"]["loss"]) for h in history]
    va_nll = [float(h["val"].get("nll", float("nan"))) for h in history]
    tr_acc = [float(h["train"]["accuracy"]) * 100.0 for h in history]
    va_acc = [float(h["val"]["accuracy"]) * 100.0 for h in history]
    va_f1 = [float(h["val"]["macro_f1"]) * 100.0 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    fig.suptitle(title, fontsize=11, fontweight="bold")

    ax1.plot(epochs, tr_loss, label="Train Total Loss", linewidth=1.8)
    ax1.plot(epochs, va_loss, label="Val Attr CE Loss", linewidth=1.8)
    if any(np.isfinite(v) for v in va_nll):
        ax1.plot(epochs, va_nll, label="Val Joint NLL", linestyle="--", linewidth=1.5)
    if best_epoch is not None and best_epoch in epochs:
        ax1.axvline(
            best_epoch, color="green", linestyle=":", linewidth=1.2, label=f"Best ep {best_epoch}"
        )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss / NLL")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(epochs, tr_acc, label="Train Joint Acc (%)", linewidth=1.6, alpha=0.8)
    ax2.plot(epochs, va_acc, label="Val Joint Acc (%)", linewidth=2.0)
    ax2.plot(epochs, va_f1, label="Val Macro-F1 (%)", linewidth=1.8, linestyle="-.")
    ax2.axhline(90.0, color="crimson", linestyle="--", linewidth=1.0, alpha=0.7, label="90% Target")
    if best_epoch is not None and best_epoch in epochs:
        ax2.axvline(best_epoch, color="green", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    confusion: list[list[int]] | np.ndarray,
    out_path: Path,
    *,
    title: str,
    class_labels: tuple[str, ...] = JOINT_SHORT_LABELS,
) -> None:
    """Save an 8x8 joint confusion matrix heatmap with counts and row-normalized recalls."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(confusion, dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall")

    n = cm.shape[0]
    labels = list(class_labels[:n]) if len(class_labels) >= n else [str(i) for i in range(n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Joint Class")
    ax.set_ylabel("True Joint Class")
    ax.set_title(title, fontsize=10, fontweight="bold")

    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "black"
            text = f"{val}\n({pct:.0f}%)" if val > 0 else "0"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


__all__ = ["JOINT_SHORT_LABELS", "save_confusion_matrix", "save_training_curve"]
