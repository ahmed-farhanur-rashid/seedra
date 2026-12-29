"""Headless matplotlib visualizations for training curves and confusion matrices."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from seedra.schema import ATTRS, VOCAB, vocabulary

_SHORT_TOKEN: dict[str, str] = {
    "licensed": "Lic",
    "unlicensed": "Unlic",
    "kumra": "Kumra",
    "usta": "Usta",
    "good": "Good",
    "bad": "Bad",
}


def joint_class_labels(attrs: list[str] | tuple[str, ...] = ATTRS) -> tuple[str, ...]:
    """Derive legible confusion-matrix tick labels directly from canonical schema.vocabulary()."""
    joint = vocabulary(attrs)["joint"]
    return tuple(
        f"{idx}: " + "·".join(_SHORT_TOKEN.get(val, val.title()) for val in combo)
        for idx, combo in enumerate(joint)
    )


JOINT_SHORT_LABELS: tuple[str, ...] = joint_class_labels(ATTRS)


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
    class_labels: tuple[str, ...] | None = None,
    attrs: list[str] | tuple[str, ...] = ATTRS,
) -> None:
    """Save an 8x8 joint confusion matrix heatmap with schema-derived class labels."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(confusion, dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8.6, 7.0), dpi=150)
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall")

    n = cm.shape[0]
    derived = class_labels if class_labels is not None else joint_class_labels(attrs)
    labels = list(derived[:n]) if len(derived) >= n else [str(i) for i in range(n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Predicted Joint Class")
    ax.set_ylabel("True Joint Class")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10)

    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "black"
            text = f"{val}\n({pct:.0f}%)" if val > 0 else "0"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7)

    legend_text = "Schema order: " + " · ".join(f"{a}={'/'.join(VOCAB[a])}" for a in attrs)
    fig.text(0.5, 0.01, legend_text, ha="center", fontsize=7.5, color="dimgray")

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


__all__ = [
    "JOINT_SHORT_LABELS",
    "joint_class_labels",
    "save_confusion_matrix",
    "save_training_curve",
]
