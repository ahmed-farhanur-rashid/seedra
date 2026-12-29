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


def save_reliability_diagram(
    targets: list[int] | np.ndarray,
    probs: list[list[float]] | np.ndarray,
    out_path: Path,
    *,
    title: str,
    ece: float | None = None,
    n_bins: int = 10,
) -> None:
    """Save a 2-panel reliability diagram (calibration curve + confidence histogram)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0:
        return
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        bin_cnt[b] = int(mask.sum())
        if bin_cnt[b] > 0:
            bin_acc[b] = float(acc[mask].mean())

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.2, 6.4), dpi=150, gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax1.plot(
        [0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Perfect calibration"
    )
    nonempty = bin_cnt > 0
    ax1.bar(
        centers[nonempty],
        bin_acc[nonempty],
        width=1.0 / n_bins * 0.85,
        color="steelblue",
        alpha=0.8,
        edgecolor="navy",
        label="Observed accuracy",
    )
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ece_lbl = f" (ECE={ece:.4f})" if ece is not None else ""
    ax1.set_title(f"{title}{ece_lbl}", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")

    ax2.bar(centers, bin_cnt, width=1.0 / n_bins * 0.85, color="slategray", alpha=0.75)
    ax2.set_xlabel("Predicted Max-Class Confidence")
    ax2.set_ylabel("Count")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


__all__ = [
    "JOINT_SHORT_LABELS",
    "joint_class_labels",
    "save_confusion_matrix",
    "save_reliability_diagram",
    "save_training_curve",
]
