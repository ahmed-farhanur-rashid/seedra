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


def save_resolution_comparison_figures(
    summary_doc: dict[str, object],
    out_dir: Path,
    *,
    file_prefix: str = "resolution",
    study_suffix: str = "study",
    ref_suffix: str = "ref",
    study_short: str = "384",
    ref_short: str = "224",
    study_title: str = "224 px vs 384 px",
    interaction_label: str = "Interaction (S384−S224)−(C384−C224)",
    arm_series: list[tuple[str, str]] | None = None,
    extra_interactions: list[tuple[str, dict[str, object]]] | None = None,
    stratum_specs: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Generate grayscale publication-quality comparison figures for paired 3-seed studies."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    agg = summary_doc.get("arm_aggregates") or {}
    runs_list = summary_doc.get("runs") or []
    contrasts = summary_doc.get("paired_contrasts") or {}
    interaction = summary_doc.get("interaction")
    strata = summary_doc.get("failure_strata_summary") or {}

    if arm_series is not None:
        arm_order = [k for k, _ in arm_series if k in agg]
        arm_labels = dict(arm_series)
    else:
        s_ref = f"seedra_{ref_suffix}"
        s_std = f"seedra_{study_suffix}"
        c_ref = f"convnext_tiny_{ref_suffix}"
        c_std = f"convnext_tiny_{study_suffix}"
        arm_order = [k for k in (s_ref, s_std, c_ref, c_std) if k in agg]
        arm_labels = {
            s_ref: f"SEEDRA\n{ref_short}",
            s_std: f"SEEDRA\n{study_short}",
            c_ref: f"ConvNeXt\n{ref_short}",
            c_std: f"ConvNeXt\n{study_short}",
        }

    # 1. Grayscale grouped bar + per-seed markers for Macro-F1 and Accuracy
    if arm_order:
        fig_w = max(9.5, 1.85 * len(arm_order))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 4.1), dpi=200)
        xs = np.arange(len(arm_order))
        if len(arm_order) == 6:
            hatches = ["", "..", "///", "", "..", "///"]
            grays = ["#d0d0d0", "#969696", "#4d4d4d", "#e8e8e8", "#bdbdbd", "#737373"]
        else:
            hatches = ["", "///", "", "///"]
            grays = ["#b0b0b0", "#4d4d4d", "#d9d9d9", "#737373"]
        for ax, metric, ylabel in [
            (ax1, "macro_f1", "Joint Macro-F1 (%)"),
            (ax2, "accuracy", "Joint Accuracy (%)"),
        ]:
            means = [float(agg[k][metric]["mean"]) * 100.0 for k in arm_order]
            sds = [float(agg[k][metric]["sd"] or 0.0) * 100.0 for k in arm_order]
            for i, k in enumerate(arm_order):
                ax.bar(
                    xs[i],
                    means[i],
                    width=0.58,
                    color=grays[i % len(grays)],
                    edgecolor="black",
                    linewidth=0.9,
                    hatch=hatches[i % len(hatches)],
                    yerr=sds[i] if sds[i] > 0 else None,
                    capsize=3.5,
                    error_kw={"ecolor": "black", "elinewidth": 1.0},
                )
                pts = [float(r[metric]) * 100.0 for r in runs_list if r["arm_tag"] == k]
                jitter = np.linspace(-0.10, 0.10, len(pts)) if len(pts) > 1 else [0.0]
                ax.scatter(
                    [xs[i] + j for j in jitter],
                    pts,
                    color="black",
                    facecolor="white",
                    s=26,
                    zorder=5,
                    linewidth=1.1,
                )
            ax.axhline(90.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
            ax.set_xticks(xs)
            ax.set_xticklabels([arm_labels.get(k, k) for k in arm_order], fontsize=8.5)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_ylim(75, 98)
            ax.grid(True, axis="y", linestyle=":", color="gray", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.suptitle(
            f"Development Validation: {study_title} (3-Seed Mean ± SD)",
            fontsize=10,
            fontweight="bold",
        )
        fig.tight_layout()
        p1 = out_dir / f"{file_prefix}_macro_f1_acc.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1.name)

    # 2. Monochrome forest plot of paired contrasts + interaction (95% conditional bootstrap CIs)
    items: list[tuple[str, dict[str, object]]] = [
        (str(v.get("label", k)), v) for k, v in contrasts.items()
    ]
    if interaction:
        items.append((interaction_label, interaction))
    if extra_interactions:
        items.extend(extra_interactions)
    if items:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(10.5, max(3.2, 0.72 * len(items) + 1.2)), dpi=200, sharey=True
        )
        ys = np.arange(len(items))[::-1]
        for ax, m_key, ci_key, xlabel in [
            (ax1, "macro_f1_delta_mean", "macro_f1_ci95", "Δ Joint Macro-F1 (95% cond. CI)"),
            (ax2, "accuracy_delta_mean", "accuracy_ci95", "Δ Joint Accuracy (95% cond. CI)"),
        ]:
            ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
            for y_pos, (_, cv) in zip(ys, items, strict=True):
                est = float(cv[m_key])
                lo, hi = float(cv[ci_key][0]), float(cv[ci_key][1])
                ax.plot([lo, hi], [y_pos, y_pos], color="black", linewidth=1.6)
                ax.scatter([est], [y_pos], color="black", s=36, zorder=5)
            ax.set_xlabel(xlabel, fontsize=8.5)
            ax.grid(True, axis="x", linestyle=":", color="gray", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax1.set_yticks(ys)
        ax1.set_yticklabels([lbl for lbl, _ in items], fontsize=8)
        fig.suptitle(
            "Coupled 10,000-Draw Whole-Group Paired Contrasts & Interaction",
            fontsize=10,
            fontweight="bold",
        )
        fig.tight_layout()
        p2 = out_dir / f"{file_prefix}_paired_deltas_ci.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2.name)

    # 3. Monochrome failure-strata comparison
    stratum_keys = (
        stratum_specs
        if stratum_specs is not None
        else [
            ("c2_red_a_gt_20", "Red Good\nUsta (48)"),
            ("c2_nonred_a_le_20", "Non-Red\nUsta (49)"),
            ("c5_early_wave", "Early c5\n(n=26)"),
            ("bg13_c2_n093", "bg13\n(n=93)"),
            ("bg16_c1_n051", "bg16\n(n=51)"),
            ("bg11_c4_n104", "bg11\n(n=104)"),
        ]
    )
    if strata and arm_order:
        fig, ax = plt.subplots(figsize=(max(10.0, 1.45 * len(stratum_keys)), 4.4), dpi=200)
        xs = np.arange(len(stratum_keys))
        w = min(0.19, 0.80 / max(1, len(arm_order)))
        if len(arm_order) == 6:
            grays = ["#d0d0d0", "#969696", "#404040", "#ececec", "#bdbdbd", "#737373"]
            hatches = ["", "..", "///", "", "..", "///"]
        else:
            grays = ["#cccccc", "#404040", "#e6e6e6", "#808080"]
            hatches = ["", "///", "", "///"]
        for i, arm in enumerate(arm_order):
            vals = [
                float(strata.get(sk, {}).get(arm, {}).get("accuracy_mean", 0.0)) * 100.0
                for sk, _ in stratum_keys
            ]
            ax.bar(
                xs + (i - (len(arm_order) - 1) / 2.0) * w,
                vals,
                width=w * 0.92,
                color=grays[i % len(grays)],
                edgecolor="black",
                linewidth=0.8,
                hatch=hatches[i % len(hatches)],
                label=arm_labels.get(arm, arm).replace("\n", " "),
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in stratum_keys], fontsize=8.5)
        ax.set_ylabel("3-Seed Mean Accuracy (%)", fontsize=9)
        ax.set_ylim(0, 112)
        ax.grid(True, axis="y", linestyle=":", color="gray", alpha=0.5)
        ax.legend(fontsize=7.5, ncol=min(len(arm_order), 6), loc="upper center", frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(
            f"Secondary Diagnostic Failure Strata: {study_title}", fontsize=10, fontweight="bold"
        )
        fig.tight_layout()
        p3 = out_dir / f"{file_prefix}_failure_strata.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3.name)

    return saved


__all__ = [
    "JOINT_SHORT_LABELS",
    "joint_class_labels",
    "save_confusion_matrix",
    "save_reliability_diagram",
    "save_resolution_comparison_figures",
    "save_training_curve",
]
