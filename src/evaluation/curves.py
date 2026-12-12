"""Publish training and validation learning curves from committed history."""

import json

from ..data.manifest import bundle, write_csv
from ..schema import fingerprint
from ..training import runs
from .report import plt


def curves(root, rid):
    run, _, _ = runs.get(root, rid)
    history = json.loads((run / "history.json").read_text())
    dest = run / "curves" / fingerprint(history)[:16]
    if dest.is_dir():
        return str(dest)
    if not history:
        raise ValueError("no committed epochs")
    with bundle(dest) as stage:
        epochs = [r["epoch"] for r in history]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
        for ax, metric, title in zip(axes, ("loss", "macro_f1"), ("Loss", "Joint macro F1")):
            for part, style in (("train", "k-"), ("val", "k--")):
                ax.plot(epochs, [r[part][metric] for r in history], style, label=part)
            ax.set(xlabel="Epoch", ylabel=title)
            ax.legend()
        for ext in ("pdf", "svg", "png"):
            fig.savefig(stage / ("learning." + ext), dpi=180)
        plt.close(fig)
        write_csv(
            stage / "epochs.csv",
            [
                {
                    "epoch": r["epoch"],
                    "partition": part,
                    **{
                        k: r[part][k]
                        for k in (
                            "loss",
                            "accuracy",
                            "macro_f1",
                            "samples_per_second",
                            "peak_cuda_bytes",
                        )
                    },
                }
                for r in history
                for part in ("train", "val")
            ],
        )
    return str(dest)
