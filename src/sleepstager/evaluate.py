"""Metrics and figures for sleep-stage classification.

The reporting here is chosen to reflect how sleep staging is actually judged.
Overall accuracy is reported but never on its own: because one stage (N2)
dominates, a lazy classifier can post a high accuracy while failing on the
scarce, clinically interesting stages. We therefore lead with **Cohen's
kappa** -- the field-standard metric, which discounts chance agreement and is
directly comparable to human inter-rater reliability -- and always show the
**per-class** precision/recall/F1 and the **confusion matrix** so that
per-stage behaviour is visible rather than hidden inside an average.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for CI and servers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from .config import STAGES  # noqa: E402

# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------

_STAGE_LABELS = list(STAGES)
_LABEL_INDICES = list(range(len(STAGES)))


def _apply_style() -> None:
    """A restrained, legible default style shared by every figure."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.autolayout": True,
        }
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute the headline metrics for a set of predictions.

    Returns
    -------
    dict with keys:
        ``accuracy``, ``cohen_kappa``, ``macro_f1``, ``weighted_f1`` (floats)
        and ``per_class`` -- a dict of ``{stage: {precision, recall, f1,
        support}}``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=_LABEL_INDICES,
        target_names=_STAGE_LABELS,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        stage: {
            "precision": report[stage]["precision"],
            "recall": report[stage]["recall"],
            "f1": report[stage]["f1-score"],
            "support": int(report[stage]["support"]),
        }
        for stage in _STAGE_LABELS
    }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": per_class,
    }


def format_metrics(metrics: dict[str, object]) -> str:
    """Render :func:`compute_metrics` output as an aligned text table."""
    lines = [
        f"Accuracy      : {metrics['accuracy']:.3f}",
        f"Cohen's kappa : {metrics['cohen_kappa']:.3f}",
        f"Macro F1      : {metrics['macro_f1']:.3f}",
        f"Weighted F1   : {metrics['weighted_f1']:.3f}",
        "",
        f"{'Stage':<6}{'Precision':>11}{'Recall':>9}{'F1':>7}{'Support':>10}",
        "-" * 43,
    ]
    per_class = metrics["per_class"]
    for stage in _STAGE_LABELS:
        m = per_class[stage]
        lines.append(
            f"{stage:<6}{m['precision']:>11.3f}{m['recall']:>9.3f}"
            f"{m['f1']:>7.3f}{m['support']:>10d}"
        )
    return "\n".join(lines)


def format_comparison(
    raw: dict[str, object], smoothed: dict[str, object]
) -> str:
    """Render a compact raw-vs-smoothed headline table.

    Makes the effect of temporal smoothing explicit by placing the per-epoch
    metrics next to the post-smoothing metrics and showing the delta.
    """
    rows = [
        ("Accuracy", "accuracy"),
        ("Cohen's kappa", "cohen_kappa"),
        ("Macro F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"),
    ]
    lines = [
        f"{'Metric':<15}{'Per-epoch':>11}{'Smoothed':>11}{'Delta':>9}",
        "-" * 46,
    ]
    for label, key in rows:
        a = float(raw[key])
        b = float(smoothed[key])
        lines.append(f"{label:<15}{a:>11.3f}{b:>11.3f}{b - a:>+9.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: str | Path
) -> Path:
    """Save a row-normalised confusion matrix annotated with counts.

    Rows are the true stage, columns the predicted stage; each cell shows the
    fraction of true-stage epochs assigned to that column (with the raw count
    beneath), so the diagonal reads as per-stage recall.
    """
    _apply_style()
    cm = confusion_matrix(y_true, y_pred, labels=_LABEL_INDICES)
    with np.errstate(all="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true stage")

    ax.set_xticks(_LABEL_INDICES, _STAGE_LABELS)
    ax.set_yticks(_LABEL_INDICES, _STAGE_LABELS)
    ax.set_xlabel("Predicted stage")
    ax.set_ylabel("True stage")
    ax.set_title("Confusion matrix (row-normalised)")
    ax.grid(False)

    threshold = 0.5
    for i in _LABEL_INDICES:
        for j in _LABEL_INDICES:
            colour = "white" if cm_norm[i, j] > threshold else "black"
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                ha="center",
                va="center",
                color=colour,
                fontsize=9,
            )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_hypnogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str | Path,
    epoch_seconds: float = 30.0,
    title: str = "Hypnogram: expert vs. predicted",
) -> Path:
    """Overlay true and predicted stage sequences for one night.

    Expects the epochs of a *single subject* in temporal order. This is the
    most immediately readable view of model quality: where the two step
    functions track, the model agrees with the human scorer.
    """
    _apply_style()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Plot with N3 at the bottom and W at the top, the conventional layout.
    order = [STAGES.index(s) for s in ("W", "REM", "N1", "N2", "N3")]
    remap = {label: pos for pos, label in enumerate(order)}
    yt = np.array([remap[v] for v in y_true])
    yp = np.array([remap[v] for v in y_pred])
    hours = np.arange(len(y_true)) * epoch_seconds / 3600.0

    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.step(hours, yt, where="post", label="Expert", linewidth=1.6)
    ax.step(hours, yp, where="post", label="Predicted", linewidth=1.2, alpha=0.75)

    ax.set_yticks(range(len(order)), [STAGES[i] for i in order])
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Sleep stage")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(axis="x", alpha=0.25)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_feature_importances(
    ranked_importances: list[tuple[str, float]],
    out_path: str | Path,
    top_n: int = 15,
) -> Path:
    """Horizontal bar chart of the most important features.

    Reading this chart is how you confirm the model learned real physiology:
    delta power, spindle-band energy and spectral edge frequency should sit
    near the top.
    """
    _apply_style()
    top = ranked_importances[:top_n][::-1]  # reverse so largest is at the top
    names = [name for name, _ in top]
    values = [value for _, value in top]

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(top) + 1.2))
    ax.barh(range(len(top)), values, color="#3a6ea5")
    ax.set_yticks(range(len(top)), names)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(top)} features")
    ax.grid(axis="x", alpha=0.25)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_class_distribution(labels: np.ndarray, out_path: str | Path) -> Path:
    """Bar chart of epoch counts per stage -- makes the imbalance explicit."""
    _apply_style()
    labels = np.asarray(labels)
    counts = [int(np.sum(labels == i)) for i in _LABEL_INDICES]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(_STAGE_LABELS, counts, color="#5a8f69")
    ax.set_xlabel("Sleep stage")
    ax.set_ylabel("Number of epochs")
    ax.set_title("Class distribution")
    for i, c in enumerate(counts):
        ax.text(i, c, str(c), ha="center", va="bottom", fontsize=9)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
