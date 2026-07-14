"""Tests for metrics and figure generation."""

from __future__ import annotations

import numpy as np

from sleepstager.config import STAGE_TO_LABEL, STAGES
from sleepstager.evaluate import (
    compute_metrics,
    format_comparison,
    format_metrics,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_hypnogram,
)


def _perfect_predictions(n_per_class: int = 20):
    y = np.repeat(np.arange(len(STAGES)), n_per_class)
    return y, y.copy()


def test_perfect_predictions_give_kappa_one():
    y_true, y_pred = _perfect_predictions()
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m["accuracy"], 1.0)
    assert np.isclose(m["cohen_kappa"], 1.0)
    assert np.isclose(m["macro_f1"], 1.0)


def test_metrics_on_known_errors():
    """A controlled set of mistakes yields predictable accuracy."""
    # 10 epochs; 8 correct, 2 wrong => accuracy 0.8.
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    y_pred = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 0])  # last one wrong
    y_pred[4] = 0  # make one more wrong
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m["accuracy"], 0.8)
    assert 0.0 <= m["cohen_kappa"] <= 1.0


def test_per_class_keys_present():
    y_true, y_pred = _perfect_predictions()
    m = compute_metrics(y_true, y_pred)
    for stage in STAGES:
        assert stage in m["per_class"]
        assert set(m["per_class"][stage]) == {"precision", "recall", "f1", "support"}


def test_format_metrics_is_readable_string():
    y_true, y_pred = _perfect_predictions()
    text = format_metrics(compute_metrics(y_true, y_pred))
    assert "Cohen's kappa" in text
    assert "N2" in text


def test_format_comparison_shows_delta():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    raw = compute_metrics(y_true, np.array([0, 0, 1, 1, 2, 0, 3, 3, 4, 0]))
    smoothed = compute_metrics(y_true, y_true.copy())  # perfect after smoothing
    text = format_comparison(raw, smoothed)
    assert "Per-epoch" in text
    assert "Smoothed" in text
    assert "Delta" in text
    # The smoothed accuracy (1.0) should exceed the raw accuracy in the table.
    assert "+" in text


def test_confusion_matrix_figure_written(tmp_path):
    y_true, y_pred = _perfect_predictions()
    out = plot_confusion_matrix(y_true, y_pred, tmp_path / "cm.png")
    assert out.exists() and out.stat().st_size > 0


def test_hypnogram_figure_written(tmp_path):
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, len(STAGES), size=100)
    y_pred = y_true.copy()
    y_pred[::10] = STAGE_TO_LABEL["W"]  # a few disagreements
    out = plot_hypnogram(y_true, y_pred, tmp_path / "hyp.png")
    assert out.exists() and out.stat().st_size > 0


def test_feature_importance_figure_written(tmp_path):
    ranked = [(f"feat_{i}", 1.0 / (i + 1)) for i in range(30)]
    out = plot_feature_importances(ranked, tmp_path / "imp.png", top_n=15)
    assert out.exists() and out.stat().st_size > 0


def test_class_distribution_figure_written(tmp_path):
    labels = np.array([0, 1, 1, 2, 2, 2, 3, 4])
    out = plot_class_distribution(labels, tmp_path / "dist.png")
    assert out.exists() and out.stat().st_size > 0
