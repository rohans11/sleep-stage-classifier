"""Tests for model construction and subject-wise cross-validation.

The most important test here is ``test_cross_validation_partitions_subjects``:
it encodes the project's central methodological claim -- that evaluation never
lets a subject appear in both training and test -- as an executable check that
would fail loudly if a future edit swapped in a naive, epoch-level split.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from sleepstager.config import STAGES
from sleepstager.features import extract_features
from sleepstager.model import (
    build_pipeline,
    feature_importances,
    subject_cross_validate,
    train_final_model,
)


@pytest.fixture(scope="module")
def features_and_labels(small_dataset):
    X, names = extract_features(small_dataset.epochs, small_dataset.channel_names)
    return X, names, small_dataset.labels, small_dataset.groups


def test_build_pipeline_returns_pipeline():
    assert isinstance(build_pipeline("random_forest"), Pipeline)
    assert isinstance(build_pipeline("hist_gradient_boosting"), Pipeline)


def test_build_pipeline_rejects_unknown():
    with pytest.raises(ValueError):
        build_pipeline("magic_model")


def test_cross_validation_partitions_subjects(features_and_labels):
    """No subject may appear in more than one test fold, and all must appear.

    Grouped cross-validation partitions subjects across folds; this asserts
    that property directly, guarding against accidental data leakage.
    """
    X, _, y, groups = features_and_labels
    cv = subject_cross_validate(X, y, groups, n_splits=3)

    all_test_subjects: list[int] = []
    for fold in cv.folds:
        all_test_subjects.extend(fold.test_subjects)

    # Each subject tested exactly once => a true partition.
    assert sorted(all_test_subjects) == sorted(np.unique(groups).tolist())
    assert len(all_test_subjects) == len(set(all_test_subjects))


def test_cross_validation_predictions_are_valid(features_and_labels):
    X, _, y, groups = features_and_labels
    cv = subject_cross_validate(X, y, groups, n_splits=3)
    assert cv.y_pred.shape == y.shape
    assert set(np.unique(cv.y_pred)).issubset(set(range(len(STAGES))))


def test_cross_validation_smoothed_outputs(features_and_labels):
    """Smoothed predictions and probabilities are well-formed and aligned."""
    X, _, y, groups = features_and_labels
    cv = subject_cross_validate(X, y, groups, n_splits=3)

    assert cv.y_pred_smoothed.shape == y.shape
    assert set(np.unique(cv.y_pred_smoothed)).issubset(set(range(len(STAGES))))
    # Probabilities: one row per epoch, one column per stage, each row ~sums to 1.
    assert cv.y_proba.shape == (len(y), len(STAGES))
    row_sums = cv.y_proba.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6)
    # Per-fold smoothed predictions are recorded alongside the raw ones.
    for fold in cv.folds:
        assert fold.y_pred_smoothed.shape == fold.y_pred.shape


def test_smoothing_preserves_subject_partition(features_and_labels):
    """Adding the smoother must not disturb the subject-wise partition."""
    X, _, y, groups = features_and_labels
    cv = subject_cross_validate(X, y, groups, n_splits=3)
    tested = [s for fold in cv.folds for s in fold.test_subjects]
    assert sorted(tested) == sorted(np.unique(groups).tolist())
    assert len(tested) == len(set(tested))


def test_cross_validation_beats_majority_baseline(features_and_labels):
    """On separable synthetic data the model should beat always-predict-N2.

    This is a smoke test that the whole feature+model path carries signal --
    not a claim about real-data performance.
    """
    X, _, y, groups = features_and_labels
    cv = subject_cross_validate(X, y, groups, n_splits=3)
    accuracy = np.mean(cv.y_pred == y)
    majority = np.max(np.bincount(y)) / len(y)
    assert accuracy > majority


def test_cross_validation_requires_two_subjects():
    X = np.random.default_rng(0).standard_normal((20, 5))
    y = np.zeros(20, dtype=int)
    groups = np.zeros(20, dtype=int)  # a single subject
    with pytest.raises(ValueError):
        subject_cross_validate(X, y, groups)


def test_train_final_model_and_importances(features_and_labels):
    X, names, y, _ = features_and_labels
    model = train_final_model(X, y)
    ranked = feature_importances(model, names)
    assert len(ranked) == len(names)
    # Importances are sorted descending and roughly sum to 1 for a forest.
    values = [v for _, v in ranked]
    assert values == sorted(values, reverse=True)
    assert abs(sum(values) - 1.0) < 1e-6
