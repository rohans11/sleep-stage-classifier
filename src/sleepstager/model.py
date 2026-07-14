"""Model construction and subject-aware cross-validation.

The estimators here are deliberately classical -- a standardiser feeding a
tree ensemble on interpretable spectral/time-domain features. On Sleep-EDF
this class of model reaches accuracy and Cohen's kappa competitive with much
heavier approaches, while keeping every decision traceable to a named feature
(delta power, spindle-band energy, and so on).

The one non-negotiable design choice is **subject-wise evaluation**. Consecutive
epochs within a night are strongly autocorrelated and every subject has an
idiosyncratic EEG "fingerprint"; a model tested on epochs from a subject it
trained on will look far better than it truly is. Every function here that
splits data splits it by subject, so reported numbers reflect generalisation
to unseen people -- the only figure that matters clinically.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_SEED, STAGES
from .smoothing import (
    align_proba_to_states,
    estimate_initial_distribution,
    estimate_transition_matrix,
    smooth_predictions,
)

_N_STATES = len(STAGES)


def build_pipeline(
    classifier: str = "random_forest",
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Construct a standardiser + classifier pipeline.

    Parameters
    ----------
    classifier : {"random_forest", "hist_gradient_boosting"}
        The estimator to use. Random forest is the default because its
        per-feature importances give a clean, auditable account of *why* it
        scores as it does; gradient boosting typically edges it on raw
        accuracy.
    random_state : int
        Seed for the estimator.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    if classifier == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",  # counter heavy stage imbalance
            random_state=random_state,
            n_jobs=-1,
        )
    elif classifier == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"unknown classifier {classifier!r}; expected 'random_forest' or "
            "'hist_gradient_boosting'"
        )

    return Pipeline([("scaler", StandardScaler()), ("classifier", clf)])


@dataclass
class FoldResult:
    """Held-out predictions and identity for a single cross-validation fold."""

    test_subjects: tuple[int, ...]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_pred_smoothed: np.ndarray


@dataclass
class CrossValidationResult:
    """Aggregated out-of-fold predictions across all subjects.

    ``y_true``, ``y_pred`` and ``y_pred_smoothed`` are concatenated over folds,
    so every epoch appears exactly once, predicted by a model that never saw
    its subject. ``y_pred`` is the raw per-epoch prediction; ``y_pred_smoothed``
    is the same prediction after temporal (HMM/Viterbi) smoothing, using a
    transition matrix estimated only from that fold's training subjects.
    ``y_proba`` holds the per-epoch class probabilities. Feed any of the
    prediction arrays straight into :mod:`sleepstager.evaluate`.
    """

    y_true: np.ndarray
    y_pred: np.ndarray
    y_pred_smoothed: np.ndarray
    y_proba: np.ndarray
    folds: list[FoldResult] = field(default_factory=list)

    @property
    def n_folds(self) -> int:
        return len(self.folds)


def _subject_sequences(
    labels: np.ndarray, groups: np.ndarray
) -> list[np.ndarray]:
    """Split labels into one temporally-ordered sequence per subject.

    Assumes ``labels`` and ``groups`` are already in the original epoch order,
    which is temporal within each subject.
    """
    return [labels[groups == g] for g in np.unique(groups)]


def subject_cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    classifier: str = "random_forest",
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> CrossValidationResult:
    """Run grouped k-fold cross-validation, splitting on subject.

    No subject ever appears in both the training and test side of a fold, so
    the pooled predictions measure generalisation to new people. Within each
    fold a stage-transition matrix is estimated from the *training* subjects
    and used to Viterbi-smooth the held-out subjects' predictions, so the
    smoothed numbers are honest out-of-sample estimates as well.

    Parameters
    ----------
    features : ndarray, shape (n_epochs, n_features)
    labels : ndarray, shape (n_epochs,)
    groups : ndarray, shape (n_epochs,)
        Subject id per epoch. Epochs must be in temporal order within subject.
    classifier : str
        Passed to :func:`build_pipeline`.
    n_splits : int
        Number of folds; automatically capped at the number of subjects.
    random_state : int
        Seed for the estimator.

    Returns
    -------
    CrossValidationResult
    """
    features = np.asarray(features)
    labels = np.asarray(labels)
    groups = np.asarray(groups)

    n_subjects = len(np.unique(groups))
    if n_subjects < 2:
        raise ValueError(
            "subject-wise cross-validation needs at least 2 subjects; "
            f"got {n_subjects}"
        )
    n_splits = min(n_splits, n_subjects)

    splitter = GroupKFold(n_splits=n_splits)
    folds: list[FoldResult] = []
    # Preserve original ordering when reassembling out-of-fold predictions.
    oof_pred = np.empty_like(labels)
    oof_pred_smoothed = np.empty_like(labels)
    oof_proba = np.zeros((len(labels), _N_STATES), dtype=float)
    oof_filled = np.zeros(len(labels), dtype=bool)

    for train_idx, test_idx in splitter.split(features, labels, groups):
        # Sort so that per-subject epoch order stays temporal after indexing,
        # which the smoother relies on.
        train_idx = np.sort(train_idx)
        test_idx = np.sort(test_idx)

        pipeline = build_pipeline(classifier, random_state=random_state)
        # Class imbalance is handled by class_weight="balanced" inside the
        # estimator; we deliberately do not also pass balanced sample weights,
        # which would double-count the correction and over-predict rare stages.
        pipeline.fit(features[train_idx], labels[train_idx])

        clf = pipeline.named_steps["classifier"]
        proba = align_proba_to_states(
            pipeline.predict_proba(features[test_idx]), clf.classes_, _N_STATES
        )
        raw_preds = np.argmax(proba, axis=1)

        # Estimate temporal structure from training subjects only, then smooth.
        train_seqs = _subject_sequences(labels[train_idx], groups[train_idx])
        transition = estimate_transition_matrix(train_seqs, _N_STATES)
        initial = estimate_initial_distribution(train_seqs, _N_STATES)
        smoothed_preds = smooth_predictions(
            proba, groups[test_idx], transition, initial
        )

        oof_pred[test_idx] = raw_preds
        oof_pred_smoothed[test_idx] = smoothed_preds
        oof_proba[test_idx] = proba
        oof_filled[test_idx] = True
        folds.append(
            FoldResult(
                test_subjects=tuple(int(g) for g in np.unique(groups[test_idx])),
                y_true=labels[test_idx].copy(),
                y_pred=raw_preds.copy(),
                y_pred_smoothed=smoothed_preds.copy(),
            )
        )

    if not oof_filled.all():  # defensive: every epoch should be predicted once
        raise RuntimeError("some epochs were never assigned to a test fold")

    return CrossValidationResult(
        y_true=labels.copy(),
        y_pred=oof_pred,
        y_pred_smoothed=oof_pred_smoothed,
        y_proba=oof_proba,
        folds=folds,
    )


def train_final_model(
    features: np.ndarray,
    labels: np.ndarray,
    classifier: str = "random_forest",
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Fit a single pipeline on all available data.

    Use this to obtain a deployable model or to read out feature importances
    for interpretation. Do **not** evaluate it on the same data it was trained
    on; use :func:`subject_cross_validate` for honest performance estimates.
    Class imbalance is handled by the estimator's ``class_weight="balanced"``.
    """
    pipeline = build_pipeline(classifier, random_state=random_state)
    pipeline.fit(features, labels)
    return pipeline


def feature_importances(
    pipeline: Pipeline, feature_names: list[str]
) -> list[tuple[str, float]]:
    """Return ``(name, importance)`` pairs sorted by descending importance.

    Only meaningful for tree-based estimators exposing
    ``feature_importances_`` (both defaults here do).
    """
    clf = pipeline.named_steps["classifier"]
    if not hasattr(clf, "feature_importances_"):
        raise AttributeError(
            f"{type(clf).__name__} does not expose feature_importances_"
        )
    importances = clf.feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda kv: kv[1], reverse=True)
    return [(name, float(imp)) for name, imp in ranked]
