"""Temporal smoothing of per-epoch predictions.

Sleep is not a sequence of independent 30-second snapshots. Stages persist for
minutes at a time and follow an ordered progression, so the isolated
single-epoch flips a frame-by-frame classifier produces (a lone N3 epoch
embedded in REM, say) are almost always mistakes rather than genuine
physiology. This module refines the classifier's per-epoch class probabilities
into a temporally coherent hypnogram with a hidden Markov model: the classifier
supplies the emission probabilities, a transition matrix estimated from the
training hypnograms supplies the temporal prior, and Viterbi decoding recovers
the single most probable stage sequence for each night.

The transition matrix is estimated only from training subjects and applied
independently to each held-out subject's epochs in temporal order, so the
smoothing introduces no information leakage. On real sleep data this kind of
sequence post-processing typically adds a few points of accuracy and kappa over
the per-epoch model, with most of the gain on the transitional stages and at
stage boundaries.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def estimate_transition_matrix(
    label_sequences: list[np.ndarray],
    n_states: int,
    smoothing: float = 1.0,
) -> np.ndarray:
    """Estimate a row-stochastic stage-transition matrix from hypnograms.

    Parameters
    ----------
    label_sequences : list of 1-D int arrays
        Each array is one subject's stage labels in temporal order.
    n_states : int
        Number of stages.
    smoothing : float
        Laplace pseudocount added to every transition, so that transitions
        unseen in the training data remain possible (with low probability)
        rather than being ruled out entirely.

    Returns
    -------
    ndarray, shape (n_states, n_states)
        ``T[i, j]`` is the probability of moving from stage ``i`` to stage
        ``j`` between consecutive epochs. Each row sums to one.
    """
    counts = np.full((n_states, n_states), float(smoothing))
    for seq in label_sequences:
        seq = np.asarray(seq, dtype=int)
        if seq.size < 2:
            continue
        np.add.at(counts, (seq[:-1], seq[1:]), 1.0)
    return counts / counts.sum(axis=1, keepdims=True)


def estimate_initial_distribution(
    label_sequences: list[np.ndarray],
    n_states: int,
    smoothing: float = 1.0,
) -> np.ndarray:
    """Estimate the distribution over the first stage of a recording."""
    counts = np.full(n_states, float(smoothing))
    for seq in label_sequences:
        seq = np.asarray(seq, dtype=int)
        if seq.size:
            counts[seq[0]] += 1.0
    return counts / counts.sum()


def viterbi_decode(
    emission_proba: np.ndarray,
    transition: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    """Return the most probable state sequence for one recording.

    Standard Viterbi decoding, carried out in log space for numerical
    stability.

    Parameters
    ----------
    emission_proba : ndarray, shape (T, n_states)
        Per-epoch class probabilities from the classifier (the HMM emissions).
    transition : ndarray, shape (n_states, n_states)
        Row-stochastic transition matrix.
    initial : ndarray, shape (n_states,)
        Distribution over the first state.

    Returns
    -------
    ndarray, shape (T,)
        The decoded state index at each time step.
    """
    emission_proba = np.asarray(emission_proba, dtype=float)
    if emission_proba.ndim != 2:
        raise ValueError("emission_proba must be 2-D (n_epochs, n_states)")
    n_steps, n_states = emission_proba.shape
    if n_steps == 0:
        return np.empty(0, dtype=int)

    log_e = np.log(emission_proba + _EPS)
    log_t = np.log(np.asarray(transition, dtype=float) + _EPS)
    log_pi = np.log(np.asarray(initial, dtype=float) + _EPS)

    delta = np.empty((n_steps, n_states))
    back = np.zeros((n_steps, n_states), dtype=int)
    delta[0] = log_pi + log_e[0]
    for k in range(1, n_steps):
        # scores[i, j] is the best log-prob of arriving in state j from state i
        scores = delta[k - 1][:, None] + log_t
        back[k] = np.argmax(scores, axis=0)
        delta[k] = scores[back[k], np.arange(n_states)] + log_e[k]

    path = np.empty(n_steps, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for k in range(n_steps - 2, -1, -1):
        path[k] = back[k + 1, path[k + 1]]
    return path


def align_proba_to_states(
    proba: np.ndarray, classes: np.ndarray, n_states: int
) -> np.ndarray:
    """Expand a classifier's ``predict_proba`` output to the full state set.

    ``predict_proba`` returns one column per class the estimator saw during
    training, in ``estimator.classes_`` order. If a fold happens not to contain
    every stage, those columns are missing. This remaps the probabilities onto
    a fixed ``0..n_states-1`` column layout (absent classes get a near-zero
    column) so downstream code can assume a consistent shape.
    """
    proba = np.asarray(proba, dtype=float)
    classes = np.asarray(classes, dtype=int)
    if proba.shape[1] == n_states and np.array_equal(classes, np.arange(n_states)):
        return proba
    full = np.full((proba.shape[0], n_states), _EPS)
    for col, cls in enumerate(classes):
        full[:, cls] = proba[:, col]
    return full


def smooth_predictions(
    proba: np.ndarray,
    groups: np.ndarray,
    transition: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    """Viterbi-decode pooled probabilities one subject at a time.

    Epochs are assumed to be in temporal order within each subject, which is
    how both loaders emit them. Decoding is done per subject because a night is
    an independent sequence.

    Parameters
    ----------
    proba : ndarray, shape (n_epochs, n_states)
    groups : ndarray, shape (n_epochs,)
        Subject id per epoch.
    transition, initial : ndarray
        As for :func:`viterbi_decode`.

    Returns
    -------
    ndarray, shape (n_epochs,)
        Smoothed integer predictions aligned with ``proba``.
    """
    proba = np.asarray(proba, dtype=float)
    groups = np.asarray(groups)
    out = np.empty(proba.shape[0], dtype=int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)  # ascending, i.e. temporal order
        out[idx] = viterbi_decode(proba[idx], transition, initial)
    return out
