"""Tests for the HMM/Viterbi temporal smoothing module.

These check the two properties that make smoothing worthwhile and safe: that
Viterbi decoding recovers the emission argmax when the temporal prior is
uninformative, and that a strong, physiologically-motivated transition prior
corrects isolated single-epoch flips of the kind a frame-by-frame classifier
produces.
"""

from __future__ import annotations

import numpy as np

from sleepstager.smoothing import (
    align_proba_to_states,
    estimate_initial_distribution,
    estimate_transition_matrix,
    smooth_predictions,
    viterbi_decode,
)


def test_transition_matrix_is_row_stochastic():
    seqs = [np.array([0, 0, 1, 1, 2]), np.array([2, 2, 1, 0])]
    T = estimate_transition_matrix(seqs, n_states=3, smoothing=1.0)
    assert T.shape == (3, 3)
    assert np.allclose(T.sum(axis=1), 1.0)
    assert np.all(T > 0)  # Laplace smoothing keeps every transition possible


def test_transition_matrix_reflects_counts():
    # A sequence that only ever self-transitions or moves 0->1 should put more
    # mass on those transitions than on unseen ones.
    seqs = [np.array([0, 0, 0, 1, 1, 1])]
    T = estimate_transition_matrix(seqs, n_states=3, smoothing=0.1)
    assert T[0, 0] > T[0, 2]
    assert T[1, 1] > T[1, 0]


def test_initial_distribution_sums_to_one():
    seqs = [np.array([0, 1, 2]), np.array([0, 0, 1])]
    pi = estimate_initial_distribution(seqs, n_states=3)
    assert pi.shape == (3,)
    assert np.isclose(pi.sum(), 1.0)
    assert pi[0] == max(pi)  # both sequences start in state 0


def test_viterbi_recovers_argmax_with_uniform_transitions():
    """With a flat transition prior, Viterbi should just follow the emissions."""
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(4), size=25)
    uniform = np.full((4, 4), 0.25)
    initial = np.full(4, 0.25)
    decoded = viterbi_decode(proba, uniform, initial)
    assert np.array_equal(decoded, np.argmax(proba, axis=1))


def test_viterbi_corrects_isolated_flip():
    """A single high-confidence blip against a strong self-transition prior
    should be overridden by its neighbours."""
    n = 11
    proba = np.full((n, 3), 0.05)
    proba[:, 0] = 0.90  # every epoch clearly state 0 ...
    proba[5, :] = [0.15, 0.80, 0.05]  # ... except one epoch shouting state 1
    # Sticky transitions: staying put is far more likely than switching.
    transition = np.array(
        [[0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]]
    )
    initial = np.array([0.9, 0.05, 0.05])
    decoded = viterbi_decode(proba, transition, initial)
    # The lone flip is smoothed away; the whole sequence decodes to state 0.
    assert np.all(decoded == 0)
    # Whereas the raw argmax would have kept the blip.
    assert np.argmax(proba, axis=1)[5] == 1


def test_align_proba_to_states_fills_missing_class():
    # Classifier only ever saw classes 0 and 2 (n_states = 3).
    proba = np.array([[0.7, 0.3], [0.4, 0.6]])
    classes = np.array([0, 2])
    full = align_proba_to_states(proba, classes, n_states=3)
    assert full.shape == (2, 3)
    assert np.allclose(full[:, 0], proba[:, 0])
    assert np.allclose(full[:, 2], proba[:, 1])
    assert np.all(full[:, 1] < 1e-6)  # the unseen class gets a near-zero column


def test_smooth_predictions_decodes_each_subject_independently():
    # Two subjects concatenated; a flip in one must not leak into the other.
    proba = np.full((8, 2), 0.1)
    proba[:, 0] = 0.9
    proba[2] = [0.2, 0.8]  # flip inside subject A
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    transition = np.array([[0.97, 0.03], [0.03, 0.97]])
    initial = np.array([0.9, 0.1])
    out = smooth_predictions(proba, groups, transition, initial)
    assert out.shape == (8,)
    assert np.all(out == 0)  # both subjects decode cleanly to state 0
