"""Tests for the data layer (synthetic generator, trimming, stage mapping)."""

from __future__ import annotations

import numpy as np
import pytest

from sleepstager.config import (
    ANNOTATION_TO_STAGE,
    EPOCH_SAMPLES,
    STAGE_TO_LABEL,
    STAGES,
)
from sleepstager.data import (
    SleepDataset,
    generate_synthetic_dataset,
    trim_wake,
)


def test_synthetic_dataset_shapes(small_dataset):
    ds = small_dataset
    assert ds.epochs.ndim == 3
    assert ds.epochs.shape[0] == ds.n_epochs
    assert ds.epochs.shape[2] == EPOCH_SAMPLES
    assert ds.labels.shape == (ds.n_epochs,)
    assert ds.groups.shape == (ds.n_epochs,)


def test_synthetic_labels_in_range(small_dataset):
    assert set(np.unique(small_dataset.labels)).issubset(set(range(len(STAGES))))


def test_synthetic_is_reproducible():
    a = generate_synthetic_dataset(n_subjects=3, epochs_per_subject=50, seed=42)
    b = generate_synthetic_dataset(n_subjects=3, epochs_per_subject=50, seed=42)
    assert np.array_equal(a.epochs, b.epochs)
    assert np.array_equal(a.labels, b.labels)


def test_synthetic_different_seeds_differ():
    a = generate_synthetic_dataset(n_subjects=3, epochs_per_subject=50, seed=1)
    b = generate_synthetic_dataset(n_subjects=3, epochs_per_subject=50, seed=2)
    assert not np.array_equal(a.epochs, b.epochs)


def test_synthetic_has_multiple_stages(small_dataset):
    """A realistic night should contain several distinct stages."""
    assert len(np.unique(small_dataset.labels)) >= 3


def test_synthetic_stage_imbalance_is_present(small_dataset):
    """N2 should be the most common stage, reflecting real proportions."""
    counts = np.bincount(small_dataset.labels, minlength=len(STAGES))
    assert np.argmax(counts) == STAGE_TO_LABEL["N2"]


def test_trim_wake_removes_flanking_wake():
    wake = STAGE_TO_LABEL["W"]
    n2 = STAGE_TO_LABEL["N2"]
    # 200 wake epochs, 10 of sleep, 200 wake epochs.
    labels = np.array([wake] * 200 + [n2] * 10 + [wake] * 200)
    epochs = np.zeros((len(labels), 2, EPOCH_SAMPLES))
    _, trimmed = trim_wake(epochs, labels, minutes_before=30, minutes_after=30)
    # 30 min / 30 s = 60 epochs of wake kept on each side, plus the 10 sleep.
    assert len(trimmed) == 60 + 10 + 60
    assert (trimmed == n2).sum() == 10


def test_trim_wake_all_wake_is_noop():
    wake = STAGE_TO_LABEL["W"]
    labels = np.full(50, wake)
    epochs = np.zeros((50, 2, EPOCH_SAMPLES))
    out_epochs, out_labels = trim_wake(epochs, labels)
    assert len(out_labels) == 50


def test_annotation_mapping_merges_stage_3_and_4():
    """R&K stages 3 and 4 must both map to N3."""
    assert ANNOTATION_TO_STAGE["Sleep stage 3"] == "N3"
    assert ANNOTATION_TO_STAGE["Sleep stage 4"] == "N3"


def test_epochs_from_raw_aligns_labels_and_shapes():
    """The real-data epoching logic, exercised on an in-memory recording.

    Builds a short synthetic MNE recording with the true Sleep-EDF channel
    names and a known hypnogram, then checks that ``epochs_from_raw`` recovers
    the correct per-epoch labels (including the 3/4 -> N3 merge), the right
    epoch shape, and microvolt-scaled data. This keeps the real EDF code path
    under test without needing to download anything.
    """
    mne = pytest.importorskip("mne")
    mne.set_log_level("ERROR")
    from sleepstager.config import EPOCH_DURATION_SEC, SAMPLING_RATE_HZ
    from sleepstager.data import epochs_from_raw

    descs = [
        "Sleep stage W",
        "Sleep stage 1",
        "Sleep stage 2",
        "Sleep stage 3",
        "Sleep stage 4",
        "Sleep stage R",
    ]
    expected = [STAGE_TO_LABEL[ANNOTATION_TO_STAGE[d]] for d in descs]

    sfreq = SAMPLING_RATE_HZ
    n_times = int(len(descs) * EPOCH_DURATION_SEC * sfreq)
    data = np.random.default_rng(0).standard_normal((2, n_times)) * 1e-5  # volts
    info = mne.create_info(["EEG Fpz-Cz", "EEG Pz-Oz"], sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info)
    annot = mne.Annotations(
        onset=[i * EPOCH_DURATION_SEC for i in range(len(descs))],
        duration=[EPOCH_DURATION_SEC] * len(descs),
        description=descs,
    )

    X, labels = epochs_from_raw(raw, annot)
    assert X.shape == (len(descs), 2, EPOCH_SAMPLES)
    assert labels.tolist() == expected
    # get_data(units="uV") should put the signal on a ~microvolt scale.
    assert 1.0 < float(X.std()) < 1000.0


def test_epochs_from_raw_rejects_missing_channel():
    mne = pytest.importorskip("mne")
    mne.set_log_level("ERROR")
    from sleepstager.config import SAMPLING_RATE_HZ
    from sleepstager.data import epochs_from_raw

    info = mne.create_info(["EEG Fpz-Cz"], SAMPLING_RATE_HZ, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((1, 3000)), info)
    annot = mne.Annotations(onset=[0.0], duration=[30.0], description=["Sleep stage W"])
    with pytest.raises(ValueError):
        epochs_from_raw(raw, annot, channels=("EEG Fpz-Cz", "EEG Pz-Oz"))


def test_dataset_length_mismatch_raises():
    with pytest.raises(ValueError):
        SleepDataset(
            epochs=np.zeros((5, 2, EPOCH_SAMPLES)),
            labels=np.zeros(4, dtype=int),  # wrong length
            groups=np.zeros(5, dtype=int),
            channel_names=("EEG ch0", "EEG ch1"),
        )
