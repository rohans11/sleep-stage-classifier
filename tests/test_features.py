"""Tests for the feature-extraction core."""

from __future__ import annotations

import numpy as np

from sleepstager.config import FREQUENCY_BANDS
from sleepstager.features import (
    band_power,
    compute_psd,
    extract_channel_features,
    extract_features,
    hjorth_parameters,
    spectral_entropy,
    zero_crossing_rate,
)


def test_psd_peaks_at_signal_frequency(sine_10hz, sfreq):
    """A 10 Hz sine's PSD should peak at ~10 Hz."""
    freqs, psd = compute_psd(sine_10hz, sfreq)
    peak_freq = freqs[np.argmax(psd)]
    assert abs(peak_freq - 10.0) < 1.0


def test_band_power_localised_to_correct_band(sine_10hz, sfreq):
    """Nearly all power of a 10 Hz sine sits in the alpha band."""
    freqs, psd = compute_psd(sine_10hz, sfreq)
    powers = {
        name: band_power(freqs, psd, band) for name, band in FREQUENCY_BANDS.items()
    }
    total = sum(powers.values())
    assert powers["alpha"] / total > 0.9
    # The dominant band should indeed be alpha.
    assert max(powers, key=powers.get) == "alpha"


def test_delta_signal_localised_to_delta(sine_2hz, sfreq):
    freqs, psd = compute_psd(sine_2hz, sfreq)
    powers = {
        name: band_power(freqs, psd, band) for name, band in FREQUENCY_BANDS.items()
    }
    assert max(powers, key=powers.get) == "delta"


def test_hjorth_activity_equals_variance(sine_10hz):
    """Hjorth activity is defined as the signal variance."""
    activity, _, _ = hjorth_parameters(sine_10hz)
    assert np.isclose(activity, np.var(sine_10hz), rtol=1e-6)


def test_hjorth_mobility_of_sine_matches_theory(sfreq):
    """For a sinusoid, Hjorth mobility approximates the angular frequency.

    Mobility = sqrt(var(x')/var(x)); for x = sin(2*pi*f*t) sampled finely this
    tends to 2*pi*f in rad/sample-scaled units. We check it scales with f by
    comparing a fast and a slow sine.
    """
    t = np.arange(int(30 * sfreq)) / sfreq
    slow = np.sin(2 * np.pi * 2.0 * t)
    fast = np.sin(2 * np.pi * 8.0 * t)
    _, mob_slow, _ = hjorth_parameters(slow)
    _, mob_fast, _ = hjorth_parameters(fast)
    assert mob_fast > mob_slow


def test_spectral_entropy_bounds(sine_10hz, sfreq):
    """Spectral entropy lies in [0, 1]; a pure tone is near the low end."""
    _, psd = compute_psd(sine_10hz, sfreq)
    h = spectral_entropy(psd)
    assert 0.0 <= h <= 1.0
    assert h < 0.5  # a single tone is far from a flat spectrum


def test_zero_crossing_rate_of_flat_is_zero(flat_signal):
    assert zero_crossing_rate(flat_signal) == 0.0


def test_flat_signal_produces_finite_features(flat_signal):
    """Degenerate epochs must not yield NaN/inf."""
    feats = extract_channel_features(flat_signal)
    assert np.all(np.isfinite(feats))


def test_relative_band_powers_present_and_bounded(sine_10hz):
    """Relative band-power features (indices 5-9) should sum to about 1."""
    feats = extract_channel_features(sine_10hz)
    rel = feats[5:10]  # five relative-power features follow the five absolute
    assert np.all(rel >= 0)
    assert abs(rel.sum() - 1.0) < 1e-6


def test_extract_features_shape_and_names(small_dataset):
    X, names = extract_features(small_dataset.epochs, small_dataset.channel_names)
    assert X.shape[0] == small_dataset.n_epochs
    assert X.shape[1] == len(names)
    assert np.all(np.isfinite(X))
    # 20 features per channel, two channels.
    assert X.shape[1] == 20 * len(small_dataset.channel_names)


def test_extract_features_rejects_wrong_dimensionality():
    import pytest

    with pytest.raises(ValueError):
        extract_features(np.zeros((10, 3000)), ("EEG ch0",))  # 2-D, not 3-D
