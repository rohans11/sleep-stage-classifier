"""Feature extraction for 30-second EEG epochs.

This module is the numerical heart of the project and is deliberately
decoupled from any file-format or I/O concern. It accepts epochs as plain
NumPy arrays of shape ``(n_epochs, n_channels, n_samples)`` and returns a
dense feature matrix, so the exact same code path serves both real EDF
recordings and the synthetic signals used in testing.

The feature set is intentionally interpretable. Each feature maps onto a
quantity a sleep technologist would recognise -- the power in a named
frequency band, the presence of spindle-range activity, the shape of the
waveform -- which is what lets the trained model be audited rather than
merely trusted.

Feature groups, per channel
---------------------------
* **Absolute band power** in delta, theta, alpha, sigma and beta.
* **Relative band power** (each band as a fraction of total 0.5--30 Hz power),
  which is robust to per-recording amplitude scaling.
* **Spectral entropy** -- flatness of the spectrum; low in slow-wave sleep
  where power concentrates in delta, higher in mixed-frequency wake/REM.
* **Spectral edge frequency (95%)** -- the frequency below which 95% of power
  lies; drops markedly as sleep deepens.
* **Hjorth parameters** (activity, mobility, complexity) -- cheap
  time-domain descriptors of signal power and frequency content.
* **Waveform statistics** -- standard deviation, peak-to-peak, zero-crossing
  rate, skewness and kurtosis.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal
from scipy import stats as sp_stats
from scipy.integrate import simpson

from .config import FREQUENCY_BANDS, PSD_FMAX, PSD_FMIN, SAMPLING_RATE_HZ

# A small constant to keep logarithms and divisions finite.
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Spectral primitives
# ---------------------------------------------------------------------------

def compute_psd(
    x: np.ndarray, sfreq: float = SAMPLING_RATE_HZ
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the power spectral density of a 1-D signal via Welch's method.

    A 4-second Hann window with 50% overlap gives ~0.25 Hz resolution, fine
    enough to separate the sigma (spindle) band from neighbouring bands while
    averaging enough segments to tame variance.

    Parameters
    ----------
    x : ndarray, shape (n_samples,)
        The signal for a single channel and epoch.
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    freqs : ndarray
        Frequency bins (Hz), restricted to ``[PSD_FMIN, PSD_FMAX]``.
    psd : ndarray
        Power spectral density at each frequency bin.
    """
    x = np.asarray(x, dtype=float)
    nperseg = min(len(x), int(4 * sfreq))
    freqs, psd = sp_signal.welch(
        x, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
    )
    mask = (freqs >= PSD_FMIN) & (freqs <= PSD_FMAX)
    return freqs[mask], psd[mask]


def band_power(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> float:
    """Integrate the PSD over a frequency band using Simpson's rule.

    Parameters
    ----------
    freqs, psd : ndarray
        Output of :func:`compute_psd`.
    band : (low, high)
        Band edges in Hz.

    Returns
    -------
    float
        Absolute power in the band.
    """
    low, high = band
    idx = (freqs >= low) & (freqs <= high)
    if idx.sum() < 2:
        # Not enough bins to integrate; fall back to a coarse sum.
        return float(psd[idx].sum())
    return float(simpson(psd[idx], x=freqs[idx]))


def spectral_entropy(psd: np.ndarray) -> float:
    """Shannon entropy of the normalised PSD, in [0, 1].

    The PSD is treated as a probability distribution over frequency and its
    entropy is normalised by ``log(n_bins)``. Values near 0 indicate power
    concentrated in a few bins (e.g. delta-dominated N3); values near 1
    indicate a flat, mixed-frequency spectrum (e.g. REM/wake).
    """
    psd = np.asarray(psd, dtype=float)
    total = psd.sum()
    if total <= _EPS:
        return 0.0
    p = psd / total
    p = p[p > _EPS]
    entropy = -np.sum(p * np.log(p))
    return float(entropy / np.log(len(psd) + _EPS))


def spectral_edge_frequency(
    freqs: np.ndarray, psd: np.ndarray, edge: float = 0.95
) -> float:
    """Frequency below which ``edge`` fraction of total power is contained.

    A compact single-number summary of "how fast" the EEG is. It falls as
    sleep deepens and slow waves come to dominate.
    """
    psd = np.asarray(psd, dtype=float)
    cumulative = np.cumsum(psd)
    if cumulative[-1] <= _EPS:
        return 0.0
    cumulative = cumulative / cumulative[-1]
    idx = int(np.searchsorted(cumulative, edge))
    idx = min(idx, len(freqs) - 1)
    return float(freqs[idx])


# ---------------------------------------------------------------------------
# Time-domain primitives
# ---------------------------------------------------------------------------

def hjorth_parameters(x: np.ndarray) -> tuple[float, float, float]:
    """Return the Hjorth activity, mobility and complexity of a signal.

    * activity   = variance of the signal (its power).
    * mobility    = sqrt(var(x') / var(x)); a proxy for mean frequency.
    * complexity  = mobility(x') / mobility(x); how much the frequency varies,
      i.e. how far the waveform departs from a pure sine.
    """
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    ddx = np.diff(dx)

    var_x = np.var(x)
    var_dx = np.var(dx)
    var_ddx = np.var(ddx)

    activity = float(var_x)
    if var_x <= _EPS:
        return activity, 0.0, 0.0

    mobility = float(np.sqrt(var_dx / var_x))
    if var_dx <= _EPS:
        return activity, mobility, 0.0

    mobility_dx = np.sqrt(var_ddx / var_dx)
    complexity = float(mobility_dx / (mobility + _EPS))
    return activity, mobility, complexity


def zero_crossing_rate(x: np.ndarray) -> float:
    """Fraction of consecutive-sample pairs whose sign differs.

    A cheap, amplitude-independent frequency proxy: high in fast wake/REM
    activity, low in slow-wave sleep.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    signs = np.sign(x)
    signs[signs == 0] = 1  # treat exact zeros as positive to avoid double counts
    return float(np.mean(signs[:-1] != signs[1:]))


# ---------------------------------------------------------------------------
# Per-channel and per-epoch assembly
# ---------------------------------------------------------------------------

def _channel_feature_names(prefix: str) -> list[str]:
    """Ordered feature names for a single channel, given a channel prefix."""
    names: list[str] = []
    for band in FREQUENCY_BANDS:
        names.append(f"{prefix}_abs_{band}")
    for band in FREQUENCY_BANDS:
        names.append(f"{prefix}_rel_{band}")
    names += [
        f"{prefix}_spectral_entropy",
        f"{prefix}_spectral_edge_95",
        f"{prefix}_hjorth_activity",
        f"{prefix}_hjorth_mobility",
        f"{prefix}_hjorth_complexity",
        f"{prefix}_std",
        f"{prefix}_ptp",
        f"{prefix}_zero_crossing_rate",
        f"{prefix}_skew",
        f"{prefix}_kurtosis",
    ]
    return names


def extract_channel_features(
    x: np.ndarray, sfreq: float = SAMPLING_RATE_HZ
) -> np.ndarray:
    """Compute the full feature vector for a single channel of one epoch."""
    freqs, psd = compute_psd(x, sfreq)

    abs_powers = np.array(
        [band_power(freqs, psd, band) for band in FREQUENCY_BANDS.values()]
    )
    total_power = abs_powers.sum() + _EPS
    rel_powers = abs_powers / total_power

    entropy = spectral_entropy(psd)
    edge = spectral_edge_frequency(freqs, psd)
    activity, mobility, complexity = hjorth_parameters(x)

    x = np.asarray(x, dtype=float)
    std = float(np.std(x))
    ptp = float(np.ptp(x))
    zcr = zero_crossing_rate(x)
    skew = float(sp_stats.skew(x)) if std > _EPS else 0.0
    kurt = float(sp_stats.kurtosis(x)) if std > _EPS else 0.0

    return np.concatenate(
        [
            abs_powers,
            rel_powers,
            [entropy, edge, activity, mobility, complexity, std, ptp, zcr, skew, kurt],
        ]
    )


def feature_names(channel_names: tuple[str, ...]) -> list[str]:
    """Full ordered list of feature names for a multi-channel montage."""
    names: list[str] = []
    for ch in channel_names:
        # Compact, filesystem-safe prefix, e.g. "EEG Fpz-Cz" -> "Fpz-Cz".
        prefix = ch.replace("EEG ", "").replace(" ", "")
        names.extend(_channel_feature_names(prefix))
    return names


def extract_features(
    epochs: np.ndarray,
    channel_names: tuple[str, ...],
    sfreq: float = SAMPLING_RATE_HZ,
) -> tuple[np.ndarray, list[str]]:
    """Vectorise a batch of epochs into a model-ready feature matrix.

    Parameters
    ----------
    epochs : ndarray, shape (n_epochs, n_channels, n_samples)
        The epoched EEG.
    channel_names : tuple of str
        Names of the channels, in the same order as ``epochs``' second axis.
        Used only to label the output columns.
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    features : ndarray, shape (n_epochs, n_features)
        The feature matrix. Guaranteed free of NaN/inf.
    names : list of str
        Column names, aligned with ``features``.
    """
    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 3:
        raise ValueError(
            "epochs must be 3-D (n_epochs, n_channels, n_samples); got shape "
            f"{epochs.shape}"
        )
    n_epochs, n_channels, _ = epochs.shape
    if n_channels != len(channel_names):
        raise ValueError(
            f"channel_names has {len(channel_names)} entries but epochs has "
            f"{n_channels} channels"
        )

    rows = []
    for e in range(n_epochs):
        per_channel = [
            extract_channel_features(epochs[e, c], sfreq) for c in range(n_channels)
        ]
        rows.append(np.concatenate(per_channel))

    features = np.vstack(rows)
    # Spectral/statistical edge cases (flat epochs) can yield non-finite
    # values; replace them with zeros so downstream estimators never choke.
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features, feature_names(channel_names)
