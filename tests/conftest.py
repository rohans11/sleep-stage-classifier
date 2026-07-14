"""Shared pytest fixtures.

The fixtures fall into two families:

* deterministic, analytically-known signals (a pure sine, a flat line) used to
  check that individual feature functions compute the *right number*, not
  merely *a number*; and
* a small synthetic dataset used to exercise the full pipeline quickly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the src/ layout importable during tests without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sleepstager.config import SAMPLING_RATE_HZ  # noqa: E402
from sleepstager.data import generate_synthetic_dataset  # noqa: E402


@pytest.fixture
def sfreq() -> float:
    return SAMPLING_RATE_HZ


@pytest.fixture
def sine_10hz(sfreq: float) -> np.ndarray:
    """A 10 Hz sine wave (alpha band), 30 s long, unit amplitude."""
    t = np.arange(int(30 * sfreq)) / sfreq
    return np.sin(2 * np.pi * 10.0 * t)


@pytest.fixture
def sine_2hz(sfreq: float) -> np.ndarray:
    """A 2 Hz sine wave (delta band), 30 s long, unit amplitude."""
    t = np.arange(int(30 * sfreq)) / sfreq
    return np.sin(2 * np.pi * 2.0 * t)


@pytest.fixture
def flat_signal(sfreq: float) -> np.ndarray:
    """A constant (zero-variance) signal, to probe degenerate handling."""
    return np.zeros(int(30 * sfreq))


@pytest.fixture(scope="session")
def small_dataset():
    """A compact synthetic cohort: enough subjects for grouped CV, fast."""
    return generate_synthetic_dataset(
        n_subjects=6, epochs_per_subject=120, seed=7
    )
