"""Central configuration for the sleep-stage classifier.

Everything that a reader might reasonably want to tweak -- sampling rate,
epoch length, the frequency-band definitions used for spectral features, and
the mapping from raw hypnogram annotations to the five AASM sleep stages --
lives here so that the rest of the code base stays free of magic numbers.

References
----------
Rechtschaffen, A., & Kales, A. (1968). A Manual of Standardized Terminology,
    Techniques and Scoring System for Sleep Stages of Human Subjects.
Iber, C., et al. (2007). The AASM Manual for the Scoring of Sleep and
    Associated Events. American Academy of Sleep Medicine.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Recording geometry
# ---------------------------------------------------------------------------

#: Sampling frequency (Hz) of the EEG channels in the Sleep-EDF Expanded
#: database. The signals are stored at 100 Hz.
SAMPLING_RATE_HZ: float = 100.0

#: Duration of a single scored epoch, in seconds. Both the R&K and AASM
#: standards score sleep in fixed 30-second windows.
EPOCH_DURATION_SEC: float = 30.0

#: Number of samples per epoch (derived, kept here for convenience).
EPOCH_SAMPLES: int = int(SAMPLING_RATE_HZ * EPOCH_DURATION_SEC)

#: EEG channels used for feature extraction. The Sleep-EDF montage exposes two
#: EEG derivations; both carry complementary information for staging.
EEG_CHANNELS: tuple[str, ...] = ("EEG Fpz-Cz", "EEG Pz-Oz")


# ---------------------------------------------------------------------------
# Spectral bands
# ---------------------------------------------------------------------------

#: Classic EEG frequency bands (Hz). Each band is a physiological marker:
#:   * delta  -> slow-wave sleep (N3), the deepest stage
#:   * theta  -> drowsiness and N1
#:   * alpha  -> relaxed wakefulness with eyes closed
#:   * sigma  -> sleep spindles, the defining graphoelement of N2
#:   * beta   -> active, alert wakefulness
#: The band powers extracted from these ranges are the backbone of the model
#: and the reason its decisions are interpretable in neurophysiological terms.
FREQUENCY_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}

#: Band edges used to bound the power spectral density estimate. Frequencies
#: below 0.5 Hz are dominated by drift/DC; above 30 Hz the Sleep-EDF EEG
#: carries little staging-relevant signal and more line/muscle noise.
PSD_FMIN: float = 0.5
PSD_FMAX: float = 30.0


# ---------------------------------------------------------------------------
# Sleep-stage taxonomy
# ---------------------------------------------------------------------------

#: The five sleep stages we classify, in canonical order. Following current
#: practice we collapse the historical R&K stages 3 and 4 into a single
#: slow-wave stage (N3), which matches the modern AASM scoring standard and is
#: the convention used by essentially all recent Sleep-EDF studies.
STAGES: tuple[str, ...] = ("W", "N1", "N2", "N3", "REM")

#: Integer label for each stage, used as the model's target.
STAGE_TO_LABEL: dict[str, int] = {stage: i for i, stage in enumerate(STAGES)}
LABEL_TO_STAGE: dict[int, str] = {i: stage for stage, i in STAGE_TO_LABEL.items()}

#: Mapping from the raw annotation descriptions in the Sleep-EDF hypnogram
#: files to our five-stage taxonomy. Annotations not present here (movement
#: time, unscored regions) are dropped before training so that only cleanly
#: scored epochs enter the pipeline.
ANNOTATION_TO_STAGE: dict[str, str] = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",  # R&K stage 4 merged into N3 (AASM convention)
    "Sleep stage R": "REM",
}

#: Annotation descriptions that are explicitly discarded rather than mapped.
DROPPED_ANNOTATIONS: frozenset[str] = frozenset(
    {"Sleep stage ?", "Movement time"}
)


# ---------------------------------------------------------------------------
# Wake trimming
# ---------------------------------------------------------------------------

#: Sleep-EDF recordings contain long stretches of wakefulness before "lights
#: off" and after final awakening. Left untrimmed, the W class dwarfs every
#: sleep stage and inflates accuracy without teaching the model anything. We
#: keep at most this many minutes of wake on either side of the sleep period,
#: following the trimming strategy used in the MNE reference tutorial.
WAKE_MINUTES_BEFORE: float = 30.0
WAKE_MINUTES_AFTER: float = 30.0


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

#: Global random seed. Every stochastic component (data synthesis, model
#: initialisation, cross-validation shuffling) is seeded from this so that a
#: given commit reproduces bit-for-bit.
RANDOM_SEED: int = 1234
