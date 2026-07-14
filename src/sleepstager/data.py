"""Loading and epoching of polysomnography data.

Two entry points produce data in an identical format:

* :func:`load_dataset` downloads and parses the real Sleep-EDF Expanded
  recordings from PhysioNet (via MNE's dataset fetcher) and is what you run
  locally to reproduce the reported results.
* :func:`generate_synthetic_dataset` fabricates EEG-like signals whose
  spectral content depends on an assigned sleep stage. It requires no network
  access and is what the test suite and continuous-integration pipeline use,
  so the code can be verified end-to-end without shipping gigabytes of data.

Both return a :class:`SleepDataset`: an ``(n_epochs, n_channels, n_samples)``
array of epochs, an integer label per epoch, and a subject id per epoch. That
last array is the linchpin of honest evaluation -- it lets the model be tested
on subjects it never saw during training (see :mod:`sleepstager.model`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    ANNOTATION_TO_STAGE,
    EEG_CHANNELS,
    EPOCH_DURATION_SEC,
    RANDOM_SEED,
    SAMPLING_RATE_HZ,
    STAGE_TO_LABEL,
    STAGES,
    WAKE_MINUTES_AFTER,
    WAKE_MINUTES_BEFORE,
)


@dataclass
class SleepDataset:
    """A collection of labelled sleep epochs from one or more subjects.

    Attributes
    ----------
    epochs : ndarray, shape (n_epochs, n_channels, n_samples)
        The epoched EEG.
    labels : ndarray, shape (n_epochs,)
        Integer sleep-stage label per epoch (see ``config.STAGE_TO_LABEL``).
    groups : ndarray, shape (n_epochs,)
        Subject identifier per epoch, used for subject-wise cross-validation.
    channel_names : tuple of str
        Names of the channels along the second axis of ``epochs``.
    """

    epochs: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    channel_names: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.labels)
        if not (self.epochs.shape[0] == n == len(self.groups)):
            raise ValueError(
                "epochs, labels and groups must share the same first dimension"
            )

    @property
    def n_epochs(self) -> int:
        return len(self.labels)

    @property
    def n_subjects(self) -> int:
        return len(np.unique(self.groups))


# ---------------------------------------------------------------------------
# Wake trimming (shared by both loaders)
# ---------------------------------------------------------------------------

def trim_wake(
    epochs: np.ndarray,
    labels: np.ndarray,
    minutes_before: float = WAKE_MINUTES_BEFORE,
    minutes_after: float = WAKE_MINUTES_AFTER,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim long wake periods to at most N minutes either side of sleep.

    Sleep-EDF recordings begin and end with extended wakefulness. Keeping all
    of it lets a model score ~80% simply by predicting "wake" for the flat
    ends, so we retain only a margin of wake around the sleep period.
    """
    wake = STAGE_TO_LABEL["W"]
    is_sleep = labels != wake
    if not is_sleep.any():
        return epochs, labels

    first_sleep = int(np.argmax(is_sleep))
    last_sleep = len(labels) - 1 - int(np.argmax(is_sleep[::-1]))

    n_before = int(round(minutes_before * 60 / EPOCH_DURATION_SEC))
    n_after = int(round(minutes_after * 60 / EPOCH_DURATION_SEC))

    lo = max(0, first_sleep - n_before)
    hi = min(len(labels), last_sleep + n_after + 1)
    return epochs[lo:hi], labels[lo:hi]


# ---------------------------------------------------------------------------
# Real Sleep-EDF loading (runs locally against PhysioNet)
# ---------------------------------------------------------------------------

def fetch_sleep_edf(
    subjects: list[int],
    recording: tuple[int, ...] = (1,),
    data_dir: str | None = None,
) -> list[tuple[int, str, str]]:
    """Download Sleep-EDF PSG/hypnogram file pairs for the given subjects.

    Thin wrapper around ``mne.datasets.sleep_physionet.age.fetch_data`` that
    also records which subject each file pair belongs to. MNE is imported
    lazily so that this module can be imported (and the numerical core tested)
    without MNE installed or a network connection available.

    Parameters
    ----------
    subjects : list of int
        Subject indices in the age study (0-82).
    recording : tuple of int
        Which night(s) to fetch per subject; most subjects have two.
    data_dir : str, optional
        Where to cache the downloads. Defaults to MNE's data directory.

    Returns
    -------
    list of (subject_id, psg_path, hypnogram_path)
    """
    from mne.datasets.sleep_physionet.age import fetch_data  # lazy import

    pairs = fetch_data(
        subjects=subjects, recording=list(recording), path=data_dir, verbose=False
    )
    # MNE returns file pairs ordered as the cartesian product subject x
    # recording; reconstruct the subject id for each pair.
    out: list[tuple[int, str, str]] = []
    idx = 0
    for subj in subjects:
        for _ in recording:
            psg, hyp = pairs[idx]
            out.append((subj, psg, hyp))
            idx += 1
    return out


def epochs_from_raw(
    raw: object,
    annotations: object,
    channels: tuple[str, ...] = EEG_CHANNELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn an MNE ``Raw`` plus hypnogram annotations into epochs and labels.

    This is the annotation-driven epoching core, separated from file reading so
    it can be exercised on an in-memory recording in the test suite. The
    annotations are attached to the raw object (aligning signal and scoring via
    their shared recording clock), split into consecutive 30-second events, and
    cut into fixed-length epochs. Descriptions are mapped to the five-stage
    taxonomy (R&K stages 3 and 4 merged into N3); unscored and movement epochs
    are dropped, as is any trailing partial epoch. Signals are returned in
    microvolts.
    """
    import mne  # lazy import

    missing = [ch for ch in channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(
            f"requested channels {missing} not found; available EEG channels: "
            f"{[c for c in raw.ch_names if 'EEG' in c]}"
        )
    raw.pick(list(channels))
    raw.set_annotations(annotations, verbose=False)
    sfreq = raw.info["sfreq"]
    samples_per_epoch = int(round(EPOCH_DURATION_SEC * sfreq))

    # Give every scored description a distinct integer code, split each
    # annotation into 30-second events, then translate codes to stage labels.
    desc_to_code = {desc: i + 1 for i, desc in enumerate(ANNOTATION_TO_STAGE)}
    present = {
        d: c for d, c in desc_to_code.items() if d in set(annotations.description)
    }
    if not present:
        return np.empty((0, len(channels), samples_per_epoch)), np.empty(0, dtype=int)

    events, event_id = mne.events_from_annotations(
        raw, event_id=present, chunk_duration=EPOCH_DURATION_SEC, verbose=False
    )
    code_to_label = {
        desc_to_code[desc]: STAGE_TO_LABEL[stage]
        for desc, stage in ANNOTATION_TO_STAGE.items()
    }

    tmax = EPOCH_DURATION_SEC - 1.0 / sfreq
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=0.0,
        tmax=tmax,
        baseline=None,
        preload=True,
        verbose=False,
        on_missing="warn",
    )
    labels = np.array([code_to_label[c] for c in epochs.events[:, 2]], dtype=int)
    if len(labels) == 0:
        return np.empty((0, len(channels), samples_per_epoch)), labels
    data = epochs.get_data(units="uV")  # (n_epochs, n_channels, n_samples)
    return data, labels


def load_epochs_from_files(
    psg_path: str,
    hypnogram_path: str,
    channels: tuple[str, ...] = EEG_CHANNELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one PSG/hypnogram EDF pair into epochs and labels.

    Thin file-reading wrapper around :func:`epochs_from_raw`; see that function
    for how the alignment and epoching are done.
    """
    import mne  # lazy import

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    annotations = mne.read_annotations(hypnogram_path)
    return epochs_from_raw(raw, annotations, channels=channels)


def load_dataset(
    subjects: list[int],
    recording: tuple[int, ...] = (1,),
    data_dir: str | None = None,
    channels: tuple[str, ...] = EEG_CHANNELS,
    trim: bool = True,
) -> SleepDataset:
    """Load and concatenate real Sleep-EDF data for several subjects.

    This is the function to call when reproducing results on real data. It
    requires network access on first run to download the recordings.
    """
    file_pairs = fetch_sleep_edf(subjects, recording=recording, data_dir=data_dir)

    all_epochs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    for subject_id, psg, hyp in file_pairs:
        epochs, labels = load_epochs_from_files(psg, hyp, channels=channels)
        if trim:
            epochs, labels = trim_wake(epochs, labels)
        if len(labels) == 0:
            continue
        all_epochs.append(epochs)
        all_labels.append(labels)
        all_groups.append(np.full(len(labels), subject_id, dtype=int))

    return SleepDataset(
        epochs=np.concatenate(all_epochs),
        labels=np.concatenate(all_labels),
        groups=np.concatenate(all_groups),
        channel_names=tuple(channels),
    )


# ---------------------------------------------------------------------------
# Synthetic data (runs anywhere, used for tests / CI / demo)
# ---------------------------------------------------------------------------

# Per-stage spectral "templates": a list of (centre_frequency_Hz, amplitude)
# oscillatory components layered on 1/f-like background noise. The amplitudes
# encode the neurophysiology the model is meant to learn -- delta dominance in
# N3, spindle-band (sigma) energy in N2, alpha/beta in wake, and so on.
#
# Crucially, the templates deliberately *overlap*: N1 is a weak, mixed-frequency
# transitional stage that shares components with W, N2 and REM; N2 and N3 both
# carry delta; REM and N1 both carry theta. Combined with a substantial noise
# floor this reproduces the confusability structure of real sleep staging --
# most notably the poor separability of N1 -- so that the demonstration is not
# trivially easy. The values are illustrative, not fitted to data, and the
# generated signals are not a substitute for the Sleep-EDF recordings.
_STAGE_TEMPLATES: dict[str, list[tuple[float, float]]] = {
    "W": [(10.0, 0.90), (20.0, 0.70), (6.0, 0.20)],   # alpha + beta, some theta
    "N1": [(6.0, 0.45), (10.0, 0.35), (18.0, 0.15)],  # mixed & weak (hard stage)
    "N2": [(13.0, 0.55), (2.0, 0.45), (6.0, 0.25)],   # spindles + delta + theta
    "N3": [(1.5, 1.05), (3.0, 0.50), (13.0, 0.15)],   # slow waves, faint spindle
    "REM": [(6.5, 0.50), (18.0, 0.35), (9.0, 0.20)],  # theta + low-amp fast
}

# Rough population stage proportions, used to weight the transition model so
# the synthetic hypnograms carry realistic class imbalance (N2 dominant, N1
# scarce) -- which is exactly what stresses the imbalance handling.
_STAGE_PRIOR = {"W": 0.10, "N1": 0.07, "N2": 0.46, "N3": 0.17, "REM": 0.20}


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Approximate 1/f (pink) noise via cumulative white noise, normalised."""
    white = rng.standard_normal(n)
    pink = np.cumsum(white)
    pink -= pink.mean()
    std = pink.std()
    return pink / std if std > 0 else pink


# Which stages are realistically confusable with which. N1 -- the stage with
# the lowest human inter-scorer agreement -- is confusable with almost
# everything; N2/N3 share slow-wave content; REM shares theta with N1. Used to
# decide which neighbour an ambiguous epoch is blended toward.
_CONFUSABLE_WITH: dict[str, tuple[str, ...]] = {
    "W": ("N1",),
    "N1": ("W", "N2", "REM"),
    "N2": ("N1", "N3"),
    "N3": ("N2",),
    "REM": ("N1", "N2"),
}


def _synthesize_epoch(
    stage_weights: dict[str, float],
    n_channels: int,
    sfreq: float,
    rng: np.random.Generator,
    noise_level: float = 0.9,
) -> np.ndarray:
    """Generate one multi-channel epoch from a weighted blend of stages.

    ``stage_weights`` maps stage name to a non-negative weight (the weights
    need not sum to one). A pure epoch passes ``{stage: 1.0}``; an ambiguous,
    boundary-like epoch passes e.g. ``{"N1": 0.6, "N2": 0.4}`` so that its
    spectrum genuinely sits between two stages. ``noise_level`` sets the 1/f
    background amplitude relative to the oscillatory components.
    """
    n_samples = int(round(EPOCH_DURATION_SEC * sfreq))
    t = np.arange(n_samples) / sfreq
    out = np.empty((n_channels, n_samples))
    for ch in range(n_channels):
        signal = noise_level * _pink_noise(n_samples, rng)
        # Per-epoch amplitude scaling adds realistic within-stage variability,
        # so no stage is a fixed spectral stamp.
        epoch_gain = 0.75 + 0.5 * rng.random()
        for stage, weight in stage_weights.items():
            if weight <= 0:
                continue
            for freq, amp in _STAGE_TEMPLATES[stage]:
                phase = rng.uniform(0, 2 * np.pi)
                jitter = 1.0 + 0.05 * rng.standard_normal()  # slight drift
                signal += (
                    weight
                    * epoch_gain
                    * amp
                    * np.sin(2 * np.pi * freq * jitter * t + phase)
                )
        # microvolt-scale amplitude with a per-channel gain, matching the units
        # of the real recordings (which are loaded in uV).
        signal *= 20.0 * (0.8 + 0.4 * rng.random())
        out[ch] = signal
    return out


def _sample_hypnogram(
    n_epochs: int, rng: np.random.Generator
) -> list[str]:
    """Draw a temporally coherent stage sequence via a simple Markov chain.

    Transitions favour physiologically plausible progressions (descending
    W -> N1 -> N2 -> N3, ascending back through N2 to REM) while the stationary
    behaviour approximates the population stage proportions in ``_STAGE_PRIOR``.
    The point is a hypnogram that *looks* like a night's sleep when plotted,
    not a validated sleep model.
    """
    # Hand-tuned transition matrix over STAGES order (W, N1, N2, N3, REM).
    T = np.array(
        [
            [0.60, 0.30, 0.08, 0.00, 0.02],  # from W
            [0.15, 0.35, 0.45, 0.00, 0.05],  # from N1
            [0.03, 0.07, 0.70, 0.13, 0.07],  # from N2
            [0.01, 0.02, 0.25, 0.70, 0.02],  # from N3
            [0.06, 0.10, 0.24, 0.00, 0.60],  # from REM
        ]
    )
    idx = {s: i for i, s in enumerate(STAGES)}
    sequence: list[str] = ["W"]
    current = idx["W"]
    for _ in range(n_epochs - 1):
        current = rng.choice(len(STAGES), p=T[current])
        sequence.append(STAGES[current])
    return sequence


def generate_synthetic_dataset(
    n_subjects: int = 10,
    epochs_per_subject: int = 300,
    n_channels: int = 2,
    sfreq: float = SAMPLING_RATE_HZ,
    seed: int = RANDOM_SEED,
    noise_level: float = 2.2,
    ambiguous_fraction: float = 0.68,
) -> SleepDataset:
    """Create a labelled synthetic cohort with realistic stage imbalance.

    The returned dataset is drop-in compatible with everything downstream:
    feature extraction, subject-wise cross-validation and evaluation all treat
    it exactly as they would real recordings.

    ``ambiguous_fraction`` controls how often an epoch is synthesised as a
    spectral blend of its own stage and a confusable neighbour (see
    ``_CONFUSABLE_WITH``) while retaining its true label. This injects the
    genuine epoch-level ambiguity of real sleep scoring -- above all the poor
    separability of N1 -- so that a competent pipeline attains high but far
    from perfect accuracy, with a confusion structure that resembles the real
    task. The signals remain synthetic and are not a Sleep-EDF substitute.
    """
    master = np.random.default_rng(seed)

    all_epochs: list[np.ndarray] = []
    all_labels: list[int] = []
    all_groups: list[int] = []

    for subject_id in range(n_subjects):
        # Give every subject its own reproducible stream.
        rng = np.random.default_rng(master.integers(0, 2**31 - 1))
        hypnogram = _sample_hypnogram(epochs_per_subject, rng)
        for stage in hypnogram:
            neighbours = _CONFUSABLE_WITH[stage]
            if neighbours and rng.random() < ambiguous_fraction:
                # Blend toward a confusable neighbour; weight on the true stage
                # stays >= that on the neighbour, but only just, so some
                # epochs read as the neighbour and are misclassified.
                neighbour = neighbours[rng.integers(len(neighbours))]
                w_true = rng.uniform(0.45, 0.65)
                weights = {stage: w_true, neighbour: 1.0 - w_true}
            else:
                weights = {stage: 1.0}
            all_epochs.append(
                _synthesize_epoch(weights, n_channels, sfreq, rng, noise_level)
            )
            all_labels.append(STAGE_TO_LABEL[stage])
            all_groups.append(subject_id)

    channel_names = tuple(f"EEG ch{c}" for c in range(n_channels))
    return SleepDataset(
        epochs=np.stack(all_epochs),
        labels=np.asarray(all_labels, dtype=int),
        groups=np.asarray(all_groups, dtype=int),
        channel_names=channel_names,
    )
