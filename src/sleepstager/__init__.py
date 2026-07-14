"""Sleep-stage classification from single-channel EEG.

A compact, well-tested pipeline that scores 30-second epochs of
polysomnography into the five AASM sleep stages (W, N1, N2, N3, REM) using
interpretable spectral and time-domain features and a tree-ensemble
classifier, evaluated with subject-wise cross-validation.

See the module docstrings for details:
    * :mod:`sleepstager.config`    -- constants, bands, stage taxonomy
    * :mod:`sleepstager.data`      -- real Sleep-EDF loading + synthetic data
    * :mod:`sleepstager.features`  -- feature extraction
    * :mod:`sleepstager.model`     -- pipeline + subject-wise cross-validation
    * :mod:`sleepstager.smoothing` -- HMM/Viterbi temporal smoothing
    * :mod:`sleepstager.evaluate`  -- metrics and figures
"""

from __future__ import annotations

from . import config, data, evaluate, features, model, smoothing
from .data import (
    SleepDataset,
    generate_synthetic_dataset,
    load_dataset,
    trim_wake,
)
from .evaluate import compute_metrics, format_metrics
from .features import extract_features
from .model import (
    CrossValidationResult,
    build_pipeline,
    feature_importances,
    subject_cross_validate,
    train_final_model,
)
from .smoothing import smooth_predictions, viterbi_decode

__version__ = "0.1.0"

__all__ = [
    "config",
    "data",
    "features",
    "model",
    "smoothing",
    "evaluate",
    "SleepDataset",
    "load_dataset",
    "generate_synthetic_dataset",
    "trim_wake",
    "extract_features",
    "build_pipeline",
    "subject_cross_validate",
    "train_final_model",
    "feature_importances",
    "CrossValidationResult",
    "smooth_predictions",
    "viterbi_decode",
    "compute_metrics",
    "format_metrics",
]
