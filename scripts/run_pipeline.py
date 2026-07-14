#!/usr/bin/env python
"""End-to-end sleep-staging pipeline.

Runs the full flow -- load data, extract features, cross-validate by subject,
report metrics, and write figures -- from a single command.

Examples
--------
Synthetic demonstration (no download, runs anywhere)::

    python scripts/run_pipeline.py --synthetic --subjects 10

Real Sleep-EDF data (downloads on first run)::

    python scripts/run_pipeline.py --subjects 0 1 2 3 4 --classifier random_forest

The ``--synthetic`` flag swaps in fabricated, physiologically-shaped signals
so the pipeline can be exercised without network access; the resulting numbers
describe that synthetic cohort, not the real Sleep-EDF benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Make the src/ package importable when run from a checkout without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sleepstager import (  # noqa: E402
    compute_metrics,
    extract_features,
    feature_importances,
    format_metrics,
    subject_cross_validate,
    train_final_model,
)
from sleepstager.data import (  # noqa: E402
    generate_synthetic_dataset,
    load_dataset,
)
from sleepstager.evaluate import (  # noqa: E402
    format_comparison,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_hypnogram,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_argument_group("data source")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="use fabricated signals instead of downloading Sleep-EDF",
    )
    source.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="subject indices (real data) or subject count (with --synthetic)",
    )
    source.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="cache directory for downloaded recordings",
    )

    model_grp = p.add_argument_group("model")
    model_grp.add_argument(
        "--classifier",
        choices=["random_forest", "hist_gradient_boosting"],
        default="random_forest",
    )
    model_grp.add_argument("--n-splits", type=int, default=5)
    model_grp.add_argument("--seed", type=int, default=1234)

    out = p.add_argument_group("output")
    out.add_argument("--output-dir", type=str, default="figures")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng_note = f"(seed={args.seed})"

    # ----- 1. Load data --------------------------------------------------
    if args.synthetic:
        n_subjects = args.subjects[0] if args.subjects else 10
        print(f"[1/5] Generating synthetic cohort: {n_subjects} subjects {rng_note}")
        dataset = generate_synthetic_dataset(n_subjects=n_subjects, seed=args.seed)
    else:
        subjects = args.subjects if args.subjects else [0, 1, 2, 3, 4]
        print(f"[1/5] Loading Sleep-EDF subjects {subjects} (downloads if needed)")
        dataset = load_dataset(subjects=subjects, data_dir=args.data_dir)

    print(
        f"      {dataset.n_epochs} epochs, {dataset.n_subjects} subjects, "
        f"channels={dataset.channel_names}"
    )

    # ----- 2. Extract features ------------------------------------------
    print("[2/5] Extracting features")
    t0 = time.time()
    features, names = extract_features(dataset.epochs, dataset.channel_names)
    print(f"      {features.shape[1]} features in {time.time() - t0:.1f}s")

    # ----- 3. Subject-wise cross-validation -----------------------------
    print(f"[3/5] Subject-wise cross-validation ({args.classifier})")
    cv = subject_cross_validate(
        features,
        dataset.labels,
        dataset.groups,
        classifier=args.classifier,
        n_splits=args.n_splits,
        random_state=args.seed,
    )
    metrics = compute_metrics(cv.y_true, cv.y_pred)
    metrics_smoothed = compute_metrics(cv.y_true, cv.y_pred_smoothed)
    print()
    print("Per-epoch model (out-of-fold):")
    print(format_metrics(metrics))
    print()
    print("Effect of temporal (HMM/Viterbi) smoothing:")
    print(format_comparison(metrics, metrics_smoothed))
    print()

    # ----- 4. Final model + importances ---------------------------------
    print("[4/5] Fitting final model on all subjects for interpretation")
    final = train_final_model(
        features, dataset.labels, classifier=args.classifier, random_state=args.seed
    )
    ranked = feature_importances(final, names)

    # ----- 5. Figures + metrics dump ------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[5/5] Writing figures and metrics to {out_dir}/")

    # Figures show the final system output, i.e. the smoothed predictions.
    plot_confusion_matrix(
        cv.y_true, cv.y_pred_smoothed, out_dir / "confusion_matrix.png"
    )
    plot_feature_importances(ranked, out_dir / "feature_importances.png")
    plot_class_distribution(dataset.labels, out_dir / "class_distribution.png")

    # Hypnogram for one held-out subject, in temporal order.
    first_subject = dataset.groups[0]
    mask = dataset.groups == first_subject
    plot_hypnogram(
        cv.y_true[mask],
        cv.y_pred_smoothed[mask],
        out_dir / "hypnogram.png",
        title=f"Hypnogram: expert vs. predicted (subject {int(first_subject)})",
    )

    metrics_out = {
        "source": "synthetic" if args.synthetic else "sleep-edf",
        "classifier": args.classifier,
        "n_epochs": int(dataset.n_epochs),
        "n_subjects": int(dataset.n_subjects),
        "n_features": int(features.shape[1]),
        "n_folds": cv.n_folds,
        "metrics_per_epoch": {k: v for k, v in metrics.items() if k != "per_class"},
        "metrics_smoothed": {
            k: v for k, v in metrics_smoothed.items() if k != "per_class"
        },
        "per_class_per_epoch": metrics["per_class"],
        "per_class_smoothed": metrics_smoothed["per_class"],
        "top_features": ranked[:15],
    }
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(metrics_out, fh, indent=2)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
