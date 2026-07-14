#!/usr/bin/env python
"""Pre-download Sleep-EDF Expanded recordings from PhysioNet.

Fetches the PSG and hypnogram files for a set of subjects so that a later
``run_pipeline.py`` invocation runs offline. Requires network access.

Example
-------
    python scripts/download_data.py --subjects 0 1 2 3 4 --data-dir data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sleepstager.data import fetch_sleep_edf  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="subject indices in the age study (0-82)",
    )
    parser.add_argument(
        "--recording",
        type=int,
        nargs="+",
        default=[1],
        help="which night(s) to fetch per subject",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args(argv)

    print(f"Fetching Sleep-EDF for subjects {args.subjects} ...")
    pairs = fetch_sleep_edf(
        args.subjects, recording=tuple(args.recording), data_dir=args.data_dir
    )
    for subject_id, psg, hyp in pairs:
        print(f"  subject {subject_id:>3}: {Path(psg).name}  +  {Path(hyp).name}")
    print(f"Downloaded {len(pairs)} recording(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
