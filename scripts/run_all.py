"""Reproduce every result from the raw CSVs with one command.

    python scripts/run_all.py            full data (~20 minutes on a 10-core laptop)
    python scripts/run_all.py --sample   quick run on config.yaml sample_size recipes (~2 minutes);
                                         writes *_sample files and skips the app data

Needs data/raw/RAW_recipes.csv and data/raw/RAW_interactions.csv (see README.md).
"""

import argparse
import subprocess
import sys
import time

from cookproc.utils import PROJECT_ROOT

FULL = [
    "scripts/01_prepare_data.py",
    "scripts/02_extract_actions.py",
    "eval/evaluate_extraction.py",
    "eval/no_action_chunks.py",
    "scripts/03_build_fingerprints.py",
    "scripts/04_cuisine_analysis.py",
    "scripts/05_complexity.py",
    "scripts/06_build_app_data.py",
]
SAMPLE = [  # same pipeline on the sample; evaluation and app data always use the full outputs, so skipped
    "scripts/01_prepare_data.py",
    "scripts/02_extract_actions.py --sample",
    "scripts/03_build_fingerprints.py --sample",
    "scripts/04_cuisine_analysis.py --sample",
    "scripts/05_complexity.py --sample",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    for command in (SAMPLE if args.sample else FULL):
        print(f"\n===== {command} =====", flush=True)
        start = time.time()
        result = subprocess.run([sys.executable, *command.split()], cwd=PROJECT_ROOT)
        if result.returncode != 0:
            sys.exit(f"FAILED: {command}")
        print(f"----- done in {time.time() - start:.0f} s", flush=True)
    print("\nAll steps finished.")


if __name__ == "__main__":
    main()
