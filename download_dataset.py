"""Download HotpotQA for build_corpus.py.

Install the dependency with: python -m pip install datasets
Run with: python download_dataset.py
"""

import argparse
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="/data/hotpotqa",
        help="Save location (default matches build_corpus.py: /data/hotpotqa).",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {output_dir.resolve()}")

    # The distractor configuration contains train and validation (Dev).
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor")
    dataset.save_to_disk(str(output_dir))

    print(f"Saved dataset to: {output_dir.resolve()}")
    print(f"Training questions: {len(dataset['train'])}")
    print(f"Validation (Dev) questions: {len(dataset['validation'])}")
    print("Ready to load with datasets.load_from_disk().")


if __name__ == "__main__":
    main()
