"""Download HotpotQA for build_corpus.py."""

import argparse
from pathlib import Path

from datasets import load_dataset


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_dir / "hotpotqa",
        help="Where to save the dataset (default: data/hotpotqa).",
    )
    output_dir = parser.parse_args().output_dir

    if output_dir.exists():
        if not output_dir.is_dir():
            parser.error(f"Output path is not a directory: {output_dir.resolve()}")
        if any(output_dir.iterdir()):
            parser.error(f"Output directory is not empty: {output_dir.resolve()}")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "distractor",
        revision="1908d6afbbead072334abe2965f91bd2709910ab",
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))

    print(f"Saved dataset to: {output_dir.resolve()}")
    print(f"Training questions: {len(dataset['train'])}")
    print(f"Validation (Dev) questions: {len(dataset['validation'])}")


if __name__ == "__main__":
    main()
