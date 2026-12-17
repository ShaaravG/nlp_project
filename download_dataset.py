"""Download the HotpotQA distractor train and validation splits."""

import argparse
from pathlib import Path

from datasets import load_dataset


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "data" / "hotpotqa")
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error(f"Output location is not an empty directory: {output_dir.resolve()}")

    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", revision=DATASET_REVISION)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))
    print(f"Saved {len(dataset['train'])} train and {len(dataset['validation'])} Dev examples to {output_dir}")


if __name__ == "__main__":
    main()
