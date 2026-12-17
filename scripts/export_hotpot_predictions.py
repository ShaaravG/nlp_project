"""Export answers from a run checkpoint for the HotpotQA scorer."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the run's predictions.json")
    parser.add_argument("gold", type=Path, help="Path to the matching gold file")
    parser.add_argument("--method", required=True, help="Method name, such as baseline1")
    args = parser.parse_args()

    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("results"), list):
        parser.error("The checkpoint has no results list.")

    rows = checkpoint["results"]
    gold_ids = {row["_id"] for row in gold}
    answer_key = f"{args.method}_answer"
    answers = {}

    for row in rows:
        question_id = row["id"]
        if question_id in answers:
            parser.error(f"Duplicate checkpoint question ID: {question_id}")
        answer = row.get(answer_key)
        if not isinstance(answer, str) or not answer.strip():
            parser.error(f"Missing or empty {answer_key} for question {question_id}")
        answers[question_id] = answer

    if len(gold_ids) != len(gold) or answers.keys() != gold_ids:
        parser.error("Question IDs in the checkpoint and gold file do not match.")

    output = args.checkpoint.with_name("hotpot_predictions.json")
    if output.resolve() in {args.checkpoint.resolve(), args.gold.resolve()}:
        parser.error("The output path must differ from the checkpoint and gold paths.")

    # The runs predict answers only.
    predictions = {
        "answer": answers,
        "sp": {question_id: [] for question_id in answers},
    }
    with output.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=True, indent=2)
        file.write("\n")
    print(f"Exported {len(answers)} answers to {output}")


if __name__ == "__main__":
    main()
