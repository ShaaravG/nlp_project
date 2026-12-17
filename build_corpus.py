# run this to build the corpus (corpus.jsonl)

from datasets import load_from_disk
from tqdm import tqdm
import json
import argparse
from pathlib import Path

data_dir = Path(__file__).resolve().parent / "data"
parser = argparse.ArgumentParser(description="Build the HotpotQA retrieval corpus.")
parser.add_argument("--dataset-dir", type=Path, default=data_dir / "hotpotqa")
parser.add_argument("--output", type=Path, default=data_dir / "corpus.jsonl")
args = parser.parse_args()

dataset = load_from_disk(str(args.dataset_dir))

train = dataset["train"]
validation = dataset["validation"]
corpus = []
seen = set()
total_documents = 0

for split in [train, validation]:
    for example in tqdm(split):
        titles = example["context"]["title"]
        sentences = example["context"]["sentences"]

        for title, sentence_list in zip(titles, sentences):
            
            joint_setence = "".join(sentence_list)

        

            key = (title, joint_setence)

            if key not in seen:
                dictionary = {
                    "id": len(corpus),
                    "title": title,
                    "text": joint_setence,
                    "sentences": sentence_list
                }

                corpus.append(dictionary)
                seen.add(key)

            total_documents += 1

print(f"Total questions: {len(train) + len(validation)}")
print(f"Total documents: {total_documents}")
print(f"Unique documents: {len(corpus)}")
print(f"Duplicates removed: {total_documents - len(corpus)}")

args.output.parent.mkdir(parents=True, exist_ok=True)
with open(args.output, "w", encoding="utf-8") as f:
    for document in corpus:
        f.write(json.dumps(document, ensure_ascii=False) + "\n")
