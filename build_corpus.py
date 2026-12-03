# run this to build the corpus (corpus.jsonl)

from datasets import load_from_disk
from tqdm import tqdm
import json

dataset = load_from_disk("/data/hotpotqa")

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

with open("./data/corpus.jsonl", "w", encoding="utf-8") as f:
    for document in corpus:
        f.write(json.dumps(document, ensure_ascii=False) + "\n")
