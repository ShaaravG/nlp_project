import json
from pathlib import Path

import bm25s

DATA_DIR = Path(__file__).resolve().parent / "data"

retriever = bm25s.BM25.load(str(DATA_DIR / "bm25_index"), mmap=True)

documents = []

with (DATA_DIR / "corpus.jsonl").open(encoding="utf-8") as f:
    for line in f:
        documents.append(json.loads(line))


def retrieve_documents(query, k):
    
    query_tokens = bm25s.tokenize(query)

    results, scores = retriever.retrieve(query_tokens, k=k)
    
    matching_docs = []
    for doc_index, score in zip(results[0], scores[0]):
        doc = documents[doc_index]

        tempdict = {
            "id": int(doc_index),
            "title": doc["title"],
            "text": doc["text"],
            "sentences": doc["sentences"],
            "score": float(score)
        }

        matching_docs.append(tempdict)

    return matching_docs


if __name__ == "__main__":
    results = retrieve_documents("When was Echosmith formed?", 5)

    for doc in results:
        print(doc["title"], doc["score"])
