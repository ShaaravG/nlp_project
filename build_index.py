# run this to build the bm25 index

import json
import bm25s
import argparse
from pathlib import Path

data_dir = Path(__file__).resolve().parent / "data"
parser = argparse.ArgumentParser(description="Build the BM25 index.")
parser.add_argument("--corpus", type=Path, default=data_dir / "corpus.jsonl")
parser.add_argument("--output-dir", type=Path, default=data_dir / "bm25_index")
args = parser.parse_args()

documents = []

with open(args.corpus, "r", encoding="utf-8") as f:
    for line in f:
        document = json.loads(line)
        documents.append(document)

document_texts = []



for doc in documents:
    tempstring = doc["title"] + " " + doc["text"]
    document_texts.append(tempstring)

del documents

corpus_tokens = bm25s.tokenize(document_texts)

del document_texts
retriever = bm25s.BM25()
retriever.index(corpus_tokens)

retriever.save(str(args.output_dir))



