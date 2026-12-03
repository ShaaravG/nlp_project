# run this to build the bm25 index

import json
import bm25s

documents = []

with open("./data/corpus.jsonl", "r", encoding="utf-8") as f:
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

retriever.save("./data/bm25_index")



