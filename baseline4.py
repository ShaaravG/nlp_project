import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral
from sentence_transformers import SentenceTransformer

load_dotenv()
#load stuff

documents = []

with (Path(__file__).resolve().parent / "data" / "corpus.jsonl").open(encoding="utf-8") as f:
    for line in f:
        documents.append(json.loads(line))

if not documents:
    raise ValueError("The corpus is empty.")


#dense index
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

document_texts = [
    doc["title"] + " " + doc["text"]
    for doc in documents
]

document_embeddings = embedding_model.encode_document(
    document_texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)


def retrieve_documents(query, k):
    if k < 1:
        raise ValueError("k must be at least 1.")

    query_embedding = embedding_model.encode_query(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    scores = document_embeddings @ query_embedding

    top_indices = np.argsort(-scores)[:k]

    matching_docs = []

    for doc_index in top_indices:
        doc = documents[int(doc_index)]

        matching_docs.append({
            "id": int(doc_index),
            "title": doc["title"],
            "text": doc["text"],
            "sentences": doc["sentences"],
            "score": float(scores[doc_index]),
        })

    return matching_docs


def save_response_as_markdown(question: str, api_response: str) -> Path:
    MARKDOWN_FILE = "./outputs/baseline4.md"
    path = Path(MARKDOWN_FILE)

    content = (
        f"# Question\n\n{question}\n\n"
        f"## Answer\n\n{api_response}\n"
    )

    path.write_text(content, encoding="utf-8")
    return path


def build_context(documents):
    tempstring = ""

    for i, doc in enumerate(documents):
        tempstring += (
            f"Document {i + 1}\n"
            f"Title: {doc['title']}\n"
            f"Text: {doc['text']}\n\n"
        )

    return tempstring


def baseline4(query):
    documents = retrieve_documents(query, 5)
    context = build_context(documents)

    prompt = f"""
    Instructions

    Answer the question using the provided documents. Give a concise answer without additional explanation.

    Context
    {context}


    Question
    {query}
    """

    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    )

    return response.choices[0].message.content


query = "When was Echosmith formed?"

if __name__ == "__main__":
    baseline4_response = baseline4(query)
    save_response_as_markdown(query, baseline4_response)
