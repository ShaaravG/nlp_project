import json
import os
import hashlib
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral
from sentence_transformers import SentenceTransformer

load_dotenv()
#load stuff

documents = []
corpus_hash = hashlib.sha256()

with open("./data/corpus.jsonl", "rb") as f:
    for line in f:
        corpus_hash.update(line)
        documents.append(json.loads(line))

if not documents:
    raise ValueError("The corpus is empty.")


#dense index
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def load_or_build_embeddings(model, documents, corpus_sha256,
                             cache_path=Path("./data/document_embeddings.npy")):
    metadata_path = cache_path.with_suffix(".meta.json")
    model_hash = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        model_hash.update(name.encode("utf-8"))
        model_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    expected_metadata = {
        "corpus_sha256": corpus_sha256,
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "model_sha256": model_hash.hexdigest(),
        "normalize_embeddings": True,
        "input_format": "title + space + text",
    }
    expected_shape = (len(documents), model.get_sentence_embedding_dimension())
    embeddings = None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata != expected_metadata:
            raise ValueError("Corpus or embedding settings changed")
        embeddings = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        if embeddings.shape != expected_shape or embeddings.dtype != np.float32:
            raise ValueError("Embedding cache has the wrong shape or dtype")
        print(f"Loaded cached document embeddings: {cache_path}")
        return embeddings
    except (OSError, ValueError, EOFError) as error:
        if isinstance(embeddings, np.memmap):
            embeddings._mmap.close()
        print(f"Building document embeddings (cache unavailable: {error})")

    document_texts = [doc["title"] + " " + doc["text"] for doc in documents]
    embeddings = model.encode_document(
        document_texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    temporary_path = cache_path.with_suffix(".tmp")
    with temporary_path.open("wb") as f:
        np.save(f, embeddings)
    temporary_path.replace(cache_path)
    temporary_metadata_path = metadata_path.with_suffix(".tmp")
    temporary_metadata_path.write_text(json.dumps(expected_metadata, indent=2), encoding="utf-8")
    temporary_metadata_path.replace(metadata_path)
    return embeddings


document_embeddings = load_or_build_embeddings(embedding_model, documents, corpus_hash.hexdigest())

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
baseline4_response = baseline4(query)
save_response_as_markdown(query, baseline4_response)
