"""Evaluate one method on the first 1,000 HotpotQA validation questions.

Chat calls are not sent one at a time. Each unfinished question runs the real
method on its own thread. When every live question is waiting on its next
model call, those calls are uploaded as one Mistral batch job. Batch jobs do
not use the real-time request limit. Retrieval and hop order stay in the
method files.
"""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import string
import sys
import threading
import time
import types

from dotenv import load_dotenv
from mistralai.client import Mistral
from mistralai.client.chat import Chat
from mistralai.extra.utils.response_format import response_format_from_pydantic_model

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

POLL_SECONDS = 20
BATCH_ATTEMPTS = 3
TERMINAL_JOB_STATUSES = {
    "SUCCESS",
    "FAILED",
    "TIMEOUT_EXCEEDED",
    "CANCELLATION_REQUESTED",
    "CANCELLED",
}

METHODS = {
    "baseline1": {
        "description": "Baseline 1: direct prompt, no retrieval",
        "size": "API",
        "file": "baseline1.py",
        "function": "basic_prompt",
        "sources": ["baseline1.py"],
        "retrieval": None,
    },
    "baseline2": {
        "description": "Baseline 2: single BM25 retrieval and one prompt",
        "size": "API",
        "file": "baseline2.py",
        "function": "baseline2",
        "sources": ["baseline2.py", "retriever.py"],
        "retrieval": "bm25",
    },
    "baseline3": {
        "description": "Baseline 3: decomposition without query rewriting",
        "size": "API",
        "file": "baseline3.py",
        "function": "baseline3",
        "sources": ["baseline3.py", "retriever.py"],
        "retrieval": "bm25",
    },
    "baseline4": {
        "description": "Baseline 4: dense retrieval and one prompt",
        "size": "API",
        "file": "baseline4.py",
        "function": "baseline4",
        "sources": ["baseline4.py"],
        "retrieval": "corpus",
    },
    "main_method": {
        "description": "Main method: Decomposition + query rewriting + BM25",
        "size": "API",
        "file": "main_method.py",
        "function": "main_method",
        "sources": ["main_method.py", "retriever.py"],
        "retrieval": "bm25",
    },
    "ablation_single_retrieval": {
        "description": "Ablation: retrieve once, not once per sub-question",
        "size": "API",
        "file": "ablation_single_retrieval.py",
        "function": "ablation_single_retrieval",
        "sources": ["ablation_single_retrieval.py", "retriever.py"],
        "retrieval": "bm25",
    },
    "ablation_entity_rewrite": {
        "description": "Ablation: entity-only query rewriting",
        "size": "API",
        "file": "ablation_entity_rewrite.py",
        "function": "ablation_entity_rewrite",
        "sources": ["ablation_entity_rewrite.py", "retriever.py"],
        "retrieval": "bm25",
    },
}


class AnswerMessage:
    def __init__(self, content, parsed):
        self.content = content
        self.parsed = parsed


class AnswerChoice:
    def __init__(self, message):
        self.message = message


class AnswerResponse:
    """The fields the method files read from a chat response."""

    def __init__(self, content, parsed=None):
        self.choices = [AnswerChoice(AnswerMessage(content, parsed))]


class PendingCall:
    def __init__(self, model, messages, response_format, response_model):
        self.model = model
        self.messages = messages
        self.response_format = response_format
        self.response_model = response_model
        self.custom_id = None
        self.event = threading.Event()
        self.result = None
        self.error = None


class BatchBarrier:
    """Hold chat calls until every live question is blocked, then submit one job."""

    def __init__(self, client, poll_seconds=POLL_SECONDS):
        self.client = client
        self.poll_seconds = poll_seconds
        self._lock = threading.Lock()
        self._waiting = []
        self._inflight = 0
        self._flushing = False
        self._next_id = 0

    def arm(self, count):
        with self._lock:
            self._inflight = count

    def complete(self, model, messages, response_format=None, response_model=None):
        slot = PendingCall(model, messages, response_format, response_model)
        with self._lock:
            self._waiting.append(slot)
            batch = self._claim()
        if batch is not None:
            self._run_batch(batch)
        slot.event.wait()
        if slot.error is not None:
            raise slot.error
        return slot.result

    def leave(self):
        with self._lock:
            self._inflight -= 1
            batch = self._claim()
        if batch is not None:
            self._run_batch(batch)

    def _claim(self):
        if self._flushing or not self._waiting or len(self._waiting) != self._inflight:
            return None
        self._flushing = True
        batch = self._waiting
        self._waiting = []
        return batch

    def _run_batch(self, batch):
        try:
            self._execute(batch)
        except Exception as exc:
            for slot in batch:
                if slot.result is None and slot.error is None:
                    slot.error = exc
        finally:
            with self._lock:
                self._flushing = False
            for slot in batch:
                slot.event.set()

    def _execute(self, batch):
        pending = list(batch)
        last_error = None
        for attempt in range(1, BATCH_ATTEMPTS + 1):
            for index, slot in enumerate(pending):
                slot.custom_id = f"{self._next_id}-{attempt}-{index}"
            self._next_id += 1
            try:
                succeeded, failed = self._submit_and_collect(pending)
            except Exception as exc:
                last_error = exc
                print(f"Batch attempt {attempt}/{BATCH_ATTEMPTS} failed: {exc}", flush=True)
                continue
            still_pending = []
            for slot in pending:
                if slot.custom_id in succeeded:
                    try:
                        slot.result = build_answer(slot, succeeded[slot.custom_id])
                    except Exception as exc:
                        last_error = exc
                        print(f"Could not parse {slot.custom_id}: {exc}", flush=True)
                        still_pending.append(slot)
                else:
                    last_error = failed.get(slot.custom_id, RuntimeError("missing from batch output"))
                    still_pending.append(slot)
            pending = still_pending
            if not pending:
                return
            if attempt < BATCH_ATTEMPTS:
                print(
                    f"Retrying {len(pending)} failed request(s) "
                    f"(attempt {attempt}/{BATCH_ATTEMPTS}).",
                    flush=True,
                )
        for slot in pending:
            slot.error = last_error or RuntimeError("batch request failed")

    def _submit_and_collect(self, slots):
        grouped = defaultdict(list)
        for slot in slots:
            grouped[slot.model].append(slot)
        succeeded = {}
        failed = {}
        for model, group in grouped.items():
            ok, bad = self._run_job(model, group)
            succeeded.update(ok)
            failed.update(bad)
        return succeeded, failed

    def _run_job(self, model, slots):
        payload = "\n".join(batch_line(slot) for slot in slots).encode("utf-8")
        uploaded = self.client.files.upload(
            file={"file_name": "eval_batch.jsonl", "content": payload},
            purpose="batch",
        )
        job = self.client.batch.jobs.create(
            input_files=[uploaded.id],
            model=model,
            endpoint="/v1/chat/completions",
            metadata={"job_type": "eval"},
        )
        print(
            f"Submitted batch {job.id}: {len(slots)} request(s) for {model}.",
            flush=True,
        )
        while job.status not in TERMINAL_JOB_STATUSES:
            time.sleep(self.poll_seconds)
            job = self.client.batch.jobs.get(job_id=job.id)
            total = job.total_requests or len(slots)
            done = job.succeeded_requests + job.failed_requests
            print(
                f"Batch {job.id}: {job.status}, {done}/{total} finished, "
                f"{job.failed_requests} failed.",
                flush=True,
            )
        print(f"Batch {job.id} completed with status {job.status}.", flush=True)
        output_rows = read_jsonl_file(self.client, optional_file_id(job.output_file))
        error_rows = read_jsonl_file(self.client, optional_file_id(job.error_file))
        if not output_rows and not error_rows and job.status != "SUCCESS":
            raise RuntimeError(f"Batch {job.id} ended with status {job.status} and no results.")
        succeeded = {}
        failed = {}
        for custom_id, row in output_rows.items():
            try:
                succeeded[custom_id] = message_text(row)
            except Exception as exc:
                failed[custom_id] = exc
        for custom_id, row in error_rows.items():
            failed[custom_id] = RuntimeError(error_text(row))
        return succeeded, failed


def batch_line(slot):
    body = {"messages": serialise_messages(slot.messages)}
    if slot.response_format is not None:
        body["response_format"] = slot.response_format
    return json.dumps({"custom_id": slot.custom_id, "body": body}, ensure_ascii=False)


def serialise_messages(messages):
    serialised = []
    for message in messages:
        if isinstance(message, dict):
            serialised.append({"role": message["role"], "content": message["content"]})
        else:
            serialised.append({"role": message.role, "content": message.content})
    return serialised


def optional_file_id(value):
    if isinstance(value, str) and value:
        return value
    return None


def read_jsonl_file(client, file_id):
    if file_id is None:
        return {}
    response = client.files.download(file_id=file_id)
    try:
        payload = response.read()
    finally:
        close = getattr(response, "close", None)
        if close is not None:
            close()
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    rows = {}
    for line in payload.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[str(row["custom_id"])] = row
    return rows


def message_text(row):
    if row.get("error"):
        raise RuntimeError(row["error"])
    response = row.get("response") or {}
    if response.get("status_code") != 200:
        raise RuntimeError(error_text(row))
    content = response["body"]["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, dict) and chunk.get("text"):
                parts.append(chunk["text"])
        return "".join(parts)
    raise TypeError(f"Unexpected message content type: {type(content).__name__}")


def error_text(row):
    response = row.get("response") or {}
    body = response.get("body", row.get("error"))
    if isinstance(body, str):
        return body
    return json.dumps(body, ensure_ascii=False)


def build_answer(slot, content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned an empty answer.")
    parsed = None
    if slot.response_model is not None:
        parsed = slot.response_model.model_validate(json.loads(content))
    return AnswerResponse(content, parsed)


def install_batch_transport(barrier):
    def complete(self, *, model, messages, response_format=None, **kwargs):
        del self, kwargs
        return barrier.complete(model, messages, response_format, None)

    def parse(self, response_format, **kwargs):
        del self
        schema = response_format_from_pydantic_model(response_format)
        return barrier.complete(
            kwargs["model"],
            kwargs["messages"],
            schema,
            response_format,
        )

    Chat.complete = complete
    Chat.parse = parse


def lock_bm25_retrieval():
    import retriever

    original = retriever.retrieve_documents
    lock = threading.Lock()

    def locked_retrieve_documents(*args, **kwargs):
        with lock:
            return original(*args, **kwargs)

    retriever.retrieve_documents = locked_retrieve_documents


def load_generator(spec, method_name):
    """Load the answer function and skip the demo call at the bottom of the file."""
    path = PROJECT_DIR / spec["file"]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"query", "question"}
            for target in node.targets
        ):
            tree.body = tree.body[:index]
            break
    else:
        raise RuntimeError(f"Cannot locate the demo boundary in {spec['file']}.")
    module = types.ModuleType(f"_evaluation_{method_name}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    if not hasattr(module, spec["function"]):
        raise RuntimeError(f"{spec['file']} has no {spec['function']} function.")
    return getattr(module, spec["function"])


def load_hotpot_scores():
    """Load HotpotQA scorers without importing the official script's CLI dependencies."""
    source = Path(__file__).resolve().parent / "hotpot_evaluate_v1.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"normalize_answer", "f1_score", "exact_match_score"}
    ]
    namespace = {"re": re, "string": string, "Counter": Counter}
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace["f1_score"], namespace["exact_match_score"]


def retrieval_files(kind):
    if kind == "bm25":
        paths = [
            PROJECT_DIR / "data" / "corpus.jsonl",
            *sorted((PROJECT_DIR / "data" / "bm25_index").rglob("*")),
        ]
    elif kind == "corpus":
        paths = [PROJECT_DIR / "data" / "corpus.jsonl"]
    else:
        paths = []
    return {
        str(path.relative_to(PROJECT_DIR)): [path.stat().st_size, path.stat().st_mtime_ns]
        for path in paths
        if path.is_file()
    }


def write_checkpoint(path, metadata, results):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps({"metadata": metadata, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def run_questions(generate, pending, all_results, barrier, answer_key, checkpoint_path, metadata):
    failures = []
    failure_lock = threading.Lock()
    checkpoint_lock = threading.Lock()
    finished = {"count": 0}
    total = len(pending)

    def worker(result):
        try:
            answer = generate(result["question"])
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("The method returned an empty or non-text answer.")
            with checkpoint_lock:
                result[answer_key] = answer
                write_checkpoint(checkpoint_path, metadata, all_results)
                finished["count"] += 1
                count = finished["count"]
            print(f"Finished {count}/{total}: {result['id']}", flush=True)
        except Exception as exc:
            with failure_lock:
                failures.append((result["id"], exc))
            print(f"Failed {result['id']}: {exc}", flush=True)
        finally:
            barrier.leave()

    barrier.arm(total)
    threads = []
    for result in pending:
        thread = threading.Thread(target=worker, args=(result,), name=str(result["id"]))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    return failures


def prepare_metric_models():
    import nltk
    from evaluate import load
    from sentence_transformers import SentenceTransformer

    for resource in ("tokenizers/punkt", "corpora/wordnet", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource.split("/")[-1])

    rouge = meteor = bleurt = None
    for metric_name, config in (("rouge", None), ("meteor", None), ("bleurt", "bleurt-base-128")):
        try:
            loaded = load(metric_name, config) if config else load(metric_name)
        except Exception as exc:
            print(f"{metric_name} unavailable (will be saved as NaN): {exc}")
            loaded = None
        if metric_name == "rouge":
            rouge = loaded
        elif metric_name == "meteor":
            meteor = loaded
        else:
            bleurt = loaded

    print("Loading SentenceBERT model...")
    sentence_bert_model = SentenceTransformer("all-MiniLM-L6-v2")
    print("SentenceBERT model loaded.")
    return rouge, meteor, bleurt, sentence_bert_model


def evaluate_model_answers(results, model_key, description, hotpot_f1, exact_match_score):
    import numpy as np
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from sklearn.metrics.pairwise import cosine_similarity

    rouge, meteor, bleurt, sentence_bert_model = prepare_metric_models()
    predictions = [result[f"{model_key}_answer"] for result in results]
    references = [result["reference_answer"] for result in results]

    rouge_scores = {"rouge1": float("nan"), "rouge2": float("nan"), "rougeL": float("nan")}
    if rouge is not None:
        rouge_scores = rouge.compute(predictions=predictions, references=references)

    smoothing = SmoothingFunction().method1
    bleu_scores = [
        sentence_bleu([reference.split()], prediction.split(), smoothing_function=smoothing)
        for prediction, reference in zip(predictions, references)
    ]

    try:
        meteor_score = meteor.compute(predictions=predictions, references=references)["meteor"]
    except Exception as exc:
        print(f"METEOR calculation failed for {model_key}: {exc}")
        meteor_score = float("nan")

    try:
        bleurt_score = float(np.mean(bleurt.compute(predictions=predictions, references=references)["scores"]))
    except Exception as exc:
        print(f"BLEURT calculation failed for {model_key}: {exc}")
        bleurt_score = float("nan")

    token_f1_scores = []
    precisions = []
    recalls = []
    for prediction, reference in zip(predictions, references):
        f1, precision, recall = hotpot_f1(prediction, reference)
        token_f1_scores.append(f1)
        precisions.append(precision)
        recalls.append(recall)

    try:
        embeddings_prediction = sentence_bert_model.encode(predictions)
        embeddings_reference = sentence_bert_model.encode(references)
        similarities = [
            cosine_similarity([prediction_embedding], [reference_embedding])[0][0]
            for prediction_embedding, reference_embedding in zip(embeddings_prediction, embeddings_reference)
        ]
        sentence_bert_score = float(np.mean(similarities))
    except Exception as exc:
        print(f"SentenceBERT calculation failed: {exc}")
        sentence_bert_score = float("nan")

    return {
        "model": model_key,
        "model_name": description,
        "exact_match": float(np.mean([
            exact_match_score(prediction, reference)
            for prediction, reference in zip(predictions, references)
        ])),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "token_f1": float(np.mean(token_f1_scores)),
        "rouge_1": rouge_scores["rouge1"],
        "rouge_2": rouge_scores["rouge2"],
        "rouge_l": rouge_scores["rougeL"],
        "bleu": float(np.mean(bleu_scores)),
        "meteor": meteor_score,
        "bleurt": bleurt_score,
        "sentence_bert": sentence_bert_score,
    }


def write_comparison_table(evaluation, description, size, question_count, output_dir):
    import pandas as pd

    metric_display_names = {
        "exact_match": "Exact Match",
        "precision": "Precision",
        "recall": "Recall",
        "token_f1": "Token F1",
        "rouge_1": "ROUGE-1",
        "rouge_2": "ROUGE-2",
        "rouge_l": "ROUGE-L",
        "bleu": "BLEU",
        "meteor": "METEOR",
        "bleurt": "BLEURT",
        "sentence_bert": "SentenceBERT",
    }
    print("\nComprehensive Automatic Evaluation Results:")
    print("=" * 90)
    for metric, label in metric_display_names.items():
        print(f"\n{label}:")
        print(f"  {description}: {evaluation[metric]:.4f}")

    comparison = pd.DataFrame([{
        "Model": description,
        "Size": size,
        "Questions": question_count,
        "Exact Match": evaluation["exact_match"],
        "Precision": evaluation["precision"],
        "Recall": evaluation["recall"],
        "Token F1": evaluation["token_f1"],
        "ROUGE-1": evaluation["rouge_1"],
        "ROUGE-2": evaluation["rouge_2"],
        "ROUGE-L": evaluation["rouge_l"],
        "BLEU": evaluation["bleu"],
        "METEOR": evaluation["meteor"],
        "BLEURT": evaluation["bleurt"],
        "SentenceBERT": evaluation["sentence_bert"],
    }])
    print("\nComprehensive Evaluation Table:")
    print("=" * 90)
    print(comparison.to_string(index=False))
    table_path = output_dir / "comparison.csv"
    comparison.to_csv(table_path, index=False)
    print(f"\nFull evaluation table saved to: {table_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate one method on HotpotQA with Mistral batch jobs."
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=list(METHODS),
        help="baseline1-4, main_method, ablation_single_retrieval, or ablation_entity_rewrite",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Local dataset saved with save_to_disk. Omit to download the HotpotQA fullwiki split.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "dev"],
        default="validation",
        help="HotpotQA split. validation is the dev set; 'dev' is an alias.",
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None):
    from datasets import load_dataset, load_from_disk

    args = build_parser().parse_args(argv)
    if args.limit < 1:
        build_parser().error("--limit must be at least 1")
    if args.split == "dev":
        args.split = "validation"
    if args.dataset_dir is not None:
        args.dataset_dir = args.dataset_dir.resolve()
    output_dir = (
        args.output_dir or PROJECT_DIR / "outputs" / f"{args.method}_{args.split}_{args.limit}"
    ).resolve()
    os.chdir(PROJECT_DIR)
    load_dotenv()

    method = METHODS[args.method]
    answer_key = f"{args.method}_answer"
    if args.dataset_dir is not None:
        dataset = load_from_disk(str(args.dataset_dir))[args.split]
    else:
        print(f"Downloading HotpotQA fullwiki {args.split} split (cached after the first run)...")
        dataset = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=args.split)
    if len(dataset) < args.limit:
        raise ValueError(f"{args.split} contains only {len(dataset)} questions; requested {args.limit}.")
    dataset = dataset.select(range(args.limit))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "predictions.json"
    metadata = {
        "dataset": str(args.dataset_dir) if args.dataset_dir is not None else "hotpotqa/hotpot_qa:fullwiki",
        "fingerprint": dataset._fingerprint,
        "split": args.split,
        "question_ids": list(dataset["id"]),
        "sources": {
            name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest()
            for name in method["sources"]
        },
        "retrieval_files": retrieval_files(method["retrieval"]),
    }
    results = [
        {"id": row["id"], "question": row["question"], "reference_answer": row["answer"]}
        for row in dataset
    ]
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata:
            raise ValueError("Checkpoint inputs changed. Choose a new --output-dir.")
        results = saved["results"]

    missing = [result for result in results if answer_key not in result]
    if missing:
        if method["retrieval"] == "bm25":
            lock_bm25_retrieval()
        barrier = BatchBarrier(Mistral(api_key=os.getenv("MISTRAL_API_KEY")))
        install_batch_transport(barrier)
        generate = load_generator(method, args.method)
        print(f"{method['description']}: {len(missing)} remaining questions.", flush=True)
        failures = run_questions(
            generate, missing, results, barrier, answer_key, checkpoint_path, metadata
        )
        if failures:
            print(f"{len(failures)} question(s) failed. Fix them and rerun to resume.", flush=True)
            for question_id, exc in failures:
                print(f"  {question_id}: {exc}", flush=True)
            return 1

    unanswered = [result["id"] for result in results if answer_key not in result]
    if unanswered:
        raise RuntimeError(f"{len(unanswered)} questions still have no answer.")

    print(f"Computing automatic evaluation metrics for {method['description']}...")
    hotpot_f1, exact_match_score = load_hotpot_scores()
    evaluation = evaluate_model_answers(results, args.method, method["description"], hotpot_f1, exact_match_score)
    write_comparison_table(evaluation, method["description"], method["size"], len(results), output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
