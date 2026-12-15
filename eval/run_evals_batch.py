"""Evaluate one method on HotpotQA, sending model calls through the Mistral batch API.

The answer functions are loaded unchanged from the method files. chat.complete and
chat.parse still run that code. Each call waits until every in-flight question is
blocked on the model, and that wave is submitted as one batch job. Later hops stay
in later waves, because their prompts are built from the earlier replies.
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
from typing import Any, Callable, Dict, List, Optional

from datasets import load_dataset, load_from_disk
from dotenv import load_dotenv
from evaluate import load
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from mistralai.client import Mistral
from mistralai.client.chat import Chat
from mistralai.client.models.chatcompletionresponse import ChatCompletionResponse
from mistralai.client.types import UNSET
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

METHODS = {
    'baseline1': {
        'description': 'Baseline 1: direct prompt, no retrieval',
        'size': 'API',
        'file': 'baseline1.py',
        'function': 'basic_prompt',
        'sources': ['baseline1.py'],
        'retrieval': None,
    },
    'baseline2': {
        'description': 'Baseline 2: single BM25 retrieval and one prompt',
        'size': 'API',
        'file': 'baseline2.py',
        'function': 'baseline2',
        'sources': ['baseline2.py', 'retriever.py'],
        'retrieval': 'bm25',
    },
    'baseline3': {
        'description': 'Baseline 3: decomposition without query rewriting',
        'size': 'API',
        'file': 'baseline3.py',
        'function': 'baseline3',
        'sources': ['baseline3.py', 'retriever.py'],
        'retrieval': 'bm25',
    },
    'baseline4': {
        'description': 'Baseline 4: dense retrieval and one prompt',
        'size': 'API',
        'file': 'baseline4.py',
        'function': 'baseline4',
        'sources': ['baseline4.py'],
        'retrieval': 'corpus',
    },
    'main_method': {
        'description': 'Main method: Decomposition + query rewriting + BM25',
        'size': 'API',
        'file': 'main_method.py',
        'function': 'main_method',
        'sources': ['main_method.py', 'retriever.py'],
        'retrieval': 'bm25',
    },
    'ablation_single_retrieval': {
        'description': 'Ablation: retrieve once, not once per sub-question',
        'size': 'API',
        'file': 'ablation_single_retrieval.py',
        'function': 'ablation_single_retrieval',
        'sources': ['ablation_single_retrieval.py', 'retriever.py'],
        'retrieval': 'bm25',
    },
    'ablation_entity_rewrite': {
        'description': 'Ablation: entity-only query rewriting',
        'size': 'API',
        'file': 'ablation_entity_rewrite.py',
        'function': 'ablation_entity_rewrite',
        'sources': ['ablation_entity_rewrite.py', 'retriever.py'],
        'retrieval': 'bm25',
    },
}

BATCH_ATTEMPTS = 3
POLL_SECONDS = 15
REQUEST_KEYS_OMITTED = {'model', 'retries', 'server_url', 'timeout_ms', 'http_headers', 'stream'}
question_context = threading.local()


def _load_hotpot_scores():
    """Load HotpotQA scorers without importing the official script's CLI dependencies."""
    source = Path(__file__).resolve().parent / 'hotpot_evaluate_v1.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in {'normalize_answer', 'f1_score', 'exact_match_score'}]
    namespace = {'re': re, 'string': string, 'Counter': Counter}
    exec(compile(tree, str(source), 'exec'), namespace)
    return namespace['f1_score'], namespace['exact_match_score']


def is_unset(value) -> bool:
    return value is UNSET or value is None


def to_jsonable(value):
    if is_unset(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items() if not is_unset(item)}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, 'model_dump'):
        return to_jsonable(value.model_dump(mode='json', exclude_none=True))
    raise TypeError(f'Cannot serialize {type(value).__name__} into a batch request.')


def batch_body_from_kwargs(kwargs: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    model = kwargs.get('model')
    if not isinstance(model, str) or not model:
        raise ValueError('A batch chat call needs a model name.')
    body = {}
    for key, value in kwargs.items():
        if key in REQUEST_KEYS_OMITTED or is_unset(value):
            continue
        body[key] = to_jsonable(value)
    if 'messages' not in body:
        raise ValueError('A batch chat call needs messages.')
    return model, body


def completion_from_payload(payload: Dict[str, Any]) -> ChatCompletionResponse:
    try:
        return ChatCompletionResponse.model_validate(payload)
    except Exception as error:
        snippet = json.dumps(payload, ensure_ascii=False)[:500]
        raise ValueError(f'Batch result was not a chat completion: {error}. Payload: {snippet}') from error


class BatchScheduler:
    """Pause method threads on each model call and release them one wave at a time."""

    def __init__(self):
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.running = 0
        self.waiting = 0
        self.failed: Optional[BaseException] = None
        self.next_id = 0
        self.condition = threading.Condition()
        self.worker_lock = threading.Lock()

    def start_workers(self, count: int):
        with self.condition:
            self.running += count

    def submit(self, kwargs: Dict[str, Any]) -> ChatCompletionResponse:
        slot = {'kwargs': kwargs, 'event': threading.Event(), 'response': None, 'error': None,
                'question_id': getattr(question_context, 'question_id', '')}
        with self.condition:
            if self.failed is not None:
                raise self.failed
            custom_id = f'req-{self.next_id}'
            self.next_id += 1
            self.pending[custom_id] = slot
            self.running -= 1
            self.waiting += 1
            self.condition.notify_all()
        # The caller holds worker_lock. Release it so the other questions can reach this wave.
        self.worker_lock.release()
        try:
            slot['event'].wait()
        finally:
            self.worker_lock.acquire()
        with self.condition:
            self.waiting -= 1
            self.running += 1
            self.condition.notify_all()
            error = slot['error']
            response = slot['response']
        if error is not None:
            raise error
        return response

    def finish_ok(self):
        with self.condition:
            self.running -= 1
            self.condition.notify_all()

    def finish_err(self, error: BaseException):
        with self.condition:
            self.running -= 1
            if self.failed is None:
                self.failed = error
            self._release_waiters_locked(self.failed)
            self.condition.notify_all()

    def wait_for_wave(self) -> Optional[Dict[str, Dict[str, Any]]]:
        with self.condition:
            while True:
                if self.failed is not None and self.waiting:
                    self._release_waiters_locked(self.failed)
                if self.running == 0 and self.waiting == 0:
                    if self.failed is not None:
                        raise self.failed
                    return None
                if self.running == 0 and self.pending and self.failed is None:
                    wave = self.pending
                    self.pending = {}
                    return wave
                self.condition.wait()

    def fulfill(self, wave: Dict[str, Dict[str, Any]], responses: Dict[str, ChatCompletionResponse]):
        for custom_id, slot in wave.items():
            if custom_id not in responses:
                slot['error'] = RuntimeError(f'Batch result missing for {custom_id}.')
            else:
                slot['response'] = responses[custom_id]
            slot['event'].set()

    def abort(self, error: BaseException, wave: Optional[Dict[str, Dict[str, Any]]] = None):
        with self.condition:
            if self.failed is None:
                self.failed = error
            if wave:
                self.pending.update(wave)
            self._release_waiters_locked(self.failed)
            self.condition.notify_all()

    def _release_waiters_locked(self, error: BaseException):
        for slot in self.pending.values():
            slot['error'] = error
            slot['event'].set()
        self.pending.clear()


def install_chat_batching(scheduler: BatchScheduler):
    """Route every method's chat completion through the scheduler. parse() calls complete()."""
    def complete_via_batch(self, **kwargs):
        return scheduler.submit(kwargs)

    Chat.complete = complete_via_batch


def read_download(download) -> str:
    data = download.read()
    if isinstance(data, str):
        text = data
    else:
        text = bytes(data).decode('utf-8')
    closer = getattr(download, 'close', None)
    if closer is not None:
        closer()
    return text


def parse_batch_file(text: str) -> Dict[str, Dict[str, Any]]:
    rows = {}
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        custom_id = row.get('custom_id')
        if not isinstance(custom_id, str):
            raise ValueError(f'Batch output line {line_number} has no custom_id.')
        rows[custom_id] = row
    return rows


def present(value) -> bool:
    return not is_unset(value) and value != ''


def run_mistral_batch(client: Mistral, wave: Dict[str, Dict[str, Any]], wave_number: int) -> Dict[str, ChatCompletionResponse]:
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    bodies: Dict[str, Dict[str, Any]] = {}
    for custom_id, slot in wave.items():
        model, body = batch_body_from_kwargs(slot['kwargs'])
        grouped[model][custom_id] = slot
        bodies[custom_id] = body

    responses: Dict[str, ChatCompletionResponse] = {}
    for model, group in grouped.items():
        print(f'Batch wave {wave_number}: submitting {len(group)} {model} requests.', flush=True)
        responses.update(run_model_batch(client, model, group, bodies, wave_number))
    return responses


def run_model_batch(client: Mistral, model: str, group: Dict[str, Dict[str, Any]],
                    bodies: Dict[str, Dict[str, Any]], wave_number: int) -> Dict[str, ChatCompletionResponse]:
    pending = dict(group)
    completed: Dict[str, ChatCompletionResponse] = {}
    errors: Dict[str, str] = {}
    for attempt in range(1, BATCH_ATTEMPTS + 1):
        try:
            job_id, output_rows, error_rows = submit_and_wait(client, model, pending, bodies, wave_number, attempt)
        except Exception as error:
            if attempt == BATCH_ATTEMPTS:
                raise
            print(f'Batch wave {wave_number} attempt {attempt} failed ({error}). Retrying.', flush=True)
            continue
        print(f'Batch wave {wave_number} attempt {attempt} job {job_id} returned.', flush=True)
        still_pending = {}
        for custom_id in pending:
            row = output_rows.get(custom_id)
            status_code = ((row or {}).get('response') or {}).get('status_code')
            if row and row.get('error') in (None, {}) and status_code == 200:
                body = row['response'].get('body')
                if isinstance(body, str):
                    body = json.loads(body)
                try:
                    completed[custom_id] = completion_from_payload(body)
                    continue
                except ValueError as error:
                    errors[custom_id] = str(error)
                    still_pending[custom_id] = pending[custom_id]
                    continue
            error_row = error_rows.get(custom_id, row)
            errors[custom_id] = json.dumps(error_row, ensure_ascii=False)[:500]
            still_pending[custom_id] = pending[custom_id]
        pending = still_pending
        if not pending:
            return completed
        print(f'Batch wave {wave_number}: {len(pending)} requests failed and will be retried.', flush=True)
    sample_id, sample_error = next(iter(errors.items()))
    question_id = group[sample_id].get('question_id', '')
    raise RuntimeError(
        f'Batch wave {wave_number} left {len(pending)} failed requests after {BATCH_ATTEMPTS} attempts. '
        f'Question {question_id or sample_id}: {sample_error}'
    )


def submit_and_wait(client: Mistral, model: str, pending: Dict[str, Dict[str, Any]],
                    bodies: Dict[str, Dict[str, Any]], wave_number: int, attempt: int):
    lines = [json.dumps({'custom_id': custom_id, 'body': bodies[custom_id]}, ensure_ascii=False)
             for custom_id in pending]
    payload = ('\n'.join(lines) + '\n').encode('utf-8')
    uploaded = client.files.upload(
        file={'file_name': f'wave-{wave_number}-attempt-{attempt}.jsonl', 'content': payload},
        purpose='batch',
    )
    created_ids = [uploaded.id]
    job = None
    try:
        job = client.batch.jobs.create(
            input_files=[uploaded.id],
            model=model,
            endpoint='/v1/chat/completions',
            metadata={'wave': str(wave_number), 'attempt': str(attempt)},
            timeout_hours=24,
        )
        while job.status in {'QUEUED', 'RUNNING', 'CANCELLATION_REQUESTED'}:
            print(f'Batch wave {wave_number} job {job.id} is {job.status}: '
                  f'{job.succeeded_requests}/{job.total_requests} succeeded, '
                  f'{job.failed_requests} failed.', flush=True)
            time.sleep(POLL_SECONDS)
            job = client.batch.jobs.get(job_id=job.id)
        if job.status != 'SUCCESS':
            detail = ''
            if job.errors:
                detail = ' ' + json.dumps([error.model_dump(mode='json') for error in job.errors], ensure_ascii=False)[:500]
            raise RuntimeError(f'Batch job {job.id} finished with status {job.status}.{detail}')
        output_rows = parse_batch_file(read_download(client.files.download(file_id=job.output_file))) if present(job.output_file) else {}
        error_rows = parse_batch_file(read_download(client.files.download(file_id=job.error_file))) if present(job.error_file) else {}
        return job.id, output_rows, error_rows
    finally:
        if job is not None:
            created_ids.extend([job.output_file, job.error_file])
        for file_id in created_ids:
            if not present(file_id):
                continue
            try:
                client.files.delete(file_id=file_id)
            except Exception as error:
                print(f'Could not delete batch file {file_id}: {error}', flush=True)


def answer_questions(missing: List[Dict[str, Any]], generate: Callable,
                     answer_key: str, description: str, client: Mistral, checkpoint: Callable[[], None],
                     execute_wave: Optional[Callable] = None):
    if execute_wave is None:
        execute_wave = lambda wave, wave_number: run_mistral_batch(client, wave, wave_number)
    scheduler = BatchScheduler()
    install_chat_batching(scheduler)
    threads = []

    def run_one(index: int, result: Dict[str, Any]):
        question_context.question_id = result['id']
        scheduler.worker_lock.acquire()
        try:
            print(f'{description}: {index}/{len(missing)} remaining questions', flush=True)
            answer = generate(result['question'])
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f'{description} returned an empty or non-text answer for {result["id"]}.')
            result[answer_key] = answer
            checkpoint()
            scheduler.finish_ok()
        except BaseException as error:
            scheduler.finish_err(error)
        finally:
            scheduler.worker_lock.release()

    scheduler.start_workers(len(missing))
    for index, result in enumerate(missing, 1):
        thread = threading.Thread(target=run_one, args=(index, result), daemon=True)
        thread.start()
        threads.append(thread)

    wave_number = 0
    try:
        while True:
            try:
                wave = scheduler.wait_for_wave()
            finally:
                checkpoint()
            if wave is None:
                break
            wave_number += 1
            try:
                responses = execute_wave(wave, wave_number)
            except BaseException as error:
                scheduler.abort(error, wave)
                raise
            scheduler.fulfill(wave, responses)
    finally:
        for thread in threads:
            thread.join()


def calculate_token_f1(prediction: str, reference: str) -> float:
    return f1_score(prediction, reference)[0]


def calculate_sentence_bert_score(predictions: List[str], references: List[str]) -> float:
    try:
        pred_embeddings = sentence_bert_model.encode(predictions)
        ref_embeddings = sentence_bert_model.encode(references)
        similarities = []
        for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
            similarity = cosine_similarity([pred_emb], [ref_emb])[0][0]
            similarities.append(similarity)
        return np.mean(similarities)
    except Exception as error:
        print(f'SentenceBERT calculation failed: {error}')
        return float('nan')


def evaluate_model_answers(results: List[Dict], model_key: str) -> Dict[str, Any]:
    predictions = [result[f'{model_key}_answer'] for result in results]
    references = [result['reference_answer'] for result in results]

    rouge_scores = {'rouge1': float('nan'), 'rouge2': float('nan'), 'rougeL': float('nan')}
    if rouge is not None:
        rouge_scores = rouge.compute(predictions=predictions, references=references)

    predictions_tokenized = [pred.split() for pred in predictions]
    references_tokenized = [[ref.split()] for ref in references]
    bleu_scores = []
    smoothing = SmoothingFunction().method1
    for pred, ref in zip(predictions_tokenized, references_tokenized):
        bleu_scores.append(sentence_bleu(ref, pred, smoothing_function=smoothing))
    avg_bleu = np.mean(bleu_scores)

    try:
        meteor_scores = meteor.compute(predictions=predictions, references=references)
        avg_meteor = meteor_scores['meteor']
    except Exception as error:
        print(f'METEOR calculation failed for {model_key}: {error}')
        avg_meteor = float('nan')

    try:
        bleurt_scores = bleurt.compute(predictions=predictions, references=references)
        avg_bleurt = np.mean(bleurt_scores['scores'])
    except Exception as error:
        print(f'BLUERT calculation failed for {model_key}: {error}')
        avg_bleurt = float('nan')

    token_f1_scores = [calculate_token_f1(pred, ref) for pred, ref in zip(predictions, references)]
    avg_token_f1 = np.mean(token_f1_scores)
    sentence_bert_score = calculate_sentence_bert_score(predictions, references)

    return {
        'model': model_key,
        'model_name': models[model_key]['description'],
        'exact_match': np.mean([exact_match_score(pred, ref) for pred, ref in zip(predictions, references)]),
        'rouge_1': rouge_scores['rouge1'],
        'rouge_2': rouge_scores['rouge2'],
        'rouge_l': rouge_scores['rougeL'],
        'bleu': avg_bleu,
        'meteor': avg_meteor,
        'token_f1': avg_token_f1,
        'bleurt': avg_bleurt,
        'sentence_bert': sentence_bert_score,
    }


def load_evaluation_split(split: str):
    if args.dataset_dir is not None:
        return load_from_disk(str(args.dataset_dir))[split]
    print(f'Downloading HotpotQA fullwiki {split} split (cached after the first run)...')
    return load_dataset('hotpotqa/hotpot_qa', 'fullwiki', split=split)


def retrieval_files(kind):
    if kind == 'bm25':
        paths = [PROJECT_DIR / 'data' / 'corpus.jsonl',
                 *sorted((PROJECT_DIR / 'data' / 'bm25_index').rglob('*'))]
    elif kind == 'corpus':
        paths = [PROJECT_DIR / 'data' / 'corpus.jsonl']
    else:
        paths = []
    return {str(path.relative_to(PROJECT_DIR)): [path.stat().st_size, path.stat().st_mtime_ns]
            for path in paths if path.is_file()}


def load_generator(spec):
    """Load the answer function and skip the demo call at the bottom of the file."""
    path = PROJECT_DIR / spec['file']
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in {'query', 'question'}
                                              for target in node.targets):
            tree.body = tree.body[:index]
            break
    else:
        raise RuntimeError(f'Cannot locate the demo boundary in {spec["file"]}.')
    module = types.ModuleType(f'_batch_evaluation_{args.method}')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    if not hasattr(module, spec['function']):
        raise RuntimeError(f'{spec["file"]} has no {spec["function"]} function.')
    return getattr(module, spec['function'])


def load_saved_results(path: Path, expected_metadata: Dict[str, Any], fresh_results: List[Dict[str, Any]]):
    """Resume from predictions.json written by this script or by run_evals.py."""
    if not path.exists():
        return fresh_results
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved['metadata'] != expected_metadata:
        raise ValueError('Checkpoint inputs changed. Choose a new --output-dir.')
    return saved['results']


def save_checkpoint():
    """Atomically write the same predictions.json shape as run_evals.py."""
    temporary_path = checkpoint_path.with_suffix('.tmp')
    temporary_path.write_text(json.dumps({'metadata': metadata, 'results': results_comparison},
                                         ensure_ascii=False, indent=2), encoding='utf-8')
    temporary_path.replace(checkpoint_path)
    answered = sum(answer_key in result for result in results_comparison)
    print(f'Checkpoint saved: {answered}/{len(results_comparison)} questions answered.', flush=True)


def main():
    global args, answer_key, f1_score, exact_match_score, rouge, meteor, bleurt, sentence_bert_model
    global models, checkpoint_path, metadata, results_comparison
    parser = argparse.ArgumentParser(
        description='Evaluate one method with the Mistral batch API, using the same questions and metrics as run_evals.py.')
    parser.add_argument('--method', required=True, choices=list(METHODS),
                        help='baseline1-4, main_method, ablation_single_retrieval, or ablation_entity_rewrite')
    parser.add_argument('--dataset-dir', type=Path,
                        help='Local dataset saved with save_to_disk. Omit to download the HotpotQA fullwiki split.')
    parser.add_argument('--split', choices=['train', 'validation', 'dev'], default='validation',
                        help="HotpotQA split. validation is the dev set; 'dev' is an alias.")
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be at least 1')
    if args.split == 'dev':
        args.split = 'validation'
    if args.dataset_dir is not None:
        args.dataset_dir = args.dataset_dir.resolve()
    args.output_dir = (args.output_dir or PROJECT_DIR / 'outputs' /
                       f'{args.method}_{args.split}_{args.limit}').resolve()
    os.chdir(PROJECT_DIR)
    method = METHODS[args.method]
    answer_key = f'{args.method}_answer'

    f1_score, exact_match_score = _load_hotpot_scores()
    for resource in ('tokenizers/punkt', 'corpora/wordnet', 'tokenizers/punkt_tab'):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource.split('/')[-1])

    rouge = meteor = bleurt = None
    for metric_name, config in [('rouge', None), ('meteor', None), ('bleurt', 'bleurt-base-128')]:
        try:
            globals()[metric_name] = load(metric_name, config) if config else load(metric_name)
        except Exception as error:
            print(f'{metric_name} unavailable (will be saved as NaN): {error}')

    print('Loading SentenceBERT model...')
    sentence_bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    print('SentenceBERT model loaded.')

    load_dotenv(PROJECT_DIR / '.env')
    api_key = os.getenv('MISTRAL_API_KEY')
    if not api_key:
        raise SystemExit('MISTRAL_API_KEY is not set.')
    batch_client = Mistral(api_key=api_key)

    models = {args.method: method}
    dataset = load_evaluation_split(args.split)
    if len(dataset) < args.limit:
        raise ValueError(f'{args.split} contains only {len(dataset)} questions; requested {args.limit}.')
    dataset = dataset.select(range(args.limit))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / 'predictions.json'
    metadata = {
        'dataset': str(args.dataset_dir) if args.dataset_dir is not None else 'hotpotqa/hotpot_qa:fullwiki',
        'fingerprint': dataset._fingerprint,
        'split': args.split,
        'question_ids': list(dataset['id']),
        'sources': {name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest()
                    for name in method['sources']},
        'retrieval_files': retrieval_files(method['retrieval']),
    }
    fresh_results = [{'id': row['id'], 'question': row['question'], 'reference_answer': row['answer']}
                     for row in dataset]
    results_comparison = load_saved_results(checkpoint_path, metadata, fresh_results)

    missing = [result for result in results_comparison if answer_key not in result]
    generators = {args.method: None}
    if missing:
        generators[args.method] = load_generator(method)
        answer_questions(missing, generators[args.method], answer_key,
                         method['description'], batch_client, save_checkpoint)

    print(f"Computing automatic evaluation metrics for {method['description']}...")
    model_evaluations = {}
    for model_key in generators.keys():
        print(f"Evaluating {models[model_key]['description']}...")
        model_evaluations[model_key] = evaluate_model_answers(results_comparison, model_key)

    print('\nComprehensive Automatic Evaluation Results:')
    print('=' * 90)
    metrics_to_compare = [
        'exact_match', 'rouge_1', 'rouge_2', 'rouge_l', 'bleu', 'meteor', 'token_f1',
        'bleurt', 'sentence_bert'
    ]
    metric_display_names = {
        'exact_match': 'Exact Match',
        'rouge_1': 'ROUGE-1',
        'rouge_2': 'ROUGE-2',
        'rouge_l': 'ROUGE-L',
        'bleu': 'BLEU',
        'meteor': 'METEOR',
        'token_f1': 'Token F1',
        'bleurt': 'BLEURT',
        'sentence_bert': 'SentenceBERT'
    }
    for metric in metrics_to_compare:
        print(f'\n{metric_display_names[metric]}:')
        for model_key, eval_result in model_evaluations.items():
            score = eval_result[metric]
            print(f"  {models[model_key]['description']}: {score:.4f}")

    comparison_df = pd.DataFrame([
        {
            'Model': models[model_key]['description'],
            'Size': models[model_key]['size'],
            'Questions': len(results_comparison),
            'Exact Match': eval_result['exact_match'],
            'ROUGE-1': eval_result['rouge_1'],
            'ROUGE-2': eval_result['rouge_2'],
            'ROUGE-L': eval_result['rouge_l'],
            'BLEU': eval_result['bleu'],
            'METEOR': eval_result['meteor'],
            'Token F1': eval_result['token_f1'],
            'BLEURT': eval_result['bleurt'],
            'SentenceBERT': eval_result['sentence_bert']
        }
        for model_key, eval_result in model_evaluations.items()
    ])
    print('\nComprehensive Evaluation Table:')
    print('=' * 90)
    print(comparison_df.to_string(index=False))
    table_path = args.output_dir / 'comparison.csv'
    comparison_df.to_csv(table_path, index=False)
    print(f'\nFull evaluation table saved to: {table_path}')


if __name__ == '__main__':
    main()
