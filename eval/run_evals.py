import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import string
import sys
import time
import types
from typing import List, Dict, Any

from datasets import load_dataset, load_from_disk
from evaluate import load
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from mistralai.client import Mistral
from mistralai.client.errors import MistralError
from mistralai.client.utils import BackoffStrategy, RetryConfig
import mistralai.client.utils.retries as mistral_retries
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

parser = argparse.ArgumentParser(
    description='Evaluate one method on the same HotpotQA questions and metrics as main_method_eval.py.')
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

f1_score, exact_match_score = _load_hotpot_scores()

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# Initialise metrics
rouge = meteor = bleurt = None
for metric_name, config in [('rouge', None), ('meteor', None), ('bleurt', 'bleurt-base-128')]:
    try:
        globals()[metric_name] = load(metric_name, config) if config else load(metric_name)
    except Exception as e:
        print(f'{metric_name} unavailable (will be saved as NaN): {e}')

# Load SentenceBERT model
print("Loading SentenceBERT model...")
sentence_bert_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ SentenceBERT model loaded!")

def calculate_token_f1(prediction: str, reference: str) -> float:
    """Calculate token-level F1 score"""
    return f1_score(prediction, reference)[0]


def calculate_sentence_bert_score(predictions: List[str], references: List[str]) -> float:
    """Calculate SentenceBERT semantic similarity score"""
    try:
        # Get embeddings for predictions and references
        pred_embeddings = sentence_bert_model.encode(predictions)
        ref_embeddings = sentence_bert_model.encode(references)

        # Calculate cosine similarity
        similarities = []
        for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
            similarity = cosine_similarity([pred_emb], [ref_emb])[0][0]
            similarities.append(similarity)

        return np.mean(similarities)
    except Exception as e:
        print(f"SentenceBERT calculation failed: {e}")
        return float('nan')

def evaluate_model_answers(results: List[Dict], model_key: str) -> Dict[str, Any]:
    """Evaluate answers from a specific model using comprehensive metrics"""

    # Prepare data for evaluation
    predictions = [result[f'{model_key}_answer'] for result in results]
    references = [result['reference_answer'] for result in results]

    # Calculate ROUGE scores
    rouge_scores = {'rouge1': float('nan'), 'rouge2': float('nan'), 'rougeL': float('nan')}
    if rouge is not None:
        rouge_scores = rouge.compute(predictions=predictions, references=references)

    # Calculate BLEU scores
    predictions_tokenized = [pred.split() for pred in predictions]
    references_tokenized = [[ref.split()] for ref in references]

    bleu_scores = []
    smoothing = SmoothingFunction().method1

    for pred, ref in zip(predictions_tokenized, references_tokenized):
        score = sentence_bleu(ref, pred, smoothing_function=smoothing)
        bleu_scores.append(score)

    avg_bleu = np.mean(bleu_scores)

    # Calculate METEOR score
    try:
        meteor_scores = meteor.compute(predictions=predictions, references=references)
        avg_meteor = meteor_scores['meteor']
    except Exception as e:
        print(f"METEOR calculation failed for {model_key}: {e}")
        avg_meteor = float('nan')

    # Calculate BLUERT score
    try:
        bleurt_scores = bleurt.compute(predictions=predictions, references=references)
        avg_bleurt = np.mean(bleurt_scores['scores'])
    except Exception as e:
        print(f"BLUERT calculation failed for {model_key}: {e}")
        avg_bleurt = float('nan')

    # Calculate Token F1
    token_f1_scores = []
    for pred, ref in zip(predictions, references):
        token_f1_scores.append(calculate_token_f1(pred, ref))
    avg_token_f1 = np.mean(token_f1_scores)

    # Calculate SentenceBERT score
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
        'sentence_bert': sentence_bert_score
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

RATE_LIMIT_RETRY = RetryConfig(
    strategy='backoff',
    backoff=BackoffStrategy(
        initial_interval=1000,
        max_interval=60000,
        exponent=2.0,
        max_elapsed_time=120000,
        jitter_ms=250,
    ),
    retry_connection_errors=False,
    status_codes_override=['429'],
)
QUESTION_RATE_LIMIT_ATTEMPTS = 5

def install_api_rate_limit_retries():
    """Give every Mistral client created by a method backoff on HTTP 429."""
    original_init = Mistral.__init__

    def init_with_rate_limit_retries(self, *args, **kwargs):
        kwargs.setdefault('retry_config', RATE_LIMIT_RETRY)
        original_init(self, *args, **kwargs)

    Mistral.__init__ = init_with_rate_limit_retries

    original_sleep = mistral_retries.time.sleep

    def sleep_during_rate_limit(seconds):
        print(f'Rate limit cooldown: waiting {seconds:.1f}s before retrying the API call.', flush=True)
        original_sleep(seconds)

    mistral_retries.time.sleep = sleep_during_rate_limit

def rate_limit_delay(error, attempt):
    header = error.headers.get('retry-after-ms')
    if header is not None:
        try:
            return max(0.0, float(header) / 1000)
        except ValueError:
            pass
    header = error.headers.get('retry-after')
    if header is not None:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass
    return min(60.0, 5.0 * attempt)

def call_with_rate_limit_retry(generate, question):
    for attempt in range(1, QUESTION_RATE_LIMIT_ATTEMPTS + 1):
        try:
            return generate(question)
        except MistralError as error:
            if error.status_code != 429 or attempt == QUESTION_RATE_LIMIT_ATTEMPTS:
                raise
            delay = rate_limit_delay(error, attempt)
            print(f'Rate limit cooldown: waiting {delay:.1f}s before retrying this question '
                  f'({attempt}/{QUESTION_RATE_LIMIT_ATTEMPTS}).', flush=True)
            time.sleep(delay)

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
    module = types.ModuleType(f'_evaluation_{args.method}')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    if not hasattr(module, spec['function']):
        raise RuntimeError(f'{spec["file"]} has no {spec["function"]} function.')
    return getattr(module, spec['function'])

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
results_comparison = [{'id': row['id'], 'question': row['question'], 'reference_answer': row['answer']}
                      for row in dataset]
if checkpoint_path.exists():
    saved = json.loads(checkpoint_path.read_text(encoding='utf-8'))
    if saved['metadata'] != metadata:
        raise ValueError('Checkpoint inputs changed. Choose a new --output-dir.')
    results_comparison = saved['results']

missing = [result for result in results_comparison if answer_key not in result]
generators = {args.method: None}
if missing:
    install_api_rate_limit_retries()
    generators[args.method] = load_generator(method)
    for index, result in enumerate(missing, 1):
        print(f'{method["description"]}: {index}/{len(missing)} remaining questions')
        answer = call_with_rate_limit_retry(generators[args.method], result['question'])
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f'{method["description"]} returned an empty or non-text answer.')
        result[answer_key] = answer
        temporary_path = checkpoint_path.with_suffix('.tmp')
        temporary_path.write_text(json.dumps({'metadata': metadata, 'results': results_comparison},
                                            ensure_ascii=False, indent=2), encoding='utf-8')
        temporary_path.replace(checkpoint_path)

print(f"Computing automatic evaluation metrics for {method['description']}...")

model_evaluations = {}

for model_key in generators.keys():
    print(f"Evaluating {models[model_key]['description']}...")
    evaluation = evaluate_model_answers(results_comparison, model_key)
    model_evaluations[model_key] = evaluation

# Display comparison results
print("\nComprehensive Automatic Evaluation Results:")
print("=" * 90)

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
    print(f"\n{metric_display_names[metric]}:")
    for model_key, eval_result in model_evaluations.items():
        score = eval_result[metric]
        print(f"  {models[model_key]['description']}: {score:.4f}")

# Create comprehensive comparison DataFrame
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

print(f"\nComprehensive Evaluation Table:")
print("=" * 90)
print(comparison_df.to_string(index=False))
table_path = args.output_dir / 'comparison.csv'
comparison_df.to_csv(table_path, index=False)
print(f'\nFull evaluation table saved to: {table_path}')
