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
import types
from typing import List, Dict, Any
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

parser = argparse.ArgumentParser()
parser.add_argument('--dataset-dir', type=Path,
                    help='Local dataset saved with save_to_disk. Omit to download the HotpotQA fullwiki split.')
parser.add_argument('--split', choices=['train', 'validation'], default='validation')
parser.add_argument('--limit', type=int, default=1000)
parser.add_argument('--output-dir', type=Path)
args = parser.parse_args()
if args.limit < 1:
    parser.error('--limit must be at least 1')
if args.dataset_dir is not None:
    args.dataset_dir = args.dataset_dir.resolve()
args.output_dir = (args.output_dir or PROJECT_DIR / 'outputs' /
                   f'main_method_{args.split}_{args.limit}').resolve()
os.chdir(PROJECT_DIR)

from datasets import load_dataset, load_from_disk
from evaluate import load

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
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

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

models = {'main_method': {'description': 'Main method: Decomposition + query rewriting + BM25', 'size': 'API'}}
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
                for name in ['main_method.py', 'retriever.py']},
    'retrieval_files': {str(path.relative_to(PROJECT_DIR)): [path.stat().st_size, path.stat().st_mtime_ns]
                        for path in [PROJECT_DIR / 'data' / 'corpus.jsonl',
                                     *sorted((PROJECT_DIR / 'data' / 'bm25_index').rglob('*'))]
                        if path.is_file()},
}
results_comparison = [{'id': row['id'], 'question': row['question'], 'reference_answer': row['answer']}
                      for row in dataset]
if checkpoint_path.exists():
    saved = json.loads(checkpoint_path.read_text(encoding='utf-8'))
    if saved['metadata'] != metadata:
        raise ValueError('Checkpoint inputs changed. Choose a new --output-dir.')
    results_comparison = saved['results']

missing = [result for result in results_comparison if 'main_method_answer' not in result]
generators = {'main_method': None}
if missing:
    path = PROJECT_DIR / 'main_method.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'query'
                                              for target in node.targets):
            tree.body = tree.body[:index]
            break
    else:
        raise RuntimeError('Cannot locate the demo boundary in main_method.py.')
    module = types.ModuleType('_evaluation_main_method')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    generators['main_method'] = module.main_method
    for index, result in enumerate(missing, 1):
        print(f'Main method: {index}/{len(missing)} remaining questions')
        answer = generators['main_method'](result['question'])
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('The main method returned an empty or non-text answer.')
        result['main_method_answer'] = answer
        temporary_path = checkpoint_path.with_suffix('.tmp')
        temporary_path.write_text(json.dumps({'metadata': metadata, 'results': results_comparison},
                                            ensure_ascii=False, indent=2), encoding='utf-8')
        temporary_path.replace(checkpoint_path)

# Evaluate both models
print("Computing automatic evaluation metrics for the main method...")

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
