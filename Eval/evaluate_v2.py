import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import string
import sys
import time
import types
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import re

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

# Reuse official scoring functions without requiring its unrelated ujson import.
official_scoring = ast.parse(
    (PROJECT_DIR / 'Eval' / 'hotpot_evaluate_v1.py').read_text(encoding='utf-8')
)
official_scoring.body = [
    node for node in official_scoring.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {'normalize_answer', 'f1_score', 'exact_match_score'}
]
exec(compile(official_scoring, 'hotpot_evaluate_v1.py', 'exec'), globals())

models = {
    'baseline1': {'description': 'Baseline 1: Direct Mistral', 'size': 'API'},
    'baseline2': {'description': 'Baseline 2: BM25 + Mistral', 'size': 'API'},
    'baseline3': {'description': 'Baseline 3: Decomposition + BM25', 'size': 'API'},
    'baseline4': {'description': 'Baseline 4: Dense retrieval + Mistral', 'size': 'API'},
}

rouge = meteor = bleurt = sentence_bert_model = None
basic_metrics = False


def initialise_metrics(basic_metrics=False):
    global rouge, meteor, bleurt, sentence_bert_model
    rouge = meteor = bleurt = sentence_bert_model = None
    if basic_metrics:
        return

    try:
        from evaluate import load
    except Exception as e:
        print(f"Optional evaluation library unavailable: {e}")
        load = None

    # Download required NLTK data.
    try:
        import nltk
        for resource, package in [
            ('tokenizers/punkt', 'punkt'),
            ('corpora/wordnet', 'wordnet'),
            ('tokenizers/punkt_tab', 'punkt_tab'),
        ]:
            try:
                nltk.data.find(resource)
            except LookupError:
                nltk.download(package)
    except Exception as e:
        print(f"NLTK resources unavailable: {e}")

    # Missing optional metrics are shown as NaN, rather than a score of zero.
    for name, config in [('rouge', None), ('meteor', None), ('bleurt', 'bleurt-base-128')]:
        if load is None:
            continue
        try:
            globals()[name] = load(name, config) if config else load(name)
        except Exception as e:
            print(f"{name} unavailable: {e}")

    try:
        from sentence_transformers import SentenceTransformer
        print("Loading SentenceBERT model...")
        sentence_bert_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ SentenceBERT model loaded!")
    except Exception as e:
        print(f"SentenceBERT unavailable: {e}")


def load_baseline(model_key):
    """Load setup and functions, stopping before the hardcoded demo question."""
    path = PROJECT_DIR / f'{model_key}.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {'question', 'query'}
            for target in node.targets
        ):
            tree.body = tree.body[:index]
            break
    else:
        raise RuntimeError(f'Cannot locate the demo boundary in {path.name}.')

    # Register a separate module so Pydantic can resolve Decomposition correctly.
    module = types.ModuleType(f'_evaluation_{model_key}')
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    function_name = 'basic_prompt' if model_key == 'baseline1' else model_key
    return getattr(module, function_name)


def save_checkpoint(checkpoint_path, metadata, results):
    """Keep atomic saves, retrying temporary Windows/OneDrive file locks."""
    temporary_path = checkpoint_path.with_suffix('.tmp')
    content = json.dumps({'metadata': metadata, 'results': results}, ensure_ascii=False, indent=2)
    for attempt in range(6):
        try:
            temporary_path.write_text(content, encoding='utf-8')
            temporary_path.replace(checkpoint_path)
            return
        except PermissionError:
            if attempt == 5:
                print(f'Checkpoint is still locked. Keep both {checkpoint_path.name} and '
                      f'{temporary_path.name}; rerun the same command after the lock clears.')
                raise
            delay = min(0.5 * 2 ** attempt, 5)
            print(f'Checkpoint temporarily locked; retrying save in {delay:g}s.')
            time.sleep(delay)


def collect_answers(args):
    from datasets import load_from_disk

    dataset = load_from_disk(str(args.dataset_dir))[args.split]
    count = len(dataset) if args.limit == 0 else min(args.limit, len(dataset))
    if count == 0:
        raise ValueError('No questions selected for evaluation.')
    dataset = dataset.select(range(count))

    # Keep separate checkpoints for training checks and final Dev evaluation.
    output_dir = args.output_dir or PROJECT_DIR / 'outputs' / f'evaluation_{args.split}_{count}'
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / 'predictions.json'
    sources = {
        name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest()
        for name in ['baseline1.py', 'baseline2.py', 'baseline3.py', 'baseline4.py', 'retriever.py']
    }
    # Detect changed corpus/index files before reusing predictions.
    retrieval_files = [PROJECT_DIR / 'data' / 'corpus.jsonl']
    retrieval_files.extend(sorted((PROJECT_DIR / 'data' / 'bm25_index').rglob('*')))
    retrieval_state = {
        str(path.relative_to(PROJECT_DIR)): [path.stat().st_size, path.stat().st_mtime_ns]
        for path in retrieval_files if path.is_file()
    }
    metadata = {
        'dataset': str(args.dataset_dir.resolve()),
        'fingerprint': dataset._fingerprint,
        'split': args.split,
        'question_ids': list(dataset['id']),
        'sources': sources,
        'retrieval_files': retrieval_state,
    }
    results = [
        {'id': row['id'], 'question': row['question'], 'reference_answer': row['answer']}
        for row in dataset
    ]
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        # This optional export does not change retrieval or generated answers.
        # Accept it only if removing that exact line reproduces the saved source.
        saved_baseline4 = saved['metadata']['sources']['baseline4.py']
        baseline4_lines = (PROJECT_DIR / 'baseline4.py').read_bytes().splitlines(keepends=True)
        export_line = b'np.save("./data/document_embeddings.npy", document_embeddings)'
        without_export = b''.join(line for line in baseline4_lines if line.rstrip(b'\r\n') != export_line)
        if hashlib.sha256(without_export).hexdigest() == saved_baseline4:
            metadata['sources']['baseline4.py'] = saved_baseline4
        if saved['metadata'] != metadata:
            raise ValueError('Checkpoint inputs changed. Choose a new --output-dir.')
        results = saved['results']

    # A failed replace can leave one additional completed answer in the temp file.
    temporary_path = checkpoint_path.with_suffix('.tmp')
    if temporary_path.exists():
        try:
            pending = json.loads(temporary_path.read_text(encoding='utf-8'))
            pending_results = pending['results']
            if pending['metadata'] == metadata and len(pending_results) == len(results) and all(
                isinstance(new, dict) and all(new.get(key) == value for key, value in old.items())
                for old, new in zip(results, pending_results)
            ):
                results = pending_results
                print('Recovered completed answers from the temporary checkpoint.')
            else:
                print('Ignoring temporary checkpoint with mismatched or older results.')
        except (ValueError, KeyError, TypeError):
            print('Ignoring incomplete temporary checkpoint; using the last complete save.')

    if args.score_first is not None:
        if args.score_first > len(results):
            raise ValueError('--score-first exceeds the number of questions in this checkpoint.')
        results = results[:args.score_first]
        print(f"Scoring the first {len(results)} {args.split} questions from: {checkpoint_path}")
    else:
        print(f"Evaluating {count} {args.split} questions. Predictions: {checkpoint_path}")
    for model_key in args.baselines:
        answer_key = f'{model_key}_answer'
        missing = [result for result in results if answer_key not in result]
        if not missing:
            continue
        if args.score_only:
            raise ValueError(f'Missing {model_key} predictions in the selected questions; complete them before scoring.')
        generator = load_baseline(model_key)
        for index, result in enumerate(missing, 1):
            print(f"{model_key}: {index}/{len(missing)} remaining questions")
            # Only the question enters the baseline; references are used for scoring.
            try:
                answer = generator(result['question'])
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError('The baseline returned an empty or non-text answer.')
            except Exception:
                print('Run interrupted. Rerun the same command to resume saved predictions.')
                raise
            result[answer_key] = answer
            save_checkpoint(checkpoint_path, metadata, results)
        del generator

    return results, output_dir

def calculate_token_f1(prediction: str, reference: str) -> float:
    """Calculate token-level F1 using the official HotpotQA scoring."""
    return f1_score(prediction, reference)[0]

def calculate_sentence_bert_score(predictions: List[str], references: List[str]) -> float:
    """Calculate SentenceBERT semantic similarity score"""
    try:
        if sentence_bert_model is None:
            return float('nan')
        # Get embeddings for predictions and references
        pred_embeddings = sentence_bert_model.encode(predictions)
        ref_embeddings = sentence_bert_model.encode(references)

        # Calculate cosine similarity
        similarities = []
        for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
            similarity = np.dot(pred_emb, ref_emb) / (np.linalg.norm(pred_emb) * np.linalg.norm(ref_emb))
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
    rouge_scores = dict.fromkeys(['rouge1', 'rouge2', 'rougeL'], float('nan'))
    if rouge is not None:
        try:
            rouge_scores = rouge.compute(predictions=predictions, references=references)
        except Exception as e:
            print(f"ROUGE calculation failed for {model_key}: {e}")

    # Calculate BLEU scores
    avg_bleu = float('nan')
    if not basic_metrics:
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            predictions_tokenized = [pred.split() for pred in predictions]
            references_tokenized = [[ref.split()] for ref in references]
            bleu_scores = []
            smoothing = SmoothingFunction().method1
            for pred, ref in zip(predictions_tokenized, references_tokenized):
                score = sentence_bleu(ref, pred, smoothing_function=smoothing)
                bleu_scores.append(score)
            avg_bleu = np.mean(bleu_scores)
        except Exception as e:
            print(f"BLEU calculation failed for {model_key}: {e}")

    # Calculate METEOR score
    try:
        if meteor is None:
            raise RuntimeError('metric not loaded')
        meteor_scores = meteor.compute(predictions=predictions, references=references)
        avg_meteor = meteor_scores['meteor']
    except Exception as e:
        print(f"METEOR calculation failed for {model_key}: {e}")
        avg_meteor = float('nan')

    # Calculate BLEURT score
    try:
        if bleurt is None:
            raise RuntimeError('metric not loaded')
        bleurt_scores = bleurt.compute(predictions=predictions, references=references)
        avg_bleurt = np.mean(bleurt_scores['scores'])
    except Exception as e:
        print(f"BLEURT calculation failed for {model_key}: {e}")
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
        'em': np.mean([exact_match_score(pred, ref) for pred, ref in zip(predictions, references)]),
        'rouge_1': rouge_scores['rouge1'],
        'rouge_2': rouge_scores['rouge2'],
        'rouge_l': rouge_scores['rougeL'],
        'bleu': avg_bleu,
        'meteor': avg_meteor,
        'token_f1': avg_token_f1,
        'bleurt': avg_bleurt,
        'sentence_bert': sentence_bert_score
    }

def main():
    global basic_metrics
    parser = argparse.ArgumentParser(description='Run and compare all four HotpotQA baselines.')
    parser.add_argument('--dataset-dir', type=Path, default=Path('/data/hotpotqa'))
    parser.add_argument('--split', choices=['train', 'validation'], default='train')
    parser.add_argument('--limit', type=int, default=5, help='Number of questions; 0 means the entire split.')
    parser.add_argument('--output-dir', type=Path, help='Directory for predictions and the final CSV table.')
    parser.add_argument('--score-only', action='store_true', help='Score complete saved predictions without API calls.')
    parser.add_argument('--score-first', type=int,
                        help='With --score-only, score the first N questions from the selected checkpoint.')
    parser.add_argument('--basic-metrics', action='store_true', help='Calculate only official answer EM and F1.')
    parser.add_argument('--baselines', nargs='+', choices=list(models), default=list(models),
                        help='Baselines to run or score (default: all four).')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be zero or positive.')
    if args.score_first is not None and (not args.score_only or args.score_first <= 0):
        parser.error('--score-first requires --score-only and a positive question count.')
    args.dataset_dir = args.dataset_dir.resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.resolve()

    # Existing baseline paths are relative to the project directory.
    os.chdir(PROJECT_DIR)
    basic_metrics = args.basic_metrics
    results_comparison, output_dir = collect_answers(args)
    initialise_metrics(basic_metrics)

    # Evaluate the selected baselines.
    print("Computing automatic evaluation metrics for: " + ', '.join(args.baselines))

    model_evaluations = {}

    for model_key in args.baselines:
        print(f"Evaluating {models[model_key]['description']}...")
        evaluation = evaluate_model_answers(results_comparison, model_key)
        model_evaluations[model_key] = evaluation

    # Display comparison results
    print("\nComprehensive Automatic Evaluation Results:")
    print("=" * 90)

    metrics_to_compare = [
        'em', 'rouge_1', 'rouge_2', 'rouge_l', 'bleu', 'meteor', 'token_f1',
        'bleurt', 'sentence_bert'
    ]

    metric_display_names = {
        'em': 'Exact Match',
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
            'Exact Match': eval_result['em'],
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
    print(comparison_df.round(4).to_string(index=False))

    table_name = 'comparison.csv' if set(args.baselines) == set(models) else 'comparison_' + '_'.join(args.baselines) + '.csv'
    if args.score_first is not None:
        table_name = table_name.removesuffix('.csv') + f'_first_{args.score_first}.csv'
    comparison_df.to_csv(output_dir / table_name, index=False)
    print(f"\nSaved table: {output_dir / table_name}")
    print('NaN means a metric was skipped or unavailable. Scores are not percentages.')


if __name__ == '__main__':
    main()
