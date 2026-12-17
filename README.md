# HotpotQA coursework

## Markers · reproduce the reported scores

Run from the repository root with Python 3.12 or 3.14. Scoring the saved answers needs only `ujson`. It uses no Mistral credits, dataset downloads, or retrieval indexes.

```sh
python -m pip install ujson==6.1.0
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_1000/baseline1.json gold/hotpotqa_dev_1000.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_1000/baseline2.json gold/hotpotqa_dev_1000.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_1000/baseline4.json gold/hotpotqa_dev_1000.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_1000/baseline3.json gold/hotpotqa_dev_1000.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_1000/main_method.json gold/hotpotqa_dev_1000.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_500/ablation_entity_rewrite.json gold/hotpotqa_dev_500.json
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_500/ablation_single_retrieval.json gold/hotpotqa_dev_500.json
```

Read `em` and `f1` from the official evaluator's output. It prints fractions, so `0.393` is 39.3%. The experiments predict answers only.

| Report method | File in [outputs/predictions](outputs/predictions/) | Answers | EM (%) | F1 (%) |
| --- | --- | ---: | ---: | ---: |
| B1 · Zero-shot | `dev_1000/baseline1.json` | 1,000 / 1,000 | 0.1 | 6.7 |
| B2 · Single-step BM25 | `dev_1000/baseline2.json` | 1,000 / 1,000 | 39.3 | 52.5 |
| B3 · Dense MiniLM RAG | `dev_1000/baseline4.json` | 1,000 / 1,000 | 34.0 | 46.2 |
| B4 · Least-to-most + BM25 | `dev_1000/baseline3.json` | 1,000 / 1,000 | 47.1 | 62.5 |
| Main · Dynamic query rewriting | `dev_1000/main_method.json` | 1,000 / 1,000 | 48.0 | 62.2 |
| Ablation · Entity-only rewriting | `dev_500/ablation_entity_rewrite.json` | 500 / 500 | 45.6 | 57.9 |
| Ablation · Single retrieval | `dev_500/ablation_single_retrieval.json` | 500 / 500 | 34.6 | 45.6 |

The Main and ablation rows reflect the full-corpus reruns. The separate least-to-most result in the shared notes (37.5% EM and 50.1809% F1) has no matching saved predictions here.

### Ablation comparison on the same 500 questions

Score Main's existing answers for the exact 500 Dev IDs used by both ablations. The two ablation scores are the ones shown above.

```sh
python eval/hotpot_evaluate_v1.py outputs/predictions/dev_500/main_method.json gold/hotpotqa_dev_500.json
```

| Method | EM (%) | F1 (%) |
| --- | ---: | ---: |
| Main | 46.2 | 60.2 |
| Entity-only rewriting | 45.6 | 57.9 |
| Single retrieval | 34.6 | 45.6 |

### Prediction and gold files

**Gold** means HotpotQA's reference answers. Use the gold file for the same set of questions as the predictions. The evaluator uses the size of the gold file as its denominator.

| Question set | Saved predictions | Gold file in [gold](gold/) |
| --- | --- | --- |
| First 1,000 Dev questions | Four baselines and Main | `hotpotqa_dev_1000.json` |
| First 500 Dev questions | Main and both ablations | `hotpotqa_dev_500.json` |
| Five Train smoke-test questions | [Four baselines](outputs/predictions/train_5/) | `hotpotqa_train_5.json` |

The Dev gold files come from the [official HotpotQA Fullwiki Dev dataset](https://hotpotqa.github.io/). The four baselines and the main method use the first 1,000 Dev questions. The ablation comparison uses the first 500 of those same questions for the main method and both ablations. The Train gold rows come from the HotpotQA distractor training split and match the five smoke-test IDs.

The [Main and ablation rerun checkpoints](outputs/checkpoints/) contain every gold ID for their corresponding sets. The scoring files copy their answers verbatim. The [earlier Main checkpoint](outputs/main_method_validation_1000/predictions.json) with 51 answers is also available.

## Optional · generate predictions again

### 1. Set up Python, data, and retrieval

Use Python 3.14. Run `python -m venv .venv`, then activate it with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell. From the repository root, run:

```sh
python -m pip install -r requirements.txt
python download_dataset.py
python build_corpus.py
python build_index.py
```

- The downloader saves HotpotQA distractor Train and Dev under `data/hotpotqa`. The builders write `data/corpus.jsonl` and `data/bm25_index`.
- Zero-shot needs only the dataset. Dense RAG needs the corpus and builds its MiniLM embeddings in memory when run. Run all four commands for the BM25 methods.
- For new runs, copy `.env.example` to `.env` and set `MISTRAL_API_KEY`, or set it in your shell. New predictions use Mistral API credits.

### 2. Run a method

The live experiment script processes questions in dataset order. Use `--method` with `baseline1`, `baseline2`, `baseline3` (least-to-most BM25), `baseline4` (dense RAG), or `main_method` and set `--limit 1000`. For `ablation_entity_rewrite` or `ablation_single_retrieval`, set `--limit 500`.

```sh
python scripts/run_evals.py --method baseline1 --dataset-dir data/hotpotqa --split validation --limit 1000 --output-dir outputs/runs/baseline1_validation_1000
```

The script saves a resumable `predictions.json` checkpoint and generates `comparison.csv`. Before generating answers, the live runner loads `all-MiniLM-L6-v2` to compute the supplementary SentenceBERT metric. This metric averages the cosine similarity between each predicted answer and its reference answer. The first live run may need to download the model. If the model fails to load, the runner stops before generating answers. The saved-answer scoring commands above require only `ujson`.

### 3. Export and score a new run

From the repository root, run this after the 1,000-question `baseline1` example finishes. For another method or subset, update the paths in both commands and replace `baseline1_answer` with `<method>_answer`.

```sh
python -c "import json
from pathlib import Path
run = Path('outputs/runs/baseline1_validation_1000')
rows = json.loads((run / 'predictions.json').read_text(encoding='utf-8'))['results']
gold = json.loads(Path('gold/hotpotqa_dev_1000.json').read_text(encoding='utf-8'))
answers = {row['id']: row.get('baseline1_answer') for row in rows}
if (len(answers) != len(rows) or answers.keys() != {row['_id'] for row in gold}
    or any(not isinstance(answer, str) or not answer.strip() for answer in answers.values())):
    raise SystemExit('Checkpoint is incomplete or does not match the gold file.')
(run / 'hotpot_predictions.json').write_text(json.dumps({'answer': answers, 'sp': {qid: [] for qid in answers}}), encoding='utf-8')"
python eval/hotpot_evaluate_v1.py outputs/runs/baseline1_validation_1000/hotpot_predictions.json gold/hotpotqa_dev_1000.json
```

### Limits of rerunning

- The current Main and ablation checkpoints record identical retrieval artifact paths, sizes and timestamps. The artifact sizes match the baseline checkpoint and the local BM25 index for the 509,315-document Train + Dev corpus. The checkpoints record sizes and timestamps without content hashes for those artifacts.
- New runs use the current code and Mistral's hosted `mistral-small-latest` alias. The saved zero-shot responses came from an earlier prompt, and the saved dense baseline used an embedding cache. Use the saved answers above to verify scores.
