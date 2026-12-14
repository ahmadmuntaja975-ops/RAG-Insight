# RAG Insight V2 — Evaluation Report

## Experimental Setup

- Dataset: nist
- Experiments: 6
- Total evaluations: 300
- Top-K: 4
- Generation model: qwen2.5:1.5b
- Embedding model: nomic-embed-text
- Chunking: Fixed and recursive.
- Retrieval: Dense, BM25 and Hybrid.

## Results

| Chunking | Retrieval | Retrieval F1 | Generation | Abstention | Pass Rate | Latency |
|---|---|---:|---:|---:|---:|---:|
| fixed | dense | 42.83% | 25.00% | 40.00% | 26.00% | 28.625s |
| fixed | bm25 | 41.33% | 22.50% | 60.00% | 28.00% | 21.009s |
| fixed | hybrid | 48.58% | 17.50% | 60.00% | 26.00% | 20.008s |
| recursive | dense | 44.33% | 17.50% | 50.00% | 22.00% | 25.621s |
| recursive | bm25 | 41.33% | 20.00% | 70.00% | 26.00% | 22.270s |
| recursive | hybrid | 48.08% | 20.00% | 60.00% | 26.00% | 28.511s |

## Interpretation

- Best Retrieval: fixed / hybrid (48.58%).
- Best Generation: fixed / dense (25.00%).
- Best Abstention: recursive / bm25 (70.00%).
- Best Overall: fixed / bm25 (28.00%).
- Lowest Unsupported Risk: recursive / bm25 (30.00%).
- Fastest: fixed / hybrid (20.008s).

## Limitations

- Winners apply only to the tested configurations and reference labels.
- Generation scores are lexical proxies.
- Sequential timing may be affected by model warm-up.

## Reproducibility

```powershell
python -m evaluation.evaluate --dataset nist --all --top-k 4
```

All reported values were generated from executed benchmark experiments.