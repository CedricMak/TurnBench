# Public Chinese retrieval subset

[Protocol fixed before inference](T2_PROTOCOL.md) · [C-MTEB T2Retrieval](https://huggingface.co/datasets/C-MTEB/T2Retrieval) · [Relevance judgments](https://huggingface.co/datasets/C-MTEB/T2Retrieval-qrels)

This is a custom subset of public dev judgments. It only includes queries with a positive in the sampled document pool. The original 118,605-document collection was reduced to 8,192 documents. Recall is measured against positives remaining in that pool. Each input is capped at 64 tokens. Do not compare to a full-corpus leaderboard.

## Reproduce

Start in the project directory with Python 3.12. Use an isolated preparation environment so Arrow dependencies do not change the benchmark runtime.

```sh
sh setup.sh
python3.12 -m venv local-results/prepare
local-results/prepare/bin/python -m pip install 'numpy<2' pyarrow==16.1.0
local-results/prepare/bin/python t2_prepare.py
.venv/bin/python t2_eval.py > local-results/t2-result.json
```

The preparation step downloads three pinned Parquet files and checks each SHA-256. The evaluator downloads the pinned model and tokenizer if absent. For offline runs, put the verified Parquet files under local-results/t2 using their original filenames and the model and tokenizer under .models. The benchmark verifies the rebuilt mixed model against the earlier candidate hash. Compare fixture hashes before comparing runs. No query text, documents or weights are distributed here.

MRR@10 averages the reciprocal rank of the first positive in the top ten, using zero for a miss. Recall@10 averages the fraction of each query's in-pool positives found in the top ten. Hit@1 counts queries where the first result is relevant. Confidence intervals resample paired query differences and do not include hardware or corpus sampling uncertainty. Unjudged documents count as non-relevant.

## Apple M1 Pro results

[Raw measurements](evidence/t2-result.json) · [Frozen design](https://github.com/CedricMak/TurnBench/commit/17b9e81)

The mixed query encoder uses per-channel weights on five projections and the same FP32 index. Keep FP32 under the predeclared rules. Validation MRR@10 changed from 0.781728 to 0.781595. Validation Recall@10 and Hit@1 were unchanged. Validation was reported before the separate test in the same evaluation run, without any parameter changes.

| Test metric, 2048 queries | FP32 | Mixed | Paired change | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| MRR@10 | 0.758090 | 0.757654 | −0.000436 | [−0.001427, 0.000452] |
| Recall@10 | 0.844157 | 0.842936 | −0.001221 | [−0.003174, 0.000244] |
| Hit@1 | 0.703613 | 0.703125 | −0.000488 | [−0.001953, 0.000977] |

The first document changed for 13 queries. Two lost a relevant first result and one gained one. All three intervals include zero. This does not establish equivalence. All 64 test batches met the 2% relative L2 limit, with a worst value of 1.67%.

| Calibration timing, ms per 32 queries | Original | Mixed | Reduction |
|---|---:|---:|---:|
| Median of five P50s | 134.02 | 127.65 | 4.75% |
| Median of five P95s | 151.72 | 142.02 | 6.39% |

Four of five blocks passed both gates. The first block missed the 5% P95 reduction. Each percentile uses just 16 batches and is sensitive to outliers. Calibration timing includes exact retrieval and stable sorting, but excludes tokenization. The new test set has now been inspected. Further tuning needs a fresh holdout.
