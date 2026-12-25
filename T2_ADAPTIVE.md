# Selective query replay on a fixed FP32 index

Protocol v1, frozen before the new evaluation. Retain the original T2 pool, tokenizer, truncation, CPU and batch settings from [the subset protocol](T2_PROTOCOL.md). Use the old 512 calibration queries only to fit one threshold. Skip all 3,072 previously assigned queries. Take the next 512 for validation and the following 2,048 for testing in the same deduplicated sequence. Do not tune on either split. All queries share the original document index.

Use dynamic per-channel INT8 on all 24 eligible MatMuls. Measure the gap between its highest and second-highest cosine scores. Set the replay threshold to the largest calibration gap among queries whose first document differs from FP32, capped at the 20th percentile of all calibration gaps. Replay no rows if no calibration disagreements exist. Send qualifying rows together to FP32, preserve padding and scatter the complete replacement rankings into their original positions.

Compare FP32, INT8 alone and replay. Measure five alternating FP32/replay blocks over the fresh test batches after calibration warmup. Include cosine scoring, stable sorting and all replay work, excluding tokenization and index construction. Time plain INT8 separately. Report paired query metrics, changed first documents, recovered and remaining first-hit losses, and post-replay relative L2. A replacement must lose no top hits, maintain macro MRR@10 and Recall@10, and stay within 2% whole-batch drift on both splits. Require lower P50 and at least 15% lower P95 in each block. This is an exploratory benchmark, not a deployment.

## Result on Apple M1 Pro

[Raw paired measurements](evidence/t2-replay.json) · [Frozen protocol](https://github.com/CedricMak/TurnBench/commit/0c2a7b9) · [Source data and preparation](T2_RESULTS.md)

On the 512 calibration queries, plain INT8 changed 21 first documents. The largest gap among these was 0.012997, below the 20th-percentile cap of 0.014635. The fixed rule triggered 85/512 validation and 326/2048 test replays. Validation and test had zero remaining first-document differences against the FP32 reference.

| Fresh test, 2,048 queries | FP32 | INT8 | Selective replay |
|---|---:|---:|---:|
| Changed first documents vs FP32 | 0 | 67 | 0 |
| Lost / gained first hits vs FP32 | 0 / 0 | 16 / 8 | 0 / 0 |
| Hit@1 | 0.703125 | 0.699219 | 0.703125 |
| MRR@10 | 0.758789 | 0.756808 | 0.758707 |
| Recall@10 | 0.841390 | 0.840332 | 0.841309 |
| Worst batch relative L2 | 0 | 11.98% | 11.60% |

All 16 lost hits were recovered and the 8 extra hits disappeared. First-document agreement is not 100% relevance. Ranking below first place still changed. Paired 95% bootstrap intervals for replay minus FP32 were [−0.000750, 0.000575] for MRR@10 and [−0.003174, 0.002848] for Recall@10. They include zero and do not prove equivalence. Recall@10 on validation also decreased. The strict quality checks rejected deployment. Preserve the FP32 default.

| Test block | FP32 P95 (ms) | Replay P95 (ms) |
|---|---:|---:|
| 1 | 148.60 | 97.62 |
| 2 | 147.23 | 94.83 |
| 3 | 147.73 | 95.00 |
| 4 | 165.14 | 114.00 |
| 5 | 185.54 | 104.57 |

All five blocks passed the speed checks. The median of block P50s fell from 122.04 to 80.21 ms (34.27%). The median of block P95s fell from 148.60 to 97.62 ms (34.31%). Each block ran both paths once per batch of 32 on the same 64 batches. Both models stayed in memory. The separately recorded INT8 timings are a single pass during scoring. Do not compare those as paired five-block results. Two models cost extra memory. This study did not measure peak RSS.

## Reproduction

First prepare the original splits and Python environments as in [T2_RESULTS.md](T2_RESULTS.md). Then run from the repository root.

```sh
local-results/prepare/bin/python t2_extra.py split
.venv/bin/python t2_extra.py index
.venv/bin/python t2_replay.py > local-results/replay.json
```

Only normalized query text was deduplicated. Related topics may occur across splits. This is a custom 8,192-document subset of public dev judgments with a 64-token limit, not a full-corpus score. Changes in model, hardware, batch size or document pool need new calibration and evaluation.
