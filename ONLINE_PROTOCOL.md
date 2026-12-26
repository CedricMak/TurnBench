# Online FP32 retrieval study

Design before measurement. Keep all new serving paths opt-in. No INT8, policy
selection or production claims in this experiment.

- Use the pinned T2 index of 8,192 documents. Build reference top tens on the
  current ORT CPU with the original ONNX file, fixed batches of 16 and full
  stable sorting. Use the existing 512 fresh-validation queries as regression
  input. Preserve untouched splits. No result IDs or query strings in evidence.
- Measure four configurations in separate Uvicorn processes, one active at a
  time. ORT FIFO is the existing baseline. Compare OpenVINO FIFO returning
  the full hidden state, then the same model with a graph-side first-token
  Gather, then Gather with length-aware dispatch. Use a 16-row limit and 128
  waiting rows. Queueing never crosses an explicit batch. No artificial waiting.
  Use two inference threads, OpenVINO FP32 CPU, one stream, one OpenBLAS thread.
- Four blocks use consecutive disjoint groups of 128 queries. Rotate process
  order so each configuration runs in each position once. Warm each process
  on a separate 32 calibration queries. Run closed-loop HTTP at concurrency
  1, 8, 32 and 64, rotating concurrency order by block. Repeat the same queries
  across concurrency levels and backends. Server deadline 5 s. No retries.
- Time client request through response parsing. Report per-request latencies,
  successful throughput including failed attempts in wall time, errors, actual
  batch sizes, queue wait, input padding, output bytes, startup, ready RSS and
  sampled process RSS. Use medians of the four block summaries. Include a
  worker's OS high-water RSS when available. No subtraction of unrelated peaks.
- Require zero failed requests and exact ordered top ten on every query. Count
  per-prefix changes, MRR@10 and macro recall, with failed rows scoring zero.
  An execution/configuration error invalidates the run. A performance change
  is descriptive only. Preserve slower cases. Test deadline, overload,
  cancellation, forced reference, batch isolation and shutdown separately.

### Transport check and second experiment (before the corrected runs)

An exploratory run with Uvicorn 0.58.0's CLI `--fd` used a Unix-family
wrapper for an inherited TCP socket. It incurred a roughly 40 ms delay on
small responses. Discard its timings. Start workers with an explicit IPv4
TCP socket, TCP_NODELAY and the asyncio loop for **every** measured path.
The change corrects the harness. It earns no performance credit.

A second four-arm study uses the same rotation, workload, limits and quality
checks. Compare original ORT and a pinned BGE final-layer rewrite, each with
two threads and with the same calibrated thread count. Keep FIFO. The rewrite
retains every key and value but computes the final query and residual only
for token zero. It must preserve ordered top tens and normalized CLS vectors
(relative L2 per row at most 0.02) on calibration and regression. Report
regressions. Never select on regression results.

Screen ORT with 1, 2, 4, 6 and 8 threads up to the CPU affinity count, on
the first 128 calibration queries in fixed batches of 16. Measure both graphs
in three passes, reverse order on the second. One untimed warm batch per
session. Include inference, checks for finite output, normalization, dense
search and ranking. Exclude loading and tokenization. Select the non-baseline
thread count with the lowest median batch latency for the rewrite among
correct pairs (lower P95 then fewer threads break ties). Compare against
two threads even if the selected alternative is slower. Include peak RSS of
each live HTTP worker. Use original ORT and full stable sorting as reference.

### Reduce padding work and verify the retrieval export

For the pinned BGE graph only, compare four ORT CPU paths on two threads
using the same transport, sample sizes, rotations and regression gates.
Run full FP32, final-layer CLS, CLS plus removal of padding in projections
and feed-forward layers, then this packed path with ORT intra-op spinning
off. Keep the original attention mask. Do not concatenate sequences within
attention. Check each row against the full ORT reference on all 512 regression
queries. In addition, use the previous 896-query holdout only for regression,
in its original order and batches of 16. No selection using holdout labels.
Run four warm passes in cyclic order and record timed and quality failures,
per-rank changes, normalized per-row relative L2 and effective token counts.
One warmup batch per model before each pass. Count only inference,
finite checks, normalization, dense scoring and ranking in offline timings.
Include a mixed-length correctness check with input truncation, singletons,
partial batches and query permutations. Never treat synthetic inputs as
performance evidence. No production policy changes.

### Confirm passive scaling and reserve one final correctness check

The first thread sweep exposed a gap between batch and end-to-end latency
under load. Compare the same two-thread ORT baseline against 4, 6 and 8
threads on the packed graph with spinning off. Require at least eight
available CPUs. Use the same four rotations and 512-query regression
procedure. This measures whole configurations, not individual effects.
The reference and all candidates must have zero failures and identical
ordered top tens. Among correct candidates, prefer the highest geometric
mean QPS across the four concurrency levels, calculated from the medians
of the four blocks. Break ties with fewer threads. Call it an across-load
improvement only if all median QPS improve and no median P95 regresses.
Report paired block counts. Keep the original default regardless.

Freeze the selected configuration before evaluating the remaining 109
eligible queries on the pinned pool. Reconstruct the previous 6,528 examples
in order, reject any normalized or truncated token sequence overlap, and
record hashes and final unique sample size. Do one correctness-only pass,
no tuning or timing claim, with original batches of 16 and a partial final
batch. Compare FP32 full stable sort with selected output, normalized
per-query CLS L2, exact rank changes, MRR and Recall. No query text or
document IDs saved. This test consumes the remainder of this particular
pool for future tuning purposes. Documents are shared between splits.

### Persistent clients after the scaling study

The shared HTTPX pool's 32-client P95 regressed even though worker wait
and compute fell. Retain the original result. To examine dependence on the
load generator and trial length, compare the frozen choice (8 threads,
packed, passive) and original two-thread ORT again. Make no further model
or thread selections. One preconnected client per sender, separate metrics
connection, all clients warmed with /health and one calibration query
before timing. Rotate concurrency by block and alternate worker order.
Run all 512 regression queries per level in each of four blocks, rotating
the first example by 128. These are repetitions, not new queries. Keep
the same service, quality checks and deadlines. Report all four levels
including any regressions. Changes in client pooling, warmup and duration
mean this comparison cannot isolate a single cause of tail latency.
