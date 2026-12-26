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
