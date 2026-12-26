# CPU experiments after v0.5.0

Fix the following design before reading new performance results. Keep serving policy unchanged.

1. **Ordered retrieval.** Rebuild the pinned 8,192-document T2 FP32 index on the target CPU. Use ONNX Runtime, two inference threads, one OpenBLAS thread, 64-token limit and batches of 16. Reproduce the legacy top-one gap rule with the published threshold and full per-channel dynamic INT8 MatMul candidate. For a second candidate, fit ten cutoffs on the 512 calibration queries. At each depth j, take the maximum INT8 score gap between j and j+1 among rows whose *set* of top j documents differs from FP32, or zero if none. Replay a row once if any gap is at or below its cutoff. This includes rank 11. No validation tuning or cap. Check the 512 fresh-validation queries and use the 896 holdout queries only as regression data. Preserve the remaining unseen queries. No deployment from these runs.
2. **Exact selection.** Compare stable full sorting with partial selection on identical cached FP32 score matrices from the regression set. Resolve score ties by original document position, including at the boundary. Require exact ordered equality. Separately measure FP32 inference including scoring and selection with both algorithms. Do not attribute a kernel ratio to the service.
3. **Timing and rejection.** First run untimed quality checks. Record per-batch wall times, alternating or rotating execution order. No HTTP, tokenization, compilation or index build in these measurements. Require zero ordered differences, no loss of MRR@10, Recall@10 or first hits, and worst batch relative L2 at most 2% on validation before considering INT8. Reject on any error. Keep rejected cases in regression measurements. Require lower median and at least 5% lower P95 before further trials. A pass would still require independent queries and repeated HTTP validation.
4. **Backend comparison.** Use the 48 demo queries, batches 1, 4, 8, 16 and fixed padding to 32 tokens. Compare ONNX Runtime CPU, dynamic OpenVINO CPU and reshaped static OpenVINO CPU on identical tensors. Rotate all six execution orders. Check actual placement, all output elements for finiteness, ordered top three and batch relative L2 against ORT (2% limit). Report compilation separately. Do not infer a hardware result from another host.

## Follow-up after the first four-path run

The first FP32 partial selection P50 increased while P95 decreased. Retain that result.
Run four additional paired FP32-only blocks on the same 56 regression batches after
one warm-up pair. Alternate first path by batch and block. Check identical scores
and ordered top ten every time. Publish all blocks and the median of the 56
within-batch mean latency differences (full minus partial). Bootstrap the 56
batch groups, keeping repetitions together, with seed 2026 and 2,000 samples.
This describes this workload on this host. It does not establish an HTTP speedup.
