# T2 mixed precision screen

This is an offline follow-up to [ordered replay](CPU_STUDY.md). No serving changes.
Keep the same pinned ORT CPU model, FP32 index, 64-token limit, 16-row batches,
two inference threads and one OpenBLAS thread. Only read calibration (512 queries)
and previously used fresh-validation (512). Leave the regression and unused queries alone.

1. Freeze five dynamic per-channel INT8 plans from bge-channel.json before running.
   Use one early projection (group-1), one late projection (group-13), two middle
   projections (mix-5-9), five projections (mix-1-13-0), and all 24 eligible MatMuls.
   Check transformed node coverage and record candidate hashes.
2. For k=3 and 10, fit the existing per-boundary thresholds from calibration only.
   Record raw ordered drift, uncorrected worst batch relative L2 and the number
   of rows the rule would replay. Exclude candidates with raw L2 above 2%,
   residual calibration changes, or 100% replay. Minimize replay count, then
   prefer more quantized nodes and finally lexical plan name. Lock both decisions
   before reading validation. No survivor means keep FP32.
3. For each selected plan, warm up on the first calibration batch, then run
   two blocks of 32 paired validation batches. Alternate first path by batch
   and block. Include inference, scoring, exact selection and FP32 replay.
   Exclude input encoding, compilation, quality checks and HTTP. Validate every
   timed result. Record per-position and ordered prefix drift, replay counts,
   relative L2, MRR@k, recall@k and raw times. Abort on execution error.
4. Require identical ordered prefixes, corrected L2 at most 2%, some INT8-only
   rows, lower P50 and at least 5% lower P95 in both blocks. No promotion even
   if screening passes. Repeated samples and previously used validation data
   cannot substitute for new test queries.
