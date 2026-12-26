# Variable-length FP32 CPU study

Use the pinned 8,192-document T2 FP32 index and previously observed 512 fresh-validation
queries only. Evaluate a bounded offline search window of 64 queries with batches of
16. Truncate at 64 tokens. Preserve input order on return. No deadline or network.

Compare ONNX Runtime and OpenVINO with dynamic lengths in original order and with
stable length sorting inside each window. Include static OpenVINO with the same
sorting and four possible widths (16, 24, 32, 64). Do not reorder across windows.
Use two inference threads, disable ORT intra-op spinning, OpenVINO CPU FP32 hint
and one stream, one OpenBLAS thread. Compile once per used shape. Count padding
slots and first-use compilation separately. Compare measured total cold window
passes and warm times separately. Models are resident concurrently.

Measure the first complete pass of each path, then five warm blocks. Rotate
the five paths cyclically by window and block so each path occupies each position
once for each window. Time from input strings through tokenization, packing,
execution, scoring, ordered top ten and restoration of original positions.
Exclude disk I/O, JSON, model initialization in warm passes and quality checks.
Check all timed outputs against ORT in original order for the same window. Record
changed ordered prefixes, full-window relative L2 on normalized CLS embeddings
and worst individual embedding drift. Require exact rankings and at most 2%
relative L2 at both levels. Reject execution errors. Compare paired times using
the same eight distinct windows. No service or default backend changes.
