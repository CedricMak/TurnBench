# T2 fixed-index protocol, version 1

This is an external subset experiment on the C-MTEB T2Retrieval dev judgments, not an official leaderboard score. Freeze the existing mix-1-13-0 and original BGE encoders from evidence/bge-channel.json. Use ONNX Runtime CPU, two intra-op threads, FP32 document index, normalized CLS cosine, no query instruction, 64 tokens including special tokens, batch 32. Text after 64 tokens is lost.

Order IDs by SHA-256 of turnbench-t2-v1/ followed by ID. Keep the first 8192 documents independently of labels. Keep queries with at least one positive in this pool. Deduplicate by NFKC casefolded query with whitespace removed. Take 512 for calibration (warmup and timing), 512 for validation and 2048 for a separate test. Do not tune on any split. Run both models even when validation fails, for reporting only.

Report macro MRR@10 (primary), macro Recall@10 over in-pool positives and top-1 hit rate. Resolve ties by document pool position. Report paired changes with 2000 query bootstrap resamples, seed 2026, percentile 95% intervals. Count newly lost and gained top-1 hits separately. Report worst whole-batch relative L2 on last_hidden_state. Measure five alternating blocks on calibration only, one pass of 16 batches per model per block. Include inference, normalization, exact dense search and top-10 sorting. Exclude tokenization, index build and compilation.

Keep the original if either evaluation split has any lost top-1 hits, lower mean MRR@10 or Recall@10, or any batch above 2% relative L2. Each timing block must also improve P50 and reduce P95 by at least 5%. Never auto-deploy. Coverage is conditional on in-pool positives. Query splits share an index and are not topic-separated.
