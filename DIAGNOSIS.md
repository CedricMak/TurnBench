# Why did dynamic INT8 slow down BGE?

These are exploratory CPU measurements on one Apple M1 Pro. The model is BGE small zh v1.5, with original embedding tables and 24 constant-weight MatMul operations eligible for conversion. Reproduce from the main branch after running `sh setup.sh`.

```sh
.venv/bin/python bge_diagnosis.py
```

The script downloads the pinned model and tokenizer through [public_bench.py](public_bench.py), verifies their hashes, and writes search.json and diagnosis.json to local-results. Use `--only search` or `--only diagnosis` to run one part. Run on an idle machine. Times vary by CPU, load and runtime.

## Screening on 24 calibration queries

[Raw search data](evidence/bge-search.json) includes per-run timings in ms. Each candidate had three warmups and 15 timed calls with the same 24 × 18 input. Five of 17 candidates on each runtime met the 2% relative L2 threshold for last_hidden_state. None also lowered P50 and reduced P95 by at least 5%. The screening run included concurrent profiling activity and a timing outlier in group-3. Treat small differences as inconclusive. No candidate reached the second stage.

ONNX Runtime used DynamicQuantizeMatMul and MatMulIntegerToFloat on the fully converted graph. P95 fell from 72.0 to 28.9 ms, but relative L2 error reached 26.6%. On OpenVINO, ReduceMin and ReduceMax using ref_f32 added about 35.8 ms each in profiler counters. FullyConnected still used acl_f32.

## Controlled OpenVINO comparison

We recorded 16 activation scales and zero points from the calibration batch, then replaced DynamicQuantizeLinear with QuantizeLinear using those constants. We timed the original, dynamic and fixed graphs in forward and reverse order on the first 24 test questions (24 × 20), three warmups and 20 timed calls per graph per round. This diagnostic ran independently of the search decision.

| Graph | P50 round 1 / 2 (ms) | P95 round 1 / 2 (ms) | Relative L2 vs original |
|---|---:|---:|---:|
| Original | 71.72 / 71.77 | 73.74 / 73.10 | 0 |
| Dynamic | 169.93 / 159.58 | 308.96 / 162.48 | 26.81% |
| Fixed | 82.49 / 80.48 | 115.35 / 81.96 | 26.60% |

[Raw diagnostic data](evidence/bge-diagnosis.json) shows that fixed scales removed the costly extrema reductions. FullyConnected counters also changed, so the experiment cannot attribute the entire improvement to reductions. Both converted graphs exceeded the drift limit. **Keep the original for this workload.** Relative L2 measures tensor drift, not retrieval accuracy. The test questions were used in earlier experiments and are not a fresh benchmark.

## Bring your own model

With a trusted original and a candidate with matching interfaces, run

```sh
.venv/bin/python operator_report.py original.onnx candidate.onnx screen.npz > operators.json
.venv/bin/python cpu_search.py original.onnx screen.npz validation.npz --limit 8 > search.json
```

The first command reports executed operator groups and the 15 most expensive nodes per graph. Positive delta_us means more counter time on the candidate. ONNX Runtime uses kernel events from ten calls after three warmups. OpenVINO uses the final cumulative average snapshot including warmups. Fusion, parallel execution and profiling overhead affect counters. Compare within one backend. Use uninstrumented measurements for end-to-end latency.

The second command expects separate representative NPZ batches. Use disjoint examples. Only exact duplicate batches are rejected automatically. For classification add `--classification scores` with the actual output name to require unchanged top classes. All integer outputs must match exactly. The default floating-point threshold is 0.02 per output.

The search tries all eligible direct FP32 initializer MatMuls together, then individual groups sharing an activation, sampled evenly in graph order up to the total limit. It skips Gemm and convolution. This bounded search does not test every subset. The fastest qualifying P95 per backend advances to two validation rounds in opposite orders. Both must pass the same checks or the backend keeps the original. The JSON records node names and the selection. It does not export or deploy a model. Memory and task accuracy need independent evaluation.
