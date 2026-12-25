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

The search tries all eligible direct FP32 initializer MatMuls together, then individual groups sharing an activation, sampled evenly in graph order up to the total limit. It skips Gemm and convolution. This bounded search does not test every subset. The fastest qualifying P95 per backend advances to two validation rounds in opposite orders. Both must pass the same checks or the backend keeps the original. The JSON records node names and the selection. By default no model is exported. Memory and task accuracy need independent evaluation.

## Per-channel weight scales and mixed precision

Reproduce the expanded BGE search from the repository root. Select a new output directory for each run.

```sh
.venv/bin/python bge_diagnosis.py --channel-search --only search --out local-results/bge-channel
.venv/bin/python search_report.py local-results/bge-channel/channel.json local-results/bge-channel/report.html
```

For your own model, use two distinct, representative input batches.

```sh
.venv/bin/python cpu_search.py original.onnx screen.npz validation.npz \
  --per-channel --limit 17 --mixes 10 --repeats 25 \
  --export-dir verified > channel.json
.venv/bin/python search_report.py channel.json report.html
```

- `--per-channel` requests a separate weight scale per output channel. Activation quantization stays dynamic. Omit this option for per-tensor weights.
- `--limit` caps the first stage, including the full conversion. `--mixes` adds up to 32 combinations. A single group must pass output checks on both runtimes to enter the combination pool. Groups are sorted by worst relative L2 across outputs and runtimes. Consecutive windows of this ranking are tested, starting with pairs. This heuristic may miss combinations of distant groups or ones that suit only one runtime.
- The `pareto` list includes output-compatible candidates and the reference that are not dominated on maximum relative L2, P50 and P95. It describes screening measurements only. Each backend selects its fastest qualifying P95 for validation.
- The optional export directory must not exist yet. It is created only after a candidate passes two validation rounds. Check the backend name, trial results and SHA-256 in the JSON before using ort.onnx or ov.onnx. The two files can describe different models. No automatic deployment occurs.

The offline HTML report is in Chinese. Click a plan to see its ONNX nodes. Negative P95 change means faster execution. Green marks the selected plan. A diamond marks a Pareto point.

### BGE retrieval check before export

The BGE wrapper uses a fresh output directory and stages models in temporary storage. It checks the six-document index and all 72 queries with batches of 24, 8 and 1. Each model builds its own index. Any relative L2 violation or previously correct answer becoming incorrect blocks approval. A rejected finalist can trigger one backup attempt using the lowest screening P95 among other qualifying candidates with drift at most 1.5%. The backup must pass both timing rounds and the same retrieval checks. This extra policy is specific to BGE. The generic CLI has no knowledge of retrieval labels.

In the [recorded run](evidence/bge-channel.json), 17 of 27 plans passed output screening on each runtime. OpenVINO had no qualifying speedup. On ONNX Runtime, mix-13-0-3 lowered validation P95 from 80.07 to 75.31 ms and from 78.82 to 71.25 ms with 1.93% drift. At batch size 8 it lost one correct answer (52 to 51) and exceeded 2% drift in one batch. The backup mix-1-13-0 kept drift within tolerance, but lost one answer at batch size 24 and missed the second timing threshold. Its first timing baseline had a large outlier. These are exploratory results using previously examined questions. The backup rule was introduced after observing the initial failure.

Read `selected` as the preliminary choice and `recommendation` as the result after the BGE checks. Only approved files appear under approved/ or approved-backup/. Neither runtime earned an export in this run.

## Separating query and index error

On the same M1 Pro, [four combinations of query and index precision](evidence/bge-cross.json) reproduce the original retrieval results before changing either side. Query 30 (zero-based 29) asks about restoring a deleted article. The correct document initially scores 0.60148 against a 0.60 cutoff. With 24 queries per batch, mix-13-0-3 lowers the score to 0.59990 even with the original index. For mix-1-13-0 the mixed query and original index score 0.60066, while converting both sides scores 0.59981. The latter plan can recover this answer by reusing the FP32 index.

[Fixed-index replay](evidence/bge-fixed-index.json) tested ten mixed query encoders against the original six-document index. Seven passed the drift and no-lost-answer rules at all three batch sizes. Only mix-1-13-0 passed both initial latency rounds. Its second reference P95 spiked to 163 ms, so we also ran a [paired confirmation](evidence/bge-paired.json) with alternating order. Each of five blocks contains 30 calls per model, cycling through three pre-tokenized batches of 24. Timing includes model inference, CLS normalization, similarity and thresholding. It excludes tokenization and building the index.

| Block | Original P95 (ms) | Mixed P95 (ms) | Lower P50 and at least 5% lower P95 |
|---|---:|---:|---|
| 1 | 78.23 | 73.55 | Yes |
| 2 | 78.23 | 73.07 | Yes |
| 3 | 92.24 | 83.64 | Yes |
| 4 | 92.35 | 88.30 | No |
| 5 | 86.88 | 81.21 | Yes |

The median of block P95s fell 6.53%. The candidate missed one block, so it remains experimental. It scored 52/72 at batch 24 and 53/72 at batches 8 and 1, compared with 52/72 for the original at each size. No previously correct answer was lost. These queries informed the design and selection. Results do not establish generalization.

```sh
.venv/bin/python bge_cross.py > cross.json
.venv/bin/python bge_fixed_index.py > fixed-index.json
.venv/bin/python bge_fixed_index.py --confirm mix-1-13-0 > paired.json
```

Use the pinned dependencies. Cross-checking requires byte-identical candidate files and matching predictions. The fixed-index scripts use only ONNX Runtime CPU and do not export models.
