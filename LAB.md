# CPU Lab protocol

[中文验收记录](VERIFICATION.zh-CN.md) · [Offline demo (ZIP)](https://github.com/CedricMak/TurnBench/raw/refs/heads/main/demo/TurnBench-offline.zip) · [Agent](lab_agent.py) · [HTTP experiments](cpu_trials.py)

## Run and inspect

Use Python 3.12 on Linux or macOS in the repository root. The HTTP harness passes bound loopback sockets to short-lived subprocesses and therefore requires POSIX. For the recorded results alone, download the ZIP above, extract it and open `TurnBench.html` locally. It embeds the comparison tables and the four decision traces.

For a quick read without packages, see [the archive reader](START.md). On x86 macOS, replace the install line below with `python -m pip install -r requirements-intel-mac.txt`.

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python turnbench.py doctor
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENVINO_TELEMETRY_OPTOUT=1
python lab.py
```

Visit [the lab](http://127.0.0.1:18773/lab) and select a goal. The same process exposes [search](http://127.0.0.1:18773/), [batch checks](http://127.0.0.1:18773/calibration), [API documentation](http://127.0.0.1:18773/docs) and [Prometheus metrics](http://127.0.0.1:18773/metrics). The existing `fast_demo.py` and Docker entry points do not expose job management.

Each job owns at most one benchmark subprocess at a time. It never changes the serving configuration. Close other CPU-heavy programs before collecting measurements. One job can run at a time. The five most recent jobs are retained in memory, including failed or cancelled jobs. Download completed reports before shutting down. A full queue rejects another start with HTTP 409. A scheduled job has a 300-second limit, with cleanup allowed to finish. Cancellation waits for any native reference preparation to return. A failed candidate can trigger a different probe. A failed reference stops the experiment.

The CLI runs a single goal directly. The following examples also show the independent consistency check and the end-to-end scenario suite.

```sh
python lab.py --run local-results/result.json --objective latency --clients 8 --traffic cyclic --p95-ms 500
python lab.py --verify local-results/result.json
python lab_suite.py
python lab_suite.py --verify evidence/epyc-goals.json
python review.py
```

The suite expects three feasible 500 ms targets and one infeasible 1 ms target on the tested equipment. On a slower host a suite failure may be a real latency miss. The verifier replays planning, checks the graph and query fingerprints, recalculates QPS, P95, CPU cost and ordered differences, and recomputes the verdict. It checks internal consistency. Reproducing the reference vectors and timings requires a live rerun.

## How the agent chooses

This is a finite-state experiment agent. It takes typed goals and uses a fixed set of model and measurement tools. It does not require an LLM, API key, arbitrary command runner or user-supplied model URL.

1. Validate the pinned six-document demo and construct ordered FP32 top-three references. Check for at least 44 first-choice label hits on the 48 fixed questions. All decisions are conditional on this corpus and question pool.
2. Use questions 1–16 for screening. A warmed client per sender makes a total of 64 measured requests. Cyclic traffic rotates the 16 questions. Burst traffic submits four adjacent copies of each. There can be simultaneous repeats in either pattern.
3. Measure two-thread ORT FIFO first. Try a packed passive ORT worker using the available thread budget, halving it for the CPU-cost objective or one client. The budget reserves one logical CPU where possible and caps at eight. Compare equal-thread FIFO for bursts or observed sharing/deferrals. A poor result can trigger different threads or OpenVINO CPU. The tool list is bounded to the baseline and up to four challengers.
4. Reject any trial with a changed ordered top three or a P95 above the target. Among eligible challengers, choose the best measured objective. Use questions 17–32 and 33–48 for confirmation, 128 requests per trial, in baseline/candidate then candidate/baseline order. If no challenger qualifies, confirm only the baseline.
5. If both paths meet the target, require at least 5% improvement in the objective **in each confirmation block**, P95 at most 105% of baseline and throughput at least 95% of baseline. Keep a feasible baseline on mixed evidence. If only the challenger satisfies both blocks, recommend it. If neither qualifies, abstain.

CPU cost is worker user plus system time divided by request count. P95 uses linear interpolation of per-request wall times. Processes are restarted between trials. Startup and warmup are excluded from timing. The two checks help reject unstable candidates but are too few to demonstrate statistical significance.

## Rebuild the larger T2 experiment

Use a fresh destination. The [fixture builder](burst_fixture.py) checks the pinned source files, filters token collisions after truncation and creates a separate 8,192-document index, 32 warm-up queries and 512 measured queries. Files are cached locally. Weights and query text are excluded from the raw reports.

```sh
python -m pip install pyarrow==25.0.1
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENVINO_TELEMETRY_OPTOUT=1
python burst_fixture.py
python cpu_trials.py --out local-results/matrix.json
python cpu_trials.py --soak 600 --out local-results/soak.json
python locality.py
```

The final locality command requires Linux with two allowed logical CPUs. For Intel Mac, use the x86 dependency pins in the [paired Intel job](.github/workflows/tests.yml), use `--intel` for the matrix and omit the Linux-only command. A manual CPU workflow runs the paired job, as does a push whose head message contains `[intel-matrix]`.

The first recorded [Intel run](https://github.com/CedricMak/TurnBench/actions/runs/52011964587/job/160816201222) and [AMD run](evidence/epyc-matrix.json) used the same query and document digests. Each machine builds its own index and compares against its own ORT FP32 reference using a full stable sort. Hardware, numerical libraries and thread counts differ. Each host runs two disjoint 256-query blocks, reversing configuration and workload order in the second block. The 32-client repeat workload uses the first 64 queries of that block four times each. Each of the three configurations sees 2,560 timed requests. Do not treat those as 2,560 distinct questions.

| Path | Graph | Worker threads | Dispatch |
| --- | --- | ---: | --- |
| Original | Original ORT FP32 | 2 | FIFO |
| Packed FIFO | Packed FP32, passive workers | 3 Intel / 8 AMD | FIFO |
| Hybrid | Same packed graph | 3 Intel / 8 AMD | Hybrid |

Each process has one bounded queue with 128 slots, a maximum of 16 rows per inference and a 5 s deadline. All clients reuse warmed loopback TCP connections. Each trial records per-request times, failures, ranking comparisons, token and padding counts, CPU time, sampled RSS and batch metrics. The two-block medians can hide substantial run-to-run variance, especially on shared runners. Always inspect the paired rows before interpreting a gap.

### Why the queue sometimes does nothing

Hybrid considers at most twice the batch limit without waiting for arrivals. For each proposed partition it adds the costs of both groups. A group's cost is its count of exact distinct texts times 1,024 plus squared length **inside the multiplier**, i.e. `unique × (1024 + max_length²)`. Length is a capped character approximation. The fixed term discourages splitting duplicates. Only a predicted reduction of at least 10% can reorder the window. This is a heuristic for a graph with compact token-local operations and padded attention.

The oldest item stays first. Remaining deferred items get the next dispatch. Any deferred item or deadline within 50 ms forces FIFO selection. Identical texts may still share one physical row after selection. Each caller retains its own result length, cancellation and deadline. Explicit batches never share or reorder. The [tests](test_hybrid.py) cover these invariants. The [older coalescing study](BURSTS.md) isolates exact duplicate sharing.

### Resource diagnostics

The original matrix predates the dedicated executor. The [Intel repeat](evidence/intel-dedicated-matrix.json) and [the matching CI job](https://github.com/CedricMak/TurnBench/actions/runs/52013645479/job/160821571620) record the new executor. The [first soak](evidence/epyc-soak.json) and [dedicated executor soak](evidence/epyc-dedicated.json) each ran for ten minutes on the AMD guest. Each soak window submits 512 timed requests, rotating 8, 32, 64 and 32 clients. Every tenth window also sends malformed input, a 16-row batch with a 1 ms deadline and a correctly ranked canary. The expected sequence is HTTP 422, 504 and 200. Warmup and these deliberate probes are excluded from the timed failure count.

Linux task snapshots match surviving thread IDs across each window, including connection warmup for the matrix and soak. They record voluntary and involuntary context switches and, where available, summed run-queue wait. Missing task data is unavailable, never inferred to be zero. Sampled RSS is a process measurement and can miss short peaks. The locality probe holds the number and shape of dot products fixed while changing thread placement and memory reuse. It tests sensitivity to the working set. It cannot directly count hardware cache misses.
