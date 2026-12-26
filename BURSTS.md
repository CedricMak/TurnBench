# Concurrent identical searches

[中文说明](#中文说明) · [Raw request timings](evidence/epyc-bursts.json) · [Startup trials](evidence/epyc-startup.json)

Use `python fast_demo.py --dispatch coalesce` for traffic with simultaneous
copies of the same query. For Docker, add `--dispatch coalesce` to the
[FP32 example](ONLINE.md#run-the-demo). The ASGI environment option is
`TURN_DISPATCH=coalesce`. FIFO remains the default.

At each dispatch, TurnBench takes the same FIFO group, computes each exact
query string once and slices the ranked results to each caller's requested
length. Case, whitespace and Unicode differences remain distinct. Requests
retain their own queue slots, deadlines and cancellation. There is no extra
wait for duplicates and no reuse after dispatch. This mode is limited to
FP32. Explicit `/batch` requests and forced comparisons keep every row.

The search page shows a refreshable count in this mode. In `/metrics`,
`turnbench_coalesced_total` counts avoided rows. The response `batch`,
`turnbench_batch_rows` and `turnbench_inflight` measure physical inference
rows. `turnbench_routes_total` counts logical rows. Successful requests with
different values of k can share the same physical result.

## Measurements

AMD EPYC 9V74 guest with 9 visible CPUs, Linux x86-64, Python 3.12.16,
ORT 1.32.0. Four paired blocks, identical `ort-passive` models, 8 threads.
The test uses a different index and query set from [the earlier study](ONLINE.md).

| Clients | Copies | FIFO → coalesced requests/s | P95 ms | Fewer model rows | QPS wins |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 118.90 → 123.61 | 11.17 → 10.40 | 0 / 512 | 1 of 4 |
| 32 | 1 | 478.41 → 509.14 | 85.65 → 77.76 | 0 / 512 | 3 of 4 |
| 32 | 2 | 501.87 → 777.97 | 94.42 → 57.17 | 491 / 1,024 | 4 of 4 |
| 32 | 8 | 519.30 → 988.04 | 79.47 → 57.92 | 3,217 / 4,096 | 4 of 4 |

All 12,288 timed requests succeeded and matched the reference top ten in
order. The 512 distinct measured queries scored MRR@10 of 0.76070 and
macro Recall@10 of 0.83431 against labels in this pool. The all-distinct
runs avoided zero rows. Timing variation there does not establish a benefit.
Copies in different physical batches still run independently.

## Demo startup

The native service checks the same packed session it then serves. It keeps
the original session only for the initial baseline run. An explicit reference
comparison after startup still loads a separate original session on demand.
Cached graphs are checked against the pinned hash at load time. If fewer
than 44 of 48 fixed demo labels rank first, or if the vector or ranking check
fails, startup stops.

Six paired, alternating launches of separate two-thread processes measured
elapsed time through the first successful loopback health response, polled
every 10 ms. The median fell from 1,479.56 ms at
[8f8938e](https://github.com/CedricMak/TurnBench/commit/8f8938e776549036737bf4b436fb701cf715aee0)
to 1,211.02 ms with session reuse. All six pairs improved. Each process
used the same prepared six-document bundle. This excludes downloads,
first export and the subsequent HTTP comparison of all 48 demo queries.

## Reproduce

Use Python 3.12 on Linux or macOS. The fixture builder downloads pinned
public data if missing and writes only to a new destination. It needs disk
space for the T2 parquet files, two FP32 graphs and the index. Run the
benchmark on an idle machine with at least eight available CPUs.

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt pyarrow==25.0.1
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python burst_fixture.py
python burst_bench.py
# Recheck the recorded result without fetching any models.
python burst_bench.py --read evidence/epyc-bursts.json
```

For the launch comparison, run `python fast_demo.py --threads 2 --check` once.
Then run `python demo_startup.py --baseline ../TurnBench-8f8938e` with a
trusted checkout of that revision. This executes code from both directories.

## Protocol

Use a new document pool from the same pinned T2 snapshot. Order document IDs
with the original hash, skip the first 8,192 IDs, then take the first 8,192
documents distinct from both the old pool and one another after BGE truncation
to 64 tokens. Exclude every query with a positive in the old pool and every
matching truncated query sequence. In hash order, take 32 warmup queries and
four disjoint blocks of 128 queries with a positive in the new pool. Build the
reference on the new index using the original FP32 ONNX file, two CPU threads,
batches of 16 and stable full sorting. Compare the ordered top ten of each
response, including repeat requests, with that reference.

Run separate loopback HTTP workers for FIFO and coalescing. Use the same
packed graph with spinning disabled, eight threads, FIFO arrival order,
one OpenBLAS thread, 16 rows per dispatch, 128 waiting rows and a five-second
deadline. Alternate worker order by block. Rotate these four traffic patterns
in each block, with a separate warmed persistent connection per sender.

| Senders | Consecutive copies per query | Requests per block and worker |
|---:|---:|---:|
| 1 | 1 | 128 |
| 32 | 1 | 128 |
| 32 | 2 | 256 |
| 32 | 8 | 1,024 |

The senders share one ordered iterator. Arrival order and physical batch
boundaries can differ. Repetition is synthetic. No waiting to fill batches,
response cache or retries. Count all timed requests, errors, actual model
rows and avoided rows. Require no errors and no changed ordered prefix.
Report the median of the four per-block QPS and P95 values for each arm,
plus paired wins. Treat shared machine timings as descriptive. Do not use
this experiment to select a new default or tune thresholds.

## 中文说明

重复请求集中到达时，运行 `python fast_demo.py --dispatch coalesce`。
使用 Docker 时在 FP32 部署命令中加同一参数。打开搜索页下方的合并统计，
点击“刷新计数”即可查看服务启动以来省去的推理行数。默认调度仍为 FIFO。

服务仅对同一批次内文本完全相同的单条搜索共享计算，不额外等待。
每个请求独立占用队列名额，单独处理超时、取消和返回条数。大小写、空格与
Unicode 差异均保留。跨批次不复用结果。显式批量查询和强制对照始终保留原始行数。

新文档池含 8,192 篇文档，排除了旧池文档和截断后重复的词元序列。
查询同样排除了旧池中的正例关联及截断后的重复序列。32 条预热，512 条计时，
按固定顺序人为构造重复流量。12,288 次请求均成功，与原始模型相比前十名顺序全部一致。
32 并发时，每条连续发送两次的吞吐量提高 55.0%，P95 降低 39.5%。
连续发送八次时，吞吐量提高 90.3%，P95 降低 27.1%。
全部查询都不同时没有省去推理行，单客户端只有一轮吞吐量更高。
不同批次、不同负载和其他硬件上的收益需要实测。

原生演示复用通过自检的优化模型。已有索引时，双线程启动至健康检查成功的
中位时间从 1.48 秒降至 1.21 秒。两版各启动 6 次，每次启动后均核对 48 条查询。
下载和首次建图耗时未计入。原始数据见页首，复测命令见上文。
