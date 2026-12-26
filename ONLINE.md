# FP32 retrieval under load

[中文说明](#中文说明) · [Interactive local report](cpu-online.html) · [Design and amendments](ONLINE_PROTOCOL.md)

Use the original two-thread ONNX Runtime (ORT) service as a starting point for single requests. For sustained concurrent retrieval, try `ort-passive` and measure the tail latency on your own traffic. The default service, INT8 thresholds and T2 guard for k above one are unchanged. All results on this page use FP32 with the same index. No INT8 inference or selective replay was used.

[Concurrent duplicate requests and faster native startup](BURSTS.md) use a separate input pool for the HTTP comparison.

## Run the demo

Use Python 3.12 in the project directory, ideally in a clean virtual environment.

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python fast_demo.py
```

Open [local search](http://127.0.0.1:18771/) or [batch comparison](http://127.0.0.1:18771/calibration). Stop with Ctrl+C. The first launch downloads the pinned model and tokenizer, builds the six-document index, and writes a separate derived graph. The script checks 48 demo queries and stops if any ordered top three changes or any normalized CLS vector exceeds 2% relative L2 error. Here 44 first results matched the labels, and all 48 matched the original top three. This is a startup check. It cannot guarantee relevance or equivalence on other corpora.

Use `--check` to exit after checking, `--port` to change the port, or `--threads` to set the ORT thread budget. The demo uses up to eight threads and leaves one logical CPU available where possible, accounting for affinity and the Linux cgroup v2 quota when visible. It does not pin or reserve cores. On a busy machine, try two threads. Use trusted model bundles and keep the service local.

Docker Compose can seed the export on a writable volume and mount it read-only in the server. Use a separate project for each corpus. For custom documents add `--documents my-documents.json`, or substitute `--bundle local-results/api` for the T2 corpus.

```sh
python deploy.py --project turnbench-fast --port 18772 --backend ort-passive --threads 8 --queue 128 --batch 16 --timeout-ms 5000
python packed_check.py --port 18772
docker compose -p turnbench-fast down
```

Run `packed_check.py` only on the **idle six-document demo**. Skip this step for custom corpora. The check sends three batches of 16 queries to each graph. It requires identical ordered top threes, at least 44 first-place hits on the fixed 48 labels, and the expected output byte counts on both paths. The service counters include all traffic. The first forced comparison loads the original model into a second session until shutdown. GitHub Actions runs this check in a fresh Compose project using two CPU threads. The script also works with `fast_demo.py` on port 18771.

Model downloads and cache hits now use streaming SHA-256 verification. With a cached 94,851,877-byte FP32 model on Linux and CPython 3.12, the median peak process RSS across three fresh processes dropped from 106.5 to 16.25 MiB. Each process imported `model_assets`, started `tracemalloc`, called `fetch(Path('.models'), 'fp32.onnx')` once and read `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`. This measures the cache check alone. Model compilation and serving have separate memory costs.

The native startup check retains the reference vectors and rankings, then releases the reference session before loading the packed graph. On Linux with CPython 3.12 and ORT 1.32.0, four pairs of fresh processes ran `python fast_demo.py --threads 2 --check` on the same prepared demo bundle. Alternating which revision ran first, median peak RSS from `wait4` fell from 313.5 MiB at `20e054d` to 210.5 MiB. All eight runs had the same rankings and vector errors. This measurement excludes initial export, HTTP serving and later forced comparisons. It is separate from the cache check above.

The independent Intel Mac job checks both a new and a reused demo bundle. To compare the CPU image fixture, extract `cpu-raw-ubuntu-latest` and `intel-mac-cpu` from the **same run** into one folder, then pass both JSON files to `python device_report.py ubuntu-latest.json macos-15-intel.json`. The normal Apple Silicon job still runs separately. The Intel Mac uses older CPU runtimes, so timings reflect both software and hardware.

### How the graph changes

BGE uses the first token (CLS) to represent a query. In the final transformer layer, CLS still needs **all** keys and values. Only the CLS query, residual and subsequent feed-forward computation contribute to the returned embedding. The derived graph returns one 512-float vector per query. This cuts the tensor transferred from the runtime to Python to 2 KiB per query. It does not reduce the HTTP response size by that amount.

For padded batches, the packed graph uses the attention mask to gather valid token positions. Dense projections and feed-forward layers work on these rows. Before attention it restores the batch and sequence axes. Attention is still masked and isolated per query. The pinned tokenizer adds CLS at position zero and pads on the right. Model, tokenizer and derived export hashes are checked. Rewriting is specific to this ONNX export.

| Backend | Retrieval computation | ORT spin |
|---|---|---|
| ort | Original hidden states, default | Default |
| ort-cls | Only CLS in final query and residual | Default |
| ort-packed | CLS and compact token projections | Default |
| ort-passive | Same packed graph | Off |
| ov | OpenVINO returns all hidden states | n/a |
| ov-cls | OpenVINO gathers CLS at the output | n/a |

Use `--backend` with deploy.py or `TURN_BACKEND` with Uvicorn. Alternative settings require FP mode. OpenVINO uses two threads, one stream and the f32 hint. For ORT set `TURN_THREADS` (1–64). Use `TURN_DISPATCH=length` or `--dispatch length` to compare length grouping against FIFO. The scheduler never waits just to fill a batch. It considers up to twice the row limit, keeps the first arrival, and reorders only to reduce estimated padding. Character count is a proxy. A skipped row has priority at the next dispatch. A deadline within 50 ms keeps FIFO. Explicit batches stay isolated. Cancellation removes waiting work, but cannot interrupt native inference already in progress.

`/health` reports the backend, scheduler and runtime. `/metrics` exposes deferred rows, tokens, padded slots and FP32 output bytes. Explicit `force_fp32` on `/batch` loads original two-thread ORT on demand and keeps it resident if needed. The first comparison can incur compilation time and extra memory. HTTP studies used only `/search` with a separate offline reference.

## Results

![Warmed client study](demo/online.svg)

Linux x86-64 guest, AMD EPYC 9V74, 9 visible logical CPUs, Python 3.12.16, ORT 1.32.0, OpenVINO 2026.5.1, one OpenBLAS thread. The CPU model name contains 80-Core, but this guest had nine CPUs available. The guest lacked full sysfs topology information. No new Intel, GPU, NPU or Apple measurements. All HTTP timings use loopback, one server process and a local load generator. Four blocks rotate the order of workloads. Each figure below is a median of the four block statistics. The CPU columns in the report use worker CPU seconds divided by elapsed seconds. No absolute throughput guarantee is implied.

| Persistent clients | ORT → packed requests/s | P50 ms | P95 ms | Blocks with higher QPS |
|---:|---:|---:|---:|---:|
| 1 | 103.90 → 100.64 | 8.86 → 9.04 | 12.95 → 14.87 | 2/4 |
| 8 | 189.55 → 260.61 | 39.89 → 27.58 | 60.54 → 44.58 | 4/4 |
| 32 | 221.64 → 436.03 | 136.95 → 69.53 | 203.34 → 97.82 | 4/4 |
| 64 | 202.64 → 441.22 | 310.23 → 135.48 | 408.60 → 162.76 | 4/4 |

Each sender reused a warmed client for 512 queries per block across the whole group. This compares full configurations including thread count. At 64 clients average CPU use rose from 2.07 to 3.04 cores. Median sampled peak RSS over the four levels was 240.71 and 233.24 MiB respectively. Linux high-water RSS was about 246 MiB for both. Startup increased from 851 to 976 ms with prepared model files. Sampling excludes graph preparation. Do not infer large memory savings from smaller output tensors.

The earlier [shared-pool scaling experiment](evidence/epyc-scale.json) used 128 queries per block and selected eight threads by geometric mean throughput. At 32 clients throughput rose from 263.04 to 320.10 requests/s but P95 rose from **179.54 to 257.40 ms**. It failed the across-load performance gate. Changing the pool, warmup and duration together prevents a causal explanation. The persistent run retains the frozen selection. No tuning on the remainder. A preliminary Uvicorn file-descriptor issue was corrected on both sides before measurement.

- [OpenVINO](evidence/epyc-live.json). Returning just CLS reduced output bytes. Length scheduling deferred 114 rows and showed mixed latency. At 32 clients original ORT delivered 221.57 requests/s, OpenVINO 226.67 and OpenVINO CLS with grouping 182.30. The OpenVINO workers used about 400 MiB at sampled peak.
- [Thread calibration](evidence/epyc-tuned.json). The eight-thread CLS graph minimized calibration P50. Using eight threads with spinning under HTTP load interfered with throughput in some blocks. At 32 clients, P95 for the full graph rose from 229.98 to 462.99 ms. These are descriptive observations.
- [Graph comparison](evidence/epyc-packed.json). At two threads and 32 clients, full ORT delivered 207.10 requests/s and the packed graph with spinning disabled delivered 285.83. On the separate 896-row regression set, 11,131 of 17,216 padded positions were real tokens. For 56 batches of 16 run four times with two threads, the original and packed graphs with default spin had P50 of 92.67 and 49.99 ms and P95 of 120.48 and 63.18 ms. Both quantiles improved in all four passes. These timings include inference, normalization, dense scoring and ranking, excluding tokenization, loading and HTTP.
- [Persistent HTTP](evidence/epyc-steady.json). In total the five studies recorded 49,152 measured requests across 512 distinct regression queries, zero request failures and zero ordered top-ten changes. MRR@10 was 0.77030, macro Recall@10 was 0.84277. Reports contain no text or document IDs.
- [Final quality check](evidence/epyc-remainder.json). The last 109 eligible queries had no truncated-token overlap with the previous 6,528. Ordered top tens matched for all 109, worst normalized relative L2 was 8.04 × 10⁻⁷ or lower, MRR@10 was 0.72711 and Recall@10 was 0.81651 for both paths. These queries share the same 8,192-document pool. Future tuning requires new independent evaluation data.

## Run the experiments

Rebuild the T2 inputs and API bundle as described in [CPU_STUDY.md](CPU_STUDY.md#reproduce--复现) through `python api_bundle.py`. The last audit also needs pyarrow 25.0.1 in the running environment. Run experiments sequentially on Linux or macOS. Each writes under local-results. Scaling and persistent tests need at least eight available CPUs. The study CLI exits nonzero on fidelity or execution failures. Performance is evaluated separately.

```sh
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python cls_model.py
python cls_model.py --packed
python online_bench.py
python online_bench.py --tune
python online_bench.py --packed
python online_bench.py --scale
python -m pip install pyarrow==25.0.1
python remainder_audit.py
python online_bench.py --steady
python -m unittest -q
python online_report.py
```

The report generator rebuilds the **recorded** EPYC report in this checkout from evidence. The steady protocol fixes eight threads, regardless of any local selection. The remainder is now public regression evidence. Do not reuse it as an unseen test. Offline CLI example with the prepared T2 bundle and a UTF-8 query file:

```sh
python bulk_search.py search --bundle local-results/api --backend ort-packed --threads 8 --k 10 --verify < queries.txt
```

Bulk ORT disables spinning. Verification checks the ordered top k and normalized vectors, and can return reference results for the entire window. It adds another inference pass. See [BULK.md](BULK.md).

## 中文说明

[同批重复请求合并与原生启动优化](BURSTS.md#中文说明)使用了独立的 HTTP 评测池。

在项目根目录使用 Python 3.12。安装依赖后执行 `python fast_demo.py`，浏览器打开 [http://127.0.0.1:18771/](http://127.0.0.1:18771/)。首次运行下载指定版本的 BGE 模型和分词器，建立六篇演示文档的索引。程序按可用 CPU 数选择线程，最多 8 个，可用 `--threads 2` 降低占用。只想核对模型可运行 `python fast_demo.py --check`。48 条示例查询全部保持前三名顺序，首位答对 44 条。点击“批量与验证”可强制对照原始 ORT。第一次对照要额外加载原模型，后续会常驻内存。

用 Docker 运行上面的六篇文档演示时，在停止容器前执行 `python packed_check.py --port 18772`。原生演示改用端口 18771。脚本会分三批向两条路径各发送 48 条查询，核对前三名顺序、首位命中数（至少 44 条）以及两种模型的输出字节数。服务指标会累计所有请求，测试时请暂停其他流量。自定义语料请跳过这一步。

模型下载和缓存校验改为分块计算 SHA-256。对同一个 94,851,877 字节的缓存文件，分别在三个独立的 Linux Python 3.12 进程中校验，峰值常驻内存中位数从 106.5 MiB 降至 16.25 MiB。这个数字只覆盖缓存校验，不包含模型编译和推理服务。

原生演示先保留对照向量与排序，再释放原模型并加载优化模型。用已建好的演示目录交替运行两版 `python fast_demo.py --threads 2 --check`，每版四次，每次使用独立进程。Linux 下的峰值常驻内存中位数从 313.5 MiB 降至 210.5 MiB，排序与向量误差相同。该结果不含首次建图、HTTP 服务或手动加载对照模型的开销，也不能与上面的缓存校验降幅相加。

Intel Mac 任务独立检查首次构建与再次启动。对比同一次运行的 CPU 图像样例时，将 `cpu-raw-ubuntu-latest` 和 `intel-mac-cpu` 中的 JSON 解压到项目根目录，执行 `python device_report.py ubuntu-latest.json macos-15-intel.json`。Intel Mac 的推理库版本较旧，耗时受软硬件共同影响。Apple Silicon 检查仍单独保留。

检索只使用首个词元的向量。优化图保留最后一层全部键和值，只计算首个词元的查询和残差。进一步跳过补齐位置的线性层和前馈计算，在注意力计算前恢复各条查询的独立维度和原始掩码。关闭线程空转后，线程等待任务时减少忙等。整条路径仍然使用 FP32。原有 INT8 安全规则保持不变。

上表比较的基线为双线程 ORT，优化配置为 8 线程 `ort-passive`。当前 AMD EPYC 环境能使用 9 个逻辑 CPU。64 并发长连接时，吞吐量提高 117.74%，P95 降低 60.17%，进程平均用核从 2.07 增至 3.04。单并发吞吐量下降 3.14%。共享连接池短测的 32 并发 P95 升高 43.37%。两次实验的预热方式、连接复用和请求数不同，不能用长连接结果替代短测。推荐对持续并发负载试用优化配置，常规服务默认保留原模型。

用原有 512 条查询轮换不同配置和并发度，累计完成 49,152 次计时请求，失败和前十名排序变化均为零。另在 896 条离线回归查询上，保持双线程和每批 16 条，去除填充计算后每批中位耗时下降 46.06%。最后先锁定 8 线程配置，再用剩下的 109 条独立查询核验，前十名完全一致。该固定文档池的剩余测试样本已使用完，后续调参需另设测试集。

复现命令见上节。通过 Docker 使用自己的文档时，可在示例部署命令中加 `--documents 文件路径`，每套语料指定不同的项目名和端口。可用 `--dispatch length` 对比长度调度。该模式只在队列拥挤时重排，显式批量始终保持独立。没有指定新参数时，原有命令与模型选择保持不变。
