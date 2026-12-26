# CPU inference, top-k selection and INT8 replay

[中文](#中文实测) · [Protocol](CPU_PROTOCOL.md) · [Interactive shapes](cpu-shapes.html) · [Historical Intel CPU run](VALIDATION.md)

**Decision.** Use exact partial selection for large score matrices. Keep the T2 FP32 guard for k > 1. Both INT8 strategies failed at least one test. No automatic change of backend or precision.

![Four paired FP32 median timings and ordered HTTP differences](demo/cpu-study.svg)

## Where the time went

These runs used an AMD EPYC 9V74 Linux x86-64 virtual environment, Python 3.12.16, NumPy 2.5.5, ORT 1.32.0, OpenVINO 2026.5.1 and two inference threads. OpenBLAS used one thread. Host load and CPU affinity were uncontrolled. OpenVINO reported CPU execution. hwloc could not read the guest's sysfs CPU topology. No new Intel, GPU or NPU measurements were made. The model and fixture digests are in the JSON files.

The serving path previously sorted all 8,192 scores for ten IDs. [stable_topk](replay_core.py) partitions for k+1 items and sorts that subset by descending score and ascending index. If the extra score ties rank k, an omitted document might win the tie. Those rows use the original stable sort. Short rows keep full sorting. Nonfinite scores are rejected. Complexity for a typical row is O(n + k log k) with O(n) temporary storage. Rows with a cutoff tie can still require O(n log n).

The [first run](evidence/ordered.json) timed 56 batches of 16, rotating four paths. Selection alone on identical FP32 score matrices went from 9.58 to 1.78 ms P50 (11.74 to 2.11 ms P95). Including model inference and scoring, P50 went from 69.53 to 71.03 ms and P95 from 131.33 to 123.28 ms. This mixed result prompted a [separate confirmation](evidence/confirmation.json). Each pair used identical pretokenized queries and the same ORT session. Each block reversed the first path for every group. All score matrices and ordered top tens matched.

| FP32-only block | Full sort P50 / P95 ms | Partial selection P50 / P95 ms |
|---|---:|---:|
| 1 | 64.33 / 107.69 | 54.36 / 94.91 |
| 2 | 67.32 / 135.65 | 64.46 / 110.29 |
| 3 | 63.16 / 122.54 | 52.00 / 91.81 |
| 4 | 59.64 / 99.17 | 54.60 / 106.18 |

Within each of the 56 groups, average the four full-minus-partial paired times. The median of those differences was **7.88 ms per batch** (95% group bootstrap interval 6.01–11.18 ms). Repeats reuse the same 896 queries. The interval does not cover new hosts, system load or new corpora. P95 increased in block 4. No before/after HTTP speedup was measured.

## What blocked INT8

The [offline study](ordered_replay.py) used the same FP32 document index for all queries. The original rule uses the published top-one gap threshold. For the new rule, a change in the set of the first j IDs means something crossed boundary j. For each boundary 1–10, fit the largest observed INT8 gap for such a crossing using 512 calibration queries. Replay a query once if any gap is small enough. A cutoff learned from observed errors cannot guarantee agreement on unseen queries.

On the 512 validation queries, the original rule changed 417 ordered top tens. The ten-cutoff rule replayed 512/512. On the 896 regression queries it again replayed **every row**, paying for two encoders. Both use per-channel dynamic INT8 on constant-weight MatMul nodes. The pre-existing validation and holdout sets are regression evidence. We left the remaining unused queries untouched.

| Offline path, 896 queries | P50 / P95 ms | Replayed | Top-10 changes | Worst batch L2 | MRR@10 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 partial | 71.03 / 123.28 | — | 0 | 0 | .74903 | .82580 |
| Legacy INT8 | 43.23 / 70.06 | 149 | 714 | 11.37% | .74964 | .82357 |
| Ten cutoffs | 95.53 / 166.37 | 896 | 0 | 0 | .74903 | .82580 |

In a separate **native Uvicorn** test each run sent 56 request pairs to a single server with a 5 s deadline. Timings include tokenization, queuing, inference, selection and local HTTP. No failed requests or error fallbacks occurred. Both runs correctly returned exit 1. The default used only FP32. The explicit experimental route kept all first IDs but changed 714 ordered top tens. Similar first-hit rates hide these changes.

| HTTP run | Override P50 / P95 ms | Compared path P50 / P95 ms | Changed top 1 / 3 / 10 | Verdict |
|---|---:|---:|---:|---|
| [Default](evidence/epyc-guarded.json) | 64.20 / 101.59 | 63.89 / 107.77 | 0 / 0 / 0 | no_acceleration |
| [Experimental](evidence/epyc-experimental.json) | 63.81 / 113.52 | 49.91 / 67.18 | 0 / 189 / 714 | drift_or_fallback |

## Does a static shape help OpenVINO?

[Raw shapes](evidence/shapes.json) · [Offline viewer](cpu-shapes.html) · [Manual Intel job](.github/workflows/intel.yml)

This separate fixture has **six documents and 48 labeled queries**. Pre-pad each query to 32 tokens without truncation. Each group runs once per backend for warm-up and quality, then in all six permutations for timing. The dynamic model is reused across sizes. Each static shape is compiled once. Both OpenVINO models request FP32 and one stream. ORT intra-op spinning is disabled. Timings cover synchronous forward calls and output retrieval only. Load times, full-tensor checks, cosine scores, sorting and HTTP are excluded. This differs from the earlier Intel benchmark and cannot isolate the cause of its latency gap.

| Batch | Calls per path | ORT P50 / P95 ms | OV dynamic | OV static |
|---:|---:|---:|---:|---:|
| 1 | 288 | 7.60 / 12.32 | 9.95 / 12.25 | 10.18 / 12.03 |
| 4 | 72 | 22.00 / 41.14 | 21.31 / 40.27 | 20.39 / 39.01 |
| 8 | 36 | 40.59 / 81.29 | 36.93 / 78.16 | 36.68 / 71.30 |
| 16 | 18 | 78.86 / 114.63 | 70.33 / 111.82 | 69.18 / 78.50 |

Every path had 44/48 first hits and zero ordered top-three differences. Maximum relative L2 was below 0.000002. Static P50 was slightly worse than dynamic at batch 1. Batch 16 only has three distinct groups. Its P95 is sensitive to individual measurements. Static compilation costs and padding of shorter inputs matter in a real service.

## Reproduce / 复现

Run from the project root with Python 3.12. Downloads are verified and cached locally. The shape study can run independently with requirements-ov.txt. Intel macOS uses the [pinned workflow](.github/workflows/intel.yml). Add `--require-intel` to shape_bench.py on Intel. Open the generated HTML locally.

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -q
python shape_bench.py
python cpu_report.py --shapes local-results/shapes.json --out local-results/cpu-shapes.html
```

Use a clean local-results directory for the T2 steps. Arrow 25.0.1 was used for this run. Earlier pinned Arrow preparation instructions remain in [T2_RESULTS.md](T2_RESULTS.md). The index hash is machine-specific. The candidate, pool and split digests must match. The offline commands report measurements even for rejected candidates and abort on execution errors. Check `screen_pass` for each INT8 path. None of these commands deploys a candidate.

```sh
python -m venv local-results/prepare
local-results/prepare/bin/python -m pip install pyarrow==25.0.1 numpy==2.5.5
local-results/prepare/bin/python t2_prepare.py
local-results/prepare/bin/python t2_extra.py split
local-results/prepare/bin/python t2_holdout.py
python t2_extra.py index
python api_bundle.py
OPENBLAS_NUM_THREADS=1 python ordered_replay.py
OPENBLAS_NUM_THREADS=1 python ordered_replay.py --fp-only
OPENBLAS_NUM_THREADS=1 TURN_MODE=adaptive TURN_TIMEOUT_MS=5000 python -m uvicorn turn_api:app --host 127.0.0.1 --port 18771 --no-access-log
```

Run these separately in another terminal. Exit 1 means a rejected route. Stop Uvicorn with Ctrl+C. Regenerate the repository visuals from checked-in evidence with `python cpu_report.py --figure demo/cpu-study.svg`.

```sh
python batch_bench.py --port 18771 --labels local-results/t2/holdout.json --batch 16 --k 10 --rounds 1 --out local-results/guarded.json
python batch_bench.py --port 18771 --labels local-results/t2/holdout.json --batch 16 --k 10 --rounds 1 --experimental-t2 --out local-results/experimental.json
```

## 中文实测

**结论**　服务端保留 k 大于 1 时的 T2 FP32 保护。大索引改用局部选择，取前 k+1 名并按分数降序、原始位置升序排列。若第 k 名和第 k+1 名同分，该行恢复稳定全排序，避免截断同分文档。小索引继续全排序。计算量主要节省在候选选择，仍需计算所有文档的相似度。

本轮使用 AMD EPYC 9V74 虚拟环境，Linux x86-64，推理双线程，OpenBLAS 单线程。运行时无法从 sysfs 读取完整 CPU 拓扑，主机负载和核绑定未控制。历史 Intel i7-8700B 数据保留在[验证记录](VALIDATION.md#中文结论)。没有新增 Intel CPU、GPU 或 NPU 实测。

- **排序与整体耗时**　8,192 篇文档，896 条旧回归查询，每批 16 条。局部选择单独计时 P50 从 9.58 降到 1.78 毫秒。首轮四路对比中，含推理的 FP32 P50 反而由 69.53 升至 71.03 毫秒。随后单独做四轮 FP32 配对，分数和前十名全部一致，P50 四轮均下降，第四轮 P95 由 99.17 升至 106.18 毫秒。先对每组四次耗时差取平均，再对 56 组取中位数，每批节省 7.88 毫秒。按批次分组重采样的 95% 区间为 6.01–11.18 毫秒。没有做优化前后的 HTTP 提速对照。
- **量化与回退**　逐个检查前十名内部及第十和第十一名之间的分差。用 512 条校准查询拟合十个阈值。验证集 512 条、回归集 896 条全部触发 FP32 复核，虽然顺序一致，仍多跑了一遍 INT8。该策略只用于离线分析。未动用剩余未评测查询。
- **服务复测**　原生 Uvicorn，两组各 56 对请求，均无请求失败。默认路径前十名变化为 0，全部使用 FP32。显式旧策略复核 149 条，首位全部一致，但前三名变化 189 条，前十名变化 714 条，Recall@10 从 82.58% 降至 82.36%。两组均按原验收规则返回 1。
- **OpenVINO 形状实验**　另用 6 篇文档和 48 条查询，统一补齐到 32 个 token，对比 ORT、动态 OpenVINO 和固定输入形状的 OpenVINO。三者每种批量均首位答对 44 条，前三名顺序一致。批量 1 时固定形状的 P50 略高，批量 16 时仅有 3 组不同输入、18 次计时，尾延迟不能外推。表中仅包含前向调用和取回输出，编译和排序另计。下载后直接打开交互报告，可切换中英文、批量和分位数。

复现命令见上节。先从仓库根目录运行，T2 需要联网下载校验过的公开数据和模型。使用全新的 local-results 目录，避免覆盖原始结果。HTTP 服务启动后在另一终端分别运行两条命令，退出码 1 表示未通过验收，2 表示执行或配置错误。离线实验检查 JSON 的 screen_pass 字段。
