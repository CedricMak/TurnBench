# CPU retrieval and ranking validation

[中文结论](#中文结论) · [Intel job](https://github.com/CedricMak/TurnBench/actions/runs/51953057893) · [T2 protocol](T2_PROTOCOL.md)

## What ran on Intel

The [manual workflow](.github/workflows/intel.yml) requires an Intel device name and CPU execution reported by OpenVINO. It checks BGE-small-zh-v1.5 FP32 on 48 labeled Chinese queries against the same six-document ONNX Runtime FP32 index. Both engines use two inference threads. The six batches of eight are pretokenized and run once for quality, then ten times per engine with alternating order. Timings cover query inference, cosine scores and sorting. They exclude compilation, input encoding and HTTP. The job fails on any ordered top-three difference or a batch tensor relative L2 above 2%.

| CPU and raw timings | ORT P50 / P95 ms | OpenVINO P50 / P95 ms | Top-3 differences | Top-1 hits |
|---|---:|---:|---:|---:|
| [Intel Core i7-8700B](evidence/intel-retrieval.json) | 40.58 / 64.62 | 56.60 / 120.85 | 0/48 | 44/48 |
| [Apple M1 Pro](evidence/apple-retrieval.json) | 28.17 / 30.47 | 27.18 / 31.97 | 0/48 | 44/48 |

ONNX Runtime was faster on the shared Intel runner. OpenVINO's maximum batch relative L2 there was 0.000001405. The x86 Mac used OpenVINO 2025.4.1 and ORT 1.23.2. The local ARM Mac used 2026.5.1 and 1.32.0. Different environments and variable host load prevent a controlled comparison across CPUs. This experiment covers CPU only. To repeat locally, install requirements-ov.txt and run `python intel_retrieval.py --require-intel` on Intel, or omit the flag for a local comparison. Use the workflow's pinned dependencies for Intel macOS.

## What failed on a larger pool

The following experiment runs **separately on Apple M1 Pro, Docker Linux ARM64**. It uses the original T2 top-one replay heuristic, with 8,192 indexed documents, batches of 16, a five-second deadline and 56 pairs of HTTP requests per run. We skipped all 5,632 previously used queries after checking their exact order and took the next 896 normalized queries in the deterministic split. Their truncated token sequences were distinct from one another and the earlier splits. 180 queries have multiple relevant documents in the pool. This is a new query split on the same corpus. Only queries with a positive in the sampled pool qualify.

| Ordered prefix | Top 1 | Top 2 | Top 3 | Top 5 | Top 10 |
|---|---:|---:|---:|---:|---:|
| [Original heuristic, differences vs FP32](evidence/t2-holdout.json) | 1 | 75 | 187 | 452 | 719 |
| [Explicit experimental replay](evidence/t2-experimental.json) | 1 | 75 | 187 | 452 | 719 |
| [Default route for k=10 after the fix](evidence/t2-guarded.json) | 0 | 0 | 0 | 0 | 0 |

These counts describe prefixes of the same top-ten response. Moving one document within the list counts as a difference. The heuristic checks the gap between ranks one and two. That gap says little about lower ranks. Its measured P95 fell from 447.26 to 187.50 ms in the first run, but it failed the ranking gate. Even for rank one the heuristic can miss a change.

| Path | Top-1 | Hit@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|---:|
| FP32 | 69.87% | 85.49% | 0.7490 | 82.58% |
| Experimental replay | 69.98% | 85.38% | 0.7498 | 82.47% |

Hit counts any relevant document. Reciprocal rank uses the first relevant position, or zero on a miss. Recall averages the fraction of known in-pool positives found per query. Similar averages can conceal individual ranking changes.

Starting with v0.5.0, T2 adaptive and switch modes use FP32 for the whole group if any request asks for more than one result. For k=1 the heuristic remains approximate. For strict fidelity use FP32. Only the isolated /batch endpoint accepts the explicit experimental_t2 boolean to reproduce the earlier behavior. force_fp32 takes precedence. Custom auto profiles retain their own calibrated k and live checks.

### Reproduction

Follow the [split and index steps](T2_ADAPTIVE.md#reproduction) and [bundle instructions](HTTP.md#reproduce-the-t2-http-study). From the repository root, use a fresh Compose project.

```sh
local-results/prepare/bin/python t2_holdout.py
python3 deploy.py --bundle local-results/api --mode adaptive --project turnbench-eval05 --port 18770 --timeout-ms 5000
python3 batch_bench.py --port 18770 --labels local-results/t2/holdout.json --batch 16 --k 10 --rounds 1 --out local-results/guarded.json
python3 batch_bench.py --port 18770 --labels local-results/t2/holdout.json --batch 16 --k 10 --rounds 1 --experimental-t2 --out local-results/experimental.json
docker compose -p turnbench-eval05 down
```

Both benchmarks intentionally returned exit 1 here. The first reported no_acceleration because it used FP32 throughout. The second reported drift_or_fallback. Run the commands separately if your shell stops on nonzero exit codes. The local label file SHA-256 was `361f3c1c93795e15a4d53b00949d820e39d5b548a047589c1ee291ab91994c2a`. Only measurements and changed positions are published.

## 中文结论

Intel i7-8700B 的 GitHub 托管环境执行了 48 条中文查询。OpenVINO 的执行设备为 CPU，前三名顺序全部与 ONNX Runtime 一致，两者首位均答对 44 条。该轮 OpenVINO 的 P95 为 120.85 毫秒，ONNX Runtime 为 64.62 毫秒。没有测试 Intel GPU 或 NPU。两台机器的软件版本、负载和架构不同，不宜直接比较硬件快慢。

另一项测试在 M1 Pro 的 Docker 中进行。固定 8,192 篇文档，排除之前用过的 5,632 条查询，另取 896 条，其中 180 条有多个正确答案。旧策略只看前两名分差，首位变化 1 条，前十名顺序变化 719 条。虽然更快，仍未通过排序验收。

从 v0.5.0 起，T2 的 adaptive 和 switch 模式遇到 k 大于 1 的请求时，整批使用 FP32。复测 896 条前十名顺序全部一致，这部分没有加速。k 等于 1 仍可能有偏差。需要严格一致时请使用 FP32。自定义语料的 auto 模式继续按各自的校准结果和在线抽检运行。上方提供复现命令及各轮原始记录。
