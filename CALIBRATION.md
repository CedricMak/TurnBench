# Calibrate retrieval on your own documents

[中文说明](#本地校准) · [HTTP service](HTTP.md) · [Example query file](demo/queries.json)

Run from a checkout or extracted release with Python 3.12 and Docker Compose. The first command builds a local six-document demo. Open [batch validation](http://127.0.0.1:18769/calibration), load eight examples and run. Each row shows its actual route. Stop with the second command.

```sh
python3 deploy.py --queries demo/queries.json --project turnbench-profile --port 18769
docker compose -p turnbench-profile down
```

For your own data, use [document pairs](demo/documents.json) and a UTF-8 JSON object with exactly three fields. Supply an integer `k` from 1 to 10, a `calibration` array of 32–4,096 queries and an independent `validation` array of 64–4,096 queries. Each query must be nonblank and at most 1,024 characters. Duplicates after normalization or tokenization (64 tokens) are rejected across both sets. Include representative lengths, difficult cases and ambiguous queries. Reserve another test set if you tune against the validation results.

```sh
python3 deploy.py --documents notes.json --queries queries.json --project notes-v1 --port 8010
curl -fsS http://127.0.0.1:8010/profile
curl -fsS http://127.0.0.1:8010/batch -H 'Content-Type: application/json' \
  -d '{"queries":["恢复笔记","导出文档"],"k":3}'
```

Without `--queries`, custom data defaults to FP32. The option selects auto mode and cannot be combined with a T2 bundle or a non-default mode. The offline initializer keeps input digests, document IDs, embeddings, models and aggregate measurements. The completed volume excludes input text files. Protect it as private data. Matching inputs reuse the cached measurements. Use a fresh project on a different CPU, after runtime or resource changes, or when changing any input. The server checks the runtime version but cannot detect a moved volume on another CPU.

[Compare HTTP latency and retrieval accuracy on held-out queries](BATCH.md).

## How to read a decision

- For each batch size (1, 4, 8, 16, 32), the same FP32 index is searched with a BGE encoder using dynamic INT8 for five MatMul nodes. Close scores trigger FP32 replay. The cutoff uses the largest minimum adjacent gap among changed calibration rankings, capped at the 20th percentile of gaps. It includes the gap across the top-k boundary. With no changes only ties replay.
- Require zero ordered top-k changes after replay on validation and at most 2% relative L2 error per batch of output tensors. Exclude padding rows from quality counts. Then time two rounds of 20 paired batches, alternating execution order and cycling validation batches as needed. Each round must improve median latency and reduce P95 by at least 5%. Timings in milliseconds cover tokenization, inference, ranking and replay. They exclude HTTP, queueing and live audits. Small samples make P95 sensitive to load.
- The first eligible call per size and every 64 calls thereafter run FP32 too. A failed check returns the reference and disables that size until restart. Candidate inference errors disable all sizes. Unapproved sizes and batches with any requested k above the validated k use FP32. Sampling can miss drift. Agreement with FP32 measures fidelity, not relevance.

## Recorded examples

Apple M1 Pro, Docker Linux ARM64, ONNX Runtime CPU, k=3. [Raw demo measurements](evidence/corpus-demo.json) · [Raw subset measurements](evidence/corpus-subset.json)

| Corpus | Calibration / validation | Outcome |
|---|---:|---|
| Six demo documents | 32 / 64 | Only size 8 passed. P95 fell from 153.8 to 139.9 ms and from 154.0 to 142.5 ms. One validation query needed replay. |
| First 128 documents of the T2 pool | 64 / 128 | Size 1 failed latency. Sizes 4, 8, 16 and 32 changed the ordered top three for 1, 1, 1 and 4 queries respectively. All stayed FP32. |

The subset uses the first 192 fresh-test queries in order, split at 64. This diagnostic reuses earlier study data. It does not measure relevance or establish independent generalization. No speedup is guaranteed.

## 本地校准

先运行顶部示例，打开[批量验证页](http://127.0.0.1:18769/calibration)，点击“填入 8 条示例”和“运行”。表中能看到每种批量的排序变化、误差、两轮 P95、抽检次数和当前状态。

换成自己的数据时，参考[文档格式](demo/documents.json)和[查询样例](demo/queries.json)，使用上方带 `--documents` 的命令。文件包含整数 k（1–10）、校准集 calibration（32–4,096 条）和独立验证集 validation（64–4,096 条）。每条查询最多 1,024 个字符，归一化或截断至 64 个 token 后也不能重复。更换输入、机器或运行环境时使用新的项目名重新测量。同一项目会复用已有报告。

默认使用 FP32。指定 `--queries` 后分别测试批量 1、4、8、16、32。分数接近的查询交给 FP32 复核。验证集前 k 名顺序全部一致、每批输出张量相对 L2 误差不超过 2%，且两轮各 20 对计时的 P50 都下降、P95 都至少降低 5%，该批量才启用加速。任何一条请求超过验证的 k，整批走 FP32。

六篇示例仅批量 8 通过，两轮 P95 分别下降约 9% 和 7.5%。128 篇文档的对照组没有任何批量通过。计时不含网络、排队和运行时抽检。每种已启用批量在第 1、65、129 次等调用时抽检，发现偏差立即返回 FP32 并停用该批量直至进程重启。抽检可能漏掉其他请求的变化。与 FP32 一致也不能说明检索结果符合用户意图。
