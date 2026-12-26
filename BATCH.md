# Paired HTTP acceptance test

[中文步骤](#中文步骤) · [Labels](demo/holdout.json) · [Raw request timings](evidence/holdout-http.json)

Run with Python 3.12 and Docker Compose. Only the initial deployment needs Docker. The benchmark client uses the Python standard library and connects to loopback without a proxy.

```sh
python3 deploy.py --queries demo/queries.json --project turnbench-profile --port 18769
python3 batch_bench.py --port 18769 --out local-results/batch.json
```

If already running, use just the second command. For an interactive check, open [batch validation](http://127.0.0.1:18769/calibration), load eight examples, select **Compare with FP32**, and run. Each row compares ordered IDs. The page times one pair in fixed order. Use the CLI to measure repeated requests. Stop the demo with `docker compose -p turnbench-profile down`.

For other corpora, [calibrate](CALIBRATION.md) first. Pass `--labels my-test.json --batch 8 --k 3 --rounds 12`. Supply a JSON array of [expected document ID, query] pairs, with a single relevant ID or an array of distinct relevant IDs per query. Reports include mean reciprocal rank, mean recall and ordered changes at each prefix. See the [multi-label example](VALIDATION.md). Reserve distinct queries that were never used for fitting or validation. The client checks normalized duplicates within this file. It cannot check overlap with private training data. Choose a whole number of batches and keep each JSON request under 16 KiB. Keep other clients idle during the run.

## What is measured

The client alternates which path runs first across groups and rounds on one HTTP connection. Both use the same server and index. POST /batch with the optional boolean `force_fp32` set to true bypasses acceleration for this group alone. The ordinary path includes any runtime audits or fallbacks. Timings include JSON, loopback, queueing, inference and decoding. No warm-up requests are discarded.

The report contains timings, aggregate scores, zero-based changed query indices, routes and failure locations. It omits query text, expected IDs and returned IDs. Top-1 and hit@k divide by all attempted rows on each path. HTTP 429, 503 and 504 count as misses. Only successful requests contribute latency samples. A pair contributes to ordered comparisons only if both requests succeed.

Exit 0 requires at least 40 paired requests, actual INT8 use, an active batch size at the end, no failed requests, no fallback, no ordered top-k change, lower P50 and at least 5% lower P95. Exit 1 records a failed gate, including an inactive route. Exit 2 indicates a configuration or execution error. A failed benchmark does not change the server configuration. Use the FP32 override or an unprofiled deployment if results do not justify acceleration. Set a separate relevance target for your application.

## Example run

Six demo documents on an Apple M1 Pro running Docker Linux ARM64. The 48 synthetic queries cover six labels evenly. None matched the 96 calibration or validation queries after tokenization. They exercise the same narrow topics. This is a small functional test with hand-assigned labels.

| Path | Median batch ms | P95 batch ms | Top-1 | Hit@3 |
|---|---:|---:|---:|---:|
| FP32 | 172.21 | 177.64 | 44/48 | 47/48 |
| Auto | 156.29 | 162.10 | 44/48 | 47/48 |

An initial attempt stopped on a 1 s FP32 timeout. After adding failure accounting, a complete run at the same deadline finished 72 pairs (12 rounds of six batches of eight) without errors. It included two live audits and 576 paired rankings with zero ordered differences. P95 fell 8.7% in this run. Repeated queries and shared machine load limit generalization. The identical rankings include four incorrect first choices.

## 中文步骤

运行页首两条命令，或者打开[批量验证](http://127.0.0.1:18769/calibration)，填入示例后勾选“与 FP32 对照”。网页只测一次，命令行会交替运行顺序，包含 HTTP、排队、推理、运行时抽检和结果解析。

使用自己的数据时，先按[校准指南](CALIBRATION.md#本地校准)启动服务，再传入 `--labels my-test.json --batch 8 --k 3 --rounds 12`。每条数据为一对“预期文档 ID、查询”，多个正确答案可用 ID 数组表示。请使用独立测试集，数量要能被批量整除。报告不会保存原文或文档 ID。429、503、504 按未命中计入准确率，延迟只统计成功请求。

退出码 0 表示至少 40 对请求，实际用过 INT8，结束时该批量仍启用，无失败、回退或排序变化，且 P50 降低、P95 至少降低 5%。退出码 1 表示未通过，2 表示配置或运行错误。测试结论不会自动修改服务配置。如需强制使用 FP32，可给单次 /batch 请求添加布尔字段 `force_fp32` 并设为 true。

第一次尝试遇到 FP32 超时。补齐失败统计后，在相同的 1 秒时限下，48 条新编查询重复 12 轮，144 次请求全部成功，576 对结果前三名顺序一致。两种路径首位都答对了 44 条，前三名都命中 47 条。这个结果仅代表六篇示例文档上的一次本地测量。

## Ranking diagnostics / 排名诊断

New reports include `changed_by_rank` for a difference at that exact position and `changed_by_prefix` for any difference up to that position. Both count paired rows including repeats. Route fractions divide by successfully returned candidate-path rows and are null if none returned. `direct_fp_fraction` counts direct FP32 routing, `replay_fraction` counts rows rechecked after INT8, and `fallback_fraction` counts recovery after an error or failed audit. The client records socket timeouts, broken connections and incomplete reads without retrying that request.

新增逐位置变化数和有序前缀变化数，均按两端成功的配对行计数，包含重复轮次。直接走 FP32、INT8 后复核、异常或抽检失败后回退分别统计占比，分母为候选路径成功返回的行数，无返回时为 null。客户端超时、连接中断和未读完整的响应计入失败，该次请求不重试。
