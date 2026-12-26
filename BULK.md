# Offline CPU search for variable-length queries

[Packed ORT export and verified offline usage](ONLINE.md#run-the-experiments)

[中文操作与结论](#中文操作与结论) · [Bulk protocol](BULK_PROTOCOL.md) · [Mixed precision protocol](MIXED_PROTOCOL.md)

Search your own documents without a server. The CLI reads UTF-8 text, one query per line. It buffers at most 64 queries, runs groups of 16 and writes JSONL in original order. Default search uses FP32 ONNX Runtime CPU in input order. Use a new bundle directory for each corpus. Only the initial build needs the pinned BGE model and tokenizer downloads.

## Quick start

From the repository root, Python 3.12 on Linux or macOS. For Intel macOS, use the versions in [intel.yml](.github/workflows/intel.yml). Use a UTF-8 terminal. Build uses [demo documents](demo/documents.json) by default. Supply `--documents my-docs.json` for 2–50,000 pairs of unique string ID and document text. The document and query encoders truncate to 64 tokens, so split long documents into passages before building.

```sh
python -m pip install -r requirements-ov.txt
export OPENBLAS_NUM_THREADS=1
python bulk_search.py build
printf '怎么恢复笔记\n如何导出文档\n' | python bulk_search.py search --backend ov --group-by-length --verify
```

The first two results should identify `restore` and `export` at rank one on the demo. Use `--bundle PATH` on either command to select a different directory. The search command accepts `--backend ort`, `ov` or `ov-static` and `--k 1` through `--k 10` up to the number of documents. Inputs must be nonblank and at most 1,024 characters per line. The bundle contains model files, document vectors and IDs. Treat it as private and load trusted files only.

- Grouping sorts by token count within a window and restores positions after scoring. The final partial window is returned at EOF. This mode targets files and pipelines. For interactive traffic use [HTTP](HTTP.md).
- Dynamic models pad to each batch maximum. Static OpenVINO lazily compiles widths 16, 24, 32 and 64, duplicates a real row to fill the final batch and drops fillers. Keeping multiple models resident costs memory.
- `--verify` also computes the ORT input-order reference for each window. If ordered IDs differ or normalized CLS relative L2 exceeds 2% for any row or the window, the entire window returns reference IDs with `fallback=true`. This doubles work in some cases. Exit 0 means completion without fallback, 1 means at least one window fell back. Input or runtime errors abort processing and may leave earlier lines on stdout. Diagnostics go to stderr.

## Measure your own corpus

Use 64–4,096 queries in complete windows of 64. The benchmark rejects duplicates after normalization or tokenization. The streaming search itself accepts repeated queries and partial windows. After building the demo bundle:

```sh
python - <<'PY'
import json
from pathlib import Path
q = json.loads(Path('demo/queries.json').read_text())['validation']
Path('local-results/demo.txt').write_text('\n'.join(q)+'\n', encoding='utf8')
PY
OPENBLAS_NUM_THREADS=1 python bulk_bench.py --bundle local-results/bulk --queries local-results/demo.txt --k 3 --out local-results/demo-bulk.json
python bulk_report.py local-results/demo-bulk.json --out local-results/demo-bulk.svg
```

For personal data change the bundle and text paths. The benchmark runs five paths with models resident concurrently. It records input hashes, timing, padding and drift without query text or IDs. Add `--require-intel` for Intel CPU verification. Exit 1 signals failed fidelity, independent of speed. View the SVG locally. A timing improvement alone cannot establish retrieval relevance.

## T2 results

![Warm latency and padding on T2](demo/bulk.svg)

[Raw benchmark](evidence/epyc-bulk.json) · [Small demo](evidence/epyc-bulk-demo.json) · [Mixed precision](evidence/t2-mixed.json)

AMD EPYC 9V74 virtual environment, Linux x86-64, Python 3.12.16, ORT 1.32.0, OpenVINO 2026.5.1. Two threads per model, one OpenVINO CPU stream, FP32 hint, ORT intra-op spinning off for bulk, OpenBLAS single-threaded. CPU topology discovery was limited by guest sysfs. The results describe this run. Intel hardware was not measured here.

On the same 512 previously seen T2 validation queries and 8,192 documents, dynamic grouping reduced padding from 3,056 to 1,104 slots. All five paths returned the same ordered top ten as input-order ORT in every window. Maximum individual normalized CLS relative L2 was below 0.000002. P50 and P95 measure 64-query windows including tokenization, packing, scoring and order restoration. Five warm passes reuse eight windows, giving 40 timings per path. The first pass sums all eight windows including lazy model loads, excluding file reads for the index and tokenizer, library imports before timing, HTTP and output serialization. Model paths ran in fixed order for this first pass and could benefit from warm file caches.

| FP32 path | First pass, 512 queries (ms) | Warm P50 / P95 per window (ms) |
|---|---:|---:|
| ORT original order | 2,502.39 | 299.31 / 394.27 |
| ORT grouped | 2,351.68 | 272.18 / 335.92 |
| OpenVINO dynamic original order | 2,801.03 | 309.44 / 392.56 |
| OpenVINO dynamic grouped | 2,232.04 | 226.27 / 295.74 |
| OpenVINO static grouped | 2,914.78 | 306.64 / 386.24 |

OpenVINO dynamic grouping reduced warm P50 by 26.88% and P95 by 24.66% on this workload. On six demo documents with only one distinct 64-query window, its P95 increased from 274.52 to 279.02 ms. Keep grouping opt-in. These comparisons do not establish a per-request HTTP benefit.

**Mixed precision decision.** Five per-channel INT8 plans were screened on 512 calibration queries. Both k values selected only the first attention output projection, with calibration maximum batch L2 of 0.75%. On validation, k=3 replayed 21/512 and changed three ordered prefixes. At k=10, 373/512 needed FP32 and one prefix still changed. Both blocks reproduced those counts. Both plans failed. No threshold or service behavior changed. The L2 gate here examines the entire hidden tensor, unlike the normalized CLS check in the FP32 bulk comparison.

Rebuild the T2 bundle via [CPU_STUDY.md](CPU_STUDY.md#reproduce--复现) through `python api_bundle.py` including graph dependencies. Run sequentially from the project root:

```sh
OPENBLAS_NUM_THREADS=1 python t2_mixed.py
OPENBLAS_NUM_THREADS=1 python bulk_bench.py
python bulk_report.py local-results/bulk.json
```

## 中文操作与结论

先在仓库根目录运行上面的 Quick start 命令。首次构建下载并校验模型，后续可离线查询。换语料时用 `build --documents 文档文件 --bundle 新目录`，查询时指定同一目录。文档格式参考 demo/documents.json，每行查询最多 1,024 个字符，模型只保留前 64 个 token。长文档建议先切段。索引含文档 ID 和向量，请妥善保管。

```sh
OPENBLAS_NUM_THREADS=1 python bulk_search.py search --backend ov --group-by-length --verify --k 3 < queries.txt > results.jsonl
```

- **批量检索**　每次最多读 64 条，每批 16 条。按长度排序后恢复输入行序，最后不足 64 条也会在文件结束时处理。默认 ORT 按原顺序运行。动态 OpenVINO 用 ov，固定形状用 ov-static。后者按需缓存最多四个宽度的模型，可能增加内存和首次加载时间。
- **核对结果**　开启 --verify 后每个窗口额外跑一次原顺序 ORT。前 k 名顺序变化，或归一化 CLS 向量在整窗或单条上的相对 L2 超过 2%，整窗返回基准 ID 并标记 fallback。正常完成返回 0，发生回退返回 1。输入或执行错误会中止，之前已输出的行可能仍在文件中。
- **自测**　按上方 Measure your own corpus 使用自己的文本和索引。评测需要 64 的整数倍、最多 4,096 条去重查询。报告记录输入哈希，不保存查询正文和返回的文档 ID。五条路径同时驻留，内存需求高于单路命令。退出码 1 表示一致性未通过。
- **实测**　AMD EPYC 虚拟机，T2 的 512 条已用验证查询，8 个不同窗口，重复 5 轮。动态 OpenVINO 分组的每窗 P50 下降 26.88%，P95 下降 24.66%，有序前十名全部一致。固定形状额外补齐，优势消失。六篇文档的小示例中，动态分组的 P95 反而略高。仅限离线整窗测量，不代表在线单请求延迟。
- **混合精度**　五组候选在校准集筛选后，两个 k 都选中第一层注意力输出投影量化。验证集前三名有 3 条变化，前十名复核了 373 条仍有 1 条变化。两轮都未通过，继续保留服务端的 FP32 保护。未使用保留的新查询。
