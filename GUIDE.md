# TurnBench

[![CPU smoke tests](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml/badge.svg)](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml) · [中文文档与实验记录](README.zh-CN.md) · [MIT License](LICENSE)

Will dynamic INT8 quantization make your ONNX model faster on your CPU? TurnBench runs the same inputs through ONNX Runtime and OpenVINO, measures latency and memory, and shows which outputs changed.

[Intel CPU measurements and 896 held-out T2 queries](VALIDATION.md) · T2 adaptive and switch modes now default to FP32 for k above one.

## Faster FP32 search under sustained load

[Results and setup](ONLINE.md) · [Offline interactive report](cpu-online.html) · [Study design](ONLINE_PROTOCOL.md) · [Raw timings](evidence/epyc-steady.json)

On an AMD EPYC guest with nine available CPUs, the packed eight-thread worker reached **441.22 queries/s** at 64 persistent clients, up from 202.64 for two-thread ORT. P95 fell from 408.60 to 162.76 ms. One persistent client was slower. In the separate shared-pool test, P95 rose at 32 clients. The standard service still starts with the original graph.

![CPU throughput and latency by concurrency](demo/online.svg)

Try the optimized six-document demo with Python 3.12. The first run downloads the pinned model. It checks 48 queries against the original graph before opening the [local service](http://127.0.0.1:18771/). Stop with Ctrl+C.

```sh
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python fast_demo.py
```

For simultaneous copies of the same query, try `python fast_demo.py --dispatch coalesce`. On the [new 32-client workload](BURSTS.md), two consecutive copies per query increased throughput from 502 to 778 requests/s. Unique queries shared no work. The native demo now serves the session it validated.

## Search a file of queries offline

[Build an index and compare CPU backends](BULK.md) · [Raw T2 results](evidence/epyc-bulk.json) · [Mixed precision screen](MIXED_PROTOCOL.md)

On AMD EPYC, grouping variable-length queries reduced OpenVINO FP32 median latency from 309.44 to 226.27 ms per 64-query window on 512 T2 queries. Ordered top tens matched ORT. The smaller demo had a higher grouped P95. Grouping stays optional.

![CPU paths on 512 T2 queries](demo/bulk.svg)

## CPU experiments after v0.5.0

[Results and commands](CPU_STUDY.md) · [Interactive OpenVINO shape comparison](cpu-shapes.html) · [Raw data](evidence/ordered.json)

On AMD EPYC, exact partial selection preserved the ordered top ten across 896 T2 regression queries. Four paired FP32 blocks lowered median batch latency, with higher P95 in one block. The new INT8 rule replayed every query, so it stays offline. Open the HTML locally to compare ORT and OpenVINO for batches 1, 4, 8 and 16.

![Paired FP32 medians and ordered HTTP differences on AMD EPYC](demo/cpu-study.svg)

## Run a local retrieval service

With Python 3.12 and Docker Compose, run `python3 deploy.py` and open [local search](http://127.0.0.1:8000/). The first run downloads the model. Try the six-document demo or [bring your own corpus](HTTP.md). Stop with `docker compose -p turnbench-local down`.

[Calibrate on your own queries](CALIBRATION.md) to compare ordered top-k results and latency by batch size. The [demo run](evidence/corpus-demo.json) enabled size 8 alone.

[Compare HTTP latency and retrieval accuracy on held-out queries](BATCH.md).

![TurnBench local retrieval](demo/retrieval.png)

[HTTP benchmark and deployment](HTTP.md) · [CPU queueing](T2_LOAD.md) · [Selective replay](T2_ADAPTIVE.md) · [Public retrieval subset](T2_RESULTS.md)

[Per-channel search and retrieval checks](DIAGNOSIS.md#per-channel-weight-scales-and-mixed-precision) · [27 plans and raw measurements](evidence/bge-channel.json)

## Try it with 100 digit images

Download and extract the [main branch ZIP](https://github.com/CedricMak/TurnBench/archive/refs/heads/main.zip). On macOS or Linux with Python 3.12, open a terminal in the extracted directory and run

```sh
sh setup.sh
.venv/bin/python studio.py
```

Setup creates or reuses a project-local Python 3.12 environment, installs dependencies and checks CPU execution against the bundled model. If your interpreter has a different name, use `PYTHON=python3 sh setup.sh`. See the [manual installation steps](QUICKSTART.md) to manage the environment yourself.

The browser opens [Model Studio](STUDIO.md). Click **开始自动优化** to optimize, export or deploy a model locally. For the earlier comparison below, open **双后端分析** and select **运行双后端测试** to compare runtimes or **评估 INT8 量化** to evaluate a candidate. Stop the server with Ctrl+C. Use only trusted models and inputs.

![INT8 results in the TurnBench workbench](demo/quant.png)

## Test your own model

For the baseline, replace the two paths below with a self-contained ONNX file and an NPZ containing one array per input, with matching names, shapes and dtypes.

```sh
.venv/bin/python inspect_model.py demo/digits.onnx --sample demo/digits.npz > baseline.json
```

For classification, set `--classification` to the name of a two-dimensional score output. Omit it for other tasks.

```sh
.venv/bin/python optimize.py demo/digits.onnx --sample demo/digits.npz \
  --classification scores --export candidate.onnx > trial.json
```

The candidate converts eligible constant-weight MatMul and Gemm operations. Convolutions remain unchanged. Check the per-runtime decision, numerical drift and class changes before comparing P50 and P95. A single batch cannot establish accuracy on your deployment workload.

## Diagnose a slowdown

[Operator profiles and selective quantization](DIAGNOSIS.md) · [BGE search data](evidence/bge-search.json)

On an Apple M1 Pro, moving from dynamic to fixed activation scales cut OpenVINO median batch latency roughly in half in two trials. Both variants still missed the output tolerance. The original model remained the recommended choice. These experimental commands are available on the main branch after v0.1.0.

## Explore the evidence

- [Reproduce the benchmarks](QUICKSTART.md) for MNIST, MobileNetV2 and BGE. Open `public.html` locally to browse saved measurements without downloading the models.
- [Compare CPU runs](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml) on Linux and macOS. Download the **cpu-device-report** artifact from a successful run and open `devices.html`. Hosted CPU models and load can vary.
- [Check device placement](QUICKSTART.md#verify-openvino-execution-devices) before interpreting accelerator results. CI covers CPU only.

TurnBench is distributed under the [MIT License](LICENSE). External models and datasets retain their own licenses.
