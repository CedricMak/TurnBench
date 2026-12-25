# TurnBench

[Queueing and load-aware CPU replay](T2_LOAD.md) · Compare latency, throughput, peak RSS and first-hit regressions under changing arrival rates.

[Selective FP32 replay](T2_ADAPTIVE.md) · On 2,048 fresh subset queries, replay matched every FP32 first result and reduced median block P95 by 34.31%. Lower ranks and tensor drift failed the deployment checks.

[Public Chinese retrieval evaluation · 2,048 test queries](T2_RESULTS.md)

[![CPU smoke tests](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml/badge.svg)](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml) · [中文文档与实验记录](README.zh-CN.md) · [MIT License](LICENSE)

Will dynamic INT8 quantization make your ONNX model faster on your CPU? TurnBench runs the same inputs through ONNX Runtime and OpenVINO, measures latency and memory, and shows which outputs changed.

[Per-channel search and retrieval checks](DIAGNOSIS.md#per-channel-weight-scales-and-mixed-precision) · [27 plans and raw measurements](evidence/bge-channel.json)

## Try it with 100 digit images

Download and extract the [latest release](https://github.com/CedricMak/TurnBench/releases/latest). On macOS or Linux with Python 3.12, open a terminal in the extracted directory and run

```sh
sh setup.sh
.venv/bin/python studio.py
```

Setup creates or reuses a project-local Python 3.12 environment, installs dependencies and checks CPU execution against the bundled model. If your interpreter has a different name, use `PYTHON=python3 sh setup.sh`. See the [manual installation steps](QUICKSTART.md) to manage the environment yourself.

The browser opens a local Chinese-language workbench. Select **运行双后端测试** to compare runtimes or **评估 INT8 量化** to evaluate a candidate. Stop the server with Ctrl+C. Use only trusted models and inputs.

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
