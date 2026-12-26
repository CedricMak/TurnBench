# TurnBench

Test whether dynamic INT8 conversion changes the decisions made by an ONNX model. The local workbench compares ONNX Runtime and OpenVINO on CPU. It records numerical drift, optional classification changes, warm latency and process peak RSS.

![Workbench](demo/quant.png)

## Run the bundled example

Use Python 3.12 on macOS or Linux. Run from the repository root. On Intel Mac, use `python -m pip install -r requirements-intel-mac.txt` for the install step.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python -m unittest -q
python studio.py
```

The browser opens [Model Studio](STUDIO.md) on loopback. Click **开始自动优化** and **一键部署到本机** to test the selected model. Use trusted single-file models only. For the earlier comparison below, open **双后端分析** and click **评估 INT8 量化** for a two-round comparison, or try the CLI.

```sh
python optimize.py demo/digits.onnx --sample demo/digits.npz --classification scores > trial.json
```

Supply an NPZ with the exact input names and dtypes. Conversion targets constant-weight matrix multiplications, including compatible Gemm nodes. It leaves convolution kernels unchanged. Each backend runs in a fresh process. An individual batch passing the checks is a reason to evaluate more samples before deployment.

## Reproduce the public benchmarks

Open [public.html](public.html) locally to explore saved results. To collect a second set on another host, use the following commands. Downloads are cached under .models and checked against pinned digests.

```sh
python public_bench.py
python public_report.py --source local-results --out local.html
```

Select the matching model in public.html and load a local-results JSON. The reference run used an Apple M1 Pro. The [Chinese report](README.zh-CN.md) details workload sizes and limitations. The MNIST run checks 10,000 labeled images, MobileNetV2 uses a single reference tensor, and BGE uses a small synthetic Chinese retrieval suite. These are distinct checks. The repository also includes a [batching investigation](graph.html) for the BGE encoder.

### Verify OpenVINO execution devices

Run `python device_check.py` to probe available devices and save
`local-results/devices.json`. Use `python device_check.py --device CPU --device GPU.0`
to require both targets. Missing required devices, unexpected execution devices
and output differences from ONNX Runtime CPU fail the check. Times are milliseconds
per batch after three warmups. Supply a trusted single-file ONNX with
`--model` and matching NPZ with `--sample` to replace the demo.

After the default device check, run
`python device_report.py evidence/devices.json local-results/devices.json`
and open `local-results/devices.html`. Append more JSON paths to compare machines.
Use identical model and sample files, shapes, warmup and repeat counts.
Speedup is the first passing P95 divided by each passing P95. Runtime versions
and machine load can affect comparisons. GitHub Actions runs tests on Linux and macOS.
The run summary shows batch latency for both CPUs. Download `cpu-device-report`
for both JSON files, the commit SHA and devices.html (Linux baseline).
Latency differences do not fail the build.
