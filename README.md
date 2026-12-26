# TurnBench

[![CPU tests](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml/badge.svg)](https://github.com/CedricMak/TurnBench/actions/workflows/tests.yml) · [中文](README.zh-CN.md) · [Experiment protocol](LAB.md) · [All tools and earlier studies](GUIDE.md) · [MIT](LICENSE)

**Which CPU configuration serves more searches without changing their order or missing a latency target?** TurnBench runs FP32 retrieval workers, checks each ordered result against a reference and explains when to keep the original model. It also compares ONNX Runtime and OpenVINO, investigates quantization drift and exports replayable measurements.

## Optimize and deploy your own model

**[Get the source ZIP](https://github.com/CedricMak/TurnBench/archive/refs/heads/main.zip)** · [Model Studio guide](STUDIO.md) · [中文上手说明](STUDIO.md#第一次运行)

Extract the ZIP, install Python 3.12 and run `sh Start-TurnBench.command` on macOS or Linux. Mac users can double-click the launcher. The first run installs dependencies. Switch to English, run the built-in example and click **Deploy locally** to send a sample request.

- Upload a self-contained ONNX model and NPZ or JSON inputs. For document retrieval, supply the matching tokenizer, documents and test queries. The fruit example includes all four files.
- Compare file size, CPU time or P95 latency under output checks and two confirmation rounds. Download the selected graph, settings, report or a standalone service bundle.
- Test the new loopback endpoint before switching. Failed replacements leave the running service intact. Search bundles contain document text.

![Digit classifier size optimization with the CPU and latency trade-offs visible](demo/model-studio.png)

## Explore recorded CPU experiments

**[Download the offline demo (ZIP)](https://github.com/CedricMak/TurnBench/raw/refs/heads/main/demo/TurnBench-offline.zip)**. Extract the archive, then open `TurnBench.html` in your browser. You can compare CPUs, switch workloads and explore four tuning decisions without installing Python.

![Local CPU lab showing the Intel T2 experiment, original model, packed FIFO and hybrid queue](demo/lab.png)

## Check a result with just Python

Use Python 3.12 to inspect the recorded experiments without installing packages or downloading a model.

```sh
git clone https://github.com/CedricMak/TurnBench.git
cd TurnBench
python -S turnbench.py check
python -S turnbench.py compare
python -S turnbench.py compare --base packed
```

The reader checks seven file digests and recalculates QPS and P95 for 23,040 timed requests. Switch the control to packed FIFO to hold the graph and thread count constant. On the default Intel repeat both queue counters are zero, so the end-to-end gain cannot be credited to request sharing or deferral.

[Reader options and troubleshooting](START.md) · [中文源码导读](LEARN.zh-CN.md) · [Contributing](CONTRIBUTING.md)

## Run a local experiment

Use CPython 3.12 on Linux or macOS. The first run fetches the pinned BGE-small-zh model and tokenizer. It checks 48 Chinese questions before starting the loopback service. No API key is required.

Use the commands below on Linux or Apple Silicon. On Intel Mac, replace the install line with `python -m pip install -r requirements-intel-mac.txt`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-graph.txt -r requirements-api.txt
python turnbench.py doctor
python lab.py
```

Open [CPU Lab](http://127.0.0.1:18773/lab), select English if preferred, and choose throughput, P95 or CPU time per query. Run a job, inspect individual trials and download its JSON. The lab uses a six-document fixture. Its dropdown also lets you explore recorded 8,192-document T2 trials on two machines. Each view labels its dataset.

The **experiment agent** uses a bounded set of tools. It measures the baseline, adjusts threads, tests FIFO as a control when work is shared or reordered, and can try OpenVINO. It compares the finalist and baseline in opposite orders on two disjoint query groups. Inconclusive results keep the baseline. Infeasible targets return no recommendation. A run never changes the live service.

```sh
python lab.py --run local-results/run.json --objective throughput --clients 32 --traffic burst --p95-ms 500
python lab.py --verify local-results/run.json
```

## What changed under load

The [paired experiment](LAB.md) compared two-thread original ORT with a packed FP32 graph and a bounded hybrid scheduler. Each cell is the median of two block measurements. Threads, graph and scheduling change together in this comparison. The raw reports include an equal-thread packed FIFO control.

| Host and workload | Queries/s, original → hybrid | P95 ms, original → hybrid |
| --- | ---: | ---: |
| [Intel i7-8700B](evidence/intel-matrix.json), 32 clients, distinct queries | 169.66 → 292.01 | 308.31 → 141.16 |
| Intel i7-8700B, 32 clients, four copies | 219.74 → 264.65 | 209.53 → **254.54** |
| [AMD EPYC 9V74](evidence/epyc-matrix.json), 32 clients, distinct queries | 248.22 → 549.16 | 166.99 → 72.61 |
| AMD EPYC 9V74, 32 clients, four copies | 296.76 → 846.13 | 147.42 → 48.34 |

All 15,360 timed responses in the initial comparison matched the reference top ten in order. That checks ranking consistency on these queries. On Intel, four consecutive copies increased throughput but hurt tail latency. The shipping API keeps FIFO by default.

The [second Intel run](evidence/intel-dedicated-matrix.json) used a dedicated inference thread. At 32 clients with distinct queries, throughput rose from 196.14 to 297.64 queries/s and P95 fell from 214.84 to 140.01 ms. One client regressed. Both [ten-minute](evidence/epyc-soak.json) [recovery trials](evidence/epyc-dedicated.json) completed without failures among 460,288 timed requests. The last worker sample went from 18 threads to 6.

## Explore the system

| Area | Implementation and evidence |
| --- | --- |
| Serving | [FastAPI queue and deadlines](turn_api.py) · [Docker deployment](HTTP.md) · [Calibration](CALIBRATION.md) |
| CPU performance | [Packed graph rewrite](cls_model.py) · [Concurrent duplicate searches](BURSTS.md) · [Locality and scheduling](locality.py) |
| Experiment automation | [Planner and decision gates](lab_agent.py) · [Four recorded tasks](evidence/epyc-goals.json) · [Reproduction](LAB.md) |
| Model quality | [INT8 workbench](QUICKSTART.md) · [Intel and Apple validation](VALIDATION.md) · [Operator diagnosis](DIAGNOSIS.md) |
| Offline search | [Variable-length batches](BULK.md) · [HTTP and CPU studies](ONLINE.md) · [Full guide](GUIDE.md) |

To check the source and recorded experiments without downloading model weights, run `python -m unittest` and `python lab_suite.py --verify evidence/epyc-goals.json` after installing the dependencies. The [full guide](GUIDE.md) includes the 100-image demo and instructions for your own ONNX graph.
