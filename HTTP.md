# Local retrieval service

[Optimized native and Docker launch options, thread budgets and latency trade-offs](ONLINE.md)

Use Python 3.12 and Docker with Compose v2 or newer. From an extracted release or checkout, run

```sh
python3 deploy.py
```

Visit [local search](http://127.0.0.1:8000/), [OpenAPI docs](http://127.0.0.1:8000/docs), [readiness](http://127.0.0.1:8000/health) or [Prometheus metrics](http://127.0.0.1:8000/metrics). Search runs on the CPU and returns document IDs. The first launch fetches pinned BGE model and tokenizer files and builds a container. Later starts can reuse the files and image. Swagger UI loads its assets from a CDN. The search page has no external dependencies.

```sh
curl -fsS http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"误删的笔记怎么找回？","k":1}'
docker compose -p turnbench-local down
```

The demo should return `restore`. Stopping retains the project volume. Restart with the same deploy command. Running `down -v` also deletes that project's stored index and model copies. Keep your original corpus separately.

[Compare HTTP latency and retrieval accuracy on held-out queries](BATCH.md).

[Intel CPU measurements and 896 held-out T2 queries](VALIDATION.md) · T2 adaptive and switch modes now default to FP32 for k above one.

## Batch requests and optional calibration

[Calibrate on local queries](CALIBRATION.md) and inspect /calibration or GET /profile for measurements, active sizes, audits and disabled routes. POST /batch accepts {"queries":["one","two"],"k":3}. The default k is 3 here and 5 for /search. An optional timeout_ms covers the group. The 16 KiB body limit applies. Submit 1 to min(32, queue, batch limit) rows. The queue accepts the entire group or returns 429 when busy. Groups run separately and results are returned in input order under results. The fallback path indicates a candidate error or failed live check. Metrics include turnbench_auto_sizes and turnbench_auto_disabled in auto mode.

## Your documents

Use a UTF-8 JSON array of 2 to 50,000 unique string ID and text pairs, up to 256 MiB. [Example](demo/documents.json). The encoder uses the first 64 tokens including special tokens. Split long documents before indexing.

```sh
python3 deploy.py --documents notes.json --project my-notes --port 8010
```

Use a different project and port for another corpus. The offline seeding container reads a fixed file list from stdin, builds the FP32 index and retains IDs and vectors, without retaining the input text file in the final bundle. It refuses to replace a different bundle. Treat IDs and embeddings as private. Only load trusted models and bundles. The non-root API mounts the volume read-only, with one inference consumer. The host port is loopback only. No authentication, TLS, public ingress or multi-tenant isolation is provided. Only use locally. Settings and caches are local to each project except the shared Docker image tag and host model cache.

## Request handling

POST /search accepts a nonblank query up to 1,024 characters, integer k from 1 to 10 and optional timeout_ms from 1 to 60,000. Only the available IDs are returned. The 16 KiB body limit is checked before JSON parsing. Example response fields are ids, path (fp, int8, replay or fallback) and actual batch size. No query or document ID is used as a metric label.

- The scheduler immediately drains up to 32 available requests. A single background thread runs the synchronous model call while the event loop accepts queries. `--batch` selects 1–32 and `--queue` limits waiting requests to 1–4,096 (default 64).
- `--timeout-ms` caps the per-request budget after validation, default 1,000 ms. Queued timeouts are removed. A native call already running can finish after the deadline. Its late response is discarded.
- Invalid JSON fields return 422, oversized bodies 413, a full queue 429 with Retry-After, expired requests 504 and worker failure 503. Health checks test readiness separately.
- Scrape /metrics for turnbench_requests_total by status, turnbench_queue_depth, turnbench_inflight, turnbench_batch_rows, turnbench_routes_total, turnbench_wait_seconds and turnbench_request_seconds. The queue bounds admitted waiting work, not TCP connections.

## Reproduce the T2 HTTP study

Prepare the public splits and index through [the replay setup](T2_ADAPTIVE.md#reproduction). Install both graph and API requirements in the Python 3.12 environment. Build the T2 bundle once. The switch uses the previously calibrated cutoff and routes batches by recent arrival gaps. Both models remain resident. Custom corpora use the separate --queries option for calibration.

```sh
.venv/bin/python -m pip install -r requirements-api.txt
.venv/bin/python api_bundle.py
python3 deploy.py --bundle local-results/api --project t2-fp --port 18765
python3 deploy.py --bundle local-results/api --project t2-switch --port 18764 --mode switch
python3 deploy.py --bundle local-results/api --project t2-small --port 18766 --queue 1 --batch 1
.venv/bin/python http_bench.py --fp 18765 --switch 18764 --overload 18766 > local-results/http.json
```

Stop each project with `docker compose -p PROJECT down`. Use a fresh output directory for api_bundle.py or reuse an existing verified bundle. Do not run the load generator against unrelated services.

## Recorded results

[Raw client timings](evidence/http.json) · [In-process baseline](T2_LOAD.md)

On Apple M1 Pro with Docker Desktop Linux ARM64, four closed-loop rounds used 160 queries each at each concurrency, alternating the order of the two servers. The same 640 T2 queries were reused across concurrency levels. These are end-to-end localhost timings from the host, including serialization, network, queueing, tokenization, search and any FP32 replay. The client and server shared the host. Medians below are over four rounds. QPS counts successful responses and P95 is computed per round on successes.

| Concurrent clients | FP32 QPS | Switch QPS | FP32 P95 ms | Switch P95 ms |
|---:|---:|---:|---:|---:|
| 1 | 35.10 | 34.70 | 36.60 | 35.14 |
| 8 | 53.90 | 58.21 | 183.89 | 181.19 |
| 32 | 48.81 | 123.28 | 766.74 | 352.81 |

All 3,840 timed requests succeeded in the recorded run. The 1,920 paired first IDs agreed. At concurrency one the switch used FP32 throughout. At 32 clients, the switch used FP32 directly for 87 queries, returned 465 INT8 results directly and replayed 88. These counts do not establish equivalence below first place. A preliminary run with default BLAS thread settings had 32 FP32 timeouts and stopped. The final run used one OpenBLAS thread with unchanged 1,000 ms deadlines. There was no controlled isolation of the effect of thread count.

A separate single-slot service rejected 45 of 48 burst requests with 429. Three succeeded. The deadline, validation and oversized-body probes returned 504, 422 and 413, followed by a successful request. Exact burst counts vary with scheduling. This is a local diagnostic rather than a production capacity guarantee.
