# CPU queueing and selective replay

[Detailed tables in Chinese](T2_LOAD.zh-CN.md) · [Initial traces](evidence/t2-load.json) · [Follow-up](evidence/t2-switch.json)

On one Apple M1 Pro, delaying a request until 32 arrivals was expensive at low load. At 100 requests/s the median run P95 of FP32 dropped from 438.04 ms to 9.34 ms when the consumer immediately processed up to 32 available requests. With the same ready queue, selective replay took 10.82 ms. At 300 requests/s, ready FP32 accumulated a backlog and median request P95 rose to 198.30 ms. Ready replay reached 25.39 ms. This includes waiting time and does not measure isolated model speedup.

Under 320 simultaneous arrivals, ready replay drained the burst at 393.52 requests/s against 255.02 for ready FP32. Median peak process RSS rose from 327.37 to 393.34 MiB. Two first documents changed across four bursts, both gaining relevance. The previous first-document agreement from a different batch composition does not generalize to all arrivals.

## Testing a load-aware switch

The switch uses the most recent nine dequeued arrival timestamps. If the mean interval is at most 5 ms, serve the whole ready batch with selective replay. Otherwise use FP32 directly. Both models stay resident. We chose this threshold after observing the 100 and 300 requests/s cases. It is hardware dependent. It never reads future arrival times or labels.

| Follow-up load | FP32 ready P95 | Replay ready P95 | Switch ready P95 |
|---|---:|---:|---:|
| 150/s | 7.64 ms | 9.80 ms | 7.58 ms |
| 250/s | 17.95 ms | 12.87 ms | 13.54 ms |
| Variable | 637.44 ms | 421.38 ms | 433.60 ms |

On variable traffic, switching reduced median run P95 by 31.98% versus FP32 with 57.39 MiB more median peak RSS. Always using replay had the lowest overall P95, but lost one previously correct first hit in at least one run. The switch matched all FP32 first documents on these follow-up traces. Scheduling jitter can change batch composition. No claim of equivalence for lower ranks or hidden states follows. FP32 remains the default.

## Method and reproduction

Follow [the replay setup](T2_ADAPTIVE.md#reproduction) through the split and index steps. Use the same Python environment and the frozen threshold from evidence/t2-replay.json. Run on an idle host.

```sh
.venv/bin/python t2_load.py > local-results/load.json
.venv/bin/python t2_load.py --followup > local-results/switch.json
.venv/bin/python t2_load_report.py local-results/load.json --followup local-results/switch.json > local-results/report.md
```

A producer thread submits a finite open-loop schedule into a FIFO. One consumer performs tokenization, inference, ranking and optional FP32 replay. Latency starts at scheduled arrival and includes producer wakeup delay. It ends at batch completion. The fixed policy waits for 32 items or the known final remainder. The ready policy takes up to 32 immediately available items. This is an in-process workload without HTTP, network time, admission control or a long-running overload test.

The first experiment rotates four modes in fresh processes over four disjoint 320-query slices from a seeded shuffle of 2,048 previously studied queries. Within a round all rates reuse the same slice. The reference is fixed FP32. The follow-up uses the remaining 768 queries and three rotated repetitions per mode and load. Its reference is ready FP32. The variable trace has four consecutive 192-query segments at 100/s, 300/s, 100/s and simultaneous arrival. Queues carry over between segments. Throughput includes the drain time. Scheduled traffic limits measured throughput unless requests accumulate. Memory is peak RSS including imports, model loading and warmup. All comparisons are exploratory. No threshold or model is deployed.
