# Contributing to TurnBench

A PR is easiest to review when it answers a single question. A useful example is “Can two clients share an inference while one times out?” Include an executable example or regression test. Small documentation fixes are welcome without a performance study.

## Start with a clean checkout

The reader uses only the standard library. From the repository root, try these commands before installing any native runtime.

```sh
python3 -S turnbench.py check
python3 -S turnbench.py compare --study intel-repeat --base packed
python3 -S -m unittest test_cli
```

For development, use CPython 3.12 on Linux or macOS. The doctor command checks your current interpreter, reads package metadata, and prints the install command for your platform. On a fresh virtual environment the first check will report missing dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python turnbench.py doctor
```

Use `python -m pip install -r requirements-intel-mac.txt` on x86 macOS. For Linux and Apple Silicon use `python -m pip install -r requirements-api.txt -r requirements-graph.txt`. Then run the relevant tests.

| Change | Starting point | Focused test |
| --- | --- | --- |
| Model Studio and packaged services | `pipeline.py`, `pipeline_opt.py`, `pipeline_worker.py`, `pipeline_serve.py` | `python -m unittest test_pipeline test_pipeline_opt test_pipeline_serve test_pipeline_retrieval` |
| Queue order or deadlines | `turn_api.py` | `python -m unittest test_api test_hybrid test_coalesce` |
| Goal selection or exported results | `lab_agent.py`, `cpu_trials.py` | `python -m unittest test_lab test_proof` |
| Ranking or graph transformation | `replay_core.py`, `cls_model.py` | `python -m unittest test_online test_replay` |
| Browser or offline interaction | `lab.html`, `lab.py`, `review.py` | Run `python review.py` to rebuild both `TurnBench.html` and `demo/TurnBench-offline.zip`. Check the extracted HTML at narrow and wide widths |

Before submitting code, run `python -m unittest` and `git diff --check`. The ordinary test suite uses local fixtures. Live experiments download pinned inputs on first use. If changing the console, try switching control groups and languages, cancelling, rerunning and exporting a trial. Check both A/B directions.

## Browser regression checks

Linux CI checks the recorded lab separately and exercises the standalone Studio ZIP with the model dependencies installed. From the repository root, install Playwright in a development environment. Use its Chromium build or set `LOCAL_CHROME` to an installed Chrome executable and skip the browser download.

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium
python scripts/check_lab_ui.py
python scripts/package_studio.py local-results/TurnBench-Studio.zip
python -m zipfile -e local-results/TurnBench-Studio.zip local-results
STUDIO_ROOT=local-results/TurnBench-Studio python scripts/check_studio_ui.py
```

The Studio check runs the extracted app, compares all four downloads, deploys two versions, exercises rollback and submits a search to a small offline encoder. To test the current source tree instead, omit STUDIO_ROOT.

The lab test opens the HTML extracted from the shipped ZIP and checks every machine, workload, control and metric at the recorded precision. It exercises both languages and five viewport widths. In a separate offline context it serves job responses from fixtures to check cancellation, history and JSON export. This isolates UI behavior from machine speed. The Linux unit job also runs a real goal through the lab CLI.

## Reporting a measurement

- Describe the CPU, visible logical CPUs, runtime versions, thread limits, model, query set, clients, repetition pattern and warmup.
- Keep the same reference throughout. Compare to original ORT for the full system and equal-thread packed FIFO to isolate the queue. Report both QPS and P95 alongside ordering differences and failures.
- Save individual samples in `local-results/`. Share only reviewed, non-sensitive summaries or recordings. Keep external datasets, weights, private queries, absolute paths and environment dumps out of changes.
- Preserve old results. If replacing a recording intentionally, document the provenance and change its corresponding digest in `evidence/cpu-lab.sha256` only after checking the data. Rebuild the offline review and run the evidence tests. See [the measurement protocol](LAB.md).

## Reviewing a pull request

Explain how the change behaves under failure. For speed claims, link to a reproducible command, include at least one control, and describe regressions. Use the issue form for problems you can reproduce. Never put confidential inputs or credentials into a public issue.
