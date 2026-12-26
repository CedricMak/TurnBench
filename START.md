# Reading the first result

[中文学习路线](LEARN.zh-CN.md) · [Live lab protocol](LAB.md) · [Contributor guide](CONTRIBUTING.md)

## Inspect the recordings

Run these commands with Python 3.12 in the source checkout. They work with `-S` because the archive reader has no third-party dependencies and never starts a worker.

```sh
python -S turnbench.py check
python -S turnbench.py compare
python -S turnbench.py compare --base packed
python -S turnbench.py compare --study intel --copies 4
python -S turnbench.py compare --study amd --clients 64 --json
```

The first command checks the seven CPU Lab file digests against the checked-in manifest and recomputes QPS and P95 for 23,040 timed requests. It checks for accidental changes against this checkout. For plan replay and stronger counter checks, install the full dependencies and use `python -m unittest test_proof test_lab`. To independently reproduce rankings, repeat the live experiment in [LAB.md](LAB.md).

| Option | Available settings | Interpretation |
| --- | --- | --- |
| `--study` | `intel`, `intel-repeat` (default), `amd` | Original Intel trial, dedicated-thread Intel repeat, original AMD trial |
| `--base` | `baseline` (default), `packed` | System comparison or a packed FIFO control with matching threads |
| `--clients` | 1, 8, 32 (default), 64 | Number of warmed loopback clients |
| `--copies` | 1 (default), 4 | Consecutive copies of each query. Four copies were measured at 32 clients only |
| `--json` | Optional for all commands | Machine-readable output including both blocks |

Each block contains 256 timed requests per configuration. A positive P95 change is a regression. The delta compares the medians of each arm. “Both improved” counts blocks with higher QPS **and** lower P95. It is a descriptive statistic, separate from the agent’s deployment recommendation thresholds. A faster row with zero shared and zero deferred requests provides no direct evidence for the queue heuristic.

## Before running a model

`python turnbench.py doctor` inspects package versions and cached inputs without changing files or fetching a model. Run its printed install command inside the intended virtual environment. Use `--offline` to treat a missing model as an error. Exit codes are 0 for success, 1 for a failed check, and 2 for invalid arguments. A different installed package version produces a note. Only a live startup tests the native runtime and index.

| Symptom | What to do |
| --- | --- |
| No compatible wheel on Intel Mac | Use a native x86 CPython 3.12 interpreter and `requirements-intel-mac.txt` |
| Incomplete demo bundle | Preserve the existing directory, use a clean checkout and rerun `python lab.py` when the pinned files are available |
| Port already in use | Run `python lab.py --port 18774` and open [the corresponding console](http://127.0.0.1:18774/lab) |
| HTTP 409 during a start | Wait for the current job or cancel it before starting another |
| No qualifying configuration | Inspect both confirmation blocks and the P95 limit. A rejected configuration is an expected decision |
| Windows or no model access | Extract [the demo ZIP](https://github.com/CedricMak/TurnBench/raw/refs/heads/main/demo/TurnBench-offline.zip) and open `TurnBench.html` in a browser or use the standard-library reader |
