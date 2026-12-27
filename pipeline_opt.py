"""Tune one trusted ONNX graph on a local CPU. Run inside a time-limited job process."""

import hashlib
import math
import platform
import shutil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

import numpy as np
import onnxruntime as ort

from fast_demo import thread_limit
from inspect_model import inspect, prepare
from optimize import convert, drift

OBJECTIVES = {"latency": "p95_ms", "cpu": "cpu_ms", "size": "bytes"}
# drift() converts tensors to double and allocates residuals in addition to the originals.
MAX_OUTPUT = 64 * 1024**2


def _options(threads):
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return opts


def session(path, threads):
    """The timing and inference services must use identical session settings."""
    return ort.InferenceSession(str(path), _options(threads), providers=["CPUExecutionProvider"])


def _rewrite(source, target):
    opts = _options(1)
    # Basic graph optimizations avoid CPU-specific layout rewrites in exported files.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(target)
    ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])
    return inspect(target)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checked(out):
    if not out or any(not isinstance(a, np.ndarray) or a.dtype.kind not in "biuf" for a in out):
        raise ValueError("仅支持非空的数值或布尔张量输出")
    if sum(a.nbytes for a in out) > MAX_OUTPUT:
        raise ValueError("单批输出总量超过 64 MiB，请使用更小的输入批次")
    if any(not a.size or not np.isfinite(a).all() for a in out):
        raise ValueError("模型输出包含非有限值或空张量")
    return out


def _reference(model, inputs):
    engine = session(model, 1)
    return {key: _checked(engine.run(None, feed)) for key, feed in inputs.items()}


def _measure(engine, feed, phase):
    # Keep tensor comparisons, warm-up and session initialization outside timing.
    for _ in range(2):
        engine.run(None, feed)
    times = []
    start = process_time_ns()
    block = perf_counter_ns()
    for _ in range(30):
        begin = perf_counter_ns()
        last = engine.run(None, feed)
        end = perf_counter_ns()
        times.append((end - begin) / 1e6)
        if len(times) >= 5 and end - block >= 350_000_000:
            break
    cpu = (process_time_ns() - start) / 1e6
    return {
        "phase": phase,
        "ms": times,
        "p50_ms": median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "cpu_ms": cpu / len(times),
        "total_cpu_ms": cpu,
    }, _checked(last)


def _summarize(trial):
    """Do not mix the screening measurement with the paired confirmation runs."""
    rounds = trial["rounds"]
    matched = rounds[1:] if len(rounds) == 3 else rounds[:1]
    trial["summary_input"] = matched[0]["input"]
    for key in ("p50_ms", "p95_ms", "cpu_ms"):
        trial[key] = median(item[key] for item in matched)


def _trial(path, trial, kind, phase, feed, expected, tolerance, classification):
    engine = session(path, trial["threads"])
    measurement, out = _measure(engine, feed, phase)
    checks = {
        name: drift(a, b, tolerance, name == classification)
        for (name, a), b in zip(expected.items(), out, strict=True)
    }
    trial["checks"][kind] = checks
    passed = all(item["ok"] for item in checks.values())
    if not passed:
        trial.update(eligible=False, reason="输出误差、形状或分类结果未通过检查")
    # Rejected graphs remain visible with their measured costs and drift checks.
    measurement.update(input=kind, checks=checks)
    trial["rounds"].append(measurement)
    _summarize(trial)
    return passed


def _wins(base, candidate, objective):
    if any(len(row["rounds"]) != 3 for row in (base, candidate)):
        return False
    if objective == "size":
        return candidate["bytes"] <= 0.95 * base["bytes"]
    key = OBJECTIVES[objective]
    return all(
        current[key] > 0
        and proposed[key] > 0
        and proposed[key] <= current[key] * 0.95
        and proposed["p95_ms"] <= current["p95_ms"] * 1.10
        for current, proposed in zip(base["rounds"][1:], candidate["rounds"][1:], strict=True)
    )


def _summary(row):
    return {
        key: row[key] for key in ("name", "graph", "threads", "bytes", "p50_ms", "p95_ms", "cpu_ms")
    }


def _reason(exc):
    # Avoid copying native runtime diagnostics, input values or local paths into reports.
    return (
        str(exc)[:200]
        if isinstance(exc, ValueError)
        else f"运行时无法处理此配置 ({type(exc).__name__})"
    )


def _inputs(folder, spec):
    inputs, hashes = {}, {}
    for key in ("sample", "validate"):
        path = folder / f"{key}.npz"
        if not path.exists():
            if key == "sample":
                raise ValueError("优化需要真实输入样本 sample.npz")
            continue
        feed = prepare(spec, path, {})
        if any(not np.isfinite(v).all() for v in feed.values()):
            raise ValueError("输入样本包含非有限数值")
        inputs[key] = feed
        hashes[key] = _sha(path)

    if "validate" in inputs and all(
        np.array_equal(a, inputs["validate"][name]) for name, a in inputs["sample"].items()
    ):
        raise ValueError("验证数据与筛选样本相同，请更换验证数据或留空")
    return inputs, hashes


def _channel_int8(source, path):
    # Some older x86 dot-product kernels saturate intermediate pair sums
    # with full-range weights. Keep per-channel scales for the narrower range.
    return convert(source, path, per_channel=True, reduce_range=True)


def _variants(source, spec, directory, int8):
    skipped = []
    paths = {"original": source}
    operations = [("fp32", _rewrite)]
    if int8:
        operations.extend([("int8", convert), ("int8-pc", _channel_int8)])
    for label, transform in operations:
        path = directory / f"{label}.onnx"
        try:
            meta = transform(source, path)
            if any(meta[k] != spec[k] for k in ("inputs", "outputs")):
                raise ValueError("候选图改变了模型输入输出接口")
            if meta["sha256"] == spec["sha256"]:
                raise ValueError("图优化未产生新模型")
            paths[label] = path
        except Exception as exc:  # noqa: BLE001 - optional ONNX kernels raise native exceptions
            skipped.append({"graph": label, "reason": _reason(exc)})

    return paths, skipped


def _screen(paths, threads, run, skipped):
    trials = []
    for graph, path in paths.items():
        for n in threads:
            row = {
                "name": f"{graph}-{n}",
                "graph": graph,
                "threads": n,
                "bytes": path.stat().st_size,
                "eligible": True,
                "reason": "通过初筛",
                "rounds": [],
                "checks": {},
            }
            try:
                ok = run(row, "sample", "screen")
            except Exception as exc:
                if not trials:
                    raise
                skipped.append({"graph": graph, "threads": n, "reason": _reason(exc)})
                continue
            if not trials and not ok:
                raise ValueError("原始模型输出不稳定，或所选分类输出不是二维浮点分类分数")
            trials.append(row)

    return trials


def _finalists(trials, paths, objective, guard):
    """Preselect by screening alone. Size ranking never depends on holdout timings."""
    finalists = []
    metric = OBJECTIVES[objective]
    for row in sorted(trials[1:], key=lambda item: item[metric]):
        if not row["eligible"]:
            continue
        if objective == "size" and row["bytes"] > 0.95 * trials[0]["bytes"]:
            row["reason"] = "文件体积未缩小 5%，不参与确认"
            continue
        if guard:
            try:
                error = guard(paths[row["graph"]], row["threads"])
            except Exception as exc:  # noqa: BLE001 - optional ONNX kernels raise native exceptions
                error = _reason(exc)
            if error:
                row.update(eligible=False, reason=str(error)[:200])
                continue
        finalists.append(row)
        # Confirm a single timed challenger. A second smaller graph can still
        # qualify if the smallest one changes outputs on the validation data.
        if objective != "size":
            break
    return finalists


def _confirm(run, kind, base, finalists, objective):
    """Use a fresh session per block. Alternate order and always confirm the baseline."""
    forward = [base, *finalists]
    for phase, order in [("A", forward), ("B", reversed(forward))]:
        for row in order:
            if not row["eligible"]:
                continue
            try:
                passed = run(row, kind, phase)
            except Exception as exc:
                if row is base:
                    raise
                row.update(eligible=False, reason=_reason(exc))
                continue
            if not passed and row is base:
                raise ValueError("确认时原始模型未通过输出检查，停止导出")
    if not finalists:
        if objective == "size":
            return base, "没有候选同时通过检查并缩小至少 5%，保留原始模型"
        return base, "没有通过输出检查的候选配置，保留原始模型"
    finalist = next((r for r in finalists if r["eligible"]), None)
    if finalist is None:
        return base, "候选配置确认失败，保留原始模型"
    if _wins(base, finalist, objective):
        finalist["reason"] = (
            "模型缩小至少 5%，两轮输出检查通过。请另看延迟变化"
            if objective == "size"
            else "两轮目标指标均改善至少 5%，且 P95 退化不超过 10%"
        )
        return finalist, finalist["reason"]
    finalist["reason"] = (
        "文件体积未缩小 5%，保留原始模型"
        if objective == "size"
        else "两轮收益或延迟限制未同时满足，保留原始模型"
    )
    return base, finalist["reason"]


def tune(folder: Path, options: dict, guard=None):
    """Screen CPU sessions, confirm in both orders, export the selected graph.

    The optional guard(path, threads) checks application-specific ranking or task
    constraints. A failed source check is fatal. A failed alternative is rejected.
    """
    objective = options.get("objective", "latency")
    tolerance = options.get("tolerance", 0.02)
    classification = options.get("classification")
    int8 = options.get("int8", False)
    if not isinstance(objective, str) or objective not in OBJECTIVES or type(int8) is not bool:
        raise ValueError("优化目标或量化选项无效")
    if (
        type(tolerance) not in (float, int)
        or not math.isfinite(tolerance)
        or not 0 <= tolerance <= 1
    ):
        raise ValueError("相对误差须在 0 到 1 之间")

    if (folder / "model.onnx").exists():
        raise FileExistsError("请在新的任务目录中运行")
    source = folder / "source.onnx"
    spec = inspect(source)
    if classification is not None and classification not in spec["outputs"]:
        raise ValueError("请指定已有的分类输出名称")
    inputs, hashes = _inputs(folder, spec)
    ref = {
        key: dict(zip(spec["outputs"], out, strict=True))
        for key, out in _reference(source, inputs).items()
    }
    if guard:
        failure = guard(source, 1)
        if failure:
            raise ValueError(f"原始模型未通过业务检查。{failure}")

    budget = min(4, thread_limit())
    threads = [1] if objective == "size" else sorted({1, min(budget, 2), budget})
    with TemporaryDirectory(dir=folder) as d:
        paths, skipped = _variants(source, spec, Path(d), int8)

        def run(trial, kind, phase):
            return _trial(
                paths[trial["graph"]],
                trial,
                kind,
                phase,
                inputs[kind],
                ref[kind],
                tolerance,
                classification,
            )

        trials = _screen(paths, threads, run, skipped)
        base = trials[0]
        base["reason"] = "原始模型，单线程对照"
        finalists = _finalists(trials, paths, objective, guard)
        kind = "validate" if "validate" in inputs else "sample"
        winner, why = _confirm(run, kind, base, finalists, objective)

        chosen = paths[winner["graph"]]
        digest = _sha(chosen)
        # A failed job must never leave a partially copied deployable file.
        export = Path(d) / "model.onnx"
        shutil.copyfile(chosen, export)
        export.replace(folder / "model.onnx")
        return {
            "objective": objective,
            "tolerance": tolerance,
            "classification": classification,
            "int8": int8,
            "validation": "validate" in inputs,
            "samples": hashes,
            "shapes": {
                kind: {name: list(value.shape) for name, value in data.items()}
                for kind, data in inputs.items()
            },
            "source_sha256": spec["sha256"],
            "model_sha256": digest,
            "baseline": _summary(base),
            "selected": _summary(winner),
            "improved": winner is not base,
            "reason": why,
            "trials": trials,
            "skipped": skipped,
            "runtime": {
                "ort": ort.__version__,
                "system": platform.system(),
                "machine": platform.machine(),
                "budget": budget,
            },
        }
