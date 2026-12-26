"""Prepare local data, tune and export a portable service. Caller owns this job directory."""

import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from inspect_model import inspect
from pipeline_opt import session, tune

ROOT = Path(__file__).resolve().parent
TENSOR_LIMIT = 8 * 1024**2


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


def stage(folder, name):
    (folder / "stage.tmp").write_text(name, encoding="ascii")
    (folder / "stage.tmp").replace(folder / "stage")


def tensor_data(folder, spec):
    from pipeline_serve import parse_inputs

    for key in ("sample", "validate"):
        path = folder / (key + ".upload")
        if not path.exists():
            if key == "sample":
                raise ValueError("请提供真实的 NPZ 或 JSON 输入样本")
            continue
        target = path.with_suffix(".npz")
        with path.open("rb") as stream:
            if stream.read(4) == b"PK\x03\x04":
                path.replace(target)
                continue
        if path.stat().st_size > TENSOR_LIMIT:
            raise ValueError("JSON 输入上限为 8 MiB，较大的样本请用 NPZ")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and set(data) == {"inputs"} and isinstance(data["inputs"], dict):
            data = data["inputs"]
        arrays = parse_inputs(data, spec["inputs"])
        # Positional names prevent valid ONNX input names like "file" colliding
        # with numpy.savez keyword arguments.
        with ZipFile(target, "x", compression=ZIP_STORED) as z:
            for name, array in arrays.items():
                with z.open(name + ".npy", "w") as out:
                    np.lib.format.write_array(out, array, allow_pickle=False)
        path.unlink()


class RankingGate:
    """Always rebuild the candidate's index and rank queries with serving batch size one."""

    def __init__(self, folder):
        from pipeline_retrieval import Encoder, read_texts

        self.folder = folder
        self.docs = read_texts(folder / "documents.json", pairs=True)
        self.questions = read_texts(folder / "queries.json")
        # Keep a known, in-vocabulary query for the private deployment self-test.
        (folder / "smoke.txt").write_text(self.questions[0], encoding="utf8")
        self.k = min(3, len(self.docs))
        self.reference = None
        self.passed = {}
        self.audit = []
        model = Encoder(folder, session(folder / "source.onnx", 1))
        mid = len(self.questions) // 2
        for name, group in [("sample", self.questions[:mid]), ("validate", self.questions[mid:])]:
            np.savez(folder / f"{name}.npz", **model.feed(group[:8]))
        self.length = model.length
        self.pooling = model.pooling
        self.output = model.output

    def __call__(self, path, threads):
        from pipeline_retrieval import Encoder

        encoder = Encoder(self.folder, session(path, threads))
        index = encoder.index(self.docs)
        ranks = [[i for i, _ in encoder.search_index(index, q, self.k)] for q in self.questions]
        if self.reference is None:
            self.reference = ranks
        changed = sum(a != b for a, b in zip(self.reference, ranks, strict=True))
        sha = digest(path)
        self.audit.append({"sha256": sha, "threads": threads, "changed": changed})
        if changed:
            return f"检索前 {self.k} 名有 {changed} 条问题的结果或顺序变化"
        key = sha, threads
        name = self.folder / f"index-{len(self.audit)}.npy"
        np.save(name, index, allow_pickle=False)
        self.passed[key] = name
        return None

    def finish(self, report):
        key = report["model_sha256"], report["selected"]["threads"]
        self.passed[key].replace(self.folder / "index.npy")
        for path in self.passed.values():
            path.unlink(missing_ok=True)
        return {
            "documents": len(self.docs),
            "queries": len(self.questions),
            "k": self.k,
            "checks": self.audit,
            "output": self.output,
            "pooling": self.pooling,
            "sequence_length": self.length,
            "query_sha256": digest(self.folder / "queries.json"),
        }


def package(folder, report, mode):
    selected = inspect(folder / "model.onnx")
    if report["model_sha256"] != selected["sha256"]:
        raise ValueError("导出模型与评测结果不匹配")
    files = []
    modules = ["numpy", "onnxruntime"]
    if mode == "retrieval":
        files.extend(["documents.json", "index.npy", "tokenizer.json", "pipeline_retrieval.py"])
        modules.append("tokenizers")
    for name in ["pipeline_serve.py", "pipeline_retrieval.py"]:
        if name in files or name == "pipeline_serve.py":
            shutil.copyfile(ROOT / name, folder / name)
    versions = {key: version(key) for key in modules}
    config = {
        "schema": "turnbench.local.v1",
        "model": "model.onnx",
        "mode": mode,
        "sha256": selected["sha256"],
        "threads": report["selected"]["threads"],
        "inputs": selected["inputs"],
        "outputs": selected["outputs"],
        "files": {name: digest(folder / name) for name in files},
        "runtime": versions,
        "provider": "CPUExecutionProvider",
        "execution": "sequential",
        "inter_op_threads": 1,
        "spinning": False,
    }
    write_json(folder / "config.json", config)
    report["config_sha256"] = digest(folder / "config.json")
    write_json(folder / "report.json", report)
    (folder / "requirements.txt").write_text(
        "".join(f"{name}=={v}\n" for name, v in versions.items()), encoding="utf8"
    )
    readme = """# TurnBench · 本机推理服务

仅在信任模型和部署包时使用。解压后在这个目录运行以下命令。推荐同平台 Python 3.12。

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python pipeline_serve.py --port 18775

浏览器打开 http://127.0.0.1:18775/ ，按 Ctrl+C 停止。端口被占用可修改 --port。
GET /health 返回模型摘要、输入形状和运行信息。
POST /predict 使用 application/json，格式为 {"inputs":{"输入名":[...]}}。
输入名、数据类型、形状见 config.json。不要公开包含私有数据的部署包。

Use trusted local models only. Run the commands above in the extracted directory.
Use config.json for the input names, shapes and dtypes. The package omits benchmark samples.
"""
    if mode == "retrieval":
        readme += """
此部署包包含文档原文、索引与分词器，不含用户测试问题。
POST /search {"query":"如何恢复文档","k":3}
The package includes document text, embeddings and the tokenizer. Keep it private.
"""
    (folder / "README.md").write_text(readme, encoding="utf8")
    # Use an allowlist. Never ship samples, test questions, logs or the unselected graph.
    with ZipFile(folder / "bundle.zip", "x", compression=ZIP_STORED) as archive:
        for name in [
            "model.onnx",
            "config.json",
            "pipeline_serve.py",
            "requirements.txt",
            "README.md",
            *files,
        ]:
            archive.write(folder / name, name)


def run(folder):
    options = json.loads((folder / "options.json").read_text(encoding="utf8"))
    mode = options["mode"]
    # Reject external weights before opening any inference session.
    spec = inspect(folder / "source.onnx")
    guard = None
    if mode == "retrieval":
        guard = RankingGate(folder)
    else:
        tensor_data(folder, spec)
    stage(folder, "tuning")
    report = tune(folder, options, guard=guard)
    report.update(mode=mode, demo=options["demo"])
    stage(folder, "packaging")
    if guard:
        report["retrieval"] = guard.finish(report)
    package(folder, report, mode)
    for name in ["source.onnx", "validate.npz", "queries.json"]:
        (folder / name).unlink(missing_ok=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        run(directory)
    except Exception as exc:  # noqa: BLE001 - native runtimes raise backend-specific errors
        message = " ".join(str(exc).split()).replace(str(directory), "<job>")
        (directory / "error.txt").write_text(message[:500] or type(exc).__name__, encoding="utf8")
        sys.exit(1)
