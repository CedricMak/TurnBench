"""Build the standalone Studio download from an explicit, public file list."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "Start-TurnBench.command",
    "STUDIO.md",
    "LICENSE",
    "studio.py",
    "studio.html",
    "pipeline.py",
    "pipeline.html",
    "pipeline_opt.py",
    "pipeline_worker.py",
    "pipeline_serve.py",
    "pipeline_retrieval.py",
    "inspect_model.py",
    "optimize.py",
    "engines.py",
    "experiment.py",
    "bench.py",
    "fast_demo.py",
    "serving_config.py",
    "requirements.txt",
    "requirements-api.txt",
    "requirements-ov.txt",
    "requirements-graph.txt",
    "requirements-intel-mac.txt",
    "demo/digits.onnx",
    "demo/digits.npz",
    "demo/documents.json",
    "demo/holdout.json",
    "demo/fruit-search.zip",
)

WELCOME = """TurnBench · 模型工作台

先安装 Python 3.12。Mac 双击 Start-TurnBench.command，首次启动需要联网安装依赖。
也可在解压后的目录打开终端，运行 sh Start-TurnBench.command
浏览器会自动打开。保持终端窗口打开，结束时按 Control+C。

① 保持「内置示例」和「缩小模型文件」，点击「开始自动优化」。
② 完成后点「一键部署到本机」，再点「用测试样本试运行」查看返回的数字预测。
③ 要体验文本检索，选择「文档检索」，解压 demo/fruit-search.zip，
   分别选择包中的 source.onnx、tokenizer.json、documents.json、queries.json。
   开始自动优化并部署，搜索「香蕉」。该小词表示例仅识别苹果、香蕉和梨。

导入自己的模型前请先读 STUDIO.md。只运行可信文件。先下载需要保留的结果再开始下一个任务。
检索部署包内含文档原文。点击「停止服务」后再清除结果，可清理工作台保留的任务。
本地服务仅供本机调用。需要独立运行时下载「部署包 ZIP」并按包内 README.md 启动。

macOS / Linux · Python 3.12 · run sh Start-TurnBench.command in this directory.
After setup, switch to English in your browser. See STUDIO.md for the full workflow.
"""


def package(dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest, "w") as archive:
        for name in (*FILES, "先读我.txt"):
            info = ZipInfo("TurnBench-Studio/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".command") else 0o100644) << 16
            data = WELCOME.encode("utf8") if name == "先读我.txt" else (ROOT / name).read_bytes()
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output)
