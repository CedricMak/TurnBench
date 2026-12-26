#!/bin/sh
# Launch the offline-capable Studio from the project directory on macOS or Linux.
set -eu
cd "$(dirname "$0")"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin"
export OPENVINO_TELEMETRY_OPTOUT=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PIP_DISABLE_PIP_VERSION_CHECK=1
if [ ! -e .venv ]; then
    py=${PYTHON:-python3.12}
    if ! "$py" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
        echo '请先安装 Python 3.12，再重试。Install CPython 3.12 first.'
        echo 'https://www.python.org/downloads/macos/'
        exit 1
    fi
    "$py" -m venv .venv
fi
python=.venv/bin/python
if ! "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.base_prefix == sys.prefix)'; then
    echo '当前目录的 .venv 不可用，请将程序解压到新目录再试。Use a fresh folder.'
    exit 1
fi
if ! "$python" -c 'import fastapi, httpx, numpy, onnx, onnxruntime, tokenizers, uvicorn, openvino, psutil' 2>/dev/null; then
    echo '首次启动正在安装依赖，完成后会自动打开浏览器。Installing dependencies…'
    if "$python" -c 'import platform, sys; sys.exit((platform.system(), platform.machine()) != ("Darwin", "x86_64"))'; then
        "$python" -m pip install -r requirements-intel-mac.txt
    else
        "$python" -m pip install -r requirements-graph.txt -r requirements-api.txt
    fi
    "$python" -m pip check
fi
echo '工作台运行时请保持此窗口打开。按 Control+C 停止。Keep this window open.'
exec "$python" studio.py "$@"
