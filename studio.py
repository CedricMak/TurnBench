"""Run Model Studio without fetching any pretrained models. Local, trusted inputs only."""

import argparse
import asyncio
import json
import shutil
import socket
import tempfile
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from pipeline import (
    CSP,
    HEADERS,
    MIB,
    ROOT,
    Problem,
    attach_studio,
    authorize,
    receive,
    spawn,
    terminate,
)


async def classic_result(request, action, folder):
    """Preserve the older comparison API, including its report-plus-graph response."""
    model, sample = folder / "model.onnx", folder / "sample.npz"
    size = int(request.headers.get("content-length", "0"))
    m = int(request.headers.get("x-model-bytes", "0"))
    if not 0 <= m <= 256 * MIB or not 0 <= size - m <= 256 * MIB:
        raise Problem("文件大小无效，每个文件上限为 256 MiB")
    if request.headers.get("x-demo") == "1":
        shutil.copyfile(ROOT / "demo/digits.onnx", model)
        shutil.copyfile(ROOT / "demo/digits.npz", sample)
    else:
        if not m:
            raise Problem("请选择 ONNX 文件")
        await receive(request, folder, [model.name, sample.name], [m, size - m])
    cmd = ["inspect_model.py", str(model)]
    if action == "/optimize":
        cmd[0] = "optimize.py"
        cmd += [
            "--export",
            str(folder / "candidate.onnx"),
            "--tolerance",
            str(float(request.headers.get("x-tolerance", "0.02"))),
        ]
        cls = request.headers.get("x-class-output")
        if cls:
            cmd += ["--classification=" + json.loads(cls)]
    if action == "/inspect":
        cmd += ["--inspect"]
    elif sample.exists():
        cmd += ["--sample", str(sample)]
    else:
        cmd += ["--shapes", request.headers.get("x-shapes", "{}")]
    proc = await spawn(*cmd, stdout=asyncio.subprocess.PIPE)
    try:
        data, _ = await asyncio.wait_for(proc.communicate(), 1020 if action == "/optimize" else 265)
        if proc.returncode:
            raise Problem(
                "请检查模型格式、输入类型和形状。INT8 转换需要带常量权重的 MatMul 或 Gemm。"
            )
        return data
    finally:
        await terminate(proc)


def create_app():
    app = FastAPI(title="TurnBench Studio", docs_url=None, redoc_url=None, openapi_url=None)
    studio = attach_studio(app, standalone=True)

    @app.get("/classic")
    async def classic(request: Request):
        authorize(request, studio.token)
        page = (ROOT / "studio.html").read_text(encoding="utf8").replace("__TOKEN__", studio.token)
        return HTMLResponse(page, headers={**HEADERS, "Content-Security-Policy": CSP})

    @app.post("/inspect")
    @app.post("/run")
    @app.post("/optimize")
    async def compare(request: Request):
        authorize(request, studio.token)
        if studio.lock.locked() or studio.running():
            raise Problem("已有实验运行中", 409)
        tmp = tempfile.TemporaryDirectory()
        folder = Path(tmp.name)
        async with studio.lock:
            try:
                data = await classic_result(request, request.url.path, folder)
            except (ValueError, TypeError, OSError, TimeoutError) as exc:
                tmp.cleanup()
                raise Problem("请检查文件和参数，或缩小本次实验规模") from exc
            except BaseException:
                tmp.cleanup()
                raise
        if request.url.path != "/optimize":
            tmp.cleanup()
            return Response(data, media_type="application/json", headers=HEADERS)

        def stream():
            try:
                yield data
                with (folder / "candidate.onnx").open("rb") as f:
                    while chunk := f.read(MIB):
                        yield chunk
            finally:
                tmp.cleanup()

        return StreamingResponse(
            stream(),
            media_type="application/octet-stream",
            headers={**HEADERS, "X-Report-Length": str(len(data))},
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        sock.listen()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server = uvicorn.Server(uvicorn.Config(create_app(), access_log=False, proxy_headers=False))
        server.run(sockets=[sock])
