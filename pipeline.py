"""Local Studio job ownership, file export and managed loopback deployments."""

import asyncio
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Literal
from urllib.parse import unquote
from uuid import uuid4

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect

ROOT = Path(__file__).resolve().parent
ENV = {
    "OPENVINO_TELEMETRY_OPTOUT": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
MIB = 1024**2
PARTS = [
    "source.onnx",
    "sample.upload",
    "validate.upload",
    "tokenizer.json",
    "documents.json",
    "queries.json",
]
CAPS = [256, 256, 256, 16, 16, 1]
OUTPUTS = {
    "model": "model.onnx",
    "config": "config.json",
    "bundle": "bundle.zip",
    "report": "report.json",
}
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Frame-Options": "DENY",
}
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


class Problem(Exception):
    def __init__(self, message, status=400):
        self.message, self.status = message, status


class Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    mode: Literal["tensor", "retrieval"] = "tensor"
    objective: Literal["latency", "size", "cpu"] = "latency"
    tolerance: float = Field(default=0.02, ge=0, le=1)
    int8: bool = False
    demo: bool = False
    classification: str | None = Field(default=None, max_length=512)


def authorize(req, token):
    host = req.headers.get("host", "")
    name, _, port = host.partition(":")
    if (
        name not in {"127.0.0.1", "localhost"}
        or (port and not port.isdecimal())
        or req.headers.get("origin", "http://" + host) != "http://" + host
        or req.headers.get("sec-fetch-site", "none") not in ("none", "same-origin")
    ):
        raise Problem("仅限本机同源工作台", 403)
    if req.method == "POST" and not secrets.compare_digest(
        req.headers.get("x-turnbench", "").encode(), token.encode()
    ):
        raise Problem("请刷新本机工作台页面后重试", 403)


def lengths(req, options):
    sizes = json.loads(req.headers.get("x-parts", "[]"))
    if not isinstance(sizes, list) or len(sizes) != len(PARTS):
        raise Problem("文件列表不完整")
    for size, cap in zip(sizes, CAPS, strict=True):
        if type(size) is not int or not 0 <= size <= cap * MIB:
            raise Problem("文件大小无效或超过上限", 413)
    if options.demo:
        if any(sizes) or options.mode != "tensor":
            raise Problem("示例任务不接受上传文件")
    elif not sizes[0]:
        raise Problem("请上传单文件 ONNX 模型")
    elif options.mode == "tensor":
        if not sizes[1] or any(sizes[3:]):
            raise Problem("张量模式需要 NPZ 或 JSON 输入样本")
    elif any(sizes[1:3]) or not all(sizes[3:]) or options.classification is not None:
        raise Problem("请同时提供检索模型、分词器、文档和查询")
    return sizes


async def receive(req, folder, names, sizes):
    """Stream known-length parts to fixed filenames without buffering the upload."""
    if int(req.headers.get("content-length", "0")) != sum(sizes):
        raise Problem("文件长度与声明不符")
    with contextlib.ExitStack() as stack:
        targets = [
            (stack.enter_context((folder / n).open("xb")), count)
            for n, count in zip(names, sizes, strict=True)
            if count
        ]
        offset = 0
        async with asyncio.timeout(180):
            async for data in req.stream():
                chunk = memoryview(data)
                while chunk:
                    if not targets:
                        raise Problem("收到多余数据")
                    stream, size = targets[0]
                    n = min(len(chunk), size - offset)
                    stream.write(chunk[:n])
                    chunk = chunk[n:]
                    offset += n
                    if offset == size:
                        targets.pop(0)
                        offset = 0
        if targets:
            raise Problem("文件不完整")


async def spawn(*args, **params):
    # If cancellation races with process creation we still own and reap the child.
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            *map(str, args),
            cwd=ROOT,
            env={**os.environ, **ENV},
            stderr=asyncio.subprocess.DEVNULL,
            **params,
        )
    )
    try:
        return await asyncio.shield(launch)
    except asyncio.CancelledError:
        with contextlib.suppress(OSError):
            await terminate(await launch)
        raise


async def terminate(proc):
    if proc is None or proc.returncode is not None:
        return
    if proc.stdin:
        proc.stdin.close()
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), 3)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


async def inspect_upload(req):
    size = int(req.headers.get("content-length", "0"))
    if not 0 < size <= 256 * MIB:
        raise Problem("ONNX 文件应为 1 字节至 256 MiB", 413)
    with tempfile.TemporaryDirectory() as tmp:
        await receive(req, Path(tmp), ["source.onnx"], [size])
        p = await spawn(
            "inspect_model.py",
            Path(tmp) / "source.onnx",
            "--inspect",
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            data, _ = await asyncio.wait_for(p.communicate(), 60)
            if p.returncode:
                raise Problem("读取失败。请提供有效的单文件 ONNX，包含全部权重和已知输入维数。")
            return json.loads(data)
        finally:
            await terminate(p)


class Studio:
    """One job, one live service and a single rollback slot per Studio process."""

    def __init__(self):
        self.root = None
        self.job = self.task = self.active = self.previous = self.server = None
        self.lock = asyncio.Lock()
        self.token = secrets.token_urlsafe(32)

    def folder(self, key):
        return Path(self.root.name) / key

    def running(self):
        return self.job and self.job["status"] == "running"

    def collect(self):
        keep = {x["id"] for x in (self.job, self.active, self.previous) if x}
        if self.root:
            for path in Path(self.root.name).iterdir():
                if path.name not in keep:
                    shutil.rmtree(path, ignore_errors=True)

    def status(self):
        if self.running():
            path = self.folder(self.job["id"]) / "stage"
            if path.exists():
                self.job["stage"] = path.read_text(encoding="ascii")
        active = self.active if self.server and self.server.returncode is None else None
        return {"job": self.job, "active": active, "rollback": bool(self.previous)}

    async def start(self, req):
        options = Options.model_validate_json(unquote(req.headers.get("x-options", "{}")))
        sizes = lengths(req, options)
        if not self.root:
            self.root = tempfile.TemporaryDirectory(prefix="turnbench-studio-")
        key = uuid4().hex
        folder = self.folder(key)
        folder.mkdir(mode=0o700)
        try:
            await receive(req, folder, PARTS, sizes)
            if options.demo:
                shutil.copyfile(ROOT / "demo/digits.onnx", folder / "source.onnx")
                shutil.copyfile(ROOT / "demo/digits.npz", folder / "sample.upload")
                options.classification = "scores"
            (folder / "options.json").write_text(options.model_dump_json(), encoding="utf8")
            self.job = {"id": key, "status": "running", "stage": "preparing"}
            self.task = asyncio.create_task(self.work(folder, self.job))
        finally:
            self.collect()

    async def work(self, folder, job):
        proc = None
        try:
            proc = await spawn("pipeline_worker.py", folder, stdout=asyncio.subprocess.DEVNULL)
            async with asyncio.timeout(900):
                if await proc.wait():
                    message = folder / "error.txt"
                    reason = (
                        message.read_text(encoding="utf8")
                        if message.is_file()
                        else "模型处理进程异常退出，请减小样本或检查模型"
                    )
                    job.update(status="failed", stage="failed", error=reason[:500])
                else:
                    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
                    if not all((folder / name).is_file() for name in OUTPUTS.values()):
                        raise ValueError("Missing artifact")
                    job.update(status="complete", stage="complete", report=report)
        except TimeoutError:
            job.update(status="failed", stage="failed", error="任务已超过 15 分钟，请减小输入批次")
        except asyncio.CancelledError:
            job.update(status="cancelled", stage="cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - keep background task failures visible in the UI
            job.update(
                status="failed", stage="failed", error=f"任务异常结束 ({type(exc).__name__})"
            )
        finally:
            await terminate(proc)
            if job["status"] != "complete":
                shutil.rmtree(folder, ignore_errors=True)

    async def cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            if self.running():
                self.job.update(status="cancelled", stage="cancelled")
                shutil.rmtree(self.folder(self.job["id"]), ignore_errors=True)

    async def stop(self):
        await terminate(self.server)
        self.server = self.active = self.previous = None
        self.collect()

    async def close(self):
        await self.cancel()
        await self.stop()
        if self.root:
            self.root.cleanup()
            self.root = None

    async def launch(self, target):
        folder = self.folder(target["id"])
        if (
            hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
            != target["config_sha256"]
        ):
            raise Problem("配置校验未通过，请重新优化", 409)
        proc = await spawn(
            ROOT / "pipeline_serve.py",
            "--directory",
            folder,
            "--port",
            "0",
            "--check-sample",
            folder / "sample.npz",
            "--watch-stdin",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=2 * MIB,
        )
        try:
            async with asyncio.timeout(90):
                ready = json.loads(await proc.stdout.readline())
                port = ready["port"]
                if type(port) is not int or not 0 < port <= 65535:
                    raise ValueError("Invalid port")
                url = f"http://127.0.0.1:{port}"
                async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                    health = (await client.get(url + "/health")).raise_for_status().json()
                if (
                    not health["ready"]
                    or health["sha256"] != target["sha256"]
                    or health["mode"] != target["mode"]
                ):
                    raise ValueError("Invalid worker")
        except BaseException as exc:
            await terminate(proc)
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise Problem("部署自检失败，原有服务未切换。请检查模型、文件和内存。", 422) from exc
        old = self.server
        self.previous = self.active
        self.active = dict(target, url=url)
        self.server = proc
        await terminate(old)
        self.collect()

    async def try_active(self, data):
        start = perf_counter()
        url = self.active["url"]
        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
            if self.active["mode"] == "retrieval":
                response = await client.post(
                    url + "/search", json={"query": data.get("query"), "k": 3}
                )
            else:
                path = self.folder(self.active["id"]) / "sample.npz"

                async def chunks():
                    with path.open("rb") as fp:
                        while block := fp.read(256 * 1024):
                            yield block

                response = await client.post(
                    url + "/preview",
                    content=chunks(),
                    headers={
                        "Content-Type": "application/x-npz",
                        "Content-Length": str(path.stat().st_size),
                    },
                )
            if not response.is_success:
                raise Problem(response.json().get("error", "推理失败"), response.status_code)
            result = response.json()
            preview = result.get("results", result.get("preview", result))
            return {
                "ms": round(1000 * (perf_counter() - start), 3),
                "preview": json.dumps(preview, ensure_ascii=False, indent=2)[:8000],
            }

    async def action(self, req, action):
        if self.lock.locked():
            raise Problem("工作台正忙，请稍后再试", 409)
        async with self.lock:
            if action in ("inspect", "start"):
                if self.running() or getattr(getattr(req.app.state, "lab", None), "active", None):
                    raise Problem("已有实验运行中，请等待或先取消", 409)
                if action == "inspect":
                    return await inspect_upload(req)
                await self.start(req)
                return self.status()
            if (
                int(req.headers.get("content-length", 0)) > 16384
                or "transfer-encoding" in req.headers
            ):
                raise Problem("请求过大", 413)
            data = await req.json()
            if not isinstance(data, dict):
                raise Problem("无效请求")
            selected = self.active if action in ("rollback", "stop", "try") else self.job
            if not selected or data.get("id") != selected["id"]:
                raise Problem("任务已切换，请刷新页面", 409)
            if action == "cancel" and self.running():
                await self.cancel()
            elif action == "clear" and not self.running():
                self.job = None
                self.collect()
            elif action == "deploy" and self.job["status"] == "complete":
                if not self.status()["active"] or self.active["id"] != self.job["id"]:
                    report = self.job["report"]
                    await self.launch(
                        {
                            "id": self.job["id"],
                            "mode": report["mode"],
                            "config_sha256": report["config_sha256"],
                            "sha256": report["model_sha256"],
                        }
                    )
            elif action == "rollback" and self.previous:
                await self.launch(self.previous)
            elif action == "stop":
                await self.stop()
            elif action == "try" and self.status()["active"]:
                return await self.try_active(data)
            else:
                raise Problem("当前状态无法执行此操作", 409)
            return self.status()


def example(key):
    names = {
        "model": "digits.onnx",
        "sample": "digits.npz",
        "documents": "documents.json",
        "fruit": "fruit-search.zip",
    }
    if key in names:
        return FileResponse(ROOT / "demo" / names[key], filename=names[key], headers=HEADERS)
    if key == "queries":
        content = [
            q for _, q in json.loads((ROOT / "demo/holdout.json").read_text(encoding="utf8"))
        ]
    elif key == "json":
        import numpy as np

        with np.load(ROOT / "demo/digits.npz", allow_pickle=False) as data:
            content = {"pixels": data["pixels"][:2].tolist()}
    else:
        raise Problem("无此示例", 404)
    name = "queries.json" if key == "queries" else "pixels.json"
    return JSONResponse(
        content, headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'}
    )


def attach_studio(app, standalone=False):
    studio = Studio()
    app.state.studio = studio
    router = APIRouter(include_in_schema=False)
    previous = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(instance):
        async with previous(instance) as state:
            try:
                yield state
            finally:
                await studio.close()

    app.router.lifespan_context = lifespan

    @app.exception_handler(ClientDisconnect)
    async def upload_cancelled(req, exc):
        return JSONResponse({"error": "上传已中止"}, status_code=400, headers=HEADERS)

    @app.exception_handler(Problem)
    async def problem(req, exc):
        return JSONResponse({"error": exc.message}, status_code=exc.status, headers=HEADERS)

    @router.get("/studio")
    async def home(request: Request):
        authorize(request, studio.token)
        page = (ROOT / "pipeline.html").read_text(encoding="utf8")
        return HTMLResponse(
            page.replace("__TOKEN__", studio.token).replace("__CLASSIC__", json.dumps(standalone)),
            headers={**HEADERS, "Content-Security-Policy": CSP},
        )

    if standalone:
        router.add_api_route("/", home, methods=["GET"])

    @router.get("/studio/status")
    async def status(request: Request):
        authorize(request, studio.token)
        return JSONResponse(studio.status(), headers=HEADERS)

    @router.get("/studio/example/{key}")
    async def sample(key: str, request: Request):
        authorize(request, studio.token)
        return example(key)

    @router.get("/studio/file/{key}/{kind}")
    async def download(key: str, kind: str, request: Request):
        authorize(request, studio.token)
        job = studio.job
        if not job or job["id"] != key or job["status"] != "complete" or kind not in OUTPUTS:
            raise Problem("文件尚未生成或任务已清除", 404)
        name = OUTPUTS[kind]
        return FileResponse(
            studio.folder(key) / name,
            filename=name,
            headers=HEADERS,
            media_type="application/octet-stream",
        )

    @router.post("/studio/{action}")
    async def change(action: str, request: Request):
        authorize(request, studio.token)
        try:
            result = await studio.action(request, action)
        except (ValueError, TypeError, ValidationError, RecursionError) as exc:
            raise Problem("请检查文件列表、优化目标、误差范围和请求格式") from exc
        except (TimeoutError, httpx.HTTPError, OSError) as exc:
            raise Problem("请求超时、存储不足或本机服务不可用，请重试", 503) from exc
        return JSONResponse(result, status_code=202 if action == "start" else 200, headers=HEADERS)

    app.include_router(router)
    return studio
