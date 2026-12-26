"""Integration checks using local generated models and real short-lived inference services."""

import asyncio
import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

try:
    import httpx

    from studio import create_app
except ImportError as exc:
    if exc.name not in ("fastapi", "httpx", "uvicorn"):
        raise
    httpx = None

from test_pipeline_retrieval import make_fixture

ROOT = Path(__file__).resolve().parent


@unittest.skipUnless(httpx, "Install the API dependencies")
class StudioFlow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = create_app()
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.studio = app.state.studio
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1",
                headers={"X-TurnBench": self.studio.token},
                trust_env=False,
            )
        )

    async def start(self, files=(), **options):
        parts = [*files] + [b""] * (6 - len(files))
        return await self.client.post(
            "/studio/start",
            headers={
                "X-Parts": json.dumps(list(map(len, parts))),
                "X-Options": json.dumps(options),
            },
            content=b"".join(parts),
        )

    async def finish(self, response, expected="complete"):
        self.assertEqual(response.status_code, 202, response.text)
        key = response.json()["job"]["id"]
        await asyncio.wait_for(asyncio.shield(self.studio.task), 60)
        job = (await self.client.get("/studio/status")).json()["job"]
        self.assertEqual(job["status"], expected, job.get("error"))
        self.assertEqual(job["id"], key)
        return key

    async def action(self, name, key, code=200, **data):
        result = await self.client.post("/studio/" + name, json={"id": key, **data})
        self.assertEqual(result.status_code, code, result.text[:300])
        return result.json()

    async def test_examples_and_original_workbench(self):
        home = await self.client.get("/")
        self.assertIn(self.studio.token, home.text)
        self.assertIn("双后端分析", home.text)
        self.assertIn("运行双后端测试", (await self.client.get("/classic")).text)
        demo = await self.client.post("/inspect", headers={"X-Demo": "1"})
        self.assertIn("pixels", demo.json()["inputs"])
        for key in ["model", "sample", "documents", "queries", "json", "fruit"]:
            r = await self.client.get("/studio/example/" + key)
            self.assertEqual(r.status_code, 200)
            self.assertIn("attachment", r.headers["content-disposition"])
        raw = (ROOT / "demo/digits.onnx").read_bytes()
        meta = await self.client.post("/studio/inspect", content=raw)
        self.assertEqual(meta.json(), demo.json())

    async def test_incomplete_or_stale_operations(self):
        self.assertEqual((await self.start()).status_code, 400)
        self.assertEqual((await self.start([b"wrong"], demo=True)).status_code, 400)
        self.assertEqual((await self.start(demo=True, objective="other")).status_code, 400)
        self.assertEqual(
            (await self.client.post("/studio/start", headers={"X-TurnBench": ""})).status_code, 403
        )
        self.assertEqual(
            (
                await self.client.post(
                    "/studio/start", headers={"X-Parts": "[268435457,0,0,0,0,0]"}
                )
            ).status_code,
            413,
        )
        self.assertEqual(
            (await self.client.get("/studio/status", headers={"Host": "invalid"})).status_code, 403
        )
        await self.action("deploy", "missing", 409)
        self.assertFalse(self.studio.job)

    async def test_cancel_and_recover(self):
        job = (await self.start(demo=True)).json()["job"]
        self.assertEqual((await self.start(demo=True)).status_code, 409)
        result = await self.action("cancel", job["id"])
        self.assertEqual(result["job"]["status"], "cancelled")
        self.assertFalse(self.studio.folder(job["id"]).exists())
        key = await self.finish(await self.start([b"not-onnx", b"{}"]), expected="failed")
        self.assertEqual((await self.client.get(f"/studio/file/{key}/model")).status_code, 404)
        await self.action("clear", key)
        self.assertIsNone(self.studio.job)

    async def test_upload_export_and_failed_replacement(self):
        model = (ROOT / "demo/digits.onnx").read_bytes()
        sample = (await self.client.get("/studio/example/json")).content
        validate = (ROOT / "demo/digits.npz").read_bytes()
        key = await self.finish(
            await self.start(
                [model, sample, validate], int8=True, classification="scores", objective="size"
            )
        )
        files = {}
        for kind in ["model", "config", "bundle", "report"]:
            result = await self.client.get(f"/studio/file/{key}/{kind}")
            self.assertEqual(result.status_code, 200)
            files[kind] = result.content
        cfg = json.loads(files["config"])
        report = json.loads(files["report"])
        self.assertTrue(report["validation"])
        self.assertEqual(report["source_sha256"], hashlib.sha256(model).hexdigest())
        self.assertEqual(cfg["sha256"], hashlib.sha256(files["model"]).hexdigest())
        self.assertEqual(cfg["sha256"], report["model_sha256"])
        with ZipFile(io.BytesIO(files["bundle"])) as z:
            self.assertEqual(z.read("model.onnx"), files["model"])
            self.assertEqual(z.read("config.json"), files["config"])
            self.assertEqual(
                set(z.namelist()),
                {"model.onnx", "config.json", "requirements.txt", "README.md", "pipeline_serve.py"},
            )
        first = (await self.action("deploy", key))["active"]
        self.assertIn("digit", (await self.action("try", key))["preview"])
        async with httpx.AsyncClient(trust_env=False) as client:
            prediction = await client.post(
                first["url"] + "/predict", json={"inputs": json.loads(sample)}
            )
            self.assertEqual(len(prediction.json()["outputs"]["digit"]), 2)
        latest = await self.finish(await self.start(demo=True, objective="size", int8=True))
        candidate = self.studio.folder(latest) / "model.onnx"
        raw = candidate.read_bytes()
        candidate.write_bytes(b"corrupt")
        await self.action("deploy", latest, 422)
        self.assertEqual(self.studio.status()["active"], first)
        self.assertIn("digit", (await self.action("try", key))["preview"])
        candidate.write_bytes(raw)
        replacement = await self.action("deploy", latest)
        self.assertTrue(replacement["rollback"])
        self.assertNotEqual(replacement["active"]["url"], first["url"])
        await self.action("stop", key, 409)
        await self.action("clear", latest)
        self.assertEqual((await self.action("rollback", latest))["active"]["id"], key)
        self.assertIn("digit", (await self.action("try", key))["preview"])
        await self.action("stop", key)
        self.assertFalse(self.studio.folder(latest).exists())
        self.assertFalse(self.studio.folder(key).exists())

    async def test_retrieval_upload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            files = [
                (root / x).read_bytes() if x else b""
                for x in ["source.onnx", "", "", "tokenizer.json", "documents.json", "queries.json"]
            ]
            key = await self.finish(await self.start(files, mode="retrieval", objective="cpu"))
        self.assertEqual(self.studio.job["report"]["retrieval"]["documents"], 3)
        await self.action("deploy", key)
        result = await self.action("try", key, query="香蕉")
        self.assertEqual(json.loads(result["preview"])[0]["id"], "banana")
        await self.action("stop", key)
