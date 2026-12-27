"""Exercise actual graph export and use deterministic timings only for policy boundaries."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

import pipeline_opt as opt

DEMO = Path(__file__).resolve().parent / "demo"


class PipelineOptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.onnx"
        self.sample = self.folder / "sample.npz"
        self.validation = self.folder / "validate.npz"
        self.model = self.folder / "model.onnx"
        shutil.copyfile(DEMO / "digits.onnx", self.source)
        shutil.copyfile(DEMO / "digits.npz", self.sample)
        self.options = {"objective": "size", "classification": "scores", "int8": True}

    def test_int8_export_reloads_and_matches_sample_and_validation(self):
        with np.load(self.sample) as archive:
            pixels = archive["pixels"]
        np.savez(self.sample, pixels=pixels[:64])
        np.savez(self.validation, pixels=pixels[64:])
        original = self.source.read_bytes()
        report = opt.tune(self.folder, self.options)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["improved"], report["skipped"])
        self.assertTrue(report["validation"])
        self.assertIn(report["selected"]["graph"], {"int8", "int8-pc"})
        self.assertTrue(opt.inspect(self.model)["operators"].get("MatMulInteger"))
        self.assertEqual(report["selected"]["bytes"], self.model.stat().st_size)
        self.assertLess(report["selected"]["bytes"], report["baseline"]["bytes"])
        self.assertEqual(report["source_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(
            report["model_sha256"], hashlib.sha256(self.model.read_bytes()).hexdigest()
        )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(
            sorted(p.name for p in self.folder.iterdir()),
            ["model.onnx", "sample.npz", "source.onnx", "validate.npz"],
        )
        row = next(r for r in report["trials"] if r["name"] == report["selected"]["name"])
        self.assertEqual([r["phase"] for r in row["rounds"]], ["screen", "A", "B"])
        self.assertEqual([r["input"] for r in row["rounds"]], ["sample", "validate", "validate"])
        self.assertEqual(row["checks"]["validate"]["scores"]["top_changes"], 0)
        for block in row["rounds"]:
            self.assertAlmostEqual(block["p95_ms"], np.percentile(block["ms"], 95))
            self.assertAlmostEqual(block["total_cpu_ms"], len(block["ms"]) * block["cpu_ms"])
        self.assertAlmostEqual(row["p95_ms"], np.mean([r["p95_ms"] for r in row["rounds"][1:]]))
        for batch in (pixels[:64], pixels[64:]):
            feed = {"pixels": batch}
            reference = opt.session(self.source, 1).run(["digit"], feed)[0]
            actual = opt.session(self.model, report["selected"]["threads"]).run(["digit"], feed)[0]
            np.testing.assert_array_equal(actual, reference)

    def test_reduced_range_candidate_can_win_without_relaxing_checks(self):
        # Simulate a runtime where only the per-channel variant is accurate.
        def guard(path, threads):
            return "full-range output changed" if path.stem == "int8" else None

        report = opt.tune(self.folder, self.options, guard)
        self.assertTrue(report["improved"], report["trials"])
        self.assertEqual(report["selected"]["graph"], "int8-pc")
        tensors = [numpy_helper.to_array(v) for v in onnx.load(self.model).graph.initializer]
        weights = next(t for t in tensors if t.dtype == np.int8 and t.shape == (88, 10))
        self.assertLessEqual(int(np.max(np.abs(weights.astype(np.int16)))), 64)
        scales = [v for v in onnx.load(self.model).graph.initializer if "scale" in v.name]
        self.assertTrue(any(list(v.dims) == [10] for v in scales))
        winner = next(r for r in report["trials"] if r["graph"] == "int8-pc")
        self.assertEqual(winner["checks"]["sample"]["scores"]["top_changes"], 0)
        self.assertEqual(winner["checks"]["sample"]["digit"]["different"], 0)
        self.assertLessEqual(winner["checks"]["sample"]["scores"]["relative_l2"], 0.02)

    def test_quality_bar_rejects_smaller_quantized_graph(self):
        report = opt.tune(self.folder, {**self.options, "tolerance": 0})
        quant = next(r for r in report["trials"] if r["graph"] == "int8")
        self.assertFalse(quant["eligible"])
        self.assertFalse(quant["checks"]["sample"]["scores"]["ok"])
        self.assertEqual(report["selected"]["graph"], "original")

    def test_task_guard_rejects_candidate_and_blocks_bad_baseline(self):
        with self.assertRaisesRegex(ValueError, "bad baseline"):
            opt.tune(self.folder, self.options, lambda path, n: "bad baseline")
        self.assertFalse(self.model.exists())

        def guard(path, threads):
            return None if path == self.source else "task ranking changed"

        report = opt.tune(self.folder, self.options, guard)
        self.assertFalse(report["improved"])
        self.assertEqual(report["selected"], report["baseline"])
        self.assertEqual(self.model.read_bytes(), self.source.read_bytes())
        self.assertTrue(any(r["reason"] == "task ranking changed" for r in report["trials"]))

    def test_validation_catches_change_hidden_by_screen_inputs(self):
        # Input is zero at screening so an incorrect weight only changes validation outputs.
        def linear(path, weight, notes):
            node = h.make_node("MatMul", ["features", "W"], ["out"])
            graph = h.make_graph(
                [node],
                "linear",
                [h.make_tensor_value_info("features", T.FLOAT, ["N", 1])],
                [h.make_tensor_value_info("out", T.FLOAT, ["N", 1])],
                [numpy_helper.from_array(np.full((1, 1), weight, np.float32), "W")],
            )
            model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=9)
            model.doc_string = notes
            onnx.save(model, path)
            return opt.inspect(path)

        linear(self.source, 1, "x" * 1024)
        np.savez(self.sample, features=np.zeros((4, 1), np.float32))
        np.savez(self.validation, features=np.ones((4, 1), np.float32))
        with patch.object(opt, "_rewrite", side_effect=lambda _, p: linear(p, 2, "")):
            report = opt.tune(self.folder, {"objective": "size"})
        self.assertFalse(report["improved"])
        self.assertEqual(self.source.read_bytes(), self.model.read_bytes())
        checks = report["trials"][1]["checks"]
        self.assertTrue(checks["sample"]["out"]["ok"])
        self.assertFalse(checks["validate"]["out"]["ok"])
        # Add a less aggressive, smaller candidate with the correct weight.
        self.model.unlink()
        with (
            patch.object(opt, "_rewrite", side_effect=lambda _, p: linear(p, 1, "smaller")),
            patch.object(opt, "convert", side_effect=lambda _, p, **kw: linear(p, 2, "")),
        ):
            report = opt.tune(self.folder, {"objective": "size", "int8": True})
        self.assertTrue(report["improved"])
        self.assertEqual(report["selected"]["graph"], "fp32")
        self.assertFalse(report["trials"][2]["eligible"])

    def test_failed_copy_cleans_scratch_and_preserves_preexisting_export(self):
        def partial_copy(source, dest):
            dest.write_bytes(b"partial")
            raise OSError("full disk")

        with (
            patch.object(opt.shutil, "copyfile", side_effect=partial_copy),
            self.assertRaises(OSError),
        ):
            opt.tune(self.folder, {"objective": "size"})
        self.assertEqual(set(self.folder.iterdir()), {self.sample, self.source})
        self.model.write_bytes(b"previous model")
        with self.assertRaises(FileExistsError):
            opt.tune(self.folder, self.options)
        self.assertEqual(self.model.read_bytes(), b"previous model")

    def test_bad_candidate_does_not_break_baseline(self):
        with (
            patch.object(opt, "_rewrite", side_effect=RuntimeError("native error")),
            patch.object(opt, "convert", side_effect=ValueError("no weights")),
        ):
            report = opt.tune(self.folder, self.options)
        self.assertFalse(report["improved"])
        self.assertEqual(self.source.read_bytes(), self.model.read_bytes())
        self.assertEqual([r["graph"] for r in report["skipped"]], ["fp32", "int8", "int8-pc"])

    def test_malformed_options_and_inputs_never_export(self):
        for malformed in (
            {"objective": "random"},
            {"tolerance": float("nan")},
            {"int8": "yes"},
            {"classification": "digit"},
            {"classification": "unknown"},
        ):
            with self.subTest(options=malformed), self.assertRaises(ValueError):
                opt.tune(self.folder, {**self.options, **malformed})
        shutil.copyfile(self.sample, self.validation)
        with self.assertRaisesRegex(ValueError, "验证数据"):
            opt.tune(self.folder, self.options)
        self.validation.unlink()
        np.savez(self.sample, pixels=np.full((1, 1, 11, 8), np.nan, np.float32))
        with self.assertRaisesRegex(ValueError, "非有限"):
            opt.tune(self.folder, self.options)
        self.sample.unlink()
        with self.assertRaisesRegex(ValueError, "sample.npz"):
            opt.tune(self.folder, self.options)
        self.assertFalse(self.model.exists())

    def test_thread_sweep_and_reversed_pair_cannot_hide_a_regression(self):
        # Only two original-graph sessions race. Trial ordering must flip in B.
        order = []
        timings = iter([10, 7, 10, 7, 12, 10])

        def measure(engine, feed, phase):
            order.append((phase, engine.get_session_options().intra_op_num_threads))
            x = next(timings)
            return {"p50_ms": x, "p95_ms": x, "cpu_ms": x, "phase": phase, "ms": [x]}, engine.run(
                None, feed
            )

        with (
            patch.object(opt, "_rewrite", side_effect=ValueError("skip")),
            patch.object(opt, "thread_limit", return_value=2),
            patch.object(opt, "_measure", measure),
        ):
            report = opt.tune(self.folder, {"objective": "latency"})
        self.assertEqual(
            order, [("screen", 1), ("screen", 2), ("A", 1), ("A", 2), ("B", 2), ("B", 1)]
        )
        self.assertFalse(report["improved"])
        self.assertEqual(report["selected"]["threads"], 1)

    def test_cpu_goal_preserves_tail_and_requires_complete_confirmation(self):
        def trial(cpu, p95):
            return {"rounds": [{}, {"cpu_ms": cpu, "p95_ms": p95}, {"cpu_ms": cpu, "p95_ms": p95}]}

        baseline = trial(10, 100)
        challenger = trial(9.5, 110)
        self.assertTrue(opt._wins(baseline, challenger, "cpu"))
        self.assertFalse(opt._wins(baseline, trial(5, 111), "cpu"))
        challenger["rounds"].pop()
        self.assertFalse(opt._wins(baseline, challenger, "cpu"))
