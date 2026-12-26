"""CPU compilation shared by offline experiments and optional online OpenVINO."""
from time import perf_counter_ns

import numpy as np

SETTINGS = {'INFERENCE_NUM_THREADS': 2, 'NUM_STREAMS': 1, 'INFERENCE_PRECISION_HINT': 'f32'}


def compile_cpu(core, path, size=None, length=32, *, cls_only=False):
    start = perf_counter_ns()
    graph = core.read_model(str(path))
    if size is not None:
        graph.reshape({port: [size, length] for port in graph.inputs})
    if cls_only:
        graph = first_token(graph)
    model = core.compile_model(graph, 'CPU', SETTINGS)
    elapsed = (perf_counter_ns()-start)/1e6
    devices = list(model.get_property('EXECUTION_DEVICES'))
    if not devices or any(d.split('.')[0] != 'CPU' for d in devices):
        raise ValueError(f'Unverified OpenVINO placement: {devices}')
    if size is not None and any(list(p.shape) != [size, length] for p in model.inputs):
        raise ValueError('Unexpected static shape')
    if size is None and not all(p.partial_shape.is_dynamic for p in model.inputs):
        raise ValueError('Expected dynamic BGE inputs')
    return model, dict(load_ms=elapsed, devices=devices)


def compile_ort(path, threads=2):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    start = perf_counter_ns()
    session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    load_ms = (perf_counter_ns()-start)/1e6
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Unexpected ORT provider')
    return session, load_ms


def first_token(graph):
    """Return a new graph exposing only BGE's CLS vector, preserving axis 1."""
    import openvino as ov
    if len(graph.outputs) != 1 or 'last_hidden_state' not in graph.output(0).names:
        raise ValueError('Expected only last_hidden_state')
    hidden = graph.get_results()[0].input_value(0)
    shape = hidden.partial_shape
    if (shape.rank.is_dynamic or shape.rank.get_length() != 3 or shape[2].is_dynamic
            or shape[2].get_length() != 512 or hidden.element_type != ov.Type.f32):
        raise ValueError('Expected a BGE FP32 [B,T,512] output')
    token = ov.opset13.gather(hidden, np.array([0], dtype=np.int64), np.int64(1))
    return ov.Model([token], graph.get_parameters(), 'TurnBench-CLS')


class OpenVINOQuery:
    """A single FP32 request owned by the queue's one inference consumer."""
    def __init__(self, path, cls_only):
        import openvino as ov
        core = ov.Core()
        self.compiled, self.meta = compile_cpu(core, path, cls_only=cls_only)
        self.meta.update(version=ov.__version__, cpu=core.get_property('CPU', 'FULL_DEVICE_NAME').strip(),
                         cls_only=cls_only)
        self.request = self.compiled.create_infer_request()
        self.cls_only = cls_only

    def run(self, names, feed):
        if names != ['last_hidden_state']:
            raise ValueError('Unsupported retrieval output')
        batch, width = feed['input_ids'].shape
        values = self.request.infer(feed)[0]
        if values.dtype != np.float32 or values.shape != (batch, 1 if self.cls_only else width, 512):
            raise ValueError('Unexpected OpenVINO output')
        return [values]
