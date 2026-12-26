"""CPU execution adapters for captured ONNX tensor workloads."""
import numpy as np


class Engine:
    def __init__(self, root, runtime, *, threads=2, spin=True):
        if not 1 <= threads <= 64:
            raise ValueError("Expected 1..64 CPU threads")
        self.root = root
        self.sessions = {}
        if runtime == 'ort':
            import onnxruntime as ort
            ort.disable_telemetry_events()
            self.version = ort.__version__
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            if not spin:
                opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
            self.compile = lambda path: ort.InferenceSession(
                path, opts, providers=['CPUExecutionProvider'])
            self.run = lambda s, j, x: s.run(j['outputs'], x)[0]
        elif runtime == 'ov':
            import openvino as ov
            self.version = ov.__version__
            core = ov.Core()
            settings = {'INFERENCE_NUM_THREADS': threads, 'NUM_STREAMS': 1,
                        'INFERENCE_PRECISION_HINT': 'f32'}
            self.compile = lambda path: core.compile_model(path, 'CPU', settings)
            self.run = lambda s, j, x: s(x)[j['outputs'][0]]
        else:
            raise ValueError(runtime)

    def load(self, name, capacity):
        if len(self.sessions) >= capacity:
            self.sessions.clear()
        self.sessions[name] = self.compile(str(self.root/(name+'.onnx')))

    def infer(self, job):
        xs = {k: np.asarray(v, dtype=np.int64) for k,v in job['feed'].items()}
        return self.run(self.sessions[job['model']], job, xs)
