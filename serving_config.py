"""Shared by the standard-library deploy command and the API."""
BACKENDS = ('ort', 'ort-cls', 'ort-packed', 'ort-passive', 'ov', 'ov-cls')
DISPATCH = ('fifo', 'length', 'coalesce', 'hybrid')
MODES = ('fp', 'adaptive', 'switch', 'auto')


def validate_config(mode, backend, dispatch, threads=2):
    if mode not in MODES or backend not in BACKENDS or dispatch not in DISPATCH:
        raise ValueError('Invalid serving mode, backend or dispatch')
    if mode != 'fp' and (backend != 'ort' or dispatch != 'fifo' or threads != 2):
        raise ValueError('Alternative backends, thread counts and custom dispatch require FP32 mode')
    if not 1 <= threads <= 64 or (backend.startswith('ov') and threads != 2):
        raise ValueError('Use 1..64 threads for ORT or 2 for OpenVINO')
