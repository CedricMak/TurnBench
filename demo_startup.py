"""Compare launch-to-readiness times using two trusted local TurnBench checkouts."""
import argparse
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import platform
import socket
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

from batch_bench import request
from cls_model import checked
from packed_check import check
from t2_prepare import digest

ROOT = Path(__file__).resolve().parent
BLOCKS = 6


def launch(source, directory):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [sys.executable, 'fast_demo.py', '--directory', str(directory), '--threads', '2',
               '--port', str(port)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    start = perf_counter()
    proc = subprocess.Popen(command, cwd=source, stdout=subprocess.PIPE, text=True, env=env)
    try:
        while True:
            if proc.poll() is not None or perf_counter()-start > 90:
                raise RuntimeError('Demo failed to start')
            try:
                with closing(HTTPConnection('127.0.0.1', port, timeout=5)) as conn:
                    health = request(conn, '/health')
                break
            except ConnectionRefusedError:
                sleep(.01)
        elapsed = 1000*(perf_counter()-start)
        if not health['ready'] or health['dispatch'] != 'fifo' or health['runtime']['threads'] != 2:
            raise ValueError('Unexpected service')
        # Verify the live paths only after the timed portion has finished.
        with closing(HTTPConnection('127.0.0.1', port, timeout=15)) as conn:
            audit = check(conn)
    finally:
        proc.terminate()
        try:
            stdout, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
    quality = json.loads(stdout)
    if not quality['passed'] or quality['queries'] != 48 or quality['top1_hits'] != audit['top1_hits']:
        raise ValueError('Startup checks failed')
    return dict(ready_ms=elapsed, startup=quality, http=audit)


def compare(baseline, directory):
    checked(directory, True)
    files = {key: {name: digest(root/name) for name in ('fast_demo.py', 'turn_api.py')}
             for key,root in [('before',baseline), ('after',ROOT)]}
    if files['before'] == files['after']:
        raise ValueError('Provide a different trusted baseline checkout')
    trials = []
    for block in range(BLOCKS):
        arms = [('before',baseline), ('after',ROOT)]
        for label, path in (arms if block%2 == 0 else arms[::-1]):
            trials.append(dict(block=block, arm=label, **launch(path, directory.resolve())))
    return dict(files=files, trials=trials, python=platform.python_version(), system=platform.system(),
                medians={key: median(t['ready_ms'] for t in trials if t['arm']==key) for key in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path, help='Trusted checkout to execute')
    parser.add_argument('--directory', type=Path, default=ROOT/'local-results/fast-demo')
    parser.add_argument('--out', type=Path, default=ROOT/'local-results/startup.json')
    args = parser.parse_args()
    data = compare(args.baseline, args.directory)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    print(data['medians'])
