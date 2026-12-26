"""Build and run a loopback-only TurnBench server using Python and Docker Compose."""
import argparse
import os
from pathlib import Path
import subprocess
import tarfile

from model_assets import fetch
from serving_config import BACKENDS, DISPATCH, validate_config

ROOT = Path(__file__).resolve().parent
BUNDLE = ('fp32.onnx', 'tokenizer.json', 'int8.onnx', 'manifest.json', 'index.npy', 'ids.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--documents', type=Path, default=ROOT/'demo/documents.json')
    source.add_argument('--bundle', type=Path, help='Trusted T2 bundle created with api_bundle.py')
    p.add_argument('--queries', type=Path, help='Calibrate custom retrieval on two disjoint query sets')
    p.add_argument('--cache', type=Path, default=ROOT/'.models')
    p.add_argument('--project', default='turnbench-local')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--mode', choices=['fp', 'adaptive', 'switch'], default='fp')
    p.add_argument('--backend', choices=BACKENDS, default='ort')
    p.add_argument('--dispatch', choices=DISPATCH, default='fifo')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--queue', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--timeout-ms', type=int, default=1000)
    args = p.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.queue <= 4096
            and 1 <= args.batch <= 32 and 1 <= args.timeout_ms <= 60000):
        p.error('Invalid port, batch, queue or timeout')
    if args.queries and (args.bundle or args.mode != 'fp'):
        p.error('--queries is only for custom documents, without --bundle or --mode')
    try:
        validate_config('auto' if args.queries else args.mode, args.backend, args.dispatch, args.threads)
    except ValueError as exc:
        p.error(str(exc))
    if args.bundle:
        files = {name: args.bundle/name for name in BUNDLE}
    else:
        if args.mode != 'fp':
            p.error('For custom corpora omit --mode and optionally supply --queries for calibration.')
        args.cache.mkdir(exist_ok=True, parents=True)
        files = {name: fetch(args.cache, name) for name in ('fp32.onnx', 'tokenizer.json')}
        files['documents.json'] = args.documents
        if args.queries:
            files['queries.json'] = args.queries
            args.mode = 'auto'
    for path in files.values():
        if not path.is_file() or path.stat().st_size > 256*1024**2:
            p.error(f'Missing or oversized file: {path.name}')
    env = dict(os.environ, TURN_PORT=str(args.port), TURN_MODE=args.mode, TURN_QUEUE=str(args.queue),
               TURN_BATCH=str(args.batch), TURN_TIMEOUT_MS=str(args.timeout_ms),
               TURN_BACKEND=args.backend, TURN_DISPATCH=args.dispatch, TURN_THREADS=str(args.threads))
    compose = ['docker', 'compose', '-f', str(ROOT/'compose.yaml'), '-p', args.project]
    subprocess.run(compose+['build', 'retrieval'], env=env, check=True)
    with subprocess.Popen(compose+['run', '--rm', '-T', '--no-deps', 'seed'],
                          stdin=subprocess.PIPE, env=env) as child:
        with child.stdin, tarfile.open(fileobj=child.stdin, mode='w|', dereference=True) as archive:
            for name, path in files.items():
                info = archive.gettarinfo(str(path), arcname=name)
                info.mode = 0o644
                with path.open('rb') as src:
                    archive.addfile(info, src)
        if child.wait():
            raise SystemExit('Bundle preparation failed. Existing data was preserved.')
    subprocess.run(compose+['up', '-d', '--no-build', '--wait', '--wait-timeout', '90', 'retrieval'],
                   env=env, check=True)
    print(f'Search: http://127.0.0.1:{args.port}/')
    if args.queries:
        print(f'Profile: http://127.0.0.1:{args.port}/profile')
    print(f'Local docs: http://127.0.0.1:{args.port}/docs')
    print(f'Stop from repository root: docker compose -p {args.project} down')


if __name__ == '__main__':
    main()
