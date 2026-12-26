"""Offline container initializer. Read a fixed list of files from standard input."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import numpy as np
from tokenizers import Tokenizer

from engines import Engine
from replay_core import encode, normalize, output
from t2_prepare import digest

BASE = {'fp32.onnx', 'tokenizer.json'}
READY = BASE | {'int8.onnx', 'manifest.json', 'index.npy', 'ids.json'}
CUSTOM = BASE | {'documents.json'}
PROFILED = CUSTOM | {'queries.json'}


def unpack(stream, stage):
    names = set()
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            if (not member.isreg() or member.name not in READY | PROFILED or member.name in names
                    or member.size > 256*1024**2):
                raise ValueError('Invalid bundle member')
            names.add(member.name)
            with (stage/member.name).open('xb') as dest:
                shutil.copyfileobj(archive.extractfile(member), dest)
    if names not in (READY, CUSTOM, PROFILED):
        raise ValueError('Incomplete bundle')
    return names


def validate(rows):
    if not isinstance(rows, list) or not 2 <= len(rows) <= 50000:
        raise ValueError('Supply 2–50000 documents')
    ids = set()
    for row in rows:
        if (not isinstance(row, list) or len(row) != 2
                or not all(isinstance(v, str) and v.strip() for v in row)
                or len(row[0]) > 200 or row[0] in ids):
            raise ValueError('Expected [unique string ID, non-empty text] pairs')
        ids.add(row[0])


def make_index(stage, identity=None):
    source = stage/'documents.json'
    rows = json.loads(source.read_text(encoding='utf-8'))
    validate(rows)
    source.unlink()
    tok = Tokenizer.from_file(str(stage/'tokenizer.json'))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    queries = stage/'queries.json'
    if queries.exists():
        from corpus_profile import validate_queries
        data = json.loads(queries.read_text(encoding='utf-8'))
        queries.unlink()
        validate_queries(data, tok)
    session = Engine(stage, 'ort').compile(str(stage/'fp32.onnx'))
    parts = []
    for i in range(0, len(rows), 32):
        feed = encode(tok, [row[1] for row in rows[i:i+32]])
        parts.append(normalize(output(session, feed)))
    np.save(stage/'index.npy', np.concatenate(parts), allow_pickle=False)
    (stage/'ids.json').write_text(json.dumps([row[0] for row in rows]))
    if identity:
        from corpus_profile import profile
        profile(stage, tok, session, data)
    files = {p.name: digest(p) for p in stage.iterdir()}
    manifest = dict(files=files, threshold=None)
    if identity:
        manifest['inputs'] = identity
    (stage/'manifest.json').write_text(json.dumps(manifest))


def install(stream, root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/'bundle'
        stage.mkdir()
        names = unpack(stream, stage)
        dest = root/'bundle'
        if names == PROFILED:
            identity = {name: digest(stage/name) for name in sorted(names)}
            if dest.exists():
                meta = json.loads((dest/'manifest.json').read_text())
                if meta.get('inputs') != identity:
                    raise ValueError('Different inputs. Choose a new Compose project.')
                for name in BASE | {'profile.json', 'index.npy', 'ids.json'} | ({'int8.onnx'} if 'int8.onnx' in meta['files'] else set()):
                    if digest(dest/name) != meta['files'][name]:
                        raise ValueError('Invalid cached file')
                print('Reusing previously measured profile')
                return
            make_index(stage, identity)
        elif names == CUSTOM:
            make_index(stage)
        else:
            files = json.loads((stage/'manifest.json').read_text())['files']
            for name in READY - {'manifest.json'}:
                if digest(stage/name) != files[name]:
                    raise ValueError('File hash mismatch')
        if dest.exists():
            if digest(dest/'manifest.json') != digest(stage/'manifest.json'):
                raise ValueError('Different corpus installed. Choose another Compose project name.')
            for name, expected in json.loads((stage/'manifest.json').read_text())['files'].items():
                if digest(dest/name) != expected:
                    raise ValueError('Existing volume differs from bundle')
        else:
            stage.rename(dest)


if __name__ == '__main__':
    import os
    install(sys.stdin.buffer, Path('/data'))
    backend = os.environ.get('TURN_BACKEND', 'ort')
    if backend in ('ort-cls', 'ort-packed', 'ort-passive'):
        from cls_model import build
        build(Path('/data/bundle'), packed=backend != 'ort-cls')
