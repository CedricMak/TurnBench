"""Offline BGE padding audit. No query text, IDs or synthetic timings in the report."""
import json

from cls_model import checked
from engines import Engine
from ordered_replay import HOLDOUT
from replay_core import encode
from t2_mixed import fixture
from t2_prepare import digest
from thread_study import reference, run


def audit(root, bundle):
    engine = Engine(bundle, 'ort')
    tok, index, files, hashes = fixture(root, bundle, engine.version)
    paths = {'ort': bundle/'fp32.onnx', 'ort-cls': checked(bundle), 'ort-packed': checked(bundle, True)}
    paths['ort-passive'] = paths['ort-packed']
    for path in paths.values():
        files[path.name] = digest(path)
    keys = list(paths)

    def measure(feeds, passes, keep_ms):
        refs = reference(paths['ort'], feeds, index)
        records = []
        for block in range(passes):
            for key in keys[block:]+keys[:block]:
                row = run(paths[key], key, 2, feeds, index, refs)
                if not keep_ms:
                    row.pop('ms')
                records.append(dict(block=block, **row))
            print(len(refs), 'batches, completed pass', block+1, flush=True)
        return dict(tokens=sum(int(f['attention_mask'].sum()) for f in feeds),
                    slots=sum(f['attention_mask'].size for f in feeds),
                    records=records, passed=all(r['passed'] for r in records))

    def split(name, expected, count, passes):
        path = root/(name+'.json')
        if digest(path) != expected:
            raise ValueError('Regression pool mismatch')
        files[path.name] = expected
        rows = json.loads(path.read_text())
        if len(rows) != count:
            raise ValueError('Unexpected regression size')
        feeds = [encode(tok, [r[1] for r in rows[i:i+16]]) for i in range(0, count, 16)]
        return measure(feeds, passes, passes > 1)

    mixed = ['短', '查找文档', 'a b c d '*80, '如何备份', '恢复文件'*16, 'x 2', '导出数据']
    stress = measure([encode(tok, group) for group in
                      [mixed, mixed[::-1], mixed[:1], mixed[2:3], (mixed*5)[:32]]], 1, False)
    valid = split('fresh-validation', hashes['fresh-validation'], 512, 1)
    holdout = split('holdout', HOLDOUT, 896, 4)
    return dict(inputs=files, version=engine.version, stress=stress, validation=valid,
                holdout=holdout, passed=all(part['passed'] for part in (stress, valid, holdout)))
