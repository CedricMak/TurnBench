"""Build an offline serving bundle from the verified T2 index and pinned models."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from onnxruntime.quantization import QuantType, quantize_dynamic
from public_bench import fetch
from t2_prepare import digest


def build(root, cache, out):
    ref = json.loads(Path('evidence/t2-replay.json').read_text())
    meta = json.loads((root/'index-meta.json').read_text())
    if (digest(root/'documents.json') != ref['index']['documents']
            or meta['documents'] != ref['index']['documents']
            or meta['source'] != ref['index']['source']
            or digest(root/'fp32-index.npy') != meta['sha256']):
        raise ValueError('Rebuild the T2 pool and index')
    if out.exists():
        raise FileExistsError('Use a new output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'bundle'
        stage.mkdir()
        for name in ['fp32.onnx', 'tokenizer.json']:
            shutil.copyfile(fetch(cache, name), stage/name)
        quantize_dynamic(str(stage/'fp32.onnx'), str(stage/'int8.onnx'),
                         op_types_to_quantize=['MatMul'], per_channel=True,
                         weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
        if digest(stage/'int8.onnx') != ref['candidate']:
            raise ValueError('INT8 candidate mismatch')
        shutil.copyfile(root/'fp32-index.npy', stage/'index.npy')
        ids = [row[0] for row in json.loads((root/'documents.json').read_text())]
        (stage/'ids.json').write_text(json.dumps(ids))
        files = {p.name: digest(p) for p in stage.iterdir()}
        (stage/'manifest.json').write_text(json.dumps(dict(files=files, threshold=ref['calibration']['threshold'])))
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('local-results/t2'))
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    parser.add_argument('--out', type=Path, default=Path('local-results/api'))
    args = parser.parse_args()
    build(args.root, args.cache, args.out)
