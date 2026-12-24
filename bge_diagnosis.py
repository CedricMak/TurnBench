"""Reproduce the BGE CPU diagnostic with pinned model and local query splits."""
import argparse
from pathlib import Path
import json
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
from tokenizers import Tokenizer

from cpu_search import measure, screen
from engines import Engine
from inspect_model import inspect
from operator_report import compare
from optimize import convert
from public_bench import fetch
from quant_graph import dynamic_nodes, freeze
from recovery import encode
from routing import dataset


def calibrate(path, feed, output):
    graph = onnx.load(path)
    names = []
    for node in dynamic_nodes(graph):
        for name, dtype in zip(node.output[1:], (TensorProto.FLOAT, TensorProto.UINT8), strict=True):
            graph.graph.output.append(helper.make_tensor_value_info(name, dtype, []))
            names.append(name)
    session = Engine(path.parent, 'ort').compile(graph.SerializeToString())
    values = session.run(names, feed)
    params = {n.name: (float(values[2*i].item()), int(values[2*i+1].item()))
              for i, n in enumerate(dynamic_nodes(graph))}
    if not params or any(not np.isfinite(s) or s <= 0 for s, _ in params.values()):
        raise ValueError('Invalid calibration parameters')
    onnx.save(freeze(onnx.load(path), params), output)
    return params


def diagnose(model, sample, validation, folder):
    paths = dict(original=model, dynamic=folder/'dynamic.onnx', fixed=folder/'fixed.onnx')
    convert(model, paths['dynamic'])
    with np.load(sample, allow_pickle=False) as archive:
        params = calibrate(paths['dynamic'], dict(archive), paths['fixed'])
    with np.load(validation, allow_pickle=False) as archive:
        valid = dict(archive)
    profiles = compare(model, paths['dynamic'], sample)
    fixed = compare(paths['dynamic'], paths['fixed'], validation)
    trials = []
    for order in [list(paths), list(reversed(paths))]:
        row = {}
        for key in order:
            row[key], _ = measure(paths[key], 'ov', valid, ['last_hidden_state'], 20)
        trials.append(row)
    # Compare outputs separately so both timing orders use the same reference.
    refs = {}
    for key in paths:
        stats, outputs = measure(paths[key], 'ov', valid, ['last_hidden_state'], 5, refs.get('original'))
        refs[key] = outputs
        for row in trials:
            row[key].update(ok=stats['ok'], checks=stats['checks'])
    return dict(calibration=params, profiles=profiles, validation_profiles=fixed,
                validation_trials=trials, fixed_sha256=inspect(paths['fixed'])['sha256'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('.models'))
    p.add_argument('--out', type=Path, default=Path('local-results'))
    p.add_argument('--only', choices=('search', 'diagnosis'))
    args = p.parse_args()
    for d in [args.out, args.cache]:
        d.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(str(fetch(args.cache, 'tokenizer.json')))
    tok.enable_padding()
    model = fetch(args.cache, 'fp32.onnx')
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        sample, valid = root/'cal.npz', root/'validation.npz'
        for path, split in [(sample, 'cal'), (valid, 'test')]:
            np.savez(path, **encode(tok, [q for q, _ in dataset(split)[:24]]))
        if args.only != 'diagnosis':
            result = screen(model, sample, valid, limit=17)
            (args.out/'search.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        if args.only != 'search':
            result = diagnose(model, sample, valid, root)
            (args.out/'diagnosis.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
