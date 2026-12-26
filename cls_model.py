"""Build a retrieval-only FP32 graph from the pinned BGE-small-zh v1.5 export."""
import argparse
import os
from pathlib import Path
import tempfile

from model_assets import FILES
from t2_prepare import digest

NAME = 'fp32-cls.onnx'
SHA256 = '36d0ee3687e514859085a2059ec8eb954887297bcb52de26c93c768cec4c1e79'
PACKED_NAME = 'fp32-packed.onnx'
PACKED_SHA256 = '33169e22fc1c495a61a2ac171ad43228f4f285d1b737ecb94f5bc5e8e76fb58a'
PARENT = '/encoder/layer.2/output/LayerNorm/Add_1_output_0'
QUERY = '/encoder/layer.3/attention/self/query/MatMul'
SKIP = '/encoder/layer.3/attention/output/Add'


def rewrite(model):
    """Keep all keys/values. Only the last layer's CLS query and skip are consumed."""
    from onnx import TensorProto, helper
    graph = model.graph
    nodes = {op.name: op for op in graph.node}
    if (len(graph.output) != 1 or graph.output[0].name != 'last_hidden_state'
            or QUERY not in nodes or SKIP not in nodes or nodes[QUERY].op_type != 'MatMul'
            or nodes[SKIP].op_type != 'Add' or nodes[QUERY].input[0] != PARENT
            or nodes[SKIP].input[1] != PARENT):
        raise ValueError('Unexpected BGE final layer')
    # The export derives query and context reshapes from their own tensors.
    # All final block operations after attention are token-local.
    name = 'turnbench.cls'
    graph.initializer.append(helper.make_tensor('turnbench.zero', TensorProto.INT64, [1], [0]))
    gather = helper.make_node('Gather', [PARENT, 'turnbench.zero'], [name], axis=1, name='TurnBenchCLS')
    nodes[QUERY].input[0] = name
    nodes[SKIP].input[1] = name
    graph.node.insert(next(i for i, op in enumerate(graph.node) if op.name == QUERY), gather)
    graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1
    return model


def pack(model):
    """Keep token-local math compact, restoring independent rows for attention."""
    from onnx import TensorProto, helper
    graph = model.graph
    ops = []

    def emit(kind, inputs, out, **attrs):
        ops.append(helper.make_node(kind, inputs, [out], name=out, **attrs))

    for name, shape, value in [('flat', [1], -1), ('axis', [], 0), ('one', [], 1)]:
        graph.initializer.append(helper.make_tensor('tb.'+name, TensorProto.INT64, shape, [value]))

    # The pinned tokenizer supplies a leading CLS and right padding. Every
    # valid position has its own packed row. Padding copies its row's last
    # valid token, then the original mask excludes those keys from attention.
    mask = 'attention_mask'
    emit('NonZero', [mask], 'tb.active')
    emit('Transpose', ['tb.active'], 'tb.positions', perm=[1, 0])
    emit('Shape', [mask], 'tb.shape')
    emit('Reshape', [mask, 'tb.flat'], 'tb.mask')
    emit('CumSum', ['tb.mask', 'tb.axis'], 'tb.count')
    emit('Sub', ['tb.count', 'tb.one'], 'tb.indices')
    emit('Reshape', ['tb.indices', 'tb.shape'], 'tb.restore')
    emit('Gather', ['tb.restore', 'turnbench.zero'], 'tb.first', axis=1)

    # Break only these edges. Leave the shape calculus and all attention
    # operations in their original [batch, heads, sequence, ...] layout.
    compact = {'/embeddings/LayerNorm/Add_1'}
    restore = set()
    for i in range(4):
        base = f'/encoder/layer.{i}/attention/self/'
        if i < 3:
            compact.add(base+'Reshape_3')
            restore.add(base+'query/Add')
        restore.update([base+'key/Add', base+'value/Add'])

    for node in graph.node:
        if node.name == 'TurnBenchCLS':
            emit('Gather', [PARENT, 'tb.first'], 'turnbench.cls', axis=0)
            continue
        ops.append(node)
        if node.name in compact or node.name in restore:
            original = node.output[0]
            node.output[0] = original+'.before'
            if node.name in compact:
                emit('GatherND', [node.output[0], 'tb.positions'], original)
            else:
                emit('Gather', [node.output[0], 'tb.restore'], original, axis=0)
    del graph.node[:]
    graph.node.extend(ops)
    return model


def checked(directory, packed=False):
    path = directory/(PACKED_NAME if packed else NAME)
    if not path.is_file() or digest(path) != (PACKED_SHA256 if packed else SHA256):
        raise ValueError(f'Missing or invalid {path.name}. Build it with cls_model.py')
    return path


def build(directory, packed=False):
    name = PACKED_NAME if packed else NAME
    src = directory/'fp32.onnx'
    if digest(src) != FILES['fp32.onnx'][1]:
        raise ValueError('Expected the pinned BGE model')
    if (directory/name).exists():
        return checked(directory, packed)
    import onnx
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/name
        model = rewrite(onnx.load(src, load_external_data=False))
        onnx.save(pack(model) if packed else model, path)
        del model
        onnx.checker.check_model(str(path))
        checked(Path(tmp), packed)
        # Publish only the complete verified derived file. No source writes.
        path.chmod(0o644)
        try:
            os.link(path, directory/name)
        except FileExistsError:
            return checked(directory, packed)
    return directory/name


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    p.add_argument('--packed', action='store_true')
    args = p.parse_args()
    print(build(args.bundle, args.packed))
