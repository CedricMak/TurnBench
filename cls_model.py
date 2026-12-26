"""Build a retrieval-only FP32 graph from the pinned BGE-small-zh v1.5 export."""
import argparse
import os
from pathlib import Path
import tempfile

from model_assets import FILES
from t2_prepare import digest

NAME = 'fp32-cls.onnx'
SHA256 = '36d0ee3687e514859085a2059ec8eb954887297bcb52de26c93c768cec4c1e79'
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


def checked(directory):
    path = directory/NAME
    if not path.is_file() or digest(path) != SHA256:
        raise ValueError('Missing or invalid CLS export. Run python cls_model.py --bundle BUNDLE')
    return path


def build(directory):
    src = directory/'fp32.onnx'
    if digest(src) != FILES['fp32.onnx'][1]:
        raise ValueError('Expected the pinned BGE model')
    if (directory/NAME).exists():
        return checked(directory)
    import onnx
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/NAME
        onnx.save(rewrite(onnx.load(src, load_external_data=False)), path)
        onnx.checker.check_model(str(path))
        checked(Path(tmp))
        # Publish only the complete verified derived file. No source writes.
        path.chmod(0o644)
        try:
            os.link(path, directory/NAME)
        except FileExistsError:
            return checked(directory)
    return directory/NAME


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    print(build(p.parse_args().bundle))
