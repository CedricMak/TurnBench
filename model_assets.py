"""Checksum-pinned public benchmark downloads. Standard library only."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

REV='c5cae0f1942c8d7727372c7b1f6b485aa39e4421'
ZOO=f'https://media.githubusercontent.com/media/onnx/models/{REV}/validated/vision/classification/'
BGE='https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781/'
MNIST='https://storage.googleapis.com/cvdf-datasets/mnist/'
FILES={
    'mnist-12.tar.gz':(ZOO+'mnist/model/mnist-12.tar.gz','a53a59dcaca8804a0f6dfda9a3cf2e082979589391dbde73640b60684f1d24e9'),
    'mobilenetv2-12.tar.gz':(ZOO+'mobilenet/model/mobilenetv2-12.tar.gz','5f83b422708a708b592a5fd56d84710038511789df3ae510b84123930c37762d'),
    't10k-labels-idx1-ubyte.gz':(MNIST+'t10k-labels-idx1-ubyte.gz','f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
    't10k-images-idx3-ubyte.gz':(MNIST+'t10k-images-idx3-ubyte.gz','8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
    'tokenizer.json':(BGE+'tokenizer.json','48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26'),
    'fp32.onnx':(BGE+'onnx/model.onnx','69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a')
}


def _verify(path, expected, message):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(message)


def fetch(cache, name):
    url, expected = FILES[name]
    path = cache/name
    if path.exists():
        _verify(path, expected, f'Unexpected cached content: {name}')
        return path
    with tempfile.TemporaryDirectory(dir=cache) as d:
        tmp = Path(d)/name
        with urlopen(url, timeout=120) as source, tmp.open('wb') as out:
            shutil.copyfileobj(source, out)
        _verify(tmp, expected, f'Checksum mismatch: {name}')
        tmp.replace(path)
    return path
