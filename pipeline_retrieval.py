"""Small-corpus retrieval shared by the evaluator and the exported CPU service."""

import json

import numpy as np
from tokenizers import Tokenizer


def read_texts(path, *, pairs=False):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    low, high = (2, 2048) if pairs else (4, 128)
    if not isinstance(rows, list) or not low <= len(rows) <= high:
        raise ValueError(f"{path.name} 需要 {low} 至 {high} 条记录")
    seen = set()
    for row in rows:
        if pairs and (not isinstance(row, list) or len(row) != 2):
            raise ValueError('文档格式应为 [["id", "正文"], ...]')
        key, text = row if pairs else (row, row)
        if not (
            isinstance(key, str)
            and key.strip()
            and len(key) <= (256 if pairs else 1024)
            and isinstance(text, str)
            and text.strip()
            and len(text) <= (8192 if pairs else 1024)
        ):
            raise ValueError("需要非空字符串。ID 最长 256 字符，文档 8192，问题 1024")
        if key.strip() in seen:
            raise ValueError("文档 ID 和验证问题各自不能重复")
        seen.add(key.strip())
    return rows


class Encoder:
    """Use the same tokenizer, padding, pooling and precision during validation and serving."""

    def __init__(self, folder, session):
        self.session = session
        self.inputs = {x.name: x for x in session.get_inputs()}
        if (
            not {"input_ids", "attention_mask"}
            <= self.inputs.keys()
            <= {"input_ids", "attention_mask", "token_type_ids"}
        ):
            raise ValueError("检索模式需要 input_ids、attention_mask，可选 token_type_ids")
        if any(
            len(x.shape) != 2
            or isinstance(x.shape[0], int)
            or x.type not in ("tensor(int64)", "tensor(int32)")
            for x in self.inputs.values()
        ):
            raise ValueError("检索模型需要动态批量、二维 int64 或 int32 输入")
        lengths = {x.shape[1] for x in self.inputs.values() if isinstance(x.shape[1], int)}
        self.length = next(iter(lengths), 64)
        if len(lengths) > 1 or not 4 <= self.length <= 512:
            raise ValueError("各输入序列长度必须一致，固定长度须为 4 到 512")
        outputs = {x.name: x for x in session.get_outputs()}
        name = next((s for s in ("sentence_embedding", "last_hidden_state") if s in outputs), None)
        if not name and len(outputs) == 1:
            name = next(iter(outputs))
        if not name or len(outputs[name].shape) not in (2, 3):
            raise ValueError("需要 sentence_embedding、last_hidden_state 或单个二维/三维向量输出")
        self.output = name
        self.pooling = "cls" if len(outputs[name].shape) == 3 else "direct"
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.length)
        padding = self.tok.padding
        pad = (padding or {}).get("pad_token") or next(
            (s for s in ("[PAD]", "<pad>") if self.tok.token_to_id(s) is not None), None
        )
        if not pad or self.tok.token_to_id(pad) is None:
            raise ValueError("分词器需要可用的 [PAD]、<pad> 或显式填充标记")
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad), pad_token=pad, length=self.length)

    def feed(self, texts):
        batch = self.tok.encode_batch(texts)
        attrs = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        return {
            k: np.asarray(
                [getattr(b, attrs[k]) for b in batch],
                dtype=np.int32 if spec.type == "tensor(int32)" else np.int64,
            )
            for k, spec in self.inputs.items()
        }

    def encode(self, texts):
        features = self.session.run([self.output], self.feed(texts))[0]
        if self.pooling == "cls":
            features = features[:, 0]
        if (
            features.ndim != 2
            or features.shape[0] != len(texts)
            or not 1 <= features.shape[1] <= 4096
            or features.dtype.kind != "f"
        ):
            raise ValueError("向量输出应为每条输入对应 1 到 4096 个浮点数")
        vec = features.astype(np.float32, copy=False)
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("模型生成无效或全零向量，请核对模型和分词器")
        return vec / norms

    def index(self, docs):
        return np.concatenate(
            [self.encode([text for _, text in docs[i : i + 8]]) for i in range(0, len(docs), 8)]
        )

    def search_index(self, index, query, k):
        scores = index @ self.encode([query])[0]
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


class Retriever:
    def __init__(self, directory, session):
        self.encoder = Encoder(directory, session)
        self.docs = read_texts(directory / "documents.json", pairs=True)
        self.index = np.load(directory / "index.npy", allow_pickle=False)
        if (
            self.index.ndim != 2
            or len(self.index) != len(self.docs)
            or not np.isfinite(self.index).all()
        ):
            raise ValueError("Invalid document index")

    def search(self, query, k):
        return [
            {"id": self.docs[i][0], "text": self.docs[i][1], "score": score}
            for i, score in self.encoder.search_index(self.index, query, k)
        ]
