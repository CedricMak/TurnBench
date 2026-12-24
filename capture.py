"""Record only scripted requests to an isolated local TraceFAQ instance."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

QUESTIONS = [
    "云盘满了无法上传", "笔记在地铁没信号时能改吗", "导出备份",
    "电脑和手机两边都改了同一页咋办", "我的工单", "怎样把以前删掉的内容找回来",
    "同步冲突", "想把资料带到别的应用里", "忘了账号密码怎么办", "上次的问题是什么",
    "可以几个人一起编辑吗", "离线写作", "手机上的字为什么电脑看不到", "如何恢复误删的笔记",
    "哪里调整成黑色背景", "工单列表", "怎么把整本东西拷出来", "空间不够了",
    "无网络能用吗", "年费贵吗",
]


def capture(root):
    sys.path.insert(0, str(root.resolve()))
    import onnxruntime as ort
    original = ort.InferenceSession.__init__
    run = ort.InferenceSession.run
    traces = {}

    def init(self, path, *a, **kw):
        original(self, path, *a, **kw)
        self.tb_model = Path(path).stem

    def record(self, outputs, feed, *a, **kw):
        start = time.perf_counter()
        result = run(self, outputs, feed, *a, **kw)
        end = time.perf_counter()
        calls.append(dict(model=self.tb_model, outputs=outputs,
                          feed={k: v.tolist() for k, v in feed.items()},
                          offset_ms=round((start-origin)*1000, 3),
                          duration_ms=round((end-start)*1000, 3)))
        return result

    with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
        'TRACEFAQ_TICKETS': str(Path(folder)/'tickets.db'),
        'TRACEFAQ_DB': str(Path(folder)/'scratch.db'), 'TRACEFAQ_INTENT': '1',
        'TRACEFAQ_EDGE': 'int8', 'OLLAMA_MODEL': '', 'LANGSMITH_TRACING': 'false',
        'LANGCHAIN_TRACING_V2': 'false',
    }), patch.object(ort.InferenceSession, '__init__', init), patch.object(ort.InferenceSession, 'run', record):
        from app import app
        client = app.test_client()
        for phase in ('cold', 'warm'):
            traces[phase] = []
            for i, question in enumerate(QUESTIONS):
                calls = []
                origin = time.perf_counter()
                response = client.post('/agent', json={'question': question},
                    headers={'X-Workspace': 'a'*64, 'X-Thread': f'{i:064x}'})
                if response.status_code != 200 or not calls or '向量服务不可用' in str(response.json):
                    raise RuntimeError((question, response.status_code, response.json))
                traces[phase].append(dict(question=question, calls=calls))
            print(phase, [len(t['calls']) for t in traces[phase]])
    return traces


if __name__ == '__main__':
    data = capture(Path('../TraceFAQ'))
    Path('capture.json').write_text(json.dumps(data, ensure_ascii=False))
