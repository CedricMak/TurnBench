"""Inspect one new question with the calibrated two-stage retriever."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from routing import Retriever, classify

TITLES = ['离线编辑','版本冲突','同步暂停','恢复删除的笔记','导出备份','导入文件']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('question', nargs='+')
    parser.add_argument('--backend',choices=['ort','ov'],default='ort')
    parser.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    args = parser.parse_args()
    data = json.loads(Path(f'routing-{args.backend}.json').read_text())
    for name, digest in data['hashes'].items():
        path = Path(name) if name in ('retrieval.tsv','capture.json') else args.models/name
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                parser.error(f'Recalibrate with routing.py for {name}')
    model = Retriever(args.models,args.backend,'verify',data['radius'])
    if model.engine.version != data['runs'][0]['version']:
        parser.error('Recalibrate with routing.py for this runtime version')
    for q in args.question:
        tick = perf_counter()
        trace = []
        scores, fallback = model.search(q, trace)
        elapsed = (perf_counter()-tick)*1000
        print(q, f'INT8 {trace[0].max():.4f}', TITLES[trace[0].argmax()])
        if fallback:
            print(f'  FP32 复核 {scores.max():.4f}',TITLES[scores.argmax()])
        winner = classify(scores)
        print('  结果', TITLES[winner] if winner>=0 else '拒绝',f'{elapsed:.2f} ms')


if __name__ == '__main__':
    main()
