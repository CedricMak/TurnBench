"""Generate a bilingual-code, Chinese-language retrieval audit."""
import json
import hashlib
from pathlib import Path
from statistics import median

from routing import MODES, dataset


def metrics(run, ref, labels):
    rows=run['rows']
    if not len(rows)==len(ref)==len(labels):
        raise ValueError('incomplete run')
    pred=[r['prediction'] for r in rows]
    return [sum(x!=y for x,y in zip(pred,ref)),
            sum(x==y for x,y in zip(pred,labels)),
            sum(x!=-1 and y==-1 for x,y in zip(pred,labels)),
            sum(r['fallback'] for r in rows),
            median(r['ms'] for r in rows),run['p95'],run['peak']]


def audit(path):
    report=json.loads(path.read_text())
    for name in ('retrieval.tsv','capture.json'):
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=report['hashes'][name]:
            raise ValueError('mismatched data')
    questions, labels=zip(*dataset('test'))
    lines=[f"## {report['backend'].upper()} · 校准半径 {report['radius']:.4f}",'',
           '|模式|与 FP32 不同|标签一致|误接无关题|复核|P50 ms|P95 ms|峰值 MiB|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    examples=[]
    runs=report['runs']
    ref={r['round']:[x['prediction'] for x in r['rows']] for r in runs if r['mode']=='fp32'}
    for mode in MODES:
        group=[r for r in runs if r['mode']==mode]
        values=[metrics(r,ref[r['round']],labels) for r in group]
        lines.append('|'+mode+'|'+'|'.join(f'{median(v):.2f}' if i>3 else f'{median(v):g}'
                                              for i,v in enumerate(zip(*values)))+'|')
    first={r['mode']:r['rows'] for r in runs if r['round']==1}
    for i,q in enumerate(questions):
        preds=[first[m][i]['prediction'] for m in MODES]
        if len(set(preds))>1:
            examples.append(f"- {q}　标签 {labels[i]}，四种模式依次为 "+' / '.join(map(str,preds)))
    return '\n'.join(lines+['','第一轮出现分歧的题目','']+(examples or ['无'])+['',''])


if __name__=='__main__':
    text = '# 量化对检索决策的影响\n\n每列为四轮中位数。标签一致和分歧以全部 72 题为分母，误接以 24 条无关题为分母。复核为额外运行 FP32 的题数。\n\n'
    text += '章节编号依次为 0 离线编辑、1 版本冲突、2 同步暂停、3 恢复删除、4 导出备份、5 导入文件。−1 表示拒绝。\n\n'
    text += ''.join(audit(Path(f'routing-{b}.json')) for b in ('ort','ov'))
    Path('audit.md').write_text(text)
