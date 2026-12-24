"""Render a cpu_search JSON as a self-contained, offline HTML report."""
import argparse
from html import escape
import json
from pathlib import Path


def render(data):
    def text(value):
        return escape(str(value))

    def table(rows):
        return ('<div class="scroll"><table><thead><tr><th>量化方案 / 展开节点</th>'
                '<th>节点</th><th>P50 (ms)</th><th>P95 (ms)</th><th>P95 变化</th>'
                '<th>相对 L2</th><th>前沿</th></tr></thead><tbody>'
                + ''.join(rows) + '</tbody></table></div>')

    def section(backend, title):
        r = data['backends'][backend]
        base = r['original']
        selected = r.get('recommendation', r['selected'])
        records = {'original': base, **r['candidates']}
        accepted, failed = [], []
        for key in sorted(records, key=lambda k: records[k]['p95']):
            row = records[key]
            nodes = data['choices'].get(key, [])
            label = '原模型' if key == 'original' else text(key)
            if nodes:
                label = ('<details><summary>' + label + '</summary><code>' +
                         '<br>'.join(map(text, nodes)) + '</code></details>')
            diff = row['p95']/base['p95'] - 1
            err = max((c.get('relative_l2', 0) for c in row['checks'].values()), default=0)
            mark = '◆' if key in r.get('pareto', []) else ''
            cls = 'selected' if key == selected else ''
            target = accepted if row['ok'] else failed
            target.append(f'<tr class="{cls}"><td>{label}</td><td>{len(nodes)}</td>'
                          f'<td>{row["p50"]:.3f}</td><td>{row["p95"]:.3f}</td>'
                          f'<td>{diff:+.1%}</td><td>{err:.2%}</td><td>{mark}</td></tr>')
        reason = {'no_screening_pass': '没有候选同时满足误差和延迟要求。',
                  'validation_failed': '入围方案未通过两轮复测。',
                  'both_validation_rounds_passed': '初选两轮复测均通过。'}[r['reason']]
        choice = '保留原模型' if selected == 'original' else text(selected)
        trials = ''
        for i, t in enumerate(r.get('trials', []), 1):
            status = '通过' if t['passed'] else '未通过'
            trials += (f'<p>初选复测 {i} · {text(r["finalist"])} · P95 从 '
                       f'{t["original"]["p95"]:.3f} 到 {t["candidate"]["p95"]:.3f} ms · {status}</p>')
        for item in r.get('audits', []):
            status = '通过' if item['approved'] else '未通过'
            trials += f'<h3>扩展验证 · {text(item["plan"])} · {status}</h3>'
            for t in item['trials']:
                verdict = '通过' if t['passed'] else '未通过'
                trials += (f'<p>备选 P95 从 {t["original"]["p95"]:.3f} 到 '
                           f'{t["candidate"]["p95"]:.3f} ms · {verdict}</p>')
            for size, row in item['batches'].items():
                score = row['retrieval']
                trials += (f'<div>批量 {text(size)} · {int(score["n"])} 题答对 '
                           f'{int(score["original"])} → {int(score["candidate"])}，'
                           f'改错 {len(score["lost"])} 题，误差超标 {int(row["violations"])} 批</div>')
        rejected = (f'<details><summary>未通过输出检查的 {len(failed)} 个方案</summary>'
                    + table(failed) + '</details>') if failed else ''
        return (f'<section id="{backend}"><b>{title}</b><h2>{choice}</h2><p>{reason}</p>'
                + trials + f'<h3>通过输出检查的候选 {len(accepted)-1} / {len(records)-1}</h3>'
                + table(accepted) + rejected + '</section>')

    mode = '逐通道' if data.get('per_channel') else '逐张量'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TurnBench | INT8 方案筛选</title><style>
body{{margin:4% auto;width:92%;max-width:1060px;background:#f3f6f8;color:#19304a;font:16px/1.6 system-ui}}
a,b,summary{{color:#086958}}a{{margin-right:24px}}h1,h2{{line-height:1.25}}h2{{margin:10px 0}}
section{{margin:24px 0;background:white;padding:3%;border-radius:14px}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:10px 14px;text-align:right;border-bottom:1px solid #e3ebed}}
th{{color:white;background:#203951}}td:first-child,th:first-child{{text-align:left}}
.selected{{background:#def4ec}}summary{{cursor:pointer}}section>details{{margin-top:20px}}
code{{font-size:12px}}footer{{overflow-wrap:anywhere}}p,footer{{color:#4d6274}}</style>
<b>TURNBENCH / CPU</b><h1>INT8 {mode}量化方案筛选</h1>
<nav><a href="#ort">ONNX Runtime ↓</a><a href="#ov">OpenVINO ↓</a></nav>
<p>每个方案预热 3 次，计时 {int(data['repeats'])} 次。P95 变化相对同后端原模型，负值表示更快。
输出相对 L2 取各浮点输出中的最大值，上限 {data['tolerance']:.2%}。整数输出和指定分类结果须一致。</p>
<p>筛选要求 P50 降低且 P95 至少降低 5%。每个后端仅复测入围者中 P95 最低的一项。
◆ 表示没有其他输出合格的方案能同时在误差、P50、P95 三项上都不差且至少一项更好。浅绿行为最终选择。</p>
{section('ort', 'ONNX Runtime')}{section('ov', 'OpenVINO')}
<footer>系统 {text(data['system'])} · 模型 SHA-256 {text(data['model'])}</footer></html>"""


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    if args.source.resolve() == args.out.resolve():
        p.error('Do not overwrite source JSON')
    args.out.write_text(render(json.loads(args.source.read_text())), encoding='utf-8')
