"""Render compatible device_check results as a standalone HTML file."""
import argparse
from html import escape
import json
import math
from pathlib import Path

import numpy as np

from device_check import matches


def timings(row, count):
    target = row['target']
    actual = row['execution_devices']
    if (not matches(row['requested'], target) or not actual
            or not all(matches(target, name) for name in actual)):
        raise ValueError('设备与实际执行位置不符')
    if not row['checks'] or not all(c['match'] is True for c in row['checks'].values()):
        raise ValueError('输出检查未通过')
    values = row['ms']
    if len(values) != count or not all(type(x) in (int, float) and math.isfinite(x)
                                       and x > 0 for x in values):
        raise ValueError('计时样本缺失或无效')
    return np.percentile(values, [50, 95])


def render(reports):
    first = reports[0]
    keys = ('model_sha256', 'sample_sha256', 'shapes', 'warmup', 'repeats')
    baseline = None
    rows = []
    for index, report in enumerate(reports, 1):
        for key in keys:
            if report[key] != first[key]:
                raise ValueError(f'第 {index} 份报告的 {key} 不一致')
        for r in report['results']:
            passed = r['status'] == 'pass'
            median = tail = ratio = '—'
            if passed:
                p50, p95 = timings(r, report['repeats'])
                if baseline is None:
                    baseline = p95
                median, tail = f'{p50:.5f}', f'{p95:.5f}'
                ratio = f'{baseline / p95:.2f}×'
            cells = (index, report['system'] + ' / ' + report['arch'],
                     r.get('target', r['requested']), r.get('device', '—'),
                     r['status'], median, tail, ratio)
            rows.append('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in cells) + '</tr>')
    versions = ''.join(f"<li>#{i} · OpenVINO {escape(r['openvino'])} · ONNX Runtime "
                       f"{escape(r['onnxruntime'])} · Python {escape(r['python'])}</li>"
                       for i, r in enumerate(reports, 1))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurnBench · 设备对比</title><style>
body{{background:#f3f6fa;color:#162e44;font:16px/1.6 system-ui;margin:6% auto;width:92%;max-width:1150px}}
b{{color:#006c63;letter-spacing:.12em}}section{{overflow:auto;border-radius:12px}}
table{{border-collapse:collapse;width:100%;background:white;white-space:nowrap}}
td,th{{padding:14px;text-align:left;border-bottom:1px solid #dae4eb;font-variant-numeric:tabular-nums}}
th{{color:white;background:#17354d}}td:last-child{{color:#006c63;font-weight:700}}
details{{overflow-wrap:anywhere}}p,li{{color:#42586b}}</style>
<b>TURNBENCH / OPENVINO</b><h1>设备推理对比</h1>
<p>每组预热 {int(first['warmup'])} 次，计时 {int(first['repeats'])} 次。延迟单位为毫秒，每次处理一整批输入。</p>
<section><table><thead><tr><th>记录</th><th>系统</th><th>目标</th><th>硬件</th><th>状态</th>
<th>P50</th><th>P95</th><th>P95 加速比</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
<p>首条通过记录的 P95 除以当前 P95。大于 1 表示本次测量更快。未通过的设备不计算加速比。
跨机器差异也可能来自运行库版本、精度设置或系统负载。</p>
<h2>运行环境</h2><ul>{versions}</ul><details><summary>模型与输入</summary>
<p>模型 SHA-256　{escape(first['model_sha256'])}</p><p>输入 SHA-256　{escape(first['sample_sha256'])}</p>
<code>{escape(json.dumps(first['shapes'], ensure_ascii=False))}</code></details></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reports', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, default=Path('local-results/devices.html'))
    args = parser.parse_args()
    try:
        if args.out.resolve() in {p.resolve() for p in args.reports}:
            parser.error('输出文件不能覆盖输入报告')
        html = render([json.loads(p.read_text(encoding='utf-8')) for p in args.reports])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html, encoding='utf-8')
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError) as exc:
        parser.error(str(exc))
