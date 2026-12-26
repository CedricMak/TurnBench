"""Render offline CPU charts from raw observations with the standard library."""
import argparse
from html import escape
import json
import math
from pathlib import Path

from batch_bench import stats


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def timing(row, count):
    ms = row['ms']
    if len(ms) != count or not all(math.isfinite(x) and x > 0 for x in ms):
        raise ValueError('Incomplete or invalid timings')
    result = stats(ms)
    if any(not math.isclose(result[p], row[p]) for p in ('p50', 'p95')):
        raise ValueError('Timing summary mismatch')
    return result


def figure(root):
    c = read(root/'confirmation.json')
    h = read(root/'epyc-experimental.json')
    guard = read(root/'epyc-guarded.json')
    data = c['confirmation']
    n = data['queries']
    if (any(r['paired_rows'] != n or r['failures'] or r['rounds'] != 1
            or r['batch'] != c['batch'] or r['k'] != 10 for r in (h, guard))
            or data['changed'] or len(data['blocks']) != 4 or guard['changed_rows']):
        raise ValueError('Expected four exact blocks and two complete HTTP runs')
    ink, sub, blue, teal, red = '#112b42', '#4b6176', '#4964b0', '#007a70', '#b54b29'
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 386" role="img">',
             '<title>TurnBench · T2 FP32 selection and ordered HTTP drift</title>',
             '<rect width="980" height="386" rx="17" fill="#f5f8fb"/>',
             '<g font-family="system-ui, sans-serif" font-size="14">']

    def label(x, y, s, color=ink, size=14, weight=500, anchor='start'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def bar(x, y, width, height, color):
        lines.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height:.2f}" '
                     f'rx="3" fill="{color}"/>')

    label(28, 34, 'TURNBENCH    /    T2 RETRIEVAL', teal, 15, 750)
    label(950, 34, f"{c['cpu']}   ·   {n} queries   ·   batch {c['batch']}", sub, anchor='end')
    bar(28, 51, 924, 1, '#d2dfe9')
    bar(485, 76, 1, 278, '#d2dfe9')
    label(28, 88, 'FP32 inference + ranking', size=21, weight=700)
    label(28, 115, 'P50 per batch (ms)   /   56 paired batches per block', sub)
    rows = [[timing(b[key], n//c['batch'])['p50'] for key in ('full', 'partial')]
            for b in data['blocks']]
    peak = max(map(max, rows))
    for i, row in enumerate(rows):
        y = 140+i*46
        label(28, y+17, f'B{i+1}', sub)
        for j, v in enumerate(row):
            w = 310*v/peak
            bar(65, y+17*j-5, w, 12, [blue, teal][j])
            label(72+w, y+17*j+6, f'{v:.2f}', size=13)
    for x, name, color in [(28,'Full sort',blue), (158,'Partial selection',teal)]:
        bar(x, 331, 12, 12, color)
        label(x+19, 342, name, color)
    label(28, 366, 'Identical top 10. P95 increased in block 4.', sub, 13)
    label(512, 88, 'HTTP ranking changes', size=21, weight=700)
    label(512, 115, 'Queries with a different ordered prefix vs FP32', sub)
    counts = h['changed_by_prefix']
    for i, v in enumerate(counts):
        x, height = 518+i*43, 176*v/n
        bar(x, 288-height, 26, height, red)
        label(x+13, 280-height, v, red, 12, 650, 'middle')
        label(x+13, 308, str(i+1), sub, 13, anchor='middle')
    bar(512, 288, 437, 1, '#c5d0dd')
    label(512, 342, 'Legacy INT8 replay    /    prefix length 1–10', red)
    label(512, 366, f'Default FP32 route had 0 changes across {n} queries.', sub, 13)
    return '\n'.join(lines+['</g></svg>', ''])


def shapes(data):
    if data['dynamic']['devices'] != ['CPU'] or data['ort']['providers'] != ['CPUExecutionProvider']:
        raise ValueError('Check CPU placement')
    if set(data['batches']) != {'1', '4', '8', '16'} or data['queries'] != 48 or data['length'] != 32:
        raise ValueError('Unexpected shape fixture')
    for size, group in data['batches'].items():
        if group['static']['devices'] != ['CPU']:
            raise ValueError('Check static placement')
        if set(group['results']) != {'ort', 'dynamic', 'static'}:
            raise ValueError('Missing runtime')
        for row in group['results'].values():
            if (any(type(row[k]) is not int or not 0 <= row[k] <= data['queries']
                    for k in ('changed', 'top1_hits')) or not 0 <= row['max_l2'] < math.inf
                    or row['passed'] is not (row['changed'] == 0 and row['max_l2'] <= .02)):
                raise ValueError('Invalid quality summary')
            timing(row, data['queries']//int(size)*len(data['orders']))
    return PAGE.replace('/*DATA*/', json.dumps(data, allow_nan=False).replace('<', r'\u003c'))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurnBench · CPU shapes</title>
<style>
*{box-sizing:border-box}body{max-width:940px;margin:4vh auto;padding:20px;color:#142d44;background:#f4f7fa;font:15px/1.5 system-ui,sans-serif}
header,nav,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font-weight:750;color:#00796e;letter-spacing:1px}h1{font-size:clamp(24px,4vw,36px);line-height:1.2;margin-bottom:8px}
main{background:white;padding:22px;border:1px solid #dce5ef;border-radius:16px;margin:22px 0}
p,footer{color:#506478}button,select{font:inherit;color:inherit;padding:6px 12px;background:white;border:1px solid #acbccc;border-radius:8px;cursor:pointer}
.track{border-radius:4px;background:#eef2f6}.bar{height:17px;border-radius:4px}
section{margin:23px 0}.legend{margin:5px 0;font-variant-numeric:tabular-nums}
svg{width:100%;display:block;margin-top:10px}details{margin-top:12px}summary{cursor:pointer}
pre{max-height:190px;overflow:auto;background:#f4f7fa;padding:10px}footer{overflow-wrap:anywhere;font-size:13px}
@media(max-width:480px){body{padding:12px;margin-top:6px}main{padding:14px}}
</style>
<header>TURNBENCH / CPU <button id="lang">中文</button></header>
<h1 id="title"></h1><div id="host"></div>
<main><nav><label><span id="batch"></span> <select id="size"></select></label>
<select id="metric" aria-label="Percentile"><option>P50</option><option>P95</option></select></nav>
<p id="scope"></p><div id="plot"></div><details><summary id="raw"></summary><pre id="values"></pre></details></main>
<p id="note"></p><footer id="versions"></footer>
<script>
const data=/*DATA*/;
const el=id=>document.getElementById(id), names=['ort','dynamic','static'], colors=['#4964b0','#b7552d','#00796e'];
let cn=false;
const t=(a,b)=>cn?b:a;
for(const size of Object.keys(data.batches)) el('size').add(new Option(size,size));
el('size').value='8';
function draw(){
 document.documentElement.lang=cn?'zh-CN':'en';
 el('lang').textContent=t('中文','English');
 el('title').textContent=t('Does a static shape help?','固定输入形状能否缩短延迟？');
 el('host').textContent=data.cpu+' · BGE-small-zh-v1.5 · FP32';
 const size=el('size').value, group=data.batches[size], r=group.results, metric=el('metric').value.toLowerCase();
 el('batch').textContent=t('Batch','批量');
 el('scope').textContent=t('Forward pass only · ','仅模型前向 · ')+r.ort.ms.length+t(' calls per runtime · ',' 次调用 / 后端 · ')+data.queries+t(' distinct queries',' 条不同查询');
 const peak=Math.max(...names.map(k=>r[k][metric])), cap=Math.max(...names.flatMap(k=>r[k].ms));
 el('plot').replaceChildren();
 names.forEach((key,i)=>{
  const row=r[key], label=['ONNX Runtime',t('OpenVINO dynamic','OpenVINO 动态'),t('OpenVINO static','OpenVINO 静态')][i];
  const box=document.createElement('section'), status=row.passed?t('Pass','通过'):t('Failed','未通过');
  const load=(key==='static'?group.static:data[key]).load_ms;
  const points=row.ms.map((v,j)=>[2+796*j/(row.ms.length-1),68-65*v/cap].join(',')).join(' ');
  box.innerHTML='<div class="legend"><b>'+label+'</b><strong>'+row[metric].toFixed(2)+' ms</strong></div>'+
  '<div class="track"><div class="bar" style="width:'+100*row[metric]/peak+'%;background:'+colors[i]+'"></div></div>'+
  '<svg viewBox="0 0 800 70" role="img" aria-label="'+label+' latency"><polyline stroke="'+colors[i]+'" stroke-width="2" fill="none" points="'+points+'"/></svg>'+
  '<small>'+status+' · '+t('Top-3 changes ','前三名变化 ')+row.changed+' · '+t('Top-1 hits ','首位命中 ')+row.top1_hits+
  ' · Max L2 '+row.max_l2.toExponential(2)+' · '+t('Load ','加载 ')+load.toFixed(1)+' ms</small>';
  el('plot').append(box);
 });
 el('raw').textContent=t('Inspect raw timings (ms)','查看原始计时（毫秒）');
 el('values').textContent=names.join('   ')+'\\n'+r.ort.ms.map((_,i)=>names.map(k=>r[k].ms[i].toFixed(6)).join('   ')).join('\\n');
 el('note').textContent=t('Lines show call order, with a common range of 0–','折线按调用顺序展示，统一纵轴为 0–')+cap.toFixed(2)+
 t(' ms. All paths use the same padded tensors. Six repetitions share the same queries. Quality uses one untimed pass.',' 毫秒。各路径使用相同的补齐张量，六轮复用同一组查询。质量由一次单独运行核对。');
 el('versions').textContent=data.system+' · ORT '+data.onnxruntime+' · OpenVINO '+data.openvino+' · '+data.length+' tokens · 2 threads';
}
el('size').onchange=el('metric').onchange=draw;el('lang').onclick=()=>{cn=!cn;draw()};draw();
</script></html>
"""


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shapes', type=Path, default=Path('evidence/shapes.json'))
    p.add_argument('--out', type=Path, default=Path('cpu-shapes.html'))
    p.add_argument('--figure', type=Path, help='Also render the checked-in T2 results as SVG')
    args = p.parse_args()
    if (args.out.resolve() == args.shapes.resolve() or (args.figure and
            args.figure.resolve() in {args.out.resolve(), args.shapes.resolve()})):
        p.error('Use a different output path')
    page = shapes(read(args.shapes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding='utf-8')
    if args.figure:
        args.figure.write_text(figure(Path('evidence')), encoding='utf-8')
