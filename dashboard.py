import hashlib
import json
import sys
from pathlib import Path
from planner import summarize, evaluate

data=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'comparison.json').read_text())
raw=Path('capture.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!=data['capture']:
    raise ValueError('Use original capture.json')
turns=json.loads(raw)['warm']
runs=data['runs']
if any(r['config'] not in ('ort-fp32','ort-int8','ov-fp32','ov-int8') for r in runs):
    raise ValueError('unknown backend')
rows=summarize(runs)
plans={}
for n in (0,1):
    for b in range(250,651,5):
        result=evaluate(runs,b,n)
        result.pop('training')
        plans[f'{n}-{b}']=result
cases=[]
for i,t in enumerate(turns):
    ds=[next(r for r in runs if r['config']==row['config'])['decisions'][i] for row in rows]
    if len({d.get('accept') for d in ds})>1:
        cases.append([t['question'],[d['score'] for d in ds]])
payload=json.dumps([rows,plans,cases],ensure_ascii=False).replace('<',r'\u003c')
html="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurnBench · 端侧推理选型</title>
<style>
body{background:#f0f4f7;color:#12293d;max-width:980px;margin:auto;padding:24px;font:16px/1.65 system-ui}header,.split{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}header{padding:10px 0;border-bottom:1px solid #cbd7dd}header b{font-size:23px}small,footer{color:#435f71}h1{font-size:clamp(25px,4vw,40px);margin-bottom:8px}section{background:white;border-radius:16px;margin:20px 0;padding:22px;overflow:auto}h2{font-size:19px;margin:0 0 12px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:12px 9px;text-align:right;border-bottom:1px solid #e6edf1}td:first-child,th:first-child{text-align:left}th{color:#4b6777;font-size:14px}input{accent-color:#00877e}input[type=range]{width:100%}#answer{background:#10374a;color:white;padding:18px;border-radius:10px;margin-top:18px}strong{color:#08766a}#answer b{color:#86eee2}p{margin:6px 0}tr.on{background:#e3f8ef}.bar{display:inline-block;height:9px;background:#248b86;border-radius:3px;margin-right:6px}
</style>
<header><b>◩ TurnBench</b><small>CPU　/　ONNX Runtime × OpenVINO</small></header>
<h1>内存有限时，哪种推理配置更合适？</h1>
<p>拖动预算，查看前半轮次的选择在后半轮次能否通过验证。只使用本地记录。</p>
<section><div class=split><label for=b>进程峰值预算　<strong id=value></strong></label><label><input type=checkbox id=t> 允许每轮出现 1 项决策差异</label></div>
<input id=b type=range min=250 max=650 step=5 value=330>
<div class=split><small>250 MiB</small><small>650 MiB</small></div><div id=answer aria-live=polite></div></section>
<section><h2>全部轮次 · 双模型常驻</h2><table><thead><tr><th>配置</th><th>预热后 P95 ms</th><th>加载 ms</th><th>峰值中位 MiB</th><th>最高 MiB</th><th>最多差异</th></tr></thead><tbody id=stats></tbody></table>
<small>延迟和加载取各轮中位数。绿色行是前半轮次选出的配置，后半轮次仅验证。差异对照首轮 ONNX Runtime FP32。</small></section>
<section><h2>检索阈值复盘 · 第一轮</h2><div id=cases></div>
<small>分数达到 0.60 才接受文档。结果只说明行为是否变化，未标注答案对错。</small></section>
<footer>同一批 20 个脚本问题，每轮独立进程。串行执行，无排队，加载含后端导入与模型初始化。预算来自历史峰值，不强制限制系统内存。INT8 只用于检索模型，指代输入模型的量化格式。</footer>
<script>
const [rows,plans,cases]=DATA, $=id=>document.getElementById(id)
const label=s=>s.replace('ort-','ONNX Runtime ').replace('ov-','OpenVINO ').replace('fp32','FP32').replace('int8','INT8')
function update(){
 const b=$('b').value,p=plans[+$('t').checked+'-'+b]
 $('value').textContent=b+' MiB'
 $('answer').innerHTML=p.choice?'<b>'+label(p.choice.config)+'</b>　验证轮中有 '+p.violations+' / '+p.trials+' 轮违反约束，最高 '+p.holdout.peak.toFixed(2)+' MiB，P95 中位数 '+p.holdout.p95.toFixed(2)+' ms':'没有配置同时满足预算与决策要求。可尝试提高预算或放宽差异限制。'
 $('stats').innerHTML=rows.map(r=>'<tr class="'+(p.choice?.config===r.config?'on':'')+'"><td>'+label(r.config)+'</td><td><span class=bar style="width:'+90*r.p95/Math.max(...rows.map(x=>x.p95))+'px"></span>'+r.p95.toFixed(2)+'</td><td>'+r.load.toFixed(1)+'</td><td>'+r.rss.toFixed(2)+'</td><td>'+r.peak.toFixed(2)+'</td><td>'+r.changes+'</td></tr>').join('')
}
for(const [q,vals] of cases){
 const p=document.createElement('p');p.textContent='“'+q+'”';$('cases').append(p)
 vals.forEach((v,i)=>{const row=document.createElement('div');row.className='split';row.textContent=label(rows[i].config);const d=document.createElement('b');d.textContent=v.toFixed(4)+(v>=.6?'　接受':'　拒绝');d.style.color=v>=.6?'#067368':'#ab481c';row.append(d);$('cases').append(row)})
}
$('b').oninput=$('t').onchange=update;update()
</script></html>"""
Path('comparison.html').write_text(html.replace('DATA',payload))
