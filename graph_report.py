"""Build an offline viewer from the uninstrumented runs and intermediate probes."""
import json
from pathlib import Path
from statistics import median

data=json.loads(Path('graph.json').read_text())
probe=json.loads(Path('probe.json').read_text())
test=[line.split('\t') for line in Path('retrieval.tsv').read_text().splitlines() if line.startswith('test\t')]
labels=[int(row[1]) for row in test]
ref=next(r for r in data['runs'] if r['variant']=='int8')
rows=[]
for name,meta in data['models'].items():
    runs=[r for r in data['runs'] if r['variant']==name]
    first=runs[0]
    if any([t['predictions'] for t in run['trials']] != [t['predictions'] for t in first['trials']]
           or run['single']!=first['single'] for run in runs):
        raise ValueError('Predictions vary across repeats. Inspect raw records before aggregating.')
    rows.append(dict(name=name, size=meta['bytes']/2**20, peak=median(r['peak'] for r in runs),
                     ms=median(median(v for t in r['trials'] for v in t['ms']) for r in runs),
                     single=sum(x==y for x,y in zip(labels,first['single'])),
                     drift=sum(x!=y for x,y in zip(ref['single'],first['single'])),
                     changes=[t['changed'] for t in first['trials']],
                     correct=sum(t['correct'] for t in first['trials'])))
payload=json.dumps([rows,probe['traces'],[t[2] for t in test]],ensure_ascii=False).replace('<',r'\u003c')
html="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TurnBench · 量化算子实验</title>
<style>
*{box-sizing:border-box}body{max-width:1080px;margin:auto;background:#f3f6f9;color:#162f44;font:16px/1.65 system-ui;padding:22px}
header,.flex{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header{padding-bottom:14px;border-bottom:1px solid #cbd7e3}header b{font-size:22px}
small,footer{color:#465e75;font-size:14px}h1{font-size:clamp(26px,4vw,38px);line-height:1.3;margin-bottom:8px}h2{font-size:19px;margin:0}p{margin:8px 0 14px}
section{background:white;padding:20px;border-radius:15px;margin:18px 0}select{max-width:100%;padding:7px;border:1px solid #a7bacb;border-radius:7px;background:white;color:inherit;font:inherit}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;margin:12px 0}td,th{padding:9px;border-bottom:1px solid #e0e8ee}th{font-size:14px;color:#52667a}td:first-child,th:first-child{text-align:left}tr.pick{background:#def6ef}tr.base{background:#fff2df}
#nodes{display:grid;grid-template-columns:repeat(16,1fr);gap:4px;margin:15px 0}button{padding:10px 0;background:#eaf0f6;border:1px solid transparent;border-radius:5px;color:#23415c;cursor:pointer;font-size:15px}button.changed{background:#ffddbc}button.active{border:2px solid #102e46}
code{overflow-wrap:anywhere;color:#095f56}#detail{font-variant-numeric:tabular-nums;background:#f1f6fa;padding:14px;border-radius:9px;margin-top:10px}
@media(max-width:680px){#nodes{grid-template-columns:repeat(8,1fr)}body{padding:12px}section{padding:14px}}
</style>
<header><b>◩ TurnBench</b><small>ONNX Runtime CPU · Apple M1 Pro</small></header>
<h1>固定量化参数，能让合批结果更稳定吗？</h1>
<p>同一组 72 条问题，按原顺序和五种随机顺序分组，每批 8 条。观察合批结果是否与同一模型逐条运行一致。</p>
<section><div class=flex><h2>八种计算图的对照结果</h2><select id=order aria-label="分组顺序"><option value="-1">汇总六种顺序</option></select></div>
<div style="overflow:auto"><table><thead><tr><th>配置</th><th>合批分歧</th><th>单条答对</th><th>单条改变</th><th>每批 ms</th><th>峰值 MiB</th><th>文件 MiB</th></tr></thead><tbody id=table></tbody></table></div>
<small>“单条改变”对比原始动态 INT8 的 72 条单独预测。耗时与峰值是全部顺序的四轮中位统计，不随筛选变化。每轮预测一致，重复运行不增加样本数。层编号从 0 开始。</small>
<p id=cost></p></section>
<section><h2>动态 INT8 · 找到第一处量化差异</h2>
<p>保持目标行和形状不变，把同题八份换成混合八题。选一个问题，再点节点查看其输入与量化参数。</p>
<select id=q aria-label="案例"></select><div id=nodes></div><small>橙色表示目标行的量化编码出现变化。编号为计算图节点遍历顺序。</small>
<div id=detail></div><p id=hint></p></section>
<footer>插入探针可能改变算子融合。上表使用未插桩模型。分数阈值为 0.60，标签由项目自拟。结果限于当前模型、语料和设备。</footer>
<script>
const [rows,traces,qs]=PAYLOAD,$=id=>document.getElementById(id)
const names={int8:'动态 INT8',fixed:'固定参数 INT8',embedding_only:'仅嵌入表量化',fp32:'FP32'}
for(let i=0;i<6;i++)$('order').add(new Option(i?'随机种子 '+(i-1):'原始顺序',i))
function draw(){
 const k=+$('order').value
 $('table').innerHTML=rows.map(r=>{
 const c=k<0?r.changes.reduce((a,b)=>a+b,0):r.changes[k]
 const name=names[r.name]||'第 '+r.name.slice(-1)+' 层保留浮点'
 return '<tr class="'+(r.name==='fixed'?'pick':r.name==='int8'?'base':'')+'"><td>'+name+'</td><td>'+c+' / '+(k<0?432:72)+'</td><td>'+r.single+' / 72</td><td>'+r.drift+'</td><td>'+r.ms.toFixed(2)+'</td><td>'+r.peak.toFixed(1)+'</td><td>'+r.size.toFixed(2)+'</td></tr>'
 }).join('')
 const a=rows.find(x=>x.name==='int8'),b=rows.find(x=>x.name==='fixed')
 $('cost').textContent='全部顺序下，动态 INT8 合批答对 '+a.correct+' / 432，固定参数后答对 '+b.correct+' / 432。稳定性和标签一致率需要分开看。'
}
for(const k of Object.keys(traces))$('q').add(new Option(qs[k],k))
function inspect(index){
 const rows=traces[$('q').value],r=rows[index]
 $('nodes').replaceChildren()
 rows.forEach((v,i)=>{const b=document.createElement('button');b.textContent=i+1;b.className=(v.changed_codes?'changed ':'')+(index===i?'active':'');b.onclick=()=>inspect(i);$('nodes').append(b)})
 const code=document.createElement('code');code.textContent=r.node
 $('detail').replaceChildren(code)
 for(const line of ['输入最大绝对差　'+r.input_delta.toFixed(7),'比例　'+r.scales.map(x=>x.toFixed(7)).join(' → ')+'　　零点　'+r.zero.join(' → '),'编码变化　'+r.changed_codes+' / '+r.codes+'　　反量化后平均绝对差　'+r.restored_mae.toFixed(7)]){
 const d=document.createElement('div');d.textContent=line;$('detail').append(d)}
 $('hint').textContent=$('q').value==='34'?'此题更换同批内容后有中间值变化，但上一轮的最终决策变化发生在补齐长度时。':'该题在同批内容变化后最终检索决策也改变了。'
}
function first(){inspect(Math.max(0,traces[$('q').value].findIndex(x=>x.changed_codes)))}
$('order').onchange=draw;$('q').onchange=first;draw();first()
</script></html>"""
Path('graph.html').write_text(html.replace('PAYLOAD',payload))
