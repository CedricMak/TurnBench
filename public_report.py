"""Generate a standalone HTML report, with optional comparison to another host."""
import argparse
import json
from pathlib import Path

NAMES=['mnist-12','mobilenetv2-12','bge']
HTML="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TurnBench · 公开模型实测</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1060px;padding:24px;font:16px/1.65 system-ui;color:#142f43;background:#f2f6f8}header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header{border-bottom:1px solid #c6d6dd;padding:12px 0}header b{font-size:23px}h1{font-size:clamp(24px,4vw,38px);margin-bottom:5px;line-height:1.3}h2{font-size:19px;margin:0}small,footer{font-size:14px;color:#526675}p{margin:8px 0 14px}section{background:white;padding:21px;border-radius:15px;margin:16px 0}select,input{font:inherit;border:1px solid #bccdd7;padding:7px;border-radius:8px;background:white;max-width:100%}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:10px 6px;border-bottom:1px solid #e4eaef}th{color:#4f6378;font-size:14px}th:first-child,td:first-child{text-align:left}#task{padding:13px;background:#e7f5f1;color:#0d5e52;margin-top:14px;border-radius:9px}.scroll{overflow:auto}#msg{color:#963925}#rows td:last-child{color:#7b4b14}details{margin-top:15px}summary{cursor:pointer}
</style>
<header><b>◩ TurnBench</b><small>公开模型实验　/　CPU · 双后端</small></header>
<h1>同一个模型，量化后在两种后端上表现如何？</h1>
<p>对比原始模型和仅量化常量矩阵乘法的版本。数字按原模型 → 候选模型排列。</p>
<div class=row><select id=model aria-label="模型"><option value=bge>中文 BGE small</option><option value=mnist-12>MNIST 12</option><option value=mobilenetv2-12>MobileNetV2 12</option></select><small id=info></small></div>
<section><h2>整批前向推理</h2><div class=scroll><table><thead><tr><th>记录 / 后端</th><th>P95 ms</th><th>峰值 MiB</th><th>相对 L2</th><th>初筛</th></tr></thead><tbody id=rows></tbody></table></div>
<div id=task></div><p id=desc></p>
<small>两轮交替顺序，每轮每个后端单独启动，预热 3 次，计时 30 次。P95 取两轮中位，峰值取两轮最大值。初筛检查单批输出、峰值内存及两轮延迟，不替代任务评测。</small>
<details><summary>展开每一轮的 P95</summary><div id=raw></div></details></section>
<section><h2>与另一台设备的记录并排查看</h2><p>在另一台机器运行 public_bench.py，选择同一模型的 JSON。文件只在浏览器中读取。</p><input id=file type=file accept=".json"><div id=msg role=status></div></section>
<footer>仓库记录来自 Apple M1 Pro。只比较源模型、候选模型、输入张量和评测设置匹配的文件。运行库版本、后台负载和功耗模式仍可能不同。两轮仅供探索。</footer>
<script>
const all=PAYLOAD,$=id=>document.getElementById(id),names={ort:'ONNX Runtime',ov:'OpenVINO'}
let extra=null
function draw(){
 const k=$('model').value,r=all[k]
 $('info').textContent='整数矩阵乘法 × '+r.candidate.operators.MatMulInteger+'　·　文件缩小 '+(100*(1-r.candidate.bytes/r.original.bytes)).toFixed(1)+'%'
 for(const id of ['rows','task','raw'])$(id).replaceChildren()
 for(const [label,d] of [['本机记录',r],['导入记录',extra]]){
  if(!d)continue
  for(const e of ['ort','ov']){
   const name=label+' · '+names[e],v=d.decisions[e],s=v.summary,tr=$('rows').insertRow()
   const pair=(a,b,n)=>a.toFixed(n)+' → '+b.toFixed(n)
   const error=Math.max(...d.drift[e].flatMap(round=>Object.values(round).map(x=>x.relative_l2||0)))
   const status={latency:'延迟不稳定或收益不足',memory:'内存超限',output_drift:'输出变化超限',candidate:'可进一步验证',incomplete:'测量不完整',need_sample:'缺少样本'}
   for(const val of [name,s?pair(s.original.p95,s.int8.p95,3):'—',s?pair(s.original.peak,s.int8.peak,1):'—',s?(error*100).toFixed(2)+'%':'—',status[v.status]])tr.insertCell().textContent=val
   if(!s)continue
   const line=document.createElement('p')
   line.textContent=name+'　'+d.trials.map(t=>pair(t.original.backend[e].p95,t.int8.backend[e].p95,4)).join('　/　')+' ms · '+d.trials[0].original.backend[e].version
   $('raw').append(line)
   const a=d.accuracy[e],summary=document.createElement('div')
   summary.textContent=name+'　'+(a?'答对 '+a.original+' → '+a.candidate+' / '+a.n+'　改对 '+a.gained.length+'，改错 '+a.lost.length+'，预测变化 '+a.changed.length:'参考张量首选类别 '+d.reference[e].map(x=>x.top).join(' → ')+'，参考值 '+d.reference[e][0].expected)
   $('task').append(summary)
  }
 }
 $('desc').textContent={bge:'计时输入是 24 条中文问题。另用 72 条自拟问题按每批 8 条做检索，包含拒绝决策。张量偏差与任务答对数衡量不同结果。','mnist-12':'用模型包的单个参考张量计时。另对 10,000 张官方测试图逐张分类。矩阵乘法前的常量形状变换已单独验证。','mobilenetv2-12':'仅使用模型包的单个参考张量检查推理。52 个卷积未量化，无法据此估计 ImageNet 准确率。'}[k]
}
$('model').onchange=()=>{extra=null;$('file').value='';$('msg').textContent='';draw()}
$('file').onchange=async()=>{
 const f=$('file').files[0];if(!f)return
 try{
  if(f.size>2e6)throw Error()
  const d=JSON.parse(await f.text()),r=all[$('model').value]
  if(d.original.sha256!==r.original.sha256||d.candidate.sha256!==r.candidate.sha256||JSON.stringify(d.fixture)!==JSON.stringify(r.fixture)||JSON.stringify(d.task_hashes)!==JSON.stringify(r.task_hashes)||d.tolerance!==r.tolerance||d.classification!==r.classification||d.trials.length!==2||!d.trials.every(t=>[t.original,t.int8].every(v=>v.repeats===30&&JSON.stringify(v.actual)===JSON.stringify(r.trials[0].original.actual))))throw Error()
  extra=d;draw();$('msg').textContent='已加载 '+f.name+' · '+d.trials[0].original.system+' '+d.trials[0].original.machine
 }catch{extra=null;draw();$('msg').textContent='文件无法比较，请确认格式、模型、输入及测试设置。'}
}
draw()
</script></html>"""

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('evidence'))
    parser.add_argument('--out',type=Path,default=Path('public.html'))
    args=parser.parse_args()
    data={k:json.loads((args.source/(k+'.json')).read_text()) for k in NAMES}
    args.out.write_text(HTML.replace('PAYLOAD',json.dumps(data).replace('<',r'\u003c')))
