import json
import sys
from pathlib import Path

data=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'runs.json').read_text())
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>TurnBench · 调度实验室</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui;color:#172b44;background:#f3f5fa;margin:auto;max-width:1060px;padding:24px}header,.flex{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}header{border-bottom:1px solid #d3dcea;padding:12px 0}b{font-size:23px}small,footer{color:#52647e}h1{font-size:clamp(24px,4vw,38px);margin:30px 0 4px}h2{font-size:18px}section{padding:20px;border-radius:16px;background:white;margin:18px 0;border:1px solid #dde4ee;overflow:auto}select,button{background:white;border:1px solid #c7d1e1;padding:8px 12px;color:inherit;border-radius:7px;font:inherit;cursor:pointer}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}td,th{padding:10px;border-bottom:1px solid #edf1f7;font-variant-numeric:tabular-nums}th{font-size:13px;color:#546681}td:first-child,th:first-child{text-align:left}tr.active{background:#eaf3ff}button{padding:4px 10px}.track{position:relative;background:#f1f5fa;height:40px;margin:6px 0 15px;border-radius:6px;overflow:hidden}i{position:absolute;height:100%;background:#374fb9;min-width:1px}i.load{background:#d69632}i.bg{background:#0a9585}#info{min-height:45px;color:#405777}#legend{font-size:14px}summary{cursor:pointer}p{margin:6px 0 12px}
</style>
<header><b>◩ TurnBench</b><small id=system></small></header>
<h1>少加载几次模型，用户就会更快吗？</h1>
<div class=flex><p>选择负载，对比前台响应与全批完成时间。</p><select id=sc></select></div>
<section><div class=flex><h2 id=head></h2><small>各列独立取中位数 · 越低越好</small></div>
<table><thead><tr><th>选择策略</th><th>总耗时 ms</th><th>前台 P95 ms</th><th>加载次数</th><th>超期任务</th></tr></thead><tbody></tbody></table>
<p id=description></p></section>
<section><div class=flex><h2 id=title></h2><select id=round></select></div>
<div id=legend><span style="color:#b77514">■ 初始化与切换</span>　<span style="color:#374fb9">■ 前台推理</span>　<span style="color:#0a9585">■ 后台推理</span>　灰色为空闲或调度间隙</div>
<div id=tracks></div><div id=info>将鼠标移到色条上查看任务耗时。每行按同一轮最长耗时缩放。</div></section>
<footer>全部为本机 ONNX CPU 实测。前五种策略限制一个会话，Dual 允许两个会话同时驻留，均从空缓存开始。前台时限 115 ms，后台 550 ms。延迟包含排队、加载和推理。每轮只有 10 个前台任务，P95 仅供探索。工作负载为合成请求，未对设备施加实际内存上限。</footer>
<script>
const data=PAYLOAD,$=id=>document.getElementById(id)
const names={fifo:'FIFO',edf:'EDF',sticky:'Sticky',guard:'Guard',drain:'Drain',dual:'Dual FIFO'}
const desc={fifo:'按请求到达顺序处理。',edf:'优先处理截止时间最早的任务。',sticky:'先做驻留模型能处理的任务，可能拖延前台。',guard:'根据实测加载成本为紧急任务预留时间，剩余时间复用驻留模型。',drain:'优先完成已驻留的前台任务，最紧急请求等待至少 250 ms 时切回 EDF。',dual:'额外资源对照。两个模型均可保留，仍按先来先服务。'}
const labels={burst:'同时到达',stream:'交错到达',chain:'交错到达 + 前后依赖',custom:'自定义'}
const agent=!!data.scenarios.cold15
let selected=agent?'window':'drain'
if(agent){
 delete names.guard
 delete names.dual
 names.window='Window'
 names.dual='Dual FIFO'
 desc.window='按两个模型加载耗时之和设置复用窗口，从最早截止任务就绪时算起。'
 Object.assign(labels,{cold15:'首次建索引 · 15 ms 间隔',warm15:'已有索引 · 15 ms 间隔',warm60:'已有索引 · 60 ms 间隔'})
 document.querySelector('h1').textContent='切换模型要花多少时间和内存？'
 document.querySelector('.flex p').textContent='TraceFAQ · 20 个脚本请求，回放实际捕获的 ONNX 输入。'
 document.querySelector('thead tr').insertAdjacentHTML('beforeend','<th>峰值 RSS MiB</th>')
 document.querySelector('footer').textContent='Apple 或 Linux 本地 CPU 回放，单执行器。Dual 允许两个会话，其余只允许一个。独立进程峰值包含解释器和运行库。前台时限 115 ms。请求间隔为实验设定，保留调用顺序，省略应用层间隙。P95 仅覆盖排队、加载、张量准备、推理和校验摘要计算。每轮 20 个请求，不代表线上延迟。'
}
$('system').textContent=data.system+' / '+data.machine+' · ONNX Runtime '+data.ort
for(const k of Object.keys(data.scenarios))$('sc').add(new Option(labels[k],k))
$('sc').value=agent?'warm15':data.scenarios.chain?'chain':'custom'
const med=a=>{a.sort((a,b)=>a-b);return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2}
function draw(){
 const s=data.scenarios[$('sc').value],n=s.runs.length/Object.keys(names).length
 $('head').textContent=s.jobs.length+' 次模型调用 × '+n+' 轮'
 if($('round').length!==n){$('round').length=0;for(let i=0;i<n;i++)$('round').add(new Option('第 '+(i+1)+' 轮',i))}
 $('info').textContent='悬停查看调用信息。每行按本轮最长耗时缩放。'
 const fields=['total','p95','loads','missed']
 if(agent)fields.push('peak')
 const table=document.querySelector('tbody');table.innerHTML=''
 const runs={}
 for(const [key,name] of Object.entries(names)){
  const list=s.runs.filter(x=>x.policy===key)
  runs[key]=list[+$('round').value]
  const tr=table.insertRow();if(key===selected)tr.className='active'
  tr.innerHTML='<td><button>'+name+'</button></td>'+fields.map((k,i)=>'<td>'+med(list.map(r=>r[k])).toFixed(i<2||i===4?2:1)+'</td>').join('')
  tr.querySelector('button').onclick=()=>{selected=key;draw()}
 }
 $('description').textContent=names[selected]+' · '+desc[selected]
 $('title').textContent='执行时间线 · '+names[selected]
 const max=Math.max(...Object.values(runs).map(x=>x.total))
 $('tracks').innerHTML=''
 for(const k of new Set([selected,'edf',agent?'sticky':'fifo'])){
  const r=runs[k],row=document.createElement('div')
  row.textContent=names[k]+' · '+r.total.toFixed(1)+' ms'
  const track=document.createElement('div');track.className='track';row.append(track)
  for(const e of r.events){
   const j=s.jobs.find(x=>x.id===e.id)
   for(const [a,b,c] of [[e.start,e.loaded,'load'],[e.loaded,e.end,j.fg?'':'bg']]){
    if(b<=a||c==='load'&&!e.cold)continue
    const el=document.createElement('i');el.className=c;el.style.left=100*a/max+'%';el.style.width=100*(b-a)/max+'%'
    el.onmouseenter=()=>$('info').textContent='#'+e.id+' · '+j.model+(j.feed?' × '+j.feed.input_ids.length:'')+' · '+j.text+' · 排队及依赖等待 '+(e.start-j.at).toFixed(1)+' ms · 加载 '+(e.loaded-e.start).toFixed(1)+' ms · 推理 '+(e.end-e.loaded).toFixed(2)+' ms'
    track.append(el)
   }
  }
  $('tracks').append(row)
 }
}
$('sc').onchange=$('round').onchange=draw;draw()
</script></html>"""
Path(sys.argv[2] if len(sys.argv)>2 else 'report.html').write_text(html.replace("PAYLOAD",json.dumps(data,ensure_ascii=False).replace("<",r"\u003c")),encoding="utf8")

# Render the independent memory control only when explicitly supplied.
if len(sys.argv) > 3:
    from statistics import median
    values = json.loads(Path(sys.argv[3]).read_text())
    section = '<section><h2>控制实验 · 同样的 24 次推理，换一种加载顺序</h2>'
    section += '<p>每种方式在 6 个独立进程中运行。横轴为已完成的调用次数，纵轴为进程历史峰值 RSS（MiB），逐点取中位数。</p>'
    series = [('alternate','单会话交替加载','#374fb9'),('grouped','单会话分组加载','#098273'),('dual','双会话常驻','#ba6513')]
    section += '<svg viewBox="0 0 880 300" style="width:100%;min-width:550px" role="img" aria-label="三种策略峰值内存随调用次数变化">'
    maximum = max(max(row) for rows in values.values() for row in rows)
    scale = 225 / maximum
    for y in range(0,int(maximum)+1,100):
        pos = 255-y*scale
        section += f'<path d="M55 {pos}H710" stroke="#dde4ee"/><text x="10" y="{pos+5}">{y}</text>'
    for i in range(0,25,4):
        section += f'<text x="{50+27*i}" y="282">{i}</text>'
    for k, label, color in series:
        line = list(map(median,zip(*values[k])))
        points = ' '.join(f'{55+27*i},{255-v*scale}' for i,v in enumerate(line))
        section += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
        section += f'<text x="720" y="{255-line[-1]*scale+dict(alternate=4,dual=-5,grouped=13)[k]}" fill="{color}">{label} {line[-1]:.1f}</text>'
    section += '</svg><p>峰值只增不减。曲线能揭示反复加载的成本，无法据此判断是否发生内存泄漏。</p></section>'
    target = Path(sys.argv[2])
    target.write_text(target.read_text().replace('<footer>',section+'<footer>',1))
