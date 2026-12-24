"""Portable per-question comparison, computed from measured scores."""
from pathlib import Path
import json
from regression import read_profiles,compare

profiles=read_profiles()
checks={a:{b:compare(x,y) for b,y in profiles.items()} for a,x in profiles.items()}
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>TurnBench · 量化回归检查</title>
<style>
*{box-sizing:border-box}body{background:#eef3f6;color:#193347;font:16px/1.6 system-ui;max-width:1060px;margin:auto;padding:24px}
header,.flex{display:flex;gap:14px;justify-content:space-between;align-items:center;flex-wrap:wrap}header{padding-bottom:10px;border-bottom:1px solid #c7d5db}header b{font-size:23px}h1{font-size:clamp(24px,4vw,38px);margin-bottom:6px;line-height:1.3}
section{padding:20px;background:white;border-radius:15px;margin:18px 0}small,footer{color:#506679;font-size:14px}
select{font:inherit;color:inherit;background:white;border:1px solid #bbcdd6;padding:7px;border-radius:7px;max-width:100%}
table{white-space:nowrap;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e5ebee;padding:11px 8px}th{color:#536b7c;font-size:14px}td:first-child,th:first-child{text-align:left}
#status{margin:16px 0 8px;padding:14px;border-radius:8px} .fail{background:#fff1e8;color:#91380a}.pass{background:#dcf8ee;color:#11664d}
article{display:grid;grid-template-columns:2fr 1fr 1fr;gap:12px;align-items:center;border-top:1px solid #e0e7ed;padding:14px 0}article strong{font-size:14px}article span{font-size:14px;display:block;font-variant-numeric:tabular-nums}h2{font-size:19px;margin:0}p{margin:7px 0 15px}#cases{margin-top:12px}.ok{color:#00765f}.err{color:#b14213}
@media(max-width:635px){body{padding:12px}section{padding:14px}article{grid-template-columns:1fr 1fr}article div:first-child{grid-column:1/-1}}
</style>
<header><b>◩ TurnBench</b><small>ONNX Runtime CPU　/　Apple M1 Pro</small></header>
<h1>量化误差变小，检索答对了更多题吗？</h1>
<p>用未参与调参的 64 条问题比较两种配置。48 条有对应章节，16 条应当拒绝。</p>
<section><div class=flex><label>基线　<select id=a></select></label><label>候选　<select id=b></select></label></div>
<div id=status></div><div style="overflow:auto"><table><thead><tr><th>配置</th><th>分数均方误差</th><th>答对</th><th>误接</th><th>误拒</th><th>错章</th><th>合批分歧</th></tr></thead><tbody id=summary></tbody></table></div>
<small>误差参考 FP32 六篇文档的相似度。答对含正确拒绝。合批分歧对比自身单条结果，六次重排共 384 个位置。任一错误类别或合批分歧增加即标记回归。</small></section>
<section><div class=flex><h2>逐题检查</h2><label>显示　<select id=filter><option value=diff>预测改变</option><option value=lost>由对变错</option><option value=gained>由错变对</option><option value=all>全部题目</option></select></label></div>
<div id=cases></div></section>
<footer>阈值均在 24 条校准题上选定。数据为项目自拟中文问题，测试题与校准题属于同一个知识库。这里比较检索章节和拒绝决策，不评估生成答案。</footer>
<script>
const [data,checks]=PAYLOAD,$=s=>document.getElementById(s)
const names={fixed:'固定 INT8',tuned:'调参 INT8',fp32:'FP32'}
const topics=['离线编辑','版本冲突','同步暂停','恢复删除','导出备份','导入文件'],topic=n=>topics[n]||'拒绝'
const kinds={false_accept:'误接',false_reject:'误拒',wrong_topic:'错章',changes:'合批分歧'}
for(const k in data)for(const id of ['a','b'])$(id).add(new Option(names[k.split('-')[0]]+' · '+data[k].threshold.toFixed(2),k))
$('a').value='fixed-default';$('b').value='tuned-default'
function draw(){
 const a=$('a').value,b=$('b').value,z=checks[a][b],mode=$('filter').value
 $('status').className=z.passed?'pass':'fail'
 $('status').textContent=(z.passed?'通过检查':'出现回归 · '+z.regressions.map(k=>kinds[k]+' +'+z.delta[k]).join('，'))+'　由对变错 '+z.lost.length+' 题，逆转为正确 '+z.gained.length+' 题'
 $('summary').innerHTML=[a,b].map((k,i)=>{const x=data[k];return '<tr><td>'+['基线','候选'][i]+'</td><td>'+x.mse.toFixed(7)+'</td>'+['correct','false_accept','false_reject','wrong_topic','changes'].map(s=>'<td>'+x[s]+'</td>').join('')+'</tr>'}).join('')
 const el=$('cases');el.replaceChildren()
 data[a].rows.forEach((r,i)=>{
 const s=data[b].rows[i]
 if(mode==='diff'&&r.prediction===s.prediction||['lost','gained'].includes(mode)&&!z[mode].includes(i))return
 const art=document.createElement('article'),q=document.createElement('div'),label=document.createElement('span')
 q.textContent=(i+1)+'　'+r.question;label.textContent='标签 · '+topic(r.label);q.append(label);art.append(q)
 ;[r,s].forEach((v,j)=>{const cell=document.createElement('div'),score=document.createElement('span')
 cell.className=v.status==='correct'?'ok':'err';cell.textContent=['基线','候选'][j]+' · '+topic(v.prediction);score.textContent='最高分 '+v.score.toFixed(5);cell.append(score);art.append(cell)})
 el.append(art)})
 if(!el.children.length)el.textContent='没有符合筛选条件的题目。'
}
for(const id of ['a','b','filter'])$(id).onchange=draw;draw()
</script></html>"""
Path('recovery.html').write_text(html.replace('PAYLOAD',json.dumps([profiles,checks],ensure_ascii=False).replace('<',r'\u003c')))
