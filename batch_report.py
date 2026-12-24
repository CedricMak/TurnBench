import json
from pathlib import Path
from statistics import median

questions=[s.split('\t')[2] for s in Path('retrieval.tsv').read_text().splitlines() if s.startswith('test\t')]
iso=json.loads(Path('isolation.json').read_text())
examples=[i for i,r in enumerate(iso['int8']) if r['single']['prediction']!=r['mixed']['prediction']]
data={}
for f in ('batch.json','batch-fp32.json'):
    obj=json.loads(Path(f).read_text())
    for interval in (0,3):
        runs=[r for r in obj['runs'] if r['interval']==interval]
        ref={r['round']:[x['prediction'] for x in r['rows']] for r in runs if r['policy']=='single'}
        entries=[]
        for name in ('single','ready','wait','check'):
            group=[r for r in runs if r['policy']==name]
            diffs=[sum(x['prediction']!=y for x,y in zip(r['rows'],ref[r['round']],strict=True)) for r in group]
            entries.append([median(r[k] for r in group) for k in ('p95','qps','peak')]+
                           [sum(diffs),sum(sum(x['checked'] for x in r['rows']) for r in group)])
        data[obj['precision']+str(interval)]=entries

html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurnBench · 批处理对照实验</title>
<style>
body{background:#f4f6fa;color:#172c43;max-width:960px;padding:22px;margin:auto;font:16px/1.65 system-ui}header,.row{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}header{padding-bottom:12px;border-bottom:1px solid #ccd8e5}header b{font-size:23px}h1{font-size:clamp(26px,4vw,39px);line-height:1.3}h2{font-size:19px;margin:0}section{background:white;border-radius:16px;padding:20px;margin:18px 0;overflow:auto}select{padding:7px;border-radius:8px;background:white;border:1px solid #bccbda;color:inherit;font:inherit;max-width:100%}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;margin:12px 0}td,th{padding:10px 7px;border-bottom:1px solid #e4eaf2}th,small,footer{font-size:14px;color:#49627a}td:first-child,th:first-child{text-align:left}.warn{color:#b14725;font-weight:650}.ok{color:#05776b}#steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin-top:16px}article{border-radius:10px;padding:14px;background:#f0f5f8}article b{display:block;font-size:18px}article span{font-variant-numeric:tabular-nums}p{margin:8px 0}
</style>
<header><b>◩ TurnBench</b><small>Apple M1 Pro　/　ONNX Runtime CPU</small></header>
<h1>同一个问题，和谁一起推理会影响答案吗？</h1>
<div class=row><label>检索模型　<select id=prec><option value=int8>INT8</option><option value=fp32>FP32</option></select></label><label>提交方式　<select id=rate><option value=0>72 条集中提交</option><option value=3>每 3 ms 一条</option></select></label></div>
<section><h2>每种策略独立运行四轮</h2>
<table><thead><tr><th>策略</th><th>P95 ms</th><th>每秒请求</th><th>峰值 MiB</th><th>决策变化</th><th>复核次数</th></tr></thead><tbody id=stats></tbody></table>
<small>前三项为四轮中位数，后两项为 288 次请求合计。对照为同精度逐条运行。P95 包括排队时间。复核会用同一模型单独重算。</small></section>
<section><h2>独立对照实验 · 改变同批输入</h2><p>选一条发生过变化的问题，切换上方模型精度比较结果。这里固定每批 8 条，不受提交方式影响。</p><select id=example></select>
<div id=steps></div><p id=analysis></p>
<small>分数为排名第一的文档相似度，低于 0.60 则拒绝。前两步改变补齐长度，第二到第三步改变批大小，最后一步只替换同批其余七行。</small></section>
<footer>合成中文问题，6 篇文档，单个推理工作线程。这里比较检索行为的一致性，文档相关性需要另外评估。实测结果仅适用于此环境与输入。</footer>
<script>
const [data,iso,examples,questions]=PAYLOAD
const $=id=>document.getElementById(id)
for(const i of examples)$('example').add(new Option(questions[i],i))
function draw(){
 const prec=$('prec').value
 $('stats').innerHTML=data[prec+$('rate').value].map(([p,q,m,d,c],i)=>'<tr><td>'+['逐条','就绪即合批','最多等 2 ms','合批后选择性复核'][i]+'</td><td>'+p.toFixed(2)+'</td><td>'+q.toFixed(1)+'</td><td>'+m.toFixed(1)+'</td><td class="'+(d?'warn':'ok')+'">'+d+'</td><td>'+c+'</td></tr>').join('')
 const r=iso[prec][+$('example').value]
 $('steps').innerHTML=['single','padded','copies','mixed'].map((k,i)=>{
 const s=r[k],label=['离线编辑','版本冲突','同步暂停','恢复删除','导出备份','导入文件'][s.prediction]||'拒绝'
 return '<article><small>'+['01　原长单条','02　补齐单条','03　同题八份','04　混合八题'][i]+'</small><b class="'+(s.prediction===r.single.prediction?'ok':'warn')+'">'+label+'</b><span>'+s.score.toFixed(5)+'</span></article>'}).join('')
 $('analysis').textContent=r.copies.prediction!==r.mixed.prediction?'保持目标行和张量形状相同，替换其余七行后，检索决策发生变化。':r.single.prediction!==r.padded.prediction?'仅补齐长度就改变了检索决策。':'该问题在四种输入下的检索决策一致。'
}
$('prec').onchange=$('rate').onchange=$('example').onchange=draw;draw()
</script></html>"""
Path('batch.html').write_text(html.replace('PAYLOAD',json.dumps([data,iso,examples,questions],ensure_ascii=False).replace('<',r'\u003c')))
