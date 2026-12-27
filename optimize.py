"""Opt-in dynamic INT8 trial. Never modify the source model."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from inspect_model import benchmark, inspect, prepare


def fold_weight_reshapes(model):
    """Resolve direct constant Reshape -> MatMul/Gemm weights only."""
    from onnx import numpy_helper, checker
    g=model.graph
    # An initializer also listed as graph input can be overridden by the caller.
    dynamic={x.name for x in g.input}
    constants={t.name:t for t in g.initializer if t.name not in dynamic}
    weights={n.input[1] for n in g.node if n.op_type in ('MatMul','Gemm')
             and n.domain in ('','ai.onnx') and len(n.input)>=2}
    folded=[]
    for node in list(g.node):
        if (node.op_type!='Reshape' or node.domain not in ('','ai.onnx')
                or len(node.input)!=2 or node.output[0] not in weights
                or any(name not in constants for name in node.input)):
            continue
        value,shape=(numpy_helper.to_array(constants[k]) for k in node.input)
        if shape.ndim!=1 or shape.dtype!=np.int64:
            continue
        allow_zero=any(a.name=='allowzero' and a.i for a in node.attribute)
        dims=[int(d) if d or allow_zero else value.shape[i] for i,d in enumerate(shape)]
        result=numpy_helper.from_array(value.reshape(dims),node.output[0])
        g.initializer.append(result)
        folded.append(node.output[0])
        g.node.remove(node)
    if folded:
        checker.check_model(model)
    return folded


def convert(path, dest, *, per_channel=False, reduce_range=False):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    spec=inspect(path)
    ops=spec['operators']
    if any(op in ops for op in ('QuantizeLinear','DynamicQuantizeLinear','MatMulInteger','QLinearMatMul')):
        raise ValueError('检测到已有量化节点，请使用未量化模型')
    if not ('MatMul' in ops or 'Gemm' in ops):
        raise ValueError('此版本仅对含常量权重的 MatMul 或可转换的 Gemm 做动态量化')
    if dest.exists():
        raise FileExistsError('目标已存在，请另选文件名')
    import onnx
    model=onnx.load(path,load_external_data=False)
    folded=fold_weight_reshapes(model)
    quantize_dynamic(model if folded else str(path),str(dest),op_types_to_quantize=['MatMul','Gemm'],
                     weight_type=QuantType.QInt8,per_channel=per_channel,reduce_range=reduce_range,
                     extra_options={'MatMulConstBOnly':True})
    quant=inspect(dest)
    quant["folded_weights"]=folded
    if not quant['operators'].get('MatMulInteger'):
        raise ValueError('没有可量化的常量矩阵乘法，建议保留原模型')
    if spec['inputs']!=quant['inputs'] or spec['outputs']!=quant['outputs']:
        raise ValueError('量化后输入输出接口发生变化')
    return quant


def drift(a,b,tolerance,classification=False):
    if a.shape!=b.shape or a.dtype!=b.dtype or not a.size:
        return dict(ok=False,error='输出形状或类型不同，或张量为空')
    if classification and (a.ndim!=2 or a.shape[1]<2 or a.dtype.kind!='f'):
        return dict(ok=False,error='分类输出必须是二维浮点分数，至少两类')
    if a.dtype.kind!='f':
        diff=int(np.count_nonzero(a!=b))
        return dict(ok=diff==0,different=diff,total=a.size)
    x=a.astype('float64')
    y=b.astype('float64')
    delta=np.abs(x-y)
    ratio=float(np.linalg.norm(delta.ravel())/max(float(np.linalg.norm(x.ravel())),1e-12))
    if not np.isfinite(ratio):
        return dict(ok=False,error='输出误差计算溢出')
    result=dict(ok=ratio<=tolerance,relative_l2=ratio,max_abs=float(delta.max()))
    if classification:
        changes=int(np.count_nonzero(x.argmax(1)!=y.argmax(1)))
        result.update(top_changes=changes,rows=len(x),ok=result['ok'] and changes==0)
    return result


def decision(runs,checks,sample):
    if any('error' in r for group in runs.values() for r in group):
        return dict(status='incomplete')
    summary={key:dict(p95=median(v['p95'] for v in group),peak=max(v['peak'] for v in group))
             for key,group in runs.items()}
    old,new=summary['original'],summary['int8']
    status='candidate'
    if not sample:
        status='need_sample'
    elif not checks or not all(c and all(v['ok'] for v in c.values()) for c in checks):
        status='output_drift'
    elif new['peak']>old['peak']*1.1:
        status='memory'
    elif not all(b['p95']<=.95*a['p95'] for a,b in zip(runs['original'],runs['int8'],strict=True)):
        status='latency'
    return dict(status=status,summary=summary)


def optimize(path,sample=None,shapes=None,tolerance=.02,export=None,classification=None):
    if not 0<=tolerance<=1:
        raise ValueError('允许的相对误差范围为 0 至 100%')
    spec=inspect(path)
    if classification is not None and classification not in spec["outputs"]:
        raise ValueError("未知分类输出名")
    prepare(spec,sample,{} if shapes is None else shapes)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        candidate=root/'candidate.onnx'
        quant=convert(path,candidate)
        trials=[]
        drift_by_engine={'ort':[],'ov':[]}
        for order in [('original','int8'),('int8','original')]:
            trial={}
            for key in order:
                folder=root/key
                folder.mkdir(exist_ok=True)
                trial[key]=benchmark(path if key=='original' else candidate,sample,shapes,output_dir=folder)
            for engine in drift_by_engine:
                checks={}
                if all('error' not in trial[k]['backend'][engine] for k in order):
                    with np.load(root/'original'/(engine+'.npz')) as a,np.load(root/'int8'/(engine+'.npz')) as b:
                        for i,name in enumerate(spec['outputs']):
                            checks[name]=drift(a[f'arr_{i}'],b[f'arr_{i}'],tolerance,name==classification)
                drift_by_engine[engine].append(checks)
            trials.append(trial)
        decisions={}
        for engine,checks in drift_by_engine.items():
            runs={k:[r[k]['backend'][engine] for r in trials] for k in ('original','int8')}
            decisions[engine]=decision(runs,checks,sample is not None)
        if export:
            import shutil
            with candidate.open('rb') as src,export.open('xb') as out:
                shutil.copyfileobj(src,out)
        return dict(original=spec,candidate=quant,tolerance=tolerance,classification=classification,decisions=decisions,
                    drift=drift_by_engine,trials=trials,provided_sample=sample is not None)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('--sample',type=Path)
    parser.add_argument('--shapes',type=json.loads)
    parser.add_argument('--tolerance',type=float,default=.02)
    parser.add_argument('--export',type=Path)
    parser.add_argument('--classification')
    args=parser.parse_args()
    print(json.dumps(optimize(args.model,args.sample,args.shapes,args.tolerance,args.export,args.classification),
                     allow_nan=False,ensure_ascii=False))
