"""Compare two CPU runtimes with a user-supplied, self-contained ONNX graph."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
import zipfile

import numpy as np

LIMIT=256*1024**2


def inspect(path):
    import onnx
    from collections import Counter
    if path.stat().st_size>LIMIT:
        raise ValueError('模型超过 256 MiB')
    graph=onnx.load(path,load_external_data=False)
    # Check nested graph constants as well as top-level weights.
    def check(message):
        if isinstance(message,onnx.TensorProto) and (message.external_data or message.data_location==1):
            raise ValueError('请导出单文件 ONNX，暂不支持外置权重')
        for field,value in message.ListFields():
            if field.message_type:
                for item in (value if field.is_repeated else [value]):
                    check(item)
    check(graph)
    onnx.checker.check_model(graph)
    weights={i.name for i in graph.graph.initializer}
    inputs={}
    for var in graph.graph.input:
        if var.name in weights:
            continue
        tensor=var.type.tensor_type
        if not tensor.HasField('shape'):
            raise ValueError('需要已知输入维度数量')
        dtype=onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)
        if dtype.kind not in 'biuf':
            raise ValueError(f'不支持输入类型 {dtype}')
        dims=[d.dim_value if d.HasField('dim_value') else (d.dim_param or None)
              for d in tensor.shape.dim]
        inputs[var.name]=dict(dtype=str(dtype),shape=dims)
    if not inputs:
        raise ValueError('找不到可提供的输入')
    return dict(inputs=inputs,outputs=[o.name for o in graph.graph.output],
                operators=dict(Counter(n.op_type for n in graph.graph.node)),
                opset=[v.version for v in graph.opset_import if v.domain in ('','ai.onnx')],
                bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepare(spec,sample,shapes):
    inputs=spec['inputs']
    if not isinstance(shapes,dict) or set(shapes)-set(inputs):
        raise ValueError('形状需要按输入名填写')
    if sample:
        if sample.stat().st_size>LIMIT:
            raise ValueError('输入文件过大')
        with zipfile.ZipFile(sample) as z:
            if sum(i.file_size for i in z.infolist())>LIMIT:
                raise ValueError('解压后输入超过 256 MiB')
        with np.load(sample,allow_pickle=False) as archive:
            if sorted(archive.files)!=sorted(inputs):
                raise ValueError('NPZ 必须包含且仅包含 '+', '.join(inputs))
            arrays={name:archive[name] for name in inputs}
    else:
        arrays={}
    symbols={}
    total=0
    for name,info in inputs.items():
        expected=info['shape']
        shape=list(arrays[name].shape) if sample else shapes.get(name,expected)
        dtype=np.dtype(info['dtype'])
        if sample and arrays[name].dtype!=dtype:
            raise ValueError(f'{name} 需要 {dtype}，实际为 {arrays[name].dtype}')
        if not isinstance(shape,list) or len(shape)!=len(expected):
            raise ValueError(f'{name} 需要 {len(expected)} 个维度')
        for d,n in zip(expected,shape):
            if type(n)!=int or n<1 or (isinstance(d,int) and n!=d):
                raise ValueError(f'{name} 的形状与 {expected} 不匹配，请指定正整数维度')
            if isinstance(d,str) and symbols.setdefault(d,n)!=n:
                raise ValueError(f'同名动态维度 {d} 必须一致')
        total+=math.prod(shape)*dtype.itemsize
        if total>LIMIT:
            raise ValueError('输入总量超过 256 MiB')
        if not sample:
            arrays[name]=np.full(shape,int('mask' in name.lower()),dtype=dtype)
    return arrays


def worker(path,folder,backend,repeats):
    from engines import Engine
    from experiment import peak
    with np.load(folder/'feed.npz',allow_pickle=False) as z:
        feed=dict(zip(json.loads((folder/'inputs.json').read_text()), z.values(), strict=True))
    start=perf_counter()
    engine=Engine(path.parent,backend)
    compiled=engine.compile(str(path))
    load=(perf_counter()-start)*1000
    if backend=='ort':
        names=[o.name for o in compiled.get_outputs()]
        def run():
            return compiled.run(None,feed)
    else:
        names=json.loads((folder/'names.json').read_text())
        def run():
            outputs=compiled(feed)
            return [outputs[name] for name in names]
    for _ in range(3):
        run()
    timings=[]
    for _ in range(repeats):
        tick=perf_counter()
        out=run()
        timings.append((perf_counter()-tick)*1000)
    high=peak()
    if any(a.dtype.kind not in 'biuf' or not np.isfinite(a).all() for a in out):
        raise ValueError('输出含非有限数或不支持的类型')
    if sum(a.nbytes for a in out)>LIMIT:
        raise ValueError('输出超过 256 MiB')
    np.savez(folder/(backend+'.npz'),*out)
    return dict(version=engine.version,names=names,load=load,peak=high,
                median=float(np.median(timings)),p95=float(np.percentile(timings,95)),ms=timings)


def compare_output(a,b):
    same=a.shape==b.shape and a.dtype==b.dtype
    result=dict(shape=list(a.shape),dtype=str(a.dtype),match=False)
    if not same:
        return dict(result,other_shape=list(b.shape),other_dtype=str(b.dtype))
    if a.dtype.kind=='f':
        delta=np.abs(a.astype(np.float64)-b.astype(np.float64))
        result.update(match=bool(np.allclose(b,a,rtol=1e-4,atol=1e-5)),
                      max_abs=float(delta.max(initial=0)))
    else:
        result.update(match=bool(np.array_equal(a,b)),different=int(np.count_nonzero(a!=b)))
    return result


def benchmark(path,sample=None,shapes=None,repeats=30,*,output_dir=None):
    if type(repeats)!=int or not 5<=repeats<=200:
        raise ValueError('重复次数须为 5 到 200')
    spec=inspect(path)
    feed=prepare(spec,sample,{} if shapes is None else shapes)
    report=dict(model=spec,backend={},checks={},sample=bool(sample),repeats=repeats,
                system=platform.system(),machine=platform.machine(),
                actual={k:list(v.shape) for k,v in feed.items()})
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        np.savez(folder/'feed.npz',*feed.values())
        (folder/'inputs.json').write_text(json.dumps(list(feed)))
        (folder/'names.json').write_text(json.dumps(spec['outputs']))
        for backend in ('ort','ov'):
            cmd=[sys.executable,__file__,str(path),'--worker',backend,'--folder',d,'--repeats',str(repeats)]
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=120,check=True)
                result=json.loads(r.stdout)
                if result['names']!=spec['outputs']:
                    raise ValueError('输出名称或顺序不匹配')
            except subprocess.CalledProcessError as e:
                result=dict(error=e.stderr.strip()[-900:] or f'worker exit {e.returncode}')
            except (subprocess.TimeoutExpired,ValueError) as e:
                result=dict(error=str(e))
            report['backend'][backend]=result
            if output_dir is not None and 'error' not in result:
                import shutil
                shutil.copyfile(folder/(backend+'.npz'),output_dir/(backend+'.npz'))
        if not any('error' in v for v in report['backend'].values()):
            with np.load(folder/'ort.npz') as a,np.load(folder/'ov.npz') as b:
                for i,name in enumerate(spec['outputs']):
                    report['checks'][name]=compare_output(a[f'arr_{i}'],b[f'arr_{i}'])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--sample',type=Path)
    p.add_argument('--shapes',type=json.loads,default={})
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--worker',choices=['ort','ov'])
    p.add_argument('--folder',type=Path)
    args=p.parse_args()
    if args.worker:
        result=worker(args.model,args.folder,args.worker,args.repeats)
    elif args.inspect:
        result=inspect(args.model)
    else:
        result=benchmark(args.model,args.sample,args.shapes,args.repeats)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
