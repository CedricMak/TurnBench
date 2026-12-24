"""Check actual OpenVINO device placement against a CPU reference on one input."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from engines import Engine
from inspect_model import compare_output, inspect, prepare


def matches(request, actual):
    return actual == request or ('.' not in request and actual.startswith(request+'.'))


def verify_device(core, name, path, feed, outputs, reference, repeats):
    record=dict(requested=name)
    found=[d for d in core.available_devices if matches(name,d)]
    if not found:
        return dict(record,status='unavailable')
    if len(found)>1:
        return dict(record,status='ambiguous',choices=found)
    target=found[0]
    record['target']=target
    try:
        record['device']=core.get_property(target,'FULL_DEVICE_NAME')
        graph=core.read_model(str(path))
        graph.reshape({key:list(x.shape) for key,x in feed.items()})
        settings={'PERFORMANCE_HINT':'LATENCY'}
        if matches('CPU',target):
            settings.update(INFERENCE_NUM_THREADS=2,INFERENCE_PRECISION_HINT='f32')
        start=perf_counter()
        model=core.compile_model(graph,target,settings)
        record['compile_ms']=(perf_counter()-start)*1000
        actual=list(model.get_property('EXECUTION_DEVICES'))
        record['execution_devices']=actual
        if not actual or not all(matches(target,d) for d in actual):
            return dict(record,status='unverified_placement')
        for _ in range(3):
            model(feed)
        times=[]
        for _ in range(repeats):
            tick=perf_counter()
            result=model(feed)
            times.append((perf_counter()-tick)*1000)
        if any(a.dtype.kind not in 'biuf' or not np.isfinite(a).all()
               for a in [*reference, *(result[key] for key in outputs)]):
            return dict(record,status='invalid_output')
        checks={key:compare_output(ref,result[key]) for key,ref in zip(outputs,reference,strict=True)}
        status='pass' if all(v['match'] for v in checks.values()) else 'output_difference'
        return dict(record,status=status,checks=checks,ms=times,
                    p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
    except Exception as exc:
        # Device logs can include local file paths. Keep them out of shared reports.
        return dict(record,status='runtime_error',error_type=type(exc).__name__)


def run(path,sample,requested,repeats):
    import openvino as ov
    spec=inspect(path)
    feed=prepare(spec,sample,{})
    ort=Engine(path.parent,'ort')
    reference=ort.compile(str(path)).run(spec['outputs'],feed)
    core=ov.Core()
    devices=core.available_devices
    if not requested:
        requested=list(devices)
        for device in ('CPU','GPU','NPU'):
            if not any(matches(device,d) for d in devices):
                requested.append(device)
    return dict(repeats=repeats,warmup=3,system=platform.system(),arch=platform.machine(),python=platform.python_version(),
                openvino=ov.__version__,onnxruntime=ort.version,model_sha256=spec['sha256'],
                sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),
                shapes={k:list(v.shape) for k,v in feed.items()},available=list(devices),
                results=[verify_device(core,name,path,feed,spec['outputs'],reference,repeats)
                         for name in requested])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path('demo/digits.onnx'))
    p.add_argument('--sample',type=Path,default=Path('demo/digits.npz'))
    p.add_argument('--device',action='append',help='OpenVINO device ID. Repeat to require multiple targets.')
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--out',type=Path,default=Path('local-results/devices.json'))
    args=p.parse_args()
    if not 5<=args.repeats<=200:
        p.error('Choose between 5 and 200 repetitions')
    report=run(args.model,args.sample,args.device,args.repeats)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    for r in report['results']:
        print(r['requested'],r.get('device',''),r['status'],r.get('p95_ms',''))
    required=report['results'] if args.device else [r for r in report['results'] if r['status']!='unavailable']
    raise SystemExit(0 if required and all(r['status']=='pass' for r in required) else 1)
