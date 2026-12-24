"""Online, non-preemptive trace replay. All times are milliseconds."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

POLICIES = ['fifo', 'edf', 'sticky', 'guard', 'drain', 'dual']
MODELS = ('intent', 'int8')
QUESTIONS = ['云盘满了无法上传', '导出备份', '遇到同步冲突怎么办', '离线写作', '手机上如何恢复误删的笔记']


def workload(kind):
    jobs = []
    for i in range(10):
        # Independent background indexing and foreground intent classification.
        for model, fg in [('int8', False), ('intent', True)]:
            at = 0 if kind == 'burst' else 22*i + (10 if fg else 0)
            jobs.append(dict(id=len(jobs), at=at, model=model, fg=fg,
                             due=at+(115 if fg else 550), text=QUESTIONS[i % 5]))
        if kind == 'chain':
            jobs.append(dict(id=len(jobs), at=at, model='int8', fg=True,
                             due=at+115, parent=len(jobs)-1, text=QUESTIONS[i % 5]))
    return jobs


def choose(ready, resident, policy, now, load, cost):
    fifo = lambda j: (j['at'], j['id'])
    edf = lambda j: (j['due'], *fifo(j))
    if policy in ('fifo', 'dual'):
        return min(ready, key=fifo)
    head = min(ready, key=edf)
    if policy == 'edf':
        return head
    hits = [j for j in ready if j['model'] in resident]
    if policy == 'window':
        # Bound the extra wait starting when a different model first becomes ready.
        if hits and head not in hits and now - head['ready_at'] < sum(load.values()):
            return min(hits, key=edf)
        return head
    if policy == 'sticky':
        return min(hits or ready, key=fifo)
    if policy == 'drain':
        # Once a switch already costs the remaining slack, avoid paying for
        # another switch per dependency. Drain ready interactive hits first.
        if hits and head not in hits and now-head['at'] < 250:
            hit = min(hits, key=edf)
            if hit['fg'] or now + load[head['model']] + cost[hit['model']] < head['due']:
                return hit
        return head
    if policy != 'guard':
        raise ValueError(policy)
    if not hits or head in hits:
        return head
    # Reserve a cold load plus the pending run time through the first deadline.
    m = head['model']
    urgent = sum(j['model'] == m and j['due'] == head['due'] for j in ready)
    hit = min(hits, key=edf)
    budget = head['due'] - now - load[m] - urgent * cost[m]
    if now - head['at'] >= 250 or budget <= cost[hit['model']]:
        return head
    return hit


class CPU:
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        import numpy as np
        self.root, self.np, self.ort = root, np, ort
        self.tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=512)
        self.opts = ort.SessionOptions()
        self.opts.intra_op_num_threads = 2
        self.opts.inter_op_num_threads = 1
        self.sessions = {}

    def load(self, name, capacity):
        if len(self.sessions) >= capacity:
            self.sessions.clear()
        self.sessions[name] = self.ort.InferenceSession(str(self.root/(name+'.onnx')),
            self.opts, providers=['CPUExecutionProvider'])

    def infer(self, job):
        session = self.sessions[job['model']]
        if 'feed' in job:
            feed = {k: self.np.asarray(v, dtype=self.np.int64) for k, v in job['feed'].items()}
            return session.run(job['outputs'], feed)[0]
        row = self.tokenizer.encode(job['text'])
        fields = dict(input_ids=row.ids, attention_mask=row.attention_mask, token_type_ids=row.type_ids)
        feed = {x.name:self.np.array([fields[x.name]],dtype=self.np.int64) for x in session.get_inputs()}
        return session.run(None,feed)[0]


def validate(jobs):
    ids = set()
    for j in jobs:
        if j['id'] in ids or j['model'] not in MODELS or j['at'] < 0 or j['due'] < j['at']:
            raise ValueError(j)
        if 'parent' in j and j['parent'] not in ids:
            raise ValueError('Dependencies must precede their children in the trace')
        ids.add(j['id'])


def replay(jobs, policy, backend, load, cost, reference):
    validate(jobs)
    pending, completed, events = [j.copy() for j in jobs], {}, []
    backend.sessions.clear()
    start = time.perf_counter()
    clock = lambda: (time.perf_counter()-start)*1000
    while pending:
        now = clock()
        eligible = [j for j in pending if 'parent' not in j or j['parent'] in completed]
        ready = [j for j in eligible if j['at'] <= now]
        if not ready:
            time.sleep((min(j['at'] for j in eligible)-now)/1000)
            continue
        for task in ready:
            task['ready_at'] = max(task['at'], completed.get(task.get('parent'), 0))
        j = choose(ready, backend.sessions, policy, now, load, cost)
        m = j['model']
        cold = m not in backend.sessions
        begin = clock()
        if cold:
            backend.load(m, 2 if policy == 'dual' else 1)
        loaded = clock()
        output = backend.infer(j)
        end = clock()
        events.append(dict(id=j['id'], start=round(begin,3), loaded=round(loaded,3),
                           end=round(end,3), cold=cold, output=output))
        pending.remove(j)
        completed[j['id']] = end
    for event in events:
        output = event.pop('output')
        if reference is None:
            event['digest'] = output
        else:
            backend.np.testing.assert_allclose(output, reference[event['id']], atol=1e-5, rtol=1e-5)
    by_id = {j['id']:j for j in jobs}
    leaves = set(by_id) - {j['parent'] for j in jobs if 'parent' in j}
    fg = [e['end']-by_id[e['id']]['at'] for e in events if e['id'] in leaves and by_id[e['id']]['fg']]
    return dict(policy=policy, total=events[-1]['end'], loads=sum(e['cold'] for e in events),
                p95=round(float(backend.np.percentile(fg,95)),3),
                missed=sum(e['end']>by_id[e['id']]['due'] for e in events if e['id'] in leaves),
                events=events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--out',type=Path,default=Path('runs.json'))
    parser.add_argument('--trace',type=Path)
    args=parser.parse_args()
    if args.rounds < 1:
        parser.error('rounds must be positive')
    b=CPU(args.models)
    load,cost={},{}
    tick=lambda:time.perf_counter()*1000
    for m in MODELS:
        cold,warm=[],[]
        for _ in range(5):
            t=tick()
            b.load(m,1)
            cold.append(tick()-t)
            for q in QUESTIONS:
                t=tick()
                b.infer(dict(model=m,text=q))
                warm.append(tick()-t)
        load[m],cost[m]=statistics.median(cold),statistics.median(warm)
    report=dict(machine=platform.machine(),system=platform.system(),ort=b.ort.__version__,
                load=load,cost=cost,hashes={f:hashlib.sha256((args.models/f).read_bytes()).hexdigest()
                for f in ['int8.onnx','intent.onnx','tokenizer.json']},scenarios={})
    for kind in (['custom'] if args.trace else ['burst','stream','chain']):
        jobs=json.loads(args.trace.read_text()) if args.trace else workload(kind)
        validate(jobs)
        b.sessions.clear()
        for m in MODELS:
            b.load(m,2)
        reference={j['id']:b.infer(j) for j in jobs}
        runs=[]
        for i in range(args.rounds):
            n=i%len(POLICIES)
            for policy in POLICIES[n:]+POLICIES[:n]:
                runs.append(replay(jobs,policy,b,load,cost,reference))
        report['scenarios'][kind]=dict(jobs=jobs,runs=runs)
        for p in POLICIES:
            print(kind,p,*[round(statistics.median(x[k] for x in runs if x['policy']==p),2)
                          for k in ('total','p95','loads','missed')],flush=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
