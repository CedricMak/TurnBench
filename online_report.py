"""Rebuild the self-contained HTTP report and chart from measured results."""
import argparse
import html
import json
from pathlib import Path
from statistics import median

from batch_bench import stats
from t2_prepare import digest

LEVELS = (1, 8, 32, 64)
STUDIES = ('steady', 'scale', 'packed', 'tuned', 'live')
LABELS = {'ort': 'ORT', 'passive8': 'Packed · 8T', 'passive6': 'Packed · 6T',
          'passive4': 'Packed · 4T', 'tail': 'CLS', 'packed': 'Packed',
          'passive': 'Packed · passive', 'threads': 'ORT · tuned', 'both': 'CLS · tuned',
          'ov': 'OpenVINO', 'cls': 'OV · CLS', 'length': 'OV · length'}


def summarize(d):
    keys = list(dict.fromkeys(w['key'] for w in d['workers']))
    expected = 2 if d.get('persistent') else 4
    n = 512 if d.get('persistent') else 128
    if (len(keys) != expected or keys[0] != 'ort' or d['queries'] != 512 or not d['passed']
            or d['transport'] != 'IPv4 TCP_NODELAY asyncio'):
        raise ValueError('Expected a complete passing HTTP study')
    results = []
    for key in keys:
        ws = [w for w in d['workers'] if w['key'] == key]
        if ([w['block'] for w in ws] != list(range(4))
                or any(sorted(r['concurrency'] for r in w['runs']) != list(LEVELS) for w in ws)):
            raise ValueError('Incomplete rotation')
        load = []
        for level in LEVELS:
            runs = [r for w in ws for r in w['runs'] if r['concurrency'] == level]
            for r in runs:
                if (not r['passed'] or r['n'] != n or len(r['ms']) != n or r['failures']
                        or any(r['changed_by_prefix']) or any(r['changed_by_rank'])
                        or abs(r['seconds']*r['qps']-n) > 1e-6):
                    raise ValueError('Incomplete or inconsistent measurements')
            m = [r['metrics'] for r in runs]
            load.append(dict(qps=median(r['qps'] for r in runs), p50=median(r['p50'] for r in runs),
                             p95=median(r['p95'] for r in runs),
                             cpu=median(r['cpu_seconds']/r['seconds'] for r in runs),
                             batch=median(n/v['batches'] for v in m),
                             wait=median(1000*v['wait_s']/n for v in m),
                             padding=100*(1-sum(v['tokens'] for v in m)/sum(v['slots'] for v in m)),
                             bytes=sum(v['bytes'] for v in m)/(4*n*1024),
                             blocks=[[r['qps'], r['p95']] for r in runs]))
        runtime = ws[0]['health']['runtime']
        results.append(dict(name=LABELS[key], threads=runtime.get('threads', 2),
                            start=median(w['ready_ms'] for w in ws),
                            rss=median(max(r['sampled_peak_rss'] for r in w['runs']) for w in ws)/2**20,
                            rows=load))
    return dict(data=results, n=n, requests=4*len(LEVELS)*expected*n)


def read(root):
    def load(name):
        return json.loads((root/f'epyc-{name}.json').read_text())
    report = {}
    common = None
    for name in STUDIES:
        d = load(name)
        current = [d['cpu'], d['inputs']['fresh-validation.json'], d['inputs']['index.npy']]
        if common and current != common:
            raise ValueError('Mixed hardware or inputs')
        common = current
        report[name] = summarize(d)
    audit = load('remainder')
    if (not audit['passed'] or audit['scale_sha256'] != digest(root/'epyc-scale.json')
            or audit['cpu'] != common[0] or audit['selection']['key'] != 'passive8'):
        raise ValueError('Unexpected remainder audit or frozen configuration')
    offline = []
    data = load('packed')['packing']['holdout']
    for graph in ['ort', 'ort-cls', 'ort-packed', 'ort-passive']:
        rows = [r for r in data['records'] if r['graph'] == graph]
        if len(rows) != 4 or any(r['n'] != 896 or not r['passed'] for r in rows):
            raise ValueError('Incomplete offline audit')
        offline.append([median(stats(r['ms'])[k] for r in rows) for k in ('p50', 'p95')])
    return dict(studies=report, cpu=common[0], queries=512, new=audit['n'], offline=offline,
                requests=sum(r['requests'] for r in report.values()))


def svg(report):
    ref, trial = report['studies']['steady']['data']
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="388" viewBox="0 0 1050 388">',
           '<rect width="1050" height="388" rx="18" fill="#f4f7f6"/>',
           '<g font-family="Arial, sans-serif" fill="#132e39">']

    def label(x, y, value, size=15, weight=400, color='#132e39', anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{html.escape(value)}</text>')

    label(30, 41, 'CPU retrieval under sustained HTTP load', 25, 700)
    label(30, 68, f'{report["cpu"]}   /   512 queries × 4 blocks   /   ordered top-10 changes  0', 15)
    for i, (name, color) in enumerate([('ORT · 2 threads','#677d90'), ('Packed · 8 passive threads','#007c65')]):
        x = 627+i*156
        out.append(f'<rect x="{x}" y="27" width="12" height="12" fill="{color}" rx="3"/>')
        label(x+18, 38, name, 15)
    label(30, 110, 'Clients', 16, 700)
    for col, (key, title) in enumerate([('qps','Queries / second   ↑'), ('p95','P95 latency, ms   ↓')]):
        x = 138+col*451
        label(x, 110, title, 16, 700)
        maximum = max(r[key] for s in (ref, trial) for r in s['rows'])
        for i, c in enumerate(LEVELS):
            y = 130+i*55
            if not col:
                label(32,y+23,str(c),18,700)
            for j, (config,color) in enumerate([(ref, '#677d90'), (trial,'#007c65')]):
                v = config['rows'][i][key]
                w = 304*v/maximum
                out.append(f'<rect x="{x}" y="{y+j*19}" width="{w:.2f}" height="13" rx="3" fill="{color}"/>')
                label(x+w+8,y+12+j*19,f'{v:.1f}',14,600,color)
    label(30,368,'Medians of four blocks. One warmed connection per sender. See the shared-pool results for the 32-client tail regression.',15)
    return ''.join(out)+'</g></svg>\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('evidence'))
    p.add_argument('--out', type=Path, default=Path('cpu-online.html'))
    p.add_argument('--svg', type=Path, default=Path('demo/online.svg'))
    args = p.parse_args()
    if args.out.suffix != '.html' or args.svg.suffix != '.svg':
        p.error('Expected HTML and SVG output paths')
    data = read(args.root)
    template = Path('demo/online-template.html').read_text(encoding='utf8')
    serial = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    args.out.write_text(template.replace('__RESULTS__', serial.replace('<', r'\u003c')), encoding='utf8')
    args.svg.write_text(svg(data), encoding='utf8')
