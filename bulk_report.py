"""Render a CPU comparison SVG from bulk_bench JSON. No inference dependencies."""
import argparse
from html import escape
import json
import math
from pathlib import Path

from batch_bench import stats

LABELS = {'ort':'ORT · input order', 'ort_grouped':'ORT · grouped',
          'ov':'OpenVINO · input order', 'ov_grouped':'OpenVINO · grouped',
          'ov_static_grouped':'OpenVINO · static grouped'}


def audit(data):
    if data['order'] != list(LABELS) or set(data['paths']) != set(LABELS):
        raise ValueError('Missing or unexpected runtime')
    n, remainder = divmod(data['queries'], data['window'])
    if remainder or not n or not 1 <= data['k'] <= 10:
        raise ValueError('Unexpected input count or k')
    for key, row in data['paths'].items():
        if not row['loads'] or any((v.get('devices') != ['CPU'] if key.startswith('ov') else
                                   v.get('providers') != ['CPUExecutionProvider'])
                                  for v in row['loads'].values()):
            raise ValueError('Unverified placement')
        if (row['tokens'] != data['paths']['ort']['tokens'] or row['padding'] < 0
                or row['tokens'] <= 0 or row['tokens']+row['padding'] != row['slots']):
            raise ValueError('Invalid padding counts')
        blocks = row['blocks']
        if (len(blocks) != len(LABELS) or len(row['cold_ms']) != n or len(row['cold_checks']) != n
                or any(len(b['ms']) != n or len(b['checks']) != n for b in blocks)):
            raise ValueError('Missing timing pairs')
        warm = [x for b in blocks for x in b['ms']]
        if not all(math.isfinite(x) and x > 0 for x in warm+row['cold_ms']):
            raise ValueError('Invalid time')
        recomputed = stats(warm)
        if warm != row['warm_ms']['ms'] or not all(math.isclose(recomputed[p], row['warm_ms'][p])
                                                   for p in ('p50', 'p95')):
            raise ValueError('Timing mismatch')
        checks = row['cold_checks']+[c for b in blocks for c in b['checks']]
        for c in checks:
            changes = c['changed_by_prefix']
            if (len(changes) != data['k'] or changes != sorted(changes)
                    or not 0 <= changes[0] <= changes[-1] <= data['window']
                    or not all(math.isfinite(c[x]) and c[x] >= 0 for x in ('relative_l2','worst_row'))):
                raise ValueError('Invalid quality record')
            ok = changes[-1] == 0 and max(c['relative_l2'], c['worst_row']) <= .02
            if ok != c['passed']:
                raise ValueError('Incorrect quality gate')
        if row['passed'] != all(c['passed'] for c in checks):
            raise ValueError('Incorrect quality summary')


def render(data):
    audit(data)
    ink, muted, teal, blue = '#152f46', '#465d72', '#007a70', '#4964b0'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 404" role="img">',
           '<title>FP32 bulk retrieval latency, padding and ranking verification</title>',
           '<rect width="1000" height="404" rx="15" fill="#f5f8fb"/>',
           '<g font-family="system-ui,sans-serif">']

    def label(x, y, s, color=ink, size=15, weight=500, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    label(30, 38, 'FP32   /   Bulk retrieval', ink, 24, 700)
    label(970, 36, data['cpu'][:48], muted, 15, 500, 'end')
    label(30, 68, f"{data['documents']:,} documents   ·   {data['queries']} queries   ·   "
          f"top {data['k']}   ·   {data['window']} queries per window   ·   batch {data['batch']}", muted)
    for x, title in [(30,'CPU path'), (285,'Warm window latency (ms)'), (697,'P50'),
                     (772,'P95'), (855,'Padding'), (954,'Quality')]:
        label(x, 109, title, muted, 14, 650, 'start' if x < 600 else 'end')
    peak = max(v['warm_ms']['p95'] for v in data['paths'].values())
    for i, (key, name) in enumerate(LABELS.items()):
        y = 145+i*46
        row = data['paths'][key]
        label(30, y, name)
        for j, p in enumerate(('p50','p95')):
            value = row['warm_ms'][p]
            color = teal if j == 0 else blue
            out.append(f'<rect x="285" y="{y-16+j*13}" width="{330*value/peak:.2f}" '
                       f'height="10" rx="3" fill="{color}"/>')
            label(697+75*j, y, f'{value:.2f}', color, 15, 650, 'end')
        label(855, y, f"{row['padding']:,}", ink, 15, 500, 'end')
        label(954, y, 'Pass' if row['passed'] else 'Fail', teal if row['passed'] else '#b54b29',
              15, 650, 'end')
    label(30, 367, 'Padding counts unused token positions per pass. Grouping preserves output order.', muted, 14)
    label(30, 388, 'Five passes reuse the same queries. Warm latency excludes compilation, file I/O and HTTP.', muted, 14)
    return '\n'.join(out+['</g></svg>', ''])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--out', type=Path, default=Path('local-results/bulk.svg'))
    args = p.parse_args()
    if args.out.suffix != '.svg' or args.report.resolve() == args.out.resolve():
        p.error('Use a separate SVG output')
    chart = render(json.loads(args.report.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(chart, encoding='utf8')
