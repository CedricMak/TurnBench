"""Render the checked, read-only HTML review. No runtime server or CDN required."""

import json

from lab import ROOT, recorded
from lab_suite import audit


def render():
    tasks = json.loads((ROOT / 'evidence/epyc-goals.json').read_text())
    audit(tasks)
    jobs = []
    for report in tasks:
        events = []
        for row in report['runs']:
            trial = {k: v for k, v in row.items() if k not in ('rankings', 'ms')}
            events.append(dict(event='trial', **trial))
        jobs.append(
            {
                'events': events,
                'status': 'complete',
                'goal': report['goal'],
                'report': {'host': report['host'], 'decision': report['decision']},
            }
        )
    reference = {key: recorded(key) for key in ('intel', 'intel-dedicated', 'epyc')}
    data = json.dumps(
        {'jobs': jobs, 'reference': reference},
        ensure_ascii=False,
        allow_nan=False,
        separators=(',', ':'),
    ).replace('<', '\\u003c')
    template = (ROOT / 'lab.html').read_text(encoding='utf8')
    if template.count('const replay=null;') != 1:
        raise ValueError('Missing replay marker')
    return template.replace('const replay=null;', 'const replay=' + data + ';')


if __name__ == '__main__':
    (ROOT / 'TurnBench.html').write_text(render(), encoding='utf8')
