"""Render the checked, read-only HTML review. No runtime server or CDN required."""

import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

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


def write_review():
    """Ship a single HTML file in a ZIP so raw file hosts cannot display it as source."""
    page = render().encode('utf8')
    (ROOT / 'TurnBench.html').write_bytes(page)
    # ZipInfo defaults to a fixed timestamp. Avoid local paths and executable bits.
    entry = ZipInfo('TurnBench.html')
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    with ZipFile(ROOT / 'demo/TurnBench-offline.zip', 'w') as archive:
        archive.writestr(entry, page, compress_type=ZIP_DEFLATED)


if __name__ == '__main__':
    write_review()
