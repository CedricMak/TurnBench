"""Offline entry point for inspecting TurnBench recordings and checking lab setup."""

import argparse
import hashlib
import json
import math
import platform
import sys
from importlib import metadata
from pathlib import Path
from statistics import median

from model_assets import FILES

ROOT = Path(__file__).resolve().parent
STUDIES = {
    'intel': 'intel-matrix.json',
    'intel-repeat': 'intel-dedicated-matrix.json',
    'amd': 'epyc-matrix.json',
}
CASES = ((1, 1), (8, 1), (32, 1), (64, 1), (32, 4))
EVIDENCE = (
    *STUDIES.values(),
    'epyc-soak.json',
    'epyc-dedicated.json',
    'epyc-locality.json',
    'epyc-goals.json',
)


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def check_files(folder, files):
    hashes = {}
    for line in (folder / 'cpu-lab.sha256').read_text(encoding='utf8').splitlines():
        value, filename = line.split()
        if filename in hashes or filename not in EVIDENCE:
            raise ValueError('Unexpected manifest entry')
        hashes[filename] = value
    if set(hashes) != set(EVIDENCE):
        raise ValueError('Incomplete manifest')
    for name in files:
        if sha256(folder / name) != hashes[name]:
            raise ValueError(f'Changed recording: {name}. Restore it or use a fresh checkout.')


def verify_matrix(data):
    expected = len(CASES) * 2 * 3  # Two blocks and three configurations per workload.
    if len(data['runs']) != expected:
        raise ValueError('Unexpected number of recorded blocks')
    for clients, copies in CASES:
        compare(data, clients, copies, 'baseline')
        compare(data, clients, copies, 'packed')
    return sum(r['n'] for r in data['runs'])


def measure(row):
    """Rebuild throughput and the interpolated 95th percentile from one raw block."""
    samples = sorted(row['ms'])
    if (
        len(samples) != row['n']
        or row['n'] != 256
        or row['failures']
        or not row['passed']
        or row['changed_by_prefix'] != [0] * 10
        or not math.isfinite(row['seconds'])
        or row['seconds'] <= 0
        or any(not math.isfinite(ms) or ms <= 0 for ms in samples)
    ):
        raise ValueError('Incomplete block or a changed top ten')
    position = (len(samples) - 1) * 0.95
    i = int(position)
    result = {
        'qps': len(samples) / row['seconds'],
        'p95_ms': samples[i] + (position - i) * (samples[i + 1] - samples[i]),
    }
    if not (math.isclose(result['p95_ms'], row['p95']) and math.isclose(result['qps'], row['qps'])):
        raise ValueError('Recorded timing does not match the samples')
    return result


def compare(report, clients, copies, base):
    pairs = []
    for block in (0, 1):
        group = [
            r
            for r in report['runs']
            if (r['concurrency'], r['copies'], r['block']) == (clients, copies, block)
        ]
        rows = {r['config']: r for r in group}
        if len(group) != 3 or set(rows) != {'baseline', 'hybrid', 'packed'}:
            raise ValueError('Expected one result per worker and block')
        before, after = measure(rows[base]), measure(rows['hybrid'])
        metrics = rows['hybrid']['metrics']
        pairs.append(
            {
                'block': 'AB'[block],
                'control': before,
                'hybrid': after,
                'shared': int(metrics['coalesced']),
                'deferred': int(metrics['deferred']),
                'qps_up': after['qps'] > before['qps'],
                'p95_down': after['p95_ms'] < before['p95_ms'],
            }
        )
    by_arm = {
        arm: {metric: median(r[arm][metric] for r in pairs) for metric in ('qps', 'p95_ms')}
        for arm in ('control', 'hybrid')
    }
    delta = {k: 100 * (by_arm['hybrid'][k] / by_arm['control'][k] - 1) for k in by_arm['control']}
    return {
        'host': report['cpu'],
        'clients': clients,
        'copies': copies,
        'base': base,
        'threads': [report['configs'][name][2] for name in (base, 'hybrid')],
        'blocks': pairs,
        'medians': by_arm,
        'change_percent': delta,
        'dual_wins': sum(r['qps_up'] and r['p95_down'] for r in pairs),
        'queue_action': any(r['shared'] or r['deferred'] for r in pairs),
    }


def format_comparison(item):
    left, right = item['threads']
    client_label = 'client' if item['clients'] == 1 else 'clients'
    copy_label = 'copy' if item['copies'] == 1 else 'copies'
    lines = [
        f'{item["host"]} | {item["clients"]} {client_label} | {item["copies"]} {copy_label} per query',
        f'Control: {item["base"]} ({left} threads)   Candidate: hybrid ({right} threads)',
        'Block        Control QPS    Hybrid QPS    Control P95 ms    Hybrid P95 ms',
    ]
    for row in item['blocks'] + [{'block': 'Median', **item['medians']}]:
        a, b = row['control'], row['hybrid']
        lines.append(
            f'{row["block"]:<10}{a["qps"]:>14.2f}{b["qps"]:>14.2f}{a["p95_ms"]:>18.2f}{b["p95_ms"]:>17.2f}'
        )
    change = item['change_percent']
    lines.append(
        f'QPS {change["qps"]:+.2f}%   P95 {change["p95_ms"]:+.2f}%   '
        f'Both improved in {item["dual_wins"]}/2 blocks.'
    )
    if item['base'] == 'baseline':
        lines.append('The graph, runtime settings and queue change together.')
    if not item['queue_action']:
        lines.append('No sharing or deferral occurred. Do not attribute this gap to the queue.')
    else:
        lines.append(
            ' + '.join(
                f'{r["block"]}: {r["shared"]} shared, {r["deferred"]} deferred'
                for r in item['blocks']
            )
        )
    return '\n'.join(lines)


def requirements(root, intel_mac):
    files = (
        ['requirements-intel-mac.txt']
        if intel_mac
        else ['requirements-api.txt', 'requirements-graph.txt']
    )
    pins = {}
    pending = list(files)
    while pending:
        for line in (root / pending.pop()).read_text(encoding='utf8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('-r '):
                pending.append(line[3:])
            else:
                name, pin = line.split('==')
                pins[name] = pin
    return pins, 'python -m pip install ' + ' '.join('-r ' + name for name in files)


def doctor(root, offline):
    system, machine = platform.system(), platform.machine()
    pins, install = requirements(root, system == 'Darwin' and machine == 'x86_64')
    issues, notes = [], []
    if sys.version_info[:2] < (3, 11):
        issues.append(
            'Lab workers require Python 3.11 or newer. Use CPython 3.12 for the pinned packages.'
        )
    elif sys.version_info[:2] != (3, 12):
        notes.append('The reference environment uses CPython 3.12.')
    if system not in ('Linux', 'Darwin'):
        issues.append(
            'Local lab workers need Linux or macOS. Use the offline HTML on other systems.'
        )
    for name, pin in sorted(pins.items()):
        try:
            current = metadata.version(name)
        except metadata.PackageNotFoundError:
            issues.append('Missing ' + name)
            continue
        if current != pin:
            notes.append(f'{name} {current} installed, recorded version {pin}.')
    directory = root / 'local-results/fast-demo'
    # A prepared bundle takes precedence even when it is incomplete.
    cache = directory if directory.exists() else root / '.models'
    missing = []
    for key in ('fp32.onnx', 'tokenizer.json'):
        source = cache / key
        if not source.is_file():
            missing.append(key)
        elif sha256(source) != FILES[key][1]:
            issues.append(f'Unexpected content in {source}. Use a fresh working directory.')
    if directory.exists():
        for name in ('index.npy', 'ids.json', 'manifest.json'):
            if not (directory / name).is_file():
                missing.append(name)
    if missing:
        msg = 'Missing model inputs: ' + ', '.join(missing)
        if directory.exists() or offline:
            issues.append(msg)
        else:
            notes.append(msg + '. The first lab start will download them.')
    notes.append(
        'This checks prerequisites only. Lab startup separately validates the index and rankings.'
    )
    return {
        'python': platform.python_version(),
        'system': system,
        'machine': machine,
        'install': install,
        'ready': not issues,
        'issues': issues,
        'notes': notes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pair = sub.add_parser('compare', help='Compare two recorded CPU paths without model downloads')
    pair.add_argument('--study', choices=tuple(STUDIES), default='intel-repeat')
    pair.add_argument(
        '--base',
        choices=('baseline', 'packed'),
        default='baseline',
        help='Original ORT or the equal-thread packed FIFO control',
    )
    pair.add_argument('--clients', type=int, choices=(1, 8, 32, 64), default=32)
    pair.add_argument('--copies', type=int, choices=(1, 4), default=1)
    diag = sub.add_parser('doctor', help='Check local lab prerequisites without running a model')
    diag.add_argument('--offline', action='store_true', help='Require cached model inputs')
    check = sub.add_parser('check', help='Verify the seven bundled CPU Lab recordings')
    for cmd in (pair, diag, check):
        cmd.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    folder = ROOT / 'evidence'
    try:
        if args.command == 'doctor':
            result = doctor(ROOT, args.offline)
            rendered = '\n'.join(
                [
                    f'{result["system"]} / {result["machine"]} / Python {result["python"]}',
                    *result['issues'],
                    *result['notes'],
                    result['install'],
                    'Ready for lab startup checks.'
                    if result['ready']
                    else 'Prerequisites missing.',
                ]
            )
        elif args.command == 'check':
            check_files(folder, EVIDENCE)
            total = 0
            for name in STUDIES.values():
                data = json.loads((folder / name).read_text(encoding='utf8'))
                total += verify_matrix(data)
            result = {'files': len(EVIDENCE), 'timed_requests': total}
            rendered = f'Archive checksums OK ({len(EVIDENCE)} files). Recomputed timings for {total:,} requests.'
        else:
            if (args.clients, args.copies) not in CASES:
                parser.error('The four-copy workload was recorded only at 32 clients.')
            name = STUDIES[args.study]
            check_files(folder, [name])
            result = compare(
                json.loads((folder / name).read_text(encoding='utf8')),
                args.clients,
                args.copies,
                args.base,
            )
            rendered = format_comparison(result)
        print(json.dumps(result, allow_nan=False) if args.json else rendered)
        return 0 if result.get('ready', True) else 1
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f'TurnBench: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
